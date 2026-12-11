#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
video_analyzer.py — Video Analyzer: single-pane forensic video player with a
motion-vector trail overlay, and export of the overlay burned into a new
video file.

Standalone Tk app (same pattern as clip_vault.py — not a dcnt.App/do.py
subclass, since none of the telescope/RTSP machinery applies to a local
video file). Reuses pods_theme for the visual language: left rail only, no
right rail, matching the "PODS without a right rail" brief.

Motion vector model — deliberately NOT the usual "arrow from a fixed point
projecting forward" look. Each grid point is advected frame-to-frame by
sparse Lucas-Kanade optical flow and keeps a short history of where it has
actually been; that history *is* the trail, drawn as fading line segments
behind the point's current position. Trail age is measured on a
playback-order clock that always ticks forward one frame-interval per step
regardless of whether the video itself is stepping forward or backward, so
"decay" means the same thing in both play directions. A scrub/seek that
isn't a plain +/-1 frame step invalidates any flow between the two frames,
so it resets every trail rather than drawing a bogus long-jump vector.

Object enhancement — a user-drawn box is tracked with the same sparse LK
primitive (forward-backward error checked, a la Median Flow) and its
fixed-size crop is fed into a true sliding-window average (RollingStacker),
which composites back into the frame in place. This is what "average
stacking" buys: per-pixel noise falls off as 1/sqrt(N) over the window,
which is why the tracked object visibly cleans up while the rest of the
frame doesn't.
"""

from __future__ import annotations

import csv
import subprocess
import sys
import threading
import time
from collections import OrderedDict, deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk

import pods_theme as pt
from engine.video_io import (VIDEO_EXTENSIONS, clean_video, find_ffmpeg,
                             find_ffprobe, probe_true_fps)

APP_DIR = Path(__file__).resolve().parent

# Frame decode cache for instant re-visits while scrubbing back and forth.
# Bounded by frame count, not bytes — good enough for the back-and-forth
# scrubbing this is for; not meant to cache a whole long recording.
FRAME_CACHE_MAX = 90

# Tk event.state bit for the Shift key — not exposed as a named constant by
# tkinter itself, but standard across Tk's X11/Win32/Aqua bindings.
SHIFT_STATE_MASK = 0x0001

# How far OpenCV's reported fps may disagree with ffprobe's measured
# (frame_count / duration) fps before _verify_source_fps() corrects it.
# 1% comfortably clears ordinary float/NTSC rounding (e.g. 30 vs 29.97 is
# ~0.1%) while still catching the kind of gross mismatch a variable-frame-
# rate source can produce (a nominal-vs-real-average fps disagreement of
# tens of percent, in the case that motivated this check).
FPS_VERIFY_TOLERANCE = 0.01

# Dense optical flow is computed on a downscaled copy of the frame (longest
# side capped here) so Farneback stays responsive during interactive
# playback regardless of source resolution; trail points themselves are
# still tracked and drawn in full output-resolution coordinates.
FLOW_MAX_DIM = 640

# Hard ceiling on tracked points regardless of density/resolution, so a
# 4K source at max density can't turn every frame into tens of thousands of
# line draws. Kept at exactly 2x its previous value in lockstep with
# MIN_SPACING below (see _ensure_grid) — that pairing is what makes "100%
# density = double the points" hold regardless of aspect ratio, whether or
# not this cap was the binding constraint before.
MAX_TRAIL_POINTS = 6000

# LK's status flag only means "the algorithm believes it converged," not
# "this is the correct match" — on low-texture regions (a mostly-flat dark
# sky is most of this tool's typical frame) it can converge on a spurious,
# large displacement and still report success. Unchecked, that draws a
# long straight trail segment connecting the point's real position to
# wherever the bad match landed. Forward-backward error (track new->prev
# and check the round trip lands close to where it started — the same
# technique BoxTracker already uses) catches most of these; the
# displacement cap is a cheap hard backstop for whatever slips through it.
# FB error is analysis-space px (same convention as BOX_TRACK_FB_ERR_PX —
# it's measured directly on the downscaled points); the displacement cap
# is output-space px (same convention as _sensitivity_threshold_px — it
# reuses that same already-computed output-space `disp`), so it reads the
# same regardless of source resolution.
TRAIL_FB_ERR_PX = 1.0
TRAIL_MAX_DISP_PX = 200.0

DEFAULT_COLOR_BGR = (238, 211, 34)  # pt.CYAN (#22d3ee) in BGR order
LOST_TRACK_COLOR_BGR = (60, 60, 235)   # red-ish, box outline while tracking is lost
DRAG_PREVIEW_COLOR_BGR = (0, 255, 255)  # yellow, in-progress drag-select rectangle

# Enhanced-object PIP: a zoomed inset in the bottom-right corner showing the
# latest RollingStacker output, sized relative to frame dimensions (not a
# fixed pixel size) so it's readable on both a 640x480 clip and a 4K one.
# The fraction is user-controlled (VideoAnalyzerApp.pip_size_var); these are
# just the default and the safety clamps.
PIP_MARGIN = 10
PIP_MIN_SIZE = 120
# 480 (this constant's previous value) clamped the slider dead above ~25%
# on any 4K source (min(w,h)=2160, and 2160*0.25 already equals 480) —
# reported directly as "PIP size does not go bigger than 25%". 1080 keeps
# the full 10-50% slider range meaningfully different up through 4K
# (2160*0.5 = 1080); the per-frame overlap guard in _composite_pip still
# caps it further on narrower sources so the two PIPs can't collide.
PIP_MAX_SIZE = 1080
PIP_SIZE_DEFAULT_PCT = 50
PIP_BG_COLOR_BGR = (10, 10, 10)
# A standalone PIP export at the same resolution as the tiny on-screen inset
# would be a low-res, not-very-useful file — export at this multiple of it
# instead. Live preview and export share the same size *fraction*
# (pip_size_var) so this is the only place export resolution diverges from
# what's shown on screen.
PIP_EXPORT_UPSCALE = 3

# Detail Enhance: a black-point lift, not a symmetric contrast stretch —
# raises the input level that maps to output 0, while 255 always maps to
# 255 by construction (input 255: (255-bp)/(255-bp)*255 = 255 regardless
# of bp). That means highlights can never clip, only shadows/background
# crush toward black — the first version used a contrast stretch around
# the 128 midpoint, which clipped the *bright* end too (measured ~19% of
# pixels clipped to pure white on this tool's common case: a bright object
# on a dark background, reported directly as "clipping the luminosity").
# Applied AFTER the zoom and the stack, not before, same reason as always:
# lifting the raw noisy patch's black point would just crush noise texture
# into the shadows rather than working on the already-denoised result.
# 100 as the 100% ceiling: calibrated against two synthetic cases — a
# bright-object patch (60 background / 220 object, this tool's common
# case) keeps the object visibly bright and unclipped even at 100% (220 ->
# 197), while a near-midtone patch (100 background / 140 object) gets a
# meaningful background-crush effect (100 -> 0, 140 -> 66) without being
# fully destructive the way a higher ceiling (tested up to 150) is (both
# values crush to 0 at 150).
PIP_DETAIL_MAX_BLACK_POINT = 100.0

# Vectorscope: a standard broadcast/color-grading display — chrominance
# (Cb/Cr) of every pixel in the tracked box plotted as hue-is-angle,
# saturation-is-radius on a circular graticule, with target boxes for the
# six primary/secondary colors. Reads the native (not enhanced/stacked)
# patch, matching standard practice of scoping the actual source signal.
VECTORSCOPE_SIZE = 220
VECTORSCOPE_BG = (12, 12, 12)
VECTORSCOPE_GRID_COLOR = (55, 55, 55)
VECTORSCOPE_TARGET_COLOR = (95, 95, 95)
VECTORSCOPE_TRACE_COLOR = (60, 235, 60)  # BGR — classic phosphor green
# Target-box hue angles/positions are computed from an actual BGR->YCrCb
# conversion of pure primaries/secondaries below, not copied from a
# literature angle table, so they're guaranteed to land exactly where this
# scope's own color math would plot those colors.
VECTORSCOPE_TARGETS_BGR = {
    "R": (0, 0, 255), "G": (0, 255, 0), "B": (255, 0, 0),
    "Cy": (255, 255, 0), "Mg": (255, 0, 255), "Yl": (0, 255, 255),
}

# Color intensity bars: peak + average per channel (R, G, B, Y-luma) of the
# tracked box's native pixels — same "scope the actual source signal"
# convention as the vectorscope. The optional background subtraction is
# standard aperture photometry practice: the whole box is the signal
# aperture, and a ring just inside its edge (thickness below, in native
# pixels) is the background annulus — assumed to be mostly surrounding
# background rather than the object itself for a reasonably-sized box, so
# its mean approximates the ambient contribution to subtract out.
COLORBAR_SIZE = (220, 150)
COLORBAR_BG = (12, 12, 12)
COLORBAR_MARGIN_PX = 20
COLORBAR_CHANNEL_COLORS_BGR = {
    "R": (60, 60, 235), "G": (70, 200, 70), "B": (235, 130, 60), "Y": (225, 225, 225),
}

# Record Scopes: composites the vectorscope + color bars onto the bottom
# of the actual video frame (not just the rail widgets) when the checkbox
# is on, so Record Clip captures them — reuses the same rail-widget
# renderers, just resized to a common strip height and placed side by
# side, rather than a separate rendering path to keep in sync.
RECORD_SCOPES_HEIGHT_FRACTION = 0.28
RECORD_SCOPES_MIN_HEIGHT = 90
RECORD_SCOPES_MAX_HEIGHT = 240
RECORD_SCOPES_MARGIN = 10
RECORD_SCOPES_GAP = 10

# Remove Background: a draggable fixed-size sample box on the main video
# (independent of the tracking box) whose average color is keyed out of
# the ENHANCED PIP only — fades matching pixels toward the PIP's own
# background fill rather than the tracked object's native/enhanced
# content, which is otherwise untouched. Base threshold calibrated against
# realistic BGR distances: sky-color natural variation measured ~6-21
# apart, while any real tracked object measured 75-158 apart from a sky
# sample — 45 sits with comfortable margin on both sides; that's the 100%
# point on the strength slider (0-200%), which scales the threshold
# directly — a bigger color-matching radius catches more sky variation
# (or a less uniform sky) at the cost of being more likely to nibble at an
# object with similar coloring. The dither noise on the per-pixel
# threshold (not a hard cutoff) is what keeps the cutout edge from
# reading as a harsh silhouette, and scales with the threshold too, so the
# *relative* softness stays consistent across the strength range.
BG_REMOVE_SAMPLE_SIZE = 100
BG_REMOVE_COLOR_THRESHOLD = 45.0
BG_REMOVE_DITHER_FRACTION = 0.35
BG_REMOVE_STRENGTH_DEFAULT_PCT = 200
BG_SAMPLE_BOX_COLOR_BGR = (0, 165, 255)  # orange — distinct from the cyan track box / yellow drag-preview
_bg_remove_rng = np.random.default_rng()


def _remove_background_color(img: np.ndarray, bg_color: "tuple[float, float, float] | None",
                             strength_pct: int = BG_REMOVE_STRENGTH_DEFAULT_PCT) -> np.ndarray:
    """Fades pixels close to bg_color toward PIP_BG_COLOR_BGR (keys out the
    sampled sky/background color), with dithered per-pixel noise added to
    the distance-vs-threshold comparison so the cutout edge is soft and
    organic rather than a hard binary boundary. strength_pct (0-200) scales
    the matching threshold; 0 is a true no-op."""
    if bg_color is None or strength_pct <= 0:
        return img
    threshold = BG_REMOVE_COLOR_THRESHOLD * (min(200, strength_pct) / 100.0)
    diff = img.astype(np.float32) - np.array(bg_color, dtype=np.float32)
    dist = np.sqrt(np.sum(diff * diff, axis=2))
    jitter = threshold * BG_REMOVE_DITHER_FRACTION
    noise = _bg_remove_rng.uniform(-jitter, jitter, size=dist.shape)
    mask = np.clip((threshold - dist + noise) / threshold, 0.0, 1.0)
    fill = np.array(PIP_BG_COLOR_BGR, dtype=np.float32)
    out = img.astype(np.float32) * (1.0 - mask[..., None]) + fill * mask[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


# BoxTracker: forward-backward Lucas-Kanade, not cv2.TrackerCSRT/KCF (those
# live in opencv-contrib-python, a different package from the opencv-python
# already installed here) and not cv2.TrackerMIL (measured ~67ms/frame on
# 1080p — would undo the sparse-LK perf work above). Runs on the same
# FLOW_MAX_DIM-capped analysis resolution as the trail engine for the same
# reason: measured ~1.5ms/frame there vs ~7ms/frame tracking at full
# resolution, for identical accuracy on a smoothly-moving target.
BOX_TRACK_POINTS = 25            # goodFeaturesToTrack seeds inside the box
BOX_TRACK_RESEED_INTERVAL = 5    # frames between reseeding (morphing objects kill features fast)
BOX_TRACK_FB_ERR_PX = 1.0        # forward-backward error tolerance, analysis-space px
BOX_TRACK_MIN_GOOD_POINTS = 3    # below this, tracking is declared lost
BOX_TRACK_WIN_SIZE = (11, 11)
BOX_TRACK_MAX_LEVEL = 2

# Appearance-consistency gate: LK's point count alone can't tell "still
# tracking the object" from "confidently tracking whatever's now under the
# box" (e.g. after the real target was briefly occluded) — measured this
# directly: on a synthetic occlusion+low-contrast+scale-change sequence,
# point-count-only tracking silently drifted up to 400px off-target while
# still reporting itself as locked on. Comparing the candidate position's
# patch against a fixed reference captured at track-start (cheap normalized
# cross-correlation on a tiny 32x32 downsample) caught that and cut the
# error to 17-36px — better than cv2.TrackerCSRT on the same test, at a
# fraction of CSRT's per-frame cost. Reference stays fixed rather than
# rolling-updated: a fixed anchor resists slow drift better than one that
# keeps re-basing off its own (possibly already-wrong) last frame.
BOX_TRACK_REF_SIZE = (32, 32)
BOX_TRACK_SIM_THRESH = 0.35

# Re-acquisition after a scrub/seek jump (or a mid-track loss): re-seeding
# LK points blindly at the box's frozen last-known position only works if
# the object hadn't moved far during the gap — on real footage of a small,
# fast-moving point source, one scrub is enough for the object to end up
# well outside the old box, and re-seeding on now-empty sky just silently
# stays "confidently" there for one frame before the appearance gate
# (correctly) flags it lost — permanently, since nothing then searches
# anywhere else. This searches a window around the frozen position via
# template matching against the fixed reference appearance before falling
# back to a blind reseed, so an ordinary scrub can relock instead of
# requiring the user to redraw the box.
BOX_TRACK_REACQUIRE_SEARCH_MULT = 5.0   # base search window = max(w,h) * this
BOX_TRACK_REACQUIRE_MIN_SCORE = 0.45    # cv2.TM_CCOEFF_NORMED acceptance threshold

# Tracking hardening — stickiness and recovery:
#
# Grace period: the appearance/point-count gates used to hard-drop the
# track on a SINGLE bad frame (compression glitch, momentary flare, a
# 1-frame occlusion), throwing away all LK state instantly. Now a miss
# starts a streak; the track only goes formally lost after this many
# consecutive misses, and while inside the grace window the box coasts
# along its recent velocity (staying "locked" in the UI) so brief noise
# glides through instead of flickering to NO LOCK.
BOX_TRACK_LOSS_GRACE_FRAMES = 3
# EMA smoothing for the per-frame velocity estimate that powers both the
# grace-window coasting and the predictive reacquire search center.
BOX_TRACK_VEL_SMOOTHING = 0.3
# Dual-reference appearance gate: the fixed track-start anchor resists
# slow drift but can't tolerate legitimate appearance change (an object
# that rotates/tumbles/brightens eventually stops matching how it looked
# at track start — a false loss with the tracker dead on target). A
# second, slowly-blended rolling reference adapts to that; a candidate
# passes if it matches EITHER. The rolling reference only refreshes on
# high-confidence frames (gate score >= MIN_SIM below) so it can't creep
# onto an occluder one marginal frame at a time — and even if it did,
# the fixed anchor stays in the gate untouched.
BOX_TRACK_ROLLING_REF_MIN_SIM = 0.6
BOX_TRACK_ROLLING_REF_ALPHA = 0.15
# Recovery: the reacquire search used to be a fixed-size window centered
# on the FROZEN last-known position — a moving object exits it within a
# second and can then never be re-found (the tracker retries the same
# empty patch forever). The search now centers on the predicted position
# (frozen + velocity * frames-lost) and its radius grows per lost frame;
# template matching runs at several scales since a single-scale match
# score collapses when the object approached/receded while lost.
BOX_TRACK_REACQUIRE_GROWTH = 0.35       # search-radius growth per lost frame
BOX_TRACK_REACQUIRE_SCALES = (0.75, 1.0, 1.35)
# matchTemplate cost is proportional to search area — with the window
# growing toward whole-frame, cap the matched pixel count by downscaling
# the search region (position mapped back afterward; the LK re-prime that
# follows a relock re-tightens any small localization error anyway).
BOX_TRACK_REACQUIRE_MAX_AREA = 400_000

# Blob-centroid measurement — the shape-agnostic PRIMARY lock. LK features
# and NCC appearance gates both assume the object keeps looking like
# itself; an object that morphs (shape-shifting blob, pulsing brightness,
# splitting lobes) kills corner features and fails template correlation
# even with the tracker dead on target. So each frame the tracker also
# segments whatever coherent region sits near the predicted position
# against the LOCAL background (median color of the search ROI's border
# ring — adaptive, works for bright-on-dark, dark-on-bright, or color
# differences) and snaps onto its centroid. Shape is irrelevant to a
# centroid; the sanity check is AREA CONTINUITY against a rolling median
# of recent measurements, not appearance. This is how physical
# point-target gimbal trackers hold lock. LK + the dual-reference NCC
# gate remain as the fallback for low-contrast objects segmentation
# can't separate from the background.
BOX_TRACK_BLOB_SEARCH_MULT = 2.5     # live search ROI = max(w,h) * this, centered on prediction
BOX_TRACK_BLOB_MAX_DIM = 256         # ROI downscale cap (keeps per-frame cost flat)
BOX_TRACK_BLOB_DIFF_MIN = 14.0       # min color distance from local bg to count as object
BOX_TRACK_BLOB_DIFF_FRAC = 0.3       # threshold = max(MIN, this * 98th-percentile distance)
BOX_TRACK_BLOB_MIN_AREA_FRAC = 0.01  # min blob area as fraction of box area
BOX_TRACK_BLOB_AREA_LO = 0.15        # area-continuity bounds vs rolling median —
BOX_TRACK_BLOB_AREA_HI = 6.0         # generous, because morphing swings area hard
BOX_TRACK_BLOB_SNAP = 1.0            # per-frame blend weight toward the measured centroid
# 1.0, not a partial blend: at 0.7 (this constant's previous value), a
# steady bias in the LK-predicted candidate leaked through every frame at
# 30% strength and settled into a small but persistent off-center offset
# even while the blob was being found confidently every frame — reported
# directly as "not locked in a sticky way." A full snap makes the box
# center EXACTLY on the measured blob whenever one clears the area gate,
# with no lag to leak through.
# Textured-background hardening (drift fix). On a busy moving background
# (terrain/water parallax), two biases used to point the same way and the
# box slid off the object over time: (1) the blob threshold was a fixed
# floor, so background texture clumps segmented as blobs, and the scorer
# preferred LARGE areas — a nearby clump could out-bid the small object
# and tug the snap centroid off-center every frame; (2) LK corners seeded
# anywhere in the box mostly landed on background texture, so the flow
# median followed the BACKGROUND's motion. Fixes: the blob threshold now
# floats on the search ring's own texture level (its 95th-percentile
# color distance times the factor below), candidate blobs are scored by
# size-similarity to the rolling area history (log-space gaussian, width
# below) times proximity — "looks like the object we've been tracking,
# near where it should be" beats "big" — and LK seeding masks corners to
# the box's own Otsu-minority (object) pixels.
BOX_TRACK_BLOB_RING_FACTOR = 2.0
BOX_TRACK_BLOB_SIZE_SIGMA = 0.7
# Per-frame position-plausibility gate on the primary blob commit itself —
# distinct from the area-continuity gate above (which only bounds SIZE, very
# generously, so it doesn't reject a real morph). On real noisy footage
# (streaky sensor texture, compression), the area gate alone lets through an
# occasional contaminated blob that's the right SIZE but centered off the
# true object — e.g. banding briefly merging the object with an adjacent
# texture clump — and with BOX_TRACK_BLOB_SNAP=1.0 (no smoothing) that
# instantly snaps the box away and back next frame, reading as jumpiness on
# real footage even though synthetic (cleaner-background) test clips never
# surfaced it. Measured directly against real 4K UAP footage: isolated
# frames where the accepted blob's centroid landed 10-25px from where the
# established velocity predicted, sandwiched between frames within 1-3px of
# each other. Mirrors _bridge_relock_plausible's tolerance shape (flat slack
# plus a multiple of established speed) but for a single-frame span instead
# of a multi-frame gap. A rejected blob falls through to the LK/appearance
# fallback (or a coast) exactly as if no blob had been found at all — this
# never makes a genuine confident lock worse, it only refuses to hard-snap
# to a measurement that disagrees with the object's own recent motion.
BOX_TRACK_BLOB_JUMP_SLACK_PX = 8.0
BOX_TRACK_BLOB_JUMP_SPEED_MULT = 3.0

# Frame-bridging (VideoAnalyzerApp, not BoxTracker itself): this is a
# loaded, seekable video file, not a live feed, so a coasting/briefly-lost
# frame doesn't have to just show its raw (potentially still-wandering)
# position. Instead, peek up to this many frames further ahead — through
# the exact same update() calls playback would make momentarily anyway —
# looking for the next confirmed lock, and retroactively interpolate every
# frame in between. Bounds the worst-case pause a peek can cause: grace
# caps a coast run at BOX_TRACK_LOSS_GRACE_FRAMES-1 frames before formal
# loss, so this budget mostly covers "coast, then however many frames
# reacquire needs" rather than chasing an arbitrarily long real occlusion.
TRACK_BRIDGE_MAX_FRAMES = 8
# How far a candidate relock is allowed to fall from where the PRE-gap
# velocity would predict before bridging refuses to trust it as an
# interpolation endpoint (see _bridge_relock_plausible) — tolerance is
# this flat pixel slack plus this multiple of established per-frame speed,
# times the gap length. Deliberately tight: measured a real false relock
# 46px from prediction over just a 2-frame gap (compressed-video codec
# smoothing gave an otherwise-plain background patch enough local
# coherence to briefly read as a blob) — a legitimate relock essentially
# never deviates that far that fast, so a big deviation is far more
# likely a spurious match than genuine sharp acceleration.
TRACK_BRIDGE_RELOCK_SLACK_PX = 10.0
TRACK_BRIDGE_RELOCK_SPEED_MULT = 3.0

# If the track reads effectively-lost (see _track_effective_lost) for more
# than this many consecutive frames DURING PLAYBACK, auto-pause rather than
# keep playing an object nobody is tracking anymore — bridging already
# covers brief gaps (TRACK_BRIDGE_MAX_FRAMES), so a streak past that point
# means reacquire genuinely isn't finding it and needs a human to drag/
# redraw the box back onto the object.
TRACK_AUTO_PAUSE_LOST_FRAMES = 3


class _TrailPoint:
    __slots__ = ("x", "y", "gx", "gy", "history")

    def __init__(self, x: float, y: float, gx: float, gy: float):
        self.x = x
        self.y = y
        self.gx = gx  # home grid slot — respawn point after an out-of-bounds exit
        self.gy = gy
        self.history: "deque[tuple[float, float, float]]" = deque()


class MotionTrailEngine:
    """Advects a grid of points by dense optical flow and remembers each
    point's recent path as a fading trail. `step()` mutates state one frame
    at a time; `draw()` is a pure read of current state onto a frame copy,
    so tuning opacity/decay/weight/burnout can redraw instantly without
    recomputing flow."""

    def __init__(self, density_pct: int = 30, decay_ms: int = 200,
                 opacity_pct: int = 80, burnout: bool = True,
                 weight_px: int = 1, sensitivity_pct: int = 100,
                 color_bgr=DEFAULT_COLOR_BGR):
        self.density_pct = density_pct
        self.decay_ms = decay_ms
        self.opacity_pct = opacity_pct
        self.burnout = burnout
        self.weight_px = weight_px
        self.sensitivity_pct = sensitivity_pct
        self.color_bgr = color_bgr

        self._out_w = 0
        self._out_h = 0
        self._scale = 1.0
        self._points: "list[_TrailPoint]" = []
        self._grid_key = None
        self._prev_gray_small = None
        self._clock_ms = 0.0

    def reset(self) -> None:
        self._points = []
        self._grid_key = None
        self._prev_gray_small = None
        self._clock_ms = 0.0

    def configure_frame_size(self, w: int, h: int) -> None:
        if (w, h) == (self._out_w, self._out_h):
            return
        self._out_w, self._out_h = w, h
        self._scale = min(1.0, FLOW_MAX_DIM / float(max(w, h)))
        self.reset()

    def _ensure_grid(self) -> None:
        # Spacing is computed in analysis-space (the downscaled flow-compute
        # resolution), not output-space, so point count — and per-frame
        # draw cost — stays bounded no matter the source resolution.
        aw = max(1, int(self._out_w * self._scale))
        ah = max(1, int(self._out_h * self._scale))
        pct = max(1, min(100, self.density_pct))
        # min_spacing (the 100% end of the slider) is the old 10.0 divided by
        # sqrt(2): point count scales as 1/spacing^2, so this exactly doubles
        # the point count at 100% density. MAX_TRAIL_POINTS above is doubled
        # to match, so that doubling holds even when the point-count cap
        # (not this formula) was what capped 100% density before.
        min_spacing, max_spacing = 7.07, 60.0
        spacing = max_spacing - (pct / 100.0) * (max_spacing - min_spacing)
        cols = max(1, int(aw / spacing))
        rows = max(1, int(ah / spacing))
        while cols * rows > MAX_TRAIL_POINTS:
            spacing *= 1.15
            cols = max(1, int(aw / spacing))
            rows = max(1, int(ah / spacing))
        key = (cols, rows)
        if key == self._grid_key and self._points:
            return
        self._grid_key = key
        pts = []
        for r in range(rows):
            for c in range(cols):
                gx = (c + 0.5) * self._out_w / cols
                gy = (r + 0.5) * self._out_h / rows
                pts.append(_TrailPoint(gx, gy, gx, gy))
        self._points = pts

    def step(self, frame_bgr: np.ndarray, dt_ms: float) -> None:
        h, w = frame_bgr.shape[:2]
        self.configure_frame_size(w, h)
        self._ensure_grid()
        self._clock_ms += dt_ms

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        if self._scale < 1.0:
            small = cv2.resize(
                gray, (max(1, int(w * self._scale)), max(1, int(h * self._scale))),
                interpolation=cv2.INTER_AREA)
        else:
            small = gray

        if self._prev_gray_small is None or self._prev_gray_small.shape != small.shape:
            # No valid previous frame to diff against (first frame after
            # load/reset/seek) — seed every point at its current position
            # instead of advecting, so the trail visibly starts here.
            self._prev_gray_small = small
            for p in self._points:
                p.history.append((p.x, p.y, self._clock_ms))
            self._trim()
            return

        # Sparse Lucas-Kanade tracked directly at the point locations, not
        # dense Farneback over the whole analysis frame: with a few hundred
        # to a couple thousand points against a ~230k-pixel analysis frame,
        # computing a full dense field to sample <2% of it was the single
        # biggest cost in the interactive player (~25ms/frame measured on
        # 1080p, dwarfing decode+draw combined) — LK tracking only the
        # points we actually use cuts that to ~1-2ms with no visible loss
        # of trail quality, since the points that matter (on the moving
        # object) have exactly the local gradient LK needs.
        prev_pts = np.array([[[p.x * self._scale, p.y * self._scale]] for p in self._points],
                            dtype=np.float32)
        new_pts, status, _err = cv2.calcOpticalFlowPyrLK(
            self._prev_gray_small, small, prev_pts, None,
            winSize=(15, 15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        back_pts, status2, _err2 = cv2.calcOpticalFlowPyrLK(
            small, self._prev_gray_small, new_pts, None,
            winSize=(15, 15), maxLevel=2,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        fb_err = np.linalg.norm((prev_pts - back_pts).reshape(-1, 2), axis=1)
        self._prev_gray_small = small

        new_pts = new_pts.reshape(-1, 2)
        status = status.reshape(-1)
        status2 = status2.reshape(-1)
        for p, (nx, ny), ok, ok2, fbe in zip(self._points, new_pts, status, status2, fb_err):
            landed = False
            if ok and ok2 and fbe < TRAIL_FB_ERR_PX:
                ox, oy = nx / self._scale, ny / self._scale
                landed = 0 <= ox < w and 0 <= oy < h
            if landed:
                disp = ((ox - p.x) ** 2 + (oy - p.y) ** 2) ** 0.5
                if disp > TRAIL_MAX_DISP_PX:
                    # An implausibly large single-frame jump — almost
                    # certainly a bad LK match slipping past the FB check
                    # above, not real motion. Treat it as lost rather than
                    # draw a long, wrong trail segment across the frame.
                    landed = False
                elif disp < self._sensitivity_threshold_px():
                    # Sensitivity gate: displacement below the noise floor
                    # holds the point at its last position and grows no new
                    # trail segment this frame (existing trail keeps
                    # decaying/fading normally) — that's what makes low
                    # sensitivity suppress camera-noise/jitter flicker in
                    # otherwise-static regions instead of drawing a trail
                    # for every sub-pixel wobble.
                    continue
                else:
                    p.x, p.y = ox, oy
            if not landed:
                # Lost track (left frame, no local gradient to follow, or
                # rejected above) — respawn at the home grid slot rather
                # than freeze in place.
                p.x, p.y = p.gx, p.gy
                p.history.clear()
            p.history.append((p.x, p.y, self._clock_ms))
        self._trim()

    def _sensitivity_threshold_px(self) -> float:
        # Threshold is in output-space pixels (what the user actually sees),
        # not analysis-space, so it reads the same regardless of source
        # resolution. 100% sensitivity = no gate (matches the tool's
        # original, ungated behavior); 0% ignores anything under 8px/frame.
        pct = max(0, min(100, self.sensitivity_pct))
        max_thresh_px = 8.0
        return max_thresh_px * (1.0 - pct / 100.0)

    def _trim(self) -> None:
        cutoff = self._clock_ms - self.decay_ms
        for p in self._points:
            hist = p.history
            while hist and hist[0][2] < cutoff:
                hist.popleft()

    def draw(self, frame_bgr: np.ndarray) -> np.ndarray:
        max_alpha = max(0.0, min(1.0, self.opacity_pct / 100.0))
        if max_alpha <= 0.0 or not self._points:
            return frame_bgr

        # Segments are bucketed by alpha and drawn with one cv2.polylines
        # call per bucket instead of one cv2.line call per segment — with a
        # dense grid and a long decay this is the difference between ~16
        # OpenCV calls a frame and tens of thousands.
        n_buckets = 16
        buckets: "dict[int, list[np.ndarray]]" = {}
        now = self._clock_ms
        decay = max(1.0, float(self.decay_ms))
        for p in self._points:
            hist = list(p.history)
            for i in range(1, len(hist)):
                x0, y0, _t0 = hist[i - 1]
                x1, y1, t1 = hist[i]
                age_ms = now - t1
                if age_ms >= decay:
                    continue
                fade = (1.0 - age_ms / decay) if self.burnout else 1.0
                alpha = max_alpha * max(0.0, fade)
                if alpha <= 0.02:
                    continue
                bucket = min(n_buckets - 1, int(alpha * n_buckets))
                buckets.setdefault(bucket, []).append(
                    np.array([[int(x0), int(y0)], [int(x1), int(y1)]], dtype=np.int32))

        if not buckets:
            return frame_bgr

        trail_canvas = np.zeros_like(frame_bgr)
        thickness = max(1, int(self.weight_px))
        base = np.array(self.color_bgr, dtype=np.float32)
        for bucket, segs in buckets.items():
            alpha = (bucket + 0.5) / n_buckets
            color = tuple(int(c) for c in (base * alpha))
            cv2.polylines(trail_canvas, segs, isClosed=False, color=color,
                         thickness=thickness, lineType=cv2.LINE_AA)
        return cv2.add(frame_bgr, trail_canvas)


class BoxTracker:
    """Tracks one user-drawn box by forward-backward Lucas-Kanade on a
    handful of good features seeded inside it — see the BOX_TRACK_* module
    constants for why this exists instead of a cv2.Tracker*. Box size is
    fixed at creation; only position translates. That's deliberate, not a
    corner cut: it's exactly what RollingStacker needs (a fixed-size aligned
    crop), and a small/distant tracked object rarely needs scale tracking
    within a short clip anyway."""

    def __init__(self, box_xywh: "tuple[int, int, int, int]", out_w: int, out_h: int,
                 frame_bgr: "np.ndarray | None" = None):
        self.x, self.y, self.w, self.h = (float(v) for v in box_xywh)
        self.out_w, self.out_h = out_w, out_h
        self.lost = False
        # True on a frame accepted only via grace-window coasting (no
        # confirmed detection this frame) — distinct from `lost` (grace
        # exhausted). The app's frame-bridging logic reads this to know
        # when a frame's raw position needs smoothing rather than trusting
        # it outright; see VideoAnalyzerApp._try_bridge_coast_gap.
        self.coasting = False
        self.point_count = 0
        self._prev_small = None
        self._pts_small = None
        self._frames_since_seed = 0
        self._ref_patch: "np.ndarray | None" = None
        # Hardening state — see the BOX_TRACK_* hardening constants above.
        self.vx = 0.0                    # EMA velocity, native px/frame
        self.vy = 0.0
        self._gate_fail_streak = 0       # consecutive misses; lost at GRACE
        self._lost_frames = 0            # frames formally lost (search growth)
        self._ref_rolling: "np.ndarray | None" = None
        # Rolling area history for the blob measurement's continuity check.
        self._area_hist: "deque[float]" = deque(maxlen=12)
        # Priming with the actual starting frame (not just numeric box
        # coordinates) matters: without it, the first update() call has to
        # seed points on frame_{start+1}'s pixels at frame_start's box
        # position — but the object has already moved by then, baking in a
        # permanent one-frame-of-motion offset for the rest of the track
        # (measured ~9px/frame systematic lag on an 8px/frame test before
        # this fix). Priming here means the first real update() has a valid
        # frame_start -> frame_{start+1} comparison instead.
        if frame_bgr is not None:
            self._prime_at_current_position(frame_bgr)

    def _prime_at_current_position(self, frame_bgr: np.ndarray) -> None:
        """(Re)seed LK tracking at self.x/self.y, trusting that position is
        correct. Does NOT search for the object — callers that might be
        wrong about the position (a resumed/lost track) should call
        _try_reacquire() first and only prime if that either succeeds or
        isn't applicable yet (no reference to search with)."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, FLOW_MAX_DIM / float(max(w, h)))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = (cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA) if scale < 1.0 else gray)
        self._prev_small = small
        self._seed(small, scale)
        self.lost = False
        # Only the very first prime becomes the appearance anchor — a
        # jump-resume must NOT re-anchor to a possibly-already-wrong
        # position, or the gate in update() would just always agree with
        # itself.
        if self._ref_patch is None:
            self._capture_ref(frame_bgr)

    def _try_reacquire(self, frame_bgr: np.ndarray) -> bool:
        """Search for something matching the reference appearance (template
        matching, not LK) and relock self.x/self.y there on a good enough
        match. The window centers on the PREDICTED position (last known +
        velocity * frames-lost, since the object presumably kept moving
        while we couldn't see it), grows each lost frame so a long loss
        widens the net instead of retrying the same patch forever, and
        matches at several template scales since the object may have
        approached/receded during the loss. Returns False (leaving position
        untouched) if no reference exists yet or nothing scores high
        enough."""
        if self._ref_patch is None:
            return False
        fh, fw = frame_bgr.shape[:2]
        cx = self.x + self.w / 2.0 + self.vx * self._lost_frames
        cy = self.y + self.h / 2.0 + self.vy * self._lost_frames
        cx = max(0.0, min(float(fw), cx))
        cy = max(0.0, min(float(fh), cy))
        grow = 1.0 + BOX_TRACK_REACQUIRE_GROWTH * self._lost_frames
        sw = max(self.w, self.h) * BOX_TRACK_REACQUIRE_SEARCH_MULT * grow
        sw = min(sw, float(max(fw, fh)))
        # Blob-first relock: template matching can't recognize an object
        # that MORPHED while lost — but a coherent above-background region
        # of continuity-plausible area near the predicted position can be
        # trusted regardless of its current shape.
        blob = self._measure_blob(frame_bgr, cx, cy, sw / 2.0)
        if (blob is not None and self._blob_area_ok(blob[2])
                and self._blob_jump_plausible(blob[0], blob[1], cx, cy, span=self._lost_frames)):
            self._area_hist.append(blob[2])
            self.x = max(0.0, min(self.out_w - self.w, blob[0] - self.w / 2.0))
            self.y = max(0.0, min(self.out_h - self.h, blob[1] - self.h / 2.0))
            return True
        sx0 = int(max(0, cx - sw / 2))
        sy0 = int(max(0, cy - sw / 2))
        sx1 = int(min(fw, cx + sw / 2))
        sy1 = int(min(fh, cy + sw / 2))
        if sx1 - sx0 < 8 or sy1 - sy0 < 8:
            return False
        search = cv2.cvtColor(frame_bgr[sy0:sy1, sx0:sx1], cv2.COLOR_BGR2GRAY).astype(np.float32)
        # Bound matchTemplate cost as the window grows toward whole-frame:
        # downscale the search (and templates with it), map hits back up.
        ds = 1.0
        area = search.shape[0] * search.shape[1]
        if area > BOX_TRACK_REACQUIRE_MAX_AREA:
            ds = (BOX_TRACK_REACQUIRE_MAX_AREA / float(area)) ** 0.5
            search = cv2.resize(search, (max(8, int(search.shape[1] * ds)),
                                         max(8, int(search.shape[0] * ds))),
                                interpolation=cv2.INTER_AREA)
        best_score, best_cx, best_cy = -1.0, 0.0, 0.0
        for s in BOX_TRACK_REACQUIRE_SCALES:
            tw = max(4, int(round(self.w * s * ds)))
            th = max(4, int(round(self.h * s * ds)))
            if tw >= search.shape[1] or th >= search.shape[0]:
                continue
            template = cv2.resize(self._ref_patch, (tw, th))
            result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
            _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(result)
            if max_val > best_score:
                best_score = max_val
                best_cx = sx0 + (max_loc[0] + tw / 2.0) / ds
                best_cy = sy0 + (max_loc[1] + th / 2.0) / ds
        if best_score < BOX_TRACK_REACQUIRE_MIN_SCORE:
            return False
        # Same position-plausibility gate as the blob-first branch above —
        # template matching's own score threshold isn't enough on its own
        # when the object is a low-distinctiveness bright blob against a
        # noisy/textured scene that can contain several similar-looking
        # blobs: a high-scoring match elsewhere in the (possibly large)
        # search window is more likely one of those than the real object
        # teleporting.
        if not self._blob_jump_plausible(best_cx, best_cy, cx, cy, span=self._lost_frames):
            return False
        # Box size stays fixed (see class docstring) — center it on the
        # match regardless of which template scale won.
        self.x = max(0.0, min(self.out_w - self.w, best_cx - self.w / 2.0))
        self.y = max(0.0, min(self.out_h - self.h, best_cy - self.h / 2.0))
        return True

    def invalidate_prev(self) -> None:
        # Called on a scrub/seek jump — same principle as
        # MotionTrailEngine.reset(): LK's small-motion assumption doesn't
        # hold across an arbitrary frame gap, so the next update() should
        # just re-seed at the box's current (frozen) position instead of
        # comparing two frames that may be seconds apart.
        self._prev_small = None
        self._pts_small = None
        # The velocity estimate is meaningless across an arbitrary time
        # gap — zero it, and pre-fill the miss streak so a failed
        # post-jump reacquire goes straight to lost (frozen box) rather
        # than grace-coasting on a stale direction.
        self.vx = 0.0
        self.vy = 0.0
        self._gate_fail_streak = BOX_TRACK_LOSS_GRACE_FRAMES
        # A scrub jump invalidates the same things a manual reanchor does,
        # for the same reason (see reanchor()'s docstring): the object may
        # now be anywhere and any apparent size, so the stale area history
        # must not make _blob_area_ok reject the real object post-jump, and
        # must not make _blob_jump_plausible judge the reacquire against a
        # position/velocity relationship that an arbitrary time gap already
        # broke. Without this, a scrub-heavy review session (an explicitly
        # normal workflow — see the stacker.reset() above) could leave the
        # track frozen forever after any jump that moved the object more
        # than a few pixels from its frozen pre-jump position.
        self._area_hist.clear()

    def reanchor(self, frame_bgr: np.ndarray) -> None:
        """Manually re-anchor tracking at the box's CURRENT self.x/self.y —
        called once the user has dragged the box to a corrected position
        while paused (see VideoAnalyzerApp._reanchor_track_box). Re-seeds
        LK feature points and recaptures BOTH the fixed and rolling
        appearance references at this position, and clears lost/velocity
        state, exactly as if a fresh track had just been started here.

        The references must be recaptured, not kept: a manual correction
        is the user saying "the object is HERE now, not where the tracker
        drifted to" — keeping the drifted reference would just let
        _try_reacquire() drift back to the same wrong spot next time. Same
        reasoning for the area history: whatever the tracker was looking
        at before the correction may be a totally different size than the
        real object, and a stale history would make the blob-continuity
        check reject the correct blob right after the fix."""
        self.lost = False
        self._gate_fail_streak = 0
        self._lost_frames = 0
        self.vx = 0.0
        self.vy = 0.0
        self._ref_patch = None
        self._ref_rolling = None
        self._area_hist.clear()
        self._prime_at_current_position(frame_bgr)

    def _seed(self, gray_small: np.ndarray, scale: float) -> None:
        x = int(self.x * scale)
        y = int(self.y * scale)
        bw = max(2, int(self.w * scale))
        bh = max(2, int(self.h * scale))
        x = max(0, min(gray_small.shape[1] - bw, x))
        y = max(0, min(gray_small.shape[0] - bh, y))
        roi = gray_small[y:y + bh, x:x + bw]
        # Mask corners to the box's own OBJECT pixels (Otsu-minority side,
        # same bright-object assumption as _foreground_mask's auto mode,
        # dilated a little so edge corners survive): on a textured
        # background, unmasked seeding puts most corners on background
        # inside the box, and the flow median then tracks the BACKGROUND —
        # the primary slow-drift mechanism on busy footage.
        seed_mask = None
        try:
            _t, m = cv2.threshold(roi, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            if float(m.mean()) > 127.0:
                m = 255 - m
            m = cv2.dilate(m, np.ones((3, 3), np.uint8))
            if int((m > 0).sum()) >= 12:
                seed_mask = m
        except cv2.error:
            pass
        pts = cv2.goodFeaturesToTrack(roi, maxCorners=BOX_TRACK_POINTS,
                                      qualityLevel=0.01, minDistance=2, mask=seed_mask)
        if (pts is None or len(pts) < 4) and seed_mask is not None:
            # Masked seeding found too little texture on the object itself
            # — better unmasked corners than none at all.
            pts = cv2.goodFeaturesToTrack(roi, maxCorners=BOX_TRACK_POINTS,
                                          qualityLevel=0.01, minDistance=2)
        if pts is None or len(pts) < 4:
            # Flat/low-texture ROI (e.g. a bright, near-uniform silhouette)
            # — fall back to a small fixed grid so there's always something
            # to track rather than failing outright.
            gx, gy = np.meshgrid(np.linspace(1, max(2, bw - 1), 4),
                                 np.linspace(1, max(2, bh - 1), 4))
            pts = np.stack([gx.ravel(), gy.ravel()], axis=1).astype(np.float32).reshape(-1, 1, 2)
        pts[:, 0, 0] += x
        pts[:, 0, 1] += y
        self._pts_small = pts.astype(np.float32)
        self._frames_since_seed = 0

    def _capture_ref(self, frame_bgr: np.ndarray) -> None:
        bx, by = max(0, int(self.x)), max(0, int(self.y))
        bw, bh = max(1, int(self.w)), max(1, int(self.h))
        patch = frame_bgr[by:by + bh, bx:bx + bw]
        if patch.size == 0:
            self._ref_patch = None
            return
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        self._ref_patch = cv2.resize(gray, BOX_TRACK_REF_SIZE).astype(np.float32)

    def _measure_blob(self, frame_bgr: np.ndarray, cx: float, cy: float,
                      radius: float) -> "tuple[float, float, float] | None":
        """The shape-agnostic measurement (see BOX_TRACK_BLOB_* above):
        segments whatever coherent region sits near (cx, cy) against the
        LOCAL background — median color of the ROI's border ring — and
        returns (centroid_x, centroid_y, area) in native frame coords for
        the best candidate (scored by area, discounted by distance from
        the prediction). None when nothing credibly above-background is
        there at all."""
        fh, fw = frame_bgr.shape[:2]
        x0 = int(max(0, cx - radius))
        x1 = int(min(fw, cx + radius))
        y0 = int(max(0, cy - radius))
        y1 = int(min(fh, cy + radius))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        roi = frame_bgr[y0:y1, x0:x1]
        s = 1.0
        md = max(roi.shape[:2])
        if md > BOX_TRACK_BLOB_MAX_DIM:
            s = BOX_TRACK_BLOB_MAX_DIM / float(md)
            roi = cv2.resize(roi, (max(8, int(roi.shape[1] * s)),
                                   max(8, int(roi.shape[0] * s))),
                             interpolation=cv2.INTER_AREA)
        r = roi.astype(np.float32)
        ring = np.concatenate([r[:2].reshape(-1, 3), r[-2:].reshape(-1, 3),
                               r[:, :2].reshape(-1, 3), r[:, -2:].reshape(-1, 3)])
        bg = np.median(ring, axis=0)
        diff = np.sqrt(((r - bg) ** 2).sum(axis=2))
        # Adaptive threshold floating on the background's OWN texture: the
        # ring's 95th-percentile self-distance says how much the local
        # background naturally varies, so streaky terrain/water raises the
        # floor and its clumps stop segmenting as blobs, while a clean sky
        # keeps the old fixed minimum (see BOX_TRACK_BLOB_RING_FACTOR).
        ring_diff = np.sqrt(((ring - bg) ** 2).sum(axis=1))
        bg_texture = float(np.percentile(ring_diff, 95))
        thr = max(BOX_TRACK_BLOB_DIFF_MIN, bg_texture * BOX_TRACK_BLOB_RING_FACTOR)
        if float(np.percentile(diff, 99)) < thr:
            return None  # nothing meaningfully above the local texture floor
        m = (diff >= thr).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        num, _labels, stats, cents = cv2.connectedComponentsWithStats(m)
        if num <= 1:
            return None
        min_area_native = max(6.0, BOX_TRACK_BLOB_MIN_AREA_FRAC * self.w * self.h)
        px, py = (cx - x0) * s, (cy - y0) * s
        rad_s = max(1.0, radius * s)
        med = float(np.median(self._area_hist)) if self._area_hist else None
        best = None
        best_score = 0.0
        for i in range(1, num):
            area_native = float(stats[i, cv2.CC_STAT_AREA]) / (s * s)
            if area_native < min_area_native:
                continue
            d2 = ((cents[i][0] - px) ** 2 + (cents[i][1] - py) ** 2) / (rad_s * rad_s)
            prox = 1.0 / (1.0 + 4.0 * d2)
            if med is not None and med > 0:
                # Log-space gaussian on size vs the rolling history: the
                # winner should LOOK LIKE the object we've been tracking,
                # near where it should be — raw bigness used to let a
                # background clump out-bid the small object beside it.
                log_ratio = np.log(max(area_native, 1.0) / med)
                size_sim = float(np.exp(-(log_ratio ** 2) / (2.0 * BOX_TRACK_BLOB_SIZE_SIGMA ** 2)))
            else:
                size_sim = 1.0
            score = prox * size_sim * (area_native ** 0.25)
            if score > best_score:
                best_score = score
                best = (cents[i][0], cents[i][1], area_native)
        if best is None:
            return None
        return (x0 + best[0] / s, y0 + best[1] / s, best[2])

    def _blob_jump_plausible(self, bx: float, by: float, pred_x: float, pred_y: float,
                             span: int = 1) -> bool:
        """Shared position-plausibility gate (see BOX_TRACK_BLOB_JUMP_*) for
        every path that can commit a blob measurement straight to
        self.x/self.y: the primary per-frame lock, the grace-window coast
        re-measurement, and reacquire-after-loss. `span` widens tolerance
        for paths where more frames have elapsed since the last confirmed
        position (reacquire's search window itself grows the same way, for
        the same reason — more time means more legitimate uncertainty).

        No history yet (nothing has ever been committed since track start
        or a manual reanchor) means there's no established motion to judge
        a jump against — trust the first find instead of freezing a
        freshly-drawn box forever just because the user's initial click
        wasn't pixel-perfect on a tiny target. Mirrors _blob_area_ok's own
        no-history bypass just below."""
        if not self._area_hist:
            return True
        speed = (self.vx ** 2 + self.vy ** 2) ** 0.5
        tol = BOX_TRACK_BLOB_JUMP_SLACK_PX + max(1, span) * speed * BOX_TRACK_BLOB_JUMP_SPEED_MULT
        err = ((bx - pred_x) ** 2 + (by - pred_y) ** 2) ** 0.5
        return err <= tol

    def _blob_area_ok(self, area: float) -> bool:
        # Continuity, not appearance: the blob may be ANY shape, but its
        # size can't teleport — that's what rejects an unrelated object
        # wandering through the search window.
        if not self._area_hist:
            return True
        med = float(np.median(self._area_hist))
        return BOX_TRACK_BLOB_AREA_LO * med <= area <= BOX_TRACK_BLOB_AREA_HI * med

    def _commit_position(self, frame_bgr: np.ndarray, new_x: float, new_y: float) -> None:
        """Accept a frame: move to (new_x, new_y), clear miss state, update
        the velocity EMA from the committed motion, and refresh the rolling
        appearance reference on high-confidence frames."""
        dx_c, dy_c = new_x - self.x, new_y - self.y
        self.lost = False
        self.coasting = False
        self._gate_fail_streak = 0
        self._lost_frames = 0
        alpha = BOX_TRACK_VEL_SMOOTHING
        self.vx = (1.0 - alpha) * self.vx + alpha * dx_c
        self.vy = (1.0 - alpha) * self.vy + alpha * dy_c
        self.x, self.y = new_x, new_y
        cur = self._extract_ref_sized(frame_bgr, new_x, new_y)
        if cur is not None and self._ref_patch is not None:
            sim = self._ncc(self._ref_patch, cur)
            if self._ref_rolling is not None:
                sim = max(sim, self._ncc(self._ref_rolling, cur))
            if sim >= BOX_TRACK_ROLLING_REF_MIN_SIM:
                if self._ref_rolling is None:
                    self._ref_rolling = cur.copy()
                else:
                    r = BOX_TRACK_ROLLING_REF_ALPHA
                    self._ref_rolling = (1.0 - r) * self._ref_rolling + r * cur

    def _extract_ref_sized(self, frame_bgr: np.ndarray, x: float, y: float
                           ) -> "np.ndarray | None":
        """The box's grayscale content at (x, y), downsampled to
        BOX_TRACK_REF_SIZE — the common currency of both references."""
        fh, fw = frame_bgr.shape[:2]
        bx = max(0, min(fw - 1, int(x)))
        by = max(0, min(fh - 1, int(y)))
        bw, bh = max(1, int(self.w)), max(1, int(self.h))
        patch = frame_bgr[by:by + bh, bx:bx + bw]
        if patch.size == 0:
            return None
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        return cv2.resize(gray, BOX_TRACK_REF_SIZE).astype(np.float32)

    @staticmethod
    def _ncc(a: np.ndarray, b: np.ndarray) -> float:
        a0 = a - a.mean()
        b0 = b - b.mean()
        denom = np.linalg.norm(a0) * np.linalg.norm(b0)
        return float(np.sum(a0 * b0) / denom) if denom > 1e-6 else 0.0

    def update(self, frame_bgr: np.ndarray) -> None:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, FLOW_MAX_DIM / float(max(w, h)))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = (cv2.resize(gray, (max(1, int(w * scale)), max(1, int(h * scale))),
                            interpolation=cv2.INTER_AREA) if scale < 1.0 else gray)

        # Unified relock path: covers track start, resuming after a
        # scrub/seek jump (invalidate_prev()), AND resuming after a
        # mid-track miss (point-count/appearance gate below sets
        # _pts_small = None on failure) — all three need the same
        # "don't trust the frozen position blindly" treatment, so a
        # scrub jump that moved the object well outside the box can
        # still relock via _try_reacquire() instead of only ever
        # re-seeding on whatever's now under the stale position.
        needs_relock = (self._prev_small is None or self._prev_small.shape != small.shape
                        or self._pts_small is None)
        if needs_relock:
            if self._ref_patch is not None:
                if self._try_reacquire(frame_bgr):
                    self._prime_at_current_position(frame_bgr)
                    self.coasting = False
                    self._gate_fail_streak = 0
                    self._lost_frames = 0
                    # A relock across a gap says nothing about current
                    # motion — restart the velocity estimate from rest.
                    self.vx = 0.0
                    self.vy = 0.0
                else:
                    self._register_miss(frame_bgr)
                return
            self._prime_at_current_position(frame_bgr)
            return

        new_pts, st, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_small, small, self._pts_small, None,
            winSize=BOX_TRACK_WIN_SIZE, maxLevel=BOX_TRACK_MAX_LEVEL)
        back_pts, st2, _ = cv2.calcOpticalFlowPyrLK(
            small, self._prev_small, new_pts, None,
            winSize=BOX_TRACK_WIN_SIZE, maxLevel=BOX_TRACK_MAX_LEVEL)
        fb_err = np.linalg.norm((self._pts_small - back_pts).reshape(-1, 2), axis=1)
        good = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < BOX_TRACK_FB_ERR_PX)
        self.point_count = int(good.sum())
        self._prev_small = small

        lk_ok = self.point_count >= BOX_TRACK_MIN_GOOD_POINTS
        if lk_ok:
            disp = (new_pts[good] - self._pts_small[good]).reshape(-1, 2) / scale
            dx, dy = float(np.median(disp[:, 0])), float(np.median(disp[:, 1]))
        else:
            # No usable flow this frame — a morphing object routinely kills
            # its own corner features without being gone at all. Predict
            # from velocity so the blob search still looks in the right
            # place instead of writing the frame off immediately.
            dx, dy = self.vx, self.vy
        cand_x = max(0.0, min(self.out_w - self.w, self.x + dx))
        cand_y = max(0.0, min(self.out_h - self.h, self.y + dy))

        # PRIMARY: shape-agnostic blob-centroid lock (see BOX_TRACK_BLOB_*).
        # Appearance is never consulted here — only that a coherent
        # above-background region of continuity-plausible AREA sits near
        # the prediction. An object can morph freely and this still holds.
        radius = max(self.w, self.h) * BOX_TRACK_BLOB_SEARCH_MULT / 2.0
        blob = self._measure_blob(frame_bgr, cand_x + self.w / 2.0,
                                  cand_y + self.h / 2.0, radius)
        blob_plausible = False
        if blob is not None and self._blob_area_ok(blob[2]):
            pred_cx, pred_cy = cand_x + self.w / 2.0, cand_y + self.h / 2.0
            blob_plausible = self._blob_jump_plausible(blob[0], blob[1], pred_cx, pred_cy)
        if blob_plausible:
            bcx, bcy, barea = blob
            snap = BOX_TRACK_BLOB_SNAP
            new_x = max(0.0, min(self.out_w - self.w,
                                 (1.0 - snap) * cand_x + snap * (bcx - self.w / 2.0)))
            new_y = max(0.0, min(self.out_h - self.h,
                                 (1.0 - snap) * cand_y + snap * (bcy - self.h / 2.0)))
            self._commit_position(frame_bgr, new_x, new_y)
            self._area_hist.append(barea)
            # Keep the LK points only if they were healthy AND the snap
            # didn't move the box far off them; otherwise refresh at the
            # committed position so flow stays anchored to the object.
            moved = abs(new_x - cand_x) + abs(new_y - cand_y)
            if not lk_ok or moved > 0.25 * max(self.w, self.h):
                self._seed(small, scale)
            else:
                self._pts_small = new_pts[good].reshape(-1, 1, 2)
                self._frames_since_seed += 1
                if self._frames_since_seed >= BOX_TRACK_RESEED_INTERVAL:
                    self._seed(small, scale)
            return

        if not lk_ok:
            self._register_miss(frame_bgr)
            return

        # FALLBACK (no credible blob — low-contrast object segmentation
        # can't separate from background): LK motion accepted only if the
        # dual-reference appearance gate vouches for the candidate. Point
        # count alone can't distinguish "still on the object" from
        # "confidently tracking whatever's now under the box" (e.g. right
        # after the real target was briefly occluded) — the appearance
        # check catches that. Fixed anchor OR the slowly-adapting rolling
        # reference may vouch (see BOX_TRACK_ROLLING_REF_* above).
        cur = self._extract_ref_sized(frame_bgr, cand_x, cand_y)
        if self._ref_patch is not None and cur is not None:
            sim = self._ncc(self._ref_patch, cur)
            if self._ref_rolling is not None:
                sim = max(sim, self._ncc(self._ref_rolling, cur))
        else:
            sim = 1.0  # no reference yet — don't gate
        if sim < BOX_TRACK_SIM_THRESH:
            self._register_miss(frame_bgr)
            return

        self._commit_position(frame_bgr, cand_x, cand_y)
        self._pts_small = new_pts[good].reshape(-1, 1, 2)
        self._frames_since_seed += 1
        if self._frames_since_seed >= BOX_TRACK_RESEED_INTERVAL:
            self._seed(small, scale)

    def _register_miss(self, frame_bgr: "np.ndarray | None" = None) -> None:
        # One bad frame is NOT a loss. Misses accumulate in a streak; the
        # track only goes formally lost at BOX_TRACK_LOSS_GRACE_FRAMES
        # consecutive misses. Dropping the LK points routes the next
        # update() through the relock path, which searches for the object
        # properly instead of trusting a coasted position.
        self._gate_fail_streak += 1
        self._pts_small = None
        if self._gate_fail_streak >= BOX_TRACK_LOSS_GRACE_FRAMES:
            self.lost = True
            self.coasting = False
            self._lost_frames += 1
            return
        self.coasting = True
        coast_x = max(0.0, min(self.out_w - self.w, self.x + self.vx))
        coast_y = max(0.0, min(self.out_h - self.h, self.y + self.vy))
        # Inside the grace window, prefer a LENIENT blob re-measurement
        # (same detection as the primary lock, but skipping the area-
        # continuity gate) over blind velocity extrapolation whenever one
        # is available. Coasting purely on velocity for every miss frame —
        # even one where a real detection exists but merely failed the
        # strict size-continuity check — was the direct mechanism behind
        # "drifts for a few frames, then snaps back": real position
        # information was being thrown away in favor of dead-reckoning.
        # An area-implausible detection is still usually centered on the
        # real object, so it beats a guess.
        if frame_bgr is not None:
            radius = max(self.w, self.h) * BOX_TRACK_BLOB_SEARCH_MULT / 2.0
            pred_cx, pred_cy = coast_x + self.w / 2.0, coast_y + self.h / 2.0
            blob = self._measure_blob(frame_bgr, pred_cx, pred_cy, radius)
            if blob is not None and self._blob_jump_plausible(
                    blob[0], blob[1], pred_cx, pred_cy, span=self._gate_fail_streak):
                self.x = max(0.0, min(self.out_w - self.w, blob[0] - self.w / 2.0))
                self.y = max(0.0, min(self.out_h - self.h, blob[1] - self.h / 2.0))
                return
        self.x, self.y = coast_x, coast_y

    def box_int(self) -> "tuple[int, int, int, int]":
        return int(round(self.x)), int(round(self.y)), int(self.w), int(self.h)


# Background-flow estimation (BackgroundFlowEstimator, below): a separate,
# purpose-built sparse-LK measurement of the SCENE's own on-screen motion
# (camera pan/shake/parallax), sampled from points outside the tracked
# object. Deliberately NOT reusing MotionTrailEngine's already-computed grid
# flow, even though that runs every frame anyway — its sensitivity gate
# (drops sub-threshold motion, exactly the range a slow real pan lives in)
# and respawn-on-loss behavior are tuned for a good-looking visual trail
# under user-adjustable aesthetic sliders, not a clean per-frame velocity
# measurement this needs to stay correct regardless of those settings.
BG_FLOW_POINTS = 60              # goodFeaturesToTrack seeds across the frame
BG_FLOW_RESEED_INTERVAL = 30     # frames between reseeding, keeps coverage fresh as the scene changes
BG_FLOW_FB_ERR_PX = 1.0          # forward-backward error tolerance, analysis-space px (matches BOX_TRACK_FB_ERR_PX)
BG_FLOW_MIN_POINTS = 6           # below this, no estimate this frame rather than trust a thin sample
BG_FLOW_WIN_SIZE = (15, 15)
BG_FLOW_MAX_LEVEL = 2
BG_FLOW_EXCLUDE_MARGIN_MULT = 1.5  # exclusion box around the tracked object, as a multiple of its own size


class BackgroundFlowEstimator:
    """Robust median optical-flow estimate of the background scene's own
    on-screen velocity, sampled from points outside the tracked object —
    the reference an object's raw screen-space velocity needs subtracted
    against to say whether it's genuinely moving relative to the
    background/ground, rather than just riding along with a panning or
    shaking camera. See the module comment above for why this doesn't
    reuse MotionTrailEngine."""

    def __init__(self):
        self._prev_small: "np.ndarray | None" = None
        self._pts_small: "np.ndarray | None" = None
        self._scale = 1.0
        self._frames_since_seed = 0

    def reset(self) -> None:
        self._prev_small = None
        self._pts_small = None
        self._frames_since_seed = 0

    def _exclude_mask(self, gray_small: np.ndarray,
                      exclude_xywh: "tuple[float, float, float, float] | None") -> "np.ndarray | None":
        if exclude_xywh is None:
            return None
        ex, ey, ew, eh = exclude_xywh
        cx, cy = ex + ew / 2.0, ey + eh / 2.0
        hw = ew * BG_FLOW_EXCLUDE_MARGIN_MULT / 2.0
        hh = eh * BG_FLOW_EXCLUDE_MARGIN_MULT / 2.0
        sh, sw = gray_small.shape[:2]
        x0 = max(0, int((cx - hw) * self._scale))
        y0 = max(0, int((cy - hh) * self._scale))
        x1 = min(sw, int((cx + hw) * self._scale))
        y1 = min(sh, int((cy + hh) * self._scale))
        if x1 <= x0 or y1 <= y0:
            return None
        mask = np.full((sh, sw), 255, dtype=np.uint8)
        mask[y0:y1, x0:x1] = 0
        return mask

    def _seed(self, gray_small: np.ndarray,
             exclude_xywh: "tuple[float, float, float, float] | None") -> None:
        mask = self._exclude_mask(gray_small, exclude_xywh)
        self._pts_small = cv2.goodFeaturesToTrack(
            gray_small, maxCorners=BG_FLOW_POINTS, qualityLevel=0.01,
            minDistance=10, mask=mask)
        self._frames_since_seed = 0

    def update(self, frame_bgr: np.ndarray,
              exclude_xywh: "tuple[float, float, float, float] | None"
              ) -> "tuple[float, float] | None":
        """Returns (vx, vy) background velocity in native px/frame for the
        transition into this frame, or None when there's no previous frame
        to compare against yet or too little reliable background texture to
        measure (e.g. a featureless sky filling the exclusion-free area)."""
        h, w = frame_bgr.shape[:2]
        self._scale = min(1.0, FLOW_MAX_DIM / float(max(w, h)))
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = (cv2.resize(gray, (max(1, int(w * self._scale)), max(1, int(h * self._scale))),
                            interpolation=cv2.INTER_AREA) if self._scale < 1.0 else gray)

        if (self._prev_small is None or self._prev_small.shape != small.shape
                or self._pts_small is None or len(self._pts_small) < BG_FLOW_MIN_POINTS):
            self._prev_small = small
            self._seed(small, exclude_xywh)
            return None

        new_pts, st, _ = cv2.calcOpticalFlowPyrLK(
            self._prev_small, small, self._pts_small, None,
            winSize=BG_FLOW_WIN_SIZE, maxLevel=BG_FLOW_MAX_LEVEL)
        back_pts, st2, _ = cv2.calcOpticalFlowPyrLK(
            small, self._prev_small, new_pts, None,
            winSize=BG_FLOW_WIN_SIZE, maxLevel=BG_FLOW_MAX_LEVEL)
        fb_err = np.linalg.norm((self._pts_small - back_pts).reshape(-1, 2), axis=1)
        good = (st.reshape(-1) == 1) & (st2.reshape(-1) == 1) & (fb_err < BG_FLOW_FB_ERR_PX)
        n_good = int(good.sum())

        result = None
        if n_good >= BG_FLOW_MIN_POINTS:
            disp = (new_pts[good] - self._pts_small[good]).reshape(-1, 2) / self._scale
            result = (float(np.median(disp[:, 0])), float(np.median(disp[:, 1])))

        self._prev_small = small
        self._frames_since_seed += 1
        if n_good < BG_FLOW_MIN_POINTS or self._frames_since_seed >= BG_FLOW_RESEED_INTERVAL:
            self._seed(small, exclude_xywh)
        else:
            self._pts_small = new_pts[good].reshape(-1, 1, 2)
        return result


class RollingStacker:
    """A true sliding-window mean over a fixed-size aligned crop — O(1) per
    push via a running sum, not an exponential/IIR average, so window size
    doesn't change per-frame cost and old frames drop out cleanly instead of
    lingering at decayed weight. Cropping around the tracker's live position
    each frame *is* the alignment; there's no separate registration step, so
    tracking jitter shows up as slight softening rather than a hard
    requirement this doesn't meet. Confirmed the expected noise/sqrt(N) SNR
    gain against a synthetic noisy patch before wiring this in."""

    def __init__(self, patch_w: int, patch_h: int, window: int = 10):
        self.patch_w = patch_w
        self.patch_h = patch_h
        self.window = window
        self._buf: "deque[np.ndarray]" = deque()
        self._sum = np.zeros((patch_h, patch_w, 3), dtype=np.float32)

    def push(self, patch_bgr: np.ndarray) -> np.ndarray:
        f = patch_bgr.astype(np.float32)
        self._buf.append(f)
        self._sum += f
        if len(self._buf) > max(1, self.window):
            self._sum -= self._buf.popleft()
        mean = self._sum / len(self._buf)
        return np.clip(mean, 0, 255).astype(np.uint8)

    def reset(self) -> None:
        self._buf.clear()
        self._sum[:] = 0

    def depth(self) -> int:
        return len(self._buf)


def _detail_enhance(img: np.ndarray, detail_pct: int) -> np.ndarray:
    """Black-point lift, not a symmetric contrast stretch — see
    PIP_DETAIL_MAX_BLACK_POINT above for why (highlights can't clip with
    this transform) and how the ceiling was chosen. Like the contrast
    stretch it replaced, this is a pure per-pixel intensity remap with no
    spatial frequency to get wrong, so it needs no upscale-factor
    awareness — the same setting reads the same regardless of how much
    the source patch was zoomed to fill the PIP."""
    bp = max(0, min(100, detail_pct)) / 100.0 * PIP_DETAIL_MAX_BLACK_POINT
    if bp <= 0:
        return img
    out = (img.astype(np.float32) - bp) / (255.0 - bp) * 255.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _pip_placeholder(img: np.ndarray, lost: bool) -> None:
    """Shared by every PIP kind (patch/3D model/point cloud): stamps a centered
    NO LOCK / ACQUIRING label in place, mutating img directly, for whenever
    there's no tracked patch yet to render."""
    h, w = img.shape[:2]
    label = "NO LOCK" if lost else "ACQUIRING"
    (tw_, th_), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
    cv2.putText(img, label, ((w - tw_) // 2, (h + th_) // 2),
               cv2.FONT_HERSHEY_SIMPLEX, 0.42, (140, 140, 140), 1, cv2.LINE_AA)


def _render_pip_interior(w: int, h: int, patch: "np.ndarray | None", lost: bool,
                         detail_pct: int = 0,
                         bg_remove_color: "tuple[float, float, float] | None" = None,
                         bg_remove_strength_pct: int = BG_REMOVE_STRENGTH_DEFAULT_PCT) -> np.ndarray:
    """Pure/stateless: builds a w x h BGR image of the zoomed patch (cubic
    upscale, letterboxed on PIP_BG_COLOR_BGR) or a placeholder if there's no
    patch yet. Shared by the live-preview PIP compositor and the standalone
    PIP export worker (which calls this from a background thread — kept
    free of self/Tk state so that's safe)."""
    img = np.full((h, w, 3), PIP_BG_COLOR_BGR, dtype=np.uint8)
    if patch is not None:
        ph, pw = patch.shape[:2]
        scale = min(w / pw, h / ph)
        nw, nh = max(1, int(pw * scale)), max(1, int(ph * scale))
        zoomed = cv2.resize(patch, (nw, nh), interpolation=cv2.INTER_CUBIC)
        # Background removal before detail enhance: cleans up the sky
        # first, so the black-point lift after it treats the now
        # PIP-background-colored sky consistently with the rest of the
        # dark canvas rather than fighting it.
        zoomed = _remove_background_color(zoomed, bg_remove_color, bg_remove_strength_pct)
        zoomed = _detail_enhance(zoomed, detail_pct)
        zx0, zy0 = (w - nw) // 2, (h - nh) // 2
        img[zy0:zy0 + nh, zx0:zx0 + nw] = zoomed
    else:
        _pip_placeholder(img, lost)
    return img


def _render_vectorscope(patch: "np.ndarray | None", size: int = VECTORSCOPE_SIZE) -> np.ndarray:
    """Pure/stateless, like _render_pip_interior: renders a size x size
    chrominance vectorscope of `patch`'s pixels (Cb/Cr from BGR->YCrCb,
    hue as angle, saturation as radius). Called from the main thread only
    (live rail widget), but kept side-effect-free for the same reasons the
    PIP renderer is."""
    img = np.full((size, size, 3), VECTORSCOPE_BG, dtype=np.uint8)
    cx = cy = size // 2
    radius = size // 2 - 14

    cv2.circle(img, (cx, cy), radius, VECTORSCOPE_GRID_COLOR, 1, cv2.LINE_AA)
    cv2.circle(img, (cx, cy), radius * 3 // 4, VECTORSCOPE_GRID_COLOR, 1, cv2.LINE_AA)
    cv2.line(img, (cx - radius, cy), (cx + radius, cy), VECTORSCOPE_GRID_COLOR, 1, cv2.LINE_AA)
    cv2.line(img, (cx, cy - radius), (cx, cy + radius), VECTORSCOPE_GRID_COLOR, 1, cv2.LINE_AA)

    for name, bgr in VECTORSCOPE_TARGETS_BGR.items():
        swatch = np.full((1, 1, 3), bgr, dtype=np.uint8)
        ycc = cv2.cvtColor(swatch, cv2.COLOR_BGR2YCrCb)[0, 0]
        cr, cb = int(ycc[1]) - 128, int(ycc[2]) - 128
        px = cx + int(cb / 128.0 * radius)
        py = cy - int(cr / 128.0 * radius)
        cv2.rectangle(img, (px - 4, py - 4), (px + 4, py + 4), VECTORSCOPE_TARGET_COLOR, 1, cv2.LINE_AA)
        cv2.putText(img, name, (px + 6, py + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                   VECTORSCOPE_TARGET_COLOR, 1, cv2.LINE_AA)

    if patch is not None and patch.size > 0:
        ycc = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
        cr = ycc[:, :, 1].astype(np.int32) - 128
        cb = ycc[:, :, 2].astype(np.int32) - 128
        px = cx + (cb.ravel() * radius // 128)
        py = cy - (cr.ravel() * radius // 128)
        valid = (px >= 0) & (px < size) & (py >= 0) & (py < size)
        density = np.zeros((size, size), dtype=np.float32)
        np.add.at(density, (py[valid], px[valid]), 1.0)
        density = cv2.GaussianBlur(density, (3, 3), 0)
        peak = np.percentile(density[density > 0], 95) if density.max() > 0 else 0.0
        if peak > 0:
            # Percentile, not the raw max, sets the normalization ceiling —
            # a handful of outlier pixels shouldn't wash out the trace for
            # everything else, same reason real vectorscopes clip.
            norm = np.clip(density / peak, 0.0, 1.0)
            trace = np.zeros((size, size, 3), dtype=np.uint8)
            for ch in range(3):
                trace[:, :, ch] = (norm * VECTORSCOPE_TRACE_COLOR[ch]).astype(np.uint8)
            img = cv2.add(img, trace)
    return img


def _stabilize_frame(frame: np.ndarray, center_x: float, center_y: float) -> np.ndarray:
    """Rigidly shifts the whole frame so (center_x, center_y) lands at the
    frame's own center — a single translation applied to the fully
    composited image (background + trail overlay + box outline already
    drawn on it), not a per-layer re-projection, so everything in the
    "world" pans together exactly as it did before the shift. Areas that
    move outside the original frame are filled black; that's the standard,
    expected trade-off of center-lock stabilization (there's no source
    data for what the camera never captured to begin with)."""
    h, w = frame.shape[:2]
    dx = w / 2.0 - center_x
    dy = h / 2.0 - center_y
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    return cv2.warpAffine(frame, m, (w, h), borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))


# Per-frame interpolation rate for re-slewing the stabilization anchor onto
# a reacquired target after a loss (0.45 -> ~91% of the way there within 4
# frames, ~0.13s at 30fps: fast enough to read as "quickly", still a slew
# rather than a single-frame teleport).
STABILIZE_SLEW_FACTOR = 0.45


def _slew_toward(current: "tuple[float, float] | None", target: "tuple[float, float]",
                 factor: float = STABILIZE_SLEW_FACTOR) -> "tuple[float, float]":
    """The stabilization anchor's update rule: None means no anchor yet (a
    fresh track, or one just invalidated by a jump) and snaps straight to
    target; otherwise closes `factor` of the remaining distance per call.
    Callers are responsible for NOT calling this while lost — that's what
    leaves the anchor frozen in place ("coast") instead of chasing a stale
    or absent position."""
    if current is None:
        return target
    cx, cy = current
    tx, ty = target
    return (cx + (tx - cx) * factor, cy + (ty - cy) * factor)


def _landscape_canvas_size(native_w: int, native_h: int,
                           label_w: int, label_h: int) -> "tuple[int, int]":
    """The video screen is always landscape, even from a portrait source —
    portrait frames get pillarboxed into a landscape canvas so the PIPs
    (drawn relative to the frame's own corners) land in the outer corners,
    in the black-bar margins, rather than over the narrower portrait
    content. The canvas aspect follows the display area's aspect AT LOAD
    TIME (not a fixed sideways-swap of the source dims — that made the
    canvas 16:9 regardless of the window, which then letterboxed AGAIN at
    display time, shrinking the actual video with black on all four
    sides). Clamped to [1:1, 2:1] so a degenerate window shape can't
    produce an absurd canvas, and floored at the pillarboxed content's own
    width so the content always fits. Computed once per load into
    self.width/height, which everything downstream (live view, tracking
    bounds, PIP/scope placement, the record writer) treats as the frame
    size from then on."""
    if native_h <= native_w:
        return native_w, native_h  # already landscape — used as-is
    aspect = (label_w / label_h) if (label_w > 15 and label_h > 15) else 16 / 9
    # Floor of 4:3, not 1:1 — the canvas must actually BE landscape even
    # when the display area happens to be square-ish at load time.
    aspect = min(2.0, max(4 / 3, aspect))
    canvas_h = native_w  # same content scale the sideways-swap canvas used
    content_w = max(1, int(round(native_w * (canvas_h / native_h))))
    canvas_w = max(int(round(canvas_h * aspect)), content_w)
    canvas_w += canvas_w % 2  # even width — some record codecs require it
    return canvas_w, canvas_h


def _ensure_landscape(frame: np.ndarray, canvas_w: int, canvas_h: int) -> np.ndarray:
    """Pillarboxes a portrait frame into the landscape canvas sized by
    _landscape_canvas_size() — content is scaled to fit the canvas height
    and centered with black bars left/right, NOT rotated (rotating would
    swap the source's up/down motion into left/right motion in the output,
    which is wrong). Applied in _read_frame_at(), before anything else
    (tracking, PIPs, scopes, the live view itself) ever sees a frame.
    Landscape frames pass through untouched."""
    h, w = frame.shape[:2]
    if (w, h) == (canvas_w, canvas_h):
        return frame
    scale = canvas_h / h
    new_w = max(1, int(round(w * scale)))
    resized = cv2.resize(frame, (new_w, canvas_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((canvas_h, canvas_w, frame.shape[2]), dtype=frame.dtype)
    x0 = (canvas_w - new_w) // 2
    canvas[:, x0:x0 + new_w] = resized
    return canvas


def _channel_stats(patch: np.ndarray, subtract_bg: bool
                   ) -> "dict[str, tuple[float, float]]":
    """Returns {'R': (avg, peak), 'G': (...), 'B': (...), 'Y': (...)}, each
    in 0-255 units, for a native BGR patch. subtract_bg pulls the mean of a
    COLORBAR_MARGIN_PX-thick ring just inside the patch's edge — the
    background annulus — off both the average and the peak, per channel."""
    h, w = patch.shape[:2]
    ycc = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    channels = {
        "R": patch[:, :, 2].astype(np.float32),
        "G": patch[:, :, 1].astype(np.float32),
        "B": patch[:, :, 0].astype(np.float32),
        "Y": ycc[:, :, 0].astype(np.float32),
    }
    bg = {name: 0.0 for name in channels}
    if subtract_bg:
        ring = np.ones((h, w), dtype=bool)
        m = COLORBAR_MARGIN_PX
        ring[m:h - m, m:w - m] = False  # empty slice on a small patch -> ring stays "whole box", degrades gracefully
        if ring.any():
            bg = {name: float(ch[ring].mean()) for name, ch in channels.items()}
    return {name: (max(0.0, float(ch.mean()) - bg[name]), max(0.0, float(ch.max()) - bg[name]))
            for name, ch in channels.items()}


def _render_colorbars(patch: "np.ndarray | None", subtract_bg: bool) -> np.ndarray:
    """Pure/stateless, same convention as _render_pip_interior and
    _render_vectorscope: a peak+average bar per channel (R, G, B, Y), 0-255
    scale. The filled bar is the average; the white tick is the peak."""
    w, h = COLORBAR_SIZE
    img = np.full((h, w, 3), COLORBAR_BG, dtype=np.uint8)
    plot_top, plot_bottom = 10, h - 22
    plot_h = plot_bottom - plot_top
    cv2.line(img, (4, plot_bottom), (w - 4, plot_bottom), (70, 70, 70), 1, cv2.LINE_AA)
    if patch is None or patch.size == 0:
        return img

    stats = _channel_stats(patch, subtract_bg)
    names = ["R", "G", "B", "Y"]
    n = len(names)
    bar_w = 30
    slot_w = w // n
    for i, name in enumerate(names):
        avg, peak = stats[name]
        avg = min(255.0, avg)
        peak = min(255.0, peak)
        x0 = i * slot_w + (slot_w - bar_w) // 2
        x1 = x0 + bar_w
        color = COLORBAR_CHANNEL_COLORS_BGR[name]
        avg_y = plot_bottom - int(plot_h * (avg / 255.0))
        peak_y = plot_bottom - int(plot_h * (peak / 255.0))
        cv2.rectangle(img, (x0, avg_y), (x1, plot_bottom), color, -1)
        cv2.line(img, (x0 - 2, peak_y), (x1 + 2, peak_y), (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(img, name, (x0 + bar_w // 2 - 4, h - 8),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1, cv2.LINE_AA)
    return img


# Depth field: a pseudo-depth field derived from the tracked box's own
# luminosity (Y from BGR->YCrCb), not real stereo/ToF depth — brighter
# reads as nearer by default (Invert flips that), which matches this
# tool's common case of a bright object against a darker background.
# Smoothing runs before the depth values are read so a noisy patch doesn't
# turn into a jagged mesh; Contrast is a gain around the 50% (127.5) point,
# not a black-point lift like Detail Enhance — depth has no "must never
# clip" requirement the way viewable luminosity does. Feeds the 3D mesh
# builder only.
DEPTH_MAX_BLUR_PX = 15
DEPTH_CONTRAST_DEFAULT_PCT = 100


def _depth_gray(patch: np.ndarray, blur_px: int, contrast_pct: int, invert: bool) -> np.ndarray:
    """Pure: returns a float32 0-255 depth field the same H x W as patch,
    read by the 3D mesh builder."""
    ycc = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)
    y = ycc[:, :, 0].astype(np.float32)
    if blur_px >= 3:
        k = int(blur_px) | 1  # cv2.GaussianBlur requires an odd kernel
        y = cv2.GaussianBlur(y, (k, k), 0)
    gain = max(0.1, contrast_pct / 100.0)
    y = np.clip((y - 127.5) * gain + 127.5, 0.0, 255.0)
    if invert:
        y = 255.0 - y
    return y


# 3D model: a coarse quad mesh rasterized with plain cv2 polygon fills —
# painter's-algorithm back-to-front, no z-buffer — rather than pulling in
# an OpenGL dependency for one feature. Grid resolution is small enough
# (tens of quads per side) that a per-quad Python loop stays well within a
# single redraw's frame budget.
#
# Standalone-object shell, not a terrain map: raw per-pixel luminosity is
# too noisy to use directly as mesh height — adjacent vertices can differ
# wildly, and after rotation + perspective that stretches quads into
# twisted, torn-looking shards instead of a smooth object (measured
# directly: this was the first version's failure mode). So height is
# dominated by a silhouette distance transform instead (0 at the object's
# edge, rising smoothly toward its interior — a natural dome), with
# heavily-smoothed luminosity blended in only for gentle surface variation,
# not the primary shape driver.
#
# Also, with no real back-side data (single camera view), a one-sided
# relief slab reads as a flat cutout the moment it's rotated past
# edge-on — hollow-backed and clearly fake. So this builds TWO shells
# sharing the same silhouette and colors: a front (Z = +relief) and a back
# that's the front mirrored through the object's own mid-plane (Z =
# -relief), meeting at the rim where relief -> 0. That reads as a rounded,
# solid "lens" from any angle, which is the best a single photo can
# honestly claim to estimate without multiple views.
#
# Background/sky pixels are identified either from Remove Background's own
# sample color (same distance test, reused not duplicated) or, if that
# hasn't been set up, an automatic Otsu brightness split (this tool's
# common case is a bright object against a darker/flatter surrounding
# field). Either way their quads are skipped entirely — not faded,
# absent — so the object floats standalone with no background plane.
DEPTH3D_GRID_MIN = 8
DEPTH3D_GRID_MAX = 80
DEPTH3D_GRID_DEFAULT = 44
DEPTH3D_HEIGHT_DEFAULT_PCT = 60
DEPTH3D_AUTOROTATE_DEG_PER_SEC = 6.0
DEPTH3D_BG = (8, 8, 8)
DEPTH3D_CAM_DIST = 3.2
DEPTH3D_MASK_MORPH_PX = 3


def _foreground_mask(patch: np.ndarray, bg_color: "tuple[float, float, float] | None",
                     strength_pct: int) -> np.ndarray:
    """Boolean H x W mask, True where a pixel is the object rather than
    background. With an explicit bg_color (Remove Background's sample),
    uses the same color-distance test as _remove_background_color() but a
    hard cutoff (no dither) since this drives real mesh geometry rather
    than a soft visual fade. Without one, auto-segments by Otsu threshold
    on luminosity — this tool's common case is a bright object against a
    darker/flatter surrounding field, and the tracked box normally has
    margin around the object, so whichever Otsu side is the minority of
    the box is assumed to be the object. Either way, finishes with a small
    open/close pass so single-pixel noise doesn't punch stray holes in the
    object or leave stray floating quads in the background."""
    if bg_color is not None and strength_pct > 0:
        threshold = BG_REMOVE_COLOR_THRESHOLD * (min(200, strength_pct) / 100.0)
        diff = patch.astype(np.float32) - np.array(bg_color, dtype=np.float32)
        dist = np.sqrt(np.sum(diff * diff, axis=2))
        # Cull at 0.4x the keyer's radius, not the full radius: the visual
        # keyer only FADES pixels between 0.4x and 1x (they remain partly
        # visible), so hard-culling at 1x deleted real object mid-tones —
        # at 200% strength that carved whole rings out of the object.
        mask = (dist >= threshold * 0.4).astype(np.uint8)
    else:
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        _, mask = cv2.threshold(gray, 0, 1, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        if mask.mean() > 0.5:
            mask = 1 - mask
    k = DEPTH3D_MASK_MORPH_PX
    kernel = np.ones((k, k), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask.astype(bool)


ROUNDNESS_DEFAULT_PCT = 75


def _axis_profile(mask: np.ndarray, n: float, sigma: float) -> np.ndarray:
    """Per-ROW superellipse cross-section: for each row, the silhouette's
    span [left edge, right edge] becomes the diameter of a rounded profile
    (1-|u|^n)^(1/n), u in [-1,1] across the span — a lathe-like slice.
    Edge positions are Gaussian-smoothed down the rows so slice widths vary
    smoothly instead of tracking silhouette noise. Rows with no mask get 0.
    Call with mask.T (and transpose back) for the column-wise profile."""
    mh, mw = mask.shape
    any_row = mask.any(axis=1)
    xl = np.where(any_row, mask.argmax(axis=1), 0).astype(np.float32)
    xr = np.where(any_row, mw - 1 - mask[:, ::-1].argmax(axis=1), 0).astype(np.float32)
    if sigma >= 0.5:
        xl = cv2.GaussianBlur(xl.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=sigma).ravel()
        xr = cv2.GaussianBlur(xr.reshape(-1, 1), (1, 0), sigmaX=0, sigmaY=sigma).ravel()
    cx = (xl + xr) * 0.5
    hw = np.maximum((xr - xl) * 0.5, 1.0)
    u = np.abs((np.arange(mw, dtype=np.float32)[None, :] - cx[:, None]) / hw[:, None])
    prof = np.clip(1.0 - np.clip(u, 0.0, 1.0) ** n, 0.0, 1.0) ** (1.0 / n)
    prof[~any_row] = 0.0
    return prof.astype(np.float32)


def _round_envelope(mask: np.ndarray, roundness_pct: int) -> np.ndarray:
    """Thickness envelope shared by the 3D model mesh and the point cloud's
    mirror mode. Lathe-style: every horizontal slice of the silhouette gets
    a rounded (superellipse) cross-section spanning that row's width, and
    likewise every vertical slice — the product of the two tapers smoothly
    to zero all around the rim with no flat plateau anywhere. (The previous
    distance-transform envelope measured "distance to nearest edge", which
    for a tall object saturates at half its WIDTH — the whole middle became
    one flat wall with straight conical flanks, a faceted barrel instead of
    a round body.)

    roundness_pct sets the cross-section's superellipse exponent: 100 is a
    true circular section (fully round, sphere-like), lower values flatten
    the section progressively toward a rounded-edge slab."""
    if mask.all() or not mask.any():
        # No silhouette to slice (mask uniform — e.g. Remove Background
        # off, so every pixel is "object"): whole frame at full thickness.
        return np.ones(mask.shape, dtype=np.float32)
    mh, mw = mask.shape
    r = np.clip(roundness_pct / 100.0, 0.0, 1.0)
    n = 2.0 + (1.0 - r) * 4.0  # 100% -> n=2 (circle) ... 0% -> n=6 (slabby)
    sigma_rows = max(1.0, mh * 0.03)
    sigma_cols = max(1.0, mw * 0.03)
    env_rows = _axis_profile(mask, n, sigma_rows)
    env_cols = _axis_profile(mask.T, n, sigma_cols).T
    return env_rows * env_cols


def _render_depth_3d(w: int, h: int, patch: "np.ndarray | None", lost: bool,
                     blur_px: int, contrast_pct: int, invert: bool,
                     yaw_deg: float, pitch_deg: float, height_pct: int,
                     grid_n: int, roundness_pct: int = ROUNDNESS_DEFAULT_PCT,
                     bg_color: "tuple[float, float, float] | None" = None,
                     bg_strength_pct: int = BG_REMOVE_STRENGTH_DEFAULT_PCT) -> np.ndarray:
    """Pure/stateless: renders a rotated front+back relief shell of the
    tracked object only (background culled via bg_color, the same sample
    Remove Background uses), shaded with the patch's own downsampled
    colors. yaw_deg is the live turntable angle (manual or auto-incremented
    by the caller); pitch_deg is the fixed tilt. All quads (both shells)
    are drawn farthest-to-nearest so closer geometry correctly overdraws
    what's behind it, including the far shell showing through where
    relevant as the mesh rotates."""
    img = np.full((h, w, 3), DEPTH3D_BG, dtype=np.uint8)
    if patch is None or patch.size == 0:
        _pip_placeholder(img, lost)
        return img
    grid_n = max(DEPTH3D_GRID_MIN, min(DEPTH3D_GRID_MAX, int(grid_n)))
    fg_mask = _foreground_mask(patch, bg_color, bg_strength_pct)
    ph, pw = fg_mask.shape

    # Raw per-pixel luminosity is too noisy to use directly as mesh height:
    # adjacent grid vertices could differ wildly, and after rotation +
    # perspective that stretches quads into twisted, torn-looking shards
    # rather than a smooth object. So height here is dominated by a
    # silhouette distance transform instead (0 at the object's edge,
    # rising smoothly toward its interior — a natural dome/bump shape),
    # with heavily-smoothed luminosity blended in only for gentle surface
    # variation, not the primary shape driver.
    if fg_mask.all() or not fg_mask.any():
        # Degenerate mask (no real object/background split found) — no
        # silhouette to build a dome from, so fall back to smoothed
        # luminosity alone rather than a meaningless distance transform.
        depth = _depth_gray(patch, max(blur_px, int(min(ph, pw) * 0.06)), contrast_pct, invert)
        shape_field = np.clip((depth - depth.min()) / max(1.0, depth.max() - depth.min()), 0.0, 1.0)
    else:
        # Same seam logic as the point cloud's mirror mode — see
        # _round_envelope: circular rim profile (no cusps), with the
        # Roundness setting controlling how far the curvature extends
        # toward the object's core.
        env = _round_envelope(fg_mask, roundness_pct)

        depth = _depth_gray(patch, blur_px, contrast_pct, invert)
        fg_vals = depth[fg_mask]
        dmin, dmax = (float(fg_vals.min()), float(fg_vals.max())) if fg_vals.size else (0.0, 255.0)
        lum_norm = np.clip((depth - dmin) / max(1.0, dmax - dmin), 0.0, 1.0)
        lum_smooth = cv2.GaussianBlur(lum_norm.astype(np.float32), (0, 0),
                                      sigmaX=max(3.0, min(ph, pw) * 0.05))
        # Dome-dominant blend: the rounded envelope IS the body shape
        # (these objects are round), luminosity only modulates gentle
        # surface variation on top. The 0.12 floor keeps thin extremities
        # (a flat-topped silhouette's pole rows) from collapsing into a
        # paper flange that visually detaches from the body when rotated.
        shape_field = np.clip((0.6 + 0.4 * lum_smooth)
                              * (0.12 + 0.88 * env), 0.0, 1.0)
        shape_field[~fg_mask] = 0.0

    # Crop to the object's own bounding box (plus a little padding for the
    # dome's taper to land inside it) before gridding — otherwise most of
    # grid_n x grid_n gets spent on box background that gets culled anyway,
    # leaving only a handful of cells to resolve the object's silhouette
    # and producing a jagged, low-poly-looking edge. Cropping first means
    # the full mesh resolution goes to the object itself.
    ys_obj, xs_obj = np.nonzero(fg_mask)
    if ys_obj.size > 0:
        y0b, y1b = int(ys_obj.min()), int(ys_obj.max()) + 1
        x0b, x1b = int(xs_obj.min()), int(xs_obj.max()) + 1
        pad_y = max(1, int((y1b - y0b) * 0.15))
        pad_x = max(1, int((x1b - x0b) * 0.15))
        y0b, y1b = max(0, y0b - pad_y), min(ph, y1b + pad_y)
        x0b, x1b = max(0, x0b - pad_x), min(pw, x1b + pad_x)
    else:
        y0b, y1b, x0b, x1b = 0, ph, 0, pw
    patch_crop = patch[y0b:y1b, x0b:x1b]
    shape_field_crop = shape_field[y0b:y1b, x0b:x1b]
    fg_mask_crop = fg_mask[y0b:y1b, x0b:x1b]
    crop_h, crop_w = patch_crop.shape[:2]

    # Grid cell counts follow the crop's own aspect ratio — forcing a
    # square grid_n x grid_n here (as an earlier version did) squashes any
    # non-square object into a square, warping loosely-connected/elongated
    # shapes (e.g. several blobs in a row) into something stretched and
    # unrecognizable. The longer pixel dimension gets grid_n cells; the
    # shorter gets proportionally fewer, keeping cell size roughly uniform
    # in both directions.
    if crop_w >= crop_h:
        grid_cols = grid_n
        grid_rows = max(4, int(round(grid_n * crop_h / crop_w)))
    else:
        grid_rows = grid_n
        grid_cols = max(4, int(round(grid_n * crop_w / crop_h)))

    # INTER_AREA is a decimation filter — when UPSCALING, OpenCV documents
    # it degenerating to nearest-neighbor. The object crop is often
    # smaller than the grid (a small/distant tracked object), and nearest
    # upsampling hands several adjacent grid cells identical depth/color
    # values, which render as one flat block — so raising Mesh Detail
    # subdivided the blocks without adding any detail. Interpolate by
    # direction instead: smooth cubic for the shape field and linear for
    # mask/colors when upsampling, INTER_AREA only when truly decimating.
    upsampling = grid_cols > crop_w or grid_rows > crop_h
    interp_shape = cv2.INTER_CUBIC if upsampling else cv2.INTER_AREA
    interp_lin = cv2.INTER_LINEAR if upsampling else cv2.INTER_AREA
    depth_small = np.clip(
        cv2.resize(shape_field_crop.astype(np.float32), (grid_cols, grid_rows),
                   interpolation=interp_shape), 0.0, 1.0)
    mask_small = cv2.resize(fg_mask_crop.astype(np.float32), (grid_cols, grid_rows),
                            interpolation=interp_lin)
    # Mask-weighted color average: a plain resize lets boundary cells mix
    # dark background pixels into the object's edge colors, ringing the
    # mesh with grungy off-color quads. Weighting by the mask means each
    # cell's color comes from its OBJECT pixels only (numerator and
    # denominator use the same filter, so the ratio is an exact weighted
    # mean — which is why the mask resize above shares interp_lin).
    mask_f = fg_mask_crop.astype(np.float32)
    color_num = cv2.resize(patch_crop.astype(np.float32) * mask_f[..., None],
                           (grid_cols, grid_rows), interpolation=interp_lin)
    color_small = np.clip(color_num / np.maximum(mask_small, 1e-3)[..., None],
                          0, 255).astype(np.uint8)

    # The domain half-extents mirror the same aspect ratio, so the object's
    # true proportions (not the grid's cell counts) determine its rendered
    # shape — only the longer axis reaches the full -1..1.
    if crop_w >= crop_h:
        x_half, y_half = 1.0, crop_h / crop_w
    else:
        x_half, y_half = crop_w / crop_h, 1.0
    xs = np.linspace(-x_half, x_half, grid_cols, dtype=np.float32)
    # +y_half down to -y_half, NOT ascending: grid row 0 is the TOP of the
    # image patch, and the projection is y-up (sy = h/2 - y2*scale), so an
    # ascending ramp here renders the object upside down.
    ys = np.linspace(y_half, -y_half, grid_rows, dtype=np.float32)
    gx, gy = np.meshgrid(xs, ys)
    z_scale = max(0.05, height_pct / 100.0) * 1.2
    # Thickness maps the field DIRECTLY: 0 at the silhouette rim, z_scale
    # at the core. The previous centered mapping ((field - 0.5) * 2) put
    # the rim at -z_scale while the mirrored back shell sat at +z_scale —
    # maximum separation exactly where the shells must meet — wrapping the
    # whole object in a full-height open wall that rendered as stacked
    # staircase flanges around the silhouette.
    relief = depth_small * z_scale

    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)
    cyaw, syaw = np.cos(yaw), np.sin(yaw)
    cpitch, spitch = np.cos(pitch), np.sin(pitch)
    margin = 10
    scale_screen = (min(w, h) - 2 * margin) / 2.2

    def project(gz):
        # Yaw around the vertical axis (rotates X/Z), then pitch around
        # the horizontal axis (rotates Y/Z) — standard turntable + tilt.
        x1 = gx * cyaw + gz * syaw
        z1 = -gx * syaw + gz * cyaw
        y2 = gy * cpitch - z1 * spitch
        z2 = gy * spitch + z1 * cpitch
        # Camera sits behind the mesh at -CAM_DIST looking toward +Z, so a
        # point's distance is CAM_DIST + z2 (always positive for realistic
        # z_scale/pitch ranges) — closer points (more negative z2) get a
        # larger perspective factor and project bigger, as expected.
        denom = np.clip(DEPTH3D_CAM_DIST + z2, 0.6, None)
        persp = DEPTH3D_CAM_DIST / denom
        sx_ = x1 * persp * scale_screen + w / 2.0
        sy_ = h / 2.0 - y2 * persp * scale_screen
        return sx_, sy_, z2

    # Front shell bulges toward the camera (+relief); the back shell is
    # that same relief mirrored through the object's mid-plane (-relief),
    # sharing the same silhouette and colors — there's no real back-side
    # image data, so this is the mirrored estimate the back is built from.
    sx_f, sy_f, z2_f = project(relief)
    sx_b, sy_b, z2_b = project(-relief)

    quad_mask = (mask_small[:-1, :-1] + mask_small[:-1, 1:]
                + mask_small[1:, 1:] + mask_small[1:, :-1]) * 0.25
    # 0.35, not 0.5: boundary quads now taper to near-zero thickness (the
    # field is rim-zeroed), so keeping more of them rounds the silhouette
    # off instead of leaving staircase notches — they can't form walls.
    keep = quad_mask >= 0.35
    if not keep.any():
        # Degenerate mask (e.g. an over-aggressive threshold) — fall back
        # to showing the whole grid rather than an empty PIP.
        keep = np.ones_like(keep)

    quad_z_f = (z2_f[:-1, :-1] + z2_f[:-1, 1:] + z2_f[1:, 1:] + z2_f[1:, :-1]) * 0.25
    quad_z_b = (z2_b[:-1, :-1] + z2_b[:-1, 1:] + z2_b[1:, 1:] + z2_b[1:, :-1]) * 0.25

    # Vectorized quad assembly: the earlier per-quad Python loop spent far
    # more time BUILDING the draw list than drawing it (profiled at max
    # mesh detail: ~28ms of np.array construction/loop body/color-tuple
    # building vs ~7ms of actual polygon fills), which is what pushed
    # max-detail redraws past the 30fps playback budget. All corner
    # coordinates, depths, and colors are assembled with array ops here;
    # the only remaining per-quad work is the unavoidable fill call.
    def shell_pts(sx_, sy_):
        # (n_rows, n_cols, 4, 2): each quad's corners in draw order.
        return np.stack([
            np.stack([sx_[:-1, :-1], sy_[:-1, :-1]], axis=-1),
            np.stack([sx_[:-1, 1:], sy_[:-1, 1:]], axis=-1),
            np.stack([sx_[1:, 1:], sy_[1:, 1:]], axis=-1),
            np.stack([sx_[1:, :-1], sy_[1:, :-1]], axis=-1),
        ], axis=2)

    quad_colors = color_small[:-1, :-1][keep]
    parts_pts = [shell_pts(sx_f, sy_f)[keep], shell_pts(sx_b, sy_b)[keep]]
    parts_z = [quad_z_f[keep], quad_z_b[keep]]
    parts_colors = [quad_colors, quad_colors]

    # Front-to-back wall connectors along every silhouette-boundary edge —
    # the shells only coincide exactly at relief=0, and grid discretization
    # means the boundary rarely lands exactly there, so without these the
    # two shells read as separately-rotating sheets that peel apart under
    # combined yaw+pitch, exposing the black canvas through the gap.
    # Boundary edges found by shifting `keep` one cell in each direction:
    # a kept quad whose neighbor on that side isn't kept needs a wall there.
    nb_left = np.zeros_like(keep);  nb_left[:, 1:] = keep[:, :-1]
    nb_right = np.zeros_like(keep); nb_right[:, :-1] = keep[:, 1:]
    nb_up = np.zeros_like(keep);    nb_up[1:, :] = keep[:-1, :]
    nb_down = np.zeros_like(keep);  nb_down[:-1, :] = keep[1:, :]
    for nb, (aj, ai), (bj, bi) in (
            (nb_left, (0, 0), (1, 0)),
            (nb_right, (0, 1), (1, 1)),
            (nb_up, (0, 0), (0, 1)),
            (nb_down, (1, 0), (1, 1))):
        js, is_ = np.nonzero(keep & ~nb)
        if js.size == 0:
            continue
        ja, ia = js + aj, is_ + ai
        jb, ib = js + bj, is_ + bi
        parts_pts.append(np.stack([
            np.stack([sx_f[ja, ia], sy_f[ja, ia]], axis=-1),
            np.stack([sx_f[jb, ib], sy_f[jb, ib]], axis=-1),
            np.stack([sx_b[jb, ib], sy_b[jb, ib]], axis=-1),
            np.stack([sx_b[ja, ia], sy_b[ja, ia]], axis=-1),
        ], axis=1))
        parts_z.append((z2_f[ja, ia] + z2_f[jb, ib] + z2_b[jb, ib] + z2_b[ja, ia]) * 0.25)
        parts_colors.append(color_small[js, is_])

    all_pts = np.concatenate(parts_pts).astype(np.int32)
    all_z = np.concatenate(parts_z)
    all_colors = np.concatenate(parts_colors).astype(int).tolist()
    order = np.argsort(-all_z, kind='stable')
    # Anti-aliased edges only pay off on a coarse mesh, where individual
    # quads are big enough for jaggies to show; on a dense mesh the quads
    # tile each other so AA adds nothing visible but costs ~75% more per
    # fill (measured: 29.4ms vs 16.8ms for 12.6k quads) — the difference
    # between max-detail redraws fitting the 30fps playback budget or not.
    line_type = cv2.LINE_AA if len(all_z) < 3000 else cv2.LINE_8
    for k in order:
        cv2.fillConvexPoly(img, all_pts[k], all_colors[k], lineType=line_type)
    return img


# Point cloud: same turntable/perspective camera as the 3D Model (DEPTH3D_BG,
# DEPTH3D_CAM_DIST, DEPTH3D_AUTOROTATE_DEG_PER_SEC reused directly — same
# "look" for both 3D PIPs), built from the ENHANCED PIP's displayed image,
# not the tiny native patch: the patch is upscaled + background-keyed +
# detail-enhanced through the very same helpers the bottom-right PIP's
# renderer uses, and then EVERY pixel of that displayed image becomes one
# point — color taken verbatim from that pixel, altitude (z) from that
# pixel's own luminosity. Sampling the native patch directly (the previous
# approach) collapsed to a sparse dot grid whenever the tracked box was
# small, because a 40px-wide object simply has only ~40 points per row to
# give; sampling the upscaled view instead always yields a dense,
# recognizable image relief regardless of how small the tracked object is.
# The upscale resolution is capped (POINTCLOUD_SAMPLE_MAX_RES) so the point
# count stays bounded no matter how large the PIP is drawn.
#
# At this density there are tens of thousands of points per frame, so
# _scatter_points below draws them with vectorized NumPy writes instead of a
# per-point Python loop (a cv2.circle call per point, profiled the same way
# as the mesh's fillConvexPoly loop, was nowhere near the 30fps budget at
# this density) — the only Python-level loop left is over the point's own
# footprint (at most a few dozen offsets for the largest Point Size), not
# over the point count.
POINTCLOUD_SPACING_MIN = 1
POINTCLOUD_SPACING_MAX = 20
POINTCLOUD_SPACING_DEFAULT = 1
POINTCLOUD_HEIGHT_DEFAULT_PCT = 60
POINTCLOUD_SIZE_MIN = 1
POINTCLOUD_SIZE_MAX = 6
POINTCLOUD_SIZE_DEFAULT = 2
POINTCLOUD_SAMPLE_MAX_RES = 220


def _scatter_points(img: np.ndarray, sx: np.ndarray, sy: np.ndarray,
                    colors: np.ndarray, order: np.ndarray, radius: int) -> None:
    """Paints every point as a filled disc of `radius` px, back-to-front,
    without a per-point Python loop: `order` must already list indices
    farthest-to-nearest, and each offset pass writes ALL points at once via
    NumPy fancy-index assignment — for repeated (colliding) pixel indices,
    plain assignment keeps the LAST write in interation order, so with
    points pre-sorted back-to-front the nearer point always wins the pixel,
    the same painter's-algorithm guarantee the mesh gets from drawing its
    quads back-to-front one at a time. Looping over the (small, radius-
    bounded) disc footprint instead of over every point is what keeps this
    fast at native pixel density."""
    h, w = img.shape[:2]
    px_o = np.round(sx[order]).astype(np.int32)
    py_o = np.round(sy[order]).astype(np.int32)
    colors_o = colors[order]
    if radius <= 1:
        offsets = [(0, 0)]
    else:
        offsets = [(dy, dx) for dy in range(-radius, radius + 1)
                            for dx in range(-radius, radius + 1)
                            if dy * dy + dx * dx <= radius * radius]
    for dy, dx in offsets:
        xs = px_o + dx
        ys = py_o + dy
        valid = (xs >= 0) & (xs < w) & (ys >= 0) & (ys < h)
        img[ys[valid], xs[valid]] = colors_o[valid]


def _render_point_cloud(w: int, h: int, patch: "np.ndarray | None", lost: bool,
                        blur_px: int, contrast_pct: int, invert: bool,
                        yaw_deg: float, pitch_deg: float, height_pct: int,
                        spacing_px: int, point_size: int,
                        detail_pct: int = 0,
                        brightness_pct: int = 100,
                        mirror: bool = False,
                        roundness_pct: int = ROUNDNESS_DEFAULT_PCT,
                        lum_clip_pct: int = 0,
                        bg_color: "tuple[float, float, float] | None" = None,
                        bg_strength_pct: int = BG_REMOVE_STRENGTH_DEFAULT_PCT) -> np.ndarray:
    """Pure/stateless: reproduces the ENHANCED PIP's displayed image (same
    cubic upscale + background keying + detail enhance as
    _render_pip_interior, at a resolution capped to POINTCLOUD_SAMPLE_MAX_RES)
    and lifts every pixel of it into 3D — altitude from that pixel's own
    luminosity via _depth_gray, color verbatim. When a Remove Background
    sample is active (bg_color), keyed-out background pixels are culled from
    the cloud entirely (same hard color-distance test _foreground_mask uses)
    so only the object floats; without one, the whole frame becomes the
    cloud — video pixels laid out as a height field.

    brightness_pct is a pure display gain on the point colors (altitude
    still comes from the un-gained luminosity, so brightening the view
    doesn't reshape the cloud). mirror=True renders a full symmetric object:
    the front half's points plus the same points mirrored through the
    mid-plane to estimate the back. Thickness is the luminosity height
    scaled by a smoothstepped distance-transform envelope that tapers to
    zero at the silhouette rim, so the two halves close together smoothly
    at the edges — an organic shell rather than two flat plates with an
    open seam."""
    img = np.full((h, w, 3), DEPTH3D_BG, dtype=np.uint8)
    if patch is None or patch.size == 0:
        _pip_placeholder(img, lost)
        return img
    ph, pw = patch.shape[:2]

    # Upscale to the sampling resolution — the PIP-displayed image, capped.
    scale = POINTCLOUD_SAMPLE_MAX_RES / max(ph, pw)
    sw, sh = max(2, int(round(pw * scale))), max(2, int(round(ph * scale)))
    zoomed = cv2.resize(patch, (sw, sh), interpolation=cv2.INTER_CUBIC)

    # Cull mask BEFORE keying/enhancement (on the raw upscaled pixels, hard
    # cutoff — same reasoning as _foreground_mask's explicit-sample branch:
    # this drives which points exist, not a soft visual fade).
    if bg_color is not None and bg_strength_pct > 0:
        threshold = BG_REMOVE_COLOR_THRESHOLD * (min(200, bg_strength_pct) / 100.0)
        diff = zoomed.astype(np.float32) - np.array(bg_color, dtype=np.float32)
        # 0.4x the keyer's radius — same reasoning as _foreground_mask:
        # cull only what the keyer fully wipes, not the mid-tones it merely
        # fades, or whole rings of real object pixels vanish from the cloud.
        keep_full = np.sqrt(np.sum(diff * diff, axis=2)) >= threshold * 0.4
        # Trim the outermost 1-2px of the silhouette: those pixels survive
        # the cull but the keyer has faded them mostly toward the dark PIP
        # background — face-on they're a subtle outline, but edge-on they
        # all collapse onto the mid-plane as a chunky dark seam splitting
        # the object down the middle.
        k3 = np.ones((3, 3), np.uint8)
        km = cv2.morphologyEx(keep_full.astype(np.uint8), cv2.MORPH_OPEN, k3)
        km = cv2.erode(km, k3, iterations=1)
        if km.any():  # don't let a tiny object erode away entirely
            keep_full = km.astype(bool)
    else:
        keep_full = np.ones((sh, sw), dtype=bool)

    # Same processing chain (and order) as the ENHANCED PIP's renderer, so
    # the cloud's colors are exactly what the bottom-right PIP displays.
    enhanced = _remove_background_color(zoomed, bg_color, bg_strength_pct)
    enhanced = _detail_enhance(enhanced, detail_pct)
    depth_full = _depth_gray(enhanced, blur_px, contrast_pct, invert)

    # Luminosity clip: drop particles dimmer than the cutoff (raw Y of the
    # displayed pixel — NOT the contrast/invert-shaped depth field, so the
    # slider always means actual brightness). Applied to the silhouette
    # mask BEFORE the mirror envelope is built, so the merge rim relocates
    # to the surviving bright pixels — dim fringe/banding at the mirror
    # seam is removed rather than left as detached dark particles.
    if lum_clip_pct > 0:
        lum = cv2.cvtColor(enhanced, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        clipped = keep_full & (lum >= lum_clip_pct * 255.0 / 100.0)
        if clipped.any():  # slider maxed past the whole object -> keep as-is
            keep_full = clipped

    # Spacing strides over the DISPLAYED image's pixels (1 = every pixel).
    stride = max(1, int(spacing_px))
    ys_idx = np.arange(0, sh, stride)
    xs_idx = np.arange(0, sw, stride)
    gy_idx, gx_idx = np.meshgrid(ys_idx, xs_idx, indexing='ij')

    keep = keep_full[gy_idx, gx_idx]
    if not keep.any():
        keep = np.ones_like(keep, dtype=bool)

    depth_pts = depth_full[gy_idx, gx_idx]
    color_pts = enhanced[gy_idx, gx_idx]  # the PIP pixel itself, verbatim

    if sw >= sh:
        x_half, y_half = 1.0, sh / sw
    else:
        x_half, y_half = sw / sh, 1.0
    gx = (gx_idx.astype(np.float32) / max(1, sw - 1)) * (2 * x_half) - x_half
    gy = y_half - (gy_idx.astype(np.float32) / max(1, sh - 1)) * (2 * y_half)

    kept_vals = depth_pts[keep]
    dmin, dmax = (float(kept_vals.min()), float(kept_vals.max())) if kept_vals.size else (0.0, 255.0)
    depth_norm = np.clip((depth_pts - dmin) / max(1.0, dmax - dmin), 0.0, 1.0)
    z_scale = max(0.05, height_pct / 100.0) * 1.2

    # Flatten to the kept points before projecting — mirror mode needs to
    # duplicate the point set, which is a 1D concat, not a 2D-grid op.
    gx_k = gx[keep]
    gy_k = gy[keep]
    depth_k = depth_norm[keep]
    colors_k = color_pts[keep]

    if mirror:
        # Thickness envelope — see _round_envelope: lathe-style rounded
        # sections, Roundness controlling the cross-section's flatness.
        # Computed at full sampling resolution so the rim is found at pixel
        # precision even at coarse Spacing.
        env_full = _round_envelope(keep_full, roundness_pct)
        env_2d = env_full[gy_idx, gx_idx]
        # Dome-dominant blend (same reasoning as the 3D Model's mesh):
        # the rounded envelope IS the body shape — these objects are round —
        # and luminosity only adds gentle surface variation on top, so
        # per-pixel brightness detail can't distort the seam or the form.
        # The 0.12 floor keeps thin extremities (a flat-topped silhouette's
        # pole rows) from collapsing into a paper flange that visually
        # detaches from the body when rotated.
        half_2d = np.where(keep, (0.6 + 0.4 * depth_norm)
                           * (0.12 + 0.88 * env_2d)
                           * (z_scale * 0.5), 0.0).astype(np.float32)
        half_k = half_2d[keep]
        xs_parts = [gx_k, gx_k]
        ys_parts = [gy_k, gy_k]
        zs_parts = [half_k, -half_k]
        cs_parts = [colors_k, colors_k]
        # Interior volume fill: every pixel also contributes jittered points
        # through its full local thickness (z = ±half * uniform), so the
        # body reads as one solid organic mass from ANY angle. Surface-only
        # shells (the first version) looked right face-on but hollowed out
        # edge-on: the rounded profile rises near-vertically at the rim, so
        # surface samples bunch at the extremes of the thickness range and
        # the mid-plane showed as an empty dark gap down the middle.
        # Jittered depths, not fixed layers — evenly-spaced fractions
        # rendered as visible concentric rings. Seeded, so the fill is a
        # stable part of the shape rather than per-frame shimmer during
        # rotation. Face-on this stays invisible: painter's order means the
        # nearer front-shell points overdraw the interior.
        rng_fill = np.random.default_rng(12345)
        fr = rng_fill.uniform(-1.0, 1.0, size=(3, gx_k.size)).astype(np.float32)
        for i in range(fr.shape[0]):
            xs_parts.append(gx_k)
            ys_parts.append(gy_k)
            zs_parts.append(half_k * fr[i])
            cs_parts.append(colors_k)
        # Extra fill through the rim band: perspective magnifies the thick
        # core over the thin rim (the near shell folds past it), stretching
        # an annulus thin even face-on — the band's full-depth jitter spans
        # every intermediate magnification, closing that ring solidly.
        env_k = env_2d[keep]
        band = env_k < 0.85
        if band.any():
            bx, by = gx_k[band], gy_k[band]
            bh, bc = half_k[band], colors_k[band]
            fb = rng_fill.uniform(-1.0, 1.0, size=(6, bx.size)).astype(np.float32)
            for i in range(fb.shape[0]):
                xs_parts.append(bx)
                ys_parts.append(by)
                zs_parts.append(bh * fb[i])
                cs_parts.append(bc)
        # Surface connectors — the point-cloud equivalent of the mesh's
        # quads. Where thickness jumps steeply between ADJACENT samples
        # (the poles and rim: a few image rows carry the whole 0-to-max
        # thickness transition), per-pixel points leave a true void that
        # rotation exposes as a black wedge — no amount of per-pixel
        # jitter can fill it, because no sample maps there at all. Insert
        # interpolated points along each steep neighbor pair (both shells)
        # so the surface is continuous, exactly like mesh quads span their
        # corner vertices.
        thresh = z_scale * 0.5 * 0.04
        n_seg = 8
        rng_conn = np.random.default_rng(67890)
        for sa, sb in ((np.s_[:-1, :], np.s_[1:, :]),
                       (np.s_[:, :-1], np.s_[:, 1:])):
            pair = keep[sa] & keep[sb] & (np.abs(half_2d[sa] - half_2d[sb]) > thresh)
            if not pair.any():
                continue
            ax, ay, ah = gx[sa][pair], gy[sa][pair], half_2d[sa][pair]
            bx2, by2, bh2 = gx[sb][pair], gy[sb][pair], half_2d[sb][pair]
            ac = color_pts[sa][pair].astype(np.float32)
            bc2 = color_pts[sb][pair].astype(np.float32)
            # Per-pair jittered fractions (stratified: one random offset
            # within each of n_seg equal bins) — FIXED fractions place
            # every pair's points at identical relative depths, which
            # renders as a regular dotted lattice across the steep zones.
            # Seeded separately from the fill so pair-count changes don't
            # reshuffle the fill jitter between frames.
            tj = (np.arange(n_seg, dtype=np.float32)[:, None]
                  + rng_conn.uniform(0.0, 1.0, size=(n_seg, int(pair.sum())))
                  .astype(np.float32)) / (n_seg + 1)
            for i in range(n_seg):
                t = tj[i]
                ix = ax * (1 - t) + bx2 * t
                iy = ay * (1 - t) + by2 * t
                iz = ah * (1 - t) + bh2 * t
                ic = np.clip(ac * (1 - t[:, None]) + bc2 * t[:, None],
                             0, 255).astype(np.uint8)
                for sign in (1.0, -1.0):
                    xs_parts.append(ix)
                    ys_parts.append(iy)
                    zs_parts.append(iz * sign)
                    cs_parts.append(ic)
        gx_k = np.concatenate(xs_parts)
        gy_k = np.concatenate(ys_parts)
        gz_k = np.concatenate(zs_parts)
        colors_k = np.concatenate(cs_parts)
    else:
        gz_k = (depth_k - 0.5) * z_scale

    gain = max(0.2, brightness_pct / 100.0)
    if abs(gain - 1.0) > 1e-3:
        colors_k = np.clip(colors_k.astype(np.float32) * gain, 0, 255).astype(np.uint8)

    # Ambient lift: an object whose interior pixels are near-black
    # disappears against the black canvas — the body then reads as a hollow
    # dark hole ringed by its brighter rim. Remap every point's brightness
    # from 0..255 to AMBIENT..255 (monotonic, hue-preserving — like ambient
    # light on a solid object): dark pixels become dim-but-visible gray,
    # bright pixels keep their exact video color, and the cloud always
    # reads as one solid organic mass from every angle.
    AMBIENT = 60.0
    v = colors_k.max(axis=-1).astype(np.float32)
    target_v = AMBIENT + v * ((255.0 - AMBIENT) / 255.0)
    scale = target_v / np.maximum(v, 1.0)
    cf = colors_k.astype(np.float32) * scale[..., None]
    cf[v <= 0] = AMBIENT  # pure black has no hue to scale — neutral gray
    colors_k = np.clip(cf, 0, 255).astype(np.uint8)

    yaw = np.radians(yaw_deg)
    pitch = np.radians(pitch_deg)
    cyaw, syaw = np.cos(yaw), np.sin(yaw)
    cpitch, spitch = np.cos(pitch), np.sin(pitch)
    margin = 10
    scale_screen = (min(w, h) - 2 * margin) / 2.2

    x1 = gx_k * cyaw + gz_k * syaw
    z1 = -gx_k * syaw + gz_k * cyaw
    y2 = gy_k * cpitch - z1 * spitch
    z2 = gy_k * spitch + z1 * cpitch
    denom = np.clip(DEPTH3D_CAM_DIST + z2, 0.6, None)
    persp = DEPTH3D_CAM_DIST / denom
    sx_k = x1 * persp * scale_screen + w / 2.0
    sy_k = h / 2.0 - y2 * persp * scale_screen

    order = np.argsort(-z2, kind='stable')  # farthest (largest z2) first
    radius = max(1, int(point_size))
    _scatter_points(img, sx_k, sy_k, colors_k, order, radius)
    return img


# Analysis panels (Light Curve / Kinematics / Size-Orientation): per-frame
# measurements of the tracked object, collected whenever tracking has lock
# and plotted as small time-series strips in the right rail. Samples are
# keyed by frame index so scrubbing back over the same frames overwrites
# rather than duplicates; plots and the flicker FFT read the longest run of
# CONSECUTIVE frames ending at the newest sample, since a gap from a scrub
# jump would corrupt both the time axis and the FFT's sample spacing.
ANALYSIS_PLOT_W = 260
ANALYSIS_PLOT_H = 160
ANALYSIS_PLOT_SUPERSAMPLE = 3
ANALYSIS_PLOT_BG = (0, 0, 0)
# Shared two-series palette for Light Curve / Kinematics / Size-Orientation:
# green for the primary series (mean/speed/major), light blue for the
# secondary (peak/minor) — pt.GREEN (#22c55e) and pt.CYAN (#22d3ee) in BGR,
# matching the app's own theme rather than a plot-library default.
ANALYSIS_PLOT_GREEN = (94, 197, 34)
ANALYSIS_PLOT_LIGHT_BLUE = (238, 211, 34)
# Fixed y-axis for both Light Curve panels (native and enhanced): luminosity
# is already a stable 0-255 unit, and autoscaling it made the same physical
# swing look wildly different panel to panel and moment to moment — locking
# the axis makes brightness changes visually comparable across the whole
# track instead of every quiet stretch autoscaling into a loud one.
LIGHTCURVE_Y_RANGE = (50.0, 255.0)
ANALYSIS_MAX_PLOT_SAMPLES = 300
ANALYSIS_MAX_SAMPLES = 20000
RECORD_GRAPHS_HEIGHT_FRACTION = 0.22
RECORD_GRAPHS_MIN_HEIGHT = 160
RECORD_GRAPHS_MAX_HEIGHT = 360
RECORD_GRAPHS_ASPECT = 1.7  # width = height * this
RECORD_GRAPHS_MARGIN = 10
RECORD_GRAPHS_GAP = 14

# Each overlay graph is independently draggable/resizable on the video.
# Geometry is stored per panel as FRACTIONS of the frame size rather than
# pixels, so a layout arranged on a 1080p clip lands in the same relative
# place when the same panel is drawn onto a 4K one — and, more importantly,
# so what you arrange in the preview is exactly what Record Clip burns in.
GRAPH_KEYS = ("lc", "lce", "kin", "so", "bgrel")
GRAPH_MIN_W = 140           # below this the axis labels/legend stop fitting
GRAPH_MIN_H = 90
GRAPH_HANDLE_DISP_PX = 16   # resize grip, sized in SCREEN px (see _graph_hit_test)
# Supersampling is what makes the plots look anti-aliased, but it costs
# (w*ss)*(h*ss) of drawing per graph per frame. Holding the supersampled
# width near-constant keeps a user-enlarged panel from quietly turning into
# a per-frame performance cliff; ss affects only smoothing, never layout,
# since _render_series_plot expresses every offset in units of ss.
GRAPH_SUPERSAMPLE_TARGET_W = 1400
# Text/padding grow with the panel, but far more slowly than the panel does
# — a 3x-larger graph with 3x-larger type would just be the same cramped
# chart again, while type that never grows gets lost on a big panel.
GRAPH_TEXT_SCALE_MAX = 2.2
GRAPH_CHROME_BGR = (120, 140, 160)
GRAPH_CHROME_ACTIVE_BGR = (34, 211, 238)


def _analysis_tail_run(samples: "dict[int, dict]", limit: int,
                       breaks: "set[int]" = frozenset()) -> "list[dict]":
    """Frame-by-frame span ending at the newest sample, oldest first,
    capped at `limit` entries. A frame with no recorded sample (tracking
    was lost/coasting that frame — see _record_analysis_sample) holds the
    last known values instead of ending the span, so the graphs pause
    through a loss and resume rather than either jumping straight from the
    pre-loss value to the post-loss one, or — the previous behavior, a
    plain "consecutive keys" walk — discarding all pre-loss history the
    instant tracking resumes (reported directly as the curve "resetting").

    `breaks` marks scrub/seek landing frames (see
    VideoAnalyzerApp._advance_tracking): those ARE genuine discontinuities
    in time, not a paused track, so the span stops there instead of
    bridging across it."""
    if not samples:
        return []
    idxs = sorted(samples)
    newest = idxs[-1]
    floor = idxs[0]
    for b in breaks:
        if idxs[0] <= b <= newest and b > floor:
            floor = b
    # Bounded to `limit` frame slots so a long-running track doesn't turn
    # this into an O(track length) walk every single frame — held values
    # only need to reach as far back as the visible window does anyway.
    start = max(floor, newest - limit + 1)
    run = []
    last = None
    for i in range(start, newest + 1):
        if i in samples:
            last = samples[i]
        if last is not None:
            run.append(last)
    return run


def _render_series_plot(w: int, h: int, series: "list[list[float]]",
                        colors: "list[tuple[int, int, int]]",
                        title: str = "", labels: "list[str] | None" = None,
                        x_range_label: "tuple[str, str] | None" = None,
                        supersample: int = ANALYSIS_PLOT_SUPERSAMPLE,
                        text_scale: float = 1.0,
                        y_range: "tuple[float, float] | None" = None) -> np.ndarray:
    """Time-series strip chart: all series share one autoscaled y-axis
    (every panel plots quantities in the same unit), newest sample at the
    right edge, with gridlines, a title, a legend, and optional start/end
    time labels. Rendered at `supersample`x the target size then downscaled
    with INTER_AREA — a plain 1px cv2.polyline at the small native size
    reads jagged/low-detail; drawing several times larger first and
    filtering down gives properly anti-aliased lines and crisp text at any
    target size, which is what makes this usable both as the small
    right-rail preview and the much larger strip composited onto recorded
    video.

    `text_scale` grows the type and the padding that reserves room for it,
    for callers drawing at well above the baseline size. Every offset below
    is in units of `ss`, and the whole canvas is divided by `ss` on the way
    out, so `supersample` changes only edge quality — layout and final text
    size are identical at any ss.

    `y_range` fixes the y-axis to an explicit (min, max) instead of
    autoscaling to the current data — for a quantity with a known, stable
    unit range (e.g. 0-255 luminosity) a fixed axis makes the SAME visual
    swing mean the same thing frame to frame and panel to panel, instead of
    a quiet stretch autoscaling into a visually loud one. Series values are
    clipped to the plot area so an out-of-range sample still reads as
    pinned against the edge rather than escaping the frame."""
    ss = max(1, int(supersample))
    ts = max(0.1, float(text_scale))
    u = ss * ts  # one "layout unit": scales with both supersampling and type size
    thick = max(1, int(round(u)) - 1)
    W, H = w * ss, h * ss
    img = np.full((H, W, 3), ANALYSIS_PLOT_BG, dtype=np.uint8)
    cv2.rectangle(img, (0, 0), (W - 1, H - 1), (45, 55, 72), max(1, ss // 2))

    # Padding is clamped to a fraction of the canvas so that a caller asking
    # for large text on a small panel loses plot area gracefully instead of
    # producing negative dimensions.
    pad_l = min(int(30 * u), W // 3)
    pad_r = min(int(8 * u), W // 8)
    # Title clearance needs real headroom, not just enough for the glyphs
    # themselves: a fixed y_range (see y_range above) routinely pins a
    # series right at vmax, so the top gridline/data line sits at exactly
    # pad_t — with too little gap that line runs right through the title
    # text instead of under it.
    pad_t = min(int((28 if title else 8) * u), H // 3)
    pad_b = min(int((18 if x_range_label else 8) * u), H // 4)
    plot_w = max(1, W - pad_l - pad_r)
    plot_h = max(1, H - pad_t - pad_b)

    if title:
        cv2.putText(img, title, (int(8 * u), int(15 * u)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38 * u, (203, 213, 225), thick, cv2.LINE_AA)

    def _down(image: np.ndarray) -> np.ndarray:
        return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA) if ss > 1 else image

    allv = [v for s in series for v in s]
    if len(allv) < 4:
        cv2.putText(img, "collecting...", (pad_l, pad_t + plot_h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42 * u, (100, 116, 139),
                    thick, cv2.LINE_AA)
        return _down(img)
    if y_range is not None:
        vmin, vmax = y_range
        if vmax - vmin < 1e-6:
            vmax = vmin + 1.0
    else:
        vmin, vmax = min(allv), max(allv)
        if vmax - vmin < 1e-6:
            vmax = vmin + 1.0

    # Gridlines at 0/50/100% with y-axis value labels — the previous
    # version only printed min/max in the corners with no reference lines
    # in between, which made it hard to read intermediate values at a
    # glance.
    for frac in (0.0, 0.5, 1.0):
        gy = pad_t + int(plot_h * (1.0 - frac))
        cv2.line(img, (pad_l, gy), (pad_l + plot_w, gy), (35, 43, 58),
                 max(1, ss // 2), cv2.LINE_AA)
        val = vmin + frac * (vmax - vmin)
        cv2.putText(img, f"{val:.0f}", (int(2 * u), gy + (int(4 * u) if frac < 1.0 else 0)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32 * u, (148, 163, 184),
                    thick, cv2.LINE_AA)

    for s, col in zip(series, colors):
        if len(s) < 2:
            continue
        xs = pad_l + (np.arange(len(s)) / (len(s) - 1)) * plot_w
        ys = (pad_t + plot_h) - (np.asarray(s, dtype=np.float32) - vmin) / (vmax - vmin) * plot_h
        ys = np.clip(ys, pad_t, pad_t + plot_h)
        pts = np.column_stack([xs, ys]).astype(np.int32)
        cv2.polylines(img, [pts], False, col, thick, cv2.LINE_AA)

    if labels:
        for i, (lab, col) in enumerate(zip(labels, colors)):
            ly = pad_t + int(10 * u) + i * int(13 * u)
            (tw_, _), _ = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.3 * u, thick)
            sx = W - pad_r - tw_ - int(14 * u)
            cv2.line(img, (sx, ly - int(3 * u)), (sx + int(10 * u), ly - int(3 * u)), col,
                     max(1, int(round(u))), cv2.LINE_AA)
            cv2.putText(img, lab, (sx + int(14 * u), ly), cv2.FONT_HERSHEY_SIMPLEX,
                        0.3 * u, (203, 213, 225), thick, cv2.LINE_AA)

    if x_range_label:
        t0, t1 = x_range_label
        cv2.putText(img, t0, (pad_l, H - int(3 * u)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3 * u, (100, 116, 139), thick, cv2.LINE_AA)
        (tw_, _), _ = cv2.getTextSize(t1, cv2.FONT_HERSHEY_SIMPLEX, 0.3 * u, thick)
        cv2.putText(img, t1, (W - pad_r - tw_, H - int(3 * u)), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3 * u, (100, 116, 139), thick, cv2.LINE_AA)

    return _down(img)


def _dominant_flicker_hz(vals: "list[float]", fps: float) -> "float | None":
    """Detrended, Hann-windowed FFT of the brightness series; returns the
    dominant periodic frequency, or None when no peak stands far enough
    above the noise floor to call it periodic. Frequencies below 0.3 Hz are
    ignored — that's residual trend/tracking drift, not flicker."""
    n = len(vals)
    if n < 32 or fps <= 0:
        return None
    v = np.asarray(vals, dtype=np.float32)
    k = (max(5, n // 8)) | 1
    trend = np.convolve(v, np.ones(k, np.float32) / k, mode='same')
    d = (v - trend) * np.hanning(n).astype(np.float32)
    power = np.abs(np.fft.rfft(d)) ** 2
    freqs = np.fft.rfftfreq(n, 1.0 / fps)
    valid = freqs >= 0.3
    if not valid.any():
        return None
    p, f = power[valid], freqs[valid]
    pk = int(np.argmax(p))
    # 25x median, not lower: for pure noise the tallest of ~n/2 exponential
    # bins already reaches ~7-10x the median by chance, so a lower bar
    # false-positives on steady sources. A real strobe concentrates most of
    # the signal's variance into one bin and clears this by a wide margin.
    if p[pk] < 25.0 * max(float(np.median(p)), 1e-9):
        return None
    return float(f[pk])


# OpenCV's built-in VideoCapture/VideoWriter hardware-acceleration hooks
# were tried here and measured WORSE on this machine: D3D11 decode of 4K
# was slower than software (the GPU->CPU frame readback costs more than
# the decode saves), and the writer's acceleration request silently fell
# back to software. GPU encode is done properly instead by piping frames
# straight into the external ffmpeg's NVENC encoder below — the same
# encoder clean_video() already uses successfully for final outputs.
_CREATE_NO_WINDOW = 0x08000000 if sys.platform == "win32" else 0
_nvenc_ok: "bool | None" = None


def _nvenc_available() -> bool:
    """One-time probe (cached): encodes a tiny synthetic clip with
    h264_nvenc through the bundled ffmpeg. Driver/GPU/build problems all
    surface here instead of mid-recording."""
    global _nvenc_ok
    if _nvenc_ok is None:
        ffmpeg = find_ffmpeg()
        if not ffmpeg:
            _nvenc_ok = False
        else:
            try:
                r = subprocess.run(
                    [ffmpeg, "-hide_banner", "-v", "error",
                     "-f", "lavfi", "-i", "color=black:size=256x256:rate=30:duration=0.1",
                     "-c:v", "h264_nvenc", "-f", "null", "-"],
                    capture_output=True, timeout=20, creationflags=_CREATE_NO_WINDOW)
                _nvenc_ok = r.returncode == 0
            except Exception:
                _nvenc_ok = False
    return _nvenc_ok


class _NvencPipeWriter:
    """cv2.VideoWriter-compatible (isOpened/write/release) writer that
    pipes raw BGR frames into an ffmpeg process encoding with h264_nvenc —
    the encode itself runs on the GPU in a separate process, so the UI
    thread's per-frame cost is just a pipe write instead of a full
    software encode stealing frame budget during recording."""

    def __init__(self, path: Path, fps: float, size: "tuple[int, int]", ffmpeg_exe: str):
        w, h = size
        cmd = [ffmpeg_exe, "-hide_banner", "-v", "error", "-y",
               "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", f"{max(fps, 1.0):.6f}", "-i", "pipe:0",
               # cq 19 keeps the intermediate near-lossless so the final
               # clean_video() re-encode isn't stacking visible loss.
               "-c:v", "h264_nvenc", "-preset", "p4", "-cq", "19",
               # h264 needs even dimensions; pad up rather than fail on
               # an odd-sized source canvas.
               "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
               "-pix_fmt", "yuv420p", str(path)]
        self._proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                      stdout=subprocess.DEVNULL,
                                      stderr=subprocess.DEVNULL,
                                      creationflags=_CREATE_NO_WINDOW)
        self._ok = True

    def isOpened(self) -> bool:
        return self._ok and self._proc.poll() is None

    def write(self, frame: np.ndarray) -> None:
        if not self.isOpened():
            return
        try:
            self._proc.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError):
            self._ok = False

    def release(self) -> None:
        try:
            if self._proc.stdin is not None:
                self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self._proc.kill()


def _open_record_writer(path: Path, fps: float, size: "tuple[int, int]"):
    """GPU (NVENC pipe) writer when available, else the plain mp4v
    software writer this app always used. Downstream flow is identical
    either way: the intermediate lands in *_rawtmp.mp4 and
    _stop_record_clip finalizes it through clean_video()."""
    if _nvenc_available():
        ffmpeg = find_ffmpeg()
        if ffmpeg:
            try:
                writer = _NvencPipeWriter(path, fps, size, ffmpeg)
                if writer.isOpened():
                    return writer
            except Exception:
                pass
    return cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)


def _fmt_time(sec: float) -> str:
    sec = max(0.0, sec)
    m, s = divmod(sec, 60)
    return f"{int(m):02d}:{s:05.2f}"


def _reveal_in_folder(path: Path) -> None:
    try:
        if sys.platform == "win32":
            import os
            os.startfile(path.parent)  # type: ignore[attr-defined]
        else:
            import subprocess
            subprocess.Popen(["xdg-open", str(path.parent)])
    except Exception:
        pass


class VideoAnalyzerApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PODS — Video Analyzer")
        self.root.configure(bg=pt.BG)
        self.root.geometry("1360x860")
        self.root.minsize(980, 640)

        self.cap: "cv2.VideoCapture | None" = None
        self.video_path: "Path | None" = None
        self.fps = 30.0
        self.frame_count = 1
        self.width = 0
        self.height = 0
        self.frame_idx = -1
        self._cap_pos = 0
        self._frame_cache: "OrderedDict[int, np.ndarray]" = OrderedDict()
        self._current_frame_bgr: "np.ndarray | None" = None
        self._photo = None

        self.playing = False
        self.play_dir = 1
        self._play_after_id = None
        self._updating_scrub = False

        # Interactive clip recording — captures the exact composited frame
        # (trail overlay + PIPs + box outline, at native source resolution)
        # every time _advance() actually moves to a new frame, so it
        # follows playback/scrubbing directly rather than running a
        # separate offline pass like EXPORT PIP VIDEO does.
        self._recording = False
        self._record_writer: "cv2.VideoWriter | _NvencPipeWriter | None" = None
        self._record_path: "Path | None" = None
        self._record_tmp_path: "Path | None" = None
        # Snapshotted from self.fps when recording starts, not read fresh at
        # finalize time — self.fps would already belong to a DIFFERENT video
        # if the user opens a new file while this recording's finalize is
        # still running in its background thread.
        self._record_fps = 0.0
        self._record_frame_count = 0
        self._last_composited_frame: "np.ndarray | None" = None

        self.engine = MotionTrailEngine()

        self.overlay_var = tk.BooleanVar(value=False)
        self.density_var = tk.IntVar(value=self.engine.density_pct)
        self.decay_var = tk.IntVar(value=self.engine.decay_ms)
        self.opacity_var = tk.IntVar(value=self.engine.opacity_pct)
        self.burnout_var = tk.BooleanVar(value=self.engine.burnout)
        self.sensitivity_var = tk.IntVar(value=self.engine.sensitivity_pct)

        # Object enhancement (drag-select track + rolling-average stack).
        self.track_box: "BoxTracker | None" = None
        self.stacker: "RollingStacker | None" = None
        self._track_start_frame_idx: "int | None" = None
        self._track_start_box: "tuple[int, int, int, int] | None" = None
        # Frame-bridging (see TRACK_BRIDGE_MAX_FRAMES / _try_bridge_coast_gap):
        # frame_idx -> (x, y, effective_lost) for any frame whose displayed
        # position was resolved via a lookahead peek rather than taken raw
        # from track_box — either interpolated across a bridged gap, or (if
        # bridging couldn't resolve it) its own original raw position, in
        # both cases marking that frame as already update()-processed so
        # normal playback doesn't feed it through the tracker a second time.
        self._track_pos_override: "dict[int, tuple[float, float, bool]]" = {}
        # (frame_idx, x, y) of the most recent CONFIRMED (non-coasting,
        # non-lost) lock — the anchor a bridge interpolates FROM.
        self._track_last_confirmed: "tuple[int, float, float] | None" = None
        # Velocity AT that anchor, paired with it rather than re-read from
        # track_box.vx/vy at plausibility-check time: a bridge's own peek
        # loop calls update() speculatively, which can reset vx/vy (e.g. on
        # a reacquire success later rejected as implausible) — reading live
        # velocity would silently compare against a value contaminated by
        # the bridge's own prior, discarded attempt within the same gap.
        self._track_last_confirmed_vel: "tuple[float, float]" = (0.0, 0.0)
        # Consecutive frames the track has read effectively-lost during
        # PLAYBACK (see TRACK_AUTO_PAUSE_LOST_FRAMES) — once it crosses the
        # threshold, playback auto-pauses so the user can drag/redraw the
        # box back onto the object instead of it coasting further away
        # unattended.
        self._track_lost_streak = 0
        # Scene-motion reference for the OBJECT vs BACKGROUND graph — see
        # BackgroundFlowEstimator. _last_bg_vel is the most recent (vx, vy)
        # native px/frame estimate (or None when unavailable), read by
        # _record_analysis_sample() right after _advance_tracking computes it.
        self._bg_flow = BackgroundFlowEstimator()
        self._last_bg_vel: "tuple[float, float] | None" = None
        self._last_enhanced_patch: "np.ndarray | None" = None
        self._last_native_patch: "np.ndarray | None" = None
        self._draw_mode = False
        # Set from the button's own <ButtonPress-1> (see _on_draw_btn_press)
        # since tk.Button's `command` callback never receives the click
        # event/modifier state itself. Consumed (reset to False) the moment
        # _toggle_draw_mode reads it, so it can never leak into some later,
        # unrelated call to _toggle_draw_mode from anywhere else.
        self._draw_box_keep_history = False
        self._drag_start_disp: "tuple[int, int] | None" = None
        self._drag_cur_disp: "tuple[int, int] | None" = None
        self._blit_transform: "tuple[float, int, int, int, int] | None" = None
        self.enhance_var = tk.BooleanVar(value=True)
        self.stack_window_var = tk.IntVar(value=10)
        self.pip_size_var = tk.IntVar(value=PIP_SIZE_DEFAULT_PCT)
        self.pip_detail_var = tk.IntVar(value=50)
        self.stabilize_var = tk.BooleanVar(value=False)
        # The stabilization anchor: frozen (untouched) while tracking is
        # lost so the view coasts instead of snapping back to native, then
        # re-slewed onto the target once reacquired. None means "no anchor"
        # (fresh track, or invalidated by a jump) -> next lock snaps to it
        # immediately rather than slewing from a stale position.
        self._stab_center: "tuple[float, float] | None" = None
        self.colorbar_subtract_var = tk.BooleanVar(value=False)
        self._colorbar_readout_var = tk.StringVar(value="—")
        # When on, the vectorscope + color bars are also composited onto
        # the bottom of the actual video frame (not just the rail widgets),
        # so Record Clip and the live preview both show them.
        self.record_scopes_var = tk.BooleanVar(value=False)
        # Per-graph overlay geometry as (x, y, w, h) fractions of the frame.
        # A key is absent until that graph is first dragged/resized, which is
        # what lets an untouched panel keep following the automatic
        # centered-row layout instead of freezing wherever it first appeared.
        self._graph_geom: "dict[str, tuple[float, float, float, float]]" = {}
        # Draw order, last on top. Grabbing a graph raises it, so overlapping
        # panels can be separated by dragging the one you can see.
        self._graph_z: "list[str]" = list(GRAPH_KEYS)
        self._graph_drag: "dict | None" = None
        self._graph_cursor = ''  # last cursor applied to video_label for ANY video-overlay hover (graphs, track box)
        # Manual drift correction: drag the track box while paused to
        # reposition it (see _track_box_hit_test / _reanchor_track_box).
        self._track_drag: "dict | None" = None
        # Remove Background: independent of the tracking box — a fixed-size
        # draggable sample region for keying the sky/background color out
        # of the enhanced PIP. Box position is in native frame coordinates;
        # the sampled color refreshes every frame while the mode is on.
        self.remove_bg_var = tk.BooleanVar(value=False)
        self.remove_bg_strength_var = tk.IntVar(value=BG_REMOVE_STRENGTH_DEFAULT_PCT)
        self._bg_sample_box: "tuple[int, int] | None" = None  # (x, y) top-left, native coords
        self._bg_sample_color: "tuple[float, float, float] | None" = None
        self._bg_drag_active = False
        self._track_status_var = tk.StringVar(value="no object selected")
        self._pip_exporting = False

        # Depth field controls (Smoothing/Contrast/Invert), shown in the
        # 3D Model panel — top-right PIP, controlled entirely from the
        # right rail (no left-rail controls).
        self.depth_smooth_var = tk.IntVar(value=3)
        self.depth_contrast_var = tk.IntVar(value=DEPTH_CONTRAST_DEFAULT_PCT)
        self.depth_invert_var = tk.BooleanVar(value=False)

        # 3D model: a live relief mesh built from the same depth data —
        # top-left PIP. Auto-rotate free-runs off the wall clock (via
        # _pip_animate's self-rescheduling loop) so the turntable keeps
        # turning even while the video is paused; the Rotation slider only
        # takes effect when auto-rotate is off.
        self.depth3d_var = tk.BooleanVar(value=False)
        self.depth3d_height_var = tk.IntVar(value=DEPTH3D_HEIGHT_DEFAULT_PCT)
        self.depth3d_round_var = tk.IntVar(value=ROUNDNESS_DEFAULT_PCT)
        self.depth3d_detail_var = tk.IntVar(value=DEPTH3D_GRID_DEFAULT)
        self.depth3d_tilt_var = tk.IntVar(value=20)
        self.depth3d_rotation_var = tk.IntVar(value=0)
        self.depth3d_autorotate_var = tk.BooleanVar(value=False)
        self._depth3d_auto_angle = 0.0
        self._depth3d_last_time = time.time()

        # Point cloud: top-right PIP, reads the ENHANCED patch (same source
        # as 3D Model) but scatters one point per sampled pixel instead of
        # a solid shell — its own independent Smoothing/Contrast/Invert so
        # it can be tuned separately from the 3D Model's mesh. Auto-rotate
        # free-runs the same way (see _pip_animate).
        self.pointcloud_var = tk.BooleanVar(value=False)
        self.pc_smooth_var = tk.IntVar(value=3)
        self.pc_contrast_var = tk.IntVar(value=DEPTH_CONTRAST_DEFAULT_PCT)
        self.pc_invert_var = tk.BooleanVar(value=False)
        self.pc_height_var = tk.IntVar(value=POINTCLOUD_HEIGHT_DEFAULT_PCT)
        self.pc_spacing_var = tk.IntVar(value=POINTCLOUD_SPACING_DEFAULT)
        self.pc_size_var = tk.IntVar(value=POINTCLOUD_SIZE_DEFAULT)
        self.pc_brightness_var = tk.IntVar(value=100)
        self.pc_mirror_var = tk.BooleanVar(value=False)
        self.pc_round_var = tk.IntVar(value=ROUNDNESS_DEFAULT_PCT)
        self.pc_lumclip_var = tk.IntVar(value=0)

        # Analysis samples: per-frame measurements of the tracked object
        # (see the module-level ANALYSIS_* comment). Keyed by frame index.
        self._analysis_samples: "dict[int, dict]" = {}
        # Frame indices where a scrub/seek jump landed — the ONLY points
        # where the analysis graphs should hard-break rather than bridge a
        # gap (see _analysis_tail_run). A brief tracking loss during normal
        # playback also leaves a gap in _analysis_samples (no sample gets
        # recorded while lost), but that gap is NOT a break: the curve
        # should pause through it and resume, not discard everything
        # before it.
        self._analysis_run_breaks: "set[int]" = set()
        self._flicker_var = tk.StringVar(value="flicker: —")
        self._kin_var = tk.StringVar(value="—")
        self._sizeor_var = tk.StringVar(value="—")
        self._bgrel_var = tk.StringVar(value="—")
        self.record_lightcurve_var = tk.BooleanVar(value=False)
        self.record_lightcurve_enh_var = tk.BooleanVar(value=False)
        self.record_kinematics_var = tk.BooleanVar(value=False)
        self.record_sizeor_var = tk.BooleanVar(value=False)
        self.record_bgrel_var = tk.BooleanVar(value=False)
        self.pc_tilt_var = tk.IntVar(value=20)
        self.pc_rotation_var = tk.IntVar(value=0)
        self.pc_autorotate_var = tk.BooleanVar(value=False)
        self._pc_auto_angle = 0.0
        self._pc_last_time = time.time()
        self._closing = False

        self._path_var = tk.StringVar(value="(no video loaded)")
        self._info_var = tk.StringVar(value="—")
        self._time_var = tk.StringVar(value="Frame 0/0   00:00.00 / 00:00.00")
        self._status_var = tk.StringVar(value="Open a video to begin.")
        self._scrub_var = tk.IntVar(value=0)

        self._build()
        self.root.bind_all('<space>', self._on_space)
        self.root.bind_all('<Left>', self._on_left)
        self.root.bind_all('<Right>', self._on_right)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self._pip_animate()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------
    def _build(self) -> None:
        top = tk.Frame(self.root, bg=pt.BG, pady=3)
        top.pack(fill='x', padx=8)
        tk.Label(top, text="\U0001f39e VIDEO ANALYZER", font=pt.FT, fg=pt.CYAN,
                 bg=pt.BG).pack(side='left')
        tk.Label(top, textvariable=self._status_var, font=pt.FS, fg=pt.TXT,
                 bg=pt.BG).pack(side='right', padx=8)

        main = tk.Frame(self.root, bg=pt.BG)
        main.pack(fill='both', expand=True)
        main.columnconfigure(0, weight=0, minsize=300)
        main.columnconfigure(1, weight=1)
        main.columnconfigure(2, weight=0, minsize=300)
        main.rowconfigure(0, weight=1)

        left_outer = tk.Frame(main, bg=pt.BG, width=300)
        left_outer.grid(row=0, column=0, sticky='ns')
        left_outer.grid_propagate(False)
        canvas = tk.Canvas(left_outer, bg=pt.BG, highlightthickness=0, width=300)
        vsb = tk.Scrollbar(left_outer, orient='vertical', command=canvas.yview)
        left = tk.Frame(canvas, bg=pt.BG)
        left.bind('<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=left, anchor='nw', width=286)
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side='left', fill='both', expand=True)
        vsb.pack(side='right', fill='y')

        self._build_rail(left)

        video_col = tk.Frame(main, bg=pt.BG)
        video_col.grid(row=0, column=1, sticky='nsew')
        video_col.columnconfigure(0, weight=1)
        video_col.rowconfigure(0, weight=1)
        video_col.rowconfigure(1, weight=0)

        video_frame = tk.Frame(video_col, bg='#000000', highlightthickness=1,
                               highlightbackground=pt.CARD_BORDER)
        video_frame.grid(row=0, column=0, sticky='nsew', padx=3, pady=(3, 2))
        self.video_label = tk.Label(video_frame, bg='black',
                                    text="(no video)\nOPEN VIDEO to begin",
                                    fg='#334155', font=pt.FL, compound='center')
        self.video_label.pack(fill='both', expand=True)
        self.video_label.bind('<Configure>', lambda e: self._redraw_current_frame())
        self.video_label.bind('<ButtonPress-1>', self._on_video_mouse_down)
        self.video_label.bind('<B1-Motion>', self._on_video_mouse_drag)
        self.video_label.bind('<ButtonRelease-1>', self._on_video_mouse_up)
        self.video_label.bind('<Motion>', self._on_video_mouse_move)

        self._build_transport(video_col)

        right_outer = tk.Frame(main, bg=pt.BG, width=300)
        right_outer.grid(row=0, column=2, sticky='ns')
        right_outer.grid_propagate(False)
        right_canvas = tk.Canvas(right_outer, bg=pt.BG, highlightthickness=0, width=300)
        right_vsb = tk.Scrollbar(right_outer, orient='vertical', command=right_canvas.yview)
        scope_rail = tk.Frame(right_canvas, bg=pt.BG)
        scope_rail.bind('<Configure>', lambda e: right_canvas.configure(scrollregion=right_canvas.bbox('all')))
        right_canvas.create_window((0, 0), window=scope_rail, anchor='nw', width=286)
        right_canvas.configure(yscrollcommand=right_vsb.set)
        right_canvas.pack(side='left', fill='both', expand=True)
        right_vsb.pack(side='right', fill='y')

        self._build_scope_rail(scope_rail)

    def _panel(self, parent, title, collapsed: bool = False,
               on_expand=None) -> tk.Frame:
        # header + body live in their own wrapper, packed once and never
        # touched again — collapsing/expanding only ever pack/pack_forget's
        # the body WITHIN that wrapper, so it can't lose its place among
        # sibling panels the way unpacking straight from `parent` would
        # (pack() re-adds a widget at the END of its parent's pack order,
        # which for a top-level panel would drop it below every panel built
        # after it the moment it's re-expanded).
        wrapper = tk.Frame(parent, bg=pt.BG)
        wrapper.pack(fill='x')
        header = tk.Label(wrapper, font=pt.FSB, fg=pt.CYAN, bg=pt.BG,
                          anchor='w', cursor='hand2')
        header.pack(fill='x', pady=(7, 2))
        body = tk.Frame(wrapper, bg=pt.PANEL)
        state = {'collapsed': collapsed}

        def _set_text() -> None:
            arrow = '▸' if state['collapsed'] else '▾'  # ▸ / ▾
            header.configure(text=f"{arrow} ── {title} ──")

        def _toggle(_evt=None) -> None:
            state['collapsed'] = not state['collapsed']
            if state['collapsed']:
                body.pack_forget()
            else:
                body.pack(fill='x', pady=(0, 2))
                if on_expand is not None:
                    # Refresh content that skips updates while hidden (the
                    # analysis plots), so an expanded panel isn't stale
                    # until the next frame advance.
                    self.root.after_idle(on_expand)
            _set_text()

        header.bind('<Button-1>', _toggle)
        _set_text()
        if not collapsed:
            body.pack(fill='x', pady=(0, 2))
        return body

    def _slider_row(self, parent, label, var, frm, to, unit="", resolution=1) -> None:
        row = tk.Frame(parent, bg=pt.PANEL)
        row.pack(fill='x', padx=8, pady=(4, 0))
        tk.Label(row, text=label, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                 anchor='w').pack(side='left')
        val_lbl = tk.Label(row, font=pt.FS, fg=pt.TXTBR, bg=pt.PANEL, width=8, anchor='e')
        val_lbl.pack(side='right')

        def _refresh(*_a):
            val_lbl.configure(text=f"{var.get()}{unit}")

        # bg is what colors the slider THUMB on Windows — pt.PANEL made it
        # invisible against the panel, so use a lighter slate instead.
        tk.Scale(parent, from_=frm, to=to, orient='horizontal', variable=var,
                resolution=resolution, showvalue=False, length=250,
                bg='#334155', fg=pt.TXT, troughcolor='#050810', highlightthickness=0,
                bd=0, sliderrelief='flat', activebackground=pt.CYAN).pack(
            fill='x', padx=8, pady=(0, 4))
        var.trace_add('write', _refresh)
        _refresh()

    def _build_rail(self, left: tk.Frame) -> None:
        src = self._panel(left, "SOURCE")
        self._open_btn = tk.Button(
            src, text="\U0001f4c2 OPEN VIDEO", font=pt.FSB, bg=pt.CYAN, fg='black',
            relief='flat', bd=0, cursor='hand2', command=self._on_open)
        self._open_btn.pack(fill='x', padx=8, pady=(8, 4))
        tk.Label(src, textvariable=self._path_var, font=pt.FS, fg=pt.TXTBR, bg=pt.PANEL,
                 anchor='w', wraplength=270, justify='left').pack(fill='x', padx=8)
        tk.Label(src, textvariable=self._info_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                 anchor='w', wraplength=270, justify='left').pack(fill='x', padx=8, pady=(0, 8))

        mv = self._panel(left, "MOTION VECTOR OVERLAY", collapsed=True)
        tk.Checkbutton(mv, text="Show overlay", variable=self.overlay_var, font=pt.FS,
                      fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR,
                      bd=0, highlightthickness=0,
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(8, 2))

        self._slider_row(mv, "Density", self.density_var, 1, 100, "%")
        self._slider_row(mv, "Decay", self.decay_var, 50, 500, " ms", resolution=10)
        self._slider_row(mv, "Opacity", self.opacity_var, 0, 100, "%")
        self._slider_row(mv, "Sensitivity", self.sensitivity_var, 0, 100, "%")
        # wraplength=270 (matching the rail's ~270px content width) still
        # overflowed the fixed-width rail canvas: a Checkbutton's indicator
        # box + internal padding sit outside the wrapped text block, so the
        # real total width was ~22px wider than wraplength alone accounts
        # for. 240 leaves that headroom.
        tk.Checkbutton(mv, text="Burnout (fade to decay instead of a hard cut)",
                      variable=self.burnout_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                      selectcolor=pt.BTNBG, activebackground=pt.PANEL,
                      activeforeground=pt.TXTBR, bd=0, highlightthickness=0,
                      wraplength=240, justify='left',
                      command=lambda: self._on_settings_changed()).pack(
            anchor='w', padx=8, pady=(2, 8))

        for var in (self.decay_var, self.opacity_var, self.sensitivity_var):
            var.trace_add('write', lambda *_a: self._on_settings_changed())
        self.density_var.trace_add('write', lambda *_a: self._on_settings_changed(density=True))

        oe = self._panel(left, "OBJECT ENHANCE")
        tk.Label(oe, text="Drag a box around an object to track and enhance it."
                          " Shift+click to reacquire without clearing the"
                          " Light Curve/Kinematics/Size-Orientation history.",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(8, 4))
        self._draw_btn = tk.Button(
            oe, text="⬚ DRAW BOX", font=pt.FSB, bg=pt.BTNBG, fg=pt.TXTBR,
            relief='flat', bd=0, cursor='hand2', command=self._toggle_draw_mode)
        self._draw_btn.pack(fill='x', padx=8, pady=(0, 4))
        # Captured on press, not via the `command=` callback above (which
        # never receives the click event/modifier state) — read and
        # consumed by _toggle_draw_mode itself.
        self._draw_btn.bind('<ButtonPress-1>', self._on_draw_btn_press, add='+')
        self._stabilize_btn = tk.Button(
            oe, text="\U0001f3af LOCK OBJECT TO CENTER", font=pt.FSB, bg=pt.BTNBG, fg=pt.TXTBR,
            relief='flat', bd=0, cursor='hand2', command=self._toggle_stabilize)
        self._stabilize_btn.pack(fill='x', padx=8, pady=(0, 4))
        tk.Checkbutton(oe, text="Show enhanced PIP (rolling average stack)", variable=self.enhance_var,
                      font=pt.FS, fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR, bd=0,
                      highlightthickness=0, command=self._redraw_current_frame).pack(
            anchor='w', padx=8, pady=(2, 2))
        self._slider_row(oe, "Stack window", self.stack_window_var, 2, 30, " fr")
        self.stack_window_var.trace_add('write', lambda *_a: self._on_stack_window_changed())
        self._slider_row(oe, "PIP size", self.pip_size_var, 10, 50, "%")
        self.pip_size_var.trace_add('write', lambda *_a: self._redraw_current_frame())
        self._slider_row(oe, "Detail Enhance", self.pip_detail_var, 0, 100, "%")
        self.pip_detail_var.trace_add('write', lambda *_a: self._redraw_current_frame())
        self._remove_bg_btn = tk.Button(
            oe, text="\U0001f3a8 REMOVE BACKGROUND", font=pt.FSB, bg=pt.BTNBG, fg=pt.TXTBR,
            relief='flat', bd=0, cursor='hand2', command=self._toggle_remove_bg)
        self._remove_bg_btn.pack(fill='x', padx=8, pady=(0, 4))
        tk.Label(oe, text="Drag the orange box onto a patch of sky — its average"
                          " color is keyed out of the ENHANCED PIP only.",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(0, 4))
        self._slider_row(oe, "Background Remove Strength", self.remove_bg_strength_var, 0, 200, "%")
        self.remove_bg_strength_var.trace_add('write', lambda *_a: self._redraw_current_frame())
        tk.Label(oe, textvariable=self._track_status_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                 anchor='w', wraplength=250, justify='left').pack(fill='x', padx=8, pady=(2, 4))
        tk.Button(oe, text="CLEAR TRACK", font=pt.FSB, bg=pt.BTNBG, fg=pt.TXTBR,
                 relief='flat', bd=0, cursor='hand2', command=self._clear_tracking).pack(
            fill='x', padx=8, pady=(0, 4))
        self._pip_export_btn = tk.Button(
            oe, text="\U0001f50e EXPORT PIP VIDEO", font=pt.FSB, bg=pt.BTNBG, fg=pt.CYAN,
            relief='flat', bd=0, cursor='hand2', command=self._on_export_pip)
        self._pip_export_btn.pack(fill='x', padx=8, pady=(0, 4))
        # Lives here rather than tucked inside one of the (collapsed-by-
        # default) LIGHT CURVE/KINEMATICS/SIZE-ORIENTATION panels below —
        # it exports all three together, and needs to be found without
        # first knowing to expand a specific analysis sub-panel.
        tk.Button(oe, text="\U0001f4be EXPORT ALL METRICS (CSV)", font=pt.FSB, bg=pt.BTNBG,
                 fg=pt.CYAN, relief='flat', bd=0, cursor='hand2',
                 command=self._on_export_analysis_csv).pack(
            fill='x', padx=8, pady=(0, 8))

    def _build_scope_rail(self, parent: tk.Frame) -> None:
        rc = self._panel(parent, "RECORD SCOPES")
        tk.Checkbutton(rc, text="Show scopes at the bottom of the video"
                              " (so Record Clip captures them)",
                      variable=self.record_scopes_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                      selectcolor=pt.BTNBG, activebackground=pt.PANEL, activeforeground=pt.TXTBR,
                      bd=0, highlightthickness=0, wraplength=250, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(8, 8))

        vs = self._panel(parent, "VECTOR SCOPE", collapsed=True)
        tk.Label(vs, text="Chrominance of the tracked box's native pixels.",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(8, 4))
        self._scope_lbl = tk.Label(vs, bg=pt.PANEL)
        self._scope_lbl.pack(padx=8, pady=(0, 8))
        self._update_vectorscope()

        cb = self._panel(parent, "COLOR INTENSITY", collapsed=True)
        tk.Label(cb, text="Peak (white tick) and average (filled) per channel,"
                          " from the tracked box's native pixels.",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(8, 4))
        self._colorbar_lbl = tk.Label(cb, bg=pt.PANEL)
        self._colorbar_lbl.pack(padx=8, pady=(0, 4))
        tk.Label(cb, textvariable=self._colorbar_readout_var, font=('Consolas', 8), fg=pt.TXTBR,
                 bg=pt.PANEL, anchor='w', justify='left').pack(fill='x', padx=8, pady=(0, 4))
        tk.Checkbutton(cb, text=f"Subtract background ({COLORBAR_MARGIN_PX}px edge sample)",
                      variable=self.colorbar_subtract_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                      selectcolor=pt.BTNBG, activebackground=pt.PANEL, activeforeground=pt.TXTBR,
                      bd=0, highlightthickness=0, wraplength=250, justify='left',
                      command=self._update_colorbars).pack(anchor='w', padx=8, pady=(0, 8))
        self._update_colorbars()

        d3 = self._panel(parent, "3D MODEL", collapsed=True)
        tk.Checkbutton(d3, text="Show 3D model PIP (top-left)", variable=self.depth3d_var,
                      font=pt.FS, fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR, bd=0,
                      highlightthickness=0, command=self._redraw_current_frame).pack(
            anchor='w', padx=8, pady=(8, 2))
        self._slider_row(d3, "Height Scale", self.depth3d_height_var, 10, 200, "%")
        self._slider_row(d3, "Roundness", self.depth3d_round_var, 0, 100, "%")
        self._slider_row(d3, "Mesh Detail", self.depth3d_detail_var,
                         DEPTH3D_GRID_MIN, DEPTH3D_GRID_MAX, " pts")
        self._slider_row(d3, "Tilt", self.depth3d_tilt_var, -89, 89, "°")
        tk.Checkbutton(d3, text="Auto-rotate", variable=self.depth3d_autorotate_var,
                      font=pt.FS, fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR, bd=0,
                      highlightthickness=0,
                      command=self._on_depth3d_autorotate_changed).pack(
            anchor='w', padx=8, pady=(2, 2))
        self._slider_row(d3, "Rotation (manual, when not auto)", self.depth3d_rotation_var,
                         0, 359, "°")
        self._slider_row(d3, "Smoothing", self.depth_smooth_var, 0, DEPTH_MAX_BLUR_PX, " px")
        self._slider_row(d3, "Contrast", self.depth_contrast_var, 20, 300, "%")
        tk.Checkbutton(d3, text="Invert (brighter = farther)", variable=self.depth_invert_var,
                      font=pt.FS, fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR, bd=0,
                      highlightthickness=0, wraplength=240, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(2, 8))
        for var in (self.depth3d_height_var, self.depth3d_round_var,
                   self.depth3d_detail_var,
                   self.depth3d_tilt_var, self.depth3d_rotation_var,
                   self.depth_smooth_var, self.depth_contrast_var):
            var.trace_add('write', lambda *_a: self._redraw_current_frame())

        pc = self._panel(parent, "POINT CLOUD", collapsed=True)
        tk.Checkbutton(pc, text="Show point cloud PIP (top-right)", variable=self.pointcloud_var,
                      font=pt.FS, fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR, bd=0,
                      highlightthickness=0, command=self._redraw_current_frame).pack(
            anchor='w', padx=8, pady=(8, 2))
        self._slider_row(pc, "Height Scale", self.pc_height_var, 10, 200, "%")
        self._slider_row(pc, "Roundness", self.pc_round_var, 0, 100, "%")
        self._slider_row(pc, "Point Spacing", self.pc_spacing_var,
                         POINTCLOUD_SPACING_MIN, POINTCLOUD_SPACING_MAX, " px")
        self._slider_row(pc, "Point Size", self.pc_size_var,
                         POINTCLOUD_SIZE_MIN, POINTCLOUD_SIZE_MAX, " px")
        self._slider_row(pc, "Tilt", self.pc_tilt_var, -89, 89, "°")
        tk.Checkbutton(pc, text="Auto-rotate", variable=self.pc_autorotate_var,
                      font=pt.FS, fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR, bd=0,
                      highlightthickness=0,
                      command=self._on_pointcloud_autorotate_changed).pack(
            anchor='w', padx=8, pady=(2, 2))
        self._slider_row(pc, "Rotation (manual, when not auto)", self.pc_rotation_var,
                         0, 359, "°")
        self._slider_row(pc, "Smoothing", self.pc_smooth_var, 0, DEPTH_MAX_BLUR_PX, " px")
        self._slider_row(pc, "Contrast", self.pc_contrast_var, 20, 300, "%")
        self._slider_row(pc, "Brightness", self.pc_brightness_var, 20, 300, "%")
        self._slider_row(pc, "Luminosity Clip", self.pc_lumclip_var, 0, 100, "%")
        tk.Checkbutton(pc, text="Full object (mirror front to back)",
                      variable=self.pc_mirror_var,
                      font=pt.FS, fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR, bd=0,
                      highlightthickness=0, wraplength=240, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(2, 2))
        tk.Checkbutton(pc, text="Invert (brighter = farther)", variable=self.pc_invert_var,
                      font=pt.FS, fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                      activebackground=pt.PANEL, activeforeground=pt.TXTBR, bd=0,
                      highlightthickness=0, wraplength=240, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(2, 8))
        for var in (self.pc_height_var, self.pc_round_var, self.pc_spacing_var,
                   self.pc_size_var, self.pc_tilt_var, self.pc_rotation_var,
                   self.pc_smooth_var, self.pc_contrast_var, self.pc_brightness_var,
                   self.pc_lumclip_var):
            var.trace_add('write', lambda *_a: self._redraw_current_frame())

        lc = self._panel(parent, "LIGHT CURVE (NATIVE)", collapsed=True,
                         on_expand=self._update_analysis_panels)
        tk.Label(lc, text="Tracked object brightness over time from the raw"
                          " (un-stacked) pixels — mean filled, peak bright —"
                          " with an FFT flicker check: strobes and PWM lights"
                          " show a periodic frequency, continuous sources"
                          " don't. Kept separate from the Enhanced curve"
                          " below because the rolling-average stack that"
                          " denoises the Enhanced PIP would also low-pass"
                          " filter real flicker, the exact signal this"
                          " check is looking for.",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(8, 4))
        self._lightcurve_lbl = tk.Label(lc, bg=pt.PANEL)
        self._lightcurve_lbl.pack(padx=8, pady=(0, 2))
        tk.Label(lc, textvariable=self._flicker_var, font=pt.FS, fg=pt.TXTBR,
                 bg=pt.PANEL, anchor='w').pack(fill='x', padx=8, pady=(0, 4))
        tk.Checkbutton(lc, text="Overlay on video (recorded by Record Clip)",
                      variable=self.record_lightcurve_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                      selectcolor=pt.BTNBG, activebackground=pt.PANEL, activeforeground=pt.TXTBR,
                      bd=0, highlightthickness=0, wraplength=250, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(0, 8))

        lce = self._panel(parent, "LIGHT CURVE (ENHANCED)", collapsed=True,
                          on_expand=self._update_analysis_panels)
        tk.Label(lce, text="Same brightness measurement, from the Enhanced"
                          " (rolling-average stacked) pixels instead —"
                          " smoother, less sensor-noise jitter in the"
                          " mean/peak trend, at the cost of damping fast"
                          " periodic flicker (see Native, above, for that).",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(8, 4))
        self._lightcurve_enh_lbl = tk.Label(lce, bg=pt.PANEL)
        self._lightcurve_enh_lbl.pack(padx=8, pady=(0, 2))
        tk.Checkbutton(lce, text="Overlay on video (recorded by Record Clip)",
                      variable=self.record_lightcurve_enh_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                      selectcolor=pt.BTNBG, activebackground=pt.PANEL, activeforeground=pt.TXTBR,
                      bd=0, highlightthickness=0, wraplength=250, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(0, 8))

        kin = self._panel(parent, "KINEMATICS", collapsed=True,
                          on_expand=self._update_analysis_panels)
        tk.Label(kin, text="Apparent speed of the tracked object (px/s) over"
                           " time, with live acceleration and heading.",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(8, 4))
        self._kinematics_lbl = tk.Label(kin, bg=pt.PANEL)
        self._kinematics_lbl.pack(padx=8, pady=(0, 2))
        tk.Label(kin, textvariable=self._kin_var, font=pt.FS, fg=pt.TXTBR,
                 bg=pt.PANEL, anchor='w', wraplength=250, justify='left').pack(
            fill='x', padx=8, pady=(0, 4))
        tk.Checkbutton(kin, text="Overlay on video (recorded by Record Clip)",
                      variable=self.record_kinematics_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                      selectcolor=pt.BTNBG, activebackground=pt.PANEL, activeforeground=pt.TXTBR,
                      bd=0, highlightthickness=0, wraplength=250, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(0, 8))

        so = self._panel(parent, "SIZE / ORIENTATION", collapsed=True,
                         on_expand=self._update_analysis_panels)
        tk.Label(so, text="Apparent object size over time (major/minor axis,"
                          " px) — growth means approach; an oscillating"
                          " aspect or orientation means tumbling/rotation.",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(8, 4))
        self._sizeor_lbl = tk.Label(so, bg=pt.PANEL)
        self._sizeor_lbl.pack(padx=8, pady=(0, 2))
        tk.Label(so, textvariable=self._sizeor_var, font=pt.FS, fg=pt.TXTBR,
                 bg=pt.PANEL, anchor='w', wraplength=250, justify='left').pack(
            fill='x', padx=8, pady=(0, 4))
        tk.Checkbutton(so, text="Overlay on video (recorded by Record Clip)",
                      variable=self.record_sizeor_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                      selectcolor=pt.BTNBG, activebackground=pt.PANEL, activeforeground=pt.TXTBR,
                      bd=0, highlightthickness=0, wraplength=250, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(0, 8))

        bgrel = self._panel(parent, "OBJECT vs BACKGROUND (px/s)", collapsed=True,
                            on_expand=self._update_analysis_panels)
        tk.Label(bgrel, text="The tracked object's own screen speed minus the"
                             " scene's own estimated speed (camera pan/shake,"
                             " measured separately from points OUTSIDE the"
                             " box) — a vector subtraction, so an object"
                             " riding along with a pan reads near zero even"
                             " while both speeds are individually large."
                             " A real delta means genuine motion relative to"
                             " the background.",
                 font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w', wraplength=250,
                 justify='left').pack(fill='x', padx=8, pady=(8, 4))
        self._bgrel_lbl = tk.Label(bgrel, bg=pt.PANEL)
        self._bgrel_lbl.pack(padx=8, pady=(0, 2))
        tk.Label(bgrel, textvariable=self._bgrel_var, font=pt.FS, fg=pt.TXTBR,
                 bg=pt.PANEL, anchor='w', wraplength=250, justify='left').pack(
            fill='x', padx=8, pady=(0, 4))
        tk.Checkbutton(bgrel, text="Overlay on video (recorded by Record Clip)",
                      variable=self.record_bgrel_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                      selectcolor=pt.BTNBG, activebackground=pt.PANEL, activeforeground=pt.TXTBR,
                      bd=0, highlightthickness=0, wraplength=250, justify='left',
                      command=self._redraw_current_frame).pack(anchor='w', padx=8, pady=(0, 8))

    def _on_depth3d_autorotate_changed(self) -> None:
        # Resets the wall-clock reference so flipping auto-rotate back on
        # doesn't apply a huge stale elapsed-time jump as one big jerk.
        self._depth3d_last_time = time.time()
        self._redraw_current_frame()

    def _depth3d_current_yaw(self) -> float:
        now = time.time()
        if self.depth3d_autorotate_var.get():
            dt = max(0.0, now - self._depth3d_last_time)
            self._depth3d_auto_angle = (self._depth3d_auto_angle
                                        + dt * DEPTH3D_AUTOROTATE_DEG_PER_SEC) % 360.0
            self._depth3d_last_time = now
            return self._depth3d_auto_angle
        self._depth3d_last_time = now
        return float(self.depth3d_rotation_var.get())

    def _pip_animate(self) -> None:
        # ONE self-rescheduling loop for both auto-rotating PIPs (3D model
        # + point cloud), and it only redraws while PAUSED. During playback
        # the play tick already redraws every advanced frame, and the
        # turntable angle is wall-clock-driven (see _depth3d_current_yaw /
        # _pointcloud_current_yaw), so rotation keeps turning through those
        # redraws for free. Redrawing from here too — as the two previous
        # per-PIP loops did — stacked extra full composites on top of
        # playback + recording, and with both loops firing every 50ms the
        # Tk event queue never went idle: Tk only PAINTS the window at idle
        # priority, so the video kept advancing and recording in the
        # background while the display froze solid.
        if self._closing:
            return
        if (not self.playing and self._current_frame_bgr is not None
                and ((self.depth3d_var.get() and self.depth3d_autorotate_var.get())
                     or (self.pointcloud_var.get() and self.pc_autorotate_var.get()))):
            self._redraw_current_frame()
        self.root.after(50, self._pip_animate)

    def _on_pointcloud_autorotate_changed(self) -> None:
        self._pc_last_time = time.time()
        self._redraw_current_frame()

    def _pointcloud_current_yaw(self) -> float:
        now = time.time()
        if self.pc_autorotate_var.get():
            dt = max(0.0, now - self._pc_last_time)
            self._pc_auto_angle = (self._pc_auto_angle
                                   + dt * DEPTH3D_AUTOROTATE_DEG_PER_SEC) % 360.0
            self._pc_last_time = now
            return self._pc_auto_angle
        self._pc_last_time = now
        return float(self.pc_rotation_var.get())

    def _build_transport(self, video_col: tk.Frame) -> None:
        bar = tk.Frame(video_col, bg=pt.BG)
        bar.grid(row=1, column=0, sticky='ew', padx=3, pady=(0, 3))

        scrub_row = tk.Frame(bar, bg=pt.BG)
        scrub_row.pack(fill='x')
        self._scrub = tk.Scale(scrub_row, from_=0, to=0, orient='horizontal',
                               variable=self._scrub_var, showvalue=False,
                               bg=pt.BG, fg=pt.TXT, troughcolor=pt.PANEL,
                               highlightthickness=0, bd=0, sliderrelief='flat',
                               activebackground=pt.CYAN, command=self._on_scrub)
        self._scrub.pack(fill='x', side='left', expand=True, padx=(6, 6))
        self._scrub.bind('<Button-1>', lambda e: self._set_playing(False))

        info_row = tk.Frame(bar, bg=pt.BG)
        info_row.pack(fill='x', pady=(2, 4))
        tk.Label(info_row, textvariable=self._time_var, font=pt.FS, fg=pt.TXT,
                 bg=pt.BG).pack(side='left', padx=8)

        ctrl_row = tk.Frame(bar, bg=pt.BG)
        ctrl_row.pack(pady=(0, 4))

        def cbtn(text, cmd):
            # No fixed `width=` here on purpose: it's measured in character
            # cells, and the emoji glyphs in these labels (⏮ ◀◀ ⏸ ▶▶ ⏭) render
            # wider than a text character, so a fixed-width button truncated
            # the label instead of growing to fit it. Let it size to content.
            b = tk.Button(ctrl_row, text=text, font=('Consolas', 12, 'bold'),
                         bg=pt.BTNBG, fg=pt.TXTBR, relief='flat', bd=0,
                         padx=10, pady=4, cursor='hand2', activebackground=pt.BTNACT,
                         command=cmd)
            b.pack(side='left', padx=3)
            return b

        cbtn("⏮ FRAME", lambda: self._step_frame(-1))
        self._rev_btn = cbtn("◀◀ REV", lambda: self._toggle_play(-1))
        cbtn("⏸ PAUSE", lambda: self._set_playing(False))
        self._fwd_btn = cbtn("PLAY ▶▶", lambda: self._toggle_play(1))
        cbtn("FRAME ⏭", lambda: self._step_frame(1))
        self._record_btn = cbtn("⏺ RECORD CLIP", self._toggle_record_clip)

    # ------------------------------------------------------------------
    # Source loading
    # ------------------------------------------------------------------
    def _on_open(self) -> None:
        exts = " ".join(f"*{e}" for e in VIDEO_EXTENSIONS)
        path = filedialog.askopenfilename(
            title="Open video",
            filetypes=[("Video files", exts), ("All files", "*.*")])
        if not path:
            return
        self._load_video(Path(path))

    def _load_video(self, path: Path) -> None:
        self._set_playing(False)
        if self._recording:
            # The writer was opened at the current video's resolution/fps —
            # switching videos out from under it would corrupt the file, so
            # finalize what's been captured first instead of silently
            # discarding or writing mismatched frames into it.
            self._stop_record_clip()
        if self.cap is not None:
            self.cap.release()
        cap = cv2.VideoCapture(str(path))
        if not cap.isOpened():
            messagebox.showerror("Open failed", f"Could not open:\n{path}")
            return
        self.cap = cap
        self._cap_pos = 0
        self.video_path = path
        self.fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        fps_note = self._verify_source_fps(path)
        self.frame_count = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        # Every frame gets pillarboxed to a landscape canvas in
        # _read_frame_at() before anything else ever sees it (live view,
        # tracking, PIPs, recording) — so self.width/height must reflect
        # that canvas, not the raw source dimensions, right from the start.
        # The canvas aspect is matched to the display area's current shape
        # (see _landscape_canvas_size) so the canvas fills the window
        # instead of double-boxing.
        native_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        native_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.width, self.height = _landscape_canvas_size(
            native_w, native_h,
            self.video_label.winfo_width(), self.video_label.winfo_height())
        self._frame_cache.clear()
        self.engine.reset()
        self.frame_idx = -1
        self._clear_tracking()
        self._reset_remove_bg()

        self._path_var.set(path.name)
        dur = self.frame_count / self.fps if self.fps > 0 else 0
        self._info_var.set(
            f"{self.width}x{self.height}  ·  {self.fps:.2f} fps  ·  "
            f"{self.frame_count} frames  ·  {_fmt_time(dur)}")
        self._scrub.configure(to=max(0, self.frame_count - 1))
        self._status_var.set(f"loaded {path.name}" + (f" — {fps_note}" if fps_note else ""))
        self._advance(0, is_seek=True)

    def _verify_source_fps(self, path: Path) -> "str | None":
        """Cross-check self.fps (OpenCV's CAP_PROP_FPS) against ffprobe's
        own frame-count/duration reading of the same file, correcting
        self.fps in place if they disagree by more than a rounding amount.

        This matters specifically because Record Clip's output is written
        at self.fps: if that value is wrong, the exported clip's declared
        frame rate doesn't match the source's real one, and it plays back
        faster or slower than the original — silently corrupting the exact
        timing (e.g. strobe/blink intervals) an analysis would depend on.
        OpenCV's reported fps isn't always reliable for this: different
        backends (FFmpeg vs MSMF) measured different frame counts for the
        same variable-frame-rate test clip built while diagnosing this, so
        it can't be assumed correct just because it's what's currently used
        everywhere else in the app for playback pacing.

        Returns a short status-bar note when a correction was applied
        (worth telling the user, since it means the source file's own
        metadata was ambiguous), or None when nothing needed to change —
        including when ffprobe isn't installed, in which case this is a
        silent no-op and self.fps is left exactly as OpenCV reported it."""
        ffmpeg = find_ffmpeg()
        ffprobe = find_ffprobe(ffmpeg)
        if not ffprobe:
            return None
        true_fps = probe_true_fps(path, ffprobe)
        if true_fps is None or true_fps <= 0:
            return None
        if abs(true_fps - self.fps) / true_fps > FPS_VERIFY_TOLERANCE:
            old = self.fps
            self.fps = true_fps
            return (f"fps corrected {old:.2f} -> {true_fps:.2f} "
                    "(source metadata was ambiguous)")
        return None

    # ------------------------------------------------------------------
    # Frame access / advance
    # ------------------------------------------------------------------
    def _read_frame_at(self, idx: int) -> "np.ndarray | None":
        cached = self._frame_cache.get(idx)
        if cached is not None:
            self._frame_cache.move_to_end(idx)
            return cached
        if self.cap is None:
            return None
        if idx != self._cap_pos:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return None
        frame = _ensure_landscape(frame, self.width, self.height)
        self._cap_pos = idx + 1
        self._frame_cache[idx] = frame
        if len(self._frame_cache) > FRAME_CACHE_MAX:
            self._frame_cache.popitem(last=False)
        return frame

    def _advance(self, delta_or_target: int, is_seek: bool = False) -> bool:
        if self.cap is None:
            return False
        new_idx = delta_or_target if is_seek else self.frame_idx + delta_or_target
        new_idx = max(0, min(self.frame_count - 1, new_idx))
        frame = self._read_frame_at(new_idx)
        if frame is None:
            self._set_playing(False)
            return False

        jump = is_seek or self.frame_idx < 0 or abs(new_idx - self.frame_idx) != 1
        if jump:
            self.engine.reset()
        self.frame_idx = new_idx
        dt_ms = (1000.0 / self.fps) if self.fps > 0 else 33.3
        self.engine.step(frame, 0.0 if jump else dt_ms)
        self._current_frame_bgr = frame
        self._advance_tracking(frame, jump)
        if self.remove_bg_var.get():
            self._update_bg_sample_color()
        self._redraw_current_frame()
        self._update_transport_ui()
        self._write_record_frame()
        return True

    def _write_record_frame(self) -> None:
        # Deliberately called from _advance() (once per actual frame-index
        # change), not from _redraw_current_frame() (which also fires on
        # cosmetic-only redraws like a settings-slider tweak while paused —
        # writing there would duplicate frames unrelated to playback).
        if self._recording and self._record_writer is not None and self._last_composited_frame is not None:
            # Already landscape — _read_frame_at() pillarboxes every frame
            # before compositing ever sees it, so no transform needed here.
            writer = self._record_writer
            writer.write(self._last_composited_frame)
            self._record_frame_count += 1
            if not writer.isOpened():
                # The encoder process died mid-write (e.g. the NVENC pipe's
                # ffmpeg process crashed) — write() swallows that failure
                # internally (see _NvencPipeWriter.write), so this isOpened()
                # check is the only way to notice. Stop immediately rather
                # than silently keep "recording" while every further write
                # is a no-op: that would finalize a truncated clip with
                # nothing telling the user it's incomplete, which a timing-
                # accuracy workflow can't tolerate.
                messagebox.showerror(
                    "Record Clip",
                    "The video encoder stopped unexpectedly partway through "
                    "recording. Stopping now — the saved clip will be "
                    "truncated at this point, not where you pressed stop.")
                self._stop_record_clip()

    def _track_effective_xy(self) -> "tuple[float, float]":
        """The position to actually DISPLAY/use for the current frame —
        the bridged/interpolated override if one was computed for this
        frame index, else the tracker's own raw position. Every consumer
        of the box's position outside BoxTracker itself (drawing, PIP
        cropping, hit-testing, analysis sampling) should read this, not
        track_box.x/y directly, or it'll show a different position than
        what a bridge decided for this frame."""
        ov = self._track_pos_override.get(self.frame_idx)
        if ov is not None:
            return ov[0], ov[1]
        return (self.track_box.x, self.track_box.y) if self.track_box is not None else (0.0, 0.0)

    def _track_effective_lost(self) -> bool:
        if self.track_box is None:
            return True
        ov = self._track_pos_override.get(self.frame_idx)
        if ov is not None:
            return ov[2]
        return self.track_box.lost

    def _track_effective_box_int(self) -> "tuple[int, int, int, int]":
        x, y = self._track_effective_xy()
        return int(round(x)), int(round(y)), int(self.track_box.w), int(self.track_box.h)

    def _bridge_relock_plausible(self, ax: float, ay: float, rx: float, ry: float,
                                 span: int, pre_vx: float, pre_vy: float) -> bool:
        """Whether a candidate relock is close enough to where constant-
        velocity extrapolation from the anchor (using the velocity
        established BEFORE the gap) would predict, to trust as a bridge
        interpolation endpoint. Deliberately tight — TRACK_BRIDGE_
        RELOCK_SLACK_PX plus a modest multiple of established speed per
        frame — real acceleration/direction changes over a couple of
        frames rarely move an object dramatically further than its own
        recent pace; a big deviation is far more likely a false positive
        (see the comment where this is called)."""
        pred_x = ax + pre_vx * span
        pred_y = ay + pre_vy * span
        err = ((rx - pred_x) ** 2 + (ry - pred_y) ** 2) ** 0.5
        speed = (pre_vx ** 2 + pre_vy ** 2) ** 0.5
        tol = TRACK_BRIDGE_RELOCK_SLACK_PX + abs(span) * speed * TRACK_BRIDGE_RELOCK_SPEED_MULT
        return err <= tol

    def _try_bridge_coast_gap(self, start_idx: int) -> None:
        """Called right after track_box.update() produced a non-confirmed
        result (coasting, or freshly lost) at start_idx. This is a loaded,
        seekable video file, not a live feed — so rather than show the raw
        coasted/frozen position, peek up to TRACK_BRIDGE_MAX_FRAMES further
        frames ahead (whichever direction start_idx moved from the last
        confirmed frame) through the exact same update() calls playback
        would make momentarily anyway, looking for the next confirmed
        lock. If one turns up within the budget, retroactively interpolates
        every frame in the gap between the last confirmed position and the
        new one into self._track_pos_override, so the box glides smoothly
        across a brief miss/occlusion instead of visibly drifting then
        snapping. If no relock turns up in time, each gap frame's own
        original raw position is preserved instead (exactly the
        pre-bridging behavior) — this never makes tracking WORSE, only
        smooths the cases it can actually resolve.

        Either way every peeked frame's update() has now genuinely run —
        real work playback would do momentarily anyway, just performed a
        few frames early — and gets an override entry regardless of
        outcome, which is what tells _advance_tracking() not to call
        update() on it again when playback naturally reaches it."""
        if self._track_last_confirmed is None or self.track_box is None:
            return
        anchor_idx, anchor_x, anchor_y = self._track_last_confirmed
        # Velocity PAIRED WITH THE ANCHOR (see _track_last_confirmed_vel),
        # not read live from track_box.vx/vy — this same gap can trigger
        # several bridge calls in a row (an initial peek finding an
        # implausible relock, followed by a later call once the object is
        # genuinely visible again), and each speculative peek's update()
        # calls can reset live velocity (e.g. a reacquire success later
        # rejected as implausible). Reading live would silently compare a
        # later attempt against a value the FIRST attempt already
        # contaminated. Used below to sanity-check whatever "relock" turns
        # up: a compressed-video background can occasionally read as a
        # coherent blob to the detector (codec smoothing gives otherwise-
        # plain noise the local spatial coherence real noise lacks) —
        # measured directly: a false relock 46px from where the true
        # established velocity predicted, found within 2 peeked frames.
        pre_vx, pre_vy = self._track_last_confirmed_vel
        direction = 1 if start_idx >= anchor_idx else -1
        gap: "list[tuple[int, float, float, bool]]" = []
        idx = start_idx
        found = False
        for _ in range(TRACK_BRIDGE_MAX_FRAMES):
            gap.append((idx, self.track_box.x, self.track_box.y, self.track_box.lost))
            if not self.track_box.coasting and not self.track_box.lost:
                # A "confirmed" state doesn't end the peek by itself — only
                # a PLAUSIBLE one does. An implausible single frame (the
                # false-blob case above) would otherwise cut the peek short
                # right before the genuine relock a frame or two later,
                # leaving that one frame stuck on its own bad raw position
                # instead of getting swept into the same successful bridge
                # as its neighbors. Treat it as still part of the gap and
                # keep going instead.
                span = idx - anchor_idx
                if not span or self._bridge_relock_plausible(
                        anchor_x, anchor_y, self.track_box.x, self.track_box.y,
                        span, pre_vx, pre_vy):
                    found = True
                    break
            next_idx = idx + direction
            if next_idx < 0 or next_idx >= self.frame_count:
                break
            peek_frame = self._read_frame_at(next_idx)
            if peek_frame is None:
                break
            self.track_box.update(peek_frame)
            idx = next_idx

        if found:
            relock_idx, relock_x, relock_y = idx, self.track_box.x, self.track_box.y
            span = relock_idx - anchor_idx
            for gidx, _rx, _ry, _rl in gap:
                t = (gidx - anchor_idx) / span if span else 1.0
                ix = anchor_x + (relock_x - anchor_x) * t
                iy = anchor_y + (relock_y - anchor_y) * t
                self._track_pos_override[gidx] = (ix, iy, False)
            self._track_last_confirmed = (relock_idx, relock_x, relock_y)
            self._track_last_confirmed_vel = (self.track_box.vx, self.track_box.vy)
        else:
            # Nothing confirmed within the budget — preserve each frame's
            # own raw position/lost-state rather than interpolating toward
            # nothing, so an unresolvable gap degrades to the old behavior
            # instead of showing a wrong (later-peeked-frame) position.
            for gidx, rx, ry, rl in gap:
                self._track_pos_override[gidx] = (rx, ry, rl)

    def _advance_tracking(self, frame: np.ndarray, jump: bool) -> None:
        # LK's small-motion assumption doesn't hold across a scrub jump, so
        # a jump just invalidates the tracker's previous-frame state (like
        # engine.reset()) and skips pushing into the stacker this frame —
        # the box stays frozen at its last position until a real single
        # step resumes tracking from there.
        if self.track_box is None:
            return
        if jump:
            self.track_box.invalidate_prev()
            self._last_enhanced_patch = None
            self._last_native_patch = None
            if self.stacker is not None:
                # The rolling window otherwise survives a jump untouched:
                # its buffer still holds patches from wherever playback
                # WAS, so the next push() would average the new frame
                # together with up to (window-1) stale pre-jump patches —
                # a scrub-heavy review session (completely normal
                # workflow) would keep contaminating the Enhanced light
                # curve with blended-in fragments from wherever the user
                # scrubbed from, for up to `window` frames after every
                # jump. Reported directly as "why is the enhanced light
                # curve moving so much."
                self.stacker.reset()
            # A scrub jump means the object could now be anywhere — the
            # frozen stabilization anchor no longer has any temporal
            # relevance, so the next lock should snap to it fresh rather
            # than slewing from a stale pre-jump position. Same for any
            # pending bridge: it was reasoning about a timeline the jump
            # just invalidated.
            self._stab_center = None
            self._track_pos_override.clear()
            self._track_last_confirmed = None
            self._track_last_confirmed_vel = (0.0, 0.0)
            # Mark this landing frame as a hard break for the analysis
            # graphs (see _analysis_tail_run) — a scrub jump is a genuine
            # discontinuity in time, unlike a brief tracking-loss gap
            # during continuous playback, so the curve must NOT bridge
            # across it the way it bridges a loss.
            self._analysis_run_breaks.add(self.frame_idx)
            self._track_lost_streak = 0
            # A scrub jump is a time discontinuity for the scene too, not
            # just the tracked object — the estimator's previous-frame
            # comparison is meaningless across it, same reasoning as
            # track_box.invalidate_prev() above.
            self._bg_flow.reset()
            self._last_bg_vel = None
            self._update_track_status()
            self._update_vectorscope()
            self._update_colorbars()
            return

        if self.frame_idx not in self._track_pos_override:
            # Not already resolved by an earlier bridging peek (the normal
            # case) — genuinely advance the tracker one step.
            self.track_box.update(frame)
            if not self.track_box.coasting and not self.track_box.lost:
                self._track_last_confirmed = (self.frame_idx, self.track_box.x, self.track_box.y)
                self._track_last_confirmed_vel = (self.track_box.vx, self.track_box.vy)
            else:
                self._try_bridge_coast_gap(self.frame_idx)

        # Scene motion, independent of whether the object itself was found
        # this frame — the background keeps moving (or the camera keeps
        # panning) regardless, and this needs to run every real frame in
        # sequence for the estimator's own previous-frame comparison to
        # stay valid (see BackgroundFlowEstimator.update).
        ex, ey, ew, eh = self._track_effective_box_int()
        self._last_bg_vel = self._bg_flow.update(frame, (ex, ey, ew, eh))

        self._last_enhanced_patch = None
        self._last_native_patch = None
        if not self._track_effective_lost():
            bx, by, bw, bh = self._track_effective_box_int()
            bx = max(0, min(self.width - bw, bx))
            by = max(0, min(self.height - bh, by))
            patch = frame[by:by + bh, bx:bx + bw]
            if patch.shape[0] == bh and patch.shape[1] == bw:
                self._last_native_patch = patch.copy()
                if self.stacker is not None:
                    self._last_enhanced_patch = self.stacker.push(patch)
            self._stab_center = _slew_toward(self._stab_center, (bx + bw / 2.0, by + bh / 2.0))
            self._record_analysis_sample()
        # else: lost — leave self._stab_center exactly as it was. That's
        # the whole fix: the view coasts at the last known good alignment
        # instead of snapping back to native the instant lock is lost, and
        # _slew_toward() eases back onto the target over a few frames once
        # re-acquired rather than teleporting straight to it.
        if self._track_effective_lost():
            self._track_lost_streak += 1
        else:
            self._track_lost_streak = 0
        if self._track_lost_streak > TRACK_AUTO_PAUSE_LOST_FRAMES and self.playing:
            # Bridging already smooths over anything short — a streak past
            # that point means reacquire genuinely isn't finding the
            # object, so let playback run away with it unattended is worse
            # than stopping for the user to drag/redraw the box back on.
            self._set_playing(False)
            self._status_var.set(
                "tracking lost — playback paused; drag or redraw the box onto the object")
        self._update_track_status()
        self._update_vectorscope()
        self._update_colorbars()
        self._update_analysis_panels()

    def _record_analysis_sample(self) -> None:
        """Per-frame measurement of the locked tracked object — see the
        module-level ANALYSIS_* comment for storage semantics."""
        if self._last_native_patch is None or self.fps <= 0:
            return
        patch = self._last_native_patch
        bx, by, bw, bh = self._track_effective_box_int()
        y = cv2.cvtColor(patch, cv2.COLOR_BGR2YCrCb)[:, :, 0]
        bgc = self._bg_sample_color if self.remove_bg_var.get() else None
        mask = _foreground_mask(patch, bgc, self.remove_bg_strength_var.get())
        use_mask = mask.any() and not mask.all()
        if use_mask:
            ys_m, xs_m = np.nonzero(mask)
            pts = np.column_stack([xs_m, ys_m]).astype(np.float32)
            (_, _), (rw, rh), ang = cv2.minAreaRect(pts)
            if rw < rh:
                rw, rh = rh, rw
                ang += 90.0
            orient = float(ang % 180.0)
            obj_vals = y[mask]
        else:
            # Degenerate mask — fall back to whole-box stats so the light
            # curve keeps flowing even when segmentation can't split
            # object from background.
            rw, rh, orient = float(bw), float(bh), 0.0
            obj_vals = y.reshape(-1)
        # Enhanced light curve segments its OWN mask from the enhanced
        # patch, rather than reusing the one just computed from native.
        # Reusing it was the original design (a fair apples-to-apples
        # comparison of the exact same pixels) but it defeated the whole
        # point of the enhanced measurement: _foreground_mask segments the
        # NOISY single-frame native patch fresh every frame, so its
        # boundary — a few edge pixels toggling in/out — churns frame to
        # frame even when the true object is stable. That churn alone was
        # enough to make "which pixels count as object" jump around, so
        # the enhanced curve inherited native's noise through the mask
        # even though its own pixel VALUES were genuinely smoothed
        # (reported directly as "why is the enhanced curve moving so
        # much"). Segmenting the already-denoised enhanced patch gives a
        # far more stable boundary, since there's much less frame-to-frame
        # noise in what's being thresholded in the first place.
        enh = self._last_enhanced_patch
        if enh is not None and enh.shape == patch.shape:
            y_enh = cv2.cvtColor(enh, cv2.COLOR_BGR2YCrCb)[:, :, 0]
            mask_enh = _foreground_mask(enh, bgc, self.remove_bg_strength_var.get())
            use_mask_enh = mask_enh.any() and not mask_enh.all()
            obj_vals_enh = y_enh[mask_enh] if use_mask_enh else y_enh.reshape(-1)
            mean_lum_enh, peak_lum_enh = float(obj_vals_enh.mean()), float(obj_vals_enh.max())
        else:
            mean_lum_enh, peak_lum_enh = float(obj_vals.mean()), float(obj_vals.max())
        # Object-vs-background speed: the tracked object's own screen-space
        # velocity (track_box.vx/vy, native px/frame) minus the scene's own
        # estimated velocity at the same moment (BackgroundFlowEstimator) —
        # a genuine vector subtraction, not a difference of magnitudes, so
        # an object moving WITH a pan (riding along with the background)
        # reads near zero even while both speeds individually are large,
        # and one moving independently of the pan shows up as a real delta.
        # None when the estimator couldn't measure the background this
        # frame (e.g. right after a reseed) rather than a misleading 0.
        bg_vel = self._last_bg_vel
        if bg_vel is not None and self.track_box is not None:
            bg_vx_s, bg_vy_s = bg_vel[0] * self.fps, bg_vel[1] * self.fps
            obj_vx_s = self.track_box.vx * self.fps
            obj_vy_s = self.track_box.vy * self.fps
            bg_speed = (bg_vx_s ** 2 + bg_vy_s ** 2) ** 0.5
            rel_speed = ((obj_vx_s - bg_vx_s) ** 2 + (obj_vy_s - bg_vy_s) ** 2) ** 0.5
        else:
            bg_speed = rel_speed = None
        self._analysis_samples[self.frame_idx] = {
            't': self.frame_idx / self.fps,
            'cx': bx + bw / 2.0, 'cy': by + bh / 2.0,
            'bw': bw, 'bh': bh,
            'mean_lum': float(obj_vals.mean()), 'peak_lum': float(obj_vals.max()),
            'mean_lum_enh': mean_lum_enh, 'peak_lum_enh': peak_lum_enh,
            'ow': float(rw), 'oh': float(rh), 'orient': orient,
            'bg_speed': bg_speed, 'rel_speed': rel_speed,
        }
        if len(self._analysis_samples) > ANALYSIS_MAX_SAMPLES:
            for k in sorted(self._analysis_samples)[:ANALYSIS_MAX_SAMPLES // 10]:
                del self._analysis_samples[k]

    @staticmethod
    def _kinematics_from_run(run: "list[dict]") -> "tuple[list[float], list[float]]":
        """(speeds px/s, times) between consecutive samples of a run."""
        speeds, times = [], []
        for a, b in zip(run[:-1], run[1:]):
            dt = b['t'] - a['t']
            if dt <= 0:
                continue
            speeds.append(((b['cx'] - a['cx']) ** 2 + (b['cy'] - a['cy']) ** 2) ** 0.5 / dt)
            times.append(b['t'])
        return speeds, times

    def _update_analysis_panels(self) -> None:
        if not hasattr(self, '_lightcurve_lbl'):
            return  # called during construction before the rail exists
        run = _analysis_tail_run(self._analysis_samples, ANALYSIS_MAX_PLOT_SAMPLES,
                                 self._analysis_run_breaks)

        hz = _dominant_flicker_hz([s['mean_lum'] for s in run], self.fps)
        if len(run) < 32:
            self._flicker_var.set("flicker: — (need more samples)")
        elif hz is None:
            self._flicker_var.set("flicker: none detected")
        else:
            self._flicker_var.set(f"flicker: {hz:.1f} Hz periodic")

        speeds, _times = self._kinematics_from_run(run)
        # Readouts smooth over a few frames: raw frame-to-frame speed
        # carries ~a-pixel of tracker jitter, and dividing its delta by a
        # 1/60s dt turns that jitter into millions of px/s² of phantom
        # acceleration. (The CSV still exports the raw per-frame values —
        # smoothing is a display choice, not a data one.)
        if len(speeds) >= 6:
            spd_now = float(np.mean(speeds[-3:]))
            spd_prev = float(np.mean(speeds[-6:-3]))
            dt3 = max(1e-6, run[-1]['t'] - run[-4]['t'])
            accel = (spd_now - spd_prev) / dt3
            dx = run[-1]['cx'] - run[-4]['cx']
            dy = run[-1]['cy'] - run[-4]['cy']
            heading = float(np.degrees(np.arctan2(-dy, dx))) % 360.0
            self._kin_var.set(f"speed {spd_now:.0f} px/s · accel {accel:+.0f} px/s²"
                              f" · heading {heading:.0f}°")
        elif speeds:
            self._kin_var.set(f"speed {speeds[-1]:.0f} px/s")
        else:
            self._kin_var.set("—")

        if run:
            s = run[-1]
            aspect = s['ow'] / max(1.0, s['oh'])
            self._sizeor_var.set(f"{s['ow']:.0f}×{s['oh']:.0f} px · orient {s['orient']:.0f}°"
                                 f" · aspect {aspect:.2f}")
        else:
            self._sizeor_var.set("—")

        # Skip samples with no background estimate that frame (right after
        # a reseed, or before the first frame of a fresh track) rather than
        # plot a misleading 0 — see _record_analysis_sample.
        rel_speeds = [s['rel_speed'] for s in run if s.get('rel_speed') is not None]
        if rel_speeds:
            self._bgrel_var.set(f"delta {rel_speeds[-1]:.0f} px/s")
        else:
            self._bgrel_var.set("—")

        xr = (f"{run[0]['t']:.1f}s", f"{run[-1]['t']:.1f}s") if len(run) >= 2 else None

        # Plot images only for panels that are actually visible — rendering
        # three supersampled strip charts per frame for collapsed panels
        # would be wasted work.
        def show(lbl, attr, series, colors, title, labels, y_range=None):
            if not lbl.winfo_ismapped():
                return
            img = _render_series_plot(ANALYSIS_PLOT_W, ANALYSIS_PLOT_H, series, colors,
                                      title=title, labels=labels, x_range_label=xr,
                                      y_range=y_range)
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            photo = ImageTk.PhotoImage(Image.fromarray(rgb))
            setattr(self, attr, photo)  # keep a ref or Tk garbage-collects it
            lbl.configure(image=photo)

        show(self._lightcurve_lbl, '_lightcurve_photo',
             [[s['mean_lum'] for s in run], [s['peak_lum'] for s in run]],
             [ANALYSIS_PLOT_GREEN, ANALYSIS_PLOT_LIGHT_BLUE], "LIGHT CURVE (NATIVE)", ["mean", "peak"],
             y_range=LIGHTCURVE_Y_RANGE)
        show(self._lightcurve_enh_lbl, '_lightcurve_enh_photo',
             [[s.get('mean_lum_enh', s['mean_lum']) for s in run],
              [s.get('peak_lum_enh', s['peak_lum']) for s in run]],
             [ANALYSIS_PLOT_GREEN, ANALYSIS_PLOT_LIGHT_BLUE], "LIGHT CURVE (ENHANCED)", ["mean", "peak"],
             y_range=LIGHTCURVE_Y_RANGE)
        show(self._kinematics_lbl, '_kinematics_photo', [speeds], [ANALYSIS_PLOT_GREEN],
             "KINEMATICS (px/s)", ["speed"])
        show(self._sizeor_lbl, '_sizeor_photo',
             [[s['ow'] for s in run], [s['oh'] for s in run]],
             [ANALYSIS_PLOT_GREEN, ANALYSIS_PLOT_LIGHT_BLUE], "SIZE / ORIENTATION (px)", ["major", "minor"])
        show(self._bgrel_lbl, '_bgrel_photo', [rel_speeds], [ANALYSIS_PLOT_GREEN],
             "OBJECT vs BACKGROUND (px/s)", ["delta speed"])

    def _on_export_analysis_csv(self) -> None:
        if not self._analysis_samples:
            messagebox.showinfo("Export CSV",
                                "No tracking data collected yet — track an object first.")
            return
        default = (f"{self.video_path.stem}_analysis.csv"
                   if self.video_path is not None else "analysis.csv")
        out = filedialog.asksaveasfilename(
            title="Export analysis CSV", defaultextension=".csv",
            initialfile=default, filetypes=[("CSV", "*.csv")])
        if not out:
            return
        idxs = sorted(self._analysis_samples)
        prev_idx = prev_speed = None
        try:
            with open(out, 'w', newline='', encoding='utf-8') as f:
                wr = csv.writer(f)
                wr.writerow(["frame", "time_s", "center_x_px", "center_y_px",
                             "box_w_px", "box_h_px", "speed_px_s", "accel_px_s2",
                             "mean_luminosity", "peak_luminosity",
                             "mean_luminosity_enhanced", "peak_luminosity_enhanced",
                             "object_major_px", "object_minor_px", "orientation_deg",
                             "background_speed_px_s", "relative_speed_px_s"])
                for i in idxs:
                    s = self._analysis_samples[i]
                    speed = accel = ""
                    # Derivatives only across truly consecutive frames — a
                    # scrub gap would produce a bogus huge/tiny dt.
                    if prev_idx == i - 1:
                        p = self._analysis_samples[prev_idx]
                        dt = s['t'] - p['t']
                        if dt > 0:
                            spd = (((s['cx'] - p['cx']) ** 2
                                    + (s['cy'] - p['cy']) ** 2) ** 0.5) / dt
                            speed = f"{spd:.2f}"
                            if prev_speed is not None:
                                accel = f"{(spd - prev_speed) / dt:.2f}"
                            prev_speed = spd
                    else:
                        prev_speed = None
                    bg_speed = s.get('bg_speed')
                    rel_speed = s.get('rel_speed')
                    wr.writerow([i, f"{s['t']:.4f}", f"{s['cx']:.1f}", f"{s['cy']:.1f}",
                                 s['bw'], s['bh'], speed, accel,
                                 f"{s['mean_lum']:.1f}", f"{s['peak_lum']:.1f}",
                                 f"{s.get('mean_lum_enh', s['mean_lum']):.1f}",
                                 f"{s.get('peak_lum_enh', s['peak_lum']):.1f}",
                                 f"{s['ow']:.1f}", f"{s['oh']:.1f}", f"{s['orient']:.1f}",
                                 "" if bg_speed is None else f"{bg_speed:.2f}",
                                 "" if rel_speed is None else f"{rel_speed:.2f}"])
                    prev_idx = i
        except OSError as e:
            messagebox.showerror("Export CSV failed", str(e))
            return
        self._status_var.set(f"analysis exported: {Path(out).name}")

    def _step_frame(self, direction: int) -> None:
        self._set_playing(False)
        self._advance(direction)

    # ------------------------------------------------------------------
    # Playback
    # ------------------------------------------------------------------
    def _toggle_play(self, direction: int) -> None:
        if self.playing and self.play_dir == direction:
            self._set_playing(False)
            return
        self.play_dir = direction
        self._set_playing(True)

    def _set_playing(self, on: bool) -> None:
        # Always cancels + reschedules rather than no-op'ing when already
        # playing: REV/FWD toggling direction mid-play needs both the
        # button highlight and the next tick to pick up the new direction
        # immediately, not wait for whatever tick was already in flight.
        was_playing = self.playing
        self.playing = on
        if self._play_after_id is not None:
            self.root.after_cancel(self._play_after_id)
            self._play_after_id = None
        self._rev_btn.configure(bg=(pt.AMBER if (on and self.play_dir < 0) else pt.BTNBG))
        self._fwd_btn.configure(bg=(pt.AMBER if (on and self.play_dir > 0) else pt.BTNBG))
        if on and self.cap is not None:
            self._play_tick()
        elif was_playing and not on:
            # Pausing doesn't advance a frame, so nothing else would redraw —
            # do it here so play-state-dependent overlays (the background
            # sample box hides during playback) update immediately.
            self._redraw_current_frame()

    def _play_tick(self) -> None:
        if not self.playing:
            return
        target = self.frame_idx + self.play_dir
        if target < 0 or target > self.frame_count - 1:
            self._set_playing(False)
            return
        if not self._advance(self.play_dir):
            self._set_playing(False)
            return
        if not self.playing:
            # _advance() -> _advance_tracking() can itself call
            # _set_playing(False) (see TRACK_AUTO_PAUSE_LOST_FRAMES) —
            # don't rearm the next tick out from under that pause.
            return
        interval_ms = max(1, int(1000.0 / self.fps)) if self.fps > 0 else 33
        self._play_after_id = self.root.after(interval_ms, self._play_tick)

    def _on_scrub(self, value: str) -> None:
        if self._updating_scrub or self.cap is None:
            return
        self._set_playing(False)
        self._advance(int(float(value)), is_seek=True)

    # ------------------------------------------------------------------
    # Keyboard
    # ------------------------------------------------------------------
    @staticmethod
    def _is_typing_target(widget) -> bool:
        return isinstance(widget, (tk.Entry, tk.Spinbox, tk.Text))

    def _on_space(self, event):
        if self._is_typing_target(event.widget) or self.cap is None:
            return
        if self.playing:
            self._set_playing(False)
        else:
            self.play_dir = 1
            self._set_playing(True)
        return "break"

    def _on_left(self, event):
        if self._is_typing_target(event.widget):
            return
        self._step_frame(-1)
        return "break"

    def _on_right(self, event):
        if self._is_typing_target(event.widget):
            return
        self._step_frame(1)
        return "break"

    # ------------------------------------------------------------------
    # Settings / redraw
    # ------------------------------------------------------------------
    def _on_settings_changed(self, density: bool = False) -> None:
        self.engine.opacity_pct = self.opacity_var.get()
        self.engine.decay_ms = self.decay_var.get()
        self.engine.burnout = self.burnout_var.get()
        self.engine.sensitivity_pct = self.sensitivity_var.get()
        if density:
            new_density = self.density_var.get()
            if new_density != self.engine.density_pct:
                self.engine.density_pct = new_density
                if self._current_frame_bgr is not None:
                    self.engine.reset()
                    self.engine.step(self._current_frame_bgr, 0.0)
        self._redraw_current_frame()

    def _update_transport_ui(self) -> None:
        self._updating_scrub = True
        try:
            self._scrub_var.set(self.frame_idx)
        finally:
            self._updating_scrub = False
        cur_sec = self.frame_idx / self.fps if self.fps > 0 else 0
        total_sec = self.frame_count / self.fps if self.fps > 0 else 0
        self._time_var.set(
            f"Frame {self.frame_idx + 1}/{self.frame_count}   "
            f"{_fmt_time(cur_sec)} / {_fmt_time(total_sec)}")

    def _redraw_current_frame(self) -> None:
        if self._current_frame_bgr is None:
            return
        needs_copy = self.track_box is not None or (
            self._draw_mode and self._drag_start_disp is not None and self._drag_cur_disp is not None
        ) or (self.remove_bg_var.get() and self._bg_sample_box is not None) or self.record_scopes_var.get() \
            or self.record_lightcurve_var.get() or self.record_lightcurve_enh_var.get() \
            or self.record_kinematics_var.get() or self.record_sizeor_var.get() \
            or self.record_bgrel_var.get()
        frame = self._current_frame_bgr.copy() if needs_copy else self._current_frame_bgr

        if self.track_box is not None:
            # Main view stays native — no stacked/enhanced pixels pasted in
            # here. The tracked region's actual enhancement is only ever
            # visible in the PIPs (see _composite_pip) and the dedicated
            # EXPORT PIP VIDEO file; this is just a locator outline.
            bx, by, bw, bh = self._track_effective_box_int()
            bx = max(0, min(self.width - bw, bx))
            by = max(0, min(self.height - bh, by))
            color = LOST_TRACK_COLOR_BGR if self._track_effective_lost() else DEFAULT_COLOR_BGR
            cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, 1)
        # Deliberately reads self._stab_center (updated in _advance_tracking,
        # frozen while lost, re-slewed once reacquired) rather than the
        # live box position gated on "not lost" — that gate was the actual
        # bug: it made the shift drop to zero the instant tracking was
        # lost, snapping the whole view back to native instead of coasting.
        stabilize_center = self._stab_center if self.stabilize_var.get() else None

        if self._draw_mode and self._drag_start_disp is not None and self._drag_cur_disp is not None:
            rect = self._display_rect_to_frame_rect(*self._drag_start_disp, *self._drag_cur_disp)
            if rect is not None:
                rx, ry, rw, rh = (int(round(v)) for v in rect)
                cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), DRAG_PREVIEW_COLOR_BGR, 1)

        # The sample box indicator hides during playback (the sampled color
        # keeps refreshing every frame regardless — only the visual outline
        # goes away) and pops back whenever the video is paused/stopped so
        # it can be repositioned.
        if self.remove_bg_var.get() and self._bg_sample_box is not None and not self.playing:
            sx, sy = self._bg_sample_box
            cv2.rectangle(frame, (sx, sy), (sx + BG_REMOVE_SAMPLE_SIZE, sy + BG_REMOVE_SAMPLE_SIZE),
                         BG_SAMPLE_BOX_COLOR_BGR, 1)

        if self.overlay_var.get():
            frame = self.engine.draw(frame)
        if stabilize_center is not None:
            # After the box outline and trail overlay are drawn, not
            # before: this is one rigid shift of the whole "world" (video +
            # trails + box, already composited together), which keeps them
            # all correctly positioned relative to each other — the
            # background just pans behind the now-recentered object,
            # exactly like a real tracking shot.
            frame = _stabilize_frame(frame, *stabilize_center)
        # Scopes before PIPs, both after stabilization: the scope strip and
        # the PIPs are both fixed-position UI-like overlays that shouldn't
        # pan with the stabilized "world", and drawing PIPs last means they
        # win in the (user-controlled, resizable) case where a large PIP
        # and the bottom scope strip would otherwise overlap.
        self._composite_scopes(frame)
        # Analysis graphs go opposite the scope strip (top-center vs
        # bottom-center) so the two overlay strips never compete for the
        # same space, same fixed-position/no-pan reasoning as the scopes.
        self._composite_analysis_graphs(frame)
        # After the trail overlay, not before: engine.draw() composites
        # additively across the whole frame, so a PIP drawn first could get
        # trail color bled onto it if any grid points land in that corner.
        self._composite_pip(frame)
        # Cache the fully-composited, native-resolution frame — this is
        # what _write_record_frame() (called from _advance(), not here)
        # writes to the clip recorder, so a recording captures exactly
        # what's on screen: trail overlay, box outline, PIPs and all.
        self._last_composited_frame = frame
        # Editing chrome goes on a throwaway copy AFTER the recorded frame is
        # cached, so the drag borders/grips are visible in the pane but never
        # end up burned into a recorded clip.
        if self._graph_chrome_wanted():
            preview = frame.copy()
            self._draw_graph_chrome(preview)
            self._blit(preview)
            return
        self._blit(frame)

    def _composite_scopes(self, frame: np.ndarray) -> None:
        if not self.record_scopes_var.get():
            return
        h, w = frame.shape[:2]
        target_h = int(max(RECORD_SCOPES_MIN_HEIGHT,
                          min(RECORD_SCOPES_MAX_HEIGHT, h * RECORD_SCOPES_HEIGHT_FRACTION)))
        patch = self._last_native_patch if self.track_box is not None else None

        vs_img = _render_vectorscope(patch)
        vs_scale = target_h / vs_img.shape[0]
        vs_w = max(1, int(vs_img.shape[1] * vs_scale))
        vs_resized = cv2.resize(vs_img, (vs_w, target_h))

        cb_img = _render_colorbars(patch, self.colorbar_subtract_var.get())
        cb_scale = target_h / cb_img.shape[0]
        cb_w = max(1, int(cb_img.shape[1] * cb_scale))
        cb_resized = cv2.resize(cb_img, (cb_w, target_h))

        total_w = vs_w + RECORD_SCOPES_GAP + cb_w
        x0 = (w - total_w) // 2
        y0 = h - RECORD_SCOPES_MARGIN - target_h
        if x0 < 0 or y0 < 0:
            return  # frame too small for the strip to fit — skip rather than overflow

        frame[y0:y0 + target_h, x0:x0 + vs_w] = vs_resized
        x1 = x0 + vs_w + RECORD_SCOPES_GAP
        frame[y0:y0 + target_h, x1:x1 + cb_w] = cb_resized

    # ------------------------------------------------------------------
    # Analysis graph overlays (draggable / resizable on the video)
    # ------------------------------------------------------------------
    def _enabled_graph_keys(self) -> "list[str]":
        # Each graph has its own overlay checkbox (unlike the scopes'
        # single shared toggle) since these are independent measurements a
        # reviewer might want individually — e.g. burn in the light curve
        # for a flicker-analysis clip without also covering the frame in
        # kinematics.
        on = {"lc": self.record_lightcurve_var.get(),
              "lce": self.record_lightcurve_enh_var.get(),
              "kin": self.record_kinematics_var.get(),
              "so": self.record_sizeor_var.get(),
              "bgrel": self.record_bgrel_var.get()}
        return [k for k in GRAPH_KEYS if on[k]]

    def _graph_frame_dims(self) -> "tuple[int, int]":
        """Dimensions of the composited frame the overlays are drawn into.
        Read from the last blit rather than self.width/height so hit-testing
        can never disagree with what was actually drawn."""
        t = self._blit_transform
        return (t[3], t[4]) if t is not None else (self.width, self.height)

    @staticmethod
    def _clamp_graph_rect(x: float, y: float, gw: float, gh: float,
                          w: int, h: int) -> "tuple[int, int, int, int]":
        """Size-then-position clamp keeping a graph wholly inside the frame.
        Staying fully on-frame means the blit is always a plain unclipped
        numpy slice, and there is no way to strand a panel off-screen where
        it can't be grabbed back."""
        gw = int(round(max(GRAPH_MIN_W, min(float(w), gw))))
        gh = int(round(max(GRAPH_MIN_H, min(float(h), gh))))
        gw, gh = min(gw, w), min(gh, h)
        x = int(round(max(0.0, min(float(w - gw), x))))
        y = int(round(max(0.0, min(float(h - gh), y))))
        return x, y, gw, gh

    def _graph_rects_px(self, w: int, h: int) -> "dict[str, tuple[int, int, int, int]]":
        """Pixel rect per enabled graph. Panels the user has never touched
        keep following the original auto-centered row; a panel is pinned to
        its own geometry only once it has actually been dragged or resized,
        so this stays a no-op for anyone who never touches one."""
        enabled = self._enabled_graph_keys()
        rects: "dict[str, tuple[int, int, int, int]]" = {}
        auto = [k for k in enabled if k not in self._graph_geom]

        if auto:
            gh = int(max(RECORD_GRAPHS_MIN_HEIGHT,
                         min(RECORD_GRAPHS_MAX_HEIGHT, h * RECORD_GRAPHS_HEIGHT_FRACTION)))
            gw = int(gh * RECORD_GRAPHS_ASPECT)
            total = len(auto) * gw + (len(auto) - 1) * RECORD_GRAPHS_GAP
            avail = w - 2 * RECORD_GRAPHS_MARGIN
            if total > avail and total > 0:
                # Previously this bailed out entirely and drew nothing, which
                # read as "the overlay checkbox is broken" on narrow frames.
                shrink = avail / float(total)
                gw, gh = max(GRAPH_MIN_W, int(gw * shrink)), max(GRAPH_MIN_H, int(gh * shrink))
                total = len(auto) * gw + (len(auto) - 1) * RECORD_GRAPHS_GAP
            x = (w - total) // 2
            for k in auto:
                rects[k] = self._clamp_graph_rect(x, RECORD_GRAPHS_MARGIN, gw, gh, w, h)
                x += gw + RECORD_GRAPHS_GAP

        for k in enabled:
            if k in self._graph_geom:
                fx, fy, fw_, fh_ = self._graph_geom[k]
                rects[k] = self._clamp_graph_rect(fx * w, fy * h, fw_ * w, fh_ * h, w, h)
        return rects

    def _graph_draw_order(self, rects: "dict[str, tuple[int, int, int, int]]") -> "list[str]":
        return [k for k in self._graph_z if k in rects]

    def _composite_analysis_graphs(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        rects = self._graph_rects_px(w, h)
        if not rects:
            return

        # Full track history here, not the small rolling window the rail
        # preview uses — a recorded evidence clip should show the complete
        # light curve/kinematics from track start through the current
        # frame, growing left-to-right as playback advances, not just the
        # last few seconds.
        run = _analysis_tail_run(self._analysis_samples, ANALYSIS_MAX_SAMPLES,
                                 self._analysis_run_breaks)
        speeds, _times = self._kinematics_from_run(run)
        rel_speeds = [s['rel_speed'] for s in run if s.get('rel_speed') is not None]
        xr = (f"{run[0]['t']:.1f}s", f"{run[-1]['t']:.1f}s") if len(run) >= 2 else None

        specs = {
            "lc": ("LIGHT CURVE (NATIVE)",
                  [[s['mean_lum'] for s in run], [s['peak_lum'] for s in run]],
                  [ANALYSIS_PLOT_GREEN, ANALYSIS_PLOT_LIGHT_BLUE], ["mean", "peak"],
                  LIGHTCURVE_Y_RANGE),
            "lce": ("LIGHT CURVE (ENHANCED)",
                   [[s.get('mean_lum_enh', s['mean_lum']) for s in run],
                    [s.get('peak_lum_enh', s['peak_lum']) for s in run]],
                   [ANALYSIS_PLOT_GREEN, ANALYSIS_PLOT_LIGHT_BLUE], ["mean", "peak"],
                   LIGHTCURVE_Y_RANGE),
            "kin": ("KINEMATICS (px/s)", [speeds], [ANALYSIS_PLOT_GREEN], ["speed"], None),
            "so": ("SIZE / ORIENTATION (px)",
                  [[s['ow'] for s in run], [s['oh'] for s in run]],
                  [ANALYSIS_PLOT_GREEN, ANALYSIS_PLOT_LIGHT_BLUE], ["major", "minor"], None),
            "bgrel": ("OBJECT vs BACKGROUND (px/s)", [rel_speeds], [ANALYSIS_PLOT_GREEN],
                     ["delta speed"], None),
        }
        for key in self._graph_draw_order(rects):
            x, y, gw, gh = rects[key]
            title, series, colors, labels, y_range = specs[key]
            ss = max(1, min(ANALYSIS_PLOT_SUPERSAMPLE, GRAPH_SUPERSAMPLE_TARGET_W // max(1, gw)))
            ts = min(GRAPH_TEXT_SCALE_MAX, max(1.0, (gh / float(ANALYSIS_PLOT_H)) ** 0.5))
            frame[y:y + gh, x:x + gw] = _render_series_plot(
                gw, gh, series, colors, title=title, labels=labels,
                x_range_label=xr, supersample=ss, text_scale=ts, y_range=y_range)

    def _graph_hit_test(self, xd: int, yd: int) -> "tuple[str, str] | None":
        """(key, 'move'|'resize') for the topmost graph under a DISPLAY-space
        point, or None. The grab margin is converted from screen pixels into
        frame pixels so the corner stays equally easy to hit whether the
        video is scaled up or down to fit the pane."""
        t = self._blit_transform
        if t is None or t[0] <= 0:
            return None
        scale = t[0]
        pt = self._display_point_to_frame_point_strict(xd, yd)
        if pt is None:
            return None
        fx, fy = pt
        w, h = self._graph_frame_dims()
        rects = self._graph_rects_px(w, h)
        grab = max(6.0, GRAPH_HANDLE_DISP_PX / scale)
        for key in reversed(self._graph_draw_order(rects)):
            x, y, gw, gh = rects[key]
            if not (x <= fx <= x + gw and y <= fy <= y + gh):
                continue
            # Never let the grip eat more than a quarter of a small panel,
            # or a shrunken graph would become impossible to move.
            m = min(grab, gw / 4.0, gh / 4.0)
            if fx >= x + gw - m and fy >= y + gh - m:
                return (key, 'resize')
            return (key, 'move')
        return None

    def _graph_raise(self, key: str) -> None:
        if key in self._graph_z:
            self._graph_z.remove(key)
        self._graph_z.append(key)

    def _graph_chrome_wanted(self) -> bool:
        # Same convention as the background-sample box: the editing
        # affordance shows while paused (when you'd be arranging the layout)
        # and gets out of the way during playback.
        return bool(self._enabled_graph_keys()) and (
            not self.playing or self._graph_drag is not None)

    def _draw_graph_chrome(self, frame: np.ndarray) -> None:
        """Border + corner grip for each overlay graph. Drawn ONLY onto the
        preview copy, never onto self._last_composited_frame — otherwise
        Record Clip would burn these editing handles into the evidence
        clip."""
        h, w = frame.shape[:2]
        rects = self._graph_rects_px(w, h)
        t = self._blit_transform
        scale = t[0] if t is not None and t[0] > 0 else 1.0
        active = self._graph_drag['key'] if self._graph_drag else None
        for key in self._graph_draw_order(rects):
            x, y, gw, gh = rects[key]
            col = GRAPH_CHROME_ACTIVE_BGR if key == active else GRAPH_CHROME_BGR
            x1, y1 = x + gw - 1, y + gh - 1
            cv2.rectangle(frame, (x, y), (x1, y1), col, 1, cv2.LINE_AA)
            m = int(min(max(6.0, GRAPH_HANDLE_DISP_PX / scale), gw / 4.0, gh / 4.0))
            for off in (m, m * 2 // 3, m // 3):
                if off >= 2:
                    cv2.line(frame, (x1 - off, y1), (x1, y1 - off), col, 1, cv2.LINE_AA)

    def _pip_size_px(self, w: int, h: int) -> int:
        fraction = self.pip_size_var.get() / 100.0
        return int(max(PIP_MIN_SIZE, min(PIP_MAX_SIZE, min(w, h) * fraction)))

    def _composite_pip(self, frame: np.ndarray) -> None:
        if self.track_box is None:
            return
        h, w = frame.shape[:2]
        size = self._pip_size_px(w, h)
        # Four corners now: NATIVE (bottom-left, always on while tracking)
        # + ENHANCED (bottom-right, its own checkbox) share the bottom row;
        # 3D MODEL (top-left) + POINT CLOUD (top-right) share the top row,
        # each independently toggled. Shrink to fit whichever axis would
        # otherwise let same-row PIPs collide, or let the two rows overlap
        # vertically, rather than allowing it.
        bottom_row_has_two = self.enhance_var.get()
        top_row_active = self.pointcloud_var.get() or self.depth3d_var.get()
        top_row_has_two = self.pointcloud_var.get() and self.depth3d_var.get()
        if bottom_row_has_two or top_row_has_two:
            size = min(size, max(0, (w - 3 * PIP_MARGIN) // 2))
        if top_row_active:
            size = min(size, max(0, (h - 3 * PIP_MARGIN) // 2))
        if size < 20:
            return  # frame too small for a PIP to make sense at all
        effective_lost = self._track_effective_lost()
        color = LOST_TRACK_COLOR_BGR if effective_lost else DEFAULT_COLOR_BGR

        # Native — bottom-left, always shown while tracking (this is what
        # the main view used to paste directly into the box; now it only
        # ever appears here, never composited over the native frame).
        self._draw_pip(frame, size, color, corner='bl', kind='patch',
                       patch=self._last_native_patch, label="NATIVE", apply_detail=False)

        # Enhanced — bottom-right, only while the checkbox is on. Sharing
        # the same size means these read as a genuine before/after pair.
        if self.enhance_var.get():
            self._draw_pip(frame, size, color, corner='br', kind='patch',
                           patch=self._last_enhanced_patch, label="ENHANCED", apply_detail=True)

        # 3D model — top-left, reads the ENHANCED (rolling-average
        # stacked) patch, not native: the mesh's shape AND its segmentation
        # mask both come straight from these pixels, so raw per-frame
        # sensor noise in the native patch was landing directly in the
        # geometry as jagged edges/holes. The stack is already computed
        # whenever a box is tracked (independent of whether the ENHANCED
        # PIP checkbox is on), so it's always available here for free.
        if self.depth3d_var.get():
            self._draw_pip(frame, size, color, corner='tl', kind='depth3d',
                           patch=self._last_enhanced_patch, label="3D MODEL")

        # Point cloud — top-right, reads the same ENHANCED (rolling-average
        # stacked) patch as 3D Model, for the same reason: raw per-frame
        # sensor noise in the native patch would scatter noisy points.
        if self.pointcloud_var.get():
            self._draw_pip(frame, size, color, corner='tr', kind='pointcloud',
                           patch=self._last_enhanced_patch, label="POINT CLOUD")

    def _draw_pip(self, frame: np.ndarray, size: int, color: tuple, corner: str, kind: str,
                  patch: "np.ndarray | None", label: str, apply_detail: bool = False) -> None:
        h, w = frame.shape[:2]
        if corner[0] == 't':
            y0, y1 = PIP_MARGIN, PIP_MARGIN + size
        else:
            y1, y0 = h - PIP_MARGIN, h - PIP_MARGIN - size
        if corner[1] == 'r':
            x1, x0 = w - PIP_MARGIN, w - PIP_MARGIN - size
        else:
            x0, x1 = PIP_MARGIN, PIP_MARGIN + size
        if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
            return  # frame too small for the PIP to make sense

        inner = 3
        inner_w, inner_h = size - 2 * inner, size - 2 * inner
        effective_lost = self._track_effective_lost()
        if kind == 'patch':
            detail_pct = self.pip_detail_var.get() if apply_detail else 0
            bg_remove_color = (self._bg_sample_color
                              if apply_detail and self.remove_bg_var.get() else None)
            bg_remove_strength_pct = self.remove_bg_strength_var.get()
            interior = _render_pip_interior(inner_w, inner_h, patch, effective_lost,
                                            detail_pct=detail_pct, bg_remove_color=bg_remove_color,
                                            bg_remove_strength_pct=bg_remove_strength_pct)
        elif kind == 'depth3d':
            interior = _render_depth_3d(inner_w, inner_h, patch, effective_lost,
                                        blur_px=self.depth_smooth_var.get(),
                                        contrast_pct=self.depth_contrast_var.get(),
                                        invert=self.depth_invert_var.get(),
                                        yaw_deg=self._depth3d_current_yaw(),
                                        pitch_deg=self.depth3d_tilt_var.get(),
                                        height_pct=self.depth3d_height_var.get(),
                                        grid_n=self.depth3d_detail_var.get(),
                                        roundness_pct=self.depth3d_round_var.get(),
                                        bg_color=self._bg_sample_color,
                                        bg_strength_pct=self.remove_bg_strength_var.get())
        else:  # 'pointcloud'
            # Same enhancement inputs as the ENHANCED PIP's branch above
            # (detail slider always, bg keying only while Remove Background
            # is armed) — the cloud is that PIP's pixels, lifted into 3D.
            interior = _render_point_cloud(inner_w, inner_h, patch, effective_lost,
                                           blur_px=self.pc_smooth_var.get(),
                                           contrast_pct=self.pc_contrast_var.get(),
                                           invert=self.pc_invert_var.get(),
                                           yaw_deg=self._pointcloud_current_yaw(),
                                           pitch_deg=self.pc_tilt_var.get(),
                                           height_pct=self.pc_height_var.get(),
                                           spacing_px=self.pc_spacing_var.get(),
                                           point_size=self.pc_size_var.get(),
                                           detail_pct=self.pip_detail_var.get(),
                                           brightness_pct=self.pc_brightness_var.get(),
                                           mirror=self.pc_mirror_var.get(),
                                           roundness_pct=self.pc_round_var.get(),
                                           lum_clip_pct=self.pc_lumclip_var.get(),
                                           bg_color=(self._bg_sample_color
                                                     if self.remove_bg_var.get() else None),
                                           bg_strength_pct=self.remove_bg_strength_var.get())
        frame[y0 + inner:y1 - inner, x0 + inner:x1 - inner] = interior

        cv2.rectangle(frame, (x0, y0), (x1, y1), color, 2)
        cv2.putText(frame, label, (x0 + 4, y0 + 14),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.38, color, 1, cv2.LINE_AA)

    def _blit(self, frame_bgr: np.ndarray) -> None:
        tw = self.video_label.winfo_width()
        th = self.video_label.winfo_height()
        if tw < 16 or th < 16:
            return
        fh, fw = frame_bgr.shape[:2]
        scale = min(tw / fw, th / fh)
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        y0, x0 = (th - nh) // 2, (tw - nw) // 2
        self._blit_transform = (scale, x0, y0, fw, fh)
        resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        if nw != tw or nh != th:
            canvas = np.zeros((th, tw, 3), dtype=rgb.dtype)
            canvas[y0:y0 + nh, x0:x0 + nw] = rgb
            rgb = canvas
        self._photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self.video_label.configure(image=self._photo, text='')

    # ------------------------------------------------------------------
    # Object tracking / enhancement
    # ------------------------------------------------------------------
    def _on_draw_btn_press(self, event) -> None:
        # Runs alongside (add='+', not instead of) the button's own internal
        # press handling — just here to capture the modifier state that
        # `command=` callbacks never receive.
        self._draw_box_keep_history = bool(event.state & SHIFT_STATE_MASK)

    def _toggle_draw_mode(self) -> None:
        if self.cap is None:
            return
        keep_history = self._draw_box_keep_history
        self._draw_box_keep_history = False  # consume — never leaks to a later call
        self._draw_mode = not self._draw_mode
        if self._draw_mode:
            # Reacquiring a target always starts with a fresh box, so entering
            # draw mode clears whatever was tracked before — same effect as
            # clicking CLEAR TRACK first, just without the separate click.
            # Shift+click skips that (keep_history=True) for reacquiring
            # mid-analysis without losing the accumulated graphs/CSV data.
            self._clear_tracking(keep_history=keep_history)
            self._set_playing(False)
            self._draw_btn.configure(bg=pt.AMBER, text="⬚ DRAG ON VIDEO TO SELECT")
            self._status_var.set(
                "drag a box around the object to track"
                + (" (history kept)" if keep_history else ""))
        else:
            self._drag_start_disp = None
            self._drag_cur_disp = None
            self._draw_btn.configure(bg=pt.BTNBG, text="⬚ DRAW BOX")
            self._redraw_current_frame()

    def _toggle_stabilize(self) -> None:
        self.stabilize_var.set(not self.stabilize_var.get())
        on = self.stabilize_var.get()
        self._stabilize_btn.configure(
            bg=(pt.GREEN if on else pt.BTNBG), fg=('black' if on else pt.TXTBR),
            text=("\U0001f3af LOCKED TO CENTER" if on else "\U0001f3af LOCK OBJECT TO CENTER"))
        self._redraw_current_frame()

    def _toggle_remove_bg(self) -> None:
        if self.cap is None:
            return
        self.remove_bg_var.set(not self.remove_bg_var.get())
        on = self.remove_bg_var.get()
        self._remove_bg_btn.configure(
            bg=(pt.AMBER if on else pt.BTNBG), fg=('black' if on else pt.TXTBR),
            text=("\U0001f3a8 REMOVING BACKGROUND" if on else "\U0001f3a8 REMOVE BACKGROUND"))
        if on and self._bg_sample_box is None:
            # First activation with no prior position — default near the
            # top-center of frame, a reasonable first guess for "sky".
            default_x = max(0, (self.width - BG_REMOVE_SAMPLE_SIZE) // 2)
            default_y = max(0, int(self.height * 0.08))
            self._bg_sample_box = (default_x, default_y)
        self._update_bg_sample_color()
        self._redraw_current_frame()

    def _move_bg_sample_box(self, xd: int, yd: int) -> None:
        pt_frame = self._display_point_to_frame_point(xd, yd)
        if pt_frame is None:
            return
        x, y = pt_frame
        half = BG_REMOVE_SAMPLE_SIZE / 2.0
        bx = max(0, min(self.width - BG_REMOVE_SAMPLE_SIZE, int(x - half)))
        by = max(0, min(self.height - BG_REMOVE_SAMPLE_SIZE, int(y - half)))
        self._bg_sample_box = (bx, by)
        self._update_bg_sample_color()
        self._redraw_current_frame()

    def _update_bg_sample_color(self) -> None:
        # Re-sampled every call (drag, or once per frame advance while the
        # mode is on) rather than only when the box moves — the box can
        # legitimately sit still while the sky under it keeps changing
        # (clouds drifting, camera panning, sensor noise).
        if self._bg_sample_box is None or self._current_frame_bgr is None:
            self._bg_sample_color = None
            return
        bx, by = self._bg_sample_box
        size = BG_REMOVE_SAMPLE_SIZE
        region = self._current_frame_bgr[by:by + size, bx:bx + size]
        if region.size == 0:
            self._bg_sample_color = None
            return
        self._bg_sample_color = tuple(float(v) for v in region.reshape(-1, 3).mean(axis=0))

    def _reset_remove_bg(self) -> None:
        # A new video means the old box's pixel coordinates and sampled
        # color are both meaningless — reset entirely rather than carry
        # stale state across, same reasoning as _clear_tracking().
        self.remove_bg_var.set(False)
        self._bg_sample_box = None
        self._bg_sample_color = None
        self._bg_drag_active = False
        if hasattr(self, "_remove_bg_btn"):
            self._remove_bg_btn.configure(bg=pt.BTNBG, fg=pt.TXTBR, text="\U0001f3a8 REMOVE BACKGROUND")

    def _display_rect_to_frame_rect(self, x0d: int, y0d: int, x1d: int, y1d: int
                                    ) -> "tuple[float, float, float, float] | None":
        t = self._blit_transform
        if t is None or t[0] <= 0:
            return None
        scale, ox, oy, fw, fh = t
        x0 = max(0.0, min(fw, (min(x0d, x1d) - ox) / scale))
        y0 = max(0.0, min(fh, (min(y0d, y1d) - oy) / scale))
        x1 = max(0.0, min(fw, (max(x0d, x1d) - ox) / scale))
        y1 = max(0.0, min(fh, (max(y0d, y1d) - oy) / scale))
        return (x0, y0, x1 - x0, y1 - y0)

    def _display_point_to_frame_point(self, xd: int, yd: int) -> "tuple[float, float] | None":
        t = self._blit_transform
        if t is None or t[0] <= 0:
            return None
        scale, ox, oy, fw, fh = t
        x = max(0.0, min(fw, (xd - ox) / scale))
        y = max(0.0, min(fh, (yd - oy) / scale))
        return (x, y)

    def _display_point_to_frame_point_strict(self, xd: int, yd: int
                                             ) -> "tuple[float, float] | None":
        """Like _display_point_to_frame_point but returns None outside the
        video rather than clamping to its edge — clamping is right for
        dragging a box, but for hit-testing it would make a click in the
        letterbox bars register on whatever overlay sits against that edge."""
        t = self._blit_transform
        if t is None or t[0] <= 0:
            return None
        scale, ox, oy, fw, fh = t
        x, y = (xd - ox) / scale, (yd - oy) / scale
        if x < 0 or y < 0 or x > fw or y > fh:
            return None
        return (x, y)

    def _on_video_mouse_down(self, event) -> None:
        if self._draw_mode:
            self._drag_start_disp = (event.x, event.y)
            self._drag_cur_disp = (event.x, event.y)
            return
        # Graphs are tested before background sampling: they occupy a
        # specific, visible rect the user is deliberately aiming at, whereas
        # the sample box can be repositioned anywhere else on the frame.
        hit = self._graph_hit_test(event.x, event.y)
        if hit is not None:
            key, mode = hit
            w, h = self._graph_frame_dims()
            self._graph_drag = {'key': key, 'mode': mode,
                                'start': (event.x, event.y),
                                'rect': self._graph_rects_px(w, h)[key]}
            self._graph_raise(key)
            self._redraw_current_frame()
            return
        # Track box comes next — only live while paused (see
        # _track_box_hit_test), so a click during playback falls through to
        # background sampling exactly as it always did.
        if self._track_box_hit_test(event.x, event.y):
            self._track_drag = {'start': (event.x, event.y),
                                'orig_xy': self._track_effective_xy()}
            return
        if self.remove_bg_var.get():
            self._bg_drag_active = True
            self._move_bg_sample_box(event.x, event.y)

    def _on_video_mouse_drag(self, event) -> None:
        if self._draw_mode:
            if self._drag_start_disp is None:
                return
            self._drag_cur_disp = (event.x, event.y)
            self._redraw_current_frame()
            return
        if self._graph_drag is not None:
            self._graph_apply_drag(event.x, event.y)
            return
        if self._track_drag is not None:
            self._apply_track_drag(event.x, event.y)
            return
        if self._bg_drag_active:
            self._move_bg_sample_box(event.x, event.y)

    def _track_box_hit_test(self, xd: int, yd: int) -> bool:
        """Whether a DISPLAY-space point falls inside the current track
        box. Only true while paused: correcting drift only makes sense
        against a still frame, and gating on self.playing means a stray
        click during playback falls through to whatever else is at that
        point (e.g. the background-sample box), exactly as before this
        feature existed."""
        if self.playing or self._draw_mode or self.track_box is None:
            return False
        pt = self._display_point_to_frame_point_strict(xd, yd)
        if pt is None:
            return False
        fx, fy = pt
        bx, by, bw, bh = self._track_effective_box_int()
        return bx <= fx <= bx + bw and by <= fy <= by + bh

    def _apply_track_drag(self, xd: int, yd: int) -> None:
        # Live preview only — just moves the outline while dragging.
        # Re-seeding LK/recapturing the appearance reference happens once,
        # in _reanchor_track_box() on mouse-up, not on every intermediate
        # drag step.
        d = self._track_drag
        t = self._blit_transform
        if d is None or t is None or t[0] <= 0 or self.track_box is None:
            return
        scale = t[0]
        dx = (xd - d['start'][0]) / scale
        dy = (yd - d['start'][1]) / scale
        ox, oy = d['orig_xy']
        tb = self.track_box
        tb.x = max(0.0, min(self.width - tb.w, ox + dx))
        tb.y = max(0.0, min(self.height - tb.h, oy + dy))
        # If this frame was already resolved by an earlier bridging peek,
        # its override would otherwise take precedence over tb.x/y above
        # (see _track_effective_xy) and mask the live drag preview.
        self._track_pos_override.pop(self.frame_idx, None)
        self._redraw_current_frame()

    def _graph_apply_drag(self, xd: int, yd: int) -> None:
        d = self._graph_drag
        t = self._blit_transform
        if d is None or t is None or t[0] <= 0:
            return
        scale = t[0]
        # Deltas are taken from the grab point against the rect captured at
        # mouse-down, so the panel can't creep from accumulated rounding and
        # doesn't jump when a clamp is hit and then backed away from.
        dx = (xd - d['start'][0]) / scale
        dy = (yd - d['start'][1]) / scale
        x, y, gw, gh = d['rect']
        w, h = self._graph_frame_dims()
        if d['mode'] == 'move':
            rect = self._clamp_graph_rect(x + dx, y + dy, gw, gh, w, h)
        else:
            rect = self._clamp_graph_rect(x, y, gw + dx, gh + dy, w, h)
        self._graph_geom[d['key']] = (rect[0] / w, rect[1] / h, rect[2] / w, rect[3] / h)
        self._redraw_current_frame()

    def _on_video_mouse_move(self, event) -> None:
        """Hover cursor only — no redraw, so sweeping the mouse across the
        video never triggers a recomposite of an expensive frame."""
        if self._graph_drag is not None or self._track_drag is not None:
            return
        if self._draw_mode:
            # Box-drawing owns the pointer; drop any stale move/resize cursor
            # left over from hovering a graph before the mode was entered.
            cursor = ''
        else:
            hit = self._graph_hit_test(event.x, event.y)
            if hit is not None:
                cursor = 'sizing' if hit[1] == 'resize' else 'fleur'
            elif self._track_box_hit_test(event.x, event.y):
                cursor = 'fleur'
            else:
                cursor = ''
        if cursor != self._graph_cursor:
            self._graph_cursor = cursor
            self.video_label.configure(cursor=cursor)

    def _on_video_mouse_up(self, event) -> None:
        if self._graph_drag is not None:
            self._graph_drag = None
            self._redraw_current_frame()
            return
        if self._track_drag is not None:
            self._track_drag = None
            self._reanchor_track_box()
            return
        if self._draw_mode:
            if self._drag_start_disp is None:
                return
            rect = self._display_rect_to_frame_rect(*self._drag_start_disp, event.x, event.y)
            self._drag_start_disp = None
            self._drag_cur_disp = None
            self._draw_mode = False
            self._draw_btn.configure(bg=pt.BTNBG, text="⬚ DRAW BOX")
            if rect is None or rect[2] < 8 or rect[3] < 8:
                self._status_var.set("box too small — try again")
                self._redraw_current_frame()
                return
            x, y, w, h = (int(round(v)) for v in rect)
            self._start_tracking((x, y, w, h))
            return
        self._bg_drag_active = False

    def _start_tracking(self, box_xywh: "tuple[int, int, int, int]") -> None:
        x, y, w, h = box_xywh
        self.track_box = BoxTracker((x, y, w, h), self.width, self.height,
                                    frame_bgr=self._current_frame_bgr)
        self.stacker = RollingStacker(w, h, window=self.stack_window_var.get())
        self._last_enhanced_patch = None
        self._last_native_patch = None
        self._stab_center = None  # fresh track — snap, don't slew from a stale anchor
        self._track_pos_override.clear()
        self._track_last_confirmed = (self.frame_idx, self.track_box.x, self.track_box.y)
        self._track_last_confirmed_vel = (0.0, 0.0)  # fresh track, no established velocity yet
        self._track_lost_streak = 0
        # Reseed with the new exclusion box immediately rather than run one
        # more frame with points seeded around the OLD (or no) box position.
        self._bg_flow.reset()
        self._last_bg_vel = None
        if self._current_frame_bgr is not None:
            patch = self._current_frame_bgr[y:y + h, x:x + w]
            if patch.shape[0] == h and patch.shape[1] == w:
                self._last_native_patch = patch.copy()
                self._last_enhanced_patch = self.stacker.push(patch)
        self._track_start_frame_idx = self.frame_idx
        self._track_start_box = (x, y, w, h)
        self._status_var.set(f"tracking {w}x{h} box from frame {self.frame_idx + 1}")
        self._update_track_status()
        self._update_vectorscope()
        self._update_colorbars()
        self._redraw_current_frame()

    def _reanchor_track_box(self) -> None:
        """Finalizes a manual drag-to-correct-drift (see
        _on_video_mouse_up): re-seeds LK tracking and recaptures the
        appearance reference at the box's new position on the current
        frame. Rebuilds the RollingStacker from scratch rather than
        keeping it — its buffered patches are aligned to the OLD, drifted
        position, and averaging them in would just reintroduce the same
        drift into the enhanced view/3D model. Forces the stabilization
        anchor to re-snap rather than slew, same convention
        _advance_tracking already uses for a scrub jump: a manual
        correction IS a jump, just one the user made instead of the
        tracker."""
        if self.track_box is None or self._current_frame_bgr is None:
            return
        self.track_box.reanchor(self._current_frame_bgr)
        self.stacker = RollingStacker(int(self.track_box.w), int(self.track_box.h),
                                      window=self.stack_window_var.get())
        self._stab_center = None
        # A manual correction supersedes whatever a pending bridge thought
        # was true for this frame, and re-anchors where future bridges
        # interpolate FROM — same "this IS a jump" reasoning as the class
        # docstring above gives for the LK/reference reset.
        self._track_pos_override.pop(self.frame_idx, None)
        self._track_last_confirmed = (self.frame_idx, self.track_box.x, self.track_box.y)
        self._track_last_confirmed_vel = (0.0, 0.0)  # matches reanchor()'s own vx/vy reset
        self._track_lost_streak = 0
        self._bg_flow.reset()
        self._last_bg_vel = None
        bx, by, bw, bh = self.track_box.box_int()
        bx = max(0, min(self.width - bw, bx))
        by = max(0, min(self.height - bh, by))
        patch = self._current_frame_bgr[by:by + bh, bx:bx + bw]
        if patch.shape[0] == bh and patch.shape[1] == bw:
            self._last_native_patch = patch.copy()
            self._last_enhanced_patch = self.stacker.push(patch)
        else:
            self._last_native_patch = None
            self._last_enhanced_patch = None
        self._update_track_status()
        self._update_vectorscope()
        self._update_colorbars()
        self._status_var.set("track box repositioned")
        self._redraw_current_frame()

    def _clear_tracking(self, keep_history: bool = False) -> None:
        self.track_box = None
        self.stacker = None
        self._track_start_frame_idx = None
        self._track_start_box = None
        self._last_enhanced_patch = None
        self._last_native_patch = None
        self._stab_center = None
        self._track_pos_override.clear()
        self._track_last_confirmed = None
        self._track_last_confirmed_vel = (0.0, 0.0)
        self._track_lost_streak = 0
        self._bg_flow.reset()
        self._last_bg_vel = None
        if not keep_history:
            # keep_history=True is Shift+DRAW BOX reacquiring a target
            # mid-analysis — the whole point is to keep the accumulated
            # Light Curve/Kinematics/Size-Orientation samples spanning
            # across the old and new track, so the CSV export still reads
            # as one continuous run rather than restarting at frame 0.
            self._analysis_samples.clear()
            self._analysis_run_breaks.clear()
        self._track_status_var.set("no object selected")
        self._update_vectorscope()
        self._update_colorbars()
        self._update_analysis_panels()
        self._redraw_current_frame()

    def _update_track_status(self) -> None:
        if self.track_box is None:
            self._track_status_var.set("no object selected")
        elif self._track_effective_lost():
            self._track_status_var.set("tracking lost — redraw the box")
        else:
            depth = self.stacker.depth() if self.stacker is not None else 0
            window = self.stack_window_var.get()
            self._track_status_var.set(
                f"tracking · {self.track_box.point_count} pts · stack {depth}/{window}")

    def _update_vectorscope(self) -> None:
        if not hasattr(self, "_scope_lbl"):
            return  # called once during _build_rail() before the widget exists yet
        patch = self._last_native_patch if self.track_box is not None else None
        img = _render_vectorscope(patch)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._scope_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._scope_lbl.configure(image=self._scope_photo)

    def _update_colorbars(self) -> None:
        if not hasattr(self, "_colorbar_lbl"):
            return  # called once during _build_rail() before the widget exists yet
        patch = self._last_native_patch if self.track_box is not None else None
        subtract = self.colorbar_subtract_var.get()
        img = _render_colorbars(patch, subtract)
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        self._colorbar_photo = ImageTk.PhotoImage(Image.fromarray(rgb))
        self._colorbar_lbl.configure(image=self._colorbar_photo)
        if patch is not None and patch.size > 0:
            stats = _channel_stats(patch, subtract)
            self._colorbar_readout_var.set(
                "  ".join(f"{name} {avg:.0f}/{peak:.0f}" for name, (avg, peak) in stats.items()))
        else:
            self._colorbar_readout_var.set("—")

    def _on_stack_window_changed(self) -> None:
        if self.stacker is not None:
            self.stacker.window = self.stack_window_var.get()
        self._update_track_status()

    # ------------------------------------------------------------------
    # Interactive clip recording — captures the composited frame as the
    # user plays/scrubs, rather than the EXPORT buttons' offline replay
    # over the whole file. Point is speed: play, hit record, watch the
    # section happen, hit stop — no separate in/out point selection step.
    # ------------------------------------------------------------------
    def _toggle_record_clip(self) -> None:
        if self._recording:
            self._stop_record_clip()
        else:
            self._start_record_clip()

    def _start_record_clip(self) -> None:
        if self.cap is None or self.video_path is None:
            messagebox.showinfo("Record Clip", "Open a video first.")
            return
        if self._pip_exporting:
            messagebox.showinfo("Record Clip", "Wait for the current export to finish first.")
            return
        default_name = f"{self.video_path.stem}_clip_{datetime.now().strftime('%H%M%S')}.mp4"
        out = filedialog.asksaveasfilename(
            title="Record clip",
            initialdir=str(self.video_path.parent),
            initialfile=default_name, defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4")])
        if not out:
            return
        out_path = Path(out)
        tmp_path = out_path.with_name(out_path.stem + "_rawtmp.mp4")
        writer = _open_record_writer(tmp_path, self.fps, (self.width, self.height))
        if not writer.isOpened():
            messagebox.showerror("Record Clip", "Couldn't open output writer.")
            return

        self._record_writer = writer
        self._record_path = out_path
        self._record_tmp_path = tmp_path
        self._record_fps = self.fps
        self._record_frame_count = 0
        self._recording = True
        self._record_btn.configure(text="⏹ STOP RECORDING", bg=pt.RED, fg='white')
        self._status_var.set(f"recording to {out_path.name}")
        # Write whatever's already on screen immediately, so a record then
        # instant stop (e.g. while paused) still captures at least one frame.
        self._write_record_frame()

    def _stop_record_clip(self, sync: bool = False) -> None:
        if not self._recording:
            return
        self._recording = False
        writer = self._record_writer
        self._record_writer = None
        if writer is not None:
            writer.release()
        self._record_btn.configure(text="⏺ RECORD CLIP", bg=pt.BTNBG, fg=pt.TXTBR)

        count = self._record_frame_count
        tmp_path = self._record_tmp_path
        out_path = self._record_path
        fps = self._record_fps
        self._record_tmp_path = None
        self._record_path = None
        if count == 0 or tmp_path is None or out_path is None:
            if tmp_path is not None:
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            self._status_var.set("recording cancelled — no frames captured")
            return

        self._status_var.set(f"finalizing {out_path.name}…")
        if sync:
            # Only from _on_close(), where the app is shutting down right
            # after this call — a background thread might never get to run.
            result_path, error = self._finalize_record_clip_file(tmp_path, out_path, fps)
            if error is None:
                self._status_var.set(f"clip saved: {result_path.name}")
        else:
            threading.Thread(target=self._finalize_record_clip_worker,
                             args=(tmp_path, out_path, fps), daemon=True).start()

    def _finalize_record_clip_file(self, tmp_path: Path, out_path: Path, fps: float
                                   ) -> "tuple[Path | None, str | None]":
        # Same raw-mp4v -> ffmpeg-reencode-or-fall-back pattern as the
        # PIP export worker, just returning the result instead of posting it
        # via root.after (so this one function serves both the threaded
        # and the synchronous-on-close callers).
        ffmpeg = find_ffmpeg()
        final_ok = False
        if ffmpeg:
            try:
                # fps is the value verified/snapshotted from the ORIGINAL
                # source when recording started — pinning the re-encode to
                # it (rather than letting clean_video() re-derive fps from
                # this self-authored tmp_path) is what guarantees the saved
                # clip's timing matches the source video, not a re-guess of
                # our own intermediate's container metadata.
                final_ok = clean_video(tmp_path, out_path, ffmpeg, disable_bar=True, fps=fps)
            except Exception:
                final_ok = False
        if final_ok:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            return out_path, None
        try:
            tmp_path.replace(out_path)
        except OSError as e:
            return None, str(e)
        return out_path, None

    def _finalize_record_clip_worker(self, tmp_path: Path, out_path: Path, fps: float) -> None:
        result_path, error = self._finalize_record_clip_file(tmp_path, out_path, fps)
        self.root.after(0, self._record_clip_done, result_path, error)

    def _record_clip_done(self, out_path: "Path | None", error: "str | None") -> None:
        if error is not None:
            self._status_var.set(f"clip save failed: {error}")
            messagebox.showerror("Record Clip failed", error)
            return
        self._status_var.set(f"clip saved: {out_path.name}")
        _reveal_in_folder(out_path)

    # ------------------------------------------------------------------
    # PIP export — a standalone clip of just the zoomed/enhanced tracked
    # region, replayed independently from the track's start point the same
    # way the main export replays the trail engine and BoxTracker: fresh
    # instances in the worker thread, snapshotting settings up front rather
    # than reading live UI/tracker state mid-run.
    # ------------------------------------------------------------------
    def _on_export_pip(self) -> None:
        if self.cap is None or self.video_path is None:
            messagebox.showinfo("Export PIP", "Open a video first.")
            return
        if self.track_box is None or self._track_start_box is None:
            messagebox.showinfo("Export PIP", "Draw a box around an object to track first.")
            return
        if self._pip_exporting or self._recording:
            return
        default_name = self.video_path.stem + "_pip.mp4"
        out = filedialog.asksaveasfilename(
            title="Export tracked object PIP",
            initialdir=str(self.video_path.parent),
            initialfile=default_name, defaultextension=".mp4",
            filetypes=[("MP4 video", "*.mp4")])
        if not out:
            return

        self._set_playing(False)
        self._pip_exporting = True
        self._pip_export_btn.configure(text="… EXPORTING PIP 0%", state='disabled')
        self._open_btn.configure(state='disabled')

        src_path = self.video_path
        start_idx = self._track_start_frame_idx
        box_xywh = self._track_start_box
        stack_window = self.stack_window_var.get()
        pip_fraction = self.pip_size_var.get() / 100.0
        detail_pct = self.pip_detail_var.get()
        # Snapshot the live sampled color once, same as every other export
        # setting — not re-sampled per frame during the replay, so a clip
        # spanning a big sky-color shift (rare) won't track it, but that's
        # the same simplicity/consistency trade-off already made for every
        # other export-time setting in this app.
        bg_remove_color = self._bg_sample_color if self.remove_bg_var.get() else None
        bg_remove_strength_pct = self.remove_bg_strength_var.get()
        threading.Thread(target=self._pip_export_worker,
                         args=(Path(out), src_path, start_idx, box_xywh, stack_window,
                              pip_fraction, detail_pct, bg_remove_color, bg_remove_strength_pct),
                         daemon=True).start()

    def _pip_export_worker(self, out_path: Path, src_path: Path, start_idx: int,
                           box_xywh: "tuple[int, int, int, int]", stack_window: int,
                           pip_fraction: float, detail_pct: int = 0,
                           bg_remove_color: "tuple[float, float, float] | None" = None,
                           bg_remove_strength_pct: int = BG_REMOVE_STRENGTH_DEFAULT_PCT) -> None:
        cap = cv2.VideoCapture(str(src_path))
        if not cap.isOpened():
            self.root.after(0, self._pip_export_done, None, "couldn't reopen source file")
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = max(1, int(cap.get(cv2.CAP_PROP_FRAME_COUNT)))
        size = int(max(PIP_MIN_SIZE, min(PIP_MAX_SIZE, min(w, h) * pip_fraction)))
        export_size = size * PIP_EXPORT_UPSCALE

        tmp_path = out_path.with_name(out_path.stem + "_rawtmp.mp4")
        writer = _open_record_writer(tmp_path, fps, (export_size, export_size))
        if not writer.isOpened():
            cap.release()
            self.root.after(0, self._pip_export_done, None, "couldn't open output writer")
            return

        tracker: "BoxTracker | None" = None
        stacker: "RollingStacker | None" = None
        i = 0
        written = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if i >= start_idx:
                    if tracker is None:
                        tracker = BoxTracker(box_xywh, w, h, frame_bgr=frame)
                        stacker = RollingStacker(box_xywh[2], box_xywh[3], window=stack_window)
                    else:
                        tracker.update(frame)
                    last_patch = None
                    if not tracker.lost:
                        bx, by, bw, bh = tracker.box_int()
                        bx = max(0, min(w - bw, bx))
                        by = max(0, min(h - bh, by))
                        patch = frame[by:by + bh, bx:bx + bw]
                        if patch.shape[0] == bh and patch.shape[1] == bw:
                            last_patch = stacker.push(patch)
                    pip_frame = _render_pip_interior(export_size, export_size, last_patch, tracker.lost,
                                                     detail_pct=detail_pct, bg_remove_color=bg_remove_color,
                                                     bg_remove_strength_pct=bg_remove_strength_pct)
                    writer.write(pip_frame)
                    written += 1
                i += 1
                if i % 5 == 0 or i == total:
                    self.root.after(0, self._pip_export_progress, i, total)
        finally:
            writer.release()
            cap.release()

        if written == 0:
            try:
                tmp_path.unlink()
            except OSError:
                pass
            self.root.after(0, self._pip_export_done, None, "no frames after the track's start point")
            return

        ffmpeg = find_ffmpeg()
        final_ok = False
        if ffmpeg:
            try:
                # Same fps-pinning reasoning as Record Clip's finalize step:
                # `fps` here was read straight from the reopened source file
                # (line ~4073), so pinning the re-encode to it keeps the PIP
                # export's timing tied to the source, not to whatever this
                # process's own raw intermediate happens to be tagged with.
                final_ok = clean_video(tmp_path, out_path, ffmpeg, disable_bar=True, fps=fps)
            except Exception:
                final_ok = False
        if final_ok:
            try:
                tmp_path.unlink()
            except OSError:
                pass
        else:
            try:
                tmp_path.replace(out_path)
            except OSError as e:
                self.root.after(0, self._pip_export_done, None, str(e))
                return
        self.root.after(0, self._pip_export_done, out_path, None)

    def _pip_export_progress(self, done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 0
        self._pip_export_btn.configure(text=f"… EXPORTING PIP {pct}%")

    def _pip_export_done(self, out_path: "Path | None", error: "str | None") -> None:
        self._pip_exporting = False
        self._pip_export_btn.configure(text="\U0001f50e EXPORT PIP VIDEO", state='normal')
        self._open_btn.configure(state='normal')
        if error is not None:
            self._status_var.set(f"PIP export failed: {error}")
            messagebox.showerror("Export PIP failed", error)
            return
        self._status_var.set(f"PIP exported {out_path.name}")
        _reveal_in_folder(out_path)

    # ------------------------------------------------------------------
    def _on_close(self) -> None:
        self._closing = True
        self._set_playing(False)
        if self._recording:
            self._stop_record_clip(sync=True)
        if self.cap is not None:
            self.cap.release()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    VideoAnalyzerApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
