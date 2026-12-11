#!/usr/bin/env python3
"""
PODS (ProPixel Optical Detection System) - Detect flashes, streaks, and orbs
in night-sky video.

Night-mode counterpart to ODS.py. Same overall pipeline, full feature parity
(file mode, RTSP/USB streaming, heuristics window with graph, snapshot, alerts,
adaptive threshold, GUI launcher) - but the detection logic is tuned for
bright transient events against dark sky rather than dark moving objects
against bright sky:

  - Signed brightness difference (curr - bg, not abs) so only BRIGHTENING
    triggers detection. A bird occulting a star, or a cloud temporarily
    dimming the scene, is silently ignored.
  - Slow background adaptation so stars stay baked into the model.
  - Track classification: every surviving track is tagged as
    Single Flash / Multi-Flash / Streak / Steady / Aircraft - visible in
    the heuristics window, the console summary, and the output filename.
  - Aircraft rejection by continuity + linear velocity (anti-collision
    strobes are caught by the existing persistence filter, on by default).

Targets this script is designed to catch:
  - Single bright flash (1-3 frames at one location)
  - Multi-flash pulses at the same location (orb-like behavior)
  - Short streaks (meteors, fast-moving point sources)
  - Slow-moving steady orbs

Targets it intentionally rejects (or you can tune to catch):
  - Aircraft (continuous, long, linear motion)
  - Anti-collision strobes (regular ~1 Hz periodic flashing)
  - Stars (stationary, baked into background model)

Usage:
    python PODS.py                                # scan current folder for *.mp4
    python PODS.py path/to/video.mp4              # process a single file
    python PODS.py path/to/folder                 # batch a folder (top level)
    python PODS.py path/to/folder --recursive     # batch a whole directory tree
    python PODS.py --stream rtsp://192.168.50.140/ch0/stream0    # live RTSP
    python PODS.py --stream 0                                    # webcam
    python PODS.py --list-cameras                                # find USB cameras
    python PODS.py --stream-name zv-e1 --display --heuristics    # ZV-E1 + UI

Same flag set as ODS.py. Defaults are night-tuned: lower min-area, faster
flash threshold, persistence filter ON to catch strobes, cloud mask OFF.

Run with --help for all options.
"""


from __future__ import annotations

import argparse
import json
import math
import os
import queue
import re
import shutil
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

try:
    from PIL import Image as _PILImage, ImageDraw as _PILImageDraw, ImageFont as _PILImageFont
    _PIL_OK = True
except Exception:
    _PIL_OK = False

# tkinter is in the Python stdlib but the import is wrapped because some
# minimal Python builds ship without it. The GUI/heuristic window degrade
# gracefully if it's missing.
try:
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    TK_AVAILABLE = True
except ImportError:
    TK_AVAILABLE = False
    tk = None  # type: ignore
    ttk = None  # type: ignore
    filedialog = None  # type: ignore
    messagebox = None  # type: ignore

# Image + ImageTk are needed to render the live video feed *inside* the
# heuristics window (the combined Live + Heuristics view): _paint_frame()
# converts each panel with Image.fromarray()/Image.BILINEAR before handing
# it to ImageTk.PhotoImage. Both depend on Pillow, so they're imported
# together and guarded: if unavailable, the combined view degrades
# gracefully to a standalone cv2.imshow window instead of crashing.
try:
    from PIL import Image, ImageTk
    IMAGETK_AVAILABLE = True
except Exception:
    IMAGETK_AVAILABLE = False


# =============================================================================
# TUNING CONSTANTS
# =============================================================================
# Edit these values to adjust detection behavior without using CLI flags.
# CLI flags still work and override these defaults for a single run.
# =============================================================================

# --- Motion detection sensitivity ---
# Night mode looks for BRIGHTENING events (positive signed difference from
# background). A higher threshold than day mode because we want only clear
# bright signals, not faint motion against blue sky.
DEFAULT_THRESHOLD = 0.1

# Named sensitivity presets shown in the heuristics window's Sensitivity
# dropdown. Kept in sync with do.py's SENSITIVITY_LEVELS (same names, same
# threshold values) so the operator sees identical behavior whether they're
# adjusting sensitivity from do.py's TELE/WIDE panels or from this window.
SENSITIVITY_LEVELS = [
    ("Extreme", 0.01),
    ("High",    0.02),
    ("Normal",  0.04),
    ("Low",     0.06),
    ("Minimal", 0.10),
]
SENSITIVITY_BY_NAME = dict(SENSITIVITY_LEVELS)
DEFAULT_SENSITIVITY = "Normal"

# Default starting position for the live manual-threshold override in the
# heuristics window (independent of the CLI --threshold / DEFAULT_THRESHOLD
# used by detection's fixed/adaptive logic). Kept in sync with the "Normal"
# sensitivity preset above.
MANUAL_THRESHOLD_DEFAULT = SENSITIVITY_BY_NAME[DEFAULT_SENSITIVITY]

# --- Object size filtering (pixels) ---
# Night targets span a huge range:
#   - Distant orb / star-sized: 1-3 px
#   - Aircraft strobe at altitude: 5-30 px
#   - Close orb / "baseball down by the ground": hundreds of px
DEFAULT_MIN_AREA = 2              # 1px would be a hot-pixel; 2 catches stars
DEFAULT_MAX_AREA = 2000           # Generous - lets close objects through
DEFAULT_MIN_WIDTH = 0             # Reject narrower bboxes (0 = disabled)
DEFAULT_MIN_HEIGHT = 0            # Reject shorter bboxes (0 = disabled)
DEFAULT_MAX_WIDTH = 0             # Reject wider bboxes  (0 = disabled)
DEFAULT_MAX_HEIGHT = 0            # Reject taller bboxes (0 = disabled)

# --- Frame-edge mask ---
# Compressed-video noise and sensor artifacts cluster near the frame
# perimeter (interlacing tearing, codec block boundaries, USB capture
# black bars). Pixels within this many of the frame edge are forced to
# zero in the motion mask, so detections there are silently dropped.
# Set to 0 to disable.
DEFAULT_EDGE_MASK = 20            # pixels excluded along each edge

# --- User-drawn exclusion regions ---
# When processing files, the user can draw rectangles on a preview frame
# to exclude regions of the frame from detection (e.g. areas where people
# walk past, blinking lights, etc.). The motion mask is forced to zero
# inside each region. Saved alongside the video as <video>.exclusion.json.
# The editor opens on every run when enabled; any saved regions are
# pre-loaded so the user can ACCEPT to reuse them or adjust them as
# needed. Use --no-mask-editor to skip the prompt and reuse the saved
# mask silently. Stream mode bypasses this entirely (no representative
# frame to mask on).
DEFAULT_MASK_EDITOR = False       # Off by default; enable per-run if wanted
DEFAULT_MASK_PREVIEW_FRAME = 120  # Which frame to show in the editor
MASK_EDITOR_WINDOW_NAME = "Exclusion Mask Editor - draw regions to ignore"
MASK_EDITOR_MAX_DIM = 1280        # Cap window size for very large videos

# --- Track-quality filtering ---
# A *single* bright frame at a location is meaningful at night (single flash),
# so min-duration must allow a track of 1. Min-displacement of 0 keeps
# stationary flashes / steady orbs.
DEFAULT_MIN_DURATION = 1          # Track must persist this many frames
DEFAULT_MIN_DISPLACEMENT = 0.0    # 0 = stationary flashes are kept

# --- Tracker behavior ---
DEFAULT_MAX_MISSES = 20           # Frames a track survives without re-detection
DEFAULT_MAX_MATCH_DIST = 200      # Max pixel gap for detection->track matching
PREDICT_VELOCITY_WINDOW = 5       # Frames used to estimate track velocity for
                                  # match prediction. Larger = smoother but
                                  # less responsive to direction changes.

# --- Post-hoc track fragment merging ---
# After Pass 1, scan for tracks where Track B's start position is consistent
# with Track A's velocity-extrapolated position. Such fragments are merged
# into a single continuous track. Solves the case where a fast-moving real
# object gets fragmented across many short tracks because each one dies
# before accumulating enough observations to bootstrap velocity prediction.
DEFAULT_MERGE_FRAGMENTS = True
DEFAULT_MERGE_MAX_GAP = 30        # Max frame gap from A's end to B's start
DEFAULT_MERGE_MAX_DIST = 250      # Max pixel distance from A's prediction to B's start

# --- Background model ---
# Night mode uses a slower learning rate so stationary stars stay locked
# into the background. A faster rate would have stars "fade in" and
# generate false detections every time the bg estimate caught up.
DEFAULT_BG_ALPHA = 0.005          # Background learning rate (slower than day)
DEFAULT_WARMUP = 90               # Longer warmup so star/sensor noise stabilizes

# --- Output rendering ---
DEFAULT_CROP_SIZE = 384           # Output clip size (square, pixels)
FRAME_LABEL_FONT_SCALE = 0.5      # Frame-number text size (was 0.4)
FRAME_LABEL_FONT_THICKNESS = 1    # Frame-number text thickness (was 2)

# --- Analysis downscale ---
# Resize each frame to this fraction of its source resolution before all GPU
# work: CLAHE, Gaussian blur, background subtraction, morphology, mask
# transfer, and findContours. Detected bounding boxes are scaled back up to
# source coordinates before tracking and clip-writing, so output clips are
# always full-resolution.
#
# Rule of thumb for 4K 1:1 footage:
#   1.0  → full 4K   → ~3-4 fps   (GPU-limited)
#   0.5  → 1080p     → ~15-20 fps (recommended)
#   0.25 → 540p      → ~40+ fps   (very fast, fine for large objects)
#
# Single-frame point-source flashes are NOT affected by downscaling because
# a 1-2 px object at 4K becomes a 0.5-1 px object at 1080p — still above the
# DEFAULT_MIN_AREA of 2 and still detectable. Detection quality is essentially
# unchanged for any object larger than a hot pixel.
DEFAULT_ANALYSIS_SCALE = 0.5

# --- Decode sanity ---
# If Pass 1 reads fewer than this fraction of the container's reported frame
# count, warn that decoding likely failed early and suggest --clean.
FRAME_COUNT_WARNING_RATIO = 0.95

# --- Adaptive thresholding ---
# When enabled, the script measures per-frame noise and adjusts the motion
# threshold automatically. Useful when processing videos shot on different
# cameras / conditions that have very different noise floors.
DEFAULT_ADAPTIVE = True           # Master switch (also via --adaptive flag)
DEFAULT_ADAPTIVE_SIGMA = 8.0      # Threshold = mean(diff) + sigma * std(diff).
                                  # Higher = stricter (fewer detections, less noise).
ADAPTIVE_EMA_ALPHA = 0.05         # How f3ast the threshold tracks scene changes.
                                  # 0.05 = ~20-frame smoothing window.
ADAPTIVE_MIN_THRESHOLD = 0.04     # Hard floor (prevents adapting to ~0)
ADAPTIVE_MAX_THRESHOLD = 0.5      # Hard ceiling (prevents adapting too high)

# --- Per-frame detection cap (noise-spike safety valve) ---
# If a single frame produces more than this many raw detections, the entire
# frame is discarded as a probable noise spike. 0 disables the cap.
DEFAULT_MAX_DETECTIONS = 15

# --- Real-time contrast enhancement (applied to analysis frames only) ---
# Boosts faint objects above the noise floor before background subtraction.
# Output clips remain the original (unenhanced) footage so visual review
# isn't biased by enhancement artifacts.
#
#   "none"   - no enhancement (default)
#   "gamma"  - GPU power-curve transform. Cheap, single-parameter.
#              gamma < 1 lifts shadows (good for dark objects in bright sky).
#              gamma > 1 crushes shadows (good for bright objects on dark sky).
#   "clahe"  - Contrast Limited Adaptive Histogram Equalization. CPU only,
#              ~5-15 ms/frame on 4K. Best quality for sky footage by far.
DEFAULT_ENHANCE = "none"
DEFAULT_GAMMA = 0.7
DEFAULT_CLAHE_CLIP = 2.0          # CLAHE contrast clip limit (1-4 typical)
DEFAULT_CLAHE_TILE = 8            # CLAHE tile grid is N x N

# --- Difference of Gaussians (DoG) enhancement ---
# DoG is a bandpass filter: it subtracts a wider Gaussian blur from a
# narrower one, suppressing both low-frequency background gradients
# (sky brightness, cloud texture) AND high-frequency pixel noise.
# What remains is the mid-frequency band that contains small discrete
# objects — point sources, aircraft dots, slow-moving orbs.
#
# Conceptually: DoG(frame) = Gaussian(σ1) - Gaussian(σ2), σ1 < σ2.
# The output is then normalized to [0, 1] so it feeds the background-
# subtraction pipeline unchanged.
#
# Tuning guide:
#   σ1 (inner)  controls what the filter is sensitive to.
#               Smaller σ1 = sensitive to finer detail.
#               1.0 is good for single-pixel dots.
#               2.0 catches slightly larger blobs (birds at altitude).
#   σ2 (outer)  controls how much background is suppressed.
#               Should be 3-6× σ1. Larger σ2 = more cloud suppression.
#               Too large and you lose the object signal.
#   Kernel size is auto-derived as ceil(σ2 * 6) | 1 (always odd).
#
# Recommended starting point for a white dot against blue/white sky:
#   --dog-sigma1=1.0 --dog-sigma2=4.0
DEFAULT_DOG_SIGMA1 = 1.0          # Inner Gaussian σ (object scale)
DEFAULT_DOG_SIGMA2 = 4.0          # Outer Gaussian σ (background scale)

# --- Day mode overrides ---
# When --day-mode is active these defaults apply unless the user has
# explicitly overridden them with their own CLI flag.
DAY_BG_ALPHA           = 0.02    # Faster bg adaptation (sky changes faster than stars)
DAY_WARMUP             = 30      # Shorter warmup
DAY_THRESHOLD          = 0.05    # Lower base threshold (dark objects have less contrast)
DAY_ADAPTIVE_SIGMA     = 6.0     # Less strict adaptive sigma
DAY_MAX_AREA           = 20000   # Larger objects visible in daylight
DAY_PERSISTENCE_FILTER = False   # Off: birds/planes don't linger at one pixel

# --- Live display window (visualization during analysis) ---
# Opens a CV2 window showing the current frame with track overlays plus
# (optionally) the motion mask. Useful for tuning thresholds and verifying
# the tracker is following real objects. Adds a few ms per frame.
DEFAULT_DISPLAY = True           # Master switch (also via --display flag)
DEFAULT_DISPLAY_MAX_DIM = 1280   # Largest dimension (px) the panel uses
DEFAULT_DISPLAY_MASK = False     # Side-by-side motion-mask panel

# --- Cloud / atmospheric vapor rejection ---
# Two complementary filters that target slow, soft-edged atmospheric noise:
#
#   Edge sharpness: per-detection check on contour boundary gradient.
#     Clouds have gradient (soft) boundaries with low Sobel magnitude.
#     Solid objects have crisp boundaries with high Sobel magnitude.
#     Typical useful values: 0.02 (gentle) - 0.08 (aggressive). 0 = disabled.
#
#   Velocity floor: per-track check on average centroid speed.
#     Atmospheric vapor drifts at ~0.5-2 px/frame at long distances.
#     Aircraft / drones / UAPs travel at 5-50+ px/frame.
#     Typical useful values: 0.5 (gentle) - 2.0 (aggressive). 0 = disabled.
#
# Stack them for tougher rejection, or use either alone. Both default to 0
# so existing behavior is preserved unless you opt in.
DEFAULT_MIN_EDGE_STRENGTH = 0.0
DEFAULT_MIN_VELOCITY = 0.0

# --- Cloud region masking (segment-and-exclude approach) ---
# When enabled, builds a per-frame cloud-region mask using HSV
# characteristics (bright + low-saturation), then drops any motion
# detection whose centroid falls inside the masked region.
#
# The mask is rebuilt every N frames (clouds move slowly) so the cost
# averages out to a few ms per frame even at 4K.
#
# Limitations: the HSV heuristic catches white/gray clouds against blue
# sky reliably. It struggles with overcast scenes (entire frame is bright)
# and dark storm clouds. For those, the per-detection edge-strength filter
# (--min-edge-strength) is a better fit, or a custom-trained ML model.
DEFAULT_MASK_CLOUDS = False
DEFAULT_CLOUD_BRIGHTNESS = 180     # V channel min (0-255). Lower = more aggressive.
DEFAULT_CLOUD_SATURATION = 40      # S channel max (0-255). Higher = more aggressive.
DEFAULT_CLOUD_DILATE = 15          # Pixels to expand mask edges (covers halos)
DEFAULT_CLOUD_MIN_AREA = 5000      # Connected regions below this aren't clouds.
                                   # Prevents tiny bright specks (a plane in
                                   # daylight) from being misclassified.
DEFAULT_CLOUD_REFRESH = 15         # Rebuild the mask every N frames

# --- Motion persistence filter (rejects contrails, smoke, dust trails) ---
# Maintains a per-pixel "persistence" heatmap that increments each frame a
# pixel shows motion and decays slowly otherwise. Real flying objects pass
# through quickly so persistence stays low at any given pixel; contrails
# and other lingering motion artifacts saturate the map. Detections whose
# centroid lands on a high-persistence pixel are rejected.
#
# Tuning rule of thumb at 30fps:
#   decay 0.995, threshold 0.4 -> ~5 seconds of continuous motion
#                                 at the same spot before rejection kicks in
#   decay 0.99, threshold 0.4  -> ~1.5 seconds (more aggressive)
#   decay 0.998, threshold 0.4 -> ~12 seconds (more forgiving)
#
# Night-mode default is ON because aircraft anti-collision strobes produce
# repetitive flashes at the same location - the persistence filter catches
# them naturally after ~5 seconds.
DEFAULT_PERSISTENCE_FILTER = True
DEFAULT_PERSISTENCE_DECAY = 0.995
DEFAULT_PERSISTENCE_THRESHOLD = 0.4

# --- Aircraft rejection (night mode specific) ---
# A surviving track is classified as "aircraft" and rejected if it's been
# continuously detected (no observation gaps) for many frames AND its motion
# is approximately linear. Real night targets are flashes (brief, gappy)
# or streaks (brief, fast); only aircraft show persistent linear motion.
DEFAULT_REJECT_AIRCRAFT = False
DEFAULT_AIRCRAFT_MIN_DURATION = 60       # frames of continuous detection (~2 sec)
DEFAULT_AIRCRAFT_LINEARITY = 0.85        # 0-1; how straight the path must be
                                         # (1.0 = perfectly linear, 0 = no constraint)

# --- Track classification thresholds (informational tagging) ---
# Used to label each surviving track in the output filename and the
# heuristics window. These don't affect filtering on their own.
CLASSIFY_FLASH_MAX_FRAMES = 3            # <= this many frames = single flash
CLASSIFY_STREAK_MIN_VELOCITY = 5.0       # px/frame to qualify as a streak
CLASSIFY_STREAK_MAX_FRAMES = 20          # streaks are brief by definition

# --- Live streaming (RTSP / HTTP / webcam) ---
# When --stream URL is given, the script bypasses file-based processing
# entirely and processes a live source until Ctrl+C, 'q' in the display
# window, or --stream-max-duration is reached.
#
# Differences from file mode: no two-pass design (clips written inline as
# tracks complete), no fragment merging (which would require knowing the
# whole stream), no progress-bar with ETA (replaced by a periodic status
# line), no source cleaning. Reconnection is automatic on dropped streams.
DEFAULT_STREAM_MAX_RETRIES = 10        # consecutive read failures before giving up
DEFAULT_STREAM_RETRY_BACKOFF = 1.0     # seconds between retries (capped at 5s)
DEFAULT_STREAM_MAX_DURATION = 0        # 0 = run until interrupted
DEFAULT_STREAM_STATUS_INTERVAL = 5.0   # seconds between status-line prints
DEFAULT_STREAM_RTSP_TCP = True         # force TCP transport (more reliable than UDP)
DEFAULT_STREAM_RECORD = False          # record raw stream to disk alongside clips
DEFAULT_STREAM_OPEN_TIMEOUT = 8.0      # seconds to wait for the initial connect
                                       # before giving up (cv2.VideoCapture has no
                                       # built-in timeout for a dead RTSP/webcam
                                       # source and can otherwise block forever)

# --- USB camera capture (--stream <index>) ---
# When --stream is an integer, the script opens an OS-level webcam. Modern
# mirrorless cameras (Sony ZV-E1, A7 IV, FX3 etc.) appear as UVC webcams
# when set to USB Streaming mode and accept these same controls.
#
# Defaults of 0 mean "use whatever the camera/OS picks." That's usually
# 720p or 1080p - explicit values are needed to unlock 4K on cameras that
# support it.
DEFAULT_STREAM_WIDTH = 0               # Requested capture width (0 = camera default)
DEFAULT_STREAM_HEIGHT = 0              # Requested capture height (0 = camera default)
DEFAULT_STREAM_FPS = 0                 # Requested capture fps (0 = camera default)
DEFAULT_STREAM_FOURCC = "MJPG"         # Codec hint - critical for 4K USB
                                       # ("" = no hint, use camera default)
DEFAULT_STREAM_BACKEND = "auto"        # auto / dshow / msmf / v4l2 / avfoundation
DEFAULT_STREAM_NAME = None             # When set, find device by name substring
                                       # instead of using a numeric index

# --- Audible alert on confirmed detection (stream mode) ---
# When --alert is on, a sound plays the first time each track satisfies
# the confirmation criteria below. Each track ID alerts at most once.
# A global cooldown rate-limits alerts so a burst of confirmations doesn't
# stack into a continuous beep.
DEFAULT_ALERT = False
DEFAULT_ALERT_FRAMES = 15               # Track must persist this many frames
DEFAULT_ALERT_DISPLACEMENT = 20.0       # AND have moved this many pixels
DEFAULT_ALERT_COOLDOWN = 5              # Seconds between alerts (global)
DEFAULT_ALERT_SOUND = "../../scriptfiles/Alert.wav"             # Path to custom WAV/MP3, or None for
                                      

# --- Heuristic monitor window (--heuristics) ---
# Opens a tkinter window alongside the OpenCV display, showing live
# diagnostic info that's hard to read off the main video panel: per-track
# table with age / displacement / velocity, current threshold, fps, etc.
# The detection loop pushes updates onto a thread-safe queue; the tkinter
# main loop drains and renders them. The detection loop never blocks on
# the UI even if the window stalls.
DEFAULT_HEURISTICS = False
HEURISTICS_UPDATE_INTERVAL_MS = 200      # tkinter polls the queue this often
# Combined Live + Heuristics view: how often the embedded video label is
# repainted from the newest pushed frame. Runs on its own (faster) after()
# chain so the preview stays smooth while stats refresh at the slower rate
# above. ~33ms ≈ 30 fps cap on the preview; detection runs at its own rate.
HEURISTICS_VIDEO_INTERVAL_MS = 33
HEURISTICS_MAX_TRACK_ROWS = 20           # Max rows shown in the track table
HEURISTICS_GRAPH_SAMPLE_INTERVAL = 1.0   # Seconds between graph data points
HEURISTICS_GRAPH_INITIAL_WINDOW = 3600   # Seconds visible at start (1 hour)
HEURISTICS_GRAPH_HEIGHT_PX = 280         # Tk Canvas height
HEURISTICS_GRAPH_WIDTH_PX = 576          # Tk Canvas width (was 720, -20%)
HEURISTICS_GRAPH_BG = "#0d0d0d"          # canvas background
HEURISTICS_GRAPH_GRID = "#222a30"        # gridlines
HEURISTICS_GRAPH_AXIS = "#3a4a55"        # zero line + outer frame
HEURISTICS_GRAPH_ABOVE = "#33ff99"       # active-tracks line (above zero)
HEURISTICS_GRAPH_ABOVE_FILL = "#1a4d33"  # softer fill under active line
HEURISTICS_GRAPH_BELOW = "#ff5544"       # discarded-tracks line (below zero)
HEURISTICS_GRAPH_BELOW_FILL = "#4d1a1a"  # softer fill below zero line


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Detect and track flying objects in sky videos using CUDA.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("video", type=Path, nargs="?", default=None,
                   help="Path to a video file or a folder. If omitted, "
                        "scans the current folder for .mp4 files.")
    p.add_argument("-r", "--recursive", action="store_true",
                   help="When the input is a folder, scan the entire "
                        "directory tree (all subfolders) for videos, not "
                        "just the top level. Also widens the accepted "
                        "extensions beyond .mp4 (mov/mkv/avi/ts/...).")
    p.add_argument("-o", "--output", type=Path, default=Path("./LiveDetect"),
                   help="Output directory for cropped tracking clips "
                        "(relative to the folder this script is run from)")
    p.add_argument("--crop-size", type=int, default=DEFAULT_CROP_SIZE,
                   help="Output crop size in pixels (square)")
    p.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                   help="Motion detection threshold in [0,1]; lower = more sensitive")
    p.add_argument("--min-area", type=int, default=DEFAULT_MIN_AREA,
                   help="Minimum object bounding-box area (pixels) to keep")
    p.add_argument("--max-area", type=int, default=DEFAULT_MAX_AREA,
                   help="Maximum object bounding-box area (pixels) to keep")
    p.add_argument("--min-width", type=int, default=DEFAULT_MIN_WIDTH,
                   help="Reject bboxes narrower than this (pixels). 0 = disabled")
    p.add_argument("--min-height", type=int, default=DEFAULT_MIN_HEIGHT,
                   help="Reject bboxes shorter than this (pixels). 0 = disabled")
    p.add_argument("--max-width", type=int, default=DEFAULT_MAX_WIDTH,
                   help="Reject bboxes wider than this (pixels). 0 = disabled")
    p.add_argument("--max-height", type=int, default=DEFAULT_MAX_HEIGHT,
                   help="Reject bboxes taller than this (pixels). 0 = disabled")
    p.add_argument("--edge-mask", type=int, default=DEFAULT_EDGE_MASK,
                   help="Suppress detections within this many pixels of the "
                        "frame edge. Filters compression artifacts, sensor "
                        "borders, and USB capture black bars. 0 = disabled.")
    p.add_argument("--mask-editor", action="store_true",
                   default=DEFAULT_MASK_EDITOR,
                   help="Before processing each video file, open an editor "
                        "showing a preview frame so you can draw exclusion "
                        "regions (rectangles) where detection should be "
                        "suppressed. Saved as <video>.exclusion.json next to "
                        "the source so re-runs use the same mask. File mode "
                        "only - skipped for live streams.")
    p.add_argument("--no-mask-editor", dest="mask_editor",
                   action="store_false",
                   help="Skip the exclusion-region editor (use saved mask if "
                        "one exists; otherwise no regional masking).")
    p.add_argument("--remask", action="store_true",
                   help="Force the mask editor to reopen even if an "
                        "exclusion.json already exists for the video. Lets "
                        "you revise or extend previously-drawn regions.")
    p.add_argument("--mask-preview-frame", type=int,
                   default=DEFAULT_MASK_PREVIEW_FRAME,
                   help="Which frame to show in the mask editor (default "
                        "120). Prev/Next buttons in the editor let you scrub "
                        "from that starting point.")
    p.add_argument("--min-duration", type=int, default=DEFAULT_MIN_DURATION,
                   help="Discard tracks shorter than this many frames")
    p.add_argument("--min-displacement", type=float, default=DEFAULT_MIN_DISPLACEMENT,
                   help="Discard tracks whose centroid moves less than this many "
                        "pixels from start to end (filters stationary noise)")
    p.add_argument("--max-misses", type=int, default=DEFAULT_MAX_MISSES,
                   help="Frames a track may persist without re-detection")
    p.add_argument("--max-match-dist", type=int, default=DEFAULT_MAX_MATCH_DIST,
                   help="Max pixel distance to associate a detection with a track")
    p.add_argument("--no-merge-fragments", action="store_true",
                   help="Disable post-hoc merging of track fragments. By "
                        "default, tracks that look like the same object "
                        "split across short detection gaps are stitched "
                        "back together into a single continuous track.")
    p.add_argument("--merge-max-gap", type=int, default=DEFAULT_MERGE_MAX_GAP,
                   help="Max frame gap between Track A end and Track B start "
                        "to consider them for merging")
    p.add_argument("--merge-max-dist", type=float,
                   default=DEFAULT_MERGE_MAX_DIST,
                   help="Max pixel distance between A's velocity-predicted "
                        "position and B's start position to merge them")
    p.add_argument("--bg-alpha", type=float, default=DEFAULT_BG_ALPHA,
                   help="Background-model learning rate (0-1, smaller = slower)")
    p.add_argument("--warmup", type=int, default=DEFAULT_WARMUP,
                   help="Number of warmup frames to build initial background")
    p.add_argument("--adaptive", action="store_true", default=DEFAULT_ADAPTIVE,
                   help="Enable adaptive thresholding based on per-frame noise. "
                        "When on, --threshold is ignored after warmup; the "
                        "threshold tracks the scene's measured noise floor.")
    p.add_argument("--adaptive-sigma", type=float,
                   default=DEFAULT_ADAPTIVE_SIGMA,
                   help="Sigma multiplier for adaptive threshold. Higher = "
                        "stricter (fewer detections, less noise)")
    p.add_argument("--max-detections", type=int,
                   default=DEFAULT_MAX_DETECTIONS,
                   help="If a frame produces more than this many raw detections, "
                        "discard the frame as a noise spike. 0 = no cap")
    p.add_argument("--enhance", choices=["none", "gamma", "clahe", "dog"],
                   default=DEFAULT_ENHANCE,
                   help="Real-time contrast enhancement on analysis frames. "
                        "'gamma' is a GPU power curve (cheap). 'clahe' is "
                        "tile-based local equalization (best for sky, CPU only). "
                        "'dog' is Difference of Gaussians — a GPU bandpass filter "
                        "that suppresses cloud texture and sky gradients while "
                        "preserving small discrete objects (point sources, aircraft "
                        "dots). Best mode for detecting faint objects against "
                        "non-uniform sky backgrounds. "
                        "Output clips remain unenhanced for honest review.")
    p.add_argument("--gamma", type=float, default=DEFAULT_GAMMA,
                   help="Gamma value when --enhance gamma. <1 lifts shadows; "
                        ">1 crushes them")
    p.add_argument("--clahe-clip", type=float, default=DEFAULT_CLAHE_CLIP,
                   help="CLAHE clip limit. Higher = more aggressive contrast")
    p.add_argument("--clahe-tile", type=int, default=DEFAULT_CLAHE_TILE,
                   help="CLAHE tile grid size (N x N tiles per frame)")
    p.add_argument("--dog-sigma1", type=float, default=DEFAULT_DOG_SIGMA1,
                   help="DoG inner Gaussian sigma (object scale). "
                        "Smaller = sensitive to finer detail. "
                        "1.0 catches single-pixel dots; 2.0 catches small blobs.")
    p.add_argument("--dog-sigma2", type=float, default=DEFAULT_DOG_SIGMA2,
                   help="DoG outer Gaussian sigma (background suppression scale). "
                        "Should be 3-6x --dog-sigma1. Larger = more cloud/sky "
                        "gradient removed. Too large loses the object signal.")
    p.add_argument("--analysis-scale", type=float,
                   default=DEFAULT_ANALYSIS_SCALE,
                   help="Resize each source frame to this fraction before all "
                        "GPU processing (CLAHE, blur, background, morphology, "
                        "contours). Detections are scaled back to source "
                        "coordinates for tracking and clip output, so clips "
                        "are always full-resolution. 0.5 gives ~4x speedup "
                        "on 4K footage with no meaningful loss for point "
                        "sources or small flashes. 1.0 = no downscale.")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto",
                   help="Compute device for detection. 'auto' (default) uses "
                        "an NVIDIA GPU if one is available and falls back to "
                        "CPU otherwise. 'cpu' forces CPU even if a GPU is "
                        "present (useful for testing). 'cuda' requires a GPU "
                        "and errors out if none is found. CPU is much slower "
                        "on 4K footage — pair it with a lower "
                        "--analysis-scale (e.g. 0.25).")
    p.add_argument("--display", action="store_true", default=DEFAULT_DISPLAY,
                   help="Open a live window showing the current frame with "
                        "detection overlays. Press 'q' in the window to abort.")
    p.add_argument("--display-mask", action="store_true", default=DEFAULT_DISPLAY_MASK,
                   help="Show side-by-side motion-mask panel when --display is on")
    p.add_argument("--display-max-dim", type=int,
                   default=DEFAULT_DISPLAY_MAX_DIM,
                   help="Largest dimension (px) the display panel will use")
    p.add_argument("--min-edge-strength", type=float,
                   default=DEFAULT_MIN_EDGE_STRENGTH,
                   help="Per-detection: reject contours whose mean boundary "
                        "gradient is below this value. Cloud/vapor blobs have "
                        "soft edges (low gradient); aircraft have crisp edges. "
                        "Typical: 0.02-0.08. 0 = disabled.")
    p.add_argument("--min-velocity", type=float, default=DEFAULT_MIN_VELOCITY,
                   help="Per-track: reject tracks whose mean centroid speed is "
                        "below this many pixels/frame. Filters slow-drifting "
                        "atmospheric noise. Typical: 0.5-2.0. 0 = disabled.")
    p.add_argument("--mask-clouds", action="store_true",
                   default=DEFAULT_MASK_CLOUDS,
                   help="Build a per-frame cloud-region mask via HSV "
                        "thresholding and ignore motion detections whose "
                        "centroid falls inside it. Best for white/gray "
                        "clouds against blue sky.")
    p.add_argument("--cloud-brightness", type=int,
                   default=DEFAULT_CLOUD_BRIGHTNESS,
                   help="Min brightness (V in HSV, 0-255) for cloud pixels. "
                        "Lower = more aggressive masking.")
    p.add_argument("--cloud-saturation", type=int,
                   default=DEFAULT_CLOUD_SATURATION,
                   help="Max saturation (S in HSV, 0-255) for cloud pixels. "
                        "Higher = more aggressive masking.")
    p.add_argument("--cloud-dilate", type=int, default=DEFAULT_CLOUD_DILATE,
                   help="Dilation radius for cloud mask (covers cloud edge halos)")
    p.add_argument("--cloud-min-area", type=int,
                   default=DEFAULT_CLOUD_MIN_AREA,
                   help="Connected regions below this area (px^2) are NOT "
                        "treated as clouds. Protects small bright objects "
                        "from being classified as clouds.")
    p.add_argument("--cloud-refresh", type=int, default=DEFAULT_CLOUD_REFRESH,
                   help="Rebuild the cloud mask every N frames (clouds move "
                        "slowly so reusing the mask is cheap and accurate)")
    p.add_argument("--persistence-filter", action="store_true",
                   default=DEFAULT_PERSISTENCE_FILTER,
                   help="Reject detections where motion has been lingering for "
                        "many frames (contrails, smoke, dust trails). Real "
                        "flying objects pass quickly through any given pixel "
                        "and aren't affected by this filter.")
    p.add_argument("--persistence-decay", type=float,
                   default=DEFAULT_PERSISTENCE_DECAY,
                   help="Per-frame decay of the persistence map. Closer to "
                        "1.0 = longer memory of past motion at each pixel.")
    p.add_argument("--persistence-threshold", type=float,
                   default=DEFAULT_PERSISTENCE_THRESHOLD,
                   help="Persistence value above which a pixel is considered "
                        "to have lingering motion. Range 0-1.")
    p.add_argument("--reject-aircraft", action="store_true",
                   default=DEFAULT_REJECT_AIRCRAFT,
                   help="Reject tracks classified as aircraft (long, "
                        "continuous, linear motion). On by default for "
                        "night mode. Use --no-reject-aircraft to keep them.")
    p.add_argument("--no-reject-aircraft", dest="reject_aircraft",
                   action="store_false",
                   help="Disable aircraft rejection (keep ALL tracks "
                        "regardless of classification)")
    p.add_argument("--aircraft-min-duration", type=int,
                   default=DEFAULT_AIRCRAFT_MIN_DURATION,
                   help="Minimum continuous frames for a track to be "
                        "classified as aircraft (default ~2s at 30fps)")
    p.add_argument("--aircraft-linearity", type=float,
                   default=DEFAULT_AIRCRAFT_LINEARITY,
                   help="0-1: minimum path linearity for aircraft "
                        "classification. 1.0 = perfectly straight; lower = "
                        "more lenient (classifies curving paths as aircraft too)")
    p.add_argument("--stream", type=str, default=None,
                   help="Process a live stream instead of file(s). Accepts an "
                        "RTSP URL, HTTP/MJPEG URL, or webcam index "
                        "(e.g., 'rtsp://192.168.50.140/ch0/stream0' or '0'). "
                        "Bypasses file mode entirely; press 'q' in the display "
                        "window or Ctrl+C to stop.")
    p.add_argument("--stream-max-retries", type=int,
                   default=DEFAULT_STREAM_MAX_RETRIES,
                   help="Consecutive frame-read failures before giving up on a "
                        "stream (each failure triggers a reconnection attempt)")
    p.add_argument("--stream-max-duration", type=float,
                   default=DEFAULT_STREAM_MAX_DURATION,
                   help="Stop the stream after this many seconds. 0 = run "
                        "until interrupted.")
    p.add_argument("--stream-status-interval", type=float,
                   default=DEFAULT_STREAM_STATUS_INTERVAL,
                   help="How often to print a status line (seconds)")
    p.add_argument("--stream-record", action="store_true",
                   default=DEFAULT_STREAM_RECORD,
                   help="Record the raw incoming stream to a timestamped .mp4 "
                        "file in the run output folder alongside detection "
                        "clips. Uses MJPG->mp4v remux so writing is cheap. "
                        "Stream mode only; ignored for file inputs.")
    p.add_argument("--stream-rtsp-udp", action="store_true",
                   help="Use UDP transport for RTSP (default is TCP, which is "
                        "more reliable on unstable networks)")
    p.add_argument("--stream-open-timeout", type=float,
                   default=DEFAULT_STREAM_OPEN_TIMEOUT,
                   help="Seconds to wait for the initial connect to an RTSP/"
                        "HTTP/webcam source before giving up. cv2.VideoCapture "
                        "has no built-in timeout, so a dead/unreachable source "
                        "would otherwise block here forever.")
    p.add_argument("--list-cameras", action="store_true",
                   help="Probe USB camera indices 0-9 and print which ones "
                        "are available (with resolution and FPS), then exit. "
                        "Useful for finding which index your USB camera "
                        "(e.g. Sony ZV-E1) is mapped to.")
    p.add_argument("--stream-width", type=int, default=DEFAULT_STREAM_WIDTH,
                   help="Requested capture width for USB cameras (0 = "
                        "camera default, typically 720p or 1080p)")
    p.add_argument("--stream-height", type=int, default=DEFAULT_STREAM_HEIGHT,
                   help="Requested capture height for USB cameras (0 = camera default)")
    p.add_argument("--stream-fps", type=float, default=DEFAULT_STREAM_FPS,
                   help="Requested capture frame rate for USB cameras (0 = "
                        "camera default). ZV-E1 4K mode is limited to 15fps.")
    p.add_argument("--stream-fourcc", type=str, default=DEFAULT_STREAM_FOURCC,
                   help="Capture codec hint (FOURCC) for USB cameras. MJPG is "
                        "required by most cameras to enable 1080p60 and 4K "
                        "modes. Empty string = no hint.")
    p.add_argument("--stream-backend", type=str, default=DEFAULT_STREAM_BACKEND,
                   choices=["auto", "dshow", "msmf", "v4l2", "avfoundation"],
                   help="Capture backend for USB cameras. 'auto' picks DSHOW "
                        "on Windows, V4L2 on Linux, AVFoundation on macOS. "
                        "Override if the auto-pick has trouble with your camera.")
    p.add_argument("--stream-name", type=str, default=DEFAULT_STREAM_NAME,
                   help="Find camera by NAME (substring, case-insensitive) "
                        "instead of using --stream <index>. Useful when "
                        "indices change due to OBS Virtual Camera or other "
                        "virtual devices. Requires `pip install pygrabber` "
                        "on Windows. Example: --stream-name zv-e1")
    p.add_argument("--alert", action="store_true", default=DEFAULT_ALERT,
                   help="Play an audible alert when a track first satisfies "
                        "the confirmation criteria (--alert-frames and "
                        "--alert-displacement). Stream mode only. Each track "
                        "ID alerts at most once.")
    p.add_argument("--alert-frames", type=int, default=DEFAULT_ALERT_FRAMES,
                   help="A track must persist this many frames before "
                        "triggering an alert (filters brief noise blobs)")
    p.add_argument("--alert-displacement", type=float,
                   default=DEFAULT_ALERT_DISPLACEMENT,
                   help="A track must have moved this many pixels before "
                        "triggering an alert (filters stationary noise)")
    p.add_argument("--alert-cooldown", type=float,
                   default=DEFAULT_ALERT_COOLDOWN,
                   help="Minimum seconds between alerts. Prevents bursts of "
                        "confirmations from stacking into continuous beeping.")
    p.add_argument("--alert-sound", type=str, default=DEFAULT_ALERT_SOUND,
                   help="Path to a WAV (or MP3 on macOS/Linux) file to play "
                        "as the alert. If unset, uses a platform-default beep.")
    p.add_argument("--test-alert", action="store_true",
                   help="Play the alert sound once at startup and exit. Use "
                        "this to verify your audio setup before a real run.")
    p.add_argument("--heuristics", action="store_true",
                   default=DEFAULT_HEURISTICS,
                   help="Open a separate tkinter window showing live track "
                        "stats (per-track age, velocity, displacement, "
                        "detections-over-time graph) alongside the main "
                        "display. Works in both stream and file mode.")
    p.add_argument("--clean", nargs="?", const="auto",
                   choices=["auto", "always", "never"],
                   default="never",
                   help="Pre-clean videos with ffmpeg before processing. "
                        "Without this flag: no cleaning. "
                        "Bare `--clean` (no value): auto-cleans HEVC sources only. "
                        "`--clean always`: cleans every input. "
                        "`--clean never`: explicitly disabled (same as omitting the flag)")
    p.add_argument("--ffmpeg-path", type=str, default=None,
                   help="Path to ffmpeg executable. If unset, searches PATH "
                        "and falls back to imageio_ffmpeg if installed")
    p.add_argument("--no-progress", action="store_true",
                   help="Disable progress bars (still prints summary)")
    p.add_argument("--day-mode", action="store_true", default=False,
                   help="Day mode: use absolute brightness difference so dark "
                        "objects (birds, aircraft silhouettes) against bright sky "
                        "are detected. Night mode only fires on brightening events. "
                        "Also raises bg-alpha, lowers warmup, turns off persistence "
                        "filter, and raises max-area (all overridable).")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Track data structure
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Exclusion region editor (user-drawn rectangular masks)
# ---------------------------------------------------------------------------

def _exclusion_path_for(video_path: Path) -> Path:
    """Sidecar file for storing per-video exclusion regions."""
    return video_path.with_suffix(video_path.suffix + ".exclusion.json")


def load_exclusion_regions(video_path: Path
                           ) -> "list[tuple[int, int, int, int]] | None":
    """Load saved exclusion regions for a video. Returns None if no saved
    file exists. Regions are (x1, y1, x2, y2) tuples in source-frame px."""
    p = _exclusion_path_for(video_path)
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text())
        regions = [tuple(int(v) for v in r) for r in data.get("regions", [])]
        # Defensive: drop malformed entries
        return [r for r in regions if len(r) == 4]
    except (OSError, json.JSONDecodeError, ValueError, TypeError):
        return None


def save_exclusion_regions(video_path: Path,
                           regions: "list[tuple[int, int, int, int]]",
                           frame_shape: tuple[int, int]) -> None:
    """Persist exclusion regions next to the source video."""
    p = _exclusion_path_for(video_path)
    payload = {
        "regions": [list(r) for r in regions],
        "frame_shape": [int(frame_shape[0]), int(frame_shape[1])],
        "saved_at": datetime.now().isoformat(timespec="seconds"),
    }
    try:
        p.write_text(json.dumps(payload, indent=2))
    except OSError as e:
        print(f"Warning: failed to save exclusion mask: {e}", file=sys.stderr)


def build_exclusion_mask(regions: "list[tuple[int, int, int, int]]",
                         frame_shape: tuple[int, int],
                         device: "torch.device") -> "torch.Tensor | None":
    """Build a torch float32 mask: 1.0 where detection is allowed,
    0.0 inside the exclusion regions. Used to suppress motion in
    detect_motion by multiplying the binary motion mask. Returns None
    if there are no regions."""
    if not regions:
        return None
    h, w = frame_shape
    mask = torch.ones((h, w), dtype=torch.float32, device=device)
    for x1, y1, x2, y2 in regions:
        x1 = max(0, min(w, int(x1)))
        x2 = max(0, min(w, int(x2)))
        y1 = max(0, min(h, int(y1)))
        y2 = max(0, min(h, int(y2)))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 0.0
    return mask


class ExclusionMaskEditor:
    """Interactive cv2-window editor for drawing rectangular exclusion
    regions on a preview frame.

    Operation:
      - Click+drag to draw a rectangle
      - Click and release without dragging cancels (no rectangle added)
      - Buttons along top: ACCEPT, CLEAR, PREV, NEXT, CANCEL
      - 'a' = accept, 'c' = clear, 'q' / Esc = cancel,
        '[' / ']' = prev / next frame

    Returns the list of regions (in SOURCE-frame coordinates) when the
    user clicks ACCEPT, or None if they cancel.
    """

    # Button bar layout
    BAR_H = 44           # px tall
    BAR_PAD = 8          # px between buttons
    BTN_PAD_X = 14       # px padding inside buttons

    BTN_ACCEPT = "ACCEPT"
    BTN_CLEAR  = "CLEAR"
    BTN_PREV   = "<< PREV"
    BTN_NEXT   = "NEXT >>"
    BTN_CANCEL = "CANCEL"

    def __init__(self, video_path: Path, start_frame: int,
                 saved_regions: "list[tuple[int, int, int, int]] | None"
                 = None):
        self._video_path = video_path
        self._start_frame = max(0, int(start_frame))
        self._current_frame_idx = self._start_frame
        self._regions: list[tuple[int, int, int, int]] = list(
            saved_regions or [])

        # Open the video to know its dims and seek to the preview frame
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video for mask editor: "
                               f"{video_path}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self._total_frames = total
        self._src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self._src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        cap.release()

        # Cap displayed frame for very large videos so the editor fits
        # on screen. We scale coordinates back to source on save.
        self._scale = 1.0
        max_dim = max(self._src_w, self._src_h)
        if max_dim > MASK_EDITOR_MAX_DIM:
            self._scale = MASK_EDITOR_MAX_DIM / max_dim
        self._disp_w = int(self._src_w * self._scale)
        self._disp_h = int(self._src_h * self._scale)

        # Mouse / drag state (in DISPLAY-frame coordinates)
        self._dragging = False
        self._drag_start: tuple[int, int] | None = None
        self._drag_curr: tuple[int, int] | None = None

        # Pre-compute button layout (in display-frame coords)
        self._buttons: list[tuple[str, tuple[int, int, int, int], tuple[int, int, int]]] = []
        self._compute_button_layout()

        # The frame currently shown (BGR np array, display-sized)
        self._frame_disp: "np.ndarray | None" = None
        self._load_frame(self._current_frame_idx)

        # Result: None until user clicks ACCEPT or CANCEL
        self._result: "list[tuple[int, int, int, int]] | None" = None
        self._done = False

    def _compute_button_layout(self) -> None:
        """Lay out buttons left-to-right along a bar at the top of the
        window, sized to their text width. Computed once in __init__."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        font_thick = 1
        # Colors: BGR
        accept_color = (140, 200, 90)    # green
        clear_color  = (160, 130, 60)    # blue-grey
        nav_color    = (140, 140, 140)   # grey
        cancel_color = (80, 80, 200)     # red

        specs = [
            (self.BTN_ACCEPT, accept_color),
            (self.BTN_CLEAR,  clear_color),
            (self.BTN_PREV,   nav_color),
            (self.BTN_NEXT,   nav_color),
            (self.BTN_CANCEL, cancel_color),
        ]
        x = self.BAR_PAD
        y = (self.BAR_H - 28) // 2
        self._buttons = []
        for label, color in specs:
            (tw, th), _ = cv2.getTextSize(label, font, font_scale, font_thick)
            w = tw + self.BTN_PAD_X * 2
            self._buttons.append((label, (x, y, x + w, y + 28), color))
            x += w + self.BAR_PAD

    def _hit_button(self, x: int, y: int) -> "str | None":
        for label, (bx1, by1, bx2, by2), _ in self._buttons:
            if bx1 <= x <= bx2 and by1 <= y <= by2:
                return label
        return None

    def _load_frame(self, frame_idx: int) -> None:
        cap = cv2.VideoCapture(str(self._video_path))
        try:
            # Seek to requested frame; clamp into [0, total-1]
            idx = max(0, min(self._total_frames - 1, frame_idx))
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                # Fallback: try frame 0
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ret, frame = cap.read()
                if not ret or frame is None:
                    raise RuntimeError("Could not read any frame from video")
                idx = 0
            self._current_frame_idx = idx
        finally:
            cap.release()
        # Resize to display dims if needed
        if self._scale != 1.0:
            frame = cv2.resize(frame, (self._disp_w, self._disp_h),
                               interpolation=cv2.INTER_AREA)
        self._frame_disp = frame

    def _to_source_coords(self, x: int, y: int) -> tuple[int, int]:
        """Convert from display-frame to source-frame coordinates."""
        if self._scale == 1.0:
            return x, y
        return int(round(x / self._scale)), int(round(y / self._scale))

    def _to_display_coords(self, x: int, y: int) -> tuple[int, int]:
        if self._scale == 1.0:
            return x, y
        return int(round(x * self._scale)), int(round(y * self._scale))

    def _render(self) -> "np.ndarray":
        """Compose the displayed image: bar at top, frame below,
        with regions and in-progress drag rendered as overlays."""
        assert self._frame_disp is not None
        img_h = self._disp_h + self.BAR_H
        img = np.zeros((img_h, self._disp_w, 3), dtype=np.uint8)
        # Bar background
        img[:self.BAR_H, :] = (30, 30, 30)
        # Buttons
        for label, (x1, y1, x2, y2), color in self._buttons:
            cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
            cv2.putText(img, label, (x1 + self.BTN_PAD_X, y2 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 0, 0), 1, cv2.LINE_AA)

        # Frame counter at right edge of bar
        info = (f"Frame {self._current_frame_idx} / "
                f"{max(0, self._total_frames - 1)}    "
                f"Regions: {len(self._regions)}    "
                f"Drag to draw, [/] to step")
        (tw, _), _ = cv2.getTextSize(info, cv2.FONT_HERSHEY_SIMPLEX,
                                      0.45, 1)
        cv2.putText(img, info, (self._disp_w - tw - 10, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    (200, 200, 200), 1, cv2.LINE_AA)

        # Frame underneath
        img[self.BAR_H:, :] = self._frame_disp

        # Existing regions: semi-transparent red fill + solid red border
        for x1, y1, x2, y2 in self._regions:
            dx1, dy1 = self._to_display_coords(x1, y1)
            dx2, dy2 = self._to_display_coords(x2, y2)
            dx1 = max(0, dx1); dy1 = max(0, dy1)
            dx2 = min(self._disp_w, dx2)
            dy2 = min(self._disp_h, dy2)
            # Offset by BAR_H since regions live in the lower half
            roi = img[self.BAR_H + dy1:self.BAR_H + dy2, dx1:dx2]
            overlay = np.full_like(roi, (40, 40, 200))   # BGR red tint
            cv2.addWeighted(overlay, 0.4, roi, 0.6, 0, dst=roi)
            cv2.rectangle(img, (dx1, self.BAR_H + dy1),
                          (dx2, self.BAR_H + dy2),
                          (40, 40, 200), 2)

        # In-progress drag rectangle (yellow outline)
        if self._dragging and self._drag_start and self._drag_curr:
            x1, y1 = self._drag_start
            x2, y2 = self._drag_curr
            cv2.rectangle(img,
                          (min(x1, x2), self.BAR_H + min(y1, y2)),
                          (max(x1, x2), self.BAR_H + max(y1, y2)),
                          (40, 220, 240), 2)

        return img

    def _on_mouse(self, event: int, x: int, y: int,
                  flags: int, _userdata) -> None:
        # Bar clicks
        if y < self.BAR_H:
            if event == cv2.EVENT_LBUTTONDOWN:
                btn = self._hit_button(x, y)
                if btn == self.BTN_ACCEPT:
                    self._result = list(self._regions)
                    self._done = True
                elif btn == self.BTN_CLEAR:
                    self._regions.clear()
                elif btn == self.BTN_PREV:
                    target = max(0, self._current_frame_idx - 30)
                    self._load_frame(target)
                elif btn == self.BTN_NEXT:
                    target = min(self._total_frames - 1,
                                 self._current_frame_idx + 30)
                    self._load_frame(target)
                elif btn == self.BTN_CANCEL:
                    self._result = None
                    self._done = True
            return

        # Below bar - frame area. Translate y into frame-relative coord.
        fy = y - self.BAR_H

        if event == cv2.EVENT_LBUTTONDOWN:
            self._dragging = True
            self._drag_start = (x, fy)
            self._drag_curr = (x, fy)
        elif event == cv2.EVENT_MOUSEMOVE and self._dragging:
            self._drag_curr = (x, fy)
        elif event == cv2.EVENT_LBUTTONUP and self._dragging:
            self._dragging = False
            assert self._drag_start is not None
            x1, y1 = self._drag_start
            x2, y2 = (x, fy)
            self._drag_start = None
            self._drag_curr = None
            # Skip degenerate (click without drag): require min 4px in
            # both dimensions
            if abs(x2 - x1) < 4 or abs(y2 - y1) < 4:
                return
            # Normalize order and convert to source coords
            dx1, dy1 = min(x1, x2), min(y1, y2)
            dx2, dy2 = max(x1, x2), max(y1, y2)
            sx1, sy1 = self._to_source_coords(dx1, dy1)
            sx2, sy2 = self._to_source_coords(dx2, dy2)
            self._regions.append((sx1, sy1, sx2, sy2))

    def run(self) -> "list[tuple[int, int, int, int]] | None":
        """Show the editor and block until the user clicks ACCEPT or CANCEL.
        Returns the final region list, or None on cancel."""
        cv2.namedWindow(MASK_EDITOR_WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(MASK_EDITOR_WINDOW_NAME,
                         self._disp_w, self._disp_h + self.BAR_H)
        cv2.setMouseCallback(MASK_EDITOR_WINDOW_NAME, self._on_mouse)

        try:
            while not self._done:
                cv2.imshow(MASK_EDITOR_WINDOW_NAME, self._render())
                # Use a short waitKey so mouse callbacks fire smoothly
                key = cv2.waitKey(20) & 0xFF
                if key == ord('a'):
                    self._result = list(self._regions)
                    self._done = True
                elif key == ord('c'):
                    self._regions.clear()
                elif key in (ord('q'), 27):  # q or ESC
                    self._result = None
                    self._done = True
                elif key == ord('['):
                    self._load_frame(max(0, self._current_frame_idx - 30))
                elif key == ord(']'):
                    self._load_frame(min(self._total_frames - 1,
                                         self._current_frame_idx + 30))
                # Detect window close (the X button on the title bar).
                # WND_PROP_VISIBLE returns 0 when the window is gone.
                try:
                    if cv2.getWindowProperty(
                            MASK_EDITOR_WINDOW_NAME,
                            cv2.WND_PROP_VISIBLE) < 1:
                        self._result = None
                        self._done = True
                except cv2.error:
                    self._result = None
                    self._done = True
        finally:
            try:
                cv2.destroyWindow(MASK_EDITOR_WINDOW_NAME)
            except cv2.error:
                pass

        return self._result


def run_mask_editor_for_video(video_path: Path, args: argparse.Namespace
                              ) -> "list[tuple[int, int, int, int]] | None":
    """High-level entry: load any saved regions, optionally open the
    editor, save the new set, return the final region list.

    Returns None if the user cancelled OR if mask-editing is disabled
    and no saved mask exists."""
    saved = load_exclusion_regions(video_path)

    # Always open the editor when --mask-editor is enabled (default).
    # Saved regions, if any, are loaded as the starting point so the user
    # can adjust rather than redraw from scratch — and can also pick
    # ACCEPT immediately to reuse them unchanged. Pass --no-mask-editor
    # to skip the editor entirely and use the saved mask as-is.
    # The --remask flag is now redundant (the editor always opens) but
    # is kept for backwards compatibility.
    show_editor = args.mask_editor
    if not show_editor:
        if saved:
            print(f"Using saved exclusion mask: "
                  f"{len(saved)} region(s) from {_exclusion_path_for(video_path).name}")
        return saved

    print(f"\nOpening exclusion-mask editor for {video_path.name}...")
    print("  Drag mouse to draw boxes. Buttons: ACCEPT, CLEAR, PREV, NEXT, CANCEL.")
    print("  Keys: a=accept, c=clear, q/Esc=cancel, [=prev frame, ]=next frame")
    try:
        editor = ExclusionMaskEditor(
            video_path,
            start_frame=args.mask_preview_frame,
            saved_regions=saved)
    except RuntimeError as e:
        print(f"  Could not open editor: {e}", file=sys.stderr)
        return saved

    regions = editor.run()
    if regions is None:
        print("  Mask editor cancelled.")
        return saved   # fall back to whatever was saved (or None)
    print(f"  Mask editor: {len(regions)} region(s) accepted.")
    save_exclusion_regions(video_path, regions,
                           (editor._src_h, editor._src_w))
    return regions


class LiveExclusionMaskEditor(ExclusionMaskEditor):
    """ExclusionMaskEditor variant that operates on a single in-memory
    BGR frame (a frozen frame grabbed from a live stream or an
    in-progress file run) instead of seeking inside a video file.

    PREV / NEXT navigation is removed - there is only the one frozen
    frame. Everything else (drag-to-draw, ACCEPT / CLEAR / CANCEL, the
    keyboard shortcuts, window-close detection) is inherited unchanged.
    """

    def __init__(self, frame_bgr: "np.ndarray",
                 saved_regions: "list[tuple[int, int, int, int]] | None"
                 = None):
        # Deliberately does NOT call super().__init__ (which would open a
        # cv2.VideoCapture). We set up the same attributes from a frame.
        self._video_path = None
        self._start_frame = 0
        self._current_frame_idx = 0
        self._total_frames = 1
        self._regions = list(saved_regions or [])

        self._src_h, self._src_w = frame_bgr.shape[:2]

        # Cap displayed frame for very large sources, identical to base.
        self._scale = 1.0
        max_dim = max(self._src_w, self._src_h)
        if max_dim > MASK_EDITOR_MAX_DIM:
            self._scale = MASK_EDITOR_MAX_DIM / max_dim
        self._disp_w = int(self._src_w * self._scale)
        self._disp_h = int(self._src_h * self._scale)

        self._dragging = False
        self._drag_start: tuple[int, int] | None = None
        self._drag_curr: tuple[int, int] | None = None

        self._buttons: list[tuple[str, tuple[int, int, int, int],
                                  tuple[int, int, int]]] = []
        self._compute_button_layout()

        # Freeze the supplied frame at display size (single, static).
        if self._scale != 1.0:
            self._frame_disp = cv2.resize(
                frame_bgr, (self._disp_w, self._disp_h),
                interpolation=cv2.INTER_AREA)
        else:
            self._frame_disp = frame_bgr.copy()

        self._result: "list[tuple[int, int, int, int]] | None" = None
        self._done = False

    def _compute_button_layout(self) -> None:
        """Same bar as the base editor but without PREV / NEXT - there is
        only one frozen frame in live mode."""
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.55
        font_thick = 1
        accept_color = (140, 200, 90)    # green
        clear_color = (160, 130, 60)     # blue-grey
        cancel_color = (80, 80, 200)     # red
        specs = [
            (self.BTN_ACCEPT, accept_color),
            (self.BTN_CLEAR, clear_color),
            (self.BTN_CANCEL, cancel_color),
        ]
        x = self.BAR_PAD
        y = (self.BAR_H - 28) // 2
        self._buttons = []
        for label, color in specs:
            (tw, _th), _ = cv2.getTextSize(label, font, font_scale,
                                           font_thick)
            w = tw + self.BTN_PAD_X * 2
            self._buttons.append((label, (x, y, x + w, y + 28), color))
            x += w + self.BAR_PAD

    def _load_frame(self, frame_idx: int) -> None:
        # No navigation in live mode - the frozen frame never changes.
        return


def handle_live_mask(frame_bgr: "np.ndarray",
                     regions: "list[tuple[int, int, int, int]]",
                     device: "torch.device",
                     current_tensor: "torch.Tensor | None"
                     ) -> "tuple[list[tuple[int, int, int, int]], torch.Tensor | None]":
    """Pause processing and open the live exclusion-mask editor on a
    frozen copy of `frame_bgr`. Returns (regions, exclusion_tensor).

    On CANCEL (or any failure) the inputs are returned unchanged, so the
    currently-active mask keeps applying. The new mask takes effect on
    the next processed frame; frames already written are not revisited.
    Regions edited this way are session-only and are not persisted.
    """
    h, w = frame_bgr.shape[:2]
    try:
        editor = LiveExclusionMaskEditor(frame_bgr,
                                         saved_regions=regions)
    except Exception as e:  # noqa: BLE001 - editor must never crash the run
        print(f"  Could not open live mask editor: {e}", file=sys.stderr)
        return regions, current_tensor

    print("\n  Live mask editor opened - processing PAUSED.")
    print("    Drag to draw exclusion boxes. ACCEPT applies them, "
          "CANCEL keeps the current mask.")
    print("    Keys: a=accept  c=clear  q/Esc=cancel")
    new_regions = editor.run()
    if new_regions is None:
        print("  Live mask edit cancelled - current mask unchanged. "
              "Resuming.")
        return regions, current_tensor

    tensor = build_exclusion_mask(new_regions, (h, w), device)
    if new_regions:
        excluded = int((1.0 - tensor).sum().item()) if tensor is not None else 0
        print(f"  Live mask updated: {len(new_regions)} region(s) active "
              f"({100 * excluded / (h * w):.1f}% of frame excluded). "
              f"Resuming.")
    else:
        print("  Live mask cleared - no regions excluded. Resuming.")
    return list(new_regions), tensor


class Track:
    """A single tracked object with bounding boxes over time."""

    __slots__ = ("id", "start_frame", "last_seen_frame",
                 "observations", "misses", "lum_history")

    def __init__(self, track_id: int, frame_idx: int,
                 bbox: tuple[float, float, float, float]):
        self.id = track_id
        self.start_frame = frame_idx
        self.last_seen_frame = frame_idx
        # frame_idx -> (cx, cy, w, h)
        self.observations: dict[int, tuple[float, float, float, float]] = {
            frame_idx: bbox
        }
        self.misses = 0
        # Rolling luminance history (up to 20 values) for smoothed readout.
        # Populated by detect_and_track / process_stream when a frame's gray
        # tensor is available. Stored as a plain list; trimmed to 20 entries.
        self.lum_history: list[float] = []

    @property
    def last_bbox(self) -> tuple[float, float, float, float]:
        return self.observations[self.last_seen_frame]

    @property
    def position(self) -> "tuple[float, float] | None":
        """Current centroid (cx, cy) or None if no observations."""
        if not self.observations:
            return None
        bbox = self.observations[self.last_seen_frame]
        return (bbox[0], bbox[1])

    def update(self, frame_idx: int,
               bbox: tuple[float, float, float, float]) -> None:
        self.observations[frame_idx] = bbox
        self.last_seen_frame = frame_idx
        self.misses = 0

    def duration(self) -> int:
        return self.last_seen_frame - self.start_frame + 1

    def displacement(self) -> float:
        """Euclidean distance between first and last observed centroids.
        Stationary tracks (compression noise, flickering pixels) have
        very low values; real flying objects accumulate distance."""
        first = self.observations[self.start_frame]
        last = self.observations[self.last_seen_frame]
        dx = first[0] - last[0]
        dy = first[1] - last[1]
        return (dx * dx + dy * dy) ** 0.5

    def avg_velocity(self) -> float:
        """Mean centroid speed in pixels per frame.

        Sums the path length between consecutive observations and divides
        by the frame span. Atmospheric vapor drifts slowly (< 2 px/frame
        at typical distances); aircraft and UAPs move faster."""
        if self.duration() < 2:
            return 0.0
        items = sorted(self.observations.items())
        total = 0.0
        for (_, b0), (_, b1) in zip(items, items[1:]):
            dx = b0[0] - b1[0]
            dy = b0[1] - b1[1]
            total += (dx * dx + dy * dy) ** 0.5
        span = items[-1][0] - items[0][0]
        return total / span if span > 0 else 0.0

    def predicted_position(self, frame_idx: int
                           ) -> tuple[float, float, float, float]:
        """Predict the bbox at frame_idx based on recent velocity.

        Used during track-detection matching so a track that briefly missed
        a detection (or whose object is moving fast) doesn't lose its claim
        on the next detection. The velocity is estimated from the last
        PREDICT_VELOCITY_WINDOW observations to balance responsiveness
        against noise.

        Falls back to the last observed bbox when there isn't enough history
        to estimate velocity."""
        if len(self.observations) < 2:
            return self.last_bbox
        items = sorted(self.observations.items())
        window = items[-min(PREDICT_VELOCITY_WINDOW, len(items)):]
        f0, b0 = window[0]
        f_last = items[-1][0]
        b_last = items[-1][1]
        df = f_last - f0
        if df <= 0:
            return b_last
        vx = (b_last[0] - b0[0]) / df
        vy = (b_last[1] - b0[1]) / df
        forward = frame_idx - f_last
        pcx = b_last[0] + vx * forward
        pcy = b_last[1] + vy * forward
        return (pcx, pcy, b_last[2], b_last[3])

    def gap_count(self) -> int:
        """Number of frames the track was alive but missed a detection.
        Tracks that flash on/off have many gaps; tracks that move
        continuously (aircraft) have zero or near-zero gaps."""
        return self.duration() - len(self.observations)

    def linearity(self) -> float:
        """Returns 0-1 measure of how linear the track's path is.
        1.0 = points lie exactly on a line; lower = curvier path.

        Computed as the ratio of straight-line displacement to total path
        length. Aircraft trace ~straight lines (~1.0); meteors / streaks
        also show high linearity but are brief; orbs that change direction
        show lower linearity."""
        if len(self.observations) < 3:
            return 1.0
        items = sorted(self.observations.items())
        total_path = 0.0
        for (_, b0), (_, b1) in zip(items, items[1:]):
            dx = b0[0] - b1[0]
            dy = b0[1] - b1[1]
            total_path += (dx * dx + dy * dy) ** 0.5
        if total_path < 1e-6:
            return 1.0
        return min(1.0, self.displacement() / total_path)

    def classify_flash_type(self) -> str:
        """Tag this track as one of:
            'single_flash'  - 1-3 frames at one place, no movement
            'multi_flash'   - blink pattern: long-lived with many gaps
            'streak'        - brief but fast, e.g. meteor or fast UAP
            'steady'        - long-lived, slow, mostly continuous
            'aircraft'      - long, continuous, linear motion (rejected)

        This is informational - filtering happens via separate flags."""
        d = self.duration()
        n = len(self.observations)
        gaps = self.gap_count()
        v = self.avg_velocity()

        if d <= CLASSIFY_FLASH_MAX_FRAMES and n <= CLASSIFY_FLASH_MAX_FRAMES:
            return "single_flash"
        if (d <= CLASSIFY_STREAK_MAX_FRAMES
                and v >= CLASSIFY_STREAK_MIN_VELOCITY):
            return "streak"
        # Multi-flash = many gaps relative to duration. A pure flashing orb
        # might be on for 1 frame, off for 5, on for 1, off for 5...
        if gaps >= max(3, d // 4) and n >= 3:
            return "multi_flash"
        # Continuous and linear and long = aircraft
        if (d >= DEFAULT_AIRCRAFT_MIN_DURATION
                and gaps <= max(2, d // 20)
                and self.linearity() >= DEFAULT_AIRCRAFT_LINEARITY):
            return "aircraft"
        return "steady"

    def smoothed_lum(self) -> float:
        """20-frame rolling mean of peak luminance at the centroid region."""
        if not self.lum_history:
            return 0.0
        return float(np.mean(self.lum_history[-20:]))

    def current_velocity(self) -> tuple[float, float]:
        """Return (vx, vy) in px/frame estimated from the last few observations.
        Uses the same PREDICT_VELOCITY_WINDOW as predicted_position()."""
        if len(self.observations) < 2:
            return (0.0, 0.0)
        items = sorted(self.observations.items())
        window = items[-min(PREDICT_VELOCITY_WINDOW, len(items)):]
        f0, b0 = window[0]
        f_last = items[-1][0]
        b_last = items[-1][1]
        df = f_last - f0
        if df <= 0:
            return (0.0, 0.0)
        return ((b_last[0] - b0[0]) / df,
                (b_last[1] - b0[1]) / df)

    def cardinal_direction(self) -> str:
        """8-point cardinal direction of the current velocity vector.
        N = up = negative-y in image coordinates."""
        vx, vy = self.current_velocity()
        spd = math.hypot(vx, vy)
        if spd < 0.2:
            return "STATIONARY"
        angle = math.degrees(math.atan2(-vy, vx))   # flip y so N = up
        angle = (angle + 360.0) % 360.0
        dirs = ["E", "NE", "N", "NW", "W", "SW", "S", "SE"]
        idx = int((angle + 22.5) / 45) % 8
        return dirs[idx]

    def bbox_at(self, frame_idx: int) -> tuple[float, float, float, float]:
        """Return bbox at frame_idx, linearly interpolating across gaps."""
        if frame_idx in self.observations:
            return self.observations[frame_idx]
        observed = sorted(self.observations.keys())
        before = [f for f in observed if f < frame_idx]
        after = [f for f in observed if f > frame_idx]
        if before and after:
            f0, f1 = before[-1], after[0]
            b0 = self.observations[f0]
            b1 = self.observations[f1]
            t = (frame_idx - f0) / (f1 - f0)
            return tuple(b0[i] + t * (b1[i] - b0[i]) for i in range(4))
        if before:
            return self.observations[before[-1]]
        return self.observations[after[0]]


# ---------------------------------------------------------------------------
# GPU helpers
# ---------------------------------------------------------------------------

def make_gaussian_kernel(size: int, sigma: float,
                         device: torch.device) -> torch.Tensor:
    coords = torch.arange(size, device=device, dtype=torch.float32) - (size - 1) / 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :])[None, None]  # (1,1,k,k)
    return kernel


def gaussian_blur_gpu(img: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """img: (H, W) tensor. Returns blurred (H, W)."""
    pad = kernel.shape[-1] // 2
    x = img[None, None]
    x = F.pad(x, (pad, pad, pad, pad), mode="reflect")
    return F.conv2d(x, kernel)[0, 0]


def sobel_magnitude_gpu(gray_t: torch.Tensor) -> torch.Tensor:
    """Sobel gradient magnitude on a (H, W) grayscale tensor in [0, 1].
    Returns (H, W) magnitude. Sharp edges yield high values (typically
    0.05-0.30); soft cloud edges yield low values (0.005-0.02)."""
    device = gray_t.device
    gx_k = torch.tensor([[[[-1., 0., 1.],
                           [-2., 0., 2.],
                           [-1., 0., 1.]]]],
                        dtype=torch.float32, device=device)
    gy_k = torch.tensor([[[[-1., -2., -1.],
                           [ 0.,  0.,  0.],
                           [ 1.,  2.,  1.]]]],
                        dtype=torch.float32, device=device)
    x = gray_t[None, None]
    gx = F.conv2d(x, gx_k, padding=1)
    gy = F.conv2d(x, gy_k, padding=1)
    return torch.sqrt(gx * gx + gy * gy)[0, 0]


def compute_cloud_mask(frame_bgr: np.ndarray, v_min: int, s_max: int,
                       dilate: int, min_area: int) -> np.ndarray:
    """Segment cloud regions in a BGR frame.

    Returns a uint8 (H, W) mask where 255 = cloud region, 0 = clear sky
    (or non-sky). Pipeline: HSV threshold for bright + unsaturated pixels,
    morphological close to fill internal gaps, connected-component filter
    to drop small bright regions (which might be aircraft, not clouds),
    then dilate to extend the mask over fuzzy cloud edges.

    The min_area protection is critical - without it, a bright airliner
    fuselage in daylight would be classified as a cloud and excluded.
    Real clouds occupy thousands of contiguous pixels."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    s_chan = hsv[..., 1]
    v_chan = hsv[..., 2]
    raw = ((v_chan >= v_min) & (s_chan <= s_max)).astype(np.uint8) * 255

    # Close small holes in cloud bodies caused by texture/noise
    kernel_c = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, kernel_c)

    # Drop connected regions smaller than min_area - these are NOT clouds
    if min_area > 0:
        n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
            raw, connectivity=8)
        if n_labels > 1:
            keep = np.zeros_like(raw)
            # Skip label 0 (background)
            for i in range(1, n_labels):
                if stats[i, cv2.CC_STAT_AREA] >= min_area:
                    keep[labels == i] = 255
            raw = keep

    # Expand to cover the soft cloud edge halo (gradient zone where clouds
    # fade into sky - motion detection will fire there too if we don't cover it)
    if dilate > 0:
        d = max(1, dilate)
        kernel_d = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                              (d * 2 + 1, d * 2 + 1))
        raw = cv2.dilate(raw, kernel_d)

    return raw


def morph_open_gpu(mask: torch.Tensor, k: int = 3) -> torch.Tensor:
    """Binary morphological opening on GPU via min/max pooling."""
    pad = k // 2
    x = mask[None, None].float()
    # erosion = -maxpool(-x); dilation = maxpool(x)
    x = -F.max_pool2d(-x, k, stride=1, padding=pad)
    x = F.max_pool2d(x, k, stride=1, padding=pad)
    return x[0, 0]


def morph_close_gpu(mask: torch.Tensor, k: int = 5) -> torch.Tensor:
    pad = k // 2
    x = mask[None, None].float()
    x = F.max_pool2d(x, k, stride=1, padding=pad)
    x = -F.max_pool2d(-x, k, stride=1, padding=pad)
    return x[0, 0]


def merge_overlapping_boxes(
        boxes: list[tuple[float, float, float, float]],
        gap: float,
) -> list[tuple[float, float, float, float]]:
    """Union boxes whose extents touch or overlap into single enclosing boxes.

    A large object (bird, aircraft) often breaks into several disconnected
    motion blobs because its interior matches the background brightness. Each
    blob becomes its own contour, so one object is reported as many boxes.
    This collapses any group of boxes that lie within `gap` pixels of each
    other (after expanding each box by gap/2 on every side) into one box that
    tightly encloses the whole group.

    Input/output boxes are (cx, cy, w, h). `gap` is in the same (analysis-
    scale) pixel units as the boxes. gap <= 0 disables merging (returns the
    input unchanged). Merging is iterated to a fixed point so chains of
    fragments (A-B, B-C) collapse together.
    """
    if gap <= 0 or len(boxes) < 2:
        return boxes

    # Work in corner form: [x1, y1, x2, y2].
    rects = []
    for cx, cy, w, h in boxes:
        rects.append([cx - w / 2.0, cy - h / 2.0,
                      cx + w / 2.0, cy + h / 2.0])

    half = gap / 2.0
    changed = True
    while changed:
        changed = False
        merged: list[list[float]] = []
        for r in rects:
            placed = False
            for m in merged:
                # Overlap test on the gap-expanded rectangles.
                if (r[0] - half <= m[2] + half and
                        r[2] + half >= m[0] - half and
                        r[1] - half <= m[3] + half and
                        r[3] + half >= m[1] - half):
                    m[0] = min(m[0], r[0])
                    m[1] = min(m[1], r[1])
                    m[2] = max(m[2], r[2])
                    m[3] = max(m[3], r[3])
                    placed = True
                    changed = True
                    break
            if not placed:
                merged.append(list(r))
        rects = merged

    out: list[tuple[float, float, float, float]] = []
    for x1, y1, x2, y2 in rects:
        w = x2 - x1
        h = y2 - y1
        out.append((x1 + w / 2.0, y1 + h / 2.0, w, h))
    return out


def estimate_noise_threshold(curr_gray: torch.Tensor, bg_avg: torch.Tensor,
                             sigma_mult: float) -> float:
    """Estimate a motion threshold from per-pixel noise statistics.

    Returns mean(|curr - bg|) + sigma * std(|curr - bg|). Because moving
    objects occupy a tiny fraction of a sky frame, both stats are dominated
    by static-pixel noise rather than real motion - so this gives a stable
    estimate of where the noise floor actually is for THIS scene."""
    diff = torch.abs(curr_gray - bg_avg)
    return float(diff.mean() + sigma_mult * diff.std())


def enhance_gray(gray_t: torch.Tensor, mode: str, gamma: float,
                 clahe: "cv2.CLAHE | None",
                 dog_k1: "torch.Tensor | None" = None,
                 dog_k2: "torch.Tensor | None" = None,
                 ) -> torch.Tensor:
    """Apply contrast enhancement to a grayscale tensor in [0, 1].

    Returns a new tensor; never modifies the input. Both gamma and CLAHE
    preserve the [0, 1] range and the tensor's device.

    Modes:
      "gamma"  — GPU power-curve transform.
      "clahe"  — CPU tile-based local histogram equalization.
      "dog"    — GPU Difference of Gaussians bandpass filter.
                 Requires dog_k1 and dog_k2 (pre-built kernels).
      "none"   — pass-through.
    """
    if mode == "gamma":
        return gray_t.clamp(0.0, 1.0).pow(gamma)
    if mode == "clahe":
        if clahe is None:
            return gray_t
        cpu_u8 = (gray_t.clamp(0.0, 1.0).cpu().numpy()
                  * 255.0).astype(np.uint8)
        out_u8 = clahe.apply(cpu_u8)
        return (torch.from_numpy(out_u8)
                .to(gray_t.device, non_blocking=True)
                .float() / 255.0)
    if mode == "dog":
        if dog_k1 is None or dog_k2 is None:
            return gray_t   # kernels not built yet; fail soft
        return dog_enhance_gpu(gray_t, dog_k1, dog_k2)
    return gray_t  # "none"


def dog_enhance_gpu(
    gray_t: torch.Tensor,
    kernel1: torch.Tensor,
    kernel2: torch.Tensor,
) -> torch.Tensor:
    """Difference of Gaussians bandpass filter — fully on GPU.

    Subtracts a wide Gaussian blur (kernel2, σ2) from a narrow one
    (kernel1, σ1), isolating mid-spatial-frequency content.  The result
    suppresses both:
      • Low frequencies  — sky gradients, cloud texture, vignetting
      • High frequencies — pixel noise, JPEG/H.264 compression artifacts

    What survives is the band that contains small discrete objects:
    point sources, aircraft silhouettes, slow-moving orbs.

    Args:
        gray_t:  (H, W) float32 tensor in [0, 1] on any device.
        kernel1: (1,1,k,k) kernel from make_gaussian_kernel, σ = dog_sigma1.
        kernel2: (1,1,k,k) kernel from make_gaussian_kernel, σ = dog_sigma2.

    Returns:
        (H, W) float32 tensor in [0, 1] on the same device.
    """
    x = gray_t[None, None]   # (H,W) → (1,1,H,W)

    # kernel1/2 are already (1,1,k,k) — do NOT add extra dims.
    # Use reflect padding (matches gaussian_blur_gpu) to avoid border artefacts.
    pad1 = kernel1.shape[-1] // 2
    pad2 = kernel2.shape[-1] // 2
    blur1 = F.conv2d(F.pad(x, (pad1, pad1, pad1, pad1), mode="reflect"), kernel1)[0, 0]
    blur2 = F.conv2d(F.pad(x, (pad2, pad2, pad2, pad2), mode="reflect"), kernel2)[0, 0]

    dog = (blur1 - blur2).clamp(min=0.0)

    vmax = dog.max()
    if vmax > 1e-6:
        dog = dog / vmax

    return dog


def detect_motion(curr_gray: torch.Tensor, bg_avg: torch.Tensor,
                  threshold: float, min_area: int, max_area: int,
                  min_w: int = 0, min_h: int = 0,
                  max_w: int = 0, max_h: int = 0,
                  min_edge_strength: float = 0.0,
                  gradient_np: "np.ndarray | None" = None,
                  cloud_mask: "np.ndarray | None" = None,
                  persistence_mask: "np.ndarray | None" = None,
                  edge_mask: int = 0,
                  exclusion_mask: "torch.Tensor | None" = None,
                  day_mode: bool = False,
                  morph_open_k: int = -1,
                  morph_close_k: int = -1,
                  merge_gap: int = -1,
                  ) -> tuple[list[tuple[float, float, float, float]],
                             np.ndarray, int, int]:
    """Compute motion mask on GPU, find contours on CPU.
    Returns (boxes, mask_u8, n_cloud_rejected, n_persistence_rejected).

    day_mode=False (night): signed diff — only brightening events fire.
    day_mode=True  (day):   absolute diff — any change fires, including
                            dark objects (birds, aircraft) against bright sky.

    morph_open_k / morph_close_k / merge_gap control fragmentation of large
    objects. Any left at -1 resolves to a day/night-aware default:

      night:  open=3,  close=5,  merge_gap=0  (legacy behavior, no merging)
      day:    open=0,  close=9,  merge_gap=12

    In day mode the opening is skipped by default (it erodes the thin pixel
    bridges that hold a big object together), the closing is widened to fill
    interior gaps, and any blobs that still arrive separately are unioned by
    merge_overlapping_boxes so one object yields one box. Set merge_gap=0 to
    disable merging; raise morph_close_k / merge_gap if large objects still
    split, lower merge_gap if two genuinely separate objects get joined."""
    # Resolve day/night-aware morphology + merge defaults for any sentinel.
    if morph_open_k < 0:
        morph_open_k = 0 if day_mode else 3
    if morph_close_k < 0:
        morph_close_k = 9 if day_mode else 5
    if merge_gap < 0:
        merge_gap = 12 if day_mode else 0
    if day_mode:
        diff = torch.abs(curr_gray - bg_avg)   # absolute: any change
    else:
        diff = curr_gray - bg_avg              # signed: brightening only
    mask = (diff > threshold).float()

    # Edge mask: zero out a border of `edge_mask` pixels on all sides.
    # Done before morphology so the border can't bleed into adjacent
    # rows/cols via dilation. Cheap: just four slice assignments on GPU.
    if edge_mask > 0:
        h, w = mask.shape[-2:]
        em = min(edge_mask, h // 2, w // 2)  # safety clamp
        if em > 0:
            mask[..., :em, :] = 0
            mask[..., -em:, :] = 0
            mask[..., :, :em] = 0
            mask[..., :, -em:] = 0

    # User-drawn exclusion regions: zero out pixels inside any region.
    # Applied before morphology for the same reason.
    if exclusion_mask is not None:
        mask = mask * exclusion_mask

    if morph_open_k >= 3:
        mask = morph_open_gpu(mask, morph_open_k)
    if morph_close_k >= 3:
        mask = morph_close_gpu(mask, morph_close_k)

    mask_np = (mask.cpu().numpy() * 255).astype(np.uint8)
    contours, _ = cv2.findContours(mask_np, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)

    use_edge_filter = min_edge_strength > 0.0 and gradient_np is not None
    grad_h = gradient_np.shape[0] if use_edge_filter else 0
    grad_w = gradient_np.shape[1] if use_edge_filter else 0

    use_cloud_mask = cloud_mask is not None
    cloud_h = cloud_mask.shape[0] if use_cloud_mask else 0
    cloud_w = cloud_mask.shape[1] if use_cloud_mask else 0

    use_persistence_mask = persistence_mask is not None
    pers_h = persistence_mask.shape[0] if use_persistence_mask else 0
    pers_w = persistence_mask.shape[1] if use_persistence_mask else 0

    boxes: list[tuple[float, float, float, float]] = []
    n_cloud_rejected = 0
    n_persistence_rejected = 0

    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        # Width / height filters (0 = disabled for max; mins are simply >= 0)
        if w < min_w or h < min_h:
            continue
        if max_w > 0 and w > max_w:
            continue
        if max_h > 0 and h > max_h:
            continue
        area = w * h
        if not (min_area <= area <= max_area):
            continue

        cx = x + w / 2.0
        cy = y + h / 2.0

        # Cloud-region exclusion: if the centroid lands inside a cloud,
        # this detection is from cloud motion and should be ignored.
        if use_cloud_mask:
            cx_i = max(0, min(cloud_w - 1, int(round(cx))))
            cy_i = max(0, min(cloud_h - 1, int(round(cy))))
            if cloud_mask[cy_i, cx_i] > 0:
                n_cloud_rejected += 1
                continue

        # Persistence-region exclusion: motion that's been at this pixel
        # for many frames is a contrail or similar artifact, not a new arrival.
        if use_persistence_mask:
            cx_i = max(0, min(pers_w - 1, int(round(cx))))
            cy_i = max(0, min(pers_h - 1, int(round(cy))))
            if persistence_mask[cy_i, cx_i] > 0:
                n_persistence_rejected += 1
                continue

        # Edge sharpness check: sample gradient magnitude at every contour vertex.
        # Soft-edged blobs (clouds, vapor, glow) have low mean gradient here.
        if use_edge_filter:
            pts = c.reshape(-1, 2)
            if len(pts) == 0:
                continue
            xs = np.clip(pts[:, 0], 0, grad_w - 1)
            ys = np.clip(pts[:, 1], 0, grad_h - 1)
            edge_mean = float(gradient_np[ys, xs].mean())
            if edge_mean < min_edge_strength:
                continue

        boxes.append((cx, cy, float(w), float(h)))

    # Collapse fragments of one large object into a single box. The per-contour
    # filters above ran on the raw blobs (so noise/cloud rejection still works);
    # this final pass unions the survivors that belong to the same object.
    if merge_gap > 0:
        boxes = merge_overlapping_boxes(boxes, merge_gap)

    return boxes, mask_np, n_cloud_rejected, n_persistence_rejected


# ---------------------------------------------------------------------------
# Live display window (cv2.imshow)
# ---------------------------------------------------------------------------

DISPLAY_WINDOW_NAME = "PODS - Live (q=abort, m=edit mask)"


def _track_color(track: "Track") -> tuple[int, int, int]:
    """BGR color by track maturity. Helps spot stable tracks vs noise flickers."""
    age = track.duration()
    if age < 5:
        return (0, 255, 255)   # yellow - very new
    if age < 30:
        return (0, 255, 0)     # green  - confirmed
    return (255, 0, 255)       # magenta - long-lived


_HUD_FONT = None
_HUD_FONT_LOCK = threading.Lock()


def _hud_font_path():
    roots = []
    win_fonts = Path("C:/Windows/Fonts")
    if win_fonts.is_dir():
        roots.append(win_fonts)
    roots.append(Path(__file__).resolve().parent / "fonts")
    names = ["consolab.ttf", "consola.ttf", "segoeuib.ttf", "segoeui.ttf", "arialbd.ttf", "arial.ttf"]
    return next((r / n for r in roots for n in names if (r / n).is_file()), None)


def _get_hud_font():
    global _HUD_FONT
    if _HUD_FONT is not None:
        return _HUD_FONT
    with _HUD_FONT_LOCK:
        if _HUD_FONT is not None:
            return _HUD_FONT
        path = _hud_font_path()
        try:
            _HUD_FONT = (_PILImageFont.truetype(str(path), 16) if path
                        else _PILImageFont.load_default())
        except Exception:
            _HUD_FONT = _PILImageFont.load_default()
        return _HUD_FONT


def _draw_hud(panel: np.ndarray, lines: list[str], day_mode: bool = False) -> None:
    """Plain crisp text HUD, no background panel. Night mode: white text with
    a black outline for legibility against dark sky footage. Day mode: plain
    black text with no outline at all — an outline there just reads as a
    washed-out white halo behind the text against bright daytime footage.
    Uses a real anti-aliased font via PIL when available, falling back to
    the classic double-pass cv2.putText outline trick."""
    fill_bgr = (0, 0, 0) if day_mode else (255, 255, 255)
    stroke_bgr = (255, 255, 255) if day_mode else (0, 0, 0)
    use_stroke = not day_mode

    if _PIL_OK:
        fill_rgb = fill_bgr[::-1]
        stroke_rgb = stroke_bgr[::-1]
        font = _get_hud_font()
        line_h = 22
        x0, y0 = 10, 8
        w = min(panel.shape[1] - x0, 360)
        h = min(panel.shape[0] - y0, line_h * len(lines) + 8)
        if w <= 0 or h <= 0:
            return
        img = _PILImage.new("RGBA", (w, h), (0, 0, 0, 0))
        d = _PILImageDraw.Draw(img)
        for i, line in enumerate(lines):
            if use_stroke:
                d.text((2, 2 + i * line_h), line, font=font,
                      fill=fill_rgb, stroke_width=2, stroke_fill=stroke_rgb)
            else:
                d.text((2, 2 + i * line_h), line, font=font, fill=fill_rgb)
        rgba = np.asarray(img)
        alpha = (rgba[:, :, 3:4].astype(np.float32) / 255.0)
        rgb_bgr = rgba[:, :, [2, 1, 0]].astype(np.float32)
        region = panel[y0:y0 + h, x0:x0 + w].astype(np.float32)
        panel[y0:y0 + h, x0:x0 + w] = (rgb_bgr * alpha + region * (1 - alpha)).astype(np.uint8)
        return

    for i, line in enumerate(lines):
        y = 22 + i * 20
        if use_stroke:
            cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, stroke_bgr, 3, cv2.LINE_AA)
        cv2.putText(panel, line, (10, y), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, fill_bgr, 1, cv2.LINE_AA)


# ---------------------------------------------------------------------------
# Track overlay drawing helpers (trails, leader lines, datablocks)
# ---------------------------------------------------------------------------

# Trail colour — fixed blue for all tracks so it reads as a consistent
# "motion history" layer distinct from the green leader line.
_TRAIL_COLOR_BGR: tuple[int, int, int] = (220, 80, 0)   # deep blue (BGR)

# Datablock text / background colours
_DB_BG   = (10, 10, 10)
_DB_TEXT = (220, 255, 220)


def _trail_color(track: "Track") -> tuple[int, int, int]:
    """Fixed blue trail colour for all tracks."""
    return _TRAIL_COLOR_BGR


def draw_track_trail(panel: np.ndarray, track: "Track",
                     coord_scale: float, trail_len: int,
                     trail_alpha: float) -> None:
    """Draw a fading polyline for the last `trail_len` observations.

    Each segment fades from dim (oldest) to full colour (newest).
    `coord_scale` maps source-pixel coords → display-pixel coords.
    `trail_alpha` is an overall opacity multiplier in [0, 1]."""
    if len(track.observations) < 2:
        return
    items = sorted(track.observations.items())[-trail_len:]
    base_col = _trail_color(track)
    n = len(items)
    for i in range(1, n):
        fade = (i / n) * trail_alpha          # 0 → 1 along trail
        col = tuple(int(c * fade) for c in base_col)
        thickness = max(1, int(2 * fade))
        x0 = int(items[i - 1][1][0] * coord_scale)
        y0 = int(items[i - 1][1][1] * coord_scale)
        x1 = int(items[i    ][1][0] * coord_scale)
        y1 = int(items[i    ][1][1] * coord_scale)
        cv2.line(panel, (x0, y0), (x1, y1), col, thickness, cv2.LINE_AA)


def draw_leader_line(panel: np.ndarray, track: "Track",
                     coord_scale: float, length_px: int = 50) -> None:
    """Plain green line in the direction of current velocity from the track centroid."""
    vx, vy = track.current_velocity()
    spd = math.hypot(vx, vy)
    if spd < 0.2 or track.position is None:
        return
    cx, cy, _, _ = track.last_bbox
    nx, ny = vx / spd, vy / spd
    sx = int(cx * coord_scale)
    sy = int(cy * coord_scale)
    ex = int((cx + nx * length_px) * coord_scale)
    ey = int((cy + ny * length_px) * coord_scale)
    # Plain line — no arrowhead — in green, matching datablock connector style
    cv2.line(panel, (sx, sy), (ex, ey), (0, 220, 0), 2, cv2.LINE_AA)


def draw_track_datablock(panel: np.ndarray, track: "Track",
                         coord_scale: float, fps: float,
                         panel_w: int, panel_h: int) -> None:
    """Semi-transparent datablock teed off a corner of the detection bounding box.

    The block is offset from the bbox corner (with its 10-px buffer applied) on
    whichever side has the most room, with a 25-px green leader line running at
    45° from the bbox corner to the nearest corner of the block."""
    BBOX_BUF = 10          # must match the buffer used in render_display
    CONNECTOR_COLOR = (0, 220, 0)   # green — matches leader line
    CONNECTOR_LEN = 25     # length (px) of the 45° leader line tying block to bbox
    CONN_OFF = int(round(CONNECTOR_LEN / math.sqrt(2)))   # per-axis 45° offset

    cx, cy, bw, bh = track.last_bbox
    # Buffered bbox corners in display pixels
    bx1 = int((cx - bw / 2) * coord_scale) - BBOX_BUF
    by1 = int((cy - bh / 2) * coord_scale) - BBOX_BUF
    bx2 = int((cx + bw / 2) * coord_scale) + BBOX_BUF
    by2 = int((cy + bh / 2) * coord_scale) + BBOX_BUF

    speed_pps = track.avg_velocity() * fps
    direction = track.cardinal_direction()
    lum_val   = track.smoothed_lum()

    lines = [
        f"ID   #{track.id:04d}",
        f"DIR  {direction}",
        f"SPD  {speed_pps:6.1f} px/s",
        f"LUM  {lum_val:5.1f}",
    ]

    font, fs, th, pad, lh = cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1, 4, 13
    tw = max(cv2.getTextSize(ln, font, fs, th)[0][0] for ln in lines)
    blk_w, blk_h = tw + pad * 2, len(lines) * lh + pad * 2

    # Choose the side with the most space and offset the block along a 45°
    # leader line from the top corner of the bbox. The line rises up-and-out
    # (up-right on the right side, up-left on the left side); the block's
    # near corner sits at the line's far end.
    right_space = panel_w - bx2
    left_space  = bx1

    conn_end_y = by1 - CONN_OFF             # line rises upward in both cases
    if right_space >= left_space:
        # Tee off the top-right corner, line goes up-right
        conn_bx = bx2
        conn_end_x = bx2 + CONN_OFF
        blk_x = conn_end_x                  # block sits up-and-right of the end
    else:
        # Tee off the top-left corner, line goes up-left
        conn_bx = bx1
        conn_end_x = bx1 - CONN_OFF
        blk_x = conn_end_x - blk_w          # block sits up-and-left of the end

    # Block hangs above the line end; its lower near-corner meets the endpoint.
    attach_y = by1
    blk_y = conn_end_y - blk_h
    blk_y = max(blk_y, 2)
    blk_y = min(blk_y, panel_h - blk_h - 2)

    # Semi-transparent dark background
    roi = panel[blk_y:blk_y + blk_h, blk_x:blk_x + blk_w]
    if roi.size:
        dark = np.full_like(roi, _DB_BG[0])
        cv2.addWeighted(dark, 0.72, roi, 0.28, 0, dst=roi)

    # Coloured border (track maturity colour)
    col = _track_color(track)
    cv2.rectangle(panel, (blk_x, blk_y),
                  (blk_x + blk_w, blk_y + blk_h), col, 1, cv2.LINE_AA)

    # Text rows
    for i, ln in enumerate(lines):
        cv2.putText(panel, ln, (blk_x + pad, blk_y + pad + (i + 1) * lh - 2),
                    font, fs, _DB_TEXT, th, cv2.LINE_AA)

    # Green 25-px leader line at 45° from the bbox corner to the block's
    # near corner. If vertical clamping shifted the block, a short stub joins
    # the line end to the block corner so they stay attached.
    cv2.line(panel,
             (conn_bx, attach_y),
             (conn_end_x, conn_end_y),
             CONNECTOR_COLOR, 1, cv2.LINE_AA)

    block_corner_y = blk_y + blk_h      # lower near-corner of the block
    if block_corner_y != conn_end_y:
        cv2.line(panel,
                 (conn_end_x, conn_end_y),
                 (conn_end_x, block_corner_y),
                 CONNECTOR_COLOR, 1, cv2.LINE_AA)


def render_display(frame_bgr: np.ndarray,
                   mask_u8: np.ndarray | None,
                   active_tracks: list["Track"],
                   frame_idx: int, current_threshold: float,
                   n_dets: int, max_dim: int, show_mask: bool,
                   status: str = "active",
                   cloud_mask: "np.ndarray | None" = None,
                   persistence_mask: "np.ndarray | None" = None,
                   src_w: int = 0, src_h: int = 0,
                   # ── Overlay options (fed from HeuristicMonitor) ──────────
                   show_trails: bool = True,
                   trail_len: int = 60,
                   trail_alpha: float = 1.0,
                   show_leader: bool = True,
                   leader_len: int = 50,
                   show_datablock: bool = True,
                   fps_for_speed: float = 30.0,
                   monitor: "HeuristicMonitor | None" = None,
                   day_mode: bool = False,
                   ) -> str:
    """Render the live preview panel and return the user's requested
    action: "quit" if 'q' was pressed, "mask" if 'm' was pressed
    (open the live exclusion-mask editor), or "" for no action.

    `frame_bgr` may be a downscaled analysis frame for efficiency — passing
    a 1080p analysis frame instead of a full 4K source frame cuts the resize
    cost by 4x. When frame_bgr is downscaled, pass `src_w` and `src_h` as
    the original source dimensions so track overlay coordinates (which are
    always in source/full-res space) get mapped to the correct display pixels.
    If src_w/src_h are 0, frame_bgr is assumed to be full-resolution.
    """
    # Live FPS: measured from wall-clock time between successive
    # render_display calls and smoothed with an EMA so the number is
    # readable rather than jittery. State lives on the function object
    # so all call sites (file/stream, warmup/active) share one meter.
    _now = time.time()
    _prev = getattr(render_display, "_last_ts", None)
    if _prev is not None:
        _dt = _now - _prev
        if _dt > 0:
            _inst = 1.0 / _dt
            _ema = getattr(render_display, "_fps_ema", None)
            render_display._fps_ema = (
                _inst if _ema is None else 0.9 * _ema + 0.1 * _inst)
    render_display._last_ts = _now
    fps_val = getattr(render_display, "_fps_ema", 0.0) or 0.0

    h, w = frame_bgr.shape[:2]
    # Always scale the analysis frame so its longest edge == max_dim.
    # Using a plain ratio (not a ceiling-clamped formula) means zoom < 1.0
    # reliably shrinks the window even when the analysis frame is already
    # smaller than the default 1280-px max_dim.
    scale = max_dim / max(h, w)
    # Never upscale beyond 1:1 - enlarging a small analysis frame looks bad
    # and wastes CPU. Down-scaling is always allowed so zoom works correctly.
    scale = min(scale, 1.0)
    disp_w = max(1, int(w * scale))
    disp_h = max(1, int(h * scale))

    # coord_scale maps source (full-res) track coordinates -> display pixels.
    #
    # The correct formula is simply disp_w / src_w (same ratio as disp_h /
    # src_h). It accounts for any combination of analysis downscale and
    # zoom without any conditional branches or intermediate max_dim math.
    #
    # Old formula used  max_dim / max(src_h, src_w)  which broke when the
    # analysis frame was smaller than max_dim (zoom < 1.0 case) because the
    # "else 1.0" clamp produced a ratio that no longer matched the actual
    # disp_w/disp_h computed from the analysis frame above.
    if src_w > 0 and src_h > 0:
        coord_scale = disp_w / src_w  # == disp_h / src_h for the same aspect
    else:
        coord_scale = scale

    panel = cv2.resize(frame_bgr, (disp_w, disp_h))
    if not panel.flags.writeable:
        panel = panel.copy()

    # Cloud-mask overlay: paint masked regions translucent red so the
    # user can see exactly what's being excluded.
    if cloud_mask is not None:
        cm_resized = cv2.resize(cloud_mask, (disp_w, disp_h),
                                interpolation=cv2.INTER_NEAREST)
        red = np.zeros_like(panel)
        red[:, :, 2] = 255  # BGR: red channel
        cm_bool = cm_resized > 0
        panel[cm_bool] = cv2.addWeighted(panel, 0.6, red, 0.4, 0)[cm_bool]

    # Persistence-mask overlay: paint lingering-motion regions translucent
    # orange. Distinct from the cloud-mask red so both can be on at once.
    if persistence_mask is not None:
        pm_resized = cv2.resize(persistence_mask, (disp_w, disp_h),
                                interpolation=cv2.INTER_NEAREST)
        orange = np.zeros_like(panel)
        orange[:, :, 0] = 0       # B
        orange[:, :, 1] = 140     # G
        orange[:, :, 2] = 255     # R   -> BGR (0, 140, 255) is orange
        pm_bool = pm_resized > 0
        panel[pm_bool] = cv2.addWeighted(panel, 0.55, orange, 0.45, 0)[pm_bool]

    # ── Track overlays ────────────────────────────────────────────────────
    # Trails: drawn for ALL tracked objects (including those that missed this
    # frame) so the path persists even during brief detection gaps.
    if show_trails:
        for t in active_tracks:
            draw_track_trail(panel, t, coord_scale, trail_len, trail_alpha)

    # Per-active-track overlays
    for t in active_tracks:
        cx, cy, bw, bh = t.last_bbox
        x1 = int((cx - bw / 2) * coord_scale)
        y1 = int((cy - bh / 2) * coord_scale)
        x2 = int((cx + bw / 2) * coord_scale)
        y2 = int((cy + bh / 2) * coord_scale)
        # 10-px buffer so the box doesn't overlap the detected object
        x1, y1 = max(0, x1 - 10), max(0, y1 - 10)
        x2, y2 = min(disp_w - 1, x2 + 10), min(disp_h - 1, y2 + 10)
        color = _track_color(t)
        cv2.rectangle(panel, (x1, y1), (x2, y2), color, 1)

        # Leader line (velocity arrow)
        if show_leader:
            draw_leader_line(panel, t, coord_scale, leader_len)

        # Datablock (ID / direction / speed / luminance)
        if show_datablock:
            draw_track_datablock(panel, t, coord_scale,
                                 fps_for_speed, disp_w, disp_h)

    _draw_hud(panel, [
        f"Frame {frame_idx}  [{status}]",
        f"Threshold {current_threshold:.4f}",
        f"FPS {fps_val:.1f}",
    ], day_mode=day_mode)

    if show_mask and mask_u8 is not None:
        mask_resized = cv2.resize(mask_u8, (disp_w, disp_h),
                                  interpolation=cv2.INTER_NEAREST)
        mask_bgr = cv2.cvtColor(mask_resized, cv2.COLOR_GRAY2BGR)
        cv2.putText(mask_bgr, "Motion mask", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(mask_bgr, "Motion mask", (10, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
        panel = cv2.hconcat([panel, mask_bgr])

    # Combined Live + Heuristics view: when the heuristics window is hosting
    # the feed, push the finished panel into its embedded video label instead
    # of opening a separate cv2 window. 'q'/'m' arrive via tk key bindings
    # rather than cv2.waitKey, so we read them from the monitor here.
    if monitor is not None and monitor.embedded_display_active():
        monitor.push_frame(panel)
        return monitor.get_pending_action()

    cv2.imshow(DISPLAY_WINDOW_NAME, panel)
    key = cv2.waitKey(1) & 0xFF
    if key == ord("q"):
        return "quit"
    if key == ord("m"):
        return "mask"
    return ""


# ---------------------------------------------------------------------------
# Tracking
# ---------------------------------------------------------------------------

def update_tracks(active: list[Track], finished: list[Track],
                  detections: list[tuple[float, float, float, float]],
                  frame_idx: int, max_dist: int, max_misses: int,
                  next_id: int) -> tuple[list[Track], int]:
    """Greedy centroid association with velocity-based prediction.

    Each track's expected position at the current frame is predicted from
    its recent velocity, so brief detection misses or fast-moving objects
    don't break track continuity. Detections are matched against
    *predicted* positions, not last-observed ones."""
    used_tracks: set[int] = set()
    used_dets: set[int] = set()

    if active and detections:
        # Predict every active track's expected centroid for this frame
        # once, then reuse during pair generation.
        predicted = [t.predicted_position(frame_idx) for t in active]
        pairs = []
        for ti, (pcx, pcy, _, _) in enumerate(predicted):
            for di, (dcx, dcy, _, _) in enumerate(detections):
                dx = pcx - dcx
                dy = pcy - dcy
                pairs.append((dx * dx + dy * dy, ti, di))
        pairs.sort()
        max_sq = max_dist * max_dist
        for sq, ti, di in pairs:
            if sq > max_sq:
                break
            if ti in used_tracks or di in used_dets:
                continue
            active[ti].update(frame_idx, detections[di])
            used_tracks.add(ti)
            used_dets.add(di)

    # Tracks that didn't get a detection this frame
    for ti, t in enumerate(active):
        if ti not in used_tracks:
            t.misses += 1

    # Retire dead tracks
    still_active = [t for t in active if t.misses <= max_misses]
    finished.extend(t for t in active if t.misses > max_misses)

    # Spawn new tracks for unmatched detections
    for di, det in enumerate(detections):
        if di not in used_dets:
            still_active.append(Track(next_id, frame_idx, det))
            next_id += 1

    return still_active, next_id


def merge_track_fragments(tracks: list[Track], max_gap_frames: int,
                          max_gap_dist: float
                          ) -> tuple[list[Track], int]:
    """Stitch together tracks that represent a single object split across
    short detection gaps.

    Algorithm: for each candidate B (in chronological order of start frame),
    look for a prior A whose end is within max_gap_frames of B's start AND
    whose velocity-predicted position at B's start frame is within
    max_gap_dist of B's actual start position. The closest such A absorbs B.

    Because we process B's in order, chains of fragments collapse correctly:
    A absorbs B; later, when we look at C, A (now extended through B's frames)
    is still a candidate. Velocity prediction uses A's full extended history
    at each step.

    Returns (merged_tracks, n_merges)."""
    if len(tracks) < 2:
        return tracks, 0

    # Sort by start frame so chronologically-earlier tracks are tested as A
    # before any candidate B.
    sorted_tracks = sorted(tracks, key=lambda t: t.start_frame)
    # `active[j] is None` marks a track as already absorbed
    active: list[Track | None] = list(sorted_tracks)
    n_merges = 0

    for i in range(len(active)):
        b = active[i]
        if b is None:
            continue

        best_j = -1
        best_dist = float("inf")
        for j in range(i):
            a = active[j]
            if a is None:
                continue
            gap = b.start_frame - a.last_seen_frame
            if gap < 1 or gap > max_gap_frames:
                continue

            pred = a.predicted_position(b.start_frame)
            b_start_pos = b.observations[b.start_frame]
            dx = pred[0] - b_start_pos[0]
            dy = pred[1] - b_start_pos[1]
            dist = (dx * dx + dy * dy) ** 0.5
            if dist <= max_gap_dist and dist < best_dist:
                best_dist = dist
                best_j = j

        if best_j >= 0:
            a = active[best_j]
            assert a is not None  # narrows type for static checkers
            # Absorb B's observations into A (preserves frame ordering since
            # we just merge dicts and update the end frame)
            for f, bb in b.observations.items():
                a.observations[f] = bb
            a.last_seen_frame = b.last_seen_frame
            active[i] = None
            n_merges += 1

    merged = [t for t in active if t is not None]
    return merged, n_merges


# ---------------------------------------------------------------------------
# Background frame-decoder thread
# ---------------------------------------------------------------------------

class FrameQueue:
    """Decode frames in a background thread so the GPU never stalls waiting
    for the CPU decoder.

    cv2.VideoCapture.read() blocks for the decode time of each frame — on
    4K HEVC/H.264 that can be 50-100 ms on a mid-range CPU, long enough to
    be the bottleneck even when the GPU is fast. Running the decoder on a
    separate thread lets decode and GPU work overlap.

    maxsize=4 buffers up to 4 decoded frames (~100 MB at 4K) to absorb
    decode jitter without unbounded memory growth. The queue fills during
    warmup (when the GPU is less loaded) and drains during peak detection.
    """

    def __init__(self, cap: cv2.VideoCapture, maxsize: int = 4):
        self._q: queue.Queue = queue.Queue(maxsize=maxsize)
        self._t = threading.Thread(target=self._run, args=(cap,), daemon=True)
        self._t.start()

    def _run(self, cap: cv2.VideoCapture) -> None:
        while True:
            ret, frame = cap.read()
            self._q.put((ret, frame))
            if not ret:
                break  # sentinel already in queue; thread exits

    def read(self) -> tuple[bool, "np.ndarray | None"]:
        return self._q.get()


def _scale_regions(regions: "list[tuple[int,int,int,int]]",
                   scale: float) -> "list[tuple[int,int,int,int]]":
    """Scale exclusion region coordinates by `scale`.

    Exclusion regions are always stored in source (full-res) pixel coords.
    When building the exclusion mask tensor for analysis frames, the regions
    must first be scaled down to analysis resolution. This helper does that
    conversion without mutating the original list.
    """
    if scale == 1.0 or not regions:
        return regions
    return [
        (int(x1 * scale), int(y1 * scale),
         int(x2 * scale), int(y2 * scale))
        for x1, y1, x2, y2 in regions
    ]


# ---------------------------------------------------------------------------
# Pass 1: detect & track
# ---------------------------------------------------------------------------

class VideoOpenError(RuntimeError):
    """Raised when a source video can't be opened for detection.

    This used to be a sys.exit(1) call. sys.exit() raises SystemExit, a
    BaseException — it silently escapes the plain `except Exception`
    handlers used by callers that run detect_and_track() on a background
    thread (do.py's AutoCollect / Download & Analyze workers), so a bad
    file could kill that worker thread with no clean error surfaced to
    the GUI. Raising a normal exception lets every caller (CLI batch
    loop, GUI worker threads) handle a single unreadable file the same
    way it handles any other per-file failure.
    """


def detect_and_track(video_path: Path, args: argparse.Namespace,
                     device: torch.device,
                     monitor: "HeuristicMonitor | None" = None,
                     n_written_so_far: int = 0,
                     exclusion_regions: "list[tuple[int, int, int, int]] | None"
                     = None,
                     ) -> tuple[list[Track], int, float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        msg = f"cannot open video: {video_path}"
        print(f"ERROR: {msg}", file=sys.stderr)
        raise VideoOpenError(msg)

    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Video: {w}x{h}, {total} frames @ {fps:.2f} fps "
              f"(~{total / fps:.1f}s)")

        # --- Analysis downscale ---
        # All GPU ops (CLAHE, blur, bg-model, morphology, mask transfer) run at
        # analysis resolution. Bounding boxes are scaled back up to source coords
        # before tracking so clips are always written at full resolution.
        analysis_scale = float(getattr(args, 'analysis_scale', 1.0))
        # Clamp to a sane range
        analysis_scale = max(0.1, min(1.0, analysis_scale))
        if analysis_scale < 1.0:
            aw = max(1, int(w * analysis_scale))
            ah = max(1, int(h * analysis_scale))
            print(f"Analysis scale: {analysis_scale:.2f}  "
                  f"({aw}x{ah} from {w}x{h})")
        else:
            aw, ah = w, h

        # Start background decoder thread AFTER reading cap properties (which
        # need sequential access) but BEFORE the frame loop.
        frame_reader = FrameQueue(cap, maxsize=4)

        # Build the exclusion mask. Static unless the user presses 'm' in the
        # live display to add/edit regions mid-run (file mode supports this
        # too, though it's most useful for streams).
        # Regions are always stored in SOURCE (full-res) coords. When analysis
        # downscaling is active we scale them to analysis coords before building
        # the tensor so it matches the analysis-resolution frames.
        live_exclusion_regions: list[tuple[int, int, int, int]] = list(
            exclusion_regions or [])
        exclusion_mask_t = build_exclusion_mask(
            _scale_regions(exclusion_regions or [], analysis_scale),
            (ah, aw), device)
        if exclusion_mask_t is not None:
            excluded_px = int((1.0 - exclusion_mask_t).sum().item())
            total_px = ah * aw
            print(f"Exclusion mask: {len(exclusion_regions)} region(s), "
                  f"{excluded_px} pixels excluded "
                  f"({100*excluded_px/total_px:.1f}% of analysis frame)")

        blur_kernel = make_gaussian_kernel(7, 1.5, device)
        bg_avg: torch.Tensor | None = None
        active_tracks: list[Track] = []
        finished_tracks: list[Track] = []
        next_id = 0

        # Day-mode: swap in adjusted defaults where the user hasn't explicitly
        # overridden them.  getattr guards against older arg namespaces.
        if getattr(args, 'day_mode', False):
            print("Mode: DAY  (absolute diff, faster bg, shorter warmup)")
            if args.bg_alpha       == DEFAULT_BG_ALPHA:          args.bg_alpha       = DAY_BG_ALPHA
            if args.warmup         == DEFAULT_WARMUP:            args.warmup         = DAY_WARMUP
            if args.threshold      == DEFAULT_THRESHOLD:         args.threshold      = DAY_THRESHOLD
            if args.adaptive_sigma == DEFAULT_ADAPTIVE_SIGMA:    args.adaptive_sigma = DAY_ADAPTIVE_SIGMA
            if args.max_area       == DEFAULT_MAX_AREA:          args.max_area       = DAY_MAX_AREA
            if args.persistence_filter == DEFAULT_PERSISTENCE_FILTER:
                args.persistence_filter = DAY_PERSISTENCE_FILTER
        else:
            print("Mode: NIGHT  (brightening only, slow bg, persistence filter)")

        # Construct CLAHE once and reuse for every frame. Keeping the same
        # object means consistent enhancement parameters across the whole video.
        clahe_obj: "cv2.CLAHE | None" = None
        dog_kernel1: "torch.Tensor | None" = None
        dog_kernel2: "torch.Tensor | None" = None
        if args.enhance == "clahe":
            clahe_obj = cv2.createCLAHE(
                clipLimit=args.clahe_clip,
                tileGridSize=(args.clahe_tile, args.clahe_tile))
            print(f"Enhancement: CLAHE (clip={args.clahe_clip}, "
                  f"tile={args.clahe_tile}x{args.clahe_tile})")
        elif args.enhance == "gamma":
            print(f"Enhancement: gamma {args.gamma}")
        elif args.enhance == "dog":
            # Kernel sizes: ceil(6σ) rounded up to next odd integer.
            import math as _math
            k1 = max(3, int(_math.ceil(args.dog_sigma1 * 6)) | 1)
            k2 = max(5, int(_math.ceil(args.dog_sigma2 * 6)) | 1)
            dog_kernel1 = make_gaussian_kernel(k1, args.dog_sigma1, device)
            dog_kernel2 = make_gaussian_kernel(k2, args.dog_sigma2, device)
            print(f"Enhancement: DoG  σ1={args.dog_sigma1} (k={k1})  "
                  f"σ2={args.dog_sigma2} (k={k2})")

        # Adaptive-threshold state
        adaptive_threshold: float | None = None
        threshold_history: list[float] = []
        n_capped_frames = 0  # frames discarded by --max-detections

        # Cloud-mask state
        cloud_mask_np: "np.ndarray | None" = None
        last_cloud_refresh = -10**9   # force first build on first detection frame
        n_cloud_rejected_total = 0
        if args.mask_clouds:
            print(f"Cloud masking: V>={args.cloud_brightness}, "
                  f"S<={args.cloud_saturation}, dilate={args.cloud_dilate}, "
                  f"min_area={args.cloud_min_area}, refresh every "
                  f"{args.cloud_refresh} frames")

        # Persistence-map state
        persistence_map: "torch.Tensor | None" = None
        persistence_mask_np: "np.ndarray | None" = None
        n_persistence_rejected_total = 0
        if args.persistence_filter:
            print(f"Persistence filter: decay={args.persistence_decay}, "
                  f"threshold={args.persistence_threshold}")

        bar_fmt = ("{l_bar}{bar}| {n_fmt}/{total_fmt} frames "
                   "[{elapsed}<{remaining}, {rate_fmt}{postfix}]")
        pbar = tqdm(total=total, desc="Detecting", unit="f",
                    bar_format=bar_fmt, disable=args.no_progress)

        # Heuristics window state (no-op if monitor is None)
        heur_start_time = time.time()
        heur_last_update = heur_start_time
        heur_last_frame = 0
        heur_last_finished = 0  # for per-interval "tracks ended" delta
        # In file mode there's no live FPS over wall-clock time the way stream
        # mode has (we're processing as fast as the GPU allows). Show
        # processing-fps so the user still sees a useful throughput number.

        frame_idx = 0
        while True:
            if monitor is not None and monitor.is_stopped():
                time.sleep(0.1)
                continue
            ret, frame = frame_reader.read()
            if not ret:
                break

            # Downscale to analysis resolution (all GPU ops below run at this size).
            # `frame` (full-res) is kept for display and clip writing.
            if analysis_scale < 1.0:
                analysis_frame = cv2.resize(frame, (aw, ah),
                                            interpolation=cv2.INTER_AREA)
            else:
                analysis_frame = frame

            gray = cv2.cvtColor(analysis_frame, cv2.COLOR_BGR2GRAY)
            gray_t = (torch.from_numpy(gray)
                      .to(device, non_blocking=True)
                      .float() / 255.0)

            # Contrast enhancement (analysis-only; output clips stay unenhanced).
            # Applied before blur so noise smoothing follows contrast amplification.
            if args.enhance != "none":
                gray_t = enhance_gray(gray_t, args.enhance, args.gamma,
                                      clahe_obj, dog_kernel1, dog_kernel2)

            gray_t = gaussian_blur_gpu(gray_t, blur_kernel)

            # Read zoom once per frame so both render_display calls below use
            # the same value and there's only one lock acquisition per frame.
            _disp_zoom = (monitor.get_display_zoom()
                          if monitor is not None else 1.0)
            _eff_max_dim = max(64, int(args.display_max_dim * _disp_zoom))
            _ov_cfg = monitor.get_overlay_config() if monitor is not None else {}

            if bg_avg is None:
                bg_avg = gray_t.clone()
            elif frame_idx < args.warmup:
                # Just build the background, don't try to detect yet
                bg_avg = args.bg_alpha * gray_t + (1 - args.bg_alpha) * bg_avg
                if args.display:
                    _action = render_display(
                        analysis_frame, None, [], frame_idx,
                        args.threshold, 0,
                        _eff_max_dim,
                        show_mask=args.display_mask,
                        status=f"warmup {frame_idx}/{args.warmup}",
                        src_w=w, src_h=h,
                        fps_for_speed=fps,
                        monitor=monitor, day_mode=getattr(args, 'day_mode', False),
                        **_ov_cfg)
                    if _action == "quit":
                        print("\nUser pressed 'q' in display window - aborting run.")
                        raise KeyboardInterrupt
                    if _action == "mask":
                        live_exclusion_regions, _src_mask_t = (
                            handle_live_mask(frame, live_exclusion_regions,
                                             device, exclusion_mask_t))
                        # handle_live_mask builds its tensor at source resolution.
                        # Rebuild at analysis resolution so detect_motion gets the
                        # correctly-sized mask.
                        exclusion_mask_t = build_exclusion_mask(
                            _scale_regions(live_exclusion_regions, analysis_scale),
                            (ah, aw), device)
            else:
                # Pick the threshold for this frame
                if args.adaptive:
                    est = estimate_noise_threshold(gray_t, bg_avg,
                                                   args.adaptive_sigma)
                    # Clamp to sane bounds.
                    est = min(max(est, ADAPTIVE_MIN_THRESHOLD),
                              ADAPTIVE_MAX_THRESHOLD)
                    if adaptive_threshold is None:
                        adaptive_threshold = est
                    else:
                        adaptive_threshold = (
                            (1 - ADAPTIVE_EMA_ALPHA) * adaptive_threshold
                            + ADAPTIVE_EMA_ALPHA * est)
                    current_threshold = adaptive_threshold
                    threshold_history.append(adaptive_threshold)
                    # Show live threshold next to the progress bar
                    pbar.set_postfix_str(f"thr={current_threshold:.4f}",
                                         refresh=False)
                else:
                    current_threshold = args.threshold

                # Manual override from the heuristics window (if any). Wins
                # over both adaptive and the CLI default so the user can dial
                # sensitivity in real time.
                if monitor is not None:
                    _ovr = monitor.get_threshold_override()
                    if _ovr is not None:
                        current_threshold = _ovr

                # Compute gradient magnitude only when edge-strength filter is on.
                # The result is used per-contour to reject soft-edged cloud blobs.
                gradient_np: "np.ndarray | None" = None
                if args.min_edge_strength > 0.0:
                    grad_t = sobel_magnitude_gpu(gray_t)
                    gradient_np = grad_t.cpu().numpy()

                # Refresh cloud mask periodically. Clouds drift slowly so reusing
                # the same mask for cloud_refresh frames is essentially lossless
                # and keeps per-frame cost low.
                if args.mask_clouds and (
                        cloud_mask_np is None or
                        (frame_idx - last_cloud_refresh) >= args.cloud_refresh):
                    cloud_mask_np = compute_cloud_mask(
                        analysis_frame, args.cloud_brightness, args.cloud_saturation,
                        args.cloud_dilate, args.cloud_min_area)
                    last_cloud_refresh = frame_idx

                # Threshold the persistence map for this frame's rejection check.
                # Uses the value of persistence as it was BEFORE this frame's
                # contribution, so a brand-new arrival isn't penalized by the
                # detection it just produced.
                if args.persistence_filter and persistence_map is not None:
                    persistence_mask_np = (
                        (persistence_map > args.persistence_threshold)
                        .cpu().numpy().astype(np.uint8) * 255)
                else:
                    persistence_mask_np = None

                dets, mask_u8, n_cloud_rej, n_pers_rej = detect_motion(
                    gray_t, bg_avg, current_threshold,
                    args.min_area, args.max_area,
                    args.min_width, args.min_height,
                    args.max_width, args.max_height,
                    args.min_edge_strength,
                    gradient_np,
                    cloud_mask_np if args.mask_clouds else None,
                    persistence_mask_np,
                    edge_mask=args.edge_mask,
                    exclusion_mask=exclusion_mask_t,
                    day_mode=getattr(args, 'day_mode', False))
                n_cloud_rejected_total += n_cloud_rej
                n_persistence_rejected_total += n_pers_rej

                # Scale detections back to source (full-res) coordinates.
                # Tracking, clip-writing, and display overlays all work in source
                # coords, so this single rescale is the only place we need to
                # adjust. The factor is the reciprocal of analysis_scale.
                if analysis_scale < 1.0 and dets:
                    inv = 1.0 / analysis_scale
                    dets = [(cx * inv, cy * inv, bw * inv, bh * inv)
                            for cx, cy, bw, bh in dets]

                # Update persistence map with this frame's motion.
                # Allocate lazily so we know the correct shape from the mask.
                if args.persistence_filter:
                    motion_t = (torch.from_numpy(mask_u8 > 0)
                                .to(device, non_blocking=True).float())
                    if persistence_map is None:
                        persistence_map = motion_t * (1.0 - args.persistence_decay)
                    else:
                        persistence_map = (
                            args.persistence_decay * persistence_map
                            + (1.0 - args.persistence_decay) * motion_t)

                # Noise-spike safety valve: drop the frame entirely if it
                # produced an absurd number of detections
                frame_capped = (args.max_detections > 0 and
                                len(dets) > args.max_detections)
                if frame_capped:
                    n_capped_frames += 1
                    # Still age existing tracks (treat as a "miss" frame for them)
                    for t in active_tracks:
                        t.misses += 1
                    still_active = [t for t in active_tracks
                                    if t.misses <= args.max_misses]
                    finished_tracks.extend(t for t in active_tracks
                                           if t.misses > args.max_misses)
                    active_tracks = still_active
                else:
                    active_tracks, next_id = update_tracks(
                        active_tracks, finished_tracks, dets, frame_idx,
                        args.max_match_dist, args.max_misses, next_id)

                # Luminance sampling: record mean brightness at each active
                # track's centroid on the analysis (gray) frame.  We sample
                # on the analysis frame because gray_t is already on GPU and
                # we want the pre-background-subtraction value (raw brightness).
                _gray_np_lum = (gray_t.cpu().numpy() * 255.0).astype(np.uint8)
                for _t in active_tracks:
                    _cx, _cy, _bw, _bh = _t.last_bbox
                    # Scale to analysis-frame coords
                    _ax = int(round(_cx * analysis_scale))
                    _ay = int(round(_cy * analysis_scale))
                    _r  = max(1, int(max(_bw, _bh) * analysis_scale * 0.5))
                    _h_lum, _w_lum = _gray_np_lum.shape
                    _x1l = max(0, _ax - _r); _x2l = min(_w_lum, _ax + _r + 1)
                    _y1l = max(0, _ay - _r); _y2l = min(_h_lum, _ay + _r + 1)
                    if _x2l > _x1l and _y2l > _y1l:
                        _lum = float(_gray_np_lum[_y1l:_y2l, _x1l:_x2l].max())
                    else:
                        _lum = 0.0
                    _t.lum_history.append(_lum)
                    if len(_t.lum_history) > 20:
                        _t.lum_history = _t.lum_history[-20:]

                bg_avg = args.bg_alpha * gray_t + (1 - args.bg_alpha) * bg_avg

                # Live display (after tracking so overlays show track IDs)
                if args.display:
                    status = "CAPPED" if frame_capped else "active"
                    _action = render_display(
                        analysis_frame, mask_u8, active_tracks, frame_idx,
                        current_threshold, len(dets),
                        _eff_max_dim,
                        show_mask=args.display_mask,
                        status=status,
                        cloud_mask=cloud_mask_np if args.mask_clouds else None,
                        persistence_mask=(persistence_mask_np
                                          if args.persistence_filter else None),
                        src_w=w, src_h=h,
                        fps_for_speed=fps,
                        monitor=monitor, day_mode=getattr(args, 'day_mode', False),
                        **_ov_cfg)
                    if _action == "quit":
                        print("\nUser pressed 'q' in display window - aborting run.")
                        raise KeyboardInterrupt
                    if _action == "mask":
                        live_exclusion_regions, _src_mask_t = (
                            handle_live_mask(frame, live_exclusion_regions,
                                             device, exclusion_mask_t))
                        # Rebuild the exclusion tensor at analysis resolution.
                        exclusion_mask_t = build_exclusion_mask(
                            _scale_regions(live_exclusion_regions, analysis_scale),
                            (ah, aw), device)

            frame_idx += 1
            pbar.update(1)

            # Heuristics window update (~5 Hz). In file mode we don't have a
            # live-versus-source-fps comparison, so report processing fps as the
            # 'fps' value. Discarded-track count is the running total of tracks
            # that have ended this pass (since file mode commits discards at
            # end-of-pass, this is the closest analog to stream mode).
            if monitor is not None:
                now = time.time()
                if (now - heur_last_update) >= 0.2:
                    df = frame_idx - heur_last_frame
                    dt = now - heur_last_update
                    proc_fps = df / dt if dt > 0 else 0.0
                    n_finished_now = len(finished_tracks)
                    monitor.update(_build_heuristics_payload(
                        frame_idx, now - heur_start_time, proc_fps,
                        current_threshold if frame_idx > args.warmup
                        else args.threshold,
                        active_tracks,
                        n_written_so_far,
                        n_finished_now,
                        0,  # alerts not used in file mode
                        total_frames=total))
                    heur_last_update = now
                    heur_last_frame = frame_idx
                    heur_last_finished = n_finished_now

            # Pump the heuristics window event loop (main-thread mode only;
            # no-op on background-thread mode or when monitor is None).
            if monitor is not None:
                monitor.tick()

        pbar.close()
    finally:
        cap.release()  # always release, even if the loop raises (avoids a locked/leaked file handle on Windows)

    # Sanity check: did we actually read all the frames the container claimed?
    # Early bail-out usually means HEVC decode failure mid-file.
    if total > 0 and frame_idx < total * FRAME_COUNT_WARNING_RATIO:
        pct = (frame_idx / total) * 100
        print()
        print("=" * 70)
        print(f"WARNING: read only {frame_idx} of {total} reported frames "
              f"({pct:.1f}%).")
        print("This usually means the video decoder hit corrupt data and "
              "stopped early.")
        print("Re-run with --clean to repair the source via ffmpeg first:")
        print("    python ODS.py --clean")
        print("=" * 70)

    # Adaptive / cap stats
    if args.adaptive and threshold_history:
        arr = np.asarray(threshold_history)
        print(f"Adaptive threshold over {len(arr)} frames: "
              f"min={arr.min():.4f}  mean={arr.mean():.4f}  "
              f"max={arr.max():.4f}")
    if args.max_detections > 0 and n_capped_frames > 0:
        print(f"Discarded {n_capped_frames} frame(s) as noise spikes "
              f"(>{args.max_detections} detections each).")
    if args.mask_clouds and n_cloud_rejected_total > 0:
        print(f"Cloud mask rejected {n_cloud_rejected_total} detection(s) "
              f"that landed inside cloud regions.")
    if args.persistence_filter and n_persistence_rejected_total > 0:
        print(f"Persistence filter rejected {n_persistence_rejected_total} "
              f"detection(s) in lingering-motion regions (contrails, smoke, dust).")

    finished_tracks.extend(active_tracks)
    if args.display:
        cv2.destroyAllWindows()
    return finished_tracks, total, fps


# ---------------------------------------------------------------------------
# OSD text (frame counter, HDG/SLANT burn-in) — supersampled for legibility
# ---------------------------------------------------------------------------

def _put_text_aa(img: np.ndarray, text: str, org: "tuple[int, int]",
                 font_scale: float, fg_color: "tuple[int, int, int]",
                 thickness: int, outline_thickness: int,
                 supersample: int = 4) -> None:
    """Draw outlined OSD text into `img` in place, rendered supersampled
    then downscaled with INTER_AREA.

    Plain cv2.putText() at the small point sizes clip OSD text uses
    (FRAME_LABEL_FONT_SCALE ~0.4) produces blobby, jagged glyphs — the
    Hershey strokes are only a couple of pixels wide, and a black outline
    thicker than the fill (needed for legibility against bright sky) ends
    up swallowing the letterforms' counters (the holes in 'e', 'g', 'd',
    etc.), so words read as a smeared dark mass rather than text.

    This instead upscales the patch of `img` the text will occupy by
    `supersample`x, draws at the correspondingly larger (and much more
    legible) point size, then downsamples back with area averaging —
    true supersampled anti-aliasing, so the strokes end up smooth instead
    of stair-stepped even though the final on-screen size is the same."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale,
                                         thickness + outline_thickness)
    pad = outline_thickness + 4
    x, y = org
    x0 = max(0, x - pad)
    y0 = max(0, y - th - pad)
    x1 = min(img.shape[1], x + tw + pad)
    y1 = min(img.shape[0], y + baseline + pad)
    if x1 <= x0 or y1 <= y0:
        return
    patch = img[y0:y1, x0:x1]
    ph, pw = patch.shape[:2]
    if ph < 1 or pw < 1:
        return
    big = cv2.resize(patch, (pw * supersample, ph * supersample),
                     interpolation=cv2.INTER_LINEAR)
    big_org = ((x - x0) * supersample, (y - y0) * supersample)
    cv2.putText(big, text, big_org, font, font_scale * supersample,
               (0, 0, 0), (thickness + outline_thickness) * supersample,
               cv2.LINE_AA)
    cv2.putText(big, text, big_org, font, font_scale * supersample,
               fg_color, thickness * supersample, cv2.LINE_AA)
    small = cv2.resize(big, (pw, ph), interpolation=cv2.INTER_AREA)
    img[y0:y1, x0:x1] = small


# ---------------------------------------------------------------------------
# Pass 2: write cropped clips
# ---------------------------------------------------------------------------

def write_clips(video_path: Path, output_dir: Path,
                args: argparse.Namespace, tracks: list[Track],
                total_frames: int, fps: float,
                burn_label: "str | None" = None,
                monitor: "HeuristicMonitor | None" = None) -> list[Path]:
    """Write per-track cropped clips. Returns the list of paths actually
    written (skipping any that failed to open a writer).

    burn_label, if given, is drawn at the bottom-left of every exported
    frame (mirrors the "Frame N" counter already burned at bottom-right) —
    used by do.py/AutoCollect to bake the scope's magnetic heading + slant
    into every clip it produces.

    monitor, if given, gets a throttled (~5 Hz) progress payload for this
    export pass — the same channel detect_and_track() uses, tagged with
    "phase": "export" so a caller (e.g. AutoCollect) can tell the two
    passes apart and render a % complete for exporting, which otherwise
    runs silently after the detection pass already reported 100%."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    crop = args.crop_size

    # Index: frame_idx -> list of tracks active at that frame
    active_at: dict[int, list[Track]] = {}
    for t in tracks:
        for f in range(t.start_frame, t.last_seen_frame + 1):
            active_at.setdefault(f, []).append(t)

    # Writers are opened lazily on a track's first frame and released as
    # soon as its last frame is written. This avoids creating thousands of
    # 0-byte files up front and keeps file-handle usage bounded by the
    # number of tracks active in any single frame.
    writers: dict[int, cv2.VideoWriter] = {}
    writer_paths: dict[int, Path] = {}
    written_paths: list[Path] = []

    def _clip_path(t: Track) -> Path:
        # Uniform clip name for every track regardless of how it was
        # classified, prefixed with the mode actually used to detect it
        # (sky_label.py reads this prefix). The start and end frame of the
        # clip are encoded in the filename; the zero-padded track id keeps
        # names unique when two tracks share a frame range.
        prefix = "DAY" if getattr(args, 'day_mode', False) else "NIGHT"
        return output_dir / (f"{prefix}_track{t.id:04d}_"
                             f"f{t.start_frame:07d}-"
                             f"{t.last_seen_frame:07d}.mp4")

    bar_fmt = ("{l_bar}{bar}| {n_fmt}/{total_fmt} frames "
               "[{elapsed}<{remaining}, {rate_fmt}]")
    pbar = tqdm(total=total_frames, desc="Exporting", unit="f",
                bar_format=bar_fmt, disable=args.no_progress)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = FRAME_LABEL_FONT_SCALE
    font_thick = FRAME_LABEL_FONT_THICKNESS

    # Export-phase progress reporting (mirrors the ~5 Hz throttle
    # detect_and_track() uses for its own monitor.update() calls).
    exp_last_update = time.time()
    exp_last_frame = 0

    try:
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            h_full, w_full = frame.shape[:2]

            for t in active_at.get(frame_idx, ()):
                cx, cy, _, _ = t.bbox_at(frame_idx)
                cx_i, cy_i = int(round(cx)), int(round(cy))
                half = crop // 2
                x1, y1 = cx_i - half, cy_i - half
                x2, y2 = x1 + crop, y1 + crop

                pad_l = max(0, -x1)
                pad_t = max(0, -y1)
                pad_r = max(0, x2 - w_full)
                pad_b = max(0, y2 - h_full)

                cut = frame[max(0, y1):min(h_full, y2),
                            max(0, x1):min(w_full, x2)].copy()
                if pad_l or pad_t or pad_r or pad_b:
                    cut = cv2.copyMakeBorder(cut, pad_t, pad_b, pad_l, pad_r,
                                             cv2.BORDER_CONSTANT,
                                             value=(0, 0, 0))
                if cut.shape[:2] != (crop, crop):
                    cut = cv2.resize(cut, (crop, crop))

                text = f"Frame {frame_idx}"
                (tw, th), _ = cv2.getTextSize(text, font, font_scale, font_thick)
                tx = crop - tw - 10
                ty = crop - 10
                _put_text_aa(cut, text, (tx, ty), font_scale,
                            (0, 255, 0), font_thick, 2)

                # Bottom-left: optional heading/slant burn-in (AutoCollect).
                if burn_label:
                    bx = 10
                    by = crop - 10
                    _put_text_aa(cut, burn_label, (bx, by), font_scale,
                                (255, 255, 0), font_thick, 2)

                # Open writer on first frame for this track
                w = writers.get(t.id)
                if t.id in writers and w is None:
                    continue  # writer previously failed to open
                if w is None:
                    clip_path = _clip_path(t)
                    w = cv2.VideoWriter(str(clip_path), fourcc, fps, (crop, crop))
                    if not w.isOpened():
                        # Skip silently — most likely an OS file-handle limit or
                        # codec issue. Drop the placeholder if one was created.
                        if clip_path.exists() and clip_path.stat().st_size == 0:
                            try:
                                clip_path.unlink()
                            except OSError:
                                pass
                        writers[t.id] = None  # type: ignore[assignment]
                        continue
                    writers[t.id] = w
                    writer_paths[t.id] = clip_path
                    written_paths.append(clip_path)
                w.write(cut)

                # Release writer as soon as this track's final frame is written
                if frame_idx >= t.last_seen_frame:
                    w.release()
                    del writers[t.id]
                    if burn_label:
                        embed_clip_metadata(
                            writer_paths.pop(t.id), burn_label,
                            ffmpeg_path=getattr(args, "ffmpeg_path", None))
                    else:
                        writer_paths.pop(t.id, None)

            frame_idx += 1
            pbar.update(1)

            if monitor is not None:
                now = time.time()
                if (now - exp_last_update) >= 0.2:
                    df = frame_idx - exp_last_frame
                    dt = now - exp_last_update
                    proc_fps = df / dt if dt > 0 else 0.0
                    monitor.update({
                        "phase": "export",
                        "frames": frame_idx,
                        "total_frames": total_frames,
                        "fps": proc_fps,
                        "written": len(written_paths),
                        "active": 0,
                        "tracks": [],
                    })
                    exp_last_update = now
                    exp_last_frame = frame_idx
                monitor.tick()
                # Abort hook, mirroring the per-frame check render_display()
                # gives the detect pass — without this, a STOP ALL pressed
                # during export silently waited out the whole file. Only
                # "quit" acts here; a "mask" request mid-export is meaningless
                # (detection already ran for this file) and is dropped.
                if monitor.get_pending_action() == "quit":
                    raise KeyboardInterrupt
    finally:
        pbar.close()
        # Always release the source capture and any still-open track
        # writers, even if the export loop raises mid-way — otherwise a
        # crash here leaks file handles and can leave the source video
        # (and any in-progress clip files) locked on Windows.
        cap.release()
        for _w in writers.values():
            if _w is not None:
                try:
                    _w.release()
                except Exception:
                    pass
    # Close any stragglers (tracks whose last frame was beyond the video end)
    for tid, w in writers.items():
        if w is not None:
            w.release()
            if burn_label and tid in writer_paths:
                embed_clip_metadata(
                    writer_paths[tid], burn_label,
                    ffmpeg_path=getattr(args, "ffmpeg_path", None))

    if monitor is not None:
        monitor.update({
            "phase": "export",
            "frames": total_frames,
            "total_frames": total_frames,
            "fps": 0.0,
            "written": len(written_paths),
            "active": 0,
            "tracks": [],
        })
    return written_paths


# ---------------------------------------------------------------------------
# Video cleaning, combining, and batch-discovery helpers moved to
# engine.video_io (Phase 1 refactor) -- pure ffmpeg/file-system utilities
# with no dependency on the detection/tracking pipeline, so Clip Vault and
# Export ZIP can use them without importing this whole detection module.
# Re-exported below so PODS.combine_clips, PODS.make_run_folder, etc. keep
# resolving unchanged for do.py and run_browser.py's lazy imports.
# ---------------------------------------------------------------------------

from engine.video_io import (
    HEVC_FOURCCS, find_ffmpeg, embed_clip_metadata, probe_codec,
    _ffmpeg_clean_cmd, _run_ffmpeg_with_progress,
    clean_video, maybe_clean, combine_clips,
    find_videos, VIDEO_EXTENSIONS, find_videos_recursive,
    resolve_video_inputs, make_run_folder,
)


# ---------------------------------------------------------------------------
# Live streaming (RTSP / HTTP / webcam)
# ---------------------------------------------------------------------------

def _set_rtsp_env(use_tcp: bool) -> None:
    """Set OpenCV's FFmpeg backend options for RTSP. Must be set BEFORE
    cv2.VideoCapture is called for the URL. Affects the next call only."""
    transport = "tcp" if use_tcp else "udp"
    # 5-second socket timeout, configured transport
    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        f"rtsp_transport;{transport}|stimeout;5000000")


def _play_alert_blocking(custom_file: "str | None") -> None:
    """Actually play the alert sound. Runs in a background thread so the
    detection loop never blocks waiting for audio.

    Windows note: uses winsound.PlaySound with a system sound alias rather
    than winsound.Beep, because Beep returns success without actually
    producing audio on a meaningful fraction of Windows configurations
    (HDMI-only audio, Bluetooth headphones, certain virtual audio drivers,
    per-app volume mixer set to zero, etc.). PlaySound goes through the
    normal Windows notification path and is far more reliable."""
    if custom_file:
        # Custom file path - use platform-native player
        if sys.platform == "win32":
            try:
                import winsound  # type: ignore
                # SND_ASYNC so multiple alerts could overlap if cooldown is
                # disabled; SND_FILENAME to interpret the arg as a path
                winsound.PlaySound(custom_file,
                                   winsound.SND_FILENAME | winsound.SND_ASYNC)
            except Exception as e:
                print(f"  alert sound failed: {e}", file=sys.stderr)
            return
        if sys.platform == "darwin":
            try:
                subprocess.run(["afplay", custom_file],
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL,
                               timeout=10)
            except Exception:
                pass
            return
        # Linux: try paplay (PulseAudio), then aplay (ALSA, WAV only)
        for player in (["paplay", custom_file],
                       ["aplay", "-q", custom_file]):
            try:
                rc = subprocess.run(player,
                                    stdout=subprocess.DEVNULL,
                                    stderr=subprocess.DEVNULL,
                                    timeout=10).returncode
                if rc == 0:
                    return
            except (FileNotFoundError, subprocess.TimeoutExpired):
                continue
        sys.stdout.write("\a")
        sys.stdout.flush()
        return

    # No custom file - use platform default sound
    if sys.platform == "win32":
        try:
            import winsound  # type: ignore
            # SystemAsterisk = the standard Windows "info" notification sound.
            # Plays via the system audio path, so it respects user's volume
            # mixer settings just like a real notification would.
            winsound.PlaySound("SystemAsterisk",
                               winsound.SND_ALIAS | winsound.SND_ASYNC)
        except Exception as e:
            print(f"  alert sound failed: {e}", file=sys.stderr)
            sys.stdout.write("\a")
            sys.stdout.flush()
        return
    if sys.platform == "darwin":
        for sound in ("/System/Library/Sounds/Ping.aiff",
                      "/System/Library/Sounds/Glass.aiff"):
            try:
                subprocess.run(["afplay", sound],
                               stdout=subprocess.DEVNULL,
                               stderr=subprocess.DEVNULL,
                               timeout=5)
                return
            except Exception:
                continue
    # Linux fallback - terminal bell (works in most terminals)
    sys.stdout.write("\a")
    sys.stdout.flush()


def play_alert_async(custom_file: "str | None" = None) -> None:
    """Spawn a daemon thread that plays the alert. Returns immediately."""
    t = threading.Thread(target=_play_alert_blocking,
                         args=(custom_file,),
                         daemon=True)
    t.start()


def enumerate_camera_names() -> list[str]:
    """Return a list of human-readable device names indexed by camera number.

    Uses platform-specific helpers when available:
      - Windows: pygrabber (pip install pygrabber). Enumerates DirectShow
        devices in the same order as cv2.VideoCapture indices.
      - Linux: parses /sys/class/video4linux/video*/name (V4L2 devices).
      - macOS: not implemented (would require pyobjc + AVFoundation).
    Returns an empty list if no enumeration backend is available.
    The returned list is index-aligned: result[2] is the name for device 2."""
    names: list[str] = []
    if sys.platform == "win32":
        try:
            from pygrabber.dshow_graph import FilterGraph  # type: ignore
            graph = FilterGraph()
            names = list(graph.get_input_devices())
        except ImportError:
            return []
        except Exception:
            # pygrabber occasionally fails on certain configurations
            return []
    elif sys.platform.startswith("linux"):
        # Read V4L2 device names from sysfs. Indices match /dev/videoN.
        from pathlib import Path as _P
        sys_dir = _P("/sys/class/video4linux")
        if not sys_dir.exists():
            return []
        max_idx = -1
        entries: dict[int, str] = {}
        for d in sys_dir.iterdir():
            if not d.name.startswith("video"):
                continue
            try:
                idx = int(d.name[len("video"):])
            except ValueError:
                continue
            name_file = d / "name"
            if name_file.exists():
                try:
                    entries[idx] = name_file.read_text().strip()
                    max_idx = max(max_idx, idx)
                except OSError:
                    pass
        names = [entries.get(i, "") for i in range(max_idx + 1)]
    return names


# Curated fallback profiles. Used when the platform can't enumerate a
# device's real capture formats (or returns nothing). These cover the
# common UVC / capture-card modes - including the ones an Elgato 4K S /
# Cam Link 4K exposes (2160p30, 1440p60, 1080p120/60/30, 720p60).
# Each entry is (label, width, height, fps, fourcc).
_FALLBACK_CAMERA_PROFILES: list[tuple[str, int, int, float, str]] = [
    ("2160p30 (4K)  MJPG", 3840, 2160, 30, "MJPG"),
    ("1440p60       MJPG", 2560, 1440, 60, "MJPG"),
    ("1080p120      MJPG", 1920, 1080, 120, "MJPG"),
    ("1080p60       MJPG", 1920, 1080, 60, "MJPG"),
    ("1080p30       MJPG", 1920, 1080, 30, "MJPG"),
    ("720p60        MJPG", 1280, 720, 60, "MJPG"),
    ("720p30        MJPG", 1280, 720, 30, "MJPG"),
]

# Label used for the "let the camera/OS decide" profile. Selecting this
# passes no width/height/fps overrides, so the CLI stream defaults apply.
CAMERA_PROFILE_DEFAULT = "Camera Default (auto)"


def _fmt_profile_label(w: int, h: int, fps: float, fourcc: str) -> str:
    """Build a stable, readable profile label from a mode tuple."""
    fps_txt = f"{fps:g}" if fps else "?"
    cc = fourcc or "?"
    return f"{w}x{h} @ {fps_txt}fps  {cc}"


def enumerate_camera_profiles(index: int
                              ) -> list[tuple[str, int, int, float, str]]:
    """Return capture profiles for camera `index`.

    A profile is (label, width, height, fps, fourcc). The list always
    starts with CAMERA_PROFILE_DEFAULT (no overrides). Platform-specific
    enumeration is attempted; if it yields nothing, a curated fallback
    set is used so the dropdown is always useful.

      - Windows: pygrabber FilterGraph.get_formats()
      - Linux:   v4l2-ctl --list-formats-ext -d /dev/video<index>
      - macOS:   not implemented -> fallback list
    """
    profiles: list[tuple[str, int, int, float, str]] = [
        (CAMERA_PROFILE_DEFAULT, 0, 0, 0, "")
    ]
    seen: set[tuple[int, int, float, str]] = set()

    def _add(w: int, h: int, fps: float, fourcc: str) -> None:
        if w <= 0 or h <= 0:
            return
        key = (w, h, round(fps, 3), fourcc)
        if key in seen:
            return
        seen.add(key)
        profiles.append(
            (_fmt_profile_label(w, h, fps, fourcc), w, h, fps, fourcc))

    try:
        if sys.platform == "win32":
            try:
                from pygrabber.dshow_graph import FilterGraph  # type: ignore
                graph = FilterGraph()
                graph.add_video_input_device(index)
                for f in graph.get_formats():
                    w = int(f.get("width", 0) or 0)
                    h = int(f.get("height", 0) or 0)
                    # pygrabber exposes min/max framerate; prefer max.
                    fps = float(f.get("max_framerate")
                                or f.get("min_framerate") or 0)
                    mt = str(f.get("media_type_str", "")).upper()
                    fourcc = "MJPG" if "MJPG" in mt or "MJPEG" in mt else (
                        "YUY2" if "YUY2" in mt or "YUYV" in mt else "")
                    _add(w, h, fps, fourcc)
                try:
                    graph.remove_filters()
                except Exception:
                    pass
            except ImportError:
                pass
            except Exception:
                pass
        elif sys.platform.startswith("linux"):
            try:
                out = subprocess.run(
                    ["v4l2-ctl", "--list-formats-ext",
                     "-d", f"/dev/video{index}"],
                    capture_output=True, text=True, timeout=5)
                cur_fourcc = ""
                cur_w = cur_h = 0
                for raw in out.stdout.splitlines():
                    line = raw.strip()
                    if line.startswith("[") and "'" in line:
                        # e.g. "[0]: 'MJPG' (Motion-JPEG, compressed)"
                        cur_fourcc = line.split("'")[1].upper()
                    elif line.startswith("Size:"):
                        # e.g. "Size: Discrete 3840x2160"
                        parts = line.split()
                        if parts:
                            dim = parts[-1]
                            if "x" in dim:
                                try:
                                    cur_w, cur_h = (
                                        int(v) for v in dim.split("x"))
                                except ValueError:
                                    cur_w = cur_h = 0
                    elif line.startswith("Interval:") and cur_w and cur_h:
                        # e.g. "Interval: Discrete 0.033s (30.000 fps)"
                        fps = 0.0
                        if "(" in line and "fps" in line:
                            try:
                                fps = float(
                                    line.split("(")[1].split("fps")[0].strip())
                            except (ValueError, IndexError):
                                fps = 0.0
                        _add(cur_w, cur_h, fps, cur_fourcc)
            except (FileNotFoundError, subprocess.SubprocessError):
                pass
    except Exception:
        pass

    if len(profiles) == 1:
        # Enumeration failed or unsupported - offer the curated set.
        for label, w, h, fps, fourcc in _FALLBACK_CAMERA_PROFILES:
            profiles.append((label, w, h, fps, fourcc))

    return profiles


def resolve_camera_by_name(name_substring: str) -> int | None:
    """Find the first camera whose name contains `name_substring`
    (case-insensitive). Returns the index or None if no match.

    Skips empty/blank names and known virtual cameras when checking for
    matches - so 'zv-e1' won't accidentally match 'OBS Virtual Camera' even
    if you typo'd the search."""
    names = enumerate_camera_names()
    if not names:
        return None
    needle = name_substring.lower().strip()
    for idx, name in enumerate(names):
        if name and needle in name.lower():
            return idx
    return None


def _resolve_capture_backend(backend: str) -> int:
    """Map the --stream-backend argument to OpenCV's CAP_* constant.

    'auto' picks the best default for the platform:
      Windows -> DirectShow (most reliable for UVC cameras incl. Sony)
      Linux   -> V4L2
      macOS   -> AVFoundation
    Returns 0 (CAP_ANY) if no specific backend is selected or available."""
    if backend == "dshow":
        return getattr(cv2, "CAP_DSHOW", 0)
    if backend == "msmf":
        return getattr(cv2, "CAP_MSMF", 0)
    if backend == "v4l2":
        return getattr(cv2, "CAP_V4L2", 0)
    if backend == "avfoundation":
        return getattr(cv2, "CAP_AVFOUNDATION", 0)
    # auto
    if sys.platform == "win32":
        return getattr(cv2, "CAP_DSHOW", 0)
    if sys.platform == "darwin":
        return getattr(cv2, "CAP_AVFOUNDATION", 0)
    if sys.platform.startswith("linux"):
        return getattr(cv2, "CAP_V4L2", 0)
    return 0


def list_cameras(max_index: int = 10, backend: str = "auto") -> None:
    """Probe USB camera indices and print what's available. Helpful for
    finding which index your Sony ZV-E1 (or other USB camera) is on."""
    backend_id = _resolve_capture_backend(backend)
    backend_name = backend if backend != "auto" else {
        "win32": "DSHOW", "darwin": "AVFoundation"
    }.get(sys.platform, "V4L2")

    # Try to get device names so the listing is human-readable. Falls back
    # to "<unknown>" if the platform-specific enumerator isn't available.
    device_names = enumerate_camera_names()
    if not device_names and sys.platform == "win32":
        print("Tip: `pip install pygrabber` to see device names "
              "(useful when OBS Virtual Camera and a real camera both show up).")
        print()

    print(f"Probing camera indices 0-{max_index - 1} via {backend_name}...")
    print(f"(this may take 10-30 seconds; some indices stall while probing)")
    print()
    found_any = False
    for idx in range(max_index):
        cap = cv2.VideoCapture(idx, backend_id) if backend_id else cv2.VideoCapture(idx)
        if not cap.isOpened():
            cap.release()
            continue
        ret, frame = cap.read()
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        cap.release()
        name = device_names[idx] if idx < len(device_names) and device_names[idx] else "<unknown>"
        if ret and frame is not None:
            print(f"  Index {idx}: {name}")
            print(f"           {w}x{h} @ {fps:.1f} fps  [usable]")
            found_any = True
        else:
            print(f"  Index {idx}: {name}")
            print(f"           opened but no frame  [unusable]")
    if not found_any:
        print()
        print("No usable cameras found. If you expected your Sony ZV-E1:")
        print("  - Confirm USB Streaming is enabled in the camera menu")
        print("    (MENU > Network > USB Streaming > On)")
        print("  - Try a different USB port (USB-C 3.x preferred)")
        print("  - Try --stream-backend msmf  (Windows alternative)")
    elif device_names:
        print()
        print("Tip: use --stream-name <substring> to target a camera by name")
        print("     (e.g. --stream-name zv-e1) instead of by index. Index")
        print("     order can change when virtual cameras come and go.")


def _open_capture_bounded(factory, timeout_s: float, label: str
                          ) -> "cv2.VideoCapture | None":
    """Run a cv2.VideoCapture-constructing callable on a helper thread and
    wait at most timeout_s for it to finish.

    cv2.VideoCapture has no built-in connect timeout: for a dead/unreachable
    RTSP URL or a misbehaving webcam index, the constructor itself can block
    the calling thread indefinitely (this is what silently hangs the whole
    script at "waiting for video" with no error and no timeout, rather than
    the intended fast failure).

    If the wait times out, this returns None right away so the caller can
    fail cleanly. The helper thread is left running in the background
    (daemon) since there's no way to forcibly cancel the blocked OS call;
    if it eventually does succeed, that capture is released instead of
    being handed to code that already moved on.
    """
    result: dict = {}
    done = threading.Event()

    def _worker():
        try:
            result["cap"] = factory()
        except Exception as e:
            result["error"] = e
        finally:
            done.set()

    threading.Thread(target=_worker, daemon=True,
                     name=f"open-{label}").start()
    if not done.wait(timeout=timeout_s):
        print(f"ERROR: timed out after {timeout_s:.0f}s connecting to "
              f"{label} (source unreachable, wrong address/index, or not "
              f"responding).", file=sys.stderr)

        def _release_late():
            done.wait()
            cap = result.get("cap")
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
        threading.Thread(target=_release_late, daemon=True).start()
        return None

    err = result.get("error")
    if err is not None:
        print(f"ERROR: exception opening {label}: {err}", file=sys.stderr)
        return None
    return result.get("cap")


def open_stream(source: str, use_tcp: bool = True,
                width: int = 0, height: int = 0, fps: float = 0,
                fourcc: str = "", backend: str = "auto",
                open_timeout: float = DEFAULT_STREAM_OPEN_TIMEOUT
                ) -> "cv2.VideoCapture | None":
    """Open a live source. Accepts:
      - Webcam / USB camera index as string ('0', '1', ...)
      - RTSP URL ('rtsp://...')
      - HTTP/MJPEG URL ('http://...')

    For USB cameras, width/height/fps/fourcc are passed to the camera via
    cv2.VideoCapture.set(). Most cameras require a FOURCC like 'MJPG' to
    be set BEFORE resolution to unlock high-resolution modes. Returns the
    opened VideoCapture or None on failure (including a connect timeout —
    see _open_capture_bounded)."""
    is_url = (source.lower().startswith("rtsp://")
              or source.lower().startswith("http://")
              or source.lower().startswith("https://"))
    if source.lower().startswith("rtsp://"):
        _set_rtsp_env(use_tcp)

    if source.isdigit():
        # USB camera path
        backend_id = _resolve_capture_backend(backend)
        cap = _open_capture_bounded(
            (lambda: cv2.VideoCapture(int(source), backend_id))
            if backend_id else (lambda: cv2.VideoCapture(int(source))),
            open_timeout, f"camera index {source}")
        if cap is None:
            return None
        if not cap.isOpened():
            cap.release()
            return None
        # Order matters: FOURCC first, then resolution, then fps. Many
        # cameras (incl. Sony ZV-E1) only accept high-res modes when MJPG
        # is requested first - the default YUYV pipe can't carry the data.
        if fourcc:
            try:
                cap.set(cv2.CAP_PROP_FOURCC,
                        cv2.VideoWriter_fourcc(*fourcc))
            except Exception:
                pass
        if width > 0:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height > 0:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps > 0:
            cap.set(cv2.CAP_PROP_FPS, fps)
    else:
        cap = _open_capture_bounded(
            lambda: cv2.VideoCapture(source), open_timeout, source)
        if cap is None:
            return None
        if not cap.isOpened():
            cap.release()
            return None

    # Drop stale frames so we always work with the freshest available frame.
    # For RTSP/HTTP this keeps latency low; for USB it has no harmful effect.
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def _format_elapsed(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _crop_for_track(frame_bgr: np.ndarray,
                    cx: float, cy: float, crop: int,
                    frame_idx: int,
                    burn_label: "str | None" = None) -> np.ndarray:
    """Produce a crop centered at (cx, cy), padded if near the edge,
    with the source frame number burned into the bottom-right corner.
    Mirrors the per-frame logic in write_clips so streamed clips look
    identical to file-mode clips.

    burn_label, if given, is drawn at the bottom-left corner (mirrors
    write_clips' burn_label handling) — used by do.py's live TELE/WIDE
    detectors and AutoCollect to bake the scope's magnetic heading +
    slant into every clip frame."""
    h_full, w_full = frame_bgr.shape[:2]
    cx_i, cy_i = int(round(cx)), int(round(cy))
    half = crop // 2
    x1, y1 = cx_i - half, cy_i - half
    x2, y2 = x1 + crop, y1 + crop

    pad_l = max(0, -x1)
    pad_t = max(0, -y1)
    pad_r = max(0, x2 - w_full)
    pad_b = max(0, y2 - h_full)

    cut = frame_bgr[max(0, y1):min(h_full, y2),
                    max(0, x1):min(w_full, x2)].copy()
    if pad_l or pad_t or pad_r or pad_b:
        cut = cv2.copyMakeBorder(cut, pad_t, pad_b, pad_l, pad_r,
                                 cv2.BORDER_CONSTANT, value=(0, 0, 0))
    if cut.shape[:2] != (crop, crop):
        cut = cv2.resize(cut, (crop, crop))

    text = f"Frame {frame_idx}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = FRAME_LABEL_FONT_SCALE
    font_thick = FRAME_LABEL_FONT_THICKNESS
    (tw, th), _ = cv2.getTextSize(text, font, font_scale, font_thick)
    tx = crop - tw - 10
    ty = crop - 10
    _put_text_aa(cut, text, (tx, ty), font_scale, (0, 255, 0), font_thick, 2)

    # Bottom-left: optional heading/slant burn-in (TELE/WIDE detection,
    # AutoCollect). Mirrors the bottom-right frame-number style above.
    if burn_label:
        bx = 10
        by = crop - 10
        _put_text_aa(cut, burn_label, (bx, by), font_scale,
                    (255, 255, 0), font_thick, 2)
    return cut


# ---------------------------------------------------------------------------
# Heuristic monitor window (live track stats in a tkinter window)
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Console log redirector — feeds print() output into the heuristics log pane
# ---------------------------------------------------------------------------

class HeuristicMonitor:
    """A small tkinter window showing live tracking diagnostics.

    The detection loop calls `update()` from its thread; updates are queued
    and rendered by the tkinter main loop on its own poll interval. If
    tkinter is unavailable or the window is closed, calls are no-ops so
    the detection loop never crashes.

    The window has three regions:
      - Live stats (elapsed, fps, threshold, counters)
      - Active-tracks table (per-track id/age/displacement/velocity)
      - Time-series graph: active tracks plotted above zero line in green,
        per-interval discarded tracks plotted below zero line in red.
        Starts with a 1-hour window; expands as time passes.

    Lifecycle:
        m = HeuristicMonitor(snapshot_dir=Path(...))
        m.update({...})             # called per-frame from detection loop
        m.close()                   # signal close; safe to call from any thread
    """

    def __init__(self, snapshot_dir: "Path | None" = None,
                 initial_threshold: float = DEFAULT_THRESHOLD,
                 embed_display: bool = True):
        self._enabled = TK_AVAILABLE
        self._queue: "queue.Queue[dict]" = queue.Queue(maxsize=8)
        self._closed = threading.Event()
        self._ready = threading.Event()
        self._snapshot_dir = snapshot_dir

        # Graph data — populated on the UI thread only, so no lock needed
        # for reads/writes within the UI thread itself.
        self._samples: list[tuple[float, int, int, int]] = []
        # tuples are (timestamp_seconds_from_start, active, written_total,
        # discarded_total). Per-interval deltas are computed at render time.
        self._last_sample_t = -float("inf")
        self._start_time: "float | None" = None

        # Cache of latest payload so the snapshot button can save even if
        # no fresh data has arrived in the last polling tick.
        self._latest_payload: "dict | None" = None

        # Manual threshold override. UI thread writes via the slider/reset
        # buttons; detection thread reads each frame. None == no override
        # active (detection thread uses its normal adaptive/fixed logic).
        # Lock keeps the Optional[float] read/write tear-free across threads
        # even though Python's GIL would make it atomic in practice.
        self._initial_threshold = initial_threshold
        self._threshold_override: "float | None" = None
        self._threshold_lock = threading.Lock()
        self._suppress_slider_cb = False

        # Live-view zoom multiplier (1.0 / 0.75 / 0.5). Written by the UI
        # thread via the zoom dropdown; read by the detection thread each
        # frame to scale display_max_dim. Plain lock, no tk.Variable, for
        # the same cross-thread safety reasons as the threshold sliders.
        self._display_zoom: float = 1.0
        self._display_zoom_lock = threading.Lock()

        # ── Overlay configuration (trail / leader / datablock) ──
        # Read by render_display once per frame; written by the UI thread
        # via the new controls added to _build_stats_panel.
        self._overlay_lock = threading.Lock()
        self._show_trails: bool = True
        self._trail_len: int = 60
        self._trail_alpha: float = 1.0
        self._show_leader: bool = True
        self._leader_len: int = 50
        self._show_datablock: bool = True

        # ── Embedded live video (combined Live + Heuristics view) ──
        # When enabled, render_display pushes its finished BGR panel here via
        # push_frame() instead of opening a separate cv2.imshow window; the
        # frame is repainted into a tk.Label on the UI thread. Requires
        # Pillow's ImageTk. Falls back to the standalone cv2 window if that
        # import wasn't available.
        self._embed_display = bool(embed_display) and IMAGETK_AVAILABLE
        self._frame_lock = threading.Lock()
        self._pending_frame_bgr: "np.ndarray | None" = None
        self._video_photo = None          # keep a ref so Tk doesn't GC it
        self._video_label = None          # the tk.Label that shows the feed
        self._paint_error_count = 0       # consecutive _paint_frame failures
        self._paint_error_last_msg = ""   # last error text (dedupe repeats)

        # Keyboard actions for the embedded view. Without a cv2 window there's
        # no cv2.waitKey to read 'q'/'m', so those keys are bound on the tk
        # root and stashed here; render_display drains this each frame and
        # returns the action to the detection loop (same contract as before).
        self._action_lock = threading.Lock()
        self._pending_action: str = ""

        # ── Run STOP / START (pause / resume) control ──
        # Set by the STOP button, cleared by the START button. The
        # detection loop (file mode and stream mode) polls is_stopped()
        # once per frame, independent of --display / the embedded-view
        # action queue above, so STOP works no matter what display mode
        # is active. Plain threading.Event, no tk.Variable involved, for
        # the same cross-thread-safety reasons documented elsewhere in
        # this class.
        self._stopped = threading.Event()


        if not self._enabled:
            self._ready.set()
            return

        # On Windows, tk.Tk() must be called from the main thread — calling
        # it from a background thread hangs or silently fails.
        # Detect which thread we're on and act accordingly:
        #   Main thread  → create the window here in __init__; the
        #                   detection loop calls tick() each frame to pump
        #                   the tkinter event loop via root.update().
        #   Other thread → spin up a helper thread (Linux / macOS fallback).
        # Always run the heuristics window on a dedicated background thread
        # so it gets its own mainloop() and handles all OS window-manager
        # events (focus, expose, configure, clicks) correctly. Driving tk
        # via root.update() from the detection loop causes re-entrancy
        # crashes when the user interacts with the window mid-frame.
        self._main_thread_mode = False

        self._thread = threading.Thread(target=self._run_ui, daemon=True)
        self._thread.start()
        self._ready.wait(timeout=2.0)

    def set_snapshot_dir(self, path: "Path") -> None:
        """Used when the snapshot dir wasn't known at construction time
        (e.g. GUI created the monitor before main() built the run folder)."""
        self._snapshot_dir = path

    def get_threshold_override(self) -> "float | None":
        """Called from the detection thread once per frame. Returns the
        user's manual threshold value if the slider is active, else None
        (meaning: detection should fall back to its normal adaptive /
        fixed-threshold logic)."""
        if not self._enabled:
            return None
        with self._threshold_lock:
            return self._threshold_override

    def get_display_zoom(self) -> float:
        """Called from the detection thread once per frame. Returns the
        current zoom multiplier (1.0, 0.75, or 0.5) for the live-view
        window. The detection loop multiplies display_max_dim by this value
        so the cv2 window resizes on the very next rendered frame.

        In the combined (embedded) view the zoom is applied at paint time
        instead — see _paint_frame — so the source panel is kept at full
        resolution here (return 1.0) and stays crisp when scaled to fill the
        window. The standalone cv2 path still gets the real factor."""
        if not self._enabled:
            return 1.0
        if self.embedded_display_active():
            return 1.0
        with self._display_zoom_lock:
            return self._display_zoom

    def embedded_display_active(self) -> bool:
        """True when the live feed should be drawn inside this window
        (combined view) rather than in a standalone cv2 window. Read once
        per frame by render_display."""
        return (self._enabled and self._embed_display
                and not self._closed.is_set())

    def push_frame(self, panel_bgr: "np.ndarray") -> None:
        """Hand a finished BGR display panel to the UI thread for painting
        into the embedded video label. Called from the detection thread.

        Kept deliberately cheap: just stash the array reference under a lock.
        The heavier BGR→RGB→PhotoImage conversion happens on the UI thread in
        _poll_video so we never touch Tk objects off the UI thread.
        """
        if not self.embedded_display_active():
            return
        with self._frame_lock:
            self._pending_frame_bgr = panel_bgr

    def get_pending_action(self) -> str:
        """Return and clear any pending 'q'/'m' action raised by a keypress
        on the embedded window. Called once per frame by render_display in
        embedded mode (replacement for cv2.waitKey key reads)."""
        with self._action_lock:
            a = self._pending_action
            self._pending_action = ""
        return a

    def is_stopped(self) -> bool:
        """Called from the detection thread once per frame (file mode and
        stream mode both check this, regardless of --display). True while
        the STOP button is in effect; the detection loop should idle
        without advancing until it goes False again."""
        return self._stopped.is_set()

    def request_stop(self) -> None:
        """STOP button callback. Detection loop notices on its next poll
        and idles in place instead of reading/processing further frames."""
        self._stopped.set()
        self._update_run_controls()

    def request_start(self) -> None:
        """START button callback. Resumes a detection loop that's idling
        because of a prior STOP."""
        self._stopped.clear()
        self._update_run_controls()

    def _update_run_controls(self) -> None:
        """Sync the START/STOP button enabled-state and status label to
        the current _stopped flag. Safe to call from the UI thread only
        (button callbacks always are)."""
        if not self._enabled:
            return
        stopped = self._stopped.is_set()
        try:
            self._start_btn.config(state=("normal" if stopped
                                          else "disabled"))
            self._stop_btn.config(state=("disabled" if stopped
                                         else "normal"))
            self._run_status.config(
                text=("STOPPED" if stopped else "RUNNING"),
                fg=("#ff6644" if stopped else "#44dd77"))
        except Exception:
            pass

    def get_overlay_config(self) -> dict:
        """Return overlay rendering options for render_display.
        Called once per frame from the detection thread."""
        if not self._enabled:
            return {}
        with self._overlay_lock:
            return {
                "show_trails":    self._show_trails,
                "trail_len":      self._trail_len,
                "trail_alpha":    self._trail_alpha,
                "show_leader":    self._show_leader,
                "leader_len":     self._leader_len,
                "show_datablock": self._show_datablock,
            }

    def update(self, data: dict) -> None:
        if not self._enabled or self._closed.is_set():
            return
        try:
            self._queue.put_nowait(data)
        except queue.Full:
            try:
                self._queue.get_nowait()
                self._queue.put_nowait(data)
            except queue.Empty:
                pass

    def close(self) -> None:
        if not self._enabled:
            return
        self._closed.set()
        # Wait for the tk thread to actually finish tearing down before
        # we let the caller proceed. Without this join, the daemon thread
        # can be killed mid-cleanup at interpreter shutdown, producing
        # "Tcl_AsyncDelete: async handler deleted by the wrong thread".
        # The poll loop checks _closed every HEURISTICS_UPDATE_INTERVAL_MS
        # so the thread should exit within ~200ms; 2s is a generous ceiling.
        if hasattr(self, "_thread") and self._thread.is_alive():
            self._thread.join(timeout=2.0)

    # ------------------------------------------------------------------
    # Window setup and event-loop helpers
    # ------------------------------------------------------------------

    def _setup_window(self) -> None:
        """Create root window and all panels. Must be called on the thread
        that owns the event loop — main thread in main-thread mode, the
        helper thread in background-thread mode."""
        self._root = tk.Tk()
        self._root.title("PODS - Live + Heuristics"
                         if self._embed_display else "PODS - Heuristics")
        # Wider default when the live feed is embedded so the video and the
        # control column both have room; narrow stats-only window otherwise.
        self._root.geometry("1180x920" if self._embed_display else "624x880")
        self._root.configure(bg="#0a0a0a")
        self._root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._fg = "#00bbff"
        self._bg = "#0a0a0a"
        self._font_mono = ("Consolas", 10)
        self._font_mono_bold = ("Consolas", 10, "bold")
        self._font_header = ("Consolas", 12, "bold")

        # Combined view: live feed on the left, fixed-width control column on
        # the right. Stats-only view: controls fill the window as before.
        if self._embed_display:
            self._build_video_panel()
            controls_parent = self._controls_frame
        else:
            controls_parent = self._root
        self._controls_parent = controls_parent

        # _build_stats_panel also builds the threshold/floor sliders
        # (they were merged into one method in a previous refactor).
        self._build_stats_panel()
        self._build_graph_panel()

        if self._embed_display:
            # 'q' aborts the run gracefully (same as the old cv2 'q'); 'm'
            # opens the live exclusion-mask editor. Bound on the root so the
            # keys work whenever the combined window has focus.
            for seq in ("<q>", "<Q>"):
                self._root.bind(seq, lambda _e: self._raise_action("quit"))
            for seq in ("<m>", "<M>"):
                self._root.bind(seq, lambda _e: self._raise_action("mask"))
            self._poll_video()   # start the faster video repaint chain

        self._poll()   # start the after()-based poll chain

    def tick(self) -> None:
        """No-op: heuristics window runs on its own thread with mainloop().

        Kept for call-site compatibility — the detection loop calls this
        once per frame but no event pumping is needed since the window has
        its own full Tcl event loop via _run_ui / mainloop().
        """
        pass

    def _nullify_tk_vars(self) -> None:
        """Release all tk.Variable (StringVar, DoubleVar, etc.) instance
        attributes while still on the UI thread.

        tk.Variable.__del__ calls back into the Tcl interpreter.  If these
        objects are still alive when Python's GC eventually runs on the main
        thread (after the UI thread's interpreter has been torn down), Tcl
        raises:
            RuntimeError: main thread is not in main loop
            Tcl_AsyncDelete: async handler deleted by the wrong thread

        Nulling the references here, on the same thread that owns the
        interpreter, lets __del__ fire immediately and safely.  Any
        subsequent GC of the HeuristicMonitor instance on the main thread
        finds only None, avoiding the crash.

        See also: _build_stats_panel for why the sensitivity dropdown avoids
        holding its own tk.StringVar for the same reason (that was the
        original fix, back when this was a tk.DoubleVar-driven slider; this
        method covers _zoom_var and any future tk.Variable additions)."""
        for attr in ("_zoom_var",):
            try:
                v = getattr(self, attr, None)
                if v is not None:
                    setattr(self, attr, None)
                    del v        # triggers __del__ on THIS thread
            except Exception:
                pass

    def _run_ui(self) -> None:
        """Background-thread UI runner (Linux / macOS fallback).
        On Windows, main-thread mode is used instead; this path is kept
        for non-Windows platforms where a separate Tcl interpreter on a
        background thread works correctly."""
        try:
            self._setup_window()
            self._ready.set()
            self._root.mainloop()
        except Exception:
            traceback.print_exc()
            self._enabled = False
            self._ready.set()
        finally:
            # Must run on THIS thread while the Tcl interpreter is still
            # alive (or freshly torn down by mainloop exit / destroy).
            # See _nullify_tk_vars docstring for the full rationale.
            self._nullify_tk_vars()

    def _build_video_panel(self) -> None:
        """Combined Live + Heuristics layout: controls/graph column on the
        left, live feed on the right. Only built when embedded display is
        active."""
        container = tk.Frame(self._root, bg=self._bg)
        container.pack(fill="both", expand=True)

        # --- Left: fixed-width controls column (stats / overlays / sliders /
        # graph). pack_propagate(False) pins the width so the inner widgets,
        # which fill horizontally, get a stable column to lay out in. ---
        self._controls_frame = tk.Frame(container, bg=self._bg, width=624)
        self._controls_frame.pack(side="left", fill="y")
        self._controls_frame.pack_propagate(False)

        # --- Right: live video feed (fills the remaining space and grows /
        # shrinks with the window). ---
        video_frame = tk.Frame(container, bg="#000000")
        video_frame.pack(side="left", fill="both", expand=True)
        tk.Label(video_frame, text="LIVE", bg="#000000", fg=self._fg,
                 font=self._font_header).pack(anchor="w", padx=8, pady=(8, 2))
        self._video_label = tk.Label(
            video_frame, bg="#000000",
            text="waiting for video…", fg="#555555", font=self._font_mono)
        self._video_label.pack(fill="both", expand=True, padx=8, pady=8)

    def _raise_action(self, action: str) -> None:
        """Record a 'q'/'m' keypress from the embedded window so the next
        render_display call can return it to the detection loop."""
        with self._action_lock:
            self._pending_action = action

    def _paint_frame(self, panel_bgr: "np.ndarray") -> None:
        """Convert a BGR panel to a Tk image and show it in the video label,
        scaled to the label's current allocation so it grows and shrinks with
        the window. The live-view zoom factor (1.0 / 0.75 / 0.5) shrinks the
        image proportionally within that area when set below 100%. UI thread
        only."""
        if self._video_label is None:
            return
        rgb = cv2.cvtColor(panel_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)

        # Available area for the feed = the label's current size on screen.
        lw = self._video_label.winfo_width()
        lh = self._video_label.winfo_height()
        if lw < 10 or lh < 10:        # not laid out yet — use a sane default
            lw, lh = 700, 760

        # Apply the zoom factor as a display scale: 100% fills the area,
        # <100% leaves a centred margin. Read the real factor here (the
        # detection thread is told 1.0 in embedded mode so the source stays
        # full-res — see get_display_zoom).
        with self._display_zoom_lock:
            zoom = self._display_zoom
        box_w = max(1, int(lw * zoom))
        box_h = max(1, int(lh * zoom))

        # Fit-to-box preserving aspect ratio, allowing upscaling so the feed
        # tracks the window size instead of being capped at native pixels.
        src_w, src_h = img.size
        scale = min(box_w / src_w, box_h / src_h)
        new_w = max(1, int(round(src_w * scale)))
        new_h = max(1, int(round(src_h * scale)))
        # BILINEAR is the right speed/quality tradeoff for a ~30 fps feed.
        img = img.resize((new_w, new_h), Image.BILINEAR)

        photo = ImageTk.PhotoImage(img)
        self._video_label.config(image=photo, text="")
        self._video_photo = photo     # retain ref so Tk doesn't GC the image

    def _poll_video(self) -> None:
        """Faster after()-chain that repaints the embedded live feed from the
        newest frame pushed by the detection thread. Separate from _poll so
        the preview stays smooth while stats refresh at the slower rate."""
        if self._closed.is_set():
            return
        with self._frame_lock:
            frame = self._pending_frame_bgr
            self._pending_frame_bgr = None
        if frame is not None:
            try:
                self._paint_frame(frame)
                if self._paint_error_count:
                    # Recovered after previously failing — worth knowing,
                    # since "waiting for video..." never clearing was the
                    # only visible symptom of the failures below.
                    print(f"[heuristics] live view recovered after "
                          f"{self._paint_error_count} failed frame(s)")
                    self._paint_error_count = 0
                    self._paint_error_last_msg = ""
            except Exception as e:
                # Previously a silent `except Exception: pass` here meant a
                # persistently-failing paint (e.g. a frame shape/size this
                # camera produces that _paint_frame chokes on) left the
                # video pane stuck on "waiting for video..." forever with
                # zero indication anything was wrong — everything else
                # (stats, fps, frame count) kept updating normally via the
                # separate _poll() chain, so it looked like a UI hang rather
                # than an error. Print the first occurrence and any time the
                # error text changes, but don't spam identical repeats every
                # ~30-50ms.
                self._paint_error_count += 1
                msg = f"{type(e).__name__}: {e}"
                if msg != self._paint_error_last_msg:
                    print(f"[heuristics] live view paint failed "
                          f"(#{self._paint_error_count}): {msg}",
                          file=sys.stderr)
                    self._paint_error_last_msg = msg
        self._root.after(HEURISTICS_VIDEO_INTERVAL_MS, self._poll_video)

    def _build_stats_panel(self) -> None:
        frame = tk.Frame(self._controls_parent, bg=self._bg)
        frame.pack(fill="x", padx=12, pady=(10, 6))

        # Header row with action buttons on the right
        header_row = tk.Frame(frame, bg=self._bg)
        header_row.pack(fill="x")
        tk.Label(header_row, text="LIVE STATS", bg=self._bg, fg=self._fg,
                 font=self._font_header).pack(side="left")

        # Buttons pack RIGHT-to-LEFT (the rightmost item is the one
        # packed first). Layout: [status text] [EXIT] [SAVE SNAPSHOT]
        self._snapshot_btn = tk.Button(
            header_row, text="SAVE SNAPSHOT",
            command=self._save_snapshot,
            bg="#0099cc", fg="#000000",
            font=("Consolas", 9, "bold"),
            activebackground="#0077aa",
            relief="flat", padx=12, pady=2)
        self._snapshot_btn.pack(side="right")

        # EXIT button - smaller and visually distinct (warning red).
        # Confirms with the user, saves a snapshot, then triggers a clean
        # shutdown via _thread.interrupt_main() which raises KeyboardInterrupt
        # in the detection loop and runs all the existing cleanup handlers.
        self._exit_btn = tk.Button(
            header_row, text="EXIT",
            command=self._on_exit,
            bg="#aa3333", fg="#ffffff",
            font=("Consolas", 8, "bold"),
            activebackground="#882222",
            relief="flat", padx=8, pady=1)
        self._exit_btn.pack(side="right", padx=(0, 6))

        self._snapshot_status = tk.Label(
            header_row, text="", bg=self._bg, fg="#888888",
            font=("Consolas", 9))
        self._snapshot_status.pack(side="right", padx=10)

        # --- Run control row: STATUS  [START] [STOP] [RUN BROWSER] -------
        # STOP/START pause and resume the detection loop in place (it polls
        # is_stopped() once per frame); RUN BROWSER opens run_browser.py
        # as a separate process so the clip browser is one click away
        # without leaving this window.
        run_row = tk.Frame(frame, bg=self._bg)
        run_row.pack(fill="x", pady=(6, 0))

        self._run_status = tk.Label(
            run_row, text="RUNNING", bg=self._bg, fg="#44dd77",
            font=("Consolas", 9, "bold"))
        self._run_status.pack(side="left")

        def _launch_run_browser() -> None:
            browser_path = Path(__file__).resolve().parent / "run_browser.py"
            if not browser_path.exists():
                messagebox.showerror(
                    "PODS",
                    f"run_browser.py not found next to PODS.py:\n"
                    f"{browser_path}", parent=self._root)
                return
            try:
                subprocess.Popen([sys.executable, str(browser_path)])
            except Exception as e:
                messagebox.showerror(
                    "PODS", f"Failed to launch run_browser.py:\n{e}",
                    parent=self._root)

        self._browser_btn = tk.Button(
            run_row, text="RUN BROWSER",
            command=_launch_run_browser,
            bg="#0ea5e9", fg="#ffffff",
            font=("Consolas", 9, "bold"),
            activebackground="#38bdf8",
            relief="flat", padx=12, pady=2)
        self._browser_btn.pack(side="right")

        self._stop_btn = tk.Button(
            run_row, text="STOP",
            command=self.request_stop,
            bg="#aa3333", fg="#ffffff",
            font=("Consolas", 9, "bold"),
            activebackground="#882222",
            relief="flat", padx=12, pady=2)
        self._stop_btn.pack(side="right", padx=(0, 6))

        self._start_btn = tk.Button(
            run_row, text="START",
            command=self.request_start,
            bg="#33aa55", fg="#ffffff",
            font=("Consolas", 9, "bold"),
            activebackground="#228844",
            relief="flat", padx=12, pady=2,
            state="disabled")
        self._start_btn.pack(side="right", padx=(0, 6))

        # Stat rows
        self._stat_labels: dict[str, tk.Label] = {}
        for key, label in [
            ("elapsed", "Elapsed"),
            ("frames", "Frames"),
            ("fps", "Live FPS"),
            ("written", "Clips written"),
        ]:
            row = tk.Frame(frame, bg=self._bg)
            row.pack(fill="x", pady=1)
            tk.Label(row, text=f"{label}:", bg=self._bg, fg=self._fg,
                     font=self._font_mono, width=18, anchor="w"
                     ).pack(side="left")
            lbl = tk.Label(row, text="--", bg=self._bg, fg="#ffffff",
                           font=self._font_mono_bold, anchor="w")
            lbl.pack(side="left", fill="x", expand=True)
            self._stat_labels[key] = lbl

        # Time-to-go row: progress bar + ETA text. Replaces the old
        # "Threshold" row. In stream mode total_frames is 0 (unknown end),
        # so we just show "live" and leave the bar empty.
        ttg_row = tk.Frame(frame, bg=self._bg)
        ttg_row.pack(fill="x", pady=(4, 1))
        tk.Label(ttg_row, text="Time to go:", bg=self._bg, fg=self._fg,
                 font=self._font_mono, width=18, anchor="w"
                 ).pack(side="left")

        # ttk Progressbar with a custom style so it matches the dark theme.
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("Heur.Horizontal.TProgressbar",
                        troughcolor="#1a1a1a",
                        background=self._fg,
                        bordercolor="#1a1a1a",
                        lightcolor=self._fg,
                        darkcolor=self._fg,
                        thickness=14)
        self._progress = ttk.Progressbar(
            ttg_row, orient="horizontal", mode="determinate",
            maximum=100, value=0, length=200,
            style="Heur.Horizontal.TProgressbar")
        self._progress.pack(side="left", padx=(0, 8))

        self._ttg_label = tk.Label(
            ttg_row, text="--", bg=self._bg, fg="#ffffff",
            font=self._font_mono_bold, anchor="w")
        self._ttg_label.pack(side="left", fill="x", expand=True)

        # Live-view zoom — shrinks the cv2 display window on small monitors.
        # Writes to _display_zoom (lock-protected); detection thread reads
        # it once per frame so the window resizes on the next rendered frame.
        zoom_row = tk.Frame(frame, bg=self._bg)
        zoom_row.pack(fill="x", pady=(5, 0))
        tk.Label(zoom_row, text="Live view zoom:",
                 bg=self._bg, fg=self._fg,
                 font=self._font_mono, width=18, anchor="w"
                 ).pack(side="left")
        _zoom_labels  = ["100%", "75%", "50%"]
        _zoom_factors = {"100%": 1.0, "75%": 0.75, "50%": 0.5}
        self._zoom_var = tk.StringVar(value="100%")

        def _on_zoom_select(*_):
            factor = _zoom_factors.get(self._zoom_var.get(), 1.0)
            with self._display_zoom_lock:
                self._display_zoom = factor

        zoom_cb = ttk.Combobox(zoom_row, textvariable=self._zoom_var,
                               values=_zoom_labels,
                               state="readonly", width=7)
        zoom_cb.pack(side="left")
        zoom_cb.bind("<<ComboboxSelected>>", _on_zoom_select)

        # ── OVERLAY CONTROLS ─────────────────────────────────────────────
        frame_ov = tk.Frame(self._controls_parent, bg=self._bg)
        frame_ov.pack(fill="x", padx=12, pady=(8, 2))

        ov_hdr = tk.Frame(frame_ov, bg=self._bg)
        ov_hdr.pack(fill="x")
        tk.Label(ov_hdr, text="OVERLAY CONTROLS", bg=self._bg, fg=self._fg,
                 font=self._font_header).pack(side="left")

        # ── Row 1: toggle buttons ────────────────────────────────────────
        tog_row = tk.Frame(frame_ov, bg=self._bg)
        tog_row.pack(fill="x", pady=(4, 2))

        def _make_toggle(parent, label: str, attr: str,
                         init: bool) -> tk.Button:
            """Create a flat toggle button that writes `attr` on self."""
            state_holder = [init]

            def _active_bg(on: bool) -> str:
                return "#0a6640" if on else "#444444"

            btn = tk.Button(
                parent,
                text=label,
                bg=_active_bg(init),
                fg="#ffffff",
                font=("Consolas", 8, "bold"),
                activebackground="#555555",
                relief="flat", padx=8, pady=2,
                width=10)

            def _toggle():
                state_holder[0] = not state_holder[0]
                btn.config(bg=_active_bg(state_holder[0]))
                with self._overlay_lock:
                    setattr(self, attr, state_holder[0])

            btn.config(command=_toggle)
            return btn

        _make_toggle(tog_row, "TRAILS",    "_show_trails",    True ).pack(side="left", padx=(0, 4))
        _make_toggle(tog_row, "LEADER",    "_show_leader",    True ).pack(side="left", padx=(0, 4))
        _make_toggle(tog_row, "DATABLOCK", "_show_datablock", True ).pack(side="left")

        # ── Row 2: trail length slider ───────────────────────────────────
        tl_row = tk.Frame(frame_ov, bg=self._bg)
        tl_row.pack(fill="x", pady=(2, 0))
        tk.Label(tl_row, text="Trail length:", bg=self._bg, fg=self._fg,
                 font=self._font_mono, width=14, anchor="w").pack(side="left")

        _tl_lbl = tk.Label(tl_row, text="60", bg=self._bg, fg="#ffffff",
                           font=self._font_mono_bold, width=4, anchor="w")

        def _on_trail_len(val: str) -> None:
            try:
                v = max(5, min(240, int(float(val))))
            except (TypeError, ValueError):
                return
            with self._overlay_lock:
                self._trail_len = v
            _tl_lbl.config(text=str(v))

        _suppress_tl = [True]
        _tl_scale = ttk.Scale(tl_row, from_=5, to=240, orient="horizontal",
                              command=_on_trail_len,
                              style="Heur.Horizontal.TScale", length=260)
        _tl_scale.set(60)
        _suppress_tl[0] = False
        _tl_scale.pack(side="left", fill="x", expand=True, padx=(0, 6))
        _tl_lbl.pack(side="left")

        # ── Row 3: trail opacity slider ──────────────────────────────────
        ta_row = tk.Frame(frame_ov, bg=self._bg)
        ta_row.pack(fill="x", pady=(2, 0))
        tk.Label(ta_row, text="Trail opacity:", bg=self._bg, fg=self._fg,
                 font=self._font_mono, width=14, anchor="w").pack(side="left")

        _ta_lbl = tk.Label(ta_row, text="1.00", bg=self._bg, fg="#ffffff",
                           font=self._font_mono_bold, width=5, anchor="w")

        def _on_trail_alpha(val: str) -> None:
            try:
                v = max(0.1, min(1.0, float(val)))
            except (TypeError, ValueError):
                return
            with self._overlay_lock:
                self._trail_alpha = v
            _ta_lbl.config(text=f"{v:.2f}")

        _ta_scale = ttk.Scale(ta_row, from_=0.1, to=1.0, orient="horizontal",
                              command=_on_trail_alpha,
                              style="Heur.Horizontal.TScale", length=260)
        _ta_scale.set(1.0)
        _ta_scale.pack(side="left", fill="x", expand=True, padx=(0, 6))
        _ta_lbl.pack(side="left")

        # ── Row 4: leader line length slider ────────────────────────────
        ll_row = tk.Frame(frame_ov, bg=self._bg)
        ll_row.pack(fill="x", pady=(2, 4))
        tk.Label(ll_row, text="Leader length:", bg=self._bg, fg=self._fg,
                 font=self._font_mono, width=14, anchor="w").pack(side="left")

        _ll_lbl = tk.Label(ll_row, text="50", bg=self._bg, fg="#ffffff",
                           font=self._font_mono_bold, width=4, anchor="w")

        def _on_leader_len(val: str) -> None:
            try:
                v = max(10, min(200, int(float(val))))
            except (TypeError, ValueError):
                return
            with self._overlay_lock:
                self._leader_len = v
            _ll_lbl.config(text=str(v))

        _ll_scale = ttk.Scale(ll_row, from_=10, to=200, orient="horizontal",
                              command=_on_leader_len,
                              style="Heur.Horizontal.TScale", length=260)
        _ll_scale.set(50)
        _ll_scale.pack(side="left", fill="x", expand=True, padx=(0, 6))
        _ll_lbl.pack(side="left")

        # --- Sensitivity dropdown -----------------------------------------
        # Replaces the old continuous manual-threshold slider with the same
        # fixed set of named, operator-friendly presets used by do.py's
        # Sensitivity dropdowns (TELE/WIDE panels + AutoCollect DETECTION
        # block), so behavior is identical no matter which UI is driving
        # the detector.
        frame = tk.Frame(self._controls_parent, bg=self._bg)
        frame.pack(fill="x", padx=12, pady=(2, 6))

        # Header row: title on the left, status on the right
        header = tk.Frame(frame, bg=self._bg)
        header.pack(fill="x")
        tk.Label(header, text="SENSITIVITY", bg=self._bg, fg=self._fg,
                 font=self._font_header).pack(side="left")
        self._override_status = tk.Label(
            header, text="auto", bg=self._bg, fg="#888888",
            font=("Consolas", 9, "bold"))
        self._override_status.pack(side="right")

        # Dropdown row: [Sensitivity ▾]
        sens_row = tk.Frame(frame, bg=self._bg)
        sens_row.pack(fill="x", pady=(4, 0))

        # IMPORTANT: do NOT use a tk.StringVar here. tk.Variable subclasses
        # hold a reference to the Tcl interpreter and their __del__ calls
        # back into Tcl. Because this monitor object's lifetime is owned
        # by main() on the main thread, but the widgets/interp belong to
        # the UI worker thread, GC of the Variable at script exit runs
        # __del__ on the wrong thread and produces
        #   RuntimeError: main thread is not in main loop
        #   Tcl_AsyncDelete: async handler deleted by the wrong thread
        # tk.OptionMenu requires a Variable though, so instead of holding
        # onto it ourselves we let the OptionMenu own it and only read the
        # selection via the `command` callback argument — same pattern the
        # old slider used to sidestep this.
        self._suppress_slider_cb = True
        sens_var = tk.StringVar(value=DEFAULT_SENSITIVITY)
        self._sensitivity_menu = tk.OptionMenu(
            sens_row, sens_var, *[n for n, _ in SENSITIVITY_LEVELS],
            command=self._on_sensitivity_change)
        self._sensitivity_menu.configure(
            font=self._font_mono_bold, bg="#444444", fg="#ffffff",
            activebackground="#666666", activeforeground="#ffffff",
            highlightthickness=0, bd=0, relief="flat", anchor="w",
            width=10, padx=8, pady=2)
        self._sensitivity_menu["menu"].configure(
            font=self._font_mono, bg="#2a2a2a", fg="#ffffff",
            activebackground=self._fg)
        self._sensitivity_menu.pack(side="left", padx=(0, 8))
        self._suppress_slider_cb = False

        self._slider_value_label = tk.Label(
            sens_row, text=f"{MANUAL_THRESHOLD_DEFAULT:.4f}",
            bg=self._bg, fg="#ffffff",
            font=self._font_mono_bold, width=8, anchor="w")
        self._slider_value_label.pack(side="left", padx=(0, 8))

        # "Active" readout — what the detection thread is *actually* using
        # this frame. Diverges from the dropdown selection only when the
        # detection loop hasn't yet picked up the new override on its next
        # frame (there's a one-frame lag reading the shared value).
        active_row = tk.Frame(frame, bg=self._bg)
        active_row.pack(fill="x", pady=(3, 0))
        tk.Label(active_row, text="Active threshold:", bg=self._bg,
                 fg=self._fg, font=self._font_mono, width=18, anchor="w"
                 ).pack(side="left")
        self._active_threshold_label = tk.Label(
            active_row, text="--", bg=self._bg, fg="#ffffff",
            font=self._font_mono_bold, anchor="w")
        self._active_threshold_label.pack(side="left", fill="x", expand=True)

    def _on_sensitivity_change(self, level_name: str) -> None:
        """OptionMenu command callback — fires once when the user picks a
        named sensitivity preset. Pushes the corresponding threshold value
        into the shared override so the detection loop picks it up on its
        next frame (same mapping do.py's dropdowns use)."""
        if self._suppress_slider_cb:
            return
        v = SENSITIVITY_BY_NAME.get(level_name, MANUAL_THRESHOLD_DEFAULT)
        with self._threshold_lock:
            self._threshold_override = v
        self._slider_value_label.config(text=f"{v:.4f}")
        self._override_status.config(text=level_name, fg="#ffaa44")

    def _build_graph_panel(self) -> None:
        tk.Label(self._controls_parent, text="DETECTIONS OVER TIME "
                 "(active tracks)",
                 bg=self._bg, fg=self._fg, font=self._font_header
                 ).pack(anchor="w", padx=12, pady=(10, 2))

        self._canvas = tk.Canvas(
            self._controls_parent,
            width=HEURISTICS_GRAPH_WIDTH_PX,
            height=HEURISTICS_GRAPH_HEIGHT_PX,
            bg=HEURISTICS_GRAPH_BG, highlightthickness=0)
        self._canvas.pack(padx=12, pady=(0, 6))

    # ------------------------------------------------------------------
    # Polling / rendering
    # ------------------------------------------------------------------

    def _on_close(self) -> None:
        self._closed.set()
        # Restore stdout/stderr before tearing down so any subsequent
        # prints (from the detection thread or cleanup code) still reach
        # the terminal rather than a dead queue.
        # Null tk.Variables before destroy() tears down the interpreter so
        # their __del__ fires here on the UI thread rather than later on the
        # main thread.  See _nullify_tk_vars for the full explanation.
        self._nullify_tk_vars()
        try:
            self._root.destroy()
        except Exception:
            pass

    def _on_exit(self) -> None:
        """Exit button callback. Asks for confirmation, saves a snapshot,
        then signals the main thread to quit so all the existing cleanup
        runs (commit any in-flight tracks, release the camera, etc.).
        Equivalent to clicking SAVE SNAPSHOT then pressing Ctrl+C - just
        done in one step."""
        confirmed = messagebox.askyesno(
            "Exit PODS",
            "Save a snapshot and exit the script now?",
            parent=self._root)
        if not confirmed:
            return

        # Save synchronously - we're on the tk event-loop thread, same
        # context the SAVE SNAPSHOT button uses. The status label updates
        # with the result of the save.
        self._save_snapshot()
        self._closed.set()

        # Trigger clean shutdown by raising KeyboardInterrupt on the main
        # thread. The detection loop's existing handler does graceful
        # cleanup; we don't want os._exit() because it skips that.
        try:
            import _thread
            _thread.interrupt_main()
        except (RuntimeError, KeyboardInterrupt):
            # RuntimeError if main has already finished; KeyboardInterrupt
            # could surface if interrupt_main happens to fire here.
            pass

        # Tear down the window for instant visual feedback rather than
        # waiting for the cleanup chain to call monitor.close().
        self._nullify_tk_vars()
        try:
            self._root.destroy()
        except Exception:
            pass

    def _poll(self) -> None:
        if self._closed.is_set():
            self._nullify_tk_vars()
            try:
                self._root.destroy()
            except Exception:
                pass
            return
        latest: dict | None = None
        try:
            while True:
                latest = self._queue.get_nowait()
        except queue.Empty:
            pass
        if latest is not None:
            self._latest_payload = latest
            self._render(latest)
        self._root.after(HEURISTICS_UPDATE_INTERVAL_MS, self._poll)

    def _render(self, data: dict) -> None:
        # Stats labels
        elapsed_s = data.get("elapsed_s", 0.0)
        h = int(elapsed_s) // 3600
        m = (int(elapsed_s) % 3600) // 60
        s = int(elapsed_s) % 60
        self._stat_labels["elapsed"].config(
            text=f"{h:02d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}")
        self._stat_labels["frames"].config(text=str(data.get("frames", 0)))
        self._stat_labels["fps"].config(text=f"{data.get('fps', 0.0):.1f}")
        self._stat_labels["written"].config(text=str(data.get("written", 0)))

        # Live "Active threshold" readout in the manual-threshold panel.
        # The payload's threshold field is whatever the detection thread
        # actually applied this frame (override > adaptive > args.threshold).
        self._active_threshold_label.config(
            text=f"{data.get('threshold', 0.0):.4f}")

        # Progress bar + time-to-go. File mode: total_frames > 0, so we can
        # show actual progress and an ETA derived from processing fps.
        # Stream mode: total_frames is 0 → show "live" and leave the bar
        # empty (live streams have no defined end).
        frames = int(data.get("frames", 0))
        total_frames = int(data.get("total_frames", 0))
        fps = float(data.get("fps", 0.0))
        if total_frames > 0:
            pct = max(0.0, min(100.0, 100.0 * frames / total_frames))
            self._progress.config(value=pct)
            remaining = max(0, total_frames - frames)
            if fps > 0.01 and remaining > 0:
                eta_s = remaining / fps
                self._ttg_label.config(
                    text=f"{self._format_eta(eta_s)}  ({pct:.1f}%)",
                    fg="#ffffff")
            elif remaining == 0:
                self._ttg_label.config(text="done  (100.0%)", fg="#66ff66")
            else:
                self._ttg_label.config(text=f"--  ({pct:.1f}%)",
                                       fg="#ffffff")
        else:
            self._progress.config(value=0)
            self._ttg_label.config(text="live", fg="#888888")

        # Sample the graph at most once per HEURISTICS_GRAPH_SAMPLE_INTERVAL
        # seconds. The detection loop pushes ~5x faster, so most updates
        # only refresh stats/table without growing the time-series data.
        if elapsed_s - self._last_sample_t >= HEURISTICS_GRAPH_SAMPLE_INTERVAL:
            self._samples.append((
                elapsed_s,
                int(data.get("active", 0)),
                int(data.get("written", 0)),
                int(data.get("discarded", 0)),
            ))
            self._last_sample_t = elapsed_s

        self._draw_graph()

    # ------------------------------------------------------------------
    # Graph rendering (tk Canvas)
    # ------------------------------------------------------------------

    def _draw_graph(self) -> None:
        c = self._canvas
        c.delete("all")

        W = HEURISTICS_GRAPH_WIDTH_PX
        H = HEURISTICS_GRAPH_HEIGHT_PX
        # Padding for axis labels
        pad_l, pad_r = 50, 12
        pad_t, pad_b = 14, 28
        plot_w = W - pad_l - pad_r
        # Baseline sits at the bottom of the plot; active tracks grow upward
        # and use the full vertical plot area.
        base_y = H - pad_b
        above_h = base_y - pad_t

        # Frame
        c.create_rectangle(pad_l, pad_t, W - pad_r, H - pad_b,
                           outline=HEURISTICS_GRAPH_AXIS, width=1)

        if not self._samples:
            c.create_text(W / 2, H / 2,
                          text="(waiting for first sample…)",
                          fill="#666666",
                          font=("Consolas", 10))
            return

        # X axis: time in seconds, starting window 1 hour, expands beyond
        x_max = max(HEURISTICS_GRAPH_INITIAL_WINDOW, self._samples[-1][0])

        # Y axis
        max_active = max((s[1] for s in self._samples), default=1)
        # Floor so an empty graph still has tick room
        max_active = max(max_active, 1)

        # Faint horizontal gridlines + Y labels
        for frac in (0.25, 0.5, 0.75, 1.0):
            y_above = base_y - int(above_h * frac)
            c.create_line(pad_l, y_above, W - pad_r, y_above,
                          fill=HEURISTICS_GRAPH_GRID, dash=(2, 4))
            c.create_text(pad_l - 6, y_above,
                          text=f"{int(max_active * frac)}",
                          fill="#888888", anchor="e",
                          font=("Consolas", 8))

        # Series label - placed inside the plot area, just to the right of
        # the left axis and a few pixels in from the top.
        c.create_text(pad_l + 6, pad_t + 4, text="active",
                      fill=HEURISTICS_GRAPH_ABOVE, anchor="nw",
                      font=("Consolas", 8, "bold"))

        # X axis ticks every 600s (10 min) up to x_max
        tick_interval = 600 if x_max <= 3600 else max(600, int(x_max / 6))
        t_tick = 0
        while t_tick <= x_max:
            x_pix = pad_l + int(plot_w * (t_tick / x_max))
            c.create_line(x_pix, H - pad_b, x_pix, H - pad_b + 4,
                          fill=HEURISTICS_GRAPH_AXIS)
            label = self._format_time_axis_label(t_tick)
            c.create_text(x_pix, H - pad_b + 14,
                          text=label,
                          fill="#888888", anchor="n",
                          font=("Consolas", 8))
            t_tick += tick_interval

        # Plot active-tracks
        active_pts = [
            (pad_l + int(plot_w * (t / x_max)),
             base_y - int(above_h * (a / max_active)))
            for (t, a, _, _) in self._samples
        ]
        if len(active_pts) >= 2:
            # Filled polygon under the line for visual weight
            poly = ([(pad_l, base_y)]
                    + active_pts
                    + [(active_pts[-1][0], base_y)])
            c.create_polygon(poly, fill=HEURISTICS_GRAPH_ABOVE_FILL,
                             outline="")
            for i in range(len(active_pts) - 1):
                c.create_line(active_pts[i], active_pts[i + 1],
                              fill=HEURISTICS_GRAPH_ABOVE, width=2)

    def _compute_discard_deltas(self) -> list[int]:
        out = []
        for i in range(1, len(self._samples)):
            d = self._samples[i][3] - self._samples[i - 1][3]
            out.append(max(0, d))
        return out

    @staticmethod
    def _format_time_axis_label(t_seconds: float) -> str:
        h = int(t_seconds) // 3600
        m = (int(t_seconds) % 3600) // 60
        s = int(t_seconds) % 60
        if h:
            return f"{h}h{m:02d}m"
        return f"{m:02d}:{s:02d}"

    @staticmethod
    def _format_eta(t_seconds: float) -> str:
        """Format an ETA duration. Mirrors tqdm's [hh:]mm:ss style so it
        reads the same as the console progress bar's remaining-time field."""
        t = max(0, int(t_seconds))
        h = t // 3600
        m = (t % 3600) // 60
        s = t % 60
        if h:
            return f"{h:d}:{m:02d}:{s:02d}"
        return f"{m:02d}:{s:02d}"

    # ------------------------------------------------------------------
    # Snapshot save (CSV)
    # ------------------------------------------------------------------

    def _save_snapshot(self) -> None:
        if not self._samples:
            self._snapshot_status.config(
                text="no samples yet", fg="#cc8844")
            return
        out_dir = self._snapshot_dir
        if out_dir is None:
            out_dir = Path.cwd()
        try:
            out_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            self._snapshot_status.config(
                text=f"err: {e}", fg="#ff5544")
            return

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = out_dir / f"heuristics_{stamp}.csv"

        # CSV
        try:
            with csv_path.open("w", encoding="utf-8") as f:
                f.write("elapsed_s,active,written_total,discarded_total,"
                        "discarded_delta\n")
                for i, s in enumerate(self._samples):
                    delta = (s[3] - self._samples[i - 1][3]) if i > 0 else 0
                    f.write(f"{s[0]:.2f},{s[1]},{s[2]},{s[3]},{delta}\n")
        except OSError as e:
            self._snapshot_status.config(
                text=f"csv err: {e}", fg="#ff5544")
            return

        self._snapshot_status.config(
            text=f"saved {csv_path.name}", fg="#33ff99")


def _build_heuristics_payload(frame_idx: int, elapsed_s: float,
                              live_fps: float, threshold: float,
                              active_tracks: list[Track],
                              written: int, discarded: int,
                              alerts: int,
                              total_frames: int = 0) -> dict:
    """Build the minimal payload the heuristic window needs from a frame's
    state. Computed in the detection thread so the UI can render with no
    further track-object inspection.

    `total_frames` is the total expected frame count for progress estimation
    in file mode. Pass 0 (default) for stream mode where the end is unknown;
    the UI will show "live" instead of a percentage.
    """
    rows = []
    # Sort by duration descending so the longest-lived tracks (which are
    # the most interesting) appear at the top.
    sorted_tracks = sorted(active_tracks,
                           key=lambda t: t.duration(),
                           reverse=True)
    for t in sorted_tracks[:HEURISTICS_MAX_TRACK_ROWS]:
        rows.append({
            "id": t.id,
            "age": t.duration(),
            "disp": t.displacement(),
            "vel": t.avg_velocity(),
        })
    return {
        "elapsed_s": elapsed_s,
        "frames": frame_idx,
        "total_frames": total_frames,
        "fps": live_fps,
        "threshold": threshold,
        "active": len(active_tracks),
        "written": written,
        "discarded": discarded,
        "alerts": alerts,
        "tracks": rows,
    }


def process_stream(stream_url: str, run_dir: Path,
                   args: argparse.Namespace,
                   device: torch.device,
                   monitor: "HeuristicMonitor | None" = None) -> list[Path]:
    """Process a live stream until interrupted. Writes clips inline as
    tracks complete. Returns the list of clip paths actually written.

    Strategy: every frame, each active track's cropped output frame is
    appended to an in-memory buffer for that track. When a track dies
    (no detection for max_misses frames), filters are evaluated; if the
    track passes, the buffered frames are written to a clip file in one
    shot and the buffer freed. If it fails, the buffer is just discarded.

    This avoids file mode's two-pass design (which can't work on a live
    stream that you can't rewind) while keeping the same output quality."""
    out_dir = run_dir / "stream"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nStream:  {stream_url}")
    print(f"Output:  {out_dir}/")

    if not args.no_merge_fragments:
        print("Note: --no-merge-fragments is implicitly enabled in stream "
              "mode (would require knowing the whole stream in advance).")

    cap = open_stream(stream_url,
                      use_tcp=not args.stream_rtsp_udp,
                      width=args.stream_width, height=args.stream_height,
                      fps=args.stream_fps, fourcc=args.stream_fourcc,
                      backend=args.stream_backend,
                      open_timeout=getattr(args, "stream_open_timeout",
                                           DEFAULT_STREAM_OPEN_TIMEOUT))
    if cap is None:
        raise RuntimeError(f"Cannot open stream: {stream_url}")

    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    is_usb = stream_url.isdigit()
    if is_usb:
        backend_label = (args.stream_backend if args.stream_backend != "auto"
                         else {"win32": "DSHOW", "darwin": "AVFoundation"}
                         .get(sys.platform, "V4L2"))
        print(f"Source:  USB camera {stream_url} -> {src_w}x{src_h} "
              f"@ {fps:.1f} fps (backend: {backend_label}, "
              f"fourcc: {args.stream_fourcc or 'default'})")
        # Warn if the camera ignored the requested resolution
        if args.stream_width > 0 and src_w != args.stream_width:
            print(f"  Note: requested {args.stream_width} width, got {src_w}. "
                  f"The camera may not support that mode at the chosen FPS / "
                  f"FOURCC. Try a different combination.")
        if args.stream_height > 0 and src_h != args.stream_height:
            print(f"  Note: requested {args.stream_height} height, got {src_h}.")
    else:
        print(f"Source:  {src_w}x{src_h} @ {fps:.1f} fps "
              f"(transport: {'UDP' if args.stream_rtsp_udp else 'TCP'})")

    # Analysis downscale (same as file mode - see detect_and_track)
    s_analysis_scale = float(getattr(args, 'analysis_scale', 1.0))
    s_analysis_scale = max(0.1, min(1.0, s_analysis_scale))
    if s_analysis_scale < 1.0:
        s_aw = max(1, int(src_w * s_analysis_scale))
        s_ah = max(1, int(src_h * s_analysis_scale))
        print(f"Analysis scale: {s_analysis_scale:.2f}  "
              f"({s_aw}x{s_ah} from {src_w}x{src_h})")
    else:
        s_aw, s_ah = src_w, src_h

    # === GPU and detection state (mirrors detect_and_track) ===
    # Apply day-mode overrides before any args are consumed below.
    if getattr(args, 'day_mode', False):
        if args.bg_alpha       == DEFAULT_BG_ALPHA:          args.bg_alpha       = DAY_BG_ALPHA
        if args.warmup         == DEFAULT_WARMUP:            args.warmup         = DAY_WARMUP
        if args.threshold      == DEFAULT_THRESHOLD:         args.threshold      = DAY_THRESHOLD
        if args.adaptive_sigma == DEFAULT_ADAPTIVE_SIGMA:    args.adaptive_sigma = DAY_ADAPTIVE_SIGMA
        if args.max_area       == DEFAULT_MAX_AREA:          args.max_area       = DAY_MAX_AREA
        if args.persistence_filter == DEFAULT_PERSISTENCE_FILTER:
            args.persistence_filter = DAY_PERSISTENCE_FILTER

    blur_kernel = make_gaussian_kernel(7, 1.5, device)
    bg_avg: torch.Tensor | None = None

    clahe_obj: "cv2.CLAHE | None" = None
    dog_kernel1: "torch.Tensor | None" = None
    dog_kernel2: "torch.Tensor | None" = None
    if args.enhance == "clahe":
        clahe_obj = cv2.createCLAHE(
            clipLimit=args.clahe_clip,
            tileGridSize=(args.clahe_tile, args.clahe_tile))
        print(f"Enhancement: CLAHE (clip={args.clahe_clip}, "
              f"tile={args.clahe_tile}x{args.clahe_tile})")
    elif args.enhance == "gamma":
        print(f"Enhancement: gamma {args.gamma}")
    elif args.enhance == "dog":
        import math as _math
        k1 = max(3, int(_math.ceil(args.dog_sigma1 * 6)) | 1)
        k2 = max(5, int(_math.ceil(args.dog_sigma2 * 6)) | 1)
        dog_kernel1 = make_gaussian_kernel(k1, args.dog_sigma1, device)
        dog_kernel2 = make_gaussian_kernel(k2, args.dog_sigma2, device)
        print(f"Enhancement: DoG  σ1={args.dog_sigma1} (k={k1})  "
              f"σ2={args.dog_sigma2} (k={k2})")

    adaptive_threshold: float | None = None
    cloud_mask_np: "np.ndarray | None" = None
    last_cloud_refresh = -10**9
    persistence_map: "torch.Tensor | None" = None
    persistence_mask_np: "np.ndarray | None" = None

    active_tracks: list[Track] = []
    finished_tracks: list[Track] = []
    next_id = 0

    # === Inline clip-writing state ===
    crop = args.crop_size
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    # Per-track buffer: track_id -> list of (frame_idx, cropped_bgr)
    track_buffers: dict[int, list[tuple[int, np.ndarray]]] = {}
    written_paths: list[Path] = []
    n_written = 0
    n_discarded = 0

    # === Raw stream recording ===
    # When --stream-record is enabled, every decoded source frame (full-res,
    # before any analysis downscaling) is written to a continuous .mp4 file.
    # Writing runs on a background thread so the main loop never blocks on
    # disk I/O. The writer is released cleanly on shutdown so the file is
    # always a valid mp4.
    _rec_writer: "cv2.VideoWriter | None" = None
    _rec_queue: "queue.Queue[np.ndarray | None]" = queue.Queue(maxsize=64)
    _rec_path: "Path | None" = None

    def _recording_thread(q: "queue.Queue[np.ndarray | None]",
                          writer: cv2.VideoWriter) -> None:
        """Drain _rec_queue and write frames. Exits on sentinel None."""
        while True:
            item = q.get()
            if item is None:
                break
            writer.write(item)
        writer.release()

    _rec_thread: "threading.Thread | None" = None

    if getattr(args, 'stream_record', False):
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        _rec_path = out_dir / f"RAW_{stamp}.mp4"
        _rec_writer = cv2.VideoWriter(
            str(_rec_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps if fps > 0 else 30.0,
            (src_w, src_h))
        if _rec_writer.isOpened():
            _rec_thread = threading.Thread(
                target=_recording_thread,
                args=(_rec_queue, _rec_writer),
                daemon=True)
            _rec_thread.start()
            print(f"Recording stream to: {_rec_path.name}")
        else:
            print("WARNING: could not open stream recorder writer; "
                  "raw recording disabled.", file=sys.stderr)
            _rec_writer = None

    # === Alert state ===
    alerted_track_ids: set[int] = set()
    # -inf so the first alert always fires regardless of system clock
    last_alert_time = -float("inf")
    n_alerts = 0
    if args.alert:
        sound_label = (f"custom file '{args.alert_sound}'"
                       if args.alert_sound else "platform default beep")
        print(f"Alerts: enabled  ({sound_label}, "
              f"trigger=>={args.alert_frames} frames "
              f"AND >={args.alert_displacement:.0f}px movement, "
              f"cooldown={args.alert_cooldown:.1f}s)")
        # Quick sanity check on custom file
        if args.alert_sound and not Path(args.alert_sound).exists():
            print(f"  WARNING: alert sound file not found: {args.alert_sound}")

    def _commit_or_discard(t: Track) -> None:
        """When a track ends, decide whether to write its buffered frames
        to disk or drop them. Filter logic mirrors process_one_video."""
        nonlocal n_written, n_discarded
        buf = track_buffers.pop(t.id, None)
        if buf is None or not buf:
            return
        passes = (t.duration() >= args.min_duration
                  and t.displacement() >= args.min_displacement
                  and (args.min_velocity <= 0
                       or t.avg_velocity() >= args.min_velocity))
        if not passes:
            n_discarded += 1
            return

        # Night-mode classification - still needed for the optional
        # aircraft-rejection filter below, but no longer affects the
        # filename (clips use one uniform naming scheme).
        klass = t.classify_flash_type()
        if args.reject_aircraft and klass == "aircraft":
            n_discarded += 1
            return

        # Uniform clip name: mode prefix + track id + start/end frame range.
        prefix = "DAY" if getattr(args, 'day_mode', False) else "NIGHT"
        clip_path = out_dir / (f"{prefix}_track{t.id:04d}_"
                               f"f{t.start_frame:07d}-"
                               f"{t.last_seen_frame:07d}.mp4")
        writer = cv2.VideoWriter(str(clip_path), fourcc, fps, (crop, crop))
        if not writer.isOpened():
            print(f"  Warning: failed to open writer for track {t.id}")
            return
        for _f, cut in buf:
            writer.write(cut)
        writer.release()
        written_paths.append(clip_path)
        n_written += 1

    # === Stream loop ===
    frame_idx = 0
    consecutive_failures = 0
    start_time = time.time()
    last_status = start_time
    last_frame_for_fps = 0
    last_fps_time = start_time
    last_heur_update = start_time
    last_heur_frame = 0
    # Track the most recent threshold across iterations so warmup-phase
    # heuristic updates can show a sensible value.
    current_threshold = args.threshold
    user_quit = False

    # Live exclusion mask (stream mode). Starts empty - there is no
    # pre-run editor or sidecar for streams. The user can press 'm' in
    # the live display at any time to draw/edit regions; the mask takes
    # effect on the next frame and is discarded when the run ends.
    live_exclusion_regions: list[tuple[int, int, int, int]] = []
    exclusion_mask_t: "torch.Tensor | None" = None

    print()
    print(f"Streaming. Press Ctrl+C to stop"
          + (" or 'q' in the display window." if args.display else "."))
    print()

    try:
        while True:
            # STOP button (heuristics window) - idle in place until START
            # is pressed again, without reading/dropping stream frames
            # any faster than we'd otherwise consume them.
            if monitor is not None and monitor.is_stopped():
                time.sleep(0.1)
                continue

            # Duration-based exit
            if args.stream_max_duration > 0:
                if (time.time() - start_time) >= args.stream_max_duration:
                    print(f"\nReached --stream-max-duration "
                          f"({args.stream_max_duration}s); stopping.")
                    break

            ret, frame = cap.read()
            if not ret or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= args.stream_max_retries:
                    print(f"\nStream lost after {consecutive_failures} "
                          f"consecutive failures; giving up.")
                    break
                backoff = min(consecutive_failures * DEFAULT_STREAM_RETRY_BACKOFF,
                              5.0)
                print(f"\nFrame read failed (attempt "
                      f"{consecutive_failures}/{args.stream_max_retries}); "
                      f"reconnecting in {backoff:.1f}s...")
                cap.release()
                time.sleep(backoff)
                cap = open_stream(stream_url,
                                  use_tcp=not args.stream_rtsp_udp,
                                  width=args.stream_width,
                                  height=args.stream_height,
                                  fps=args.stream_fps,
                                  fourcc=args.stream_fourcc,
                                  backend=args.stream_backend,
                                  open_timeout=getattr(
                                      args, "stream_open_timeout",
                                      DEFAULT_STREAM_OPEN_TIMEOUT))
                if cap is None:
                    print("  Reconnect failed; will retry.")
                continue
            consecutive_failures = 0

            # Push to raw recorder (non-blocking; background thread writes)
            if _rec_thread is not None:
                try:
                    _rec_queue.put_nowait(frame)
                except queue.Full:
                    pass  # drop frame under disk-write back-pressure

            # === Frame processing (mirrors detect_and_track active branch) ===
            if s_analysis_scale < 1.0:
                s_analysis_frame = cv2.resize(frame, (s_aw, s_ah),
                                              interpolation=cv2.INTER_AREA)
            else:
                s_analysis_frame = frame
            gray = cv2.cvtColor(s_analysis_frame, cv2.COLOR_BGR2GRAY)
            gray_t = (torch.from_numpy(gray)
                      .to(device, non_blocking=True)
                      .float() / 255.0)
            if args.enhance != "none":
                gray_t = enhance_gray(gray_t, args.enhance,
                                      args.gamma, clahe_obj,
                                      dog_kernel1, dog_kernel2)
            gray_t = gaussian_blur_gpu(gray_t, blur_kernel)

            _disp_zoom = (monitor.get_display_zoom()
                          if monitor is not None else 1.0)
            _eff_max_dim = max(64, int(args.display_max_dim * _disp_zoom))
            _ov_cfg_s = monitor.get_overlay_config() if monitor is not None else {}

            if bg_avg is None:
                bg_avg = gray_t.clone()
            elif frame_idx < args.warmup:
                bg_avg = (args.bg_alpha * gray_t
                          + (1 - args.bg_alpha) * bg_avg)
            else:
                # Threshold (adaptive or fixed)
                if args.adaptive:
                    est = estimate_noise_threshold(gray_t, bg_avg,
                                                   args.adaptive_sigma)
                    # Clamp to sane bounds.
                    est = min(max(est, ADAPTIVE_MIN_THRESHOLD),
                              ADAPTIVE_MAX_THRESHOLD)
                    if adaptive_threshold is None:
                        adaptive_threshold = est
                    else:
                        adaptive_threshold = (
                            (1 - ADAPTIVE_EMA_ALPHA) * adaptive_threshold
                            + ADAPTIVE_EMA_ALPHA * est)
                    current_threshold = adaptive_threshold
                else:
                    current_threshold = args.threshold

                # Manual override from the heuristics window (if any).
                # Wins over adaptive/fixed so the user can dial
                # sensitivity in real time.
                if monitor is not None:
                    _ovr = monitor.get_threshold_override()
                    if _ovr is not None:
                        current_threshold = _ovr

                # Optional Sobel for edge filter
                gradient_np: "np.ndarray | None" = None
                if args.min_edge_strength > 0.0:
                    grad_t = sobel_magnitude_gpu(gray_t)
                    gradient_np = grad_t.cpu().numpy()

                # Cloud mask refresh
                if args.mask_clouds and (
                        cloud_mask_np is None or
                        (frame_idx - last_cloud_refresh) >= args.cloud_refresh):
                    cloud_mask_np = compute_cloud_mask(
                        s_analysis_frame, args.cloud_brightness, args.cloud_saturation,
                        args.cloud_dilate, args.cloud_min_area)
                    last_cloud_refresh = frame_idx

                # Persistence threshold mask
                if args.persistence_filter and persistence_map is not None:
                    persistence_mask_np = (
                        (persistence_map > args.persistence_threshold)
                        .cpu().numpy().astype(np.uint8) * 255)
                else:
                    persistence_mask_np = None

                dets, mask_u8, _, _ = detect_motion(
                    gray_t, bg_avg, current_threshold,
                    args.min_area, args.max_area,
                    args.min_width, args.min_height,
                    args.max_width, args.max_height,
                    args.min_edge_strength,
                    gradient_np,
                    cloud_mask_np if args.mask_clouds else None,
                    persistence_mask_np,
                    edge_mask=args.edge_mask,
                    exclusion_mask=exclusion_mask_t,
                    day_mode=getattr(args, 'day_mode', False))

                # Scale detections back to source coordinates
                if s_analysis_scale < 1.0 and dets:
                    s_inv = 1.0 / s_analysis_scale
                    dets = [(cx * s_inv, cy * s_inv, bw * s_inv, bh * s_inv)
                            for cx, cy, bw, bh in dets]

                frame_capped = (args.max_detections > 0 and
                                len(dets) > args.max_detections)
                # Snapshot active-track IDs before update so we can detect
                # which tracks transitioned to finished this frame
                ids_before = {t.id for t in active_tracks}

                if frame_capped:
                    for t in active_tracks:
                        t.misses += 1
                    still = [t for t in active_tracks
                             if t.misses <= args.max_misses]
                    finished_tracks.extend(t for t in active_tracks
                                           if t.misses > args.max_misses)
                    active_tracks = still
                else:
                    active_tracks, next_id = update_tracks(
                        active_tracks, finished_tracks, dets, frame_idx,
                        args.max_match_dist, args.max_misses, next_id)

                # Luminance sampling (mirrors detect_and_track)
                _gray_np_s = (gray_t.cpu().numpy() * 255.0).astype(np.uint8)
                for _t in active_tracks:
                    _cx, _cy, _bw, _bh = _t.last_bbox
                    _ax = int(round(_cx * s_analysis_scale))
                    _ay = int(round(_cy * s_analysis_scale))
                    _r  = max(1, int(max(_bw, _bh) * s_analysis_scale * 0.5))
                    _h_s, _w_s = _gray_np_s.shape
                    _x1s = max(0, _ax - _r); _x2s = min(_w_s, _ax + _r + 1)
                    _y1s = max(0, _ay - _r); _y2s = min(_h_s, _ay + _r + 1)
                    if _x2s > _x1s and _y2s > _y1s:
                        _lum_s = float(_gray_np_s[_y1s:_y2s, _x1s:_x2s].max())
                    else:
                        _lum_s = 0.0
                    _t.lum_history.append(_lum_s)
                    if len(_t.lum_history) > 20:
                        _t.lum_history = _t.lum_history[-20:]

                # Update persistence map
                if args.persistence_filter:
                    motion_t = (torch.from_numpy(mask_u8 > 0)
                                .to(device, non_blocking=True).float())
                    if persistence_map is None:
                        persistence_map = motion_t * (1.0 - args.persistence_decay)
                    else:
                        persistence_map = (
                            args.persistence_decay * persistence_map
                            + (1.0 - args.persistence_decay) * motion_t)

                bg_avg = (args.bg_alpha * gray_t
                          + (1 - args.bg_alpha) * bg_avg)

                # Buffer crops for currently-observed tracks
                for t in active_tracks:
                    if frame_idx == t.last_seen_frame:
                        cx, cy, _, _ = t.last_bbox
                        cut = _crop_for_track(frame, cx, cy, crop, frame_idx)
                        track_buffers.setdefault(t.id, []).append(
                            (frame_idx, cut))

                # Commit-or-discard tracks that just died
                ids_after = {t.id for t in active_tracks}
                newly_finished = [t for t in finished_tracks
                                  if t.id in ids_before
                                  and t.id not in ids_after
                                  and t.id in track_buffers]
                for t in newly_finished:
                    _commit_or_discard(t)

                # === Alert: fire when an active track first satisfies the
                # confirmation criteria. Each track ID alerts at most once;
                # cooldown caps the global rate so bursts don't stack.
                if args.alert:
                    now = time.time()
                    for t in active_tracks:
                        if t.id in alerted_track_ids:
                            continue
                        if (t.duration() >= args.alert_frames
                                and t.displacement() >= args.alert_displacement):
                            alerted_track_ids.add(t.id)
                            if (now - last_alert_time) >= args.alert_cooldown:
                                play_alert_async(args.alert_sound)
                                last_alert_time = now
                                n_alerts += 1
                                print(f"  >>> ALERT: track #{t.id} confirmed "
                                      f"(duration={t.duration()}, "
                                      f"displacement={t.displacement():.0f}px)")

                # Live display
                if args.display:
                    status = "CAPPED" if frame_capped else "stream"
                    _action = render_display(
                        s_analysis_frame, mask_u8, active_tracks, frame_idx,
                        current_threshold, len(dets),
                        _eff_max_dim,
                        show_mask=args.display_mask,
                        status=status,
                        cloud_mask=(cloud_mask_np
                                    if args.mask_clouds else None),
                        persistence_mask=(persistence_mask_np
                                          if args.persistence_filter
                                          else None),
                        src_w=src_w, src_h=src_h,
                        fps_for_speed=fps,
                        monitor=monitor, day_mode=getattr(args, 'day_mode', False),
                        **_ov_cfg_s)
                    if _action == "quit":
                        user_quit = True
                        print("\nUser pressed 'q'; stopping.")
                        break
                    if _action == "mask":
                        live_exclusion_regions, _src_mask_t = (
                            handle_live_mask(frame,
                                             live_exclusion_regions,
                                             device, exclusion_mask_t))
                        exclusion_mask_t = build_exclusion_mask(
                            _scale_regions(live_exclusion_regions,
                                           s_analysis_scale),
                            (s_ah, s_aw), device)

            # Warmup-phase display (no detections, no buffered crops)
            if (frame_idx < args.warmup) and args.display:
                _action = render_display(
                    s_analysis_frame, None, [], frame_idx,
                    args.threshold, 0,
                    _eff_max_dim,
                    show_mask=args.display_mask,
                    status=f"warmup {frame_idx}/{args.warmup}",
                    src_w=src_w, src_h=src_h,
                    fps_for_speed=fps,
                    monitor=monitor, day_mode=getattr(args, 'day_mode', False),
                    **_ov_cfg_s)
                if _action == "quit":
                    user_quit = True
                    print("\nUser pressed 'q'; stopping.")
                    break
                if _action == "mask":
                    live_exclusion_regions, _src_mask_t = (
                        handle_live_mask(frame, live_exclusion_regions,
                                         device, exclusion_mask_t))
                    exclusion_mask_t = build_exclusion_mask(
                        _scale_regions(live_exclusion_regions,
                                       s_analysis_scale),
                        (s_ah, s_aw), device)

            frame_idx += 1

            # Periodic status line
            now = time.time()
            if (now - last_status) >= args.stream_status_interval:
                df = frame_idx - last_frame_for_fps
                dt = now - last_fps_time
                live_fps = df / dt if dt > 0 else 0.0
                elapsed = _format_elapsed(now - start_time)
                alert_str = f" | alerts={n_alerts}" if args.alert else ""
                print(f"[{elapsed}] {frame_idx} frames | {live_fps:.1f} fps "
                      f"live | active={len(active_tracks)} | "
                      f"written={n_written} | discarded={n_discarded}"
                      f"{alert_str}")
                last_status = now
                last_frame_for_fps = frame_idx
                last_fps_time = now

            # Heuristic window: update at ~5 Hz independent of the
            # console status interval, so the GUI stays responsive even if
            # the user set --stream-status-interval to something large.
            if monitor is not None and (now - last_heur_update) >= 0.2:
                df = frame_idx - last_heur_frame
                dt = now - last_heur_update
                heur_fps = df / dt if dt > 0 else 0.0
                # Use the latest threshold value chosen this frame; falls
                # back to args.threshold if we never entered the active branch.
                cur_thr = current_threshold if frame_idx > args.warmup else args.threshold
                monitor.update(_build_heuristics_payload(
                    frame_idx, now - start_time, heur_fps, cur_thr,
                    active_tracks, n_written, n_discarded, n_alerts))
                last_heur_update = now
                last_heur_frame = frame_idx

            if monitor is not None:
                monitor.tick()

    except KeyboardInterrupt:
        print("\nCtrl+C received; shutting down.")

    # === Shutdown ===
    cap.release()
    if args.display:
        cv2.destroyAllWindows()

    # Stop the raw recorder: send sentinel, wait for writer thread to flush
    if _rec_thread is not None:
        _rec_queue.put(None)          # sentinel tells thread to exit
        _rec_thread.join(timeout=10)  # wait for final frames to flush to disk
        if _rec_path is not None:
            print(f"Raw recording saved: {_rec_path.name}")

    # Treat any still-active tracks as finished and run them through commit
    for t in active_tracks:
        if t.id in track_buffers:
            _commit_or_discard(t)
    track_buffers.clear()

    elapsed_total = time.time() - start_time
    print(f"\nStream done. Processed {frame_idx} frames in "
          f"{_format_elapsed(elapsed_total)} "
          f"({frame_idx / elapsed_total:.1f} avg fps).")
    print(f"  Written: {n_written} clip(s)")
    print(f"  Discarded: {n_discarded} short/static track(s) (filtered out)")
    if args.alert:
        print(f"  Alerts fired: {n_alerts}")

    return written_paths


def process_one_video(video: Path, run_dir: Path,
                      args: argparse.Namespace,
                      device: torch.device,
                      monitor: "HeuristicMonitor | None" = None,
                      n_written_so_far: int = 0,
                      exclusion_regions: "list[tuple[int, int, int, int]] | None"
                      = None,
                      burn_label: "str | None" = None,
                      ) -> list[Path]:
    """Detect, track, and export clips for a single video.
    Returns the list of clip paths actually written.

    burn_label is passed straight through to write_clips() — see there."""
    print(f"\nInput:  {video}")
    video_out = run_dir / video.stem
    print(f"Output: {video_out}/")

    # Optional pre-clean step (handles broken HEVC streams etc.)
    decode_target = maybe_clean(video, run_dir, args)
    if decode_target != video:
        print(f"Decoding: {decode_target.relative_to(run_dir)}")

    tracks, total_frames, fps = detect_and_track(
        decode_target, args, device,
        monitor=monitor, n_written_so_far=n_written_so_far,
        exclusion_regions=exclusion_regions)

    # Stitch fragmented tracks back together (same object split across
    # short detection gaps). Runs before quality filters so a track that
    # would individually fail --min-duration can survive when its fragments
    # are merged into a longer one.
    if not args.no_merge_fragments and len(tracks) >= 2:
        tracks, n_merges = merge_track_fragments(
            tracks, args.merge_max_gap, args.merge_max_dist)
        if n_merges > 0:
            print(f"Fragment merging: collapsed {n_merges} fragment(s) into "
                  f"longer tracks. {len(tracks)} tracks remain.")

    # Apply quality filters in sequence so we can report what each one cut.
    n_total = len(tracks)

    after_dur = [t for t in tracks if t.duration() >= args.min_duration]
    n_dur_cut = n_total - len(after_dur)

    after_disp = [t for t in after_dur
                  if t.displacement() >= args.min_displacement]
    n_disp_cut = len(after_dur) - len(after_disp)

    if args.min_velocity > 0:
        after_vel = [t for t in after_disp
                     if t.avg_velocity() >= args.min_velocity]
        n_vel_cut = len(after_disp) - len(after_vel)
    else:
        after_vel = after_disp
        n_vel_cut = 0

    # Night-mode: classify every surviving track and (optionally) reject
    # those classified as aircraft.
    classifications: dict[int, str] = {t.id: t.classify_flash_type()
                                       for t in after_vel}
    if args.reject_aircraft:
        valid = [t for t in after_vel
                 if classifications[t.id] != "aircraft"]
        n_aircraft_cut = len(after_vel) - len(valid)
    else:
        valid = after_vel
        n_aircraft_cut = 0

    # Aligned table for the stats block
    print("Pass 1 done. Track filtering:")
    rows = [
        ("Raw tracks", n_total),
        (f"Rejected (< {args.min_duration} frames)", n_dur_cut),
        (f"Rejected (< {args.min_displacement:.0f} px total movement)",
         n_disp_cut),
    ]
    if args.min_velocity > 0:
        rows.append(
            (f"Rejected (< {args.min_velocity:.2f} px/frame velocity)",
             n_vel_cut))
    if args.reject_aircraft:
        rows.append(("Rejected (classified as aircraft)", n_aircraft_cut))
    rows.append(("Kept", len(valid)))
    label_w = max(len(label) for label, _ in rows)
    for label, count in rows:
        print(f"  {label:<{label_w}}  {count}")

    # Per-classification breakdown for kept tracks (night mode insight)
    if valid:
        from collections import Counter
        breakdown = Counter(classifications[t.id] for t in valid)
        if breakdown:
            print("  Kept-track classifications:")
            label_w2 = max(len(k) for k in breakdown)
            for klass in ("single_flash", "multi_flash", "streak",
                          "steady", "aircraft"):
                n = breakdown.get(klass, 0)
                if n > 0:
                    print(f"    {klass:<{label_w2}}  {n}")

    if not valid:
        print("Nothing passed filters for this video.")
        return []

    if len(valid) > 200:
        hint = (f"--threshold (currently {args.threshold}), "
                f"--min-duration ({args.min_duration}), "
                f"--min-displacement ({args.min_displacement})")
        if args.min_edge_strength == 0:
            hint += ", --min-edge-strength (currently disabled)"
        if args.min_velocity == 0:
            hint += ", --min-velocity (currently disabled)"
        print(f"WARNING: {len(valid)} tracks survived filtering. This is "
              f"likely noise. Try adjusting: {hint}.")

    return write_clips(decode_target, video_out, args, valid,
                       total_frames, fps, burn_label=burn_label,
                       monitor=monitor)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main(monitor: "HeuristicMonitor | None" = None) -> None:
    args = parse_args()

    # --list-cameras runs before any CUDA setup so it works even on machines
    # without a usable PyTorch CUDA build.
    if args.list_cameras:
        list_cameras(backend=args.stream_backend)
        return

    # --test-alert plays the alert sound once and exits. Useful for verifying
    # audio setup without waiting for a real detection.
    if args.test_alert:
        sound_label = (f"custom file '{args.alert_sound}'"
                       if args.alert_sound else "platform default")
        print(f"Playing alert sound ({sound_label})...")
        if args.alert_sound and not Path(args.alert_sound).exists():
            print(f"ERROR: file not found: {args.alert_sound}", file=sys.stderr)
            sys.exit(1)
        # Block (don't use the async wrapper) so we can wait for it to finish
        # before exiting, otherwise the daemon thread is killed mid-playback.
        _play_alert_blocking(args.alert_sound)
        # PlaySound with SND_ASYNC and afplay both return immediately; give
        # the audio system a moment so a short alert isn't cut off
        time.sleep(1.5)
        print("Done. If you didn't hear anything, check:")
        print("  - System volume not muted")
        print("  - Correct audio output device selected (Sound settings)")
        print("  - Per-app volume mixer (Windows: Settings > System > Sound > "
              "Volume mixer) - python.exe might be muted")
        print("  - For custom files: file format supported by the platform")
        return

    requested_device = getattr(args, 'device', 'auto')
    if requested_device == 'cuda' and not torch.cuda.is_available():
        print("ERROR: --device cuda was requested but CUDA is not available "
              "(no NVIDIA GPU, or PyTorch was installed without CUDA "
              "support).", file=sys.stderr)
        sys.exit(1)

    use_cuda = (requested_device in ("auto", "cuda") and torch.cuda.is_available())
    device = torch.device("cuda") if use_cuda else torch.device("cpu")

    if device.type == "cuda":
        name = torch.cuda.get_device_name(0)
        cap_major, cap_minor = torch.cuda.get_device_capability(0)
        print(f"GPU: {name} (sm_{cap_major}{cap_minor})")
        print(f"PyTorch {torch.__version__}, CUDA runtime {torch.version.cuda}")

        supported = torch.cuda.get_arch_list()
        arch_tag = f"sm_{cap_major}{cap_minor}"
        if not any(arch_tag in s for s in supported):
            print(f"WARNING: this PyTorch build does not list {arch_tag} in "
                  f"its supported architectures ({supported}). You may need "
                  f"the cu128 wheels for Blackwell (RTX 50-series) GPUs.")
    else:
        reason = ("CPU requested (--device cpu)" if requested_device == "cpu"
                  else "no CUDA GPU found")
        print(f"GPU: none ({reason}) — running detection on CPU "
              f"(PyTorch {torch.__version__}).")
        print("CPU is MUCH slower than GPU on 4K footage — expect low "
              "single-digit FPS at full resolution. For usable performance:")
        print(f"  - Use --analysis-scale 0.25 or lower (default is "
              f"{DEFAULT_ANALYSIS_SCALE})")
        print("  - File-mode batch runs will simply take longer; live "
              "stream detection may fall behind the camera's real frame "
              "rate on CPU.")

    # === Live-stream mode: bypass file processing entirely ===
    if args.stream or args.stream_name:
        # Stream mode doesn't have a representative still frame to mask
        # on, so the editor is silently bypassed. Mention it if the user
        # explicitly turned it on so they're not confused.
        if args.mask_editor and (args.stream or args.stream_name):
            # mask_editor defaults to True, so don't be too loud
            pass
        # Resolve --stream-name to an index. This overrides --stream if both
        # were given (a name match is more specific than a numeric index).
        stream_source = args.stream
        if args.stream_name:
            idx = resolve_camera_by_name(args.stream_name)
            if idx is None:
                names = enumerate_camera_names()
                if not names and sys.platform == "win32":
                    print(f"ERROR: --stream-name requires the pygrabber "
                          f"package on Windows.", file=sys.stderr)
                    print(f"  Install with: pip install pygrabber",
                          file=sys.stderr)
                    sys.exit(1)
                print(f"ERROR: no camera matching '{args.stream_name}' found.",
                      file=sys.stderr)
                if names:
                    print(f"Available cameras:", file=sys.stderr)
                    for i, n in enumerate(names):
                        if n:
                            print(f"  Index {i}: {n}", file=sys.stderr)
                sys.exit(1)
            print(f"Resolved --stream-name '{args.stream_name}' to index {idx} "
                  f"({enumerate_camera_names()[idx]})")
            stream_source = str(idx)
        if not stream_source:
            print("ERROR: --stream URL/index or --stream-name is required.",
                  file=sys.stderr)
            sys.exit(1)

        run_dir = make_run_folder(args.output)
        print(f"\nRun folder: {run_dir}/")

        # Open the heuristics window if requested. If the GUI launcher
        # already passed a monitor in via main(monitor=...), reuse it;
        # otherwise create one here based on the --heuristics flag.
        own_monitor = False
        if monitor is None and args.heuristics:
            if not TK_AVAILABLE:
                print("WARNING: --heuristics requested but tkinter is not "
                      "available in this Python build. Continuing without it.")
            else:
                monitor = HeuristicMonitor(
                    snapshot_dir=run_dir,
                    initial_threshold=args.threshold,
                    embed_display=args.display)
                own_monitor = True
        elif monitor is not None:
            # GUI launcher created the monitor before run_dir existed; tell
            # it where to save snapshots now.
            monitor.set_snapshot_dir(run_dir)

        try:
            written = process_stream(stream_source, run_dir, args, device,
                                     monitor=monitor)
        except KeyboardInterrupt:
            print("\nInterrupted by user.")
            written = []
        except Exception as e:
            print(f"ERROR streaming: {e}", file=sys.stderr)
            traceback.print_exc()
            written = []
        finally:
            if own_monitor and monitor is not None:
                monitor.close()

        return

    videos, source = resolve_video_inputs(args.video, recursive=args.recursive)
    if not videos:
        scope = "directory tree" if args.recursive else "folder"
        print(f"\nNo video files found in {source}/ ({scope})")
        sys.exit(0)

    run_dir = make_run_folder(args.output)
    scope_note = " (recursive)" if args.recursive else ""
    print(f"\nFound {len(videos)} video(s) in {source}/{scope_note}")
    print(f"Run folder: {run_dir}/")

    # Open the heuristics window if requested. Same handling as stream mode:
    # if main() was called with monitor already supplied (from the GUI),
    # use that; otherwise build one based on --heuristics.
    own_monitor = False
    if monitor is None and args.heuristics:
        if not TK_AVAILABLE:
            print("WARNING: --heuristics requested but tkinter is not "
                  "available in this Python build. Continuing without it.")
        else:
            monitor = HeuristicMonitor(
                snapshot_dir=run_dir,
                initial_threshold=args.threshold,
                embed_display=args.display)
            own_monitor = True
    elif monitor is not None:
        monitor.set_snapshot_dir(run_dir)

    total_clips: list[Path] = []
    failed: list[tuple[Path, str]] = []
    try:
        for i, video in enumerate(videos, 1):
            try:
                # Show the path relative to the scanned root so files with the
                # same name in different subfolders are distinguishable.
                label = video.relative_to(source)
            except ValueError:
                label = video.name
            print(f"\n{'=' * 70}")
            print(f"[{i}/{len(videos)}] {label}")
            print('=' * 70)

            # Mask editor: open before processing if this is the first time
            # we've seen this video (or if --remask). Saved beside the
            # source as <video>.exclusion.json. Skipped silently for any
            # invocation where args.mask_editor is False.
            exclusion_regions = run_mask_editor_for_video(video, args)

            try:
                clips = process_one_video(
                    video, run_dir, args, device,
                    monitor=monitor,
                    n_written_so_far=len(total_clips),
                    exclusion_regions=exclusion_regions)
                total_clips.extend(clips)
            except KeyboardInterrupt:
                print("\nInterrupted by user.")
                if args.display:
                    cv2.destroyAllWindows()
                break
            except Exception as e:
                print(f"ERROR processing {video.name}: {e}", file=sys.stderr)
                traceback.print_exc()
                failed.append((video, str(e)))
                if args.display:
                    cv2.destroyAllWindows()
                continue
    finally:
        if own_monitor and monitor is not None:
            monitor.close()

    print(f"\n{'=' * 70}")
    print(f"All done. Wrote {len(total_clips)} clip(s) across "
          f"{len(videos)} video(s) to {run_dir}/")

    if failed:
        print(f"\n{len(failed)} video(s) failed:")
        for v, err in failed:
            print(f"  - {v.name}: {err}")

# ====================== FINAL CENTERED DARK GUI WITH PROCESSING MONITOR ======================
def create_gui():
    if not TK_AVAILABLE:
        print("ERROR: tkinter is not available in this Python build, so the "
              "GUI cannot be launched. Use the command-line interface "
              "instead. Run with --help for available options.",
              file=sys.stderr)
        sys.exit(1)

    # ----- Dark blue palette -----
    # Designed to be low-luminance so it doesn't blow out night-adapted
    # vision when the GUI is on screen alongside the live camera display.
    # Note: pure red would be better for night vision (rods are insensitive
    # to red ~660nm), but the user specifically requested blue. To keep
    # luminance low, all blues here are deep / desaturated.
    BG_DARK      = "#050810"   # near-black with a faint blue cast
    BG_PANEL     = "#0a1320"   # slightly lighter for raised panels
    BG_FIELD     = "#0d1828"   # text-input backgrounds
    BG_HOVER     = "#1a2940"   # button hover
    FG_PRIMARY   = "#5fa8d3"   # main text - readable but dim
    FG_HEADING   = "#7ec4e8"   # panel headers - slightly brighter blue
    FG_DIM       = "#3d6a8a"   # secondary / placeholder text
    ACCENT       = "#1a4d7a"   # button fill
    ACCENT_HOVER = "#266aa3"   # button hover

    root = tk.Tk()
    root.title("PODS")
    root.geometry("900x780")
    root.configure(bg=BG_DARK)
    root.option_add("*Font", "Consolas 10")

    # Build the ttk theme. Tkinter's default themes don't fully honor
    # bg/fg overrides on every widget type, so the 'clam' theme is the
    # only reliable base for a uniform dark look on Windows.
    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except tk.TclError:
        pass

    # Global defaults for every ttk widget
    style.configure(".",
                    background=BG_DARK, foreground=FG_PRIMARY,
                    fieldbackground=BG_FIELD, selectbackground=ACCENT,
                    selectforeground="#ffffff",
                    bordercolor=ACCENT, lightcolor=BG_PANEL,
                    darkcolor=BG_DARK, troughcolor=BG_FIELD,
                    insertcolor=FG_PRIMARY,
                    font=("Consolas", 10))

    style.configure("TLabel", background=BG_DARK, foreground=FG_PRIMARY)
    style.configure("TFrame", background=BG_DARK)

    # LabelFrame: the panel headers ("INPUT", "OPTIONS" etc.) need to be
    # styled BOTH on TLabelframe (the panel itself) AND TLabelframe.Label
    # (the title text). 'clam' uses two separate style names.
    style.configure("TLabelframe",
                    background=BG_DARK, bordercolor=ACCENT,
                    lightcolor=ACCENT, darkcolor=ACCENT,
                    relief="solid", borderwidth=1)
    style.configure("TLabelframe.Label",
                    background=BG_DARK, foreground=FG_HEADING,
                    font=("Consolas", 11, "bold"))

    style.configure("TCheckbutton",
                    background=BG_DARK, foreground=FG_PRIMARY,
                    focuscolor=BG_DARK)
    style.map("TCheckbutton",
              background=[("active", BG_DARK)],
              foreground=[("active", FG_HEADING)])

    style.configure("TRadiobutton",
                    background=BG_DARK, foreground=FG_PRIMARY,
                    focuscolor=BG_DARK)
    style.map("TRadiobutton",
              background=[("active", BG_DARK)],
              foreground=[("active", FG_HEADING)])

    style.configure("TButton",
                    background=ACCENT, foreground="#ffffff",
                    font=("Consolas", 10, "bold"),
                    bordercolor=ACCENT, focuscolor=ACCENT,
                    relief="flat", padding=6)
    style.map("TButton",
              background=[("active", ACCENT_HOVER),
                          ("pressed", ACCENT_HOVER)])

    style.configure("Launch.TButton",
                    background=ACCENT, foreground="#ffffff",
                    font=("Consolas", 14, "bold"),
                    bordercolor=ACCENT, focuscolor=ACCENT,
                    relief="flat", padding=12)
    style.map("Launch.TButton",
              background=[("active", ACCENT_HOVER),
                          ("pressed", ACCENT_HOVER)])

    style.configure("TEntry",
                    fieldbackground=BG_FIELD, foreground=FG_PRIMARY,
                    bordercolor=ACCENT, lightcolor=ACCENT,
                    darkcolor=ACCENT, insertcolor=FG_PRIMARY)

    style.configure("TCombobox",
                    fieldbackground=BG_FIELD, background=BG_FIELD,
                    foreground=FG_PRIMARY, arrowcolor=FG_PRIMARY,
                    bordercolor=ACCENT, lightcolor=ACCENT,
                    darkcolor=ACCENT, selectbackground=BG_FIELD,
                    selectforeground=FG_PRIMARY)
    style.map("TCombobox",
              fieldbackground=[("readonly", BG_FIELD)],
              foreground=[("readonly", FG_PRIMARY)],
              background=[("readonly", BG_FIELD)])
    # Combobox dropdown listbox colors aren't ttk-themed; set via option_add
    root.option_add("*TCombobox*Listbox.Background", BG_FIELD)
    root.option_add("*TCombobox*Listbox.Foreground", FG_PRIMARY)
    root.option_add("*TCombobox*Listbox.selectBackground", ACCENT)
    root.option_add("*TCombobox*Listbox.selectForeground", "#ffffff")
    root.option_add("*TCombobox*Listbox.Font", "Consolas 10")

    style.configure("Horizontal.TScale",
                    background=BG_DARK, troughcolor=BG_FIELD,
                    bordercolor=ACCENT)

    # ----- Layout -----
    # Use pack/grid inside frames rather than the previous canvas-place hack.
    # A clean column down the middle of the window, each section a TLabelframe.

    outer = tk.Frame(root, bg=BG_DARK)
    outer.pack(fill="both", expand=True, padx=20, pady=15)

    # Title bar
    title_bar = tk.Frame(outer, bg=BG_DARK)
    title_bar.pack(fill="x", pady=(0, 12))
    title_label = tk.Label(title_bar, text="PODS  ·  NIGHT MODE",
             bg=BG_DARK, fg=FG_HEADING,
             font=("Consolas", 20, "bold"))
    title_label.pack(side="left")
    tk.Label(title_bar,
             text="ProPixel Optical Detection System  ·  flashes / streaks / orbs",
             bg=BG_DARK, fg=FG_DIM,
             font=("Consolas", 9)).pack(side="left", padx=(14, 0), pady=(8, 0))

    # ----- State -----
    # Mode (file vs live stream) is auto-detected in run() from the
    # Path/URL field content - no explicit selector needed.
    video_var = tk.StringVar()
    camera_var = tk.StringVar(value="0")
    profile_var = tk.StringVar(value=CAMERA_PROFILE_DEFAULT)
    # label -> (label, width, height, fps, fourcc) for the active camera
    camera_profiles_cache: dict[str, tuple[str, int, int, float, str]] = {}
    display_var = tk.BooleanVar(value=DEFAULT_DISPLAY)
    display_mask_var = tk.BooleanVar(value=DEFAULT_DISPLAY_MASK)
    enhance_var = tk.StringVar(value=DEFAULT_ENHANCE)
    adaptive_var = tk.BooleanVar(value=DEFAULT_ADAPTIVE)
    persistence_var = tk.BooleanVar(value=DEFAULT_PERSISTENCE_FILTER)
    alert_var = tk.BooleanVar(value=DEFAULT_ALERT)
    clean_var = tk.StringVar(value="never")
    stream_record_var = tk.BooleanVar(value=DEFAULT_STREAM_RECORD)
    day_mode_var = tk.BooleanVar(value=True)
    mask_editor_var = tk.BooleanVar(value=DEFAULT_MASK_EDITOR)
    recursive_var = tk.BooleanVar(value=False)

    # ----- MODE section -----
    mode_f = ttk.Labelframe(outer, text="  MODE  ", padding=14)
    mode_f.pack(fill="x", pady=(0, 10))

    mode_desc = tk.StringVar(value=(
        "NIGHT  —  detects brightening events only (flashes, orbs, strobes). "
        "Ignores dark occluders."))

    def _on_mode_toggle(*_):
        if day_mode_var.get():
            title_label.config(text="PODS  ·  DAY MODE")
            mode_desc.set(
                "DAY  —  detects any motion (birds, aircraft, drones). "
                "Absolute diff; faster bg; persistence filter off.")
        else:
            title_label.config(text="PODS  ·  NIGHT MODE")
            mode_desc.set(
                "NIGHT  —  detects brightening events only (flashes, orbs, strobes). "
                "Ignores dark occluders.")

    day_mode_var.trace_add("write", _on_mode_toggle)
    # Sync the title bar + description to the default mode (now Day) so the
    # initial display matches the selected radio button; trace only fires on
    # change, so call it once here.
    _on_mode_toggle()

    mode_row = tk.Frame(mode_f, bg=BG_DARK)
    mode_row.pack(fill="x")
    ttk.Radiobutton(mode_row, text="Night Mode",
                    variable=day_mode_var, value=False).pack(side="left", padx=(0, 20))
    ttk.Radiobutton(mode_row, text="Day Mode",
                    variable=day_mode_var, value=True).pack(side="left")
    tk.Label(mode_f, textvariable=mode_desc,
             bg=BG_DARK, fg=FG_DIM, font=("Consolas", 8),
             anchor="w", wraplength=700, justify="left",
             ).pack(fill="x", pady=(6, 0))

    # ----- INPUT section -----
    input_f = ttk.Labelframe(outer, text="  INPUT  ", padding=14)
    input_f.pack(fill="x", pady=(0, 10))

    ttk.Label(
        input_f,
        text=("Leave blank for live stream."),
        justify="left", foreground="#999999"
    ).grid(row=0, column=0, columnspan=4, sticky="w", pady=(0, 8))

    ttk.Label(input_f, text="Path / URL:").grid(row=1, column=0,
                                                 sticky="e", padx=(0, 8))
    ttk.Entry(input_f, textvariable=video_var, width=52
              ).grid(row=1, column=1, sticky="ew", padx=4)

    def browse():
        # Pick a single video file.
        p = filedialog.askopenfilename(
            filetypes=[("Video files",
                        " ".join(f"*{e}" for e in VIDEO_EXTENSIONS)),
                       ("All files", "*.*")])
        if p:
            video_var.set(p)

    def browse_folder():
        # Pick a whole directory to analyze. Pairs with the recursive
        # checkbox below to scan subfolders too.
        p = filedialog.askdirectory()
        if p:
            video_var.set(p)

    ttk.Button(input_f, text="FILE", command=browse, width=8
               ).grid(row=1, column=2, padx=(8, 0))
    ttk.Button(input_f, text="FOLDER", command=browse_folder, width=8
               ).grid(row=1, column=3, padx=(4, 0))

    ttk.Checkbutton(
        input_f,
        text="Analyze full directory — include all subfolders (recursive)",
        variable=recursive_var,
    ).grid(row=2, column=1, columnspan=3, sticky="w", padx=4, pady=(8, 0))

    input_f.columnconfigure(1, weight=1)

    # ----- WEBCAM section -----
    cam_f = ttk.Labelframe(outer, text="  WEBCAM / STREAM (live mode only)  ",
                           padding=14)
    cam_f.pack(fill="x", pady=(0, 10))

    # Row 0: camera selector + refresh button
    cam_row = tk.Frame(cam_f, bg=BG_DARK)
    cam_row.pack(fill="x")
    camera_combo = ttk.Combobox(cam_row, textvariable=camera_var,
                                state="readonly", width=60)
    camera_combo.pack(side="left", fill="x", expand=True, padx=(0, 8))

    # Row 1: device profile selector for the chosen camera
    prof_row = tk.Frame(cam_f, bg=BG_DARK)
    prof_row.pack(fill="x", pady=(8, 0))
    ttk.Label(prof_row, text="Device Profile:").pack(side="left",
                                                     padx=(0, 8))
    profile_combo = ttk.Combobox(prof_row, textvariable=profile_var,
                                 state="readonly", width=44)
    profile_combo.pack(side="left", fill="x", expand=True)

    def _camera_index_from_selection() -> int:
        """Extract the numeric camera index from the camera dropdown."""
        sel = camera_var.get().split(":")[0].strip()
        try:
            return int(sel)
        except ValueError:
            return 0

    def refresh_profiles(*_evt):
        """Repopulate the profile dropdown for the selected camera."""
        idx = _camera_index_from_selection()
        try:
            profs = enumerate_camera_profiles(idx)
        except Exception:
            profs = [(CAMERA_PROFILE_DEFAULT, 0, 0, 0, "")]
        # Stash the full tuples so run() can resolve the chosen label.
        camera_profiles_cache.clear()
        camera_profiles_cache.update({p[0]: p for p in profs})
        profile_combo['values'] = [p[0] for p in profs]
        profile_combo.set(profs[0][0])

    def refresh_cameras():
        names = enumerate_camera_names()
        if names:
            camera_combo['values'] = [
                f"{i}: {n}" if n else str(i)
                for i, n in enumerate(names)]
        else:
            camera_combo['values'] = ["0", "1", "2", "3", "4"]
        camera_combo.set(camera_combo['values'][0])
        refresh_profiles()
    ttk.Button(cam_row, text="REFRESH CAMERAS", command=refresh_cameras
               ).pack(side="left")
    # When the user picks a different camera, reload its profiles.
    camera_combo.bind("<<ComboboxSelected>>", refresh_profiles)
    refresh_cameras()

    # ----- OPTIONS section -----
    opt_f = ttk.Labelframe(outer, text="  OPTIONS  ", padding=14)
    opt_f.pack(fill="both", expand=True, pady=(0, 10))

    # Left column: checkboxes
    left = tk.Frame(opt_f, bg=BG_DARK)
    left.grid(row=0, column=0, sticky="nw", padx=(0, 30))
    checks = [
        ("Live Display", display_var),
        ("Show Motion Mask", display_mask_var),
        ("Adaptive Threshold", adaptive_var),
        ("Persistence Filter", persistence_var),
        ("Audible Alert", alert_var),
        ("Record Stream", stream_record_var),
        ("Mask Editor (ask per file)", mask_editor_var),
    ]
    for i, (label, var) in enumerate(checks):
        ttk.Checkbutton(left, text=label, variable=var
                        ).grid(row=i, column=0, sticky="w", pady=3)

    # Right column: scalar parameters
    right = tk.Frame(opt_f, bg=BG_DARK)
    right.grid(row=0, column=1, sticky="nw")
    fields = [
        ("Enhance:", enhance_var, "combo", ["none", "gamma", "clahe", "dog"]),
        ("Clean Mode:", clean_var, "combo", ["never", "auto", "always"]),
    ]
    for i, (label, var, kind, extra) in enumerate(fields):
        ttk.Label(right, text=label).grid(row=i, column=0,
                                          sticky="e", padx=(0, 8), pady=3)
        if kind == "entry":
            ttk.Entry(right, textvariable=var, width=14
                      ).grid(row=i, column=1, sticky="w", pady=3)
        elif kind == "scale":
            ttk.Scale(right, from_=extra[0], to=extra[1],
                      orient="horizontal", variable=var, length=200
                      ).grid(row=i, column=1, sticky="ew", pady=3)
        elif kind == "combo":
            ttk.Combobox(right, textvariable=var, values=extra,
                         state="readonly", width=12
                         ).grid(row=i, column=1, sticky="w", pady=3)
    right.columnconfigure(1, weight=1)
    opt_f.columnconfigure(1, weight=1)

    # ----- Run handler -----
    def run():
        raw = video_var.get().strip()

        # Decide mode from the field content:
        #   - blank            -> live stream using the selected camera
        #   - rtsp/http(s) URL -> live stream (that URL)
        #   - all-digits       -> live stream (that camera index)
        #   - anything else    -> file / folder path
        low = raw.lower()
        is_url = (low.startswith("rtsp://")
                  or low.startswith("http://")
                  or low.startswith("https://"))
        is_cam_index = raw.isdigit()
        is_stream = (raw == "") or is_url or is_cam_index

        if is_stream:
            if raw == "":
                # Blank field -> use the camera picked in the WEBCAM
                # section (its index is the leading token of the combo).
                cam_str = camera_var.get()
                stream_val = cam_str.split(":")[0].strip()
                if not stream_val:
                    messagebox.showerror(
                        "PODS",
                        "No camera available. Pick a camera below or "
                        "enter a stream URL.")
                    return
            else:
                stream_val = raw

            sys.argv = ["PODS.py", "--stream", stream_val]

            # Apply the selected device profile (resolution/fps/codec).
            # "Camera Default" => no overrides, CLI stream defaults apply.
            prof = camera_profiles_cache.get(profile_var.get())
            if prof and prof[0] != CAMERA_PROFILE_DEFAULT:
                _, pw, ph, pfps, pcc = prof
                if pw > 0:
                    sys.argv.append(f"--stream-width={pw}")
                if ph > 0:
                    sys.argv.append(f"--stream-height={ph}")
                if pfps > 0:
                    sys.argv.append(f"--stream-fps={pfps:g}")
                if pcc:
                    sys.argv.append(f"--stream-fourcc={pcc}")
        else:
            sys.argv = ["PODS.py", raw]
            # Recursive only applies to a folder input; harmless otherwise but
            # we only add it in file/folder mode to keep the command clean.
            if recursive_var.get():
                sys.argv.append("--recursive")

        if display_var.get():
            sys.argv.append("--display")
        if display_mask_var.get():
            sys.argv.append("--display-mask")
        sys.argv.append(f"--enhance={enhance_var.get()}")
        if adaptive_var.get():
            sys.argv.append("--adaptive")
        if persistence_var.get():
            sys.argv.append("--persistence-filter")
        if alert_var.get():
            sys.argv.append("--alert")
        if clean_var.get() != "never":
            sys.argv.extend(["--clean", clean_var.get()])
        # Heuristics window is always on (the toggle was removed).
        sys.argv.append("--heuristics")
        if is_stream and stream_record_var.get():
            sys.argv.append("--stream-record")
        if day_mode_var.get():
            sys.argv.append("--day-mode")
        # Mask editor toggle. Append the explicit flag either way so the
        # choice is honoured regardless of the CLI default. Disabling it
        # stops the per-file exclusion-zone prompt during folder batches
        # (saved <video>.exclusion.json masks are still applied if present).
        sys.argv.append("--mask-editor" if mask_editor_var.get()
                        else "--no-mask-editor")

        root.destroy()
        # After destroy(), tkinter's internal _default_root still holds a
        # reference to the now-dead launcher window. When HeuristicMonitor
        # starts its background thread and calls tk.Tk(), the stale reference
        # confuses the Tcl/Tk runtime on Windows, causing the window to fail
        # silently. Clearing it gives the background thread a clean slate.
        try:
            tk._default_root = None          # type: ignore[attr-defined]
            tk._support_default_root = True  # type: ignore[attr-defined]
        except Exception:
            pass
        main()

    # ----- LAUNCH button -----
    # Use a plain tk.Button (not ttk) here. Under the 'clam' theme the custom
    # Launch.TButton style intermittently fails to draw its label on Windows
    # (the button renders as a solid blue fill with no text). tk.Button draws
    # its text directly and honours bg/fg reliably, so the label always shows.
    btn_row = tk.Frame(outer, bg=BG_DARK)
    btn_row.pack(fill="x", pady=(4, 0))
    launch_btn = tk.Button(
        btn_row, text="LAUNCH", command=run,
        bg=ACCENT, fg="#ffffff",
        activebackground=ACCENT_HOVER, activeforeground="#ffffff",
        font=("Consolas", 14, "bold"),
        relief="flat", bd=0, cursor="hand2",
        padx=60, pady=10,
        highlightthickness=0)
    launch_btn.pack()

    # Hover feedback (tk.Button doesn't have ttk's state map).
    launch_btn.bind("<Enter>", lambda _e: launch_btn.config(bg=ACCENT_HOVER))
    launch_btn.bind("<Leave>", lambda _e: launch_btn.config(bg=ACCENT))

    root.mainloop()
# ====================== END FINAL GUI ======================
if __name__ == "__main__":
    if len(sys.argv) == 1:   # no command-line args → launch GUI
        create_gui()
    else:
        main()