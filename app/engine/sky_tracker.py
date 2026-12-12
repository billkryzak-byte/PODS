#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine.sky_tracker — Sky Watch & Track: spot a small white object crossing
the TELE field, lock on, and steer the Dwarf 3 to keep it centred.

GUI-free and Dwarf-free: everything here works on numpy frames and plain
callbacks, so the same code runs live (sky_track_panel.py), offline on a
recorded clip (tools/sky_track_replay.py) and inside a simulated closed loop
(tests). Only OpenCV + numpy are required — deliberately not torch, so
tracking still works on a machine with no CUDA device.

Pipeline
--------
1. DETECT (every frame): small white objects against daytime sky.
   * "whiteness" = min(R, G, B). Blue sky is bright in B but dark in R, so a
     neutral/sunlit white object raises the min channel far more than any
     sky gradient does — and dark objects (birds against sky, power lines)
     never brighten it at all.
   * White top-hat (image − morphological opening) removes everything wider
     than the kernel: sky gradients, cloud bodies, the sun's glow. What is
     left is small bright structure.
   * Threshold at k·σ where σ is the larger of the robust global noise (MAD)
     and a local RMS, so textured cloud edges need a stronger response than
     clean blue sky. Connected components → blobs with area, SNR and colour
     saturation (white-only filter).
2. WATCH (mount still): blobs are associated frame-to-frame into tentative
   tracks. A tentative track is CONFIRMED only once it has been seen in most
   of the last few frames AND moved a minimum distance at a plausible
   angular rate — rejecting hot pixels, dust on the optics, static glints
   and cloud texture that flickers in place.
3. TRACK (mount moving): a constant-velocity Kalman filter in mount-angle
   space (degrees of commanded joystick travel, "right/up"). The filter
   state is anchored to the *commanded* mount position at the time the
   frame was actually captured (receive time − measured latency), so the
   mount's own motion is removed from the measurement and RTSP latency
   does not destabilise the loop. Commands are feed-forward target rate +
   proportional catch-up on the predicted present-time error.
4. LOST: coast on the prediction for `coast_s`; then stop and ask the host
   to slew back to the watch spot.

Mount model
-----------
Dwarf joystick: (angle, vector) → axis rates  vector·R·(cos a, sin a), with
angle 0 = right, 90 = up and R ≈ 30°/s per unit vector (dcnt.py comments:
the firmware treats vector_length as the throttle; R is refined by the
calibration routine). Image geometry is captured by S (px per joystick
degree, 2×2): how a *stationary* scene shifts in the image when the mount
moves one degree on each axis. Defaults assume image-right = mount-right,
image-up = mount-up, and the TELE field of 2.93° across (150 mm, IMX678);
CALIBRATE TRACK measures the real S (and latency) against clouds or a
landmark. Azimuth motion maps to sky motion scaled by cos(altitude), so
the az column of S is rescaled from the calibration altitude to the
current dead-reckoned slant.

Everything about real-world performance (detection range, latency, the
firmware's low-speed behaviour) is unmeasured until field trials.
"""

from __future__ import annotations

import json
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

import cv2
import numpy as np


# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════

TELE_HFOV_DEG = 2.93       # 2·atan(3.84 mm / 150 mm): IMX678 width on the 150 mm tele


@dataclass
class TrackerConfig:
    # ── Detection ──
    analysis_max_width: int = 1920     # frames wider than this are downscaled first
    pre_blur_px: int = 3               # box-average each colour channel over N×N px
                                       # before detection (0/1 = off). Removes 1–2 px
                                       # H.264 chroma blips; objects >= 3 px keep their
                                       # contrast, 1–2 px dots need ~2× the contrast.
    tophat_px: int = 15                # objects narrower than this survive the top-hat
    k_sigma: float = 6.0               # detection threshold in noise sigmas
    min_contrast: float = 6.0          # ...and never below this many grey levels
    local_rms_px: int = 41             # window for the local-noise estimate
    local_weight: float = 0.8          # how much local texture raises the threshold
    min_area: int = 1                  # px (at analysis scale)
    max_area: int = 150                # px — bigger is cloud/glare, not "small"
    white_only: bool = True
    detect_dark: bool = True           # also find DARK silhouettes (daytime aircraft):
                                       # darker than the surroundings (black-hat) AND
                                       # than the local sky median, so gaps between
                                       # contrail puffs (sky between bright) don't count.
                                       # 9 Dec 2026, 3 jet clips: body found in 87% of
                                       # sampled frames (was ~20%); 0 blobs in 4 min of
                                       # day/night noise footage
    dark_min_depth: float = 10.0       # grey levels below the sky, at least
    max_saturation: float = 0.45       # blob (max−min)/max; sky blue is ~0.4–0.6
    sky_sat_margin: float = 0.08       # ...or this much less saturated than its local sky
    edge_margin_px: int = 6            # ignore blobs this close to the frame edge
    max_blobs: int = 40                # keep the strongest N per frame

    # ── Watch / confirmation ──
    assoc_gate_px: float = 12.0        # base association radius (full-frame px)
    acquire_max_rate_dps: float = 2.0  # fastest object we try to pair up when new
    confirm_hits: int = 5              # detections needed to confirm
    confirm_window: int = 8            # ...within this many frames
    min_move_px: float = 4.0           # must have moved at least this far
    min_rate_dps: float = 0.01         # slower than this = static artefact
    max_obj_rate_dps: float = 6.0      # faster than this = noise pairing
    max_tentative_misses: int = 4
    max_tentatives: int = 200          # watch candidates followed at once; when full,
                                       # one-frame noise is evicted to make room (the
                                       # old fixed cap of 60 was full 87% of the time
                                       # on the night sky, 8 Dec 2026, so new objects
                                       # never got a candidate)
    confirm_min_snr: float = 8.0       # mean SNR of the confirming hits (rejects
                                       # compression blotches just over threshold)
    confirm_hit_min_snr: float = 6.5   # ...and no single confirming hit weaker than this
    confirm_max_resid_px: float = 2.5  # hits must lie on a straight, steady path:
                                       # RMS residual of a constant-velocity fit
    confirm_edge_frac: float = 0.05    # never confirm within this fraction of the
                                       # frame width of an edge (no lock at the border)
    fast_confirm_dps: float = 0.3      # straight movers at least this fast (planes,
    fast_min_snr: float = 6.0          # satellites) confirm at this mean SNR and
    fast_hit_min_snr: float = 5.5      # ...this per-hit SNR: a moving light smears into
                                       # a streak and loses peak SNR (plane 8 Dec 2026),
                                       # and noise rarely forms a fast straight path
    # Stars: 8 Dec 2026 a star was locked and recorded for 9.7 min. Over the
    # 8-frame confirm window (~0.5 s) centroid jitter of ~4 px looks like
    # 0.015 deg/s, which passes min_move/min_rate. Stars really move at the
    # sidereal rate (<= ~0.005 deg/s), so judge slow candidates on a fit over
    # a longer baseline, and end any track whose target stays that slow.
    stationary_rate_dps: float = 0.015 # fitted rate below this = star / fixed point
    slow_confirm_dps: float = 0.05     # 8-frame rate below this needs the long check
    slow_confirm_s: float = 2.0        # ...seconds of history before it may confirm
    stationary_window_s: float = 6.0   # in TRACK: fit window for the stationary test
    moved_dps: float = 0.05            # a track seen moving faster than this for
    moved_s: float = 1.0               # ...this long is a mover: it is never ended as
                                       # "stationary", so fly-then-hover stays tracked
    # ── Clutter / consistency (trees, clouds; 9 Dec 2026: a jet went behind a
    # tree and the track walked onto branches, jumping 36 px when its normal
    # corrections were ~2 px) ──
    adapt_after: int = 10              # accepted measurements before the gate adapts
    adapt_k: float = 4.0               # accept within k x median recent correction...
    adapt_min_px: float = 10.0         # ...+ this (and never tighter than this)
    clutter_n: int = 5                 # this many detections in the search box = cluttered
    consist_n: int = 3                 # consistency tests only apply with this many
                                       # candidates (clean sky: accept as before)
    clutter_k: float = 2.5             # ...then the stricter k
    area_ratio_max: float = 4.0        # candidate area vs the target's recent median
    polarity_px: float = 15.0          # dark<->bright switch only this close to prediction
    occlusion_coast_s: float = 4.0     # coast this long through clutter before giving up
    # ── Background co-motion veto at lock (clouds). A candidate whose
    # surrounding texture moves with it is part of the background. ──
    bg_veto: bool = True
    bg_buffer_s: float = 3.0           # half-scale grey frames kept in WATCH
    bg_min_texture: float = 3.0        # high-pass RMS needed (clear sky stays out)
    bg_min_resp: float = 0.25          # phase-correlation peak needed
    bg_rel_px: float = 4.0             # background within this of the candidate...
    bg_rel_frac: float = 0.6           # ...or this fraction of its travel = co-moving
    bg_min_span_s: float = 1.0         # textured background: need this much history to lock
    bg_track_span_s: float = 1.5       # in TRACK (slow tracks only): compare frames this far apart
    bg_track_hits: int = 0             # consecutive co-moving checks to end the track;
                                       # 0 = off. On, it ended 7 of 9 replayed jets
                                       # (their own contrail moves with them, 9 Dec 2026)
    star_memory_s: float = 300.0       # remember where stationary tracks ended; a slow
                                       # (< slow_confirm_dps) candidate there is the
                                       # same star again and is not re-locked. Fast
                                       # objects (satellites) are never blocked.
    star_radius_deg: float = 0.05      # ...within this, growing with the star's own
    star_drift_dps: float = 0.006      # ...possible drift since, up to 0.5 deg

    # ── Tracking ──
    search_radius_px: float = 60.0     # gate around the prediction (analysis px)
    coast_s: float = 1.5               # keep following the prediction this long
    track_min_snr: float = 5.0         # a measurement must be at least this strong
    # In-track detection runs only in the small window around the prediction,
    # so it can be more sensitive than the whole-frame watch scan. Measured 8 Dec
    # 2026 on 48 live tracks + 3 min of live noise: k 4.5 / floor 4 / SNR>=5
    # recovered 29% of the frames the old SNR>=7 setting missed (vs 10%) at a
    # 5% false-measurement rate — far below min_measured_frac, so noise alone
    # can't keep a dead track alive. (k4 / SNR>=4.5: 39% but 20% noise.)
    track_k_sigma: float = 4.5
    # Aim at the whole object, not its brightest spot (11 Dec 2026: a 737 at
    # 100+ px was held by its wingtip light and nose glint). After the point
    # detector picks the target, the connected object around it (anything
    # differing from the local sky, closed to join wings/fuselage) gives the
    # aim point. Small objects (< obj_min_extent_px) and objects running off
    # the obj_half_px window (cloud) keep the point measurement.
    obj_centroid: bool = True
    obj_half_px: int = 150
    obj_min_extent_px: int = 40        # a 25-35 px jet with its contrail head flickered in and out
    obj_hold_s: float = 1.0
    track_max_area: int = 2000         # while tracking, the target may grow (a sun
                                       # glint on an aircraft reached 125 px, 9 Dec)
    track_min_contrast: float = 4.0
    gate_sigma: float = 4.0            # ...and within this many sigma of the prediction
    gate_floor_frac: float = 0.03      # ...or within this fraction of frame width of it
    quality_window_s: float = 1.5      # after this long tracking, require that
    min_measured_frac: float = 0.2     # >= this fraction of recent frames were measured
                                       # (was 1.0 s / 0.3; faint real objects drop
                                       # out for stretches, noise measures ~5%)
    max_excursion_deg: float = 0.0     # end the track beyond this many sky degrees
                                       # from the watch spot; 0 = no limit. Off by
                                       # operator decision 8 Dec 2026: a clean bird
                                       # track (31 s) and a fast point were being cut
                                       # by the old 10 (joystick-)degree limit. The
                                       # Dwarf's end stops and the panel's Sun guard /
                                       # software-stop checks still end a track.
    kf_accel_dps2: float = 0.15        # process noise (target manoeuvre), deg/s²
    kf_meas_px: float = 1.5            # measurement noise in px

    # ── Mount / servo ──
    rate_per_vector: float = 30.0      # deg/s for vector = 1.0 (dcnt SPEED_FIELD)
    kp: float = 1.0                    # 1/s — catch-up gain on position error
    kff: float = 1.0                   # feed-forward on estimated target rate
    max_slew_dps: float = 6.0          # never command faster than this while tracking
    max_accel_dps2: float = 3.0        # slew-rate limit on the command
    min_vector: float = 0.003          # below this the firmware may ignore the move
    deadband_deg: float = 0.004        # ≈ 5 px on TELE 1080p: close enough, hold rate
    resend_angle_deg: float = 2.0      # only resend when direction changes this much
    resend_vector_frac: float = 0.08   # ...or speed changes by this fraction
    latency_s: float = 0.5             # video: capture → frame received (RTSP decode)
    mount_lag_s: float = 0.25          # mount: command sent → motion (spin-up)
    ki: float = 0.10                   # 1/s² — integral on error (absorbs calibration bias)
    integral_limit_dps: float = 0.5    # anti-windup clamp on the integral contribution

    # ── Geometry: px (at analysis scale... stored in full-frame px of `ref_width`)
    ref_width: int = 1920              # frame width the S matrix below refers to
    hfov_deg: float = TELE_HFOV_DEG
    S: Optional[list] = None           # 2×2 px per joystick-deg; None → derived from FOV
    calib_alt_deg: Optional[float] = None   # slant at calibration time (None = no cos fix)
    calibrated: bool = False
    low_speed_ratio: Optional[dict] = None   # vector → moved/expected (calibration)

    def S_matrix(self, frame_width: int) -> np.ndarray:
        """px-per-joystick-degree matrix for a frame of `frame_width` px."""
        if self.S is not None:
            S = np.array(self.S, dtype=float)
        else:
            ppd = self.ref_width / self.hfov_deg
            # mount right → scene moves left (−x); mount up → scene moves down (+y)
            S = np.array([[-ppd, 0.0], [0.0, ppd]])
        return S * (frame_width / float(self.ref_width))

    # ── persistence ──
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path) -> "TrackerConfig":
        cfg = cls()
        try:
            data = json.loads(Path(path).read_text())
        except (OSError, ValueError):
            return cfg
        for k, v in data.items():
            if hasattr(cfg, k):
                setattr(cfg, k, v)
        return cfg


# ══════════════════════════════════════════════════════════════════════════════
# Detection
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Blob:
    x: float            # centroid, full-frame px
    y: float
    area: int           # px at analysis scale
    peak: float         # top-hat peak (grey levels)
    snr: float
    saturation: float   # (max−min)/max of the blob's mean colour
    w: int = 0          # bbox, full-frame px
    h: int = 0
    dark: bool = False  # a dark silhouette rather than a bright point


def _robust_sigma(a: np.ndarray) -> float:
    sub = a[::4, ::4].ravel()
    med = float(np.median(sub))
    mad = float(np.median(np.abs(sub - med)))
    return max(1.4826 * mad, 0.5)


def detect_white_blobs(frame_bgr: np.ndarray, cfg: TrackerConfig,
                       roi: Optional[tuple] = None) -> list:
    """Find small white/bright blobs. `roi` = (x0, y0, x1, y1) in full-frame
    px restricts the search (used while tracking). Returns Blobs in full-frame
    coordinates, strongest first."""
    H, W = frame_bgr.shape[:2]
    x0 = y0 = 0
    img = frame_bgr
    if roi is not None:
        x0, y0, x1, y1 = (int(round(v)) for v in roi)
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(W, x1), min(H, y1)
        if x1 - x0 < 8 or y1 - y0 < 8:
            return []
        img = frame_bgr[y0:y1, x0:x1]

    scale = 1.0
    if W > cfg.analysis_max_width:
        scale = cfg.analysis_max_width / float(W)
        img = cv2.resize(img, (max(1, int(img.shape[1] * scale)),
                               max(1, int(img.shape[0] * scale))),
                         interpolation=cv2.INTER_AREA)
    if cfg.pre_blur_px and cfg.pre_blur_px > 1:
        pb = int(cfg.pre_blur_px)
        img = cv2.blur(img, (pb, pb))

    b, g, r = cv2.split(img)
    if cfg.white_only:
        wmin = cv2.min(cv2.min(b, g), r)    # white: bright in every channel
    else:
        # Coloured lights count too. 8 Dec 2026: a plane's red/green nav lights
        # were invisible in the min channel; only its 1-frame white strobe was
        # seen, too sparse to confirm. Use the brighter of red and green: nav
        # lights are red/green/white, and blue is left out because the sky at
        # 2800 K astro WB is blue and its compression noise false-locked 8x in
        # 8 min of night sky when blue was included.
        wmin = cv2.max(g, r)
    k = max(3, int(cfg.tophat_px) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    th = cv2.morphologyEx(wmin, cv2.MORPH_TOPHAT, kernel).astype(np.float32)
    th = cv2.GaussianBlur(th, (3, 3), 0)

    sigma = _robust_sigma(th)
    lw = max(3, int(cfg.local_rms_px) | 1)
    th2 = th * th
    s_out = cv2.boxFilter(th2, -1, (lw, lw), normalize=False)
    local_rms = np.sqrt(s_out / float(lw * lw))
    sig_map = np.maximum(sigma, cfg.local_weight * local_rms)
    # SNR is scored against texture in a RING around the pixel (outer box minus
    # the inner tophat-sized box). 9 Dec 2026 an aircraft's sun glint grew to
    # ~60 px and its own light, counted as "local noise", pulled its SNR from
    # 10 to 5 and ended a good track. The detection threshold keeps the full
    # box: thresholding on the ring grew blobs into the sky and broke the
    # white-only colour test.
    ki = min(k, lw - 2)
    s_in = cv2.boxFilter(th2, -1, (ki, ki), normalize=False)
    ring_rms = np.sqrt(np.maximum(s_out - s_in, 0.0) / float(lw * lw - ki * ki))
    snr_map = np.maximum(sigma, cfg.local_weight * ring_rms)
    thr = np.maximum(cfg.k_sigma * sig_map, cfg.min_contrast)
    mask = (th > thr).astype(np.uint8)

    n, labels, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    ih, iw = th.shape
    margin = cfg.edge_margin_px * scale
    full_w, full_h = W, H
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg.min_area or area > cfg.max_area:
            continue
        bx, by, bw, bh = (int(stats[i, j]) for j in (0, 1, 2, 3))
        sl = (slice(by, by + bh), slice(bx, bx + bw))
        m = labels[sl] == i
        wts = th[sl][m]
        ys, xs = np.nonzero(m)
        tot = float(wts.sum()) or 1.0
        cx = bx + float((xs * wts).sum()) / tot
        cy = by + float((ys * wts).sum()) / tot
        fx = x0 + cx / scale
        fy = y0 + cy / scale
        if (fx < cfg.edge_margin_px or fy < cfg.edge_margin_px
                or fx > full_w - cfg.edge_margin_px or fy > full_h - cfg.edge_margin_px):
            continue
        if roi is None and (cx < margin or cy < margin or cx > iw - margin or cy > ih - margin):
            continue
        peak = float(wts.max())
        snr = peak / float(snr_map[int(round(cy)) % ih, int(round(cx)) % iw])
        col = img[sl][m].reshape(-1, 3).astype(np.float32).mean(axis=0)
        mx, mn = float(col.max()), float(col.min())
        sat = (mx - mn) / mx if mx > 1 else 0.0
        if cfg.white_only and sat > cfg.max_saturation:
            # Relative test on the light the blob ADDS to the sky behind it.
            # A faint white object over deep-blue sky (2800 K astro WB) still
            # averages blue, so judging the blob's total colour rejects it.
            # Instead subtract the local sky: a white/grey object adds light in
            # every channel, roughly neutral or at least less saturated than
            # the sky itself. Chroma compression blips add to one channel and
            # take from another, and fail.
            pad = max(4, bw, bh)
            ry0, ry1 = max(0, by - pad), min(ih, by + bh + pad)
            rx0, rx1 = max(0, bx - pad), min(iw, bx + bw + pad)
            ring = img[ry0:ry1, rx0:rx1].reshape(-1, 3).astype(np.float32)
            rmask = (labels[ry0:ry1, rx0:rx1] != i).ravel()
            sky = ring[rmask].mean(axis=0) if rmask.any() else col
            smx, smn = float(sky.max()), float(sky.min())
            sky_sat = (smx - smn) / smx if smx > 1 else 0.0
            # (a) whole-blob colour clearly less saturated than the sky
            ok_white = sat <= sky_sat - cfg.sky_sat_margin
            if not ok_white:
                # (b) the added light is white-ish. Channels already clipped in
                # the sky cannot rise, so judge only the unclipped ones.
                live = sky < 245.0
                if int(live.sum()) >= 2:
                    pk = img[sl][m].reshape(-1, 3).astype(np.float32)
                    pk = pk[np.argsort(-pk.min(axis=1))[:max(1, len(pk) // 3)]].mean(axis=0)
                    delta = (pk - sky)[live]
                    skyl = sky[live]
                    dmx, dmn = float(delta.max()), float(delta.min())
                    if dmx > 1.0 and dmn >= -0.25 * dmx:
                        dsat = (dmx - dmn) / dmx
                        lmx = float(skyl.max())
                        sky_sat_l = (lmx - float(skyl.min())) / lmx if lmx > 1 else 0.0
                        ok_white = (dsat <= cfg.max_saturation
                                    or dsat <= sky_sat_l - cfg.sky_sat_margin)
            if not ok_white:
                continue
        out.append(Blob(fx, fy, area, peak, snr, sat,
                        int(bw / scale), int(bh / scale)))
    if cfg.detect_dark:
        out += _dark_blobs(img, b, g, r, kernel, k, lw, cfg, scale, x0, y0, W, H, roi)
    out.sort(key=lambda bl: -bl.snr)
    return out[:cfg.max_blobs]


def _dark_blobs(img, b, g, r, kernel, k, lw, cfg, scale, x0, y0, W, H, roi) -> list:
    """Dark silhouettes: black-hat of luminance, limited to how far each pixel
    is below the local sky median. SNR against texture in a ring (see the
    bright path), threshold on the same ring, depth >= dark_min_depth."""
    lum = cv2.addWeighted(cv2.addWeighted(b, 0.5, g, 0.5, 0), 0.67, r, 0.33, 0)
    d = cv2.morphologyEx(lum, cv2.MORPH_BLACKHAT, kernel).astype(np.float32)
    ih, iw = lum.shape
    q = 4 if min(ih, iw) >= 64 else 1
    sm = cv2.resize(lum, (max(1, iw // q), max(1, ih // q)), interpolation=cv2.INTER_AREA)
    mk = max(3, min(15, (min(sm.shape) // 2) | 1))
    bg = cv2.resize(cv2.medianBlur(sm, mk), (iw, ih), interpolation=cv2.INTER_LINEAR)
    d = np.minimum(d, np.clip(bg.astype(np.float32) - lum.astype(np.float32), 0, None))
    d = cv2.GaussianBlur(d, (3, 3), 0)
    sigma = _robust_sigma(d)
    d2 = d * d
    s_out = cv2.boxFilter(d2, -1, (lw, lw), normalize=False)
    ki = min(k, lw - 2)
    s_in = cv2.boxFilter(d2, -1, (ki, ki), normalize=False)
    ring = np.sqrt(np.maximum(s_out - s_in, 0.0) / float(lw * lw - ki * ki))
    smap = np.maximum(sigma, cfg.local_weight * ring)
    mask = (d > np.maximum(cfg.k_sigma * smap, cfg.dark_min_depth)).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    margin = cfg.edge_margin_px * scale
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area < cfg.min_area or area > cfg.max_area:
            continue
        bx, by, bw, bh = (int(stats[i, j]) for j in (0, 1, 2, 3))
        sl = (slice(by, by + bh), slice(bx, bx + bw))
        m = labels[sl] == i
        wts = d[sl][m]
        ys, xs = np.nonzero(m)
        tot = float(wts.sum()) or 1.0
        cx = bx + float((xs * wts).sum()) / tot
        cy = by + float((ys * wts).sum()) / tot
        fx, fy = x0 + cx / scale, y0 + cy / scale
        if (fx < cfg.edge_margin_px or fy < cfg.edge_margin_px
                or fx > W - cfg.edge_margin_px or fy > H - cfg.edge_margin_px):
            continue
        if roi is None and (cx < margin or cy < margin or cx > iw - margin or cy > ih - margin):
            continue
        peak = float(wts.max())
        snr = peak / float(smap[int(round(cy)) % ih, int(round(cx)) % iw])
        out.append(Blob(fx, fy, area, peak, snr, 0.0, int(bw / scale), int(bh / scale), dark=True))
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Watch-mode association (mount stationary)
# ══════════════════════════════════════════════════════════════════════════════

def background_comotion(ga, xa, ya, gb, xb, yb, vdir=None, half=96, core=12, band=14):
    """Motion of the background relative to a candidate between two half-scale
    grey frames (coordinates in full-resolution px). The candidate (a soft core)
    and a strip along its direction of travel (a contrail) are masked out.
    Returns (relative shift in full-res px, peak response, texture) or None."""
    s = 0.5
    h = int(half * s)
    def patch(g, x, y):
        H, W = g.shape[:2]
        x0, y0 = int(round(x * s)) - h, int(round(y * s)) - h
        if x0 < 0 or y0 < 0 or x0 + 2 * h > W or y0 + 2 * h > H:
            return None
        p = g[y0:y0 + 2 * h, x0:x0 + 2 * h]
        return p - cv2.GaussianBlur(p, (0, 0), 6)
    pa, pb = patch(ga, xa, ya), patch(gb, xb, yb)
    if pa is None or pb is None:
        return None
    n = pa.shape[0]
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float32) - (n - 1) / 2
    m = 1 - np.exp(-(xx ** 2 + yy ** 2) / (2 * (core * s) ** 2))
    if vdir is not None:
        ux, uy = vdir
        m *= 1 - np.exp(-((-uy * xx + ux * yy) ** 2) / (2 * (band * s) ** 2))
    m = m.astype(np.float32)
    hw = cv2.createHanningWindow((n, n), cv2.CV_32F)
    w = hw * m
    tex = float(math.sqrt(float(np.sum((pa * w) ** 2)) / max(float(np.sum(w ** 2)), 1e-6)))
    (dx, dy), resp = cv2.phaseCorrelate(pa * m, pb * m, hw)
    return math.hypot(dx, dy) / s, float(resp), tex


def object_centroid(frame, x, y, half=150, k=5.0, min_c=10.0, close_px=9, min_extent=24):
    """Centre of the whole object around a tracked point (full-frame px), as
    (cx, cy, w, h), or None if it is small (the point already is the object)
    or not separable from its surroundings within the window."""
    H, W = frame.shape[:2]
    x0, y0 = int(max(0, x - half)), int(max(0, y - half))
    x1, y1 = int(min(W, x + half)), int(min(H, y + half))
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None
    crop = cv2.blur(frame[y0:y1, x0:x1].astype(np.float32), (3, 3))
    bg = cv2.blur(crop, (61, 61))
    diff = np.abs(crop - bg).max(axis=2)
    bd = 6
    bdiff = np.concatenate([diff[:bd].ravel(), diff[-bd:].ravel(),
                            diff[:, :bd].ravel(), diff[:, -bd:].ravel()])
    med = float(np.median(bdiff))
    sig = max(1.4826 * float(np.median(np.abs(bdiff - med))), 0.5)
    m = (diff > max(med + k * sig, min_c)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE,
                         cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close_px, close_px)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    px, py = int(round(x - x0)), int(round(y - y0))
    win = lab[max(0, py - 6):py + 7, max(0, px - 6):px + 7]
    ids = [i for i in np.unique(win) if i > 0]
    if not ids:
        return None
    i = max(ids, key=lambda j: st[j, cv2.CC_STAT_AREA])
    bx, by, bw, bh = (int(v) for v in st[i][:4])
    if bx <= 1 or by <= 1 or bx + bw >= lab.shape[1] - 1 or by + bh >= lab.shape[0] - 1:
        return None
    if max(bw, bh) < min_extent:
        return None
    ys, xs = np.nonzero(lab == i)
    w = diff[ys, xs]
    tw = float(w.sum()) or 1.0
    return (x0 + float((xs * w).sum()) / tw, y0 + float((ys * w).sum()) / tw, bw, bh)


@dataclass
class Tentative:
    tid: int
    hist: list = field(default_factory=list)     # [(t, x, y, snr)]
    frames: deque = field(default_factory=lambda: deque(maxlen=16))  # 1 hit / 0 miss
    misses: int = 0

    def predict(self, t: float) -> tuple:
        t1, x1, y1, _ = self.hist[-1]
        if len(self.hist) >= 2:
            t0, x0, y0, _ = self.hist[-2]
            dt = max(t1 - t0, 1e-3)
            vx, vy = (x1 - x0) / dt, (y1 - y0) / dt
            return x1 + vx * (t - t1), y1 + vy * (t - t1), math.hypot(vx, vy)
        return x1, y1, 0.0


class WatchAssociator:
    def __init__(self, cfg: TrackerConfig):
        self.cfg = cfg
        self.tents: list = []
        self._next = 1

    def reset(self) -> None:
        self.tents.clear()

    @staticmethod
    def path_residual_px(h: list) -> float:
        """RMS distance of the hits from a constant-velocity (straight-line,
        steady-speed) fit through them. Real objects move smoothly; chains of
        noise blips stitched together by the gate zig-zag."""
        if len(h) < 3:
            return 0.0
        t = np.array([s[0] for s in h], dtype=float)
        t = t - t.mean()
        A = np.vstack([t, np.ones_like(t)]).T
        res = 0.0
        for k in (1, 2):
            v = np.array([s[k] for s in h], dtype=float)
            coef, *_ = np.linalg.lstsq(A, v, rcond=None)
            res += float(((A @ coef - v) ** 2).sum())
        return math.sqrt(res / len(h))

    @staticmethod
    def fitted_rate_px(h: list) -> float:
        """Speed (px/s) of a least-squares constant-velocity fit to the hits."""
        if len(h) < 2:
            return 0.0
        t = np.array([s[0] for s in h], dtype=float)
        if t[-1] - t[0] <= 0:
            return 0.0
        vx = float(np.polyfit(t - t[0], [s[1] for s in h], 1)[0])
        vy = float(np.polyfit(t - t[0], [s[2] for s in h], 1)[0])
        return math.hypot(vx, vy)

    def update(self, blobs: list, t: float, deg_per_px: float, frame_dt: float,
               frame_w: int = 0, frame_h: int = 0):
        """Associate this frame's blobs; return a confirmed Tentative or None."""
        cfg = self.cfg
        nb = len(blobs)
        free = np.ones(nb, dtype=bool)
        if nb:
            bx = np.fromiter((bl.x for bl in blobs), float, nb)
            by = np.fromiter((bl.y for bl in blobs), float, nb)
        for tn in sorted(self.tents, key=lambda q: -len(q.hist)):
            px, py, spd = tn.predict(t)
            if len(tn.hist) < 2:
                spd = cfg.acquire_max_rate_dps / deg_per_px   # unknown yet: allow max
            gate = max(cfg.assoc_gate_px, spd * frame_dt * 1.5)
            best = None
            if nb and free.any():
                d = np.hypot(bx - px, by - py)
                d[~free] = np.inf
                k = int(np.argmin(d))
                if d[k] < gate:
                    best = k
            if best is None:
                tn.misses += 1
                tn.frames.append(0)
            else:
                free[best] = False
                bl = blobs[best]
                tn.hist.append((t, bl.x, bl.y, bl.snr))
                if len(tn.hist) > 120:          # a star is followed for hours
                    del tn.hist[:-90]
                tn.misses = 0
                tn.frames.append(1)
        self.tents = [tn for tn in self.tents if tn.misses <= cfg.max_tentative_misses]
        new = [j for j in range(nb) if free[j]]        # blobs are strongest-first
        room = cfg.max_tentatives - len(self.tents)
        if len(new) > room:
            # Full: evict one-frame candidates that have already missed (noise
            # that did not repeat), oldest first, rather than ignoring new blobs.
            stale = sorted((tn for tn in self.tents if len(tn.hist) == 1 and tn.misses > 0),
                           key=lambda q: -q.misses)
            drop = {id(tn) for tn in stale[:len(new) - room]}
            if drop:
                self.tents = [tn for tn in self.tents if id(tn) not in drop]
            room = cfg.max_tentatives - len(self.tents)
        for j in new[:max(0, room)]:
            bl = blobs[j]
            tn = Tentative(self._next)
            self._next += 1
            tn.hist.append((t, bl.x, bl.y, bl.snr))
            tn.frames.append(1)
            self.tents.append(tn)

        best = None
        for tn in self.tents:
            recent = list(tn.frames)[-cfg.confirm_window:]
            if sum(recent) < cfg.confirm_hits:
                continue
            h = tn.hist[-cfg.confirm_window:]
            dist = math.hypot(h[-1][1] - h[0][1], h[-1][2] - h[0][2])
            dt = max(h[-1][0] - h[0][0], 1e-3)
            rate = dist * deg_per_px / dt
            if dist < cfg.min_move_px or rate < cfg.min_rate_dps or rate > cfg.max_obj_rate_dps:
                continue
            if rate < cfg.slow_confirm_dps:
                # Slow mover: could be a star with jitter. Fit its whole recent
                # history (up to 1.5x slow_confirm_s) and require real motion.
                lh = [s for s in tn.hist if s[0] >= t - 1.5 * cfg.slow_confirm_s]
                if lh[-1][0] - lh[0][0] < cfg.slow_confirm_s:
                    continue
                if self.fitted_rate_px(lh) * deg_per_px < cfg.stationary_rate_dps:
                    continue
            fast = rate >= cfg.fast_confirm_dps
            if sum(s[3] for s in h) / len(h) < (cfg.fast_min_snr if fast else cfg.confirm_min_snr):
                continue
            if min(s[3] for s in h) < (cfg.fast_hit_min_snr if fast else cfg.confirm_hit_min_snr):
                continue
            if self.path_residual_px(h) > cfg.confirm_max_resid_px:
                continue
            if frame_w and cfg.confirm_edge_frac > 0:
                em = cfg.confirm_edge_frac * frame_w
                lx, ly = h[-1][1], h[-1][2]
                if lx < em or ly < em or lx > frame_w - em or ly > frame_h - em:
                    continue
            score = sum(s[3] for s in h)
            if best is None or score > best[0]:
                best = (score, tn)
        return best[1] if best else None


# ══════════════════════════════════════════════════════════════════════════════
# Mount command history (commanded position integral)
# ══════════════════════════════════════════════════════════════════════════════

class CommandIntegrator:
    """Piecewise-constant commanded axis rates (joystick-deg/s, right/up),
    integrated to a commanded mount position. pos(t) works for any t in the
    retained history — that is what lets a frame captured `latency` ago be
    placed against where the mount was commanded to be at that moment."""

    def __init__(self, t0: Optional[float] = None, keep_s: float = 30.0):
        t0 = time.monotonic() if t0 is None else t0
        self._seg = deque([(t0, 0.0, 0.0, 0.0, 0.0)])   # (t, px, py, vx, vy)
        self.keep_s = keep_s

    def set_rate(self, t: float, vx: float, vy: float) -> None:
        px, py = self.pos(t)
        self._seg.append((t, px, py, vx, vy))
        while len(self._seg) > 2 and self._seg[1][0] < t - self.keep_s:
            self._seg.popleft()

    def rate(self, t: Optional[float] = None) -> tuple:
        if t is None:
            s = self._seg[-1]
            return s[3], s[4]
        for s in reversed(self._seg):
            if s[0] <= t:
                return s[3], s[4]
        return 0.0, 0.0

    def pos(self, t: float) -> tuple:
        seg = self._seg[0]
        for s in reversed(self._seg):
            if s[0] <= t:
                seg = s
                break
        t0, px, py, vx, vy = seg
        dt = max(0.0, t - t0)
        return px + vx * dt, py + vy * dt


# ══════════════════════════════════════════════════════════════════════════════
# Kalman filter (constant velocity, 2-D, in mount degrees)
# ══════════════════════════════════════════════════════════════════════════════

class KalmanCV:
    def __init__(self, x, y, vx, vy, t, pos_var, vel_var, accel_sd, meas_sd):
        self.x = np.array([x, y, vx, vy], dtype=float)
        self.P = np.diag([pos_var, pos_var, vel_var, vel_var]).astype(float)
        self.t = t
        self.q = accel_sd ** 2
        self.r = meas_sd ** 2

    def predict(self, t: float) -> None:
        dt = t - self.t
        if dt <= 0:
            return
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        G = np.array([[0.5 * dt * dt, 0], [0, 0.5 * dt * dt], [dt, 0], [0, dt]])
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + G @ G.T * self.q
        self.t = t

    def update(self, zx: float, zy: float) -> float:
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        y = np.array([zx, zy]) - H @ self.x
        Sm = H @ self.P @ H.T + np.eye(2) * self.r
        K = self.P @ H.T @ np.linalg.inv(Sm)
        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ H) @ self.P
        return float(math.sqrt(y @ np.linalg.inv(Sm) @ y))

    def mahalanobis(self, zx: float, zy: float) -> float:
        H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
        y = np.array([zx, zy]) - H @ self.x
        Sm = H @ self.P @ H.T + np.eye(2) * self.r
        return float(math.sqrt(y @ np.linalg.inv(Sm) @ y))

    def at(self, t: float) -> tuple:
        dt = t - self.t
        return (self.x[0] + self.x[2] * dt, self.x[1] + self.x[3] * dt,
                self.x[2], self.x[3])


# ══════════════════════════════════════════════════════════════════════════════
# Engine (state machine)
# ══════════════════════════════════════════════════════════════════════════════

IDLE, WATCH, TRACK, LOST = "IDLE", "WATCH", "TRACK", "LOST"


@dataclass
class MountCommand:
    kind: str                 # "rate" | "stop"
    angle: float = 0.0        # joystick angle, deg
    vector: float = 0.0       # 0..1
    rate_r: float = 0.0       # resulting axis rates, joystick-deg/s
    rate_u: float = 0.0


@dataclass
class FrameResult:
    state: str
    t: float
    blobs: list
    target_px: Optional[tuple] = None        # measured target position (full px)
    pred_px: Optional[tuple] = None          # predicted target position
    search_roi: Optional[tuple] = None
    target_rate_dps: float = 0.0
    err_deg: float = 0.0
    snr: float = 0.0
    command: Optional[MountCommand] = None
    event: Optional[str] = None              # "lock" | "lost" | None
    track_id: int = 0
    frames_tracked: int = 0
    measured: bool = False


class SkyTrackEngine:
    """Feed frames with process(frame, t_recv). The engine never talks to the
    Dwarf directly; every FrameResult may carry a MountCommand that the host
    must send (and must report back via the integrator — done here, since the
    engine assumes every command it emits is sent at `now`)."""

    def __init__(self, cfg: TrackerConfig, *,
                 clock: Callable[[], float] = time.monotonic,
                 get_slant: Optional[Callable[[], Optional[float]]] = None,
                 move_tracking: bool = True):
        self.cfg = cfg
        self.clock = clock
        self.get_slant = get_slant
        self.move_tracking = move_tracking     # False = track in image only (offline)
        self.state = IDLE
        self.assoc = WatchAssociator(cfg)
        self.integ = CommandIntegrator(clock())
        self.kf: Optional[KalmanCV] = None
        self._last_meas_t = 0.0
        self._last_cmd: Optional[MountCommand] = None
        self._last_cmd_t = 0.0
        self._last_frame_t: Optional[float] = None
        self._frame_dt = 1 / 15.0
        self._track_n = 0
        self._frames_tracked = 0
        self._lock_t = 0.0
        self._snr = 0.0
        self._qual: deque = deque()     # (t, measured) over quality_window_s
        self._meas: deque = deque()     # (t, zx, zy) mount-space hits, stationary test
        self._stars: list = []          # (t, zx, zy) where stationary tracks ended
        self._innov: deque = deque(maxlen=30)   # px distance of accepted measurements
        self._areas: deque = deque(maxlen=30)
        self._dark: deque = deque(maxlen=30)
        self._fast_t0: Optional[float] = None
        self._moved = False
        self._clutter_t = -1e9
        self.occluded = False
        self.rej = {}
        self._gbuf: deque = deque()     # (t, half-scale grey) in WATCH
        self._tbuf: deque = deque()     # (t, grey, x, y) in TRACK (slow tracks)
        self._obj_off = None              # whole-object centre minus detected spot (px)
        self._obj_t = -1e9
        self._bg_check_t = -1e9
        self._bg_hits = 0
        self.bg_vetoes = 0
        self.end_reason = ""
        self._ix = self._iy = 0.0
        self._i_t = 0.0

    # ── geometry helpers ──
    def _S(self, W: int) -> np.ndarray:
        S = self.cfg.S_matrix(W).copy()
        if self.get_slant is not None and self.cfg.calib_alt_deg is not None:
            alt = self.get_slant()
            if alt is not None:
                c0 = max(math.cos(math.radians(min(abs(self.cfg.calib_alt_deg), 80.0))), 0.17)
                c1 = max(math.cos(math.radians(min(abs(alt), 80.0))), 0.17)
                S[:, 0] *= c1 / c0
        return S

    def deg_per_px(self, W: int) -> float:
        S = self.cfg.S_matrix(W)
        return 1.0 / max(1e-9, float(np.sqrt(abs(np.linalg.det(S)))))

    def sky_deg_per_joy_deg(self) -> float:
        """Sky degrees moved per commanded joystick-degree: measured px per
        joystick-degree (calibration S) over px per sky degree (from the tele
        FOV). 1.0 when uncalibrated (S defaults to the FOV value)."""
        cfg = self.cfg
        S = cfg.S_matrix(cfg.ref_width)
        px_per_joy = float(np.sqrt(abs(np.linalg.det(S))))
        px_per_sky = cfg.ref_width / cfg.hfov_deg
        return px_per_joy / px_per_sky if px_per_sky > 0 else 1.0

    # ── lifecycle ──
    def arm(self) -> None:
        self.state = WATCH
        self.assoc.reset()
        self.kf = None
        self.integ = CommandIntegrator(self.clock())
        self._last_cmd = None

    def disarm(self) -> Optional[MountCommand]:
        was_moving = self._last_cmd is not None and self._last_cmd.kind == "rate"
        self._stars = []        # star memory is relative to this watch spot; re-arming
                                # after a lost track returns there, a new ARM may not
        self.state = IDLE
        self.kf = None
        self._last_cmd = None
        return MountCommand("stop") if was_moving else None

    # ── main entry ──
    def process(self, frame: np.ndarray, t_recv: float) -> FrameResult:
        H, W = frame.shape[:2]
        if self._last_frame_t is not None:
            dt = t_recv - self._last_frame_t
            if 0 < dt < 1.0:
                self._frame_dt = 0.8 * self._frame_dt + 0.2 * dt
        self._last_frame_t = t_recv

        if self.state == IDLE:
            return FrameResult(IDLE, t_recv, [])
        if self.state == WATCH:
            return self._watch(frame, t_recv, W, H)
        if self.state == LOST:
            return FrameResult(LOST, t_recv, [])
        return self._track(frame, t_recv, W, H)

    # ── WATCH ──
    def _watch(self, frame, t, W, H) -> FrameResult:
        if self.cfg.bg_veto:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
            self._gbuf.append((t, g))
            while self._gbuf and t - self._gbuf[0][0] > self.cfg.bg_buffer_s:
                self._gbuf.popleft()
        blobs = detect_white_blobs(frame, self.cfg)
        dpp = self.deg_per_px(W)
        conf = self.assoc.update(blobs, t, dpp, self._frame_dt, W, H)
        res = FrameResult(WATCH, t, blobs)
        if conf is None:
            return res
        # Initialise the filter from the confirmed history. Mount is still, so
        # mount-space position = A·(p − c) with A = −S⁻¹, plus the commanded
        # (constant) mount position at that time.
        S = self._S(W)
        A = -np.linalg.inv(S)
        c = np.array([W / 2.0, H / 2.0])
        t_eff = [h[0] - self.cfg.latency_s for h in conf.hist]
        pts = []
        for (th, xh, yh, _), te in zip(conf.hist, t_eff):
            m = np.array(self.integ.pos(te - self.cfg.mount_lag_s))
            pts.append(m + A @ (np.array([xh, yh]) - c))
        pts = np.array(pts[-self.cfg.confirm_window:])
        ts = np.array(t_eff[-self.cfg.confirm_window:])
        tt = ts - ts[-1]
        vx = float(np.polyfit(tt, pts[:, 0], 1)[0]) if len(tt) > 1 else 0.0
        vy = float(np.polyfit(tt, pts[:, 1], 1)[0]) if len(tt) > 1 else 0.0
        cfg = self.cfg
        if math.hypot(vx, vy) < cfg.slow_confirm_dps and self._near_star(t, pts[-1]):
            self.assoc.tents = [tn for tn in self.assoc.tents if tn is not conf]
            return res
        if cfg.bg_veto:
            v = self._moves_with_background(conf)
            if v == "defer":
                return res          # textured sky: keep watching it until 1 s of history
            if v:
                self.bg_vetoes += 1
                self.assoc.tents = [tn for tn in self.assoc.tents if tn is not conf]
                return res
        meas_sd = self.cfg.kf_meas_px * dpp
        self.kf = KalmanCV(pts[-1, 0], pts[-1, 1], vx, vy, ts[-1],
                           pos_var=meas_sd ** 2, vel_var=(0.05) ** 2,
                           accel_sd=self.cfg.kf_accel_dps2, meas_sd=meas_sd)
        self.state = TRACK
        self._ix = self._iy = 0.0
        self._i_t = 0.0
        self._track_n += 1
        self._frames_tracked = len(conf.hist)
        self._last_meas_t = t
        self._lock_t = t
        self._qual = deque()
        self._meas = deque((float(te), float(p[0]), float(p[1])) for te, p in zip(ts, pts))
        self._innov.clear(); self._areas.clear(); self._dark.clear()
        self._fast_t0 = None
        self._moved = False
        self._clutter_t = -1e9
        self.occluded = False
        self.rej = {}
        self._tbuf = deque(); self._obj_off = None; self._obj_t = -1e9; self._bg_check_t = -1e9; self._bg_hits = 0
        self.end_reason = ""
        res.state = TRACK
        res.event = "lock"
        res.track_id = self._track_n
        res.target_px = (conf.hist[-1][1], conf.hist[-1][2])
        res.measured = True
        res.snr = conf.hist[-1][3]
        self._snr = res.snr
        res.command = self._servo(t, W)
        return res

    # ── TRACK / LOST ──
    def _track(self, frame, t, W, H) -> FrameResult:
        cfg = self.cfg
        kf = self.kf
        S = self._S(W)
        A = -np.linalg.inv(S)
        c = np.array([W / 2.0, H / 2.0])
        t_eff = t - cfg.latency_s
        kf.predict(t_eff)
        m_eff = np.array(self.integ.pos(t_eff - cfg.mount_lag_s))
        tgt = kf.x[:2]
        pred_px = c - S @ (tgt - m_eff)
        # The filter follows the object's centre; the point detector finds a
        # spot on it. Search around where that spot should be.
        pred_obj = pred_px
        off = None
        if cfg.obj_centroid and self._obj_off is not None and t - self._obj_t <= cfg.obj_hold_s:
            off = self._obj_off
            pred_px = pred_px - np.array(off)
        # Gate grows while coasting.
        coast = t - self._last_meas_t
        dpp = self.deg_per_px(W)
        grow = 1.0 + 1.0 * min(coast / max(cfg.coast_s, 1e-3), 1.0)
        r = cfg.search_radius_px * grow * (W / float(min(W, cfg.analysis_max_width)))
        roi = (pred_px[0] - r, pred_px[1] - r, pred_px[0] + r, pred_px[1] + r)
        tcfg = replace(cfg, k_sigma=cfg.track_k_sigma, min_contrast=cfg.track_min_contrast,
                       max_area=max(cfg.max_area, cfg.track_max_area),
                       )
        blobs = detect_white_blobs(frame, tcfg, roi=roi)
        strong = [bl for bl in blobs if bl.snr >= cfg.track_min_snr
                  and math.hypot(bl.x - pred_px[0], bl.y - pred_px[1]) <= r]
        cluttered = len(strong) >= cfg.clutter_n
        if cluttered:
            self._clutter_t = t
        # Adaptive jump limit: once established, a measurement may only lie as
        # far from the prediction as the track's own recent corrections
        # justify (tighter in clutter), growing while coasting.
        crowded = len(strong) >= cfg.consist_n
        lim = None
        if crowded and len(self._innov) >= cfg.adapt_after:
            med = float(np.median(self._innov))
            k = cfg.clutter_k if cluttered else cfg.adapt_k
            lim = max(cfg.adapt_min_px, k * med + cfg.adapt_min_px) * (1.0 + 2.0 * coast / max(cfg.coast_s, 1e-3))
        med_area = float(np.median(self._areas)) if crowded and len(self._areas) >= cfg.adapt_after else None
        dark_maj = None
        if crowded and len(self._dark) >= cfg.adapt_after:
            fd = sum(self._dark) / len(self._dark)
            dark_maj = True if fd >= 0.8 else False if fd <= 0.2 else None
        best = None
        for bl in blobs:
            # Live test 8 Dec 2026: with a wide gate and no strength/consistency
            # test, compression blotches at SNR 6-8 kept a dead track alive for
            # 40 s and walked the mount 26 deg. Both tests below are required.
            if bl.snr < cfg.track_min_snr:
                continue
            d = math.hypot(bl.x - pred_px[0], bl.y - pred_px[1])
            if d > r:
                continue
            zc = m_eff + A @ (np.array([bl.x, bl.y]) - c)
            if (d > cfg.gate_floor_frac * W and
                    kf.mahalanobis(float(zc[0]), float(zc[1])) > cfg.gate_sigma):
                continue
            if lim is not None and d > lim:
                self.rej['jump'] = self.rej.get('jump', 0) + 1
                continue
            if med_area is not None and (bl.area > cfg.area_ratio_max * med_area + 6
                                         or bl.area * cfg.area_ratio_max + 6 < med_area):
                self.rej['area'] = self.rej.get('area', 0) + 1
                continue
            if dark_maj is not None and bl.dark != dark_maj and d > cfg.polarity_px:
                self.rej['polarity'] = self.rej.get('polarity', 0) + 1
                continue
            score = bl.snr / (1.0 + d / (0.35 * r))
            if best is None or score > best[0]:
                best = (score, bl, d)
        aim = None
        if best is not None:
            bl0 = best[1]
            aim = (bl0.x, bl0.y)
            if cfg.obj_centroid:
                oc = object_centroid(frame, bl0.x, bl0.y, half=cfg.obj_half_px,
                                     min_extent=cfg.obj_min_extent_px)
                if oc is not None:
                    self._obj_off = (oc[0] - bl0.x, oc[1] - bl0.y)
                    self._obj_t = t
                    aim = (oc[0], oc[1])
                elif off is not None:
                    aim = (bl0.x + off[0], bl0.y + off[1])
        res = FrameResult(self.state, t, blobs, pred_px=tuple(pred_obj), search_roi=roi,
                          track_id=self._track_n)
        bgfeat = False
        if cfg.bg_veto and cfg.bg_track_hits > 0 and not self._moved:
            g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA).astype(np.float32)
            if best is not None:
                self._tbuf.append((t, g, best[1].x, best[1].y))
            while self._tbuf and t - self._tbuf[0][0] > cfg.bg_track_span_s + 0.5:
                self._tbuf.popleft()
            if (best is not None and t - self._bg_check_t >= 0.5 and self._tbuf
                    and t - self._tbuf[0][0] >= cfg.bg_track_span_s):
                self._bg_check_t = t
                ta, ga, xa, ya = self._tbuf[0]
                xb, yb = best[1].x, best[1].y
                L = math.hypot(xb - xa, yb - ya)
                r_ = background_comotion(ga, xa, ya, g, xb, yb,
                                         ((xb - xa) / L, (yb - ya) / L) if L > 3 else None)
                hit = (r_ is not None and r_[2] >= cfg.bg_min_texture and r_[1] >= cfg.bg_min_resp
                       and r_[0] <= max(cfg.bg_rel_px, cfg.bg_rel_frac * L))
                self._bg_hits = self._bg_hits + 1 if hit else 0
                bgfeat = self._bg_hits >= cfg.bg_track_hits
        # Track quality: fraction of recent frames with a measurement.
        self._qual.append((t, best is not None))
        while self._qual and t - self._qual[0][0] > cfg.quality_window_s:
            self._qual.popleft()
        weak = False
        recent_clutter = t - self._clutter_t <= cfg.quality_window_s
        self.occluded = recent_clutter and best is None
        if t - self._lock_t > cfg.quality_window_s and self._qual and not recent_clutter:
            frac = sum(1 for _, m in self._qual if m) / len(self._qual)
            weak = frac < cfg.min_measured_frac
        far = False
        if self.move_tracking and cfg.max_excursion_deg and cfg.max_excursion_deg > 0:
            mx0, my0 = self.integ.pos(self.clock())
            # integ.pos is in commanded "joystick degrees". Convert to sky
            # degrees with the calibration: S gives px per joystick-degree,
            # the FOV gives px per sky degree (Dwarf 3 tele: 1 joystick-degree
            # ~ 0.8 sky degrees), so the limit is in real degrees.
            far = math.hypot(mx0, my0) * self.sky_deg_per_joy_deg() > cfg.max_excursion_deg
        if best is not None:
            zb = m_eff + A @ (np.array(aim) - c)
            self._meas.append((t_eff, float(zb[0]), float(zb[1])))
        while self._meas and t_eff - self._meas[0][0] > cfg.stationary_window_s:
            self._meas.popleft()
        spd = float(math.hypot(kf.x[2], kf.x[3])) * self.sky_deg_per_joy_deg()
        if spd > cfg.moved_dps:
            if self._fast_t0 is None:
                self._fast_t0 = t
            elif t - self._fast_t0 >= cfg.moved_s:
                self._moved = True
        else:
            self._fast_t0 = None
        still = False
        if (cfg.stationary_rate_dps > 0 and not self._moved
                and t - self._lock_t >= cfg.stationary_window_s
                and len(self._meas) >= 10
                and self._meas[-1][0] - self._meas[0][0] >= 0.6 * cfg.stationary_window_s):
            mt = np.array([q[0] for q in self._meas])
            mt -= mt[0]
            vx = float(np.polyfit(mt, [q[1] for q in self._meas], 1)[0])
            vy = float(np.polyfit(mt, [q[2] for q in self._meas], 1)[0])
            still = math.hypot(vx, vy) < cfg.stationary_rate_dps
        if weak or far or still or bgfeat:
            self.end_reason = ("travel limit" if far else
                               "stationary (star)" if still else
                               "moves with background (cloud)" if bgfeat else "weak track")
            if still and not far:
                self._stars.append((t, float(kf.x[0]), float(kf.x[1])))
            self.state = LOST
            res.state = LOST
            res.event = "lost"
            res.frames_tracked = self._frames_tracked
            res.command = self.disarm_motion()
            return res
        if best is not None:
            bl = best[1]
            z = m_eff + A @ (np.array(aim) - c)
            kf.update(float(z[0]), float(z[1]))
            self._innov.append(best[2])
            self._areas.append(bl.area)
            self._dark.append(bl.dark)
            self._last_meas_t = t
            self._frames_tracked += 1
            self._snr = bl.snr
            self.state = TRACK
            res.target_px = aim
            res.measured = True
            res.snr = bl.snr
        else:
            limit = cfg.occlusion_coast_s if recent_clutter else cfg.coast_s
            if coast > limit:
                self.end_reason = "occluded" if recent_clutter else "target lost"
                self.state = LOST
                res.state = LOST
                res.event = "lost"
                res.frames_tracked = self._frames_tracked
                res.command = self.disarm_motion()
                return res
            self.state = TRACK
        res.state = self.state
        res.frames_tracked = self._frames_tracked
        res.target_rate_dps = float(math.hypot(kf.x[2], kf.x[3]))
        res.command = self._servo(t, W)
        now = self.clock()
        tx, ty, _, _ = kf.at(now)
        mx, my = self.integ.pos(now - cfg.mount_lag_s)
        res.err_deg = float(math.hypot(tx - mx, ty - my))
        return res

    def _moves_with_background(self, conf) -> bool:
        """True if the textured background around the candidate moved with it
        over its history (a cloud or scenery feature, not an object)."""
        cfg = self.cfg
        if len(self._gbuf) < 2:
            return False
        tb, xb, yb, _ = conf.hist[-1]
        gb = self._gbuf[-1][1]
        if tb - conf.hist[0][0] < cfg.bg_min_span_s:
            r0 = background_comotion(gb, xb, yb, gb, xb, yb)
            if r0 is not None and r0[2] >= cfg.bg_min_texture:
                return "defer"
            return False
        ga = None
        for th, xh, yh, _ in conf.hist:          # oldest buffered history point
            if th >= self._gbuf[0][0]:
                ta, xa, ya = th, xh, yh
                ga = min(self._gbuf, key=lambda q: abs(q[0] - th))[1]
                break
        if ga is None or tb - ta < 0.2:
            return False
        L = math.hypot(xb - xa, yb - ya)
        vdir = ((xb - xa) / L, (yb - ya) / L) if L > 3 else None
        r = background_comotion(ga, xa, ya, gb, xb, yb, vdir)
        if r is None:
            return False
        rel, resp, tex = r
        self.bg_last = (round(rel, 1), round(resp, 2), round(tex, 1), round(L, 1))
        return (tex >= cfg.bg_min_texture and resp >= cfg.bg_min_resp
                and rel <= max(cfg.bg_rel_px, cfg.bg_rel_frac * L))

    def _near_star(self, t: float, p) -> bool:
        cfg = self.cfg
        self._stars = [q for q in self._stars if t - q[0] <= cfg.star_memory_s]
        for ts, sx, sy in self._stars:
            r = min(cfg.star_radius_deg + cfg.star_drift_dps * (t - ts), 0.5)
            if math.hypot(p[0] - sx, p[1] - sy) <= r:
                return True
        return False

    def disarm_motion(self) -> Optional[MountCommand]:
        """Stop the mount (if moving) without leaving the LOST state."""
        cmd = None
        if self._last_cmd is not None and self._last_cmd.kind == "rate":
            cmd = MountCommand("stop")
        self._last_cmd = cmd
        self.integ.set_rate(self.clock(), 0.0, 0.0)
        return cmd

    # ── Servo law ──
    def _servo(self, t_frame: float, W: int) -> Optional[MountCommand]:
        if not self.move_tracking or self.kf is None:
            return None
        cfg = self.cfg
        now = self.clock()
        # Where the target will be once a command sent now takes effect,
        # versus where the commanded mount position will then be.
        tx, ty, tvx, tvy = self.kf.at(now + cfg.mount_lag_s)
        mx, my = self.integ.pos(now)
        ex, ey = tx - mx, ty - my
        err = math.hypot(ex, ey)
        kp = cfg.kp if err > cfg.deadband_deg else 0.0
        dti = min(max(now - self._i_t, 0.0), 0.25) if self._i_t else 0.0
        self._i_t = now
        lim = cfg.integral_limit_dps
        self._ix = max(-lim, min(lim, self._ix + cfg.ki * ex * dti))
        self._iy = max(-lim, min(lim, self._iy + cfg.ki * ey * dti))
        vx = cfg.kff * tvx + kp * ex + self._ix
        vy = cfg.kff * tvy + kp * ey + self._iy
        sp = math.hypot(vx, vy)
        if sp > cfg.max_slew_dps:
            vx, vy = vx * cfg.max_slew_dps / sp, vy * cfg.max_slew_dps / sp
        # slew-rate (acceleration) limit relative to what is being commanded now
        cvx, cvy = self.integ.rate()
        dt = max(now - self._last_cmd_t, 1e-3) if self._last_cmd is not None else self._frame_dt
        dvx, dvy = vx - cvx, vy - cvy
        dv = math.hypot(dvx, dvy)
        lim = cfg.max_accel_dps2 * min(dt, 0.25)
        if dv > lim:
            vx, vy = cvx + dvx * lim / dv, cvy + dvy * lim / dv
        sp = math.hypot(vx, vy)
        vec = sp / cfg.rate_per_vector
        if vec < cfg.min_vector:
            if err <= cfg.deadband_deg or sp < 0.5 * cfg.min_vector * cfg.rate_per_vector:
                if self._last_cmd is not None and self._last_cmd.kind == "rate":
                    self._last_cmd = MountCommand("stop")
                    self._last_cmd_t = now
                    self.integ.set_rate(now, 0.0, 0.0)
                    return self._last_cmd
                return None
            vec = cfg.min_vector
            sp = vec * cfg.rate_per_vector
            n = math.hypot(vx, vy) or 1.0
            vx, vy = vx / n * sp, vy / n * sp
        vec = min(vec, 1.0)
        ang = math.degrees(math.atan2(vy, vx)) % 360.0
        last = self._last_cmd
        if last is not None and last.kind == "rate":
            da = abs((ang - last.angle + 180.0) % 360.0 - 180.0)
            dvf = abs(vec - last.vector) / max(last.vector, 1e-6)
            if da < cfg.resend_angle_deg and dvf < cfg.resend_vector_frac:
                return None
        rr = vec * cfg.rate_per_vector * math.cos(math.radians(ang))
        ru = vec * cfg.rate_per_vector * math.sin(math.radians(ang))
        cmd = MountCommand("rate", ang, vec, rr, ru)
        self._last_cmd = cmd
        self._last_cmd_t = now
        self.integ.set_rate(now, rr, ru)
        return cmd


# ══════════════════════════════════════════════════════════════════════════════
# Calibration helpers (image shift ↔ mount motion)
# ══════════════════════════════════════════════════════════════════════════════

def _prep_for_shift(frame: np.ndarray, width: int = 640) -> tuple:
    H, W = frame.shape[:2]
    s = width / float(W)
    g = cv2.cvtColor(cv2.resize(frame, (width, int(H * s)), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= cv2.GaussianBlur(g, (0, 0), 25)            # flatten sky gradient
    return g, s


def image_shift(ref: np.ndarray, cur: np.ndarray) -> tuple:
    """(dx, dy, response) — how far the scene moved from ref to cur, in
    full-frame px. Phase correlation; needs texture (clouds, landmark, Moon)."""
    a, s = _prep_for_shift(ref)
    b, _ = _prep_for_shift(cur)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return dx / s, dy / s, float(resp)


def solve_S(shift_right_px: tuple, shift_up_px: tuple, deg_right: float, deg_up: float) -> list:
    """Columns of S are scene shift per joystick degree on each axis."""
    return [[shift_right_px[0] / deg_right, shift_up_px[0] / deg_up],
            [shift_right_px[1] / deg_right, shift_up_px[1] / deg_up]]


# ══════════════════════════════════════════════════════════════════════════════
# Overlay (shared by the live panel and the offline replay tool)
# ══════════════════════════════════════════════════════════════════════════════

_COL = {WATCH: (238, 211, 34), TRACK: (94, 197, 34), LOST: (36, 191, 251), IDLE: (148, 163, 184)}


PIP_SRC_FRAC = 0.07     # crop side, as a fraction of frame width (~134 px on 1080p)
PIP_OUT_FRAC = 0.24     # inset side, as a fraction of frame width (~3.4x zoom)


def _draw_pip(out: np.ndarray, clean: np.ndarray, pos, col, s: float) -> None:
    """Picture-in-picture, bottom right: a magnified crop of the clean frame
    around the tracked object (measured position, else the prediction)."""
    if pos is None:
        return
    H, W = clean.shape[:2]
    half = max(8, int(PIP_SRC_FRAC * W / 2))
    side = int(PIP_OUT_FRAC * W)
    if side < 32 or side > min(W, H) - 4:
        return
    x = int(round(min(max(pos[0], half), W - half)))
    y = int(round(min(max(pos[1], half), H - half)))
    crop = clean[y - half:y + half, x - half:x + half]
    if crop.size == 0:
        return
    pip = cv2.resize(crop, (side, side), interpolation=cv2.INTER_NEAREST)
    m = int(10 * s)
    x1, y1 = W - m, H - m
    x0, y0 = x1 - side, y1 - side
    out[y0:y1, x0:x1] = pip
    t = max(1, int(round(s)))
    cv2.rectangle(out, (x0 - 1, y0 - 1), (x1, y1), col, max(1, int(round(1.5 * s))))
    zoom = side / float(2 * half)
    cv2.putText(out, f"x{zoom:.1f}", (x0 + int(6 * s), y1 - int(8 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5 * s, col, t, cv2.LINE_AA)


def draw_overlay(frame: np.ndarray, res: FrameResult, extra: str = "") -> np.ndarray:
    """Draw candidates / reticle / track box / HUD onto a copy of `frame`."""
    out = frame.copy()
    H, W = out.shape[:2]
    s = max(1.0, W / 1280.0)
    lw = max(1, int(round(1.5 * s)))
    col = _COL.get(res.state, (255, 255, 255))
    cx, cy = W // 2, H // 2
    g = int(18 * s)
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(out, (cx + dx * g, cy + dy * g), (cx + dx * 2 * g, cy + dy * 2 * g), col, lw)
    if res.state == WATCH:
        for bl in res.blobs[:15]:
            cv2.circle(out, (int(bl.x), int(bl.y)), int(10 * s), (200, 200, 200), max(1, lw - 1))
    if res.search_roi is not None:
        x0, y0, x1, y1 = (int(v) for v in res.search_roi)
        cv2.rectangle(out, (x0, y0), (x1, y1), (90, 90, 90), max(1, lw - 1))
    if res.pred_px is not None:
        cv2.drawMarker(out, (int(res.pred_px[0]), int(res.pred_px[1])), (180, 180, 180),
                       cv2.MARKER_CROSS, int(12 * s), max(1, lw - 1))
    if res.target_px is not None:
        x, y = int(res.target_px[0]), int(res.target_px[1])
        b = int(16 * s)
        cv2.rectangle(out, (x - b, y - b), (x + b, y + b), col, lw)
        cv2.line(out, (cx, cy), (x, y), col, max(1, lw - 1))
    lines = [f"SKY TRACK  {res.state}"]
    if res.state in (TRACK, LOST):
        lines.append(f"T{res.track_id:03d}  frames {res.frames_tracked}  SNR {res.snr:.1f}")
        lines.append(f"rate {res.target_rate_dps:.2f} deg/s  err {res.err_deg * 3600:.0f}\"")
    elif res.state == WATCH:
        lines.append(f"candidates {len(res.blobs)}")
    if extra:
        lines.append(extra)
    fs = 0.55 * s
    for i, ln in enumerate(lines):
        y = int((22 + 20 * i) * s)
        cv2.putText(out, ln, (int(10 * s), y), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), lw + 2, cv2.LINE_AA)
        cv2.putText(out, ln, (int(10 * s), y), cv2.FONT_HERSHEY_SIMPLEX, fs, col, lw, cv2.LINE_AA)
    if res.state == TRACK:
        _draw_pip(out, frame, res.target_px or res.pred_px, col, s)
    return out


# ══════════════════════════════════════════════════════════════════════════════
# Sun guard (WIDE frame)
# ══════════════════════════════════════════════════════════════════════════════

SUN_GLARE_FRAC = 0.4
# The Sun also brightens the whole sky around it (its aureole) in every
# direction; a sunlit cloud or wall has blue sky, roof or shadow on most sides.
# Median over 12 directions of the sky brightness (mean of B,G,R) just outside
# the blob (2-6 px at 480 px width) and further out (6-15 px). Real Sun, 6 WIDE
# frames 9 Dec 2026: >= 235 and >= 229; sunlit cumulus that was taken for the
# Sun (refused arming, 9 Dec 2026): 174 and 119; small cloud fragment: 224/216.
SUN_AUREOLE_NEAR = 215.0
SUN_AUREOLE_FAR = 222.0     # fraction of the ring around a clipped blob that must be glare
WIDE_HFOV_DEG = 45.0     # Dwarf 3 wide lens, approximate — UNVERIFIED
# The Sun's glare fades with distance from its clipped core. A sunlit white
# wall is a flat plateau: the "blob" is just the part of it over the clip
# level, and the wall around stays as white (12 Dec 2026: white siding at the
# WIDE camera's minimum exposure was taken for the Sun). Median brightness
# (mean of B,G,R, at 480 px width) of everything 6-15 px and 15-30 px outside
# the blob. Real Sun, 26 WIDE frames 9 and 12 Dec 2026: at most 241 and 234.
# Siding, 12 frames: 240-255 and 237-255.
SUN_PLATEAU_MID = 250.0
SUN_PLATEAU_FAR = 235.0


# A strip narrower than the Sun's own disc (0.53 deg = 5.7 px at 480 px, so an
# inscribed radius under 2.6 px) and many times longer than wide is trim, a
# gutter or a distant wall edge, not the Sun (12 Dec 2026: a 5 x 40 px strip
# of a far house). Smallest real Sun seen, peeking over a roof ridge: inscribed
# radius 4.0 px, area 3.2 x its inscribed circle. The strip: 2.2 px and 8 x.
SUN_SLIVER_RIN = 2.6
SUN_SLIVER_FILL = 6.0


def _sun_sliver(blob: np.ndarray) -> bool:
    rin = float(cv2.distanceTransform(blob, cv2.DIST_L2, 5).max())
    if rin <= 0:
        return True
    return rin < SUN_SLIVER_RIN and float(blob.sum()) / (math.pi * rin * rin) > SUN_SLIVER_FILL


def _sun_plateau(small: np.ndarray, blob: np.ndarray) -> bool:
    """True if the surroundings of the clipped blob do not fade (a white wall,
    not the Sun). A band with too few pixels in the frame is not judged."""
    lum = small.astype(np.float32).mean(axis=2)
    dist = cv2.distanceTransform((blob == 0).astype(np.uint8), cv2.DIST_L2, 5)
    for lo, hi, thr in ((6, 15, SUN_PLATEAU_MID), (15, 30, SUN_PLATEAU_FAR)):
        band = (dist > lo) & (dist <= hi)
        if int(band.sum()) > 20 and float(np.median(lum[band])) >= thr:
            return True
    return False


def _sun_aureole(small: np.ndarray, blob: np.ndarray) -> bool:
    """True if the sky is bright all round the clipped blob (see
    SUN_AUREOLE_NEAR/FAR). Directions outside the frame are ignored."""
    lum = small.astype(np.float32).mean(axis=2)
    dist = cv2.distanceTransform((blob == 0).astype(np.uint8), cv2.DIST_L2, 5)
    din = cv2.distanceTransform(blob, cv2.DIST_L2, 5)
    py, px = np.unravel_index(int(np.argmax(din)), din.shape)
    yy, xx = np.mgrid[0:blob.shape[0], 0:blob.shape[1]]
    sec = ((np.arctan2(yy - py, xx - px) + math.pi) / (2 * math.pi) * 12).astype(int) % 12
    for lo, hi, thr in ((2, 6, SUN_AUREOLE_NEAR), (6, 15, SUN_AUREOLE_FAR)):
        band = (dist > lo) & (dist <= hi)
        vals = [float(np.median(lum[band & (sec == k)])) for k in range(12)
                if int((band & (sec == k)).sum()) > 5]
        if len(vals) < 3 or float(np.median(vals)) < thr:
            return False
    return True


def find_sun(frame_bgr: np.ndarray, hfov_deg: float = WIDE_HFOV_DEG, info: "dict | None" = None):
    """Locate the Sun in a WIDE frame: the largest blob of saturated pixels.
    Returns (dx_deg, dy_deg, dist_deg) of the Sun from the frame centre
    (x right, y down, degrees, small-angle), or None if no Sun is visible."""
    H, W = frame_bgr.shape[:2]
    w = 480
    s = w / float(W)
    small = cv2.resize(frame_bgr, (w, max(1, int(H * s))), interpolation=cv2.INTER_AREA)
    # "Clipped in every channel", each channel against its own clip level.
    # White balance scales channels before clipping: under a warm WB setting
    # red tops out near 220 while blue saturates across the whole sky, so a
    # fixed min(R,G,B) >= 245 test never fires (missed the Sun, 8 Dec 2026).
    b, g, r = small[..., 0], small[..., 1], small[..., 2]
    r_clip = float(np.percentile(r, 99.99))
    # Floor 205: the real Sun clips red at >= ~220 even under a warm WB, while
    # pale horizon sky (B,G >= 240) reaches only ~190 in red - with a lower
    # floor that sky was taken for the Sun (false disarm, 8 Dec 2026).
    r_thr = max(205.0, 0.9 * r_clip)
    mask = ((b >= 240) & (g >= 240) & (r >= r_thr)).astype(np.uint8)
    n, _lab, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    # The Sun blows the WIDE out: a clipped core inside a wide near-white glare.
    # Sunlit white walls / gutters also clip, but end at sharp edges against
    # roof, shadow, trees or blue sky (false "Sun 5 deg" that refused arming,
    # 9 Dec 2026). So test the largest qualifying blobs for a glare ring:
    # most of the band just outside the blob must itself be near-white.
    order = 1 + np.argsort(-stats[1:, cv2.CC_STAT_AREA])
    i = None
    for j in order[:5]:
        area = int(stats[j, cv2.CC_STAT_AREA])
        if area < max(12, 0.0004 * mask.size):
            break
        blob = (_lab == j).astype(np.uint8)
        rr = max(4, int(0.5 * math.sqrt(area / math.pi)))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rr + 1, 2 * rr + 1))
        ring = (cv2.dilate(blob, ker) > 0) & (blob == 0)
        if not ring.any():
            continue
        # glare: mean brightness at least 80% of the clip levels (B, G 255;
        # R r_thr). Synthetic Sun discs with falling-off glow: ring 100% glare
        # (also at 2800 K); clipped walls against roof or open sky: 0%.
        glare = (b.astype(np.float32) + g + r) >= 0.8 * (510.0 + r_thr)
        if float(glare[ring].mean()) < SUN_GLARE_FRAC:
            continue
        if not _sun_aureole(small, blob):
            continue
        if _sun_plateau(small, blob) or _sun_sliver(blob):
            continue
        i = j
        break
    if i is None:
        return None
    # Position: the deepest point inside the clipped area (the Sun's core);
    # the centroid of an irregular glare patch sits well off the Sun.
    din = cv2.distanceTransform((_lab == i).astype(np.uint8), cv2.DIST_L2, 5)
    cy, cx = np.unravel_index(int(np.argmax(din)), din.shape)
    if info is not None:            # size of the clipped core, for "is this unmistakable?"
        info["area_frac"] = float(stats[i, cv2.CC_STAT_AREA]) / float(mask.size)
        info["rin_px"] = float(din.max())
    cx, cy = float(cx), float(cy)
    dpp = hfov_deg / float(w)
    dx = (cx - w / 2.0) * dpp
    dy = (cy - small.shape[0] / 2.0) * dpp
    return dx, dy, float(math.hypot(dx, dy))
