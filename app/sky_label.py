#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
sky_label.py  —  Sky Object Labeling Workbench
==============================================

A human-in-the-loop triage, labeling, and active-learning loop that sits on top
of the ONS detection clips. It is the dataset-building layer for the two-tier
triage classifier (track-feature GBM + frozen-DINOv3 linear probe):

    capture run  ->  ONS exports track clips  ->  sky_label scans + extracts
                 ->  classifier auto-labels KNOWN objects (categorize everything)
                 ->  UNKNOWN / low-confidence objects routed to a review queue,
                     clustered so similar blobs can be batch-labeled
                 ->  human tags unknowns + corrects any mislabeled knowns
                 ->  corrected labels grow the database and retrain the model

Design goals
------------
* Categorize *all* tracked objects, but surface *only* the unknowns for human
  attention (the 99%-junk reality means triage = routing attention, not forcing
  every blip into a bucket).
* Every human action (new label, correction) is captured as ground truth and
  feeds the next training round. Corrections are weighted as hard examples.
* Graceful degradation: runs with just numpy/opencv/sklearn. LightGBM, HDBSCAN,
  and DINOv3 (torch) are all optional and detected at runtime.
* Single-file, runnable from a Windows bin dir, dark/low-luminance UI to
  preserve night vision.

Filename convention parsed (from ONS):  MODE_track####_f<start>-<end>.mp4
    e.g.  NIGHT_track0030_f0030338-0030350.mp4

CLI
---
    python sky_label.py scan      --clips DIR              # ingest + extract features
    python sky_label.py classify  [--clips DIR]            # auto-label known objects
    python sky_label.py label                              # launch the tkinter workbench
    python sky_label.py train                              # retrain from human labels
    python sky_label.py stats                              # dataset / model summary
    python sky_label.py export    --out DIR                # export a training dataset
    python sky_label.py self-test                          # synth clips + headless pipeline

A typical run after a PODS / capture session:
    python sky_label.py scan --clips E:\ONS_out\session_2026_06_29
    python sky_label.py classify
    python sky_label.py label        # tag the unknowns, fix any mislabels
    python sky_label.py train        # bump the model, then re-classify next session

NOTE ON "PODS": this tool integrates at the *clip directory* level (the ONS clip
output). If PODS emits its own manifest/sidecar per detection, point --clips at
the clip folder and the sidecar reader hook (`load_sidecar`) can be wired to it.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sqlite3
import sys
import threading
import time
import traceback
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ----------------------------------------------------------------------------
# Optional dependencies (detected at runtime, never hard-fail on import)
# ----------------------------------------------------------------------------
try:
    import cv2
    _HAVE_CV2 = True
except Exception:  # pragma: no cover
    _HAVE_CV2 = False

try:
    import lightgbm as lgb
    _HAVE_LGBM = True
except Exception:
    _HAVE_LGBM = False

try:
    # XGBoost's pip wheel ships with CUDA support on Windows (unlike LightGBM,
    # which needs a source build for GPU). When installed, it becomes the
    # preferred backend and trains on the GPU via device="cuda".
    import xgboost as xgb
    _HAVE_XGB = True
except Exception:
    _HAVE_XGB = False

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.neighbors import NearestNeighbors
    _HAVE_SKLEARN = True
except Exception:
    _HAVE_SKLEARN = False

try:
    import hdbscan  # type: ignore
    _HAVE_HDBSCAN = True
except Exception:
    _HAVE_HDBSCAN = False

# torch / DINOv3 are only needed for the optional Tier-2 appearance embedding.
_HAVE_TORCH = False
try:
    import torch  # noqa: F401
    _HAVE_TORCH = True
except Exception:
    pass


# ============================================================================
# Configuration
# ============================================================================

APP_NAME = "Sky Object Labeling Workbench"

# Where the database + thumbnails live. Override with --db / SKYLABEL_DB.
DEFAULT_DB = Path(os.environ.get("SKYLABEL_DB", "skydb")) / "sky_objects.sqlite3"

# Burned-in datablock/telemetry text can appear anywhere along the bottom edge
# of ONS crops (the green "Frame ####" text in the corner, but also other
# fields spread across the bottom on some modes). We black out the full width
# of the bottom strip of every image used for training/photometry rather than
# just the bottom-right corner, so nothing burned-in leaks into the dataset.
# This fraction is measured from the bottom edge and is tunable at runtime
# (the GUI persists overrides).
OVERLAY_MASK_H_FRAC = 0.12   # bottom 12% of height, full width
OVERLAY_MASK_W_FRAC = 0.32   # deprecated: no longer restricts mask width (kept
                             # only so old configs with this key still load)

# Object crop: a FIXED-size window centered on the smoothed track centroid, used
# as the human zoom view and as the DINOv3 (Tier-2) appearance input. Fixed size
# (not resize-to-fit) so absolute object scale is preserved across samples — a
# sub-pixel satellite stays a dot, a defocused insect fills the window. Tunable.
OBJECT_CROP_SIZE = 96

# Default starting taxonomy. The human can add classes on the fly in the UI.
# hotkey is the keyboard digit used in the workbench.
# (Defined in engine.labeldb, re-exported below alongside DB/ObjectRecord.)

# Triage thresholds for routing predictions.
CONF_KNOWN = 0.80      # >= this confidence on a non-unknown class -> auto-accept
CONF_REVIEW = 0.50     # between REVIEW and KNOWN -> show in "verify" queue
OOD_FLAG = 0.65        # novelty score above this -> force into unknown queue

THUMB_SIZE = 256       # montage tile size in px
MONTAGE_FRAMES = 3     # frames sampled for the montage thumbnail


# ============================================================================
# Database layer — moved to engine.labeldb (Phase 1 refactor). Re-exported
# here so every existing caller (sky_label_gui.py, run_browser.py,
# sky_vlm.py — all of which do `import sky_label as core`) keeps working
# unchanged: core.DB, core.ObjectRecord, core.parse_clip_name, core.utcnow.
# ============================================================================

from engine.labeldb import (  # noqa: E402
    utcnow, SCHEMA, DEFAULT_TAXONOMY, DB, ObjectRecord, parse_clip_name,
)


# ============================================================================
# Clip parsing + feature extraction
# ============================================================================

def _overlay_box(h: int, w: int) -> Tuple[int, int, int, int]:
    """Return (x0, y0, x1, y1) of the burned-in datablock strip — the full
    width of the frame, across the bottom OVERLAY_MASK_H_FRAC of its height."""
    y0 = int(h * (1.0 - OVERLAY_MASK_H_FRAC))
    return 0, y0, w, h


def _overlay_mask(h: int, w: int) -> np.ndarray:
    """Boolean mask: True where pixels are VALID (overlay corner masked out)."""
    mask = np.ones((h, w), dtype=bool)
    x0, y0, x1, y1 = _overlay_box(h, w)
    mask[y0:y1, x0:x1] = False
    return mask


def _blackout_overlay(frame: np.ndarray) -> np.ndarray:
    """Paint the datablock corner black so the 'Frame ####' text (and any panel)
    never enters the training imagery. Returns a copy."""
    out = frame.copy()
    h, w = out.shape[:2]
    x0, y0, x1, y1 = _overlay_box(h, w)
    out[y0:y1, x0:x1] = 0
    return out


def _object_crop(frame: np.ndarray, cx: float, cy: float, size: int) -> np.ndarray:
    """Fixed `size`x`size` window centered on (cx, cy), black-padded where the
    window runs past the frame edge. NOT resized to the object — the constant
    window preserves absolute object scale across the dataset."""
    h, w = frame.shape[:2]
    ch = frame.shape[2] if frame.ndim == 3 else 1
    half = size // 2
    out = np.zeros((size, size, ch), dtype=frame.dtype) if ch > 1 else \
        np.zeros((size, size), dtype=frame.dtype)
    cxi, cyi = int(round(cx)), int(round(cy))
    sx0, sy0 = cxi - half, cyi - half
    # source rect clipped to frame, destination rect offset accordingly
    fx0, fy0 = max(0, sx0), max(0, sy0)
    fx1, fy1 = min(w, sx0 + size), min(h, sy0 + size)
    if fx1 <= fx0 or fy1 <= fy0:
        return out
    dx0, dy0 = fx0 - sx0, fy0 - sy0
    out[dy0:dy0 + (fy1 - fy0), dx0:dx0 + (fx1 - fx0)] = frame[fy0:fy1, fx0:fx1]
    return out


def black_padding_fractions(clip_path: str) -> List[float]:
    """Per-frame fraction of near-black pixels (out-of-bounds crop padding that
    appears as the tracked object drifts toward the original frame edge),
    excluding the datablock corner. Used by the GUI trim UI / auto-trim."""
    frames = _read_frames(clip_path)
    out = []
    for f in frames:
        h, w = f.shape[:2]
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.int32)
        valid = _overlay_mask(h, w)
        out.append(float(((g < 8) & valid).sum() / max(1, valid.sum())))
    return out


def suggest_trim(clip_path: str, max_black: float = 0.05) -> Tuple[int, int]:
    """Propose (start, end) inclusive clip-relative indices that drop leading /
    trailing frames whose black-padding fraction exceeds max_black. Falls back to
    the full clip if nothing qualifies."""
    fr = black_padding_fractions(clip_path)
    n = len(fr)
    if n == 0:
        return 0, 0
    good = [i for i, b in enumerate(fr) if b <= max_black]
    if not good:
        return 0, n - 1
    return good[0], good[-1]


def _open_capture(clip_path: str) -> "cv2.VideoCapture":
    """cv2.VideoCapture(path) without a backend hint doesn't reliably pick
    FFMPEG on every platform — on Windows in particular it commonly tries
    Media Foundation (MSMF) first, and MSMF's MP4 demuxer can fail to open
    or read non-faststart files (moov atom written at the end — ffmpeg's
    default for stream-copy concat output) or certain NVENC-tagged streams,
    even though the exact same file decodes fine via FFMPEG. This silent
    failure is indistinguishable from a genuinely missing file downstream
    (VideoCapture.read() just returns no frames), which is how a perfectly
    present clip can end up reported as "not found on disk" in the GUI.
    Force FFMPEG explicitly; fall back to auto-detect only if that backend
    itself isn't available in this OpenCV build. (Mirrors run_browser.py's
    open_video_capture() — same root cause, same fix, kept in sync.)"""
    cap = cv2.VideoCapture(clip_path, cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(clip_path)
    return cap


def _read_frames(clip_path: str, max_frames: int = 256) -> List[np.ndarray]:
    if not _HAVE_CV2:
        raise RuntimeError("OpenCV (cv2) is required to read clips.")
    cap = _open_capture(clip_path)
    frames: List[np.ndarray] = []
    while len(frames) < max_frames:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    return frames


def _padding_mask(gray: np.ndarray) -> np.ndarray:
    """Bool mask of out-of-bounds crop padding in one frame: near-black regions
    CONNECTED TO THE FRAME BORDER (crop padding always touches the border;
    interior dark spots are left alone), dilated so the bright/black transition
    ring can't register as a residual blob. Uses the same <8 'near-black'
    definition as black_padding_fractions / auto-trim."""
    dark = (gray < 8).astype(np.uint8)
    if not dark.any():
        return np.zeros(gray.shape, dtype=bool)
    n, lbl = cv2.connectedComponents(dark, connectivity=8)
    border_ids = np.unique(np.concatenate(
        [lbl[0], lbl[-1], lbl[:, 0], lbl[:, -1]]))
    border_ids = border_ids[border_ids != 0]
    if border_ids.size == 0:
        return np.zeros(gray.shape, dtype=bool)
    m = np.isin(lbl, border_ids).astype(np.uint8)
    m = cv2.dilate(m, np.ones((9, 9), np.uint8))
    return m.astype(bool)


def _detect_blob(gray: np.ndarray, bg: np.ndarray, valid: np.ndarray
                 ) -> Optional[Tuple[float, float, float, float, float]]:
    """Find the tracked object as the largest residual blob.
    Returns (cx, cy, area, peak_resid, mean_intensity) or None."""
    resid = cv2.absdiff(gray.astype(np.float32), bg.astype(np.float32))
    resid[~valid] = 0.0
    if resid.max() < 1e-6:
        return None
    thr = max(8.0, float(resid.mean() + 3.0 * resid.std()))
    binmap = (resid >= thr).astype(np.uint8)
    if binmap.sum() < 2:
        # fall back to brightest valid pixel region
        gv = gray.astype(np.float32).copy()
        gv[~valid] = -1
        cy, cx = np.unravel_index(int(np.argmax(gv)), gv.shape)
        return float(cx), float(cy), 1.0, float(resid[cy, cx]), float(gray[cy, cx])
    n, lbl, stats, cent = cv2.connectedComponentsWithStats(binmap, connectivity=8)
    if n <= 1:
        return None
    # largest by area, excluding background label 0
    idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    cx, cy = cent[idx]
    area = float(stats[idx, cv2.CC_STAT_AREA])
    blobmask = (lbl == idx)
    peak = float(resid[blobmask].max())
    meanI = float(gray[blobmask].mean())
    return float(cx), float(cy), area, peak, meanI


def _safe(v: float, default: float = 0.0) -> float:
    return float(v) if v is not None and math.isfinite(v) else default


def extract_features(clip_path: str, trim: Optional[Tuple[int, int]] = None,
                     features_only: bool = False
                     ) -> Tuple[Dict[str, float], Optional[np.ndarray],
                                Optional[np.ndarray], Optional[np.ndarray],
                                Optional[np.ndarray]]:
    """Compute the kinematic + photometric + morphology feature vector for a clip.
    Returns (features, peak_frame_bgr, diff_image_bgr, montage_bgr).

    trim : optional (start, end) inclusive clip-relative frame indices. Frames
    outside this range are dropped before any feature/imagery computation, so
    leading/trailing black-padding (object near the original frame edge) never
    pollutes the training data. The datablock corner is blacked out of every
    returned image."""
    frames = _read_frames(clip_path)
    if not frames:
        return {}, None, None, None, None
    if trim is not None:
        s, e = trim
        s = max(0, int(s)); e = min(len(frames) - 1, int(e))
        if e >= s:
            frames = frames[s:e + 1]
    if not frames:
        return {}, None, None, None, None
    h, w = frames[0].shape[:2]
    valid = _overlay_mask(h, w)
    grays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    stack = np.stack(grays).astype(np.float32)
    bg = np.median(stack, axis=0)
    # Padding guard: a black crop-padding edge moving through the frame is a
    # huge |frame - median| residual that out-areas the real object and hijacks
    # the tracker (auto-trim only clips the ENDS of a clip — mid-clip padding
    # survives it). Mask border-black regions in the current frame AND in the
    # median background (edge dwelled there, then revealed sky) out of
    # detection entirely.
    bg_pad = _padding_mask(bg.astype(np.uint8))

    cxs, cys, areas, peaks, means = [], [], [], [], []
    r_means, g_means, b_means = [], [], []
    for f, gray in zip(frames, grays):
        vf = valid & ~_padding_mask(gray) & ~bg_pad
        det = _detect_blob(gray, bg, vf)
        if det is None:
            continue
        cx, cy, area, peak, meanI = det
        cxs.append(cx); cys.append(cy); areas.append(area)
        peaks.append(peak); means.append(meanI)
        # color sample: small window around centroid, overlay-masked, and
        # excluding padding pixels so black never skews the RGB fractions
        x0, x1 = max(0, int(cx) - 3), min(w, int(cx) + 4)
        y0, y1 = max(0, int(cy) - 3), min(h, int(cy) + 4)
        patch = f[y0:y1, x0:x1].astype(np.float32)
        psel = gray[y0:y1, x0:x1] >= 8
        if patch.size and psel.any():
            b_means.append(float(patch[..., 0][psel].mean()))
            g_means.append(float(patch[..., 1][psel].mean()))
            r_means.append(float(patch[..., 2][psel].mean()))

    feats: Dict[str, float] = {}
    n = len(cxs)
    feats["n_frames"] = float(len(frames))
    feats["n_detections"] = float(n)
    feats["det_rate"] = _safe(n / max(1, len(frames)))

    if n >= 2:
        cx = np.array(cxs); cy = np.array(cys)
        dx = np.diff(cx); dy = np.diff(cy)
        step = np.hypot(dx, dy)
        path_len = float(step.sum())
        net = float(np.hypot(cx[-1] - cx[0], cy[-1] - cy[0]))
        feats["path_len"] = path_len
        feats["net_disp"] = net
        feats["straightness"] = _safe(net / path_len) if path_len > 1e-6 else 0.0
        feats["speed_mean"] = _safe(step.mean())
        feats["speed_std"] = _safe(step.std())
        feats["speed_max"] = _safe(step.max())
        # acceleration
        if len(step) >= 2:
            acc = np.diff(step)
            feats["accel_mean"] = _safe(np.abs(acc).mean())
            feats["accel_std"] = _safe(acc.std())
        # heading changes -> erratic (bug) vs straight (satellite/aircraft)
        ang = np.arctan2(dy, dx)
        dang = np.abs(np.diff(np.unwrap(ang)))
        feats["turn_mean"] = _safe(dang.mean()) if dang.size else 0.0
        feats["turn_std"] = _safe(dang.std()) if dang.size else 0.0
        # linearity: R^2 of straight-line fit to the trajectory
        feats["linearity"] = _safe(_line_r2(cx, cy))
        # positional variance in sensor coords (hot pixel -> ~0 motion)
        feats["pos_var"] = _safe(float(cx.var() + cy.var()))
    else:
        for k in ("path_len", "net_disp", "straightness", "speed_mean", "speed_std",
                  "speed_max", "accel_mean", "accel_std", "turn_mean", "turn_std",
                  "linearity", "pos_var"):
            feats[k] = 0.0

    # photometry / morphology
    if n >= 1:
        a = np.array(areas); p = np.array(peaks); mi = np.array(means)
        feats["area_mean"] = _safe(a.mean())
        feats["area_std"] = _safe(a.std())
        feats["psf_radius"] = _safe(float(np.sqrt(a.mean() / math.pi)))
        feats["peak_mean"] = _safe(p.mean())
        feats["intensity_mean"] = _safe(mi.mean())
        feats["intensity_std"] = _safe(mi.std())
        # flash / strobe: periodicity of the brightness time series
        feats.update(_flash_features(mi))
        # duty cycle: fraction of frames the object is "on" (bright)
        if mi.size:
            on = mi > (mi.min() + 0.4 * (mi.max() - mi.min() + 1e-6))
            feats["duty_cycle"] = _safe(float(on.mean()))
    # color ratios (R-dominant vs G-dominant finding -> feature columns)
    if r_means and g_means and b_means:
        R, G, B = np.mean(r_means), np.mean(g_means), np.mean(b_means)
        tot = R + G + B + 1e-6
        feats["r_frac"] = _safe(R / tot)
        feats["g_frac"] = _safe(G / tot)
        feats["b_frac"] = _safe(B / tot)
        feats["rg_ratio"] = _safe(R / (G + 1e-6))

    feats["mode_is_night"] = 1.0 if parse_clip_name(Path(clip_path).name)["mode"] == "NIGHT" else 0.0

    # Smoothed crop center = robust median of detected centroids (one bad
    # detection frame can't drag the crop). Fallback to frame center. Stored as
    # extra keys; vectorize ignores them (it only reads FEATURE_COLUMNS).
    if cxs:
        crop_cx = float(np.median(cxs)); crop_cy = float(np.median(cys))
    else:
        crop_cx = w / 2.0; crop_cy = h / 2.0
    feats["crop_cx"] = crop_cx; feats["crop_cy"] = crop_cy
    feats["crop_size"] = float(OBJECT_CROP_SIZE)

    if features_only:
        return feats, None, None, None, None

    # ---- visual products: peak frame, difference image, montage, crop ------
    # Black out the datablock corner so the burned-in text never enters training.
    clean = [_blackout_overlay(f) for f in frames]
    cgrays = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in clean]
    cbg = np.median(np.stack(cgrays).astype(np.float32), axis=0)
    peak_idx = int(np.argmax([g.max() for g in cgrays]))
    peak_bgr = clean[peak_idx].copy()
    diff = cv2.absdiff(cgrays[peak_idx].astype(np.float32), cbg.astype(np.float32))
    diff = np.clip(diff * (255.0 / (diff.max() + 1e-6)), 0, 255).astype(np.uint8)
    diff_bgr = cv2.applyColorMap(diff, cv2.COLORMAP_MAGMA)
    montage = _make_montage(clean)
    # fixed-window object crop from the (blacked-out) peak frame -> DINOv3 input
    crop = _object_crop(peak_bgr, crop_cx, crop_cy, OBJECT_CROP_SIZE)
    return feats, peak_bgr, diff_bgr, montage, crop


def _line_r2(x: np.ndarray, y: np.ndarray) -> float:
    """R^2 of the best-fit line through the trajectory (orientation-free via PCA)."""
    pts = np.column_stack([x, y]).astype(np.float64)
    pts -= pts.mean(axis=0)
    if np.allclose(pts, 0):
        return 1.0
    cov = np.cov(pts.T)
    evals = np.linalg.eigvalsh(cov)
    evals = np.sort(evals)[::-1]
    total = evals.sum()
    return float(evals[0] / total) if total > 1e-9 else 1.0


def _flash_features(series: np.ndarray) -> Dict[str, float]:
    s = np.asarray(series, dtype=np.float64)
    out = {"flash_strength": 0.0, "flash_period": 0.0}
    if s.size < 6:
        return out
    s = s - s.mean()
    if np.allclose(s, 0):
        return out
    # autocorrelation peak (excluding lag 0) => periodic strobe signature
    ac = np.correlate(s, s, mode="full")[s.size - 1:]
    ac = ac / (ac[0] + 1e-9)
    if ac.size > 2:
        lag = 1 + int(np.argmax(ac[1:]))
        out["flash_strength"] = _safe(float(ac[lag]))
        out["flash_period"] = float(lag)
    return out


def _make_montage(frames: List[np.ndarray], k: int = MONTAGE_FRAMES) -> np.ndarray:
    if not frames:
        return np.zeros((THUMB_SIZE, THUMB_SIZE, 3), np.uint8)
    idxs = np.linspace(0, len(frames) - 1, num=min(k, len(frames))).astype(int)
    tiles = []
    for i in idxs:
        t = cv2.resize(frames[i], (THUMB_SIZE, THUMB_SIZE), interpolation=cv2.INTER_AREA)
        tiles.append(t)
    return np.hstack(tiles) if tiles else frames[0]


# ============================================================================
# Optional Tier-2 appearance embedder (frozen DINOv3 linear probe input)
# ============================================================================

class Embedder:
    """Lazy, optional DINOv3 (or any timm/transformers) embedding of the peak
    frame + difference image. If torch/model unavailable, returns None and the
    pipeline runs feature-only."""

    def __init__(self, model_name: str = "facebook/dinov3-vits16-pretrain-lvd1689m"):
        self.ok = False
        self.model = None
        self.proc = None
        if not _HAVE_TORCH:
            return
        try:
            from transformers import AutoModel, AutoImageProcessor  # type: ignore
            self.proc = AutoImageProcessor.from_pretrained(model_name)
            self.model = AutoModel.from_pretrained(model_name)
            self.model.eval()
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
            self.model.to(self.device)
            self.ok = True
        except Exception as e:  # pragma: no cover
            print(f"[embedder] DINOv3 unavailable, running feature-only: {e}")

    def embed(self, bgr: np.ndarray) -> Optional[np.ndarray]:
        return self.embed_batch([bgr])[0]

    def embed_batch(self, bgrs: List[np.ndarray]) -> List[Optional[np.ndarray]]:
        """Embed many crops in ONE forward pass (chunked). Batch-1 inference
        wastes the GPU: per-image preprocessing + launch overhead dominates.
        Object crops are a fixed OBJECT_CROP_SIZE so they stack cleanly."""
        if not self.ok or not bgrs:
            return [None] * len(bgrs)
        try:
            import torch  # noqa
            out_vecs: List[Optional[np.ndarray]] = []
            for i in range(0, len(bgrs), 32):
                chunk = bgrs[i:i + 32]
                rgbs = [cv2.cvtColor(b, cv2.COLOR_BGR2RGB) for b in chunk]
                inp = self.proc(images=rgbs, return_tensors="pt").to(self.device)
                with torch.no_grad():
                    out = self.model(**inp)
                V = out.last_hidden_state.mean(dim=1).cpu().numpy().astype(np.float32)
                out_vecs.extend(V[j] for j in range(len(chunk)))
            return out_vecs
        except Exception:
            return [None] * len(bgrs)


# ============================================================================
# Feature vectorization (stable column order across train / predict)
# ============================================================================

# Canonical feature order. Anything missing in a record is filled with 0.
FEATURE_COLUMNS = [
    "n_frames", "n_detections", "det_rate",
    "path_len", "net_disp", "straightness", "speed_mean", "speed_std", "speed_max",
    "accel_mean", "accel_std", "turn_mean", "turn_std", "linearity", "pos_var",
    "area_mean", "area_std", "psf_radius", "peak_mean", "intensity_mean",
    "intensity_std", "flash_strength", "flash_period", "duty_cycle",
    "r_frac", "g_frac", "b_frac", "rg_ratio", "mode_is_night",
]


def vectorize(feats: Dict[str, float], emb: Optional[np.ndarray],
              use_emb: bool) -> np.ndarray:
    base = np.array([float(feats.get(c, 0.0)) for c in FEATURE_COLUMNS], dtype=np.float32)
    if use_emb and emb is not None:
        return np.concatenate([base, emb.astype(np.float32)])
    return base


# ============================================================================
# Classifier (GBM with calibrated abstention + novelty/OOD)
# ============================================================================

def _min_dists(A: np.ndarray, B: np.ndarray, exclude_self: bool = False,
               chunk: int = 1024) -> np.ndarray:
    """For each row of A, the euclidean distance to its nearest row of B.

    Replaces the old O(n^2) pure-Python loop. Uses torch on CUDA (the 5090)
    when available and the problem is big enough to be worth the transfer;
    otherwise chunked BLAS matmul in numpy. exclude_self=True treats A and B
    as the same matrix and ignores the i==j diagonal (novelty reference)."""
    A = np.ascontiguousarray(A, dtype=np.float32)
    B = np.ascontiguousarray(B, dtype=np.float32)
    if len(B) == 0:
        return np.zeros(len(A), dtype=np.float32)
    if len(B) == 1 and exclude_self:
        return np.zeros(len(A), dtype=np.float32)
    if (_HAVE_TORCH and torch.cuda.is_available()
            and len(A) * len(B) > 4_000_000):          # GPU pays off past this
        with torch.no_grad():
            a = torch.from_numpy(A).cuda()
            b = torch.from_numpy(B).cuda()
            out = torch.empty(len(A), device="cuda")
            for i in range(0, len(A), 8192):
                d = torch.cdist(a[i:i + 8192], b)      # (chunk, nB)
                if exclude_self:
                    n = d.shape[0]
                    d[torch.arange(n), torch.arange(i, i + n)] = float("inf")
                out[i:i + 8192] = d.min(dim=1).values
            return out.cpu().numpy().astype(np.float32)
    A64 = A.astype(np.float64)
    B64 = A64 if B is A else B.astype(np.float64)
    B2 = (B64 ** 2).sum(1)
    out = np.empty(len(A), dtype=np.float32)
    for i in range(0, len(A), chunk):
        a = A64[i:i + chunk]
        d2 = (a ** 2).sum(1)[:, None] - 2.0 * (a @ B64.T) + B2[None, :]
        np.maximum(d2, 0.0, out=d2)
        if exclude_self:
            n = d2.shape[0]
            d2[np.arange(n), np.arange(i, i + n)] = np.inf
        out[i:i + chunk] = np.sqrt(d2.min(1))
    return out


def _np_kmeans(X: np.ndarray, k: int, iters: int = 60, seed: int = 0) -> np.ndarray:
    """Pure-numpy k-means++ — fallback clustering when sklearn/hdbscan are absent."""
    n = len(X)
    k = max(1, min(k, n))
    if k == 1 or n <= 1:
        return np.zeros(n, dtype=int)
    rng = np.random.default_rng(seed)
    idx = [int(rng.integers(n))]
    for _ in range(1, k):
        d = np.min(np.stack([((X - X[c]) ** 2).sum(1) for c in idx]), axis=0)
        s = d.sum()
        p = (d / s) if s > 1e-12 else None
        idx.append(int(rng.choice(n, p=p)))
    C = X[idx].copy()
    labels = np.full(n, -1, dtype=int)
    for it in range(iters):
        D = ((X[:, None, :] - C[None, :, :]) ** 2).sum(2)  # n x k
        new = D.argmin(1)
        if it > 0 and np.array_equal(new, labels):
            break
        labels = new
        for c in range(k):
            m = labels == c
            if m.any():
                C[c] = X[m].mean(0)
    return labels


class _NumpyStandardizer:
    """Minimal mean/std standardizer so scaling needs no sklearn."""
    def fit(self, X: np.ndarray) -> "_NumpyStandardizer":
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-8] = 1.0
        return self
    def transform(self, X: np.ndarray) -> np.ndarray:
        return (X - self.mu) / self.sd


class TriageModel:
    """Track-feature classifier with an explicit abstention route. Prefers
    LightGBM, then sklearn HistGradientBoosting; if neither is installed it
    falls back to a pure-numpy distance-weighted k-NN so the tool still runs.
    Novelty/OOD is distance to the nearest training exemplar in standardized
    space (numpy, no sklearn dependency)."""

    def __init__(self):
        self.backend = "none"
        self.clf = None                 # GBM estimator (None for the knn fallback)
        self.scaler: Optional[_NumpyStandardizer] = None
        self.classes_: List[str] = []
        self.train_Xs: Optional[np.ndarray] = None   # standardized training pts
        self.train_y: Optional[np.ndarray] = None    # for the knn fallback
        self.nn_ref_dist = 1.0
        self.use_emb = False

    # -- persistence -------------------------------------------------------
    def save(self, path: Path) -> None:
        import pickle
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({
                "backend": self.backend, "clf": self.clf,
                "mu": self.scaler.mu, "sd": self.scaler.sd,
                "classes": self.classes_, "train_Xs": self.train_Xs,
                "train_y": self.train_y, "nn_ref_dist": self.nn_ref_dist,
                "use_emb": self.use_emb,
            }, f)

    @classmethod
    def load(cls, path: Path) -> "TriageModel":
        import pickle
        m = cls()
        with open(path, "rb") as f:
            d = pickle.load(f)
        m.backend = d["backend"]; m.clf = d["clf"]
        m.scaler = _NumpyStandardizer(); m.scaler.mu = d["mu"]; m.scaler.sd = d["sd"]
        m.classes_ = d["classes"]; m.train_Xs = d["train_Xs"]
        m.train_y = d["train_y"]; m.nn_ref_dist = d["nn_ref_dist"]
        m.use_emb = d.get("use_emb", False)
        return m

    # -- training ----------------------------------------------------------
    def fit(self, X: np.ndarray, y: List[str], sample_weight: Optional[np.ndarray] = None
            ) -> Dict[str, Any]:
        self.classes_ = sorted(set(y))
        self.scaler = _NumpyStandardizer().fit(X)
        Xs = self.scaler.transform(X)
        self.train_Xs = Xs.astype(np.float32)
        self.train_y = np.array(y)
        # Leaf-size floor must scale with the (initially tiny) labeled set, or the
        # GBM can't split during cold-start / early active-learning rounds.
        leaf = max(1, min(20, len(y) // 10))
        if _HAVE_XGB:
            # balanced class weights folded into sample_weight (xgboost has no
            # class_weight param); columns of predict_proba follow the sorted
            # class order because we encode with searchsorted(self.classes_).
            cls = np.array(self.classes_)
            y_enc = np.searchsorted(cls, np.array(y))
            counts = np.bincount(y_enc, minlength=len(cls)).astype(np.float64)
            w_bal = (len(y) / (len(cls) * counts))[y_enc]
            sw = w_bal if sample_weight is None else w_bal * sample_weight
            params = dict(n_estimators=400, learning_rate=0.05, max_depth=6,
                          min_child_weight=leaf, subsample=0.9,
                          colsample_bytree=0.9, tree_method="hist",
                          n_jobs=-1, verbosity=0)
            # xgboost silently falls back to CPU (warning only) if cuda is
            # missing, so verify CUDA is really there before claiming it.
            has_cuda = _HAVE_TORCH and torch.cuda.is_available()
            try:
                dev = "cuda" if has_cuda else "cpu"
                self.clf = xgb.XGBClassifier(device=dev, **params)
                self.clf.fit(Xs, y_enc, sample_weight=sw)
                self.backend = "xgboost-cuda" if has_cuda else "xgboost"
            except Exception:
                self.clf = xgb.XGBClassifier(device="cpu", **params)
                self.clf.fit(Xs, y_enc, sample_weight=sw)
                self.backend = "xgboost"
        elif _HAVE_LGBM:
            self.clf = lgb.LGBMClassifier(
                n_estimators=400, learning_rate=0.05, num_leaves=31,
                min_child_samples=leaf, class_weight="balanced",
                subsample=0.9, colsample_bytree=0.9, verbose=-1)
            self.clf.fit(Xs, y, sample_weight=sample_weight)
            self.backend = "lightgbm"
        elif _HAVE_SKLEARN:
            self.clf = HistGradientBoostingClassifier(
                max_iter=400, learning_rate=0.06, l2_regularization=1.0,
                min_samples_leaf=leaf, class_weight="balanced")
            self.clf.fit(Xs, y, sample_weight=sample_weight)
            self.backend = "sklearn"
        else:
            self.clf = None
            self.backend = "knn"   # pure-numpy fallback (install sklearn for the GBM)
            print("[model] scikit-learn/lightgbm not found — using numpy k-NN "
                  "fallback. `pip install scikit-learn` for the GBM backend.")
        # novelty reference: typical nearest-neighbor distance among training pts
        # (vectorized — the old per-row Python loop was O(n^2) and dominated
        # training time; this runs on the GPU via torch.cdist when n is large)
        nn1 = _min_dists(Xs, Xs, exclude_self=True)
        self.nn_ref_dist = float(np.percentile(nn1, 90)) + 1e-6
        pred, _, _, _ = self.predict_batch(X)
        acc = float(np.mean(np.array(pred) == np.array(y)))
        return {"backend": self.backend, "train_acc": acc,
                "n_train": len(y), "classes": self.classes_}

    # -- inference ---------------------------------------------------------
    def _knn_proba(self, xs: np.ndarray, k: int = 7) -> np.ndarray:
        d = np.sqrt(((self.train_Xs - xs) ** 2).sum(1))
        k = min(k, len(d))
        nn = np.argsort(d)[:k]
        w = 1.0 / (d[nn] + 1e-6)             # distance-weighted vote
        proba = np.zeros(len(self.classes_), dtype=float)
        for j, idx in enumerate(nn):
            proba[self.classes_.index(self.train_y[idx])] += w[j]
        s = proba.sum()
        return proba / s if s > 0 else proba

    def predict_batch(self, X: np.ndarray
                      ) -> Tuple[List[str], np.ndarray, np.ndarray, np.ndarray]:
        """Score many rows at once: (labels, confs, oods, proba_matrix).

        One predict_proba call + one batched distance pass instead of a
        Python loop of predict_one calls — this is where classify/train
        spent nearly all of their time."""
        X = np.atleast_2d(np.asarray(X, dtype=np.float32))
        if self.scaler is None or self.train_Xs is None:
            n = len(X)
            k = len(self.classes_) if self.classes_ else 0
            return (["unknown"] * n, np.zeros(n), np.ones(n), np.zeros((n, k)))
        Xs = self.scaler.transform(X).astype(np.float32)
        if self.clf is not None:
            P = np.asarray(self.clf.predict_proba(Xs), dtype=np.float64)
        else:
            P = np.stack([self._knn_proba(xs) for xs in Xs])
        top = P.argmax(1)
        labels = [self.classes_[t] for t in top]
        confs = P[np.arange(len(P)), top].astype(np.float64)
        dmin = _min_dists(Xs, self.train_Xs)
        oods = np.minimum(1.0, dmin / (self.nn_ref_dist * 3.0)).astype(np.float64)
        return labels, confs, oods, P

    def predict_one(self, x: np.ndarray) -> Tuple[str, float, float, Dict[str, float]]:
        """Returns (label, confidence, ood_score, proba_dict)."""
        if self.scaler is None or self.train_Xs is None:
            return "unknown", 0.0, 1.0, {}
        labels, confs, oods, P = self.predict_batch(x.reshape(1, -1))
        pd = {self.classes_[i]: float(P[0, i]) for i in range(len(self.classes_))}
        return labels[0], float(confs[0]), float(oods[0]), pd


def triage_route(label: str, conf: float, ood: float) -> str:
    """Map a prediction to a queue: 'auto' (categorized, hidden),
    'verify' (mid-confidence, light review), or 'unknown' (needs human label)."""
    if ood >= OOD_FLAG:
        return "unknown"
    if label == "unknown":
        return "unknown"
    if conf >= CONF_KNOWN:
        return "auto"
    if conf >= CONF_REVIEW:
        return "verify"
    return "unknown"


# ============================================================================
# Pipeline operations (scan / classify / cluster / train)
# ============================================================================

def thumbs_dir(db_path: Path) -> Path:
    d = db_path.parent / "thumbs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def cmd_scan(db: DB, clips_dir: Path, use_emb: bool = False, progress_cb=None) -> None:
    if not _HAVE_CV2:
        print("ERROR: OpenCV (cv2) is required for scanning. pip install opencv-python")
        return
    clips = sorted([p for p in clips_dir.rglob("*")
                    if p.suffix.lower() in (".mp4", ".avi", ".mov", ".mkv")])
    if not clips:
        print(f"No clips found under {clips_dir}")
        return
    embedder = Embedder() if use_emb else None
    tdir = thumbs_dir(db.path)
    added = 0
    t0 = time.time()
    for i, clip in enumerate(clips, 1):
        cp = str(clip.resolve())
        if db.get_object_by_path(cp) is not None:
            continue  # idempotent: skip already-ingested
        try:
            feats, peak, diff, montage, crop = extract_features(cp)
        except Exception as e:
            print(f"  ! failed {clip.name}: {e}")
            continue
        if not feats:
            print(f"  ! empty {clip.name}")
            continue
        meta = parse_clip_name(clip.name)
        stem = clip.stem
        thumb_p = peak_p = diff_p = crop_p = None
        if montage is not None:
            thumb_p = str(tdir / f"{stem}_montage.png"); cv2.imwrite(thumb_p, montage)
        if peak is not None:
            peak_p = str(tdir / f"{stem}_peak.png"); cv2.imwrite(peak_p, peak)
        if diff is not None:
            diff_p = str(tdir / f"{stem}_diff.png"); cv2.imwrite(diff_p, diff)
        if crop is not None:
            crop_p = str(tdir / f"{stem}_crop.png"); cv2.imwrite(crop_p, crop)
        emb = None
        if embedder is not None and embedder.ok and crop is not None:
            emb = embedder.embed(crop)            # appearance from the object crop
        rec = ObjectRecord(
            clip_path=cp, clip_name=clip.name, mode=meta["mode"],
            track_id=meta["track_id"], frame_start=meta["frame_start"],
            frame_end=meta["frame_end"], n_frames=int(feats.get("n_frames", 0)),
            features=feats, embedding=emb,
            thumb_path=thumb_p, peak_path=peak_p, diff_path=diff_p, crop_path=crop_p)
        db.insert_object(rec)
        added += 1
        if progress_cb is not None:
            progress_cb(i, len(clips), f"scanning {clip.name}")
        if i % 25 == 0 or i == len(clips):
            rate = i / max(1e-6, time.time() - t0)
            print(f"  scanned {i}/{len(clips)}  (+{added} new)  {rate:.1f} clips/s")
    if progress_cb is not None:
        progress_cb(len(clips), len(clips), "scan complete")
    print(f"Scan complete: {added} new objects ingested.")


def recompute_object(db: DB, obj, embedder: "Optional[Embedder]" = None) -> bool:
    """Re-extract features + regenerate imagery for one object, honoring its
    stored trim and blacking out the datablock corner. Returns True on success."""
    cp = obj["clip_path"]
    if not cp or not Path(cp).exists():
        return False
    trim = db.get_trim(obj)
    try:
        feats, peak, diff, montage, crop = extract_features(cp, trim)
    except Exception as e:
        print(f"  ! recompute failed {obj['clip_name']}: {e}")
        return False
    if not feats:
        return False
    tdir = thumbs_dir(db.path)
    stem = Path(obj["clip_name"]).stem
    thumb_p = peak_p = diff_p = crop_p = None
    if montage is not None:
        thumb_p = str(tdir / f"{stem}_montage.png"); cv2.imwrite(thumb_p, montage)
    if peak is not None:
        peak_p = str(tdir / f"{stem}_peak.png"); cv2.imwrite(peak_p, peak)
    if diff is not None:
        diff_p = str(tdir / f"{stem}_diff.png"); cv2.imwrite(diff_p, diff)
    if crop is not None:
        crop_p = str(tdir / f"{stem}_crop.png"); cv2.imwrite(crop_p, crop)
    emb = "__keep__"
    if embedder is not None and embedder.ok and crop is not None:
        emb = embedder.embed(crop)
    db.update_object(obj["id"], feats, int(feats.get("n_frames", 0)),
                     thumb_p, peak_p, diff_p, crop_p, embedding=emb)
    return True


def find_ghost_objects(db: DB) -> List[sqlite3.Row]:
    """Every object whose clip_path is empty or no longer exists on disk —
    the source clip was deleted or moved out from under the database (e.g.
    via run_browser's "Delete Run" after the clip had already been scanned/
    labeled here, or manual cleanup on disk)."""
    return [obj for obj in db.all_objects()
            if not obj["clip_path"] or not Path(obj["clip_path"]).exists()]


def cmd_cleanup(db: DB, delete: bool = False, progress_cb=None) -> Dict[str, Any]:
    """Find (and optionally remove) 'ghost' objects: DB rows whose source
    clip no longer exists on disk. Dry-run by default (delete=False) — just
    reports what it found, touching nothing. With delete=True, removes each
    ghost's DB rows (object + its labels/predictions/clusters) AND its
    now-orphaned thumb/peak/diff/crop image files, which would otherwise sit
    around in skydb/thumbs/ forever with nothing left to reference them.

    Never touches a file that still exists — this only cleans up references
    to files that are already gone."""
    ghosts = find_ghost_objects(db)
    summary: Dict[str, Any] = {
        "n_ghosts": len(ghosts),
        "n_deleted": 0,
        "n_files_removed": 0,
        "ghosts": [{"id": o["id"], "clip_path": o["clip_path"], "clip_name": o["clip_name"]}
                  for o in ghosts],
    }
    if not delete:
        return summary
    for i, obj in enumerate(ghosts, 1):
        for key in ("thumb_path", "peak_path", "diff_path", "crop_path"):
            p = obj[key]
            if p:
                try:
                    pp = Path(p)
                    if pp.exists():
                        pp.unlink()
                        summary["n_files_removed"] += 1
                except OSError as e:
                    print(f"  ! couldn't remove {p}: {e}")
        db.delete_object(obj["id"])
        summary["n_deleted"] += 1
        if progress_cb is not None:
            progress_cb(i, len(ghosts), "cleaning up")
    return summary


def cmd_auto_trim(db: DB, max_black: float = 0.05, only_untrimmed: bool = True,
                  progress_cb=None) -> Tuple[int, int]:
    """Apply suggest_trim() to every object in the library — the same black-padding
    heuristic used by the detail panel's 'auto' trim button, run in bulk.

    only_untrimmed=True (default) skips objects that already have a manually-set
    trim, so it won't clobber trims you've hand-tuned. Returns (n_trimmed, n_total).
    """
    objs = db.all_objects()
    done = 0
    for i, obj in enumerate(objs, 1):
        if only_untrimmed and db.get_trim(obj) is not None:
            if progress_cb is not None:
                progress_cb(i, len(objs), "auto-trim (skipped, has manual trim)")
            continue
        cp = obj["clip_path"]
        if cp and Path(cp).exists():
            try:
                s, e = suggest_trim(cp, max_black=max_black)
                db.set_trim(obj["id"], s, e)
                recompute_object(db, obj)
                done += 1
            except Exception as ex:
                print(f"  ! auto-trim failed {obj['clip_name']}: {ex}")
        if progress_cb is not None:
            progress_cb(i, len(objs), "auto-trim")
        if i % 25 == 0 or i == len(objs):
            print(f"  auto-trimmed {i}/{len(objs)}  (ok {done})")
    print(f"Auto-trim complete: {done}/{len(objs)} objects trimmed.")
    return done, len(objs)


def cmd_reprocess(db: DB, use_emb: bool = False, progress_cb=None,
                  workers: Optional[int] = None) -> None:
    """Regenerate features + imagery for EVERY object with the current datablock
    blackout and each object's stored trim. Run this once on an existing library
    to strip the burned-in 'Frame ####' text from already-ingested clips.

    Parallelized: video decode, feature math, and PNG encode run across a
    thread pool (OpenCV releases the GIL in those C calls, so threads scale
    like processes without Windows spawn/pickle overhead). SQLite writes stay
    on this thread. DINOv3 crops are embedded in GPU batches of 32 instead of
    one forward pass per object."""
    import os
    from concurrent.futures import ThreadPoolExecutor

    objs = db.all_objects()
    embedder = Embedder() if use_emb else None
    tdir = thumbs_dir(db.path)
    # Snapshot per-object inputs on this thread; workers never touch the DB.
    jobs = [(obj["id"], obj["clip_path"], obj["clip_name"], db.get_trim(obj))
            for obj in objs]

    def _compute(job):
        oid, cp, cname, trim = job
        if not cp or not Path(cp).exists():
            return oid, None
        try:
            feats, peak, diff, montage, crop = extract_features(cp, trim)
        except Exception as e:
            print(f"  ! recompute failed {cname}: {e}")
            return oid, None
        if not feats:
            return oid, None
        stem = Path(cname).stem
        thumb_p = peak_p = diff_p = crop_p = None
        if montage is not None:
            thumb_p = str(tdir / f"{stem}_montage.png"); cv2.imwrite(thumb_p, montage)
        if peak is not None:
            peak_p = str(tdir / f"{stem}_peak.png"); cv2.imwrite(peak_p, peak)
        if diff is not None:
            diff_p = str(tdir / f"{stem}_diff.png"); cv2.imwrite(diff_p, diff)
        if crop is not None:
            crop_p = str(tdir / f"{stem}_crop.png"); cv2.imwrite(crop_p, crop)
        return oid, (feats, thumb_p, peak_p, diff_p, crop_p, crop)

    def _flush_embeds(pending) -> None:
        if not pending:
            return
        vecs = embedder.embed_batch([c for _, c in pending])
        for (oid, _), v in zip(pending, vecs):
            if v is not None:
                db.conn.execute("UPDATE objects SET embedding=? WHERE id=?",
                                (v.astype(np.float32).tobytes(), oid))
        db.conn.commit()
        pending.clear()

    n_workers = workers or min(16, max(2, (os.cpu_count() or 4)))
    done = 0
    pending_crops: List[Tuple[int, np.ndarray]] = []
    with ThreadPoolExecutor(max_workers=n_workers) as ex:
        for i, (oid, payload) in enumerate(ex.map(_compute, jobs), 1):
            if payload is not None:
                feats, thumb_p, peak_p, diff_p, crop_p, crop = payload
                db.update_object(oid, feats, int(feats.get("n_frames", 0)),
                                 thumb_p, peak_p, diff_p, crop_p,
                                 embedding="__keep__")
                done += 1
                if embedder is not None and embedder.ok and crop is not None:
                    pending_crops.append((oid, crop))
                    if len(pending_crops) >= 32:
                        _flush_embeds(pending_crops)
            if progress_cb is not None:
                progress_cb(i, len(objs), "reprocessing")
            if i % 25 == 0 or i == len(objs):
                print(f"  reprocessed {i}/{len(objs)}  (ok {done})")
    if embedder is not None:
        _flush_embeds(pending_crops)
    print(f"Reprocess complete: {done}/{len(objs)} objects refreshed "
          f"(datablock blacked out, trims applied) [{n_workers} workers].")


def apply_config(db: DB) -> None:
    """Load persisted overlay-mask overrides into the module globals so feature
    extraction and blackout use the user's tuned region."""
    global OVERLAY_MASK_H_FRAC, OVERLAY_MASK_W_FRAC, OBJECT_CROP_SIZE
    h = db.get_config("overlay_h_frac")
    w = db.get_config("overlay_w_frac")
    cs = db.get_config("object_crop_size")
    if h is not None:
        try:
            OVERLAY_MASK_H_FRAC = float(h)
        except ValueError:
            pass
    if w is not None:
        try:
            OVERLAY_MASK_W_FRAC = float(w)
        except ValueError:
            pass
    if cs is not None:
        try:
            OBJECT_CROP_SIZE = int(float(cs))
        except ValueError:
            pass


def cmd_ingest_uploads(db: DB, uploads_dir: Path, progress_cb=None) -> None:
    """Ground-station side of the sneakernet loop. Takes a directory of clips +
    sidecar JSONs that the fleet nodes staged (copied off a USB drive), ingests
    the clips into the labeling DB, and attaches each node's prediction so the
    escalated objects land straight in the verify/unknown queue with the node's
    guess, OOD, and source node visible."""
    uploads = Path(uploads_dir)
    if not uploads.exists():
        print(f"Uploads dir not found: {uploads}"); return
    # 1) ingest the clips (idempotent; reuses the normal feature pipeline)
    cmd_scan(db, uploads, use_emb=False, progress_cb=progress_cb)
    # 2) attach the edge predictions from the sidecars
    sidecars = sorted(uploads.rglob("*.json"))
    attached = 0
    by_node: Dict[str, int] = {}
    for sc in sidecars:
        try:
            data = json.loads(sc.read_text())
        except Exception:
            continue
        clip_name = data.get("clip")
        if not clip_name:
            continue
        obj = db.conn.execute("SELECT id FROM objects WHERE clip_name=?",
                              (clip_name,)).fetchone()
        if obj is None:
            continue
        ver = int(data.get("model_version", 0))
        db.set_prediction(obj["id"], ver, data.get("label", "unknown"),
                          float(data.get("confidence", 0.0)),
                          float(data.get("ood", 1.0)),
                          data.get("proba", {}))
        node = data.get("node", "?")
        by_node[node] = by_node.get(node, 0) + 1
        attached += 1
    print(f"Ingested uploads from {uploads}: {attached} edge predictions attached.")
    for node, n in sorted(by_node.items()):
        print(f"    {node}: {n} clips")
    print("  -> open the workbench; these sit in the verify/unknown queue with "
          "the node's guess. Label, then train + export-model for the next drop.")


def cmd_classify(db: DB, model_dir: Path, progress_cb=None) -> None:
    mv = db.latest_model()
    if mv is None:
        print("No trained model yet — every object routes to the UNKNOWN queue "
              "(cold start). Label a seed set in the workbench, then `train`.")
        # still record a null prediction so the UI shows them as unknown
        ver = 0
        for obj in db.all_objects():
            db.set_prediction(obj["id"], ver, "unknown", 0.0, 1.0, {})
        return
    model = TriageModel.load(Path(mv["path"]))
    ver = mv["version"]
    counts = {"auto": 0, "verify": 0, "unknown": 0}
    objs = db.all_objects()
    # Build the full matrix first, then score everything in ONE batched call —
    # per-object predict_one paid the model-invocation + novelty-scan overhead
    # thousands of times over.
    xs_list, scored_ids = [], []
    for obj in objs:
        feats = json.loads(obj["features"]) if obj["features"] else {}
        emb = np.frombuffer(obj["embedding"], np.float32) if obj["embedding"] is not None else None
        if model.use_emb and emb is None:
            # model was trained with appearance features but this clip has none;
            # can't score it consistently -> leave it for the human queue.
            db.set_prediction(obj["id"], ver, "unknown", 0.0, 1.0, {})
            counts["unknown"] += 1
            continue
        xs_list.append(vectorize(feats, emb, model.use_emb))
        scored_ids.append(obj["id"])
    if xs_list:
        X = np.vstack(xs_list)
        labels, confs, oods, P = model.predict_batch(X)
        for n_done, oid in enumerate(scored_ids, 1):
            proba = {model.classes_[j]: float(P[n_done - 1, j])
                     for j in range(len(model.classes_))}
            db.set_prediction(oid, ver, labels[n_done - 1],
                              float(confs[n_done - 1]), float(oods[n_done - 1]), proba)
            counts[triage_route(labels[n_done - 1], float(confs[n_done - 1]),
                                float(oods[n_done - 1]))] += 1
            if progress_cb is not None:
                progress_cb(n_done, len(scored_ids), "classifying")
    print(f"Classified {db.count_objects()} objects with model v{ver}: "
          f"{counts['auto']} auto-categorized, {counts['verify']} to verify, "
          f"{counts['unknown']} unknown -> human queue.")


def _write_checksums(out: Path) -> None:
    """Write sha256 sums of every bundle file so a sneakernet copy can be
    verified on the node before it's trusted."""
    import hashlib
    lines = []
    for p in sorted(out.iterdir()):
        if not p.is_file() or p.name == "checksums.sha256":
            continue
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        lines.append(f"{h}  {p.name}")
    (out / "checksums.sha256").write_text("\n".join(lines) + "\n")


def _flatten_lgb_tree(node) -> Tuple[np.ndarray, ...]:
    """Flatten one lightgbm tree (nested dict) into parallel node arrays."""
    feat: List[int] = []; thr: List[float] = []; left: List[int] = []
    right: List[int] = []; val: List[float] = []; dleft: List[bool] = []

    def rec(nd) -> int:
        idx = len(feat)
        feat.append(-1); thr.append(0.0); left.append(-1); right.append(-1)
        val.append(0.0); dleft.append(True)
        if "leaf_value" in nd:
            val[idx] = float(nd["leaf_value"])
            return idx
        feat[idx] = int(nd["split_feature"])
        thr[idx] = float(nd["threshold"])
        dleft[idx] = bool(nd.get("default_left", True))
        left[idx] = rec(nd["left_child"])
        right[idx] = rec(nd["right_child"])
        return idx

    rec(node)
    return (np.array(feat, np.int32), np.array(thr, np.float64),
            np.array(left, np.int32), np.array(right, np.int32),
            np.array(val, np.float64), np.array(dleft, bool))


def export_model_bundle(db: DB, model_dir: Path, out_dir: Path,
                        ood_cap: int = 4000) -> bool:
    """Export the latest trained model as a portable, numpy-only bundle that the
    embedded fleet runs via pods_predict.EdgeModel (no sklearn/lightgbm needed on
    the node). Verifies the exported evaluator reproduces the trainer's
    predict_proba before writing the parity figure into the manifest."""
    mv = db.latest_model()
    if mv is None:
        print("No trained model to export. Train first."); return False
    model = TriageModel.load(Path(mv["path"]))
    if model.use_emb:
        print("Export is feature-only (edge has no DINOv3). Retrain without "
              "--embed to deploy to the fleet."); return False
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)

    manifest: Dict[str, Any] = {
        "format": "pods-edge-1",
        "model_version": mv["version"],
        "backend": model.backend,
        "classes": model.classes_,
        "feature_columns": FEATURE_COLUMNS,
        "standardizer": {"mu": model.scaler.mu.tolist(), "sd": model.scaler.sd.tolist()},
        "nn_ref_dist": model.nn_ref_dist,
        "thresholds": {"CONF_KNOWN": CONF_KNOWN, "CONF_REVIEW": CONF_REVIEW,
                       "OOD_FLAG": OOD_FLAG},
        "overlay_mask": {"h_frac": OVERLAY_MASK_H_FRAC, "w_frac": OVERLAY_MASK_W_FRAC},
        "object_crop_size": OBJECT_CROP_SIZE,
        "created_at": utcnow(),
    }

    # OOD reference: a (subsampled) copy of the standardized training points.
    Xs = model.train_Xs
    if Xs is not None and len(Xs) > ood_cap:
        idx = np.random.default_rng(0).choice(len(Xs), ood_cap, replace=False)
        Xs = Xs[idx]
    np.savez_compressed(out / "ood_ref.npz", Xs=Xs.astype(np.float32))

    if model.backend == "lightgbm":
        dm = model.clf.booster_.dump_model()
        K = len(model.classes_); multiclass = dm["num_class"] > 1
        feats = []; thrs = []; lefts = []; rights = []; vals = []; dlefts = []
        offsets = [0]; tree_class = []
        for ti, t in enumerate(dm["tree_info"]):
            f, th, l, r, v, dl = _flatten_lgb_tree(t["tree_structure"])
            feats.append(f); thrs.append(th); lefts.append(l); rights.append(r)
            vals.append(v); dlefts.append(dl)
            offsets.append(offsets[-1] + len(f))
            tree_class.append(ti % K if multiclass else 0)
        np.savez_compressed(
            out / "trees.npz",
            feat=np.concatenate(feats), thr=np.concatenate(thrs),
            left=np.concatenate(lefts), right=np.concatenate(rights),
            val=np.concatenate(vals), dleft=np.concatenate(dlefts),
            offsets=np.array(offsets, np.int64),
            tree_class=np.array(tree_class, np.int32))
        manifest["tree_format"] = {"num_class": dm["num_class"]}
    elif model.backend == "knn":
        np.savez_compressed(out / "exemplars.npz",
                            X=model.train_Xs.astype(np.float32), y=model.train_y)
    else:
        print(f"Backend '{model.backend}' can't be exported to a numpy bundle. "
              "Install lightgbm and retrain for fleet deployment "
              "(`pip install lightgbm`)."); return False

    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    # ---- parity check: bundle evaluator vs the trainer's own model ---------
    parity = _verify_bundle(model, out)
    manifest["parity_max_abs_diff"] = parity
    with open(out / "manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    _write_checksums(out)   # sneakernet integrity: nodes verify on load

    ok = parity < 1e-4
    print(f"Exported model v{mv['version']} [{model.backend}] -> {out}")
    print(f"  classes: {', '.join(model.classes_)}")
    print(f"  parity (bundle vs trainer, max |Δproba|): {parity:.2e} "
          f"{'OK' if ok else 'WARNING: mismatch!'}")
    if not ok:
        print("  ! Parity exceeded tolerance — do NOT deploy this bundle.")
    return ok


def _verify_bundle(model: "TriageModel", out: Path) -> float:
    """Compare pods_predict.EdgeModel proba against the trainer on training pts."""
    try:
        import pods_predict
    except Exception as e:
        print(f"  (parity skipped — pods_predict not importable: {e})")
        return 0.0
    em = pods_predict.EdgeModel.load(out)
    Xs = model.train_Xs
    n = min(300, len(Xs))
    sub = Xs[:n]
    if model.clf is not None:           # lightgbm / sklearn reference
        ref = model.clf.predict_proba(sub)
        ref_classes = list(model.clf.classes_)
    else:                               # knn reference (predict_one standardizes)
        ref_classes = model.classes_
        ref = np.zeros((n, len(ref_classes)))
        for i in range(n):
            x_raw = model.scaler.mu + model.scaler.sd * sub[i]
            _, _, _, pd = model.predict_one(x_raw)
            ref[i] = [pd[c] for c in ref_classes]
    got = np.vstack([[em._proba_std(sub[i].astype(np.float64))[em.classes.index(c)]
                      for c in ref_classes] for i in range(n)])
    return float(np.abs(ref - got).max())


def cmd_cluster(db: DB) -> int:
    """Cluster the UNKNOWN-routed objects so similar blobs can be batch-labeled.
    Returns the run_id."""
    targets = []
    feat_emb = []
    for obj in db.all_objects():
        # only cluster objects with no human label that route to unknown/verify
        if db.human_label(obj["id"]) is not None:
            continue
        p = db.latest_prediction(obj["id"])
        route = triage_route(p["pred_label"], p["confidence"], p["ood_score"]) if p else "unknown"
        if route == "auto":
            continue
        feats = json.loads(obj["features"]) if obj["features"] else {}
        emb = np.frombuffer(obj["embedding"], np.float32) if obj["embedding"] is not None else None
        targets.append(obj["id"])
        feat_emb.append((feats, emb))
    run_id = db.latest_cluster_run() + 1
    if len(targets) < 2:
        if targets:
            db.set_clusters(run_id, {targets[0]: 0})
        return run_id
    # embeddings must be all-or-nothing so every vector has the same length
    use_emb = all(e is not None for _, e in feat_emb)
    X = np.vstack([vectorize(f, e, use_emb) for f, e in feat_emb])
    Xs = _NumpyStandardizer().fit(X).transform(X)
    k = max(2, min(24, int(math.sqrt(len(targets)))))
    if _HAVE_HDBSCAN and len(targets) >= 6:
        lab = hdbscan.HDBSCAN(min_cluster_size=2).fit_predict(Xs)
        backend = "hdbscan"
    elif _HAVE_SKLEARN:
        lab = AgglomerativeClustering(n_clusters=k).fit_predict(Xs)
        backend = "agglomerative"
    else:
        lab = _np_kmeans(Xs, k)
        backend = "numpy-kmeans"
        print("[cluster] scikit-learn/hdbscan not found — using numpy k-means "
              "fallback. `pip install scikit-learn` for better clustering.")
    db.set_clusters(run_id, {targets[i]: int(lab[i]) for i in range(len(targets))})
    nclust = len(set(int(x) for x in lab if x >= 0))
    print(f"Clustered {len(targets)} unknown objects into {nclust} groups "
          f"[{backend}] (run {run_id}).")
    return run_id


def cmd_train(db: DB, model_dir: Path) -> None:
    rows = db.training_rows()
    if len(rows) < 4:
        print(f"Only {len(rows)} labeled examples — label more before training "
              f"(need a handful per class to start).")
        return
    use_emb = bool(rows) and all(emb is not None for _, emb, _, _ in rows)
    X, y, w = [], [], []
    for feats, emb, label, is_corr in rows:
        X.append(vectorize(feats, emb, use_emb))
        y.append(label)
        w.append(3.0 if is_corr else 1.0)   # up-weight human corrections
    X = np.vstack(X); w = np.array(w, dtype=np.float32)
    model = TriageModel(); model.use_emb = use_emb
    metrics = model.fit(X, y, sample_weight=w)
    model_dir.mkdir(parents=True, exist_ok=True)
    ver = db.current_model_version() + 1
    mpath = model_dir / f"triage_v{ver}.pkl"
    model.save(mpath)
    db.register_model(str(mpath), model.backend, len(y), model.classes_, metrics)
    print(f"Trained model v{ver} [{metrics['backend']}] on {len(y)} examples "
          f"({len(model.classes_)} classes). train_acc={metrics['train_acc']:.3f}")
    print(f"  classes: {', '.join(model.classes_)}")
    print("  -> run `classify` to re-score the dataset with the new model.")


def cmd_stats(db: DB) -> None:
    total = db.count_objects()
    labeled = sum(1 for o in db.all_objects() if db.human_label(o["id"]) is not None)
    by_label: Dict[str, int] = {}
    by_route = {"auto": 0, "verify": 0, "unknown": 0, "human": 0}
    for o in db.all_objects():
        lbl, src, conf = db.current_label(o["id"])
        if src in ("human", "corrected"):
            by_route["human"] += 1
            by_label[lbl] = by_label.get(lbl, 0) + 1
        else:
            p = db.latest_prediction(o["id"])
            if p:
                by_route[triage_route(p["pred_label"], p["confidence"], p["ood_score"])] += 1
                by_label[lbl or "unlabeled"] = by_label.get(lbl or "unlabeled", 0) + 1
    mv = db.latest_model()
    print(f"\n{APP_NAME} — dataset summary")
    print("=" * 52)
    print(f"  objects ingested : {total}")
    print(f"  human-labeled    : {labeled}")
    print(f"  routing          : auto={by_route['auto']}  verify={by_route['verify']}"
          f"  unknown={by_route['unknown']}  human={by_route['human']}")
    print(f"  model            : " + (f"v{mv['version']} [{mv['backend']}], "
          f"{mv['n_train']} train" if mv else "none (cold start)"))
    print("  label distribution:")
    for lbl, c in sorted(by_label.items(), key=lambda kv: -kv[1]):
        print(f"     {lbl:<16} {c}")
    print()


def cmd_export(db: DB, out_dir: Path) -> None:
    """Export a clean training dataset: per-class folders of peak crops + a
    manifest CSV (features + label). Overlay region already masked in features;
    crops are the raw peak frame (caller can crop the overlay if desired)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    import csv
    manifest = out_dir / "manifest.csv"
    n = 0
    with open(manifest, "w", newline="") as fh:
        wtr = csv.writer(fh)
        wtr.writerow(["object_id", "clip_name", "label", "source"] + FEATURE_COLUMNS)
        for o in db.all_objects():
            h = db.human_label(o["id"])
            if h is None or h["label"] == "unknown":
                continue
            feats = json.loads(o["features"]) if o["features"] else {}
            cls_dir = out_dir / h["label"]; cls_dir.mkdir(exist_ok=True)
            if o["peak_path"] and Path(o["peak_path"]).exists() and _HAVE_CV2:
                import shutil
                shutil.copy(o["peak_path"], cls_dir / f"{o['id']}_{o['clip_name']}.png")
            wtr.writerow([o["id"], o["clip_name"], h["label"], h["source"]] +
                         [feats.get(c, 0.0) for c in FEATURE_COLUMNS])
            n += 1
    print(f"Exported {n} labeled examples to {out_dir} (manifest: {manifest})")


# ============================================================================
# tkinter Workbench (dark / low-luminance) — efficient keyboard-driven labeling
# ============================================================================

def launch_ui(db: DB, model_dir: Path) -> None:
    try:
        import tkinter as tk
        from tkinter import ttk, simpledialog, messagebox
        from PIL import Image, ImageTk
    except Exception as e:
        print(f"UI requires tkinter + Pillow: {e}")
        return

    # ---- dark theme palette (night-vision friendly) ----------------------
    BG = "#0a0c10"; PANEL = "#11151c"; FG = "#9fb4c8"; DIM = "#5b6b7c"
    ACCENT = "#d23b3b"; OK = "#3ad26a"; WARN = "#d2a13a"; SEL = "#1d2733"

    run_id = db.latest_cluster_run()
    if run_id == 0:
        run_id = cmd_cluster(db)

    # build the work queue: unknown/verify objects with no human label,
    # ordered by cluster so similar items sit together for batch labeling.
    def build_queue() -> List[sqlite3.Row]:
        items = []
        for o in db.all_objects():
            if db.human_label(o["id"]) is not None:
                continue
            p = db.latest_prediction(o["id"])
            route = triage_route(p["pred_label"], p["confidence"], p["ood_score"]) if p else "unknown"
            if route == "auto":
                continue
            items.append(o)
        items.sort(key=lambda o: (db.cluster_of(o["id"], run_id) if db.cluster_of(o["id"], run_id) is not None else 9999, o["id"]))
        return items

    queue = build_queue()

    root = tk.Tk()
    root.title(APP_NAME)
    root.configure(bg=BG)
    root.geometry("1180x820")

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("TFrame", background=BG)
    style.configure("Panel.TFrame", background=PANEL)
    style.configure("TLabel", background=BG, foreground=FG, font=("Consolas", 10))
    style.configure("Dim.TLabel", background=PANEL, foreground=DIM, font=("Consolas", 9))
    style.configure("Head.TLabel", background=PANEL, foreground=FG, font=("Consolas", 12, "bold"))
    style.configure("TButton", background=PANEL, foreground=FG)

    state = {"idx": 0, "thumb": None, "mode": "label"}  # mode: label | review

    # ---------- layout ----------
    top = ttk.Frame(root, style="Panel.TFrame"); top.pack(fill="x")
    title = ttk.Label(top, text=APP_NAME, style="Head.TLabel"); title.pack(side="left", padx=12, pady=8)
    status = ttk.Label(top, text="", style="Dim.TLabel"); status.pack(side="right", padx=12)

    body = ttk.Frame(root, style="TFrame"); body.pack(fill="both", expand=True)

    # image canvas (left)
    canvas = tk.Canvas(body, bg=BG, highlightthickness=0, width=820)
    canvas.pack(side="left", fill="both", expand=True, padx=8, pady=8)

    # side panel (right): info + taxonomy hotkeys
    side = ttk.Frame(body, style="Panel.TFrame", width=320); side.pack(side="right", fill="y")
    side.pack_propagate(False)
    info = ttk.Label(side, text="", style="Dim.TLabel", justify="left", anchor="nw")
    info.pack(fill="x", padx=12, pady=10)

    ttk.Label(side, text="LABELS  (press key)", style="Head.TLabel").pack(anchor="w", padx=12, pady=(8, 2))
    tax_frame = ttk.Frame(side, style="Panel.TFrame"); tax_frame.pack(fill="x", padx=12)

    hotmap: Dict[str, str] = {}

    def refresh_taxonomy() -> None:
        for w in tax_frame.winfo_children():
            w.destroy()
        hotmap.clear()
        for row in db.taxonomy():
            hk = row["hotkey"] or ""
            if hk:
                hotmap[hk] = row["label"]
            ttk.Label(tax_frame, text=f"  [{hk}]  {row['label']}", style="Dim.TLabel").pack(anchor="w")

    refresh_taxonomy()

    helptxt = ("\nKEYS\n"
               "  digit  assign that label\n"
               "  →/←    next / prev object\n"
               "  b      batch-label whole cluster\n"
               "  a      accept AI label (review)\n"
               "  c      correct AI label (review)\n"
               "  n      new label class\n"
               "  r      toggle label/review mode\n"
               "  t      train model now\n"
               "  s      skip (leave unlabeled)\n"
               "  q      quit")
    ttk.Label(side, text=helptxt, style="Dim.TLabel", justify="left").pack(anchor="w", padx=12, pady=8)

    def load_thumb(obj: sqlite3.Row) -> Optional["ImageTk.PhotoImage"]:
        path = obj["thumb_path"] or obj["peak_path"]
        if not path or not Path(path).exists():
            return None
        img = Image.open(path)
        cw = max(400, canvas.winfo_width() or 800)
        ch = max(300, canvas.winfo_height() or 700)
        img.thumbnail((cw - 20, ch - 20))
        return ImageTk.PhotoImage(img)

    def queue_for_mode() -> List[sqlite3.Row]:
        if state["mode"] == "review":
            # AI-labeled, mid/high confidence, not yet human-verified
            out = []
            for o in db.all_objects():
                if db.human_label(o["id"]) is not None:
                    continue
                p = db.latest_prediction(o["id"])
                if p and p["pred_label"] != "unknown" and p["confidence"] >= CONF_REVIEW:
                    out.append(o)
            return out
        return build_queue()

    def render() -> None:
        q = queue_for_mode()
        if not q:
            canvas.delete("all")
            canvas.create_text(410, 350, text="Queue empty — nothing to label here.",
                               fill=DIM, font=("Consolas", 14))
            info.config(text="")
            status.config(text=f"mode={state['mode']}  |  0 in queue")
            return
        state["idx"] %= len(q)
        obj = q[state["idx"]]
        canvas.delete("all")
        ph = load_thumb(obj)
        state["thumb"] = ph
        if ph is not None:
            canvas.create_image((canvas.winfo_width() or 820) // 2,
                                (canvas.winfo_height() or 700) // 2,
                                image=ph, anchor="center")
        else:
            canvas.create_text(410, 350, text="(no thumbnail)", fill=DIM)
        feats = json.loads(obj["features"]) if obj["features"] else {}
        p = db.latest_prediction(obj["id"])
        cl = db.cluster_of(obj["id"], run_id)
        ai = f"{p['pred_label']} ({p['confidence']:.2f}) ood={p['ood_score']:.2f}" if p else "—"
        info.config(text=(
            f"id        {obj['id']}\n"
            f"clip      {obj['clip_name']}\n"
            f"mode      {obj['mode']}   track {obj['track_id']}\n"
            f"frames    {obj['frame_start']}–{obj['frame_end']}\n"
            f"cluster   {cl}\n"
            f"AI guess  {ai}\n"
            f"------ features ------\n"
            f"speed     {feats.get('speed_mean',0):.2f}±{feats.get('speed_std',0):.2f}\n"
            f"straight  {feats.get('straightness',0):.2f}  lin {feats.get('linearity',0):.2f}\n"
            f"turn      {feats.get('turn_mean',0):.3f}\n"
            f"flash     str {feats.get('flash_strength',0):.2f} per {feats.get('flash_period',0):.0f}\n"
            f"psf_r     {feats.get('psf_radius',0):.2f}  duty {feats.get('duty_cycle',0):.2f}\n"
            f"color RGB {feats.get('r_frac',0):.2f}/{feats.get('g_frac',0):.2f}/{feats.get('b_frac',0):.2f}\n"
        ))
        status.config(text=f"mode={state['mode']}  |  {state['idx']+1}/{len(q)} in queue")

    # ---------- actions ----------
    def assign(label: str) -> None:
        q = queue_for_mode()
        if not q:
            return
        obj = q[state["idx"]]
        prev = None
        if state["mode"] == "review":
            p = db.latest_prediction(obj["id"])
            prev = p["pred_label"] if p else None
            correction = (prev is not None and prev != label)
            db.add_human_label(obj["id"], label, correction=correction, prev_label=prev)
        else:
            db.add_human_label(obj["id"], label)
        render()

    def accept_ai() -> None:
        if state["mode"] != "review":
            return
        q = queue_for_mode()
        if not q:
            return
        obj = q[state["idx"]]
        p = db.latest_prediction(obj["id"])
        if p:
            db.add_human_label(obj["id"], p["pred_label"])  # confirm as ground truth
        render()

    def batch_label_cluster() -> None:
        q = queue_for_mode()
        if not q:
            return
        obj = q[state["idx"]]
        cl = db.cluster_of(obj["id"], run_id)
        if cl is None:
            messagebox.showinfo("Batch", "This object has no cluster.")
            return
        label = simpledialog.askstring("Batch label",
                                       f"Label ALL unlabeled objects in cluster {cl} as:")
        if not label:
            return
        # ensure class exists
        if label not in [r["label"] for r in db.taxonomy()]:
            db.add_label_class(label)
            refresh_taxonomy()
        cnt = 0
        for o in db.all_objects():
            if db.human_label(o["id"]) is not None:
                continue
            if db.cluster_of(o["id"], run_id) == cl:
                db.add_human_label(o["id"], label)
                cnt += 1
        messagebox.showinfo("Batch", f"Labeled {cnt} objects in cluster {cl} as '{label}'.")
        render()

    def new_class() -> None:
        label = simpledialog.askstring("New class", "New label name:")
        if not label:
            return
        hk = simpledialog.askstring("Hotkey", f"Single-key hotkey for '{label}' (optional):")
        db.add_label_class(label, hk.strip()[:1] if hk else None)
        refresh_taxonomy()

    def toggle_mode() -> None:
        state["mode"] = "review" if state["mode"] == "label" else "label"
        state["idx"] = 0
        render()

    def do_train() -> None:
        status.config(text="training…")
        root.update_idletasks()
        def worker():
            try:
                cmd_train(db, model_dir)
                cmd_classify(db, model_dir)
            except Exception as e:
                print("train error:", e)
            root.after(0, lambda: (rebuild_clusters(), render()))
        threading.Thread(target=worker, daemon=True).start()

    def rebuild_clusters() -> None:
        nonlocal run_id
        run_id = cmd_cluster(db)

    def nxt(_=None): state["idx"] += 1; render()
    def prv(_=None): state["idx"] -= 1; render()
    def skip(_=None): nxt()

    def on_key(ev) -> None:
        k = ev.keysym.lower()
        ch = ev.char
        if ch and ch in hotmap:
            assign(hotmap[ch]); return
        if k in ("right", "space"): nxt()
        elif k == "left": prv()
        elif k == "b": batch_label_cluster()
        elif k == "a": accept_ai()
        elif k == "c": new_class()  # 'c'orrect -> pick/define a class then assign
        elif k == "n": new_class()
        elif k == "r": toggle_mode()
        elif k == "t": do_train()
        elif k == "s": skip()
        elif k == "q": root.destroy()

    root.bind("<Key>", on_key)
    canvas.bind("<Configure>", lambda e: render())
    render()
    root.mainloop()


# ============================================================================
# Self-test (headless): synth clips, run scan->cluster->label->train->classify
# ============================================================================

def cmd_self_test() -> None:
    if not _HAVE_CV2:
        print("self-test needs OpenCV."); return
    import tempfile, shutil
    work = Path(tempfile.mkdtemp(prefix="skylabel_"))
    clips = work / "clips"; clips.mkdir()
    print(f"[self-test] synth clips in {clips}")

    def write_clip(name, mover):
        path = clips / name
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(str(path), fourcc, 30.0, (384, 384))
        for fi in range(20):
            frame = np.full((384, 384, 3), 12, np.uint8)
            cv2.rectangle(frame, (250, 320), (384, 384), (20, 20, 20), -1)  # overlay corner
            cv2.putText(frame, "ID0 N", (256, 360), cv2.FONT_HERSHEY_PLAIN, 1, (0, 180, 0), 1)
            x, y, color, rad = mover(fi)
            cv2.circle(frame, (int(x), int(y)), rad, color, -1)
            vw.write(frame)
        vw.release()

    # satellite: straight steady; aircraft: straight w/ blinking; bug: erratic; hot pixel: static
    write_clip("NIGHT_track0001_f000-019.mp4",
               lambda fi: (60 + fi * 12, 60 + fi * 12, (200, 200, 210), 3))
    write_clip("NIGHT_track0002_f000-019.mp4",
               lambda fi: (50 + fi * 10, 300 - fi * 6,
                           (40, 40, 255) if fi % 4 == 0 else (90, 90, 120), 4))
    write_clip("DAY_track0003_f000-019.mp4",
               lambda fi: (180 + 40 * math.sin(fi), 180 + 40 * math.cos(fi * 1.3),
                           (120, 200, 120), 5))
    write_clip("NIGHT_track0004_f000-019.mp4",
               lambda fi: (200, 200, (230, 230, 230), 2))  # hot pixel: no motion
    # a couple more per class so training has >=2/class
    write_clip("NIGHT_track0005_f000-019.mp4",
               lambda fi: (70 + fi * 11, 50 + fi * 13, (205, 205, 215), 3))
    write_clip("NIGHT_track0006_f000-019.mp4",
               lambda fi: (40 + fi * 9, 320 - fi * 7,
                           (40, 40, 255) if fi % 4 == 0 else (90, 90, 120), 4))
    write_clip("DAY_track0007_f000-019.mp4",
               lambda fi: (190 + 45 * math.sin(fi * 1.1), 190 + 45 * math.cos(fi),
                           (120, 200, 120), 5))
    write_clip("NIGHT_track0008_f000-019.mp4",
               lambda fi: (200, 200, (235, 235, 235), 2))

    dbp = work / "db" / "sky.sqlite3"
    db = DB(dbp)
    model_dir = work / "models"

    print("[self-test] scan"); cmd_scan(db, clips, use_emb=False)
    print("[self-test] classify (cold)"); cmd_classify(db, model_dir)
    print("[self-test] cluster"); cmd_cluster(db)

    # simulate a human labeling seed set
    seed = {
        "NIGHT_track0001": "satellite", "NIGHT_track0005": "satellite",
        "NIGHT_track0002": "aircraft",  "NIGHT_track0006": "aircraft",
        "DAY_track0003": "bird",        "DAY_track0007": "bird",
        "NIGHT_track0004": "hot_pixel", "NIGHT_track0008": "hot_pixel",
    }
    for o in db.all_objects():
        key = o["clip_name"].rsplit("_f", 1)[0]
        if key in seed:
            db.add_human_label(o["id"], seed[key])
    print(f"[self-test] seeded {len(seed)} human labels")

    print("[self-test] train"); cmd_train(db, model_dir)
    print("[self-test] re-classify"); cmd_classify(db, model_dir)
    cmd_stats(db)

    # validate predictions on the labeled set
    model = TriageModel.load(Path(db.latest_model()["path"]))
    correct = 0; total = 0
    for o in db.all_objects():
        h = db.human_label(o["id"])
        if not h:
            continue
        feats = json.loads(o["features"]); 
        x = vectorize(feats, None, model.use_emb)
        lab, conf, ood, _ = model.predict_one(x)
        total += 1; correct += int(lab == h["label"])
    print(f"[self-test] resubstitution accuracy: {correct}/{total}")
    db.close()
    shutil.rmtree(work, ignore_errors=True)
    print("[self-test] OK — pipeline ran end to end.")


# ============================================================================
# CLI
# ============================================================================

def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=APP_NAME)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB, help="sqlite db path")
    ap.add_argument("--models", type=Path, default=None, help="model dir (default: <db>/../models)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan", help="ingest clips + extract features")
    p_scan.add_argument("--clips", type=Path, required=True)
    p_scan.add_argument("--embed", action="store_true", help="also compute DINOv3 embeddings")

    sub.add_parser("classify", help="auto-label known objects, route unknowns")
    sub.add_parser("cluster", help="cluster unknown objects for batch labeling")
    sub.add_parser("label", help="launch the tkinter labeling workbench")
    sub.add_parser("train", help="retrain the triage model from human labels")
    sub.add_parser("stats", help="dataset / model summary")
    sub.add_parser("self-test", help="headless end-to-end pipeline test")
    p_rep = sub.add_parser("reprocess", help="regenerate features+imagery for all "
                           "objects (strip datablock, apply trims)")
    p_rep.add_argument("--embed", action="store_true", help="also recompute embeddings")
    p_exp = sub.add_parser("export", help="export labeled training dataset")
    p_exp.add_argument("--out", type=Path, required=True)
    p_em = sub.add_parser("export-model", help="export portable numpy model bundle "
                          "for the embedded fleet (pods_edge)")
    p_em.add_argument("--out", type=Path, required=True)
    p_ing = sub.add_parser("ingest-uploads", help="ingest clips+sidecars returned "
                           "from fleet nodes (sneakernet) into the labeling queue")
    p_ing.add_argument("--uploads", type=Path, required=True)
    p_cln = sub.add_parser("cleanup", help="find/remove 'ghost' objects whose "
                           "source clip no longer exists on disk")
    p_cln.add_argument("--delete", action="store_true",
                       help="actually remove ghost rows + their orphaned thumbnail "
                            "images (default is a dry-run report only)")

    args = ap.parse_args(argv)

    if args.cmd == "self-test":
        cmd_self_test(); return 0

    db = DB(args.db)
    apply_config(db)
    model_dir = args.models or (Path(args.db).parent / "models")
    try:
        if args.cmd == "scan":
            cmd_scan(db, args.clips, use_emb=args.embed)
        elif args.cmd == "classify":
            cmd_classify(db, model_dir)
        elif args.cmd == "cluster":
            cmd_cluster(db)
        elif args.cmd == "label":
            launch_ui(db, model_dir)
        elif args.cmd == "train":
            cmd_train(db, model_dir)
        elif args.cmd == "stats":
            cmd_stats(db)
        elif args.cmd == "reprocess":
            cmd_reprocess(db, use_emb=args.embed)
        elif args.cmd == "export":
            cmd_export(db, args.out)
        elif args.cmd == "export-model":
            export_model_bundle(db, model_dir, args.out)
        elif args.cmd == "ingest-uploads":
            cmd_ingest_uploads(db, args.uploads)
        elif args.cmd == "cleanup":
            summary = cmd_cleanup(db, delete=args.delete)
            if not args.delete:
                print(f"Found {summary['n_ghosts']} ghost object(s) "
                      f"(clip no longer on disk):")
                for g in summary["ghosts"][:50]:
                    print(f"  id={g['id']:<6} {g['clip_name']}  ->  {g['clip_path']}")
                if summary["n_ghosts"] > 50:
                    print(f"  \u2026 and {summary['n_ghosts'] - 50} more")
                if summary["n_ghosts"]:
                    print("\nRun again with --delete to remove these rows + their "
                          "orphaned thumbnail images.")
            else:
                print(f"Removed {summary['n_deleted']} ghost object(s) and "
                      f"{summary['n_files_removed']} orphaned image file(s).")
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
