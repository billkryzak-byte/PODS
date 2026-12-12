#!/usr/bin/env python3
"""
Dwarf 3 Controller + PODS Detection — Combined Application
=========================================================
Embeds the PODS (ProPixel Optical Detection System) detection engine into the Dwarf 3
controller GUI.

Layout (left → right):
    ┌─────────────┬──────────────────────┬────────────────────┐
    │ DWARF        │   TELE  (ch0/stream0)│  PODS DETECTION     │
    │ CONTROL RAIL │   ──────────────────  │  ── TELE ──        │
    │ (unchanged)  │   WIDE  (ch1/stream0)│  ── WIDE ──        │
    │              │                      │  ── OVERLAY ──     │
    └─────────────┴──────────────────────┴────────────────────┘

The two RTSP video panes that the controller already decodes (tele + wide)
are fed straight into independent PODS detection pipelines. Every decoded
frame is processed on a per-lens worker thread; the annotated frame (track
boxes, trails, leader lines, datablocks, HUD) is rendered back into
the same pane, and the live stats appear in the PODS panel on the right.

This module reuses the original scripts unchanged:
    dcnt.py   — telescope control, protocol, video panes, joystick, pointing
    PODS.py    — detection math, tracking, clip writing, overlay drawing

Run it exactly like dcnt.py:
    python do.py

Detection prefers a CUDA GPU + a CUDA PyTorch build for speed, but now falls
back to CPU automatically if no GPU is found (much slower on 4K footage —
lower Analysis Scale is recommended). The controller itself (joystick,
video panes, FTP) never required a GPU and always works regardless.
"""

from __future__ import annotations

import argparse
import copy
import logging
import math
import queue
import subprocess
import sys
import threading
import time
import traceback
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

try:
    from PIL import Image as _PILImage, ImageDraw as _PILImageDraw, ImageFont as _PILImageFont
    _PIL_OK = True
except Exception:
    _PIL_OK = False

# ── Import the controller (safe: it only runs under __main__) ───────────────
import dcnt
from dcnt import (BG, PANEL, ACCENT, ACLT, BTNBG, BTNFG, BTNACT,
                  TXT, TXTBR, GREEN, RED, ORANGE, YELLOW, PURPLE,
                  FM, FT, FL, FS, FSB)
import tkinter as tk
from tkinter import ttk
from tkinter import messagebox

# ── Live-detect HUD overlay (top-left readout on TELE/WIDE panes) ───────────
# Plain crisp text, no panel/box/pill — night mode is white-on-black-outline,
# day mode is black-on-white-outline (readable against a bright sky). Text is
# PIL-rendered (real anti-aliased font) with an automatic cv2 fallback if PIL
# isn't available. A single font is loaded once and cached.
_HUD_MARGIN = 14
_HUD_LINE_H = 22
_HUD_LOCK = threading.Lock()
_HUD_FONT = None  # lazily loaded, cached


def _hud_font_path():
    """Windows-first font search. Falls back to PIL's bundled default font
    if nothing is found (e.g. running headless on Linux)."""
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
    with _HUD_LOCK:
        if _HUD_FONT is not None:
            return _HUD_FONT
        path = _hud_font_path()
        try:
            _HUD_FONT = (_PILImageFont.truetype(str(path), 16) if path
                        else _PILImageFont.load_default())
        except Exception:
            _HUD_FONT = _PILImageFont.load_default()
        return _HUD_FONT


def render_hud_overlay(panel: "np.ndarray", frame_idx: int, warmup_total: int,
                       threshold: float, fps: float, active_n: int,
                       written_n: int, name: str = "",
                       day_mode: bool = False) -> None:
    """Draw a plain, crisp text HUD in the top-left of `panel` (BGR, in
    place). White text w/ black outline at night; black text w/ white
    outline in day mode, for legibility against a bright sky."""
    is_warmup = frame_idx < warmup_total
    status = f"WARMUP {frame_idx}/{warmup_total}" if is_warmup else "ACTIVE"
    lines = [
        f"{(name or 'DETECT').upper()}  FRAME {frame_idx}  [{status}]",
        f"THRESHOLD {threshold:.4f}",
        f"FPS {fps:.1f}",
        f"ACTIVE {active_n}   WRITTEN {written_n}",
    ]
    if not _PIL_OK:
        _render_hud_overlay_cv2(panel, lines, day_mode)
        return

    fill_rgb = (0, 0, 0) if day_mode else (255, 255, 255)
    stroke_rgb = (255, 255, 255) if day_mode else (0, 0, 0)
    font = _get_hud_font()

    x0, y0 = _HUD_MARGIN, _HUD_MARGIN
    w = min(panel.shape[1] - x0, 360)
    h = min(panel.shape[0] - y0, _HUD_LINE_H * len(lines) + 8)
    if w <= 0 or h <= 0:
        return
    img = _PILImage.new("RGBA", (w, h), (0, 0, 0, 0))
    d = _PILImageDraw.Draw(img)
    for i, line in enumerate(lines):
        d.text((2, 2 + i * _HUD_LINE_H), line, font=font,
              fill=fill_rgb, stroke_width=2, stroke_fill=stroke_rgb)

    rgba = np.asarray(img)
    alpha = (rgba[:, :, 3:4].astype(np.float32) / 255.0)
    rgb_bgr = rgba[:, :, [2, 1, 0]].astype(np.float32)
    region = panel[y0:y0 + h, x0:x0 + w].astype(np.float32)
    panel[y0:y0 + h, x0:x0 + w] = (rgb_bgr * alpha + region * (1 - alpha)).astype(np.uint8)


def _render_hud_overlay_cv2(panel, lines, day_mode):
    """cv2-only fallback (no PIL available) — same plain-text, day/night
    outline treatment, using the classic double-pass putText trick."""
    fill = (0, 0, 0) if day_mode else (255, 255, 255)
    stroke = (255, 255, 255) if day_mode else (0, 0, 0)
    font = cv2.FONT_HERSHEY_SIMPLEX
    x0, y0 = _HUD_MARGIN, _HUD_MARGIN
    for i, line in enumerate(lines):
        y = y0 + 16 + i * _HUD_LINE_H
        cv2.putText(panel, line, (x0, y), font, 0.5, stroke, 3, cv2.LINE_AA)
        cv2.putText(panel, line, (x0, y), font, 0.5, fill, 1, cv2.LINE_AA)


# Dwarf 3 on-board file access is via FTP (anonymous), not HTTP — confirmed from
# DWARFLAB docs / the dwarfAlp project ("onboard FTP album"). In AP mode the
# device is ftp://192.168.88.1; in STA mode it's the assigned IP. Recordings live
# under the Videos folder; stacks under Astronomy, etc.
DWARF_FTP_PORT = 21

# ── do.py defaults / AutoCollect tuning ─────────────────────────────────────
# Named sensitivity presets shown in the Sensitivity dropdowns (TELE/WIDE
# panels + the AutoCollect DETECTION block). Replaces the old continuous
# manual-threshold slider with a fixed set of operator-friendly levels.
SENSITIVITY_LEVELS = [
    ("Extreme", 0.01),
    ("High",    0.02),
    ("Normal",  0.04),
    ("Low",     0.06),
    ("Minimal", 0.10),
]
SENSITIVITY_BY_NAME = dict(SENSITIVITY_LEVELS)
DEFAULT_SENSITIVITY = "Normal"
# Default per-lens detection threshold used by the base detector args
# (overrides PODS' own DEFAULT_THRESHOLD). Kept in sync with the "Normal"
# sensitivity preset above.
DO_DEFAULT_THRESHOLD = SENSITIVITY_BY_NAME[DEFAULT_SENSITIVITY]
# Day mode is the default capture mode for both lenses on launch.
DO_DEFAULT_DAY_MODE = True

# AutoCollect: record-only duty cycle (no detection).
AC_RECORD_SECONDS = 15 * 60      # default per-cycle record length (dropdown overrides)
AC_CYCLE_MINUTES = (1, 5, 10, 15, 20)  # selectable per-cycle durations (minutes)
AC_PAUSE_SECONDS = 5             # idle gap after stopping, before listing/DL
AC_BATTERY_FLOOR = 10            # stop + grab last file at/below this battery %
AC_BATTERY_POLL_SECONDS = 30     # how often to sample battery while recording
AC_SIZE_SETTLE_SECONDS = 2.5     # a recording is "ready" once its FTP size holds
                                 # steady across this gap (device finished writing)
AC_FINAL_SWEEPS = 4              # extra listing passes after the last cycle to
                                 # catch a still-finalizing final recording
AC_FINAL_GRAB_POLL_MS = 500      # how often _ac_begin_final_grab re-checks
                                 # for an in-progress download to clear
AC_FINAL_GRAB_MAX_WAIT_S = 20    # give up waiting on a download after this
                                 # long and start the final sweep anyway,
                                 # rather than polling _dl_busy forever
AC_BASELINE_FALLBACK_SECONDS = 30  # if the pre-run baseline listing hangs past
                                 # this, start recording anyway (see _ac_start)
AC_OVERLAP_START_DELAY_SECONDS = 5  # once a mid-run FTP download kicks off,
                                 # wait this long and then start the NEXT
                                 # recording cycle instead of waiting for the
                                 # transfer to finish — recording and download
                                 # now overlap instead of running back-to-back
AC_VIDEO_EXTS = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".ts")
# The Dwarf records videos into this onboard folder, not the FTP root. AutoCollect
# targets it directly (with fallbacks) so it doesn't depend on where the DWARF
# FILES browser is pointed.
AC_RECORDINGS_PATH = "/Videos"

# ── Common output folder structure ──────────────────────────────────────────
# Everything is rooted relative to the folder the script is launched from
# (matches dcnt.py's "logs" dir and PODS.py's own relative-output convention).
#   ./LiveDetect/                  — live TELE/WIDE detection (StreamDetector) runs
#   ./AutoCollect/downloads/       — recordings pulled from the Dwarf during AutoCollect
#   ./AutoCollect/detect/          — PODS detection runs over those downloaded files
#   ./DownloadAnalyze/downloads/   — recordings pulled by the DOWNLOAD & ANALYZE /
#                                    DOWNLOAD ONLY panel (a one-shot, non-recording
#                                    counterpart to AutoCollect). Files already
#                                    present here are treated as already-downloaded
#                                    and skipped on the next run.
#   ./DownloadAnalyze/detect/      — PODS detection runs over those downloads
LIVEDETECT_DIR = Path("./LiveDetect")
AUTOCOLLECT_DIR = Path("./AutoCollect")
AUTOCOLLECT_DOWNLOADS_DIR = AUTOCOLLECT_DIR / "downloads"
AUTOCOLLECT_DETECT_DIR = AUTOCOLLECT_DIR / "detect"
DOWNLOAD_ANALYZE_DIR = Path("./DownloadAnalyze")
DOWNLOAD_ANALYZE_DOWNLOADS_DIR = DOWNLOAD_ANALYZE_DIR / "downloads"
DOWNLOAD_ANALYZE_DETECT_DIR = DOWNLOAD_ANALYZE_DIR / "detect"

# ── Logging ─────────────────────────────────────────────────────────────────
# A real on-disk log is always written (INFO). Launching with `-debug` raises it
# to DEBUG (verbose AutoCollect tracing) and also echoes to the console + the
# in-app COMMS LOG.
DEBUG = False
LOGGER = logging.getLogger("do")


def setup_logging(debug: bool) -> Path:
    """Configure the file logger and return the log-file path."""
    global DEBUG
    DEBUG = debug
    log_dir = Path("logs")
    try:
        log_dir.mkdir(exist_ok=True)
    except Exception:
        log_dir = Path(".")
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = log_dir / f"do_{stamp}.log"
    level = logging.DEBUG if debug else logging.INFO
    LOGGER.setLevel(level)
    for h in list(LOGGER.handlers):
        LOGGER.removeHandler(h)
    fmt = logging.Formatter(
        "%(asctime)s.%(msecs)03d %(levelname)-7s %(threadName)-10s %(message)s",
        datefmt="%H:%M:%S")
    try:
        fh = logging.FileHandler(log_path, encoding="utf-8")
        fh.setLevel(level)
        fh.setFormatter(fmt)
        LOGGER.addHandler(fh)
    except Exception:
        pass
    if debug:
        sh = logging.StreamHandler(sys.stdout)
        sh.setLevel(level)
        sh.setFormatter(fmt)
        LOGGER.addHandler(sh)
    LOGGER.propagate = False
    LOGGER.info("logging started (debug=%s) → %s", debug, log_path)
    return log_path

# Sentinel pushed onto the detection queue to tell the worker no more files are
# coming (capture finished). The worker drains the backlog, then exits.
_AC_DETECT_SENTINEL = object()
# Same idea for DOWNLOAD & ANALYZE's detection queue — a separate worker/queue
# from AutoCollect's (the two never run at once, but keeping them independent
# means neither has to know the other exists).
_DA_DETECT_SENTINEL = object()

# ── Import the detection engine. Needs torch; degrade gracefully if absent ──
try:
    import torch
    import PODS as pods
    import engine.video_io as _pods_video_io
    PODS_AVAILABLE = True
    PODS_IMPORT_ERR = ""
except Exception as _e:                      # torch / PODS not importable
    PODS_AVAILABLE = False
    PODS_IMPORT_ERR = str(_e)
    torch = None        # type: ignore
    pods = None          # type: ignore
    _pods_video_io = None  # type: ignore


# ════════════════════════════════════════════════════════════════════════════
# Summary-video progress hook
# ════════════════════════════════════════════════════════════════════════════
# The summary video is built with PODS's *original* combine_clips() function
# (now living in engine.video_io — PODS.py just re-exports it). combine_clips
# drives its progress through _run_ffmpeg_with_progress, which only updates a
# tqdm console bar. To surface a live percentage in the GUI without altering
# combine_clips, we wrap that progress runner with a version that also
# reports a percentage to a per-thread callback. The callback is stored
# thread-locally so the TELE and WIDE summary builds (which run on separate
# threads) never clobber each other's progress. When no callback is
# registered for the current thread the wrapper defers to the original
# behaviour, so nothing else in PODS changes.
#
# The patch target must be engine.video_io (not the PODS module) because
# combine_clips()/clean_video() resolve the bare name _run_ffmpeg_with_progress
# from their own module globals at call time — patching PODS's copy of the
# name would silently have no effect on what those functions actually call.

_ff_local = threading.local()

if PODS_AVAILABLE:
    _orig_run_ffmpeg = _pods_video_io._run_ffmpeg_with_progress

    def _run_ffmpeg_with_progress_hooked(cmd, total_us, disable_bar):
        cb = getattr(_ff_local, "pct_cb", None)
        if cb is None:
            return _orig_run_ffmpeg(cmd, total_us, disable_bar)
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE,
                                stderr=subprocess.PIPE, text=True, bufsize=1)
        total = max(int(total_us), 1)
        try:
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.strip()
                if line.startswith(("out_time_us=", "out_time_ms=")):
                    try:
                        val = int(line.split("=", 1)[1])
                        if 0 <= val <= total_us * 4:
                            cb(min(100.0, 100.0 * val / total))
                    except ValueError:
                        pass
                elif line == "progress=end":
                    cb(100.0)
            proc.wait()
        finally:
            pass
        err_tail = proc.stderr.read()[-800:] if proc.stderr else ""
        return proc.returncode, err_tail

    # Install the hook. combine_clips() resolves the name at call time from
    # engine.video_io's globals (where it and clean_video() now live), so
    # this transparently feeds our percentage callback when one is registered.
    _pods_video_io._run_ffmpeg_with_progress = _run_ffmpeg_with_progress_hooked


# ════════════════════════════════════════════════════════════════════════════
# Dark-themed progress bar (canvas-based so the fill colour is guaranteed on
# Windows, where ttk.Progressbar ignores troughcolor/background under the
# native theme). Used by the DOWNLOAD & ANALYZE / AutoCollect download UIs.
# ════════════════════════════════════════════════════════════════════════════

class CanvasProgressBar(tk.Canvas):
    """A flat, dark progress bar: filled rectangle + centred percentage text."""

    def __init__(self, parent, height: int = 15, fill: str = ACCENT, **kw):
        super().__init__(parent, height=height, bg='#050810',
                         highlightthickness=0, bd=0, **kw)
        self._fill = fill
        self._frac = 0.0
        self._text = ""
        self.bind('<Configure>', lambda e: self._redraw())

    def set(self, frac: float, text: str | None = None) -> None:
        self._frac = 0.0 if frac < 0 else (1.0 if frac > 1 else frac)
        if text is not None:
            self._text = text
        self._redraw()

    def reset(self, text: str = "") -> None:
        self._frac = 0.0
        self._text = text
        self._redraw()

    def _redraw(self) -> None:
        self.delete('all')
        w = self.winfo_width()
        h = self.winfo_height()
        if w <= 1:                       # not laid out yet
            return
        fw = int(round(w * self._frac))
        if fw > 0:
            self.create_rectangle(0, 0, fw, h, fill=self._fill, outline='')
        if self._text:
            self.create_text(w // 2, h // 2, text=self._text,
                             fill=TXTBR, font=FS)


# ════════════════════════════════════════════════════════════════════════════
# Shared overlay configuration (read by both detectors every frame)
# ════════════════════════════════════════════════════════════════════════════

class OverlayConfig:
    """Thread-safe holder for the render-overlay options shared by both lenses.
    Mirrors the overlay fields of PODS.HeuristicMonitor so the PODS drawing
    primitives can be driven live from the embedded panel."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.show_trails = True
        self.trail_len = 60
        self.trail_alpha = 1.0
        self.show_leader = True
        self.leader_len = 50
        self.show_datablock = True

    def get(self) -> dict:
        with self._lock:
            return {
                "show_trails":    self.show_trails,
                "trail_len":      self.trail_len,
                "trail_alpha":    self.trail_alpha,
                "show_leader":    self.show_leader,
                "leader_len":     self.leader_len,
                "show_datablock": self.show_datablock,
            }

    def set(self, **kw) -> None:
        with self._lock:
            for k, v in kw.items():
                setattr(self, k, v)


# ════════════════════════════════════════════════════════════════════════════
# Per-lens detection engine
# ════════════════════════════════════════════════════════════════════════════

class StreamDetector:
    """Runs the PODS detection pipeline on a live frame source (one lens).

    Frames arrive via submit() from the video pane's reader thread; a private
    worker thread pulls the most-recent frame, runs the full PODS pipeline
    (GPU motion mask → contours → tracking → clip buffering), draws the
    overlay onto the source frame, and hands the annotated frame back to the
    pane for display. Detection state mirrors PODS.process_stream exactly so
    behaviour is identical to running PODS standalone on the same RTSP URL —
    the only difference is the frames come from dcnt's decoder instead of a
    second OpenCV capture, and the annotated output renders inside the GUI
    instead of a cv2 window.
    """

    def __init__(self, name: str, args, device, run_dir: Path,
                 overlay_cfg: OverlayConfig,
                 on_payload, log, on_summary=None,
                 get_heading_slant=None) -> None:
        self.name = name                       # "TELE" / "WIDE"
        self.args = args                       # per-lens argparse.Namespace
        self.device = device                   # torch.device or None
        self.run_dir = run_dir
        self.overlay_cfg = overlay_cfg
        self._on_payload = on_payload          # callable(name, payload_dict)
        self._log = log                        # callable(str)
        self._on_summary = on_summary          # callable(name, pct|None, msg)
        # callable() -> (heading, slant) — dcnt.App._dr_now, lock-protected
        # and safe to call from this worker thread. Burned into the
        # bottom-left of every clip frame this detector writes, same as
        # AutoCollect. None disables the burn-in (e.g. no telescope link).
        self._get_heading_slant = get_heading_slant

        self.enabled = threading.Event()
        self._q: "queue.Queue" = queue.Queue(maxsize=2)
        self._thread: "threading.Thread | None" = None

        # Live override controls (written by the panel, read each frame)
        self._thr_lock = threading.Lock()
        self._threshold_override: "float | None" = None
        self._floor_lock = threading.Lock()
        self._adaptive_floor_override: "float | None" = None

        # The pane this detector annotates (assigned by the App after build)
        self.pane = None

        self._proc_fps = 15.0                  # EMA of processing fps (clip fps)

        # Session bookkeeping: each START opens a new numbered folder
        # (tele001, wide001, tele002, ...) and each STOP builds the summary
        # video for that session's clips.
        self._session_n = 0
        self._summary_threads: list = []

    # ── Live override API (called from the GUI / panel) ──────────────────────
    def set_threshold_override(self, v: float) -> None:
        with self._thr_lock:
            self._threshold_override = float(v)

    def clear_threshold_override(self) -> None:
        with self._thr_lock:
            self._threshold_override = None

    def _get_threshold_override(self) -> "float | None":
        with self._thr_lock:
            return self._threshold_override

    def set_floor_override(self, v: float) -> None:
        with self._floor_lock:
            self._adaptive_floor_override = float(v)

    def clear_floor_override(self) -> None:
        with self._floor_lock:
            self._adaptive_floor_override = None

    def _get_floor_override(self) -> "float | None":
        with self._floor_lock:
            return self._adaptive_floor_override

    # ── Lifecycle ────────────────────────────────────────────────────────────
    def start(self) -> bool:
        if not PODS_AVAILABLE:
            self._log(f"[{self.name}] PODS unavailable: {PODS_IMPORT_ERR}")
            return False
        if self.device is None:
            self._log(f"[{self.name}] No CUDA device — detection disabled.")
            return False
        if self.enabled.is_set():
            return True
        self._session_n += 1                   # tele001, wide001, tele002, ...
        self._reset_state()
        self.enabled.set()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        self._log(f"[{self.name}] detection started → {self._out_dir.name}/")
        return True

    def stop(self, wait_summary: bool = False) -> None:
        if not self.enabled.is_set():
            return
        self.enabled.clear()
        try:
            self._q.put_nowait(None)           # wake the worker
        except queue.Full:
            pass
        t = self._thread
        if t and t.is_alive():
            t.join(timeout=2.0)
        self._thread = None
        # Flush any still-open track buffers so partial clips are committed.
        try:
            for trk in list(self._active_tracks):
                if trk.id in self._track_buffers:
                    self._commit_or_discard(trk)
            self._track_buffers.clear()
        except Exception:
            pass
        self._log(f"[{self.name}] detection stopped "
                  f"(written={self._n_written}, discarded={self._n_discarded}).")

        # Make sure every clip's metadata remux has finished before the
        # summary concatenates them — otherwise combine_clips could read a
        # clip mid-replace (embed_clip_metadata writes to a temp file and
        # atomically renames it, but the rename itself needs to happen first).
        for mth in self._meta_threads:
            mth.join(timeout=30.0)
        self._meta_threads.clear()

        # Build this session's summary video from the clips just written,
        # using PODS's original combine_clips(). Runs on its own thread so the
        # GUI stays responsive; the % is reported via on_summary.
        clip_paths = list(self._written_paths)
        label = self._out_dir.name              # e.g. "tele001"
        out_path = self._out_dir / f"SUMMARY_{label}.mp4"
        st = threading.Thread(
            target=self._build_summary,
            args=(clip_paths, out_path, label),
            daemon=True)
        self._summary_threads.append(st)
        st.start()
        if wait_summary:
            st.join(timeout=120.0)

    # ── Detection state init (mirrors PODS.process_stream setup) ──────────────
    def _reset_state(self) -> None:
        a = self.args
        # Day-mode overrides (identical to PODS.process_stream lines ~5042-5049)
        if getattr(a, 'day_mode', False):
            if a.bg_alpha == pods.DEFAULT_BG_ALPHA:           a.bg_alpha = pods.DAY_BG_ALPHA
            if a.warmup == pods.DEFAULT_WARMUP:               a.warmup = pods.DAY_WARMUP
            if a.threshold == pods.DEFAULT_THRESHOLD:         a.threshold = pods.DAY_THRESHOLD
            if a.adaptive_sigma == pods.DEFAULT_ADAPTIVE_SIGMA: a.adaptive_sigma = pods.DAY_ADAPTIVE_SIGMA
            if a.max_area == pods.DEFAULT_MAX_AREA:           a.max_area = pods.DAY_MAX_AREA
            if a.persistence_filter == pods.DEFAULT_PERSISTENCE_FILTER:
                a.persistence_filter = pods.DAY_PERSISTENCE_FILTER

        self._blur_kernel = pods.make_gaussian_kernel(7, 1.5, self.device)
        self._clahe_obj = None
        self._dog_k1 = None
        self._dog_k2 = None
        if a.enhance == "clahe":
            self._clahe_obj = cv2.createCLAHE(
                clipLimit=a.clahe_clip,
                tileGridSize=(a.clahe_tile, a.clahe_tile))
        elif a.enhance == "dog":
            k1 = max(3, int(math.ceil(a.dog_sigma1 * 6)) | 1)
            k2 = max(5, int(math.ceil(a.dog_sigma2 * 6)) | 1)
            self._dog_k1 = pods.make_gaussian_kernel(k1, a.dog_sigma1, self.device)
            self._dog_k2 = pods.make_gaussian_kernel(k2, a.dog_sigma2, self.device)

        self._bg_avg = None
        self._adaptive_threshold = None
        self._cloud_mask_np = None
        self._last_cloud_refresh = -10**9
        self._persistence_map = None
        self._persistence_mask_np = None

        self._active_tracks: list = []
        self._finished_tracks: list = []
        self._next_id = 0

        self._crop = a.crop_size
        self._track_buffers: dict = {}
        self._written_paths: list = []         # clips written this session
        self._n_written = 0
        self._n_discarded = 0
        self._n_alerts = 0
        self._alerted_ids: set = set()
        self._last_alert_time = -float("inf")
        # Background HDG/SLANT metadata-embed threads (see _commit_or_discard).
        # Joined in stop() before the summary video is built so it never
        # races a clip still being remuxed.
        self._meta_threads: list = []

        self._frame_idx = 0
        self._start_time = time.time()
        self._last_payload_t = 0.0
        self._last_payload_frame = 0
        self._cur_threshold = a.threshold
        self._src_w = 0
        self._src_h = 0

        # Per-session output directory: tele001 / wide001 / tele002 / ...
        self._out_dir = self.run_dir / f"{self.name.lower()}{self._session_n:03d}"
        try:
            self._out_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            pass

    # ── Frame intake (called on the pane's RTSP reader thread) ───────────────
    def submit(self, frame: "np.ndarray") -> None:
        if not self.enabled.is_set():
            return
        try:
            self._q.put_nowait(frame)
        except queue.Full:
            # Drop the oldest queued frame so we always work on the freshest.
            try:
                self._q.get_nowait()
                self._q.put_nowait(frame)
            except (queue.Empty, queue.Full):
                pass

    # ── Worker loop ──────────────────────────────────────────────────────────
    def _worker(self) -> None:
        while self.enabled.is_set():
            try:
                frame = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if frame is None:
                break
            try:
                annotated = self._process(frame)
            except Exception as e:             # never let detection kill the GUI
                self._log(f"[{self.name}] detect error: {e}")
                continue
            pane = self.pane
            if pane is not None and annotated is not None:
                pane.overlay_frame = annotated
                pane.overlay_seq += 1

    # ── Heading/slant burn-in (mirrors AutoCollect's _ac_detect_file) ─────────
    def _burn_label(self) -> "str | None":
        """Current magnetic heading + slant, formatted for the bottom-left
        burn-in, or None if unavailable. Read fresh per frame (unlike
        AutoCollect's one-read-per-file) since the scope can be actively
        slewing while TELE/WIDE detection runs live."""
        if self._get_heading_slant is None:
            return None
        try:
            heading, slant = self._get_heading_slant()
            return (f"HDG {heading:05.1f}deg   "
                    f"SLANT {slant:+.1f}deg")
        except Exception:
            return None

    # ── Per-frame pipeline (mirrors PODS.process_stream active branch) ────────
    def _process(self, frame: "np.ndarray") -> "np.ndarray | None":
        a = self.args
        device = self.device

        src_h, src_w = frame.shape[:2]
        # Reset detection state if the source resolution changed mid-stream
        # (e.g. switching camera profiles) — old background/persistence maps
        # would no longer line up with the new geometry.
        if src_w != self._src_w or src_h != self._src_h:
            self._src_w, self._src_h = src_w, src_h
            self._bg_avg = None
            self._persistence_map = None
            self._active_tracks.clear()
            self._finished_tracks.clear()

        s_scale = float(getattr(a, 'analysis_scale', 1.0))
        s_scale = max(0.1, min(1.0, s_scale))
        if s_scale < 1.0:
            s_aw = max(1, int(src_w * s_scale))
            s_ah = max(1, int(src_h * s_scale))
            analysis_frame = cv2.resize(frame, (s_aw, s_ah),
                                        interpolation=cv2.INTER_AREA)
        else:
            s_aw, s_ah = src_w, src_h
            analysis_frame = frame

        gray = cv2.cvtColor(analysis_frame, cv2.COLOR_BGR2GRAY)
        gray_t = (torch.from_numpy(gray).to(device, non_blocking=True)
                  .float() / 255.0)
        if a.enhance != "none":
            gray_t = pods.enhance_gray(gray_t, a.enhance, a.gamma,
                                      self._clahe_obj, self._dog_k1, self._dog_k2)
        gray_t = pods.gaussian_blur_gpu(gray_t, self._blur_kernel)

        active = self._active_tracks
        finished = self._finished_tracks

        if self._bg_avg is None:
            self._bg_avg = gray_t.clone()
        elif self._frame_idx < a.warmup:
            self._bg_avg = (a.bg_alpha * gray_t + (1 - a.bg_alpha) * self._bg_avg)
        else:
            # ── Threshold (adaptive or fixed) ──
            if a.adaptive:
                est = pods.estimate_noise_threshold(gray_t, self._bg_avg,
                                                   a.adaptive_sigma)
                floor = pods.ADAPTIVE_MIN_THRESHOLD
                f_ovr = self._get_floor_override()
                if f_ovr is not None:
                    floor = f_ovr
                est = min(max(est, floor), pods.ADAPTIVE_MAX_THRESHOLD)
                if self._adaptive_threshold is None:
                    self._adaptive_threshold = est
                else:
                    self._adaptive_threshold = (
                        (1 - pods.ADAPTIVE_EMA_ALPHA) * self._adaptive_threshold
                        + pods.ADAPTIVE_EMA_ALPHA * est)
                self._cur_threshold = self._adaptive_threshold
            else:
                self._cur_threshold = a.threshold

            # Manual override from the panel wins.
            ovr = self._get_threshold_override()
            if ovr is not None:
                self._cur_threshold = ovr

            gradient_np = None
            if a.min_edge_strength > 0.0:
                grad_t = pods.sobel_magnitude_gpu(gray_t)
                gradient_np = grad_t.cpu().numpy()

            if a.mask_clouds and (
                    self._cloud_mask_np is None or
                    (self._frame_idx - self._last_cloud_refresh) >= a.cloud_refresh):
                self._cloud_mask_np = pods.compute_cloud_mask(
                    analysis_frame, a.cloud_brightness, a.cloud_saturation,
                    a.cloud_dilate, a.cloud_min_area)
                self._last_cloud_refresh = self._frame_idx

            if a.persistence_filter and self._persistence_map is not None:
                self._persistence_mask_np = (
                    (self._persistence_map > a.persistence_threshold)
                    .cpu().numpy().astype(np.uint8) * 255)
            else:
                self._persistence_mask_np = None

            dets, mask_u8, _, _ = pods.detect_motion(
                gray_t, self._bg_avg, self._cur_threshold,
                a.min_area, a.max_area,
                a.min_width, a.min_height, a.max_width, a.max_height,
                a.min_edge_strength, gradient_np,
                self._cloud_mask_np if a.mask_clouds else None,
                self._persistence_mask_np,
                edge_mask=a.edge_mask,
                exclusion_mask=None,
                day_mode=getattr(a, 'day_mode', False))

            # Scale detections back to source coordinates
            if s_scale < 1.0 and dets:
                inv = 1.0 / s_scale
                dets = [(cx * inv, cy * inv, bw * inv, bh * inv)
                        for cx, cy, bw, bh in dets]

            frame_capped = (a.max_detections > 0 and
                            len(dets) > a.max_detections)
            ids_before = {t.id for t in active}

            if frame_capped:
                for t in active:
                    t.misses += 1
                still = [t for t in active if t.misses <= a.max_misses]
                finished.extend(t for t in active if t.misses > a.max_misses)
                active = still
            else:
                active, self._next_id = pods.update_tracks(
                    active, finished, dets, self._frame_idx,
                    a.max_match_dist, a.max_misses, self._next_id)
            self._active_tracks = active

            # Luminance sampling for the datablock readout
            gray_np_s = (gray_t.cpu().numpy() * 255.0).astype(np.uint8)
            for t in active:
                cx, cy, bw, bh = t.last_bbox
                ax = int(round(cx * s_scale))
                ay = int(round(cy * s_scale))
                r = max(1, int(max(bw, bh) * s_scale * 0.5))
                hh, ww = gray_np_s.shape
                x1s = max(0, ax - r); x2s = min(ww, ax + r + 1)
                y1s = max(0, ay - r); y2s = min(hh, ay + r + 1)
                lum = (float(gray_np_s[y1s:y2s, x1s:x2s].max())
                       if (x2s > x1s and y2s > y1s) else 0.0)
                t.lum_history.append(lum)
                if len(t.lum_history) > 20:
                    t.lum_history = t.lum_history[-20:]

            # Update persistence map
            if a.persistence_filter:
                motion_t = (torch.from_numpy(mask_u8 > 0)
                            .to(device, non_blocking=True).float())
                if self._persistence_map is None:
                    self._persistence_map = motion_t * (1.0 - a.persistence_decay)
                else:
                    self._persistence_map = (
                        a.persistence_decay * self._persistence_map
                        + (1.0 - a.persistence_decay) * motion_t)

            self._bg_avg = (a.bg_alpha * gray_t + (1 - a.bg_alpha) * self._bg_avg)

            # Buffer crops for currently-observed tracks (inline clip writing)
            if any(self._frame_idx == t.last_seen_frame for t in active):
                burn = self._burn_label()
                for t in active:
                    if self._frame_idx == t.last_seen_frame:
                        cx, cy, _, _ = t.last_bbox
                        cut = pods._crop_for_track(frame, cx, cy, self._crop,
                                                  self._frame_idx,
                                                  burn_label=burn)
                        self._track_buffers.setdefault(t.id, []).append(
                            (self._frame_idx, cut))

            # Commit-or-discard tracks that just died
            ids_after = {t.id for t in active}
            newly_finished = [t for t in finished
                              if t.id in ids_before
                              and t.id not in ids_after
                              and t.id in self._track_buffers]
            for t in newly_finished:
                self._commit_or_discard(t)

            # Alerts
            if a.alert:
                now = time.time()
                for t in active:
                    if t.id in self._alerted_ids:
                        continue
                    if (t.duration() >= a.alert_frames
                            and t.displacement() >= a.alert_displacement):
                        self._alerted_ids.add(t.id)
                        if (now - self._last_alert_time) >= a.alert_cooldown:
                            pods.play_alert_async(a.alert_sound)
                            self._last_alert_time = now
                            self._n_alerts += 1
                            self._log(f"[{self.name}] ALERT track #{t.id} "
                                      f"(dur={t.duration()}, "
                                      f"disp={t.displacement():.0f}px)")

        # ── Annotated output frame ──
        annotated = self._annotate(frame, self._active_tracks)

        # ── fps EMA + payload throttle (~5 Hz) ──
        self._frame_idx += 1
        now = time.time()
        if (now - self._last_payload_t) >= 0.2:
            df = self._frame_idx - self._last_payload_frame
            dt = now - self._last_payload_t if self._last_payload_t else 0.0
            fps = df / dt if dt > 0 else 0.0
            if fps > 0:
                self._proc_fps = 0.8 * self._proc_fps + 0.2 * fps
            cur = self._cur_threshold if self._frame_idx > a.warmup else a.threshold
            payload = pods._build_heuristics_payload(
                self._frame_idx, now - self._start_time, fps, cur,
                self._active_tracks, self._n_written,
                self._n_discarded, self._n_alerts)
            # warmup hint in the payload (UI shows it as the status)
            payload["warmup"] = max(0, a.warmup - self._frame_idx)
            try:
                self._on_payload(self.name, payload)
            except Exception:
                pass
            self._last_payload_t = now
            self._last_payload_frame = self._frame_idx

        return annotated

    # ── Overlay drawing (reuses PODS primitives; no cv2.imshow) ───────────────
    def _annotate(self, frame: "np.ndarray", tracks: list) -> "np.ndarray":
        """Draw the PODS overlay directly onto a full-resolution copy of the
        source frame. coord_scale is 1.0 because track coordinates are already
        in source space and the video pane handles the display resize."""
        panel = frame.copy()
        h, w = panel.shape[:2]
        cfg = self.overlay_cfg.get()
        fps_for_speed = max(1.0, self._proc_fps)

        # Cloud / persistence mask tints (optional, scaled up to source size)
        if self.args.mask_clouds and self._cloud_mask_np is not None:
            cm = cv2.resize(self._cloud_mask_np, (w, h),
                            interpolation=cv2.INTER_NEAREST)
            red = np.zeros_like(panel); red[:, :, 2] = 255
            b = cm > 0
            panel[b] = cv2.addWeighted(panel, 0.6, red, 0.4, 0)[b]
        if self.args.persistence_filter and self._persistence_mask_np is not None:
            pm = cv2.resize(self._persistence_mask_np, (w, h),
                            interpolation=cv2.INTER_NEAREST)
            org = np.zeros_like(panel); org[:, :, 1] = 140; org[:, :, 2] = 255
            b = pm > 0
            panel[b] = cv2.addWeighted(panel, 0.55, org, 0.45, 0)[b]

        if cfg["show_trails"]:
            for t in tracks:
                pods.draw_track_trail(panel, t, 1.0,
                                     cfg["trail_len"], cfg["trail_alpha"])

        for t in tracks:
            cx, cy, bw, bh = t.last_bbox
            x1 = max(0, int(cx - bw / 2) - 10)
            y1 = max(0, int(cy - bh / 2) - 10)
            x2 = min(w - 1, int(cx + bw / 2) + 10)
            y2 = min(h - 1, int(cy + bh / 2) + 10)
            cv2.rectangle(panel, (x1, y1), (x2, y2), pods._track_color(t), 1)
            if cfg["show_leader"]:
                pods.draw_leader_line(panel, t, 1.0, cfg["leader_len"])
            if cfg["show_datablock"]:
                pods.draw_track_datablock(panel, t, 1.0, fps_for_speed, w, h)

        render_hud_overlay(panel, self._frame_idx, self.args.warmup,
                          self._cur_threshold, self._proc_fps, len(tracks),
                          self._n_written, name=self.name,
                          day_mode=getattr(self.args, 'day_mode', False))
        return panel

    # ── Inline clip commit (mirrors PODS.process_stream._commit_or_discard) ───
    def _commit_or_discard(self, t) -> None:
        a = self.args
        buf = self._track_buffers.pop(t.id, None)
        if not buf:
            return
        passes = (t.duration() >= a.min_duration
                  and t.displacement() >= a.min_displacement
                  and (a.min_velocity <= 0 or t.avg_velocity() >= a.min_velocity))
        if not passes:
            self._n_discarded += 1
            return
        klass = t.classify_flash_type()
        if a.reject_aircraft and klass == "aircraft":
            self._n_discarded += 1
            return
        clip = self._out_dir / (f"{self.name}_track{t.id:04d}_"
                                f"f{t.start_frame:07d}-{t.last_seen_frame:07d}.mp4")
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(clip), fourcc,
                                 max(1.0, self._proc_fps), (self._crop, self._crop))
        if not writer.isOpened():
            self._log(f"[{self.name}] failed to open writer for track {t.id}")
            return
        for _f, cut in buf:
            writer.write(cut)
        writer.release()
        self._written_paths.append(clip)
        self._n_written += 1

        # Stamp the current HDG/SLANT into the clip's container metadata
        # ('comment' tag) — same text as the burned-in overlay. Runs in a
        # background thread so the ffmpeg remux never stalls the live
        # detection loop; stop() joins these before building the summary.
        label = self._burn_label()
        if label:
            mth = threading.Thread(
                target=pods.embed_clip_metadata,
                args=(clip, label),
                kwargs={"ffmpeg_path": getattr(a, "ffmpeg_path", None)},
                daemon=True)
            self._meta_threads.append(mth)
            mth.start()

    # ── Summary video (uses PODS's original combine_clips) ────────────────────
    def _build_summary(self, clip_paths: list, out_path: Path,
                       label: str) -> None:
        """Concatenate this session's clips into one summary video using the
        original PODS.combine_clips(). Percentage is reported to on_summary via
        the thread-local ffmpeg-progress hook installed at module load."""
        def _report(pct, msg):
            if self._on_summary:
                try:
                    self._on_summary(self.name, pct, msg)
                except Exception:
                    pass

        if not PODS_AVAILABLE:
            _report(None, "n/a")
            return
        if not clip_paths:
            self._log(f"[{self.name}] {label}: no clips — summary skipped.")
            _report(None, "no clips")
            return
        ffmpeg = pods.find_ffmpeg(getattr(self.args, "ffmpeg_path", None))
        if not ffmpeg:
            self._log(f"[{self.name}] ffmpeg not found — summary skipped "
                      f"(install ffmpeg or imageio_ffmpeg).")
            _report(None, "no ffmpeg")
            return

        _report(0.0, "building")
        self._log(f"[{self.name}] building summary {out_path.name} "
                  f"from {len(clip_paths)} clip(s)…")

        # Register the per-thread percentage callback the hooked progress
        # runner looks for, then call the unmodified combine_clips().
        _ff_local.pct_cb = lambda p: _report(p, "building")
        ok = False
        try:
            ok = pods.combine_clips(clip_paths, out_path, ffmpeg,
                                   disable_bar=True)
        except Exception as e:
            self._log(f"[{self.name}] summary error: {e}")
        finally:
            _ff_local.pct_cb = None

        if ok:
            self._log(f"[{self.name}] summary saved: {out_path}")
            _report(100.0, "done")
        else:
            self._log(f"[{self.name}] summary build failed.")
            _report(None, "failed")


# ════════════════════════════════════════════════════════════════════════════
# Overlay-aware video pane
# ════════════════════════════════════════════════════════════════════════════

class OverlayVideoPane(dcnt.VideoPane):
    """A dcnt.VideoPane that prefers a detector-supplied annotated frame for
    display when detection is active, instead of the raw decoded frame.

    The RTSP reader thread keeps decoding raw frames (updating latest_frame and
    driving the render dirty-check); the detector worker writes the annotated
    frame to `overlay_frame` and bumps `overlay_seq`. render() shows whichever
    is appropriate so there's no flicker between raw and annotated output."""

    def __init__(self, parent, title, path, log_q):
        super().__init__(parent, title, path, log_q)
        self.overlay_frame = None
        self.overlay_seq = 0
        self.detection_on = False
        self._last_overlay_seq = -1
        self.show_reticle = False   # wide-lens centre reticle (set via toggle)
        # SKY TRACK Sun guard rings: (dx_deg, dy_deg, t_mono, hfov_deg, rings)
        # with rings = [(radius_deg, bgr, label)], or None.
        self.sun_marker = None
        # WIDE only: (width_deg, height_deg, hfov_deg) of the TELE field, drawn
        # as a rectangle at the centre; and aircraft markers
        # (t_mono, hfov_deg, [(dx_deg, dy_deg, label, bgr)]).
        self.tele_box = None
        self.air_markers = None

    def render(self, box=None):
        # Choose display source: annotated frame when detection is live.
        use_overlay = self.detection_on and self.overlay_frame is not None
        frame = self.overlay_frame if use_overlay else self.latest_frame

        # Info bar text — append a small DET tag when detection is on.
        det_tag = "  ·DET" if self.detection_on else ""
        self._info.configure(
            text=(f"{self._status}  {self._fps:.0f}fps{det_tag}"
                  if self._status == "live" else f"{self._status}{det_tag}"))

        if frame is None or not dcnt.PIL_AVAILABLE:
            return

        cur_box = box if box is not None else (self.display.winfo_width(),
                                               self.display.winfo_height())
        seq = self.overlay_seq if use_overlay else self.frame_count
        if seq == self._dirty_id and cur_box == self._last_box \
                and self._last_overlay_seq == (self.overlay_seq if use_overlay else -1):
            return
        self._dirty_id = seq
        self._last_box = cur_box
        self._last_overlay_seq = self.overlay_seq if use_overlay else -1

        tw, th = (box if box is not None else cur_box)
        if tw < 16 or th < 16:
            return
        fh, fw = frame.shape[:2]
        scale = min(tw / fw, th / fh)
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        try:
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            if self.show_reticle:
                # Small green plus at the centre of the live video area.
                rx, ry, arm = nw // 2, nh // 2, 10
                cv2.line(resized, (rx - arm, ry), (rx + arm, ry), (0, 255, 0), 1, cv2.LINE_AA)
                cv2.line(resized, (rx, ry - arm), (rx, ry + arm), (0, 255, 0), 1, cv2.LINE_AA)
            sm = self.sun_marker
            if sm is not None and time.monotonic() - sm[2] < 2.0:
                dxd, dyd, _t, hfov, rings = sm
                ppd = nw / hfov
                sx, sy = int(nw / 2 + dxd * ppd), int(nh / 2 + dyd * ppd)
                for rdeg, col, lab in rings:
                    rp = int(rdeg * ppd)
                    cv2.circle(resized, (sx, sy), rp, col, 2, cv2.LINE_AA)
                    ly = sy - rp - 4
                    if 10 < ly < nh:
                        cv2.putText(resized, lab, (sx - 20, ly), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.4, col, 1, cv2.LINE_AA)
            tb = self.tele_box
            if tb is not None:
                ppd = nw / tb[2]
                bw, bh = max(3, int(tb[0] * ppd / 2)), max(2, int(tb[1] * ppd / 2))
                cx, cy = nw // 2, nh // 2
                cv2.rectangle(resized, (cx - bw, cy - bh), (cx + bw, cy + bh),
                              (0, 230, 255), 1, cv2.LINE_AA)
                cv2.putText(resized, "TELE", (cx - bw, cy - bh - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 230, 255), 1, cv2.LINE_AA)
            am = self.air_markers
            if am is not None and time.monotonic() - am[0] < 3.0:
                ppd = nw / am[1]
                for dxd, dyd, lab, col in am[2]:
                    ax, ay = int(nw / 2 + dxd * ppd), int(nh / 2 + dyd * ppd)
                    if 0 <= ax < nw and 0 <= ay < nh:
                        cv2.drawMarker(resized, (ax, ay), col, cv2.MARKER_DIAMOND, 10, 1,
                                       cv2.LINE_AA)
                        cv2.putText(resized, lab, (ax + 8, ay - 6), cv2.FONT_HERSHEY_SIMPLEX,
                                    0.38, col, 1, cv2.LINE_AA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            if box is not None and (nw != tw or nh != th):
                canvas = np.zeros((th, tw, 3), dtype=rgb.dtype)
                y0 = (th - nh) // 2; x0 = (tw - nw) // 2
                canvas[y0:y0 + nh, x0:x0 + nw] = rgb
                rgb = canvas
            self._imgtk = dcnt.ImageTk.PhotoImage(dcnt.Image.fromarray(rgb))
            self.display.configure(image=self._imgtk, text="")
        except Exception:
            pass


# ════════════════════════════════════════════════════════════════════════════
# Bottom viewer — plays a local file while AutoCollect detection runs on it
# ════════════════════════════════════════════════════════════════════════════
class FilePlayerPane:
    """A self-contained video-file viewer for the bottom of the video column.

    AutoCollect downloads a recording, hands the local path here, and — while
    PODS is actually detecting on it (GPU + PODS available) — the pane shows
    the *live annotated* frames PODS pushes via _ACDetectMonitor.push_frame()
    (track boxes, trails, leader lines, datablock, HUD — the same overlay the
    TELE/WIDE panes show), exactly like OverlayVideoPane does for the live
    RTSP panes. If detection is unavailable, it falls back to a simple
    looping raw-file preview so the operator still sees the clip.
    """

    def __init__(self, parent, root, title, log_q):
        self.root = root
        self.log_q = log_q
        self.path = None
        self._cap = None
        self.latest_frame = None
        self.frame_count = 0
        self._stop = threading.Event()
        self._thread = None
        self._imgtk = None
        self._status = "idle"
        self._dirty_id = -1
        self._last_box = None
        self._render_id = None

        # Detector-pushed annotated frame (mirrors OverlayVideoPane).
        self.overlay_frame = None
        self.overlay_seq = 0
        self.detection_on = False
        self._last_overlay_seq = -1

        self.frame = tk.Frame(parent, bg='#000000',
                              highlightthickness=1, highlightbackground=PANEL)
        bar = tk.Frame(self.frame, bg=PANEL)
        bar.pack(fill='x', side='top')
        tk.Label(bar, text=title, font=FL, fg=ACLT, bg=PANEL,
                 anchor='w').pack(side='left', padx=6, pady=2)
        self._info = tk.Label(bar, text="idle", font=('Consolas', 8),
                              fg=TXT, bg=PANEL, anchor='e')
        self._info.pack(side='right', padx=6)
        self.display = tk.Label(self.frame, bg='black',
                                text="(detection viewer)\nAutoCollect plays "
                                     "downloaded clips here",
                                fg='#334155', font=FL, compound='center')
        self.display.pack(fill='both', expand=True)

    def _log(self, m):
        try:
            self.log_q.put(f"[{datetime.now().strftime('%H:%M:%S.%f')[:-3]}] {m}")
        except Exception:
            pass

    # -- overlay-driven display (preferred: real detection running) -----------
    def start_overlay(self, status="detecting"):
        """Prepare the pane to show detector-pushed annotated frames only —
        no local raw-file decode loop (PODS is already decoding the file for
        detection; a second parallel decode would be pure waste)."""
        self.stop()
        self.path = None
        self.detection_on = True
        self.overlay_frame = None
        self.overlay_seq = 0
        self._last_overlay_seq = -1
        self._status = status
        if self._render_id is None:
            self._render_id = self.root.after(33, self._render_tick)

    # -- raw-loop playback (fallback: no PODS/CUDA, detection unavailable) ----
    def play(self, path):
        """Start (or restart) looping playback of `path`."""
        if not dcnt.CV2_AVAILABLE or not dcnt.PIL_AVAILABLE:
            self._status = "needs OpenCV + Pillow"
            return
        self.stop()
        self.detection_on = False
        self.overlay_frame = None
        self.path = Path(path)
        self._stop.clear()
        self._status = f"playing {self.path.name}"
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        if self._render_id is None:
            self._render_id = self.root.after(33, self._render_tick)

    def stop(self):
        self._stop.set()
        t = self._thread
        if t and t.is_alive():
            t.join(timeout=1.5)
        self._thread = None

    def clear(self, status="idle"):
        self.stop()
        self.latest_frame = None
        self.overlay_frame = None
        self.overlay_seq = 0
        self.detection_on = False
        self._last_overlay_seq = -1
        self._status = status
        try:
            self.display.configure(image="", text="(detection viewer)\nidle")
            self._imgtk = None
        except Exception:
            pass

    def set_status(self, text):
        self._status = text

    def _reader(self):
        path = str(self.path)
        try:
            cap = cv2.VideoCapture(path)
        except Exception as e:
            self._status = f"open failed: {e}"
            return
        if not cap or not cap.isOpened():
            self._status = "cannot open file"
            if cap:
                cap.release()
            return
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        delay = 1.0 / fps if fps > 0 else 1.0 / 30.0
        while not self._stop.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                # Loop back to the start so the pane stays active during the
                # (typically longer) detection pass.
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                if self._stop.wait(0.05):
                    break
                continue
            self.latest_frame = frame
            self.frame_count += 1
            if self._stop.wait(delay):
                break
        cap.release()

    def _render_tick(self):
        self._render_id = None
        try:
            self._render()
        except Exception:
            pass
        # Keep ticking while a clip is loaded or overlay frames are expected;
        # idle once cleared.
        if (self._thread is not None or self.latest_frame is not None
                or self.detection_on):
            self._render_id = self.root.after(33, self._render_tick)

    def _render(self):
        det_tag = "  \u00b7DET" if self.detection_on else ""
        self._info.configure(text=f"{self._status}{det_tag}")

        # Prefer the detector-pushed annotated frame while detection is live.
        use_overlay = self.detection_on and self.overlay_frame is not None
        frame = self.overlay_frame if use_overlay else self.latest_frame
        if frame is None or not dcnt.PIL_AVAILABLE:
            return
        tw = self.display.winfo_width()
        th = self.display.winfo_height()
        if tw < 16 or th < 16:
            return
        cur_box = (tw, th)
        seq = self.overlay_seq if use_overlay else self.frame_count
        if (seq == self._dirty_id and cur_box == self._last_box
                and self._last_overlay_seq == (self.overlay_seq if use_overlay else -1)):
            return
        self._dirty_id = seq
        self._last_box = cur_box
        self._last_overlay_seq = self.overlay_seq if use_overlay else -1
        fh, fw = frame.shape[:2]
        scale = min(tw / fw, th / fh)
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        try:
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            self._imgtk = dcnt.ImageTk.PhotoImage(dcnt.Image.fromarray(rgb))
            self.display.configure(image=self._imgtk, text="")
        except Exception:
            pass


# ════════════════════════════════════════════════════════════════════════════
# Detection progress monitor (HeuristicMonitor stand-in for AutoCollect)
# ════════════════════════════════════════════════════════════════════════════
class _ACDetectMonitor:
    """A minimal stand-in for PODS's HeuristicMonitor, used by AutoCollect's
    file-mode detection pass.

    detect_and_track() calls monitor.update(payload) ~5×/sec with the live
    frame index, total frame count, processing FPS, current threshold and
    top active tracks — forwarded to a callback (marshaled onto the GUI
    thread) so AutoCollect can show FPS / progress / ETA / top-tracks,
    mirroring the TELE/WIDE detection panels.

    Unlike the original no-op stand-in, this one also drives a *real*
    embedded live view: embedded_display_active() is True, get_overlay_config()
    returns the shared OverlayConfig (trails/leader/datablock — the same
    toggles the TELE/WIDE panes use) so render_display() draws the full PODS
    overlay, and push_frame() hands each annotated panel straight to the
    AutoCollect detection viewer (same lock-free handoff StreamDetector uses
    for the live panes). get_threshold_override() lets the AutoCollect
    detection block's Sensitivity dropdown adjust sensitivity live, mid-file.
    """

    def __init__(self, on_update, overlay_cfg=None,
                 get_threshold_override=None, push_frame=None,
                 should_stop=None):
        self._on_update = on_update
        self._overlay_cfg = overlay_cfg
        self._get_threshold_override = get_threshold_override
        self._push_frame_fn = push_frame
        self._should_stop = should_stop

    def update(self, payload):
        try:
            self._on_update(payload)
        except Exception:
            pass

    # Neutral no-ops / defaults (match the monitor-less code paths) ----------
    def tick(self):
        pass

    def get_display_zoom(self):
        return 1.0

    def get_overlay_config(self):
        if self._overlay_cfg is not None:
            try:
                return self._overlay_cfg.get()
            except Exception:
                pass
        return {}

    def get_adaptive_floor(self):
        return None

    def get_threshold_override(self):
        if self._get_threshold_override is not None:
            try:
                return self._get_threshold_override()
            except Exception:
                pass
        return None

    def embedded_display_active(self):
        return self._push_frame_fn is not None

    def push_frame(self, panel_bgr):
        if self._push_frame_fn is not None:
            try:
                self._push_frame_fn(panel_bgr)
            except Exception:
                pass

    def get_pending_action(self):
        # detect_and_track() checks this once per frame and raises
        # KeyboardInterrupt on "quit" (the same path an interactive 'q'
        # keypress uses) — the only per-frame abort hook the engine has, so
        # this is what makes a stop request take effect immediately instead
        # of waiting for the current file to finish.
        if self._should_stop is not None:
            try:
                if self._should_stop():
                    return "quit"
            except Exception:
                pass
        return ""

    def is_stopped(self):
        # AutoCollect's file-mode pass has no STOP/pause button of its own
        # (that's a heuristics-window feature) -- always report "running" so
        # detect_and_track's per-frame is_stopped() poll never idles forever.
        return False

    def set_snapshot_dir(self, d):
        pass

    def close(self):
        pass


# ════════════════════════════════════════════════════════════════════════════
# Combined application
# ════════════════════════════════════════════════════════════════════════════

class CombinedApp(dcnt.App):
    """dcnt.App + an embedded PODS detection panel on the right.

    Reuses the entire controller as-is, then:
      • swaps the two video panes for overlay-aware ones,
      • adds a third grid column holding the PODS detection panel,
      • spins up one StreamDetector per lens and wires each pane's frame
        callback into it.
    """

    def __init__(self, root: tk.Tk):
        super().__init__(root)                 # builds left rail + video stack
        self.root.title("Dwarf 3 Controller  ·  PODS Detection")

        # Launches the standalone run_browser.py GUI (Live + AutoCollect clip
        # run management: browse, build summary videos, delete, open folder).
        # Run as a separate process so a slow scan/build never blocks the main
        # controller UI, and so it can be left open alongside a live session.
        if hasattr(self, "_top_bar"):
            self._btn(self._top_bar, "📁 CLIP RUNS", self._open_run_browser,
                      BTNBG, side='right', padx=10)

        # On do.py start, once the Dwarf's camera opens, poll focus and auto-set
        # it to 575 (handled in dcnt via the cameras-open hook).
        self._focus_autoset_target = 575

        # ── Detection device ──
        # PODS.py's detection math is plain torch tensor ops (blur, diffs,
        # morphology) with no CUDA-only calls, so it runs on CPU too — just
        # much slower on 4K footage. We now fall back to CPU instead of
        # disabling detection outright when there's no NVIDIA GPU.
        self.device = None
        self.is_gpu = False
        self._dev_msg = ""
        if PODS_AVAILABLE:
            try:
                if torch.cuda.is_available():
                    self.device = torch.device("cuda")
                    self.is_gpu = True
                    self._dev_msg = torch.cuda.get_device_name(0)
                else:
                    self.device = torch.device("cpu")
                    self.is_gpu = False
                    self._dev_msg = ("No CUDA GPU found — running detection on "
                                     "CPU (slow on 4K; consider lowering "
                                     "Analysis Scale).")
            except Exception as e:
                self.device = torch.device("cpu")
                self.is_gpu = False
                self._dev_msg = f"CUDA init failed ({e}) — falling back to CPU."
        else:
            self._dev_msg = f"PODS import failed: {PODS_IMPORT_ERR}"

        # ── Output run folder (one per launch; lenses get sub-folders) ──
        # NOTE: intentionally NOT created here. This just computes the path;
        # the directory itself only gets mkdir'd when a TELE/WIDE detection
        # run actually starts (StreamDetector._reset_state(), which mkdirs
        # self.run_dir/<lens><session>/ with parents=True — that's what
        # brings LiveDetect/run_.../ into existence on disk).
        self.run_dir = LIVEDETECT_DIR / datetime.now().strftime("run_%Y-%m-%d_%H-%M-%S")

        # ── Build args + detectors + the right-hand panel ──
        self.overlay_cfg = OverlayConfig()
        self._ons_vars: dict = {}              # name -> {stat key: StringVar}
        self._ons_widgets: dict = {}           # name -> misc widgets
        self._ons_enable_time: dict = {}       # name -> monotonic start (or None)
        self.detectors: dict = {}              # name -> StreamDetector
        self._lock_frames: dict = {}           # section key -> frame to disable

        self._swap_video_panes()
        self._build_ons_panel()
        self._wire_detectors()
        self._build_detect_viewer()
        self._collect_lock_frames()

    # ── Replace the plain panes with overlay-aware ones ──────────────────────
    def _swap_video_panes(self) -> None:
        # The controller grids tele at (row 0) and wide at (row 1) of the
        # video column, both column 0, with these exact paddings (see
        # dcnt.App._build). Re-create them in place as overlay-aware panes.
        right = self.tele_pane.frame.master
        specs = [("tele_pane", self.tele_pane, "TELE  ·  ch0/stream0",
                  dcnt.STREAM_TELE_PATH, 0, (3, 2)),
                 ("wide_pane", self.wide_pane, "WIDE  ·  ch1/stream0",
                  dcnt.STREAM_WIDE_PATH, 1, (2, 3))]
        for attr, old, title, path, row, pady in specs:
            old.frame.destroy()
            new = OverlayVideoPane(right, title, path, self.log_q)
            new.frame.grid(row=row, column=0, sticky='nsew', padx=3, pady=pady)
            setattr(self, attr, new)

    # ── Build the PODS detection column (dcnt styling) ────────────────────────
    def _open_run_browser(self) -> None:
        """Launch run_browser.py (Live + AutoCollect clip run manager) as an
        independent process so it keeps working even if this controller is
        busy, closed, or crashes."""
        script = Path(__file__).resolve().parent / "run_browser.py"
        if not script.exists():
            self._log_ui(f"❌ run_browser.py not found next to {Path(__file__).name}", 'err')
            return
        try:
            subprocess.Popen([sys.executable, str(script)],
                             cwd=str(Path(__file__).resolve().parent))
        except Exception as e:
            self._log_ui(f"❌ couldn't launch run browser: {e}", 'err')

    def _build_ons_panel(self) -> None:
        # Registry of collapsible right-rail sections (each built via _csec), so
        # the header carets can toggle their bodies and collapse-/expand-all can
        # reach every one.
        self._rail_collapsibles = []
        main = self.tele_pane.frame.master.master      # the 'main' grid frame
        main.columnconfigure(2, weight=0, minsize=372)

        outer = tk.Frame(main, bg=BG, width=372)
        outer.grid(row=0, column=2, sticky='ns')
        outer.grid_propagate(False)

        # Scrollable body (the controller's left rail isn't scrolled, but the
        # detection panel can be taller than the window on small displays).
        canvas = tk.Canvas(outer, bg=BG, highlightthickness=0, width=372)
        vsb = tk.Scrollbar(outer, orient='vertical', command=canvas.yview)
        body = tk.Frame(canvas, bg=BG)
        body.bind('<Configure>',
                  lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        win = canvas.create_window((0, 0), window=body, anchor='nw', width=358)
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side='left', fill='both', expand=True)
        vsb.pack(side='right', fill='y')

        # Mouse-wheel scrolling is intentionally NOT bound here. The panel is
        # scrolled with its scrollbar only; a previous bind_all('<MouseWheel>')
        # captured the wheel globally and scrolled this panel from anywhere in
        # the window, which is what we're stopping.

        # Title + GPU status
        tk.Label(body, text="🛰  PODS DETECTION", font=FT, fg=ACLT, bg=BG,
                 anchor='w').pack(fill='x', padx=6, pady=(6, 0))
        gpu_ok = self.device is not None
        label_text = (f"GPU: {self._dev_msg}" if self.is_gpu
                     else f"CPU: {self._dev_msg}" if gpu_ok
                     else f"⚠ {self._dev_msg}")
        label_color = GREEN if self.is_gpu else (YELLOW if gpu_ok else ORANGE)
        tk.Label(body, text=label_text,
                 font=FS, fg=label_color, bg=BG,
                 anchor='w', wraplength=350, justify='left').pack(fill='x', padx=6)

        # Collapse-/expand-all for the sections below.
        ec = tk.Frame(body, bg=BG); ec.pack(fill='x', padx=6, pady=(4, 0))
        tk.Label(ec, text="sections:", font=FS, fg=TXT, bg=BG).pack(side='left')
        tk.Button(ec, text="\u2212 collapse all", font=FS, fg=BTNFG, bg=BTNBG,
                  activebackground=BTNACT, activeforeground='white', relief='flat',
                  bd=0, padx=6, pady=1, cursor='hand2',
                  command=lambda: self._rail_collapse_all(True)).pack(side='left', padx=3)
        tk.Button(ec, text="+ expand all", font=FS, fg=BTNFG, bg=BTNBG,
                  activebackground=BTNACT, activeforeground='white', relief='flat',
                  bd=0, padx=6, pady=1, cursor='hand2',
                  command=lambda: self._rail_collapse_all(False)).pack(side='left', padx=3)

        # Per-lens detection blocks
        self._build_lens_block(body, "TELE")
        self._build_lens_block(body, "WIDE")

        # Stream on/off controls
        self._build_stream_block(body)

        # Dwarf 3 on-board capture (record Tele to the Dwarf's SD card)
        self._build_capture_block(body)

        # Shared overlay controls
        self._build_overlay_block(body)

        # One-shot Dwarf FTP pull + PODS detection (no recording step) —
        # replaces the old browse/download/delete DWARF FILES panel.
        self._build_download_analyze_block(body)

        # AutoCollect: unattended record-only duty cycle
        self._build_autocollect_block(body)

        # Start fully collapsed, so the rail opens tidy.
        self._rail_collapse_all(True)

    # ── Collapsible right-rail section ───────────────────────────────────────
    def _csec(self, parent, text):
        """A right-rail section whose header (a clickable caret + title) toggles
        the visibility of its body. Returns the body frame — callers pack their
        widgets into it exactly as they did with the old plain _sec() + frame.
        The left control rail keeps using the non-collapsible _sec()."""
        holder = tk.Frame(parent, bg=BG)
        holder.pack(fill='x')
        hdr = tk.Frame(holder, bg=BG, cursor='hand2')
        hdr.pack(fill='x', pady=(7, 2))
        caret = tk.Label(hdr, text="\u25be", font=FSB, fg=ACLT, bg=BG)   # ▾ open
        caret.pack(side='left', padx=(2, 3))
        tk.Label(hdr, text=f"\u2500\u2500 {text} \u2500\u2500", font=FSB,
                 fg=ACLT, bg=BG, anchor='w').pack(side='left', fill='x', expand=True)
        body = tk.Frame(holder, bg=PANEL)
        body.pack(fill='x', pady=(0, 2), padx=2)

        state = {"open": True}

        def _toggle(_e=None):
            if state["open"]:
                body.pack_forget()
                caret.configure(text="\u25b8")          # ▸ collapsed
                state["open"] = False
            else:
                body.pack(fill='x', pady=(0, 2), padx=2)
                caret.configure(text="\u25be")          # ▾ open
                state["open"] = True

        # The whole header row is the hit target (caret + title label).
        hdr.bind("<Button-1>", _toggle)
        for w in hdr.winfo_children():
            w.bind("<Button-1>", _toggle)

        self._rail_collapsibles.append(
            {"title": text, "body": body, "caret": caret,
             "state": state, "toggle": _toggle})
        return body

    def _rail_collapse_all(self, collapse: bool) -> None:
        """Collapse (True) or expand (False) every right-rail section."""
        for c in getattr(self, "_rail_collapsibles", []):
            if collapse == c["state"]["open"]:   # needs to change → toggle
                c["toggle"]()

    def _rail_collapse_all_except(self, keep_open_title: str) -> None:
        """Collapse every right-rail section except the one titled
        `keep_open_title` (exact match against the text passed to _csec).
        Used on launch so the rail starts tidy with just the one section
        the operator needs most already open."""
        for c in getattr(self, "_rail_collapsibles", []):
            want_open = (c["title"] == keep_open_title)
            if want_open != c["state"]["open"]:  # needs to change → toggle
                c["toggle"]()

    def _build_lens_block(self, parent, name: str) -> None:
        p = self._csec(parent, f"{name} DETECTION")
        self._lock_frames[f"DETECTION_{name}"] = p

        vars_ = {}

        # Row: ENABLE toggle · DAY/NIGHT toggle · status
        r0 = tk.Frame(p, bg=PANEL); r0.pack(fill='x', pady=3)
        en_btn = tk.Button(r0, text="▶ ENABLE", font=FSB, fg='white',
                           bg='#065f46', activebackground=BTNACT, relief='flat',
                           bd=0, padx=8, pady=2, cursor='hand2',
                           command=lambda n=name: self._toggle_detection(n))
        en_btn.pack(side='left', padx=(8, 4))

        dn_var = tk.BooleanVar(value=DO_DEFAULT_DAY_MODE)   # True = day, False = night
        dn_btn = tk.Button(r0, text=("DAY" if DO_DEFAULT_DAY_MODE else "NIGHT"),
                           font=FS,
                           fg=('black' if DO_DEFAULT_DAY_MODE else BTNFG),
                           bg=(ORANGE if DO_DEFAULT_DAY_MODE else BTNBG),
                           activebackground=BTNACT, relief='flat', bd=0,
                           padx=8, pady=2, cursor='hand2',
                           command=lambda n=name: self._toggle_daynight(n))
        dn_btn.pack(side='left', padx=4)

        # Summary-video progress (text), sits right next to NIGHT/DAY.
        summary_var = tk.StringVar(value="")
        summary_lbl = tk.Label(r0, textvariable=summary_var, font=FSB,
                               fg=ACLT, bg=PANEL, anchor='w')
        summary_lbl.pack(side='left', padx=(4, 0))

        status_var = tk.StringVar(value="idle")
        tk.Label(r0, textvariable=status_var, font=FS, fg=TXT, bg=PANEL,
                 anchor='e').pack(side='right', fill='x', expand=True, padx=8)

        # TELE only: optionally record the full-resolution Tele feed onto the
        # Dwarf 3's SD card whenever Tele detection is enabled, so there's a
        # full-res master to re-analyse later.
        if name == "TELE":
            rr = tk.Frame(p, bg=PANEL); rr.pack(fill='x', pady=(0, 2), padx=8)
            self._rec_on_detect_var = tk.BooleanVar(value=False)
            tk.Checkbutton(
                rr, text="Record Tele \u2192 Dwarf when detection ON",
                variable=self._rec_on_detect_var, font=FS, fg=TXT, bg=PANEL,
                activebackground=PANEL, activeforeground=TXTBR,
                selectcolor=BTNBG, anchor='w', highlightthickness=0, bd=0
            ).pack(fill='x')

        # Stats grid (2 columns of label:value)
        grid = tk.Frame(p, bg=PANEL); grid.pack(fill='x', pady=2, padx=8)
        stat_keys = [("frames", "Frames"), ("fps", "FPS"),
                     ("written", "Written"), ("elapsed", "Elapsed")]
        for i, (key, lbl) in enumerate(stat_keys):
            row, col = divmod(i, 2)
            cell = tk.Frame(grid, bg=PANEL)
            cell.grid(row=row, column=col, sticky='w', padx=(0, 12), pady=1)
            tk.Label(cell, text=f"{lbl}:", font=FS, fg=TXT, bg=PANEL,
                     width=8, anchor='w').pack(side='left')
            sv = tk.StringVar(value="--")
            tk.Label(cell, textvariable=sv, font=FSB, fg=TXTBR, bg=PANEL,
                     width=7, anchor='w').pack(side='left')
            vars_[key] = sv

        # Sensitivity dropdown (replaces the old Active-thr readout + manual
        # threshold slider with a fixed set of named presets).
        sr = tk.Frame(p, bg=PANEL); sr.pack(fill='x', pady=(2, 4), padx=8)
        tk.Label(sr, text="Sensitivity", font=FS, fg=TXT, bg=PANEL,
                 width=12, anchor='w').pack(side='left')
        sens_var = tk.StringVar(value=DEFAULT_SENSITIVITY)
        sens_menu = tk.OptionMenu(sr, sens_var, *[n for n, _ in SENSITIVITY_LEVELS],
                                  command=lambda v, n=name: self._on_sensitivity_change(n, v))
        sens_menu.configure(font=FS, bg=BTNBG, fg=TXTBR, activebackground=BTNACT,
                            activeforeground=TXTBR, highlightthickness=0, bd=0,
                            relief='flat', anchor='w', width=8)
        sens_menu["menu"].configure(font=FS, bg=BTNBG, fg=TXTBR,
                                    activebackground=ACLT)
        sens_menu.pack(side='left', padx=4)
        vars_["sensitivity"] = sens_var

        # Top-track readout
        top = tk.StringVar(value="")
        tk.Label(p, textvariable=top, font=FS, fg='#0ea5e9', bg=PANEL,
                 anchor='w', justify='left', wraplength=350).pack(
            fill='x', padx=8, pady=(0, 3))
        vars_["toptracks"] = top

        self._ons_vars[name] = vars_
        self._ons_widgets[name] = {
            "enable_btn": en_btn, "daynight_btn": dn_btn,
            "daynight_var": dn_var, "status": status_var, "sens_menu": sens_menu,
            "summary_var": summary_var, "summary_lbl": summary_lbl,
        }

    def _build_stream_block(self, parent) -> None:
        """STREAMS section: an on/off toggle for the WIDE lens feed.

        Turning the feed OFF stops the RTSP decode for the wide pane (and any
        active wide detection so its worker isn't left starved); turning it ON
        re-opens the feed using the current controller IP."""
        p = self._csec(parent, "STREAMS")
        self._lock_frames["STREAMS"] = p
        row = tk.Frame(p, bg=PANEL); row.pack(fill='x', pady=4, padx=6)

        self._wide_stream_on = True
        self._wide_stream_btn = tk.Button(
            row, text="◉ WIDE STREAM  ON", font=FSB, fg='white',
            bg='#065f46', activebackground=BTNACT, relief='flat', bd=0,
            padx=8, pady=3, cursor='hand2', anchor='w',
            command=self._toggle_wide_stream)
        self._wide_stream_btn.pack(side='left', fill='x', expand=True, padx=2)

        # Wide-lens reticle (a small green + at the centre of the wide view only)
        rrow = tk.Frame(p, bg=PANEL); rrow.pack(fill='x', pady=(0, 4), padx=6)
        self._wide_reticle_on = False
        self._wide_reticle_btn = tk.Button(
            rrow, text="\u2295 WIDE RETICLE  OFF", font=FSB, fg='white',
            bg='#444444', activebackground=BTNACT, relief='flat', bd=0,
            padx=8, pady=3, cursor='hand2', anchor='w',
            command=self._toggle_wide_reticle)
        self._wide_reticle_btn.pack(side='left', fill='x', expand=True, padx=2)

    def _toggle_wide_reticle(self) -> None:
        pane = getattr(self, "wide_pane", None)
        btn = getattr(self, "_wide_reticle_btn", None)
        if pane is None or btn is None:
            return
        self._wide_reticle_on = not self._wide_reticle_on
        pane.show_reticle = self._wide_reticle_on
        # Force a repaint so the reticle appears/disappears immediately.
        pane._last_box = None
        if self._wide_reticle_on:
            btn.configure(text="\u2295 WIDE RETICLE  ON", bg='#0a6640')
        else:
            btn.configure(text="\u2295 WIDE RETICLE  OFF", bg='#444444')

    def _toggle_wide_stream(self) -> None:
        pane = getattr(self, "wide_pane", None)
        btn = getattr(self, "_wide_stream_btn", None)
        if pane is None or btn is None:
            return
        if self._wide_stream_on:
            # ── Turn OFF ──
            # Stop wide detection first so its worker isn't left without frames.
            det = self.detectors.get("WIDE")
            if det is not None and det.enabled.is_set():
                self._toggle_detection("WIDE")
            try:
                pane.stop()
            except Exception:
                pass
            self._wide_stream_on = False
            btn.configure(text="○ WIDE STREAM  OFF", bg='#7f1d1d')
        else:
            # ── Turn ON ── re-open the feed with the current controller IP.
            ip = self.ip_var.get().strip()
            if ip:
                try:
                    pane.start(ip)
                except Exception:
                    pass
            self._wide_stream_on = True
            btn.configure(text="◉ WIDE STREAM  ON", bg='#065f46')

    def _build_overlay_block(self, parent) -> None:
        p = self._csec(parent, "OVERLAY  (both lenses)")

        tog = tk.Frame(p, bg=PANEL); tog.pack(fill='x', pady=4, padx=6)
        toggles = [("TRAILS", "show_trails"), ("LEADER", "show_leader"),
                   ("BLOCK", "show_datablock")]
        for label, attr in toggles:
            state = [True]
            btn = tk.Button(tog, text=label, font=FS, fg='white',
                            bg='#0a6640', activebackground=BTNACT, relief='flat',
                            bd=0, padx=6, pady=2, width=7, cursor='hand2')

            def _mk(a=attr, s=state, b=btn):
                def _t():
                    s[0] = not s[0]
                    b.configure(bg=('#0a6640' if s[0] else '#444444'))
                    self.overlay_cfg.set(**{a: s[0]})
                return _t
            btn.configure(command=_mk())
            btn.pack(side='left', padx=2)

        tl = tk.Frame(p, bg=PANEL); tl.pack(fill='x', pady=(2, 6), padx=8)
        tk.Label(tl, text="Trail len", font=FS, fg=TXT, bg=PANEL,
                 width=9, anchor='w').pack(side='left')
        tl_val = tk.StringVar(value="60")
        tk.Label(tl, textvariable=tl_val, font=FSB, fg=TXTBR, bg=PANEL,
                 width=4, anchor='w').pack(side='right')

        def _on_tl(v):
            iv = max(5, min(240, int(float(v))))
            self.overlay_cfg.set(trail_len=iv)
            tl_val.set(str(iv))
        s = tk.Scale(tl, from_=5, to=240, orient='horizontal', showvalue=False,
                     length=170, bg=PANEL, fg=TXTBR, troughcolor=BTNBG,
                     highlightthickness=0, bd=0, sliderrelief='flat',
                     activebackground=ACLT, sliderlength=14, width=10,
                     command=_on_tl)
        s.set(60)
        s.pack(side='left', padx=4)

    # ── Dwarf 3 on-board capture (record Tele to SD) ─────────────────────────
    def _build_capture_block(self, parent) -> None:
        p = self._csec(parent, "DWARF CAPTURE")
        self._lock_frames["DWARF_CAPTURE"] = p
        row = tk.Frame(p, bg=PANEL); row.pack(fill='x', pady=4, padx=6)
        self._ons_rec_btn = tk.Button(
            row, text="\u25cf REC TELE \u2192 DWARF", font=FSB, fg='white',
            bg='#065f46', activebackground=BTNACT, relief='flat', bd=0,
            padx=8, pady=3, cursor='hand2', anchor='w',
            command=self._toggle_record)
        self._ons_rec_btn.pack(side='left', fill='x', expand=True, padx=2)
        tk.Label(p, text="Records the live Tele feed onto the Dwarf 3's own SD "
                         "card (not to this PC). Synced with the rail REC button.",
                 font=FS, fg='#475569', bg=PANEL, anchor='w',
                 wraplength=340, justify='left').pack(fill='x', padx=8, pady=(0, 4))

    def _toggle_record(self):
        # dcnt.App._toggle_record sends START/STOP_RECORD, flips self._recording,
        # and updates the rail REC button. Mirror that state onto the PODS button
        # so the two stay in sync no matter which one is pressed.
        super()._toggle_record()
        self._sync_ons_rec_btn()

    def _sync_ons_rec_btn(self):
        btn = getattr(self, "_ons_rec_btn", None)
        if btn is None:
            return
        on = getattr(self, "_recording", False)
        btn.configure(text=("\u25a0 STOP REC (Dwarf)" if on else "\u25cf REC TELE \u2192 DWARF"),
                      bg=('#7f1d1d' if on else '#065f46'))

    # ── Download & Analyze — one-shot Dwarf FTP pull (+ optional PODS detect) ─
    # Mirrors AutoCollect's download -> detect pipeline, minus the recording
    # step: list the recordings folder over FTP, download only the files not
    # already sitting in ./DownloadAnalyze/downloads (by filename), then
    # optionally run each new file through PODS's normal file pipeline —
    # same as AutoCollect's per-file detection, just triggered once on demand
    # instead of on a recording duty cycle. DOWNLOAD ONLY does the same FTP
    # pull/skip-if-present logic without the detection pass.
    def _build_download_analyze_block(self, parent) -> None:
        self._dl_dir = DOWNLOAD_ANALYZE_DOWNLOADS_DIR   # default destdir for _start_download
        self._ftp_path = AC_RECORDINGS_PATH             # hint only; auto-resolved per run
        p = self._csec(parent, "DOWNLOAD & ANALYZE")

        brow = tk.Frame(p, bg=PANEL); brow.pack(fill='x', pady=(4, 2), padx=6)
        self._da_analyze_btn = tk.Button(
            brow, text="\u2b07 DOWNLOAD & ANALYZE", font=FSB, fg='white',
            bg=ACCENT, activebackground=BTNACT, relief='flat', bd=0,
            padx=8, pady=3, cursor='hand2', anchor='w',
            command=lambda: self._da_toggle(True))
        self._da_analyze_btn.pack(side='left', fill='x', expand=True, padx=2)

        brow2 = tk.Frame(p, bg=PANEL); brow2.pack(fill='x', pady=(0, 2), padx=6)
        self._da_dlonly_btn = tk.Button(
            brow2, text="\u2b07 DOWNLOAD ONLY", font=FSB, fg='white',
            bg=BTNBG, activebackground=BTNACT, relief='flat', bd=0,
            padx=8, pady=3, cursor='hand2', anchor='w',
            command=lambda: self._da_toggle(False))
        self._da_dlonly_btn.pack(side='left', fill='x', expand=True, padx=2)

        # Danger row: wipe every video off the Dwarf over FTP. Lists first,
        # confirms with a count + total size, then DELEs each one. Videos only
        # (AC_VIDEO_EXTS), in the resolved recordings folder, on the device.
        brow3 = tk.Frame(p, bg=PANEL); brow3.pack(fill='x', pady=(0, 2), padx=6)
        self._del_btn = tk.Button(
            brow3, text="\U0001f5d1 DELETE ALL VIDEOS ON DWARF", font=FSB,
            fg='white', bg='#7f1d1d', activebackground='#991b1b',
            relief='flat', bd=0, padx=8, pady=3, cursor='hand2', anchor='w',
            command=self._delete_all_videos)
        self._del_btn.pack(side='left', fill='x', expand=True, padx=2)
        self._del_busy = False
        self._del_state = {}
        self._del_after_id = None

        # Live status (mirrors AutoCollect's step line)
        self._da_step_var = tk.StringVar(value="idle")
        tk.Label(p, textvariable=self._da_step_var, font=FSB, fg=ACLT,
                 bg=PANEL, anchor='w', wraplength=340, justify='left').pack(
            fill='x', padx=8, pady=(6, 0))

        # Overall progress: files downloaded (+ analyzed) of total found this
        # run. Title + status share one row, matching Download/Detection below.
        files_row = tk.Frame(p, bg=PANEL); files_row.pack(fill='x', padx=8)
        tk.Label(files_row, text="Files", font=FS, fg='#94a3b8', bg=PANEL,
                 anchor='w').pack(side='left')
        self._da_files_var = tk.StringVar(value="")
        tk.Label(files_row, textvariable=self._da_files_var, font=FS,
                 fg='#94a3b8', bg=PANEL, anchor='e').pack(side='left', padx=(6, 0))
        self._da_overall_bar = CanvasProgressBar(p, fill=PURPLE)
        self._da_overall_bar.pack(fill='x', padx=8, pady=(1, 4))

        # Download progress. Title + status share one row, e.g. "Download — Running".
        dl_row = tk.Frame(p, bg=PANEL); dl_row.pack(fill='x', padx=8)
        tk.Label(dl_row, text="Download", font=FS, fg='#94a3b8', bg=PANEL,
                 anchor='w').pack(side='left')
        self._da_dl_status_var = tk.StringVar(value="Standby")
        self._da_dl_status_lbl = tk.Label(
            dl_row, textvariable=self._da_dl_status_var, font=FS,
            fg='#94a3b8', bg=PANEL, anchor='e')
        self._da_dl_status_lbl.pack(side='left', padx=(6, 0))
        self._da_dl_bar = CanvasProgressBar(p, fill=ORANGE)
        self._da_dl_bar.pack(fill='x', padx=8, pady=(1, 4))

        # Detection progress. Title + status share one row, e.g. "Detection — Running".
        det_row = tk.Frame(p, bg=PANEL); det_row.pack(fill='x', padx=8)
        tk.Label(det_row, text="Detection", font=FS, fg='#94a3b8', bg=PANEL,
                 anchor='w').pack(side='left')
        self._da_detect_status_var = tk.StringVar(value="Standby")
        self._da_detect_status_lbl = tk.Label(
            det_row, textvariable=self._da_detect_status_var, font=FS,
            fg='#94a3b8', bg=PANEL, anchor='e')
        self._da_detect_status_lbl.pack(side='left', padx=(6, 0))
        self._da_detect_bar = CanvasProgressBar(p, fill=GREEN)
        self._da_detect_bar.pack(fill='x', padx=8, pady=(1, 4))

        # -- shared low-level download plumbing (also used by AutoCollect) --
        # _start_download()/_download_worker()/_download_done() always report
        # progress through these two bars + this status var, regardless of
        # caller. Kept off-screen (never packed) here since this panel shows
        # its own Download bar/status above, driven by _da_dl_tick polling
        # the same self._dl_state.
        self._dl_bar_file = CanvasProgressBar(p, fill=ACCENT)
        self._dl_bar_total = CanvasProgressBar(p, fill=GREEN)
        self._files_status_var = self._da_step_var
        self._dl_busy = False
        self._dl_state = {}

        # Download & Analyze run state
        self._da_active = False
        self._da_analyze = False
        self._da_cancel_requested = False
        self._da_after_id = None
        self._da_ftp_path = AC_RECORDINGS_PATH
        self._da_files_total = 0
        self._da_files_done = 0
        self._da_files_queued = 0
        self._da_files_detected = 0
        self._da_clips_written = 0
        self._da_detect_q = None
        self._da_detect_thread = None
        self._da_detect_stop = None
        self._da_detecting = False
        self._da_detect_current = None
        self._da_detect_run_dir = None
        self._da_file_start_time = None

    def _ftp_host(self) -> str:
        """The Dwarf to talk FTP to is always whichever one is currently
        connected — same IP as the CONNECTION section, no separate field."""
        return self.ip_var.get().strip()

    # -- helpers ---------------------------------------------------------------
    @staticmethod
    def _fmt_elapsed(start) -> str:
        """mm:ss (or h:mm:ss) since a time.monotonic() start, '--' if None."""
        if start is None:
            return "--"
        secs = int(max(0.0, time.monotonic() - start))
        h, rem = divmod(secs, 3600)
        m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    @staticmethod
    def _human_bytes(n) -> str:
        try:
            n = float(n)
        except Exception:
            return "?"
        for unit in ("B", "KB", "MB", "GB", "TB"):
            if n < 1024:
                return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
            n /= 1024
        return f"{n:.1f} PB"

    def _dl_guard(self) -> bool:
        """True (and warn) if a file operation is already running."""
        if getattr(self, "_dl_busy", False):
            self._files_status_var.set("\u23f3 a file operation is already running \u2026")
            return True
        return False

    # -- generic download (shared by DOWNLOAD & ANALYZE and AutoCollect) ------
    def _start_download(self, names, label, remote_path=None, on_done=None,
                        destdir=None):
        if self._dl_guard():
            if on_done:
                on_done(0, ["busy"], "busy", len(names))
            return
        host = self._ftp_host()
        if not host:
            self._files_status_var.set("\u26a0 no IP")
            if on_done:
                on_done(0, ["no IP"], "no IP", len(names))
            return
        destdir = destdir if destdir is not None else self._dl_dir
        try:
            destdir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self._files_status_var.set(f"\u274c can't create folder: {e}")
            if on_done:
                on_done(0, [str(e)], str(e), len(names))
            return
        self._dl_on_done = on_done
        self._dl_busy = True
        self._dl_state = {"active": True, "files_total": len(names),
                          "files_done": 0, "cur_name": "",
                          "cur_done": 0, "cur_total": 0, "saved_paths": [],
                          "destdir": str(destdir)}
        self._dl_bar_file.reset("")
        self._dl_bar_total.reset("")
        self._files_status_var.set(label)
        path = remote_path if remote_path is not None else self._ftp_path
        threading.Thread(target=self._download_worker,
                         args=(host, path, list(names), destdir),
                         daemon=True).start()
        self.root.after(80, self._dl_poll)

    def _download_worker(self, host, path, names, destdir):
        from ftplib import FTP
        st = self._dl_state
        err = None
        saved = 0
        fails = []
        try:
            ftp = FTP()
            ftp.connect(host, DWARF_FTP_PORT, timeout=8)
            ftp.login()
            try:
                ftp.voidcmd("TYPE I")          # binary, so SIZE works
            except Exception:
                pass
            if path and path != "/":
                ftp.cwd(path)
            for i, name in enumerate(names):
                st["files_done"] = i
                st["cur_name"] = name
                st["cur_done"] = 0
                try:
                    st["cur_total"] = ftp.size(name) or 0
                except Exception:
                    st["cur_total"] = 0
                dest = destdir / name.rsplit("/", 1)[-1]
                try:
                    with open(dest, "wb") as f:
                        def _cb(chunk, _f=f):
                            _f.write(chunk)
                            st["cur_done"] = st.get("cur_done", 0) + len(chunk)
                        ftp.retrbinary(f"RETR {name}", _cb, blocksize=65536)
                    saved += 1
                    # Record the exact absolute path the file landed at so the
                    # caller never has to reconstruct it (avoids CWD/relative
                    # path mismatches between download and detection).
                    try:
                        st.setdefault("saved_paths", []).append(str(dest.resolve()))
                    except Exception:
                        st.setdefault("saved_paths", []).append(str(dest))
                except Exception as e:
                    fails.append(f"{name}: {e}")
            st["files_done"] = len(names)
            try: ftp.quit()
            except Exception: ftp.close()
        except Exception as e:
            err = str(e)
        self.root.after(0, lambda: self._download_done(saved, fails, err, len(names)))

    def _dl_poll(self):
        """Main-thread animator: paint the (off-screen) shared bars from the
        shared state. self._da_dl_tick paints the on-screen Download bar."""
        st = getattr(self, "_dl_state", {})
        if not st.get("active"):
            return
        ft = st.get("files_total", 1) or 1
        fd = st.get("files_done", 0)
        cd = st.get("cur_done", 0)
        ct = st.get("cur_total", 0)
        cur_frac = (cd / ct) if ct else 0.0
        if ct:
            self._dl_bar_file.set(
                cur_frac,
                f"{self._human_bytes(cd)} / {self._human_bytes(ct)}  "
                f"({cur_frac * 100:.0f}%)")
        else:
            self._dl_bar_file.set(0.0, f"{self._human_bytes(cd)} \u2026")
        total_frac = (fd + cur_frac) / ft
        self._dl_bar_total.set(total_frac,
                               f"{fd}/{ft} files  ({total_frac * 100:.0f}%)")
        self.root.after(80, self._dl_poll)

    def _download_done(self, saved, fails, err, total):
        self._dl_state["active"] = False
        self._dl_busy = False
        cb = getattr(self, "_dl_on_done", None)
        self._dl_on_done = None
        if err:
            self._dl_bar_total.set(0.0, "failed")
            self._files_status_var.set(f"\u274c download failed: {err}")
            if cb:
                cb(saved, fails, err, total)
            return
        self._dl_bar_file.set(1.0, "done")
        self._dl_bar_total.set(1.0, f"{saved}/{total} files")
        dest_label = self._dl_state.get("destdir", str(self._dl_dir))
        if fails:
            self._files_status_var.set(
                f"\u26a0 saved {saved}/{total} \u2192 {dest_label}; "
                f"{len(fails)} failed ({fails[0]})")
        else:
            self._files_status_var.set(
                f"\u2705 saved {saved} file(s) \u2192 {dest_label}")
        if cb:
            cb(saved, fails, err, total)

    # -- bar-title status (Running / Standby / Complete), mirrors _ac_set_status
    def _da_set_status(self, which: str, text: str) -> None:
        var = getattr(self, f"_da_{which}_status_var", None)
        lbl = getattr(self, f"_da_{which}_status_lbl", None)
        if var is None:
            return
        var.set(text)
        if lbl is not None:
            key = text.split(" ", 1)[0]
            lbl.configure(fg=self._AC_STATUS_COLORS.get(key, '#94a3b8'))

    def _da_known_filenames(self) -> set:
        """Every filename already present anywhere this app writes downloaded
        or detected recordings: DownloadAnalyze's own downloads folder,
        AutoCollect's downloads folder (same raw Dwarf filenames, pulled by a
        prior AutoCollect run), and everything under LiveDetect (the live
        TELE/WIDE detection output tree) — so a recording already fetched or
        processed by any of the app's other pipelines is never re-downloaded
        here. Walked fresh once per run (from the listing worker thread, not
        the GUI thread) rather than cached, so it always reflects what's
        actually on disk right now."""
        names = set()
        for d in (DOWNLOAD_ANALYZE_DOWNLOADS_DIR, AUTOCOLLECT_DOWNLOADS_DIR):
            try:
                if d.exists():
                    for f in d.iterdir():
                        if f.is_file() and f.stat().st_size > 0:
                            names.add(f.name)
            except Exception:
                pass
        try:
            if LIVEDETECT_DIR.exists():
                for f in LIVEDETECT_DIR.rglob("*"):
                    try:
                        if f.is_file() and f.stat().st_size > 0:
                            names.add(f.name)
                    except Exception:
                        pass
        except Exception:
            pass
        return names

    def _da_already_downloaded(self, name: str, known: "set | None" = None) -> bool:
        """True if `name` already has a non-empty local copy somewhere this
        app keeps downloaded/detected recordings. Pass `known` (from
        _da_known_filenames) to check a whole batch efficiently; omitted, it
        falls back to a direct check against DownloadAnalyze's own folder."""
        base = name.rsplit("/", 1)[-1]
        if known is not None:
            return base in known
        p = DOWNLOAD_ANALYZE_DOWNLOADS_DIR / base
        try:
            return p.exists() and p.stat().st_size > 0
        except Exception:
            return False

    # -- start / stop ----------------------------------------------------------
    def _da_toggle(self, analyze: bool):
        if self._da_active:
            self._da_stop()
        else:
            self._da_start(analyze)

    def _da_start(self, analyze: bool):
        if self._da_active:
            return
        if getattr(self, "_ac_active", False):
            self._da_step_var.set("\u26a0 AutoCollect is running \u2014 stop it first")
            return
        if not (getattr(self, "client", None) and self.client.connected):
            self._da_step_var.set("\u26a0 connect to the Dwarf first")
            return
        host = self._ftp_host()
        if not host:
            self._da_step_var.set("\u26a0 no IP \u2014 connect first or type the Dwarf IP")
            return
        try:
            DOWNLOAD_ANALYZE_DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            self._da_step_var.set(f"\u274c can't create folder: {e}")
            return

        self._da_active = True
        self._da_analyze = analyze
        self._da_cancel_requested = False
        self._da_files_total = 0
        self._da_files_done = 0
        self._da_files_queued = 0
        self._da_files_detected = 0
        self._da_clips_written = 0
        self._da_detect_current = None
        self._da_detecting = False
        self._da_detect_q = queue.Queue()
        self._da_detect_stop = threading.Event()
        self._da_detect_thread = None
        self._da_detect_run_dir = None
        self._da_file_start_time = None

        # Lock the operator controls for the duration of the run, same as
        # AutoCollect — and hand the wide pane's slot to the detection viewer
        # when this run will actually be analyzing files.
        self._set_sections_enabled(False)
        if analyze:
            self._ac_show_detect_viewer()

        self._da_overall_bar.reset("0/0")
        self._da_dl_bar.reset("idle")
        self._da_detect_bar.reset("idle")
        self._da_set_status("dl", "Standby")
        self._da_set_status("detect", "Standby")
        self._da_files_var.set("")
        self._da_step_var.set(f"FTP {host} \u2014 listing recordings \u2026")

        active_btn = self._da_analyze_btn if analyze else self._da_dlonly_btn
        other_btn = self._da_dlonly_btn if analyze else self._da_analyze_btn
        self._da_active_btn = active_btn
        self._da_other_btn = other_btn
        active_btn.configure(text="\u25a0 STOP", bg='#7f1d1d')
        try:
            other_btn.configure(state='disabled')
        except Exception:
            pass

        if analyze:
            if PODS_AVAILABLE and self.device is not None:
                try:
                    self._da_detect_run_dir = pods.make_run_folder(
                        DOWNLOAD_ANALYZE_DETECT_DIR)
                except Exception as e:
                    self._da_step_var.set(f"\u26a0 detection setup failed: {e}")
            else:
                self._da_step_var.set(
                    "\u26a0 detection unavailable (no PODS/CUDA) \u2014 "
                    "files will still be downloaded")
            self._da_detect_thread = threading.Thread(
                target=self._da_detect_worker, daemon=True)
            self._da_detect_thread.start()

        # Resolve the recordings folder the same way AutoCollect does: prefer
        # wherever AutoCollect last locked onto, then the Dwarf's known
        # recordings path, then root.
        cur = getattr(self, "_ac_ftp_path", None) or self._ftp_path or AC_RECORDINGS_PATH
        candidates = []
        for c in (cur, AC_RECORDINGS_PATH, "/"):
            if c and c not in candidates:
                candidates.append(c)
        self._da_ftp_path = candidates[0]

        threading.Thread(target=self._da_list_worker,
                         args=(host, candidates), daemon=True).start()
        self._da_dl_tick()

    def _da_stop(self, reason="stopped by user"):
        if not self._da_active:
            return
        self._da_cancel_requested = True
        self._da_step_var.set(f"{reason} \u2014 finishing current step \u2026")
        if self._da_detect_stop is not None:
            self._da_detect_stop.set()
        if not self._da_detecting and not getattr(self, "_dl_busy", False):
            self._da_finish(reason=reason)

    def _da_finish(self, reason="done"):
        if not self._da_active:
            return
        self._da_active = False
        if self._da_after_id is not None:
            try:
                self.root.after_cancel(self._da_after_id)
            except Exception:
                pass
            self._da_after_id = None
        self._set_sections_enabled(True)
        if self._da_analyze:
            self._ac_restore_wide()
        try:
            self._da_analyze_btn.configure(text="\u2b07 DOWNLOAD & ANALYZE",
                                           bg=ACCENT, state='normal')
            self._da_dlonly_btn.configure(text="\u2b07 DOWNLOAD ONLY",
                                          bg=BTNBG, state='normal')
        except Exception:
            pass
        detected_txt = (f", {self._da_files_detected} analyzed"
                        if self._da_analyze else "")
        self._da_step_var.set(f"\u2705 {reason} \u2014 {self._da_files_done} "
                              f"downloaded{detected_txt}")
        self._da_dl_bar.reset("done")
        self._da_set_status("dl", "Complete")
        self._da_set_status("detect", "Complete" if self._da_analyze else "Standby")

    # -- Download progress animator: paints _da_dl_bar from self._dl_state ----
    def _da_dl_tick(self):
        if not self._da_active:
            self._da_after_id = None
            return
        st = getattr(self, "_dl_state", {})
        if st.get("active"):
            cd = st.get("cur_done", 0); ct = st.get("cur_total", 0)
            fd = st.get("files_done", 0); ft = st.get("files_total", 1) or 1
            cur_frac = (cd / ct) if ct else 0.0
            total_frac = (fd + cur_frac) / ft
            self._da_dl_bar.set(total_frac,
                                f"{fd}/{ft} files ({total_frac * 100:.0f}%)")
            self._da_set_status("dl", "Running")
        self._da_after_id = self.root.after(150, self._da_dl_tick)

    # ════════════════════════════════════════════════════════════════════════
    # DELETE ALL VIDEOS ON DWARF — one-shot FTP wipe of the recordings folder
    # ════════════════════════════════════════════════════════════════════════
    # Lists the recordings folder over FTP (same path resolution the download
    # uses), keeps only video files (AC_VIDEO_EXTS), confirms with a count +
    # total size, then DELEs each one. Non-recursive: it clears the resolved
    # recordings folder only, videos only, on the device only — local copies
    # already pulled into ./DownloadAnalyze are never touched. Guarded so it
    # can't run while DOWNLOAD & ANALYZE, AutoCollect, or another file
    # operation is in flight.
    def _delete_all_videos(self) -> None:
        if getattr(self, "_del_busy", False):
            self._da_step_var.set("\u23f3 a delete is already running \u2026")
            return
        if getattr(self, "_da_active", False):
            self._da_step_var.set("\u26a0 Download & Analyze is running \u2014 stop it first")
            return
        if getattr(self, "_ac_active", False):
            self._da_step_var.set("\u26a0 AutoCollect is running \u2014 stop it first")
            return
        if getattr(self, "_dl_busy", False):
            self._da_step_var.set("\u23f3 a file operation is already running \u2026")
            return
        if not (getattr(self, "client", None) and self.client.connected):
            self._da_step_var.set("\u26a0 connect to the Dwarf first")
            return
        host = self._ftp_host()
        if not host:
            self._da_step_var.set("\u26a0 no IP \u2014 connect first or type the Dwarf IP")
            return

        # Resolve the recordings folder exactly like Download & Analyze does.
        cur = getattr(self, "_ac_ftp_path", None) or getattr(
            self, "_da_ftp_path", None) or self._ftp_path or AC_RECORDINGS_PATH
        candidates = []
        for c in (cur, AC_RECORDINGS_PATH, "/"):
            if c and c not in candidates:
                candidates.append(c)

        self._del_busy = True
        self._del_set_buttons(False)
        self._da_step_var.set(f"FTP {host} \u2014 listing videos to delete \u2026")
        self._da_files_var.set("")
        self._da_overall_bar.reset("")
        threading.Thread(target=self._del_list_worker,
                         args=(host, candidates), daemon=True).start()

    def _del_set_buttons(self, enabled: bool) -> None:
        """Lock/unlock the whole DOWNLOAD & ANALYZE button set during a wipe."""
        state = 'normal' if enabled else 'disabled'
        for name in ("_del_btn", "_da_analyze_btn", "_da_dlonly_btn"):
            btn = getattr(self, name, None)
            if btn is not None:
                try:
                    btn.configure(state=state)
                except Exception:
                    pass

    def _del_list_worker(self, host, candidates) -> None:
        """List the resolved recordings folder over FTP; return the video
        files (name, size) and the path they live in, back on the GUI thread."""
        from ftplib import FTP

        def _is_video(nm):
            return nm.lower().endswith(AC_VIDEO_EXTS)

        def _list_dir(ftp):
            sizes, names = {}, []
            try:
                for nm, facts in ftp.mlsd():
                    if nm in (".", "..") or facts.get("type") == "dir":
                        continue
                    names.append(nm)
                    try:
                        sizes[nm] = int(facts.get("size") or 0)
                    except (TypeError, ValueError):
                        sizes[nm] = -1
            except Exception:
                for nm in ftp.nlst():
                    base = nm.rsplit("/", 1)[-1]
                    if base in (".", ".."):
                        continue
                    try:
                        cur = ftp.pwd(); ftp.cwd(base); ftp.cwd(cur)  # dir → skip
                        continue
                    except Exception:
                        names.append(base)
                    try:
                        sizes[base] = ftp.size(base) or 0
                    except Exception:
                        sizes[base] = -1
            return names, sizes

        vids, sizes, used_path, err = [], {}, None, None
        try:
            ftp = FTP()
            ftp.connect(host, DWARF_FTP_PORT, timeout=10)
            ftp.login()
            try:
                ftp.voidcmd("TYPE I")
            except Exception:
                pass
            first_ok = None
            for cand in candidates:
                try:
                    ftp.cwd("/")
                    if cand and cand != "/":
                        ftp.cwd(cand)
                except Exception:
                    continue
                nm_list, sz = _list_dir(ftp)
                vlist = [n for n in nm_list if _is_video(n)]
                if first_ok is None:
                    first_ok = (cand or "/", vlist, sz)
                if vlist:
                    used_path, vids, sizes = (cand or "/"), vlist, sz
                    break
            if used_path is None and first_ok is not None:
                used_path, vids, sizes = first_ok
            if used_path is None:
                used_path = candidates[0] if candidates else "/"
            try:
                ftp.quit()
            except Exception:
                ftp.close()
        except Exception as e:
            err = str(e)
        total_bytes = sum(s for s in sizes.values() if s and s > 0)
        self.root.after(0, lambda: self._del_confirm_and_go(
            host, used_path, vids, total_bytes, err))

    def _del_confirm_and_go(self, host, path, vids, total_bytes, err) -> None:
        if err:
            self._da_step_var.set(f"\u274c FTP list failed: {err}")
            self._del_busy = False
            self._del_set_buttons(True)
            return
        if not vids:
            self._da_step_var.set(f"no videos found in {path} \u2014 nothing to delete")
            self._da_files_var.set("0 videos on device")
            self._del_busy = False
            self._del_set_buttons(True)
            return

        n = len(vids)
        size_txt = self._human_bytes(total_bytes) if total_bytes else "unknown size"
        self._da_files_var.set(f"{n} video(s) \u2014 {size_txt}")
        self._da_step_var.set(f"{n} video(s) found in {path} \u2014 awaiting confirmation")
        ok = messagebox.askyesno(
            "Delete all videos on Dwarf",
            f"Permanently delete ALL {n} video(s) from the Dwarf?\n\n"
            f"Folder:  {path}\n"
            f"Host:    {host}\n"
            f"Total:   {size_txt}\n\n"
            "This removes them from the telescope over FTP and cannot be "
            "undone. Local copies already in ./DownloadAnalyze are not "
            "affected.",
            icon='warning', default='no')
        if not ok:
            self._da_step_var.set("delete cancelled")
            self._del_busy = False
            self._del_set_buttons(True)
            return

        self._del_state = {"active": True, "total": n, "done": 0,
                           "deleted": 0, "cur": "", "fails": []}
        self._da_overall_bar.reset(f"0/{n}")
        self._da_step_var.set(f"deleting {n} video(s) from {path} \u2026")
        threading.Thread(target=self._del_worker,
                         args=(host, path, list(vids)), daemon=True).start()
        self._del_tick()

    def _del_worker(self, host, path, names) -> None:
        from ftplib import FTP
        st = self._del_state
        err = None
        try:
            ftp = FTP()
            ftp.connect(host, DWARF_FTP_PORT, timeout=10)
            ftp.login()
            if path and path != "/":
                ftp.cwd(path)
            for i, name in enumerate(names):
                st["done"] = i
                st["cur"] = name
                try:
                    ftp.delete(name)
                    st["deleted"] = st.get("deleted", 0) + 1
                except Exception as e:
                    st.setdefault("fails", []).append(f"{name}: {e}")
            st["done"] = len(names)
            try:
                ftp.quit()
            except Exception:
                ftp.close()
        except Exception as e:
            err = str(e)
        self.root.after(0, lambda: self._del_done(err))

    def _del_tick(self) -> None:
        st = getattr(self, "_del_state", {})
        if not st.get("active"):
            self._del_after_id = None
            return
        total = st.get("total", 1) or 1
        done = st.get("done", 0)
        frac = done / total
        self._da_overall_bar.set(frac, f"{done}/{total} ({frac * 100:.0f}%)")
        self._del_after_id = self.root.after(120, self._del_tick)

    def _del_done(self, err) -> None:
        st = getattr(self, "_del_state", {})
        st["active"] = False
        if self._del_after_id is not None:
            try:
                self.root.after_cancel(self._del_after_id)
            except Exception:
                pass
            self._del_after_id = None
        deleted = st.get("deleted", 0)
        total = st.get("total", 0)
        fails = st.get("fails", [])
        self._da_overall_bar.set(1.0 if not err else 0.0,
                                 f"{deleted}/{total}")
        if err:
            self._da_step_var.set(f"\u274c delete failed: {err} "
                                  f"({deleted}/{total} removed)")
        elif fails:
            self._da_step_var.set(
                f"\u26a0 deleted {deleted}/{total}; {len(fails)} failed "
                f"({fails[0]})")
        else:
            self._da_step_var.set(f"\u2705 deleted {deleted} video(s) from the Dwarf")
        self._da_files_var.set(f"{deleted} deleted")
        self._del_busy = False
        self._del_set_buttons(True)

    # -- FTP: list the recordings folder, download only files not already
    # sitting locally in ./DownloadAnalyze/downloads ---------------------------
    def _da_list_worker(self, host, candidates):
        from ftplib import FTP

        def _is_video(nm):
            return nm.lower().endswith(AC_VIDEO_EXTS)

        def _list_dir(ftp):
            """Return (names, sizes) for files in the current FTP dir."""
            sizes, names = {}, []
            try:
                for nm, facts in ftp.mlsd():
                    if nm in (".", "..") or facts.get("type") == "dir":
                        continue
                    names.append(nm)
                    try:
                        sizes[nm] = int(facts.get("size") or 0)
                    except (TypeError, ValueError):
                        sizes[nm] = -1
            except Exception:
                for nm in ftp.nlst():
                    base = nm.rsplit("/", 1)[-1]
                    if base in (".", ".."):
                        continue
                    try:
                        cur = ftp.pwd(); ftp.cwd(base); ftp.cwd(cur)  # dir → skip
                        continue
                    except Exception:
                        names.append(base)
                    try:
                        sizes[base] = ftp.size(base) or 0
                    except Exception:
                        sizes[base] = -1
            return names, sizes

        ready, all_names, err, used_path = [], [], None, None
        try:
            ftp = FTP()
            ftp.connect(host, DWARF_FTP_PORT, timeout=10)
            ftp.login()
            try:
                ftp.voidcmd("TYPE I")          # binary, so SIZE works
            except Exception:
                pass

            names, sizes1 = [], {}
            first_ok = None
            for cand in candidates:
                try:
                    ftp.cwd("/")
                    if cand and cand != "/":
                        ftp.cwd(cand)
                except Exception:
                    continue
                nm_list, sz = _list_dir(ftp)
                if first_ok is None:
                    first_ok = (cand or "/", nm_list, sz)
                if any(_is_video(n) for n in nm_list):
                    used_path, names, sizes1 = (cand or "/"), nm_list, sz
                    break
            if used_path is None and first_ok is not None:
                used_path, names, sizes1 = first_ok
            if used_path is None:
                used_path = "/"

            all_names = [n for n in names if _is_video(n)]
            known = self._da_known_filenames()
            new_names = [n for n in all_names
                        if not self._da_already_downloaded(n, known)]
            if new_names:
                # Settle-check: a recording is "ready" once its FTP size holds
                # steady across a short gap, same test AutoCollect uses, so a
                # still-writing file is never pulled mid-write.
                time.sleep(AC_SIZE_SETTLE_SECONDS)
                for nm in new_names:
                    try:
                        s2 = ftp.size(nm) or 0
                    except Exception:
                        s2 = -1
                    s1 = sizes1.get(nm, -1)
                    if s2 > 0 and s2 == s1:
                        ready.append(nm)
            try:
                ftp.quit()
            except Exception:
                ftp.close()
        except Exception as e:
            err = str(e)
        self.root.after(0, lambda: self._da_on_listed(ready, all_names, err, used_path))

    def _da_on_listed(self, ready, all_names, err, used_path):
        if not self._da_active:
            return
        if getattr(self, "_da_cancel_requested", False):
            self._da_finish(reason="stopped by user")
            return
        if used_path:
            self._da_ftp_path = used_path
        if err:
            self._da_step_var.set(f"\u274c FTP list failed: {err}")
            self._da_finish(reason="list failed")
            return
        if not ready:
            self._da_files_var.set(f"{len(all_names)} file(s) on device "
                                   f"\u2014 0 new")
            self._da_step_var.set("no new files to download")
            self._da_finish(reason="no new files")
            return
        self._da_files_total = len(ready)
        self._da_files_done = 0
        self._da_files_var.set(f"{len(ready)} new file(s) found")
        self._da_overall_bar.set(0.0, f"0/{len(ready)}")
        self._da_step_var.set(f"downloading {len(ready)} new file(s) \u2026")
        self._da_set_status("dl", "Running")
        self._start_download(
            ready, f"Download & Analyze: downloading {len(ready)} file(s) \u2026",
            remote_path=self._da_ftp_path,
            destdir=DOWNLOAD_ANALYZE_DOWNLOADS_DIR,
            on_done=self._da_download_done)

    def _da_download_done(self, saved, fails, err, total):
        if not self._da_active:
            return
        self._da_set_status("dl", "Complete")
        if err:
            self._da_step_var.set(f"\u274c download failed: {err}")
            self._da_finish(reason="download failed")
            return
        saved_paths = (getattr(self, "_dl_state", {}) or {}).get("saved_paths") or []
        good = [Path(sp) for sp in saved_paths
               if Path(sp).exists() and Path(sp).stat().st_size > 0]
        self._da_files_done = len(good)
        self._da_overall_bar.set(len(good) / max(1, self._da_files_total),
                                 f"{len(good)}/{self._da_files_total}")
        if fails:
            self._da_step_var.set(f"\u26a0 downloaded {len(good)}/{total}; "
                                  f"{len(fails)} failed ({fails[0]})")
        else:
            self._da_step_var.set(f"\u2713 downloaded {len(good)} file(s)")

        if getattr(self, "_da_cancel_requested", False):
            self._da_finish(reason="stopped by user")
            return
        if not self._da_analyze:
            self._da_finish(reason="download complete")
            return
        if not good:
            self._da_finish(reason="nothing to analyze")
            return

        self._da_files_queued = 0
        self._da_files_detected = 0
        for p in good:
            self._da_files_queued += 1
            self._da_detect_q.put(p)
        self._da_detect_q.put(_DA_DETECT_SENTINEL)
        self._da_step_var.set(f"analyzing {len(good)} file(s) \u2026")

    # -- detection queue + worker (mirrors AutoCollect's, but a separate
    # queue/thread — the two never run at the same time) -----------------------
    def _da_make_detect_args(self):
        saved = sys.argv
        try:
            sys.argv = ["PODS.py"]
            a = pods.parse_args()
        finally:
            sys.argv = saved
        a.mask_editor = False
        a.display = True          # drives render_display() -> monitor.push_frame()
        a.display_mask = False
        a.heuristics = False
        a.no_progress = True
        a.output = DOWNLOAD_ANALYZE_DETECT_DIR
        a.day_mode = DO_DEFAULT_DAY_MODE
        a.threshold = DO_DEFAULT_THRESHOLD
        return a

    def _da_detect_worker(self):
        q = self._da_detect_q
        while True:
            if self._da_detect_stop is not None and self._da_detect_stop.is_set():
                LOGGER.debug("[DA] detect worker: stop signalled")
                break
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is _DA_DETECT_SENTINEL:
                LOGGER.debug("[DA] detect worker: sentinel \u2014 draining done")
                q.task_done()
                break
            local = Path(item)
            name = local.name
            self._da_detecting = True
            self._da_detect_current = name
            LOGGER.info("[DA] detect start: %s", name)
            self.root.after(0, lambda n=name, p=str(local):
                            self._da_detect_started(n, p))
            result = self._da_detect_file(local)
            self._da_detecting = False
            self._da_files_detected += 1
            self._da_detect_current = None
            LOGGER.info("[DA] detect done: %s \u2192 %s", name, result)
            self.root.after(0, lambda n=name, r=result:
                            self._da_detect_done(n, r))
            try:
                q.task_done()
            except Exception:
                pass
        self.root.after(0, self._da_detect_drained)

    def _da_detect_file(self, local: Path):
        """Run detection on one file (worker thread). Returns (status, info)."""
        if not (PODS_AVAILABLE and self.device is not None
                and self._da_detect_run_dir is not None):
            return ("skipped", "no PODS/CUDA")
        args = self._da_make_detect_args()
        # Shares the same live overlay + threshold-override hooks AutoCollect
        # uses (self._ac_thr_override / self._ac_push_detect_frame), so the
        # Sensitivity dropdown in the AutoCollect DETECTION block also applies
        # here — the two panels never run at the same time.
        monitor = _ACDetectMonitor(
            lambda payload: self.root.after(0, self._da_ingest_progress, payload),
            overlay_cfg=self.overlay_cfg,
            get_threshold_override=self._ac_get_thr_override,
            push_frame=self._ac_push_detect_frame)
        burn = None
        try:
            heading, slant = self._dr_now()
            burn = (f"HDG {heading:05.1f}deg   "
                    f"SLANT {slant:+.1f}deg")
        except Exception:
            pass
        try:
            clips = pods.process_one_video(
                local, self._da_detect_run_dir, args,
                self.device, monitor=monitor,
                n_written_so_far=self._da_clips_written,
                exclusion_regions=None, burn_label=burn)
            n = len(clips)
            self._da_clips_written += n
            return ("ok", n)
        except pods.VideoOpenError:
            # detect_and_track couldn't open the file (corrupt/unreadable).
            # PODS used to sys.exit(1) here; it now raises this instead so
            # it can't silently kill the worker thread.
            return ("error", "could not decode")
        except Exception as e:
            return ("error", str(e))

    def _da_detect_started(self, name, path):
        try:
            self._da_file_start_time = time.monotonic()
            if PODS_AVAILABLE and self.device is not None:
                self.detect_viewer.start_overlay(f"analyzing {name}")
            else:
                self.detect_viewer.play(path)
                self.detect_viewer.set_status(f"analyzing {name}")
        except Exception:
            pass
        self._da_detect_bar.reset("starting \u2026")
        self._da_set_status("detect", "Running")
        self._da_step_var.set(
            f"analyzing {name} "
            f"[{self._da_files_detected + 1}/{self._da_files_queued}] \u2026")

    def _da_ingest_progress(self, payload):
        if not self._da_active:
            return
        try:
            phase = payload.get("phase", "detect")
            frames = int(payload.get("frames", 0))
            total = int(payload.get("total_frames", 0))
            fps = float(payload.get("fps", 0.0))
            written = int(payload.get("written", 0))
        except Exception:
            return
        name = self._da_detect_current or ""
        label = "exporting" if phase == "export" else "detecting"
        if total > 0:
            pct = 100.0 * frames / total
            self._da_detect_bar.set(min(1.0, frames / total), f"{pct:.0f}%")
            eta_txt = self._fmt_clock((total - frames) / fps) if fps > 0 else None
            eta = f"  \u00b7  ETA {eta_txt}" if eta_txt else ""
            self._da_step_var.set(
                f"{label} {name} \u2014 {fps:.1f} fps  \u00b7  "
                f"{frames}/{total} ({pct:.0f}%){eta}  \u00b7  "
                f"{written} clip(s)")
        else:
            self._da_detect_bar.set(0.0, f"{frames}f")
            self._da_step_var.set(
                f"{label} {name} \u2014 {fps:.1f} fps  \u00b7  "
                f"{frames} frames  \u00b7  {written} clip(s)")

    def _da_detect_done(self, name, result):
        status, info = result
        if status == "ok":
            self._da_step_var.set(
                f"\u2713 analyzed {name} \u2014 {info} clip(s) "
                f"[{self._da_files_detected}/{self._da_files_queued}]")
        elif status == "skipped":
            self._da_step_var.set(f"\u2014 {name}: analysis skipped ({info})")
        else:
            self._da_step_var.set(f"\u26a0 {name}: {info}")
        self._da_overall_bar.set(
            self._da_files_detected / max(1, self._da_files_queued),
            f"{self._da_files_detected}/{self._da_files_queued}")
        if self._da_pending_detections() > 0:
            self._da_detect_bar.set(1.0, "done")
        else:
            self._da_detect_bar.reset("idle")

    def _da_pending_detections(self) -> int:
        q = self._da_detect_q
        if q is None:
            return 0
        return max(0, self._da_files_queued - self._da_files_detected
                   - (1 if self._da_detecting else 0))

    def _da_detect_drained(self):
        if not self._da_active:
            return
        self._da_set_status("detect", "Complete")
        reason = "stopped by user" if getattr(
            self, "_da_cancel_requested", False) else "analysis complete"
        self._da_finish(reason=reason)


    # ════════════════════════════════════════════════════════════════════════
    # Bottom viewer + control-section locking (used by AutoCollect)
    # ════════════════════════════════════════════════════════════════════════
    def _build_detect_viewer(self) -> None:
        """Create the AutoCollect detection viewer. It is NOT shown during normal
        operation — once AutoCollect starts it takes over the WIDE pane's slot
        (the wide live view isn't needed during an unattended capture run) and is
        restored when the run ends."""
        right = self.tele_pane.frame.master      # the video-column frame
        # Remember the wide pane's exact grid placement so we can restore it.
        self._wide_grid = self.wide_pane.frame.grid_info()
        self.detect_viewer = FilePlayerPane(
            right, self.root, "DETECTION  \u00b7  AutoCollect", self.log_q)
        # Built hidden; shown in the wide slot on AutoCollect start.
        self.detect_viewer.frame.grid(row=self._wide_grid.get("row", 1),
                                      column=0, sticky='nsew', padx=3,
                                      pady=(2, 3))
        self.detect_viewer.frame.grid_remove()

    def _ac_show_detect_viewer(self) -> None:
        """Swap the WIDE live pane out and the detection viewer in (same slot)."""
        try:
            self.wide_pane.frame.grid_remove()
        except Exception:
            pass
        try:
            self.detect_viewer.frame.grid()
        except Exception:
            pass

    def _ac_restore_wide(self) -> None:
        """Restore the WIDE live pane and hide the detection viewer."""
        try:
            self.detect_viewer.clear("idle")
            self.detect_viewer.frame.grid_remove()
        except Exception:
            pass
        try:
            self.wide_pane.frame.grid()
        except Exception:
            pass

    def _collect_lock_frames(self) -> None:
        """Resolve the rail sections (built by dcnt) that AutoCollect disables and
        merge them with the PODS-panel sections already registered in
        self._lock_frames. Matched by title prefix so minor label text changes
        don't break the lookup."""
        rail = getattr(self, "_rail_sections", {}) or {}
        # FOCUS and JOYSTICK/MOVEMENT deliberately excluded — the operator
        # needs to keep dialing focus in and repositioning the scope (nudge
        # buttons or a physical gamepad) while a mission is actually
        # recording, not just before it starts (feedback: locking either
        # out during a run was backwards).
        wanted = ("CONNECTION", "POINTING", "CAMERA")
        for title, frame in rail.items():
            for key in wanted:
                if title.upper().startswith(key):
                    self._lock_frames[key] = frame
                    break

    @staticmethod
    def _set_widget_tree_state(widget, state) -> None:
        """Recursively set `state` ('normal'/'disabled') on every interactive
        widget under `widget`. Containers and labels are walked but not changed."""
        for child in widget.winfo_children():
            cls = child.winfo_class()
            if cls in ("Button", "Entry", "Spinbox", "Scale", "Checkbutton",
                       "Radiobutton", "TButton", "TEntry", "TCombobox",
                       "TSpinbox", "Listbox", "Text", "Menubutton"):
                try:
                    child.configure(state=state)
                except Exception:
                    pass
            # Recurse regardless so nested rows are covered.
            try:
                self_children = child.winfo_children()
            except Exception:
                self_children = []
            if self_children:
                CombinedApp._set_widget_tree_state(child, state)

    def _set_sections_enabled(self, enabled: bool) -> None:
        """Enable/disable every control section AutoCollect takes over."""
        state = 'normal' if enabled else 'disabled'
        for frame in self._lock_frames.values():
            if frame is None:
                continue
            try:
                self._set_widget_tree_state(frame, state)
            except Exception:
                pass

    # ════════════════════════════════════════════════════════════════════════
    # AutoCollect — unattended record → download → DETECT duty cycle
    # ════════════════════════════════════════════════════════════════════════
    # Per cycle: record AC_RECORD_SECONDS → stop → pause AC_PAUSE_SECONDS → list
    # the recordings folder over FTP → start downloading the newest file(s) →
    # wait AC_OVERLAP_START_DELAY_SECONDS after the download STARTS (not after
    # it finishes) → begin the next recording. Recording and the FTP pull now
    # overlap instead of running back-to-back; when a download is still busy
    # by the time the next cycle finishes, that file simply stays unmarked and
    # is folded into the next listing's batch, so nothing is dropped — it just
    # queues up and downloads with whatever else is ready once the transfer
    # slot frees up. Once a file lands locally it's queued for detection (and
    # kicks the detector if idle). A background worker drains the detection
    # queue one file at a time, playing each clip in the bottom viewer and
    # running PODS's normal file pipeline (default settings, normal per-video
    # output folder, no summary clip). The kept queue guarantees every
    # downloaded file is detected even when detection lags behind capture.
    #
    # Runs until the cycle budget is reached, the user stops it, or battery falls
    # to AC_BATTERY_FLOOR%. On entry the Detection, Streams, Dwarf Capture,
    # Connection, Pointing and Camera sections are disabled; they are
    # re-enabled once capture and the detection backlog finish. Movement,
    # Joystick and Focus stay live throughout so the operator can keep
    # repositioning/focusing the scope during a run.
    def _build_autocollect_block(self, parent) -> None:
        p = self._csec(parent, "AUTOCOLLECT")

        # AutoCollect state
        self._ac_active = False        # whole run active (capture + detection)
        self._ac_capture_active = False  # recording cycles still running
        self._ac_capture_done = False    # all recordings captured + downloaded
        self._ac_after_ids = {}        # tag -> after id (so we can cancel)
        self._ac_total_cycles = 0      # number of recording cycles to run
        self._ac_record_seconds = AC_RECORD_SECONDS  # per-cycle length (from dropdown)
        self._ac_cycle = 0             # current cycle (1-based)
        self._ac_rec_start = None      # monotonic time current recording started
        self._ac_last_file = None      # newest file seen on the last listing
        self._ac_dl_name = None        # file currently downloading (or None)
        self._ac_last_rec_pose = None  # (heading, slant) when the last cycle's
                                        # recording stopped — see _ac_end_recording
        self._ac_final_grab_wait_start = None  # monotonic time _ac_begin_final_grab
                                        # started waiting on a busy download

        # Detection-queue state (the kept file list + its worker)
        self._ac_detect_q = None       # queue.Queue of local paths + sentinel
        self._ac_detect_thread = None  # background detection worker
        self._ac_detect_stop = None    # threading.Event — hard abort on close
        self._ac_detecting = False     # worker is mid-file
        self._ac_export_phase_active = False  # mid-file, in the export (not detect) pass
        self._ac_detect_current = None # name of file being detected
        self._ac_files_queued = 0      # total files queued for detection
        self._ac_files_detected = 0    # files whose detection has finished
        self._ac_clips_written = 0     # running clip count (n_written_so_far)
        self._ac_detect_run_dir = None # this session's PODS run folder
        self._ac_detect_args = None    # default file-mode PODS args
        self._ac_cur_file_args = None  # args actually in use for the file
                                        # currently being detected (per-file,
                                        # rebuilt fresh each file — see
                                        # _ac_detect_file)
        self._ac_file_start_time = None  # monotonic time current file started

        # Sensitivity override for the AC detection block's dropdown — read
        # once per frame by _ACDetectMonitor.get_threshold_override(), exactly
        # like StreamDetector's live TELE/WIDE override.
        self._ac_thr_lock = threading.Lock()
        self._ac_thr_override = SENSITIVITY_BY_NAME[DEFAULT_SENSITIVITY]

        # Row: number of cycles × per-cycle minutes (dropdown)
        r1 = tk.Frame(p, bg=PANEL); r1.pack(fill='x', pady=(4, 2), padx=6)
        tk.Label(r1, text="Run for", font=FS, fg=TXT, bg=PANEL).pack(side='left')
        self._ac_cycles_var = tk.StringVar(value="4")
        tk.Spinbox(r1, from_=1, to=999, increment=1, width=4,
                   textvariable=self._ac_cycles_var, font=FS, bg=BTNBG, fg=TXTBR,
                   insertbackground=TXTBR, relief='flat', bd=2,
                   buttonbackground=BTNBG, justify='right').pack(side='left', padx=4)
        tk.Label(r1, text="\u00d7", font=FS, fg=TXT, bg=PANEL).pack(side='left')
        self._ac_minutes_var = tk.StringVar(value=str(AC_RECORD_SECONDS // 60))
        self._ac_minutes_combo = ttk.Combobox(
            r1, width=4, font=FS, state='readonly',
            textvariable=self._ac_minutes_var,
            values=[str(m) for m in AC_CYCLE_MINUTES])
        self._ac_minutes_combo.pack(side='left', padx=4)
        tk.Label(r1, text="min cycles", font=FS, fg=TXT, bg=PANEL).pack(side='left')

        # Start/stop button
        brow = tk.Frame(p, bg=PANEL); brow.pack(fill='x', pady=2, padx=6)
        self._ac_btn = tk.Button(
            brow, text="\u23fa START AUTOCOLLECT", font=FSB, fg='white',
            bg='#065f46', activebackground=BTNACT, relief='flat', bd=0,
            padx=8, pady=3, cursor='hand2', anchor='w',
            command=self._ac_toggle)
        self._ac_btn.pack(side='left', fill='x', expand=True, padx=2)

        # Live status: step · runs · time remaining · ftp download %
        self._ac_step_var = tk.StringVar(value="idle")
        tk.Label(p, textvariable=self._ac_step_var, font=FSB, fg=ACLT,
                 bg=PANEL, anchor='w', wraplength=340, justify='left').pack(
            fill='x', padx=8, pady=(2, 0))

        grid = tk.Frame(p, bg=PANEL); grid.pack(fill='x', padx=8, pady=(1, 0))
        self._ac_runs_var = tk.StringVar(value="Run 0 of 0")
        tk.Label(grid, textvariable=self._ac_runs_var, font=FSB, fg=TXTBR,
                 bg=PANEL, anchor='w').grid(row=0, column=0, sticky='w', padx=(0, 10))
        self._ac_batt_var = tk.StringVar(value="")
        tk.Label(grid, textvariable=self._ac_batt_var, font=FS, fg=GREEN,
                 bg=PANEL, anchor='e').grid(row=0, column=1, sticky='e')
        grid.columnconfigure(1, weight=1)

        # Overall run progress (cycles recorded+downloaded of total).
        self._ac_cycles_bar = CanvasProgressBar(p, fill=PURPLE)
        self._ac_cycles_bar.pack(fill='x', padx=8, pady=(2, 4))

        self._ac_time_var = tk.StringVar(value="")
        tk.Label(p, textvariable=self._ac_time_var, font=FS, fg='#94a3b8',
                 bg=PANEL, anchor='w').pack(fill='x', padx=8)

        # Recording progress (current segment, elapsed/total). Title + status
        # share one row, e.g. "Recording — Running · ETA 00:04:12".
        rec_row = tk.Frame(p, bg=PANEL); rec_row.pack(fill='x', padx=8)
        tk.Label(rec_row, text="Recording", font=FS, fg='#94a3b8', bg=PANEL,
                 anchor='w').pack(side='left')
        self._ac_rec_status_var = tk.StringVar(value="Standby")
        self._ac_rec_status_lbl = tk.Label(
            rec_row, textvariable=self._ac_rec_status_var, font=FS,
            fg='#94a3b8', bg=PANEL, anchor='e')
        self._ac_rec_status_lbl.pack(side='left', padx=(6, 0))
        self._ac_rec_bar = CanvasProgressBar(p, fill=ACCENT)
        self._ac_rec_bar.pack(fill='x', padx=8, pady=(1, 4))

        # Download progress (current file's FTP transfer). Title + status
        # share one row, e.g. "Download — Running".
        self._ac_dl_var = tk.StringVar(value="")  # detailed transfer text,
                                                   # kept for _ac_dbg/logging —
                                                   # no longer shown directly
        dl_row = tk.Frame(p, bg=PANEL); dl_row.pack(fill='x', padx=8)
        tk.Label(dl_row, text="Download", font=FS, fg='#94a3b8', bg=PANEL,
                 anchor='w').pack(side='left')
        self._ac_dl_status_var = tk.StringVar(value="Standby")
        self._ac_dl_status_lbl = tk.Label(
            dl_row, textvariable=self._ac_dl_status_var, font=FS,
            fg='#94a3b8', bg=PANEL, anchor='e')
        self._ac_dl_status_lbl.pack(side='left', padx=(6, 0))
        self._ac_dl_bar = CanvasProgressBar(p, fill=ORANGE)
        self._ac_dl_bar.pack(fill='x', padx=8, pady=(1, 4))

        # Detection backlog status (the kept-file-list worker; kept as a var
        # for _ac_dbg/state tracking — no longer shown as its own line, to
        # save the vertical space above the Detection bar).
        self._ac_det_var = tk.StringVar(value="")
        # Live detection stats: FPS · frames done/total · ETA (kept as a var
        # for _ac_dbg/state tracking — no longer shown as its own line, to
        # save the vertical space above the Detection bar).
        self._ac_stats_var = tk.StringVar(value="")
        # Detection progress (current file: frames processed / total frames).
        # Title + status share one row, e.g. "Detection — Running".
        det_row = tk.Frame(p, bg=PANEL); det_row.pack(fill='x', padx=8)
        tk.Label(det_row, text="Detection", font=FS, fg='#94a3b8', bg=PANEL,
                 anchor='w').pack(side='left')
        self._ac_detect_status_var = tk.StringVar(value="Standby")
        self._ac_detect_status_lbl = tk.Label(
            det_row, textvariable=self._ac_detect_status_var, font=FS,
            fg='#94a3b8', bg=PANEL, anchor='e')
        self._ac_detect_status_lbl.pack(side='left', padx=(6, 0))
        self._ac_detect_bar = CanvasProgressBar(p, fill=GREEN)
        self._ac_detect_bar.pack(fill='x', padx=8, pady=(1, 4))

        # Export progress (writing cropped clips to disk) — its own bar, not
        # shared with Detection's (the two passes ran silently on top of each
        # other otherwise, looking like the summary build had stalled).
        export_row = tk.Frame(p, bg=PANEL); export_row.pack(fill='x', padx=8)
        tk.Label(export_row, text="Export", font=FS, fg='#94a3b8', bg=PANEL,
                 anchor='w').pack(side='left')
        self._ac_export_status_var = tk.StringVar(value="Standby")
        self._ac_export_status_lbl = tk.Label(
            export_row, textvariable=self._ac_export_status_var, font=FS,
            fg='#94a3b8', bg=PANEL, anchor='e')
        self._ac_export_status_lbl.pack(side='left', padx=(6, 0))
        self._ac_export_bar = CanvasProgressBar(p, fill=PURPLE)
        self._ac_export_bar.pack(fill='x', padx=8, pady=(1, 4))


        # ── Mirrored WIDE/TELE-DETECTION-style block ──────────────────────
        # Same layout as _build_lens_block: DAY/NIGHT toggle (defaults DAY,
        # matching DO_DEFAULT_DAY_MODE), a Frames/FPS/Written/Elapsed stats
        # grid, a Sensitivity dropdown, and a top-tracks readout. This isn't
        # an enable/disable switch — file detection always runs while
        # AutoCollect is processing the queue — it exists purely for live
        # visual feedback + on-the-fly sensitivity adjustment while
        # AutoCollect drives detection unattended.
        tk.Label(p, text="\u2500\u2500 DETECTION (live) \u2500\u2500", font=FSB,
                 fg=ACLT, bg=PANEL, anchor='w').pack(fill='x', padx=6, pady=(4, 2))

        dr0 = tk.Frame(p, bg=PANEL); dr0.pack(fill='x', pady=3)
        self._ac_daynight_var = tk.BooleanVar(value=DO_DEFAULT_DAY_MODE)
        self._ac_daynight_btn = tk.Button(
            dr0, text=("DAY" if DO_DEFAULT_DAY_MODE else "NIGHT"), font=FS,
            fg=('black' if DO_DEFAULT_DAY_MODE else BTNFG),
            bg=(ORANGE if DO_DEFAULT_DAY_MODE else BTNBG),
            activebackground=BTNACT, relief='flat', bd=0,
            padx=8, pady=2, cursor='hand2',
            command=self._ac_toggle_daynight)
        self._ac_daynight_btn.pack(side='left', padx=(8, 4))
        self._ac_lens_status_var = tk.StringVar(value="idle")
        tk.Label(dr0, textvariable=self._ac_lens_status_var, font=FS, fg=TXT,
                 bg=PANEL, anchor='e').pack(side='right', fill='x', expand=True, padx=8)

        dgrid = tk.Frame(p, bg=PANEL); dgrid.pack(fill='x', pady=2, padx=8)
        self._ac_lens_vars = {}
        for i, (key, lbl) in enumerate([("frames", "Frames"), ("fps", "FPS"),
                                        ("written", "Written"), ("elapsed", "Elapsed")]):
            row, col = divmod(i, 2)
            cell = tk.Frame(dgrid, bg=PANEL)
            cell.grid(row=row, column=col, sticky='w', padx=(0, 12), pady=1)
            tk.Label(cell, text=f"{lbl}:", font=FS, fg=TXT, bg=PANEL,
                     width=8, anchor='w').pack(side='left')
            sv = tk.StringVar(value="--")
            tk.Label(cell, textvariable=sv, font=FSB, fg=TXTBR, bg=PANEL,
                     width=7, anchor='w').pack(side='left')
            self._ac_lens_vars[key] = sv

        dsr = tk.Frame(p, bg=PANEL); dsr.pack(fill='x', pady=(2, 4), padx=8)
        tk.Label(dsr, text="Sensitivity", font=FS, fg=TXT, bg=PANEL,
                 width=12, anchor='w').pack(side='left')
        self._ac_sens_var = tk.StringVar(value=DEFAULT_SENSITIVITY)
        ac_sens_menu = tk.OptionMenu(dsr, self._ac_sens_var,
                                     *[n for n, _ in SENSITIVITY_LEVELS],
                                     command=self._ac_on_sensitivity_change)
        ac_sens_menu.configure(font=FS, bg=BTNBG, fg=TXTBR, activebackground=BTNACT,
                               activeforeground=TXTBR, highlightthickness=0, bd=0,
                               relief='flat', anchor='w', width=8)
        ac_sens_menu["menu"].configure(font=FS, bg=BTNBG, fg=TXTBR,
                                       activebackground=ACLT)
        ac_sens_menu.pack(side='left', padx=4)

        self._ac_toptracks_var = tk.StringVar(value="")
        tk.Label(p, textvariable=self._ac_toptracks_var, font=FS, fg='#0ea5e9',
                 bg=PANEL, anchor='w', justify='left', wraplength=350).pack(
            fill='x', padx=8, pady=(0, 3))

    # -- unified AutoCollect logging (file + COMMS LOG) ------------------------
    def _ac_log(self, msg, level=logging.INFO):
        """Write an AutoCollect log line to the on-disk log (always) and to the
        in-app COMMS LOG (INFO+ always; DEBUG only when launched with -debug)."""
        try:
            LOGGER.log(level, "[AC] %s", msg)
        except Exception:
            pass
        if level >= logging.INFO or getattr(self, "_debug", False):
            try:
                self.log_q.put(f"[AutoCollect] {msg}")
            except Exception:
                pass

    def _ac_dbg(self, msg):
        self._ac_log(msg, logging.DEBUG)

    # -- mirrored DETECTION block: DAY/NIGHT + threshold + frame handoff ------
    def _ac_toggle_daynight(self) -> None:
        """Flip the AutoCollect detector between DAY/NIGHT. Takes effect on
        the next file (each file gets a freshly-built args namespace — see
        _ac_detect_file — so there's no cross-file state to re-arm)."""
        is_day = not self._ac_daynight_var.get()
        self._ac_daynight_var.set(is_day)
        self._ac_daynight_btn.configure(
            text=("DAY" if is_day else "NIGHT"),
            bg=(ORANGE if is_day else BTNBG),
            fg=('black' if is_day else BTNFG))
        self._ac_dbg(f"detection mode set to {'DAY' if is_day else 'NIGHT'} "
                     f"(applies to the next file)")

    def _ac_on_sensitivity_change(self, level_name: str) -> None:
        fv = SENSITIVITY_BY_NAME.get(level_name, DO_DEFAULT_THRESHOLD)
        with self._ac_thr_lock:
            self._ac_thr_override = fv

    def _ac_get_thr_override(self):
        """Called once per frame (background thread) by _ACDetectMonitor."""
        with self._ac_thr_lock:
            return self._ac_thr_override

    def _ac_push_detect_frame(self, panel_bgr) -> None:
        """Called from the detection worker thread via
        _ACDetectMonitor.push_frame(). Hands the annotated panel straight to
        the detection viewer — the same lock-free handoff StreamDetector uses
        for the live TELE/WIDE panes (pane.overlay_frame / overlay_seq)."""
        dv = getattr(self, "detect_viewer", None)
        if dv is None:
            return
        dv.overlay_frame = panel_bgr
        dv.overlay_seq += 1

    # -- after() bookkeeping ---------------------------------------------------
    def _ac_schedule(self, tag, ms, fn):
        self._ac_cancel(tag)
        self._ac_after_ids[tag] = self.root.after(ms, fn)

    def _ac_cancel(self, tag):
        aid = self._ac_after_ids.pop(tag, None)
        if aid is not None:
            try:
                self.root.after_cancel(aid)
            except Exception:
                pass

    def _ac_cancel_all(self):
        for tag in list(self._ac_after_ids):
            self._ac_cancel(tag)

    # -- bar-title status (Running / Standby / Complete) -----------------------
    _AC_STATUS_COLORS = {"Standby": '#94a3b8', "Running": GREEN,
                         "Complete": ACCENT}

    def _ac_set_status(self, which: str, text: str) -> None:
        """Update the concise status shown next to a bar's title (Recording /
        Download / Detection). `text` is normally one of "Standby", "Running"
        (optionally with extra detail appended, e.g. an ETA), or "Complete";
        colour is picked from the leading word."""
        var = getattr(self, f"_ac_{which}_status_var", None)
        lbl = getattr(self, f"_ac_{which}_status_lbl", None)
        if var is None:
            return
        var.set(text)
        if lbl is not None:
            key = text.split(" ", 1)[0]
            lbl.configure(fg=self._AC_STATUS_COLORS.get(key, '#94a3b8'))

    # -- start / stop ----------------------------------------------------------
    def _ac_toggle(self):
        if self._ac_active:
            self._ac_stop(reason="stopped by user")
        else:
            self._ac_start()

    def _ac_start(self):
        if self._ac_active:
            return
        if getattr(self, "_da_active", False):
            self._ac_step_var.set(
                "\u26a0 Download & Analyze is running \u2014 stop it first")
            return
        # PODS Main's manual Detect File/Folder shares this class's detect
        # state (_ac_detect_run_dir, _ac_clips_written, the DETECT/EXPORT
        # bars). Its START button is greyed while a batch runs, but only by
        # a 500 ms UI poll \u2014 this synchronous guard closes that window.
        if getattr(self, "_pm_detect_running", False):
            self._ac_step_var.set(
                "\u26a0 a manual detect batch is running \u2014 stop it first")
            return
        # Need a connected Dwarf to drive recording.
        if not (getattr(self, "client", None) and self.client.connected):
            self._ac_step_var.set("\u26a0 connect to the Dwarf first")
            return
        try:
            cycles = int(float(self._ac_cycles_var.get()))
        except (TypeError, ValueError):
            self._ac_step_var.set("\u26a0 enter a whole number of cycles")
            return
        if cycles < 1:
            self._ac_step_var.set("\u26a0 cycles must be \u2265 1")
            return
        # Per-cycle record length from the dropdown (minutes).
        try:
            minutes = int(float(self._ac_minutes_var.get()))
        except (TypeError, ValueError):
            minutes = AC_RECORD_SECONDS // 60
        if minutes not in AC_CYCLE_MINUTES:
            minutes = AC_RECORD_SECONDS // 60
        self._ac_record_seconds = minutes * 60

        # Stop any live detector — the GPU is handed to file detection instead.
        for n in ("TELE", "WIDE"):
            det = self.detectors.get(n)
            if det is not None and det.enabled.is_set():
                self._toggle_detection(n)
        # Halt any in-progress motion before locking the controls.
        try:
            self._send(dcnt.cmd_joystick_stop(), "\u2192 JOYSTICK_STOP (AutoCollect)")
        except Exception:
            pass

        # Lock the operator controls for the duration of the run.
        self._set_sections_enabled(False)
        # The wide live view isn't needed during an unattended run — hand its
        # slot to the detection viewer.
        self._ac_show_detect_viewer()

        # Run + capture state
        self._ac_active = True
        self._ac_capture_active = True
        self._ac_capture_done = False
        self._ac_cycle = 0
        self._ac_recording_started = False  # first REC deferred until baseline in hand
        self._ac_total_cycles = cycles
        self._ac_last_file = None
        self._ac_dl_name = None
        self._ac_dl_var.set("")
        self._ac_det_var.set("")

        # File-tracking state so every NEW recording is downloaded exactly once,
        # regardless of how long the device takes to finalize each file.
        self._ac_seen_files = set()      # recordings present at start (skip)
        self._ac_downloaded = set()      # recordings already pulled this run
        self._ac_baseline_done = False   # baseline listing captured yet?
        self._ac_fetch_cb = None         # continuation after a fetch attempt
        self._ac_fetch_is_last = False   # is the in-flight fetch the closing one?
        self._ac_final_sweeps_left = 0
        # Recordings folder: prefer /Videos (where the Dwarf records), then the
        # current FILES-browser path, then root. The worker locks onto whichever
        # actually contains video files and reports it back.
        cur = getattr(self, "_ftp_path", "/") or "/"
        self._ac_ftp_path = (cur if cur.rstrip("/").lower().endswith("videos")
                             else AC_RECORDINGS_PATH)
        self._ac_ftp_candidates = []
        for c in (self._ac_ftp_path, AC_RECORDINGS_PATH, cur, "/"):
            if c and c not in self._ac_ftp_candidates:
                self._ac_ftp_candidates.append(c)
        # Snapshot the existing recordings so pre-existing files aren't pulled.
        self._ac_list_new_ready(self._ac_on_baseline)

        # Detection-queue state + worker (the kept file list)
        self._ac_files_queued = 0
        self._ac_files_detected = 0
        self._ac_clips_written = 0
        self._ac_detecting = False
        self._ac_detect_current = None
        self._ac_detect_q = queue.Queue()
        self._ac_detect_stop = threading.Event()
        self._ac_detect_args = None
        self._ac_detect_run_dir = None
        self._ac_cur_file_args = None
        self._ac_file_start_time = None
        # Reset the mirrored DETECTION block's live readouts for the new run
        # (day/night + sensitivity selection are left as the operator set them).
        with self._ac_thr_lock:
            self._ac_thr_override = SENSITIVITY_BY_NAME.get(
                self._ac_sens_var.get(), DO_DEFAULT_THRESHOLD)
        try:
            self._ac_lens_status_var.set("idle")
            for k in ("frames", "fps", "written", "elapsed"):
                self._ac_lens_vars[k].set("--")
            self._ac_toptracks_var.set("")
            self._ac_cycles_bar.reset("0/0")
            self._ac_rec_bar.reset("idle")
            self._ac_dl_bar.reset("idle")
            self._ac_detect_bar.reset("idle")
            self._ac_export_bar.reset("idle")
            self._ac_set_status("rec", "Standby")
            self._ac_set_status("dl", "Standby")
            self._ac_set_status("detect", "Standby")
            self._ac_set_status("export", "Standby")
        except Exception:
            pass
        if PODS_AVAILABLE and self.device is not None:
            try:
                self._ac_detect_args = self._ac_make_detect_args()
                self._ac_detect_run_dir = pods.make_run_folder(
                    self._ac_detect_args.output)
                self._ac_det_var.set(f"detect \u2192 {self._ac_detect_run_dir}/")
            except Exception as e:
                self._ac_det_var.set(f"\u26a0 detection setup failed: {e}")
        else:
            self._ac_det_var.set("\u26a0 detection unavailable (no PODS/CUDA) "
                                 "\u2014 files will still be downloaded")
        self._ac_detect_thread = threading.Thread(
            target=self._ac_detect_worker, daemon=True)
        self._ac_detect_thread.start()

        self._ac_btn.configure(text="\u25a0 STOP AUTOCOLLECT", bg='#7f1d1d')
        self._ac_step_var.set("baselining recordings \u2026")
        self._ac_log(f"START \u2014 {cycles} cycle(s) \u00d7 {minutes} min; "
                     f"FTP host={self._ftp_host()} candidates={self._ac_ftp_candidates}")
        self._ac_dbg(f"detect run_dir={self._ac_detect_run_dir} "
                     f"device={self.device} PODS={PODS_AVAILABLE} "
                     f"dl_dir={self._dl_dir.resolve()}")
        # Do NOT start recording yet. The baseline listing above runs on a worker
        # thread and takes a moment to connect+enumerate over FTP; if we began
        # cycle 1 now, the Dwarf would create the first recording *before* that
        # listing completes, so the baseline would absorb it and it would never
        # be downloaded. Recording is kicked off from _ac_on_baseline once the
        # snapshot is in hand. A fallback timer starts it anyway if the baseline
        # listing hangs, so a bad FTP connection can't wedge the whole run.
        self._ac_schedule("baseline_fallback",
                          int(AC_BASELINE_FALLBACK_SECONDS * 1000),
                          self._ac_kickoff_recording)
        self._ac_schedule("batt", 1000, self._ac_battery_poll)
        self._ac_schedule("tick", 500, self._ac_tick)

    # -- file-mode detection args (mirrors WIDE detection defaults) -----------
    def _ac_make_detect_args(self):
        """Build a fresh PODS file-processing args namespace: no interactive
        mask editor / heuristics window, quiet progress bar, but embedded
        DISPLAY turned ON so detect_and_track() pushes annotated frames to the
        AutoCollect detection viewer via _ACDetectMonitor. Defaults to DAY
        mode + DO_DEFAULT_THRESHOLD (same convention as the TELE/WIDE panels)
        unless the operator has flipped the AutoCollect DETECTION block's
        DAY/NIGHT toggle. Built fresh per file (see _ac_detect_file) so
        flipping DAY/NIGHT or the threshold mid-run never leaks stale
        mutated state from one file's args into the next."""
        saved = sys.argv
        try:
            sys.argv = ["PODS.py"]
            a = pods.parse_args()
        finally:
            sys.argv = saved
        a.mask_editor = False
        a.display = True          # drives render_display() -> monitor.push_frame()
        a.display_mask = False
        a.heuristics = False
        a.no_progress = True
        a.output = AUTOCOLLECT_DETECT_DIR   # PODS.py's own default is ../uap_clips
        dn_var = getattr(self, "_ac_daynight_var", None)
        a.day_mode = dn_var.get() if dn_var is not None else DO_DEFAULT_DAY_MODE
        a.threshold = DO_DEFAULT_THRESHOLD
        return a

    # -- recording cycle -------------------------------------------------------
    def _ac_kickoff_recording(self):
        """Start the very first recording cycle — exactly once — after the
        baseline snapshot has been captured (or the fallback timer fired).
        Deferring the first REC until the baseline listing is in hand is what
        stops the first recording from being swallowed by the baseline and never
        downloaded."""
        if not (self._ac_active and self._ac_capture_active):
            return
        if self._ac_recording_started:
            return
        self._ac_recording_started = True
        self._ac_cancel("baseline_fallback")
        self._ac_begin_recording()

    def _ac_begin_recording(self):
        if not (self._ac_active and self._ac_capture_active):
            return
        self._ac_cycle += 1
        if self._ac_cycle > self._ac_total_cycles:
            # All cycles recorded + downloaded — close out the capture phase.
            self._ac_capture_complete("done")
            return
        if not getattr(self, "_recording", False):
            try:
                self._toggle_record()
            except Exception as e:
                self._ac_step_var.set(f"\u274c record start failed: {e}")
                self._ac_stop(reason="record error")
                return
        self._ac_rec_start = time.monotonic()
        self._ac_runs_var.set(f"Run {self._ac_cycle} of {self._ac_total_cycles}")
        self._ac_cycles_bar.set(
            (self._ac_cycle - 1) / max(1, self._ac_total_cycles),
            f"cycle {self._ac_cycle}/{self._ac_total_cycles}")
        mins = self._ac_record_seconds // 60
        self._ac_step_var.set(f"\u25cf recording cycle {self._ac_cycle} "
                              f"({mins} min)")
        self._ac_log(f"cycle {self._ac_cycle}/{self._ac_total_cycles}: "
                     f"REC start ({mins} min)")
        self._ac_schedule("seg", int(self._ac_record_seconds * 1000),
                          self._ac_end_recording)

    def _ac_end_recording(self):
        if not (self._ac_active and self._ac_capture_active):
            return
        if getattr(self, "_recording", False):
            try:
                self._toggle_record()
            except Exception:
                pass
        # Snapshot the pose the scope actually held for this cycle's footage.
        # Movement is deliberately allowed during a mission now, so reading
        # heading at detect time (which can lag many cycles behind capture)
        # would burn whatever the scope points at *later* into clips recorded
        # here. This snapshot rides the detect queue with the file instead.
        try:
            self._ac_last_rec_pose = self._dr_now()
        except Exception:
            self._ac_last_rec_pose = None
        self._ac_rec_start = None
        self._ac_rec_bar.set(1.0, "recorded")
        self._ac_cycles_bar.set(
            self._ac_cycle / max(1, self._ac_total_cycles),
            f"cycle {self._ac_cycle}/{self._ac_total_cycles}")
        self._ac_log(f"cycle {self._ac_cycle}: REC stop \u2014 pausing "
                     f"{AC_PAUSE_SECONDS}s for finalize")
        self._ac_step_var.set(f"cycle {self._ac_cycle} recorded \u2014 "
                              f"pausing {AC_PAUSE_SECONDS}s")
        self._ac_schedule("pause", int(AC_PAUSE_SECONDS * 1000),
                          self._ac_after_pause)

    def _ac_after_pause(self):
        if not (self._ac_active and self._ac_capture_active):
            return
        last = self._ac_cycle >= self._ac_total_cycles
        self._ac_dbg(f"cycle {self._ac_cycle}: listing (last={last})")
        self._ac_step_var.set("listing recordings over FTP \u2026")
        self._ac_fetch_new_files(
            self._ac_after_last_fetch if last else self._ac_after_cycle_fetch,
            is_last=last)

    def _ac_after_cycle_fetch(self, got, busy=False):
        # Mid-run: download bookkeeping only. The next recording is no longer
        # started from here — it's kicked off from _ac_on_fetch_listed, either
        # immediately (nothing new to download) or AC_OVERLAP_START_DELAY_SECONDS
        # after the FTP pull started (something new was queued for download),
        # so capture overlaps with the transfer instead of waiting on it. A
        # busy-bounce here self-heals via the next cycle's own listing, so it
        # needs no special handling (unlike _ac_after_sweep — see there).
        pass

    def _ac_after_last_fetch(self, got, busy=False):
        # Last cycle recorded — the final file may still be finalizing, so sweep
        # the folder a few more times before completing the capture phase.
        if not self._ac_active:
            return
        self._ac_end_reason = "done"
        self._ac_final_sweeps_left = AC_FINAL_SWEEPS
        self._ac_final_sweep()

    def _ac_final_sweep(self):
        if not self._ac_active:
            return
        if self._ac_final_sweeps_left <= 0:
            self._ac_log(
                f"final sweeps exhausted ({AC_FINAL_SWEEPS} tries) \u2014 "
                "completing capture; if the last recording hadn't finished "
                "finalizing on the Dwarf yet, it wasn't downloaded",
                logging.WARNING)
            self._ac_capture_complete(getattr(self, "_ac_end_reason", "done"))
            return
        self._ac_final_sweeps_left -= 1
        n = self._ac_final_sweeps_left + 1
        self._ac_dbg(f"final sweep ({n} left)")
        self._ac_step_var.set(f"final sweep \u2014 waiting for last file ({n} left)")
        self._ac_schedule("final", int(AC_SIZE_SETTLE_SECONDS * 1000),
                          lambda: self._ac_fetch_new_files(self._ac_after_sweep,
                                                           is_last=True))

    def _ac_after_sweep(self, got, busy=False):
        if not self._ac_active:
            return
        if busy:
            # Bounced because a download was already busy elsewhere (most
            # often the previous cycle's overlap download hadn't finished
            # yet) — not "nothing new to find here". Burning one of the
            # finite AC_FINAL_SWEEPS attempts on pure contention was the bug
            # reported live: the whole budget could be eaten by back-to-back
            # busy-bounces before the earlier download ever got a chance to
            # finish, so the last recording was never actually retried.
            # Retry quickly at no cost to the budget, but only for a bounded
            # stretch — same reasoning as _ac_begin_final_grab's own wait —
            # so a download that's stuck for good still lets the sweep
            # budget run its course instead of retrying forever.
            start = self._ac_final_grab_wait_start
            if start is None:
                start = self._ac_final_grab_wait_start = time.monotonic()
            if time.monotonic() - start < AC_FINAL_GRAB_MAX_WAIT_S:
                self._ac_final_sweeps_left += 1
                self._ac_schedule("final", AC_FINAL_GRAB_POLL_MS, self._ac_final_sweep)
                return
        self._ac_final_grab_wait_start = None
        if got:
            # Something new arrived — grant another sweep in case more finalize.
            self._ac_final_sweeps_left = max(self._ac_final_sweeps_left, 1)
        self._ac_final_sweep()

    # -- fetch every NEW, fully-written recording, download + queue it ---------
    def _ac_fetch_new_files(self, done_cb, is_last=False):
        self._ac_fetch_cb = done_cb
        # is_last=True marks the closing-cycle listing and every final-sweep
        # listing after it — neither of those should ever kick off another
        # recording, since capture is already winding down or finished.
        self._ac_fetch_is_last = is_last
        self._ac_list_new_ready(self._ac_on_fetch_listed)

    def _ac_on_fetch_listed(self, ready, allfiles, err, used_path=None):
        if not self._ac_active:
            return
        cb = self._ac_fetch_cb
        self._ac_fetch_cb = None
        is_last = self._ac_fetch_is_last
        self._ac_dbg(f"listed path={used_path} all={allfiles} ready={ready} "
                     f"err={err} seen={sorted(self._ac_seen_files)} "
                     f"downloaded={sorted(self._ac_downloaded)}")
        if err:
            self._ac_dl_var.set(f"list failed: {err}")
            self._ac_log(f"FTP list error: {err}", logging.WARNING)
            if cb:
                cb(0)
            # A transient listing failure shouldn't stall capture — any file
            # missed here is still un-downloaded and gets picked up next cycle.
            if not is_last:
                self._ac_begin_recording()
            return
        # Lock onto the recordings folder the worker actually found.
        if used_path:
            self._ac_ftp_path = used_path
        # First successful listing seeds the baseline (existing files skipped).
        if not self._ac_baseline_done:
            self._ac_seen_files = set(allfiles or [])
            self._ac_baseline_done = True
            self._ac_log(f"using recordings folder {self._ac_ftp_path} "
                         f"({len(self._ac_seen_files)} existing file(s))")
        new = [f for f in (ready or [])
               if f not in self._ac_seen_files and f not in self._ac_downloaded]
        if not new:
            self._ac_dl_var.set("standby")
            self._ac_dbg("no new finished recording this listing")
            if cb:
                cb(0)
            # Nothing to download this listing — nothing to overlap with, so
            # move straight into the next recording.
            if not is_last:
                self._ac_begin_recording()
            return
        new.sort()    # Dwarf filenames are timestamped → oldest first
        for f in new:
            self._ac_downloaded.add(f)
        self._ac_dl_name = new[-1]
        self._ac_dl_var.set(f"\u2193 {len(new)} new file(s) \u2026")
        self._ac_step_var.set(f"downloading {len(new)} new file(s) \u2026")
        self._ac_log(f"downloading {len(new)} new file(s) from "
                     f"{self._ac_ftp_path}: {new}")
        self._start_download(
            new, f"AutoCollect: downloading {len(new)} file(s) \u2026",
            remote_path=self._ac_ftp_path,
            destdir=AUTOCOLLECT_DOWNLOADS_DIR,
            on_done=(lambda s, f, e, t, _names=list(new), _cb=cb:
                     self._ac_fetch_dl_done(s, f, e, t, _names, _cb)))
        # Don't wait for the transfer to finish before recording again — start
        # the next cycle AC_OVERLAP_START_DELAY_SECONDS after the download
        # begins, so capture and the FTP pull overlap. If a slower download is
        # still running when the *next* cycle's listing comes around, that
        # file's _start_download call will simply see the transfer busy and
        # bounce (see _dl_guard/_ac_fetch_dl_done's err handling below); it
        # stays un-downloaded and gets folded into the following listing's
        # batch instead of being lost, so a backlog of finished recordings
        # drains in FIFO order as soon as the download slot frees up.
        if not is_last:
            self._ac_schedule("overlap_rec",
                              int(AC_OVERLAP_START_DELAY_SECONDS * 1000),
                              self._ac_begin_recording)

    def _ac_fetch_dl_done(self, saved, fails, err, total, names, cb):
        n_queued = 0
        self._ac_dbg(f"download done: saved={saved} fails={fails} err={err} "
                     f"names={names}")
        if err:
            # Whole batch failed (busy / connection) → un-mark so they retry.
            for nm in names:
                self._ac_downloaded.discard(nm)
            self._ac_dl_var.set(f"\u2193 download error: {err}")
            self._ac_log(f"download error ({err}) \u2014 will retry: {names}",
                         logging.WARNING)
        else:
            saved_paths = (getattr(self, "_dl_state", {}) or {}).get("saved_paths") or []
            saved_bn = {Path(sp).name for sp in saved_paths}
            self._ac_dbg(f"saved_paths={saved_paths}")
            for sp in saved_paths:
                p = Path(sp)
                try:
                    if p.exists() and p.stat().st_size > 0:
                        self._ac_enqueue_detect(p)
                        n_queued += 1
                        self._ac_log(f"downloaded {p.name} "
                                     f"({p.stat().st_size} bytes) \u2192 queue")
                    else:
                        self._ac_log(f"downloaded {p.name} but missing/empty",
                                     logging.WARNING)
                except Exception as e:
                    self._ac_log(f"post-download check failed for {sp}: {e}",
                                 logging.WARNING)
            # Any requested name that didn't actually save → retry next listing.
            for nm in names:
                if nm.rsplit("/", 1)[-1] not in saved_bn:
                    self._ac_downloaded.discard(nm)
                    self._ac_log(f"{nm} did not save \u2014 will retry",
                                 logging.WARNING)
            if n_queued:
                self._ac_dl_var.set(f"\u2713 {n_queued} file(s) \u2192 detection queue")
            elif fails:
                self._ac_dl_var.set(f"\u2193 failed ({fails[0]})")
                self._ac_log(f"download failed: {fails[0]}", logging.WARNING)
        if not self._ac_active:
            return
        if cb:
            cb(n_queued, busy=(err == "busy"))
    # -- stop / capture-complete / finish -------------------------------------
    def _ac_stop(self, reason="stopped"):
        """User/battery interrupt: stop recording, then sweep for any remaining
        finished recordings before completing. The detection backlog is preserved
        and keeps draining; sections stay locked until it finishes."""
        if not self._ac_active or not self._ac_capture_active:
            return
        self._ac_capture_active = False
        self._ac_cancel("seg")
        self._ac_cancel("pause")
        self._ac_cancel("overlap_rec")
        self._ac_rec_start = None
        if getattr(self, "_recording", False):
            try:
                self._toggle_record()
            except Exception:
                pass
        self._ac_step_var.set(f"{reason} \u2014 grabbing last file \u2026")
        self._ac_time_var.set("")
        self._ac_end_reason = reason
        self._ac_final_grab_wait_start = None
        self._ac_log(f"STOP requested ({reason}) \u2014 capture halted, "
                     f"grabbing remaining file(s)")
        self._ac_begin_final_grab()

    def _ac_begin_final_grab(self):
        """Wait for any in-flight download to settle, then run the final sweep.
        Bounded and visible: previously this polled _dl_busy silently, with no
        step-text or log update while waiting, which looked identical to a
        genuine stall from the mission panel \u2014 an operator watching an idle
        DOWNLOAD bar had no way to tell "still legitimately waiting on a prior
        transfer" apart from "actually stuck". Now it says so, and gives up
        waiting (proceeding to the final sweep regardless) after
        AC_FINAL_GRAB_MAX_WAIT_S rather than polling forever."""
        if not self._ac_active:
            return
        if getattr(self, "_dl_busy", False):
            if self._ac_final_grab_wait_start is None:
                self._ac_final_grab_wait_start = time.monotonic()
            waited = time.monotonic() - self._ac_final_grab_wait_start
            if waited < AC_FINAL_GRAB_MAX_WAIT_S:
                self._ac_step_var.set(
                    f"{self._ac_end_reason} \u2014 waiting for an in-progress "
                    f"download to finish ({waited:.0f}s) \u2026")
                self._ac_schedule("final", AC_FINAL_GRAB_POLL_MS,
                                  self._ac_begin_final_grab)
                return
            self._ac_log(
                f"final grab: still busy after {waited:.0f}s \u2014 "
                "proceeding to the final sweep anyway", logging.WARNING)
        self._ac_final_grab_wait_start = None
        self._ac_final_sweeps_left = AC_FINAL_SWEEPS
        self._ac_final_sweep()

    def _ac_capture_complete(self, reason="done"):
        """All recordings captured + downloaded. Stop recording, signal the
        detection worker that no more files are coming, and let the backlog
        drain. Sections are re-enabled when the worker finishes (_ac_detect_drained)."""
        if self._ac_capture_done:
            return
        self._ac_capture_done = True
        self._ac_capture_active = False
        self._ac_cancel("seg")
        self._ac_cancel("pause")
        self._ac_cancel("final")
        self._ac_cancel("overlap_rec")
        if getattr(self, "_recording", False):
            try:
                self._toggle_record()
            except Exception:
                pass
        self._ac_rec_start = None
        self._ac_time_var.set("")
        self._ac_capture_reason = reason
        # Tell the worker the queue is now finite.
        if self._ac_detect_q is not None:
            self._ac_detect_q.put(_AC_DETECT_SENTINEL)
        remaining = self._ac_pending_detections()
        self._ac_log(f"capture complete ({reason}) \u2014 "
                     f"{self._ac_files_queued} file(s) queued, "
                     f"{remaining} awaiting detection")
        try:
            self._ac_btn.configure(text="\u2026 FINISHING DETECTION", bg='#1e3a5f')
        except Exception:
            pass
        if remaining > 0 or self._ac_detecting:
            self._ac_step_var.set(
                f"capture {reason} \u2014 finishing detection "
                f"({remaining} file(s) queued)")
        else:
            self._ac_step_var.set(f"capture {reason} \u2014 finishing detection")

    # -- detection queue (kept file list) + worker ----------------------------
    def _ac_enqueue_detect(self, local_path):
        """Append a downloaded file to the kept list and hand it to the worker.
        Each entry carries the pose snapshot from the most recently finished
        recording (see _ac_end_recording) so the burn-in label reflects where
        the scope pointed when the footage was captured, not where it happens
        to point when detection finally reaches the file."""
        if self._ac_detect_q is None:
            return
        self._ac_files_queued += 1
        self._ac_detect_q.put((Path(local_path),
                               getattr(self, "_ac_last_rec_pose", None)))
        self._ac_dbg(f"enqueue detect #{self._ac_files_queued}: "
                     f"{Path(local_path).name}")
        self._ac_update_detect_status()

    def _ac_pending_detections(self) -> int:
        q = self._ac_detect_q
        if q is None:
            return 0
        # Approximate queue depth minus the sentinel if present.
        return max(0, self._ac_files_queued - self._ac_files_detected
                   - (1 if self._ac_detecting else 0))

    def _ac_detect_worker(self):
        """Background worker: drain the detection queue one file at a time. For
        each file, play it in the bottom viewer and run PODS's normal file
        pipeline (default settings, normal per-video output, NO summary clip)."""
        q = self._ac_detect_q
        while True:
            if self._ac_detect_stop is not None and self._ac_detect_stop.is_set():
                LOGGER.debug("[AC] detect worker: stop signalled")
                break
            try:
                item = q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is _AC_DETECT_SENTINEL:
                LOGGER.debug("[AC] detect worker: sentinel \u2014 draining done")
                q.task_done()
                break
            local, pose = item
            name = local.name
            self._ac_detecting = True
            self._ac_detect_current = name
            LOGGER.info("[AC] detect start: %s", name)
            t0 = time.monotonic()
            self.root.after(0, lambda n=name, p=str(local):
                            self._ac_detect_started(n, p))
            result = self._ac_detect_file(local, pose=pose)
            dt = time.monotonic() - t0
            self._ac_detecting = False
            self._ac_files_detected += 1
            self._ac_detect_current = None
            LOGGER.info("[AC] detect done: %s \u2192 %s in %.1fs", name, result, dt)
            self.root.after(0, lambda n=name, r=result:
                            self._ac_detect_done(n, r))
            try:
                q.task_done()
            except Exception:
                pass
        self.root.after(0, self._ac_detect_drained)

    def _ac_detect_file(self, local: Path, pose=None,
                        ingest_cb=None, should_stop=None):
        """Run detection on one file (worker thread). Returns (status, info).

        pose is the (heading, slant) snapshot taken when this file's footage
        was recorded (see _ac_end_recording) — burned into every clip the
        file produces. None means the pointing is unknown (e.g. PODS Main's
        manual Detect File/Folder on arbitrary on-disk footage), in which
        case NO label is burned: fabricating a confident-looking heading
        from wherever the scope happens to point now would be worse than
        omitting it. Reading _dr_now() here instead used to be safe when
        movement was locked for the whole mission; it isn't locked anymore.

        ingest_cb / should_stop default to the AutoCollect mission's own
        progress handler and stop event; the manual Detect File/Folder path
        passes its own (see pods_main._pm_detect_one_file) — everything
        else about processing one file is identical between the two."""
        if not (PODS_AVAILABLE and self.device is not None
                and self._ac_detect_run_dir is not None):
            return ("skipped", "no PODS/CUDA")
        if ingest_cb is None:
            ingest_cb = self._ac_ingest_progress
        if should_stop is None:
            should_stop = self._ac_detect_stop.is_set
        # Fresh args every file: picks up the current DAY/NIGHT toggle without
        # any leftover day/night-override mutation carried from a prior file.
        args = self._ac_make_detect_args()
        self._ac_cur_file_args = args
        # Monitor forwards per-frame progress (frames, total, FPS, threshold,
        # top tracks) to the GUI, reads live overlay-config + the manual
        # threshold slider, and pushes each annotated panel to the detection
        # viewer — same overlay TELE/WIDE show, live, while this file runs.
        monitor = _ACDetectMonitor(
            lambda payload: self.root.after(0, ingest_cb, payload),
            overlay_cfg=self.overlay_cfg,
            get_threshold_override=self._ac_get_thr_override,
            push_frame=self._ac_push_detect_frame,
            should_stop=should_stop)
        burn = None
        if pose is not None:
            heading, slant = pose
            burn = (f"HDG {heading:05.1f}deg   "
                    f"SLANT {slant:+.1f}deg")
        try:
            clips = pods.process_one_video(
                local, self._ac_detect_run_dir, args,
                self.device, monitor=monitor,
                n_written_so_far=self._ac_clips_written,
                exclusion_regions=None, burn_label=burn)
            n = len(clips)
            self._ac_clips_written += n
            return ("ok", n)
        except pods.VideoOpenError:
            # detect_and_track used to sys.exit(1) on an unreadable file
            # (which could kill this thread outside the except-Exception
            # net below); it now raises VideoOpenError instead.
            return ("error", "could not decode")
        except KeyboardInterrupt:
            # detect_and_track's own per-frame abort path (see
            # _ACDetectMonitor.get_pending_action) — not a real Ctrl-C.
            return ("stopped", 0)
        except Exception as e:
            return ("error", str(e))

    def _ac_detect_started(self, name, path):
        """Main thread: prep the detection viewer as detection begins."""
        try:
            self._ac_file_start_time = time.monotonic()
            if PODS_AVAILABLE and self.device is not None:
                # Real annotated frames stream in via push_frame(); no need
                # for (and no point running) a second, raw, parallel decode.
                self.detect_viewer.start_overlay(f"detecting {name}")
            else:
                self.detect_viewer.play(path)
                self.detect_viewer.set_status(f"detecting {name}")
        except Exception:
            pass
        # Reset the live stats for the new file (filled in by _ac_ingest_progress).
        self._ac_stats_var.set("\u23f1 detection starting \u2026")
        self._ac_lens_status_var.set("starting")
        self._ac_detect_bar.reset("starting \u2026")
        self._ac_export_bar.reset("idle")
        self._ac_export_phase_active = False
        try:
            for k in ("frames", "fps", "written", "elapsed"):
                self._ac_lens_vars[k].set("--")
            self._ac_toptracks_var.set("")
        except Exception:
            pass
        self._ac_update_detect_status(active=name)

    def _ac_ingest_progress(self, payload):
        """Main thread: per-frame telemetry from the worker's monitor. Covers
        both PODS phases for a file — "detect" (the tracking pass) and
        "export" (the second pass that writes cropped clips to disk, which
        previously reported nothing after detection hit 100%, looking like
        a long unexplained pause)."""
        if not self._ac_active:
            return
        try:
            phase = payload.get("phase", "detect")
            frames = int(payload.get("frames", 0))
            total = int(payload.get("total_frames", 0))
            fps = float(payload.get("fps", 0.0))
            active = int(payload.get("active", 0))
            written = int(payload.get("written", 0))
        except Exception:
            return

        self._ac_export_phase_active = (phase == "export")
        if phase == "export":
            self._ac_export_progress(frames, total, fps, written)
        else:
            self._ac_detect_progress(frames, total, fps, active, written)

        # Mirror the WIDE/TELE-style stats grid + top-track readout in the
        # AutoCollect DETECTION block.
        try:
            self._ac_lens_vars["frames"].set(str(frames))
            self._ac_lens_vars["fps"].set(f"{fps:.1f}")
            self._ac_lens_vars["written"].set(str(written))
            self._ac_lens_vars["elapsed"].set(
                self._fmt_elapsed(self._ac_file_start_time))

            if phase == "export":
                self._ac_lens_status_var.set("exporting clips")
                self._ac_toptracks_var.set("")
            else:
                a = self._ac_cur_file_args
                warm_left = (max(0, int(getattr(a, "warmup", 0)) - frames)
                            if a else 0)
                if warm_left > 0:
                    self._ac_lens_status_var.set(f"warmup {warm_left}")
                else:
                    self._ac_lens_status_var.set("running")

                rows = payload.get("tracks", [])[:3]
                if rows:
                    txt = "  ".join(f"#{r['id']} a{r['age']} "
                                    f"d{r['disp']:.0f} v{r['vel']:.1f}"
                                    for r in rows)
                else:
                    txt = "no active tracks"
                self._ac_toptracks_var.set(txt)
        except Exception:
            pass

    def _ac_detect_progress(self, frames, total, fps, active, written):
        """Render FPS / progress / ETA for the file currently being detected."""
        eta_txt = None
        parts = [f"{fps:.1f} fps"]
        if total > 0:
            pct = 100.0 * frames / total
            parts.append(f"{frames}/{total} ({pct:.0f}%)")
            if fps > 0:
                eta_txt = self._fmt_clock((total - frames) / fps)
                parts.append(f"ETA {eta_txt}")
            self._ac_detect_bar.set(min(1.0, frames / total), f"{pct:.0f}%")
        else:
            parts.append(f"{frames} frames")
            self._ac_detect_bar.set(0.0, f"{frames}f")
        parts.append(f"{active} active \u00b7 {written} clip(s)")
        self._ac_stats_var.set("\u23f1 " + "  \u00b7  ".join(parts))

        # Mirror a compact FPS/ETA readout onto the detection viewer's info bar
        # (absent in PODS Main's product UI, which has no viewer widget).
        name = self._ac_detect_current or ""
        dv = getattr(self, "detect_viewer", None)
        if dv is not None:
            if eta_txt is not None:
                dv.set_status(f"detect {name} \u00b7 {fps:.0f} fps \u00b7 ETA {eta_txt}")
            else:
                dv.set_status(f"detect {name} \u00b7 {fps:.0f} fps")

    def _ac_export_progress(self, frames, total, fps, written):
        """Render % complete for the export pass (writing cropped clips to
        disk). Runs after detection already hit 100%, on its own frame
        count/total — previously silent, which looked like a stuck summary
        build. Has its own bar (_ac_export_bar), separate from detection's."""
        eta_txt = None
        parts = ["exporting"]
        if total > 0:
            pct = 100.0 * frames / total
            parts.append(f"{frames}/{total} ({pct:.0f}%)")
            if fps > 0:
                eta_txt = self._fmt_clock((total - frames) / fps)
                parts.append(f"ETA {eta_txt}")
            self._ac_export_bar.set(min(1.0, frames / total), f"{pct:.0f}%")
        else:
            parts.append(f"{frames} frames")
            self._ac_export_bar.set(0.0, f"{frames}f")
        parts.append(f"{written} clip(s) written")
        self._ac_stats_var.set("\u23f1 " + "  \u00b7  ".join(parts))

        name = self._ac_detect_current or ""
        dv = getattr(self, "detect_viewer", None)
        if dv is not None:
            if eta_txt is not None:
                dv.set_status(f"exporting {name} \u00b7 ETA {eta_txt}")
            else:
                dv.set_status(f"exporting {name}")

    def _ac_detect_done(self, name, result):
        """Main thread: record a finished detection and update status."""
        status, info = result
        if status == "ok":
            self._ac_det_var.set(
                f"\u2713 detected {name} \u2014 {info} clip(s) "
                f"[{self._ac_files_detected}/{self._ac_files_queued}]")
        elif status == "skipped":
            self._ac_det_var.set(f"\u2014 {name}: detection skipped ({info})")
        elif status == "stopped":
            self._ac_det_var.set(f"\u26d4 {name}: stopped")
        else:
            self._ac_det_var.set(f"\u26a0 {name}: {info}")
        self._ac_export_phase_active = False
        # Clear the per-file stats line between files.
        if self._ac_pending_detections() > 0:
            self._ac_stats_var.set("\u23f1 next file \u2026")
            self._ac_lens_status_var.set("idle \u2014 next file \u2026")
            self._ac_detect_bar.set(1.0, "done")
            self._ac_export_bar.set(1.0, "done")
        else:
            self._ac_stats_var.set("")
            self._ac_lens_status_var.set("idle")
            self._ac_detect_bar.reset("idle")
            self._ac_export_bar.reset("idle")

    def _ac_update_detect_status(self, active=None):
        pending = self._ac_pending_detections()
        if active:
            self._ac_det_var.set(
                f"\u2699 detecting {active}  \u00b7  {pending} queued  "
                f"[{self._ac_files_detected}/{self._ac_files_queued}]")
        elif pending:
            self._ac_det_var.set(
                f"\u2699 {pending} file(s) queued for detection  "
                f"[{self._ac_files_detected}/{self._ac_files_queued}]")

    def _ac_detect_drained(self):
        """Main thread: detection backlog finished — end the run."""
        if not self._ac_active:
            return
        self._ac_active = False
        self._ac_capture_active = False
        self._ac_cancel_all()
        # Safety: make sure recording really stopped.
        if getattr(self, "_recording", False):
            try:
                self._toggle_record()
            except Exception:
                pass
        self._ac_rec_start = None
        # Restore the wide live view and hide the detection viewer.
        self._ac_restore_wide()
        # Re-enable all the operator controls.
        self._set_sections_enabled(True)
        self._ac_btn.configure(text="\u23fa START AUTOCOLLECT", bg='#065f46')
        reason = getattr(self, "_ac_capture_reason", "done")
        self._ac_step_var.set(
            f"\u2705 {reason} \u2014 {self._ac_total_cycles} cycle(s), "
            f"{self._ac_files_detected} file(s) detected")
        self._ac_time_var.set("")
        self._ac_stats_var.set("")
        self._ac_cycles_bar.set(1.0, f"{self._ac_total_cycles}/{self._ac_total_cycles}")
        self._ac_rec_bar.reset("done")
        self._ac_dl_bar.reset("done")
        self._ac_detect_bar.reset("done")
        self._ac_export_bar.reset("done")
        self._ac_set_status("rec", "Complete")
        self._ac_set_status("dl", "Complete")
        self._ac_set_status("detect", "Complete")
        self._ac_set_status("export", "Complete")
        self._ac_log(f"RUN COMPLETE ({reason}) \u2014 {self._ac_total_cycles} "
                     f"cycle(s), {self._ac_files_detected} file(s) detected, "
                     f"{self._ac_clips_written} clip(s) written")

    # -- periodic status (every 0.5s) -----------------------------------------
    def _ac_tick(self):
        if not self._ac_active:
            return
        now = time.monotonic()
        if self._ac_capture_active:
            # Capture phase: show segment + remaining-cycle time.
            seg_left = 0
            if self._ac_rec_start is not None:
                seg_left = max(0, int(self._ac_record_seconds
                                      - (now - self._ac_rec_start)))
            cycles_after = max(0, self._ac_total_cycles - self._ac_cycle)
            total_left = seg_left + cycles_after * (self._ac_record_seconds
                                                    + AC_PAUSE_SECONDS)
            parts = []
            if self._ac_rec_start is not None:
                parts.append(f"segment {self._fmt_clock(seg_left)} left")
            parts.append(f"~{self._fmt_clock(total_left)} capture left")
            self._ac_time_var.set("   \u00b7   ".join(parts))

            # Recording progress: elapsed/total of the current segment.
            if self._ac_rec_start is not None and self._ac_record_seconds > 0:
                elapsed = max(0.0, now - self._ac_rec_start)
                frac = min(1.0, elapsed / self._ac_record_seconds)
                self._ac_rec_bar.set(frac, f"{self._fmt_clock(seg_left)} left")
                self._ac_set_status(
                    "rec", f"Running \u2014 ETA {self._fmt_clock(seg_left)}")
            else:
                self._ac_rec_bar.reset("idle")
                self._ac_set_status("rec", "Standby")

            # Live FTP download percentage for the current (serial) download.
            st = getattr(self, "_dl_state", {})
            if self._ac_dl_name and st.get("active"):
                cd = st.get("cur_done", 0); ct = st.get("cur_total", 0)
                if ct:
                    frac = cd / ct
                    self._ac_dl_var.set(
                        f"\u2193 {self._ac_dl_name} \u2014 {100 * frac:.0f}%  "
                        f"({self._human_bytes(cd)}/{self._human_bytes(ct)})")
                    self._ac_dl_bar.set(frac, f"{100 * frac:.0f}%")
                else:
                    self._ac_dl_var.set(f"\u2193 {self._ac_dl_name} \u2014 "
                                        f"{self._human_bytes(cd)} \u2026")
                    self._ac_dl_bar.set(0.0, self._human_bytes(cd))
                self._ac_set_status("dl", "Running")
            else:
                self._ac_dl_bar.reset("idle")
                self._ac_set_status("dl", "Standby")
        else:
            # Detection-drain phase: capture done, backlog finishing.
            self._ac_time_var.set("capture complete \u2014 detection running")
            self._ac_rec_bar.reset("done")
            self._ac_dl_bar.reset("done")
            self._ac_set_status("rec", "Complete")
            self._ac_set_status("dl", "Complete")

        # Live detection-backlog readout (both phases).
        self._ac_update_detect_status(active=self._ac_detect_current)
        self._ac_set_status(
            "detect", "Running" if self._ac_detecting and not self._ac_export_phase_active
            else "Standby")
        self._ac_set_status(
            "export", "Running" if self._ac_export_phase_active else "Standby")

        batt = self._read_battery_pct()
        self._ac_batt_var.set(f"batt {batt}%" if batt is not None else "")
        self._ac_schedule("tick", 500, self._ac_tick)

    @staticmethod
    def _fmt_clock(secs) -> str:
        secs = int(max(0, secs))
        h, rem = divmod(secs, 3600); m, s = divmod(rem, 60)
        return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"

    def _ac_battery_poll(self):
        if not self._ac_active:
            return
        # Battery floor only matters while we're still recording.
        if self._ac_capture_active:
            batt = self._read_battery_pct()
            if batt is not None and batt <= AC_BATTERY_FLOOR:
                self._ac_stop(reason=f"battery {batt}% \u2264 {AC_BATTERY_FLOOR}%")
                return
        self._ac_schedule("batt", int(AC_BATTERY_POLL_SECONDS * 1000),
                          self._ac_battery_poll)

    def _read_battery_pct(self):
        """Best-effort Dwarf battery percentage as an int, or None if unknown.

        Primary source is dcnt's battery_var, populated from CMD_NOTIFY_ELE
        telemetry as an "NN%" string ("--" until the device reports). Falls back
        to a few other common locations if that isn't populated yet."""
        # Primary: the controller's battery telemetry StringVar (e.g. "85%").
        bv = getattr(self, "battery_var", None)
        if bv is not None:
            try:
                raw = bv.get().strip().rstrip("%").strip()
                iv = int(round(float(raw)))
                if 0 <= iv <= 100:
                    return iv
            except (ValueError, TypeError, AttributeError):
                pass
        candidates = [
            lambda: getattr(self, "battery_pct", None),
            lambda: getattr(self, "_battery_pct", None),
            lambda: getattr(self, "_battery", None),
            lambda: getattr(getattr(self, "client", None), "battery", None),
            lambda: getattr(getattr(self, "client", None), "battery_pct", None),
            lambda: (getattr(self, "_status", {}) or {}).get("battery"),
            lambda: (getattr(getattr(self, "client", None), "status", {}) or {}).get("battery"),
        ]
        for c in candidates:
            try:
                val = c()
            except Exception:
                continue
            if val is None:
                continue
            try:
                iv = int(round(float(str(val).strip().rstrip("%").strip())))
            except (TypeError, ValueError):
                continue
            if 0 <= iv <= 100:
                return iv
        return None

    def _ac_on_baseline(self, ready, allfiles, err, used_path=None):
        """Record the recordings already present when AutoCollect started so they
        are never (re)downloaded, THEN start the first recording cycle. Deferring
        the first REC until this snapshot is in hand is what prevents the first
        recording from being absorbed into the baseline. Best-effort: if the
        listing fails, the first cycle's listing seeds the baseline instead."""
        if not self._ac_active:
            return
        if used_path:
            self._ac_ftp_path = used_path
        if self._ac_recording_started or self._ac_baseline_done:
            # Recording already began (rare: the baseline listing outran the
            # fallback timer). A listing taken after REC start can contain fresh
            # recordings, so don't seed from it — that would wrongly mark them
            # "pre-existing". The first fetch seeds the baseline instead.
            self._ac_dbg("baseline callback ignored (recording already started)")
        elif not err:
            self._ac_seen_files = set(allfiles or [])
            self._ac_baseline_done = True
            n = len(self._ac_seen_files)
            self._ac_log(f"baseline: {n} existing file(s) in {self._ac_ftp_path}"
                         + (f" {sorted(self._ac_seen_files)}"
                            if getattr(self, "_debug", False) else ""))
        else:
            self._ac_log(f"baseline list failed: {err}", logging.WARNING)
        # Snapshot in hand (or failed) → now it's safe to record.
        self._ac_kickoff_recording()

    # -- FTP: list recordings, returning only NEW, fully-written files ---------
    # "Fully written" = the file's size is the same on two reads spaced
    # AC_SIZE_SETTLE_SECONDS apart, so we never pull a recording the device is
    # still finalizing (the cause of intermittent download failures).
    #
    # The Dwarf records into a dedicated folder (/Videos), NOT the FTP root, so
    # AutoCollect resolves the recordings folder itself rather than relying on
    # self._ftp_path (just a static hint now that the file browser is gone).
    def _ac_list_new_ready(self, callback):
        host = self._ftp_host()
        if not host:
            callback([], [], "no IP")
            return
        candidates = getattr(self, "_ac_ftp_candidates", None) or [
            getattr(self, "_ac_ftp_path", AC_RECORDINGS_PATH)]
        ignore = set(self._ac_seen_files) | set(self._ac_downloaded)
        threading.Thread(target=self._ac_list_new_ready_worker,
                         args=(host, list(candidates), ignore, callback),
                         daemon=True).start()

    def _ac_list_new_ready_worker(self, host, candidates, ignore, callback):
        from ftplib import FTP
        ready, allfiles, err, used_path = [], [], None, None

        def _is_video(nm):
            return nm.lower().endswith(AC_VIDEO_EXTS)

        def _list_dir(ftp):
            """Return (names, sizes) for files in the current FTP dir."""
            sizes, names = {}, []
            try:
                for nm, facts in ftp.mlsd():
                    if nm in (".", "..") or facts.get("type") == "dir":
                        continue
                    names.append(nm)
                    try:
                        sizes[nm] = int(facts.get("size") or 0)
                    except (TypeError, ValueError):
                        sizes[nm] = -1
            except Exception:
                for nm in ftp.nlst():
                    base = nm.rsplit("/", 1)[-1]
                    if base in (".", ".."):
                        continue
                    try:
                        cur = ftp.pwd(); ftp.cwd(base); ftp.cwd(cur)  # dir → skip
                        continue
                    except Exception:
                        names.append(base)
                    try:
                        sizes[base] = ftp.size(base) or 0
                    except Exception:
                        sizes[base] = -1
            return names, sizes

        try:
            ftp = FTP()
            ftp.connect(host, DWARF_FTP_PORT, timeout=10)
            ftp.login()
            try:
                ftp.voidcmd("TYPE I")          # binary, so SIZE works
            except Exception:
                pass

            # Pick the first candidate folder that exists AND has video files;
            # otherwise the first that simply exists (so baseline still works).
            names, sizes1 = [], {}
            first_ok = None
            for cand in candidates:
                try:
                    ftp.cwd("/")
                    if cand and cand != "/":
                        ftp.cwd(cand)
                except Exception:
                    continue
                nm_list, sz = _list_dir(ftp)
                if first_ok is None:
                    first_ok = (cand or "/", nm_list, sz)
                if any(_is_video(n) for n in nm_list):
                    used_path, names, sizes1 = (cand or "/"), nm_list, sz
                    break
            if used_path is None and first_ok is not None:
                used_path, names, sizes1 = first_ok
            if used_path is None:
                used_path = "/"
            LOGGER.debug("[AC] worker: tried=%s resolved=%s files=%s",
                         candidates, used_path, names)

            allfiles = list(names)
            new = [nm for nm in names if nm not in ignore and _is_video(nm)]
            if new:
                # Second size read after a short settle to confirm writing is done.
                time.sleep(AC_SIZE_SETTLE_SECONDS)
                for nm in new:
                    try:
                        s2 = ftp.size(nm) or 0
                    except Exception:
                        s2 = -1
                    s1 = sizes1.get(nm, -1)
                    stable = (s2 > 0 and s2 == s1)
                    LOGGER.debug("[AC] worker: %s size %s->%s %s",
                                 nm, s1, s2, "READY" if stable else "still writing")
                    if stable:
                        ready.append(nm)        # stable + non-empty → safe to pull
            try:
                ftp.quit()
            except Exception:
                ftp.close()
        except Exception as e:
            err = str(e)
        ready.sort()
        self.root.after(0, lambda: callback(ready, allfiles, err, used_path))

    # ── Detector wiring ──────────────────────────────────────────────────────
    def _wire_detectors(self) -> None:
        if not PODS_AVAILABLE:
            return
        base = self._make_base_args()
        for name, pane, path in [("TELE", self.tele_pane, dcnt.STREAM_TELE_PATH),
                                 ("WIDE", self.wide_pane, dcnt.STREAM_WIDE_PATH)]:
            args = copy.deepcopy(base)
            det = StreamDetector(name, args, self.device, self.run_dir,
                                 self.overlay_cfg, self._on_payload,
                                 lambda m: self.log_q.put(m),
                                 on_summary=self._on_summary,
                                 get_heading_slant=self._dr_now)
            det.pane = pane
            pane.on_frame = det.submit
            self.detectors[name] = det

    def _make_base_args(self):
        """Build a default PODS argparse.Namespace (stream-mode defaults)."""
        saved = sys.argv
        try:
            sys.argv = ["PODS.py", "--stream", "0"]
            a = pods.parse_args()
        finally:
            sys.argv = saved
        # do.py defaults: day mode on, active threshold 0.04. Setting threshold
        # away from pods.DEFAULT_THRESHOLD also means the day-mode override in
        # StreamDetector._reset_state leaves it at 0.04 instead of DAY_THRESHOLD.
        a.day_mode = DO_DEFAULT_DAY_MODE
        a.threshold = DO_DEFAULT_THRESHOLD
        return a

    # ── Panel callbacks ──────────────────────────────────────────────────────
    def _toggle_detection(self, name: str) -> None:
        det = self.detectors.get(name)
        w = self._ons_widgets[name]
        if det is None:
            w["status"].set("PODS unavailable")
            return
        if det.enabled.is_set():
            det.stop()
            w["enable_btn"].configure(text="▶ ENABLE", bg='#065f46')
            w["status"].set("stopped")
            self._ons_enable_time[name] = None
            ev = self._ons_vars.get(name, {}).get("elapsed")
            if ev is not None:
                ev.set("--")
            if det.pane is not None:
                det.pane.detection_on = False
                det.pane.overlay_frame = None
            # If we auto-started Dwarf recording for TELE, stop it now. We never
            # touch a recording the user started manually (flag stays False).
            if name == "TELE" and getattr(self, "_rec_auto_started", False):
                if getattr(self, "_recording", False):
                    self._toggle_record()
                self._rec_auto_started = False
        else:
            # Make sure the feed is actually running so frames arrive.
            ip = self.ip_var.get().strip()
            if ip and det.pane is not None:
                det.pane.start(ip)
            ok = det.start()
            if ok:
                w["enable_btn"].configure(text="■ STOP", bg='#7f1d1d')
                w["status"].set("running")
                self._ons_enable_time[name] = time.monotonic()
                if det.pane is not None:
                    det.pane.detection_on = True
                # Enabling WIDE detection (re)opens the wide feed — reflect that
                # on the STREAMS toggle so it doesn't claim the feed is OFF.
                if name == "WIDE" and ip:
                    sb = getattr(self, "_wide_stream_btn", None)
                    if sb is not None:
                        self._wide_stream_on = True
                        sb.configure(text="◉ WIDE STREAM  ON", bg='#065f46')
                # TELE: optionally kick off full-res recording onto the Dwarf SD.
                # Only auto-start if connected and not already recording, so a
                # manual recording is never disturbed.
                if name == "TELE" and getattr(self, "_rec_on_detect_var", None) \
                        and self._rec_on_detect_var.get():
                    if (self.client and self.client.connected
                            and not getattr(self, "_recording", False)):
                        self._toggle_record()
                        self._rec_auto_started = True
                    elif not (self.client and self.client.connected):
                        w["status"].set("running (REC skipped — not connected)")
            else:
                w["status"].set("start failed")

    def _toggle_daynight(self, name: str) -> None:
        det = self.detectors.get(name)
        w = self._ons_widgets[name]
        var = w["daynight_var"]
        var.set(not var.get())
        is_day = var.get()
        w["daynight_btn"].configure(text=("DAY" if is_day else "NIGHT"),
                                    bg=(ORANGE if is_day else BTNBG),
                                    fg=('black' if is_day else BTNFG))
        if det is not None:
            det.args.day_mode = is_day
            if det.enabled.is_set():
                # Re-arm so the day/night arg overrides take effect cleanly.
                det.stop(); det.start()
                w["status"].set("running (re-armed)")

    def _on_sensitivity_change(self, name: str, level_name: str) -> None:
        fv = SENSITIVITY_BY_NAME.get(level_name, DO_DEFAULT_THRESHOLD)
        det = self.detectors.get(name)
        if det is not None:
            det.set_threshold_override(fv)

    def _on_payload(self, name: str, payload: dict) -> None:
        # Marshal the cross-thread update onto the tk main thread.
        try:
            self.root.after(0, self._ingest_payload, name, payload)
        except Exception:
            pass

    def _on_summary(self, name: str, pct, msg: str) -> None:
        # Cross-thread summary-progress update → tk main thread.
        try:
            self.root.after(0, self._ingest_summary, name, pct, msg)
        except Exception:
            pass

    def _ingest_summary(self, name: str, pct, msg: str) -> None:
        w = self._ons_widgets.get(name)
        if not w:
            return
        var = w["summary_var"]; lbl = w["summary_lbl"]
        if msg == "building" and pct is not None:
            var.set(f"sum {pct:.0f}%")
            lbl.configure(fg=ORANGE)
        elif msg == "done":
            var.set("sum ✓")
            lbl.configure(fg=GREEN)
            # Clear the badge a few seconds after completion.
            self.root.after(4000, lambda: var.set(""))
        elif msg in ("no clips", "no ffmpeg", "failed", "n/a"):
            var.set(f"sum: {msg}")
            lbl.configure(fg=RED if msg in ("failed",) else TXT)
            self.root.after(5000, lambda: var.set(""))
        else:
            var.set("")

    def _ingest_payload(self, name: str, payload: dict) -> None:
        v = self._ons_vars.get(name)
        if not v:
            return
        v["frames"].set(str(payload.get("frames", 0)))
        v["fps"].set(f"{payload.get('fps', 0.0):.1f}")
        v["written"].set(str(payload.get("written", 0)))
        v["elapsed"].set(self._fmt_elapsed(self._ons_enable_time.get(name)))

        warm = payload.get("warmup", 0)
        st = self._ons_widgets[name]["status"]
        if warm > 0:
            st.set(f"warmup {warm}")
        elif self.detectors[name].enabled.is_set():
            st.set("running")

        rows = payload.get("tracks", [])[:3]
        if rows:
            txt = "  ".join(f"#{r['id']} a{r['age']} "
                            f"d{r['disp']:.0f} v{r['vel']:.1f}" for r in rows)
        else:
            txt = "no active tracks"
        v["toptracks"].set(txt)

    # ── AutoCollect teardown (called on window close) ────────────────────────
    def _ac_teardown(self) -> None:
        """Cancel AutoCollect timers, stop any in-progress recording, signal the
        detection worker to abort, and stop the bottom viewer (used during app
        shutdown)."""
        if not getattr(self, "_ac_active", False):
            return
        self._ac_active = False
        self._ac_capture_active = False
        # Signal the detection worker to stop between files.
        ev = getattr(self, "_ac_detect_stop", None)
        if ev is not None:
            try:
                ev.set()
            except Exception:
                pass
        q = getattr(self, "_ac_detect_q", None)
        if q is not None:
            try:
                q.put(_AC_DETECT_SENTINEL)
            except Exception:
                pass
        bv = getattr(self, "detect_viewer", None)
        if bv is not None:
            try:
                bv.stop()
            except Exception:
                pass
        try:
            self._ac_restore_wide()
        except Exception:
            pass
        try:
            self._ac_cancel_all()
        except Exception:
            pass
        if getattr(self, "_recording", False):
            try:
                self._toggle_record()
            except Exception:
                pass
        try:
            self._set_sections_enabled(True)
        except Exception:
            pass

    # ── Clean shutdown of detectors ──────────────────────────────────────────
    def shutdown_detectors(self) -> None:
        # Stop each detector; stop() kicks off its session summary build.
        for det in self.detectors.values():
            try:
                det.stop()
            except Exception:
                pass
        # Give any in-flight summary builds a chance to finish so the window
        # closing doesn't truncate them. Bounded so close never hangs forever.
        for det in self.detectors.values():
            for st in list(getattr(det, "_summary_threads", [])):
                if st.is_alive():
                    st.join(timeout=60.0)


# ════════════════════════════════════════════════════════════════════════════
# Entry point (mirrors dcnt.main, plus detector teardown + wider window)
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Dwarf/ONVIF controller + ONS/PODS detection overlay (do.py)")
    parser.add_argument("-debug", "--debug", action="store_true",
                        help="verbose AutoCollect tracing to the console and the "
                             "in-app COMMS LOG (a log file is written either way)")
    args, _unknown = parser.parse_known_args()
    log_path = setup_logging(args.debug)

    root = tk.Tk()
    app = CombinedApp(root)
    app._debug = args.debug
    app._log_path = log_path
    try:
        app.log_q.put(f"[AutoCollect] logging to {log_path}"
                      + ("  (debug ON)" if args.debug else ""))
    except Exception:
        pass

    def _set_fs(on):
        try:
            root.attributes('-fullscreen', on)
        except Exception:
            root.state('zoomed') if on else root.geometry("1680x900")
    state = {'fs': False}

    def _toggle(_e=None):
        state['fs'] = not state['fs']; _set_fs(state['fs'])
    root.bind('<F11>', _toggle)
    root.bind('<Escape>', lambda e: (_set_fs(False), state.update(fs=False)))

    def _close():
        try:
            app._ac_teardown()
        except Exception:
            pass
        try:
            app.shutdown_detectors()
        except Exception:
            pass
        try:
            if app.tele_pane: app.tele_pane.stop()
            if app.wide_pane: app.wide_pane.stop()
        except Exception:
            pass
        try:
            app._js.stop()
        except Exception:
            pass
        app._disconnect()
        root.destroy()
    root.protocol("WM_DELETE_WINDOW", _close)

    root.update_idletasks()
    root.minsize(1320, 760)
    root.geometry("1680x900")
    root.mainloop()


if __name__ == '__main__':
    main()
