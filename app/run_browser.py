#!/usr/bin/env python3
"""
run_browser.py — Clip Run Browser for the Dwarf 3 / PODS pipeline (do.py).

Standalone GUI for managing the "runs" produced by do.py's two clip-capture
paths:
    ./LiveDetect/run_YYYY-MM-DD_HH-MM-SS/          (Live TELE/WIDE panel runs)
    ./AutoCollect/detect/run_YYYY-MM-DD_HH-MM-SS/  (AutoCollect duty-cycle runs)

Each run is listed as a horizontal card: type, start time, duration span,
clip count, and size on disk. Per run:

    ▶ Build/Rebuild Summary — concatenates every clip in the run into one
      RUN_SUMMARY.mp4 (uses PODS.combine_clips() if importable, else a
      built-in ffmpeg concat with a scale+re-encode fallback for clips whose
      codec/resolution don't match). A thumbnail grabbed from the finished
      summary is shown next to the run once it's built.
    ✨ Enhance Summary — runs RUN_SUMMARY.mp4 through denoise -> heavy CLAHE
      (adaptive local contrast, via OpenCV — see CLAHE_CLIP_LIMIT/
      CLAHE_TILE_GRID) -> sharpen, to RUN_SUMMARY_ENHANCED.mp4, to pull more
      visible detail out of faint/low-light footage without touching the
      original clips or summary.
    ▶ Play Summary / ▶ Play Enhanced — plays the built summary / enhanced
      summary (VLC if installed, else the OS default player).
    ▶ Play Original — plays the original raw file this AutoCollect session's
      clips were extracted from (lives in AutoCollect/downloads/, not inside
      the session folder — see find_original_download()). Disabled for Live
      runs and for AutoCollect rows with no on-disk match.
    📂 Open Clips Folder — opens the run/session folder in the OS file explorer.
    📂 Open Download Folder — opens AutoCollect/downloads/ (only enabled
      when a matching original recording was found).
    🗑 Delete Run — permanently removes the run folder and every clip in it.
      For an AutoCollect session, this also deletes the matching original
      recording from AutoCollect/downloads/ so nothing is left orphaned.

Built for large libraries (hundreds of runs): folder stats are cached to
./run_browser_cache.json keyed by a directory-mtime signature, so re-scanning
skips any run whose contents haven't changed since last time. All disk I/O
(scanning, building, deleting, thumbnailing) runs off the UI thread.

Run standalone:  python run_browser.py
(also launched by do.py's "📁 CLIP RUNS" button, from the same folder)
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import threading
import queue as _queue
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import tkinter as tk
from tkinter import ttk, messagebox

try:
    import cv2
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

try:
    import PODS as pods           # optional — reused only if it happens to resolve
    PODS_AVAILABLE = True
except Exception:
    PODS_AVAILABLE = False


def open_video_capture(path: "Path") -> "cv2.VideoCapture":
    """cv2.VideoCapture(path) without a backend hint doesn't reliably pick
    FFMPEG on every platform — on Windows in particular it commonly tries
    Media Foundation (MSMF) first, and MSMF's MP4 demuxer can fail to open
    or read non-faststart files (moov atom written at the end, which is
    ffmpeg's default for stream-copy concat output) or certain NVENC-tagged
    streams, even though the exact same file decodes fine via FFMPEG. Force
    FFMPEG explicitly; fall back to auto-detect only if that backend itself
    isn't available in this OpenCV build."""
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        cap.release()
        cap = cv2.VideoCapture(str(path))
    return cap

# ── Folder layout (mirrors do.py's constants) ───────────────────────────────
LIVEDETECT_DIR            = Path("./LiveDetect")
AUTOCOLLECT_DETECT_DIR    = Path("./AutoCollect/detect")
AUTOCOLLECT_DOWNLOADS_DIR = Path("./AutoCollect/downloads")
VIDEO_EXTS   = (".mp4", ".mov", ".avi", ".mkv", ".m4v", ".ts")
SUMMARY_NAME = "RUN_SUMMARY.mp4"          # this tool's whole-run summary output
ENHANCED_NAME = "RUN_SUMMARY_ENHANCED.mp4"  # contrast/denoise/sharpen pass over the summary
CACHE_PATH   = Path("./run_browser_cache.json")

# --- sky_label's two databases: strictly separate roles -------------------
# REFERENCE_DB is the trained package Billy builds and ships: labeled
# training objects + the model_versions registry, produced ONLY by his own
# sky_label_gui workbench. It is read-only from here — this file must never
# open a writable DB() against it, since that would run schema migrations
# and (if the model was ever retrained/relabeled by an end user's copy)
# quietly corrupt the one artifact that's supposed to be identical for
# every installation. Every read against it below goes through a raw
# `mode=ro` sqlite3 connection, never sky_label.DB().
#
# LOCAL_DB is a separate, per-installation database that this file creates
# and owns: it stores object rows + predictions only for clips the END USER
# scans through Object Classification. It never contains Billy's training
# labels and is never shipped or read by sky_label_gui.
SKYLABEL_REFERENCE_DB = Path(os.environ.get(
    "SKYLABEL_REFERENCE_DB", os.environ.get("SKYLABEL_DB", "skydb"))) / "sky_objects.sqlite3"
SKYLABEL_LOCAL_DB = Path(os.environ.get(
    "SKYLABEL_LOCAL_DB", "skydb_local")) / "sky_objects_local.sqlite3"
UNLABELED = "unlabeled"

# ── Theme (matches dcnt.py / do.py's palette) ───────────────────────────────
BG, PANEL     = '#0a0e1a', '#111827'
ACCENT, ACLT  = '#1e40af', '#3b82f6'
BTNBG, BTNFG, BTNACT = '#1e293b', '#e2e8f0', '#334155'
TXT, TXTBR    = '#94a3b8', '#e2e8f0'
GREEN, RED, ORANGE, YELLOW, PURPLE = '#22c55e', '#ef4444', '#f97316', '#facc15', '#7c3aed'
CARD_BORDER   = '#1f2937'
THUMB_BG      = '#0f172a'
FT  = ('Consolas', 13, 'bold')
FS  = ('Consolas', 9)
FSB = ('Consolas', 9, 'bold')

_RUN_TS_RE = re.compile(r"(?:run[_-])?(\d{4}-\d{2}-\d{2})[_-](\d{2})-(\d{2})-(\d{2})")


# ══════════════════════════════════════════════════════════════════════════
# Small helpers
# ══════════════════════════════════════════════════════════════════════════

def _is_summary_name(name: str) -> bool:
    up = name.upper()
    return up.startswith("SUMMARY_") or up.startswith("RUN_SUMMARY")


def parse_run_timestamp(run_dir: Path) -> Optional[datetime]:
    m = _RUN_TS_RE.search(run_dir.name)
    if not m:
        return None
    try:
        return datetime.strptime(f"{m.group(1)} {m.group(2)}:{m.group(3)}:{m.group(4)}",
                                  "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def human_size(n: int) -> str:
    v = float(n)
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if v < 1024 or unit == "TB":
            return f"{v:.0f} {unit}" if unit == "B" else f"{v:.2f} {unit}"
        v /= 1024
    return f"{v:.2f} TB"


def human_span(seconds: float) -> str:
    seconds = max(0, int(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"


def open_path(path: Path) -> None:
    """Open a file or folder with whatever the OS considers 'default' —
    a folder opens in Explorer/Finder/file manager, a video opens in the
    default player."""
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))            # noqa: S606 — local, user-initiated
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception as e:
        messagebox.showerror("Open", f"Couldn't open:\n{path}\n\n{e}")


def find_ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        pass
    for cand in (Path("./ffmpeg.exe"), Path("./ffmpeg")):
        if cand.exists():
            return str(cand.resolve())
    return None


def find_vlc() -> Optional[str]:
    """Locate the VLC executable, if installed. VLC's own demuxer tolerates
    things our cv2-based player has struggled with on this machine (NVENC
    tagging, non-faststart MP4s, backend-selection quirks) — so when it's
    available it's used as the primary playback path instead."""
    exe = shutil.which("vlc") or shutil.which("cvlc")
    if exe:
        return exe
    candidates = []
    if sys.platform.startswith("win"):
        for env_var in ("PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMW6432"):
            base = os.environ.get(env_var)
            if base:
                candidates.append(Path(base) / "VideoLAN" / "VLC" / "vlc.exe")
    elif sys.platform == "darwin":
        candidates.append(Path("/Applications/VLC.app/Contents/MacOS/VLC"))
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return None


# ══════════════════════════════════════════════════════════════════════════
# Run model + scanning (cached — safe for hundreds of runs)
# ══════════════════════════════════════════════════════════════════════════

@dataclass
class RunInfo:
    path: Path                     # dir that actually holds this row's clips —
                                    # a session subfolder (Live) or the run
                                    # folder itself (AutoCollect, which has no
                                    # sub-sessions)
    run_dir: Path                  # the parent run folder (== path when flat)
    kind: str                      # "Live" or "AutoCollect"
    started: Optional[datetime]
    clip_count: int
    total_bytes: int
    first_clip_t: Optional[float]
    last_clip_t: Optional[float]
    summary_path: Optional[Path]
    enhanced_path: Optional[Path] = None
    original_paths: list = field(default_factory=list)   # matching raw file(s) in
                                                           # AutoCollect/downloads/,
                                                           # if any (see find_original_download)

    @property
    def is_session(self) -> bool:
        return self.path != self.run_dir

    @property
    def display_name(self) -> str:
        return f"{self.run_dir.name} / {self.path.name}" if self.is_session else self.path.name

    @property
    def span_seconds(self) -> float:
        if self.first_clip_t is None or self.last_clip_t is None:
            return 0.0
        return max(0.0, self.last_clip_t - self.first_clip_t)

    @property
    def sort_date(self) -> float:
        if self.started:
            return self.started.timestamp()
        return self.first_clip_t or 0.0


def _dir_mtime_sig(path: Path) -> float:
    """Cheap change-signature: sum of every directory's mtime under path.
    Cheaper than statting every clip file, and changes whenever a file is
    added/removed/renamed anywhere in the tree (which always touches its
    immediate parent directory's mtime)."""
    sig = 0.0
    try:
        sig += path.stat().st_mtime
    except OSError:
        pass
    try:
        for sub in path.rglob("*"):
            if sub.is_dir():
                try:
                    sig += sub.stat().st_mtime
                except OSError:
                    pass
    except OSError:
        pass
    return sig


def _existing_summary(path: Path) -> Optional[Path]:
    p = path / SUMMARY_NAME
    try:
        if p.exists() and p.stat().st_size > 0:
            return p
    except OSError:
        pass
    return None


def _existing_enhanced(path: Path) -> Optional[Path]:
    p = path / ENHANCED_NAME
    try:
        if p.exists() and p.stat().st_size > 0:
            return p
    except OSError:
        pass
    return None


def scan_run(path: Path, kind: str, cache: dict, force: bool = False,
             run_dir: Optional[Path] = None) -> RunInfo:
    """Scan one row's worth of clips — `path` is the session subfolder for a
    Live run, or the run folder itself for a flat (AutoCollect) run."""
    run_dir = run_dir or path
    key = str(path.resolve())
    sig = _dir_mtime_sig(path)
    cached = cache.get(key)
    # Cheap either way (one non-recursive iterdir) — not worth caching, and
    # doing it fresh every scan means a file dropped into/removed from
    # AutoCollect/downloads/ after the fact is picked up immediately.
    originals = find_original_download(path.name) if (kind == "AutoCollect" and path != run_dir) else []
    # The mtime-signature cache is a fast path for static (finished) runs, but
    # it isn't a substitute for an explicit user-requested refresh — some
    # filesystems (notably NTFS in common configurations) don't reliably bump
    # a directory's own last-write-time when a file is added underneath it,
    # so a run actively being written to (a live capture in progress) can
    # look unchanged even though its clip count is climbing. `force=True`
    # (used by the Refresh button) always re-walks and re-counts from disk.
    if not force and cached and cached.get("sig") == sig:
        first_t = cached.get("first_ts")
        started = datetime.fromtimestamp(first_t) if first_t else parse_run_timestamp(run_dir)
        return RunInfo(
            path=path, run_dir=run_dir, kind=kind, started=started,
            clip_count=cached["clip_count"], total_bytes=cached["total_bytes"],
            first_clip_t=first_t, last_clip_t=cached.get("last_ts"),
            summary_path=_existing_summary(path), enhanced_path=_existing_enhanced(path),
            original_paths=originals)

    clip_count = 0
    total_bytes = 0
    first_t = None
    last_t = None
    try:
        for f in path.rglob("*"):
            if not f.is_file():
                continue
            try:
                st = f.stat()
            except OSError:
                continue
            total_bytes += st.st_size            # disk usage includes summary etc.
            if f.suffix.lower() in VIDEO_EXTS and not _is_summary_name(f.name):
                clip_count += 1
                mt = st.st_mtime
                first_t = mt if first_t is None else min(first_t, mt)
                last_t = mt if last_t is None else max(last_t, mt)
    except OSError:
        pass

    cache[key] = {"sig": sig, "clip_count": clip_count, "total_bytes": total_bytes,
                  "first_ts": first_t, "last_ts": last_t}
    # Prefer the session's own first-clip time (accurate per session) over the
    # parent run's launch time, which is shared by every session in that run.
    started = datetime.fromtimestamp(first_t) if first_t is not None else parse_run_timestamp(run_dir)
    return RunInfo(path=path, run_dir=run_dir, kind=kind, started=started,
                    clip_count=clip_count, total_bytes=total_bytes,
                    first_clip_t=first_t, last_clip_t=last_t,
                    summary_path=_existing_summary(path), enhanced_path=_existing_enhanced(path),
                    original_paths=originals)


def discover_runs(cache: dict, force: bool = False):
    """Generator: yields one RunInfo per row, so the UI can populate
    progressively instead of blocking until everything is scanned.

    Every subfolder that actually holds clips gets its own row — sessions are
    never combined:
      - Live run folders (LiveDetect/run_.../) contain one subfolder per
        tele/wide session (tele001, wide001, ...).
      - AutoCollect run folders (AutoCollect/detect/.../) contain one
        subfolder per source recording PODS.process_one_video() processed,
        named after that recording's filename (video.stem) — see PODS.py.
    If a run folder has no subfolders at all, the run folder itself is the
    row (defensive fallback; shouldn't normally happen for either source).

    Live run folders are usually named "run_YYYY-MM-DD_HH-MM-SS" (do.py's own
    convention), but any non-hidden subfolder of LiveDetect is now treated as
    a run — not just ones prefixed "run". AutoCollect run folders are named
    bare "YYYY-MM-DD_HH-MM-SS" — no "run_" prefix — because they come from
    PODS.make_run_folder(), which doesn't add one. Filtering either root by a
    "run" prefix (as this used to do for Live) silently excluded any
    differently-named folder."""
    sources = (
        (LIVEDETECT_DIR, "Live", lambda name: not name.startswith(('_', '.'))),
        (AUTOCOLLECT_DETECT_DIR, "AutoCollect", None),   # every subfolder here IS a run
    )
    for root, kind, name_ok in sources:
        if not root.exists():
            continue
        try:
            run_dirs = sorted(p for p in root.iterdir()
                              if p.is_dir() and (name_ok is None or name_ok(p.name)))
        except OSError:
            continue
        for run_dir in run_dirs:
            try:
                # PODS.maybe_clean() drops re-muxed source copies in a
                # "_cleaned" scratch folder sitting alongside the real
                # per-video clip folders — not a session, skip it (and any
                # other internal/hidden folder, defensively).
                session_dirs = sorted(p for p in run_dir.iterdir()
                                      if p.is_dir() and not p.name.startswith(('_', '.')))
            except OSError:
                session_dirs = []
            if session_dirs:
                for sess_dir in session_dirs:
                    try:
                        yield scan_run(sess_dir, kind, cache, force=force, run_dir=run_dir)
                    except Exception:
                        continue
            else:
                try:
                    yield scan_run(run_dir, kind, cache, force=force, run_dir=run_dir)
                except Exception:
                    continue


def load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def save_cache(cache: dict) -> None:
    try:
        CACHE_PATH.write_text(json.dumps(cache), encoding="utf-8")
    except OSError:
        pass


def gather_clips(run_dir: Path) -> list[Path]:
    clips = []
    try:
        for p in run_dir.rglob("*"):
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and not _is_summary_name(p.name):
                clips.append(p)
    except OSError:
        pass
    clips.sort(key=lambda p: p.stat().st_mtime if p.exists() else 0)
    return clips


def load_clip_labels(clips: list[Path], db_path: Path = SKYLABEL_LOCAL_DB) -> dict[Path, str]:
    """Look up each clip's current classification in the LOCAL end-user
    database (never the reference DB — that one holds Billy's training
    labels, not anything about the end user's own clips): the human/
    corrected label if one was ever entered, else the latest AI prediction,
    else UNLABELED. Mirrors sky_label.DB.current_label()'s precedence without
    importing sky_label.py itself (that module pulls in torch/xgboost, which
    this lightweight browser has no other reason to depend on).

    Opened read-only regardless of which DB it's pointed at, so a
    concurrently-running sky_label_gui session is never blocked or
    corrupted by this."""
    result = {c: UNLABELED for c in clips}
    if not db_path.exists():
        return result
    paths = [str(c.resolve()) for c in clips]

    def _chunked_query(conn, sql_tmpl: str, values: list, chunk: int = 500):
        """Runs sql_tmpl (with one '{q}' placeholder for the IN-list) in
        batches — SQLite caps bound parameters per statement (historically
        999), and an AutoCollect run can easily exceed that in clip count."""
        for i in range(0, len(values), chunk):
            part = values[i:i + chunk]
            q = ",".join("?" * len(part))
            yield from conn.execute(sql_tmpl.format(q=q), part)

    try:
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            resolved = {str(c.resolve()): c for c in clips}
            id_by_path: dict[int, Path] = {}
            for row in _chunked_query(
                    conn, "SELECT id, clip_path FROM objects WHERE clip_path IN ({q})", paths):
                clip = resolved.get(row["clip_path"])
                if clip is not None:
                    id_by_path[row["id"]] = clip
            if not id_by_path:
                return result
            ids = list(id_by_path.keys())
            label_by_id: dict[int, str] = {}
            # ascending id: later rows overwrite earlier ones, so each object
            # ends up with its MOST RECENT human/corrected label
            for row in _chunked_query(
                    conn, "SELECT object_id, label FROM labels WHERE source IN "
                          "('human','corrected') AND object_id IN ({q}) ORDER BY id ASC", ids):
                label_by_id[row["object_id"]] = row["label"]
            # same trick for predictions: ascending model_ver -> latest wins
            pred_by_id: dict[int, str] = {}
            for row in _chunked_query(
                    conn, "SELECT object_id, pred_label FROM predictions WHERE "
                          "object_id IN ({q}) ORDER BY model_ver ASC", ids):
                pred_by_id[row["object_id"]] = row["pred_label"]
            for oid, clip in id_by_path.items():
                result[clip] = label_by_id.get(oid) or pred_by_id.get(oid) or UNLABELED
        finally:
            conn.close()
    except sqlite3.Error as e:
        print(f"[classify] couldn't read {db_path}: {e}")
    return result


def load_reference_model_info(core, reference_db_path: Path = SKYLABEL_REFERENCE_DB):
    """Read Billy's config + latest trained-model registration out of the
    REFERENCE database — via a raw read-only sqlite3 connection, never
    sky_label.DB() (which would run schema migrations against this file on
    open). This is the one and only database that must stay byte-for-byte
    what his sky_label_gui produced; nothing in run_browser is allowed to
    write to it, ever.

    Returns (config: dict, model_path: Optional[Path], model_version:
    Optional[int], error: Optional[str]). model_path is resolved relative to
    the reference DB's own folder — the absolute path baked into
    model_versions at train time was almost certainly recorded on Billy's
    machine, not the end user's, so the only path that can be trusted here
    is "models/<filename>" sitting alongside the shipped database."""
    if not reference_db_path.exists():
        return {}, None, None, (f"No reference model package found at {reference_db_path} \u2014 "
                                f"this installation may be missing its trained-model files.")
    try:
        uri = f"file:{reference_db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            config = {row["key"]: row["value"]
                      for row in conn.execute("SELECT key, value FROM config")}
            mv = conn.execute(
                "SELECT * FROM model_versions ORDER BY version DESC LIMIT 1").fetchone()
        finally:
            conn.close()
    except sqlite3.Error as e:
        return {}, None, None, f"couldn't read the reference model package: {e}"

    if mv is None:
        return config, None, None, None   # reference DB exists but has no trained model yet

    candidate_name = Path(mv["path"]).name
    # Defensive: if the recorded path used the other OS's separator (e.g. the
    # reference package was built on Windows but something's inspecting it on
    # another OS), pathlib alone won't split it apart — split on both.
    if "\\" in candidate_name and "/" not in candidate_name:
        candidate_name = candidate_name.rsplit("\\", 1)[-1]
    candidate = reference_db_path.parent / "models" / candidate_name
    model_path = candidate if candidate.exists() else Path(mv["path"])
    if not model_path.exists():
        return config, None, None, (f"model_versions points at a model file that isn't on "
                                    f"disk: {model_path}")
    return config, model_path, mv["version"], None


def run_classification(clips: list[Path],
                       reference_db_path: Path = SKYLABEL_REFERENCE_DB,
                       local_db_path: Path = SKYLABEL_LOCAL_DB,
                       progress_cb=None) -> tuple[dict[Path, str], str]:
    """Actually classify a run's clips against Billy's shipped, static model
    — instead of just reading whatever a database already happens to know
    about them: any clip with no object row yet in the LOCAL database — or
    one that exists but has no stored trim, e.g. a leftover from before this
    function applied auto-trim — gets auto-trimmed + feature-extracted
    (mirroring sky_label's own scan -> auto_trim -> reprocess sequence, not
    just a bare scan; see the auto-trim comment below for why that
    distinction matters), then everything is scored with the latest model
    registered in the REFERENCE database. This self-heals previously-
    ingested objects that are stuck on untrimmed features instead of
    leaving them wrong forever.

    Hard separation of the two databases: the REFERENCE database (Billy's
    trained package — objects, labels, model registry) is opened ONLY via a
    read-only sqlite3 connection and is never written to from here, by
    design — see load_reference_model_info(). Every write this function
    makes (ingested objects, trims, predictions) goes to the separate LOCAL
    database instead, which belongs to this installation alone and is
    created fresh if it doesn't exist. Training itself only ever happens in
    sky_label_gui, against the reference database, on Billy's machine —
    this function has no code path that can produce or modify that file.

    sky_label.py is imported lazily, here, rather than at module load, so
    run_browser's own startup stays light for people who never open this
    panel (sky_label.py's own imports are cheap either way — numpy always,
    cv2/torch/xgboost only if installed — but no reason to pay even that
    before the feature is used).

    Returns (label_by_clip, status_message) — the label dict is re-read from
    the LOCAL database at the end via load_clip_labels() so the panel's view
    always matches what actually got written."""
    import sky_label as core

    if not core._HAVE_CV2:
        return ({c: UNLABELED for c in clips},
                "OpenCV isn't available in this environment — can't extract features.")

    config, model_path, model_version, err = load_reference_model_info(core, reference_db_path)
    if err is not None:
        return {c: UNLABELED for c in clips}, err
    if model_path is None:
        return ({c: UNLABELED for c in clips},
                "The reference model package has no trained model yet.")
    model = core.TriageModel.load(model_path)

    # Same values apply_config() would load from a writable DB — reproduced
    # here by hand against the config dict we already read read-only above,
    # so feature extraction uses Billy's tuned overlay-mask/crop geometry
    # without ever opening a writable connection to the reference DB.
    if "overlay_h_frac" in config:
        try: core.OVERLAY_MASK_H_FRAC = float(config["overlay_h_frac"])
        except ValueError: pass
    if "overlay_w_frac" in config:
        try: core.OVERLAY_MASK_W_FRAC = float(config["overlay_w_frac"])
        except ValueError: pass
    if "object_crop_size" in config:
        try: core.OBJECT_CROP_SIZE = int(float(config["object_crop_size"]))
        except ValueError: pass

    db = core.DB(local_db_path)   # the ONLY database this function ever opens read-write
    db.conn.execute("PRAGMA busy_timeout=5000")   # tolerate another process touching it

    todo: list[Path] = []
    ids_by_clip: dict[Path, int] = {}
    for c in clips:
        obj = db.get_object_by_path(str(c.resolve()))
        if obj is None:
            todo.append(c)
        elif db.get_trim(obj) is None:
            # Exists, but was ingested before this tool applied auto-trim
            # (an earlier session, or a clip scanned by some other path) —
            # its stored features are still the untrimmed ones. Re-extract
            # it now rather than leaving it permanently stuck on bad
            # features just because it's already "in" the database.
            todo.append(c)
        else:
            ids_by_clip[c] = obj["id"]

    def _extract(clip: Path):
        cp = str(clip.resolve())
        try:
            # Billy's actual workflow is scan -> auto_trim -> reprocess, and
            # the model is trained on POST-reprocess (trimmed) features. A
            # bare untrimmed extract here — which is what this used to do,
            # same as sky_label's own cmd_scan — leaves leading/trailing
            # padding frames in the kinematic sequence that the trained
            # model never saw at train time, skewing n_frames/path_len/
            # speed/straightness and degrading classification. Apply the
            # same auto-trim heuristic first so freshly-ingested clips land
            # in the same feature distribution as the rest of the library.
            trim = core.suggest_trim(cp)
            return clip, trim, core.extract_features(cp, trim)
        except Exception as e:
            print(f"[classify] feature extraction failed for {clip.name}: {e}")
            return clip, None, None

    if todo:
        tdir = core.thumbs_dir(db.path)
        done = 0
        # Decode + feature math run in a pool (cv2 releases the GIL); every
        # sqlite write happens back here on this one thread — sqlite3
        # connections aren't safe to hit concurrently from multiple threads.
        with ThreadPoolExecutor(max_workers=8) as ex:
            for clip, trim, res in ex.map(_extract, todo):
                done += 1
                if progress_cb is not None:
                    progress_cb(done, len(todo), "scanning")
                if res is None:
                    continue
                feats, peak, diff, montage, crop = res
                if not feats:
                    continue
                cp = str(clip.resolve())
                stem = clip.stem
                thumb_p = peak_p = diff_p = crop_p = None
                if montage is not None:
                    thumb_p = str(tdir / f"{stem}_montage.png"); core.cv2.imwrite(thumb_p, montage)
                if peak is not None:
                    peak_p = str(tdir / f"{stem}_peak.png"); core.cv2.imwrite(peak_p, peak)
                if diff is not None:
                    diff_p = str(tdir / f"{stem}_diff.png"); core.cv2.imwrite(diff_p, diff)
                if crop is not None:
                    crop_p = str(tdir / f"{stem}_crop.png"); core.cv2.imwrite(crop_p, crop)
                existing = db.get_object_by_path(cp)
                if existing is not None:
                    # Re-extracted an already-present object (see the
                    # missing-trim case above) — update in place, since
                    # inserting again would collide with clip_path's UNIQUE
                    # constraint.
                    db.update_object(existing["id"], feats, int(feats.get("n_frames", 0)),
                                     thumb_p, peak_p, diff_p, crop_p, embedding="__keep__")
                    oid = existing["id"]
                else:
                    meta = core.parse_clip_name(clip.name)
                    rec = core.ObjectRecord(
                        clip_path=cp, clip_name=clip.name, mode=meta["mode"],
                        track_id=meta["track_id"], frame_start=meta["frame_start"],
                        frame_end=meta["frame_end"], n_frames=int(feats.get("n_frames", 0)),
                        features=feats, embedding=None,
                        thumb_path=thumb_p, peak_path=peak_p, diff_path=diff_p, crop_path=crop_p)
                    oid = db.insert_object(rec)
                if trim is not None:
                    # Persist it too — not just for bookkeeping: if this
                    # object's clip_path ever matches an already-ingested
                    # row on a later run (idempotent skip), the stored trim
                    # needs to reflect what its features actually used, or
                    # sky_label_gui's trim UI would show "full clip" for an
                    # object whose stored features are already trimmed.
                    db.set_trim(oid, trim[0], trim[1])
                ids_by_clip[clip] = oid

    xs, ids = [], []
    for clip, oid in ids_by_clip.items():
        obj = db.get_object(oid)
        feats = core.json.loads(obj["features"]) if obj["features"] else {}
        if model.use_emb:
            # this model was trained with DINOv3 appearance features, which
            # this quick ingest doesn't compute (that's the slow GPU path,
            # reserved for sky_label's own scan/reprocess) — can't score
            # consistently, so it goes to the human queue like sky_label
            # itself does in this situation.
            db.set_prediction(oid, model_version, UNLABELED, 0.0, 1.0, {})
            continue
        xs.append(core.vectorize(feats, None, model.use_emb))
        ids.append(oid)
    if xs:
        X = core.np.vstack(xs)
        labels, confs, oods, P = model.predict_batch(X)
        for oid, lab, conf, ood, row in zip(ids, labels, confs, oods, P):
            proba = {model.classes_[j]: float(row[j]) for j in range(len(model.classes_))}
            db.set_prediction(oid, model_version, lab, float(conf), float(ood), proba)

    return load_clip_labels(clips, local_db_path), (
        f"Classified {len(ids)}/{len(clips)} clip(s) with reference model "
        f"v{model_version} [{model.backend}].")


def find_original_download(stem: str) -> list[Path]:
    """AutoCollect session folders are named after the raw recording's
    filename stem (video.stem — see discover_runs()'s docstring). The raw
    file itself lives in AUTOCOLLECT_DOWNLOADS_DIR, not inside the session
    folder, so deleting the session alone leaves it orphaned on disk.
    Returns every file in the downloads folder whose stem matches (normally
    just one, but glob defensively in case of stray duplicate-extension
    files)."""
    matches: list[Path] = []
    if not AUTOCOLLECT_DOWNLOADS_DIR.exists():
        return matches
    try:
        for f in AUTOCOLLECT_DOWNLOADS_DIR.iterdir():
            if f.is_file() and f.stem == stem:
                matches.append(f)
    except OSError:
        pass
    return matches


# ══════════════════════════════════════════════════════════════════════════
# Summary-video building
# ══════════════════════════════════════════════════════════════════════════

def _ffmpeg_concat_copy(ffmpeg: str, clips: list[Path], out_path: Path, listfile: Path) -> bool:
    with open(listfile, "w", encoding="utf-8") as f:
        for p in clips:
            safe = str(p.resolve()).replace("\\", "/").replace("'", "'\\''")
            f.write(f"file '{safe}'\n")
    cmd = [ffmpeg, "-y", "-f", "concat", "-safe", "0", "-i", str(listfile),
           "-c", "copy", "-movflags", "+faststart", str(out_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0


def _ffmpeg_concat_reencode(ffmpeg: str, clips: list[Path], out_path: Path) -> bool:
    """Fallback for clips with mismatched codecs/resolutions (e.g. clips from
    different sessions with different crop sizes) — scale every input to the
    first clip's resolution, then concat via filter_complex."""
    if not CV2_AVAILABLE:
        return False
    cap = open_video_capture(clips[0])
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 480
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    cap.release()
    cmd = [ffmpeg, "-y"]
    for p in clips:
        cmd += ["-i", str(p)]
    filt_parts = [f"[{i}:v]scale={w}:{h},setsar=1,fps=30[v{i}]" for i in range(len(clips))]
    concat_inputs = "".join(f"[v{i}]" for i in range(len(clips)))
    filt = ";".join(filt_parts) + f";{concat_inputs}concat=n={len(clips)}:v=1:a=0[v]"
    cmd += ["-filter_complex", filt, "-map", "[v]", "-movflags", "+faststart", str(out_path)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0


def _ensure_faststart(ffmpeg: str, path: Path) -> None:
    """Quick remux pass (no re-encode) that relocates the moov atom to the
    front of the file. Runs unconditionally after ANY successful build —
    including PODS.combine_clips(), which lives outside this file and can't
    be assumed to set -movflags +faststart itself. Best-effort: leaves the
    original file alone if the remux fails for any reason."""
    tmp = path.with_suffix(".faststart_tmp.mp4")
    try:
        cmd = [ffmpeg, "-y", "-i", str(path), "-c", "copy", "-movflags", "+faststart", str(tmp)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0 and tmp.exists() and tmp.stat().st_size > 0:
            tmp.replace(path)
        else:
            tmp.unlink(missing_ok=True)
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def build_summary_video(clips: list[Path], out_path: Path, log=None) -> tuple[bool, str]:
    def _log(msg):
        if log:
            try:
                log(msg)
            except Exception:
                pass

    if not clips:
        return False, "no clips in this run"

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False, "ffmpeg not found (install ffmpeg or 'pip install imageio-ffmpeg')"

    # Prefer PODS's own combine_clips() when it happens to be importable, for
    # parity with the per-session summaries do.py builds during a live run.
    if PODS_AVAILABLE:
        try:
            if pods.combine_clips(clips, out_path, ffmpeg, disable_bar=True):
                _ensure_faststart(ffmpeg, out_path)
                return True, "ok"
            _log("PODS.combine_clips() reported failure — trying built-in concat.")
        except Exception as e:
            _log(f"PODS.combine_clips() raised {e} — trying built-in concat.")

    listfile = out_path.with_suffix(".concat.txt")
    try:
        _log("concatenating (stream copy)…")
        if _ffmpeg_concat_copy(ffmpeg, clips, out_path, listfile):
            _ensure_faststart(ffmpeg, out_path)
            return True, "ok"
        _log("stream-copy concat failed (likely mismatched codecs) — re-encoding…")
        if _ffmpeg_concat_reencode(ffmpeg, clips, out_path):
            _ensure_faststart(ffmpeg, out_path)
            return True, "ok (re-encoded)"
        return False, "ffmpeg concat failed — see clips for codec mismatches"
    finally:
        try:
            listfile.unlink(missing_ok=True)
        except Exception:
            pass


# Denoise (ffmpeg) → CLAHE (OpenCV) → sharpen+encode (ffmpeg) → remux audio.
# ffmpeg has no built-in CLAHE filter (checked against the current
# ffmpeg-filters docs — it's not there; 'histeq' is a flat, non-adaptive
# global equalizer, not the same thing), so real Contrast-Limited Adaptive
# Histogram Equalization has to go through OpenCV, which is what actually
# does the heavy lifting of pulling detail out of a mostly-dark frame with a
# small bright/faint region in it, tile-by-tile, without blowing out the sky.
DENOISE_FILTER = "hqdn3d=3:3:4:3"          # mild — avoid smearing a moving target
# After CLAHE: a global contrast/saturation push on top of CLAHE's local
# equalization (the two are complementary — CLAHE fixes *local* dynamic
# range per-tile, eq adds *overall* punch across the whole frame), then
# unsharp last so it's sharpening real detail CLAHE/eq revealed, not noise.
SHARPEN_FILTER = "eq=contrast=1.45:brightness=0.02:saturation=1.20,unsharp=5:5:1.0:5:5:0.0"

# "Go heavy": clip_limit well above the usual 2.0–4.0 default, and a small
# tile grid so contrast is boosted very locally (per-tile) rather than
# smoothed out over a big region. Tune these two (plus SHARPEN_FILTER's eq=
# above) if it's too aggressive/grainy, or not aggressive enough.
CLAHE_CLIP_LIMIT = 16.0
CLAHE_TILE_GRID  = (3, 3)


def _ffmpeg_reencode(ffmpeg: str, src: Path, vf: str, out_path: Path) -> tuple[bool, str]:
    """Re-encode src through a video filter, video-only (no audio — this is
    an intermediate stage; audio gets remuxed back in at the very end).
    Tries NVENC first, falls back to libx264."""
    def _run(codec: list[str]) -> subprocess.CompletedProcess:
        cmd = [ffmpeg, "-y", "-i", str(src), "-vf", vf, *codec, "-an", str(out_path)]
        return subprocess.run(cmd, capture_output=True, text=True)

    r = _run(["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19"])
    if r.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
        r = _run(["-c:v", "libx264", "-preset", "medium", "-crf", "18"])
    if r.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
        return True, "ok"
    return False, (r.stderr.strip()[-300:] if r.stderr else "ffmpeg re-encode failed")


def _clahe_pass(ffmpeg: str, src: Path, out_path: Path, log=None) -> tuple[bool, str]:
    """Read src frame-by-frame, apply heavy CLAHE on the L channel (LAB
    color space — equalizing L only avoids the color-shift/noise blow-up you
    get running CLAHE per-RGB-channel), pipe the result through ffmpeg's
    unsharp filter and back out as an encoded (video-only) file."""
    def _log(msg):
        if log:
            try:
                log(msg)
            except Exception:
                pass

    cap = open_video_capture(src)
    if not cap.isOpened():
        cap.release()
        return False, "couldn't open the denoised intermediate for CLAHE"

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIP_LIMIT, tileGridSize=CLAHE_TILE_GRID)

    def _encode(codec: list[str]) -> tuple[bool, str]:
        cmd = [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
               "-s", f"{w}x{h}", "-r", str(fps), "-i", "-",
               "-vf", SHARPEN_FILTER, *codec, "-an", str(out_path)]
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE,
                                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        n = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                lab = cv2.cvtColor(frame, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                l = clahe.apply(l)
                frame = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
                try:
                    proc.stdin.write(frame.tobytes())
                except BrokenPipeError:
                    break   # ffmpeg died mid-stream — let returncode below report it
                n += 1
                if n % 90 == 0:
                    _log(f"CLAHE: frame {n}\u2026")
        finally:
            try:
                proc.stdin.close()
            except Exception:
                pass
        _, err = proc.communicate()
        if proc.returncode == 0 and out_path.exists() and out_path.stat().st_size > 0:
            return True, "ok"
        return False, (err.decode(errors="ignore").strip()[-300:] if err else "ffmpeg pipe-encode failed")

    try:
        ok, msg = _encode(["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "19"])
        if not ok:
            _log("NVENC unavailable \u2014 falling back to CPU (libx264)\u2026")
            ok, msg = _encode(["-c:v", "libx264", "-preset", "medium", "-crf", "18"])
    finally:
        cap.release()
    return ok, msg


def enhance_summary_video(src: Path, out_path: Path, log=None) -> tuple[bool, str]:
    """Denoise -> heavy CLAHE -> sharpen -> remux original audio (if any) to
    out_path. Always re-encodes (can't stream-copy through a filter/pixel
    pipeline), and the CLAHE stage runs one frame at a time in Python, so
    this is noticeably slower than Build/Rebuild Summary — expect roughly
    real-time-or-slower depending on resolution and the CPU/GPU encoder."""
    def _log(msg):
        if log:
            try:
                log(msg)
            except Exception:
                pass

    if not src.exists() or src.stat().st_size == 0:
        return False, "no summary video to enhance yet"
    if not CV2_AVAILABLE:
        return False, "OpenCV not installed (pip install opencv-python) \u2014 needed for CLAHE"

    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False, "ffmpeg not found (install ffmpeg or 'pip install imageio-ffmpeg')"

    stage1 = out_path.with_name(out_path.stem + "_stage1_denoise.mp4")
    stage2 = out_path.with_name(out_path.stem + "_stage2_clahe.mp4")
    try:
        _log("denoising\u2026")
        ok, msg = _ffmpeg_reencode(ffmpeg, src, DENOISE_FILTER, stage1)
        if not ok:
            return False, f"denoise pass failed: {msg}"

        _log("applying heavy CLAHE + sharpening\u2026")
        ok, msg = _clahe_pass(ffmpeg, stage1, stage2, log=log)
        if not ok:
            return False, f"CLAHE pass failed: {msg}"

        _log("muxing audio\u2026")
        cmd = [ffmpeg, "-y", "-i", str(stage2), "-i", str(src),
               "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac",
               "-shortest", "-movflags", "+faststart", str(out_path)]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not out_path.exists() or out_path.stat().st_size == 0:
            return False, "final mux failed: " + (r.stderr.strip()[-300:] if r.stderr else "unknown")
        return True, "ok"
    finally:
        for t in (stage1, stage2):
            try:
                t.unlink(missing_ok=True)
            except Exception:
                pass


def make_thumbnail(video_path: Path, size=(120, 68)) -> Optional[bytes]:
    """Grab a mid-point frame and return it PNG-encoded (tk.PhotoImage can
    load PNG bytes natively on Tk 8.6+, so no PIL dependency is needed)."""
    if not CV2_AVAILABLE:
        return None
    try:
        cap = open_video_capture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total > 1:
            cap.set(cv2.CAP_PROP_POS_FRAMES, total // 2)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            return None
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", frame)
        if not ok:
            return None
        return buf.tobytes()
    except Exception:
        return None


def open_video_player(video_path: Path) -> None:
    """VLC if it's installed (proven reliable on this machine — its demuxer
    tolerates whatever's been tripping up cv2-based playback here),
    otherwise whatever the OS considers the default player."""
    vlc = find_vlc()
    if vlc:
        try:
            subprocess.Popen([vlc, str(video_path)])
            return
        except Exception as e:
            messagebox.showwarning("VLC", f"Couldn't launch VLC:\n{e}\n\nOpening with the system default player instead.")
    open_path(video_path)


# ══════════════════════════════════════════════════════════════════════════
# GUI
# ══════════════════════════════════════════════════════════════════════════

SORT_OPTIONS = [
    ("Date (newest first)",     lambda r: -r.sort_date),
    ("Date (oldest first)",     lambda r: r.sort_date),
    ("Size on disk (largest)",  lambda r: -r.total_bytes),
    ("Size on disk (smallest)", lambda r: r.total_bytes),
    ("Clip count (most)",       lambda r: -r.clip_count),
    ("Clip count (fewest)",     lambda r: r.clip_count),
]
FILTER_OPTIONS = ["All runs", "Live only", "AutoCollect only"]

LABEL_PALETTE = [GREEN, ACLT, PURPLE, YELLOW, ORANGE, RED]


class ClassificationPanel(tk.Toplevel):
    """Read-only viewer for one run's clips, grouped by sky_label classification.

    Opens from a run row's "Object Classification" button. Clip list + label
    lookup is a quick sqlite read; thumbnails (the slow part — one frame
    decode per clip) stream in afterward from a small thread pool so the
    window is usable immediately instead of blocking on the whole run.
    Left-rail checkboxes toggle which label groups are shown."""

    THUMB_SIZE = (140, 78)
    CARD_W = 156
    COLS = 5

    def __init__(self, master: tk.Widget, run_info: "RunInfo"):
        super().__init__(master)
        self.title(f"\U0001F3F7 Object Classification \u2014 {run_info.display_name}")
        self.configure(bg=BG)
        self.geometry("980x640")
        self.minsize(640, 400)

        self.run_info = run_info
        self.label_of: dict[Path, str] = {}
        self.sections: dict[str, tk.Frame] = {}
        self.grids: dict[str, tk.Frame] = {}
        self.section_order: list[str] = []
        self.visible: dict[str, tk.BooleanVar] = {}
        self.cards: dict[Path, tk.Canvas] = {}
        self._thumb_refs: list = []       # keep PhotoImages alive (Tk drops GC'd images)

        self._build_layout()
        self._start_scan()

    # ── layout ──────────────────────────────────────────────────────────
    def _build_layout(self) -> None:
        rail = tk.Frame(self, bg=PANEL, width=170)
        rail.pack(side='left', fill='y')
        rail.pack_propagate(False)
        tk.Label(rail, text="LABELS", font=FSB, fg=ACLT, bg=PANEL).pack(
            anchor='w', padx=10, pady=(10, 6))

        toprow = tk.Frame(rail, bg=PANEL)
        toprow.pack(fill='x', padx=8)
        tk.Button(toprow, text="All", font=FS, bg=BTNBG, fg=BTNFG, relief='flat', bd=0,
                 command=self._select_all).pack(side='left', expand=True, fill='x', padx=(0, 2))
        tk.Button(toprow, text="None", font=FS, bg=BTNBG, fg=BTNFG, relief='flat', bd=0,
                 command=self._select_none).pack(side='left', expand=True, fill='x', padx=(2, 0))

        self.rail_body = tk.Frame(rail, bg=PANEL)
        self.rail_body.pack(fill='both', expand=True, padx=8, pady=8)

        self.status_var = tk.StringVar(value="Scanning clips\u2026")
        tk.Label(rail, textvariable=self.status_var, font=FS, fg=TXT, bg=PANEL,
                wraplength=150, justify='left', anchor='w').pack(fill='x', padx=10, pady=(0, 10))

        outer = tk.Frame(self, bg=BG)
        outer.pack(side='left', fill='both', expand=True)
        self.canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)

        self.body = tk.Frame(self.canvas, bg=BG)
        self._body_win = self.canvas.create_window((0, 0), window=self.body, anchor='nw')
        self.body.bind('<Configure>',
                       lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>',
                         lambda e: self.canvas.itemconfigure(self._body_win, width=e.width))
        # Bound on THIS Toplevel (not bind_all) — Tk's default bindtags mean a
        # binding on a toplevel already fires for every descendant widget, so
        # this scopes scrolling to this window without stealing wheel events
        # from the main browser window sitting behind it.
        self.bind('<MouseWheel>', lambda e: self.canvas.yview_scroll(int(-1 * (e.delta / 120)), 'units'))
        self.bind('<Button-4>', lambda e: self.canvas.yview_scroll(-3, 'units'))
        self.bind('<Button-5>', lambda e: self.canvas.yview_scroll(3, 'units'))

    # ── scan: classify clips (slow), then thumbnail in a pool (also slow) ──
    def _start_scan(self) -> None:
        q: _queue.Queue = _queue.Queue()
        self._scan_q = q

        def worker():
            clips = gather_clips(self.run_info.path)
            if not clips:
                q.put(("empty", None))
                return

            def progress_cb(i, total, phase):
                q.put(("progress", f"{phase} {i}/{total}\u2026"))

            labels, status_msg = run_classification(clips, progress_cb=progress_cb)
            q.put(("labels", (clips, labels, status_msg)))
            with ThreadPoolExecutor(max_workers=8) as ex:
                thumbs = ex.map(lambda c: make_thumbnail(c, self.THUMB_SIZE), clips)
                for clip, data in zip(clips, thumbs):
                    q.put(("thumb", (clip, data)))
            q.put(("done", status_msg))

        threading.Thread(target=worker, daemon=True).start()
        self.after(60, self._poll_scan_queue)

    def _poll_scan_queue(self) -> None:
        try:
            while True:
                kind, payload = self._scan_q.get_nowait()
                if kind == "empty":
                    self.status_var.set("No clips found in this run.")
                    return
                elif kind == "progress":
                    self.status_var.set(payload)
                elif kind == "labels":
                    clips, labels, status_msg = payload
                    self.label_of = labels
                    self._build_sections(clips)
                    self.status_var.set(f"{status_msg}\nLoading thumbnails\u2026")
                elif kind == "thumb":
                    clip, data = payload
                    self._apply_thumb(clip, data)
                elif kind == "done":
                    self.status_var.set(payload)
                    return
        except _queue.Empty:
            pass
        try:
            self.after(60, self._poll_scan_queue)
        except tk.TclError:
            pass   # window was closed mid-scan

    # ── rail + sections ─────────────────────────────────────────────────
    def _build_sections(self, clips: list[Path]) -> None:
        counts: dict[str, int] = {}
        for c in clips:
            lbl = self.label_of.get(c, UNLABELED)
            counts[lbl] = counts.get(lbl, 0) + 1
        # labeled classes alphabetically first, unlabeled always last
        self.section_order = sorted(counts, key=lambda l: (l == UNLABELED, l))

        for i, label in enumerate(self.section_order):
            color = ORANGE if label == UNLABELED else LABEL_PALETTE[i % len(LABEL_PALETTE)]
            var = tk.BooleanVar(value=True)
            self.visible[label] = var
            tk.Checkbutton(self.rail_body, text=f"{label}  ({counts[label]})", variable=var,
                          font=FS, fg=color, bg=PANEL, selectcolor=PANEL,
                          activebackground=PANEL, activeforeground=color,
                          anchor='w', command=self._relayout).pack(fill='x', anchor='w', pady=1)

            section = tk.Frame(self.body, bg=BG)
            tk.Label(section, text=f"{label.upper()}  ({counts[label]})", font=FSB,
                    fg=color, bg=BG, anchor='w').pack(anchor='w', padx=4, pady=(10, 2))
            grid = tk.Frame(section, bg=BG)
            grid.pack(fill='x', padx=4)
            self.sections[label] = section
            self.grids[label] = grid

        self._counters = {l: 0 for l in self.section_order}
        for c in clips:
            self._add_card(c)
        self._relayout()

    def _add_card(self, clip: Path) -> None:
        label = self.label_of.get(clip, UNLABELED)
        grid = self.grids[label]
        idx = self._counters[label]
        self._counters[label] += 1
        row, col = divmod(idx, self.COLS)

        card = tk.Frame(grid, bg=THUMB_BG, highlightthickness=1, highlightbackground=CARD_BORDER)
        card.grid(row=row, column=col, padx=4, pady=4, sticky='n')
        canvas = tk.Canvas(card, width=self.THUMB_SIZE[0], height=self.THUMB_SIZE[1],
                          bg=THUMB_BG, highlightthickness=0)
        canvas.pack(pady=(4, 2))
        canvas.create_rectangle(0, 0, *self.THUMB_SIZE, fill=THUMB_BG, outline='')
        name = tk.Label(card, text=clip.name, font=('Consolas', 8), fg=TXT, bg=THUMB_BG,
                        width=self.CARD_W // 7, wraplength=self.CARD_W - 10)
        name.pack(pady=(0, 4), padx=4)

        def _open(_e=None, p=clip):
            open_video_player(p)
        for w in (canvas, name, card):
            w.bind('<Button-1>', _open)

        self.cards[clip] = canvas

    def _apply_thumb(self, clip: Path, data: Optional[bytes]) -> None:
        canvas = self.cards.get(clip)
        if canvas is None or not data:
            return
        try:
            img = tk.PhotoImage(data=data)
        except tk.TclError:
            return
        self._thumb_refs.append(img)
        canvas.delete('all')
        canvas.create_image(self.THUMB_SIZE[0] // 2, self.THUMB_SIZE[1] // 2, image=img)

    def _relayout(self) -> None:
        for label in self.section_order:
            self.sections[label].pack_forget()
        for label in self.section_order:
            if self.visible[label].get():
                self.sections[label].pack(fill='x', anchor='w')

    def _select_all(self) -> None:
        for v in self.visible.values():
            v.set(True)
        self._relayout()

    def _select_none(self) -> None:
        for v in self.visible.values():
            v.set(False)
        self._relayout()


class RunRow:
    THUMB_SIZE = (120, 68)

    def __init__(self, parent: tk.Widget, info: RunInfo, on_delete):
        self.info = info
        self.on_delete = on_delete
        self._thumb_img = None        # keep a reference — Tk drops GC'd images
        self._building = False
        self._deleting = False
        self._enhancing = False

        self.frame = tk.Frame(parent, bg=PANEL, highlightthickness=1,
                              highlightbackground=CARD_BORDER)
        f = self.frame

        # ── thumbnail / placeholder ──
        self.thumb_canvas = tk.Canvas(f, width=self.THUMB_SIZE[0], height=self.THUMB_SIZE[1],
                                      bg=THUMB_BG, highlightthickness=0)
        self.thumb_canvas.pack(side='left', padx=10, pady=8)
        self._draw_placeholder()

        # ── info column ──
        info_col = tk.Frame(f, bg=PANEL)
        info_col.pack(side='left', fill='both', expand=True, padx=(4, 10), pady=6)

        badge_color = ACLT if info.kind == "Live" else PURPLE
        top_row = tk.Frame(info_col, bg=PANEL)
        top_row.pack(anchor='w')
        tk.Label(top_row, text=f" {info.kind.upper()} ", font=FSB, fg='white',
                bg=badge_color).pack(side='left')
        tk.Label(top_row, text=f"  {info.display_name}", font=FSB, fg=TXTBR, bg=PANEL).pack(side='left')

        started_txt = (info.started.strftime("%a %Y-%m-%d  %H:%M:%S")
                      if info.started else "unknown start time")
        tk.Label(info_col, text=f"\U0001F550 {started_txt}", font=FS, fg=TXT, bg=PANEL,
                anchor='w').pack(anchor='w', pady=(3, 0))

        span_txt = human_span(info.span_seconds) if info.span_seconds else "--"
        tk.Label(info_col, text=f"\u23F1 span {span_txt}", font=FS, fg=TXT, bg=PANEL,
                anchor='w').pack(anchor='w')

        stats_txt = f"\U0001F3AC {info.clip_count} clip(s)    \u00b7    \U0001F4BE {human_size(info.total_bytes)}"
        tk.Label(info_col, text=stats_txt, font=FSB, fg=GREEN, bg=PANEL,
                anchor='w').pack(anchor='w', pady=(3, 0))

        self.status_var = tk.StringVar(value="")
        tk.Label(info_col, textvariable=self.status_var, font=FS, fg=ORANGE, bg=PANEL,
                anchor='w', wraplength=420, justify='left').pack(anchor='w', pady=(2, 0))

        self.progress = ttk.Progressbar(info_col, mode='indeterminate', length=200)

        # ── action column: two button stacks side by side, Delete full-width below ──
        act_col = tk.Frame(f, bg=PANEL)
        act_col.pack(side='right', padx=10, pady=6)

        stacks = tk.Frame(act_col, bg=PANEL)
        stacks.pack(side='top')

        # Tk's Button `width=` is in text-metric units (avg char width of the
        # button's font), not pixels — and every label here starts with an
        # emoji glyph that Tk renders via a fallback font wider than Consolas
        # assumes, so character-count widths under-measured and clipped text
        # (worst case: "Open Download Folder"). Fixed-pixel holder frames
        # with pack_propagate(False) sidestep font metrics entirely.
        BTN_H_PX = 28
        SUMMARY_BTN_PX = 168     # fits "Rebuild Summary" (widest in this stack) + margin
        FOLDER_BTN_PX  = 210     # fits "Open Download Folder" (widest in this stack) + margin
        CLASSIFY_BTN_PX = 210    # fits "Object Classification" + margin

        summary_col = tk.Frame(stacks, bg=PANEL)
        summary_col.pack(side='left', anchor='n')

        folder_col = tk.Frame(stacks, bg=PANEL)
        folder_col.pack(side='left', anchor='n', padx=(8, 0))

        classify_col = tk.Frame(stacks, bg=PANEL)
        classify_col.pack(side='left', anchor='n', padx=(8, 0))

        def _mkbtn(parent, text, width_px, command, state='normal', fg=BTNFG, bg=BTNBG, actbg=BTNACT):
            holder = tk.Frame(parent, bg=PANEL, width=width_px, height=BTN_H_PX)
            holder.pack_propagate(False)
            holder.pack(pady=2, fill='x')
            b = tk.Button(holder, text=text, font=FS, bg=bg, fg=fg, activebackground=actbg,
                         relief='flat', bd=0, padx=6, anchor='w', state=state, command=command)
            b.pack(fill='both', expand=True)
            return b

        # -- summary stack: build/enhance the RUN_SUMMARY.mp4 and play it back --
        self.build_btn = _mkbtn(summary_col, "\u25B6 Build Summary", SUMMARY_BTN_PX, self._on_build)
        self.enhance_btn = _mkbtn(summary_col, "\u2728 Enhance Summary", SUMMARY_BTN_PX,
                                  self._on_enhance, state='disabled')
        self.play_btn = _mkbtn(summary_col, "\u25B6 Play Summary", SUMMARY_BTN_PX,
                               self._on_play, state='disabled')
        self.play_enh_btn = _mkbtn(summary_col, "\u25B6 Play Enhanced", SUMMARY_BTN_PX,
                                   self._on_play_enhanced, state='disabled')
        # Only meaningful for AutoCollect sessions, where the raw file this
        # session's clips came from lives separately in AutoCollect/downloads/
        # — see find_original_download(). Disabled (not hidden) when there's
        # no on-disk match, same convention as play_btn.
        self.play_orig_btn = _mkbtn(summary_col, "\u25B6 Play Original", SUMMARY_BTN_PX,
                                    self._on_play_original, state='disabled')

        # -- folder stack: reveal the clip folder / the raw download's folder --
        self.open_btn = _mkbtn(folder_col, "\U0001F4C2 Open Clips Folder", FOLDER_BTN_PX,
                               lambda: open_path(info.path))
        self.open_orig_btn = _mkbtn(folder_col, "\U0001F4C2 Open Download Folder", FOLDER_BTN_PX,
                                    self._on_open_original_folder, state='disabled')

        # -- classify stack: browse this run's clips grouped by sky_label class --
        self.classify_btn = _mkbtn(classify_col, "\U0001F3F7 Object Classification",
                                   CLASSIFY_BTN_PX, self._on_classify)

        self.delete_btn = tk.Button(act_col, text="\U0001F5D1 Delete Run", font=FS, bg='#3b1e1e',
                                    fg='#fca5a5', activebackground='#7f1d1d', relief='flat',
                                    bd=0, padx=8, pady=4, command=self._on_delete)
        self.delete_btn.pack(side='top', fill='x', pady=(8, 0))

        if info.original_paths:
            self.play_orig_btn.configure(state='normal')
            self.open_orig_btn.configure(state='normal')

        self._sync_build_button()
        if info.summary_path:
            self._load_thumbnail(info.enhanced_path or info.summary_path)

    # ── thumbnail ──
    def _draw_placeholder(self):
        c = self.thumb_canvas
        c.delete('all')
        icon = "\U0001F3A5" if self.info.kind == "Live" else "\U0001F4E1"
        c.create_rectangle(0, 0, self.THUMB_SIZE[0], self.THUMB_SIZE[1], fill=THUMB_BG, outline='')
        c.create_text(self.THUMB_SIZE[0] // 2, self.THUMB_SIZE[1] // 2, text=icon,
                      font=('Segoe UI Emoji', 20), fill=TXT)

    def _load_thumbnail(self, video_path: Path):
        def worker():
            data = make_thumbnail(video_path, self.THUMB_SIZE)
            try:
                self.thumb_canvas.after(0, lambda: self._apply_thumbnail(data, video_path))
            except tk.TclError:
                pass   # row was removed (deleted) before the thumbnail finished
        threading.Thread(target=worker, daemon=True).start()

    def _apply_thumbnail(self, data: Optional[bytes], video_path: Path):
        if not data:
            return
        try:
            img = tk.PhotoImage(data=data)
        except Exception:
            return
        self._thumb_img = img
        c = self.thumb_canvas
        c.delete('all')
        c.create_image(self.THUMB_SIZE[0] // 2, self.THUMB_SIZE[1] // 2, image=img)
        c.bind('<Button-1>', lambda e: open_video_player(video_path))
        c.configure(cursor='hand2')

    def _sync_build_button(self):
        self.build_btn.configure(
            text="\U0001F501 Rebuild Summary" if self.info.summary_path else "\u25B6 Build Summary")
        self.play_btn.configure(state='normal' if self.info.summary_path else 'disabled')
        # Enhancing needs a summary to enhance in the first place.
        self.enhance_btn.configure(
            text="\U0001F501 Re-Enhance" if self.info.enhanced_path else "\u2728 Enhance Summary",
            state='normal' if self.info.summary_path else 'disabled')
        self.play_enh_btn.configure(state='normal' if self.info.enhanced_path else 'disabled')

    def _on_play(self):
        if self.info.summary_path:
            open_video_player(self.info.summary_path)

    def _on_play_enhanced(self):
        if self.info.enhanced_path:
            open_video_player(self.info.enhanced_path)

    def _on_play_original(self):
        if self.info.original_paths:
            open_video_player(self.info.original_paths[0])

    def _on_open_original_folder(self):
        if self.info.original_paths:
            open_path(self.info.original_paths[0].parent)

    def _on_classify(self):
        ClassificationPanel(self.frame.winfo_toplevel(), self.info)

    # ── build summary ──
    def _on_build(self):
        if self._building or self._deleting or self._enhancing:
            return
        self._building = True
        self.build_btn.configure(state='disabled')
        self.status_var.set("")
        self.progress.pack(anchor='w', pady=(2, 0))
        self.progress.start(12)

        def log_cb(msg):
            try:
                self.thumb_canvas.after(0, lambda: self.status_var.set(str(msg)[:70]))
            except tk.TclError:
                pass

        def worker():
            clips = gather_clips(self.info.path)
            out_path = self.info.path / SUMMARY_NAME
            ok, msg = build_summary_video(clips, out_path, log=log_cb)
            try:
                self.thumb_canvas.after(0, lambda: self._on_build_done(ok, msg, out_path))
            except tk.TclError:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _on_build_done(self, ok: bool, msg: str, out_path: Path):
        self._building = False
        self.progress.stop()
        self.progress.pack_forget()
        self.build_btn.configure(state='normal')
        if ok:
            self.info.summary_path = out_path
            self.status_var.set("\u2705 summary built" + (f" — {msg}" if msg != "ok" else ""))
            self._sync_build_button()
            self._load_thumbnail(out_path)
        else:
            self.status_var.set(f"\u274C {msg}")

    # ── enhance summary ──
    def _on_enhance(self):
        if self._building or self._deleting or self._enhancing or not self.info.summary_path:
            return
        self._enhancing = True
        self.enhance_btn.configure(state='disabled')
        self.build_btn.configure(state='disabled')
        self.status_var.set("")
        self.progress.pack(anchor='w', pady=(2, 0))
        self.progress.start(12)

        def log_cb(msg):
            try:
                self.thumb_canvas.after(0, lambda: self.status_var.set(str(msg)[:70]))
            except tk.TclError:
                pass

        def worker():
            src = self.info.summary_path
            out_path = self.info.path / ENHANCED_NAME
            ok, msg = enhance_summary_video(src, out_path, log=log_cb)
            try:
                self.thumb_canvas.after(0, lambda: self._on_enhance_done(ok, msg, out_path))
            except tk.TclError:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _on_enhance_done(self, ok: bool, msg: str, out_path: Path):
        self._enhancing = False
        self.progress.stop()
        self.progress.pack_forget()
        self.build_btn.configure(state='normal')
        if ok:
            self.info.enhanced_path = out_path
            self.status_var.set("\u2705 enhanced summary built")
            self._sync_build_button()
            self._load_thumbnail(out_path)   # show the enhanced frame, not the raw one
        else:
            self.enhance_btn.configure(state='normal')
            self.status_var.set(f"\u274C enhance failed: {msg}")

    # ── delete ──
    def _on_delete(self):
        if self._building or self._deleting or self._enhancing:
            return
        n = self.info.clip_count
        extra = ""
        originals: list[Path] = []
        if self.info.kind == "AutoCollect" and self.info.is_session:
            # Session folders are named after the raw recording's filename
            # stem — the raw file itself lives in AutoCollect/downloads/ and
            # would otherwise be left orphaned on disk once its processed
            # session is gone. Re-check disk rather than trusting
            # self.info.original_paths verbatim — it was resolved whenever
            # this row was last (re)scanned, and the file could have been
            # added/removed since.
            originals = find_original_download(self.info.path.name)
            if originals:
                names = ", ".join(p.name for p in originals)
                extra = (f"\n\nThis will also delete the original downloaded "
                         f"recording in AutoCollect/downloads/: {names}")
            else:
                extra = ("\n\nNote: no matching original recording was found in "
                         "AutoCollect/downloads/ (it may have already been removed).")
        elif self.info.kind == "AutoCollect":
            extra = ("\n\nNote: this only removes the processed-clip folder. Raw "
                     "recordings in AutoCollect/downloads/ are shared across runs "
                     "and won't be touched.")
        elif self.info.is_session:
            extra = (f"\n\nNote: this only removes this session ({self.info.path.name}). "
                     f"Other sessions under {self.info.run_dir.name} won't be touched.")
        title = "Delete Session" if self.info.is_session else "Delete Run"
        if not messagebox.askyesno(
                title,
                f"Permanently delete this {'session' if self.info.is_session else 'run'} "
                f"and all {n} clip(s)?\n\n{self.info.path}"
                f"{extra}\n\nThis cannot be undone.", icon='warning'):
            return
        self._deleting = True
        self.build_btn.configure(state='disabled')
        self.enhance_btn.configure(state='disabled')
        self.open_btn.configure(state='disabled')
        self.play_orig_btn.configure(state='disabled')
        self.open_orig_btn.configure(state='disabled')
        self.delete_btn.configure(state='disabled', text="deleting\u2026")
        self.status_var.set("")

        def worker():
            err = None
            orig_err = None
            try:
                shutil.rmtree(self.info.path)
            except Exception as e:
                err = str(e)
            if not err:
                for orig in originals:
                    try:
                        orig.unlink()
                    except Exception as e:
                        # Session folder is already gone at this point — don't
                        # block completion, but surface the leftover file
                        # rather than silently orphaning it.
                        orig_err = f"Session deleted, but couldn't remove the " \
                                   f"original recording {orig.name}:\n{e}"
                        break
            try:
                self.thumb_canvas.after(0, lambda: self._on_delete_done(err, orig_err))
            except tk.TclError:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _on_delete_done(self, err: Optional[str], orig_err: Optional[str] = None):
        self._deleting = False
        if err:
            messagebox.showerror("Delete Run", f"Couldn't fully delete this run:\n{err}")
            self.build_btn.configure(state='normal')
            self.open_btn.configure(state='normal')
            if self.info.original_paths:
                self.play_orig_btn.configure(state='normal')
                self.open_orig_btn.configure(state='normal')
            self._sync_build_button()   # restores enhance/play states correctly
            self.delete_btn.configure(state='normal', text="\U0001F5D1 Delete Run")
            return
        if orig_err:
            messagebox.showwarning("Delete Run", orig_err)
        self.on_delete(self.info)   # tells the app to drop this row + update stats


class RunBrowserApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        root.title("\U0001F4C1 Clip Run Browser — LiveDetect + AutoCollect")
        root.configure(bg=BG)
        root.geometry("1180x760")
        root.minsize(860, 480)

        style = ttk.Style()
        try:
            style.theme_use('clam')
        except Exception:
            pass
        try:
            style.configure('TCombobox', fieldbackground=BTNBG, background=BTNBG,
                            foreground=BTNFG, arrowcolor=TXTBR, selectbackground=BTNBG,
                            selectforeground=BTNFG)
            # 'clam' overrides fieldbackground/foreground per-state (readonly,
            # disabled, focus) regardless of the plain configure() above — map
            # them explicitly or the unfocused dropdown text is nearly
            # invisible (dim-on-dim) until it's clicked/focused.
            style.map('TCombobox',
                     fieldbackground=[('readonly', BTNBG), ('disabled', PANEL)],
                     foreground=[('readonly', BTNFG), ('disabled', TXT)],
                     background=[('readonly', BTNBG)],
                     selectbackground=[('readonly', BTNBG)],
                     selectforeground=[('readonly', BTNFG)])
            style.configure('Horizontal.TProgressbar', background=ACCENT, troughcolor=PANEL)
            style.configure('Vertical.TScrollbar', background=BTNBG, troughcolor=BG,
                            arrowcolor=TXTBR)
            # The popup list (shown on click) is a plain Tk Listbox under the
            # hood, styled via the option database rather than ttk style.
            root.option_add('*TCombobox*Listbox.background', BTNBG)
            root.option_add('*TCombobox*Listbox.foreground', BTNFG)
            root.option_add('*TCombobox*Listbox.selectBackground', ACCENT)
            root.option_add('*TCombobox*Listbox.selectForeground', TXTBR)
        except Exception:
            pass

        self.cache = load_cache()
        self.runs: list[RunInfo] = []
        self._rows: dict[str, RunRow] = {}
        self._scan_q: "_queue.Queue" = _queue.Queue()
        self._scanning = False

        self._build_toolbar()
        self._build_list()
        self._refresh()

    # ── toolbar ──
    def _build_toolbar(self):
        bar = tk.Frame(self.root, bg=BG, pady=6)
        bar.pack(fill='x', padx=10)
        tk.Label(bar, text="\U0001F4C1 CLIP RUN BROWSER", font=FT, fg=ACLT, bg=BG).pack(side='left')

        tk.Label(bar, text="Sort:", font=FS, fg=TXT, bg=BG).pack(side='left', padx=(20, 4))
        self.sort_var = tk.StringVar(value=SORT_OPTIONS[0][0])
        sort_menu = ttk.Combobox(bar, textvariable=self.sort_var, state='readonly',
                                 values=[s[0] for s in SORT_OPTIONS], width=22, font=FS)
        sort_menu.pack(side='left')
        sort_menu.bind('<<ComboboxSelected>>', lambda e: self._render())

        tk.Label(bar, text="Show:", font=FS, fg=TXT, bg=BG).pack(side='left', padx=(16, 4))
        self.filter_var = tk.StringVar(value=FILTER_OPTIONS[0])
        filt_menu = ttk.Combobox(bar, textvariable=self.filter_var, state='readonly',
                                 values=FILTER_OPTIONS, width=16, font=FS)
        filt_menu.pack(side='left')
        filt_menu.bind('<<ComboboxSelected>>', lambda e: self._render())

        tk.Button(bar, text="\U0001F504 Refresh", font=FSB, bg=BTNBG, fg=BTNFG,
                 activebackground=BTNACT, relief='flat', bd=0, padx=10, pady=4,
                 command=lambda: self._refresh(force=True)).pack(side='left', padx=(16, 0))

        self.stats_var = tk.StringVar(value="scanning\u2026")
        tk.Label(bar, textvariable=self.stats_var, font=FS, fg=TXT, bg=BG).pack(side='right')

    # ── scrollable list ──
    def _build_list(self):
        outer = tk.Frame(self.root, bg=BG)
        outer.pack(fill='both', expand=True, padx=10, pady=(0, 10))

        self.canvas = tk.Canvas(outer, bg=BG, highlightthickness=0)
        vsb = ttk.Scrollbar(outer, orient='vertical', command=self.canvas.yview)
        self.canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side='right', fill='y')
        self.canvas.pack(side='left', fill='both', expand=True)

        self.list_frame = tk.Frame(self.canvas, bg=BG)
        self._list_win = self.canvas.create_window((0, 0), window=self.list_frame, anchor='nw')
        self.list_frame.bind('<Configure>',
                             lambda e: self.canvas.configure(scrollregion=self.canvas.bbox('all')))
        self.canvas.bind('<Configure>',
                         lambda e: self.canvas.itemconfigure(self._list_win, width=e.width))
        self.canvas.bind_all('<MouseWheel>', self._on_mousewheel)
        self.canvas.bind_all('<Button-4>', lambda e: self.canvas.yview_scroll(-3, 'units'))
        self.canvas.bind_all('<Button-5>', lambda e: self.canvas.yview_scroll(3, 'units'))

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1 * (event.delta / 120)), 'units')

    # ── scanning ──
    def _refresh(self, force: bool = False):
        if self._scanning:
            return
        self._scanning = True
        self.stats_var.set("re-scanning\u2026" if force else "scanning\u2026")
        for w in self.list_frame.winfo_children():
            w.destroy()
        self._rows.clear()
        self.runs = []
        tk.Label(self.list_frame, text="Scanning for runs\u2026", font=FS, fg=TXT,
                bg=BG).pack(pady=30)

        def worker():
            # A manual Refresh always re-walks every run from disk (force=True)
            # rather than trusting the mtime-signature cache, since a run that's
            # actively being written to can look unchanged to that cache — see
            # scan_run()'s docstring note.
            local_cache = dict(self.cache)
            for info in discover_runs(local_cache, force=force):
                self._scan_q.put(("found", info))
            save_cache(local_cache)
            self.cache = local_cache
            self._scan_q.put(("done", None))

        threading.Thread(target=worker, daemon=True).start()
        self.root.after(80, self._poll_scan_queue)

    def _poll_scan_queue(self):
        drained = 0
        try:
            while True:
                kind, payload = self._scan_q.get_nowait()
                if kind == "found":
                    self.runs.append(payload)
                elif kind == "done":
                    self._scanning = False
                    self._render()
                    return
                drained += 1
                if drained > 40:          # yield back to the UI periodically
                    break
        except _queue.Empty:
            pass
        if self._scanning:
            self.root.after(80, self._poll_scan_queue)

    # ── render ──
    def _render(self):
        for w in self.list_frame.winfo_children():
            w.destroy()
        self._rows.clear()

        rows = self.runs
        kind_filter = self.filter_var.get()
        if kind_filter == "Live only":
            rows = [r for r in rows if r.kind == "Live"]
        elif kind_filter == "AutoCollect only":
            rows = [r for r in rows if r.kind == "AutoCollect"]

        sort_key = dict(SORT_OPTIONS)[self.sort_var.get()]
        rows = sorted(rows, key=sort_key)

        if not rows:
            tk.Label(self.list_frame,
                    text="No runs found under ./LiveDetect or ./AutoCollect/detect yet.",
                    font=FS, fg=TXT, bg=BG).pack(pady=30)
        else:
            for info in rows:
                row = RunRow(self.list_frame, info, on_delete=self._on_run_deleted)
                row.frame.pack(fill='x', pady=3)
                self._rows[str(info.path)] = row

        self._update_stats()

    def _update_stats(self):
        total_clips = sum(r.clip_count for r in self.runs)
        total_bytes = sum(r.total_bytes for r in self.runs)
        n_live = sum(1 for r in self.runs if r.kind == "Live")
        n_ac = sum(1 for r in self.runs if r.kind == "AutoCollect")
        self.stats_var.set(f"{len(self.runs)} run(s)  \u00b7  {n_live} Live / {n_ac} AutoCollect  "
                           f"\u00b7  {total_clips} clip(s)  \u00b7  {human_size(total_bytes)} on disk")

    def _on_run_deleted(self, info: RunInfo):
        self.cache.pop(str(info.path.resolve()), None)
        save_cache(self.cache)
        self.runs = [r for r in self.runs if r.path != info.path]
        row = self._rows.pop(str(info.path), None)
        if row:
            row.frame.destroy()
        if not self.runs:
            tk.Label(self.list_frame,
                    text="No runs found under ./LiveDetect or ./AutoCollect/detect yet.",
                    font=FS, fg=TXT, bg=BG).pack(pady=30)
        self._update_stats()


def main():
    root = tk.Tk()
    RunBrowserApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
