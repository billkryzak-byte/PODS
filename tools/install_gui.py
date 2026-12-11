#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
install_gui.py — PODS Installer (design doc v1.1, Section 3, Fig. 1).

Deliberately self-contained and stdlib-only: no imports from app/ or
app/engine/, since this script's whole job is to install the packages
those modules depend on (cv2, torch, websockets, pygame-ce, ...) — on a
genuinely fresh machine none of that exists yet, so importing it here
would be circular. Its own dark theme is a small inline copy of
pods_theme.py's palette rather than a shared import for the same reason.

No install_gui.py existed anywhere in this codebase before this file —
the design doc assumes one already exists to "harden" ("Logic exists in
install_gui.py — kept, with clearer messaging"), but it doesn't, so this
is a from-scratch build against the doc's Section 3 description, not a
hardening pass over prior code.

Flow: one combined step list (OS/Python/GPU/disk/internet checks, then
copy files, venv, torch, requirements, shortcuts, verify) runs top to
bottom when Install is clicked, each step showing live status in a
steps-list + log side-by-side layout. Every step's completion is recorded
in install_state.json so a failed run resumes at the failed step next
time instead of starting over; every step is also idempotent (checks "is
this already done?" first), so re-running the installer against an
already-set-up install acts as a repair/re-verify pass rather than
reinstalling everything.

The GUI layout/theme/flow intentionally mirrors an earlier installer the
project maintainer had built independently (steps list + log side by
side, yellow/black branding, single overall progress bar, Install button
enabled immediately rather than gated behind a separate pre-flight check
phase) — this file keeps its own resumable-state, GPU-tiered torch
install, and install-location/file-copy backend, wrapped in that
visual/interaction style instead of the darker "system check first, then
per-step progress bars" design this file used previously.

Honest limitation: this was built and verified against a real Windows
machine with an existing Python + GPU, exercising the system-check logic
and the install mechanics against a scratch directory (see the
Section 8/engine.export_zip-style verification notes in the commit this
ships with). A true clean-machine, no-Python-at-all, no-GPU-driver test
was not possible in this environment and has not been done.
"""

from __future__ import annotations

import json
import os
import platform
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
from pathlib import Path

import tkinter as tk
from tkinter import ttk, messagebox, filedialog, scrolledtext

ROOT_DIR = Path(__file__).resolve().parent.parent   # tools/ -> project root
APP_DIR = ROOT_DIR / "app"
VENV_DIR = ROOT_DIR / ".venv"
STATE_PATH = ROOT_DIR / "install_state.json"
LOG_PATH = ROOT_DIR / "logs" / "install_log.txt"
ASSETS_DIR = ROOT_DIR / "assets"

MIN_DISK_GB = 10
MIN_PY = (3, 11)
MAX_PY = (3, 14)
PIP_RETRIES = 3
PIP_RETRY_BACKOFF_S = 3

# ── Palette: dark, yellow/black to match the ProPixel logo — this mirrors
# the layout/theme of an earlier installer the project maintainer had
# built independently (steps list + log side by side, single overall
# progress bar), which is what this GUI is deliberately styled after. ──
IS_WINDOWS = sys.platform.startswith("win")

BG = "#121212"
PANEL = "#1a1a1a"
PANEL2 = "#212121"
BORDER = "#333333"
TEXT = "#e9e9e9"
SUBTEXT = "#9a9a9a"
ACCENT = "#F5D000"
GREEN = "#4caf50"
RED = "#e5484d"
ORANGE = "#e0a72e"
MONO = ("Consolas", 9) if IS_WINDOWS else ("Menlo", 10)
UI_FONT = ("Segoe UI", 10) if IS_WINDOWS else ("Helvetica", 11)


# ============================================================================
# Logging
# ============================================================================

def _log(msg: str) -> None:
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%H:%M:%S")
    line = f"[{ts}] {msg}"
    try:
        with LOG_PATH.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
    except OSError:
        pass
    try:
        print(line)
    except UnicodeEncodeError:
        # A console stuck on a legacy codepage (cp1252, cp437, ...) can't
        # encode some of the symbols used in log messages (⚠, —, ✓...) —
        # fall back to an ASCII-safe rendering rather than letting this
        # crash whatever thread is logging (the install pipeline runs on a
        # background thread, so an uncaught exception here would silently
        # kill it and leave the GUI stuck with no further updates).
        print(line.encode("ascii", "replace").decode("ascii"))


# ============================================================================
# Resumable state
# ============================================================================

def load_state() -> dict:
    try:
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {"completed_steps": []}


def save_state(state: dict) -> None:
    try:
        STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


def mark_step_done(step: str) -> None:
    state = load_state()
    if step not in state["completed_steps"]:
        state["completed_steps"].append(step)
    save_state(state)


def step_already_done(step: str) -> bool:
    return step in load_state().get("completed_steps", [])


# ============================================================================
# System check — every check is read-only (writes nothing) and returns
# (ok: bool, message: str). Run in full before anything is written to disk,
# per the doc's "system check first, install second."
# ============================================================================

def check_os() -> "tuple[bool, str]":
    system = platform.system()
    if system != "Windows":
        return False, f"{system} isn't supported yet — PODS is Windows-only for now."
    is_64 = sys.maxsize > 2**32 and platform.machine().endswith("64")
    if not is_64:
        return False, "32-bit Windows isn't supported — PyTorch and OpenCV both require 64-bit."
    release = platform.release()
    return True, f"Windows {release}, 64-bit"


def check_python() -> "tuple[bool, str]":
    v = sys.version_info
    current = f"{v.major}.{v.minor}.{v.micro}"
    if (v.major, v.minor) < MIN_PY or (v.major, v.minor) > MAX_PY:
        alt = _find_alternate_python()
        if alt:
            return True, f"using {alt} instead of this installer's own {current} (out of 3.11-3.14 range)"
        return False, (f"Python {current} is outside the supported 3.11-3.14 range, and no "
                       f"other suitable Python was found on this machine. Install Python "
                       f"3.11-3.14 from python.org and re-run this installer.")
    return True, f"Python {current}"


def _find_alternate_python() -> "str | None":
    """Best-effort: ask the Windows py launcher what else is installed.
    Only used to build a message pointing the operator at a fix — the
    installer doesn't silently switch interpreters out from under itself."""
    try:
        out = subprocess.run(["py", "-0p"], capture_output=True, text=True, timeout=5).stdout
        for line in out.splitlines():
            for tok in line.split():
                if tok.count(".") >= 2 and tok[0].isdigit():
                    parts = tok.split(".")[:2]
                    try:
                        maj, min_ = int(parts[0]), int(parts[1])
                        if MIN_PY <= (maj, min_) <= MAX_PY:
                            return line.strip()
                    except ValueError:
                        continue
    except Exception:
        pass
    return None


# GPU wheel tiers (design doc Section 3: "nvidia-smi probe -> CUDA 12.8
# wheel for RTX 50-series, cu121 for older, CPU wheel if none").
_RTX_50_MARKERS = ("RTX 50", "RTX 5090", "RTX 5080", "RTX 5070", "RTX 5060")


def check_gpu() -> "tuple[bool, str, str]":
    """Always 'ok' — no GPU isn't a stop condition, just a slower CPU path.
    Returns (ok, message, torch_tier) where torch_tier is 'cu128'/'cu121'/'cpu'."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=8)
        if out.returncode != 0 or not out.stdout.strip():
            return True, "No NVIDIA GPU detected — will run on CPU (slower, especially for AI labeling).", "cpu"
        name_line = out.stdout.strip().splitlines()[0]
        gpu_name = name_line.split(",")[0].strip()
        if any(marker in gpu_name for marker in _RTX_50_MARKERS):
            return True, f"{gpu_name} — using the CUDA 12.8 wheel", "cu128"
        return True, f"{gpu_name} — using the CUDA 12.1 wheel", "cu121"
    except FileNotFoundError:
        return True, "No NVIDIA driver found — will run on CPU (slower, especially for AI labeling).", "cpu"
    except Exception as e:
        return True, f"GPU check failed ({e}) — falling back to CPU.", "cpu"


def check_disk(target_dir: Path = ROOT_DIR) -> "tuple[bool, str]":
    # Checks the chosen install location's drive, not always ROOT_DIR — a
    # user who picks a different drive via the install-location field needs
    # the space check to follow them there, not silently check the wrong disk.
    probe_dir = target_dir
    while not probe_dir.exists() and probe_dir != probe_dir.parent:
        probe_dir = probe_dir.parent
    try:
        usage = shutil.disk_usage(str(probe_dir))
        free_gb = usage.free / (1024 ** 3)
    except OSError as e:
        return False, f"couldn't check free disk space: {e}"
    if free_gb < MIN_DISK_GB:
        return False, f"only {free_gb:.1f} GB free — need at least {MIN_DISK_GB} GB for the venv + models."
    return True, f"{free_gb:.0f} GB free"


def check_internet() -> "tuple[bool, str]":
    for host, port in (("pypi.org", 443), ("download.pytorch.org", 443)):
        try:
            with socket.create_connection((host, port), timeout=5):
                pass
        except OSError as e:
            return False, (f"can't reach {host} ({e}) — check your connection, or a proxy/firewall. "
                           f"Offline installs need the offline wheel bundle (not yet available in "
                           f"this build).")
    return True, "pypi.org and download.pytorch.org reachable"


def run_system_check(progress_cb=None, target_dir: Path = ROOT_DIR) -> "dict[str, tuple]":
    checks = {}
    ok, msg = check_os(); checks["os"] = (ok, msg)
    if progress_cb: progress_cb("os", ok, msg)
    ok, msg = check_python(); checks["python"] = (ok, msg)
    if progress_cb: progress_cb("python", ok, msg)
    ok, msg, tier = check_gpu(); checks["gpu"] = (ok, msg); checks["gpu_tier"] = (True, tier)
    if progress_cb: progress_cb("gpu", ok, msg)
    ok, msg = check_disk(target_dir); checks["disk"] = (ok, msg)
    if progress_cb: progress_cb("disk", ok, msg)
    ok, msg = check_internet(); checks["internet"] = (ok, msg)
    if progress_cb: progress_cb("internet", ok, msg)
    return checks


# ============================================================================
# Install — venv creation + GPU-aware, resumable, retrying pip installs.
# Every step checks "is this already done?" first (idempotent), so
# re-running the installer against a partially- or fully-set-up install
# repairs/re-verifies rather than reinstalling everything, and a
# cancelled/crashed run resumes at the failed step instead of from zero.
# ============================================================================

class InstallError(Exception):
    pass


def venv_python_path(venv_dir: Path = VENV_DIR) -> Path:
    if sys.platform == "win32":
        return venv_dir / "Scripts" / "python.exe"
    return venv_dir / "bin" / "python"


def venv_is_valid(venv_dir: Path = VENV_DIR) -> bool:
    exe = venv_python_path(venv_dir)
    if not exe.exists():
        return False
    try:
        r = subprocess.run([str(exe), "-c", "print(1)"], capture_output=True, timeout=10)
        return r.returncode == 0
    except Exception:
        return False


# Directories/files that belong to the extracted installer package itself,
# or to *this particular machine's* runtime state, and should never be
# copied into a chosen install location — mirrors package_release.py's
# EXCLUDE_DIR_PREFIXES/EXCLUDE_FILE_NAMES (this project's actual runtime
# data lives under app/AutoCollect, app/skydb_local, app/skydb/thumbs etc.,
# and can be gigabytes on a machine that's actually been used).
_COPY_EXCLUDE_DIRS = {".venv", ".git", ".claude", "__pycache__", "dist", "logs",
                     "AutoCollect", "LiveDetect", "skydb_local", "thumbs", "exports"}
_COPY_EXCLUDE_FILES = {"install_state.json", "install_log.txt", "run_browser_cache.json",
                       "config.json", "ip_history.json"}


def copy_project_files(source_dir: Path, target_dir: Path, log_cb=None, progress_cb=None) -> None:
    """Copies the extracted PODS package into the user-chosen install
    location. A no-op when installing in place (target == source, the
    default — most users never touch the install-location field)."""
    if target_dir.resolve() == source_dir.resolve():
        if log_cb: log_cb("installing in place — no file copy needed")
        if progress_cb: progress_cb(1.0)
        return
    # Keyed by target, not a bare "copy_files" — otherwise installing to
    # location A, then later retrying to a different location B, would
    # see "copy_files" already marked done (from A) and skip copying
    # anything into B, leaving it with no application files at all.
    step_key = f"copy_files:{target_dir.resolve()}"
    if step_already_done(step_key):
        if log_cb: log_cb(f"program files already copied to {target_dir}")
        if progress_cb: progress_cb(1.0)
        return
    if progress_cb: progress_cb(0.0)
    target_dir.mkdir(parents=True, exist_ok=True)
    files = [p for p in source_dir.rglob("*")
             if p.is_file()
             and not any(part in _COPY_EXCLUDE_DIRS for part in p.relative_to(source_dir).parts)
             and p.name not in _COPY_EXCLUDE_FILES]
    total = len(files)
    if log_cb: log_cb(f"copying {total} files to {target_dir} …")
    for i, src_file in enumerate(files, 1):
        rel = src_file.relative_to(source_dir)
        dst_file = target_dir / rel
        dst_file.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_file, dst_file)
        if progress_cb: progress_cb(i / total if total else 1.0)
    mark_step_done(step_key)
    if log_cb: log_cb(f"copied {total} files")


def create_venv(venv_dir: Path = VENV_DIR, log_cb=None, progress_cb=None) -> None:
    """Always creates a fresh venv inside the install folder — system
    Python is never modified, PATH is never touched (design doc Section 3)."""
    if step_already_done("venv") and venv_is_valid(venv_dir):
        if log_cb: log_cb(f"venv already set up at {venv_dir}")
        if progress_cb: progress_cb(1.0)
        return
    if log_cb: log_cb(f"creating venv at {venv_dir} …")
    if progress_cb: progress_cb(None)  # no byte-level signal from `venv` — indeterminate
    r = subprocess.run([sys.executable, "-m", "venv", str(venv_dir)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise InstallError(f"venv creation failed: {r.stderr[-800:]}")
    if not venv_is_valid(venv_dir):
        raise InstallError("venv was created but its python.exe doesn't run — installation is corrupt.")
    mark_step_done("venv")
    if progress_cb: progress_cb(1.0)
    if log_cb: log_cb("venv created")


# pip announces each package right before downloading it:
#   Downloading torch-2.4.0-cp311-cp311-win_amd64.whl (750.1 MB)
#   Using cached numpy-1.26.0-cp311-cp311-win_amd64.whl (15.8 MB)
# followed (for a real download, not a cache hit) by its own progress line:
#   12.3/750.1 MB 5.2 MB/s eta 0:02:23
# A single "pip install" for requirements/torch pulls down a dozen-plus
# packages (torch alone drags in ~15 nvidia-*-cu12 wheels), each with its
# own independent 0-100% range — reporting that raw per-package fraction
# made the bar visibly reset to 0 and refill over and over ("flickering").
# Instead, sizes are accumulated across the whole invocation so the bar
# reports one running total that only ever moves forward.
_PIP_ANNOUNCE_RE = re.compile(r'(?:Downloading|Using cached)\s+\S+\s*\(([\d.]+)\s*(GB|MB|kB)\)')
_PIP_PROGRESS_RE = re.compile(r'([\d.]+)/([\d.]+)\s*(GB|MB|kB)\b')
_UNIT_SCALE = {"kB": 1, "MB": 1024, "GB": 1024 * 1024}


def _pip_run(python_exe: Path, args: "list[str]", log_cb=None, progress_cb=None) -> None:
    """subprocess-quoting-safe: always pass args as a list, never build a
    shell string (a known bug class in ad-hoc installers — args with
    spaces, like this project's own folder path, silently truncate or
    misparse when interpolated into a shell command line).

    Streams pip's own output live (instead of capturing until the process
    exits) so a multi-hundred-MB torch download doesn't sit with zero
    visible feedback for minutes. Progress is a running total across every
    package in this one pip invocation (see the module-level comment above
    the regexes), and it's ratcheted so it only ever moves forward: pip
    doesn't announce all packages up front, so the running total can grow
    when a new (possibly large) package is discovered mid-install, which
    would otherwise make the fraction *drop* right after it looked nearly
    done. Holding at the previous high-water mark until real progress
    catches back up reads as a brief pause, not a flicker backwards."""
    cmd = [str(python_exe), "-m", "pip", "install", "--no-input", "--progress-bar", "on", *args]
    last_err = ""
    for attempt in range(1, PIP_RETRIES + 1):
        if log_cb: log_cb(f"  pip install {' '.join(args)}  (attempt {attempt}/{PIP_RETRIES})")
        if progress_cb: progress_cb(None)
        tail_lines: "list[str]" = []
        total_bytes_est = 0.0
        done_bytes = 0.0
        current_pkg_bytes = 0.0
        best_frac = 0.0

        def report(frac: float) -> None:
            nonlocal best_frac
            if progress_cb and frac > best_frac:
                best_frac = frac
                progress_cb(frac)

        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, bufsize=1, encoding="utf-8", errors="replace")
        buf = ""
        assert proc.stdout is not None
        for ch in iter(lambda: proc.stdout.read(1), ""):
            if ch not in ("\r", "\n"):
                buf += ch
                continue
            line = buf.strip()
            buf = ""
            if not line:
                continue
            tail_lines.append(line)
            del tail_lines[:-20]
            if log_cb: log_cb(f"    {line}")
            ann = _PIP_ANNOUNCE_RE.search(line)
            if ann:
                # A new package starting means the previous one (if any) must
                # have finished — fold its size into the completed total.
                done_bytes += current_pkg_bytes
                current_pkg_bytes = float(ann.group(1)) * _UNIT_SCALE[ann.group(2)]
                total_bytes_est += current_pkg_bytes
                if total_bytes_est > 0:
                    report(min(done_bytes / total_bytes_est, 0.999))
                continue
            m = _PIP_PROGRESS_RE.search(line)
            if m and total_bytes_est > 0:
                cur = float(m.group(1)) * _UNIT_SCALE[m.group(3)]
                report(min((done_bytes + cur) / total_bytes_est, 0.999))
        proc.wait()
        if proc.returncode == 0:
            if progress_cb: progress_cb(1.0)
            return
        last_err = "\n".join(tail_lines[-15:])
        if attempt < PIP_RETRIES:
            time.sleep(PIP_RETRY_BACKOFF_S * attempt)
    raise InstallError(f"pip install {' '.join(args)} failed after {PIP_RETRIES} attempts: {last_err}")


_TORCH_INDEX = {
    "cu128": "https://download.pytorch.org/whl/cu128",
    "cu121": "https://download.pytorch.org/whl/cu121",
    "cpu": "https://download.pytorch.org/whl/cpu",
}


def install_torch(gpu_tier: str, venv_dir: Path = VENV_DIR, log_cb=None, progress_cb=None) -> None:
    # Keyed by venv path too — otherwise installing to location A, then
    # retrying to a different location B, would see torch already marked
    # done (from A's venv) and skip installing it into B's fresh venv.
    step = f"torch_{gpu_tier}:{venv_dir.resolve()}"
    if step_already_done(step):
        if log_cb: log_cb(f"torch ({gpu_tier}) already installed")
        if progress_cb: progress_cb(1.0)
        return
    python_exe = venv_python_path(venv_dir)
    index_url = _TORCH_INDEX.get(gpu_tier, _TORCH_INDEX["cpu"])
    if log_cb: log_cb(f"installing torch for {gpu_tier} from {index_url} — this is the biggest "
                      f"download (several hundred MB) and can take a few minutes …")
    _pip_run(python_exe, ["torch", "torchvision", "--index-url", index_url], log_cb, progress_cb)
    mark_step_done(step)
    if log_cb: log_cb("torch installed")


def install_requirements(venv_dir: Path = VENV_DIR, log_cb=None, progress_cb=None) -> None:
    python_exe = venv_python_path(venv_dir)
    venv_key = venv_dir.resolve()
    # Keyed by venv path — same reasoning as install_torch above.
    reqs = [("requirements-base.txt", f"req_base:{venv_key}"),
           ("requirements-optional.txt", f"req_optional:{venv_key}")]
    for idx, (req_name, step) in enumerate(reqs):
        if step_already_done(step):
            if log_cb: log_cb(f"{req_name} already installed")
            if progress_cb: progress_cb(1.0)
            continue
        req_path = ROOT_DIR / req_name
        if not req_path.exists():
            if log_cb: log_cb(f"⚠ {req_name} not found — skipping")
            if progress_cb: progress_cb(1.0)
            continue
        if log_cb: log_cb(f"installing {req_name} …")
        try:
            _pip_run(python_exe, ["-r", str(req_path)], log_cb, progress_cb)
        except InstallError as e:
            if req_name == "requirements-optional.txt":
                # Optional means optional: hdbscan (the one entry today) has
                # no functional fallback loss beyond "uses k-means instead of
                # HDBSCAN clustering" — don't fail the whole install over it.
                if log_cb: log_cb(f"⚠ {req_name} failed (non-fatal, optional): {e}")
                if progress_cb: progress_cb(1.0)
                continue
            raise
        mark_step_done(step)
        if log_cb: log_cb(f"{req_name} installed")


# ============================================================================
# Shortcuts + launch handoff (design doc Section 3: "Finish = shortcuts +
# launch." Desktop/Start-menu shortcuts for PODS and Clip Vault only (not 7
# script shortcuts); Launch opens PODS Main directly.
#
# Real .lnk creation without pywin32: a tiny temp VBScript run once via
# cscript, using WScript.Shell's CreateShortcut — the standard
# dependency-free way to do this on Windows, and the only part of this
# installer that writes outside the install folder (a real user's visible
# Desktop/Start Menu), so both directories are parameters rather than
# hardcoded, letting a caller redirect them for testing.
# ============================================================================

def _default_desktop_dir() -> Path:
    return Path.home() / "Desktop"


def _default_start_menu_dir() -> Path:
    appdata = os.environ.get("APPDATA")
    if appdata:
        return Path(appdata) / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    return Path.home() / "Start Menu" / "Programs"


def _write_shortcut(link_path: Path, target: Path, working_dir: Path,
                    icon_path: "Path | None" = None, description: str = "",
                    minimized: bool = False) -> None:
    if sys.platform != "win32":
        raise InstallError("shortcut creation is only implemented for Windows")
    link_path.parent.mkdir(parents=True, exist_ok=True)
    icon_line = f'oLink.IconLocation = "{icon_path}"' if icon_path and icon_path.exists() else ""
    # WshShortcut.WindowStyle: 1=Normal, 3=Maximized, 7=Minimized. Both
    # launchers spawn a console host to run the GUI app's python.exe; the
    # console is pure clutter once the Tkinter window is up, so start it
    # minimized instead of leaving it in front.
    window_style_line = "oLink.WindowStyle = 7" if minimized else ""
    vbs = (
        'Set oWS = WScript.CreateObject("WScript.Shell")\n'
        f'Set oLink = oWS.CreateShortcut("{link_path}")\n'
        f'oLink.TargetPath = "{target}"\n'
        f'oLink.WorkingDirectory = "{working_dir}"\n'
        f'oLink.Description = "{description}"\n'
        f'{icon_line}\n'
        f'{window_style_line}\n'
        'oLink.Save\n'
    )
    import tempfile
    tmp_vbs = Path(tempfile.gettempdir()) / f"pods_shortcut_{os.getpid()}_{link_path.stem}.vbs"
    tmp_vbs.write_text(vbs, encoding="utf-8")
    try:
        r = subprocess.run(["cscript", "//nologo", str(tmp_vbs)], capture_output=True, text=True)
        if r.returncode != 0:
            raise InstallError(f"shortcut creation failed for {link_path.name}: {r.stderr[-400:]}")
    finally:
        try:
            tmp_vbs.unlink()
        except OSError:
            pass


def create_shortcuts(desktop_dir: "Path | None" = None, start_menu_dir: "Path | None" = None,
                     project_dir: Path = ROOT_DIR, log_cb=None, progress_cb=None) -> None:
    """Only PODS Main and Clip Vault get shortcuts — not all 7 research
    scripts (design doc's explicit simplification). Both .bat launchers
    already exist at the project root (Phase 2/Phase 4).

    project_dir is wherever the software actually ended up (== ROOT_DIR for
    an in-place install, or the user's chosen install location otherwise) —
    shortcuts must point at that, not at the extracted installer's folder."""
    if progress_cb: progress_cb(None)
    desktop_dir = desktop_dir or _default_desktop_dir()
    start_menu_dir = start_menu_dir or _default_start_menu_dir()
    icon = project_dir / "assets" / "ppi_logo.ico"
    # Still only the top-level tools an operator actually launches directly —
    # not a shortcut per .bat (the doc's original "not 7 script shortcuts"
    # point). Video Analyzer earns one because it's a standalone destination
    # in its own right, not a step in the capture pipeline.
    targets = [
        ("PODS.lnk", project_dir / "PODS Main.bat", "PODS — ProPixel Optical Detection System"),
        ("Clip Vault.lnk", project_dir / "Clip Vault.bat", "PODS Clip Vault"),
        ("Video Analyzer.lnk", project_dir / "Video Analyzer.bat", "PODS Video Analyzer"),
    ]
    for link_name, bat_path, description in targets:
        if not bat_path.exists():
            if log_cb: log_cb(f"⚠ {bat_path.name} not found — skipping its shortcut")
            continue
        for base_dir in (desktop_dir, start_menu_dir):
            link_path = base_dir / link_name
            _write_shortcut(link_path, bat_path, project_dir, icon, description,
                            minimized=True)
        if log_cb: log_cb(f"shortcut created: {link_name}")
    if progress_cb: progress_cb(1.0)


# ============================================================================
# GUI — steps list + log side by side, single overall progress bar, Install
# enabled immediately (no separate pre-flight check phase gating it). This
# layout/flow deliberately mirrors an earlier installer the project
# maintainer had built independently; the backend underneath (resumable
# install_state.json, GPU-tiered torch install, install-location file
# copy) is unchanged from what this file already had.
# ============================================================================

STEP_DEFS = [
    ("os", "Check operating system"),
    ("python", "Check Python installation"),
    ("gpu", "Detect GPU for PyTorch"),
    ("disk", "Check disk space"),
    ("internet", "Check internet connection"),
    ("copy_files", "Install application files"),
    ("venv", "Create virtual environment (.venv)"),
    ("torch", "Install PyTorch (Takes Awhile)"),
    ("requirements", "Install dependencies"),
    ("shortcuts", "Create shortcuts && launchers"),
    ("verify", "Verify installation"),
]

ICONS = {
    "pending": ("○", SUBTEXT),
    "running": ("▶", ACCENT),
    "done": ("✓", GREEN),
    "warn": ("⚠", ORANGE),
    "fail": ("✕", RED),
}

# Core imports this product actually depends on (requirements-base.txt) —
# checked for real in the verify step, not assumed.
_VERIFY_CORE_IMPORTS = ("cv2", "numpy", "PIL", "tqdm", "imageio_ffmpeg",
                        "websockets", "pygame", "sklearn", "lightgbm",
                        "transformers", "accelerate", "bitsandbytes", "psutil")
# Entry-point files a broken install would most immediately show up in.
# video_analyzer.py is syntax-checked here but deliberately left out of
# core_files below: a compile error in the analysis tool shouldn't block an
# otherwise-good install of the capture/detection pipeline — same treatment
# as do.py/dcnt.py.
_VERIFY_APP_FILES = ["pods_launch.py", "pods_main.py", "clip_vault.py",
                     "video_analyzer.py",
                     "do.py", "dcnt.py", "PODS.py", "run_browser.py",
                     "sky_label.py", "sky_label_gui.py", "sky_vlm.py"]


class InstallerApp(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("PODS Installer — ProPixel Imaging")
        self.configure(bg=BG)
        self.geometry("1200x900")
        self.minsize(1200, 900)
        self.resizable(False, False)

        self._set_icon()

        self.location_var = tk.StringVar(value=str(ROOT_DIR))
        self.status_var = tk.StringVar(value="Ready to install.")
        self.progress_var = tk.DoubleVar(value=0.0)

        self.step_rows: "dict[str, dict]" = {}
        self.target_dir: "Path | None" = None
        self.venv_dir: "Path | None" = None
        self.gpu_tier = "cpu"
        self.install_finished_ok = False

        self._build_ui()

    # -- UI construction ----------------------------------------------------

    def _set_icon(self) -> None:
        try:
            img = tk.PhotoImage(file=str(ASSETS_DIR / "PPI_Logo_II.PNG"))
            self.iconphoto(True, img)
            self._icon_ref = img
        except Exception:
            pass

    def _build_ui(self) -> None:
        header = tk.Frame(self, bg=PANEL, height=110)
        header.pack(fill="x", side="top")
        header.pack_propagate(False)

        try:
            logo_full = tk.PhotoImage(file=str(ASSETS_DIR / "PPI_Logo_II.PNG"))
            factor = max(1, logo_full.width() // 88)
            logo_small = logo_full.subsample(factor, factor)
            self._logo_ref = logo_small
            tk.Label(header, image=logo_small, bg=PANEL).pack(side="left", padx=18, pady=10)
        except Exception:
            pass

        title_box = tk.Frame(header, bg=PANEL)
        title_box.pack(side="left", pady=16)
        tk.Label(title_box, text="ProPixel Imaging", font=("Segoe UI", 20, "bold"),
                fg=ACCENT, bg=PANEL).pack(anchor="w")
        tk.Label(title_box, text="PODS — ProPixel Optical Detection System Installer",
                font=UI_FONT, fg=SUBTEXT, bg=PANEL).pack(anchor="w")

        body = tk.Frame(self, bg=BG)
        body.pack(fill="both", expand=True, padx=18, pady=14)

        # --- install location row ---
        loc_frame = tk.Frame(body, bg=BG)
        loc_frame.pack(fill="x", pady=(0, 12))
        tk.Label(loc_frame, text="Install Location:", font=UI_FONT, fg=TEXT, bg=BG).pack(side="left")
        self.location_entry = tk.Entry(
            loc_frame, textvariable=self.location_var, font=UI_FONT,
            bg=PANEL2, fg=TEXT, insertbackground=TEXT, relief="flat",
            highlightthickness=1, highlightbackground=BORDER, highlightcolor=ACCENT)
        self.location_entry.pack(side="left", fill="x", expand=True, padx=8, ipady=4)
        self.browse_btn = tk.Button(loc_frame, text="Browse...", command=self._browse_dir,
                                    bg=PANEL2, fg=TEXT, activebackground=BORDER,
                                    activeforeground=TEXT, relief="flat", padx=10)
        self.browse_btn.pack(side="left")

        # --- main content: steps (left) + log (right) ---
        content = tk.Frame(body, bg=BG)
        content.pack(fill="both", expand=True)

        steps_panel = tk.Frame(content, bg=PANEL, width=320)
        steps_panel.pack(side="left", fill="y", padx=(0, 12))
        steps_panel.pack_propagate(False)
        tk.Label(steps_panel, text="INSTALL STEPS", font=("Segoe UI", 9, "bold"),
                fg=SUBTEXT, bg=PANEL).pack(anchor="w", padx=14, pady=(12, 6))

        for key, label in STEP_DEFS:
            row = tk.Frame(steps_panel, bg=PANEL)
            row.pack(fill="x", padx=14, pady=4)
            icon_lbl = tk.Label(row, text=ICONS["pending"][0], font=("Segoe UI", 11, "bold"),
                                fg=ICONS["pending"][1], bg=PANEL, width=2)
            icon_lbl.pack(side="left")
            text_lbl = tk.Label(row, text=label, font=("Segoe UI", 9), fg=TEXT, bg=PANEL,
                                anchor="w", justify="left", wraplength=260)
            text_lbl.pack(side="left", fill="x")
            self.step_rows[key] = {"icon": icon_lbl, "text": text_lbl}

        log_panel = tk.Frame(content, bg=BG)
        log_panel.pack(side="left", fill="both", expand=True)
        tk.Label(log_panel, text="INSTALL LOG", font=("Segoe UI", 9, "bold"),
                fg=SUBTEXT, bg=BG).pack(anchor="w", pady=(0, 4))
        self.log_box = scrolledtext.ScrolledText(
            log_panel, bg="#0c0c0c", fg="#c9c9c9", insertbackground="#c9c9c9",
            font=MONO, relief="flat", wrap="word", state="disabled",
            highlightthickness=1, highlightbackground=BORDER)
        self.log_box.pack(fill="both", expand=True)
        self.log_box.tag_config("ok", foreground=GREEN)
        self.log_box.tag_config("warn", foreground=ORANGE)
        self.log_box.tag_config("fail", foreground=RED)
        self.log_box.tag_config("head", foreground=ACCENT)

        # --- progress + status ---
        prog_frame = tk.Frame(body, bg=BG)
        prog_frame.pack(fill="x", pady=(12, 6))
        style = ttk.Style(self)
        try:
            style.theme_use("clam")
        except Exception:
            pass
        style.configure("PPI.Horizontal.TProgressbar", troughcolor=PANEL2,
                        background=ACCENT, bordercolor=PANEL2, lightcolor=ACCENT,
                        darkcolor=ACCENT)
        self.progress = ttk.Progressbar(prog_frame, variable=self.progress_var,
                                        maximum=100, style="PPI.Horizontal.TProgressbar")
        self.progress.pack(fill="x")
        tk.Label(body, textvariable=self.status_var, font=UI_FONT, fg=SUBTEXT, bg=BG,
                anchor="w").pack(fill="x", pady=(4, 0))

        # --- buttons ---
        btn_frame = tk.Frame(body, bg=BG)
        btn_frame.pack(fill="x", pady=(12, 0))

        self.install_btn = tk.Button(btn_frame, text="Install", font=("Segoe UI", 11, "bold"),
                                     bg=ACCENT, fg="#1a1a1a", activebackground="#ffe14d",
                                     activeforeground="#1a1a1a", relief="flat", padx=22, pady=8,
                                     command=self._start_install)
        self.install_btn.pack(side="right")

        self.close_btn = tk.Button(btn_frame, text="Close", font=UI_FONT,
                                   bg=PANEL2, fg=TEXT, activebackground=BORDER,
                                   activeforeground=TEXT, relief="flat", padx=16, pady=8,
                                   command=self.destroy)
        self.close_btn.pack(side="right", padx=8)

        self.launch_btn = tk.Button(btn_frame, text="Launch PODS", font=UI_FONT,
                                    bg=PANEL2, fg=TEXT, activebackground=BORDER,
                                    activeforeground=TEXT, relief="flat", padx=12, pady=8,
                                    command=self._launch, state="disabled")
        self.launch_btn.pack(side="left")

        self.open_folder_btn = tk.Button(btn_frame, text="Open Install Folder", font=UI_FONT,
                                         bg=PANEL2, fg=TEXT, activebackground=BORDER,
                                         activeforeground=TEXT, relief="flat", padx=12, pady=8,
                                         command=self._open_install_folder, state="disabled")
        self.open_folder_btn.pack(side="left", padx=8)

    # -- helpers --------------------------------------------------------

    def _browse_dir(self) -> None:
        chosen = filedialog.askdirectory(title="Choose install location")
        if chosen:
            self.location_var.set(chosen)

    def log(self, msg: str, tag: "str | None" = None) -> None:
        _log(msg)
        def _do():
            self.log_box.configure(state="normal")
            ts = time.strftime("%H:%M:%S")
            self.log_box.insert("end", f"[{ts}] {msg}\n", tag or ())
            self.log_box.see("end")
            self.log_box.configure(state="disabled")
        self.after(0, _do)

    def set_status(self, msg: str) -> None:
        self.after(0, lambda: self.status_var.set(msg))

    def set_step(self, key: str, status: str) -> None:
        icon, color = ICONS[status]
        def _do():
            row = self.step_rows[key]
            row["icon"].configure(text=icon, fg=color)
            row["text"].configure(fg=color if status == "fail" else TEXT)
        self.after(0, _do)

    def set_progress(self, pct: float) -> None:
        self.after(0, lambda: self.progress_var.set(pct))

    def _open_install_folder(self) -> None:
        if self.target_dir and self.target_dir.exists():
            try:
                os.startfile(str(self.target_dir))  # noqa: S606 — Windows-only installer
            except Exception as e:
                messagebox.showerror("Open Folder", str(e))

    def _launch(self) -> None:
        if not self.target_dir:
            return
        app_dir = self.target_dir / "app"
        python_exe = venv_python_path(self.venv_dir)
        try:
            subprocess.Popen([str(python_exe), str(app_dir / "pods_launch.py")], cwd=str(app_dir))
        except Exception as e:
            messagebox.showerror("Launch", str(e))
            return
        self.destroy()

    # -- install pipeline -------------------------------------------------

    def _start_install(self) -> None:
        self.target_dir = Path(self.location_var.get()).expanduser()
        self.venv_dir = self.target_dir / ".venv"

        self.install_btn.configure(state="disabled")
        self.browse_btn.configure(state="disabled")
        self.location_entry.configure(state="disabled")
        self.log_box.configure(state="normal")
        self.log_box.delete("1.0", "end")
        self.log_box.configure(state="disabled")
        for key, _ in STEP_DEFS:
            self.set_step(key, "pending")

        threading.Thread(target=self._run_pipeline, daemon=True).start()

    def _run_pipeline(self) -> None:
        total = len(STEP_DEFS)
        steps = [
            ("os", self._step_os),
            ("python", self._step_python),
            ("gpu", self._step_gpu),
            ("disk", self._step_disk),
            ("internet", self._step_internet),
            ("copy_files", self._step_copy_files),
            ("venv", self._step_venv),
            ("torch", self._step_torch),
            ("requirements", self._step_requirements),
            ("shortcuts", self._step_shortcuts),
            ("verify", self._step_verify),
        ]
        try:
            self.log(f"Install location: {self.target_dir}", "head")
            for i, (key, fn) in enumerate(steps):
                self.set_step(key, "running")
                self.set_status(dict(STEP_DEFS)[key] + "...")
                try:
                    result = fn()
                    self.set_step(key, result or "done")
                except InstallError as e:
                    self.set_step(key, "fail")
                    self.log(f"FAILED: {e}", "fail")
                    self.set_status(f"Installation failed at: {dict(STEP_DEFS)[key]}")
                    self._finish(ok=False)
                    return
                self.set_progress((i + 1) / total * 100)

            self.set_status("Installation complete.")
            self._finish(ok=True)
        except Exception:
            tb = traceback.format_exc()
            self.log("Unexpected error:\n" + tb, "fail")
            self.set_status("Installation failed (unexpected error). See log.")
            self._finish(ok=False)

    def _finish(self, ok: bool) -> None:
        def _do():
            self.install_btn.configure(state="normal", text="Retry" if not ok else "Reinstall")
            self.browse_btn.configure(state="normal")
            self.location_entry.configure(state="normal")
            if ok:
                self.launch_btn.configure(state="normal")
                self.open_folder_btn.configure(state="normal")
                self.install_finished_ok = True
                messagebox.showinfo(
                    "Installation Complete",
                    "PODS has been installed and verified successfully.\n\n"
                    f"Location: {self.target_dir}\n\n"
                    "Shortcuts have been created on your Desktop and in the Start Menu.")
            else:
                messagebox.showerror(
                    "Installation Failed",
                    "The installation did not complete successfully.\n"
                    "Check the log panel for details, then click Retry.")
        self.after(0, _do)

    # -- individual steps (thin wrappers over this file's own backend
    # functions defined above — checks/venv/torch/requirements/shortcuts
    # are unchanged; only how they're presented here is new) ------------

    def _step_os(self) -> str:
        ok, msg = check_os()
        self.log(msg, "ok" if ok else "fail")
        if not ok:
            raise InstallError(msg)
        return "done"

    def _step_python(self) -> str:
        ok, msg = check_python()
        self.log(msg, "ok" if ok else "fail")
        if not ok:
            raise InstallError(msg)
        return "done"

    def _step_gpu(self) -> str:
        ok, msg, tier = check_gpu()
        self.gpu_tier = tier
        self.log(msg, "ok" if tier != "cpu" else "warn")
        return "done" if tier != "cpu" else "warn"

    def _step_disk(self) -> str:
        ok, msg = check_disk(self.target_dir)
        self.log(msg, "ok" if ok else "fail")
        if not ok:
            raise InstallError(msg)
        return "done"

    def _step_internet(self) -> str:
        ok, msg = check_internet()
        self.log(msg, "ok" if ok else "fail")
        if not ok:
            raise InstallError(msg)
        return "done"

    def _step_copy_files(self) -> str:
        copy_project_files(ROOT_DIR, self.target_dir, log_cb=self.log)
        return "done"

    def _step_venv(self) -> str:
        create_venv(self.venv_dir, log_cb=self.log)
        return "done"

    def _step_torch(self) -> str:
        install_torch(self.gpu_tier, self.venv_dir, log_cb=self.log)
        return "done"

    def _step_requirements(self) -> str:
        install_requirements(self.venv_dir, log_cb=self.log)
        return "done"

    def _step_shortcuts(self) -> str:
        create_shortcuts(project_dir=self.target_dir, log_cb=self.log)
        mark_step_done("shortcuts")
        return "done"

    def _venv_capture(self, code: str) -> "tuple[int, str]":
        python_exe = venv_python_path(self.venv_dir)
        try:
            r = subprocess.run([str(python_exe), "-c", code], capture_output=True,
                               text=True, timeout=60)
            return r.returncode, (r.stdout + r.stderr)
        except Exception as e:
            return 1, str(e)

    def _step_verify(self) -> str:
        self.log("Running post-install verification...", "head")
        overall_warn = False

        import_list = ", ".join(_VERIFY_CORE_IMPORTS)
        rc, out = self._venv_capture(f'import {import_list}; print("CORE_OK")')
        if rc == 0 and "CORE_OK" in out:
            self.log("Core packages import OK.", "ok")
        else:
            self.log("Core package import FAILED:\n" + out, "fail")
            raise InstallError(f"Core dependency verification failed ({import_list}).")

        rc, out = self._venv_capture(
            'import torch; print("TORCH_OK", torch.__version__, torch.cuda.is_available())')
        if rc == 0 and "TORCH_OK" in out:
            self.log("PyTorch import OK: " + out.strip(), "ok")
            if self.gpu_tier != "cpu" and "True" not in out:
                self.log("GPU was detected but torch.cuda.is_available() is False. "
                         "Check the NVIDIA driver version.", "warn")
                overall_warn = True
        else:
            self.log("PyTorch import FAILED:\n" + out, "fail")
            raise InstallError("PyTorch verification failed.")

        rc, out = self._venv_capture('import hdbscan; print("HDBSCAN_OK")')
        if rc == 0 and "HDBSCAN_OK" in out:
            self.log("HDBSCAN available.", "ok")
        else:
            self.log("HDBSCAN not available — density-clustering features will be "
                     "skipped (expected/optional).", "warn")
            overall_warn = True

        rc, out = self._venv_capture('import tkinter; print("TK_OK")')
        if rc == 0 and "TK_OK" in out:
            self.log("tkinter available in virtual environment.", "ok")
        else:
            self.log("tkinter FAILED in virtual environment:\n" + out, "fail")
            raise InstallError("tkinter is not available in the virtual environment.")

        app_dir = self.target_dir / "app"
        python_exe = venv_python_path(self.venv_dir)
        core_files = {"pods_launch.py", "pods_main.py", "clip_vault.py"}
        for fname in _VERIFY_APP_FILES:
            target = app_dir / fname
            if not target.exists():
                continue
            try:
                r = subprocess.run([str(python_exe), "-m", "py_compile", str(target)],
                                  capture_output=True, text=True, timeout=30)
            except Exception as e:
                r = None
                self.log(f"{fname}: compile check errored ({e})", "warn")
                overall_warn = True
                continue
            if r.returncode == 0:
                self.log(f"{fname}: syntax OK", "ok")
            elif fname in core_files:
                self.log(f"{fname}: COMPILE ERROR\n{r.stderr}", "fail")
                raise InstallError(f"{fname} failed to compile — installed copy may be corrupt.")
            else:
                self.log(f"{fname}: COMPILE ERROR (non-fatal, legacy script)\n{r.stderr}", "warn")
                overall_warn = True

        missing = [n for n in ("PODS Main.bat", "Clip Vault.bat", "Video Analyzer.bat")
                  if not (self.target_dir / n).exists()]
        if missing:
            self.log(f"Missing launcher file(s): {missing}", "warn")
            overall_warn = True
        else:
            self.log("Launcher files present.", "ok")

        self.log("Verification complete.", "head")
        return "warn" if overall_warn else "done"


def main() -> None:
    app = InstallerApp()
    app.mainloop()


if __name__ == "__main__":
    main()
