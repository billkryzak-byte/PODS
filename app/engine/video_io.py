#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine.video_io — ffmpeg/video-file utilities.

Extracted from PODS.py (Phase 1 of the PODS refactor): video-file discovery,
run-folder creation, ffmpeg cleaning/combining/metadata-embedding. None of
this touches the detection/tracking pipeline (Track, detect_motion, GPU
tensors) or any GUI — it's pure file + subprocess plumbing, so future
modules (Clip Vault, Export ZIP) can use it directly. PODS.py re-exports
every name here so `PODS.combine_clips`, `PODS.make_run_folder`, etc. keep
resolving unchanged for do.py's lazy `import PODS as pods` and
run_browser.py's optional `import PODS as pods`.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Video cleaning (ffmpeg pre-pass for problematic HEVC streams)
# ---------------------------------------------------------------------------

# FOURCC strings that indicate HEVC/H.265 content
HEVC_FOURCCS = {"hevc", "hvc1", "hev1", "h265", "x265"}


def find_ffmpeg(explicit_path: str | None = None) -> str | None:
    """Locate an ffmpeg executable. Returns absolute path or None."""
    if explicit_path:
        if Path(explicit_path).exists():
            return explicit_path
        print(f"WARNING: --ffmpeg-path {explicit_path} does not exist; "
              "falling back to autodetect.")
    on_path = shutil.which("ffmpeg")
    if on_path:
        return on_path
    # imageio_ffmpeg ships a static binary on Windows/macOS/Linux.
    # If it's installed we can use it without a separate ffmpeg install.
    try:
        import imageio_ffmpeg  # type: ignore
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return None


def embed_clip_metadata(clip_path: Path, comment: str,
                        ffmpeg_path: "str | None" = None) -> bool:
    """Stamp `comment` into the clip's container-level 'comment' metadata
    tag (e.g. the HDG/SLANT text also burned into the frame for AutoCollect
    and live TELE/WIDE detection). Remuxes with ffmpeg -c copy — no
    re-encode, so it's fast and lossless — into a temp file, then
    atomically replaces the original.

    Returns True on success. Any failure (no ffmpeg, remux error, etc.) is
    non-fatal: the clip's video content is left untouched, it just won't
    carry the tag."""
    ffmpeg = ffmpeg_path or find_ffmpeg(None)
    if not ffmpeg:
        return False
    tmp_path = clip_path.with_name(clip_path.stem + ".tmp" + clip_path.suffix)
    cmd = [ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
           "-i", str(clip_path),
           "-map_metadata", "0", "-metadata", f"comment={comment}",
           "-c", "copy", str(tmp_path)]
    try:
        result = subprocess.run(cmd, capture_output=True, timeout=30)
    except Exception:
        result = None
    if (result is None or result.returncode != 0
            or not tmp_path.exists() or tmp_path.stat().st_size == 0):
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        return False
    try:
        tmp_path.replace(clip_path)
    except OSError:
        try:
            tmp_path.unlink()
        except OSError:
            pass
        return False
    return True


def find_ffprobe(ffmpeg_path: "str | None" = None) -> "str | None":
    """Locate an ffprobe executable. Prefers the copy sitting next to
    whatever ffmpeg is already in use — same install, so version/behavior
    is guaranteed to match — before falling back to PATH. Returns None if
    neither is found (callers must treat that as "skip the check", not
    an error: ffprobe is an accuracy improvement, not a hard dependency)."""
    if ffmpeg_path:
        p = Path(ffmpeg_path)
        candidate = p.with_name(re.sub("ffmpeg", "ffprobe", p.name, flags=re.IGNORECASE))
        if candidate.exists():
            return str(candidate)
    return shutil.which("ffprobe")


def probe_true_fps(path: Path, ffprobe_exe: str) -> "float | None":
    """The container's actual average frame rate (frame count / duration),
    read directly via ffprobe rather than through OpenCV.

    This exists because OpenCV's CAP_PROP_FPS can disagree with reality on
    variable-frame-rate footage (extremely common from phone/webcam/screen
    capture) depending on which backend it happens to open with — FFmpeg
    and MSMF measured a different frame count for the identical VFR test
    clip built while diagnosing this. ffprobe's own frame count and
    duration are what an honest player actually presents on screen, so
    they're the authoritative answer to "how many frames per second does
    this file really play at" — which is exactly what a recorded clip's
    output must match for the source's real timing (e.g. strobe/blink
    intervals) to survive the export.

    Deliberately avoids -count_frames (a full decode pass): it reads the
    container's own frame-count/duration metadata instead, so this stays
    fast even on long clips. Returns None if that metadata is missing or
    unparseable — callers should fall back to the OpenCV-reported value."""
    try:
        result = subprocess.run(
            [ffprobe_exe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=nb_frames,avg_frame_rate",
             "-show_entries", "format=duration",
             "-of", "json", str(path)],
            capture_output=True, text=True, timeout=15)
    except Exception:
        return None
    if result.returncode != 0 or not result.stdout:
        return None
    try:
        data = json.loads(result.stdout)
        stream = data["streams"][0]
        duration = float(data["format"]["duration"])
        nb_frames = int(stream.get("nb_frames") or 0)
        if nb_frames > 0 and duration > 0:
            return nb_frames / duration
        # No frame-count metadata (some encoders omit it) — fall back to
        # the stream's own average-rate fraction ("num/den" string).
        numer, _, denom = stream.get("avg_frame_rate", "").partition("/")
        if denom and float(denom) > 0:
            return float(numer) / float(denom)
    except (KeyError, ValueError, IndexError, TypeError, json.JSONDecodeError):
        pass
    return None


def probe_codec(video_path: Path) -> str:
    """Read the FOURCC tag and return a lowercase codec string ('' on failure)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return ""
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    cap.release()
    if fourcc_int <= 0:
        return ""
    try:
        return (fourcc_int.to_bytes(4, "little")
                .decode("ascii", errors="replace").strip().lower())
    except Exception:
        return ""


def _ffmpeg_clean_cmd(ffmpeg: str, src: Path, dst: Path,
                      use_nvenc: bool, fps: "float | None" = None) -> list[str]:
    encoder = (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "18"]
               if use_nvenc else
               ["-c:v", "libx264", "-preset", "fast", "-crf", "18"])
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
        "-err_detect", "ignore_err",
        "-fflags", "+discardcorrupt+genpts",
        "-i", str(src),
        *encoder,
        "-vsync", "cfr",   # constant frame rate -> stable frame numbering
    ]
    if fps and fps > 0:
        # Pins the OUTPUT rate explicitly to a value the caller already
        # knows is correct, rather than trusting ffmpeg's autodetection of
        # `src`'s own container metadata — `src` here is usually an
        # intermediate WE just wrote (raw mp4v/NVENC), and re-deriving fps
        # from that self-authored file is exactly how a rounding or
        # muxer quirk in the intermediate would silently make it into the
        # final output. See callers in video_analyzer.py: they pass the
        # fps read/verified from the ORIGINAL source video, so a recorded
        # clip's timing always traces back to that, never to a re-guess.
        cmd += ["-r", f"{fps:.6f}"]
    cmd += [
        "-an",             # drop audio, we don't need it
        "-progress", "pipe:1",
        str(dst),
    ]
    return cmd


def _run_ffmpeg_with_progress(cmd: list[str], total_us: int,
                              disable_bar: bool) -> tuple[int, str]:
    """Run ffmpeg, parsing -progress output to drive a tqdm bar.
    Returns (returncode, stderr_tail)."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, bufsize=1)
    bar = tqdm(total=max(total_us, 1), desc="Cleaning", unit="s",
               unit_scale=1e-6,  # convert microseconds -> seconds for display
               bar_format="{l_bar}{bar}| {n:.1f}/{total:.1f}s "
                          "[{elapsed}<{remaining}]",
               disable=disable_bar)
    last = 0
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            # ffmpeg emits "out_time_us=" (modern) or "out_time_ms=" (older,
            # confusingly also in microseconds). Take whichever shows up.
            if line.startswith(("out_time_us=", "out_time_ms=")):
                try:
                    val = int(line.split("=", 1)[1])
                    if 0 <= val <= total_us * 4:  # sanity clamp
                        bar.update(max(0, val - last))
                        last = val
                except ValueError:
                    pass
            elif line == "progress=end":
                bar.update(max(0, total_us - last))
        proc.wait()
    finally:
        bar.close()
    err_tail = ""
    if proc.stderr:
        err_tail = proc.stderr.read()[-800:]
    return proc.returncode, err_tail


def clean_video(src: Path, dst: Path, ffmpeg: str,
                disable_bar: bool = False, fps: "float | None" = None) -> bool:
    """Re-encode src -> dst with error tolerance.
    Tries NVENC first, falls back to libx264 on failure.
    Returns True on success.

    `fps`, when given, is pinned as the OUTPUT frame rate (see
    _ffmpeg_clean_cmd) instead of letting ffmpeg infer it from `src`'s own
    metadata. Pass the fps already known-correct from the true original
    source when `src` is an intermediate file this process wrote itself —
    callers that don't have such a value (e.g. maybe_clean() cleaning a
    video that IS the original) can omit it and get the previous
    self-probing behavior."""
    dst.parent.mkdir(parents=True, exist_ok=True)

    # Estimate duration from container metadata for progress bar. Reuses
    # the caller-supplied fps when available so the bar's total matches
    # the same number the output will actually be encoded at.
    cap = cv2.VideoCapture(str(src))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    probed_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()
    out_fps = fps if fps and fps > 0 else probed_fps
    total_us = int((n / out_fps) * 1_000_000) if n > 0 else 0

    for use_nvenc in (True, False):
        which = "NVENC (GPU)" if use_nvenc else "libx264 (CPU)"
        print(f"Cleaning {src.name} -> {dst.name} using {which}")
        cmd = _ffmpeg_clean_cmd(ffmpeg, src, dst, use_nvenc, fps=out_fps)
        rc, err = _run_ffmpeg_with_progress(cmd, total_us, disable_bar)
        if rc == 0 and dst.exists() and dst.stat().st_size > 0:
            return True
        print(f"  ffmpeg exited with code {rc}")
        if err:
            print("  stderr tail:")
            for ln in err.splitlines()[-6:]:
                print(f"    {ln}")
        if not use_nvenc:
            return False
        print("  Retrying with software encoder (libx264)...")
        if dst.exists():
            try:
                dst.unlink()
            except OSError:
                pass
    return False


def maybe_clean(video: Path, run_dir: Path,
                args: argparse.Namespace) -> Path:
    """Decide whether to clean `video` and return the path to use downstream.
    Falls back to the original on any failure."""
    if args.clean == "never":
        return video

    codec = probe_codec(video)
    is_hevc = codec in HEVC_FOURCCS
    should_clean = args.clean == "always" or (args.clean == "auto" and is_hevc)
    if not should_clean:
        if codec:
            print(f"Codec: {codec} (no cleaning needed)")
        return video

    reason = "always-clean" if args.clean == "always" else f"HEVC ({codec})"
    print(f"Codec: {codec or 'unknown'} -> cleaning required ({reason})")

    ffmpeg = find_ffmpeg(args.ffmpeg_path)
    if not ffmpeg:
        print("WARNING: ffmpeg not found. Install it (or `pip install "
              "imageio-ffmpeg`) to enable automatic cleaning.")
        print("Proceeding with the original file; decode errors may follow.")
        return video

    cleaned_dir = run_dir / "_cleaned"
    cleaned_path = cleaned_dir / f"{video.stem}_clean.mp4"
    if cleaned_path.exists():
        print(f"Reusing existing cleaned file: {cleaned_path.name}")
        return cleaned_path

    ok = clean_video(video, cleaned_path, ffmpeg,
                     disable_bar=args.no_progress)
    if not ok:
        print("WARNING: cleaning failed; falling back to original file.")
        return video
    return cleaned_path


def combine_clips(clip_paths: list[Path], output_path: Path, ffmpeg: str,
                  disable_bar: bool = False) -> bool:
    """Concatenate every clip in `clip_paths` into a single summary video.
    Re-encodes to H.264 (NVENC preferred, libx264 fallback) so the output
    is broadly compatible regardless of source codec quirks."""
    if not clip_paths:
        return False
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Estimate total duration for the progress bar
    total_us = 0
    for p in clip_paths:
        cap = cv2.VideoCapture(str(p))
        if cap.isOpened():
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if n > 0:
                total_us += int((n / fps) * 1_000_000)
        cap.release()

    # Write the concat list file ffmpeg's concat demuxer needs.
    # Single quotes in paths are escaped per ffmpeg's concat-list syntax.
    list_file = output_path.with_suffix(output_path.suffix + ".concat.txt")
    try:
        with list_file.open("w", encoding="utf-8") as f:
            for p in clip_paths:
                escaped = str(p.resolve()).replace("'", r"'\''")
                f.write(f"file '{escaped}'\n")

        for use_nvenc in (True, False):
            which = "NVENC (GPU)" if use_nvenc else "libx264 (CPU)"
            encoder = (["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "20"]
                       if use_nvenc else
                       ["-c:v", "libx264", "-preset", "fast", "-crf", "20"])
            cmd = [
                ffmpeg, "-y", "-hide_banner", "-loglevel", "error",
                "-f", "concat", "-safe", "0",
                "-i", str(list_file),
                *encoder,
                "-pix_fmt", "yuv420p",   # broad player compatibility
                "-an",
                "-progress", "pipe:1",
                str(output_path),
            ]
            print(f"Building summary {output_path.name} from "
                  f"{len(clip_paths)} clip(s) using {which}")
            rc, err = _run_ffmpeg_with_progress(cmd, total_us, disable_bar)
            if rc == 0 and output_path.exists() and output_path.stat().st_size > 0:
                return True
            print(f"  ffmpeg exited with code {rc}")
            if err:
                for ln in err.splitlines()[-4:]:
                    print(f"    {ln}")
            if not use_nvenc:
                return False
            print("  Retrying with libx264...")
            if output_path.exists():
                try:
                    output_path.unlink()
                except OSError:
                    pass
        return False
    finally:
        try:
            list_file.unlink()
        except OSError:
            pass


# ---------------------------------------------------------------------------
# Batch helpers
# ---------------------------------------------------------------------------

def find_videos(folder: Path) -> list[Path]:
    """Return mp4 files in `folder` (non-recursive, case-insensitive)."""
    if not folder.is_dir():
        return []
    found = [p for p in folder.iterdir()
             if p.is_file() and p.suffix.lower() == ".mp4"]
    return sorted(found, key=lambda p: p.name.lower())


# Recognised video container extensions for full-directory (recursive) scans.
# mp4 stays first since it's the primary capture format; the rest cover the
# common cameras/recorders a field kit produces (Sony .mov, action-cam .mkv,
# transport streams, etc.).
VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".mkv", ".avi", ".mpg",
                    ".mpeg", ".wmv", ".webm", ".ts", ".m2ts", ".flv")


def find_videos_recursive(
        folder: Path,
        extensions: "tuple[str, ...]" = VIDEO_EXTENSIONS) -> list[Path]:
    """Return every video file inside `folder` AND all of its subfolders
    (recursive, case-insensitive).

    This is what powers a "full directory" analysis: point PODS at a parent
    directory and every matching video in the whole tree is queued. Results
    are sorted by (subfolder, filename) so each folder's clips are grouped
    together and processed in a stable, predictable order.

    Unlike the non-recursive `find_videos` (mp4-only), this accepts the
    broader `VIDEO_EXTENSIONS` set so mixed-format trees are fully covered.
    """
    if not folder.is_dir():
        return []
    exts = tuple(e.lower() for e in extensions)
    found = [p for p in folder.rglob("*")
             if p.is_file() and p.suffix.lower() in exts]
    return sorted(found,
                  key=lambda p: (str(p.parent).lower(), p.name.lower()))


def resolve_video_inputs(arg: Path | None,
                         recursive: bool = False) -> tuple[list[Path], Path]:
    """
    Decide what to process based on the (optional) positional argument.
    Returns (list_of_videos, source_folder_for_messaging).

    When `recursive` is True and the target is a directory, the entire
    directory tree is scanned (find_videos_recursive); otherwise only the
    directory's top level is scanned (find_videos). A single file argument
    ignores `recursive`.
    """
    scan = find_videos_recursive if recursive else find_videos
    if arg is None:
        cwd = Path.cwd()
        return scan(cwd), cwd
    if not arg.exists():
        print(f"ERROR: path not found: {arg}", file=sys.stderr)
        sys.exit(1)
    if arg.is_dir():
        return scan(arg), arg
    if arg.is_file():
        return [arg], arg.parent
    print(f"ERROR: not a file or folder: {arg}", file=sys.stderr)
    sys.exit(1)


def make_run_folder(base: Path) -> Path:
    """Create and return a timestamped subfolder inside `base`."""
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = base / stamp
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir
