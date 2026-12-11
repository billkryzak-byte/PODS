#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine.export_zip — Export ZIP for Training (design doc v1.1, Section 8).

Headless and GUI-free, like the rest of the engine package: pods_main.py's
EXPORT ZIP FOR TRAINING button is a thin wrapper around estimate_export()
(for the "~340 MB — continue?" preview) and build_export(). Reuses
run_browser.py's session scanning and thumbnail generation rather than
re-walking the clip folders a third way.

Package contents (all under one PODS_export_<date>_<time>.zip):
    clips/<clip_name>.mp4         — every detected clip (locked decision:
                                     detected clips only by default — raw
                                     cycle recordings from AutoCollect/
                                     downloads/ are excluded unless
                                     config.json's include_everything
                                     override is set, see below)
    thumbnails/<clip_stem>.png    — one preview frame per clip
    raw/<file_name>               — present only when config.json's
                                     include_everything is true: each
                                     AutoCollect run's original downloaded
                                     recording, kept in its own top-level
                                     folder so it's never mistaken for a
                                     detected clip by anything reading the
                                     manifest.
    manifest.json                 — file listing + SHA-256 checksums +
                                     session/app metadata
    labels.json                   — label, confidence, human_verified per
                                     clip (kept separate from manifest.json
                                     so a future importer can validate/
                                     re-hash files without also parsing
                                     label data, and vice versa)

Known gap, noted rather than papered over: the design doc calls for
"scope heading/slant burn-in data" in the session metadata. That data is
only ever burned into the clip's video *pixels* today (do.py's
StreamDetector burns HDG/SLANT text into the bottom-left corner) — no
sidecar file persists it in structured form anywhere upstream of this
module. Recovering it here would mean OCR-ing burned-in text back out of
video frames, which is a real feature gap in the capture pipeline, not
something this export step can responsibly fabricate. manifest.json
marks the field explicitly null with a note, rather than inventing
plausible-looking numbers that would quietly corrupt a training set.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import sys
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

PODS_VERSION = "1.0.0"


@dataclass
class ExportPlan:
    """What build_export() is about to do, computed up front so the UI can
    show a size preview before committing to the (possibly slow) build."""
    clips: "list[Path]" = field(default_factory=list)
    raw_files: "list[Path]" = field(default_factory=list)
    total_bytes: int = 0

    @property
    def clip_count(self) -> int:
        return len(self.clips)


def _gather_export_clips(include_everything: bool = False) -> "tuple[list[Path], list[Path]]":
    """Detected clips only by default (design doc's locked decision) —
    reuses run_browser's own session scan so the export's clip universe
    always matches what the Clip Vault shows. Returns (clips, raw_files);
    raw_files stays empty unless include_everything is set (config.json's
    "special requests" override), in which case each AutoCollect run's
    original downloaded recording (RunInfo.original_paths, the same lookup
    run_browser's own rows use — see find_original_download) is included
    too, packed separately under raw/ rather than clips/ so the split
    stays obvious to anything reading manifest.json downstream."""
    from run_browser import discover_runs, gather_clips, load_cache, save_cache
    cache = load_cache()
    infos = list(discover_runs(cache, force=False))
    save_cache(cache)
    clips: "list[Path]" = []
    raw_files: "list[Path]" = []
    for info in infos:
        clips.extend(gather_clips(info.path))
        if include_everything:
            raw_files.extend(info.original_paths)
    return clips, raw_files


def estimate_export(include_everything: bool = False) -> ExportPlan:
    """Cheap pre-flight: which clips (and, if requested, raw recordings)
    would be exported, and how many bytes — thumbnails/manifest/labels are
    small enough not to matter for a "continue?" prompt. Safe to call from
    the UI thread; it's just a directory walk + stat, no feature
    extraction or hashing."""
    clips, raw_files = _gather_export_clips(include_everything)
    total = 0
    for c in (*clips, *raw_files):
        try:
            total += c.stat().st_size
        except OSError:
            pass
    return ExportPlan(clips=clips, raw_files=raw_files, total_bytes=total)


def _load_export_labels(clips: "list[Path]", db_path: Path) -> "dict[Path, dict]":
    """Bulk read of label + confidence + human_verified per clip from the
    LOCAL database only (never the reference DB — see engine.labeldb /
    run_browser's own read-only convention for why). Clips with no object
    row yet (never scanned or classified) come back as unlabeled with
    human_verified=False, not omitted — the doc wants every detected clip
    in the export, not just the already-tagged ones."""
    from run_browser import UNLABELED
    result = {c: {"label": UNLABELED, "confidence": 0.0, "human_verified": False} for c in clips}
    if not db_path.exists() or not clips:
        return result

    def _chunked(conn, sql_tmpl, values, chunk=500):
        for i in range(0, len(values), chunk):
            part = values[i:i + chunk]
            q = ",".join("?" * len(part))
            yield from conn.execute(sql_tmpl.format(q=q), part)

    try:
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            paths = [str(c.resolve()) for c in clips]
            resolved = {str(c.resolve()): c for c in clips}
            id_by_path = {}
            for row in _chunked(conn, "SELECT id, clip_path FROM objects WHERE clip_path IN ({q})", paths):
                clip = resolved.get(row["clip_path"])
                if clip is not None:
                    id_by_path[row["id"]] = clip
            if not id_by_path:
                return result
            ids = list(id_by_path.keys())
            human_by_id = {}
            for row in _chunked(conn, "SELECT object_id, label FROM labels WHERE source IN "
                                      "('human','corrected') AND object_id IN ({q}) ORDER BY id ASC", ids):
                human_by_id[row["object_id"]] = row["label"]
            pred_by_id = {}
            for row in _chunked(conn, "SELECT object_id, pred_label, confidence FROM predictions "
                                      "WHERE object_id IN ({q}) ORDER BY model_ver ASC", ids):
                pred_by_id[row["object_id"]] = (row["pred_label"], row["confidence"])
            for oid, clip in id_by_path.items():
                if oid in human_by_id:
                    result[clip] = {"label": human_by_id[oid], "confidence": 1.0, "human_verified": True}
                elif oid in pred_by_id:
                    label, conf = pred_by_id[oid]
                    result[clip] = {"label": label, "confidence": float(conf), "human_verified": False}
        finally:
            conn.close()
    except Exception:
        pass
    return result


def _sha256(path: Path, buf_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(buf_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_export(out_dir: Path, plan: Optional[ExportPlan] = None,
                 db_path: Optional[Path] = None,
                 progress_cb: "Optional[Callable[[int, int, str], None]]" = None) -> Path:
    """Build PODS_export_<date>_<time>.zip in out_dir. Returns the zip path.

    Station ID is intentionally omitted (locked decision: deferred to the
    v1.1 uploader) rather than filled with a placeholder that could later
    be mistaken for a real one.
    """
    if db_path is None:
        from run_browser import SKYLABEL_LOCAL_DB
        db_path = SKYLABEL_LOCAL_DB
    if plan is None:
        plan = estimate_export()
    clips = plan.clips
    raw_files = plan.raw_files

    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    zip_path = out_dir / f"PODS_export_{stamp}.zip"

    labels = _load_export_labels(clips, db_path)

    from run_browser import make_thumbnail

    # clip + thumbnail per clip, one entry per raw file, plus manifest + labels
    total_steps = len(clips) * 2 + len(raw_files) + 2
    step = 0

    def _tick(msg: str) -> None:
        nonlocal step
        step += 1
        if progress_cb is not None:
            progress_cb(step, total_steps, msg)

    manifest_clips = []
    tmp_path = zip_path.with_suffix(".zip.tmp")
    try:
        with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_STORED) as zf:
            for clip in clips:
                arcname = f"clips/{clip.name}"
                try:
                    zf.write(clip, arcname)
                    sha = _sha256(clip)
                    size = clip.stat().st_size
                except OSError as e:
                    _tick(f"skipped {clip.name}: {e}")
                    continue
                _tick(f"packed {clip.name}")

                thumb_arcname = f"thumbnails/{clip.stem}.png"
                png = None
                try:
                    png = make_thumbnail(clip)
                except Exception:
                    pass
                if png:
                    zf.writestr(thumb_arcname, png)
                _tick(f"thumbnail {clip.name}")

                manifest_clips.append({
                    "clip": arcname,
                    "thumbnail": thumb_arcname if png else None,
                    "sha256": sha,
                    "bytes": size,
                    "mtime": clip.stat().st_mtime if clip.exists() else None,
                })

            manifest_raw = []
            for raw in raw_files:
                arcname = f"raw/{raw.name}"
                try:
                    zf.write(raw, arcname)
                    sha = _sha256(raw)
                    size = raw.stat().st_size
                except OSError as e:
                    _tick(f"skipped raw {raw.name}: {e}")
                    continue
                _tick(f"packed raw {raw.name}")
                manifest_raw.append({"file": arcname, "sha256": sha, "bytes": size})

            manifest = {
                "app_version": PODS_VERSION,
                "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "station_id": None,  # locked decision: deferred to the v1.1 uploader
                "telemetry_note": ("Per-clip scope heading/slant is only burned into video "
                                  "pixels today (do.py's live detection burn-in), not "
                                  "persisted anywhere structured upstream of this export — "
                                  "left null rather than invented."),
                "clip_count": len(manifest_clips),
                "clips": manifest_clips,
                "raw_file_count": len(manifest_raw),
                "raw_files": manifest_raw,
            }
            zf.writestr("manifest.json", json.dumps(manifest, indent=2))
            _tick("wrote manifest.json")

            # Keyed by clip name (not the local absolute path — that would
            # be meaningless to a server or a different machine).
            labels_by_name = {clip.name: labels.get(clip, {"label": "unlabeled",
                                                           "confidence": 0.0,
                                                           "human_verified": False})
                              for clip in clips}
            zf.writestr("labels.json", json.dumps(labels_by_name, indent=2))
            _tick("wrote labels.json")

        tmp_path.replace(zip_path)
    finally:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass

    return zip_path


def reveal_in_folder(path: Path) -> None:
    """Open the containing folder with `path` pre-selected — Explorer on
    Windows, Finder on macOS via `open -R`; falls back to just opening the
    parent folder elsewhere."""
    import subprocess
    try:
        if sys.platform == "win32":
            subprocess.Popen(["explorer", "/select,", str(path)])
        elif sys.platform == "darwin":
            subprocess.Popen(["open", "-R", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path.parent)])
    except Exception:
        pass
