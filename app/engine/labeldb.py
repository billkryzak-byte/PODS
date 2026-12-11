#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine.labeldb — the sky_label object database.

Extracted from sky_label.py (Phase 1 of the PODS refactor) so the Clip Vault
and AI Labeler modules can open the labels DB directly without importing the
whole sky_label CLI/feature-extraction/UI module (which pulls in cv2,
lightgbm, xgboost, sklearn, torch...). sky_label.py re-exports every name in
this module so `sky_label.DB`, `sky_label.ObjectRecord`, and
`sky_label.parse_clip_name` keep resolving exactly as before for
run_browser.py, sky_label_gui.py, and sky_vlm.py.

Schema and behavior are unchanged from the original — this is a pure move.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# Default starting taxonomy. The human can add classes on the fly in the UI.
# hotkey is the keyboard digit used in the workbench.
DEFAULT_TAXONOMY: List[Tuple[str, str]] = [
    ("aircraft",      "1"),
    ("satellite",     "2"),
    ("bird",          "3"),
    ("insect",        "4"),
    ("lens_artifact", "5"),
    ("hot_pixel",     "6"),
    ("balloon",       "7"),
    ("meteor",        "8"),
    ("unknown",       "0"),   # explicit "I can't tell" — kept out of training
]


# ============================================================================
# Database layer
# ============================================================================

SCHEMA = """
CREATE TABLE IF NOT EXISTS objects (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    clip_path    TEXT UNIQUE,
    clip_name    TEXT,
    mode         TEXT,            -- DAY / NIGHT / UNKNOWN
    track_id     INTEGER,
    frame_start  INTEGER,
    frame_end    INTEGER,
    n_frames     INTEGER,
    features     TEXT,            -- json: {name: value}
    embedding    BLOB,            -- optional float32 DINOv3 vector
    thumb_path   TEXT,
    peak_path    TEXT,
    diff_path    TEXT,
    crop_path    TEXT,            -- fixed-window object crop (DINOv3 input + zoom view)
    train_start  INTEGER,         -- inclusive clip-relative trim start (NULL=full)
    train_end    INTEGER,         -- inclusive clip-relative trim end   (NULL=full)
    created_at   TEXT
);

CREATE TABLE IF NOT EXISTS config (
    key          TEXT PRIMARY KEY,
    value        TEXT
);

CREATE TABLE IF NOT EXISTS predictions (
    object_id    INTEGER,
    model_ver    INTEGER,
    pred_label   TEXT,
    confidence   REAL,
    ood_score    REAL,
    proba        TEXT,            -- json: {label: prob}
    created_at   TEXT,
    PRIMARY KEY (object_id, model_ver)
);

CREATE TABLE IF NOT EXISTS labels (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id    INTEGER,
    label        TEXT,
    source       TEXT,            -- human / ai / corrected
    is_correction INTEGER DEFAULT 0,
    prev_label   TEXT,
    note         TEXT,
    created_at   TEXT
);

CREATE TABLE IF NOT EXISTS clusters (
    object_id    INTEGER,
    run_id       INTEGER,
    cluster_id   INTEGER,
    PRIMARY KEY (object_id, run_id)
);

CREATE TABLE IF NOT EXISTS taxonomy (
    label        TEXT PRIMARY KEY,
    hotkey       TEXT,
    parent       TEXT,
    created_at   TEXT
);

CREATE TABLE IF NOT EXISTS model_versions (
    version      INTEGER PRIMARY KEY,
    path         TEXT,
    backend      TEXT,
    n_train      INTEGER,
    classes      TEXT,            -- json list
    metrics      TEXT,            -- json
    trained_at   TEXT
);

CREATE INDEX IF NOT EXISTS ix_labels_obj ON labels(object_id);
CREATE INDEX IF NOT EXISTS ix_pred_obj   ON predictions(object_id);
"""


class DB:
    """Thin SQLite wrapper. The object's *current label* is derived: the most
    recent human/corrected label if any, else the latest AI prediction."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self._migrate()
        self._seed_taxonomy()

    def _migrate(self) -> None:
        """Add columns introduced after a DB may have been created (idempotent)."""
        cols = {r["name"] for r in self.conn.execute("PRAGMA table_info(objects)")}
        for col in ("train_start", "train_end", "crop_path"):
            if col not in cols:
                typ = "TEXT" if col == "crop_path" else "INTEGER"
                self.conn.execute(f"ALTER TABLE objects ADD COLUMN {col} {typ}")
        self.conn.commit()

    # -- config ------------------------------------------------------------
    def get_config(self, key: str, default: Optional[str] = None) -> Optional[str]:
        r = self.conn.execute("SELECT value FROM config WHERE key=?", (key,)).fetchone()
        return r["value"] if r else default

    def set_config(self, key: str, value: str) -> None:
        self.conn.execute("INSERT OR REPLACE INTO config(key, value) VALUES (?,?)",
                          (key, str(value)))
        self.conn.commit()

    # -- trim --------------------------------------------------------------
    def set_trim(self, object_id: int, start: Optional[int], end: Optional[int]) -> None:
        self.conn.execute("UPDATE objects SET train_start=?, train_end=? WHERE id=?",
                          (start, end, object_id))
        self.conn.commit()

    def get_trim(self, obj) -> Optional[Tuple[int, int]]:
        s, e = obj["train_start"], obj["train_end"]
        if s is None or e is None:
            return None
        return int(s), int(e)

    def _seed_taxonomy(self) -> None:
        cur = self.conn.execute("SELECT COUNT(*) AS n FROM taxonomy")
        if cur.fetchone()["n"] == 0:
            for label, hk in DEFAULT_TAXONOMY:
                self.conn.execute(
                    "INSERT OR IGNORE INTO taxonomy(label, hotkey, parent, created_at)"
                    " VALUES (?,?,?,?)", (label, hk, None, utcnow()))
            self.conn.commit()

    # -- taxonomy ----------------------------------------------------------
    def taxonomy(self) -> List[sqlite3.Row]:
        return list(self.conn.execute(
            "SELECT * FROM taxonomy ORDER BY (hotkey='0'), hotkey, label"))

    def add_label_class(self, label: str, hotkey: Optional[str] = None,
                        parent: Optional[str] = None) -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO taxonomy(label, hotkey, parent, created_at)"
            " VALUES (?,?,?,?)", (label, hotkey, parent, utcnow()))
        self.conn.commit()

    # -- objects -----------------------------------------------------------
    def get_object_by_path(self, clip_path: str) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM objects WHERE clip_path=?", (clip_path,)).fetchone()

    def insert_object(self, rec: "ObjectRecord") -> int:
        emb = rec.embedding.astype(np.float32).tobytes() if rec.embedding is not None else None
        cur = self.conn.execute(
            "INSERT INTO objects(clip_path, clip_name, mode, track_id, frame_start,"
            " frame_end, n_frames, features, embedding, thumb_path, peak_path,"
            " diff_path, crop_path, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (rec.clip_path, rec.clip_name, rec.mode, rec.track_id, rec.frame_start,
             rec.frame_end, rec.n_frames, json.dumps(rec.features), emb,
             rec.thumb_path, rec.peak_path, rec.diff_path, rec.crop_path, utcnow()))
        self.conn.commit()
        return int(cur.lastrowid)

    def all_objects(self) -> List[sqlite3.Row]:
        return list(self.conn.execute("SELECT * FROM objects ORDER BY id"))

    def get_object(self, object_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM objects WHERE id=?", (object_id,)).fetchone()

    def update_object(self, object_id: int, feats: Dict[str, float], n_frames: int,
                      thumb_path: Optional[str], peak_path: Optional[str],
                      diff_path: Optional[str], crop_path: Optional[str] = None,
                      embedding: Any = "__keep__") -> None:
        """Refresh features + imagery for an object (used after a trim or reprocess)."""
        if embedding == "__keep__":
            self.conn.execute(
                "UPDATE objects SET features=?, n_frames=?, thumb_path=?, peak_path=?,"
                " diff_path=?, crop_path=? WHERE id=?",
                (json.dumps(feats), n_frames, thumb_path, peak_path, diff_path,
                 crop_path, object_id))
        else:
            emb = embedding.astype(np.float32).tobytes() if embedding is not None else None
            self.conn.execute(
                "UPDATE objects SET features=?, n_frames=?, thumb_path=?, peak_path=?,"
                " diff_path=?, crop_path=?, embedding=? WHERE id=?",
                (json.dumps(feats), n_frames, thumb_path, peak_path, diff_path,
                 crop_path, emb, object_id))
        self.conn.commit()

    def count_objects(self) -> int:
        return self.conn.execute("SELECT COUNT(*) AS n FROM objects").fetchone()["n"]

    def delete_object(self, object_id: int) -> Optional[sqlite3.Row]:
        """Remove one object and every row that references it (labels,
        predictions, clusters) — there's no ON DELETE CASCADE in this schema,
        so each dependent table needs its own delete. Returns the row as it
        was just before deletion (so the caller can still clean up its
        thumb/peak/diff/crop image files), or None if it didn't exist."""
        obj = self.get_object(object_id)
        if obj is None:
            return None
        self.conn.execute("DELETE FROM objects WHERE id=?", (object_id,))
        self.conn.execute("DELETE FROM labels WHERE object_id=?", (object_id,))
        self.conn.execute("DELETE FROM predictions WHERE object_id=?", (object_id,))
        self.conn.execute("DELETE FROM clusters WHERE object_id=?", (object_id,))
        self.conn.commit()
        return obj

    # -- predictions -------------------------------------------------------
    def set_prediction(self, object_id: int, model_ver: int, pred_label: str,
                       confidence: float, ood_score: float, proba: Dict[str, float]) -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO predictions(object_id, model_ver, pred_label,"
            " confidence, ood_score, proba, created_at) VALUES (?,?,?,?,?,?,?)",
            (object_id, model_ver, pred_label, float(confidence), float(ood_score),
             json.dumps(proba), utcnow()))
        self.conn.commit()

    def latest_prediction(self, object_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM predictions WHERE object_id=? ORDER BY model_ver DESC LIMIT 1",
            (object_id,)).fetchone()

    # -- labels ------------------------------------------------------------
    def add_human_label(self, object_id: int, label: str, *, correction: bool = False,
                        prev_label: Optional[str] = None, note: Optional[str] = None) -> None:
        self.conn.execute(
            "INSERT INTO labels(object_id, label, source, is_correction, prev_label,"
            " note, created_at) VALUES (?,?,?,?,?,?,?)",
            (object_id, label, "corrected" if correction else "human",
             1 if correction else 0, prev_label, note, utcnow()))
        self.conn.commit()

    def human_label(self, object_id: int) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM labels WHERE object_id=? AND source IN ('human','corrected')"
            " ORDER BY id DESC LIMIT 1", (object_id,)).fetchone()

    def current_label(self, object_id: int) -> Tuple[Optional[str], str, float]:
        """Return (label, source, confidence). Human label wins; else AI pred."""
        h = self.human_label(object_id)
        if h is not None:
            return h["label"], h["source"], 1.0
        p = self.latest_prediction(object_id)
        if p is not None:
            return p["pred_label"], "ai", p["confidence"]
        return None, "none", 0.0

    # -- clusters ----------------------------------------------------------
    def set_clusters(self, run_id: int, assignments: Dict[int, int]) -> None:
        self.conn.executemany(
            "INSERT OR REPLACE INTO clusters(object_id, run_id, cluster_id) VALUES (?,?,?)",
            [(oid, run_id, cid) for oid, cid in assignments.items()])
        self.conn.commit()

    def latest_cluster_run(self) -> int:
        r = self.conn.execute("SELECT MAX(run_id) AS r FROM clusters").fetchone()
        return r["r"] if r and r["r"] is not None else 0

    def cluster_of(self, object_id: int, run_id: int) -> Optional[int]:
        r = self.conn.execute(
            "SELECT cluster_id FROM clusters WHERE object_id=? AND run_id=?",
            (object_id, run_id)).fetchone()
        return r["cluster_id"] if r else None

    # -- model versions ----------------------------------------------------
    def current_model_version(self) -> int:
        r = self.conn.execute("SELECT MAX(version) AS v FROM model_versions").fetchone()
        return r["v"] if r and r["v"] is not None else 0

    def register_model(self, path: str, backend: str, n_train: int,
                       classes: Sequence[str], metrics: Dict[str, Any]) -> int:
        ver = self.current_model_version() + 1
        self.conn.execute(
            "INSERT INTO model_versions(version, path, backend, n_train, classes,"
            " metrics, trained_at) VALUES (?,?,?,?,?,?,?)",
            (ver, path, backend, n_train, json.dumps(list(classes)),
             json.dumps(metrics), utcnow()))
        self.conn.commit()
        return ver

    def latest_model(self) -> Optional[sqlite3.Row]:
        return self.conn.execute(
            "SELECT * FROM model_versions ORDER BY version DESC LIMIT 1").fetchone()

    # -- training set ------------------------------------------------------
    def training_rows(self) -> List[Tuple[Dict[str, float], Optional[np.ndarray], str, bool]]:
        """All human-labeled objects (excluding 'unknown'), with a flag marking
        corrections so the trainer can up-weight them."""
        rows = []
        for obj in self.all_objects():
            h = self.human_label(obj["id"])
            if h is None or h["label"] == "unknown":
                continue
            feats = json.loads(obj["features"]) if obj["features"] else {}
            emb = None
            if obj["embedding"] is not None:
                emb = np.frombuffer(obj["embedding"], dtype=np.float32)
            rows.append((feats, emb, h["label"], bool(h["is_correction"])))
        return rows

    def close(self) -> None:
        self.conn.close()


# ============================================================================
# Object record + clip filename parsing
# ============================================================================

_CLIP_RE = re.compile(
    r"(?P<mode>[A-Za-z]+)?_?track(?P<track>\d+)_f(?P<start>\d+)-(?P<end>\d+)",
    re.IGNORECASE)


@dataclass
class ObjectRecord:
    clip_path: str
    clip_name: str
    mode: str = "UNKNOWN"
    track_id: int = -1
    frame_start: int = -1
    frame_end: int = -1
    n_frames: int = 0
    features: Dict[str, float] = field(default_factory=dict)
    embedding: Optional[np.ndarray] = None
    thumb_path: Optional[str] = None
    peak_path: Optional[str] = None
    diff_path: Optional[str] = None
    crop_path: Optional[str] = None


def parse_clip_name(name: str) -> Dict[str, Any]:
    m = _CLIP_RE.search(name)
    out: Dict[str, Any] = {"mode": "UNKNOWN", "track_id": -1,
                           "frame_start": -1, "frame_end": -1}
    if m:
        md = m.group("mode")
        out["mode"] = (md or "UNKNOWN").upper()
        out["track_id"] = int(m.group("track"))
        out["frame_start"] = int(m.group("start"))
        out["frame_end"] = int(m.group("end"))
    return out
