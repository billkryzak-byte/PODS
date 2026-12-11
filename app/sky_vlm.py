#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
sky_vlm.py  —  VLM Auto-Labeling Proposal Service
==================================================

Companion to sky_label.py. Does NOT replace the GBM+DINOv3 triage classifier —
point-source detections are kinematics-dominant, not appearance-dominant, so a
generative VLM is a weak primary classifier here. Instead this runs a local VLM
over objects that don't have a human label yet and writes CANDIDATE labels +
captions into a new `vlm_proposals` table in the same sqlite DB sky_label.py
uses. A human confirms/corrects proposals; confirmed ones become real labels
via the same `labels` table sky_label already trains from.

    scan (sky_label)  ->  objects w/ features + montage/crop imagery
                     ->  sky_vlm propose  ->  vlm_proposals (status=pending)
                     ->  sky_vlm list-pending / accept / reject   (human-in-loop)
                     ->  accepted -> labels table (source='human')
                     ->  sky_label train / classify picks it up as usual

Setup (Windows, RTX 5090 / Blackwell sm_120):
    pip install transformers accelerate bitsandbytes pillow
    (use cu128 torch wheels as with the rest of the ProPixel stack; keep
    bitsandbytes on 4-bit, not 8-bit — 8-bit has sm_120 corruption reports)

CLI
---
    python sky_vlm.py propose  [--db PATH] [--model HF_ID] [--limit N] [--force]
    python sky_vlm.py list-pending [--db PATH] [--limit N]
    python sky_vlm.py accept   <proposal_id> [--db PATH] [--as LABEL]
    python sky_vlm.py reject   <proposal_id> [--db PATH] [--note TEXT]
    python sky_vlm.py stats    [--db PATH]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

# sky_label.py must be importable (same directory / on PYTHONPATH).
try:
    from sky_label import DB, DEFAULT_DB, apply_config
except ImportError as e:
    print("ERROR: could not import sky_label.py — put sky_vlm.py in the same "
          f"directory as sky_label.py. ({e})")
    sys.exit(1)

try:
    from PIL import Image
    _HAVE_PIL = True
except Exception:
    _HAVE_PIL = False

_HAVE_TORCH = False
try:
    import torch
    _HAVE_TORCH = True
except Exception:
    pass


def utcnow() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ============================================================================
# Schema extension (idempotent — safe to run against an existing sky_label DB)
# ============================================================================

VLM_SCHEMA = """
CREATE TABLE IF NOT EXISTS vlm_proposals (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    object_id    INTEGER NOT NULL,
    label        TEXT,
    caption      TEXT,
    confidence   REAL,
    is_novel     INTEGER DEFAULT 0,
    novel_name   TEXT,
    raw_response TEXT,
    model_name   TEXT,
    status       TEXT DEFAULT 'pending',   -- pending / accepted / rejected
    created_at   TEXT,
    reviewed_at  TEXT
);
CREATE INDEX IF NOT EXISTS ix_vlmprop_obj    ON vlm_proposals(object_id);
CREATE INDEX IF NOT EXISTS ix_vlmprop_status ON vlm_proposals(status);
"""


def ensure_schema(db: DB) -> None:
    db.conn.executescript(VLM_SCHEMA)
    db.conn.commit()


# ============================================================================
# Object selection
# ============================================================================

def objects_needing_proposal(db: DB, force: bool = False) -> List[Any]:
    """Objects with no confirmed human label yet, and (unless --force) no
    existing pending/accepted proposal. Rejected proposals are re-eligible so
    a later/better model can take another pass."""
    out = []
    for o in db.all_objects():
        if db.human_label(o["id"]) is not None:
            continue
        if not force:
            row = db.conn.execute(
                "SELECT 1 FROM vlm_proposals WHERE object_id=? AND status!='rejected'"
                " LIMIT 1", (o["id"],)).fetchone()
            if row is not None:
                continue
        out.append(o)
    return out


# ============================================================================
# Prompting
# ============================================================================

FEATURE_HINT_KEYS = ("speed_mean", "speed_std", "duty_cycle", "flash_strength",
                     "linearity", "n_frames", "det_rate", "area_mean")


def _feature_hint_str(feats: Dict[str, float]) -> str:
    parts = [f"{k}={feats[k]:.3g}" for k in FEATURE_HINT_KEYS if k in feats]
    return ", ".join(parts) if parts else "none available"


def build_prompt(taxonomy_labels: List[str], feats: Dict[str, float]) -> str:
    known = ", ".join(taxonomy_labels)
    return f"""You are triaging one tracked detection from a night-sky optical \
surveillance system (aircraft, satellites, birds, insects, meteors, lens \
artifacts, and occasional unidentified aerial phenomena).

You are shown two images of the SAME detection: (1) a 3-frame motion montage \
sampled across the track, (2) a fixed-window crop centered on the object \
(preserves true scale — a point source stays a dot).

Known classes already in use: {known}
Track kinematic stats: {_feature_hint_str(feats)}

Respond with ONLY a single JSON object. No markdown fences, no other text:
{{"label": "<one of the known classes, or \\"novel\\" if it matches none>",
  "confidence": <float 0-1>,
  "caption": "<one factual sentence describing what you actually see>",
  "is_novel": <true/false>,
  "novel_name": "<short snake_case class name if is_novel, else null>"}}

If the imagery is too ambiguous to tell (dim point source, motion blur, no \
distinguishing shape), answer "unknown" with low confidence rather than \
guessing a class."""


def _parse_vlm_json(text: str) -> Optional[Dict[str, Any]]:
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
    except ValueError:
        return None
    try:
        return json.loads(text[start:end])
    except (json.JSONDecodeError, ValueError):
        return None


# ============================================================================
# Model wrapper
# ============================================================================

class VLMLabeler:
    """Loads once, generates per-object proposals. 4-bit NF4 on the model +
    projector; SDPA attention (flash-attn on sm_120 is currently the most
    fragile dependency in this stack — not worth chasing for a batch job)."""

    def __init__(self, model_id: str, attn_impl: str = "sdpa"):
        if not _HAVE_TORCH:
            raise RuntimeError("torch not available — pip install torch (cu128)")
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA not available — this needs the 5090")
        from transformers import AutoProcessor, BitsAndBytesConfig
        try:
            from transformers import Qwen2_5_VLForConditionalGeneration as _Cls
        except ImportError:
            from transformers import AutoModelForImageTextToText as _Cls

        print(f"[vlm] loading {model_id} (4-bit NF4, attn={attn_impl}) ...")
        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
        self.model = _Cls.from_pretrained(
            model_id, quantization_config=bnb_cfg, device_map={"": 0},
            torch_dtype=torch.bfloat16, attn_implementation=attn_impl)
        self.model.eval()
        self.processor = AutoProcessor.from_pretrained(model_id)
        print("[vlm] loaded.")

    def generate(self, imgs: List["Image.Image"], prompt: str,
                max_new_tokens: int = 200) -> str:
        content = [{"type": "image"} for _ in imgs] + [{"type": "text", "text": prompt}]
        messages = [{"role": "user", "content": content}]
        text = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=imgs, return_tensors="pt"
                                ).to(self.model.device)
        with torch.no_grad():
            gen_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens,
                                          do_sample=False)
        trimmed = [g[len(i):] for i, g in zip(inputs["input_ids"], gen_ids)]
        out = self.processor.batch_decode(trimmed, skip_special_tokens=True)[0]
        return out.strip()


# ============================================================================
# DB write helpers
# ============================================================================

def insert_proposal(db: DB, object_id: int, label: str, caption: str,
                    confidence: float, is_novel: bool, novel_name: Optional[str],
                    raw: str, model_name: str) -> None:
    db.conn.execute(
        "INSERT INTO vlm_proposals(object_id, label, caption, confidence,"
        " is_novel, novel_name, raw_response, model_name, status, created_at)"
        " VALUES (?,?,?,?,?,?,?,?, 'pending', ?)",
        (object_id, label, caption, float(confidence), int(bool(is_novel)),
         novel_name, raw[:2000], model_name, utcnow()))
    db.conn.commit()


def get_proposal(db: DB, proposal_id: int):
    return db.conn.execute(
        "SELECT * FROM vlm_proposals WHERE id=?", (proposal_id,)).fetchone()


# ============================================================================
# Commands
# ============================================================================

def cmd_propose(db: DB, model_id: str, limit: Optional[int], force: bool,
                attn_impl: str) -> None:
    if not _HAVE_PIL:
        print("ERROR: Pillow required. pip install pillow"); return
    ensure_schema(db)
    objs = objects_needing_proposal(db, force=force)
    if limit:
        objs = objs[:limit]
    if not objs:
        print("Nothing to propose — every object already labeled or proposed.")
        return

    taxonomy_labels = [r["label"] for r in db.taxonomy() if r["label"] != "unknown"]
    labeler = VLMLabeler(model_id, attn_impl=attn_impl)

    counts = {"ok": 0, "novel": 0, "unknown": 0, "parse_error": 0, "skipped": 0}
    t0 = time.time()
    for i, obj in enumerate(objs, 1):
        imgs = []
        for p in (obj["thumb_path"], obj["crop_path"]):
            if p and Path(p).exists():
                try:
                    imgs.append(Image.open(p).convert("RGB"))
                except Exception:
                    pass
        if not imgs:
            counts["skipped"] += 1
            continue

        feats = json.loads(obj["features"]) if obj["features"] else {}
        prompt = build_prompt(taxonomy_labels, feats)
        try:
            raw = labeler.generate(imgs, prompt)
        except Exception as e:
            print(f"  ! generation failed for {obj['clip_name']}: {e}")
            counts["parse_error"] += 1
            continue

        parsed = _parse_vlm_json(raw)
        if parsed is None:
            insert_proposal(db, obj["id"], "parse_error", raw[:500], 0.0,
                            False, None, raw, model_id)
            counts["parse_error"] += 1
        else:
            label = str(parsed.get("label", "unknown"))
            conf = float(parsed.get("confidence", 0.0) or 0.0)
            caption = str(parsed.get("caption", ""))[:500]
            is_novel = bool(parsed.get("is_novel", False))
            novel_name = parsed.get("novel_name") or None
            insert_proposal(db, obj["id"], label, caption, conf, is_novel,
                            novel_name, raw, model_id)
            counts["novel" if is_novel else ("unknown" if label == "unknown"
                                             else "ok")] += 1

        if i % 10 == 0 or i == len(objs):
            rate = i / max(1e-6, time.time() - t0)
            print(f"  proposed {i}/{len(objs)}  {rate:.2f} clips/s  {counts}")

    print(f"Done: {counts}")
    if counts["novel"]:
        print(f"  -> {counts['novel']} flagged as possibly novel classes; "
              "review with `list-pending` before accepting.")


def cmd_list_pending(db: DB, limit: Optional[int]) -> None:
    ensure_schema(db)
    q = ("SELECT vp.id, o.clip_name, vp.label, vp.confidence, vp.is_novel,"
        " vp.novel_name, vp.caption FROM vlm_proposals vp"
        " JOIN objects o ON o.id = vp.object_id"
        " WHERE vp.status='pending' ORDER BY vp.is_novel DESC, vp.confidence ASC")
    if limit:
        q += f" LIMIT {int(limit)}"
    rows = list(db.conn.execute(q))
    if not rows:
        print("No pending proposals.")
        return
    for r in rows:
        novel_tag = f" [NOVEL:{r['novel_name']}]" if r["is_novel"] else ""
        print(f"#{r['id']:>5}  {r['clip_name']:<40}  {r['label']:<14}"
              f" conf={r['confidence']:.2f}{novel_tag}\n"
              f"        \"{r['caption']}\"")
    print(f"\n{len(rows)} pending. accept with: python sky_vlm.py accept <id>")


def cmd_accept(db: DB, proposal_id: int, as_label: Optional[str]) -> None:
    ensure_schema(db)
    p = get_proposal(db, proposal_id)
    if p is None:
        print(f"No proposal #{proposal_id}"); return
    label = as_label or p["novel_name"] or p["label"]
    if not label or label in ("unknown", "parse_error"):
        print(f"Refusing to accept proposal #{proposal_id} as label "
              f"'{label}' — pass --as LABEL to override."); return
    if p["is_novel"] and label not in [r["label"] for r in db.taxonomy()]:
        db.add_label_class(label)
        print(f"  registered new taxonomy class: {label}")
    db.add_human_label(p["object_id"], label,
                       note=f"vlm-accepted ({p['model_name']}): {p['caption']}")
    db.conn.execute("UPDATE vlm_proposals SET status='accepted', reviewed_at=?"
                    " WHERE id=?", (utcnow(), proposal_id))
    db.conn.commit()
    print(f"Accepted #{proposal_id} -> label '{label}' on object {p['object_id']}.")


def cmd_reject(db: DB, proposal_id: int, note: Optional[str]) -> None:
    ensure_schema(db)
    p = get_proposal(db, proposal_id)
    if p is None:
        print(f"No proposal #{proposal_id}"); return
    db.conn.execute("UPDATE vlm_proposals SET status='rejected', reviewed_at=?"
                    " WHERE id=?", (utcnow(), proposal_id))
    db.conn.commit()
    print(f"Rejected #{proposal_id}." + (f" note: {note}" if note else ""))


def cmd_stats(db: DB) -> None:
    ensure_schema(db)
    rows = list(db.conn.execute(
        "SELECT status, COUNT(*) AS n FROM vlm_proposals GROUP BY status"))
    print("vlm_proposals by status:")
    for r in rows:
        print(f"  {r['status']:<10} {r['n']}")
    novel = db.conn.execute(
        "SELECT COUNT(*) AS n FROM vlm_proposals WHERE is_novel=1"
        " AND status='pending'").fetchone()["n"]
    print(f"  pending & flagged novel: {novel}")


# ============================================================================
# CLI
# ============================================================================

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="VLM auto-labeling proposal service")
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_prop = sub.add_parser("propose")
    p_prop.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    p_prop.add_argument("--limit", type=int, default=None)
    p_prop.add_argument("--force", action="store_true",
                        help="re-propose even for objects with a pending/"
                             "accepted proposal already")
    p_prop.add_argument("--attn-impl", default="sdpa",
                        choices=["sdpa", "eager", "flash_attention_2"])

    p_list = sub.add_parser("list-pending")
    p_list.add_argument("--limit", type=int, default=50)

    p_acc = sub.add_parser("accept")
    p_acc.add_argument("proposal_id", type=int)
    p_acc.add_argument("--as", dest="as_label", default=None)

    p_rej = sub.add_parser("reject")
    p_rej.add_argument("proposal_id", type=int)
    p_rej.add_argument("--note", default=None)

    sub.add_parser("stats")

    args = ap.parse_args(argv)
    db = DB(args.db)
    apply_config(db)
    try:
        if args.cmd == "propose":
            cmd_propose(db, args.model, args.limit, args.force, args.attn_impl)
        elif args.cmd == "list-pending":
            cmd_list_pending(db, args.limit)
        elif args.cmd == "accept":
            cmd_accept(db, args.proposal_id, args.as_label)
        elif args.cmd == "reject":
            cmd_reject(db, args.proposal_id, args.note)
        elif args.cmd == "stats":
            cmd_stats(db)
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
