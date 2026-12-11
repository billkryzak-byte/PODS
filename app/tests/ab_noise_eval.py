#!/usr/bin/env python3
"""A/B the Sky Track detector/confirmation against recorded footage.

    python tests/ab_noise_eval.py

Runs the backed-up pre-noise-fix engine (old) and the current engine (new) in
watch-only replay (mount never moves) on: the 3-minute raw live TELE recording
(false-lock rate), the 8 Dec real-object clips T004/T007 (must still lock),
the 8 Dec noise-lock clips, and the 17 Nov reference object.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cv2

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from engine import sky_tracker as new  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "old_st", APP / "_backup_2026-12-08" / "sky_tracker_pre_noisefix.py")
old = importlib.util.module_from_spec(spec)
sys.modules["old_st"] = old
spec.loader.exec_module(old)

RUN = APP / "TrackRuns" / "run_2026-12-08_12-35-07"
CASES = [
    ("live 3 min (noise)", APP / "TrackRuns" / "noise_test" / "live_tele_180s.mp4", 0, 0),
    ("T007 real", RUN / "T007_12-43-48.mp4", 0, 0),
    ("T004 real", RUN / "T004_12-40-30.mp4", 0, 0),
] + [(f"{p.stem[:4]} noise-lock", p, 0, 0) for p in sorted(RUN.glob("T00[1235689]_*.mp4"))] + [
    ("17 Nov object", APP / "AutoCollect" / "downloads" / "DWARF3_TELE_2026-11-17-11-08-05-846.mp4", 160, 20),
]


def run(mod, path, start, seconds, white):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    cfg = mod.TrackerConfig.load(APP / "sky_track_config.json")
    cfg.white_only = white
    tnow = [0.0]
    eng = mod.SkyTrackEngine(cfg, move_tracking=False, clock=lambda: tnow[0])
    eng.arm()
    n_max = int(seconds * fps) if seconds else None
    i, locks, cands = 0, [], 0
    while True:
        ok, fr = cap.read()
        if not ok or (n_max and i >= n_max):
            break
        t = start + i / fps
        tnow[0] = t + cfg.latency_s
        res = eng.process(fr, t + cfg.latency_s)
        if res.state == mod.WATCH:
            cands += len(res.blobs)
        if res.event == "lock":
            locks.append([t, 0])
        if res.state == mod.TRACK and res.measured and locks:
            locks[-1][1] += 1
        if res.event == "lost":
            eng.arm()
        i += 1
    return i, fps, locks, cands


def fmt(locks):
    return ", ".join(f"{t:.1f}s/{n}m" for t, n in locks[:6]) + (" …" if len(locks) > 6 else "")


if __name__ == "__main__":
    for white in (False, True):
        print(f"\n===== White only {'ON' if white else 'OFF'} =====")
        for name, path, start, secs in CASES:
            if not path.exists():
                print(f"{name:20s} missing: {path}")
                continue
            for lab, mod in (("old", old), ("new", new)):
                n, fps, locks, c = run(mod, path, start, secs, white)
                mins = n / fps / 60
                print(f"{name:20s} {lab}: {len(locks):2d} lock(s) in {n / fps:5.1f}s "
                      f"({len(locks) / mins:5.1f}/min), cand/frame {c / max(n, 1):4.1f}  [{fmt(locks)}]")
            sys.stdout.flush()
