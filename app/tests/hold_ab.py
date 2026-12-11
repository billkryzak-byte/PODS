#!/usr/bin/env python3
"""A/B track holding: pre-hold engine (backup) vs current, watch+track replay
(mount still) on today's real-object clips, the 17 Nov reference and 3 min of
live noise. Reports locks, total tracked seconds, longest track, and noise.

    python tests/hold_ab.py
"""
from __future__ import annotations

import glob
import importlib.util
import sys
from pathlib import Path

import cv2

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from engine import sky_tracker as new  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "old_hold", APP / "_backup_2026-12-08" / "sky_tracker_pre_hold.py")
old = importlib.util.module_from_spec(spec)
sys.modules["old_hold"] = old
spec.loader.exec_module(old)

clips = []
for run in ("run_2026-12-08_13-25-25", "run_2026-12-08_14-48-22", "run_2026-12-08_14-49-34"):
    for p in sorted(glob.glob(str(APP / "TrackRuns" / run / "T*.mp4"))):
        clips.append((Path(p).parent.name[-8:] + "/" + Path(p).stem[:4], Path(p), 0, 0))
clips.append(("17 Nov", APP / "AutoCollect" / "downloads" / "DWARF3_TELE_2026-11-17-11-08-05-846.mp4", 160, 20))
NOISE = ("noise 3 min", APP / "TrackRuns" / "noise_test" / "live_tele_180s.mp4", 0, 0)


def run(mod, path, start, seconds):
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if start:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(start * fps))
    cfg = mod.TrackerConfig.load(APP / "sky_track_config.json")
    cfg.white_only = False
    tnow = [0.0]
    eng = mod.SkyTrackEngine(cfg, move_tracking=False, clock=lambda: tnow[0])
    eng.arm()
    n_max = int(seconds * fps) if seconds else None
    i, locks, cur = 0, [], None
    while True:
        ok, fr = cap.read()
        if not ok or (n_max and i >= n_max):
            break
        t = start + i / fps
        tnow[0] = t + cfg.latency_s
        res = eng.process(fr, t + cfg.latency_s)
        if res.event == "lock":
            cur = [t, t, 0]
            locks.append(cur)
        if cur is not None and res.state == mod.TRACK:
            cur[1] = t
            cur[2] += 1 if res.measured else 0
        if res.event == "lost":
            cur = None
            eng.arm()
        i += 1
    return locks


def summary(locks):
    tot = sum(b - a for a, b, _ in locks)
    longest = max((b - a for a, b, _ in locks), default=0.0)
    meas = sum(m for _, _, m in locks)
    return len(locks), tot, longest, meas


if __name__ == "__main__":
    T = {"old": [0, 0.0, 0], "new": [0, 0.0, 0]}
    print(f"{'clip':16s} {'old: locks/tracked s/longest/meas':36s} new")
    for name, p, s0, sec in clips + [NOISE]:
        line = f"{name:16s}"
        for lab, mod in (("old", old), ("new", new)):
            n, tot, lg, meas = summary(run(mod, p, s0, sec))
            line += f"  {n:2d} / {tot:5.1f}s / {lg:5.1f}s / {meas:4d}        "
            if name != NOISE[0]:
                T[lab][0] += n
                T[lab][1] += tot
                T[lab][2] += meas
        print(line)
        sys.stdout.flush()
    for lab in T:
        print(f"TOTAL real clips {lab}: {T[lab][0]} locks, {T[lab][1]:.1f}s tracked, {T[lab][2]} measured frames")
