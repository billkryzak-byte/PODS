#!/usr/bin/env python3
"""How much would a more sensitive in-track search have measured?

For every saved track today, take the frames where the live tracker did NOT
measure (it coasted), look in the clip around the logged prediction, and count
whether a candidate exists under different in-track detection settings. Then
do the same at random positions in the 3-minute live noise recording to get
the false-measurement rate for each setting.

    python tests/hold_eval.py
"""
from __future__ import annotations

import csv
import glob
import math
import sys
from pathlib import Path

import cv2
import numpy as np

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from engine import sky_tracker as st  # noqa: E402

RUNS = sorted(glob.glob(str(APP / "TrackRuns" / "run_2026-12-08_1[34]-*")))
NOISE = APP / "TrackRuns" / "noise_test" / "live_tele_180s.mp4"
R = 60.0                       # search radius, px
GATE = 0.03 * 1920             # pixel gate floor

SETTINGS = {
    "now   (k6, min6, snr>=7)": dict(k_sigma=6.0, min_contrast=6.0, snr=7.0),
    "A     (k5, min5, snr>=6)": dict(k_sigma=5.0, min_contrast=5.0, snr=6.0),
    "B     (k4.5,min4,snr>=5)": dict(k_sigma=4.5, min_contrast=4.0, snr=5.0),
    "C     (k4, min3.5,snr>=4.5)": dict(k_sigma=4.0, min_contrast=3.5, snr=4.5),
}


def cfg_for(s):
    cfg = st.TrackerConfig.load(APP / "sky_track_config.json")
    cfg.white_only = False
    cfg.k_sigma = s["k_sigma"]
    cfg.min_contrast = s["min_contrast"]
    return cfg


def near(frame, x, y, cfg, snr_min, gate=GATE):
    roi = (x - R, y - R, x + R, y + R)
    for bl in st.detect_white_blobs(frame, cfg, roi=roi):
        if bl.snr >= snr_min and math.hypot(bl.x - x, bl.y - y) <= gate:
            return True
    return False


def main():
    cfgs = {k: cfg_for(v) for k, v in SETTINGS.items()}
    miss = {k: 0 for k in SETTINGS}
    n_miss = 0
    per_track = []
    for run in RUNS:
        for p in sorted(glob.glob(run + "/T*.csv")):
            rows = list(csv.DictReader(open(p)))
            if len(rows) < 10:
                continue
            cap = cv2.VideoCapture(p.replace(".csv", ".mp4"))
            frames = []
            while True:
                ok, f = cap.read()
                if not ok:
                    break
                frames.append(f)
            off = len(frames) - len(rows)
            got = {k: 0 for k in SETTINGS}
            nm = 0
            for i, r in enumerate(rows):
                if r["state"] != "TRACK" or r["measured"] == "1" or not r["pred_x"]:
                    continue
                j = i + off
                if not (0 <= j < len(frames)):
                    continue
                x, y = float(r["pred_x"]), float(r["pred_y"])
                if not (0 < x < 1920 and 0 < y < 1080):
                    continue
                nm += 1
                for k, s in SETTINGS.items():
                    if near(frames[j], x, y, cfgs[k], s["snr"]):
                        got[k] += 1
            n_miss += nm
            for k in SETTINGS:
                miss[k] += got[k]
            per_track.append((Path(p).parent.name[-8:] + "/" + Path(p).stem[:4],
                              len(rows), nm, got))
    print(f"Coasted (unmeasured, prediction in frame) track frames: {n_miss}")
    for k in SETTINGS:
        print(f"  {k}: candidate found near prediction in {miss[k]:4d} "
              f"({100 * miss[k] / max(n_miss, 1):4.1f}%)")
    print("\nper track (rows, coasted, recovered by now/A/B/C):")
    for name, n, nm, got in per_track:
        print(f"  {name}: {n:4d} rows, {nm:3d} coasted -> " +
              "/".join(str(got[k]) for k in SETTINGS))

    # False-measurement rate on pure noise at random positions.
    cap = cv2.VideoCapture(str(NOISE))
    rng = np.random.default_rng(3)
    fa = {k: 0 for k in SETTINGS}
    n = 0
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        i += 1
        if i % 3:
            continue
        if 115 * 30 < i < 130 * 30:      # skip the real object at ~120.9 s
            continue
        for _ in range(3):
            x, y = rng.uniform(150, 1770), rng.uniform(150, 930)
            n += 1
            for k, s in SETTINGS.items():
                if near(f, x, y, cfgs[k], s["snr"]):
                    fa[k] += 1
    print(f"\nNoise: {n} random search windows in the 3-min live recording")
    for k in SETTINGS:
        print(f"  {k}: false measurement in {fa[k]:4d} ({100 * fa[k] / max(n, 1):5.2f}% of frames)")


if __name__ == "__main__":
    main()
