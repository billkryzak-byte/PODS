#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sky_track_replay.py — run Sky Watch & Track detection/tracking on a recorded
video (no telescope, no mount motion). Useful for tuning thresholds against
real footage and for checking what the live tracker would have locked onto.

    python sky_track_replay.py VIDEO [--start S] [--seconds N] [--out annotated.mp4]
                               [--csv track.csv] [--every K] [--config cfg.json]

In replay the mount never moves, so a lock is an image-space track; after a
loss the engine re-arms and keeps watching.
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import sky_tracker as st  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video")
    ap.add_argument("--start", type=float, default=0.0, help="start offset, s")
    ap.add_argument("--seconds", type=float, default=0.0, help="duration, s (0 = to end)")
    ap.add_argument("--every", type=int, default=1, help="process every Kth frame")
    ap.add_argument("--out", help="annotated output video")
    ap.add_argument("--out-width", type=int, default=1280)
    ap.add_argument("--csv", help="per-frame CSV")
    ap.add_argument("--config", help="TrackerConfig JSON")
    a = ap.parse_args()

    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened():
        print(f"cannot open {a.video}")
        return 2
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if a.start > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(a.start * fps))
    cfg = st.TrackerConfig.load(Path(a.config)) if a.config else st.TrackerConfig()
    tnow = [0.0]
    eng = st.SkyTrackEngine(cfg, move_tracking=False, clock=lambda: tnow[0])
    eng.arm()

    writer = None
    if a.out:
        ow = a.out_width
        oh = int(H * ow / W) // 2 * 2
        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps / a.every, (ow, oh))
    cw = None
    if a.csv:
        cf = open(a.csv, "w", newline="")
        cw = csv.writer(cf)
        cw.writerow(["frame", "t_s", "state", "event", "track", "x", "y", "snr",
                     "rate_dps", "n_blobs"])

    n_max = int(a.seconds * fps) if a.seconds > 0 else None
    i = 0
    locks = []
    t_proc = 0.0
    n_proc = 0
    while True:
        ok, frame = cap.read()
        if not ok or (n_max is not None and i >= n_max):
            break
        if i % a.every == 0:
            t = a.start + i / fps
            tnow[0] = t + cfg.latency_s          # replay frames have no transport delay
            t0 = time.perf_counter()
            res = eng.process(frame, t + cfg.latency_s)
            t_proc += time.perf_counter() - t0
            n_proc += 1
            if res.event == "lock":
                locks.append([res.track_id, t, None, 0])
                print(f"  LOCK T{res.track_id:03d} at {t:7.2f}s  ({res.target_px[0]:.0f},{res.target_px[1]:.0f})")
            if res.state == st.TRACK and res.measured and locks:
                locks[-1][3] += 1
            if res.event == "lost":
                locks[-1][2] = t
                print(f"  LOST T{res.track_id:03d} at {t:7.2f}s  after {locks[-1][3]} measured frames")
                eng.arm()
            if cw:
                tp = res.target_px or (None, None)
                cw.writerow([i, f"{t:.3f}", res.state, res.event or "", res.track_id,
                             "" if tp[0] is None else f"{tp[0]:.2f}",
                             "" if tp[1] is None else f"{tp[1]:.2f}",
                             f"{res.snr:.2f}", f"{res.target_rate_dps:.4f}", len(res.blobs)])
            if writer:
                ann = st.draw_overlay(frame, res, extra=f"t={t:.2f}s")
                writer.write(cv2.resize(ann, (ow, oh), interpolation=cv2.INTER_AREA))
        i += 1
    if writer:
        writer.release()
    if cw:
        cf.close()
    print(f"{n_proc} frames processed, {1000 * t_proc / max(n_proc, 1):.1f} ms/frame "
          f"({W}x{H}); {len(locks)} lock(s)")
    for tid, t0, t1, n in locks:
        print(f"  T{tid:03d}: {t0:.2f}s -> {'end' if t1 is None else f'{t1:.2f}s'}, {n} measured frames")
    return 0


if __name__ == "__main__":
    sys.exit(main())
