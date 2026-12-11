#!/usr/bin/env python3
"""Camera-free checks for engine.sky_tracker.

Run from app/:   python -m unittest tests.test_sky_tracker -v

The closed-loop test simulates the Dwarf: a white object crossing a synthetic
blue sky, a mount that follows commanded joystick rates with a response lag,
and a video feed delayed by RTSP latency. It checks that the engine locks on
and then keeps the object near the centre — software behaviour only, not a
statement about field performance.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from engine import sky_tracker as st  # noqa: E402

W, H = 960, 540
# Pass limit after a 5 s settle: object within 1/8 of the half-width of centre.
# Simulated results when written (8 Dec 2026): slow 0.54 deg/s mean 17 / max 22 px,
# 90 deg rotated camera mean 31 / max 42 px, fast 1.14 deg/s max 16 px,
# 0.9 s video latency max 18 px — no lock losses. Simulation only.
MAX_OFF_PX = 60.0


def sky(rng, clouds=False):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    b = 215 + 15 * yy / H
    g = 150 + 25 * yy / H
    r = 95 + 30 * yy / H
    img = np.dstack([b, g, r])
    if clouds:
        blob = np.exp(-(((xx - 250) / 120) ** 2 + ((yy - 380) / 70) ** 2)) * 90
        img += blob[..., None]
    img += rng.normal(0, 2.0, img.shape).astype(np.float32)
    return img


def draw_dot(img, x, y, amp=60.0, sd=1.2):
    x0, x1 = int(max(0, x - 6)), int(min(W, x + 7))
    y0, y1 = int(max(0, y - 6)), int(min(H, y + 7))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    g = np.exp(-((xx - x) ** 2 + (yy - y) ** 2) / (2 * sd * sd)) * amp
    for ch, k in ((0, 0.25), (1, 0.7), (2, 1.0)):     # white over blue: R rises most
        img[y0:y1, x0:x1, ch] += g * k


def to_u8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


class DetectorTests(unittest.TestCase):
    def test_finds_small_white_dot_and_ignores_cloud(self):
        rng = np.random.default_rng(1)
        cfg = st.TrackerConfig(analysis_max_width=W, ref_width=W)
        img = sky(rng, clouds=True)
        draw_dot(img, 700.0, 200.0)
        blobs = st.detect_white_blobs(to_u8(img), cfg)
        self.assertTrue(blobs, "dot not detected")
        self.assertLess(math.hypot(blobs[0].x - 700, blobs[0].y - 200), 1.0)
        self.assertLessEqual(len(blobs), 2, f"too many false blobs: {blobs}")

    def test_white_object_under_warm_wb(self):
        # 2800 K white balance on daylight: everything shifts strongly blue,
        # the object included — it must still pass the white-only filter.
        rng = np.random.default_rng(5)
        cfg = st.TrackerConfig(analysis_max_width=W, ref_width=W)
        img = sky(rng)
        img[..., 0] = np.clip(img[..., 0] * 1.15, 0, 255)   # B up
        img[..., 2] *= 0.55                                  # R down
        x0, y0 = 600, 250
        yy, xx = np.mgrid[y0 - 6:y0 + 7, x0 - 6:x0 + 7].astype(np.float32)
        g = np.exp(-((xx - x0) ** 2 + (yy - y0) ** 2) / (2 * 1.4 ** 2))
        # a white object under the same cast: (B, G, R) = (255, 200, 140)
        for ch, v in ((0, 255.0), (1, 200.0), (2, 140.0)):
            patch = img[y0 - 6:y0 + 7, x0 - 6:x0 + 7, ch]
            img[y0 - 6:y0 + 7, x0 - 6:x0 + 7, ch] = patch * (1 - g) + v * g
        blobs = st.detect_white_blobs(to_u8(img), cfg)
        self.assertTrue(blobs and math.hypot(blobs[0].x - x0, blobs[0].y - y0) < 1.5, blobs)

    def test_blank_sky_is_quiet(self):
        rng = np.random.default_rng(2)
        cfg = st.TrackerConfig(analysis_max_width=W, ref_width=W)
        self.assertEqual(st.detect_white_blobs(to_u8(sky(rng)), cfg), [])

    def test_static_dot_never_confirms(self):
        rng = np.random.default_rng(3)
        cfg = st.TrackerConfig(analysis_max_width=W, ref_width=W)
        clock = [0.0]
        eng = st.SkyTrackEngine(cfg, clock=lambda: clock[0], move_tracking=False)
        eng.arm()
        for i in range(60):
            clock[0] = i / 30
            img = sky(rng)
            draw_dot(img, 400, 300)           # hot pixel / dust: never moves
            r = eng.process(to_u8(img), clock[0])
            self.assertEqual(r.state, st.WATCH)


class ClosedLoopTests(unittest.TestCase):
    def run_loop(self, rate=(0.5, 0.2), latency=0.5, mount_tau=0.25, seconds=12.0,
                 S=None, start_px=(80.0, 400.0), lag_frames=None, vanish_t=None,
                 noise_blobs=0, want_events=False, cfg_kw=None):
        """Object moves at `rate` deg/s (mount right/up axes). Returns per-frame
        (t, state, offset_px) after lock."""
        rng = np.random.default_rng(7)
        fps = 30.0
        cfg = st.TrackerConfig(analysis_max_width=W, ref_width=W, hfov_deg=2.93,
                               latency_s=latency, mount_lag_s=mount_tau, S=S,
                               **(cfg_kw or {}))
        Sm = cfg.S_matrix(W)
        A = -np.linalg.inv(Sm)
        c = np.array([W / 2, H / 2])
        clock = [0.0]
        eng = st.SkyTrackEngine(cfg, clock=lambda: clock[0])
        eng.arm()
        # truth: object position in mount degrees, mount actual position
        obj0 = A @ (np.array(start_px) - c)
        mount = np.zeros(2)
        cmd_rate = np.zeros(2)
        act_rate = np.zeros(2)
        hist = []                       # (t, mount_pos) for delayed rendering
        out = []
        locked = False
        dt = 1 / fps
        for i in range(int(seconds * fps)):
            t = i * dt
            clock[0] = t
            # mount dynamics: first-order lag towards the commanded rate
            act_rate += (cmd_rate - act_rate) * min(1.0, dt / mount_tau)
            mount = mount + act_rate * dt
            hist.append((t, mount.copy()))
            # render the frame captured `latency` ago
            tc = t - latency
            if tc < 0:
                continue
            mc = next(m for (th, m) in reversed(hist) if th <= tc + 1e-9)
            obj = obj0 + np.array(rate) * tc
            px = c - Sm @ (obj - mc)
            img = sky(rng)
            if vanish_t is None or t < vanish_t:
                draw_dot(img, px[0], px[1])
            for _ in range(noise_blobs):           # faint compression-like blotches
                draw_dot(img, rng.uniform(20, W - 20), rng.uniform(20, H - 20),
                         amp=14.0, sd=1.0)
            res = eng.process(to_u8(img), t)
            if res.command is not None:
                if res.command.kind == "rate":
                    cmd_rate = np.array([res.command.rate_r, res.command.rate_u])
                else:
                    cmd_rate = np.zeros(2)
            if res.event == "lock":
                locked = True
            if locked:
                out.append((t, res.state, float(np.hypot(*(px - c)))))
            if want_events and res.event == "lost":
                return out, t, eng.end_reason, mount.copy()
            if want_events and res.state == st.LOST:
                break
        if want_events:
            return out, None, eng.end_reason, mount.copy()
        return out

    def test_locks_and_centres_moving_object(self):
        out = self.run_loop()
        self.assertTrue(out, "never locked")
        self.assertLess(out[0][0], 2.0, "lock took too long")
        tail = [o for o in out if o[0] > out[0][0] + 5.0]
        self.assertTrue(all(o[1] == st.TRACK for o in tail), "lost lock")
        worst = max(o[2] for o in tail)
        self.assertLess(worst, MAX_OFF_PX, f"object drifted {worst:.0f}px from centre")

    def test_rotated_calibration(self):
        # image rotated 90° relative to the mount axes (e.g. camera roll)
        ppd = W / 2.93
        S = [[0.0, -ppd], [-ppd, 0.0]]
        out = self.run_loop(S=S)
        tail = [o for o in out if o[0] > out[0][0] + 5.0]
        self.assertTrue(tail and all(o[1] == st.TRACK for o in tail))
        self.assertLess(max(o[2] for o in tail), MAX_OFF_PX)

    def test_fast_object(self):
        # 1.14 deg/s for 12 s nears the travel limit (10 deg until 8 Dec, now 20);
        # widen it here so the test measures tracking, not the limit.
        out = self.run_loop(rate=(1.1, -0.3), start_px=(60.0, 200.0),
                            cfg_kw={"max_excursion_deg": 30.0})
        tail = [o for o in out if o[0] > out[0][0] + 5.0]
        self.assertTrue(tail and all(o[1] == st.TRACK for o in tail))
        self.assertLess(max(o[2] for o in tail), MAX_OFF_PX)


class SunGuardTests(unittest.TestCase):
    def test_find_sun(self):
        rng = np.random.default_rng(6)
        img = sky(rng)
        yy, xx = np.mgrid[0:H, 0:W]
        rad = np.sqrt((xx - 800.0) ** 2 + (yy - 450.0) ** 2)
        # glare falling off over ~10 deg, like the real WIDE Sun (9 Dec 2026)
        glow = np.clip(1.0 - (rad - 30) / 240.0, 0, 1)[..., None] ** 0.5
        img[:] = img * (1 - glow) + 255.0 * glow                     # saturated core r<30
        sun = st.find_sun(to_u8(img), hfov_deg=45.0)
        self.assertIsNotNone(sun)
        dx, dy, dist = sun
        self.assertAlmostEqual(dx, (800 - 480) * 45.0 / 960, delta=0.5)
        self.assertAlmostEqual(dy, (450 - 270) * 45.0 / 960, delta=0.5)
        self.assertIsNone(st.find_sun(to_u8(sky(rng))))

    def test_find_sun_warm_white_balance(self):
        # Astro mode at 2800 K: blue saturates across the sky, red clips at ~220.
        rng = np.random.default_rng(8)
        img = sky(rng)
        img[..., 0] = 255.0
        yy, xx = np.mgrid[0:H, 0:W]
        rad = np.sqrt((xx - 300.0) ** 2 + (yy - 150.0) ** 2)
        glow = np.clip(1.0 - (rad - 35) / 240.0, 0, 1)[..., None] ** 0.5
        img[:] = img * (1 - glow) + np.array([255.0, 255.0, 220.0]) * glow
        sun = st.find_sun(to_u8(img), hfov_deg=45.0)
        self.assertIsNotNone(sun, "Sun missed under warm white balance")
        self.assertAlmostEqual(sun[0], (300 - 480) * 45.0 / 960, delta=0.5)


    def test_pale_sky_is_not_the_sun(self):
        # 8 Dec 2026: pale sky above the roof read B,G >= 240, R ~190 with no
        # Sun in view and disarmed WATCH as "Sun too close".
        rng = np.random.default_rng(9)
        img = sky(rng)
        img[300:400, 350:650] = (255.0, 245.0, 190.0)
        self.assertIsNone(st.find_sun(to_u8(img), hfov_deg=45.0))

    def test_sunlit_wall_is_not_the_sun(self):
        # 9 Dec 2026: with the aim low over the houses a clipped white wall
        # was taken for the Sun ("Sun 5 deg from aim") and arming was refused.
        rng = np.random.default_rng(10)
        img = sky(rng)
        img[260:, :] = (40.0, 50.0, 60.0)                 # roofs / trees below
        img[200:260, 420:520] = (255.0, 255.0, 255.0)     # sunlit white wall, clipped
        img[180:200, 400:540] = (60.0, 60.0, 70.0)        # roof edge above it
        self.assertIsNone(st.find_sun(to_u8(img), hfov_deg=45.0))

class TrackQualityTests(unittest.TestCase):
    def test_vanished_target_with_noise_ends_quickly(self):
        # Reproduces the 8 Dec 2026 live failure: target vanished after lock,
        # faint blotches kept the track alive and the mount wandered 26 deg.
        loop = ClosedLoopTests()
        out, t_lost, reason, mount = loop.run_loop(vanish_t=1.6, noise_blobs=25,
                                                   seconds=10.0, want_events=True)
        self.assertTrue(out, "never locked")
        self.assertIsNotNone(t_lost, "dead track never ended")
        self.assertLess(t_lost - 1.6, 2.5, f"took {t_lost - 1.6:.1f}s to give up ({reason})")
        self.assertLess(float(np.hypot(*mount)), 3.0, f"mount wandered {mount}")

    def test_noise_does_not_break_a_real_track(self):
        out = ClosedLoopTests().run_loop(noise_blobs=25)
        tail = [o for o in out if o[0] > out[0][0] + 5.0]
        self.assertTrue(tail and all(o[1] == st.TRACK for o in tail), "lost a real target")
        self.assertLess(max(o[2] for o in tail), MAX_OFF_PX)


    def test_travel_limit_ends_track(self):
        out, t_lost, reason, mount = ClosedLoopTests().run_loop(
            rate=(1.1, -0.3), start_px=(60.0, 200.0), seconds=14.0, want_events=True,
            cfg_kw={"max_excursion_deg": 10.0})
        self.assertEqual(reason, "travel limit")
        self.assertLess(float(np.hypot(*mount)), 11.5)


class CalibrationMathTests(unittest.TestCase):
    def test_solve_S_and_shift(self):
        rng = np.random.default_rng(4)
        base = sky(rng, clouds=True)
        for k in range(30):
            draw_dot(base, rng.uniform(50, W - 50), rng.uniform(50, H - 50), amp=40, sd=3)
        ref = to_u8(base)
        shifted = np.roll(ref, (7, -23), axis=(0, 1))
        dx, dy, resp = st.image_shift(ref, shifted)
        self.assertAlmostEqual(dx, -23, delta=1.0)
        self.assertAlmostEqual(dy, 7, delta=1.0)
        S = st.solve_S((-100.0, 2.0), (1.0, 120.0), 0.5, 0.5)
        self.assertEqual(S, [[-200.0, 2.0], [4.0, 240.0]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
