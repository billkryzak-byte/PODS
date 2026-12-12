#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
sky_track_panel.py — SKY TRACK card for PODS Main: watch the TELE field for a
small white object, lock on when one is confirmed moving, steer the Dwarf to
keep it centred, record it, then return to the watch spot and re-arm.

The detection/tracking/servo logic lives in engine.sky_tracker (GUI-free,
tested offline). This module is only the glue to PodsMainApp:

  frames   tele_pane.on_frame is chained (the previous callback still runs) and
           the newest frame goes to a private worker thread; older frames are
           dropped so the tracker always works on the freshest image.
  mount    commands go through app.client.send (thread-safe) and are mirrored
           into dcnt's dead reckoning with app._motion_set/_motion_clear, so
           the heading/slant readout, software stops and the return GOTO stay
           consistent with what the tracker did.
  overlay  rendered into tele_pane.overlay_frame (OverlayVideoPane shows it
           while detection_on is set).
  capture  on lock: local clip (with ~1 s pre-roll) + per-frame CSV under
           app/TrackRuns/, and the Dwarf's own 4K recording (optional,
           default on); both stop on loss.
  return   on loss: stop, slew back to the mechanical position the watch was
           armed at (dcnt._goto_run, open-loop dead reckoning), settle, re-arm.

Safety: the tracker never commands faster than TrackerConfig.max_slew_dps,
stops before a software stop, and STOP ALL /
the joystick ■ disarm it. "Move mount" can be unticked to run detection and
tracking on the image only (no motor commands) for a dry run.
"""

from __future__ import annotations

import csv
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import tkinter as tk

import cv2

import dcnt
import pods_theme as pt
from engine import sky_tracker as st
from engine import sun_ephem

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "sky_track_config.json"
RUNS_DIR = APP_DIR / "TrackRuns"

PREROLL_S = 1.0
SETTLE_AFTER_RETURN_S = 2.0
SENSITIVITY = [("High", 4.5), ("Normal", 6.0), ("Low", 8.0)]

# Calibration move: small, slow, and reversed afterwards. 0.04 is the
# slowest throttle dcnt's analog stick uses (JS_STICK_MIN_VEC), so the
# firmware is known to honour it; 0.04 × 30°/s × 0.5 s ≈ 0.6° ≈ 20 % of TELE.
CAL_VECTOR = 0.04
CAL_MOVE_S = 0.5
CAL_SETTLE_S = 1.5
CAL_ONSET_PX = 3.0
# Slow-speed check: does the firmware honour the tiny throttles slow objects
# need (0.14–0.3°/s ≈ vector 0.005–0.01)? Each is run for SLOW_MOVE_S right,
# measured against the tree/cloud, then reversed.
SLOW_VECTORS = (0.005, 0.01, 0.02)

# Sun guard — the Sun's position is taken from the WIDE feed (saturated disc).
# The Sun may be anywhere in WIDE; only the TELE field (2.93° × 1.65°, corners
# ~1.7° from centre) must never see it. The margin beyond that covers the
# approximate WIDE plate scale, any TELE/WIDE boresight offset and servo lag.
SUN_STOP_DEG = 4.0       # (5.0 until 12 Dec 2026, lowered at the operator's request) TELE aim this close to the Sun → stop + end track / disarm
SUN_KEEPOUT_DEG = 6.0    # (8.0 until 12 Dec 2026) inside this: no motion towards the Sun, and no arming
SUN_SAFE_DEG = 15.0      # when the guard trips inside SUN_STOP_DEG, slew the aim
                         # directly away from the Sun until it is this far (or
                         # out of the WIDE frame), then stop and disarm
SUN_GUARD_ON = True      # Safety Management switch (PODS Main). Off = the Sun is
                         # still found and drawn in WIDE, but nothing acts on it.
SUN_ESCAPE_VECTOR = 0.25 # joystick throttle for that move (~6°/s on the sky)
SUN_ESCAPE_MAX_S = 10.0  # give up (stop) if it has not got clear by then
SUN_CHECK_S = 0.5        # how often a WIDE frame is checked
# Automatic moves (return to the watch spot, GOTO, HOME, ZENITH, AUTOCAL). On
# 12 Dec 2026 a return slewed the TELE straight across the Sun: it ran at
# vector 0.6 (~18 deg/s) and the Sun was only looked for twice a second, inside
# SUN_STOP_DEG. Now: capped speed, a check every 0.1 s, and a stop this far out.
# At 0.2 (~6 deg/s) the ~0.8 s from Sun-in-frame to mount-stopped is ~5 deg.
SUN_AUTO_STOP_DEG = 10.0
SUN_AUTO_VECTOR = 0.2
SUN_FAST_CHECK_S = 0.1
SUN_STALE_S = 3.0        # WIDE older than this = Sun position unknown
# WIDE auto-exposure check (12 Dec 2026). The Dwarf reports the WIDE camera's
# live auto-exposure index over its read-only HTTP port. Measured that morning:
# the real Sun in the WIDE view pins it at index 0, gain 0 (the minimum); a
# sunlit white fence that find_sun had taken for the Sun settled at index 6,
# gain 2. So a bright patch is not the Sun while the camera is exposing above
# SUN_EXP_MAX. Anything unknown counts as "could be the Sun".
SUN_EXP_MAX = 2          # exposure index above this = not the Sun
SUN_EXP_STALE_S = 3.0    # reading older than this = unknown
SUN_EXP_SETTLE_S = 3.0   # index fell fast this recently = still adjusting, unknown
SUN_EXP_FALL = 9         # "fell fast" = down by this much within SUN_EXP_SETTLE_S.
                         # The index wanders by 3-6 on a steady scene (12, 15, 12 on
                         # a house wall, 12 Dec 2026); counting every dip as a fall
                         # switched the check off and the rings flickered back on.
                         # Swinging onto the real Sun it fell 27 -> 9 -> 0 in 2 s.
SUN_EXP_PORT = 8082


def exposure_rules_out_sun(exp, mode, age_s: float, since_drop_s: float) -> bool:
    """True only when the WIDE camera is known to be on auto exposure, the
    reading is fresh, it has not just been falling, and it is above the level
    the real Sun forces. Every other case returns False (treat as the Sun)."""
    if exp is None or mode != 0:
        return False
    if age_s > SUN_EXP_STALE_S or since_drop_s < SUN_EXP_SETTLE_S:
        return False
    return exp > SUN_EXP_MAX


# Pointing check (12 Dec 2026). With the site's latitude/longitude PODS knows
# where the Sun is in the sky. The mount's dead-reckoned heading is anchored
# each time the Sun is seen unmistakably (minimum exposure and a big clipped
# core: the real Sun's bloom measured 31-48 px inscribed radius and 1.5-7 % of
# the frame; walls that got through the image tests were <= 12 px). After
# that, a bright patch far from where the Sun must be is not the Sun, and
# automatic moves are routed around the Sun's known position.
SUN_ANCHOR_RIN_PX = 25.0     # inscribed radius of the clipped core, at 480 px
SUN_ANCHOR_AREA = 0.01       # ...and its share of the frame
SUN_ANCHOR_MAX_AGE_S = 3 * 3600.0
SUN_ANCHOR_STILL_S = 1.0     # mount must have stood still this long before a fix
SUN_POINTING_TOL_DEG = 20.0  # patch further than this from the Sun's position = not the Sun
SUN_BELOW_HORIZON_DEG = -3.0 # Sun lower than this: nothing in view can be the Sun
SUN_PATH_CLEAR_DEG = 14.0    # planned moves stay this far from the Sun's position


SUN_LIMITS = {"stop": (2.0, 20.0), "keepout": (2.0, 30.0), "safe": (5.0, 40.0)}


def set_sun_limits(stop: float, keepout: float, safe: float) -> "str | None":
    """Set the three Sun distances (degrees). Returns an error string, or None
    when applied. Order must hold: stop < no-arming < safe distance."""
    global SUN_STOP_DEG, SUN_KEEPOUT_DEG, SUN_SAFE_DEG
    for name, v in (("stop", stop), ("keepout", keepout), ("safe", safe)):
        lo, hi = SUN_LIMITS[name]
        if not lo <= v <= hi:
            return f"{name} {v:g}° is outside {lo:g}-{hi:g}°"
    if not stop < keepout < safe:
        return "must be: move-away < no-arming < safe distance"
    SUN_STOP_DEG, SUN_KEEPOUT_DEG, SUN_SAFE_DEG = float(stop), float(keepout), float(safe)
    return None


def set_sun_guard(on: bool) -> None:
    global SUN_GUARD_ON
    SUN_GUARD_ON = bool(on)


SLOW_MOVE_S = 2.5
SLEW_SETTLE_S = 1.5      # after a manual slew ends, wait this long, then re-arm


class SkyTrackController:
    def __init__(self, app):
        self.app = app
        self.cfg = st.TrackerConfig.load(CONFIG_PATH)
        self.engine = st.SkyTrackEngine(self.cfg, get_slant=self._slant)
        self.armed = False
        self._q: "queue.Queue" = queue.Queue(maxsize=1)
        self._thread = None
        self._stop_evt = threading.Event()
        self._prev_on_frame = None
        self._hooked_pane = None
        self._watch_mech = None
        self._returning = False
        self._calibrating = False
        self._cal_cancel = threading.Event()
        self._status = {"state": "IDLE", "line2": "", "line3": "", "event": ""}
        self._status_lock = threading.Lock()
        self._preroll: deque = deque()
        self._writer = None
        self._csv = None
        self._csv_f = None
        self._clip_path = None
        self._run_dir = None
        self._rec_auto = False
        self._fps_est = 15.0
        self._last_t = None
        self.locks = 0
        self._sun = None              # (dx_deg, dy_deg, dist_deg) in WIDE, or None
        self.sun_seen = None          # same, but also set while the guard is off
        self.site = None              # (lat, lon) or None — set from Safety Management
        self._anchor = None           # (az_off, alt_off, monotonic t): true aim = dead reckoning + this
        self.sun_veto_why = ""
        self._sighting = None         # last unmistakable Sun: (dx, dy, monotonic t)
        self._moved_t = -1e9          # when the mount was last seen moving
        self._suncal_busy = False
        self.suncal_result = None
        self._auto_active = False     # an automatic move is running
        self._auto_tripped = False    # ...and the Sun guard stopped it
        self._auto_hooked = False     # WIDE was hooked just for that move
        self._auto_warned = False
        threading.Thread(target=self._auto_guard_loop, daemon=True).start()
        self.sun_vetoed = None        # WIDE exposure index that ruled a bright patch out
        self._wexp = (None, None, -1e9)   # WIDE (exposure index, mode, time read)
        self._wexp_drop_t = -1e9          # when the index last fell fast
        self._wexp_hist = deque()         # (time, index) over the last few seconds
        self._wexp_thread = None
        self._wexp_ip = ""
        self._wexp_logged = None
        self._sun_t = 0.0             # when WIDE was last checked
        self._wide_prev = None
        self._wide_hooked = None
        self._wide_last_check = 0.0
        # Manual slew while armed PAUSES the watch (operator request 9 Dec
        # 2026) and re-arms at the new spot once the slew has ended and the
        # mount has settled. Set from the GUI / gamepad thread.
        self._paused = False
        self._manual_active = False
        # Aircraft mode (aircraft_panel.py) sets this False: after a track
        # ends, stay put and re-arm instead of returning to the watch spot.
        self.return_after_track = True
        self.on_manual_slew = None    # called (no args) when the operator slews
        self._escaping = False
        self._manual_t = 0.0

    # ══════════════════════════════════════════════════════════════════
    # UI
    # ══════════════════════════════════════════════════════════════════
    def build_card(self, parent) -> None:
        app = self.app
        card = tk.Frame(parent, bg=pt.PANEL, highlightthickness=1,
                        highlightbackground=pt.CARD_BORDER)
        card.pack(fill='x', padx=6, pady=(0, 8))
        tk.Label(card, text="SKY TRACK  ·  watch & follow (TELE)", font=pt.FM, fg=pt.CYAN,
                 bg=pt.PANEL, anchor='w').pack(fill='x', padx=10, pady=(8, 4))

        brow = tk.Frame(card, bg=pt.PANEL); brow.pack(fill='x', padx=10, pady=(0, 4))
        self._arm_btn = tk.Button(
            brow, text="◎ ARM WATCH", font=pt.F_HUD_BTN, fg='black', bg=pt.GREEN,
            activebackground=pt.GREEN, relief='flat', bd=0, padx=4, pady=3,
            cursor='hand2', command=self.toggle)
        self._arm_btn.pack(side='left', fill='x', expand=True, padx=(0, 3))
        self._cal_btn = tk.Button(
            brow, text="⌖ CALIBRATE", font=pt.F_ACTION_SM, fg=pt.TXTBR, bg=pt.BTNBG,
            activebackground=dcnt.ACCENT, relief='flat', bd=0, padx=6, pady=6,
            cursor='hand2', command=self.calibrate)
        self._cal_btn.pack(side='left', padx=3)
        tk.Button(brow, text="📁", font=pt.F_ACTION_SM, fg=pt.TXTBR, bg=pt.BTNBG,
                  activebackground=dcnt.ACCENT, relief='flat', bd=0, padx=6, pady=6,
                  cursor='hand2', command=self._open_runs).pack(side='left', padx=(3, 0))

        self._state_var = tk.StringVar(value="IDLE")
        self._state_lbl = tk.Label(card, textvariable=self._state_var, font=pt.F_CARD_VALUE,
                                   fg=pt.TXT, bg=pt.PANEL, anchor='w')
        self._state_lbl.pack(fill='x', padx=10)
        self._line2 = tk.StringVar(value="")
        self._line3 = tk.StringVar(value="")
        for v in (self._line2, self._line3):
            tk.Label(card, textvariable=v, font=pt.FS, fg=pt.TXTBR, bg=pt.PANEL,
                     anchor='w').pack(fill='x', padx=10)

        opt = tk.Frame(card, bg=pt.PANEL); opt.pack(fill='x', padx=10, pady=(6, 0))
        self.move_var = tk.BooleanVar(value=True)
        self.rec_var = tk.BooleanVar(value=True)
        self.white_var = tk.BooleanVar(value=self.cfg.white_only)
        for txt, var in (("Move mount", self.move_var),
                         ("Dwarf 4K rec on lock", self.rec_var),
                         ("White only", self.white_var)):
            tk.Checkbutton(opt, text=txt, variable=var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                           selectcolor=dcnt.ACCENT, activebackground=pt.PANEL,
                           activeforeground=pt.TXTBR, bd=0, highlightthickness=0).pack(
                side='left', padx=(0, 8))
        self.white_var.trace_add('write', lambda *_: self._set_white_only(bool(self.white_var.get())))

        srow = tk.Frame(card, bg=pt.PANEL); srow.pack(fill='x', padx=10, pady=(4, 0))
        tk.Label(srow, text="Sensitivity", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left')
        idx = min(range(len(SENSITIVITY)), key=lambda i: abs(SENSITIVITY[i][1] - self.cfg.k_sigma))
        self.sens_var = tk.IntVar(value=idx)
        self._sens_lbl = tk.Label(srow, text=SENSITIVITY[idx][0], font=pt.FS, fg=pt.TXTBR,
                                  bg=pt.PANEL, width=7, anchor='e')
        tk.Scale(srow, from_=0, to=len(SENSITIVITY) - 1, orient='horizontal',
                 variable=self.sens_var, showvalue=False, length=140, bg=pt.PANEL, fg=pt.TXT,
                 troughcolor='#050810', highlightthickness=0, bd=0, sliderrelief='flat',
                 activebackground=pt.CYAN, command=self._on_sens).pack(
            side='left', padx=6, fill='x', expand=True)
        self._sens_lbl.pack(side='left')

        self._cal_var = tk.StringVar(value=self._cal_text())
        tk.Label(card, textvariable=self._cal_var, font=pt.FS, fg='#475569', bg=pt.PANEL,
                 anchor='w', wraplength=430, justify='left').pack(fill='x', padx=10, pady=(4, 8))

        app.root.after(250, self._ui_tick)

    def _cal_text(self) -> str:
        if self.cfg.calibrated:
            return (f"Calibrated: {self.engine.deg_per_px(self.cfg.ref_width) * 3600:.1f}\"/px, "
                    f"latency {self.cfg.latency_s:.2f}s. Re-run CALIBRATE if the image tracks "
                    f"the wrong way.")
        return ("Not calibrated: assumes image-right = mount-right and a 2.93° TELE field. "
                "Point at clouds or a landmark and press CALIBRATE before relying on it.")

    def _on_sens(self, _v=None) -> None:
        name, k = SENSITIVITY[int(self.sens_var.get())]
        self.cfg.k_sigma = k
        self._sens_lbl.configure(text=name)

    def _open_runs(self) -> None:
        RUNS_DIR.mkdir(exist_ok=True)
        try:
            os.startfile(str(RUNS_DIR))          # type: ignore[attr-defined]
        except AttributeError:
            subprocess.Popen(["xdg-open", str(RUNS_DIR)])

    def _set_status(self, **kw) -> None:
        with self._status_lock:
            self._status.update(kw)

    def _ui_tick(self) -> None:
        app = self.app
        with self._status_lock:
            s = dict(self._status)
        self._state_var.set(s["state"])
        self._line2.set(s["line2"])
        self._line3.set(s["line3"])
        col = {"WATCH": pt.CYAN, "TRACK": pt.GREEN, "LOST": pt.AMBER,
               "RETURN": pt.AMBER, "CALIBRATING": pt.AMBER, "PAUSED": pt.AMBER, "SUN": pt.AMBER}.get(s["state"].split()[0], pt.TXT)
        self._state_lbl.configure(fg=col)
        wp = getattr(app, "wide_pane", None)        # Sun rings on WIDE, armed or not
        if wp is not None and hasattr(wp, "tele_box") and wp.tele_box is None:
            wp.tele_box = (st.TELE_HFOV_DEG, st.TELE_HFOV_DEG * 9.0 / 16.0, st.WIDE_HFOV_DEG)
        if wp is not None and self._wide_hooked is not wp:
            self._hook_wide(wp)
        if (self.armed and self._paused and not self._manual_active
                and time.monotonic() - self._manual_t >= SLEW_SETTLE_S):
            self._resume_after_slew()
        busy = self._calibrating
        self._arm_btn.configure(
            text="■ DISARM" if self.armed else "◎ ARM WATCH",
            bg=pt.RED if self.armed else pt.GREEN, fg='white' if self.armed else 'black',
            state='disabled' if busy else 'normal')
        self._cal_btn.configure(state='disabled' if (busy or self.armed) else 'normal')
        app.root.after(250, self._ui_tick)

    def _log(self, msg: str, tag: str = 'info') -> None:
        self.app.log_q.put(f"[{datetime.now().strftime('%H:%M:%S')}] SKY TRACK: {msg}")
        feed = getattr(self.app, "_pm_feed", None)
        if feed is not None:
            try:
                self.app.root.after(0, feed, f"SKY TRACK: {msg}")
            except Exception:
                pass

    # ══════════════════════════════════════════════════════════════════
    # Arm / disarm
    # ══════════════════════════════════════════════════════════════════
    def toggle(self) -> None:
        if self.armed:
            self.disarm("stopped by user")
        else:
            self.arm()

    def _connected(self) -> bool:
        c = self.app.client
        return bool(c and c.connected)

    def arm(self) -> None:
        app = self.app
        move = bool(self.move_var.get())
        if move and not self._connected():
            self._log("not connected — connect first, or untick 'Move mount' for a dry run.")
            return
        if move and "HOST" not in app.mode_var.get():
            self._log("mode is not HOST — the motors won't move. Click HOST first.")
            return
        if move and not getattr(app, "_calibrated", False):
            self._log("Pointing isn't calibrated — run AUTO CAL first (PODS offers it "
                      "after connecting; it is also in ADVANCED). Not arming.", 'err')
            return
        pane = app.tele_pane
        ip = app.ip_var.get().strip()
        if ip:
            pane.start(ip)
        if not self.cfg.calibrated:
            self._log("uncalibrated geometry — tracking may steer the wrong way; "
                      "CALIBRATE when there are clouds/landmarks in view.")
        self._hook_wide(app.wide_pane)
        if ip:
            app.wide_pane.start(ip)
        if move:
            t_wait = time.monotonic() + 3.0
            while time.monotonic() < t_wait and time.monotonic() - self._sun_t > 1.0:
                app.root.update()
                time.sleep(0.05)
            if SUN_GUARD_ON and time.monotonic() - self._sun_t > SUN_STALE_S:
                self._unhook_wide()
                self._log("WIDE feed isn't live — the Sun guard needs it. Not arming.")
                return
            if self._sun is not None and self._sun[2] < SUN_KEEPOUT_DEG:
                self._unhook_wide()
                self._save_sun_evidence("arm refused")
                self._log(f"Sun is {self._sun[2]:.0f}° from the TELE aim (keep-out "
                          f"{SUN_KEEPOUT_DEG:.0f}°) — aim further from the Sun. Not arming.")
                return
        self.engine.move_tracking = move
        self._hook(pane)
        self._watch_mech = app._mech_now()
        self._run_dir = RUNS_DIR / f"run_{datetime.now():%Y-%m-%d_%H-%M-%S}"
        self.engine.arm()
        self.armed = True
        self._paused = False
        self._returning = False
        self._preroll.clear()
        # Fresh stop event per arm: a previous worker that hasn't exited yet
        # keeps its own (set) event and can't be revived by this arm.
        self._stop_evt = threading.Event()
        # Drop anything left in the queue — in particular the None sentinel a
        # disarm leaves behind when the old worker had already exited, which
        # would otherwise make the new worker quit at once (watch looks armed
        # but processes no frames).
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._thread = threading.Thread(target=self._worker, args=(self._stop_evt,),
                                        daemon=True, name="SkyTrack")
        self._thread.start()
        pane.detection_on = True
        self._set_status(state="WATCH", line2="watching for small white movers",
                         line3="mount still" if move else "dry run: mount will not move")
        self._log("armed — watching TELE" + ("" if move else " (dry run, no mount motion)"))

    def disarm(self, reason: str = "stopped") -> None:
        if not self.armed:
            return
        self.armed = False
        self._paused = False
        self._stop_evt.set()
        try:
            self._q.put_nowait(None)
        except queue.Full:
            pass
        cmd = self.engine.disarm()
        if cmd is not None or self._returning:
            self.app._goto_stop.set()
            self._send_stop()
        self._close_clip()
        self._stop_dwarf_rec()
        self._unhook()
        self._unhook_wide()
        pane = self.app.tele_pane
        pane.detection_on = False
        pane.overlay_frame = None
        self._set_status(state="IDLE", line2=f"disarmed: {reason}", line3="")
        self._log(f"disarmed ({reason})")

    def _hook(self, pane) -> None:
        if self._hooked_pane is pane:
            return
        self._prev_on_frame = pane.on_frame
        prev = self._prev_on_frame

        def chained(frame, _prev=prev):
            if _prev is not None:
                _prev(frame)
            self.submit(frame)
        pane.on_frame = chained
        self._hooked_pane = pane

    def _unhook(self) -> None:
        if self._hooked_pane is not None:
            self._hooked_pane.on_frame = self._prev_on_frame
        self._hooked_pane = None
        self._prev_on_frame = None

    def _hook_wide(self, pane) -> None:
        if self._wide_hooked is pane:
            return
        self._wide_prev = pane.on_frame
        prev = self._wide_prev

        def chained(frame, _prev=prev):
            if _prev is not None:
                _prev(frame)
            self._wide_frame(frame)
        pane.on_frame = chained
        self._wide_hooked = pane
        try:
            self._wexp_ip = self.app.ip_var.get().strip()
        except Exception:
            pass
        if self._wexp_thread is None:
            self._wexp_thread = threading.Thread(target=self._wexp_loop, daemon=True)
            self._wexp_thread.start()

    def _wexp_loop(self) -> None:
        """Read the WIDE auto-exposure index twice a second while the WIDE feed
        is being checked. Read-only HTTP; a failed read just leaves it stale."""
        import json
        import urllib.request
        while True:
            if self._wide_hooked is None or not self._wexp_ip:
                time.sleep(1.0)
                continue
            try:
                req = urllib.request.Request(
                    f"http://{self._wexp_ip}:{SUN_EXP_PORT}/shootingMode/getParamAndSetting",
                    data=json.dumps({"modeId": 1}).encode(),
                    headers={"Content-Type": "application/json"})
                d = json.load(urllib.request.urlopen(req, timeout=2)).get("data") or {}
                for cam in d.get("cameraParams") or []:
                    if cam.get("cameraId") == 1:
                        e = (cam.get("specialParams") or {}).get("exp") or {}
                        exp, mode = e.get("currentValue"), e.get("currentMode")
                        now = time.monotonic()
                        if exp is not None:
                            h = self._wexp_hist
                            h.append((now, exp))
                            while h and now - h[0][0] > SUN_EXP_SETTLE_S:
                                h.popleft()
                            if max(v for _t, v in h) - exp >= SUN_EXP_FALL:
                                self._wexp_drop_t = now
                        self._wexp = (exp, mode, now)
            except Exception:
                pass
            time.sleep(0.5)

    def _unhook_wide(self) -> None:
        if self._wide_hooked is not None:
            self._wide_hooked.on_frame = self._wide_prev
        self._wide_hooked = None
        self._wide_prev = None

    def _wide_frame(self, frame) -> None:
        """Runs on the WIDE reader thread; cheap (480 px), throttled."""
        now = time.monotonic()
        if now - self._wide_last_check < (SUN_FAST_CHECK_S if self._auto_active else SUN_CHECK_S):
            return
        self._wide_last_check = now
        try:
            info = {}
            sun = st.find_sun(frame, info=info)
            self.sun_vetoed = None
            self.sun_veto_why = ""
            if sun is not None:
                exp, mode, t_exp = self._wexp
                if exposure_rules_out_sun(exp, mode, now - t_exp, now - self._wexp_drop_t):
                    self.sun_vetoed = exp
                    if self._wexp_logged is None or now - self._wexp_logged > 30:
                        self._wexp_logged = now
                        self._log(f"Bright patch {sun[2]:.0f}° from aim is not the Sun: "
                                  f"WIDE exposure index {exp} (the Sun forces 0)")
                    self.sun_veto_why = f"WIDE exposure {exp}, the Sun reads 0"
                    sun = None
            if sun is not None and self.site is not None:
                sun = self._pointing_check(sun, info, now)
            self.sun_seen = sun                  # for display, guard on or off
            # Guard off: every check below reads self._sun, so None = no action.
            self._sun = sun if SUN_GUARD_ON else None
            self._sun_t = now
            if self._sun is not None:
                self._sun_frame = frame          # evidence if the guard acts on it
            pane = self._wide_hooked
            if pane is not None and hasattr(pane, "sun_marker"):
                if sun is None:
                    pane.sun_marker = None
                elif SUN_GUARD_ON:
                    pane.sun_marker = (
                        sun[0], sun[1], now, st.WIDE_HFOV_DEG,
                        [(SUN_STOP_DEG, (0, 0, 255), f"{SUN_STOP_DEG:g} deg MOVE AWAY"),
                         (SUN_KEEPOUT_DEG, (0, 165, 255), f"{SUN_KEEPOUT_DEG:g} deg NO ARMING")])
                else:
                    pane.sun_marker = (
                        sun[0], sun[1], now, st.WIDE_HFOV_DEG,
                        [(SUN_STOP_DEG, (0, 0, 255), "SUN SAFETY OFF")])
        except Exception:
            pass

    # ── pointing: where the Sun is, and where the mount is aimed ─────────
    def sun_now(self):
        """(az, alt) of the Sun from the clock and the site, or None."""
        if self.site is None:
            return None
        return sun_ephem.sun_position(self.site[0], self.site[1])

    def anchor_age(self):
        a = self._anchor
        return None if a is None else time.monotonic() - a[2]

    def aim_true(self):
        """True (az, alt) of the TELE aim: dead reckoning + the Sun anchor.
        None until the Sun has anchored it (or the anchor is too old)."""
        a = self._anchor
        if a is None or time.monotonic() - a[2] > SUN_ANCHOR_MAX_AGE_S:
            return None
        h, s = self.app._dr_now()
        return (h + a[0]) % 360.0, s + a[1]

    def _pointing_check(self, sun, info, now):
        """Runs on the WIDE thread for each detected 'Sun'. Anchors the heading
        on an unmistakable Sun; otherwise rejects a patch that is not where the
        Sun is. Returns the detection, or None when rejected."""
        saz, salt = self.sun_now()
        dx, dy, dist = sun
        exp, mode, t_exp = self._wexp
        exp_min = (exp is not None and mode == 0 and exp <= SUN_EXP_MAX
                   and now - t_exp <= SUN_EXP_STALE_S)
        unmistakable = (exp_min and salt > 0.0
                        and info.get("rin_px", 0.0) >= SUN_ANCHOR_RIN_PX
                        and info.get("area_frac", 0.0) >= SUN_ANCHOR_AREA)
        # The WIDE picture is ~0.45 s old: while the mount moves, the Sun's place
        # in it belongs to an earlier aim (12 Dec 2026: the anchor jumped by up
        # to 8 deg during joystick nudges). Anchor only once it has stood still.
        if getattr(self.app, "_mv_active", False):
            self._moved_t = now
        still = now - self._moved_t > SUN_ANCHOR_STILL_S
        if unmistakable and not still:
            return sun                    # certainly the Sun; just not a fix
        if unmistakable:
            self._sighting = (dx, dy, now)
            aaz, aalt = sun_ephem.aim_from_sighting(saz, salt, dx, dy)
            h, s = self.app._dr_now()
            new = (sun_ephem.wrap180(aaz - h), aalt - s, now)
            old = self._anchor
            if old is None or abs(sun_ephem.wrap180(new[0] - old[0])) > 3.0 or abs(new[1] - old[1]) > 3.0:
                self._log(f"Pointing anchored on the Sun (az {saz:.0f}°, alt {salt:.0f}°): "
                          f"heading correction {new[0]:+.0f}°, slant correction {new[1]:+.0f}°")
            self._anchor = new
            return sun
        why = None
        if salt < SUN_BELOW_HORIZON_DEG:
            why = f"the Sun is {-salt:.0f}° below the horizon"
        else:
            aim = self.aim_true()
            if aim is not None:
                caz, calt = sun_ephem.offset_to_direction(aim[0], aim[1], dx, dy)
                sep = sun_ephem.separation(caz, calt, saz, salt)
                if sep > SUN_POINTING_TOL_DEG:
                    why = f"it is {sep:.0f}° from where the Sun is"
        if why is None:
            return sun
        self.sun_vetoed = -1
        self.sun_veto_why = why
        if self._wexp_logged is None or now - self._wexp_logged > 30:
            self._wexp_logged = now
            self._log(f"Bright patch {dist:.0f}° from aim is not the Sun: {why}")
        return None

    def sun_calibrate(self, done=None) -> None:
        """SUN CALIBRATE button: set the mount's heading and slant from the Sun.
        The Sun's direction is known from the clock and the site; where it sits
        in the WIDE view then gives the true direction of the aim. Needs the
        Sun clearly in the WIDE view and the mount standing still. `done(ok,
        text)` is called on the Tk thread with the outcome."""
        app = self.app

        def finish(ok, text):
            self._suncal_busy = False
            self._log(text, 'info' if ok else 'err')
            self.suncal_result = (ok, text)      # the Safety card polls this

        if self._suncal_busy:
            return
        if self.site is None:
            return finish(False, "Sun calibration: set the site (latitude, longitude) first.")
        sp = self.sun_now()
        if sp[1] < 3.0:
            return finish(False, f"Sun calibration: the Sun is {sp[1]:.0f}° above the horizon — "
                                 "too low or down. Use AUTO CAL.")
        if getattr(app, "wide_pane", None) is None:
            return finish(False, "Sun calibration: no WIDE view.")
        self._suncal_busy = True
        hooked_here = False
        if self._wide_hooked is None:
            self._hook_wide(app.wide_pane)
            hooked_here = True
        t_start = time.monotonic()

        def run():
            try:
                got = None
                while time.monotonic() - t_start < 5.0:
                    s = self._sighting
                    if s is not None and s[2] > t_start + 0.6:   # a sighting taken after the press
                        got = s
                        break
                    time.sleep(0.1)
                if got is None:
                    why = ("the WIDE feed isn't live" if time.monotonic() - self._sun_t > 2.0
                           else "the Sun isn't clearly in the WIDE view")
                    return finish(False, f"Sun calibration failed: {why}. Aim so the Sun is "
                                         "inside the WIDE picture but outside the red ring.")
                if getattr(app, "_mv_active", False):
                    return finish(False, "Sun calibration failed: the mount is moving. "
                                         "Let it stop, then press again.")
                dx, dy, _t = got
                saz, salt = self.sun_now()
                aaz, aalt = sun_ephem.aim_from_sighting(saz, salt, dx, dy)
                if not -60.0 <= aalt <= 88.0:
                    return finish(False, f"Sun calibration failed: computed slant {aalt:.0f}° "
                                         "is outside the mount's range.")
                with app._dr_lock:
                    app._dr_integrate_locked(time.monotonic())
                    old_h, old_s = app._heading_slant_locked()
                    app._cal_heading = (aaz - app._mech_az) % 360.0
                    app._cal_slant = aalt - app._mech_alt
                    app._mv_last_t = None
                app._calibrated = True
                self._anchor = (0.0, 0.0, time.monotonic())
                finish(True, f"Sun calibration done: the TELE aim is bearing {aaz:.1f}° "
                             f"({dcnt.cardinal(aaz)}, true), slant {aalt:+.1f}°. "
                             f"Was {old_h:.1f}° / {old_s:+.1f}°. Sun at bearing {saz:.1f}°, "
                             f"{salt:.1f}° up, seen {math.hypot(dx, dy):.1f}° from the aim.")
            except Exception as e:
                finish(False, f"Sun calibration failed: {e!r}")
            finally:
                if hooked_here and not self.armed and not self._auto_active:
                    self._unhook_wide()

        threading.Thread(target=run, daemon=True).start()

    def plan_move(self, tgt_maz: float, tgt_malt: float):
        """Corners (mech az, mech alt) for an automatic move that keeps
        SUN_PATH_CLEAR_DEG from the Sun's known position.
        Returns ("direct", None) when the Sun's position is not known or it is
        down; ("path", corners); or ("blocked", separation)."""
        aim = self.aim_true()
        sp = self.sun_now()
        if not SUN_GUARD_ON or sp is None or sp[1] < SUN_BELOW_HORIZON_DEG or aim is None:
            return "direct", None
        app = self.app
        maz, malt = app._mech_now()
        h, s = app._dr_now()
        a = self._anchor
        # the Sun in the mount's own continuous (mech az, true alt) frame
        sun_maz = maz + sun_ephem.wrap180((sp[0] - a[0]) - h)
        k = (s + a[1]) - malt                      # true alt = mech alt + k
        path, sep = sun_ephem.plan_path((maz, malt + k), (tgt_maz, tgt_malt + k),
                                        sun_maz, sp[1], SUN_PATH_CLEAR_DEG)
        if path is None:
            return "blocked", sep
        return "path", [(pa, ph - k) for pa, ph in path[1:]]

    def _auto_guard_loop(self) -> None:
        """Watch every automatic move (dcnt's GOTO/HOME/ZENITH/AUTOCAL thread and
        SKY TRACK's own return) and stop it if the Sun comes within
        SUN_AUTO_STOP_DEG of the aim. Runs for the life of the app."""
        while True:
            time.sleep(0.05)
            try:
                app = self.app
                g = getattr(app, "_goto_thread", None)
                active = SUN_GUARD_ON and ((g is not None and g.is_alive()) or self._returning)
                if active and not self._auto_active:
                    self._auto_tripped = False
                    self._auto_warned = False
                    self._auto_t0 = time.monotonic()
                    if self._wide_hooked is None and getattr(app, "wide_pane", None) is not None:
                        self._hook_wide(app.wide_pane)
                        self._auto_hooked = True
                    self._auto_active = True
                elif not active and self._auto_active:
                    self._auto_active = False
                    if self._auto_hooked and not self.armed:
                        self._unhook_wide()
                    self._auto_hooked = False
                if not active or self._auto_tripped:
                    continue
                now = time.monotonic()
                if now - self._sun_t > 1.5:
                    if not self._auto_warned and now - self._auto_t0 > 1.5:
                        self._auto_warned = True
                        self._log("WIDE feed isn't live — the Sun is NOT being watched "
                                  "during this move", 'err')
                    continue
                sun = self._sun
                if sun is not None and sun[2] < SUN_AUTO_STOP_DEG:
                    self._auto_tripped = True
                    app._goto_stop.set()
                    self._send_stop()
                    self._save_sun_evidence(f"automatic move stopped: Sun {sun[2]:.0f} deg from aim")
                    self._log(f"SUN GUARD: automatic move stopped — Sun {sun[2]:.0f}° from the "
                              f"TELE aim (limit {SUN_AUTO_STOP_DEG:g}° while moving)", 'err')
            except Exception:
                pass

    def _save_sun_evidence(self, why: str) -> None:
        """Save the WIDE frame the Sun guard acted on, with the detected 'Sun'
        circled, to TrackRuns/sun_guard/ (at most one per 10 s). The guard is
        not loosened blind: these frames are what a tighter rule is checked on."""
        f, sun = getattr(self, "_sun_frame", None), self._sun
        now = time.monotonic()
        if f is None or sun is None or now - getattr(self, "_sun_saved_t", 0.0) < 10.0:
            return
        self._sun_saved_t = now
        try:
            img = f.copy()
            H, W = img.shape[:2]
            ppd = W / st.WIDE_HFOV_DEG
            x, y = int(W / 2 + sun[0] * ppd), int(H / 2 + sun[1] * ppd)
            cv2.circle(img, (x, y), int(0.03 * W), (0, 0, 255), 3)
            cv2.drawMarker(img, (W // 2, H // 2), (0, 255, 0), cv2.MARKER_CROSS, 40, 2)
            cv2.putText(img, f"WIDE exposure index {self._wexp[0]}", (20, 80),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(img, f"{datetime.now():%H:%M:%S}  {why}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            d = RUNS_DIR / "sun_guard"
            d.mkdir(parents=True, exist_ok=True)
            fn = d / f"sun_{datetime.now():%Y-%m-%d_%H-%M-%S}.jpg"
            cv2.imwrite(str(fn), img)
            self._log(f"Sun guard evidence saved: {fn.name}")
        except Exception as e:
            self._log(f"could not save Sun evidence: {e!r}")

    def _sun_escape(self, reason: str) -> None:
        """Slew the TELE aim directly away from the Sun until it is
        SUN_SAFE_DEG clear (or out of WIDE), then stop and disarm. Safe from any
        thread. Only runs with mount motion enabled and a fresh WIDE fix; the
        operator taking the controls, STOP ALL or a lost WIDE feed stop it."""
        if self._escaping:
            return
        if not (self.engine.move_tracking and self._connected()):
            self.app.root.after(0, self.disarm, reason)
            return
        self._escaping = True
        self._set_status(state="SUN", line2=f"{reason} — moving away from the Sun", line3="")
        threading.Thread(target=self._sun_escape_run, args=(reason,), daemon=True).start()

    def _sun_escape_run(self, reason: str) -> None:
        outcome = "stopped"
        t0 = time.monotonic()
        try:
            while True:
                if not self.armed or self._manual_active:
                    outcome = "interrupted (operator)"
                    break
                if time.monotonic() - self._sun_t > 3 * SUN_CHECK_S:
                    outcome = "WIDE feed lost — stopped where it is"
                    break
                sun = self._sun
                if sun is None or sun[2] >= SUN_SAFE_DEG:
                    outcome = ("Sun out of WIDE view" if sun is None
                               else f"Sun now {sun[2]:.0f}° away")
                    break
                if time.monotonic() - t0 > SUN_ESCAPE_MAX_S:
                    outcome = f"timed out with the Sun {sun[2]:.0f}° away"
                    break
                dx, dy, _ = sun
                away = math.degrees(math.atan2(dy, -dx))       # joystick: right=0°, up=90°
                angle = None
                for off in (0, 45, -45, 90, -90):               # fall back sideways at a limit
                    a = (away + off) % 360.0
                    if not self._limit_blocked(a):
                        angle = a
                        break
                if angle is None:
                    outcome = "blocked by mount limits — stopped"
                    break
                self._send_rate(angle, SUN_ESCAPE_VECTOR)
                time.sleep(0.2)
        finally:
            operator = outcome.startswith("interrupted")
            if not operator:                 # never cancel the operator's own slew
                self._send_stop()
            self._escaping = False
            self._log(f"SUN GUARD: moved away from the Sun — {outcome}")
            if self.armed and not operator:
                self.app.root.after(0, self.disarm, f"{reason} — moved away ({outcome})")

    def _sun_check(self, angle: "float | None"):
        """None if OK, else a reason string. `angle` = joystick direction of
        the motion about to be commanded (None = just check proximity)."""
        if not SUN_GUARD_ON:
            return None
        if time.monotonic() - self._sun_t > SUN_STALE_S:
            return "WIDE feed lost (Sun position unknown)"
        sun = self._sun
        if sun is None:
            return None
        dx, dy, dist = sun
        if dist < SUN_STOP_DEG:
            return f"Sun {dist:.0f}° from aim"
        if angle is not None and dist < SUN_KEEPOUT_DEG:
            a = math.radians(angle)
            # mount right/up moves the aim right/up in WIDE (x right, y down)
            if math.cos(a) * dx + math.sin(a) * (-dy) > 0:
                return f"motion towards the Sun ({dist:.0f}° away)"
        return None

    def submit(self, frame) -> None:
        item = (frame, time.monotonic())
        try:
            self._q.put_nowait(item)
        except queue.Full:
            try:
                self._q.get_nowait()
            except queue.Empty:
                pass
            try:
                self._q.put_nowait(item)
            except queue.Full:
                pass

    def _set_white_only(self, on: bool) -> None:
        """Apply the White only checkbox and save it, so a PODS restart keeps
        the operator's choice (it used to reset to the file value)."""
        self.cfg.white_only = on
        try:
            import json
            data = json.loads(CONFIG_PATH.read_text())
            data["white_only"] = on
            CONFIG_PATH.write_text(json.dumps(data, indent=2))
        except Exception as e:
            self._log(f"could not save White only: {e!r}")

    # ══════════════════════════════════════════════════════════════════
    # Worker
    # ══════════════════════════════════════════════════════════════════
    def _worker(self, stop_evt: threading.Event) -> None:
        while not stop_evt.is_set():
            try:
                item = self._q.get(timeout=0.5)
            except queue.Empty:
                continue
            if item is None:
                if stop_evt.is_set():
                    break
                continue                     # stale sentinel from an earlier disarm
            if stop_evt.is_set():
                break
            frame, t_recv = item
            try:
                self._step(frame, t_recv)
            except Exception as e:                       # never let tracking kill the GUI
                self._log(f"error: {e!r} — stopping mount")
                self.engine.disarm_motion()
                self._send_stop()

    def _step(self, frame, t_recv: float) -> None:
        if self._last_t is not None and 0 < t_recv - self._last_t < 1.0:
            self._fps_est = 0.9 * self._fps_est + 0.1 / (t_recv - self._last_t)
        self._last_t = t_recv

        if self._escaping:
            self._preroll.clear()
            self.app.tele_pane.overlay_frame = st.draw_overlay(
                frame, st.FrameResult("IDLE", t_recv, []), extra="SUN - moving away")
            self.app.tele_pane.overlay_seq += 1
            return

        if self._paused:
            self._preroll.clear()
            self.app.tele_pane.overlay_frame = st.draw_overlay(
                frame, st.FrameResult("IDLE", t_recv, []), extra="PAUSED - manual slew")
            self.app.tele_pane.overlay_seq += 1
            return

        if self._returning:
            self._preroll.clear()
            self.app.tele_pane.overlay_frame = st.draw_overlay(
                frame, st.FrameResult("LOST", t_recv, []), extra="returning to watch spot")
            self.app.tele_pane.overlay_seq += 1
            return

        if self.engine.move_tracking and self.engine.state == st.WATCH:
            sun = self._sun
            if sun is not None and sun[2] < SUN_STOP_DEG:
                self._save_sun_evidence("moving away while watching")
                self._log(f"SUN GUARD: Sun {sun[2]:.0f}° from aim while watching — moving away")
                self._sun_escape("Sun too close")
                return

        res = self.engine.process(frame, t_recv)

        if self.engine.move_tracking and res.state == st.TRACK:
            why = self._sun_check(res.command.angle if (res.command is not None and
                                                        res.command.kind == "rate") else None)
            if why is not None:
                self._save_sun_evidence(f"track ended: {why}")
                self._log(f"SUN GUARD: {why} — ending track")
                self.engine.disarm_motion()
                self._send_stop()
                if self._sun is not None and self._sun[2] < SUN_STOP_DEG:
                    self._log(f"T{res.track_id:03d} ended: sun guard after {res.frames_tracked} frames")
                    self._close_clip()
                    self.app.root.after(0, self._stop_dwarf_rec)
                    self._sun_escape("Sun too close during track")
                    return
                self._on_lost(res, reason="sun guard")
                return

        if res.command is not None and self.armed:
            if res.command.kind == "rate":
                if self._limit_blocked(res.command.angle):
                    self._log("software stop reached — ending track")
                    self.engine.disarm_motion()
                    self._send_stop()
                    self._on_lost(res, reason="mount limit")
                    return
                self._send_rate(res.command.angle, res.command.vector)
            else:
                self._send_stop()

        if res.event == "lock":
            self._on_lock(res, frame)
        # capture
        if self._writer is not None:
            self._write(frame, res)
        else:
            self._preroll.append((t_recv, frame))
            while self._preroll and t_recv - self._preroll[0][0] > PREROLL_S:
                self._preroll.popleft()

        # status + overlay
        if not self.armed:
            return
        if res.state == st.TRACK:
            self._set_status(
                state=f"TRACK  T{res.track_id:03d}",
                line2=f"rate {res.target_rate_dps:.2f}°/s   err {res.err_deg * 3600:.0f}\"   "
                      f"SNR {res.snr:.1f}",
                line3=f"{res.frames_tracked} frames   {'measured' if res.measured else 'coasting'}"
                      f"   {self._fps_est:.0f} fps")
        elif res.state == st.WATCH:
            sun = self._sun
            sun_txt = "Sun not in WIDE" if sun is None else f"Sun {sun[2]:.0f}° away"
            self._set_status(state="WATCH", line2=f"{len(res.blobs)} candidate(s) this frame   {sun_txt}",
                             line3=f"{self.locks} lock(s) this session   {self._fps_est:.0f} fps")
        self.app.tele_pane.overlay_frame = st.draw_overlay(frame, res)
        self.app.tele_pane.overlay_seq += 1

        if res.event == "lost":
            self._on_lost(res, reason=self.engine.end_reason or "target lost")

    # ── mount I/O ──
    def _send_rate(self, angle: float, vector: float) -> None:
        if not self._connected():
            return
        self.app._motion_set(angle, vector)
        self.app.client.send(dcnt.cmd_joystick(angle, vector, dcnt.SPEED_FIELD), "")

    def _send_stop(self) -> None:
        if not self._connected():
            return
        self.app.client.send(dcnt.cmd_joystick_stop(), "")
        self.app._motion_clear()

    def _limit_blocked(self, angle: float) -> bool:
        app = self.app
        a = math.radians(angle)
        daz = math.cos(a) * app._dr_az_sign
        dalt = math.sin(a) * app._dr_alt_sign
        return ((abs(daz) > 0.05 and app._at_limit('az', 1 if daz > 0 else -1)) or
                (abs(dalt) > 0.05 and app._at_limit('alt', 1 if dalt > 0 else -1)))

    def _slant(self):
        try:
            return float(self.app._dr_now()[1])
        except Exception:
            return None

    # ── manual slew: pause, then re-arm where the operator left it ──
    def manual_slew(self, active: bool) -> None:
        """Operator slew started (active) or ended. Safe from any thread."""
        self._manual_active = active
        self._manual_t = time.monotonic()
        if active and self.on_manual_slew is not None:
            try:
                self.on_manual_slew()
            except Exception:
                pass
        if active and self.armed and not self._paused:
            self._paused = True                      # stop processing at once
            self.app.root.after(0, self._pause_for_slew)

    def _pause_for_slew(self) -> None:
        if not self.armed:
            return
        was = self.engine.state
        # End any track or return cleanly, WITHOUT sending a stop: the
        # operator's joystick command is driving the mount now.
        if self._returning:
            self.app._goto_stop.set()
            self._returning = False
        if was == st.TRACK:
            self._log(f"T{self.engine._track_n:03d} ended: manual slew")
            self._close_clip()
            self._stop_dwarf_rec()
        self.engine.disarm()
        self._set_status(state="PAUSED", line2="manual slew — re-arms when it stops",
                         line3="")
        self._log("paused for manual slew")

    def _resume_after_slew(self) -> None:
        self._paused = False
        if self.engine.move_tracking:
            if self._sun is not None and self._sun[2] < SUN_KEEPOUT_DEG:
                self._save_sun_evidence("re-arm after slew refused")
                if self._sun[2] < SUN_STOP_DEG:
                    self._sun_escape(f"Sun {self._sun[2]:.0f}° from aim after slew")
                else:
                    self.disarm(f"Sun {self._sun[2]:.0f}° from aim after slew")
                return
        self._watch_mech = self.app._mech_now()
        self._preroll.clear()
        self.engine.arm()
        self._set_status(state="WATCH", line2="re-armed after manual slew (new watch spot)",
                         line3="")
        self._log("re-armed after manual slew")

    # ── lock / loss ──
    def _on_lock(self, res, frame) -> None:
        self.locks += 1
        x, y = res.target_px
        self._log(f"LOCK T{res.track_id:03d} at ({x:.0f},{y:.0f}) — "
                  + ("following" if self.engine.move_tracking else "image-only"))
        self._open_clip(res, frame)
        if self.rec_var.get() and self.engine.move_tracking:
            self.app.root.after(0, self._start_dwarf_rec)

    def _on_lost(self, res, reason: str) -> None:
        self._log(f"T{res.track_id:03d} {reason} after {res.frames_tracked} frames")
        self._close_clip()
        self.app.root.after(0, self._stop_dwarf_rec)
        if (self.engine.move_tracking and self._watch_mech is not None and self._connected()
                and self.return_after_track):
            self._returning = True
            self._set_status(state="RETURN", line2=f"{reason} — returning to watch spot", line3="")
            threading.Thread(target=self._return_and_rearm, daemon=True).start()
        else:
            self.engine.arm()
            self._set_status(state="WATCH", line2=f"{reason} — re-armed", line3="")

    def _return_and_rearm(self) -> None:
        app = self.app
        aborted = False
        try:
            app._goto_stop.clear()
            maz, malt = self._watch_mech
            kind, plan = self.plan_move(maz, malt)
            if kind == "blocked":
                self._log(f"SUN GUARD: no return path clears the Sun (closest {plan:.0f}°) — "
                          "staying here", 'err')
                aborted = True
                self._returning = False
                self.app.root.after(0, self.disarm, "return path blocked by the Sun")
                return
            corners = plan if kind == "path" else [(maz, malt)]
            if kind == "path" and len(corners) > 2:
                self._log("return path routed around the Sun")

            def run_path():
                for i, (pa, ph) in enumerate(corners):
                    if app._goto_stop.is_set():
                        break
                    app._goto_run(pa, ph, "SKY TRACK RETURN" if i == len(corners) - 1
                                  else "SKY TRACK RETURN (leg)")
            g = threading.Thread(target=run_path, daemon=True)
            g.start()
            while g.is_alive():
                sun = self._sun
                if self._auto_tripped or (sun is not None and sun[2] < SUN_STOP_DEG):
                    app._goto_stop.set()
                    g.join(timeout=2.0)
                    self._send_stop()
                    self._log("SUN GUARD: Sun in the way of the return — "
                              "stopped; moving away")
                    aborted = True
                    self._returning = False
                    self._sun_escape("Sun guard during return")
                    return
                time.sleep(0.1)
            t_end = time.monotonic() + SETTLE_AFTER_RETURN_S
            while time.monotonic() < t_end and self.armed:
                time.sleep(0.1)
        finally:
            if self.armed and not aborted:
                self.engine.arm()
                self._returning = False
                self._set_status(state="WATCH", line2="back on watch spot — re-armed", line3="")
                self._log("re-armed")

    # ── capture ──
    def _open_clip(self, res, frame) -> None:
        try:
            self._run_dir.mkdir(parents=True, exist_ok=True)
            stem = f"T{res.track_id:03d}_{datetime.now():%H-%M-%S}"
            H, W = frame.shape[:2]
            fps = max(5.0, min(30.0, round(self._fps_est)))
            self._clip_path = self._run_dir / f"{stem}.mp4"
            self._writer = cv2.VideoWriter(str(self._clip_path),
                                           cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
            self._csv_f = open(self._run_dir / f"{stem}.csv", "w", newline="")
            self._csv = csv.writer(self._csv_f)
            self._csv.writerow(["t_mono", "wall", "state", "measured", "x_px", "y_px",
                                "pred_x", "pred_y", "snr", "rate_dps", "err_arcsec",
                                "cmd_angle", "cmd_vector", "heading", "slant"])
            for _t, f in self._preroll:
                if f.shape[:2] == (H, W):
                    self._writer.write(f)
            self._preroll.clear()
        except Exception as e:
            self._log(f"couldn't open clip: {e}")
            self._close_clip()

    def _write(self, frame, res) -> None:
        try:
            self._writer.write(frame)
            tp = res.target_px or ("", "")
            pp = res.pred_px or ("", "")
            cmd = res.command
            try:
                h, s = self.app._dr_now()
            except Exception:
                h = s = ""
            self._csv.writerow([
                f"{res.t:.3f}", datetime.now().isoformat(timespec='milliseconds'), res.state,
                int(res.measured),
                *(f"{v:.2f}" if v != "" else "" for v in tp),
                *(f"{v:.2f}" if v != "" else "" for v in pp),
                f"{res.snr:.2f}", f"{res.target_rate_dps:.4f}", f"{res.err_deg * 3600:.1f}",
                "" if cmd is None or cmd.kind != "rate" else f"{cmd.angle:.1f}",
                "" if cmd is None else (f"{cmd.vector:.4f}" if cmd.kind == "rate" else "0"),
                h if h == "" else f"{h:.2f}", s if s == "" else f"{s:.2f}"])
        except Exception as e:
            self._log(f"clip write error: {e}")
            self._close_clip()

    def _close_clip(self) -> None:
        if self._writer is not None:
            try:
                self._writer.release()
            except Exception:
                pass
            if self._clip_path is not None:
                self._log(f"saved {self._clip_path.parent.name}/{self._clip_path.name}")
        if self._csv_f is not None:
            try:
                self._csv_f.close()
            except Exception:
                pass
        self._writer = self._csv = self._csv_f = None
        self._clip_path = None

    def _start_dwarf_rec(self) -> None:
        app = self.app
        if not self._connected() or getattr(app, "_recording", False):
            return
        app._toggle_record()
        self._rec_auto = True

    def _stop_dwarf_rec(self) -> None:
        app = self.app
        if self._rec_auto and getattr(app, "_recording", False) and self._connected():
            app._toggle_record()
        self._rec_auto = False

    # ══════════════════════════════════════════════════════════════════
    # Calibration: measure image shift per commanded joystick degree, and
    # the command → visible-motion latency, against a textured scene.
    # ══════════════════════════════════════════════════════════════════
    def calibrate(self) -> None:
        app = self.app
        if self.armed or self._calibrating:
            return
        if not self._connected():
            self._log("not connected"); return
        if "HOST" not in app.mode_var.get():
            self._log("mode is not HOST — click HOST first"); return
        ip = app.ip_var.get().strip()
        if ip:
            app.tele_pane.start(ip)
        self._calibrating = True
        self._cal_cancel.clear()
        self._set_status(state="CALIBRATING", line2="keep clouds/landmark in TELE view",
                         line3="")
        threading.Thread(target=self._calibrate_run, daemon=True).start()

    def _grab(self, after: float = 0.0):
        """First frame decoded at least `after` seconds from now."""
        pane = self.app.tele_pane
        if after > 0:
            time.sleep(after)
        n0 = pane.frame_count
        t_end = time.monotonic() + 3.0
        while time.monotonic() < t_end:
            f = pane.latest_frame
            if pane.frame_count > n0 and f is not None:
                return f.copy(), time.monotonic()
            time.sleep(0.01)
        return None, None

    def cancel_calibration(self) -> None:
        """■ / STOP ALL: abort a running calibration (the current move is
        stopped; the mount is NOT moved back)."""
        if self._calibrating:
            self._cal_cancel.set()
            self._send_stop()

    def _cal_axis(self, angle: float, back: float, vector: float = CAL_VECTOR,
                  move_s: float = CAL_MOVE_S):
        """Move along `angle` for CAL_MOVE_S, measure shift and onset latency,
        then move back. Returns (dx, dy, response, latency_s) or None."""
        if self._cal_cancel.wait(CAL_SETTLE_S):
            raise RuntimeError("calibration cancelled")
        ref, _ = self._grab()
        if ref is None:
            return None
        t_cmd = time.monotonic()
        self._send_rate(angle, vector)
        onset = None
        pane = self.app.tele_pane
        last_n = pane.frame_count
        t_stop = t_cmd + move_s
        stopped = False
        while time.monotonic() < t_cmd + move_s + 2.0:
            if self._cal_cancel.is_set():
                self._send_stop()
                raise RuntimeError("calibration cancelled")
            if not stopped and time.monotonic() >= t_stop:
                self._send_stop()
                stopped = True
            if onset is None and pane.frame_count != last_n and pane.latest_frame is not None:
                last_n = pane.frame_count
                dx, dy, _ = st.image_shift(ref, pane.latest_frame)
                if math.hypot(dx, dy) > CAL_ONSET_PX:
                    onset = time.monotonic() - t_cmd
            time.sleep(0.005)
        if not stopped:
            self._send_stop()
        cur, _ = self._grab(after=CAL_SETTLE_S)
        # return the mount to where it started
        if self._cal_cancel.is_set():
            raise RuntimeError("calibration cancelled")
        self._send_rate(back, vector)
        self._cal_cancel.wait(move_s)
        self._send_stop()
        if cur is None:
            return None
        dx, dy, resp = st.image_shift(ref, cur)
        return dx, dy, resp, onset

    def _slow_check(self, S) -> None:
        """Measure how far the mount really moves at slow throttles, relative
        to the calibration throttle. Sets min_vector to the slowest one that
        moves at ≥50 % of its expected distance."""
        ppd = math.hypot(S[0][0], S[1][0])          # px per joystick-deg, right axis
        results = {}
        for v in SLOW_VECTORS:
            self._set_status(state="CALIBRATING", line2=f"slow-speed check: vector {v}",
                             line3="")
            r = self._cal_axis(dcnt.ANGLE_RIGHT, dcnt.ANGLE_LEFT, vector=v, move_s=SLOW_MOVE_S)
            if not r or r[2] < 0.08:
                results[v] = None
                continue
            expect = v * self.cfg.rate_per_vector * SLOW_MOVE_S * ppd
            results[v] = math.hypot(r[0], r[1]) / expect
        self.cfg.low_speed_ratio = {str(k): v for k, v in results.items()}
        ok = [v for v in SLOW_VECTORS if results.get(v) is not None and results[v] >= 0.5]
        if ok:
            self.cfg.min_vector = min(ok)
        else:
            self.cfg.min_vector = CAL_VECTOR
        self.cfg.save(CONFIG_PATH)
        txt = ", ".join(f"{v}: {'n/a' if r is None else f'{r * 100:.0f}%'}"
                        for v, r in results.items())
        self._log(f"slow-speed check (moved vs expected) {txt} → min vector "
                  f"{self.cfg.min_vector} ≈ {self.cfg.min_vector * self.cfg.rate_per_vector:.2f}°/s")

    def _calibrate_run(self) -> None:
        app = self.app
        try:
            deg = CAL_VECTOR * self.cfg.rate_per_vector * CAL_MOVE_S
            r = self._cal_axis(dcnt.ANGLE_RIGHT, dcnt.ANGLE_LEFT)
            u = self._cal_axis(dcnt.ANGLE_UP, dcnt.ANGLE_DOWN) if r else None
            if not r or not u:
                self._log("calibration failed: no video frames"); return
            ok = (r[2] > 0.08 and u[2] > 0.08 and math.hypot(r[0], r[1]) > 8
                  and math.hypot(u[0], u[1]) > 8)
            W = app.tele_pane.latest_frame.shape[1]
            if not ok:
                self._log(f"calibration failed: shifts R=({r[0]:.0f},{r[1]:.0f}) "
                          f"U=({u[0]:.0f},{u[1]:.0f}) px, match {r[2]:.2f}/{u[2]:.2f}. "
                          "Need visible texture (clouds, landmark, Moon) — blue sky alone "
                          "can't be measured.")
                return
            S = st.solve_S((r[0], r[1]), (u[0], u[1]), deg, deg)
            ang = math.degrees(math.atan2(r[1], r[0]))
            ortho = abs(abs((math.degrees(math.atan2(u[1], u[0])) - ang + 180) % 360 - 180) - 90)
            self.cfg.S = S
            self.cfg.ref_width = W
            onsets = [v for v in (r[3], u[3]) if v is not None]
            if onsets:
                total = sum(onsets) / len(onsets)
                self.cfg.latency_s = max(0.05, total - self.cfg.mount_lag_s)
            self.cfg.calib_alt_deg = self._slant() if app._calibrated else None
            self.cfg.calibrated = True
            self.cfg.save(CONFIG_PATH)
            nominal = W / st.TELE_HFOV_DEG
            meas = math.sqrt(abs(S[0][0] * S[1][1] - S[0][1] * S[1][0]))
            self._log(f"calibrated: mount-right moves scene {ang:+.0f}° in image, axes "
                      f"{90 - ortho:.0f}° apart, {meas:.0f} px/deg (FOV model {nominal:.0f}), "
                      f"latency {self.cfg.latency_s:.2f}s + mount {self.cfg.mount_lag_s:.2f}s")
            if abs(meas / nominal - 1) > 0.3:
                self._log("note: scale differs >30% from the FOV model — the joystick rate "
                          "isn't 30°/s per unit vector at this speed; S absorbs that.")
            app.root.after(0, lambda: self._cal_var.set(self._cal_text()))
            self._slow_check(S)
            app.root.after(0, lambda: self._cal_var.set(self._cal_text()))
        except Exception as e:
            self._log(f"calibration error: {e!r}")
            self._send_stop()
        finally:
            self._calibrating = False
            self._set_status(state="IDLE", line2="", line3="")
