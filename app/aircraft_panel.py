"""AIRCRAFT card for PODS Main: a live ADS-B list of aircraft over the site and
an aircraft tracking mode.

Tracking mode, per aircraft:
  1. Pick the best aircraft in the sky (high enough, close enough, not near
     the Sun, inside the mount's travel).
  2. Slew AHEAD of it along its path (the mount is slow; the aircraft is not),
     on a path planned to stay clear of the Sun, and start recording.
  3. SKY TRACK (armed, Move mount) locks on when the aircraft flies into the
     TELE field and follows it optically.
  4. When the track ends, or the aircraft never showed, go to the next one.

What decides whether step 3 works is pointing accuracy: the TELE field is
2.9 x 1.65 deg and the mount's dead-reckoned aim can be off by a few degrees
(the Dwarf gives no position readback). SUN CALIBRATE first, and expect
misses; each aircraft is tried up to MAX_TRIES times.

Sun safety: an aircraft within SUN_AVOID_DEG of the Sun is never chosen, every
slew is planned around the Sun and watched by the automatic-move guard, and
SKY TRACK's own Sun guard stays on while it follows.
"""
from __future__ import annotations

import math
import threading
import time
import tkinter as tk
from datetime import datetime

import dcnt
import pods_theme as pt
import sky_track_panel as stp
from engine import adsb, sky_tracker as st, sun_ephem

FEED_PERIOD_S = 3.0          # ADS-B refresh
FEED_RADIUS_NM = 60
FEED_STALE_S = 15.0          # list older than this is not used for tracking
LIST_MIN_EL_DEG = 3.0        # the list shows aircraft above this
LIST_ROWS = 8

MIN_EL_DEG = 15.0            # defaults; both adjustable on the card
MAX_RANGE_KM = 60.0
MAX_EL_DEG = 80.0            # near the zenith the pan rate runs away
MAX_RATE_DPS = 3.0           # faster than this the ambush can't be timed
SUN_AVOID_DEG = 20.0         # never aim within this of the Sun
AZ_MARGIN_DEG = 3.0          # stay this far inside the pan stops
SLANT_LO_DEG, SLANT_HI_DEG = 3.0, 85.0
ARRIVE_EARLY_S = 3.0         # be in place this long before the aircraft
PASS_WAIT_S = 4.0            # keep waiting this long after it should have passed
MAX_TRIES = 3
SKIP_S = 300.0               # after MAX_TRIES misses, leave an aircraft alone this long
MAX_LEAD_S = 45.0


class AircraftController:
    def __init__(self, app, skytrack):
        self.app = app
        self.sky = skytrack
        self.site = None                 # (lat, lon), set from Safety Management
        self.feed_on = True
        self.active = False
        self.min_el = MIN_EL_DEG
        self.max_km = MAX_RANGE_KM
        self._ac: list = []
        self._feed_t = -1e9              # monotonic time of the last good fetch
        self._feed_err = ""
        self._stop = threading.Event()
        self._thread = None
        self._target = None              # hex of the aircraft being worked
        self._tries: dict = {}           # hex -> misses
        self._skip: dict = {}            # hex -> monotonic time it may be tried again
        self._status = "off"
        self._rec_mine = False
        self.passes = 0
        self.tracked = 0
        threading.Thread(target=self._feed_loop, daemon=True, name="ADSB").start()

    # ══════════════════════════════════════════════════════════════════
    # Feed
    # ══════════════════════════════════════════════════════════════════
    def _feed_loop(self) -> None:
        while True:
            site = self.site
            if not self.feed_on or site is None:
                time.sleep(0.5)
                continue
            try:
                self._ac = adsb.fetch(site, FEED_RADIUS_NM)
                self._feed_t = time.monotonic()
                self._feed_err = ""
            except Exception as e:
                self._feed_err = f"{type(e).__name__}: {e}"[:80]
            time.sleep(FEED_PERIOD_S)

    def feed_age(self) -> float:
        return time.monotonic() - self._feed_t

    # ══════════════════════════════════════════════════════════════════
    # Geometry
    # ══════════════════════════════════════════════════════════════════
    def _anchor(self):
        a = self.sky._anchor
        return (a[0], a[1]) if a is not None else (0.0, 0.0)

    def aim_true(self):
        """True (az, alt) of the TELE aim as PODS best knows it."""
        h, s = self.app._dr_now()
        ao, lo = self._anchor()
        return (h + ao) % 360.0, s + lo

    def mech_target(self, az: float, alt: float):
        """Mount target (mech az, mech alt) for a true direction, or None if
        it is outside the mount's travel."""
        app = self.app
        ao, lo = self._anchor()
        slant = alt - lo
        if not SLANT_LO_DEG <= slant <= SLANT_HI_DEG:
            return None
        maz = dcnt.shortest_delta((az - ao) % 360.0, app._cal_heading)
        if abs(maz) > dcnt.AZ_SOFT_DEG - AZ_MARGIN_DEG:
            return None
        return maz, slant - app._cal_slant

    def assess(self, ac, when: float | None = None) -> dict:
        """Where an aircraft is and whether tracking mode may take it."""
        when = time.time() if when is None else when
        brg, el, rng, _d = ac.look(self.site, when)
        rate = ac.angular_rate(self.site, when)
        why = ""
        sun = self.sky.sun_now()
        sep = None
        if sun is not None and sun[1] > stp.SUN_BELOW_HORIZON_DEG:
            sep = sun_ephem.separation(brg, el, sun[0], sun[1])
        if el < self.min_el:
            why = "low"
        elif el > MAX_EL_DEG:
            why = "overhead"
        elif rng > self.max_km * 1000.0:
            why = "far"
        elif rate > MAX_RATE_DPS:
            why = "fast"
        elif stp.SUN_GUARD_ON and sep is not None and sep < SUN_AVOID_DEG:
            why = "Sun"
        elif getattr(self.app, "_calibrated", False) and self.mech_target(brg, el) is None:
            why = "reach"
        elif self._skip.get(ac.hex, 0.0) > time.monotonic():
            why = "missed"
        return {"ac": ac, "brg": brg, "el": el, "rng": rng, "rate": rate,
                "sun_sep": sep, "why": why}

    def sky_list(self, when: float | None = None) -> list:
        """Aircraft above LIST_MIN_EL_DEG, highest first."""
        if self.site is None:
            return []
        rows = [self.assess(a, when) for a in list(self._ac)]
        rows = [r for r in rows if r["el"] >= LIST_MIN_EL_DEG]
        rows.sort(key=lambda r: -r["el"])
        return rows

    def pick(self):
        """The aircraft to go for next: keep the current one while it is
        still good, else the highest eligible one."""
        rows = [r for r in self.sky_list() if not r["why"]]
        if not rows:
            return None
        for r in rows:
            if r["ac"].hex == self._target:
                return r
        return rows[0]

    def plan_ambush(self, ac):
        """Where to wait for an aircraft: (maz, malt, t_pass, az, alt), with
        t_pass the time.time() it reaches that point, or None. The point is far
        enough along its path that the mount gets there ARRIVE_EARLY_S first."""
        app = self.app
        speed = max(1.0, 30.0 * getattr(app, "_goto_vmax", 0.6))      # deg/s
        maz0, malt0 = app._mech_now()
        lead = 6.0
        out = None
        for _ in range(4):
            t_pass = time.time() + lead
            az, alt, _r, _d = ac.look(self.site, t_pass)
            tgt = self.mech_target(az, alt)
            if tgt is None:
                return None
            travel = (abs(tgt[0] - maz0) + abs(tgt[1] - malt0)) / speed + 2.5
            out = (tgt[0], tgt[1], t_pass, az, alt)
            need = travel + stp.SLEW_SETTLE_S + ARRIVE_EARLY_S
            if need <= lead:
                break
            lead = need + 0.5
            if lead > MAX_LEAD_S:
                return None
        sun = self.sky.sun_now()
        if (stp.SUN_GUARD_ON and sun is not None and sun[1] > stp.SUN_BELOW_HORIZON_DEG
                and sun_ephem.separation(out[3], out[4], sun[0], sun[1]) < SUN_AVOID_DEG):
            return None
        return out

    # ══════════════════════════════════════════════════════════════════
    # UI
    # ══════════════════════════════════════════════════════════════════
    def build_card(self, parent) -> None:
        card = tk.Frame(parent, bg=pt.PANEL, highlightthickness=1,
                        highlightbackground=pt.CARD_BORDER)
        card.pack(fill='x', padx=6, pady=(0, 8))
        head = tk.Frame(card, bg=pt.PANEL); head.pack(fill='x', padx=10, pady=(8, 4))
        tk.Label(head, text="AIRCRAFT  ·  ADS-B", font=pt.FM, fg=pt.CYAN,
                 bg=pt.PANEL, anchor='w').pack(side='left')
        self._feed_btn = tk.Button(head, text="LIST ON", font=pt.FSB, relief='flat', bd=0,
                                   padx=8, pady=2, cursor='hand2', command=self.toggle_feed)
        self._feed_btn.pack(side='right')

        row = tk.Frame(card, bg=pt.PANEL); row.pack(fill='x', padx=10, pady=(0, 4))
        self._go_btn = tk.Button(row, text="✈ TRACK AIRCRAFT", font=pt.FM, relief='flat', bd=0,
                                 padx=10, pady=6, cursor='hand2', command=self.toggle)
        self._go_btn.pack(side='left', fill='x', expand=True)
        self.rec_var = tk.BooleanVar(value=True)
        tk.Checkbutton(row, text="Record each pass", variable=self.rec_var, font=pt.FS,
                       fg=pt.TXT, bg=pt.PANEL, selectcolor=pt.BTNBG,
                       activebackground=pt.PANEL, activeforeground=pt.TXT).pack(side='left', padx=(8, 0))

        lim = tk.Frame(card, bg=pt.PANEL); lim.pack(fill='x', padx=10)
        self._el_var = tk.StringVar(value=f"{self.min_el:g}")
        self._km_var = tk.StringVar(value=f"{self.max_km:g}")
        for lab, var, unit in (("Track above", self._el_var, "°"), ("within", self._km_var, "km")):
            tk.Label(lim, text=lab, font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left', padx=(0, 4))
            e = tk.Entry(lim, textvariable=var, font=pt.FS, width=4, justify='center',
                         bg=pt.BTNBG, fg=pt.TXTBR, insertbackground=pt.TXTBR, relief='flat', bd=3)
            e.pack(side='left')
            e.bind('<Return>', lambda _e: self._apply_limits())
            e.bind('<FocusOut>', lambda _e: self._apply_limits())
            tk.Label(lim, text=unit, font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left', padx=(2, 10))

        self._status_var = tk.StringVar(value="")
        tk.Label(card, textvariable=self._status_var, font=pt.FSB, fg=pt.TXTBR, bg=pt.PANEL,
                 anchor='w', wraplength=430, justify='left').pack(fill='x', padx=10, pady=(4, 2))
        self._list = tk.Text(card, height=LIST_ROWS + 1, font=('Consolas', 9), bg='#050810',
                             fg=pt.TXT, relief='flat', bd=0, padx=6, pady=4, wrap='none',
                             state='disabled', cursor='arrow')
        self._list.pack(fill='x', padx=10, pady=(0, 2))
        self._list.tag_configure('head', foreground='#64748b')
        self._list.tag_configure('ok', foreground=pt.TXTBR)
        self._list.tag_configure('tgt', foreground=pt.GREEN)
        self._list.tag_configure('no', foreground='#64748b')
        self._note_var = tk.StringVar(value="")
        tk.Label(card, textvariable=self._note_var, font=pt.FS, fg=pt.DISABLED_FG, bg=pt.PANEL,
                 anchor='w', wraplength=430, justify='left').pack(fill='x', padx=10, pady=(0, 8))
        self._ui_tick()

    def _apply_limits(self) -> None:
        try:
            el = float(self._el_var.get()); km = float(self._km_var.get())
        except ValueError:
            el, km = self.min_el, self.max_km
        self.min_el = max(5.0, min(70.0, el))
        self.max_km = max(5.0, min(150.0, km))
        self._el_var.set(f"{self.min_el:g}")
        self._km_var.set(f"{self.max_km:g}")
        save = getattr(self.app, "_pm_aircraft_save", None)
        if save is not None:
            save()

    def toggle_feed(self) -> None:
        self.feed_on = not self.feed_on
        if not self.feed_on and self.active:
            self.stop("aircraft list turned off")
        save = getattr(self.app, "_pm_aircraft_save", None)
        if save is not None:
            save()

    def _ui_tick(self) -> None:
        try:
            self._refresh()
        except Exception:
            pass
        self.app.root.after(1000, self._ui_tick)

    def _refresh(self) -> None:
        self._feed_btn.configure(text="LIST ON" if self.feed_on else "LIST OFF",
                                 bg=pt.GREEN if self.feed_on else pt.BTNBG,
                                 fg='black' if self.feed_on else pt.TXT)
        self._go_btn.configure(text="■ STOP AIRCRAFT TRACKING" if self.active else "✈ TRACK AIRCRAFT",
                               bg=pt.RED if self.active else dcnt.ACCENT,
                               fg='white')
        rows = self.sky_list() if self.feed_on else []
        fresh = self.feed_age() < FEED_STALE_S
        lines = [("FLIGHT    TYPE   ALT ft  KM  BEARING   UP  \n", 'head')]
        if self.site is None:
            lines.append(("Set the site (Safety Management) to list aircraft.\n", 'no'))
        elif not self.feed_on:
            lines.append(("List is off.\n", 'no'))
        elif not fresh:
            lines.append(((f"No data: {self._feed_err}\n" if self._feed_err
                           else "Waiting for ADS-B data…\n"), 'no'))
        elif not rows:
            lines.append(("No aircraft above the horizon haze right now.\n", 'no'))
        for r in rows[:LIST_ROWS] if fresh else []:
            a = r["ac"]
            tag = 'tgt' if a.hex == self._target and self.active else ('no' if r["why"] else 'ok')
            mark = "▶" if tag == 'tgt' else " "
            lines.append((f"{mark}{a.name[:8]:<8} {a.type[:5]:<5} {a.alt_m / adsb.FT_TO_M:>6.0f} "
                          f"{r['rng'] / 1000:>4.0f}  {r['brg']:>3.0f}° {dcnt.cardinal(r['brg']):<3} "
                          f"{r['el']:>3.0f}° {r['why']}\n", tag))
        self._list.configure(state='normal')
        self._list.delete('1.0', 'end')
        for text, tag in lines:
            self._list.insert('end', text, tag)
        self._list.configure(state='disabled')
        n_ok = sum(1 for r in rows if not r["why"])
        if not self.active:
            self._status = (f"{len(rows)} in the sky, {n_ok} trackable" if (fresh and self.feed_on)
                            else "")
        self._status_var.set(self._status)
        self._note_var.set(
            "Positions from adsb.lol, asked for with the site rounded to about 10 km. "
            "Greyed: low, far, fast, overhead, near the Sun, out of the mount's reach, or missed.")
        # markers on WIDE
        wp = getattr(self.app, "wide_pane", None)
        if wp is not None and hasattr(wp, "air_markers"):
            marks = []
            if fresh and self.feed_on and getattr(self.app, "_calibrated", False):
                aaz, aalt = self.aim_true()
                half = st.WIDE_HFOV_DEG / 2.0
                for r in rows:
                    dx, dy = adsb.direction_to_offset(aaz, aalt, r["brg"], r["el"])
                    if abs(dx) < half and abs(dy) < half:
                        col = (80, 255, 80) if (r["ac"].hex == self._target and self.active) \
                            else (255, 200, 60)
                        marks.append((dx, dy, r["ac"].name[:8], col))
            wp.air_markers = (time.monotonic(), st.WIDE_HFOV_DEG, marks)

    def _log(self, msg: str, tag: str = 'info') -> None:
        self.app.log_q.put(f"[{datetime.now().strftime('%H:%M:%S')}] AIRCRAFT: {msg}")
        feed = getattr(self.app, "_pm_feed", None)
        if feed is not None:
            try:
                self.app.root.after(0, feed, f"✈ {msg}")
            except Exception:
                pass

    # ══════════════════════════════════════════════════════════════════
    # Tracking mode
    # ══════════════════════════════════════════════════════════════════
    def toggle(self) -> None:
        if self.active:
            self.stop("stopped by user")
        else:
            self.start()

    def start(self) -> None:
        """Called on the Tk thread."""
        app, sky = self.app, self.sky
        if self.active:
            return
        self._apply_limits()
        if self.site is None:
            self._log("set the site in Safety Management first.", 'err'); return
        if not self.feed_on:
            self._log("turn the aircraft list on first.", 'err'); return
        if not (app.client and app.client.connected):
            self._log("not connected to the Dwarf.", 'err'); return
        if not getattr(app, "_calibrated", False):
            self._log("pointing isn't calibrated — SUN CALIBRATE, or set 'Dwarf faces', first.", 'err')
            return
        g = getattr(app, "_goto_thread", None)
        if g is not None and g.is_alive():
            self._log("a move is already running — wait for it or stop it first.", 'err'); return
        if sky.armed:
            sky.disarm("aircraft mode starting")
        sky.move_var.set(True)
        sky.return_after_track = False
        sky.arm()
        if not sky.armed:
            sky.return_after_track = True
            self._log("SKY TRACK would not arm (see the log) — not starting.", 'err')
            return
        sky.on_manual_slew = self._on_manual_slew
        self._stop = threading.Event()
        self._tries.clear(); self._skip.clear()
        self._target = None
        self.active = True
        self._status = "looking for an aircraft"
        age = sky.anchor_age()
        self._log("tracking mode on" + ("" if age is not None else
                  " — pointing has not been checked against the Sun; expect misses"))
        self._thread = threading.Thread(target=self._run, args=(self._stop,), daemon=True,
                                        name="AircraftTrack")
        self._thread.start()

    def _on_manual_slew(self) -> None:
        if self.active and not self._auto_slewing:
            self.app.root.after(0, self.stop, "manual slew")

    _auto_slewing = False

    def stop(self, reason: str = "stopped") -> None:
        """Called on the Tk thread."""
        if not self.active:
            return
        self.active = False
        self._stop.set()
        self.app._goto_stop.set()
        self.sky.on_manual_slew = None
        self.sky.return_after_track = True
        self.sky._manual_active = False
        self._stop_rec()
        if self.sky.armed and reason != "manual slew":
            self.sky.disarm("aircraft mode stopped")
        self._target = None
        self._status = f"stopped: {reason}"
        self._log(f"tracking mode off ({reason}); {self.passes} passes, {self.tracked} locked")

    def _on_tk(self, fn, *args) -> None:
        try:
            self.app.root.after(0, fn, *args)
        except Exception:
            pass

    def _start_rec(self) -> None:
        app = self.app
        if self.rec_var.get() and not getattr(app, "_recording", False):
            app._toggle_record()
            self._rec_mine = True

    def _stop_rec(self) -> None:
        app = self.app
        if self._rec_mine and getattr(app, "_recording", False):
            app._toggle_record()
        self._rec_mine = False

    def _tracking(self) -> bool:
        return self.sky.engine.state == st.TRACK

    def _wait(self, stop_evt, seconds: float) -> bool:
        """Sleep; False if stopped."""
        return not stop_evt.wait(seconds)

    def _slew(self, stop_evt, maz: float, malt: float, name: str) -> str:
        """Pause SKY TRACK, drive to (maz, malt) on a Sun-safe path, let it
        re-arm. Returns "ok", "blocked", "sun" or "stopped"."""
        app, sky = self.app, self.sky
        kind, plan = sky.plan_move(maz, malt)
        if kind == "blocked":
            return "blocked"
        corners = plan if kind == "path" else [(maz, malt)]
        self._auto_slewing = True
        sky._manual_active = True                 # holds off SKY TRACK's own re-arm
        sky._manual_t = time.monotonic()
        sky._paused = True
        time.sleep(0.2)                           # let the worker drop its frame
        sky.engine.disarm()
        sky._set_status(state="PAUSED", line2=f"aircraft mode: slewing ahead of {name}", line3="")
        try:
            app._goto_stop.clear()

            def run_path():
                for i, (pa, ph) in enumerate(corners):
                    if app._goto_stop.is_set():
                        break
                    app._goto_run(pa, ph, f"AIRCRAFT {name}")
            g = threading.Thread(target=run_path, daemon=True)
            app._goto_thread = g                  # the automatic-move Sun guard watches this
            g.start()
            while g.is_alive():
                if stop_evt.is_set():
                    app._goto_stop.set()
                time.sleep(0.05)
            if stop_evt.is_set():
                return "stopped"
            if sky._auto_tripped:
                return "sun"
            return "ok"
        finally:
            sky._manual_t = time.monotonic()      # SKY TRACK re-arms SLEW_SETTLE_S from now
            sky._manual_active = False
            self._auto_slewing = False

    def _run(self, stop_evt) -> None:
        app, sky = self.app, self.sky
        reason = None
        try:
            while not stop_evt.is_set():
                if not (app.client and app.client.connected):
                    reason = "Dwarf disconnected"; break
                if not sky.armed:
                    reason = "SKY TRACK disarmed"; break
                if self._tracking() or sky._paused or sky._returning or sky._escaping:
                    self._wait(stop_evt, 0.3)
                    continue
                if self.feed_age() > FEED_STALE_S:
                    self._status = "no ADS-B data — waiting"
                    self._wait(stop_evt, 1.0)
                    continue
                r = self.pick()
                if r is None:
                    self._target = None
                    self._status = "waiting for an aircraft worth tracking"
                    self._wait(stop_evt, 1.0)
                    continue
                ac = r["ac"]
                amb = self.plan_ambush(ac)
                if amb is None:
                    self._skip[ac.hex] = time.monotonic() + 30.0
                    continue
                maz, malt, t_pass, az, alt = amb
                self._target = ac.hex
                name = ac.name
                self._status = (f"→ {name} ({ac.type or 'aircraft'}): slewing to bearing {az:.0f}°, "
                                f"{alt:.0f}° up")
                self._log(f"{name} {ac.type} at {r['rng'] / 1000:.0f} km, {r['el']:.0f}° up, "
                          f"{r['rate']:.1f}°/s — waiting for it at bearing {az:.0f}°, {alt:.0f}° up")
                res = self._slew(stop_evt, maz, malt, name)
                if res == "stopped":
                    break
                if res == "sun":
                    reason = "Sun guard stopped a slew"; break
                if res == "blocked":
                    self._skip[ac.hex] = time.monotonic() + 60.0
                    self._log(f"{name}: no path there clears the Sun — skipped")
                    continue
                if time.time() > t_pass - 0.5:
                    self._log(f"{name}: arrived too late — trying again further ahead")
                    self._miss(ac)
                    continue
                self.passes += 1
                self._on_tk(self._start_rec)
                locked = False
                while not stop_evt.is_set() and time.time() < t_pass + PASS_WAIT_S:
                    self._status = (f"waiting for {name}: due in "
                                    f"{max(0.0, t_pass - time.time()):.0f} s")
                    if self._tracking():
                        locked = True
                        break
                    if not sky.armed:
                        break
                    time.sleep(0.1)
                if locked:
                    self.tracked += 1
                    self._tries.pop(ac.hex, None)
                    self._log(f"{name}: locked — following")
                    while not stop_evt.is_set() and self._tracking():
                        self._status = f"TRACKING {name} ({ac.type})"
                        time.sleep(0.2)
                    self._log(f"{name}: track ended")
                    self._skip[ac.hex] = time.monotonic() + 20.0
                    self._wait(stop_evt, 1.0)
                else:
                    self._log(f"{name}: did not show in the TELE view")
                    self._miss(ac)
                self._on_tk(self._stop_rec)
        except Exception as e:
            reason = f"error: {type(e).__name__}: {e}"
        finally:
            if reason is not None and self.active:
                self._on_tk(self.stop, reason)

    def _miss(self, ac) -> None:
        n = self._tries.get(ac.hex, 0) + 1
        self._tries[ac.hex] = n
        if n >= MAX_TRIES:
            self._tries.pop(ac.hex, None)
            self._skip[ac.hex] = time.monotonic() + SKIP_S
            self._log(f"{ac.name}: missed {MAX_TRIES} times — leaving it alone")
