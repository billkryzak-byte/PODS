#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pods_main.py — PODS Main shell (design doc v1.1, Section 5 "PODS Main
Screen", Fig. 3).

Phase 2 of the PODS refactor. Re-skins do.py's CombinedApp rather than
rewriting its engine: telescope connection, StreamDetector, and the whole
AutoCollect record/download/detect state machine are inherited unchanged
from do.CombinedApp. This module replaces how both the left control rail
and the right-hand panel are laid out —

    Zone B  Scope Control rail (draggable joystick pad + nudge arrows,
            speed slider, Focus +/- around an editable readout defaulting
            to 570, HOME + ZENITH one-tap gotos, gamepad status) — an
            ADVANCED drawer holds calibration, GOTO-by-coordinates, the
            compass/heading-slant readout, and camera ISP controls.
    Zone C  AutoCollect Mission panel (cycles box, START/STOP REC/STOP ALL,
            four-bar status stack, mission bar, activity feed)
    Zone D  Action dock (VIEW CLIPS / AI LABEL CLIPS / EXPORT ZIP / UPLOAD)
    Zone E  Tonight card

— plus Zone A (TELE/WIDE side by side, equal size, per the locked
"Tele/Wide layout" decision).

Zone B is a full override of dcnt.App._build() (the left rail), not a
patch — every widget attribute that periodic loops (_dr_tick,
_pointing_poll) and inherited methods (_connect, _js_scan, _focus_goto,
...) read or write is recreated here with the exact same name, verified
against a full grep inventory of dcnt.py before writing this. The
StringVar/BooleanVar state itself (ip_var, focus_var, heading_var, ...)
already lives in dcnt.App.__init__ before _build() ever runs, so none of
that needed touching — only the widgets that display/edit it.

Deliberately NOT touched: JoystickManager's physical-gamepad button
mapping (still A=autofocus/B=stop, not the doc's A=focus+/B=focus-) —
changing real button bindings without hardware here to verify against
felt like the wrong risk to take silently. The existing left-stick-slew /
trigger-speed gamepad support keeps working exactly as it does today.
"""

from __future__ import annotations

import json
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import tkinter as tk
from tkinter import ttk, messagebox, filedialog

import cv2
from PIL import Image, ImageTk

try:
    import psutil
    PSUTIL_AVAILABLE = True
except Exception:
    PSUTIL_AVAILABLE = False

import dcnt
import do
import pods_theme as pt
from engine import export_zip
from run_browser import (
    UNLABELED,
    discover_runs,
    gather_clips,
    load_cache,
    run_classification,
    save_cache,
)

APP_DIR = Path(__file__).resolve().parent
CONFIG_PATH = APP_DIR / "config.json"
EXPORTS_DIR = APP_DIR / "exports"


def load_config() -> dict:
    """All long text and thresholds live in config.json, tweakable without
    code changes (design doc Section 10). Only the keys this build actually
    reads are defined so far; unknown keys from a future version are kept
    as-is on the next save rather than dropped."""
    defaults = {
        "auto_ai_label": True,
        # "special requests" override (design doc Section 8): include raw
        # cycle recordings in the export too, not just detected clips.
        # Not surfaced in the UI on purpose -- hides in config.json.
        "include_everything": False,
        # Manual white balance (Kelvin) per lens, applied after every connect
        # and by the WB TELE / WIDE fields in ADVANCED. TELE runs astro mode,
        # at the Dwarf's 2800 K minimum; WIDE stays at a normal
        # daylight value (its clipped Sun is what SKY TRACK's Sun guard uses).
        # The Dwarf app's WB range bottoms out at 2800 K (user, 8 Dec 2026).
        "wb_kelvin": 5500,
        "wb_kelvin_wide": 5500,
    }
    try:
        data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {**defaults, **data}
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        pass
    return defaults


def save_config(cfg: dict) -> None:
    try:
        CONFIG_PATH.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    except OSError:
        pass

# Video file extensions recognised when scanning for "last detection" —
# matches engine.video_io.VIDEO_EXTENSIONS' primary case (clips are .mp4).
_CLIP_GLOB = "*.mp4"


class PodsMainApp(do.CombinedApp):
    """The PODS Main window: do.CombinedApp's engine, Fig. 3's layout."""

    def _open_run_browser(self) -> None:
        """Override do.CombinedApp's target: launch the new Clip Vault
        (Phase 4, Section 9) instead of run_browser.py directly. Both the
        action dock's VIEW CLIPS button and the top-bar '📁 CLIP RUNS'
        shortcut do.CombinedApp.__init__ adds automatically go through
        this one method, so overriding it here is enough to repoint both."""
        script = APP_DIR / "clip_vault.py"
        if not script.exists():
            self._log_ui(f"❌ clip_vault.py not found next to {Path(__file__).name}", 'err')
            return
        try:
            subprocess.Popen([sys.executable, str(script)], cwd=str(APP_DIR))
        except Exception as e:
            self._log_ui(f"❌ couldn't launch Clip Vault: {e}", 'err')

    def _on_cameras_open(self) -> None:
        """Extend dcnt.App: once both lens feeds have been told to open
        (dcnt.App._on_cameras_open starts both video panes), give the ISP a
        moment to settle, then force manual white balance to 5500K on both
        TELE and WIDE — a known, consistent color temperature beats each
        lens landing on its own auto-WB guess."""
        super()._on_cameras_open()
        # Video technique first, then WB: the Dwarf keeps WB per technique and
        # a recording start switches photo -> video (see dwarf_protocol).
        self.root.after(3000, self._pm_video_tech)
        self.root.after(5000, self._pm_force_white_balance)
        self.root.after(6500, self._pm_apply_filter)
        self.root.after(7000, self._pm_apply_image)

    def _log_ui(self, msg, tag=None):
        """Also keep every Dwarf log line in app/logs/pods_<start>.log, with a
        timestamp, so what the Dwarf was sent and what it answered can be read
        after the fact (11 Dec 2026: a white-balance change at record start
        left no record anywhere)."""
        super()._log_ui(msg, tag)
        try:
            f = getattr(self, "_pm_logf", None)
            if f is None:
                d = APP_DIR / "logs"
                d.mkdir(exist_ok=True)
                f = self._pm_logf = open(d / f"pods_{datetime.now():%Y%m%d-%H%M%S}.log",
                                         "a", encoding="utf-8", buffering=1)
            f.write(f"{datetime.now():%H:%M:%S.%f}"[:-3] + " " + str(msg) + "\n")
        except Exception:
            pass

    def _pm_video_tech(self) -> None:
        if self.client and self.client.connected:
            self._send(dcnt.cmd_switch_shooting_tech(dcnt.SHOOTING_TECH_VIDEO),
                       "→ SWITCH_SHOOTING_TECH 4 = video (TELE)")

    def _pm_wb_kelvin(self, key: str = "wb_kelvin") -> int:
        try:
            return int(load_config().get(key, 5500))
        except (TypeError, ValueError):
            return 5500

    def _pm_apply_wb_entry(self) -> None:
        """ADVANCED → WB TELE / WIDE → SET: save both values and apply them."""
        vals = {}
        for key, var, name in (("wb_kelvin", self._pm_wb_var, "TELE"),
                               ("wb_kelvin_wide", self._pm_wb_wide_var, "WIDE")):
            try:
                k = int(float(var.get()))
            except (TypeError, ValueError):
                self._log_ui(f"⚠ WB {name}: enter a number of Kelvin, e.g. 2800", 'err'); return
            if not 2800 <= k <= 10000:
                self._log_ui(f"⚠ WB {name} {k}K out of range (Dwarf minimum 2800, max 10000)", 'err'); return
            vals[key] = k
        cfg = load_config()
        cfg.update(vals)
        save_config(cfg)
        self._pm_force_white_balance(vals["wb_kelvin"], vals["wb_kelvin_wide"])

    def _pm_image_val(self, key: str) -> int:
        try:
            v = int(load_config().get(key, 0))
        except (TypeError, ValueError):
            v = 0
        return max(dcnt.IMAGE_PARAM_MIN, min(dcnt.IMAGE_PARAM_MAX, v))

    def _pm_apply_image(self, save: bool = False) -> None:
        """TELE contrast + saturation via the camera-params command (16703).
        save=True stores the slider values first (SET button); on connect the
        saved values are re-sent so a power cycle can't undo them."""
        if save:
            vals = {}
            for key, var, name in (("tele_contrast", self._pm_con_var, "contrast"),
                                   ("tele_saturation", self._pm_sat_var, "saturation")):
                try:
                    v = int(float(var.get()))
                except (TypeError, ValueError):
                    self._log_ui(f"⚠ {name}: enter a number from -100 to 100 (0 = default)", 'err'); return
                if not dcnt.IMAGE_PARAM_MIN <= v <= dcnt.IMAGE_PARAM_MAX:
                    self._log_ui(f"⚠ {name} {v} out of range (-100 to 100)", 'err'); return
                vals[key] = v
            cfg = load_config()
            cfg.update(vals)
            save_config(cfg)
        if not (self.client and self.client.connected):
            return
        c, s = self._pm_image_val("tele_contrast"), self._pm_image_val("tele_saturation")
        self._send(dcnt.cmd_param_set_int(dcnt.PARAM_ID_TELE_CONTRAST, c),
                   f"→ PARAM contrast {c} (TELE)")
        self._send(dcnt.cmd_param_set_int(dcnt.PARAM_ID_TELE_SATURATION, s),
                   f"→ PARAM saturation {s} (TELE)")

    def _on_telemetry(self, kind, val):
        if kind == 'param':
            self.root.after(0, self._pm_on_param, val)
            return
        super()._on_telemetry(kind, val)

    def _pm_on_param(self, val) -> None:
        """Show the exposure/gain the TELE is actually using (auto or manual),
        from the Dwarf's own CMD_NOTIFY_GENERAL_INT_PARAM echo."""
        pid, mode, value = val
        if pid == 0x0101000000000001:
            lbl = dict(dcnt.EXP_TABLE).get(value, f"index {value}")
            self._pm_expgain["exp"] = ("manual" if mode == 1 else "auto", lbl)
        elif pid == 0x0101000000000002:
            self._pm_expgain["gain"] = ("manual" if mode == 1 else "auto", value)
        else:
            return
        e, g = self._pm_expgain["exp"], self._pm_expgain["gain"]
        parts = []
        if e:
            parts.append(f"{e[0]} {e[1]}")
        if g:
            parts.append(f"gain {g[1]}" if g[0] == "manual" else "gain auto")
        try:
            self._pm_expgain_lbl.configure(text="camera: " + " · ".join(parts))
        except Exception:
            pass

    def _pm_set_gain(self) -> None:
        try:
            g = int(float(self._pm_gain_var.get()))
        except (TypeError, ValueError):
            self._log_ui("⚠ Gain: enter a number from 0 to 240", 'err'); return
        if not 0 <= g <= dcnt.GAIN_MAX:
            self._log_ui(f"⚠ Gain {g} out of range (0-240; higher values black out the image)", 'err')
            return
        self.gain_idx_var.set(g)
        self._set_gain()

    def _pm_auto_exposure(self) -> None:
        """Return TELE exposure and gain to auto (SET_EXP_MODE 0)."""
        if not (self.client and self.client.connected):
            return
        self._isp["exp_mode"] = 0
        self._send(dcnt.cmd_set_exp_mode(0), "→ SET_EXP_MODE auto (exposure + gain)")
        # The Dwarf echoes the exposure but not the gain when going to auto.
        self._pm_expgain["gain"] = ("auto", None)

    def _pm_filter_name(self) -> str:
        v = load_config().get("tele_ircut")
        return {0: "saved: VIS", 1: "saved: ASTRO"}.get(v, "not set")

    def _pm_set_filter(self, value: int) -> None:
        """ADVANCED → Filter: save and apply the TELE filter (IR-cut)."""
        cfg = load_config()
        cfg["tele_ircut"] = int(value)
        save_config(cfg)
        try:
            self._pm_filter_lbl.config(text=self._pm_filter_name())
        except Exception:
            pass
        self._pm_apply_filter()

    def _pm_apply_filter(self) -> None:
        v = load_config().get("tele_ircut")
        if v not in (0, 1) or not (self.client and self.client.connected):
            return
        name = "ASTRO (IR pass)" if v == 1 else "VIS (IR cut)"
        self._send(dcnt.cmd_set_ircut(v), f"→ SET_IRCUT {v} = {name} (TELE)")
        self.root.after(1500, lambda: self._send(dcnt.cmd_get_ircut(), "→ GET_IRCUT (TELE)"))

    def _pm_force_white_balance(self, kelvin: "int | None" = None,
                                kelvin_wide: "int | None" = None) -> None:
        if kelvin is None:
            kelvin = self._pm_wb_kelvin("wb_kelvin")
        if kelvin_wide is None:
            kelvin_wide = self._pm_wb_kelvin("wb_kelvin_wide")
        if not (self.client and self.client.connected):
            return
        # TELE goes through the camera-params command: the legacy
        # SET_WB_MODE/SET_WB_CT pair is overridden with 7500 K whenever a
        # recording starts (see dwarf_protocol.cmd_param_set_wb).
        self._send(dcnt.cmd_param_set_wb(kelvin), f"→ PARAM_SET_WB manual {kelvin}K (TELE)")
        # WIDE's white-balance IDs (verified against protocol.proto) are NOT
        # a +2000 offset from tele's, unlike OPEN_CAMERA — an earlier version
        # of this used the extrapolated-but-wrong 12025/12029, which actually
        # collided with CMD_CAMERA_WIDE_START/STOP_TIMELAPSE_PHOTO and was
        # very likely why the Dwarf ended up in time-lapse mode.
        self._send(dcnt.cmd_wide_set_wb_mode(1), "→ SET_WB_MODE 1 (WIDE, legacy)")
        self._send(dcnt.cmd_wide_set_wb_ct(kelvin_wide), f"→ SET_WB_CT {kelvin_wide}K (WIDE, legacy)")

    def __init__(self, root: tk.Tk):
        self._session_start_mono = time.monotonic()
        self._session_start_wall = datetime.now()
        self._ai_labeled_count = 0
        self._ai_label_running = False
        self._export_running = False
        self._pm_detect_running = False
        self._pm_detect_stop = threading.Event()
        self._pm_detect_file_idx = 0
        self._pm_detect_file_total = 0
        self._pm_last_progress_feed = 0.0
        self._pm_last_ac_active = False
        self._feed_seen: set[str] = set()
        self._last_thumb_path: "Path | None" = None
        self._thumb_photo = None  # keep a reference so Tk doesn't GC it

        super().__init__(root)
        self.root.title("PODS  ·  ProPixel Optical Detection System")

        # do.CombinedApp.__init__ auto-adds a "📁 CLIP RUNS" shortcut to the
        # top bar right after Zone B is built (it does the same for do.py's
        # own screen) — removed here per feedback; VIEW CLIPS in the right
        # rail already covers this.
        for w in self._top_bar.winfo_children():
            if isinstance(w, tk.Button) and "CLIP RUNS" in w.cget("text"):
                w.destroy()

        # Locked decision (Section 12): focus default 570, not do.py's 575.
        self._focus_autoset_target = 570

        # Gamepad slews pause an armed SKY TRACK (keyboard and nudge buttons
        # go through _joy_start/_joy_stop and _pm_nudge_press below).
        _on, _off = self._js.on_motion, self._js.on_motion_stop

        def _gp_motion(a, v, _on=_on):
            self._pm_skytrack_slew(True)
            _on(a, v)

        def _gp_stop(_off=_off):
            self._pm_skytrack_slew(False)
            _off()
        self._js.on_motion, self._js.on_motion_stop = _gp_motion, _gp_stop

        self._pm_wire_activity_feed()
        self._pm_refresh_loop()
        self._pm_gamepad_rescan_loop()

    # ==================================================================
    # Zone B — Scope Control rail (replaces dcnt.App._build()'s left rail)
    # ==================================================================
    def _build(self) -> None:
        top = tk.Frame(self.root, bg=pt.BG, pady=3)
        top.pack(fill='x', padx=8)
        self._top_bar = top
        tk.Label(top, text="🔭 ProPixel Optical Detection System", font=pt.FT, fg=pt.CYAN,
                bg=pt.BG).pack(side='left')
        tk.Checkbutton(top, text="Equal panes", variable=self.equal_panes_var,
                       font=pt.FS, fg=pt.TXT, bg=pt.BG, selectcolor=dcnt.ACCENT,
                       activebackground=pt.BG, activeforeground=pt.TXTBR,
                       bd=0, highlightthickness=0).pack(side='left', padx=14)
        self._status_lbl = tk.Label(top, textvariable=self.status_var, font=pt.FS,
                                    fg=pt.RED, bg=pt.BG)
        self._status_lbl.pack(side='right', padx=8)
        tk.Label(top, text="Esc / F11 = fullscreen", font=pt.FS,
                 fg='#334155', bg=pt.BG).pack(side='right', padx=10)

        main = tk.Frame(self.root, bg=pt.BG)
        main.pack(fill='both', expand=True)
        # Left rail matches the right rail's width (480) per feedback.
        main.columnconfigure(0, weight=0, minsize=480)
        main.columnconfigure(1, weight=1)
        main.rowconfigure(0, weight=1)

        left_outer = tk.Frame(main, bg=pt.BG, width=480)
        left_outer.grid(row=0, column=0, sticky='ns')
        left_outer.grid_propagate(False)

        # No visible scrollbar here (feedback: left rail should read as a
        # fixed panel, not a scroll area) — mouse-wheel scrolling stays
        # live so the collapsible ADVANCED drawer is still reachable if
        # its contents ever push past the window's bottom.
        canvas = tk.Canvas(left_outer, bg=pt.BG, highlightthickness=0, width=480)
        left = tk.Frame(canvas, bg=pt.BG)
        left.bind('<Configure>',
                 lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=left, anchor='nw', width=478)
        canvas.pack(side='left', fill='both', expand=True)
        canvas.bind('<Enter>', lambda e: canvas.bind_all(
            '<MouseWheel>', lambda ev: canvas.yview_scroll(int(-ev.delta / 120), 'units')))
        canvas.bind('<Leave>', lambda e: canvas.unbind_all('<MouseWheel>'))

        # Video column — stacked top/bottom (design decision: two side-by-side
        # panes read too small at a glance). _swap_video_panes() (Zone A,
        # above) swaps these for overlay-aware panes right after _build()
        # returns, keeping the same stacked grid positions.
        right = tk.Frame(main, bg=pt.BG)
        right.grid(row=0, column=1, sticky='nsew')
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        self.tele_pane = dcnt.VideoPane(right, "TELE  ·  ch0/stream0",
                                        dcnt.STREAM_TELE_PATH, self.log_q)
        self.tele_pane.frame.grid(row=0, column=0, sticky='nsew', padx=3, pady=(3, 2))
        self.wide_pane = dcnt.VideoPane(right, "WIDE  ·  ch1/stream0",
                                        dcnt.STREAM_WIDE_PATH, self.log_q)
        self.wide_pane.frame.grid(row=1, column=0, sticky='nsew', padx=3, pady=(2, 3))

        # Registry of the left-rail control sections, keyed by title — do.py's
        # _collect_lock_frames() prefix-matches against this so AutoCollect can
        # still lock CONNECTION/JOYSTICK/FOCUS.
        self._rail_sections = {}

        def panel(title):
            self._sec(left, title)
            p = tk.Frame(left, bg=pt.PANEL); p.pack(fill='x', pady=(0, 2))
            self._rail_sections[title] = p
            return p

        # ── CONNECTION (compact — kept visible, it's the essential first step) ──
        c = panel("CONNECTION")
        r1 = tk.Frame(c, bg=pt.PANEL); r1.pack(fill='x', pady=2)
        tk.Label(r1, text="IP", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left', padx=(8, 3))
        self._ip_combo = ttk.Combobox(r1, textvariable=self.ip_var, font=pt.FS,
                                      width=14, values=self._ip_history)
        self._ip_combo.pack(side='left', padx=2)
        self._ip_combo.bind('<<ComboboxSelected>>', lambda e: self._ip_combo.selection_clear())
        self._conn_btn = self._btn(r1, "CONNECT", self._connect, dcnt.ACCENT, side='left', padx=2)
        self._disc_btn = self._btn(r1, "DISC", self._disconnect, '#7f1d1d',
                                   side='left', padx=2, state='disabled')
        self._shutdown_btn = self._btn(r1, "⏻", self._shutdown_dwarf, '#450a0a',
                                       side='left', padx=2, state='disabled')
        tele = tk.Frame(c, bg=pt.PANEL); tele.pack(fill='x', pady=(2, 4))
        for lbl, var in [("Focus", self.focus_var), ("Batt", self.battery_var),
                         ("Temp", self.temp_var), ("Mode", self.mode_var)]:
            cell = tk.Frame(tele, bg=pt.PANEL); cell.pack(side='left', expand=True, fill='x')
            tk.Label(cell, text=lbl, font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack()
            val_lbl = tk.Label(cell, textvariable=var, font=pt.FSB, fg=dcnt.YELLOW, bg=pt.PANEL)
            val_lbl.pack()
            if lbl == "Temp":
                self._temp_lbl = val_lbl
                self._temp_flash_job = None
                self._temp_flash_on = False

        # ── JOYSTICK: nudges + speed slider + gamepad status ──
        j = panel("JOYSTICK  (primary control)")
        nudge = tk.Frame(j, bg=pt.PANEL); nudge.pack(pady=(8, 4))
        self._pm_nudge(nudge, "▲", dcnt.ANGLE_UP, 0, 1)
        self._pm_nudge(nudge, "◀", dcnt.ANGLE_LEFT, 1, 0)
        tk.Button(nudge, text="■", font=('Consolas', 11, 'bold'), bg=pt.PURPLE, fg='white',
                 width=2, height=1, relief='flat', activebackground='#6d28d9',
                 command=self._stop_all).grid(row=1, column=1, padx=2, pady=2)
        self._pm_nudge(nudge, "▶", dcnt.ANGLE_RIGHT, 1, 2)
        self._pm_nudge(nudge, "▼", dcnt.ANGLE_DOWN, 2, 1)
        tk.Label(nudge, text="nudge", font=pt.FS, fg='#334155', bg=pt.PANEL).grid(
            row=3, column=0, columnspan=3, pady=(2, 0))

        speed_row = tk.Frame(j, bg=pt.PANEL); speed_row.pack(fill='x', padx=8, pady=(2, 4))
        tk.Label(speed_row, text="Speed", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left')
        tk.Scale(speed_row, from_=0, to=len(dcnt.SPEED_LABELS) - 1, orient='horizontal',
                variable=self.speed_idx_var, showvalue=False, length=140,
                bg=pt.PANEL, fg=pt.TXT, troughcolor='#050810', highlightthickness=0,
                bd=0, sliderrelief='flat', activebackground=pt.CYAN).pack(
            side='left', padx=6, fill='x', expand=True)
        self._pm_speed_lbl = tk.Label(speed_row, text=dcnt.SPEED_LABELS[self.speed_idx_var.get()],
                                      font=pt.FS, fg=pt.TXTBR, bg=pt.PANEL, width=10, anchor='e')
        self._pm_speed_lbl.pack(side='left')
        self.speed_idx_var.trace_add('write', self._pm_on_speed_changed)

        js_row = tk.Frame(j, bg=pt.PANEL); js_row.pack(fill='x', padx=8, pady=(2, 2))
        self._js_status_var = tk.StringVar(value="No joystick connected")
        tk.Label(js_row, textvariable=self._js_status_var, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                anchor='w', wraplength=340, justify='left').pack(
            side='left', fill='x', expand=True)
        self._btn(js_row, "🔍 SCAN", self._js_scan, pt.BTNBG, side='right', padx=(6, 0))
        self._js_debug_var = tk.StringVar(value="")
        tk.Label(j, textvariable=self._js_debug_var, font=pt.FS, fg='#0ea5e9', bg=pt.PANEL,
                anchor='w').pack(fill='x', padx=8, pady=(0, 4))

        # ── FOCUS: +/- around an editable numeric readout, default 570 ──
        f = panel("FOCUS")
        fr = tk.Frame(f, bg=pt.PANEL); fr.pack(pady=4)
        bm = tk.Button(fr, text=" − ", font=('Consolas', 14, 'bold'), bg=pt.BTNBG, fg=pt.TXTBR,
                      relief='flat', activebackground=dcnt.ACCENT, cursor='hand2')
        bm.pack(side='left', padx=2)
        bm.bind('<ButtonPress-1>', lambda e: self._focus_hold_start(dcnt.FOCUS_NEAR))
        bm.bind('<ButtonRelease-1>', lambda e: self._focus_hold_stop())
        self._focus_goto_entry = tk.Entry(
            fr, font=pt.F_HUD, width=6, justify='center', bg=pt.BTNBG, fg=pt.TXTBR,
            insertbackground=pt.TXTBR, relief='flat', bd=3)
        self._focus_goto_entry.insert(0, "570")
        self._focus_goto_entry.pack(side='left', padx=6)
        self._focus_goto_entry.bind('<Return>', lambda e: self._focus_goto())
        self._focus_goto_entry.bind('<FocusIn>', self._pm_focus_entry_prefill)
        bp = tk.Button(fr, text=" + ", font=('Consolas', 14, 'bold'), bg=pt.BTNBG, fg=pt.TXTBR,
                      relief='flat', activebackground=dcnt.ACCENT, cursor='hand2')
        bp.pack(side='left', padx=2)
        bp.bind('<ButtonPress-1>', lambda e: self._focus_hold_start(dcnt.FOCUS_FAR))
        bp.bind('<ButtonRelease-1>', lambda e: self._focus_hold_stop())
        tk.Label(f, text="hold ± to move · Enter to set position · no AutoFocus",
                font=pt.FS, fg='#334155', bg=pt.PANEL, wraplength=270,
                justify='center').pack(pady=(0, 4))

        # ── ADVANCED drawer: calibration, GOTO-by-coordinates, compass,
        # camera ISP — the full dcnt toolset, closed by default, never
        # required (design doc Section 1 + Zone B). ──
        self._rail_collapsibles = []
        adv = self._csec(left, "ADVANCED")
        self._pm_build_advanced(adv)
        self._rail_collapse_all(True)  # closed by default — never required

        # ── LOG (kept visible — connection/GOTO warnings surface here and
        # would otherwise be silent behind the collapsed ADVANCED drawer) ──
        lh = tk.Frame(left, bg=pt.BG); lh.pack(fill='x', pady=(7, 0))
        tk.Label(lh, text="── LOG ──", font=pt.FSB, fg=pt.CYAN, bg=pt.BG).pack(side='left')
        self._btn(lh, "CLEAR", self._clear_log, pt.BTNBG, side='right')
        self.log_txt = tk.Text(
            left, font=pt.FS, bg='#050810', fg='#64748b',
            insertbackground=pt.TXTBR, relief='flat', bd=0, wrap='word', height=6)
        self.log_txt.pack(fill='both', expand=False, pady=(0, 4))
        self.log_txt.tag_config('tx', foreground='#38bdf8')
        self.log_txt.tag_config('rx', foreground='#4ade80')
        self.log_txt.tag_config('err', foreground='#f87171')
        self.log_txt.tag_config('info', foreground='#94a3b8')
        self.log_txt.configure(state='disabled')
        self._log_ui("PODS ready.", 'info')
        self._log_ui("Enter STA IP and CONNECT — feeds auto-start.", 'info')
        if not dcnt.WS_AVAILABLE:
            self._log_ui("⚠ pip install websockets", 'err')
        if not dcnt.PIL_AVAILABLE:
            self._log_ui("⚠ embedded video needs: pip install pillow", 'err')

    def _pm_build_advanced(self, adv) -> None:
        """The full research-grade rail, unchanged behavior, tucked away."""
        # Calibration — two rows (inputs, then buttons) since the 286px-wide
        # ADVANCED drawer is narrower than dcnt's original ~300px+ rail and
        # all five controls no longer fit comfortably on one line.
        cal = tk.Frame(adv, bg=pt.PANEL); cal.pack(fill='x', pady=(4, 1), padx=4)
        tk.Label(cal, text="Cal", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left', padx=(4, 2))
        tk.Label(cal, text="hdg", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left')
        tk.Entry(cal, textvariable=self.cal_hdg_var, font=pt.FS, bg=pt.BTNBG, fg=pt.TXTBR,
                insertbackground=pt.TXTBR, width=5, relief='flat', bd=3).pack(side='left', padx=2)
        tk.Label(cal, text="slant", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left')
        tk.Entry(cal, textvariable=self.cal_slant_var, font=pt.FS, bg=pt.BTNBG, fg=pt.TXTBR,
                insertbackground=pt.TXTBR, width=5, relief='flat', bd=3).pack(side='left', padx=2)
        cal_btns = tk.Frame(adv, bg=pt.PANEL); cal_btns.pack(fill='x', pady=(0, 2), padx=4)
        self._btn(cal_btns, "CALIBRATE", self._pointing_calibrate, dcnt.ACCENT, side='left', padx=(4, 3))
        self._btn(cal_btns, "AUTO CAL", self._pointing_autocal, '#0e7490', side='left', padx=2)

        # GOTO by coordinates
        go = tk.Frame(adv, bg=pt.PANEL); go.pack(fill='x', pady=(1, 4), padx=4)
        tk.Label(go, text="Go", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left', padx=(4, 2))
        tk.Label(go, text="hdg", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left')
        tk.Entry(go, textvariable=self.goto_hdg_var, font=pt.FS, bg=pt.BTNBG, fg=pt.TXTBR,
                insertbackground=pt.TXTBR, width=5, relief='flat', bd=3).pack(side='left', padx=2)
        tk.Label(go, text="slant", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left')
        tk.Entry(go, textvariable=self.goto_slant_var, font=pt.FS, bg=pt.BTNBG, fg=pt.TXTBR,
                insertbackground=pt.TXTBR, width=5, relief='flat', bd=3).pack(side='left', padx=2)
        self._btn(go, "GOTO", self._pointing_goto, '#065f46', side='left', padx=3)

        # Compass + heading/slant readout (still updated every _dr_tick(),
        # just not surfaced outside this drawer).
        ptop = tk.Frame(adv, bg=pt.PANEL); ptop.pack(fill='x', pady=2, padx=4)
        self._compass = dcnt.CompassWidget(ptop)
        self._compass.pack(side='left', padx=(4, 6), pady=2)
        readout = tk.Frame(ptop, bg=pt.PANEL); readout.pack(side='left', fill='x', expand=True)
        for lbl, var, col in [("HEADING (mag)", self.heading_var, dcnt.ACLT),
                              ("SLANT (off horiz)", self.slant_var, pt.GREEN)]:
            cell = tk.Frame(readout, bg=pt.PANEL); cell.pack(fill='x', anchor='w', pady=1)
            tk.Label(cell, text=lbl, font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w').pack(fill='x')
            tk.Label(cell, textvariable=var, font=('Consolas', 13, 'bold'),
                    fg=col, bg=pt.PANEL, anchor='w').pack(fill='x')
        tk.Label(readout, textvariable=self.rawpos_var, font=pt.FS, fg='#475569',
                bg=pt.PANEL, anchor='w').pack(fill='x', pady=(2, 0))

        # Camera (record-to-SD + ISP) — a second REC control also exists in
        # the ADVANCED drawer of the right-hand panel (do.CombinedApp's own
        # _build_capture_block); this one is dcnt's original, kept so
        # self._rec_btn still exists for anything that references it.
        cam = tk.Frame(adv, bg=pt.PANEL); cam.pack(fill='x', pady=(4, 2), padx=4)
        capr = tk.Frame(cam, bg=pt.PANEL); capr.pack(fill='x', pady=2)
        recf, self._rec_btn = self._sq_btn(capr, "●\nREC", self._toggle_record, '#7f1d1d')
        recf.pack(side='left', padx=(4, 4))
        tk.Label(capr, text="record → Dwarf 3 SD", font=pt.FS, fg='#475569',
                bg=pt.PANEL).pack(side='left', padx=6)
        iq = tk.Frame(cam, bg=pt.PANEL); iq.pack(fill='x', pady=2)
        # TELE contrast + saturation, -100..+100 (0 = Dwarf default), sent via
        # the camera-params command, saved to config.json and re-applied after
        # every connect. One SET applies both.
        self._pm_con_var = tk.StringVar(value=str(self._pm_image_val("tele_contrast")))
        self._pm_sat_var = tk.StringVar(value=str(self._pm_image_val("tele_saturation")))
        tk.Label(iq, text="Image", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).grid(
            row=0, column=0, padx=(4, 2), sticky='e')
        imr = tk.Frame(iq, bg=pt.PANEL)
        imr.grid(row=0, column=1, padx=2, pady=1, sticky='w')
        for lbl, var in (("CON", self._pm_con_var), ("SAT", self._pm_sat_var)):
            tk.Label(imr, text=lbl, font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left', padx=(0, 2))
            im_e = tk.Entry(imr, textvariable=var, font=pt.FS, width=5,
                            justify='center', bg=pt.BTNBG, fg=pt.TXTBR,
                            insertbackground=pt.TXTBR, relief='flat', bd=2)
            im_e.pack(side='left', padx=(0, 6))
            im_e.bind('<Return>', lambda e: self._pm_apply_image(save=True))
        self._btn(iq, "SET", lambda: self._pm_apply_image(save=True), dcnt.ACCENT,
                  side=None).grid(row=0, column=2, padx=2)
        # Manual white balance in Kelvin for TELE + WIDE (saved to config.json
        # and re-applied after every connect). Replaces dcnt's fixed
        # "WB 5000K" checkbox.
        tk.Label(iq, text="WB K", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).grid(
            row=1, column=0, padx=(4, 2), sticky='e')
        wbr = tk.Frame(iq, bg=pt.PANEL)
        wbr.grid(row=1, column=1, padx=2, pady=1, sticky='w')
        self._pm_wb_var = tk.StringVar(value=str(self._pm_wb_kelvin("wb_kelvin")))
        self._pm_wb_wide_var = tk.StringVar(value=str(self._pm_wb_kelvin("wb_kelvin_wide")))
        for lbl, var in (("TELE", self._pm_wb_var), ("WIDE", self._pm_wb_wide_var)):
            tk.Label(wbr, text=lbl, font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left', padx=(0, 2))
            wb_e = tk.Entry(wbr, textvariable=var, font=pt.FS, width=5,
                            justify='center', bg=pt.BTNBG, fg=pt.TXTBR,
                            insertbackground=pt.TXTBR, relief='flat', bd=2)
            wb_e.pack(side='left', padx=(0, 6))
            wb_e.bind('<Return>', lambda e: self._pm_apply_wb_entry())
        self._btn(iq, "SET", self._pm_apply_wb_entry, dcnt.ACCENT, side=None).grid(row=1, column=2, padx=2)
        # TELE filter: VIS (IR-cut) / ASTRO (IR pass). Saved to config.json and
        # re-applied after every connect, so a Dwarf power cycle can't undo it.
        tk.Label(iq, text="Filter", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).grid(
            row=2, column=0, padx=(4, 2), sticky='e')
        flr = tk.Frame(iq, bg=pt.PANEL)
        flr.grid(row=2, column=1, columnspan=2, padx=2, pady=1, sticky='w')
        self._btn(flr, "VIS", lambda: self._pm_set_filter(dcnt.IRCUT_CUT), dcnt.ACCENT, side='left')
        self._btn(flr, "ASTRO", lambda: self._pm_set_filter(dcnt.IRCUT_PASS), dcnt.ACCENT, side='left')
        self._btn(flr, "?", lambda: self._send(dcnt.cmd_get_ircut(), "→ GET_IRCUT (TELE)"),
                  dcnt.ACCENT, side='left')
        self._pm_filter_lbl = tk.Label(flr, text=self._pm_filter_name(), font=pt.FS,
                                       fg=pt.TXT, bg=pt.PANEL)
        self._pm_filter_lbl.pack(side='left', padx=4)

        # ── Exposure + Gain ──
        # These are the two the device demonstrably acts on (the reference
        # client drives both, and VALID_PAIRS documents the device echoing
        # them back via CMD_NOTIFY_TELE_SET_PARAM). They can't reuse the
        # Contrast row's plain numeric Scale: the device's own indices are
        # sparse and meaningless to read (exposure steps by 3, gain jumps
        # 3->6), so each slider runs over TABLE POSITIONS and shows the
        # human label — "1/500s", "150" — while _set_exposure/_set_gain map
        # the position back through the table on the way out.
        # Verified 8 Dec 2026: the TELE SET_EXP_MODE/SET_EXP/SET_GAIN commands
        # work on this firmware and survive a recording start/stop. Manual
        # exposure also freezes gain; AUTO (exp mode 0) returns both to auto.
        self._pm_index_slider(
            cam, "Exposure", self.exp_idx_var, dcnt.EXP_LABELS, self._set_exposure)
        gr = tk.Frame(cam, bg=pt.PANEL); gr.pack(fill='x', pady=1)
        tk.Label(gr, text="Gain", font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                width=9, anchor='e').pack(side='left', padx=(4, 2))
        self._pm_gain_var = tk.StringVar(value="")
        g_e = tk.Entry(gr, textvariable=self._pm_gain_var, font=pt.FS, width=5,
                       justify='center', bg=pt.BTNBG, fg=pt.TXTBR,
                       insertbackground=pt.TXTBR, relief='flat', bd=2)
        g_e.pack(side='left', padx=2)
        g_e.bind('<Return>', lambda e: self._pm_set_gain())
        tk.Label(gr, text="0-240", font=pt.FS, fg='#475569', bg=pt.PANEL).pack(side='left', padx=2)
        self._btn(gr, "SET", self._pm_set_gain, dcnt.ACCENT, side='left', padx=2)
        self._btn(gr, "AUTO", self._pm_auto_exposure, dcnt.ACCENT, side='left', padx=2)
        self._pm_expgain_lbl = tk.Label(cam, text="camera: waiting for Dwarf", font=pt.FS,
                                        fg='#475569', bg=pt.PANEL, anchor='w')
        self._pm_expgain_lbl.pack(fill='x', padx=(8, 4))
        self._pm_expgain = {"exp": None, "gain": None}

    def _pm_index_slider(self, parent, name, var, labels, on_set) -> None:
        """A slider over positions in a device lookup table, showing the
        human label for the selected position rather than the raw index.
        Used by Exposure and Gain, whose device indices are sparse and not
        meaningful to read off a scale."""
        row = tk.Frame(parent, bg=pt.PANEL); row.pack(fill='x', pady=1)
        tk.Label(row, text=name, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                width=9, anchor='e').pack(side='left', padx=(4, 2))
        val_lbl = tk.Label(row, text=labels[var.get()], font=pt.FSB, fg=dcnt.YELLOW,
                          bg=pt.PANEL, width=8, anchor='w')
        tk.Scale(row, from_=0, to=len(labels) - 1, orient='horizontal',
                variable=var, showvalue=False, length=150,
                bg=pt.PANEL, fg=pt.TXT, troughcolor='#050810',
                highlightthickness=0, bd=0, sliderrelief='flat',
                activebackground=dcnt.ACLT).pack(side='left', padx=2)
        val_lbl.pack(side='left', padx=(4, 2))
        # trace rather than the Scale's own command= so the readout also
        # tracks programmatic changes to the var, not just mouse drags.
        var.trace_add('write',
                     lambda *_a: val_lbl.configure(text=labels[max(0, min(len(labels) - 1, var.get()))]))
        self._btn(row, "SET", on_set, dcnt.ACCENT, side='left', padx=2)

    # ------------------------------------------------------------------
    # Nudge callbacks — deliberately work during an active AutoCollect
    # mission (feedback: the operator needs to be able to reposition the
    # scope with the nudge buttons or a physical gamepad while a mission
    # is recording, not just before/after it).
    # ------------------------------------------------------------------
    def _pm_nudge(self, parent, txt, angle, row, col) -> tk.Button:
        b = tk.Button(parent, text=txt, font=('Consolas', 11, 'bold'),
                     bg=pt.BTNBG, fg=pt.TXTBR, width=2, height=1, relief='flat',
                     activebackground=dcnt.ACCENT)
        b.grid(row=row, column=col, padx=2, pady=2)
        b.bind('<ButtonPress-1>', lambda e, a=angle: self._pm_nudge_press(a))
        b.bind('<ButtonRelease-1>', lambda e: self._pm_nudge_release())
        return b

    def _pm_nudge_press(self, angle: float) -> None:
        # Manual input pauses SKY TRACK; it re-arms when the slew ends.
        self._pm_skytrack_slew(True)
        idx = self.speed_idx_var.get()
        vector = dcnt.VECTORS[idx]
        self._motion_set(angle, vector)
        self._send(dcnt.cmd_joystick(angle, vector, dcnt.SPEED_FIELD),
                  f"→ JOYSTICK nudge angle={angle:.0f}° ({dcnt.SPEED_LABELS[idx]})")

    def _pm_nudge_release(self) -> None:
        self._joy_stop()

    def _pm_skytrack_slew(self, active: bool) -> None:
        st = getattr(self, "_skytrack", None)
        if st is not None:
            if active:
                st.cancel_calibration()
            st.manual_slew(active)

    def _joy_start(self, angle: float):          # keyboard arrows / WASD
        self._pm_skytrack_slew(True)
        super()._joy_start(angle)

    def _joy_stop(self):
        super()._joy_stop()
        self._pm_skytrack_slew(False)

    def _pm_on_speed_changed(self, *_args) -> None:
        idx = self.speed_idx_var.get()
        self._pm_speed_lbl.configure(text=dcnt.SPEED_LABELS[idx])

    def _js_update_list(self, names: "list[str]") -> None:
        """Override dcnt.App: no picker UI here (feedback: a dropdown read
        as clutter for what's almost always exactly one gamepad) — just
        auto-connect the first stick found, every scan, not only the very
        first one at startup, and show its name as plain status text.
        _pm_gamepad_rescan_loop only re-scans while nothing is connected,
        so this never fights an already-active connection."""
        if names:
            first = names[0]
            if first != getattr(self, "_js_connected_name", None):
                self._js_connected_name = first
                self._js.connect(0)
            self._js_status_var.set(f"🎮 Connected: {first}")
        else:
            self._js_connected_name = None
            self._js_status_var.set("No joysticks found — pair BT gamepad then click 🔍 SCAN")

    def _pm_focus_entry_prefill(self, _event=None) -> None:
        cur = self._focus_cur()
        if cur is not None:
            self._focus_goto_entry.delete(0, 'end')
            self._focus_goto_entry.insert(0, str(cur))

    def _pm_gamepad_rescan_loop(self) -> None:
        """Approximates the design doc's 'hot-plug detected' for the physical
        gamepad: dcnt.App already auto-connects the first stick found at
        startup, but has no ongoing re-scan, so a controller plugged in
        mid-session was never noticed until a manual SCAN. Periodically
        re-running the same (already-safe, already-idempotent) scan closes
        that gap without touching JoystickManager itself."""
        try:
            js = getattr(self, "_js", None)
            if js is not None and not getattr(js, "connected", False):
                threading.Thread(target=js.scan, daemon=True).start()
        except Exception:
            pass
        self.root.after(4000, self._pm_gamepad_rescan_loop)

    # ==================================================================
    # Zone A — dual live panes, stacked top/bottom, equal size
    # ==================================================================
    def _swap_video_panes(self) -> None:
        right = self.tele_pane.frame.master
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)
        right.rowconfigure(1, weight=1)
        specs = [("tele_pane", self.tele_pane, "TELE  ·  ch0/stream0",
                  dcnt.STREAM_TELE_PATH, 0),
                 ("wide_pane", self.wide_pane, "WIDE  ·  ch1/stream0",
                  dcnt.STREAM_WIDE_PATH, 1)]
        for attr, old, title, path, row in specs:
            old.frame.destroy()
            new = do.OverlayVideoPane(right, title, path, self.log_q)
            new.frame.grid(row=row, column=0, sticky='nsew', padx=3, pady=3)
            setattr(self, attr, new)

    # ==================================================================
    # Right-hand panel: Zone C + Zone E (Zones normally built by
    # do.CombinedApp._build_ons_panel, re-laid-out here). The manual/
    # advanced controls do.CombinedApp normally adds here (TELE/WIDE
    # DETECTION toggles, STREAMS, DWARF CAPTURE, OVERLAY, DOWNLOAD &
    # ANALYZE) are intentionally not built at all — AutoCollect's own
    # pipeline is fully self-contained and never depends on them (see
    # _build_mission_panel's state block), so skipping them here is safe.
    # ==================================================================
    def _build_ons_panel(self) -> None:
        main = self.tele_pane.frame.master.master
        main.columnconfigure(2, weight=0, minsize=480)

        outer = tk.Frame(main, bg=pt.BG, width=480)
        outer.grid(row=0, column=2, sticky='ns')
        outer.grid_propagate(False)

        canvas = tk.Canvas(outer, bg=pt.BG, highlightthickness=0, width=480)
        vsb = tk.Scrollbar(outer, orient='vertical', command=canvas.yview)
        body = tk.Frame(canvas, bg=pt.BG)
        body.bind('<Configure>',
                  lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        canvas.create_window((0, 0), window=body, anchor='nw', width=466)
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side='left', fill='both', expand=True)
        vsb.pack(side='right', fill='y')

        gpu_ok = self.device is not None
        label_text = (f"GPU: {self._dev_msg}" if self.is_gpu
                     else f"CPU: {self._dev_msg}" if gpu_ok
                     else f"⚠ {self._dev_msg}")
        label_color = pt.GREEN if self.is_gpu else (dcnt.YELLOW if gpu_ok else pt.AMBER)
        tk.Label(body, text=label_text, font=pt.FS, fg=label_color, bg=pt.BG,
                 anchor='w', wraplength=390, justify='left').pack(
            fill='x', padx=8, pady=(8, 6))

        self._build_mission_panel(body)
        # SKY TRACK (watch the TELE field, lock on to a small white mover and
        # follow it) — see sky_track_panel.py / engine/sky_tracker.py.
        import sky_track_panel
        self._skytrack = sky_track_panel.SkyTrackController(self)
        self._skytrack.build_card(body)
        self._build_tonight_card(body)

        # do.CombinedApp._build_download_analyze_block does double duty: as
        # well as the (removed, per feedback) manual DOWNLOAD & ANALYZE
        # controls, it's the only place that initializes shared download
        # plumbing (self._dl_dir, _dl_bar_file, _dl_bar_total, _dl_busy,
        # _dl_state, _files_status_var, ...) that the shared _start_download()/
        # _download_worker() functions depend on directly and unconditionally
        # — including AutoCollect's own per-cycle download step, not just this
        # panel's buttons. Skipping this call entirely crashed _ac_start() on
        # a missing self._dl_dir the moment a mission actually started, which
        # in turn meant _ac_tick() never got scheduled and the REC/DOWN/DETECT
        # bars stayed stuck on "idle". Building it into a never-packed frame
        # keeps that state correct without showing the manual controls.
        self._build_download_analyze_block(tk.Frame(body))

        self._build_action_dock(body)

    # ------------------------------------------------------------------
    # Zone C — AutoCollect Mission panel
    # ------------------------------------------------------------------
    def _build_mission_panel(self, parent) -> None:
        # AutoCollect state — identical to do.CombinedApp._build_autocollect_block's
        # own state-init block (do.py lines ~3059-3092). Required verbatim: this
        # class replaces that method's widget layout entirely but every inherited
        # AutoCollect method (_ac_start, _ac_stop, _ac_detect_worker, _ac_tick, ...)
        # still depends on every one of these attributes existing.
        self._ac_active = False
        self._ac_capture_active = False
        self._ac_capture_done = False
        self._ac_after_ids = {}
        self._ac_total_cycles = 0
        self._ac_record_seconds = do.AC_RECORD_SECONDS
        self._ac_cycle = 0
        self._ac_rec_start = None
        self._ac_last_file = None
        self._ac_dl_name = None
        self._ac_last_rec_pose = None
        self._ac_final_grab_wait_start = None
        self._ac_detect_q = None
        self._ac_detect_thread = None
        self._ac_detect_stop = None
        self._ac_detecting = False
        self._ac_export_phase_active = False  # mid-file, in the export (not detect) pass
        self._ac_detect_current = None
        self._ac_files_queued = 0
        self._ac_files_detected = 0
        self._ac_clips_written = 0
        self._ac_detect_run_dir = None
        self._ac_detect_args = None
        self._ac_cur_file_args = None
        self._ac_file_start_time = None
        self._ac_thr_lock = threading.Lock()
        self._ac_thr_override = do.SENSITIVITY_BY_NAME[do.DEFAULT_SENSITIVITY]

        card = tk.Frame(parent, bg=pt.PANEL, highlightthickness=1,
                        highlightbackground=pt.CARD_BORDER)
        card.pack(fill='x', padx=6, pady=(0, 8))

        tk.Label(card, text="AUTOCOLLECT MISSION", font=pt.FM, fg=pt.CYAN,
                 bg=pt.PANEL, anchor='w').pack(fill='x', padx=10, pady=(8, 4))

        # ── Cycles box: "Run for [N] cycles  ->  N x 10 min = H h M m total" ──
        # +/- controlled, not typeable — mirrors the FOCUS control's pattern
        # so there's no invalid/free-text state to guard against.
        cyc_row = tk.Frame(card, bg=pt.PANEL); cyc_row.pack(fill='x', padx=10, pady=(0, 2))
        tk.Label(cyc_row, text="Run for", font=pt.FL, fg=pt.TXT, bg=pt.PANEL).pack(side='left')
        self._ac_cycles_var = tk.StringVar(value="6")
        cm = tk.Button(cyc_row, text=" − ", font=('Consolas', 11, 'bold'), bg=pt.BTNBG,
                      fg=pt.TXTBR, relief='flat', activebackground=dcnt.ACCENT,
                      cursor='hand2', command=lambda: self._pm_cycles_step(-1))
        cm.pack(side='left', padx=(6, 2))
        self._pm_cycles_entry = tk.Label(
            cyc_row, textvariable=self._ac_cycles_var, font=pt.F_HUD,
            width=3, justify='center', bg=pt.BTNBG, fg=pt.TXTBR)
        self._pm_cycles_entry.pack(side='left', padx=2)
        cp = tk.Button(cyc_row, text=" + ", font=('Consolas', 11, 'bold'), bg=pt.BTNBG,
                      fg=pt.TXTBR, relief='flat', activebackground=dcnt.ACCENT,
                      cursor='hand2', command=lambda: self._pm_cycles_step(1))
        cp.pack(side='left', padx=(2, 6))
        tk.Label(cyc_row, text="cycles  (10 min each)", font=pt.FL, fg=pt.TXT,
                 bg=pt.PANEL).pack(side='left')
        self._ac_cycles_var.trace_add('write', self._pm_on_cycles_changed)

        self._pm_cycles_helper = tk.StringVar(value="")
        tk.Label(card, textvariable=self._pm_cycles_helper, font=pt.FS,
                 fg=pt.TXT, bg=pt.PANEL, anchor='w').pack(fill='x', padx=10)
        self._pm_on_cycles_changed()

        # Cycle length is hard-set to 10 minutes (locked decision) — no
        # dropdown shown; the underlying business logic still reads
        # self._ac_minutes_var, so it's created but never exposed as a UI
        # control the operator can change.
        self._ac_minutes_var = tk.StringVar(value="10")

        # ── Three big buttons: START / STOP REC / STOP ALL ──
        btn_font = pt.F_HUD_BTN
        brow = tk.Frame(card, bg=pt.PANEL); brow.pack(fill='x', padx=10, pady=(8, 2))
        self._pm_start_btn = tk.Button(
            brow, text="⏺ START", font=btn_font, fg='black',
            bg=pt.GREEN, activebackground=pt.GREEN, relief='flat', bd=0,
            padx=4, pady=3, cursor='hand2', command=self._ac_start)
        self._pm_start_btn.pack(side='left', fill='x', expand=True, padx=(0, 3))
        self._pm_stoprec_btn = tk.Button(
            brow, text="■ STOP REC", font=btn_font, fg='black',
            bg=pt.AMBER, activebackground=pt.AMBER, relief='flat', bd=0,
            padx=4, pady=3, cursor='hand2',
            command=lambda: self._ac_stop(reason="stopped by user"))
        self._pm_stoprec_btn.pack(side='left', fill='x', expand=True, padx=3)
        self._pm_stopall_btn = tk.Button(
            brow, text="⛔ STOP ALL", font=btn_font, fg='white',
            bg=pt.RED, activebackground=pt.RED, relief='flat', bd=0,
            padx=4, pady=3, cursor='hand2', command=self._pm_stop_all_pressed)
        self._pm_stopall_btn.pack(side='left', fill='x', expand=True, padx=(3, 0))

        # Keep the original single-button reference alive (inherited code
        # sets self._ac_btn.configure(...) at a couple of transition
        # points) but don't show it — it's a real widget, just ungridded.
        self._ac_btn = tk.Button(card)

        self._pm_reason_var = tk.StringVar(value="")
        tk.Label(card, textvariable=self._pm_reason_var, font=pt.FS,
                 fg=pt.AMBER, bg=pt.PANEL, anchor='w', wraplength=390,
                 justify='left').pack(fill='x', padx=10, pady=(2, 6))

        # ── Mission bar: CYCLE x OF y, ETA, wall-clock end time ──
        self._pm_mission_var = tk.StringVar(value="No mission running")
        tk.Label(card, textvariable=self._pm_mission_var, font=pt.FSB,
                 fg=pt.TXTBR, bg=pt.PANEL, anchor='w').pack(
            fill='x', padx=10, pady=(0, 6))

        # ── Four-bar status stack: REC / DOWN / DETECT / EXPORT ──
        self._ac_step_var = tk.StringVar(value="idle")
        self._ac_runs_var = tk.StringVar(value="Run 0 of 0")
        self._ac_batt_var = tk.StringVar(value="")
        self._ac_time_var = tk.StringVar(value="")

        self._ac_rec_status_var = tk.StringVar(value="Standby")
        rec_row = tk.Frame(card, bg=pt.PANEL); rec_row.pack(fill='x', padx=10)
        tk.Label(rec_row, text="REC", font=pt.FSB, fg=pt.TXT, bg=pt.PANEL,
                 width=8, anchor='w').pack(side='left')
        self._ac_rec_status_lbl = tk.Label(
            rec_row, textvariable=self._ac_rec_status_var, font=pt.FS,
            fg=pt.TXT, bg=pt.PANEL, anchor='e')
        self._ac_rec_status_lbl.pack(side='left', fill='x', expand=True)
        self._ac_rec_bar = do.CanvasProgressBar(card, height=18, fill=pt.CYAN)
        self._ac_rec_bar.pack(fill='x', padx=10, pady=(1, 6))

        self._ac_dl_var = tk.StringVar(value="")
        self._ac_dl_status_var = tk.StringVar(value="Standby")
        dl_row = tk.Frame(card, bg=pt.PANEL); dl_row.pack(fill='x', padx=10)
        tk.Label(dl_row, text="DOWN", font=pt.FSB, fg=pt.TXT, bg=pt.PANEL,
                 width=8, anchor='w').pack(side='left')
        self._ac_dl_status_lbl = tk.Label(
            dl_row, textvariable=self._ac_dl_status_var, font=pt.FS,
            fg=pt.TXT, bg=pt.PANEL, anchor='e')
        self._ac_dl_status_lbl.pack(side='left', fill='x', expand=True)
        self._ac_dl_bar = do.CanvasProgressBar(card, height=18, fill=pt.AMBER)
        self._ac_dl_bar.pack(fill='x', padx=10, pady=(1, 6))

        self._ac_det_var = tk.StringVar(value="")
        self._ac_stats_var = tk.StringVar(value="")
        self._ac_detect_status_var = tk.StringVar(value="Standby")
        det_row = tk.Frame(card, bg=pt.PANEL); det_row.pack(fill='x', padx=10)
        tk.Label(det_row, text="DETECT", font=pt.FSB, fg=pt.TXT, bg=pt.PANEL,
                 width=8, anchor='w').pack(side='left')
        self._ac_detect_status_lbl = tk.Label(
            det_row, textvariable=self._ac_detect_status_var, font=pt.FS,
            fg=pt.TXT, bg=pt.PANEL, anchor='e')
        self._ac_detect_status_lbl.pack(side='left', fill='x', expand=True)
        self._ac_detect_bar = do.CanvasProgressBar(card, height=18, fill=pt.GREEN)
        self._ac_detect_bar.pack(fill='x', padx=10, pady=(1, 6))

        # Export progress (writing cropped clips to disk) — its own bar, not
        # shared with Detect's (the two passes ran silently on top of each
        # other otherwise, looking like a stuck summary build).
        self._ac_export_status_var = tk.StringVar(value="Standby")
        export_row = tk.Frame(card, bg=pt.PANEL); export_row.pack(fill='x', padx=10)
        tk.Label(export_row, text="EXPORT", font=pt.FSB, fg=pt.TXT, bg=pt.PANEL,
                 width=8, anchor='w').pack(side='left')
        self._ac_export_status_lbl = tk.Label(
            export_row, textvariable=self._ac_export_status_var, font=pt.FS,
            fg=pt.TXT, bg=pt.PANEL, anchor='e')
        self._ac_export_status_lbl.pack(side='left', fill='x', expand=True)
        self._ac_export_bar = do.CanvasProgressBar(card, height=18, fill=pt.PURPLE)
        self._ac_export_bar.pack(fill='x', padx=10, pady=(1, 6))

        # Kept for the inherited AutoCollect logic's cycles-overview bar
        # (_ac_start/_ac_detect_drained call .reset()/.set() on it); folded
        # into the mission-bar text above instead of shown as its own row.
        self._ac_cycles_bar = do.CanvasProgressBar(card, height=1, fill=pt.PURPLE)

        # ── Research-knob state the inherited AutoCollect logic still
        # needs (day/night mode, sensitivity, live per-file stats) — kept
        # as real Tk variables so nothing AttributeErrors, but not shown
        # here; day/night + sensitivity are set once via ADVANCED instead
        # of per-mission, matching "sensible presets baked in".
        self._ac_daynight_var = tk.BooleanVar(value=do.DO_DEFAULT_DAY_MODE)
        self._ac_daynight_btn = tk.Button(card)
        self._ac_lens_status_var = tk.StringVar(value="idle")
        self._ac_lens_vars = {k: tk.StringVar(value="--")
                              for k in ("frames", "fps", "written", "elapsed")}
        self._ac_sens_var = tk.StringVar(value=do.DEFAULT_SENSITIVITY)
        self._ac_toptracks_var = tk.StringVar(value="")

        # ── Activity feed ──
        tk.Label(card, text="ACTIVITY", font=pt.FSB, fg=pt.TXT, bg=pt.PANEL,
                 anchor='w').pack(fill='x', padx=10, pady=(2, 2))
        feed_frame = tk.Frame(card, bg=pt.PANEL)
        feed_frame.pack(fill='x', padx=10, pady=(0, 10))
        self._pm_feed_list = tk.Listbox(
            feed_frame, height=6, font=pt.FS, bg='#050810', fg=pt.TXT,
            relief='flat', bd=0, highlightthickness=0, activestyle='none')
        self._pm_feed_list.pack(fill='x')

    def _pm_cycles_step(self, delta: int) -> None:
        try:
            n = int(self._ac_cycles_var.get())
        except (TypeError, ValueError):
            n = 1
        n = max(1, min(99, n + delta))
        self._ac_cycles_var.set(str(n))

    def _pm_on_cycles_changed(self, *_args) -> None:
        # _pm_cycles_step() always clamps to 1-99, so the value is always
        # valid — no free-text entry to guard against anymore.
        n = int(self._ac_cycles_var.get())
        total_min = n * 10
        h, m = divmod(total_min, 60)
        total_txt = (f"{h}h {m}m" if h else f"{m}m")
        self._pm_cycles_helper.set(f"{n} × 10 min = {total_txt} total")

    # ------------------------------------------------------------------
    # Hard STOP ALL — halts recording AND the detection backlog right
    # away, instead of letting the backlog drain like _ac_stop() (the
    # inherited STOP REC) does. New capability the design doc calls for
    # (Section 5 Zone C / Section 6): the detect worker already supports
    # a hard abort via self._ac_detect_stop (an Event it checks each
    # queue iteration, previously only used at app-close/crash time) —
    # this just gives it a UI entry point. A file already in progress
    # inside pods.process_one_video() also stops immediately, not just
    # between files: _ACDetectMonitor.get_pending_action() (do.py) reports
    # "quit" once this Event is set, which detect_and_track checks once per
    # frame — the same path an interactive 'q' keypress uses.
    # ------------------------------------------------------------------
    def _ac_stop_all(self, reason: str = "stopped by user") -> None:
        if not self._ac_active:
            return
        self._ac_capture_active = False
        self._ac_cancel_all()
        if getattr(self, "_recording", False):
            try:
                self._toggle_record()
            except Exception:
                pass
        self._ac_rec_start = None
        if self._ac_detect_stop is not None:
            self._ac_detect_stop.set()
        if self._ac_detect_q is not None:
            self._ac_detect_q.put(do._AC_DETECT_SENTINEL)
        self._ac_capture_done = True
        self._ac_capture_reason = f"{reason} (STOP ALL)"
        self._ac_step_var.set(f"⚠ {reason} — stopping everything now")
        self._ac_time_var.set("")
        self._ac_log(f"STOP ALL requested ({reason}) — halting immediately, "
                     f"not waiting for the detection backlog to drain")

    # ------------------------------------------------------------------
    # Zone E — Tonight card
    # ------------------------------------------------------------------
    def _build_tonight_card(self, parent) -> None:
        card = tk.Frame(parent, bg=pt.PANEL, highlightthickness=1,
                        highlightbackground=pt.CARD_BORDER)
        card.pack(fill='x', padx=6, pady=(0, 8))
        tk.Label(card, text="SESSION", font=pt.FM, fg=pt.CYAN, bg=pt.PANEL,
                 anchor='w').pack(fill='x', padx=10, pady=(8, 4))

        body = tk.Frame(card, bg=pt.PANEL); body.pack(fill='x', padx=10, pady=(0, 4))
        thumb_holder = tk.Frame(body, bg=pt.THUMB_BG, width=96, height=96,
                                highlightthickness=1, highlightbackground=pt.CARD_BORDER)
        thumb_holder.pack(side='left', padx=(0, 10))
        thumb_holder.pack_propagate(False)
        self._pm_thumb_lbl = tk.Label(thumb_holder, bg=pt.THUMB_BG, text="—",
                                      fg=pt.TXT, font=pt.FS)
        self._pm_thumb_lbl.pack(fill='both', expand=True)

        stats = tk.Frame(body, bg=pt.PANEL); stats.pack(side='left', fill='both', expand=True)
        self._pm_stat_vars: dict[str, tk.StringVar] = {}
        self._pm_stat_label_vars: dict[str, tk.StringVar] = {}
        # "cycles" row's label doubles as "Files done" (current file / total)
        # while a Detect File/Folder batch is running — see
        # _pm_refresh_tonight_card — so its label is a StringVar too, unlike
        # the other rows whose labels never change.
        rows = [("cycles", "Cycles done"), ("clips", "Clips captured"),
                ("cpu", "CPU %"), ("storage", "Storage used")]
        for i, (key, label) in enumerate(rows):
            r, c = divmod(i, 2)
            cell = tk.Frame(stats, bg=pt.PANEL); cell.grid(
                row=r, column=c, sticky='w', padx=(0, 14), pady=2)
            lv = tk.StringVar(value=label)
            tk.Label(cell, textvariable=lv, font=pt.F_CARD_LABEL, fg=pt.TXT,
                    bg=pt.PANEL, anchor='w').pack(anchor='w')
            self._pm_stat_label_vars[key] = lv
            sv = tk.StringVar(value="—")
            tk.Label(cell, textvariable=sv, font=pt.F_CARD_VALUE, fg=pt.TXTBR,
                    bg=pt.PANEL, anchor='w').pack(anchor='w')
            self._pm_stat_vars[key] = sv

        self._pm_session_var = tk.StringVar(
            value=f"session started {self._session_start_wall.strftime('%H:%M')}")
        tk.Label(card, textvariable=self._pm_session_var, font=pt.FS, fg=pt.TXT,
                 bg=pt.PANEL, anchor='w').pack(fill='x', padx=10, pady=(0, 8))

    # ------------------------------------------------------------------
    # Zone D — action dock (single row, in the right rail alongside the
    # other cards rather than a full-width bar at the bottom of the
    # window). Muted style — dark button face, colored text/icon instead
    # of a solid bright fill — rather than the four saturated block colors
    # this used before. AI LABEL CLIPS lives in Clip Vault instead of here
    # (it's a clip-library operation, not a mission control) — this app
    # still runs it automatically after every mission via
    # _pm_maybe_auto_label(), just without a manual button of its own.
    # ------------------------------------------------------------------
    def _build_action_dock(self, parent) -> None:
        card = tk.Frame(parent, bg=pt.PANEL, highlightthickness=1,
                        highlightbackground=pt.CARD_BORDER)
        card.pack(fill='x', padx=6, pady=(0, 8))
        tk.Label(card, text="ACTIONS", font=pt.FM, fg=pt.CYAN, bg=pt.PANEL,
                 anchor='w').pack(fill='x', padx=10, pady=(8, 4))

        grid = tk.Frame(card, bg=pt.PANEL)
        grid.pack(fill='x', padx=10, pady=(0, 10))
        grid.columnconfigure(0, weight=1, uniform="action_dock_col")
        grid.columnconfigure(1, weight=1, uniform="action_dock_col")

        def make(row, col, text, accent, cmd, enabled=True, colspan=1):
            b = tk.Button(
                grid, text=text, font=pt.F_ACTION_SM, wraplength=170, justify='center',
                fg=(accent if enabled else pt.DISABLED_FG),
                bg=(pt.BTNBG if enabled else pt.DISABLED_BG),
                activebackground=dcnt.BTNACT, activeforeground=accent,
                relief='flat', bd=1, highlightthickness=1, highlightbackground=pt.CARD_BORDER,
                padx=6, pady=6, cursor=('hand2' if enabled else 'arrow'),
                state=('normal' if enabled else 'disabled'), command=cmd)
            b.grid(row=row, column=col, columnspan=colspan, sticky='nsew', padx=3, pady=3)
            return b

        make(0, 0, "\U0001f4c1 VIEW CLIPS", pt.CYAN, self._open_run_browser)
        self._pm_export_btn = make(
            0, 1, "\U0001f4e6 EXPORT ZIP", pt.CYAN, self._pm_export_zip)
        self._pm_detect_file_btn = make(
            1, 0, "\U0001f50d DETECT FILE", pt.CYAN, self._pm_detect_file_dialog)
        self._pm_detect_folder_btn = make(
            1, 1, "\U0001f4c2 DETECT FOLDER", pt.CYAN, self._pm_detect_folder_dialog)
        make(2, 0, "☁ UPLOAD TO PROPIXEL", pt.CYAN,
             self._pm_upload_stub, enabled=False, colspan=2)

    # ------------------------------------------------------------------
    # EXPORT ZIP FOR TRAINING (design doc Section 8)
    # ------------------------------------------------------------------
    def _pm_export_zip(self) -> None:
        if self._export_running:
            return
        self._export_running = True
        self._pm_export_btn.configure(text="… checking size", state='disabled')
        threading.Thread(target=self._pm_export_estimate_worker, daemon=True).start()

    def _pm_export_estimate_worker(self) -> None:
        include_everything = load_config().get("include_everything", False)
        plan = export_zip.estimate_export(include_everything=include_everything)
        self.root.after(0, self._pm_export_confirm, plan)

    def _pm_export_confirm(self, plan) -> None:
        self._pm_export_btn.configure(text="\U0001f4e6 EXPORT ZIP", state='normal')
        self._export_running = False
        if plan.clip_count == 0:
            messagebox.showinfo("Export ZIP for Training", "No detected clips to export yet.")
            return
        mb = plan.total_bytes / (1024 * 1024)
        if mb > 1024:
            size_txt = f"{mb/1024:.2f} GB"
        elif mb >= 1:
            size_txt = f"{mb:.0f} MB"
        else:
            size_txt = f"{plan.total_bytes/1024:.0f} KB"
        if not messagebox.askyesno(
                "Export ZIP for Training",
                f"{plan.clip_count} detected clip(s), ~{size_txt}. Continue?"):
            return
        self._export_running = True
        self._pm_export_btn.configure(text="… PACKAGING 0%", state='disabled')
        self._pm_feed(f"\U0001f4e6 packaging {plan.clip_count} clip(s) for export…", raw=True)
        threading.Thread(target=self._pm_export_build_worker, args=(plan,), daemon=True).start()

    def _pm_export_build_worker(self, plan) -> None:
        def progress(done, total, msg):
            self.root.after(0, self._pm_export_progress, done, total)
        try:
            zip_path = export_zip.build_export(EXPORTS_DIR, plan=plan, progress_cb=progress)
        except Exception as e:
            self.root.after(0, self._pm_export_done, None, str(e))
            return
        self.root.after(0, self._pm_export_done, zip_path, None)

    def _pm_export_progress(self, done: int, total: int) -> None:
        pct = int(100 * done / total) if total else 0
        self._pm_export_btn.configure(text=f"… PACKAGING {pct}%")

    def _pm_export_done(self, zip_path, error: "str | None") -> None:
        self._export_running = False
        self._pm_export_btn.configure(text="\U0001f4e6 EXPORT ZIP", state='normal')
        if error is not None:
            self._pm_feed(f"❌ export failed: {error}", raw=True)
            return
        self._pm_feed(f"✅ export ready: {zip_path.name}", raw=True)
        export_zip.reveal_in_folder(zip_path)

    def _pm_upload_stub(self) -> None:
        pass  # dimmed/disabled — v1.1 feature, reserves the space only

    # ------------------------------------------------------------------
    # DETECT FILE / DETECT FOLDER — manual, ad-hoc detection on video files
    # already on disk (footage that never went through an AutoCollect
    # mission, e.g. hand-copied from an SD card). Reuses PODS.py's own
    # per-file pipeline (do.CombinedApp._ac_make_detect_args /
    # pods.process_one_video — the exact same call AutoCollect's detect
    # worker makes), the mission panel's DETECT/EXPORT bars + status
    # readouts, and the inherited detect_viewer/_ac_show_detect_viewer /
    # _ac_restore_wide (built by do.CombinedApp.__init__ but otherwise only
    # ever driven by AutoCollect) to swap the WIDE pane out for a live
    # file+OSD view for the duration of the batch — a manual batch looks
    # and behaves like the tail end of a mission rather than a separate,
    # one-off UI.
    #
    # Per-file processing goes through the inherited _ac_detect_file (with
    # this batch's own ingest callback and stop event — see
    # _pm_detect_one_file). What is NOT reused: _ac_detect_worker (its drain
    # callback tears down mission state — recording, section-locking, the
    # START/STOP button — that was never set up here) and
    # _ac_ingest_progress (it no-ops unless _ac_active);
    # _pm_manual_detect_worker/_pm_manual_detect_ingest stand in for those
    # two without touching _ac_active at all.
    # ------------------------------------------------------------------
    def _pm_detect_guard(self) -> bool:
        if getattr(self, "_ac_active", False):
            messagebox.showinfo(
                "Detect", "Stop AutoCollect before running a manual detection.")
            return False
        if self._pm_detect_running:
            messagebox.showinfo("Detect", "A detection batch is already running.")
            return False
        if not (do.PODS_AVAILABLE and self.device is not None):
            messagebox.showerror(
                "Detect", "Detection engine isn't available (PODS/CUDA failed to load).")
            return False
        return True

    def _pm_detect_file_dialog(self) -> None:
        if not self._pm_detect_guard():
            return
        exts = " ".join(f"*{e}" for e in do.AC_VIDEO_EXTS)
        path = filedialog.askopenfilename(
            title="Select a video to detect",
            filetypes=[("Video files", exts), ("All files", "*.*")])
        if not path:
            return
        self._pm_start_manual_detect([Path(path)])

    def _pm_detect_folder_dialog(self) -> None:
        if not self._pm_detect_guard():
            return
        folder = filedialog.askdirectory(title="Select a folder of videos to detect")
        if not folder:
            return
        files = sorted(
            p for p in Path(folder).iterdir()
            if p.is_file() and p.suffix.lower() in do.AC_VIDEO_EXTS)
        if not files:
            messagebox.showinfo("Detect Folder", "No video files found in that folder.")
            return
        self._pm_start_manual_detect(files)

    def _pm_start_manual_detect(self, files: "list[Path]") -> None:
        self._pm_detect_running = True
        # Sync the interlocked buttons (START greyed, STOP ALL lit) right
        # now instead of waiting up to 500 ms for _pm_refresh_loop's next
        # tick — _ac_start also guards on _pm_detect_running itself, so a
        # click that beats even this refresh is still rejected.
        self._pm_refresh_buttons()
        self._pm_detect_stop.clear()
        self._pm_detect_file_idx = 0
        self._pm_detect_file_total = len(files)
        self._ac_clips_written = 0
        self._ac_detect_run_dir = do.pods.make_run_folder(do.AUTOCOLLECT_DETECT_DIR)
        self._ac_det_var.set(f"detect → {self._ac_detect_run_dir}/")
        self._ac_set_status("detect", "Running")
        self._ac_set_status("export", "Standby")
        self._ac_show_detect_viewer()  # swap the WIDE pane out for the file/OSD view
        self._pm_feed(f"\U0001f50d manual detect: {len(files)} file(s) queued", raw=True)
        threading.Thread(
            target=self._pm_manual_detect_worker, args=(files,), daemon=True).start()

    def _pm_manual_detect_worker(self, files: "list[Path]") -> None:
        total = len(files)
        stopped = False
        for i, local in enumerate(files, start=1):
            # Also checked before starting the next file — belt-and-braces
            # for a stop that lands in the gap between files (the mid-file
            # case below is what actually makes this immediate).
            if self._pm_detect_stop.is_set():
                stopped = True
                break
            name = local.name
            self.root.after(0, self._pm_manual_detect_file_started, name, i, total)
            status, info = self._pm_detect_one_file(local)
            self.root.after(0, self._pm_manual_detect_file_done, name, i, total, status, info)
            if status == "stopped":
                stopped = True
                break
        self.root.after(0, self._pm_manual_detect_drained, stopped)

    def _pm_detect_one_file(self, local: Path):
        """The inherited _ac_detect_file, with this batch's own progress
        callback and stop event. pose=None deliberately: ad-hoc on-disk
        footage has no known pointing — the file could be from last week,
        another scope, or a session where the app never connected — so no
        HDG/SLANT label is burned rather than fabricating one from wherever
        the scope happens to point right now."""
        return self._ac_detect_file(
            local, pose=None,
            ingest_cb=self._pm_manual_detect_ingest,
            should_stop=self._pm_detect_stop.is_set)

    def _pm_manual_detect_ingest(self, payload) -> None:
        """Main thread: per-frame telemetry for a manual detect batch —
        drives the same DETECT/EXPORT bars _ac_ingest_progress does, minus
        the _ac_active guard that would otherwise drop every update."""
        try:
            phase = payload.get("phase", "detect")
            frames = int(payload.get("frames", 0))
            total = int(payload.get("total_frames", 0))
            fps = float(payload.get("fps", 0.0))
            active = int(payload.get("active", 0))
            written = int(payload.get("written", 0))
        except Exception:
            return
        if phase == "export":
            self._ac_export_progress(frames, total, fps, written)
        else:
            self._ac_detect_progress(frames, total, fps, active, written)

    def _pm_manual_detect_file_started(self, name: str, i: int, total: int) -> None:
        self._pm_detect_file_idx = i
        self._pm_detect_file_total = total
        self._ac_file_start_time = time.monotonic()
        self._ac_detect_current = name
        self._ac_detect_bar.reset("starting …")
        self._ac_export_bar.reset("idle")
        self._ac_det_var.set(f"⚙ detecting {name}  ·  file {i}/{total}")
        try:
            self.detect_viewer.start_overlay(f"detecting {name}")
        except Exception:
            pass
        self._pm_feed(f"\U0001f50d detecting {name} ({i}/{total})…", raw=True)

    def _pm_manual_detect_file_done(
            self, name: str, i: int, total: int, status: str, info) -> None:
        if status == "ok":
            self._pm_feed(f"✓ {name} — {info} clip(s)", raw=True)
        elif status == "skipped":
            self._pm_feed(f"— {name}: skipped ({info})", raw=True)
        elif status == "stopped":
            self._pm_feed(f"⛔ {name}: stopped mid-file", raw=True)
        else:
            self._pm_feed(f"⚠ {name}: {info}", raw=True)
        self._ac_detect_current = None
        if i < total:
            self._ac_detect_bar.set(1.0, "done")
            self._ac_export_bar.set(1.0, "done")

    def _pm_manual_detect_drained(self, stopped: bool = False) -> None:
        self._pm_detect_running = False
        self._ac_detect_current = None
        self._ac_set_status("detect", "Stopped" if stopped else "Complete")
        self._ac_set_status("export", "Stopped" if stopped else "Complete")
        self._ac_detect_bar.reset("stopped" if stopped else "done")
        self._ac_export_bar.reset("stopped" if stopped else "done")
        self._ac_det_var.set("")
        self._ac_stats_var.set("")
        self._ac_restore_wide()  # bring the WIDE live pane back
        run_dir = self._ac_detect_run_dir
        clips = gather_clips(Path(run_dir)) if run_dir and Path(run_dir).exists() else []
        # Release the aliased AutoCollect state so the SESSION card's 500 ms
        # refresh stops rglob-scanning the finished batch's folder forever,
        # and remove the run folder if the batch never produced anything
        # (make_run_folder creates it eagerly, before the first file runs —
        # a batch stopped immediately would otherwise leave an empty folder
        # that Clip Vault lists as a dead row).
        self._ac_detect_run_dir = None
        self._ac_cur_file_args = None
        if run_dir and Path(run_dir).exists() and next(Path(run_dir).iterdir(), None) is None:
            try:
                Path(run_dir).rmdir()
            except OSError:
                pass
        if stopped:
            self._pm_feed(f"⛔ manual detect stopped — {len(clips)} clip(s) so far", raw=True)
        else:
            self._pm_feed(f"✅ manual detect complete — {len(clips)} clip(s)", raw=True)
        if clips:
            self._pm_ai_label_clips(clips, auto=True)

    def _pm_stop_manual_detect(self, reason: str = "stopped by user") -> None:
        if not self._pm_detect_running:
            return
        self._pm_detect_stop.set()
        self._pm_feed(f"⛔ stop requested ({reason}) — stopping now", raw=True)

    def _pm_skytrack_disarm(self, reason: str) -> None:
        st = getattr(self, "_skytrack", None)
        if st is None:
            return
        st.cancel_calibration()
        if st.armed:
            st.disarm(reason)

    def _stop_all(self) -> None:
        """Joystick ■ / emergency stop: also drops an armed SKY TRACK so it
        can't immediately re-command the mount."""
        self._pm_skytrack_disarm("emergency stop")
        super()._stop_all()

    def _pm_stop_all_pressed(self) -> None:
        self._pm_skytrack_disarm("STOP ALL")
        self._pm_stop_all_dispatch()

    def _pm_stop_all_dispatch(self) -> None:
        """STOP ALL is shared between AutoCollect and a manual Detect
        File/Folder batch — the two are mutually exclusive in both
        directions (_pm_detect_guard blocks a manual batch while a mission
        runs; _ac_start blocks a mission while a batch runs), so whichever
        is active is the one this stops."""
        if getattr(self, "_ac_active", False):
            self._ac_stop_all(reason="stopped by user")
        elif self._pm_detect_running:
            self._pm_stop_manual_detect(reason="stopped by user")

    # ------------------------------------------------------------------
    # AI LABEL CLIPS — batch labeling (design doc Section 7). No manual
    # button here — that lives in Clip Vault (a clip-library operation, not
    # a mission control) — this runs automatically after every mission via
    # _pm_maybe_auto_label(), scoped to just that mission's clips.
    #
    # Uses run_browser.run_classification() in-process rather than shelling
    # out to sky_label.py's own scan/classify CLI commands: that function
    # already implements the correct reference-model/local-data split
    # (score against Billy's shipped model, read-only; write predictions to
    # this installation's own local DB only) and auto-trims features to
    # match the model's training distribution — sky_label.py's bare `scan`
    # command does neither, since it's built for Billy's own workflow of
    # building the reference DB, not for classifying against a shipped one.
    # It also takes a real progress_cb, which a subprocess's captured
    # stdout can't give without fragile line-parsing.
    #
    # VLM proposals (Section 7's third tier, Qwen2.5-VL-7B) are deliberately
    # NOT wired into this automatic pipeline: sky_vlm.py's own cmd_accept()
    # refuses to auto-apply an "unknown"/low-confidence proposal without an
    # explicit human override by design, and loading a 7B model after every
    # single mission would fight the "GPU belongs to detection first"
    # principle rather than honor it. It stays reachable as its own
    # deliberate step via sky_vlm.py's existing CLI (Sky VLM Auto-Label
    # (CLI).bat) — a human-reviewed proposal queue, not an invisible tag.
    # ------------------------------------------------------------------
    def _pm_ai_label_clips(self, clips: "list[Path] | None" = None,
                           auto: bool = False) -> None:
        if self._ai_label_running:
            return
        if clips is None:
            clips = self._pm_gather_all_clips()
        if not clips:
            if not auto:
                self._pm_feed("no clips to label", raw=True)
            return
        self._ai_label_running = True
        self._pm_feed(f"\U0001f916 labeling {len(clips)} clip(s)…", raw=True)
        threading.Thread(target=self._pm_ai_label_worker, args=(clips,), daemon=True).start()

    def _pm_gather_all_clips(self) -> "list[Path]":
        cache = load_cache()
        infos = list(discover_runs(cache, force=False))
        save_cache(cache)
        clips: "list[Path]" = []
        for info in infos:
            clips.extend(gather_clips(info.path))
        return clips

    def _pm_ai_label_worker(self, clips: "list[Path]") -> None:
        def progress(done, total, phase):
            self.root.after(0, self._pm_ai_label_progress, done, total)
        try:
            labels, status = run_classification(clips, progress_cb=progress)
        except Exception as e:
            self.root.after(0, self._pm_ai_label_done, False, 0, str(e))
            return
        newly_labeled = sum(1 for lbl in labels.values() if lbl != UNLABELED)
        self.root.after(0, self._pm_ai_label_done, True, newly_labeled, status)

    def _pm_ai_label_progress(self, done: int, total: int) -> None:
        now = time.monotonic()
        # Throttle the activity-feed line to about once a second — one
        # entry per clip would flood a 500-clip session.
        if now - self._pm_last_progress_feed > 1.0 or done == total:
            self._pm_feed(f"\U0001f916 labeling {total} clip(s)… {done}/{total}", raw=True)
            self._pm_last_progress_feed = now

    def _pm_ai_label_done(self, ok: bool, labeled_count: int, status: str) -> None:
        self._ai_label_running = False
        if ok:
            self._ai_labeled_count += labeled_count
            self._pm_feed(f"✅ AI labeling complete — {labeled_count} tagged", raw=True)
        else:
            self._pm_feed(f"⚠ AI labeling couldn't run — {status}", raw=True)

    def _pm_maybe_auto_label(self) -> None:
        """Auto-runs at the end of every mission (design doc Section 7).
        Fires once per mission from _pm_refresh_loop's edge-detection on
        _ac_active (True -> False), scoped to just that mission's own run
        folder rather than the whole library — the manual button re-scans
        everything for imported/old clips."""
        if not load_config().get("auto_ai_label", True):
            return
        run_dir = getattr(self, "_ac_detect_run_dir", None)
        if not run_dir or not Path(run_dir).exists():
            return
        clips = gather_clips(Path(run_dir))
        if clips:
            self._pm_ai_label_clips(clips, auto=True)

    # ==================================================================
    # Activity feed — friendly one-liners driven off the existing
    # AutoCollect status StringVars (read-only trace, no business-logic
    # changes) plus a few direct feed() calls from the buttons above.
    # ==================================================================
    def _pm_wire_activity_feed(self) -> None:
        watch = [
            (self._ac_rec_status_var, "REC"),
            (self._ac_dl_status_var, "DOWN"),
            (self._ac_detect_status_var, "DETECT"),
        ]
        for var, tag in watch:
            var.trace_add('write', lambda *_a, v=var, t=tag: self._pm_on_status(t, v.get()))
        self._ac_step_var.trace_add(
            'write', lambda *_a: self._pm_on_step(self._ac_step_var.get()))

    _FEED_ICON = {"REC": "\U0001f534", "DOWN": "⬇", "DETECT": "\U0001f50d"}

    def _pm_on_status(self, tag: str, text: str) -> None:
        key = f"{tag}:{text}"
        if key in self._feed_seen:
            return
        self._feed_seen.add(key)
        word = text.split(" ", 1)[0]
        if word in ("Standby",):
            return
        icon = self._FEED_ICON.get(tag, "•")
        friendly = {
            "REC": {"Running": "recording", "Complete": "recording done"},
            "DOWN": {"Running": "downloading", "Complete": "download done"},
            "DETECT": {"Running": "detection running", "Complete": "detection done"},
        }.get(tag, {})
        label = friendly.get(word, text.lower())
        self._pm_feed(f"{icon} {label}")

    def _pm_on_step(self, text: str) -> None:
        if not text or text == "idle":
            return
        if text.startswith("✅"):
            self._pm_feed(f"✅ {text[1:].strip()}")
        elif text.startswith("⚠"):
            self._pm_feed(f"⚠ {text[1:].strip()}")

    def _pm_feed(self, line: str, raw: bool = False) -> None:
        ts = datetime.now().strftime('%H:%M:%S')
        self._pm_feed_list.insert('end', f"{ts}  {line}")
        if self._pm_feed_list.size() > 200:
            self._pm_feed_list.delete(0)
        self._pm_feed_list.see('end')

    # ==================================================================
    # Periodic refresh: button greying (interlock matrix), mission bar,
    # Tonight card, last-detection thumbnail. Read-only against the
    # inherited AutoCollect state — never writes _ac_active/etc. itself.
    # ==================================================================
    def _pm_refresh_loop(self) -> None:
        try:
            self._pm_refresh_buttons()
            self._pm_refresh_mission_bar()
            self._pm_refresh_tonight_card()
            self._pm_check_mission_edge()
            self._pm_refresh_focus_entry()
        except Exception:
            pass
        self.root.after(500, self._pm_refresh_loop)

    def _pm_refresh_focus_entry(self) -> None:
        """Keeps the big FOCUS readout live while the device is actually
        moving (held +/-): _pm_focus_entry_prefill only refreshes it on
        click, so pressing +/- without first clicking into the box showed
        no visible feedback at all, even though the device really was
        moving and self.focus_var really was updating from telemetry."""
        if self.root.focus_get() is self._focus_goto_entry:
            return  # don't fight the operator mid-edit
        cur = self._focus_cur()
        if cur is None:
            return
        if self._focus_goto_entry.get().strip() == str(cur):
            return
        self._focus_goto_entry.delete(0, 'end')
        self._focus_goto_entry.insert(0, str(cur))

    def _pm_check_mission_edge(self) -> None:
        """Detects the moment a mission finishes (_ac_active True -> False,
        which covers both the natural end-of-run and STOP ALL) purely by
        polling the existing state — never writes _ac_active itself — and
        fires the auto-label pass at that edge (design doc Section 7:
        'Auto-runs at the end of every mission (and after STOP ALL if any
        clips exist)')."""
        active = getattr(self, "_ac_active", False)
        if self._pm_last_ac_active and not active:
            self._pm_maybe_auto_label()
        self._pm_last_ac_active = active

    def _pm_refresh_buttons(self) -> None:
        active = getattr(self, "_ac_active", False)
        capturing = getattr(self, "_ac_capture_active", False)
        da_active = getattr(self, "_da_active", False)
        connected = bool(getattr(self, "client", None) and self.client.connected)

        if not active:
            start_reason = ""
            if self._pm_detect_running:
                start_reason = "a manual detect batch is running — stop it first"
            elif da_active:
                start_reason = "Download & Analyze is running — stop it first"
            elif not connected:
                start_reason = "connect to the Dwarf first"
            start_ok = not self._pm_detect_running and not da_active and connected
            self._pm_set_btn(self._pm_start_btn, start_ok,
                             pt.GREEN if start_ok else pt.DISABLED_BG)
            self._pm_set_btn(self._pm_stoprec_btn, False, pt.DISABLED_BG)
            self._pm_set_btn(self._pm_stopall_btn, self._pm_detect_running,
                             pt.RED if self._pm_detect_running else pt.DISABLED_BG)
            self._pm_reason_var.set(start_reason)
        elif capturing:
            self._pm_set_btn(self._pm_start_btn, False, pt.DISABLED_BG)
            self._pm_set_btn(self._pm_stoprec_btn, True, pt.AMBER)
            self._pm_set_btn(self._pm_stopall_btn, True, pt.RED)
            self._pm_reason_var.set("mission running — START locked while running")
        else:
            self._pm_set_btn(self._pm_start_btn, False, pt.DISABLED_BG)
            self._pm_set_btn(self._pm_stoprec_btn, False, pt.DISABLED_BG)
            self._pm_set_btn(self._pm_stopall_btn, True, pt.RED)
            self._pm_reason_var.set(
                "recording stopped — finishing detection (STOP ALL to abort now)")

        detect_ok = (not active) and (not self._pm_detect_running)
        for b in (self._pm_detect_file_btn, self._pm_detect_folder_btn):
            b.configure(
                state=('normal' if detect_ok else 'disabled'),
                fg=(pt.CYAN if detect_ok else pt.DISABLED_FG),
                bg=(pt.BTNBG if detect_ok else pt.DISABLED_BG))

    @staticmethod
    def _pm_set_btn(btn: tk.Button, enabled: bool, color: str) -> None:
        btn.configure(state=('normal' if enabled else 'disabled'),
                     bg=color, activebackground=color)

    def _pm_refresh_mission_bar(self) -> None:
        if not getattr(self, "_ac_active", False):
            return
        cycle = getattr(self, "_ac_cycle", 0)
        total = getattr(self, "_ac_total_cycles", 0)
        parts = [f"CYCLE {cycle} OF {total}"]
        rec_start = getattr(self, "_ac_rec_start", None)
        record_seconds = getattr(self, "_ac_record_seconds", 0)
        if rec_start is not None and record_seconds:
            now = time.monotonic()
            seg_left = max(0, int(record_seconds - (now - rec_start)))
            cycles_after = max(0, total - cycle)
            total_left = seg_left + cycles_after * (record_seconds + do.AC_PAUSE_SECONDS)
            parts.append(f"ETA {self._fmt_clock(total_left)}")
            end_time = datetime.now().timestamp() + total_left
            parts.append(f"ends ~{datetime.fromtimestamp(end_time).strftime('%H:%M')}")
        self._pm_mission_var.set("   ·   ".join(parts))

    def _pm_refresh_tonight_card(self) -> None:
        if self._pm_detect_running:
            # Repurposed for a manual Detect File/Folder batch: "Cycles
            # done" becomes "Files done" — current file / total in the
            # batch — for as long as the batch is actually running.
            self._pm_stat_label_vars["cycles"].set("Files done")
            total = getattr(self, "_pm_detect_file_total", 0)
            idx = getattr(self, "_pm_detect_file_idx", 0)
            self._pm_stat_vars["cycles"].set(f"{idx}/{total}" if total else "—")
        else:
            self._pm_stat_label_vars["cycles"].set("Cycles done")
            cycle = getattr(self, "_ac_cycle", 0)
            total = getattr(self, "_ac_total_cycles", 0)
            self._pm_stat_vars["cycles"].set(f"{cycle}/{total}" if total else "—")
        self._pm_stat_vars["clips"].set(str(getattr(self, "_ac_clips_written", 0)))
        self._pm_stat_vars["cpu"].set(
            f"{psutil.cpu_percent():.0f}%" if PSUTIL_AVAILABLE else "—")

        run_dir = getattr(self, "_ac_detect_run_dir", None)
        if run_dir and Path(run_dir).exists():
            total_bytes = sum(f.stat().st_size for f in Path(run_dir).rglob("*") if f.is_file())
            self._pm_stat_vars["storage"].set(self._pm_fmt_bytes(total_bytes))
            self._pm_refresh_thumbnail(Path(run_dir))
        else:
            self._pm_stat_vars["storage"].set("—")

    @staticmethod
    def _pm_fmt_bytes(n: int) -> str:
        if n < 1024 * 1024:
            return f"{n / 1024:.0f} KB"
        if n < 1024 * 1024 * 1024:
            return f"{n / (1024 * 1024):.0f} MB"
        return f"{n / (1024 * 1024 * 1024):.2f} GB"

    def _pm_refresh_thumbnail(self, run_dir: Path) -> None:
        clips = sorted(run_dir.rglob(_CLIP_GLOB), key=lambda p: p.stat().st_mtime)
        if not clips:
            return
        newest = clips[-1]
        if newest == self._last_thumb_path:
            return
        self._last_thumb_path = newest
        cap = cv2.VideoCapture(str(newest))
        ok, frame = cap.read()
        cap.release()
        if not ok:
            return
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb).resize((94, 94))
        self._thumb_photo = ImageTk.PhotoImage(img)
        self._pm_thumb_lbl.configure(image=self._thumb_photo, text="")


def main() -> None:
    root = tk.Tk()
    # Without an explicit starting geometry, Tk keeps the toplevel in
    # auto-fit-to-content mode indefinitely — fine for a static screen, but
    # the live TELE/WIDE video panes update ~30x/sec, and any 1-2px rounding
    # drift in that layout compounds every tick into runaway window growth
    # once the stream starts (do.py's and dcnt.py's own standalone screens
    # both pin geometry for exactly this reason; pods_main.py never did).
    root.geometry("1680x900")
    app = PodsMainApp(root)
    # Deliberately does NOT auto-connect on launch (design doc Section 4
    # originally called for this, but feedback reversed it) — the operator
    # presses CONNECT explicitly every time, even with an IP remembered.
    root.mainloop()


if __name__ == "__main__":
    main()
