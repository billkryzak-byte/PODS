#!/usr/bin/env python3
"""
Dwarf 3 Telescope Controller — ONS Integration Test
====================================================
Controls a Dwarf 3 smart telescope over its STA-mode WebSocket API.

Protocol (reverse-engineered from dwarfii_api/apiV2 source):
  Every packet is a single protobuf-encoded WsPacket message (no custom framing).
  The WsPacket wraps an inner protobuf payload ("data" field).

  WsPacket fields:
    1: major_version uint32 = 1
    2: minor_version uint32 = 9
    3: device_id     uint32 = 1 (Dwarf II) or 2 (Dwarf 3) — start with 1, update on connect
    4: module_id     uint32
    5: cmd           uint32
    6: type          uint32  0=request, 1=response, 2=notify, 3=notify_response
    7: data          bytes   inner protobuf payload
    8: client_id     string  "0000DAF2-0000-1000-8000-00805F9B34FB"

Connection sequence (from connect_utils.ts):
  1. Send CMD_CAMERA_TELE_GET_SYSTEM_WORKING_STATE
  2. Send CMD_CAMERA_TELE_OPEN_CAMERA
  3. Send CMD_CAMERA_WIDE_OPEN_CAMERA
  → Dwarf responds, announces device type, host/slave mode, etc.

Dependencies:
    pip install websockets
"""

import asyncio
import collections
import json
import os
import struct
import threading
import tkinter as tk
from tkinter import ttk, scrolledtext, messagebox
import queue
import socket
from datetime import datetime
from pathlib import Path
import math

try:
    import websockets
    import websockets.exceptions
    WS_AVAILABLE = True
except ImportError:
    WS_AVAILABLE = False

import math

try:
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('SDL_AUDIODRIVER', 'dummy')
    import pygame
    pygame.init()
    pygame.joystick.init()
    PYGAME_AVAILABLE = True
except Exception:
    PYGAME_AVAILABLE = False

# ──────────────────────────────────────────────────────────────────────────────
# Dwarf 3 WebSocket/protobuf wire protocol — moved to engine.dwarf_protocol
# (Phase 1 refactor: the protobuf codec, protocol constants, IP-history
# helpers, command builders, and DwarfClient itself all now live there so
# headless tooling can talk to the Dwarf 3 without importing this Tkinter
# module). Re-exported here via `import *` so every name this file and
# do.py already reference — dcnt.STREAM_TELE_PATH, dcnt.cmd_joystick_stop,
# dcnt.DwarfClient, dcnt.MOTOR_ROTATION, dcnt.pkt_name, etc. — keeps
# resolving exactly as before. Verified (see Phase 1 commit) that nothing
# outside the moved block referenced the leading-underscore internals
# (_varint, _packet, _device_id, ...), so the wildcard import is safe here.
# ──────────────────────────────────────────────────────────────────────────────

from engine.dwarf_protocol import *  # noqa: F401,F403

# Joystick angles (0=+x, CCW positive per docs)
ANGLE_RIGHT = 0.0
ANGLE_UP    = 90.0
ANGLE_LEFT  = 180.0
ANGLE_DOWN  = 270.0

# ──────────────────────────────────────────────────────────────────────────────
# Pointing math (magnetic heading + slant / elevation off horizon)
# ──────────────────────────────────────────────────────────────────────────────

def wrap360(a: float) -> float:
    """Normalise an angle into [0, 360)."""
    return a % 360.0

def shortest_delta(target: float, current: float) -> float:
    """Signed smallest angular difference target-current, in (-180, 180]."""
    d = (target - current + 180.0) % 360.0 - 180.0
    return d if d != -180.0 else 180.0

_CARDINALS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE",
              "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]

# Mechanical travel limit from centre on each axis. The Dwarf 3 has a hard stop
# at ±160° from centre; we keep a small margin so the software stop never lets
# the motor reach the physical stop.
MECH_LIMIT_DEG = 160.0
MECH_SOFT_DEG  = 158.0          # software stop, just inside the hard stop

# ── Per-axis mechanical limits (real, asymmetric) ─────────────────────────────
# Azimuth has hard stops ±146° from centre (so it CANNOT pan a full 360°: the
# wedge behind the mount, |offset| > 146°, is a blind spot). Altitude swings
# horizon-to-horizon OVER THE TOP: from 68° below the front horizon, up through
# zenith (90°), all the way to the back horizon (180°). That full up-travel is
# what lets blind-spot targets be reached by flipping — a target S° off the
# horizon in the blind wedge sits at mechanical tilt (180 − S)°. See _start_goto.
AZ_LIMIT_DEG   = 146.0          # azimuth hard stop, each side of centre
AZ_SOFT_DEG    = 146.0          # azimuth software stop (matches the autocal anchor)
ALT_DOWN_DEG   = -68.0          # altitude hard stop below the front horizon
ALT_UP_DEG     = 180.0          # altitude reaches the back horizon (over the top)
ALT_DOWN_SOFT  = -66.0          # altitude software stop (down)
ALT_UP_SOFT    = 179.0          # altitude software stop (up, just shy of back horizon)

# Blind-spot handling for GOTO. When a target azimuth lands in the unreachable
# wedge, point at the OPPOSITE azimuth and tilt the slant over the top to
# (180 − elevation)°, which views the same patch of sky at the requested
# degrees-off-horizon. Full up-travel means any sky elevation is recoverable.
GOTO_AUTOFLIP  = True           # auto-use the over-the-top flip for blind-spot targets

# Spin-up time constant for the open-loop lead correction. A motion segment
# shorter than this gets a proportionally smaller lead pull-back, so quick arrow
# taps still register on the heading/slant readout instead of being cancelled.
DR_LEAD_TAU = 0.35              # seconds

# ── Auto-calibration via the hard end stops ───────────────────────────────────
# Simple, open-loop. Drive each axis PAST its stop by a fixed commanded angle so
# it bounces off and parks against the stop, pause to settle, then anchor dead
# reckoning to the known parked angles and track back to zero.
#   azimuth : command 170° → parks on the stop at 146° off centre
#   slant   : command  90° down → parks on the bottom stop at 68° below horizon
# (Position telemetry is a frozen sentinel, so the stop cannot be sensed — we
#  just command more travel than the stop allows and let it pin.)
AUTOCAL_AZ_DRIVE_DEG   = 170.0      # commanded azimuth travel (> 142° stop)
AUTOCAL_ALT_DRIVE_DEG  = 90.0       # commanded downward travel (> 68° stop)
AUTOCAL_AZ_PARK_MECH   = -146.0     # mech_az when parked (sign must match drive direction)
AUTOCAL_AZ_ANGLE       = ANGLE_LEFT # joystick direction driven toward the azimuth stop
AUTOCAL_ALT_PARK_SLANT = -68.0      # slant when parked on the bottom stop
AUTOCAL_SEEK_VECTOR    = 0.6        # speed throttle (0..1) during the drive
AUTOCAL_PAUSE_S        = 2.0        # settle pause after both axes are parked

def cardinal(heading: float) -> str:
    """16-point compass label for a magnetic heading in degrees."""
    return _CARDINALS[int((wrap360(heading) + 11.25) // 22.5) % 16]

# as_signed64() and extract_motor_position() moved to engine.dwarf_protocol
# (re-exported above via `import *`).

# Speed in deg/s — 5 gears: 0.1, 1, 5, 10, 30
# Dwarf 3 Tele exposure index table (from data_dwarf3_config.ts)
EXP_TABLE = [
    (0,"1/10000s"),(3,"1/8000s"),(6,"1/6400s"),(9,"1/5000s"),(12,"1/4000s"),
    (15,"1/3200s"),(18,"1/2500s"),(21,"1/2000s"),(24,"1/1600s"),(27,"1/1250s"),
    (30,"1/1000s"),(33,"1/800s"),(36,"1/640s"),(39,"1/500s"),(42,"1/400s"),
    (45,"1/320s"),(48,"1/250s"),(51,"1/200s"),(54,"1/160s"),(57,"1/125s"),
    (60,"1/100s"),(63,"1/80s"),(66,"1/60s"),(69,"1/50s"),(72,"1/40s"),
    (75,"1/30s"),(78,"1/25s"),(81,"1/20s"),(84,"1/15s"),(87,"1/13s"),
    (90,"1/10s"),(93,"1/8s"),(96,"1/6s"),(99,"1/5s"),(102,"1/4s"),
    (105,"1/3s"),(108,"0.4s"),(111,"0.5s"),(114,"0.6s"),(117,"0.8s"),
    (120,"1s"),(123,"1.3s"),(126,"1.6s"),(129,"2s"),(132,"2.5s"),
    (135,"3.2s"),(138,"4s"),(141,"5s"),(144,"6s"),(147,"8s"),
    (150,"10s"),(153,"13s"),(156,"15s"),(159,"30s"),(160,"45s"),
    (162,"60s"),(163,"90s"),(165,"120s"),
]
EXP_LABELS   = [lbl for _,lbl in EXP_TABLE]
EXP_INDICES  = [idx for idx,_ in EXP_TABLE]

# Dwarf 3 Tele gain: the device value IS the gain, 0..240 in steps of 1
# (verified 8 Dec 2026: SET_GAIN 30/60/70/80/120/240 each brightened the image
# and echoed back unchanged; auto exposure picks values like 70. Above 240 the
# image goes black, so never send more). The previous sparse table stopped at
# device value 72 and labelled it "240".
GAIN_MAX = 240
GAIN_TABLE = [(i, i) for i in range(GAIN_MAX + 1)]
GAIN_LABELS  = [str(g) for _,g in GAIN_TABLE]
GAIN_INDICES = [idx for idx,_ in GAIN_TABLE]

# ── Image-quality controls (tele) ─────────────────────────────────────────────
# WHY THERE IS NO BRIGHTNESS CONTROL HERE. One was built and then removed.
# The device does accept CMD_CAMERA_TELE_SET_BRIGHTNESS (10015) and echoes
# the value straight back —
#     SET_BRIGHTNESS 100 → ← [NTF] MOD_15/CMD_15270 {1: 100, 2: 5500, 3: 100}
#     SET_BRIGHTNESS  87 → ← [NTF] MOD_15/CMD_15270 {1:  87, 2: 5000, 3:  87}
# — but the image never changed, at any value, via that command or via the
# SET_ALL_PARAMS block. dwarf_python_api never sets brightness by any
# mechanism either: no brightness branch anywhere, and the field pinned to a
# hardcoded 0 in the single SET_ALL_PARAMS call it makes. Best reading: the
# firmware stores the value without applying it to the live stream. Don't
# re-add a brightness slider on the strength of the proto listing 10015 —
# the command existing and the value echoing back are both true, and neither
# means it does anything.
#
# Exposure and gain are what the reference client actually drives, and what
# EXP_TABLE/GAIN_TABLE above already exist for. websockets_utils.VALID_PAIRS
# documents the device acknowledging SET_EXP / SET_EXP_MODE / SET_GAIN with
# CMD_NOTIFY_TELE_SET_PARAM, so unlike brightness there is a known-good
# confirmation signal to check a change against.
#
# CONTRAST is left as-is: same unverified footing brightness was on, but
# nobody has reported it broken.
CONTRAST_MIN, CONTRAST_MAX, CONTRAST_DEF = -100, 100, 0

# Default slider positions, as offsets into EXP_TABLE / GAIN_TABLE (not raw
# device indices). Unremarkable mid-range starting points; nothing is sent
# until SET is pressed anyway.
EXP_DEF_POS  = EXP_LABELS.index("1/100s")
GAIN_DEF_POS = 0

# White-balance mode enum (UNVERIFIED). Most ISPs use 0=auto, 1=manual.
WB_MODES = [("Auto", 0), ("Manual", 1)]

# Manual WB presets. The integer sent to SET_WB_CT is assumed to be Kelvin; it
# may instead be a table index — UNVERIFIED. WB mode is forced to Manual before
# the temperature is applied (auto WB ignores a manual CT).
WB_CT_TABLE = [
    ("2800K Incand.", 2800),
    ("4000K Fluor.",  4000),
    ("5000K Daylight",5000),
    ("5500K Flash",   5500),
    ("6500K Cloudy",  6500),
    ("7500K Shade",   7500),
]
WB_CT_LABELS = [lbl for lbl, _ in WB_CT_TABLE]

# Joystick speed control:
# The Dwarf 3 firmware uses vector_length (field 2, range 0.0–1.0) as the actual
# speed throttle. The speed field (field 3) appears to be a ceiling but is largely
# ignored — varying it produces no change. Varying vector_length does.
# The analog joystick in Dwarfium computes: vector = drag_distance / max_drag
# Button clicks use vector=0.8 with a fixed speed ceiling of 30°/s.
# We expose vector_length as the speed control with speed field fixed at 30.
VECTORS      = [0.1, 0.3, 0.6, 1.0]    # vector_length = actual speed throttle
SPEED_LABELS = ["Slow (10%)", "Med (30%)", "Fast (60%)", "Max (100%)"]
SPEED_FIELD  = 30.0                     # ceiling deg/s, always max — vector scales it

# Motor IDs, focus directions, name tables, pkt_name(), _packet(), and every
# cmd_*() builder moved to engine.dwarf_protocol (re-exported above).

# ──────────────────────────────────────────────────────────────────────────────
# Bluetooth Joystick Manager
# ──────────────────────────────────────────────────────────────────────────────

STICK_DEADZONE   = 0.15   # ignore stick values below this magnitude
FOCUS_THRESHOLD  = 0.25   # right stick Y must exceed this to start focus
POLL_INTERVAL_MS = 16     # joystick poll rate (~60 Hz) — lower = less input latency

# Analog-stick command coalescing. While the stick is held we only push a new
# cmd_joystick packet when the heading or speed actually changes by more than
# these thresholds. Re-sending an unchanged vector every poll just floods the
# (unbounded) async command queue and delays the STOP packet on release, which
# is what makes the mount feel laggy / drift after let-go. Movement itself is
# continuous on the device side, so resending the identical vector is wasted.
JS_ANGLE_EPS_DEG = 2.0    # heading change (deg) required to resend
JS_VEC_EPS       = 0.02   # speed-vector change required to resend

# Analog left-stick speed ramp. The stick drives speed *itself*, independent of
# the movement-panel speed selection (which still governs the D-pad and the
# on-screen direction buttons). Just past the deadzone the mount crawls at
# JS_STICK_MIN_VEC; at full deflection it runs at JS_STICK_MAX_VEC ("fast").
# Throttle is a fraction of the SPEED_FIELD ceiling (30°/s), so 0.6 ≈ 18°/s.
#
# The response is an expo (power) curve, NOT linear: normalised stick travel t
# is raised to JS_STICK_CURVE before interpolating min→max. With curve > 1 the
# low end builds up slowly (most of the stick's first half stays near the crawl
# speed) for fine framing control, then ramps up steeply toward full stick.
#   1.0 = linear   2.0 = gentle expo   2.5 = default   3.0+ = aggressive expo
JS_STICK_MIN_VEC = 0.04   # slowest crawl at the edge of the deadzone
JS_STICK_MAX_VEC = 0.6    # "fast" at full stick (matches the Fast (60%) preset)
JS_STICK_CURVE   = 3.5    # expo exponent; higher = slower low-end / finer control

class JoystickManager:
    """
    Polls pygame joystick in a background thread and sends commands to the
    DwarfClient. Posts UI events back via the on_* callbacks.

    Control mapping (standard BT gamepad / XInput):
      Left stick        → pan/tilt  (angle + magnitude as vector_length)
      Right stick Y     → focus     (up=FAR continuous, down=NEAR continuous)
      D-pad             → pan/tilt  (step moves using current speed setting)
      LB (button 4)     → speed down
      RB (button 5)     → speed up
      A  (button 0)     → autofocus
      B  (button 1)     → focus stop
      Y  (button 3)     → joystick stop (emergency)
      Start (button 7)  → re-scan for joysticks
    """

    def __init__(self):
        self.client: DwarfClient | None = None
        self.speed_idx_ref = None          # set to App.speed_idx_var after init
        self.active_joystick: 'pygame.joystick.JoystickType | None' = None
        self._thread: threading.Thread | None = None
        self._stop  = threading.Event()
        self._moving   = False   # telescope currently moving via stick
        self._focusing = False   # focus currently running via stick
        self._focus_dir: int | None = None

        # Callbacks (set by App)
        self.on_status    = None   # fn(str) — joystick status line
        self.on_js_list   = None   # fn(list[str]) — available joystick names
        self.on_js_select = None   # fn(int) — currently selected index
        self.on_debug     = None   # fn(dict) — raw axis/button state
        self.on_motion     = None  # fn(angle, vector) — for dead-reckoning
        self.on_motion_stop = None # fn() — for dead-reckoning

    def _log(self, msg):
        if self.on_status:
            self.on_status(msg)

    def scan(self) -> list[str]:
        """Re-scan and return list of joystick names."""
        if not PYGAME_AVAILABLE:
            return []
        pygame.joystick.quit()
        pygame.joystick.init()
        names = []
        for i in range(pygame.joystick.get_count()):
            j = pygame.joystick.Joystick(i)
            j.init()
            names.append(f"[{i}] {j.get_name()}")
        if self.on_js_list:
            self.on_js_list(names)
        return names

    def connect(self, index: int):
        """Connect to joystick by index and start polling."""
        if not PYGAME_AVAILABLE:
            self._log("⚠ pygame not available — pip install pygame")
            return
        self.stop()
        try:
            j = pygame.joystick.Joystick(index)
            j.init()
            self.active_joystick = j
            self._log(f"🎮 Connected: {j.get_name()} "
                      f"({j.get_numaxes()} axes, {j.get_numbuttons()} buttons, "
                      f"{j.get_numhats()} hats)")
            self._stop.clear()
            self._thread = threading.Thread(target=self._poll_loop, daemon=True)
            self._thread.start()
        except Exception as e:
            self._log(f"❌ Joystick connect failed: {e}")

    def stop(self):
        """Stop polling and release joystick."""
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        self._send_stop_if_moving()
        self.active_joystick = None
        self._log("🎮 Joystick disconnected")

    def _send_stop_if_moving(self):
        if self._moving and self.client and self.client.connected:
            self.client.send(cmd_joystick_stop())
            self._moving = False
            if self.on_motion_stop: self.on_motion_stop()
        if self._focusing and self.client and self.client.connected:
            self.client.send(cmd_focus_continu_stop())
            self._focusing = False
            self._focus_dir = None

    def _get_speed(self) -> tuple[float, int]:
        """Returns (vector_length, idx) from the shared speed_idx_var."""
        idx = self.speed_idx_ref.get() if self.speed_idx_ref else 1
        return VECTORS[idx], idx

    def _poll_loop(self):
        j = self.active_joystick
        if j is None:
            return

        prev_buttons = {}
        prev_hat     = (0, 0)
        hat_moving   = False
        _dbg_tick    = 0
        _last_dbg    = {}
        _last_ang    = None    # last heading actually sent (deg) while moving
        _last_vec    = 0.0     # last speed vector actually sent while moving

        while not self._stop.is_set():
            try:
                # Drain pygame event queue (required for axis/button state to update)
                for event in pygame.event.get():
                    if event.type == pygame.JOYDEVICEREMOVED:
                        self._log("🎮 Joystick disconnected")
                        return

                # ── Debug readout (~ every 0.5 s, independent of poll rate) ──
                _dbg_tick += 1
                if _dbg_tick % max(1, int(500 / POLL_INTERVAL_MS)) == 0 and self.on_debug:
                    dbg = {}
                    for i in range(min(j.get_numaxes(), 8)):
                        v = round(j.get_axis(i), 2)
                        if abs(v) > 0.02:
                            dbg[f'ax{i}'] = v
                    for i in range(j.get_numhats()):
                        h = j.get_hat(i)
                        if h != (0,0):
                            dbg[f'ht{i}'] = h
                    for i in range(j.get_numbuttons()):
                        if j.get_button(i):
                            dbg[f'bt{i}'] = 1
                    if dbg != _last_dbg:
                        self.on_debug(dbg)
                        _last_dbg = dbg.copy()
                    elif dbg == {} and _last_dbg != {}:
                        self.on_debug({})
                        _last_dbg = {}

                # ── Left stick → pan/tilt ──────────────────────────────────
                ax = j.get_axis(0) if j.get_numaxes() > 0 else 0.0
                ay = j.get_axis(1) if j.get_numaxes() > 1 else 0.0
                magnitude = min(1.0, math.sqrt(ax**2 + ay**2))

                if magnitude > STICK_DEADZONE:
                    angle   = math.degrees(math.atan2(-ay, ax))
                    if angle < 0:
                        angle += 360
                    # Expo speed ramp driven by the stick itself, independent of
                    # the movement-panel speed. Re-map magnitude from the
                    # deadzone edge (→0) to full deflection (→1), apply the expo
                    # curve so the low end builds slowly for fine control, then
                    # interpolate JS_STICK_MIN_VEC → JS_STICK_MAX_VEC.
                    t = (magnitude - STICK_DEADZONE) / (1.0 - STICK_DEADZONE)
                    t = max(0.0, min(1.0, t))
                    curved = t ** JS_STICK_CURVE
                    scaled_vector = JS_STICK_MIN_VEC + curved * (JS_STICK_MAX_VEC - JS_STICK_MIN_VEC)
                    if self.client and self.client.connected:
                        # Only transmit when first moving or the heading/speed
                        # changed enough — avoids flooding the command queue and
                        # keeps the STOP-on-release packet from queuing behind a
                        # backlog. (-180,180] circular diff handles 359°→1° wrap.
                        d_ang = 999.0 if _last_ang is None else \
                                abs((angle - _last_ang + 180) % 360 - 180)
                        d_vec = abs(scaled_vector - _last_vec)
                        if (not self._moving) or d_ang >= JS_ANGLE_EPS_DEG \
                                or d_vec >= JS_VEC_EPS:
                            self.client.send(cmd_joystick(angle, scaled_vector, SPEED_FIELD))
                            _last_ang = angle
                            _last_vec = scaled_vector
                        self._moving = True
                        if self.on_motion: self.on_motion(angle, scaled_vector)
                elif self._moving:
                    if self.client and self.client.connected:
                        self.client.send(cmd_joystick_stop())
                    self._moving = False
                    _last_ang = None        # force a fresh send on next move
                    _last_vec = 0.0
                    if self.on_motion_stop: self.on_motion_stop()

                # ── Right stick Y → focus ──────────────────────────────────
                focus_axis = j.get_axis(3) if j.get_numaxes() > 3 else 0.0
                if abs(focus_axis) > FOCUS_THRESHOLD:
                    direction = FOCUS_FAR if focus_axis < 0 else FOCUS_NEAR
                    if not self._focusing or self._focus_dir != direction:
                        if self.client and self.client.connected:
                            self.client.send(cmd_focus_continu_start(direction))
                        self._focusing   = True
                        self._focus_dir  = direction
                elif self._focusing:
                    if self.client and self.client.connected:
                        self.client.send(cmd_focus_continu_stop())
                    self._focusing  = False
                    self._focus_dir = None

                # ── D-pad (hat 0) → discrete moves ────────────────────────
                if j.get_numhats() > 0:
                    hat = j.get_hat(0)
                    hx, hy = hat
                    if hat != (0, 0) and not hat_moving:
                        # hat pressed: (1,0)=right, (-1,0)=left, (0,1)=up, (0,-1)=down
                        if hx == 1:   a = ANGLE_RIGHT
                        elif hx == -1: a = ANGLE_LEFT
                        elif hy == 1:  a = ANGLE_UP
                        else:          a = ANGLE_DOWN
                        vec, _ = self._get_speed()
                        if self.client and self.client.connected:
                            self.client.send(cmd_joystick(a, vec, SPEED_FIELD))
                        hat_moving = True
                        if self.on_motion: self.on_motion(a, vec)
                    elif hat == (0, 0) and hat_moving:
                        if self.client and self.client.connected:
                            self.client.send(cmd_joystick_stop())
                        hat_moving = False
                        if self.on_motion_stop: self.on_motion_stop()
                else:
                    # Some controllers map D-pad to axes 6/7 (XInput)
                    if j.get_numaxes() > 7:
                        dx = j.get_axis(6)
                        dy = j.get_axis(7)
                        if abs(dx) > 0.5 or abs(dy) > 0.5:
                            a = ANGLE_RIGHT if dx > 0 else ANGLE_LEFT if dx < -0.5 else                                 ANGLE_DOWN if dy > 0 else ANGLE_UP
                            vec, _ = self._get_speed()
                            if not hat_moving and self.client and self.client.connected:
                                self.client.send(cmd_joystick(a, vec, SPEED_FIELD))
                                hat_moving = True
                                if self.on_motion: self.on_motion(a, vec)
                        elif hat_moving:
                            if self.client and self.client.connected:
                                self.client.send(cmd_joystick_stop())
                            hat_moving = False
                            if self.on_motion_stop: self.on_motion_stop()

                # ── Buttons (edge-triggered) ────────────────────────────────
                for btn in range(j.get_numbuttons()):
                    pressed = bool(j.get_button(btn))
                    was     = prev_buttons.get(btn, False)
                    if pressed and not was:   # rising edge only
                        self._on_button(btn)
                    prev_buttons[btn] = pressed

            except Exception as e:
                self._log(f"⚠ Joystick poll error: {e}")
                break

            self._stop.wait(POLL_INTERVAL_MS / 1000)

        self._send_stop_if_moving()

    def _on_button(self, btn: int):
        """Handle button press (rising edge)."""
        client = self.client
        connected = client and client.connected

        if btn == 0:   # A / Cross → autofocus
            if connected:
                client.send(cmd_focus_auto(), "🎮 → AUTOFOCUS")
        elif btn == 1:  # B / Circle → stop focus
            if connected:
                client.send(cmd_focus_continu_stop(), "🎮 → FOCUS_STOP")
                self._focusing = False
        elif btn == 3:  # Y / Triangle → emergency stop
            if connected:
                client.send(cmd_joystick_stop(), "🎮 → JOYSTICK_STOP (Y)")
                self._moving = False
        elif btn == 4:  # LB → speed down
            if self.speed_idx_ref:
                idx = max(0, self.speed_idx_ref.get() - 1)
                self.speed_idx_ref.set(idx)
                self._log(f"🎮 Speed → {SPEED_LABELS[idx]}")
        elif btn == 5:  # RB → speed up
            if self.speed_idx_ref:
                idx = min(len(VECTORS)-1, self.speed_idx_ref.get() + 1)
                self.speed_idx_ref.set(idx)
                self._log(f"🎮 Speed → {SPEED_LABELS[idx]}")
        elif btn == 7:  # Start → re-scan
            self.scan()

# ──────────────────────────────────────────────────────────────────────────────
# Async WebSocket client
# ──────────────────────────────────────────────────────────────────────────────

# DwarfClient moved to engine.dwarf_protocol (re-exported above via import *).

# ──────────────────────────────────────────────────────────────────────────────
# Live RTSP stream viewer (Dwarf 3 tele = rtsp://IP:554/ch0/stream0)
# ──────────────────────────────────────────────────────────────────────────────

try:
    import cv2
    import numpy as np
    CV2_AVAILABLE = True
except Exception:
    CV2_AVAILABLE = False

try:
    from PIL import Image, ImageTk
    PIL_AVAILABLE = True
except Exception:
    PIL_AVAILABLE = False

import urllib.request
import urllib.error


def probe_stream(host: str, path: str = STREAM_TELE_PATH, timeout: float = 4.0) -> str:
    """Probe the RTSP server: open port 554, then send an RTSP OPTIONS and read
    the status line. Returns a human-readable status."""
    try:
        s = socket.create_connection((host, RTSP_PORT), timeout=timeout)
    except Exception as e:
        return f"❌ RTSP port {RTSP_PORT} closed/unreachable ({type(e).__name__}). " \
               f"Camera probably isn't open — the RTSP server only runs once a camera is OPEN."
    try:
        url = rtsp_url(host, path)
        req = (f"OPTIONS {url} RTSP/1.0\r\nCSeq: 1\r\n"
               f"User-Agent: dwarf3_controller\r\n\r\n").encode()
        s.sendall(req)
        s.settimeout(timeout)
        resp = s.recv(512).decode('latin1', 'replace')
        line1 = resp.splitlines()[0] if resp else '(no response)'
        if 'RTSP/1.0 200' in resp or '200 OK' in resp:
            return f"✅ RTSP {url} reachable — server replied: {line1}"
        if resp:
            return f"⚠ RTSP {url} port open, server replied: {line1}"
        return f"⚠ RTSP port {RTSP_PORT} open but no OPTIONS reply (some firmwares " \
               f"only answer DESCRIBE — try ▶ VIEW, OpenCV will still connect)."
    except Exception as e:
        return f"⚠ RTSP port {RTSP_PORT} open but probe failed: {type(e).__name__}: {e} " \
               f"(try ▶ VIEW anyway — OpenCV's DESCRIBE may still work)"
    finally:
        try: s.close()
        except Exception: pass


class StreamViewer:
    """
    Reads the Dwarf 3's RTSP live stream and shows it in an OpenCV window.

    The Dwarf 3 serves rtsp://IP:554/ch0/stream0 (tele) once the camera is open
    — same source Dwarfium feeds into MediaMTX. OpenCV's FFmpeg backend decodes
    the H.264/H.265 directly. The latest decoded frame is exposed as
    `self.latest_frame` (BGR ndarray) and pushed to `self.on_frame` so it can be
    fed straight into ONS instead of being displayed here.
    """

    def __init__(self, log_q: queue.Queue):
        self.log_q = log_q
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()
        self.latest_frame = None
        self.frame_count = 0
        self.on_frame = None     # optional callback(frame_bgr) — e.g. ONS hand-off

    def _log(self, msg):
        ts = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        self.log_q.put(f"[{ts}] {msg}")

    def start(self, host: str, path: str = STREAM_TELE_PATH, show: bool = True):
        if not CV2_AVAILABLE:
            self._log("❌ Viewer needs OpenCV — pip install opencv-python numpy")
            return
        self.stop()
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run, args=(host, path, show), daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        t = self._thread
        if t and t.is_alive():
            t.join(timeout=2.0)
        self._thread = None

    def _open_capture(self, url: str):
        # Low-latency RTSP (see VideoPane._open_capture for rationale). UDP by
        # default for lowest latency; set RTSP_TRANSPORT=tcp to fall back if the
        # wifi link drops packets.
        transport = os.environ.get("RTSP_TRANSPORT", "udp")
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            f"rtsp_transport;{transport}"
            "|fflags;nobuffer"
            "|flags;low_delay"
            "|reorder_queue_size;0"
            "|max_delay;100000"
            "|stimeout;5000000")
        cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # low latency: keep newest frame
        except Exception:
            pass
        return cap

    def _run(self, host: str, path: str, show: bool):
        url = rtsp_url(host, path)
        win = f"Dwarf 3 — {'TELE' if path == STREAM_TELE_PATH else 'WIDE'} (RTSP)"
        self._log(f"📹 opening RTSP {url}")
        if show:
            cv2.namedWindow(win, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(win, 960, 540)

        last_report = datetime.now(); fps_count = 0
        try:
            while not self._stop.is_set():
                cap = self._open_capture(url)
                if not cap or not cap.isOpened():
                    self._log("⚠ RTSP not open yet — is the tele camera open? "
                              "retrying in 1.5s (Connect, then ▶). Ctrl-stop to abort.")
                    if cap: cap.release()
                    if self._stop.wait(1.5): break
                    continue
                self._log("✅ RTSP connected — decoding frames")
                while not self._stop.is_set():
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        self._log("⚠ frame read failed — reconnecting")
                        break
                    self.latest_frame = frame
                    self.frame_count += 1; fps_count += 1
                    if self.on_frame:
                        try: self.on_frame(frame)
                        except Exception as e: self._log(f"⚠ on_frame error: {e}")
                    if show:
                        cv2.imshow(win, frame)
                        if (cv2.waitKey(1) & 0xFF) in (ord('q'), 27):
                            self._stop.set(); break
                    now = datetime.now()
                    if (now - last_report).total_seconds() >= 2.0:
                        fps = fps_count / (now - last_report).total_seconds()
                        self._log(f"📹 streaming — {self.frame_count} frames, {fps:.1f} fps")
                        fps_count = 0; last_report = now
                cap.release()
        except Exception as e:
            self._log(f"❌ stream error: {type(e).__name__}: {e}")
        finally:
            if show:
                try: cv2.destroyWindow(win)
                except Exception: pass
            self._log("📹 stream viewer stopped")


# ──────────────────────────────────────────────────────────────────────────────
# GUI
# ──────────────────────────────────────────────────────────────────────────────

BG       = '#0a0e1a'
PANEL    = '#111827'
ACCENT   = '#1e40af'
ACLT     = '#3b82f6'
BTNBG    = '#1e293b'
BTNFG    = '#e2e8f0'
BTNACT   = '#334155'
TXT      = '#94a3b8'
TXTBR    = '#e2e8f0'
GREEN    = '#22c55e'
RED      = '#ef4444'
ORANGE   = '#f97316'
YELLOW   = '#facc15'
PURPLE   = '#7c3aed'

FM  = ('Consolas', 10)
FT  = ('Consolas', 12, 'bold')
FL  = ('Consolas', 9)
FBG = ('Consolas', 14, 'bold')
FS  = ('Consolas', 8)            # compact controls
FSB = ('Consolas', 8, 'bold')

# Dwarf body-temperature readout escalation (STATUS block, "Temp" cell).
TEMP_WARN_C     = 60.0    # >= this: readout turns red
TEMP_HOT_C      = 65.0    # >= this: also goes bold/larger + flashes
TEMP_SHUTDOWN_C = 66.0    # >= this: power the Dwarf down automatically
TEMP_FLASH_MS   = 400     # flash interval (ms) while in the "hot" zone


# RTSP stall handling. OpenCV's ffmpeg backend has its own internal
# "interrupt callback" read watchdog — the `_opencv_ffmpeg_interrupt_callback
# Stream timeout triggered after ~30000ms` warnings on stderr are it firing —
# but it defaults to a slow ~30s and, on UDP transport in particular, doesn't
# reliably kick a wedged cap.read() loose (UDP has no "connection closed"
# signal, so a burst of packet loss can leave ffmpeg's RTP depacketizer
# waiting indefinitely with no clean failure). That's what looks like "the
# pane disconnects from do.py but the Dwarf keeps streaming" — the device
# has no idea our reader stopped consuming; there's nothing for it to notice.
#
# Two layers of defense:
#   1. Ask OpenCV itself for a much shorter open/read timeout via the
#      CAP_PROP_OPEN_TIMEOUT_MSEC / CAP_PROP_READ_TIMEOUT_MSEC params
#      (only takes effect when passed to the VideoCapture constructor,
#      not via cap.set() after the fact).
#   2. A hard application-level watchdog (_RTSPReadWorker below) that runs
#      cap.read() on its own thread and gives the reader loop a real,
#      guaranteed upper bound on how long it'll wait for a frame — so even
#      if OpenCV's own timeout doesn't fire cleanly, we still recover.
RTSP_OPEN_TIMEOUT_MS = 5000
RTSP_READ_TIMEOUT_MS = 5000
RTSP_STALL_TIMEOUT_S = 6.0                       # app-level backstop
RTSP_RECONNECT_BACKOFF_S = (1.0, 2.0, 3.0, 5.0)  # capped, resets on success

# Auto-reconnect for the Dwarf control connection itself (the WebSocket, not
# the RTSP video stream above) after an unexpected drop — e.g. a Wi-Fi blip —
# as opposed to the operator deliberately pressing DISC.
WS_RECONNECT_MAX_ATTEMPTS = 5
WS_RECONNECT_DELAY_MS = 5000


class _RTSPReadWorker:
    """Runs cap.read() on a dedicated thread so a stalled/blocked read can be
    timed out from the caller's side without ever calling cap.release() from
    a different thread than the one that's actually inside cap.read() —
    doing that is a known way to crash OpenCV's ffmpeg backend.

    On a stall, the reader loop calls abandon() and simply walks away from
    both this worker and its VideoCapture; a fresh capture is opened for the
    next attempt. The abandoned worker keeps running until its blocked
    cap.read() finally returns (or errors), notices it's been abandoned, and
    releases the capture itself — self-cleaning, no cross-thread release."""

    def __init__(self, cap: "cv2.VideoCapture"):
        self.cap = cap
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._abandoned = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._abandoned.is_set():
            try:
                ok, frame = self.cap.read()
            except Exception:
                ok, frame = False, None
            if self._abandoned.is_set():
                try:
                    self.cap.release()
                except Exception:
                    pass
                return
            try:
                while not self._q.empty():
                    self._q.get_nowait()   # keep only the newest result
                self._q.put_nowait((ok, frame))
            except Exception:
                pass
            if not ok:
                return

    def read(self, timeout: float):
        """Returns (ok, frame), or None if no result arrived within
        `timeout` seconds (a stall, from the caller's point of view)."""
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            return None

    def abandon(self) -> None:
        self._abandoned.set()


class VideoPane:
    """Embedded RTSP video pane.

    Reads one channel (ch0 tele / ch1 wide) in a background thread and renders
    the latest frame into a tk.Label on the MAIN thread (via Pillow) — no separate
    OpenCV window. All tk calls happen in render(), which the App drives from its
    after() loop, so there are no cross-thread tk violations. The newest decoded
    frame is exposed as `latest_frame` (BGR ndarray) and pushed to `on_frame` so
    it can be fed straight into ONS.
    """
    def __init__(self, parent, title, path, log_q):
        self.path = path
        self.log_q = log_q
        self.host = None
        self.latest_frame = None
        self.on_frame = None
        self.frame_count = 0
        self._stop = threading.Event()
        self._thread = None
        self._imgtk = None
        self._status = "idle"
        self._fps = 0.0
        self._dirty_id = -1          # frame_count of last rendered frame
        self._last_box = None        # (w,h) of last render — re-render on change

        self.frame = tk.Frame(parent, bg='#000000',
                              highlightthickness=1, highlightbackground=PANEL)
        bar = tk.Frame(self.frame, bg=PANEL)
        bar.pack(fill='x', side='top')
        tk.Label(bar, text=title, font=FL, fg=ACLT, bg=PANEL, anchor='w').pack(side='left', padx=6, pady=2)
        self._info = tk.Label(bar, text="idle", font=('Consolas', 8), fg=TXT, bg=PANEL, anchor='e')
        self._info.pack(side='right', padx=6)
        self.display = tk.Label(self.frame, bg='black',
                                text="(no signal)\nConnect, then ▶ VIEW",
                                fg='#334155', font=FL, compound='center')
        self.display.pack(fill='both', expand=True)

    def _log(self, m):
        self.log_q.put(f"[{datetime.now().strftime('%H:%M:%S.%f')[:-3]}] {m}")

    def start(self, host):
        if not CV2_AVAILABLE:
            self._log("❌ Embedded video needs OpenCV — pip install opencv-python numpy"); return
        if not PIL_AVAILABLE:
            self._log("❌ Embedded video needs Pillow — pip install pillow"); return
        if (self._thread and self._thread.is_alive()
                and self.host == host and not self._stop.is_set()):
            return                       # already streaming this host — no restart
        self.host = host
        self.stop()
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        t = self._thread
        if t and t.is_alive():
            # Join window covers the worst case: mid-wait inside
            # worker.read(RTSP_STALL_TIMEOUT_S), which only re-checks
            # self._stop after that wait returns.
            t.join(timeout=RTSP_STALL_TIMEOUT_S + 1.0)
        self._thread = None
        self._status = "stopped"

    def _open_capture(self, url):
        # Low-latency RTSP. The previous default carried a 500 ms reorder buffer
        # (max_delay) and no low-delay flags, which dominated steady-state lag.
        #   rtsp_transport      udp = lowest latency (default; confirmed best on
        #                       this link). Set RTSP_TRANSPORT=tcp env to fall
        #                       back to TCP if the wifi link starts dropping
        #                       packets (UDP loss shows as decode artifacts).
        #   fflags;nobuffer     don't buffer demuxed packets ahead of decode
        #   flags;low_delay     ask the decoder not to hold frames for reordering
        #   reorder_queue_size  0 = no RTP reorder buffer (newest frame wins)
        #   max_delay           100 ms cap (was 500 ms)
        # setdefault() still lets an explicit env override win.
        transport = os.environ.get("RTSP_TRANSPORT", "udp")
        os.environ.setdefault(
            "OPENCV_FFMPEG_CAPTURE_OPTIONS",
            f"rtsp_transport;{transport}"
            "|fflags;nobuffer"
            "|flags;low_delay"
            "|reorder_queue_size;0"
            "|max_delay;100000"
            "|stimeout;5000000")
        # `stimeout` above is an ffmpeg AVOption for the RTSP control
        # connection; it does NOT reliably bound cap.read() on a stalled UDP
        # data stream (that's the real cause of the ~30s
        # _opencv_ffmpeg_interrupt_callback stalls). CAP_PROP_OPEN_TIMEOUT_MSEC
        # / CAP_PROP_READ_TIMEOUT_MSEC are OpenCV's own watchdog and only
        # take effect when passed to the constructor (cap.set() after the
        # fact is too late) — only supported on OpenCV >= 4.5.3, hence the
        # fallback to the plain two-arg form below.
        try:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG, [
                cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, RTSP_OPEN_TIMEOUT_MS,
                cv2.CAP_PROP_READ_TIMEOUT_MSEC, RTSP_READ_TIMEOUT_MS,
            ])
        except Exception:
            cap = cv2.VideoCapture(url, cv2.CAP_FFMPEG)
        try: cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)   # low latency: keep newest frame
        except Exception: pass
        return cap

    def _reader(self):
        url = rtsp_url(self.host, self.path)
        self._log(f"📹 opening RTSP {url}")
        last = datetime.now(); fc = 0
        backoff_idx = 0
        while not self._stop.is_set():
            self._status = "connecting…"
            cap = self._open_capture(url)
            if not cap or not cap.isOpened():
                self._status = "waiting for RTSP… (camera opening)"
                if cap: cap.release()
                if self._stop.wait(1.5): break
                continue
            if backoff_idx > 0:
                self._log(f"✅ {self.path} reconnected")
            backoff_idx = 0
            self._status = "live"
            worker = _RTSPReadWorker(cap)
            while not self._stop.is_set():
                result = worker.read(RTSP_STALL_TIMEOUT_S)
                if result is None:
                    # App-level backstop: cap.read() has been blocked longer
                    # than our own timeout, regardless of what OpenCV/ffmpeg's
                    # internal watchdog is doing. Abandon this capture+worker
                    # (never release from here — see _RTSPReadWorker) and
                    # force a fresh reconnect instead of waiting it out.
                    self._log(f"⚠ {self.path} stalled >{RTSP_STALL_TIMEOUT_S:.0f}s "
                              f"— forcing reconnect")
                    worker.abandon()
                    self._status = "reconnecting…"
                    break
                ok, frame = result
                if not ok or frame is None:
                    self._log(f"⚠ {self.path} read failed — reconnecting")
                    self._status = "reconnecting…"
                    break
                self.latest_frame = frame
                self.frame_count += 1; fc += 1
                if self.on_frame:
                    try: self.on_frame(frame)
                    except Exception: pass
                now = datetime.now(); dt = (now - last).total_seconds()
                if dt >= 1.0:
                    self._fps = fc / dt; fc = 0; last = now
            if not worker._abandoned.is_set():
                # Normal EOF/read-failure path: the worker thread has already
                # returned, so it's safe to release from here.
                try: cap.release()
                except Exception: pass
            # Backoff before the next reconnect attempt so a persistently
            # broken link doesn't hammer the Dwarf with rapid re-opens.
            if not self._stop.is_set():
                delay = RTSP_RECONNECT_BACKOFF_S[
                    min(backoff_idx, len(RTSP_RECONNECT_BACKOFF_S) - 1)]
                backoff_idx += 1
                if self._stop.wait(delay): break
        self._status = "stopped"

    def render(self, box=None):
        """Called on the MAIN thread by App._video_tick().

        box: optional (w, h). When given, the frame is scaled to fit that box
        (aspect preserved) and centered on a black canvas of exactly that size,
        so two panes sharing the same box produce identical-sized images even
        when the tele/wide source resolutions differ."""
        self._info.configure(text=f"{self._status}  {self._fps:.0f}fps" if self._status == "live" else self._status)
        frame = self.latest_frame
        if frame is None or not PIL_AVAILABLE:
            return
        cur_box = box if box is not None else (self.display.winfo_width(), self.display.winfo_height())
        if self.frame_count == self._dirty_id and cur_box == self._last_box:
            return                                  # nothing new and same geometry
        self._dirty_id = self.frame_count
        self._last_box = cur_box
        if box is not None:
            tw, th = box
        else:
            tw, th = cur_box
        if tw < 16 or th < 16:
            return
        fh, fw = frame.shape[:2]
        scale = min(tw / fw, th / fh)
        nw, nh = max(1, int(fw * scale)), max(1, int(fh * scale))
        try:
            resized = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
            if box is not None and (nw != tw or nh != th):
                # letterbox onto a fixed-size black canvas → both panes match exactly
                canvas = np.zeros((th, tw, 3), dtype=rgb.dtype)
                y0 = (th - nh) // 2; x0 = (tw - nw) // 2
                canvas[y0:y0 + nh, x0:x0 + nw] = rgb
                rgb = canvas
            self._imgtk = ImageTk.PhotoImage(Image.fromarray(rgb))
            self.display.configure(image=self._imgtk, text="")
        except Exception:
            pass


class CompassWidget:
    """Compact dark compass rose + slant gauge drawn on a tk.Canvas.

    update(heading, slant) redraws a north-up rose with a needle at the current
    magnetic heading, plus a small vertical bar showing degrees off horizon.
    A faint 'ghost' needle/marker shows the active GOTO target when set."""
    SIZE = 150

    def __init__(self, parent):
        s = self.SIZE
        self.c = tk.Canvas(parent, width=s, height=s, bg=PANEL,
                           highlightthickness=0, bd=0)
        self.heading = 0.0
        self.slant = 0.0
        self.tgt_heading = None
        self.tgt_slant = None
        self._draw()

    def pack(self, **kw):
        self.c.pack(**kw)

    def set_target(self, heading, slant):
        self.tgt_heading = heading
        self.tgt_slant = slant
        self._draw()

    def clear_target(self):
        self.tgt_heading = self.tgt_slant = None
        self._draw()

    def update(self, heading, slant):
        self.heading = heading
        self.slant = slant
        self._draw()

    def _needle(self, cx, cy, r, heading, color, width):
        # screen angle: 0°=N=up, increasing clockwise
        a = math.radians(heading - 90.0)
        x = cx + r * math.cos(a)
        y = cy + r * math.sin(a)
        self.c.create_line(cx, cy, x, y, fill=color, width=width,
                           arrow='last', arrowshape=(9, 11, 4))

    def _draw(self):
        c = self.c
        c.delete('all')
        s = self.SIZE
        # compass occupies left portion; slant gauge a thin strip on the right
        cx, cy, r = s * 0.40, s * 0.50, s * 0.36
        c.create_oval(cx - r, cy - r, cx + r, cy + r, outline=ACLT, width=1)
        for i, lbl in enumerate(("N", "E", "S", "W")):
            a = math.radians(i * 90 - 90)
            lx = cx + (r + 8) * math.cos(a)
            ly = cy + (r + 8) * math.sin(a)
            col = RED if lbl == "N" else TXT
            c.create_text(lx, ly, text=lbl, fill=col, font=('Consolas', 7, 'bold'))
        for d in range(0, 360, 30):                       # minor ticks
            a = math.radians(d - 90)
            c.create_line(cx + (r - 4) * math.cos(a), cy + (r - 4) * math.sin(a),
                          cx + r * math.cos(a), cy + r * math.sin(a),
                          fill='#334155', width=1)
        if self.tgt_heading is not None:                  # ghost target needle
            self._needle(cx, cy, r - 4, self.tgt_heading, '#475569', 1)
        self._needle(cx, cy, r - 4, self.heading, ACLT, 3)
        c.create_oval(cx - 2, cy - 2, cx + 2, cy + 2, fill=TXTBR, outline='')
        # ── slant gauge (vertical, -10..90° off horizon) ──
        gx = s * 0.86
        gy0, gy1 = s * 0.14, s * 0.78
        c.create_line(gx, gy0, gx, gy1, fill='#334155', width=1)
        c.create_line(gx - 5, gy1, gx + 5, gy1, fill=TXT)             # horizon (0°)
        c.create_text(gx + 8, gy1, text="0", fill=TXT, font=('Consolas', 6), anchor='w')
        c.create_text(gx + 8, gy0, text="90", fill=TXT, font=('Consolas', 6), anchor='w')

        def _y(sl):
            sl = max(-10.0, min(90.0, sl))
            return gy1 - (sl + 10.0) / 100.0 * (gy1 - gy0)
        if self.tgt_slant is not None:
            ty = _y(self.tgt_slant)
            c.create_line(gx - 5, ty, gx + 5, ty, fill='#475569', width=1)
        sy = _y(self.slant)
        c.create_line(gx - 6, sy, gx + 6, sy, fill=GREEN, width=3)


class App:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("Dwarf 3 Controller  ·  ONS Integration Test")
        self.root.configure(bg=BG)
        self.root.minsize(920, 740)
        self.log_q: queue.Queue = queue.Queue()
        self.client: DwarfClient | None = None
        self.tele_pane: VideoPane | None = None   # created in _build
        self.wide_pane: VideoPane | None = None
        self._keys: set = set()
        self._recording = False
        # Auto-reconnect after an unexpected drop (network blip, not the
        # operator pressing DISC) — see _set_status()/_try_reconnect().
        self._reconnecting = False
        self._reconnect_attempts = 0
        self._reconnect_job = None

        # ── Pointing (magnetic heading + slant) via DEAD RECKONING ──
        # The Dwarf 3 returns a frozen sentinel for motor position, so we can't
        # read where it points. Instead we integrate commanded motion over time as
        # a MECHANICAL offset from the mount's centre (the position at CALIBRATE):
        #   mech_az  += cos(joy_angle) · vector · slew_dps · az_sign · dt
        #   mech_alt += sin(joy_angle) · vector · slew_dps · alt_sign · dt
        # Displayed heading = cal_heading + mech_az ; slant = cal_slant + mech_alt.
        # Tracking mechanical offset (not wrapped heading) lets us enforce the
        # ±MECH_LIMIT_DEG hard-stop and pick a GOTO path that never crosses it.
        self._dr_lock = threading.Lock()
        self._mech_az = 0.0              # mechanical offset from centre (deg, unwrapped)
        self._mech_alt = 0.0
        self._cal_heading = 0.0          # heading at centre (mech_az = 0)
        self._cal_slant = 0.0            # slant at centre (mech_alt = 0)
        self._calibrated = False
        self._mv_active = False          # a motion command is currently in effect
        self._mv_angle = 0.0             # its joystick angle (deg)
        self._mv_vector = 0.0            # its vector_length (0..1)
        self._mv_last_t = None           # monotonic time of last integration
        self._seg_az0 = 0.0              # mech offsets at start of current motion segment
        self._seg_alt0 = 0.0
        self._seg_t0 = None              # monotonic time the current segment began
        self._dr_maxslew = 30.0          # cached deg/s at vector=1.0 (from slew_var)
        self._dr_lead = 2.0              # cached overshoot-lead degrees (from lead_var)
        self._dr_az_sign = 1.0
        self._dr_alt_sign = 1.0
        self._goto_thread = None
        self._goto_stop = threading.Event()

        self.heading_var   = tk.StringVar(value="--")
        self.slant_var     = tk.StringVar(value="--")
        self.rawpos_var    = tk.StringVar(value="dead-reckoning — CALIBRATE to set reference")
        self.cal_hdg_var   = tk.StringVar(value="0")
        self.cal_slant_var = tk.StringVar(value="0")
        self.goto_hdg_var  = tk.StringVar(value="0")
        self.goto_slant_var= tk.StringVar(value="0")
        self.slew_var      = tk.StringVar(value="30")     # deg/s at full vector (calibrate this)
        self.lead_var      = tk.StringVar(value="2.0")    # overshoot lead to cancel open-loop lag
        self.az_rev_var    = tk.BooleanVar(value=False)   # reverse azimuth direction
        self.alt_rev_var   = tk.BooleanVar(value=False)   # reverse altitude direction
        self.goto_status_var = tk.StringVar(value="idle")
        self.pos_debug_var = tk.BooleanVar(value=False)    # log raw GET_POSITION replies
        self.equal_panes_var = tk.BooleanVar(value=True)   # launch with matched pane sizes

        # Vars
        self._ip_history    = load_ip_history()            # most-recent-first
        self.ip_var        = tk.StringVar(
            value=self._ip_history[0] if self._ip_history else DEFAULT_IP)
        self.status_var    = tk.StringVar(value="● DISCONNECTED")
        self.focus_var     = tk.StringVar(value="--")
        self.battery_var   = tk.StringVar(value="--")
        self.temp_var      = tk.StringVar(value="--")
        self.mode_var      = tk.StringVar(value="--")
        self.speed_idx_var = tk.IntVar(value=1)       # index into VECTORS (30% = default)
        self.contrast_var  = tk.IntVar(value=CONTRAST_DEF)
        # Positions into EXP_TABLE / GAIN_TABLE, not raw device indices —
        # the device's own indices are sparse (exposure steps by 3, gain
        # jumps 3→6), so a slider has to run over table positions and map
        # through the table on the way out.
        self.exp_idx_var  = tk.IntVar(value=EXP_DEF_POS)
        self.gain_idx_var = tk.IntVar(value=GAIN_DEF_POS)
        # White balance is locked to 5000K (manual) via a checkbox + SET button;
        # the per-temperature/per-mode combos were removed. Default: locked on.
        self.wb_lock_var   = tk.BooleanVar(value=True)
        # Focus auto-set target applied once the camera opens. None = disabled
        # (dcnt standalone). do.py sets this to 575 so focus is established on start.
        self._focus_autoset_target = None
        # Tele ISP param block. Contrast (and other image params) must be sent as
        # a complete SET_ALL_PARAMS block; the standalone SET_CONTRAST command is
        # ignored by Dwarf 3 firmware. exp/gain entries here are kept in sync by
        # the exposure/gain handlers so setting contrast re-asserts the user's
        # current exposure/gain rather than resetting them. Values match the
        # reference client's neutral defaults.
        self._isp = {
            "exp_mode": 0, "exp_index": 0, "gain_mode": 1, "gain_index": 0,
            "ircut_value": 0, "wb_mode": 0, "wb_index_type": 2, "wb_index": 0,
            "brightness": 0, "contrast": CONTRAST_DEF, "hue": 0,
            "saturation": 0, "sharpness": 50, "jpg_quality": 80,
        }
        self.device_var    = tk.StringVar(value="Dwarf 3 (auto)")

        self._build()
        self._poll_log()
        self._video_tick()   # main-thread render loop for the embedded panes
        self._dr_tick()      # dead-reckoning integrator + heading/slant display
        self._pointing_poll()  # GET_POSITION polling (debug only, when 'log pos' is on)

        # Joystick manager
        self._js = JoystickManager()
        self._js.on_status    = lambda msg: self.root.after(0, lambda m=msg: self._js_status_var.set(m))
        self._js.on_js_list   = lambda names: self.root.after(0, lambda n=names: self._js_update_list(n))
        self._js.on_debug     = lambda d: self.root.after(0, lambda v=d: self._js_debug_var.set(
            "  ".join(f"{k}={v}" for k,v in v.items()) if v else ""))
        self._js.speed_idx_ref = self.speed_idx_var
        self._js.on_motion      = self._motion_set    # gamepad → dead reckoning
        self._js.on_motion_stop = self._motion_clear
        # Auto-enable the first detected joystick on startup. This one-shot flag
        # is consumed by _js_update_list so manual re-scans never force a connect.
        self._js_autoconnect = True
        # Initial scan (non-blocking)
        threading.Thread(target=self._js.scan, daemon=True).start()
        self.root.bind('<KeyPress>',   self._kp)
        self.root.bind('<KeyRelease>', self._kr)

    # ── Layout ──────────────────────────────────────────────────────────────

    def _build(self):
        # ── Top bar (full width) ──
        top = tk.Frame(self.root, bg=BG, pady=3)
        top.pack(fill='x', padx=8)
        self._top_bar = top          # exposed so subclasses (do.py) can add buttons
        tk.Label(top, text="🔭 DWARF 3 CONTROLLER", font=FT, fg=ACLT, bg=BG).pack(side='left')
        tk.Checkbutton(top, text="Equal panes", variable=self.equal_panes_var,
                       font=FS, fg=TXT, bg=BG, selectcolor=ACCENT,
                       activebackground=BG, activeforeground=TXTBR,
                       bd=0, highlightthickness=0).pack(side='left', padx=14)
        self._status_lbl = tk.Label(top, textvariable=self.status_var, font=FS, fg=RED, bg=BG)
        self._status_lbl.pack(side='right', padx=8)
        tk.Label(top, text="Esc / F11 = fullscreen", font=FS,
                 fg='#334155', bg=BG).pack(side='right', padx=10)

        # ── Main split: left control rail | right video stack ──
        main = tk.Frame(self.root, bg=BG)
        main.pack(fill='both', expand=True)
        main.columnconfigure(0, weight=0, minsize=314)   # left rail (compact, -15%)
        main.columnconfigure(1, weight=1)                # video column (expands)
        main.rowconfigure(0, weight=1)

        left_outer = tk.Frame(main, bg=BG, width=314)
        left_outer.grid(row=0, column=0, sticky='ns')
        left_outer.grid_propagate(False)
        left = left_outer            # pack controls directly — no scrollbar

        right = tk.Frame(main, bg=BG)
        right.grid(row=0, column=1, sticky='nsew')
        right.columnconfigure(0, weight=1)
        right.rowconfigure(0, weight=1)      # tele (top)
        right.rowconfigure(1, weight=1)      # wide (bottom) — equal
        self.tele_pane = VideoPane(right, "TELE  ·  ch0/stream0", STREAM_TELE_PATH, self.log_q)
        self.tele_pane.frame.grid(row=0, column=0, sticky='nsew', padx=3, pady=(3, 2))
        self.wide_pane = VideoPane(right, "WIDE  ·  ch1/stream0", STREAM_WIDE_PATH, self.log_q)
        self.wide_pane.frame.grid(row=1, column=0, sticky='nsew', padx=3, pady=(2, 3))
        # ONS hand-off: self.tele_pane.on_frame = <callable> / self.wide_pane.on_frame = <callable>

        # Registry of the left-rail control sections, keyed by their title, so
        # callers (e.g. do.py's AutoCollect) can disable/re-enable a whole
        # section's widgets without reaching into local build state.
        self._rail_sections = {}

        def panel(title):
            self._sec(left, title)
            p = tk.Frame(left, bg=PANEL); p.pack(fill='x', pady=(0, 2))
            self._rail_sections[title] = p
            return p

        # ── CONNECTION ──
        c = panel("CONNECTION")
        r1 = tk.Frame(c, bg=PANEL); r1.pack(fill='x', pady=2)
        tk.Label(r1, text="IP", font=FS, fg=TXT, bg=PANEL).pack(side='left', padx=(8, 3))
        self._ip_combo = ttk.Combobox(r1, textvariable=self.ip_var, font=FS,
                                       width=15, values=self._ip_history)
        self._ip_combo.pack(side='left', padx=2)
        # Selecting a history entry just updates ip_var (textvariable does that
        # automatically) — no extra binding needed beyond visual feedback.
        self._ip_combo.bind('<<ComboboxSelected>>', lambda e: self._ip_combo.selection_clear())
        self._conn_btn = self._btn(r1, "CONNECT", self._connect, ACCENT, side='left', padx=2)
        self._disc_btn = self._btn(r1, "DISC", self._disconnect, '#7f1d1d',
                                   side='left', padx=2, state='disabled')
        self._shutdown_btn = self._btn(r1, "⏻", self._shutdown_dwarf, '#450a0a',
                                       side='left', padx=2, state='disabled')
        tele = tk.Frame(c, bg=PANEL); tele.pack(fill='x', pady=(2, 4))
        for lbl, var in [("Focus", self.focus_var), ("Batt", self.battery_var),
                          ("Temp", self.temp_var), ("Mode", self.mode_var)]:
            cell = tk.Frame(tele, bg=PANEL); cell.pack(side='left', expand=True, fill='x')
            tk.Label(cell, text=lbl, font=FS, fg=TXT, bg=PANEL).pack()
            val_lbl = tk.Label(cell, textvariable=var, font=FSB, fg=YELLOW, bg=PANEL)
            val_lbl.pack()
            if lbl == "Temp":
                self._temp_lbl = val_lbl
                self._temp_flash_job = None
                self._temp_flash_on = False

        # ── JOYSTICK (primary input) ──
        j = panel("JOYSTICK  (primary control)")
        jr1 = tk.Frame(j, bg=PANEL); jr1.pack(fill='x', pady=2)
        tk.Label(jr1, text="🎮", font=FM, fg=ACLT, bg=PANEL).pack(side='left', padx=(8, 4))
        self._js_status_var = tk.StringVar(value="No joystick connected")
        tk.Label(jr1, textvariable=self._js_status_var, font=FS, fg=TXT, bg=PANEL,
                 anchor='w').pack(side='left', fill='x', expand=True)
        jr2 = tk.Frame(j, bg=PANEL); jr2.pack(fill='x', pady=(0, 2))
        self._js_combo = ttk.Combobox(jr2, width=20, font=FS, state='readonly')
        self._js_combo.pack(side='left', padx=4)
        self._js_combo.bind('<<ComboboxSelected>>', self._js_on_select)
        self._btn(jr2, "🔍 SCAN", self._js_scan, BTNBG, side='left', padx=2)
        self._btn(jr2, "⏏", self._js_disconnect, '#3b1e1e', side='left', padx=2)
        self._js_debug_var = tk.StringVar(value="")
        tk.Label(j, textvariable=self._js_debug_var, font=FS, fg='#0ea5e9', bg=PANEL,
                 anchor='w').pack(fill='x', padx=8, pady=(0, 2))
        tk.Label(left, text="L-stick pan/tilt · R-stick Y focus · D-pad step · LB/RB speed± · A AF · B stop · Y e-stop",
                 font=FS, fg='#334155', bg=BG, wraplength=298, justify='left').pack(fill='x', padx=6)

        # ── MOVEMENT (manual) ──
        m = panel("MOVEMENT  (arrows / WASD · ■ stop)")
        sp = tk.Frame(m, bg=PANEL); sp.pack(pady=2)   # no fill= → centered
        tk.Label(sp, text="Speed", font=FS, fg=TXT, bg=PANEL).pack(side='left', padx=(4, 4))
        for i, lbl in enumerate(SPEED_LABELS):
            tk.Radiobutton(sp, text=lbl.split(' (')[0], variable=self.speed_idx_var, value=i,
                           font=FS, fg=TXT, bg=PANEL, selectcolor=ACCENT,
                           activebackground=PANEL).pack(side='left', padx=1)
        body = tk.Frame(m, bg=PANEL); body.pack(fill='x', pady=2)
        dp = tk.Frame(body, bg=PANEL); dp.pack(pady=2)   # no side= → centered
        self._dpad(dp, "▲", ANGLE_UP,    0, 1)
        self._dpad(dp, "◀", ANGLE_LEFT,  1, 0)
        tk.Button(dp, text="■", font=('Consolas', 11, 'bold'), bg=PURPLE, fg='white',
                  width=2, height=1, relief='flat', activebackground='#6d28d9',
                  command=self._stop_all).grid(row=1, column=1, padx=2, pady=2)
        self._dpad(dp, "▶", ANGLE_RIGHT, 1, 2)
        self._dpad(dp, "▼", ANGLE_DOWN,  2, 1)

        # ── POINTING (magnetic heading + slant) ──
        pt = panel("POINTING  (magnetic + slant)")
        ptop = tk.Frame(pt, bg=PANEL); ptop.pack(fill='x', pady=2)
        self._compass = CompassWidget(ptop)
        self._compass.pack(side='left', padx=(8, 6), pady=2)
        readout = tk.Frame(ptop, bg=PANEL); readout.pack(side='left', fill='x', expand=True)
        for lbl, var, col in [("HEADING (mag)", self.heading_var, ACLT),
                               ("SLANT (off horiz)", self.slant_var, GREEN)]:
            cell = tk.Frame(readout, bg=PANEL); cell.pack(fill='x', anchor='w', pady=1)
            tk.Label(cell, text=lbl, font=FS, fg=TXT, bg=PANEL, anchor='w').pack(fill='x')
            tk.Label(cell, textvariable=var, font=('Consolas', 13, 'bold'),
                     fg=col, bg=PANEL, anchor='w').pack(fill='x')
        tk.Label(readout, textvariable=self.rawpos_var, font=FS, fg='#475569',
                 bg=PANEL, anchor='w').pack(fill='x', pady=(2, 0))

        # Calibration: aim at a known heading/slant, type them in, hit CALIBRATE
        cal = tk.Frame(pt, bg=PANEL); cal.pack(fill='x', pady=(3, 1))
        tk.Label(cal, text="Cal", font=FS, fg=TXT, bg=PANEL).pack(side='left', padx=(8, 2))
        tk.Label(cal, text="hdg", font=FS, fg=TXT, bg=PANEL).pack(side='left')
        tk.Entry(cal, textvariable=self.cal_hdg_var, font=FS, bg=BTNBG, fg=TXTBR,
                 insertbackground=TXTBR, width=5, relief='flat', bd=3).pack(side='left', padx=2)
        tk.Label(cal, text="slant", font=FS, fg=TXT, bg=PANEL).pack(side='left')
        tk.Entry(cal, textvariable=self.cal_slant_var, font=FS, bg=BTNBG, fg=TXTBR,
                 insertbackground=TXTBR, width=5, relief='flat', bd=3).pack(side='left', padx=2)
        self._btn(cal, "CALIBRATE", self._pointing_calibrate, ACCENT, side='left', padx=3)
        self._btn(cal, "AUTO CAL", self._pointing_autocal, '#0e7490', side='left', padx=2)

        # GOTO: slew to a magnetic heading + slant
        go = tk.Frame(pt, bg=PANEL); go.pack(fill='x', pady=(1, 1))
        tk.Label(go, text="Go", font=FS, fg=TXT, bg=PANEL).pack(side='left', padx=(8, 2))
        tk.Label(go, text="hdg", font=FS, fg=TXT, bg=PANEL).pack(side='left')
        tk.Entry(go, textvariable=self.goto_hdg_var, font=FS, bg=BTNBG, fg=TXTBR,
                 insertbackground=TXTBR, width=5, relief='flat', bd=3).pack(side='left', padx=2)
        tk.Label(go, text="slant", font=FS, fg=TXT, bg=PANEL).pack(side='left')
        tk.Entry(go, textvariable=self.goto_slant_var, font=FS, bg=BTNBG, fg=TXTBR,
                 insertbackground=TXTBR, width=5, relief='flat', bd=3).pack(side='left', padx=2)
        self._btn(go, "GOTO", self._pointing_goto, '#065f46', side='left', padx=3)
        self._btn(go, "HOME", self._pointing_home, ACCENT, side='left', padx=2)
        self._btn(go, "STOP", self._pointing_goto_stop, PURPLE, side='left', padx=2)

        # GOTO / AUTOCAL status line (slew-rate / lead inputs and RATE CAL button
        # were removed; dead-reckoning uses the cached slew_var/lead_var defaults).
        adv = tk.Frame(pt, bg=PANEL); adv.pack(fill='x', pady=(1, 1))
        tk.Label(adv, textvariable=self.goto_status_var, font=FS, fg=YELLOW,
                 bg=PANEL, anchor='e').pack(side='right', padx=8)

        # ── FOCUS ──
        f = panel("FOCUS")
        fr = tk.Frame(f, bg=PANEL); fr.pack(pady=3)   # no fill= → centered
        tk.Label(fr, text="Pos", font=FS, fg=TXT, bg=PANEL).pack(side='left', padx=(4, 2))
        tk.Label(fr, textvariable=self.focus_var, font=FSB, fg=YELLOW, bg=PANEL,
                 width=6, anchor='w').pack(side='left')
        # − / + : hold to move at moderate (continuous) speed
        bm = tk.Button(fr, text="  −  ", font=('Consolas', 11, 'bold'), bg=BTNBG, fg=TXTBR,
                       relief='flat', activebackground=ACCENT, cursor='hand2')
        bm.pack(side='left', padx=2)
        bm.bind('<ButtonPress-1>',   lambda e: self._focus_hold_start(FOCUS_NEAR))
        bm.bind('<ButtonRelease-1>', lambda e: self._focus_hold_stop())
        bp = tk.Button(fr, text="  +  ", font=('Consolas', 11, 'bold'), bg=BTNBG, fg=TXTBR,
                       relief='flat', activebackground=ACCENT, cursor='hand2')
        bp.pack(side='left', padx=2)
        bp.bind('<ButtonPress-1>',   lambda e: self._focus_hold_start(FOCUS_FAR))
        bp.bind('<ButtonRelease-1>', lambda e: self._focus_hold_stop())
        tk.Label(fr, text="hold", font=FS, fg='#334155', bg=PANEL).pack(side='left', padx=2)
        fr2 = tk.Frame(f, bg=PANEL); fr2.pack(pady=(0, 3))   # no fill= → centered
        tk.Label(fr2, text="Set", font=FS, fg=TXT, bg=PANEL).pack(side='left', padx=(4, 2))
        self._focus_goto_entry = tk.Entry(fr2, font=FS, bg=BTNBG, fg=TXTBR,
                                          insertbackground=TXTBR, width=8, relief='flat', bd=3)
        self._focus_goto_entry.pack(side='left', padx=2)
        self._btn(fr2, "GO", self._focus_goto, ACCENT, side='left', padx=2)
        self._btn(fr2, "STOP", self._focus_hold_stop, PURPLE, side='left', padx=2)

        # ── CAMERA (capture + image) ──
        cam = panel("CAMERA")
        capr = tk.Frame(cam, bg=PANEL); capr.pack(fill='x', pady=3)
        recf, self._rec_btn = self._sq_btn(capr, "●\nREC", self._toggle_record, '#7f1d1d')
        recf.pack(side='left', padx=(8, 4), pady=2)
        tk.Label(capr, text="record → Dwarf 3 SD", font=FS, fg='#475569',
                 bg=PANEL).pack(side='left', padx=6)

        # Tele image-quality: contrast + white balance. Exposure and gain controls
        # (tele + wide) were removed; the device never returned usable GETs and the
        # captures run with the camera's own auto exposure/gain.
        tk.Label(cam, text="── IMAGE (tele · scales unverified) ──", font=FS,
                 fg='#475569', bg=PANEL).pack(fill='x', padx=8, pady=(4, 0))
        iq = tk.Frame(cam, bg=PANEL); iq.pack(fill='x', pady=2)
        tk.Label(iq, text="Contrast", font=FS, fg=TXT, bg=PANEL).grid(row=0, column=0, padx=(8, 2), sticky='e')
        tk.Scale(iq, from_=CONTRAST_MIN, to=CONTRAST_MAX, orient='horizontal',
                 variable=self.contrast_var, length=92, showvalue=True,
                 font=FS, bg=PANEL, fg=TXT, troughcolor='#050810',
                 highlightthickness=0, bd=0, sliderrelief='flat',
                 activebackground=ACLT).grid(row=0, column=1, padx=2, pady=1, sticky='w')
        self._btn(iq, "SET", self._set_contrast, ACCENT, side=None).grid(row=0, column=2, padx=2)
        # White balance: lock to 5000K (manual) via checkbox + SET. Checked SET
        # forces manual WB at 5000K; unchecked SET returns the camera to auto WB.
        tk.Checkbutton(iq, text="WB 5000K", variable=self.wb_lock_var, font=FS,
                       fg=TXT, bg=PANEL, activebackground=PANEL,
                       activeforeground=TXTBR, selectcolor=BTNBG,
                       highlightthickness=0, bd=0).grid(
            row=1, column=0, columnspan=2, padx=(8, 2), pady=1, sticky='w')
        self._btn(iq, "SET", self._set_wb_lock, ACCENT, side=None).grid(row=1, column=2, padx=2)

        # ── LOG ──
        lh = tk.Frame(left, bg=BG); lh.pack(fill='x', pady=(7, 0))
        tk.Label(lh, text="── COMMS LOG ──", font=FSB, fg=ACLT, bg=BG).pack(side='left')
        self._btn(lh, "CLEAR", self._clear_log, BTNBG, side='right')
        self.log_txt = scrolledtext.ScrolledText(
            left, font=FS, bg='#050810', fg='#64748b',
            insertbackground=TXTBR, relief='flat', bd=0, wrap='word', height=10)
        self.log_txt.pack(fill='both', expand=False, pady=(0, 4))
        self.log_txt.tag_config('tx',   foreground='#38bdf8')
        self.log_txt.tag_config('rx',   foreground='#4ade80')
        self.log_txt.tag_config('err',  foreground='#f87171')
        self.log_txt.tag_config('info', foreground='#94a3b8')
        self.log_txt.configure(state='disabled')
        self._log_ui("Dwarf 3 Controller ready.", 'info')
        self._log_ui("Enter STA IP and CONNECT — feeds auto-start.", 'info')
        if not WS_AVAILABLE:
            self._log_ui("⚠ pip install websockets", 'err')
        if not PIL_AVAILABLE:
            self._log_ui("⚠ embedded video needs: pip install pillow", 'err')

    def _sec(self, parent, text):
        tk.Label(parent, text=f"── {text} ──", font=FSB, fg=ACLT, bg=BG,
                 anchor='w').pack(fill='x', pady=(7, 2))

    def _btn(self, parent, text, cmd, bg=BTNBG, side='top', padx=2, pady=2,
             state='normal', font=FS):
        b = tk.Button(parent, text=text, command=cmd, font=font, bg=bg, fg=BTNFG,
                      activebackground=BTNACT, activeforeground='white',
                      relief='flat', bd=0, padx=6, pady=2, state=state, cursor='hand2')
        if side: b.pack(side=side, padx=padx, pady=pady)
        return b

    def _dpad(self, parent, txt, angle, row, col):
        b = tk.Button(parent, text=txt, font=('Consolas', 12, 'bold'),
                      bg=BTNBG, fg=TXTBR, width=2, height=1, relief='flat',
                      activebackground=ACCENT)
        b.grid(row=row, column=col, padx=2, pady=2)
        b.bind('<ButtonPress-1>',   lambda e, a=angle: self._joy_start(a))
        b.bind('<ButtonRelease-1>', lambda e: self._joy_stop())
        return b

    def _sq_btn(self, parent, text, cmd, bg):
        """A fixed-size square button (used for the REC / SNAPSHOT overlay)."""
        f = tk.Frame(parent, width=46, height=46, bg=bg,
                     highlightthickness=1, highlightbackground='#000000')
        f.pack_propagate(False)
        b = tk.Button(f, text=text, command=cmd, font=FSB, bg=bg, fg='white',
                      relief='flat', bd=0, activebackground=BTNACT,
                      activeforeground='white', cursor='hand2')
        b.pack(fill='both', expand=True)
        return f, b

    # ── Log helpers ─────────────────────────────────────────────────────────

    def _log_ui(self, msg, tag=None):
        if tag is None:
            if '→' in msg:   tag = 'tx'
            elif '←' in msg: tag = 'rx'
            elif any(c in msg for c in ['❌','⚠','Error']): tag = 'err'
            else: tag = 'info'
        self.log_txt.configure(state='normal')
        self.log_txt.insert('end', msg + '\n', tag)
        self.log_txt.see('end')
        self.log_txt.configure(state='disabled')

    def _poll_log(self):
        try:
            while True:
                self._log_ui(self.log_q.get_nowait())
        except queue.Empty:
            pass
        self.root.after(40, self._poll_log)

    def _clear_log(self):
        self.log_txt.configure(state='normal')
        self.log_txt.delete('1.0', 'end')
        self.log_txt.configure(state='disabled')

    # ── Status ──────────────────────────────────────────────────────────────

    def _set_status(self, state):
        if state == 'connected':
            self.status_var.set("● CONNECTED")
            self._status_lbl.configure(fg=GREEN)
            self._conn_btn.configure(state='disabled')
            self._disc_btn.configure(state='normal')
            btn = getattr(self, "_shutdown_btn", None)
            if btn is not None:
                btn.configure(state='normal')
            self._reconnecting = False
            self._reconnect_attempts = 0
            # Begin the video panes now so they show status immediately; they retry
            # until RTSP lists. The client's on_cameras_open callback fires the real
            # (correctly-timed) attach once OPEN_CAMERA is actually sent (~9s later).
            self._stream_view()
        elif state == 'connecting':
            self.status_var.set("◌ CONNECTING…")
            self._status_lbl.configure(fg=ORANGE)
            self._conn_btn.configure(state='disabled')
        else:
            self.status_var.set("● DISCONNECTED")
            self._status_lbl.configure(fg=RED)
            self._conn_btn.configure(state='normal')
            self._disc_btn.configure(state='disabled')
            btn = getattr(self, "_shutdown_btn", None)
            if btn is not None:
                btn.configure(state='disabled')
            # self.client is only ever None right after the operator presses
            # DISC (_disconnect() clears it before this callback can fire) —
            # anything else landing here is an unexpected drop, so retry
            # instead of leaving the operator to notice and reconnect by
            # hand. Every failed attempt (this one's own retry included)
            # re-fires 'disconnected', so this must keep advancing the same
            # sequence rather than only arming once — _try_reconnect() is
            # what actually caps it at WS_RECONNECT_MAX_ATTEMPTS.
            if self.client is not None:
                self._reconnecting = True
                self._try_reconnect()

    def _try_reconnect(self) -> None:
        self._reconnect_attempts += 1
        if self._reconnect_attempts > WS_RECONNECT_MAX_ATTEMPTS:
            self._reconnecting = False
            self._log_ui(
                f"❌ Dwarf reconnect failed after {WS_RECONNECT_MAX_ATTEMPTS} attempts", 'err')
            messagebox.showerror(
                "Dwarf Connection Error",
                f"Lost connection to the Dwarf and couldn't reconnect after "
                f"{WS_RECONNECT_MAX_ATTEMPTS} attempts.\n\n"
                f"Check the scope's power and network, then press CONNECT to try again.")
            return
        self._log_ui(
            f"🔁 Dwarf disconnected — reconnect attempt "
            f"{self._reconnect_attempts}/{WS_RECONNECT_MAX_ATTEMPTS} in "
            f"{WS_RECONNECT_DELAY_MS // 1000}s…", 'err')
        self._reconnect_job = self.root.after(WS_RECONNECT_DELAY_MS, self._do_reconnect_attempt)

    def _do_reconnect_attempt(self) -> None:
        self._reconnect_job = None
        if not self._reconnecting:
            return  # operator connected/disconnected manually in the meantime
        self._connect(_resuming_after_drop=True)

    def _on_telemetry(self, kind, val):
        def _upd():
            if kind == 'focus':
                self.focus_var.set(str(val))
            elif kind == 'battery':
                self.battery_var.set(f"{val}%")
            elif kind == 'temp':
                self._apply_temp_display(val)
            elif kind == 'mode':
                self.mode_var.set(str(val))
            elif kind == 'motor_pos':
                motor_id, pos, inner = val
                if self.pos_debug_var.get():
                    ax = 'az' if motor_id == MOTOR_ROTATION else 'alt'
                    fields = {k: (round(v, 4) if isinstance(v, float) else as_signed64(v))
                              for k, v in inner.items()}
                    self._log_ui(f"POS[{ax}] fields={fields} → extracted={pos}", 'info')
        self.root.after(0, _upd)

    def _apply_temp_display(self, raw_val) -> None:
        """Update the Temp readout text + escalating color/weight/flash based
        on TEMP_WARN_C / TEMP_HOT_C. Runs on the UI thread (called from
        _on_telemetry's _upd, already marshaled via root.after)."""
        try:
            t = float(raw_val)
        except (TypeError, ValueError):
            t = None
        self.temp_var.set(f"{raw_val}\u00b0C")

        # Safety: power the Dwarf down automatically if it gets dangerously
        # hot. Checked before the UI-widget guard below so it can never be
        # skipped just because _temp_lbl isn't built yet. Latched so it only
        # fires once per connection instead of resending on every telemetry
        # tick while hot; _connect() clears the latch for the next session.
        if t is not None and t >= TEMP_SHUTDOWN_C and not getattr(self, "_temp_shutdown_sent", False):
            self._temp_shutdown_sent = True
            self._log_ui(
                f"\U0001f525 Dwarf temperature {t:.0f}\u00b0C \u2265 "
                f"{TEMP_SHUTDOWN_C:.0f}\u00b0C \u2014 powering down", 'err')
            self._send(cmd_power_down(), "\u2192 POWER_DOWN (auto: over-temp)")
            # Disconnect now rather than waiting for the link to actually
            # drop as the device powers off \u2014 otherwise that drop looks like
            # an unexpected network blip and triggers auto-reconnect against
            # a device that was just intentionally shut down for safety.
            self._disconnect()
            messagebox.showwarning(
                "Dwarf Over Temperature",
                f"The Dwarf reached {t:.0f}\u00b0C (limit {TEMP_SHUTDOWN_C:.0f}\u00b0C) "
                f"and has been powered down automatically.")
            return  # _disconnect() already reset the Temp readout/flash state
        elif t is not None and t < TEMP_SHUTDOWN_C:
            self._temp_shutdown_sent = False

        lbl = getattr(self, "_temp_lbl", None)
        if lbl is None:
            return

        # Always cancel any running flash timer before deciding the new
        # state — avoids stacking multiple timers or leaving a stale one
        # running after the temperature drops back down.
        job = getattr(self, "_temp_flash_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._temp_flash_job = None
        self._temp_flash_on = False

        if t is not None and t >= TEMP_HOT_C:
            self._temp_flash_tick()               # bold/larger + starts flashing
        elif t is not None and t >= TEMP_WARN_C:
            lbl.configure(font=FSB, fg=RED)        # red, normal weight
        else:
            lbl.configure(font=FSB, fg=YELLOW)     # normal

    def _temp_flash_tick(self) -> None:
        """Alternate the Temp readout between red and white, bold + enlarged,
        every TEMP_FLASH_MS while the temperature stays at/above TEMP_HOT_C.
        Self-reschedules; _apply_temp_display() cancels it once the
        temperature drops or the connection is torn down."""
        lbl = getattr(self, "_temp_lbl", None)
        if lbl is None or not lbl.winfo_exists():
            self._temp_flash_job = None
            return
        self._temp_flash_on = not self._temp_flash_on
        lbl.configure(font=FBG, fg=(TXTBR if self._temp_flash_on else RED))
        self._temp_flash_job = self.root.after(TEMP_FLASH_MS, self._temp_flash_tick)

    # ── Pointing: heading + slant (dead reckoning) ────────────────────────────

    def _scale(self, var, default=1.0):
        try:
            return float(var.get())
        except (ValueError, TypeError):
            return default

    def _clamp_maz(self, v):
        """Clamp a mechanical azimuth offset to the software stops."""
        return max(-AZ_SOFT_DEG, min(AZ_SOFT_DEG, v))

    def _clamp_malt(self, v):
        """Clamp a mechanical altitude offset so the resulting slant stays within
        the altitude software stops (ALT_DOWN_SOFT .. ALT_UP_SOFT)."""
        lo = ALT_DOWN_SOFT - self._cal_slant
        hi = ALT_UP_SOFT  - self._cal_slant
        return max(lo, min(hi, v))

    def _true_from_mech(self, mech_heading, mech_slant):
        """Convert a mechanical pointing (cal + offset) into where the tube TRULY
        points. Past 90° the tube has tipped over the top, so it looks at the
        opposite azimuth with a mirrored slant."""
        if mech_slant > 90.0:
            return wrap360(mech_heading + 180.0), 180.0 - mech_slant
        if mech_slant < -90.0:                      # past straight down (rare)
            return wrap360(mech_heading + 180.0), -180.0 - mech_slant
        return wrap360(mech_heading), mech_slant

    def _dr_integrate_locked(self, now):
        """Advance the mechanical offsets by the motion in effect since the last
        call, clamped to the per-axis software stops. Caller holds the lock.
        Uses cached config (_dr_maxslew / signs) so worker threads never touch tk."""
        if self._mv_active and self._mv_last_t is not None:
            dt = now - self._mv_last_t
            if dt > 0:
                a = math.radians(self._mv_angle)
                rate = self._mv_vector * self._dr_maxslew
                az_rate  = math.cos(a) * rate * self._dr_az_sign      # +x = ANGLE_RIGHT
                alt_rate = math.sin(a) * rate * self._dr_alt_sign     # +y = ANGLE_UP
                self._mech_az  = self._clamp_maz(self._mech_az + az_rate * dt)
                self._mech_alt = self._clamp_malt(self._mech_alt + alt_rate * dt)
        self._mv_last_t = now

    def _heading_slant_locked(self):
        """Derive displayed (heading, slant) from mechanical offsets, accounting
        for the over-the-top flip when the tube is past 90°. Lock held."""
        mh = wrap360(self._cal_heading + self._mech_az)
        ms = self._cal_slant + self._mech_alt
        return self._true_from_mech(mh, ms)

    def _at_limit(self, axis, direction=0):
        """True if `axis` is at a software stop. If `direction` is given (+1/-1),
        only reports the stop on the side being driven toward, so a move AWAY from
        a parked stop isn't falsely blocked."""
        if axis == 'az':
            v, lo, hi = self._mech_az, -AZ_SOFT_DEG, AZ_SOFT_DEG
        else:
            v, lo, hi = self._mech_alt, ALT_DOWN_SOFT - self._cal_slant, ALT_UP_SOFT - self._cal_slant
        if direction > 0:
            return v >= hi - 0.05
        if direction < 0:
            return v <= lo + 0.05
        return v >= hi - 0.05 or v <= lo + 0.05

    def _motion_set(self, angle, vector):
        """Register that a joystick move (angle°, vector) is now in effect. Safe
        to call from any thread. Called alongside every cmd_joystick send."""
        import time
        with self._dr_lock:
            now = time.monotonic()
            self._dr_integrate_locked(now)
            if not self._mv_active:               # start of a new motion segment
                self._seg_az0 = self._mech_az
                self._seg_alt0 = self._mech_alt
                self._seg_t0 = now
            self._mv_angle = float(angle)
            self._mv_vector = float(vector)
            self._mv_active = True

    def _apply_lead_correction_locked(self):
        """When motion stops, the integrated estimate has run ahead of the real
        mount by the open-loop lag (the `lead`), so pull it back to the settled
        physical position. Decomposed along the last motion vector and capped to
        the distance actually travelled so a brief tap can't over-correct.

        The lead is scaled by how long the segment ran (DR_LEAD_TAU): a quick tap
        barely spins the mount up, so applying the full overshoot would wrongly
        cancel the whole move and the heading/slant readout wouldn't budge. Short
        taps therefore get little/no pull-back and register normally; sustained
        slews get the full correction so GOTO stays accurate."""
        lead = self._dr_lead
        if lead <= 0:
            return
        seg_dur = (self._mv_last_t - self._seg_t0) if self._seg_t0 is not None else 0.0
        lead *= max(0.0, min(1.0, seg_dur / DR_LEAD_TAU))
        if lead <= 0:
            return
        a = math.radians(self._mv_angle)
        lead_az  = lead * math.cos(a) * self._dr_az_sign
        lead_alt = lead * math.sin(a) * self._dr_alt_sign
        daz = self._mech_az - self._seg_az0       # signed travel this segment
        dalt = self._mech_alt - self._seg_alt0
        caz  = math.copysign(min(abs(lead_az),  abs(daz)),  daz)  if daz  else 0.0
        calt = math.copysign(min(abs(lead_alt), abs(dalt)), dalt) if dalt else 0.0
        # If an axis ended pinned at a software stop it didn't overshoot (the
        # clamp/watchdog held it), so there's nothing to pull back on that axis.
        if self._at_limit('az'):  caz = 0.0
        if self._at_limit('alt'): calt = 0.0
        self._mech_az  = self._clamp_maz(self._mech_az - caz)
        self._mech_alt = self._clamp_malt(self._mech_alt - calt)

    def _motion_clear(self):
        """Register that motion has stopped. Safe to call from any thread."""
        import time
        with self._dr_lock:
            self._dr_integrate_locked(time.monotonic())
            if self._mv_active:
                self._apply_lead_correction_locked()
            self._mv_active = False

    def _dr_now(self):
        """Integrate up to now and return the current (heading, slant)."""
        import time
        with self._dr_lock:
            self._dr_integrate_locked(time.monotonic())
            return self._heading_slant_locked()

    def _mech_now(self):
        """Integrate up to now and return current (mech_az, mech_alt)."""
        import time
        with self._dr_lock:
            self._dr_integrate_locked(time.monotonic())
            return self._mech_az, self._mech_alt

    def _dr_tick(self):
        """~10 Hz main-thread loop: refresh cached config from the tk fields,
        integrate motion, enforce the software stop, and update readouts/compass."""
        self._dr_maxslew = max(0.0, self._scale(self.slew_var, 30.0))
        self._dr_lead = max(0.0, self._scale(self.lead_var, 0.0))
        # Watchdog: if we're actively driving into a hard stop, halt that motion.
        if self._mv_active:
            maz, malt = self._mech_now()
            a = math.radians(self._mv_angle)
            az_dir  = math.cos(a) * self._dr_az_sign
            alt_dir = math.sin(a) * self._dr_alt_sign
            alt_lo  = ALT_DOWN_SOFT - self._cal_slant
            alt_hi  = ALT_UP_SOFT  - self._cal_slant
            hit = ((maz >=  AZ_SOFT_DEG - 0.05 and az_dir > 0.01) or
                   (maz <= -AZ_SOFT_DEG + 0.05 and az_dir < -0.01) or
                   (malt >= alt_hi - 0.05 and alt_dir > 0.01) or
                   (malt <= alt_lo + 0.05 and alt_dir < -0.01))
            if hit:
                self._goto_stop.set()              # also cancels any GOTO seek
                self._motion_clear()
                if self.client and self.client.connected:
                    self.client.send(cmd_joystick_stop(), "")
                self._log_ui("🛑 software stop — mechanical limit reached", 'err')
        h, s = self._dr_now()
        suffix = "" if self._calibrated else "  (uncal)"
        self.heading_var.set(f"{h:05.1f}° {cardinal(h)}{suffix}")
        self.slant_var.set(f"{s:+.1f}°{suffix}")
        self._compass.update(h, s)
        self.root.after(100, self._dr_tick)

    def _pointing_poll(self):
        """Optional GET_POSITION polling — kept ONLY for protocol debugging when
        'log pos' is ticked (the reply is a frozen sentinel, useless for heading).
        Heading/slant come from dead reckoning, not from this."""
        try:
            if self.pos_debug_var.get() and self.client and self.client.connected:
                self.client.poll_motor(MOTOR_ROTATION)
                self.client.poll_motor(MOTOR_PITCH)
        except Exception:
            pass
        self.root.after(300, self._pointing_poll)

    def _pointing_calibrate(self):
        """Set the reference to the heading/slant the scope is physically facing
        right now (typed into the Cal fields). This position also becomes the
        MECHANICAL CENTRE — set up the scope centred (and level) before calibrating
        so the per-axis software stops match the real hard stops."""
        try:
            hdg = wrap360(float(self.cal_hdg_var.get()))
            slant = max(-90.0, min(90.0, float(self.cal_slant_var.get())))
        except ValueError:
            self._log_ui("❌ Calibration heading/slant must be numbers", 'err'); return
        with self._dr_lock:
            self._cal_heading = hdg
            self._cal_slant = slant
            self._mech_az = 0.0
            self._mech_alt = 0.0
            self._mv_last_t = None
        self._calibrated = True
        self.rawpos_var.set(f"centre set — {hdg:.1f}° {cardinal(hdg)}, slant {slant:+.1f}°  "
                            f"(az ±{AZ_LIMIT_DEG:.0f}°, alt {ALT_DOWN_DEG:.0f}…+{ALT_UP_DEG:.0f}°)")
        self._log_ui(f"✅ Calibrated (dead reckoning): centre = {hdg:.1f}° {cardinal(hdg)}, "
                     f"slant {slant:+.1f}°. Azimuth stops ±{AZ_LIMIT_DEG:.0f}° from here.", 'info')

    def _rate_cal(self):
        """Measure the slew rate. Slews azimuth at a fixed vector for a fixed time,
        then asks you to read how far it actually moved so you can set slew°/s."""
        if not (self.client and self.client.connected):
            self._log_ui("⚠ Not connected", 'err'); return
        if "HOST" not in self.mode_var.get():
            self._log_ui("⚠ Mode is not HOST — click HOST and wait for HOST ✅ first", 'err'); return
        if self._goto_thread and self._goto_thread.is_alive():
            self._log_ui("⚠ A move is already running — STOP first", 'err'); return
        vector, dur = 0.5, 4.0
        self._goto_stop.clear()
        self._log_ui(f"→ RATE CAL: slewing azimuth at vector {vector} for {dur:.0f}s — "
                     f"watch how far it turns", 'tx')

        def run():
            import time
            self._motion_set(ANGLE_RIGHT, vector)
            self.client.send(cmd_joystick(ANGLE_RIGHT, vector, SPEED_FIELD), "")
            t = time.time()
            while time.time() - t < dur and not self._goto_stop.is_set():
                time.sleep(0.05)
            self.client.send(cmd_joystick_stop(), "")
            self._motion_clear()
            denom = vector * dur
            self.log_q.put(f"← RATE CAL done. Measure the degrees it actually turned (D), "
                           f"then set slew°/s = D / {denom:.1f}  (e.g. if it moved 60°, "
                           f"slew°/s = {60/denom:.1f}).")
        self._goto_thread = threading.Thread(target=run, daemon=True)
        self._goto_thread.start()

    # ── Auto-calibration: drive to the hard stops, anchor from known angles ────

    def _pointing_autocal(self):
        """Drive each axis into its physical end stop and anchor dead reckoning to
        the stop's known angle (azimuth 142° from zero, altitude 68° below horizon).

        Open-loop by necessity: motor position reads back a frozen sentinel, so we
        cannot sense the stop — we drive long enough to GUARANTEE it's reached, then
        declare the reference. Altitude becomes absolutely calibrated (horizon = 0);
        azimuth gets a repeatable mechanical zero, with its magnetic heading taken
        from the Cal-hdg field (the heading the mount's zero physically faces)."""
        if not (self.client and self.client.connected):
            self._log_ui("⚠ Not connected", 'err'); return
        if "HOST" not in self.mode_var.get():
            self._log_ui("⚠ Mode is not HOST — reconnect to re-acquire HOST first", 'err'); return
        if self._goto_thread and self._goto_thread.is_alive():
            self._log_ui("⚠ A move is already running — STOP first", 'err'); return
        # Confirm the operator has physically positioned the mount before we drive
        # open-loop into the hard stops.
        face = wrap360(self._scale(self.cal_hdg_var, 0.0))
        if not messagebox.askokcancel(
                "AUTO CAL — position the Dwarf",
                "Before auto-calibration, set the Dwarf so:\n\n"
                f"•  Lens is facing {face:.0f}° ({cardinal(face)}) — the heading set\n"
                "    as 'Dwarf faces'; change it there if the Dwarf faces elsewhere\n"
                "•  the PAN is in the CENTER position\n"
                "•  the LENS is aligned with the horizon at 0°\n\n"
                "Keep the area around the mount clear — it will drive into its "
                "hard stops.\n\nClick OK when positioned, or Cancel to abort.",
                icon="warning", parent=self.root):
            self._log_ui("← AUTO CAL cancelled (not positioned)", 'err'); return
        self._goto_stop.clear()
        self._log_ui("→ AUTO CAL: seeking hard stops (open-loop — keep the area clear)", 'tx')
        self._goto_thread = threading.Thread(target=self._autocal_run, daemon=True)
        self._goto_thread.start()

    def _autocal_drive(self, angle, deg, axis_name):
        """Drive `angle` long enough to command `deg` of travel so the axis runs
        past its stop and parks against it. Open-loop; integration suspended (we
        never call _motion_set here). Returns False if cancelled."""
        import time
        seek_vector = min(AUTOCAL_SEEK_VECTOR, getattr(self, "_goto_vmax", AUTOCAL_SEEK_VECTOR))
        rate = max(1.0, self._dr_maxslew) * seek_vector           # effective deg/s
        dur  = deg / rate
        self.log_q.put(f"→ AUTOCAL {axis_name}: commanding {deg:.0f}° (~{dur:.1f}s) — parks on the stop")
        t0 = time.time(); last = 0.0
        while time.time() - t0 < dur and not self._goto_stop.is_set():
            now = time.time()
            if now - last > 0.35:                     # keepalive — joystick is continuous
                self.client.send(cmd_joystick(angle, seek_vector, SPEED_FIELD), "")
                last = now
            self.goto_status_var.set(f"autocal {axis_name} {dur - (now - t0):3.0f}s")
            time.sleep(0.05)
        self.client.send(cmd_joystick_stop(), "")
        return not self._goto_stop.is_set()

    def _autocal_run(self):
        import time
        # Heading the mount's zero physically faces (your tripod-orientation convention).
        hdg_at_zero = wrap360(self._scale(self.cal_hdg_var, 0.0))
        self._motion_clear()

        # Slant first (12 Dec 2026): with the tube on the bottom stop it looks at
        # the ground, so the long azimuth sweep that follows cannot cross the Sun.
        # 1) Slant — drive 90° down so it parks on the 68°-below-horizon stop
        if not self._autocal_drive(ANGLE_DOWN, AUTOCAL_ALT_DRIVE_DEG, "slant ↓"):
            self.log_q.put("← AUTOCAL cancelled"); self.goto_status_var.set("idle"); return

        # 2) Azimuth — drive 170° so it bounces off and parks on the 142° stop
        if not self._autocal_drive(AUTOCAL_AZ_ANGLE, AUTOCAL_AZ_DRIVE_DEG, "azimuth"):
            self.log_q.put("← AUTOCAL cancelled"); self.goto_status_var.set("idle"); return

        # 3) Both parked — settle pause
        self.log_q.put(f"  ✓ parked on both stops — pausing {AUTOCAL_PAUSE_S:.0f}s")
        t = time.time()
        while time.time() - t < AUTOCAL_PAUSE_S and not self._goto_stop.is_set():
            time.sleep(0.05)
        if self._goto_stop.is_set():
            self.log_q.put("← AUTOCAL cancelled"); self.goto_status_var.set("idle"); return

        # 4) Anchor dead reckoning to the known parked angles
        with self._dr_lock:
            self._mech_az     = AUTOCAL_AZ_PARK_MECH     # 146° off centre
            self._mech_alt    = AUTOCAL_ALT_PARK_SLANT   # 68° below horizon
            self._cal_heading = hdg_at_zero
            self._cal_slant   = 0.0                      # horizon
            self._mv_last_t   = None
        self._calibrated = True
        self.log_q.put(f"  ✓ anchored — az {AUTOCAL_AZ_PARK_MECH:+.0f}° off centre, "
                       f"slant {AUTOCAL_ALT_PARK_SLANT:+.0f}° "
                       f"(zero faces {hdg_at_zero:.0f}° {cardinal(hdg_at_zero)})")
        self.root.after(0, lambda: self.rawpos_var.set(
            f"auto-cal from stops — heading ref {hdg_at_zero:.0f}°, slant absolute"))

        # 5) Track back to 0° mag / 0° slant (142° az + 68° alt → centre + horizon)
        self.log_q.put("→ AUTOCAL: tracking to 0° mag / 0° slant")
        self._goto_run(0.0, 0.0, "AUTOCAL→0")

        h, s = self._dr_now()
        if self._goto_stop.is_set():
            self.log_q.put("← AUTOCAL stopped (reference anchored)")
        else:
            self.log_q.put(f"← AUTOCAL done — {h:05.1f}° {cardinal(h)}, slant {s:+.1f}°")
        self.goto_status_var.set("idle")

    # ── GOTO / HOME: slew to a magnetic heading + slant ───────────────────────

    def _pointing_goto_stop(self):
        self._goto_stop.set()
        self._motion_clear()
        self._send(cmd_joystick_stop(), "→ JOYSTICK_STOP (goto cancel)")
        self.goto_status_var.set("stopped")
        self._compass.clear_target()

    def _pointing_goto(self):
        try:
            tgt_hdg = float(self.goto_hdg_var.get())
            tgt_slant = float(self.goto_slant_var.get())
        except ValueError:
            self._log_ui("❌ GOTO heading/slant must be numbers", 'err'); return
        self._start_goto(tgt_hdg, tgt_slant, "GOTO")

    def _pointing_home(self):
        """Slew to 0° heading (North), 0° slant (horizon)."""
        self.goto_hdg_var.set("0")
        self.goto_slant_var.set("0")
        self._start_goto(0.0, 0.0, "HOME")

    def _start_goto(self, tgt_hdg, tgt_slant, label):
        if not (self.client and self.client.connected):
            self._log_ui("⚠ Not connected", 'err'); return
        if not self._calibrated:
            self._log_ui("⚠ Not calibrated — CALIBRATE first so headings are real", 'err'); return
        if "HOST" not in self.mode_var.get():
            self._log_ui("⚠ Mode is not HOST — motors won't move. Click HOST and wait for "
                         "Mode → HOST ✅ first.", 'err'); return
        if self._goto_thread and self._goto_thread.is_alive():
            self._log_ui("⚠ A move is already running — STOP first", 'err'); return

        tgt_hdg = wrap360(tgt_hdg)
        tgt_slant = max(-90.0, min(90.0, tgt_slant))      # true elevation off horizon

        # Direct mechanical solution (offset from centre)
        maz_d  = shortest_delta(tgt_hdg, self._cal_heading)    # (-180,180]
        malt_d = tgt_slant - self._cal_slant
        az_blocked = abs(maz_d) > AZ_SOFT_DEG                  # azimuth in the blind wedge

        use_flip = False
        if az_blocked and GOTO_AUTOFLIP and tgt_slant >= 0.0:
            # Over-the-top: pan to the OPPOSITE azimuth and tilt past 90° so the
            # tube points back across to the same patch of sky.
            maz_f  = shortest_delta(tgt_hdg + 180.0, self._cal_heading)
            malt_f = (180.0 - tgt_slant) - self._cal_slant
            flip_slant_mech = self._cal_slant + malt_f         # = 180 - elevation
            if abs(maz_f) <= AZ_SOFT_DEG and flip_slant_mech <= ALT_UP_SOFT:
                use_flip = True
                tgt_maz, tgt_malt, alt_first = maz_f, malt_f, True

        if use_flip:
            self._log_ui(f"↻ {label}: azimuth is in the blind wedge — going over the top "
                         f"(slant → {180.0 - tgt_slant:.0f}°, then pan to the opposite side)", 'info')
        else:
            tgt_maz, tgt_malt, alt_first = maz_d, malt_d, False
            blocked = []
            if abs(tgt_maz) > AZ_SOFT_DEG:
                tgt_maz = math.copysign(AZ_SOFT_DEG, tgt_maz); blocked.append("azimuth")
            lo = ALT_DOWN_SOFT - self._cal_slant
            hi = ALT_UP_SOFT  - self._cal_slant
            if tgt_malt < lo:   tgt_malt = lo; blocked.append("altitude")
            elif tgt_malt > hi: tgt_malt = hi; blocked.append("altitude")
            if blocked:
                extra = ""
                if "azimuth" in blocked:
                    min_el = 180.0 - ALT_UP_SOFT
                    extra = (f" — blind-spot flip needs elevation ≥ {min_el:.0f}° "
                             f"(target slant {tgt_slant:.0f}°)") if tgt_slant < min_el else ""
                self._log_ui(f"⚠ {label} target past the hard stop on "
                             f"{' & '.join(blocked)} — clamped{extra}", 'err')

        self._compass.set_target(tgt_hdg, tgt_slant)          # ghost shows the TRUE target
        self._goto_stop.clear()
        self._log_ui(f"→ {label} {tgt_hdg:.1f}° {cardinal(tgt_hdg)}, slant {tgt_slant:+.1f}°", 'tx')
        self._goto_thread = threading.Thread(
            target=self._goto_run, args=(tgt_maz, tgt_malt, label),
            kwargs={'alt_first': alt_first}, daemon=True)
        self._goto_thread.start()

    def _goto_run(self, tgt_maz, tgt_malt, label, alt_first=False):
        """Open-loop slew in MECHANICAL space (offset from centre).

        The Dwarf 3 gives no readable position, so we drive each axis and watch
        the dead-reckoned mechanical offset (updated from the same commanded
        motion) until it reaches the target. Working in mechanical offset — not
        wrapped heading — means the path never crosses a hard stop and the
        software stop (clamp + watchdog) can halt before the mount hits it. Travel
        is proportional to the requested angle; `lead°` drives slightly past so the
        lagging mount settles on target. Direction is locked at entry.

        alt_first=True drives altitude before azimuth — used by the over-the-top
        blind-spot flip, where the tube must clear zenith before the pan."""
        import time
        TOL = 0.3                         # "already there" deadband (deg)
        T_MAX = 120.0
        t0 = time.time()

        def seek(axis, target_mech):
            pos_angle = ANGLE_RIGHT if axis == 'az' else ANGLE_UP   # +offset direction
            neg_angle = ANGLE_LEFT  if axis == 'az' else ANGLE_DOWN
            sign = self._dr_az_sign if axis == 'az' else self._dr_alt_sign
            lead = self._dr_lead

            def err_now():
                maz, malt = self._mech_now()
                cur = maz if axis == 'az' else malt
                return target_mech - cur          # linear (no wrap) in mech space

            e0 = err_now()
            if abs(e0) <= TOL:
                return
            direction = 1.0 if e0 > 0 else -1.0   # locked travel direction (mech space)
            drive_pos = (direction > 0) == (sign > 0)
            angle = pos_angle if drive_pos else neg_angle

            moving = False
            while not self._goto_stop.is_set() and (time.time() - t0) < T_MAX:
                err = err_now()
                self.goto_status_var.set(f"{axis} err {err:+.1f}°")
                if err * direction <= -lead:       # gone `lead` past target
                    break
                if self._at_limit(axis, direction):  # software stop on the side we're driving
                    self.log_q.put(f"🛑 {label} {axis}: hit software stop")
                    break
                remaining = abs(err)
                vector = 0.12 if remaining < 6 else 0.30 if remaining < 20 else 0.60
                # PODS Main caps automatic moves while Sun Safety is on, so the
                # WIDE Sun check can stop a move before the TELE reaches the Sun.
                vector = min(vector, getattr(self, "_goto_vmax", 0.60))
                self._motion_set(angle, vector)
                self.client.send(cmd_joystick(angle, vector, SPEED_FIELD), "")
                moving = True
                time.sleep(0.06)
            if moving:
                self.client.send(cmd_joystick_stop(), "")
                self._motion_clear()
                time.sleep(0.15)

        order = (('alt', tgt_malt), ('az', tgt_maz)) if alt_first else \
                (('az', tgt_maz), ('alt', tgt_malt))
        for axis, target in order:
            if self._goto_stop.is_set():
                break
            seek(axis, target)
        self.client.send(cmd_joystick_stop(), "")
        self._motion_clear()
        h, s = self._dr_now()
        if self._goto_stop.is_set():
            self.log_q.put(f"← {label} stopped")
        else:
            self.log_q.put(f"← {label} done — estimate {h:05.1f}° {cardinal(h)}, slant {s:+.1f}° "
                           f"(open-loop; verify against sky)")
        self.goto_status_var.set("idle")
        self.root.after(0, self._compass.clear_target)

    # ── Connection actions ───────────────────────────────────────────────────

    # ── Joystick UI ─────────────────────────────────────────────────────────────

    def _js_scan(self):
        self._js_status_var.set("🔍 Scanning…")
        threading.Thread(target=self._js.scan, daemon=True).start()

    def _js_update_list(self, names: list):
        self._js_combo['values'] = names if names else ["(no joysticks found)"]
        if names:
            self._js_combo.current(0)
            # One-shot auto-enable on startup: connect the first detected stick.
            if getattr(self, "_js_autoconnect", False):
                self._js_autoconnect = False
                self._js.connect(0)
                self._js_status_var.set(f"🎮 Auto-enabled: {names[0]}")
            else:
                self._js_status_var.set(f"Found {len(names)} joystick(s) — select to connect")
        else:
            self._js_status_var.set("No joysticks found — pair BT gamepad then click 🔍 SCAN")

    def _js_on_select(self, event=None):
        sel = self._js_combo.current()
        if sel >= 0 and self._js_combo['values'] and                 self._js_combo['values'][0] != "(no joysticks found)":
            self._js.connect(sel)

    def _js_disconnect(self):
        self._js.stop()
        self._js_status_var.set("🎮 Joystick disconnected")

    def _lock_host(self):
        self._send(cmd_master_lock(True), "→ MASTERLOCK lock=True (acquire HOST)")

    def _unlock_host(self):
        self._send(cmd_master_lock(False), "→ MASTERLOCK lock=False (release HOST)")

    def _remember_ip(self, ip: str):
        """Push ip to the front of the saved history, persist, refresh dropdown."""
        self._ip_history = remember_ip(self._ip_history, ip)
        save_ip_history(self._ip_history)
        if hasattr(self, '_ip_combo'):
            self._ip_combo['values'] = self._ip_history

    def _connect(self, _resuming_after_drop: bool = False):
        if not WS_AVAILABLE:
            self._log_ui("❌ Run: pip install websockets", 'err'); return
        ip = self.ip_var.get().strip()
        if not ip:
            self._log_ui("❌ Enter an IP address", 'err'); return
        self._remember_ip(ip)
        # A fresh attempt (manual click, or a brand-new connect) supersedes
        # any pending retry — cancel it rather than risk a second connect
        # landing right on top of this one. Only _do_reconnect_attempt's own
        # call back into here (_resuming_after_drop=True) should leave the
        # attempt counter alone; anything else is a fresh start.
        if self._reconnect_job is not None:
            try:
                self.root.after_cancel(self._reconnect_job)
            except Exception:
                pass
            self._reconnect_job = None
        if not _resuming_after_drop:
            self._reconnecting = False
            self._reconnect_attempts = 0
            self._temp_shutdown_sent = False
        if self.client:
            self.client.stop()
        self.client = DwarfClient(ip, self.log_q)
        self.client.on_status_change = lambda s: self.root.after(0, lambda: self._set_status(s))
        self.client.on_telemetry = self._on_telemetry
        self.client.on_cameras_open = lambda: self.root.after(0, self._on_cameras_open)
        self._js.client = self.client   # share client with joystick manager
        self.client.start()

    def _disconnect(self):
        # Deliberate disconnect — give up on any auto-reconnect in flight
        # rather than have it fight the operator's own DISC click.
        self._reconnecting = False
        self._reconnect_attempts = 0
        if self._reconnect_job is not None:
            try:
                self.root.after_cancel(self._reconnect_job)
            except Exception:
                pass
            self._reconnect_job = None
        self._stream_stop()
        self._js.client = None
        if self.client:
            # Politely release HOST lock before dropping connection
            if self.client.connected:
                self.client.send(cmd_master_lock(False), "→ MASTERLOCK lock=False (releasing HOST)")
                import time; time.sleep(0.15)
            self.client.stop(); self.client = None
        self.temp_var.set("--")
        job = getattr(self, "_temp_flash_job", None)
        if job is not None:
            try:
                self.root.after_cancel(job)
            except Exception:
                pass
            self._temp_flash_job = None
        lbl = getattr(self, "_temp_lbl", None)
        if lbl is not None:
            lbl.configure(font=FSB, fg=YELLOW)

    def _shutdown_dwarf(self) -> None:
        """Manual power-off, gated behind a confirmation since it's a real
        hardware action the operator can't undo without walking over to the
        scope. Disconnects right after sending POWER_DOWN — otherwise the
        connection dropping (as the device actually powers off) would look
        like an unexpected network drop and trigger auto-reconnect against
        a device that was just intentionally shut down."""
        if not (self.client and self.client.connected):
            self._log_ui("⚠ Not connected", 'err'); return
        if not messagebox.askyesno(
                "Shut Down Dwarf",
                "This will power off the Dwarf. You'll need to physically "
                "power it back on to reconnect. Continue?"):
            return
        self._log_ui("⏻ Shutting down Dwarf (operator request)", 'tx')
        self._send(cmd_power_down(), "→ POWER_DOWN (manual)")
        self._disconnect()

    def _ping(self):
        ip = self.ip_var.get().strip()
        self._log_ui(f"→ TCP PING {ip}:{WS_PORT}", 'tx')
        def _do():
            try:
                s = socket.create_connection((ip, WS_PORT), timeout=3); s.close()
                self.log_q.put(f"← PING OK — {ip}:{WS_PORT} reachable ✅")
            except Exception as e:
                self.log_q.put(f"❌ PING FAILED: {e}")
        threading.Thread(target=_do, daemon=True).start()

    # ── Send helper ──────────────────────────────────────────────────────────

    # ── Live stream ────────────────────────────────────────────────────────────

    def _stream_open_and_view(self):
        """Open the tele camera (Dwarfium's exact sequence) then start the RTSP viewer."""
        ip = self.ip_var.get().strip()
        if not ip:
            self._log_ui("❌ Enter an IP address", 'err'); return
        if self.client and self.client.connected:
            # Dwarfium's connect/open path: GET_WORKING_STATE then OPEN_CAMERA_TELE.
            # No master-lock needed to open — that's only for seizing control from
            # another host. Opening the camera is what brings up the RTSP server.
            self._send(cmd_get_working_state(), "→ TELE/GET_WORKING_STATE")
            self._send(cmd_enter_camera(encode_type=1), "→ TASK_CENTER/ENTER_CAMERA (inits RTSP encoder)")
            self._send(cmd_open_camera_tele(), "→ OPEN_CAMERA_TELE (rtsp_encode_type=1 → RTSP /ch0/stream0)")
            self._log_ui("⏳ opening camera — RTSP viewer will start in ~1.5s", 'info')
            self.root.after(1500, self._stream_view)
        else:
            self._log_ui("⚠ Not connected — connecting opens the camera automatically. "
                         "Click CONNECT, then ▶ VIEW ONLY.", 'err')

    def _on_cameras_open(self):
        """Fired after OPEN_CAMERA. Starts the video panes, and — when a focus
        auto-set target is configured (do.py sets 575) — polls and establishes
        focus once the camera subsystem is up."""
        self._stream_view()
        target = getattr(self, "_focus_autoset_target", None)
        if target is not None:
            # Small delay so the focus subsystem is ready before we step it.
            self.root.after(1500, lambda t=target: self._focus_auto_set(t))

    def _stream_view(self):
        """Start both embedded panes (tele top, wide bottom). They auto-reconnect
        until the camera's RTSP server is listening."""
        ip = self.ip_var.get().strip()
        if not ip:
            self._log_ui("❌ Enter an IP address", 'err'); return
        if not CV2_AVAILABLE:
            self._log_ui("❌ Viewer needs OpenCV — pip install opencv-python numpy", 'err'); return
        if not PIL_AVAILABLE:
            self._log_ui("❌ Embedded video needs Pillow — pip install pillow", 'err'); return
        if self.tele_pane: self.tele_pane.start(ip)
        if self.wide_pane: self.wide_pane.start(ip)

    def _stream_stop(self):
        if self.tele_pane: threading.Thread(target=self.tele_pane.stop, daemon=True).start()
        if self.wide_pane: threading.Thread(target=self.wide_pane.stop, daemon=True).start()

    def _video_tick(self):
        """Main-thread render loop (~30 fps) — converts the latest decoded frame of
        each pane to a PhotoImage and updates its label. Cheap when idle.

        When 'Equal panes' is on, both panes are rendered into one shared box
        (the smaller of the two content areas) and letterboxed, so the tele and
        wide images always display at the same size even though their source
        resolutions differ."""
        try:
            box = None
            if self.equal_panes_var.get() and self.tele_pane and self.wide_pane:
                tw = min(self.tele_pane.display.winfo_width(),
                         self.wide_pane.display.winfo_width())
                th = min(self.tele_pane.display.winfo_height(),
                         self.wide_pane.display.winfo_height())
                if tw >= 16 and th >= 16:
                    box = (tw, th)
            if self.tele_pane: self.tele_pane.render(box)
            if self.wide_pane: self.wide_pane.render(box)
        except Exception:
            pass
        self.root.after(33, self._video_tick)   # ~30 fps repaint (was 50ms/20fps)

    def _stream_probe(self):
        ip = self.ip_var.get().strip()
        if not ip:
            self._log_ui("❌ Enter an IP address", 'err'); return
        self._log_ui(f"→ PROBE {rtsp_url(ip, STREAM_TELE_PATH)}", 'tx')
        def _do():
            self.log_q.put(probe_stream(ip, STREAM_TELE_PATH))
        threading.Thread(target=_do, daemon=True).start()

    def _send(self, pkt: bytes, label: str = ''):
        if self.client and self.client.connected:
            self.client.send(pkt, label)
        else:
            self._log_ui("⚠ Not connected", 'err')

    # ── Movement ─────────────────────────────────────────────────────────────

    def _joy_start(self, angle: float):
        idx    = self.speed_idx_var.get()
        vector = VECTORS[idx]
        self._motion_set(angle, vector)
        self._send(cmd_joystick(angle, vector, SPEED_FIELD),
                   f"→ JOYSTICK angle={angle}° vector={vector} ({SPEED_LABELS[idx]})")

    def _joy_stop(self):
        self._motion_clear()
        self._send(cmd_joystick_stop(), "→ JOYSTICK_STOP")

    def _stop_all(self):
        self._motion_clear()
        self._send(cmd_joystick_stop(), "→ JOYSTICK_STOP (emergency)")

    def _kp(self, event):
        key = event.keysym
        MAP = {'Up': ANGLE_UP, 'w': ANGLE_UP, 'W': ANGLE_UP,
               'Down': ANGLE_DOWN, 's': ANGLE_DOWN, 'S': ANGLE_DOWN,
               'Left': ANGLE_LEFT, 'a': ANGLE_LEFT, 'A': ANGLE_LEFT,
               'Right': ANGLE_RIGHT, 'd': ANGLE_RIGHT, 'D': ANGLE_RIGHT}
        if key in MAP and key not in self._keys:
            self._keys.add(key); self._joy_start(MAP[key])

    def _kr(self, event):
        key = event.keysym
        if key in self._keys:
            self._keys.discard(key)
            if not self._keys:
                self._joy_stop()

    # ── Focus ────────────────────────────────────────────────────────────────

    def _focus_hold_start(self, direction: int):
        self._send(cmd_focus_continu_start(direction),
                   f"→ FOCUS_CONTINU_START dir={'FAR' if direction==0 else 'NEAR'}")

    def _focus_hold_stop(self):
        self._send(cmd_focus_continu_stop(), "→ FOCUS_CONTINU_STOP")

    def _toggle_record(self):
        if not (self.client and self.client.connected):
            self._log_ui("⚠ Not connected", 'err'); return
        if not self._recording:
            # No defensive STOP_TIMELAPSE_PHOTO here any more. 11 Dec 2026,
            # from the PODS log: 0.6 s after that command, and before the
            # recording had started, the Dwarf reported its TELE white balance
            # switched from manual 2800 K to auto, then 7500 K once recording.
            # It was only there to undo a time-lapse that a wrong WIDE WB
            # command id used to start by accident; that id is fixed.
            self._send(cmd_record_start(), "→ START_RECORD")
            self._recording = True
            self._rec_btn.configure(text="■\nSTOP", bg=RED)
        else:
            self._send(cmd_record_stop(), "→ STOP_RECORD")
            self._recording = False
            self._rec_btn.configure(text="●\nREC", bg='#7f1d1d')

    def _focus_cur(self):
        """Last focus position reported by the device, or None if unknown."""
        try:
            return int(self.focus_var.get())
        except (ValueError, TypeError):
            return None

    def _focus_seek_run(self, start, target):
        """Blocking single-step seek from `start` toward `target`. The protocol has
        no absolute 'set position' command, so this single-steps, auto-detecting
        which direction increases the value (NOTIFY_FOCUS reports position).
        Intended to run on a background thread."""
        import time
        direction = FOCUS_NEAR          # initial guess; corrected after first step
        tried_flip = False
        last = start
        stale = 0
        for _ in range(600):            # safety cap
            cur = self._focus_cur()
            if cur is None:
                cur = last
            if cur == target:
                break
            # detect direction-of-increase from observed motion
            if cur != last:
                moved_up = cur > last
                want_up = target > cur
                if moved_up != want_up and not tried_flip:
                    direction ^= 1      # flip FAR<->NEAR once
                    tried_flip = True
                last = cur; stale = 0
            else:
                stale += 1
                if stale > 8:           # not moving — likely at a limit
                    self.log_q.put(f"⚠ FOCUS seek stalled at {cur} (limit?) — stopping")
                    break
            # pick direction toward target each iteration
            want_up = target > cur
            step_dir = direction if want_up else (direction ^ 1)
            self.client.send(cmd_focus_single_step(step_dir), "")
            time.sleep(0.06)
        self.log_q.put(f"← FOCUS seek done — position {self._focus_cur()} (target {target})")

    def _focus_goto(self):
        """Seek focus to the numeric target typed in the Set box."""
        if not (self.client and self.client.connected):
            self._log_ui("⚠ Not connected", 'err'); return
        raw = self._focus_goto_entry.get().strip()
        try:
            target = int(raw)
        except ValueError:
            self._log_ui(f"❌ Focus target must be an integer (got '{raw}')", 'err'); return
        start = self._focus_cur()
        if start is None:
            self._log_ui("⚠ No focus position yet — nudge focus once so the device reports it", 'err'); return
        self._log_ui(f"→ FOCUS seek {start} → {target}", 'tx')
        threading.Thread(target=self._focus_seek_run, args=(start, target),
                         daemon=True).start()

    def _focus_auto_set(self, target: int):
        """Poll the focus position (nudging once if the device hasn't reported it
        yet) then seek to `target`. Used for the do.py startup auto-focus."""
        if not (self.client and self.client.connected):
            return

        def run():
            import time
            # If no focus reading yet, nudge once to make the device report it.
            if self._focus_cur() is None:
                self.client.send(cmd_focus_single_step(FOCUS_FAR),
                                 "→ FOCUS poll (startup auto-set)")
                for _ in range(60):                 # ~3s wait for NOTIFY_FOCUS
                    if self._focus_cur() is not None:
                        break
                    time.sleep(0.05)
            start = self._focus_cur()
            if start is None:
                self.log_q.put("⚠ Focus auto-set skipped — device reported no position")
                return
            self.log_q.put(f"→ FOCUS auto-set {start} → {target} (startup)")
            self._focus_seek_run(start, target)

        threading.Thread(target=run, daemon=True).start()


    # ── Camera ───────────────────────────────────────────────────────────────

    def _set_contrast(self):
        v = max(CONTRAST_MIN, min(CONTRAST_MAX, int(self.contrast_var.get())))
        self._isp["contrast"] = v
        # Camera-params path (verified 8 Dec 2026). The old SET_ALL_PARAMS
        # route also re-sent wb_mode/ircut_value=0 from self._isp, which reset
        # the TELE white balance and switched the filter to VIS.
        self._send(cmd_param_set_int(PARAM_ID_TELE_CONTRAST, v), f"→ PARAM contrast {v} (TELE)")

    def _set_exposure(self):
        """Manual exposure, mirroring dwarf_python_api's own sequence:
        SET_EXP_MODE(manual) first — SET_EXP is ignored while the camera is
        in auto — then SET_EXP with the device's table index."""
        pos = max(0, min(len(EXP_TABLE) - 1, int(self.exp_idx_var.get())))
        dev_idx, label = EXP_TABLE[pos]
        self._isp["exp_mode"] = 1
        self._isp["exp_index"] = dev_idx
        self._send(cmd_set_exp_mode(1), "→ SET_EXP_MODE manual")
        self._send(cmd_set_exposure(dev_idx), f"→ SET_EXP {label} (index {dev_idx})")

    def _set_gain(self):
        """Gain needs no mode command — the reference client's per-parameter
        setter sends SET_GAIN on its own."""
        pos = max(0, min(len(GAIN_TABLE) - 1, int(self.gain_idx_var.get())))
        dev_idx, gain = GAIN_TABLE[pos]
        self._isp["gain_index"] = dev_idx
        self._send(cmd_set_gain(dev_idx), f"→ SET_GAIN {gain} (index {dev_idx})")

    def _set_wb_lock(self):
        """Checkbox-driven white balance. Checked → lock manual WB to 5000K;
        unchecked → return the camera to auto WB."""
        # Camera-params path: the legacy SET_WB_MODE/SET_WB_CT pair is
        # overridden with 7500 K when a recording starts (8 Dec 2026).
        if self.wb_lock_var.get():
            self._send(cmd_param_set_wb(5000, WB_PARAM_KELVIN), "→ PARAM_SET_WB manual 5000K")
        else:
            self._send(cmd_param_set_wb(5000, WB_PARAM_AUTO), "→ PARAM_SET_WB auto")

    # ── Raw packet builder ───────────────────────────────────────────────────




# ──────────────────────────────────────────────────────────────────────────────
# Entry point
# ──────────────────────────────────────────────────────────────────────────────

def main():
    root = tk.Tk()
    app = App(root)

    # Windowed by default; F11 toggles fullscreen, Esc exits fullscreen.
    def _set_fs(on):
        try: root.attributes('-fullscreen', on)
        except Exception:
            root.state('zoomed') if on else root.geometry("1280x800")
    state = {'fs': False}
    def _toggle(_e=None):
        state['fs'] = not state['fs']; _set_fs(state['fs'])
    root.bind('<F11>', _toggle)
    root.bind('<Escape>', lambda e: (_set_fs(False), state.update(fs=False)))

    def _close():
        try:
            if app.tele_pane: app.tele_pane.stop()
            if app.wide_pane: app.wide_pane.stop()
        except Exception: pass
        app._js.stop(); app._disconnect(); root.destroy()
    root.protocol("WM_DELETE_WINDOW", _close)

    root.update_idletasks()
    root.geometry("1280x800")
    root.mainloop()

if __name__ == '__main__':
    main()
