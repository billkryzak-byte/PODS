#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine.dwarf_protocol — Dwarf 3 WebSocket/protobuf wire protocol.

Extracted from dcnt.py (Phase 1 of the PODS refactor): the hand-rolled
protobuf codec, protocol constants, command builders, and the DwarfClient
WebSocket connection itself, with none of dcnt.py's Tkinter/pygame UI
attached. This lets headless tooling (future automation) talk to the
Dwarf 3 without importing a GUI module. dcnt.py re-exports every name
here so `dcnt.DwarfClient`,
`dcnt.cmd_joystick_stop`, `dcnt.STREAM_TELE_PATH`, etc. all keep resolving
unchanged for do.py and any other existing caller.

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
"""

from __future__ import annotations

import asyncio
import collections
import json
import struct
import threading
from datetime import datetime
from pathlib import Path

try:
    import websockets
    import websockets.exceptions
    WS_AVAILABLE = True
except ImportError:
    WS_AVAILABLE = False

import queue  # noqa: F401  (only used for the DwarfClient.__init__ type hint)


# ──────────────────────────────────────────────────────────────────────────────
# Protobuf hand-encoder (no .proto compiler needed)
# ──────────────────────────────────────────────────────────────────────────────

def _varint(v: int) -> bytes:
    buf = []
    while True:
        b = v & 0x7F; v >>= 7
        buf.append(b | (0x80 if v else 0))
        if not v: break
    return bytes(buf)

def _decode_varint(data: bytes, pos: int):
    result = 0; shift = 0
    while pos < len(data):
        b = data[pos]; pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80): break
        shift += 7
    return result, pos

def _f_u32(fn: int, v: int) -> bytes:
    """uint32 field (wire type 0, varint)"""
    if v == 0: return b''
    return _varint((fn << 3) | 0) + _varint(v)

def _f_bytes(fn: int, data: bytes) -> bytes:
    """bytes/embedded message field (wire type 2)"""
    if not data: return b''
    return _varint((fn << 3) | 2) + _varint(len(data)) + data

def _f_str(fn: int, s: str) -> bytes:
    """string field (wire type 2)"""
    d = s.encode('utf-8')
    return _varint((fn << 3) | 2) + _varint(len(d)) + d

def _f_double(fn: int, v: float) -> bytes:
    """double field (wire type 1, 64-bit LE)"""
    return _varint((fn << 3) | 1) + struct.pack('<d', v)

def decode_ws_packet(data: bytes) -> dict:
    """Decode a WsPacket. Returns dict with top-level fields + inner fields."""
    out = {}
    pos = 0
    while pos < len(data):
        tag, pos = _decode_varint(data, pos)
        fn = tag >> 3; wt = tag & 7
        if wt == 0:
            v, pos = _decode_varint(data, pos)
            out[fn] = v
        elif wt == 2:
            length, pos = _decode_varint(data, pos)
            out[fn] = data[pos:pos+length]; pos += length
        elif wt == 1:
            out[fn] = struct.unpack_from('<d', data, pos)[0]; pos += 8
        elif wt == 5:
            out[fn] = struct.unpack_from('<f', data, pos)[0]; pos += 4
        else:
            break  # unknown, stop
    # decode inner 'data' payload (field 7) as generic fields too
    if 7 in out and isinstance(out[7], bytes):
        inner = {}; pos2 = 0; raw = out[7]
        while pos2 < len(raw):
            tag2, pos2 = _decode_varint(raw, pos2)
            fn2 = tag2 >> 3; wt2 = tag2 & 7
            if wt2 == 0:
                v2, pos2 = _decode_varint(raw, pos2); inner[fn2] = v2
            elif wt2 == 2:
                l2, pos2 = _decode_varint(raw, pos2)
                inner[fn2] = raw[pos2:pos2+l2]; pos2 += l2
            elif wt2 == 1:
                inner[fn2] = struct.unpack_from('<d', raw, pos2)[0]; pos2 += 8
            elif wt2 == 5:
                inner[fn2] = struct.unpack_from('<f', raw, pos2)[0]; pos2 += 4
            else:
                break
        out['inner'] = inner
    return out

# ──────────────────────────────────────────────────────────────────────────────
# Protocol constants (from protocol.proto)
# ──────────────────────────────────────────────────────────────────────────────

CLIENT_ID = "0000DAF2-0000-1000-8000-00805F9B34FB"
WS_PORT   = 9900

# Module IDs
MOD_CAMERA_TELE = 1
MOD_CAMERA_WIDE = 2          # wide-angle camera lives on its own module
MOD_ASTRO       = 3
MOD_SYSTEM      = 4
MOD_RGB_POWER   = 5          # ring light + power (shutdown/reboot)
MOD_MOTOR       = 6
MOD_FOCUS       = 8
MOD_TASK_CENTER = 14         # global task manager (camera subsystem init lives here)

# ── Live stream endpoints — served by the Dwarf once a camera is OPEN ──────────
# The Dwarf 3 streams RTSP/H.26x (NOT the MJPEG :8092 used by older models).
# Confirmed against dwarfium get_dwarf_type.ts: rtsp://IP:554/ch0|ch1/stream0.
RTSP_PORT        = 554
STREAM_TELE_PATH = "/ch0/stream0"    # telephoto live stream (RTSP, H.264/H.265)
STREAM_WIDE_PATH = "/ch1/stream0"    # wide-angle live stream (RTSP)
# legacy alias (some MJPEG-era models); kept only so old references don't crash
STREAM_PORT      = 8092

def rtsp_url(host: str, path: str = STREAM_TELE_PATH) -> str:
    return f"rtsp://{host}:{RTSP_PORT}{path}"

# ── IP address history (Connection panel dropdown) ─────────────────────────
# Small JSON file next to dcnt.py (the app/ folder, one level up from this
# engine/ package), most-recent-first, deduped, capped.
IP_HISTORY_PATH = Path(__file__).resolve().parent.parent / "ip_history.json"
IP_HISTORY_MAX  = 8
DEFAULT_IP      = "192.168.50.140"

def load_ip_history() -> list[str]:
    """Return saved IP history, most-recent-first. [] if none / unreadable."""
    try:
        data = json.loads(IP_HISTORY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, list):
            return [str(ip).strip() for ip in data if str(ip).strip()]
    except (FileNotFoundError, json.JSONDecodeError, OSError, ValueError):
        pass
    return []

def save_ip_history(history: list[str]) -> None:
    try:
        IP_HISTORY_PATH.write_text(json.dumps(history, indent=2), encoding="utf-8")
    except OSError:
        pass  # non-fatal — history just won't persist this run

def remember_ip(history: list[str], ip: str) -> list[str]:
    """Push ip to the front of history, dedup (case-insensitive), cap length."""
    ip = ip.strip()
    if not ip:
        return history
    history = [h for h in history if h.lower() != ip.lower()]
    history.insert(0, ip)
    return history[:IP_HISTORY_MAX]

# Type IDs
TYPE_REQUEST  = 0
TYPE_RESPONSE = 1
TYPE_NOTIFY   = 2

# Commands
CMD_CAMERA_TELE_OPEN_CAMERA             = 10000
CMD_CAMERA_TELE_CLOSE_CAMERA            = 10001
CMD_CAMERA_TELE_GET_SYSTEM_WORKING_STATE= 10039
CMD_CAMERA_TELE_SET_RTSP_BITRATE_TYPE   = 10042
CMD_CAMERA_TELE_SET_EXP_MODE            = 10007
CMD_CAMERA_TELE_SET_EXP                 = 10009
CMD_CAMERA_TELE_GET_EXP                 = 10010
CMD_CAMERA_TELE_SET_GAIN                = 10013
CMD_CAMERA_TELE_GET_GAIN                = 10014
# ── Image-quality / ISP params (tele) ─────────────────────────────────────────
# Verified against the real protocol.proto (stevejcl/dwarf_python_api) — no
# longer extrapolated/unverified. …GAIN 10013/14 → BRIGHTNESS 10015/16 →
# CONTRAST 10017/18 → SATURATION 10019/20 → HUE 10021/22 → SHARPNESS 10023/24
# → WB_MODE 10025/26 → WB_SCENE 10027/28 → WB_CT 10029/30 → IRCUT 10031/32.
# SET_BRIGHTNESS is accepted by the device and echoes its value back, but
# changes nothing on the live stream — see the note in dcnt.py above
# CONTRAST_MIN. Left here as protocol documentation only; there is
# deliberately no cmd_set_brightness() builder.
CMD_CAMERA_TELE_SET_BRIGHTNESS          = 10015   # ReqSetBrightness{int32 value=1}
CMD_CAMERA_TELE_GET_BRIGHTNESS          = 10016
CMD_CAMERA_TELE_SET_CONTRAST            = 10017
CMD_CAMERA_TELE_GET_CONTRAST            = 10018
CMD_CAMERA_TELE_SET_WB_MODE             = 10025   # legacy; WBMode enum 0=ColorTemperature, 1=SceneMode
CMD_CAMERA_TELE_GET_WB_MODE             = 10026
CMD_CAMERA_TELE_SET_WB_CT               = 10029
CMD_CAMERA_TELE_GET_WB_CT               = 10030
# CORRECTION (was: "ISP params are NOT honored as standalone SET_* commands —
# verified against dwarf_python_api"). That was an inference, not a
# verification, and the reference client contradicts it: its per-parameter
# setter perform_update_camera_setting() drives IRCUT — same ISP family —
# through the standalone CMD_CAMERA_TELE_SET_IRCUT (10031), and exposure/gain
# through standalone SET_EXP/SET_GAIN. What the reference client actually
# does with brightness is *nothing*: it has no brightness branch anywhere,
# and its SET_ALL_PARAMS call pins brightness/contrast/hue/saturation to
# hardcoded 0 while only varying exp/gain. So SET_ALL_PARAMS is not a
# demonstrated ISP-set mechanism, and there is no reference implementation
# for brightness to copy in either direction.
CMD_CAMERA_TELE_SET_ALL_PARAMS          = 10035   # flat ReqSetAllParams (14 fields)
CMD_CAMERA_TELE_GET_ALL_PARAMS          = 10036
CMD_CAMERA_TELE_PHOTOGRAPH              = 10002
CMD_CAMERA_TELE_START_RECORD            = 10005
CMD_CAMERA_TELE_STOP_RECORD             = 10006
# Time-lapse is a genuinely separate action from START/STOP_RECORD (its own
# distinct request, not a shared "record" call with a mode flag) — verified
# against protocol.proto directly. Used defensively in _toggle_record() to
# make sure a time-lapse the operator (or the DwarfLab app) left running
# doesn't linger under a plain video recording.
CMD_CAMERA_TELE_START_TIMELAPSE_PHOTO   = 10033
CMD_CAMERA_TELE_STOP_TIMELAPSE_PHOTO    = 10034
CMD_CAMERA_WIDE_OPEN_CAMERA             = 12000
# ── Wide-angle camera settings (MOD_CAMERA_WIDE = 2) ──────────────────────────
# CORRECTED against the real protocol.proto (stevejcl/dwarf_python_api) —
# the wide module does NOT mirror tele's layout at a flat +2000 offset (only
# OPEN_CAMERA happens to land there by coincidence: wide has no separate
# GAIN_MODE or WB_SCENE, and PHOTOGRAPH/SET_ALL_PARAMS sit in different
# relative spots). The previous +2000-extrapolated values here were wrong,
# and CMD_CAMERA_WIDE_SET_WB_MODE in particular collided with
# CMD_CAMERA_WIDE_START_TIMELAPSE_PHOTO (12025) — since _pm_force_white_balance
# sends that on every connect, this was very likely the actual cause of the
# Dwarf ending up in time-lapse mode.
CMD_CAMERA_WIDE_SET_EXP_MODE            = 12002
CMD_CAMERA_WIDE_SET_EXP                 = 12004
CMD_CAMERA_WIDE_SET_GAIN                = 12006
CMD_CAMERA_WIDE_SET_WB_MODE             = 12018
CMD_CAMERA_WIDE_SET_WB_CT               = 12020
CMD_CAMERA_WIDE_START_TIMELAPSE_PHOTO   = 12025
CMD_CAMERA_WIDE_STOP_TIMELAPSE_PHOTO    = 12026
CMD_CAMERA_WIDE_SET_ALL_PARAMS          = 12028
CMD_CAMERA_WIDE_START_RECORD            = 12030
CMD_CAMERA_WIDE_STOP_RECORD             = 12031
# Global task-manager: initialises the camera subsystem / RTSP encoder.
# MUST be sent before OPEN_CAMERA or the tele module never responds and RTSP
# never starts. Discovered in ducklordvader1/dwarf3tostellarium.
CMD_GLOBAL_TASK_MANAGER_ENTER_CAMERA    = 16404

# ── RGB & Power Management (MOD_RGB_POWER = 5) ────────────────────────────────
# Verified against protocol.proto.
CMD_RGB_POWER_POWER_DOWN                = 13502   # shut down
CMD_RGB_POWER_REBOOT                    = 13505   # restart

CMD_STEP_MOTOR_RUN                      = 14000
CMD_STEP_MOTOR_STOP                     = 14002
CMD_STEP_MOTOR_GET_POSITION             = 14011
CMD_STEP_MOTOR_SERVICE_JOYSTICK         = 14006
CMD_STEP_MOTOR_SERVICE_JOYSTICK_STOP    = 14008

CMD_FOCUS_AUTO_FOCUS                    = 15000
CMD_FOCUS_MANUAL_SINGLE_STEP_FOCUS      = 15001
CMD_FOCUS_START_MANUAL_CONTINU_FOCUS    = 15002
CMD_FOCUS_STOP_MANUAL_CONTINU_FOCUS     = 15003
CMD_FOCUS_START_ASTRO_AUTO_FOCUS        = 15004

CMD_NOTIFY_ELE                          = 15201
CMD_NOTIFY_CHARGE                       = 15202
CMD_NOTIFY_SDCARD_INFO                  = 15203
CMD_NOTIFY_WS_HOST_SLAVE_MODE           = 15223
CMD_NOTIFY_TEMPERATURE                  = 15243
CMD_NOTIFY_FOCUS                        = 15257

CMD_SYSTEM_SET_MASTERLOCK               = 13004
CMD_NOTIFY_STREAM_TYPE                  = 15234

# Notifications that arrive continuously and carry no actionable info — kept out
# of the COMMS LOG so they don't flood/auto-scroll it. 15286 is the recording
# elapsed-time heartbeat (~1/s while a Tele recording is running); 15287 is an
# unidentified sibling — same shape (a field incrementing ~1/s, another held
# constant), first seen right after cameras open, before any recording starts.
QUIET_NOTIFY_CMDS = {15286, 15287}

# Motor IDs (for CMD_STEP_MOTOR_*)
MOTOR_ROTATION = 1   # AZ / spin axis
MOTOR_PITCH    = 2   # ALT / tilt axis

# Focus directions (CMD_FOCUS_*)
FOCUS_FAR  = 0
FOCUS_NEAR = 1

MODULE_NAMES = {
    1: 'CAM_TELE', 2: 'CAM_WIDE',  3: 'ASTRO',
    4: 'SYSTEM',   5: 'RGB_POWER', 6: 'MOTOR',   8: 'FOCUS',
    9: 'NOTIFY',  14: 'TASK_CENTER',
}

CMD_NAMES = {
    10000: 'OPEN_CAMERA_TELE',       10039: 'GET_WORKING_STATE',
    10001: 'CLOSE_CAMERA_TELE',      10042: 'SET_RTSP_BITRATE',
    10007: 'SET_EXP_MODE',
    10009: 'SET_EXP',                10010: 'GET_EXP',
    10013: 'SET_GAIN',               10014: 'GET_GAIN',
    10017: 'SET_CONTRAST',           10018: 'GET_CONTRAST',
    10035: 'SET_ALL_PARAMS',         10036: 'GET_ALL_PARAMS',
    10025: 'SET_WB_MODE',            10026: 'GET_WB_MODE',
    10029: 'SET_WB_CT',              10030: 'GET_WB_CT',
    10002: 'PHOTOGRAPH',             12000: 'OPEN_CAMERA_WIDE',
    10005: 'START_RECORD',           10006: 'STOP_RECORD',
    10033: 'START_TIMELAPSE_PHOTO',  10034: 'STOP_TIMELAPSE_PHOTO',
    16404: 'ENTER_CAMERA',            16403: 'SWITCH_SHOOTING_TECH',
    15269: 'NOTIFY_SHOOTING_TECH',   15270: 'NOTIFY_WB',
    15275: 'NOTIFY_RECORD_STATE',
    14000: 'MOTOR_RUN',              14002: 'MOTOR_STOP',
    14006: 'JOYSTICK',               14008: 'JOYSTICK_STOP',
    14011: 'GET_POSITION',           15000: 'AUTOFOCUS',
    15001: 'FOCUS_SINGLE_STEP',      15002: 'FOCUS_CONTINU_START',
    15003: 'FOCUS_CONTINU_STOP',     15004: 'ASTRO_AUTOFOCUS',
    15201: 'NOTIFY_BATTERY',         15202: 'NOTIFY_CHARGE',
    15203: 'NOTIFY_SDCARD',          15223: 'NOTIFY_HOST_SLAVE',
    15243: 'NOTIFY_TEMP',            15257: 'NOTIFY_FOCUS',
    13004: 'SET_MASTERLOCK',
    15234: 'NOTIFY_STREAM_TYPE',
    12002: 'SET_EXP_MODE_WIDE',      12004: 'SET_EXP_WIDE',
    12006: 'SET_GAIN_WIDE',          12018: 'SET_WB_MODE_WIDE',
    12020: 'SET_WB_CT_WIDE',         12025: 'START_TIMELAPSE_PHOTO_WIDE',
    12026: 'STOP_TIMELAPSE_PHOTO_WIDE', 12028: 'SET_ALL_PARAMS_WIDE',
    12030: 'START_RECORD_WIDE',      12031: 'STOP_RECORD_WIDE',
    13502: 'POWER_DOWN',             13505: 'REBOOT',
}

def pkt_name(module_id, cmd):
    m = MODULE_NAMES.get(module_id, f'MOD_{module_id}')
    c = CMD_NAMES.get(cmd, f'CMD_{cmd}')
    return f'{m}/{c}'

def as_signed64(v: int) -> int:
    """Protobuf varints are unsigned; the Dwarf reports signed motor values, so a
    small negative arrives as a value just under 2**64. Fold it back to signed."""
    if isinstance(v, int) and v >= (1 << 63):
        return v - (1 << 64)
    return v

def extract_motor_position(inner: dict):
    """Pull a numeric position out of a STEP_MOTOR_GET_POSITION reply.

    Field 1 is the motor-id echo; field 2 carries the value (signed, varint-
    encoded). Prefer a float if one is present, else use the signed field-2."""
    for v in inner.values():                 # prefer a double/float field
        if isinstance(v, float):
            return float(v)
    if isinstance(inner.get(2), int):         # field 2 = position (signed)
        return float(as_signed64(inner[2]))
    for k, v in inner.items():
        if isinstance(v, int) and k != 1:     # skip motor-id echo
            return float(as_signed64(v))
    return None

# ──────────────────────────────────────────────────────────────────────────────
# Packet builders
# ──────────────────────────────────────────────────────────────────────────────

_device_id = 1  # updated after connect based on Dwarf response

def _packet(module_id: int, cmd: int, inner: bytes = b'') -> bytes:
    """Build a complete WsPacket protobuf bytes."""
    p  = _f_u32(1, 1)               # major_version
    p += _f_u32(2, 20)              # minor_version (Dwarf 3 fw uses 20; 9 left tele silent)
    p += _f_u32(3, _device_id)      # device_id
    p += _f_u32(4, module_id)       # module_id
    p += _f_u32(5, cmd)             # cmd
    p += _f_u32(6, TYPE_REQUEST)    # type = request
    if inner:
        p += _f_bytes(7, inner)     # data
    p += _f_str(8, CLIENT_ID)       # client_id
    return p

# Connection init sequence
def cmd_get_working_state():
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_SYSTEM_WORKING_STATE)

def cmd_enter_camera(encode_type: int = 1):
    """Initialise the camera subsystem / RTSP encoder. MUST precede OPEN_CAMERA.
    ReqEnterCamera{ client_param{ encode_type } }; encode_type 1 = H.265 (activates RTSP).
    Without this the tele module is silent and no RTSP server comes up."""
    client_param = _varint((1 << 3) | 0) + _varint(encode_type)   # {1: encode_type}
    inner        = _f_bytes(1, client_param)                      # {1: client_param}
    return _packet(MOD_TASK_CENTER, CMD_GLOBAL_TASK_MANAGER_ENTER_CAMERA, inner)

# Shooting technique within the current mode (task_center.ReqSwitchShootingTech
# { int32 tech = 1; }, CMD 16403, stevejcl/dwarf_python_api multi_V3). Normal
# mode offers 1 = photo, 3 = burst, 4 = video, 5 = time-lapse. The Dwarf keeps
# the TELE white balance per technique: 11 Dec 2026, with the Dwarf in photo
# and WB manual 2800 K, START_RECORD switched it to video and its own settings
# page showed WB go 2800 -> 7500 K, then auto, within seconds. Put the Dwarf in
# video BEFORE setting WB so a recording start has nothing to switch.
CMD_GLOBAL_TASK_MANAGER_SWITCH_SHOOTING_TECH = 16403
SHOOTING_TECH_PHOTO, SHOOTING_TECH_VIDEO = 1, 4


def cmd_switch_shooting_tech(tech: int = SHOOTING_TECH_VIDEO) -> bytes:
    inner = _varint((1 << 3) | 0) + _varint(int(tech))
    return _packet(MOD_TASK_CENTER, CMD_GLOBAL_TASK_MANAGER_SWITCH_SHOOTING_TECH, inner)


def cmd_open_camera_tele(binning: bool = False, rtsp_encode_type: int = 1):
    """Open the TELE camera. Call cmd_enter_camera() FIRST. Opening the camera is
    what starts the RTSP stream server (rtsp://IP:554/ch0/stream0).
    ReqOpenCamera: field1=binning(bool), field2=rtsp_encode_type(int, 0=H264 1=H265).
    rtsp_encode_type=1 (H.265) is what activates the RTSP stream."""
    inner = b''
    if binning:
        inner += _varint((1 << 3) | 0) + _varint(1)
    if rtsp_encode_type:
        inner += _varint((2 << 3) | 0) + _varint(rtsp_encode_type)
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_OPEN_CAMERA, inner)

def cmd_close_camera_tele():
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_CLOSE_CAMERA)

def cmd_open_camera_wide():
    # Wide camera is module 2 (was incorrectly sent on module 1).
    return _packet(MOD_CAMERA_WIDE, CMD_CAMERA_WIDE_OPEN_CAMERA)

# Movement
def cmd_joystick(angle_deg: float, vector_length: float = 1.0, speed_dps: float = 5.0) -> bytes:
    """
    Joystick pan/tilt.
    angle_deg: 0=right, 90=up, 180=left, 270=down (CCW from +x axis)
    vector_length: 0.0-1.0 (speed scale)
    speed_dps: degrees/sec (0.1, 1, 5, 10, 30 are the gear steps)
    ReqMotorServiceJoystick: field1=vector_angle(double), field2=vector_length(double), field3=speed(double)
    """
    inner = _f_double(1, angle_deg) + _f_double(2, vector_length) + _f_double(3, speed_dps)
    return _packet(MOD_MOTOR, CMD_STEP_MOTOR_SERVICE_JOYSTICK, inner)

def cmd_joystick_stop() -> bytes:
    return _packet(MOD_MOTOR, CMD_STEP_MOTOR_SERVICE_JOYSTICK_STOP)

def cmd_motor_stop(motor_id: int = 0) -> bytes:
    """Stop a specific motor. id=0 seems to stop all based on usage patterns."""
    inner = _varint((1 << 3) | 0) + _varint(motor_id)
    return _packet(MOD_MOTOR, CMD_STEP_MOTOR_STOP, inner)

def cmd_motor_get_position(motor_id: int = 1) -> bytes:
    inner = _varint((1 << 3) | 0) + _varint(motor_id)
    return _packet(MOD_MOTOR, CMD_STEP_MOTOR_GET_POSITION, inner)

# Focus
def cmd_focus_single_step(direction: int) -> bytes:
    """direction: 0=FAR, 1=NEAR"""
    inner = _varint((1 << 3) | 0) + _varint(direction)
    return _packet(MOD_FOCUS, CMD_FOCUS_MANUAL_SINGLE_STEP_FOCUS, inner)

def cmd_focus_continu_start(direction: int) -> bytes:
    """Start continuous focus. direction: 0=FAR, 1=NEAR"""
    inner = _varint((1 << 3) | 0) + _varint(direction)
    return _packet(MOD_FOCUS, CMD_FOCUS_START_MANUAL_CONTINU_FOCUS, inner)

def cmd_focus_continu_stop() -> bytes:
    return _packet(MOD_FOCUS, CMD_FOCUS_STOP_MANUAL_CONTINU_FOCUS)

def cmd_focus_auto() -> bytes:
    """Autofocus: mode=0 global"""
    inner = _varint((1 << 3) | 0) + _varint(0)
    return _packet(MOD_FOCUS, CMD_FOCUS_AUTO_FOCUS, inner)

def cmd_focus_astro_auto() -> bytes:
    """Astro autofocus: mode=0 (slow)"""
    inner = _varint((1 << 3) | 0) + _varint(0)
    return _packet(MOD_FOCUS, CMD_FOCUS_START_ASTRO_AUTO_FOCUS, inner)

# Camera
def cmd_photograph() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_PHOTOGRAPH)

def cmd_record_start() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_START_RECORD)

def cmd_record_stop() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_STOP_RECORD)

def cmd_timelapse_start() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_START_TIMELAPSE_PHOTO)

def cmd_timelapse_stop() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_STOP_TIMELAPSE_PHOTO)

def cmd_set_exp_mode(mode: int = 1) -> bytes:
    """Set exposure mode: 0=auto, 1=manual. Must be manual before SET_EXP works."""
    inner = _varint((1 << 3) | 0) + _varint(mode)
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_SET_EXP_MODE, inner)

def cmd_set_exposure(index: int) -> bytes:
    """index into Dwarf's exposure table (not raw µs)"""
    inner = _varint((1 << 3) | 0) + _varint(index)
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_SET_EXP, inner)

def cmd_set_gain(index: int) -> bytes:
    inner = _varint((1 << 3) | 0) + _varint(index)
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_SET_GAIN, inner)

def cmd_get_exposure() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_EXP)

def cmd_get_gain() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_GAIN)

# ── Image-quality / white-balance (tele) ──────────────────────────────────────
def cmd_set_contrast(value: int) -> bytes:
    """DEPRECATED for Dwarf 3 - use cmd_param_set_int(PARAM_ID_TELE_CONTRAST, v).
    The legacy ISP command ids do not line up with this firmware. Kept only
    for protocol completeness."""
    inner = _varint((1 << 3) | 0) + _varint(int(value))
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_SET_CONTRAST, inner)


def _varint_s(v: int) -> bytes:
    """Varint for a protobuf int32/int64 field, handling negatives the way
    protobuf does (64-bit two's-complement, i.e. a 10-byte varint). Identical
    to _varint for non-negative values."""
    return _varint(v & ((1 << 64) - 1))


# Field order of ReqSetAllParams (camera.proto), verified against
# dwarf_python_api. All 14 fields are emitted explicitly (including zeros) so the
# device receives a complete, unambiguous parameter block.
_ALL_PARAMS_FIELDS = [
    ("exp_mode", 1), ("exp_index", 2), ("gain_mode", 3), ("gain_index", 4),
    ("ircut_value", 5), ("wb_mode", 6), ("wb_index_type", 7), ("wb_index", 8),
    ("brightness", 9), ("contrast", 10), ("hue", 11), ("saturation", 12),
    ("sharpness", 13), ("jpg_quality", 14),
]


def cmd_set_all_params(p: dict) -> bytes:
    """Build CMD_CAMERA_TELE_SET_ALL_PARAMS (10035) from a params dict.

    This is the only mechanism the Dwarf 3 firmware honors for ISP params like
    contrast. Missing keys default to the reference client's neutral values.
    """
    defaults = {
        "exp_mode": 0, "exp_index": 0, "gain_mode": 1, "gain_index": 0,
        "ircut_value": 0, "wb_mode": 0, "wb_index_type": 2, "wb_index": 0,
        "brightness": 0, "contrast": 0, "hue": 0, "saturation": 0,
        "sharpness": 50, "jpg_quality": 80,
    }
    vals = {**defaults, **(p or {})}
    inner = b"".join(
        _varint((fn << 3) | 0) + _varint_s(int(vals[name]))
        for name, fn in _ALL_PARAMS_FIELDS
    )
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_SET_ALL_PARAMS, inner)


def cmd_get_all_params() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_ALL_PARAMS)

def cmd_set_wb_mode(mode: int = 1) -> bytes:
    """LEGACY - use cmd_param_set_wb for the TELE. Sets WBMode per protocol.proto
    (0 = ColorTemperature, 1 = SceneMode). On the Dwarf 3 a Kelvin set this way
    changes the image but is replaced by 7500 K when a recording starts."""
    inner = _varint((1 << 3) | 0) + _varint(mode)
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_SET_WB_MODE, inner)

def cmd_set_wb_ct(kelvin: int) -> bytes:
    """LEGACY - use cmd_param_set_wb for the TELE. camera.proto names the field
    ReqSetWBCT.index; the Dwarf 3 accepts a Kelvin value here, but does not keep
    it across a recording start (see cmd_param_set_wb)."""
    inner = _varint((1 << 3) | 0) + _varint(int(kelvin))
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_SET_WB_CT, inner)

# ── TELE white balance, Dwarf 3 camera-params path ────────────────────────────
# CMD_PARAM_SET_WB = 16702, MODULE_CAMERA_PARAMS = 15, param.ReqSetWb
# { uint64 param_id = 1; int32 mode = 2; int32 value = 3; } (stevejcl/
# dwarf_python_api multi_V3). Modes verified on the Dwarf 3, 8 Dec 2026, from
# the CMD_NOTIFY_WB (15270) echo and the live image: 0 = auto, 1 = manual
# Kelvin (value = Kelvin, 2800 minimum), 2 = scene preset (value = preset index).
# Use this, not the legacy SET_WB_MODE/SET_WB_CT (10025/10029): a Kelvin set
# through the legacy pair changes the image but the firmware replaces it with
# 7500 K as soon as a recording starts. Set through 16702 it survives
# record start/stop with no re-send.
MOD_CAMERA_PARAMS = 15
CMD_PARAM_SET_WB = 16702
PARAM_ID_TELE_WB = 0x0101000000000003
WB_PARAM_AUTO, WB_PARAM_KELVIN, WB_PARAM_SCENE = 0, 1, 2


def cmd_param_set_wb(kelvin: int, mode: int = WB_PARAM_KELVIN,
                     param_id: int = PARAM_ID_TELE_WB) -> bytes:
    inner = (_varint((1 << 3) | 0) + _varint(int(param_id))
             + _varint((2 << 3) | 0) + _varint(int(mode))
             + _varint((3 << 3) | 0) + _varint(int(kelvin)))
    return _packet(MOD_CAMERA_PARAMS, CMD_PARAM_SET_WB, inner)


# CMD_PARAM_SET_GENERAL_INT_PARAM = 16703, ReqSetGeneralIntParam
# { uint64 param_id = 1; int32 value = 2; }. Verified on the Dwarf 3,
# 8 Dec 2026: TELE contrast (...05) and saturation (...06) both run -100..+100,
# default 0 (saturation -100 = greyscale), echoed by CMD_NOTIFY_GENERAL_INT_PARAM
# (15264), and both survive a recording start/stop. The legacy standalone
# SET_CONTRAST/SET_SATURATION ids do not match this firmware (10019 was
# answered as 10025 SET_WB_MODE and changed the white balance).
CMD_PARAM_SET_GENERAL_INT_PARAM = 16703
PARAM_ID_TELE_CONTRAST = 0x0101000000000005
PARAM_ID_TELE_SATURATION = 0x0101000000000006
IMAGE_PARAM_MIN, IMAGE_PARAM_MAX = -100, 100


def cmd_param_set_int(param_id: int, value: int) -> bytes:
    inner = (_varint((1 << 3) | 0) + _varint(int(param_id))
             + _varint((2 << 3) | 0) + _varint(int(value) & 0xFFFFFFFFFFFFFFFF))
    return _packet(MOD_CAMERA_PARAMS, CMD_PARAM_SET_GENERAL_INT_PARAM, inner)


# ── TELE filter (IR-cut) ──────────────────────────────────────────────────────
# protocol.proto (stevejcl/dwarf_python_api, multi_V3): CMD_CAMERA_TELE_SET_IRCUT
# = 10031 / GET = 10032; camera.proto: ReqSetIrCut { int32 value = 1; };
# enum IrCut { CUT = 0; PASS = 1; }. CUT = IR-cut (daylight / VIS), PASS =
# IR passes (the astro filter). Mapping to the app's "Astro" mode inferred
# from the enum, verified by the image change on 8 Dec 2026 (see PODS log).
CMD_CAMERA_TELE_SET_IRCUT = 10031
CMD_CAMERA_TELE_GET_IRCUT = 10032
IRCUT_CUT, IRCUT_PASS = 0, 1


def cmd_set_ircut(value: int) -> bytes:
    inner = _varint((1 << 3) | 0) + _varint(int(value))
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_SET_IRCUT, inner)


def cmd_get_ircut() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_IRCUT)


def cmd_get_contrast() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_CONTRAST)

def cmd_get_wb_mode() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_WB_MODE)

def cmd_get_wb_ct() -> bytes:
    return _packet(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_WB_CT)

# ── Wide-lens settings (verified IDs — see CMD_CAMERA_WIDE_* above) ────────────
def cmd_wide_set_exp_mode(mode: int = 1) -> bytes:
    """Wide exposure mode: 0=auto, 1=manual. Mirror of the tele builder."""
    inner = _varint((1 << 3) | 0) + _varint(mode)
    return _packet(MOD_CAMERA_WIDE, CMD_CAMERA_WIDE_SET_EXP_MODE, inner)

def cmd_wide_set_exposure(index: int) -> bytes:
    """Wide exposure-table index (mirror of cmd_set_exposure)."""
    inner = _varint((1 << 3) | 0) + _varint(index)
    return _packet(MOD_CAMERA_WIDE, CMD_CAMERA_WIDE_SET_EXP, inner)

def cmd_wide_set_gain(index: int) -> bytes:
    """Wide gain-table index (mirror of cmd_set_gain)."""
    inner = _varint((1 << 3) | 0) + _varint(index)
    return _packet(MOD_CAMERA_WIDE, CMD_CAMERA_WIDE_SET_GAIN, inner)

def cmd_wide_set_wb_mode(mode: int = 1) -> bytes:
    """Wide WB mode, legacy path (WBMode enum: 0 = ColorTemperature,
    1 = SceneMode). The camera-params WB id for WIDE is not yet verified, so the
    WIDE still uses this pair; it has not been seen to drift."""
    inner = _varint((1 << 3) | 0) + _varint(mode)
    return _packet(MOD_CAMERA_WIDE, CMD_CAMERA_WIDE_SET_WB_MODE, inner)

def cmd_wide_set_wb_ct(kelvin: int) -> bytes:
    """Wide WB colour temperature, legacy path (see cmd_wide_set_wb_mode)."""
    inner = _varint((1 << 3) | 0) + _varint(int(kelvin))
    return _packet(MOD_CAMERA_WIDE, CMD_CAMERA_WIDE_SET_WB_CT, inner)

def cmd_power_down() -> bytes:
    """Shut the Dwarf down. No fields — verified against protocol.proto
    (CMD_RGB_POWER_POWER_DOWN, MOD_RGB_POWER)."""
    return _packet(MOD_RGB_POWER, CMD_RGB_POWER_POWER_DOWN)

def cmd_master_lock(lock: bool = True) -> bytes:
    """Acquire (lock=True) or release (lock=False) HOST mode.
    Must acquire before motor/focus commands will move the telescope.
    ReqsetMasterLock: field 1 = bool lock
    """
    inner = _varint((1 << 3) | 0) + _varint(1 if lock else 0)
    return _packet(MOD_SYSTEM, CMD_SYSTEM_SET_MASTERLOCK, inner)


# ──────────────────────────────────────────────────────────────────────────────
# DwarfClient — persistent WebSocket connection (asyncio, runs on its own thread)
# ──────────────────────────────────────────────────────────────────────────────

class DwarfClient:
    def __init__(self, host: str, log_q: queue.Queue):
        self.host = host
        self.log_q = log_q
        self.cmd_q: asyncio.Queue | None = None
        self.ws = None
        self.loop: asyncio.AbstractEventLoop | None = None
        self.connected = False
        self._thread = None
        self._stop = threading.Event()
        self.on_status_change = None
        self.on_telemetry = None
        self.on_cameras_open = None                 # fired after OPEN_CAMERA commands sent
        self._device_detected = threading.Event()  # set once the Dwarf replies
        self.tele_camera_open = False               # True after OPEN_CAMERA → code OK
        self._pending_pos = collections.deque()     # FIFO of motor_ids we asked GET_POSITION for
        # Handle to the top-level _connect() task, so stop() can cancel it
        # cleanly (letting the websocket close + internal keepalive task exit
        # properly) instead of yanking the loop out from under it.
        self._connect_task: "asyncio.Task | None" = None

    def _log(self, msg):
        ts = datetime.now().strftime('%H:%M:%S.%f')[:-3]
        self.log_q.put(f"[{ts}] {msg}")

    def start(self):
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        """Request a clean shutdown. Non-blocking (called from the GUI
        thread) — the background thread finishes tearing itself down on its
        own after this. Cancels the in-flight _connect() task rather than
        stopping the loop directly, so the `async with websockets.connect()`
        block gets to run its normal close sequence (which in turn cancels
        the library's internal keepalive task); without that, the loop was
        being closed with tasks still pending, which is what produced the
        'Task was destroyed but it is pending!' / 'Event loop is closed'
        warnings on exit/reconnect."""
        self._stop.set()
        loop = self.loop
        if loop and loop.is_running():
            loop.call_soon_threadsafe(self._cancel_connect_task)

    def _cancel_connect_task(self):
        """Runs on the asyncio loop thread (scheduled via
        call_soon_threadsafe). Cancelling the outer task propagates into
        whatever it's currently awaiting (including asyncio.gather(rx_task,
        tx_task)), which cancels those too — no need to track/cancel them
        separately."""
        t = self._connect_task
        if t is not None and not t.done():
            t.cancel()

    def send(self, packet: bytes, label: str = ''):
        if self.loop and self.cmd_q:
            asyncio.run_coroutine_threadsafe(
                self.cmd_q.put((packet, label)), self.loop)
        else:
            self._log("⚠ Not connected — command dropped")

    def poll_motor(self, motor_id: int):
        """Request a motor position and remember which axis it was for, so the
        reply (which doesn't echo the motor id) can be attributed correctly.
        Polls are issued one axis at a time and the device answers in order, so
        a simple FIFO queue keeps az/alt replies straight."""
        if not (self.loop and self.cmd_q):
            return
        self._pending_pos.append(motor_id)
        # guard against unbounded growth if replies stop coming
        while len(self._pending_pos) > 8:
            self._pending_pos.popleft()
        self.send(cmd_motor_get_position(motor_id), "")

    def _run(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        try:
            self._connect_task = self.loop.create_task(self._connect())
            self.loop.run_until_complete(self._connect_task)
        except asyncio.CancelledError:
            pass          # normal on stop() — the task above was cancelled
        except Exception as e:
            self._log(f"❌ Loop error: {e}")
        finally:
            # Let any leftover callbacks (e.g. finalizer chains from the
            # cancelled task) settle before closing, then drain + close.
            try:
                pending = [t for t in asyncio.all_tasks(self.loop)
                          if not t.done()]
                if pending:
                    for t in pending:
                        t.cancel()
                    self.loop.run_until_complete(
                        asyncio.gather(*pending, return_exceptions=True))
            except Exception:
                pass
            self.loop.close()

    async def _connect(self):
        url = f"ws://{self.host}:{WS_PORT}/?client_id={CLIENT_ID}"
        self.cmd_q = asyncio.Queue()
        self._log(f"🔌 Connecting → {url}")
        if self.on_status_change:
            self.on_status_change('connecting')
        try:
            async with websockets.connect(
                url, ping_interval=20, ping_timeout=10,
                close_timeout=5, max_size=2**20
            ) as ws:
                self.ws = ws
                self.connected = True
                self._log(f"✅ Connected to Dwarf 3 at {self.host}")
                if self.on_status_change:
                    self.on_status_change('connected')

                # Start the reader FIRST so device-wake / device_id detection works
                # during init (otherwise nothing reads the socket and the wait below
                # always times out, firing camera init before the device is awake).
                self._device_detected.clear()
                rx_task = asyncio.create_task(self._rx(ws))

                # ── Connection init sequence ──
                # (1) probe + wait for the device to actually wake (it stays silent
                # for the first ~3s after connect and drops commands sent too early),
                # (2) acquire HOST, (3) initialise the camera subsystem (ENTER_CAMERA),
                # (4) open the tele camera — which starts rtsp://IP:554/ch0/stream0.
                await asyncio.sleep(0.2)
                await ws.send(cmd_get_working_state())
                self._log(f"→ {pkt_name(MOD_CAMERA_TELE, CMD_CAMERA_TELE_GET_SYSTEM_WORKING_STATE)}")

                # Wait up to ~8s for the first reply so the device is awake and
                # device_id is correct before we send the camera-init commands.
                for _ in range(160):
                    if self._device_detected.is_set():
                        break
                    await asyncio.sleep(0.05)
                if self._device_detected.is_set():
                    self._log(f"ℹ device awake (device_id={_device_id}) — proceeding")
                else:
                    self._log("⚠ no device reply in 8s — proceeding anyway")

                # Acquire HOST (master) lock BEFORE opening the camera
                await ws.send(cmd_master_lock(True))
                self._log("→ SYSTEM/SET_MASTERLOCK lock=True  (acquiring HOST mode)")
                await asyncio.sleep(0.5)

                # Initialise the camera subsystem / RTSP encoder — REQUIRED before
                # OPEN_CAMERA, else the tele module stays silent and no RTSP starts.
                await ws.send(cmd_enter_camera(encode_type=1))
                self._log("→ TASK_CENTER/ENTER_CAMERA (encode_type=1, inits RTSP encoder)")
                await asyncio.sleep(0.5)

                # Open the tele camera → brings up the RTSP server. The server can
                # take ~15-20s to actually start listening on :554 after this.
                await ws.send(cmd_open_camera_tele())
                self._log(f"→ {pkt_name(MOD_CAMERA_TELE, CMD_CAMERA_TELE_OPEN_CAMERA)}  (rtsp_encode_type=1 → RTSP /ch0/stream0)")
                await asyncio.sleep(0.3)
                await ws.send(cmd_open_camera_wide())
                self._log(f"→ {pkt_name(MOD_CAMERA_WIDE, CMD_CAMERA_WIDE_OPEN_CAMERA)}")
                self._log("ℹ camera opening — RTSP /ch0/stream0 usually lists within ~15-20s")
                # Cameras are now opening — tell the GUI to start the video panes
                # (they retry until the RTSP server actually lists on :554).
                if self.on_cameras_open:
                    try: self.on_cameras_open()
                    except Exception: pass

                await asyncio.gather(rx_task, self._tx(ws))

        except ConnectionRefusedError:
            self._log(f"❌ Connection refused at {self.host}:{WS_PORT}")
        except OSError as e:
            self._log(f"❌ Network error: {e}")
        except websockets.exceptions.ConnectionClosed as e:
            self._log(f"📴 Connection closed: {e}")
        except Exception as e:
            self._log(f"❌ {type(e).__name__}: {e}")
        finally:
            self.connected = False
            self.ws = None
            if self.on_status_change:
                self.on_status_change('disconnected')

    async def _rx(self, ws):
        async for raw in ws:
            if not isinstance(raw, bytes):
                self._log(f"← TEXT: {raw[:120]}")
                continue
            try:
                pkt = decode_ws_packet(raw)
                # Auto-detect device_id from Dwarf responses (2 = Dwarf 3)
                global _device_id
                rcv_dev = pkt.get(3, 0)
                if rcv_dev in (1, 2) and rcv_dev != _device_id:
                    _device_id = rcv_dev
                    self._log(f"ℹ device_id updated → {_device_id} ({'Dwarf 3' if _device_id==2 else 'Dwarf II'})")
                if rcv_dev in (1, 2):
                    self._device_detected.set()
                mod = pkt.get(4, 0)
                cmd = pkt.get(5, 0)
                typ = pkt.get(6, 0)
                inner = pkt.get('inner', {})
                type_str = {0:'REQ',1:'RSP',2:'NTF',3:'NRSP'}.get(typ, str(typ)) if isinstance(typ, int) else str(typ)
                # Hide zero-value fields for cleaner display
                inner_clean = {k: v for k, v in inner.items()
                               if not (isinstance(v, (int, float)) and v == 0 and k != 1)}
                name = pkt_name(mod, cmd)
                # Suppress high-frequency, no-info notifications from the log so
                # they don't flood/auto-scroll it. CMD 15286 is the recording
                # elapsed-time heartbeat the Dwarf emits ~1/s while recording.
                if cmd not in QUIET_NOTIFY_CMDS:
                    self._log(f"← [{type_str}] {name}  {inner_clean}")

                # ── Telemetry callbacks ──
                if self.on_telemetry:
                    if cmd == CMD_NOTIFY_FOCUS:
                        focus_val = inner.get(1, None)
                        if focus_val is not None:
                            self.on_telemetry('focus', focus_val)
                    elif cmd == CMD_NOTIFY_ELE:
                        self.on_telemetry('battery', inner.get(1, '?'))
                    elif cmd == CMD_NOTIFY_TEMPERATURE:
                        val = inner.get(2, inner.get(1, '?'))
                        self.on_telemetry('temp', val)   # raw value — UI formats + colors it
                    elif cmd == 15264:
                        # CMD_NOTIFY_GENERAL_INT_PARAM: {1: param_id, 2: mode,
                        # 3: value}; sent on every camera-param change,
                        # including the values auto exposure/gain pick.
                        val = inner.get(3, 0)
                        if isinstance(val, int) and val >= 1 << 63:
                            val -= 1 << 64
                        self.on_telemetry('param', (inner.get(1, 0), inner.get(2, 0), val))
                    elif cmd == CMD_NOTIFY_SDCARD_INFO:
                        avail = inner.get(1, '?'); total = inner.get(2, '?')
                        self.on_telemetry('sdcard', f"{avail}/{total}GB")
                    elif cmd == CMD_NOTIFY_WS_HOST_SLAVE_MODE:
                        mode = inner.get(1, 0)
                        label = 'SLAVE ⚠' if mode == 1 else 'HOST ✅'
                        self.on_telemetry('mode', label)
                        if mode == 0:
                            self._log("✅ HOST mode confirmed — motors active")
                        else:
                            self._log("⚠ SLAVE mode — another client holds the lock")
                    elif cmd == CMD_SYSTEM_SET_MASTERLOCK:
                        code = inner.get(1, -1)
                        self._log(f"← MASTERLOCK response code={code}")
                    elif cmd == CMD_NOTIFY_STREAM_TYPE:
                        self.on_telemetry('dwarf3', True)  # Dwarf 3 identified
                        st = inner.get(1, '?')
                        st_name = {0: 'NONE', 1: 'RTSP', 2: 'JPEG/MJPEG'}.get(st, st)
                        self._log(f"ℹ stream_type = {st} ({st_name})  → stream at {rtsp_url(self.host, STREAM_TELE_PATH)}")
                    elif cmd == CMD_STEP_MOTOR_GET_POSITION:
                        motor_id = self._pending_pos.popleft() if self._pending_pos else MOTOR_ROTATION
                        pos = extract_motor_position(inner)
                        self.on_telemetry('motor_pos', (motor_id, pos, inner))

                # ── Camera-open result (code 0 = OK) — tells us if the stream started ──
                if cmd == CMD_CAMERA_TELE_OPEN_CAMERA and typ in (1, 3):
                    code = inner.get(1, -1)
                    if code == 0:
                        self.tele_camera_open = True
                        self._log(f"✅ TELE CAMERA OPEN ok — RTSP stream should now be live "
                                  f"at {rtsp_url(self.host, STREAM_TELE_PATH)}")
                    else:
                        self.tele_camera_open = False
                        self._log(f"❌ TELE CAMERA OPEN failed code={code} — stream will NOT start "
                                  f"(common causes: not HOST, or camera already held by another client)")

            except Exception as e:
                self._log(f"← [parse err] {raw.hex()[:60]}… ({e})")

    async def _tx(self, ws):
        while True:
            try:
                packet, label = await asyncio.wait_for(self.cmd_q.get(), timeout=1.0)
                await ws.send(packet)
                if label:
                    self._log(f"→ {label}")
                else:
                    pkt = decode_ws_packet(packet)
                    self._log(f"→ {pkt_name(pkt.get(4,0), pkt.get(5,0))}")
            except asyncio.TimeoutError:
                if self._stop.is_set(): break
            except Exception as e:
                self._log(f"❌ Send error: {e}"); break
