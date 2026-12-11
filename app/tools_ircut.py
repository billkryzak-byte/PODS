#!/usr/bin/env python3
"""Read (and optionally set) the Dwarf 3 TELE IR-cut filter over a second,
separate WebSocket client — so it works alongside a running PODS.

    python tools_ircut.py            # GET only (read-only)
    python tools_ircut.py --set 1    # SET IRCUT value=1, then GET again

Protocol (stevejcl/dwarf_python_api multi_V3 protocol.proto / camera.proto):
  CMD_CAMERA_TELE_SET_IRCUT = 10031, ReqSetIrCut { int32 value = 1 }
  CMD_CAMERA_TELE_GET_IRCUT = 10032
  enum IrCut { CUT = 0; PASS = 1; }
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

import websockets

sys.path.insert(0, str(Path(__file__).resolve().parent))
from engine import dwarf_protocol as dp  # noqa: E402

CID = "0000DAF2-0000-1000-8000-00805F9B34FC"     # differs from PODS's client id


def pkt(module, cmd, inner=b""):
    p = dp._f_u32(1, 1) + dp._f_u32(2, 20) + dp._f_u32(3, 2) + dp._f_u32(4, module)
    p += dp._f_u32(5, cmd) + dp._f_u32(6, 0)
    if inner:
        p += dp._f_bytes(7, inner)
    return p + dp._f_str(8, CID)


async def main(host, set_val):
    url = f"ws://{host}:{dp.WS_PORT}/?client_id={CID}"
    async with websockets.connect(url, ping_interval=None, max_size=2 ** 20) as ws:
        async def listen(seconds, want=None):
            end = asyncio.get_event_loop().time() + seconds
            while True:
                left = end - asyncio.get_event_loop().time()
                if left <= 0:
                    return
                try:
                    m = await asyncio.wait_for(ws.recv(), left)
                except asyncio.TimeoutError:
                    return
                if isinstance(m, str):
                    continue
                d = dp.decode_ws_packet(m)
                cmd = d.get(5)
                if want is None or cmd in want:
                    print(f"  <- module {d.get(4)} cmd {cmd} type {d.get(6)} inner {d.get('inner')}")

        await asyncio.sleep(1.0)
        print("GET_IRCUT ->")
        await ws.send(pkt(1, 10032))
        await listen(3.0, want={10032, 15213, 15217, 15267, 15269})
        if set_val is not None:
            print(f"SET_IRCUT value={set_val} ->")
            await ws.send(pkt(1, 10031, dp._varint((1 << 3) | 0) + dp._varint(set_val)))
            await listen(4.0, want={10031, 10032, 15213, 15217, 15267, 15269})
            print("GET_IRCUT ->")
            await ws.send(pkt(1, 10032))
            await listen(3.0, want={10032})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.51.140")
    ap.add_argument("--set", type=int, choices=(0, 1), default=None)
    a = ap.parse_args()
    asyncio.run(main(a.host, a.set))
