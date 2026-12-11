#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
engine.discovery — network discovery for the Dwarf 3 (design doc v1.1,
Section 4 "First-Flight Wizard — STA Mode & Finding the IP").

Headless and GUI-free: local-subnet detection, a concurrent port sweep to
find scope candidates, and the individual connection-checklist probes
(same-network heuristic, ping, WebSocket control port, RTSP). The wizard
UI (first_flight_wizard.py) calls these directly; nothing here imports
Tkinter, so it's usable from a CLI or test harness too.

MAC/ARP lookup is included for the operator's information only — the
Dwarf's vendor OUI isn't confirmed anywhere in this codebase or the
design doc, so it is never used as a pass/fail signal, only displayed as
a hint. The real "is this actually a Dwarf" confirmation is the
WebSocket control port responding, and ultimately a live protocol
handshake (engine.dwarf_protocol.DwarfClient) once the operator connects.
"""

from __future__ import annotations

import ipaddress
import socket
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Callable, Optional

from engine.dwarf_protocol import RTSP_PORT, WS_PORT

CONNECT_TIMEOUT = 0.35     # per-host port-probe timeout during a subnet sweep
CHECKLIST_TIMEOUT = 2.0    # per-host timeout for a single deliberate probe
PING_TIMEOUT_MS = 800


def local_ipv4() -> Optional[str]:
    """Best-effort local IPv4 address of the NIC that would route to the
    LAN/internet. A UDP 'connect' only picks a route and never actually
    transmits a packet, so this doesn't touch the network."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
    except OSError:
        return None


def same_subnet(ip_a: str, ip_b: str, prefix: int = 24) -> bool:
    try:
        return (ipaddress.ip_network(f"{ip_a}/{prefix}", strict=False)
                == ipaddress.ip_network(f"{ip_b}/{prefix}", strict=False))
    except ValueError:
        return False


def _tcp_open(ip: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout):
            return True
    except OSError:
        return False


def scan_subnet(prefix: int = 24, ws_port: int = WS_PORT,
                progress_cb: "Optional[Callable[[int, int], None]]" = None,
                max_workers: int = 64) -> list[str]:
    """Sweep the local /prefix subnet for hosts with the Dwarf's WebSocket
    control port open. Returns candidate IPs — none of them guaranteed to
    actually be a Dwarf yet (a stray host could share the port by
    coincidence); run_checklist()/a real connect is the confirmation."""
    me = local_ipv4()
    if not me:
        return []
    net = ipaddress.ip_network(f"{me}/{prefix}", strict=False)
    hosts = [str(h) for h in net.hosts() if str(h) != me]
    found: list[str] = []
    done = 0
    with ThreadPoolExecutor(max_workers=max_workers) as ex:
        futures = {ex.submit(_tcp_open, ip, ws_port, CONNECT_TIMEOUT): ip for ip in hosts}
        for fut in as_completed(futures):
            done += 1
            ip = futures[fut]
            try:
                if fut.result():
                    found.append(ip)
            except Exception:
                pass
            if progress_cb:
                try:
                    progress_cb(done, len(hosts))
                except Exception:
                    pass
    return found


def ping(ip: str, timeout_ms: int = PING_TIMEOUT_MS) -> bool:
    """One ICMP echo via the system ping command — no raw-socket admin
    rights needed, works the same on a locked-down operator machine."""
    if sys.platform == "win32":
        cmd = ["ping", "-n", "1", "-w", str(timeout_ms), ip]
    else:
        cmd = ["ping", "-c", "1", "-W", str(max(1, timeout_ms // 1000)), ip]
    try:
        r = subprocess.run(cmd, capture_output=True,
                           timeout=(timeout_ms / 1000.0) + 2)
        return r.returncode == 0
    except Exception:
        return False


def arp_mac(ip: str) -> Optional[str]:
    """Best-effort MAC lookup from the OS ARP table. Informational only —
    see module docstring."""
    try:
        if sys.platform == "win32":
            out = subprocess.run(["arp", "-a", ip], capture_output=True,
                                 text=True, timeout=3).stdout
            for line in out.splitlines():
                parts = line.split()
                if len(parts) >= 2 and parts[0] == ip:
                    return parts[1]
        else:
            out = subprocess.run(["arp", "-n", ip], capture_output=True,
                                 text=True, timeout=3).stdout
            for line in out.splitlines():
                if ip in line:
                    for tok in line.split():
                        if tok.count(":") == 5:
                            return tok
    except Exception:
        pass
    return None


@dataclass
class ChecklistResult:
    same_network: "tuple[bool, str]" = (False, "not checked")
    ping: "tuple[bool, str]" = (False, "not checked")
    ws_control: "tuple[bool, str]" = (False, "not checked")
    rtsp: "tuple[bool, str]" = (False, "not checked")

    def all_core_ok(self) -> bool:
        """same-network + ping + WebSocket control — the three checks that
        matter before actually connecting. RTSP is excluded: it only comes
        up after a live connection opens the camera."""
        return self.same_network[0] and self.ping[0] and self.ws_control[0]


def run_checklist(ip: str, check_rtsp: bool = False) -> ChecklistResult:
    """Run the connection checklist (design doc Section 4) against `ip`.
    RTSP is skipped by default — the Dwarf only serves RTSP once a camera
    is OPEN, which requires a live DwarfClient session, so the wizard
    re-runs this with check_rtsp=True after a real connect succeeds."""
    r = ChecklistResult()
    me = local_ipv4()
    if me and same_subnet(me, ip):
        r.same_network = (True, "same network as this PC")
    else:
        r.same_network = (False, "different subnet — check you're on the same "
                                 "Wi-Fi as the scope (2.4 GHz, not a guest network)")

    ok = ping(ip)
    r.ping = (ok, "responds to ping" if ok
             else "no ping reply — check the IP and that the scope is powered on")

    ok = _tcp_open(ip, WS_PORT, CHECKLIST_TIMEOUT)
    r.ws_control = (ok, f"control port {WS_PORT} open" if ok
                   else f"control port {WS_PORT} closed — wrong IP, or the "
                        f"scope isn't in STA mode yet")

    if check_rtsp:
        ok = _tcp_open(ip, RTSP_PORT, CHECKLIST_TIMEOUT)
        r.rtsp = (ok, "RTSP port open" if ok
                 else "RTSP not up yet — camera may still be opening "
                      "(~15-20s after connect)")

    return r
