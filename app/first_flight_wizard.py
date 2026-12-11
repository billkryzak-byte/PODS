#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
first_flight_wizard.py — First-Flight Wizard (design doc v1.1, Section 4
"First-Flight Wizard — STA Mode & Finding the IP", Fig. 2).

Three steps: a welcome screen, the STA-mode walkthrough + network scanner
+ live connection checklist (Fig. 2), and a finish screen that launches
pods_main.py. Runs standalone (its own entry point) or is launched
automatically by pods_main.py on a first run with no remembered IP —
see should_run_wizard() / pods_main.main().

Network discovery itself lives in engine.discovery (headless, no
Tkinter); this module is purely the UI wrapped around it.
"""

from __future__ import annotations

import subprocess
import sys
import threading
from pathlib import Path

import tkinter as tk

import pods_theme as pt
from engine import discovery
from engine.dwarf_protocol import load_ip_history, remember_ip, save_ip_history

APP_DIR = Path(__file__).resolve().parent

# STA-mode walkthrough (design doc Section 4, left card): six numbered
# steps in plain language, phone-app path. Kept short enough to also work
# as the printed-style PDF quick card mentioned in the doc.
STA_STEPS = [
    "Open the DwarfLab app on your phone and power on the Dwarf 3.",
    "In the app, go to the Wi-Fi / connection settings.",
    "Switch the Dwarf from its own hotspot to STA (station) mode.",
    "Select your home Wi-Fi network from the list it finds.",
    "Enter your Wi-Fi password when the app asks for it.",
    "Wait for the app to confirm the Dwarf has joined your network.",
]


class WizardApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PODS — First-Flight Wizard")
        self.root.configure(bg=pt.BG)
        self.root.geometry("1040x720")
        self._selected_ip = tk.StringVar(value="")
        self._final_ip = ""
        self._container = tk.Frame(root, bg=pt.BG)
        self._container.pack(fill='both', expand=True)
        self._show_step(0)

    def _clear(self) -> None:
        for w in self._container.winfo_children():
            w.destroy()

    def _show_step(self, n: int) -> None:
        self._clear()
        if n == 0:
            self._build_welcome()
        elif n == 1:
            self._build_scan_step()
        else:
            self._build_finish_step()

    # ------------------------------------------------------------------
    # Step 0 — welcome
    # ------------------------------------------------------------------
    def _build_welcome(self) -> None:
        f = self._container
        tk.Label(f, text="PODS", font=('Consolas', 32, 'bold'), fg=pt.CYAN,
                bg=pt.BG).pack(pady=(90, 10))
        tk.Label(f, text="ProPixel Optical Detection System", font=pt.FT,
                fg=pt.TXT, bg=pt.BG).pack(pady=(0, 30))
        tk.Label(f, text='"Point it at the sky. Press Start.\n'
                        'We\'ll tell you what we saw."',
                font=pt.F_MISSION, fg=pt.TXTBR, bg=pt.BG, justify='center').pack(pady=(0, 50))
        tk.Button(f, text="GET STARTED →", font=pt.F_ACTION, bg=pt.GREEN, fg='black',
                 relief='flat', bd=0, padx=24, pady=14, cursor='hand2',
                 command=lambda: self._show_step(1)).pack()

    # ------------------------------------------------------------------
    # Step 1 — STA-mode walkthrough (left) + scan/connect/checklist (right)
    # ------------------------------------------------------------------
    def _build_scan_step(self) -> None:
        f = self._container
        f.columnconfigure(0, weight=1)
        f.columnconfigure(1, weight=1)
        f.rowconfigure(0, weight=1)

        left = tk.Frame(f, bg=pt.PANEL, highlightthickness=1,
                        highlightbackground=pt.CARD_BORDER)
        left.grid(row=0, column=0, sticky='nsew', padx=(20, 10), pady=20)
        tk.Label(left, text="STEP 2 OF 3 — PUT THE DWARF 3 ON YOUR NETWORK",
                 font=pt.FM, fg=pt.CYAN, bg=pt.PANEL, anchor='w',
                 wraplength=380, justify='left').pack(fill='x', padx=16, pady=(16, 10))
        for i, step in enumerate(STA_STEPS, 1):
            row = tk.Frame(left, bg=pt.PANEL); row.pack(fill='x', padx=16, pady=4)
            tk.Label(row, text=f"{i}.", font=pt.FSB, fg=pt.CYAN, bg=pt.PANEL,
                     width=2, anchor='n').pack(side='left')
            tk.Label(row, text=step, font=pt.FL, fg=pt.TXTBR, bg=pt.PANEL, anchor='w',
                     wraplength=340, justify='left').pack(side='left', fill='x', expand=True)

        tip = tk.Frame(left, bg='#3f2d0a', highlightthickness=1, highlightbackground=pt.AMBER)
        tip.pack(fill='x', padx=16, pady=(16, 16))
        tk.Label(tip, text="⚠ TWO THINGS THAT TRIP EVERYONE", font=pt.FSB, fg=pt.AMBER,
                 bg='#3f2d0a', anchor='w').pack(fill='x', padx=10, pady=(8, 2))
        tk.Label(tip,
                text="• Your home Wi-Fi must be 2.4 GHz — the Dwarf can't join a "
                     "5 GHz-only network.\n"
                     "• If joining fails, reset the Dwarf's Wi-Fi in the app "
                     "(Settings → Wi-Fi → Reset) and retry from step 3.",
                font=pt.FL, fg=pt.TXTBR, bg='#3f2d0a', anchor='w', justify='left',
                wraplength=340).pack(fill='x', padx=10, pady=(0, 10))

        right = tk.Frame(f, bg=pt.PANEL, highlightthickness=1,
                         highlightbackground=pt.CARD_BORDER)
        right.grid(row=0, column=1, sticky='nsew', padx=(10, 20), pady=20)
        tk.Label(right, text="FINDING THE DWARF 3", font=pt.FM, fg=pt.CYAN,
                 bg=pt.PANEL, anchor='w').pack(fill='x', padx=16, pady=(16, 10))

        self._scan_status = tk.StringVar(value="")
        self._scan_btn = tk.Button(
            right, text="🔍 SCAN MY NETWORK", font=pt.F_ACTION, bg=pt.CYAN, fg='black',
            relief='flat', bd=0, padx=10, pady=10, cursor='hand2', command=self._start_scan)
        self._scan_btn.pack(fill='x', padx=16, pady=(0, 6))
        tk.Label(right, textvariable=self._scan_status, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                 anchor='w', wraplength=360, justify='left').pack(fill='x', padx=16)

        self._results_frame = tk.Frame(right, bg=pt.PANEL)
        self._results_frame.pack(fill='x', padx=16, pady=(8, 4))

        tk.Label(right,
                text="Manual fallback: DwarfLab app → Wi-Fi page, or your router's "
                     "device list (look for \"DWARF…\"), or type the IP directly.",
                font=pt.FS, fg='#475569', bg=pt.PANEL, anchor='w', wraplength=360,
                justify='left').pack(fill='x', padx=16, pady=(6, 4))
        manual = tk.Frame(right, bg=pt.PANEL); manual.pack(fill='x', padx=16, pady=(0, 10))
        tk.Label(manual, text="IP", font=pt.FS, fg=pt.TXT, bg=pt.PANEL).pack(side='left')
        entry = tk.Entry(manual, textvariable=self._selected_ip, font=pt.FL, width=16,
                         bg=pt.BTNBG, fg=pt.TXTBR, insertbackground=pt.TXTBR,
                         relief='flat', bd=3)
        entry.pack(side='left', padx=6, fill='x', expand=True)

        tk.Label(right, text="CONNECTION CHECKLIST", font=pt.FSB, fg=pt.TXT, bg=pt.PANEL,
                 anchor='w').pack(fill='x', padx=16, pady=(8, 2))
        self._checklist_rows = {}
        checklist_frame = tk.Frame(right, bg=pt.PANEL)
        checklist_frame.pack(fill='x', padx=16, pady=(0, 10))
        for key, label in [("same_network", "Same network"), ("ping", "Ping"),
                           ("ws_control", "WebSocket control")]:
            row = tk.Frame(checklist_frame, bg=pt.PANEL); row.pack(fill='x', pady=2)
            dot = tk.Label(row, text="○", font=pt.FSB, fg='#475569', bg=pt.PANEL, width=2)
            dot.pack(side='left')
            tk.Label(row, text=label, font=pt.FS, fg=pt.TXT, bg=pt.PANEL,
                    width=17, anchor='w').pack(side='left')
            detail = tk.Label(row, text="", font=pt.FS, fg='#475569', bg=pt.PANEL,
                              anchor='w', wraplength=200, justify='left')
            detail.pack(side='left', fill='x', expand=True)
            self._checklist_rows[key] = (dot, detail)

        self._connect_btn = tk.Button(
            right, text="CONNECT →", font=pt.F_ACTION, bg=pt.GREEN, fg='black',
            relief='flat', bd=0, padx=10, pady=10, cursor='hand2',
            state='disabled', command=self._do_connect)
        self._connect_btn.pack(fill='x', padx=16, pady=(6, 16))
        self._selected_ip.trace_add('write', self._pm_on_ip_changed)

    def _pm_on_ip_changed(self, *_args) -> None:
        self._connect_btn.configure(
            state=('normal' if self._selected_ip.get().strip() else 'disabled'))

    def _start_scan(self) -> None:
        self._scan_btn.configure(state='disabled', text="SCANNING…")
        self._scan_status.set("sweeping your network for the scope's control port…")
        for w in self._results_frame.winfo_children():
            w.destroy()
        threading.Thread(target=self._scan_worker, daemon=True).start()

    def _scan_worker(self) -> None:
        def progress(done, total):
            self.root.after(0, self._scan_status.set,
                            f"checked {done}/{total} addresses…")
        found = discovery.scan_subnet(progress_cb=progress)
        self.root.after(0, self._scan_done, found)

    def _scan_done(self, found: list) -> None:
        self._scan_btn.configure(state='normal', text="🔍 SCAN MY NETWORK")
        if not found:
            self._scan_status.set(
                "no scope found automatically — try the manual fallback below.")
            return
        self._scan_status.set(f"found {len(found)} candidate(s):")
        for ip in found:
            row = tk.Frame(self._results_frame, bg='#052e1a', highlightthickness=1,
                          highlightbackground=pt.GREEN)
            row.pack(fill='x', pady=2)
            tk.Label(row, text=f"✅ FOUND  {ip}", font=pt.FSB, fg=pt.GREEN, bg='#052e1a',
                    anchor='w').pack(side='left', padx=8, pady=6)
            tk.Button(row, text="CONNECT", font=pt.FSB, bg=pt.GREEN, fg='black',
                     relief='flat', bd=0, padx=8, cursor='hand2',
                     command=lambda ip=ip: self._select_and_connect(ip)).pack(
                side='right', padx=8)

    def _select_and_connect(self, ip: str) -> None:
        self._selected_ip.set(ip)
        self._do_connect()

    def _do_connect(self) -> None:
        ip = self._selected_ip.get().strip()
        if not ip:
            return
        self._connect_btn.configure(state='disabled', text="CHECKING…")
        threading.Thread(target=self._checklist_worker, args=(ip,), daemon=True).start()

    def _checklist_worker(self, ip: str) -> None:
        r = discovery.run_checklist(ip, check_rtsp=False)
        self.root.after(0, self._apply_checklist, r, ip)

    def _apply_checklist(self, r: "discovery.ChecklistResult", ip: str) -> None:
        for key in ("same_network", "ping", "ws_control"):
            ok, detail = getattr(r, key)
            dot, det_lbl = self._checklist_rows[key]
            dot.configure(text=("✅" if ok else "❌"), fg=(pt.GREEN if ok else pt.RED))
            det_lbl.configure(text=detail)
        self._connect_btn.configure(state='normal', text="CONNECT →")
        if r.all_core_ok():
            history = remember_ip(load_ip_history(), ip)
            save_ip_history(history)
            self._final_ip = ip
            self._show_step(2)
        else:
            self._scan_status.set(
                "checklist found a problem above — fix it and try CONNECT again.")

    # ------------------------------------------------------------------
    # Step 2 — finish
    # ------------------------------------------------------------------
    def _build_finish_step(self) -> None:
        f = self._container
        tk.Label(f, text="✅", font=('Consolas', 48), fg=pt.GREEN, bg=pt.BG).pack(pady=(110, 10))
        tk.Label(f, text=f"Connected to {self._final_ip}", font=pt.F_MISSION,
                fg=pt.TXTBR, bg=pt.BG).pack(pady=(0, 10))
        tk.Label(f,
                text="RTSP video and the rest of the checklist finish inside PODS\n"
                     "itself once the camera opens (about 15-20 seconds after connect).",
                font=pt.FL, fg=pt.TXT, bg=pt.BG, justify='center').pack(pady=(0, 40))
        tk.Button(f, text="LAUNCH PODS →", font=pt.F_ACTION, bg=pt.GREEN, fg='black',
                 relief='flat', bd=0, padx=24, pady=14, cursor='hand2',
                 command=self._launch_pods).pack()

    def _launch_pods(self) -> None:
        script = APP_DIR / "pods_main.py"
        try:
            subprocess.Popen([sys.executable, str(script)], cwd=str(APP_DIR))
        except Exception:
            pass
        self.root.destroy()


def should_run_wizard() -> bool:
    """True when no IP has ever been successfully remembered — i.e. this
    looks like a first launch (design doc: 'night two skips the wizard
    entirely: PODS auto-reconnects on launch')."""
    return not load_ip_history()


def main() -> None:
    root = tk.Tk()
    WizardApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
