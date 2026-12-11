#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pods_launch.py — PODS Main's actual entry point (PODS Main.bat runs this,
not pods_main.py directly).

pods_main.py imports do.py at module level, which in turn imports PODS.py
(torch, CUDA init, the detection model) — several seconds on a real
machine, during which the double-clicked shortcut showed nothing at all,
so people kept re-clicking it, launching multiple instances. This shows a
splash immediately (only tkinter loaded so far), then does those same
heavy imports itself with the splash already on screen and a status line
tracking progress, before finally starting the real app.

Deliberately not importing pods_theme for styling — pods_theme imports
dcnt, which is exactly the slow-loading module this script exists to show
progress during (same reasoning install_gui.py's docstring gives for
inlining its own palette copy instead of importing pods_theme).
"""

from __future__ import annotations

import threading
import tkinter as tk
from tkinter import messagebox

BG = '#0a0e1a'
CARD_BORDER = '#1f2937'
CYAN = '#22d3ee'
TXT = '#94a3b8'
TXTBR = '#e2e8f0'


def main() -> None:
    splash = tk.Tk()
    splash.title("PODS")
    splash.overrideredirect(True)
    splash.configure(bg=BG)
    w, h = 420, 220
    sw, sh = splash.winfo_screenwidth(), splash.winfo_screenheight()
    splash.geometry(f"{w}x{h}+{(sw - w) // 2}+{(sh - h) // 2}")
    splash.attributes('-topmost', True)

    card = tk.Frame(splash, bg=BG, highlightthickness=1, highlightbackground=CARD_BORDER)
    card.pack(fill='both', expand=True)
    tk.Label(card, text="PODS", font=('Consolas', 28, 'bold'), fg=CYAN, bg=BG).pack(pady=(40, 4))
    tk.Label(card, text="ProPixel Optical Detection System", font=('Consolas', 11),
             fg=TXTBR, bg=BG).pack()
    status_var = tk.StringVar(value="Starting…")
    tk.Label(card, textvariable=status_var, font=('Consolas', 10), fg=TXT, bg=BG).pack(pady=(24, 8))

    from tkinter import ttk
    style = ttk.Style(splash)
    try:
        style.theme_use('default')
    except Exception:
        pass
    style.configure("Splash.Horizontal.TProgressbar", troughcolor=CARD_BORDER,
                    background=CYAN, bordercolor=BG, lightcolor=CYAN, darkcolor=CYAN)
    bar = ttk.Progressbar(card, mode='indeterminate', length=300,
                          style="Splash.Horizontal.TProgressbar")
    bar.pack(pady=(0, 30))
    bar.start(12)

    def step(text: str) -> None:
        status_var.set(text)

    # The heavy imports below are synchronous, blocking Python calls — there
    # is no way to interleave them with GUI updates on the same thread, so
    # calling splash.update() once per step (the original approach) only
    # pumped the event loop right before each import, then froze the
    # "indeterminate" bar's animation for the entire duration of that import
    # (several seconds for `do`, which pulls in torch/CUDA). Running the
    # imports on a worker thread and keeping splash.mainloop() genuinely
    # running lets Tk's own after()-driven progressbar animation keep ticking
    # the whole time.
    result: dict = {}

    def worker() -> None:
        try:
            splash.after(0, step, "Loading video engine…")
            import cv2  # noqa: F401
            splash.after(0, step, "Loading control UI…")
            import dcnt  # noqa: F401
            splash.after(0, step, "Loading detection engine (GPU/PyTorch)…")
            import do  # noqa: F401  — the slow one: pulls in PODS.py -> torch
            splash.after(0, step, "Starting PODS Main…")
            import pods_main
            result["pods_main"] = pods_main
        except Exception as e:
            result["error"] = e
        splash.after(0, finish)

    def finish() -> None:
        bar.stop()
        splash.destroy()
        if "error" in result:
            messagebox.showerror("PODS", f"PODS failed to start:\n\n{result['error']}")
            return
        result["pods_main"].main()

    threading.Thread(target=worker, daemon=True).start()
    splash.mainloop()


if __name__ == "__main__":
    main()
