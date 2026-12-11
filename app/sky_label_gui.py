#!/usr/bin/env python3
# -*- coding: utf-8 -*-
r"""
sky_label_gui.py  —  Sky Object Labeling Workbench (GUI)
========================================================

A comprehensive, dark/low-luminance tkinter front-end for the human-in-the-loop
labeling loop in sky_label.py. It gives you everything needed to build the
visual object database fast:

  * Paginated thumbnail GALLERY of every detected object, multi-select.
  * FILTERS: route (unknown / verify / auto / labeled), mode (DAY/NIGHT),
    AI label, cluster, labeled-state, and a name search — default view is
    "unknowns only" so you land on exactly what needs attention.
  * DETAIL panel with a real CLIP PLAYER (play/scrub the actual video so you can
    see the motion), view toggle (Play / Montage / Peak / Difference), the full
    kinematic/photometric feature table, and the AI probability bar chart.
  * One-key LABELING (taxonomy hotkeys), batch-label the whole selection, or
    batch-label an entire cluster at once.
  * REVIEW / CORRECT: AI-labeled objects show their prediction + confidence;
    pressing the right label records a correction (up-weighted 3x in training).
  * Background SCAN / CLASSIFY / CLUSTER / TRAIN with a live progress bar.

Run:
    python sky_label_gui.py
    python sky_label_gui.py --db skydb\sky_objects.sqlite3 --clips E:\ONS_out\sess1

Requires: sky_label.py (same folder), opencv-python, numpy, scikit-learn, Pillow.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import traceback
from pathlib import Path
from typing import Dict, List, Optional, Set

import numpy as np

import tkinter as tk
from tkinter import ttk, filedialog, simpledialog, messagebox

try:
    from PIL import Image, ImageTk
except Exception as e:  # pragma: no cover
    raise SystemExit("Pillow is required:  pip install pillow") from e

try:
    import cv2
except Exception as e:  # pragma: no cover
    raise SystemExit("OpenCV is required:  pip install opencv-python") from e

# Backend (DB, feature extraction, model, pipeline ops)
import sky_label as core


# ---------------------------------------------------------------------------
# Theme  (low-luminance, night-vision friendly)
# ---------------------------------------------------------------------------
BG      = "#0a0c10"   # window background
PANEL   = "#11151c"   # panels
PANEL2  = "#161b24"   # raised tiles
FG      = "#9fb4c8"   # primary text
DIM     = "#5b6b7c"   # secondary text
EDGE    = "#243040"   # borders
ACCENT  = "#c23b3b"   # selection / bars (muted red preserves dark adaptation)
OK      = "#3ad26a"   # human-labeled
WARN    = "#d2a13a"   # verify
UNK     = "#7a6bd2"   # unknown
MONO    = ("Consolas", 10)
MONO_S  = ("Consolas", 9)
MONO_B  = ("Consolas", 11, "bold")

ROUTE_COLOR = {"unknown": UNK, "verify": WARN, "auto": DIM, "human": OK}

TILE_W = 232
PAGE_SIZE = 48
PLAYER_W = 384
PLAYER_H = 384


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def load_photo(path: Optional[str], box: tuple[int, int]) -> Optional[ImageTk.PhotoImage]:
    if not path or not Path(path).exists():
        return None
    try:
        img = Image.open(path)
        img.thumbnail(box, Image.LANCZOS)
        return ImageTk.PhotoImage(img)
    except Exception:
        return None


def cv2_to_pil(frame_bgr: np.ndarray, box: tuple[int, int]) -> Image.Image:
    """Decode a BGR frame to a letterboxed RGB PIL image of EXACTLY `box` size.

    Frames are kept as plain PIL images (heap RAM only). They are NOT turned
    into ImageTk.PhotoImage here: every PhotoImage consumes a Windows GDI
    bitmap handle, and Windows kills the process ("Fail to allocate bitmap")
    at the 10,000-GDI-object limit. The player instead blits these PIL frames
    into one single reusable PhotoImage (see _show_frame)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    img = Image.fromarray(rgb)
    img.thumbnail(box, Image.LANCZOS)
    canvas = Image.new("RGB", box, (0, 0, 0))
    canvas.paste(img, ((box[0] - img.width) // 2, (box[1] - img.height) // 2))
    return canvas


# ===========================================================================
# Main application
# ===========================================================================

class App(tk.Tk):
    def __init__(self, db_path: Path, model_dir: Path, clips_dir: Optional[Path]):
        super().__init__()
        self.title("Sky Object Labeling Workbench")
        self.configure(bg=BG)
        self.geometry("1480x920")
        self.minsize(1180, 760)

        self.db = core.DB(db_path)
        core.apply_config(self.db)
        self.model_dir = model_dir
        self.clips_dir = clips_dir
        self.run_id = self.db.latest_cluster_run()

        # view state
        self.filtered: List = []
        self.page = 0
        self.page_size = PAGE_SIZE
        self.selected: Set[int] = set()
        self.current_id: Optional[int] = None
        self.anchor_idx: Optional[int] = None
        self._busy = False

        # caches
        self._tile_refs: Dict[int, ImageTk.PhotoImage] = {}
        # clip frames cached as PIL images (RAM only — no GDI handles)
        self._frames: Dict[str, List[Image.Image]] = {}
        self._frames_cap = 8                 # max clips kept decoded in RAM
        self._decode_status: Dict[str, str] = {}   # clip_path -> "ok"/"missing"/"unreadable"
        # ONE reusable PhotoImage for the player; frames are paste()d into it
        self._player_ph: Optional[ImageTk.PhotoImage] = None
        self._player_item: Optional[int] = None
        self._play_job: Optional[str] = None
        self._play_idx = 0
        self._playing = False
        self.hotmap: Dict[str, str] = {}
        self._job_queue: queue.Queue = queue.Queue()

        self._setup_style()
        self._build()
        self.refresh_all()
        self._check_deps()
        self.bind("<Key>", self._on_key)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _check_deps(self) -> None:
        """Warn at launch about missing optional libraries (and what they buy),
        so the user isn't surprised at train time."""
        missing = []
        if not core._HAVE_SKLEARN and not core._HAVE_LGBM:
            missing.append("scikit-learn — GBM classifier + clustering "
                           "(running degraded numpy k-NN / k-means fallback)")
        if not core._HAVE_LGBM and core._HAVE_SKLEARN:
            pass  # sklearn HGB is a fine default; lightgbm is only a nice-to-have
        if not core._HAVE_HDBSCAN:
            missing.append("hdbscan — density clustering (using k-means instead) [optional]")
        if not core._HAVE_TORCH:
            missing.append("torch + transformers — DINOv3 appearance features "
                           "(Tier-2, optional)")
        critical = not core._HAVE_SKLEARN and not core._HAVE_LGBM
        if critical:
            self.status.config(text="DEGRADED: scikit-learn not installed — "
                                    "run  pip install scikit-learn")
            messagebox.showwarning(
                "Optional libraries missing",
                "Missing libraries:\n\n  • " + "\n  • ".join(missing) +
                "\n\nThe workbench still runs, but for the real GBM classifier "
                "and proper clustering, install scikit-learn:\n\n"
                "    pip install scikit-learn\n\n"
                "(optional: pip install lightgbm hdbscan)",
                parent=self)

    # ------------------------------------------------------------------ style
    def _setup_style(self) -> None:
        st = ttk.Style(self)
        try:
            st.theme_use("clam")
        except Exception:
            pass
        st.configure(".", background=BG, foreground=FG, font=MONO)
        st.configure("TFrame", background=BG)
        st.configure("Panel.TFrame", background=PANEL)
        st.configure("Tile.TFrame", background=PANEL2)
        st.configure("TLabel", background=BG, foreground=FG, font=MONO)
        st.configure("Panel.TLabel", background=PANEL, foreground=FG, font=MONO)
        st.configure("Dim.TLabel", background=PANEL, foreground=DIM, font=MONO_S)
        st.configure("Head.TLabel", background=PANEL, foreground=FG, font=MONO_B)
        st.configure("Tile.TLabel", background=PANEL2, foreground=FG, font=MONO_S)
        st.configure("TButton", background=PANEL2, foreground=FG, font=MONO,
                     borderwidth=1, focuscolor=EDGE)
        st.map("TButton", background=[("active", EDGE)])
        st.configure("Accent.TButton", background=ACCENT, foreground="#fff")
        st.map("Accent.TButton", background=[("active", "#d85050")])
        st.configure("TCombobox", fieldbackground=PANEL2, background=PANEL2,
                     foreground=FG, arrowcolor=FG)
        st.configure("TEntry", fieldbackground=PANEL2, foreground=FG)
        st.configure("Horizontal.TProgressbar", background=ACCENT, troughcolor=PANEL2)
        st.configure("Treeview", background=PANEL2, fieldbackground=PANEL2,
                     foreground=FG, font=MONO_S, borderwidth=0, rowheight=20)
        st.configure("Treeview.Heading", background=PANEL, foreground=DIM, font=MONO_S)
        st.map("Treeview", background=[("selected", EDGE)])

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        self._build_toolbar()
        mid = ttk.Frame(self, style="TFrame")
        mid.pack(fill="both", expand=True)
        self._build_left(mid)
        self._build_gallery(mid)
        self._build_detail(mid)
        self._build_statusbar()

    def _build_toolbar(self) -> None:
        bar = ttk.Frame(self, style="Panel.TFrame")
        bar.pack(fill="x")
        ttk.Label(bar, text="  SKY OBJECT LABELING WORKBENCH", style="Head.TLabel"
                  ).pack(side="left", padx=6, pady=8)
        for txt, cmd in [("Open & Scan…", self.act_scan), ("Classify", self.act_classify),
                         ("Re-cluster", self.act_cluster), ("Train", self.act_train),
                         ("Ingest…", self.act_ingest), ("Export Model…", self.act_export_model),
                         ("Auto-trim…", self.act_auto_trim_all),
                         ("Reprocess", self.act_reprocess), ("Datablock…", self.open_mask_dialog),
                         ("Cleanup…", self.act_cleanup),
                         ("Export…", self.act_export)]:
            ttk.Button(bar, text=txt, command=cmd, width=12).pack(side="left", padx=2, pady=6)
        self.model_lbl = ttk.Label(bar, text="", style="Dim.TLabel")
        self.model_lbl.pack(side="right", padx=10)
        self.progress = ttk.Progressbar(bar, length=200, mode="determinate",
                                        style="Horizontal.TProgressbar")
        self.progress.pack(side="right", padx=8, pady=6)

    def _build_left(self, parent) -> None:
        left = ttk.Frame(parent, style="Panel.TFrame", width=232)
        left.pack(side="left", fill="y")
        left.pack_propagate(False)

        ttk.Label(left, text="FILTERS", style="Head.TLabel").pack(anchor="w", padx=12, pady=(10, 2))
        self.f_route = self._combo(left, "Route", ["unknown", "verify", "auto", "labeled", "all"], "unknown")
        self.f_mode  = self._combo(left, "Mode",  ["all", "NIGHT", "DAY", "UNKNOWN"], "all")
        self.f_label = self._combo(left, "AI label", ["all"], "all")
        self.f_clust = self._combo(left, "Cluster", ["all"], "all")
        self.f_state = self._combo(left, "State", ["all", "unlabeled", "human", "corrected"], "unlabeled")

        srow = ttk.Frame(left, style="Panel.TFrame"); srow.pack(fill="x", padx=12, pady=(2, 6))
        ttk.Label(srow, text="search", style="Dim.TLabel").pack(side="left")
        self.f_search = ttk.Entry(srow, width=14)
        self.f_search.pack(side="left", padx=4)
        self.f_search.bind("<Return>", lambda e: self.apply_filters())
        ttk.Button(left, text="Apply filters", command=self.apply_filters).pack(fill="x", padx=12, pady=2)

        ttk.Separator(left).pack(fill="x", padx=12, pady=8)
        ttk.Label(left, text="LABELS  (press key)", style="Head.TLabel").pack(anchor="w", padx=12)
        self.tax_box = ttk.Frame(left, style="Panel.TFrame")
        self.tax_box.pack(fill="x", padx=8, pady=4)
        brow = ttk.Frame(left, style="Panel.TFrame"); brow.pack(fill="x", padx=12, pady=2)
        ttk.Button(brow, text="+ class", command=self.act_add_class, width=8).pack(side="left")
        ttk.Button(brow, text="cluster→label", command=self.act_label_cluster, width=14).pack(side="left", padx=3)

        ttk.Separator(left).pack(fill="x", padx=12, pady=8)
        ttk.Label(left, text="STATS", style="Head.TLabel").pack(anchor="w", padx=12)
        self.stats_lbl = ttk.Label(left, text="", style="Dim.TLabel", justify="left")
        self.stats_lbl.pack(anchor="w", padx=12, pady=4)

    def _combo(self, parent, label, values, default) -> ttk.Combobox:
        row = ttk.Frame(parent, style="Panel.TFrame"); row.pack(fill="x", padx=12, pady=2)
        ttk.Label(row, text=f"{label:<9}", style="Dim.TLabel").pack(side="left")
        cb = ttk.Combobox(row, values=values, state="readonly", width=12)
        cb.set(default)
        cb.pack(side="left")
        cb.bind("<<ComboboxSelected>>", lambda e: self.apply_filters())
        return cb

    def _build_gallery(self, parent) -> None:
        wrap = ttk.Frame(parent, style="TFrame")
        wrap.pack(side="left", fill="both", expand=True)

        head = ttk.Frame(wrap, style="Panel.TFrame"); head.pack(fill="x")
        self.gal_title = ttk.Label(head, text="Gallery", style="Head.TLabel")
        self.gal_title.pack(side="left", padx=10, pady=6)

        # prev/next grouped together, prev to the left of next
        pnav = ttk.Frame(head, style="Panel.TFrame"); pnav.pack(side="right", padx=4)
        ttk.Button(pnav, text="‹ prev", command=self.prev_page, width=7).pack(side="left")
        ttk.Button(pnav, text="next ›", command=self.next_page, width=7).pack(side="left", padx=(4, 0))

        self.page_lbl = ttk.Label(head, text="", style="Dim.TLabel"); self.page_lbl.pack(side="right", padx=6)

        psrow = ttk.Frame(head, style="Panel.TFrame"); psrow.pack(side="right", padx=6)
        ttk.Label(psrow, text="per page", style="Dim.TLabel").pack(side="left", padx=(0, 4))
        self.page_size_cb = ttk.Combobox(psrow, values=["12", "24", "48", "96", "100"],
                                         state="readonly", width=4)
        self.page_size_cb.set(str(self.page_size))
        self.page_size_cb.pack(side="left")
        self.page_size_cb.bind("<<ComboboxSelected>>", self._on_page_size_change)

        ttk.Button(head, text="select all", command=self.select_page, width=11).pack(side="right", padx=8)

        self.gal_canvas = tk.Canvas(wrap, bg=BG, highlightthickness=0)
        vsb = ttk.Scrollbar(wrap, orient="vertical", command=self.gal_canvas.yview)
        self.gal_canvas.configure(yscrollcommand=vsb.set)
        vsb.pack(side="right", fill="y")
        self.gal_canvas.pack(side="left", fill="both", expand=True)
        self.gal_inner = ttk.Frame(self.gal_canvas, style="TFrame")
        self._gal_win = self.gal_canvas.create_window((0, 0), window=self.gal_inner, anchor="nw")
        self.gal_inner.bind("<Configure>",
                            lambda e: self.gal_canvas.configure(scrollregion=self.gal_canvas.bbox("all")))
        self.gal_canvas.bind("<Configure>", self._on_gallery_resize)
        # scoped mousewheel
        self.gal_canvas.bind("<Enter>", lambda e: self.gal_canvas.bind_all("<MouseWheel>", self._wheel))
        self.gal_canvas.bind("<Leave>", lambda e: self.gal_canvas.unbind_all("<MouseWheel>"))
        self.gal_canvas.bind("<Button-4>", lambda e: self.gal_canvas.yview_scroll(-1, "units"))
        self.gal_canvas.bind("<Button-5>", lambda e: self.gal_canvas.yview_scroll(1, "units"))
        self._cols = 4

    def _build_detail(self, parent) -> None:
        d = ttk.Frame(parent, style="Panel.TFrame", width=420)
        d.pack(side="right", fill="y")
        d.pack_propagate(False)

        ttk.Label(d, text="DETAIL", style="Head.TLabel").pack(anchor="w", padx=12, pady=(8, 2))
        self.player = tk.Canvas(d, width=PLAYER_W, height=PLAYER_H, bg="#000",
                                highlightthickness=1, highlightbackground=EDGE)
        self.player.pack(padx=12, pady=4)

        pc = ttk.Frame(d, style="Panel.TFrame"); pc.pack(fill="x", padx=12)
        self.play_btn = ttk.Button(pc, text="▶ play", width=8, command=self.toggle_play)
        self.play_btn.pack(side="left")
        self.view_mode = ttk.Combobox(pc, values=["Crop", "Play", "Montage", "Peak", "Diff"],
                                      state="readonly", width=9)
        self.view_mode.set("Crop")
        self.view_mode.pack(side="left", padx=4)
        self.view_mode.bind("<<ComboboxSelected>>", lambda e: self.show_view())
        self.scrub = ttk.Scale(d, from_=0, to=1, orient="horizontal", command=self._on_scrub)
        self.scrub.pack(fill="x", padx=12, pady=2)

        # per-frame black-padding strip (green=clean, amber=some, red=heavy);
        # in-range frames are filled, trimmed-out frames are dimmed.
        self.bpad = tk.Canvas(d, width=PLAYER_W, height=16, bg=PANEL, highlightthickness=0)
        self.bpad.pack(padx=12)
        tr = ttk.Frame(d, style="Panel.TFrame"); tr.pack(fill="x", padx=12, pady=(2, 0))
        ttk.Label(tr, text="trim", style="Dim.TLabel").pack(side="left")
        ttk.Button(tr, text="[ in", width=5, command=self.trim_in).pack(side="left", padx=2)
        ttk.Button(tr, text="out ]", width=6, command=self.trim_out).pack(side="left", padx=2)
        ttk.Button(tr, text="auto", width=5, command=self.trim_auto).pack(side="left", padx=2)
        ttk.Button(tr, text="clear", width=6, command=self.trim_clear).pack(side="left", padx=2)
        self.trim_lbl = ttk.Label(tr, text="", style="Dim.TLabel"); self.trim_lbl.pack(side="left", padx=4)

        self.file_lbl = ttk.Label(d, text="", style="Dim.TLabel", font=MONO_S,
                                  wraplength=396, justify="left", cursor="hand2")
        self.file_lbl.pack(anchor="w", padx=12, pady=(4, 0))
        self.file_lbl.bind("<Button-1>", lambda e: self._open_clip_folder())

        self.cur_lbl = ttk.Label(d, text="", style="Panel.TLabel", font=MONO_B)
        self.cur_lbl.pack(anchor="w", padx=12, pady=(6, 0))

        ttk.Label(d, text="AI prediction", style="Dim.TLabel").pack(anchor="w", padx=12, pady=(8, 0))
        self.pred_canvas = tk.Canvas(d, width=394, height=150, bg=PANEL, highlightthickness=0)
        self.pred_canvas.pack(padx=12)

        ttk.Label(d, text="Features", style="Dim.TLabel").pack(anchor="w", padx=12, pady=(8, 0))
        ftree = ttk.Frame(d, style="Panel.TFrame"); ftree.pack(fill="both", expand=True, padx=12, pady=4)
        self.feat_tree = ttk.Treeview(ftree, columns=("v",), show="tree headings", height=12)
        self.feat_tree.heading("#0", text="feature")
        self.feat_tree.heading("v", text="value")
        self.feat_tree.column("#0", width=150); self.feat_tree.column("v", width=90, anchor="e")
        fsb = ttk.Scrollbar(ftree, orient="vertical", command=self.feat_tree.yview)
        self.feat_tree.configure(yscrollcommand=fsb.set)
        fsb.pack(side="right", fill="y"); self.feat_tree.pack(side="left", fill="both", expand=True)

    def _build_statusbar(self) -> None:
        sb = ttk.Frame(self, style="Panel.TFrame"); sb.pack(fill="x", side="bottom")
        self.status = ttk.Label(sb, text="ready", style="Dim.TLabel")
        self.status.pack(side="left", padx=10, pady=3)
        self.sel_lbl = ttk.Label(sb, text="", style="Dim.TLabel")
        self.sel_lbl.pack(side="right", padx=10)

    # -------------------------------------------------------------- taxonomy
    def refresh_taxonomy(self) -> None:
        for w in self.tax_box.winfo_children():
            w.destroy()
        self.hotmap.clear()
        labels = []
        for row in self.db.taxonomy():
            hk = row["hotkey"] or ""
            if hk:
                self.hotmap[hk] = row["label"]
            labels.append(row["label"])
            b = ttk.Button(self.tax_box, text=f"[{hk}] {row['label']}",
                           command=lambda L=row["label"]: self.assign_label(L))
            b.pack(fill="x", pady=1)
        # keep AI-label filter options in sync
        cur = self.f_label.get()
        opts = ["all"] + labels
        self.f_label.configure(values=opts)
        if cur not in opts:
            self.f_label.set("all")

    # -------------------------------------------------------------- filtering
    def obj_route(self, obj) -> str:
        if self.db.human_label(obj["id"]) is not None:
            return "human"
        p = self.db.latest_prediction(obj["id"])
        if p is None:
            return "unknown"
        return core.triage_route(p["pred_label"], p["confidence"], p["ood_score"])

    def apply_filters(self, keep_page: bool = False) -> None:
        route = self.f_route.get(); mode = self.f_mode.get()
        flab = self.f_label.get(); fcl = self.f_clust.get(); state = self.f_state.get()
        q = (self.f_search.get() or "").strip().lower()
        out = []
        for obj in self.db.all_objects():
            r = self.obj_route(obj)
            hlab = self.db.human_label(obj["id"])
            if route == "labeled":
                if hlab is None:
                    continue
            elif route != "all" and r != route:
                continue
            if mode != "all" and (obj["mode"] or "UNKNOWN") != mode:
                continue
            if state == "unlabeled" and hlab is not None:
                continue
            if state == "human" and (hlab is None or hlab["source"] != "human"):
                continue
            if state == "corrected" and (hlab is None or not hlab["is_correction"]):
                continue
            if flab != "all":
                lab, _src, _c = self.db.current_label(obj["id"])
                if lab != flab:
                    continue
            if fcl != "all":
                cl = self.db.cluster_of(obj["id"], self.run_id)
                if str(cl) != fcl:
                    continue
            if q and q not in (obj["clip_name"] or "").lower():
                continue
            out.append(obj)
        # order: cluster then id, so similar objects sit together
        out.sort(key=lambda o: (self._clu(o), o["id"]))
        self.filtered = out
        if keep_page:
            npages = max(1, (len(self.filtered) + self.page_size - 1) // self.page_size)
            self.page = min(self.page, npages - 1)
        else:
            self.page = 0
        self.selected.clear()
        self.render_gallery()
        self.update_stats()

    def _clu(self, obj) -> int:
        c = self.db.cluster_of(obj["id"], self.run_id)
        return c if c is not None else 99999

    def refresh_cluster_filter(self) -> None:
        cl = set()
        for obj in self.db.all_objects():
            c = self.db.cluster_of(obj["id"], self.run_id)
            if c is not None:
                cl.add(c)
        self.f_clust.configure(values=["all"] + [str(c) for c in sorted(cl)])
        if self.f_clust.get() not in (["all"] + [str(c) for c in cl]):
            self.f_clust.set("all")

    # --------------------------------------------------------------- gallery
    def _on_gallery_resize(self, ev) -> None:
        self.gal_canvas.itemconfig(self._gal_win, width=ev.width)
        cols = max(1, ev.width // (TILE_W + 8))
        if cols != self._cols:
            self._cols = cols
            self.render_gallery()

    def _wheel(self, ev) -> None:
        self.gal_canvas.yview_scroll(int(-ev.delta / 120), "units")

    def page_slice(self) -> List:
        start = self.page * self.page_size
        return self.filtered[start:start + self.page_size]

    def _on_page_size_change(self, ev=None) -> None:
        try:
            n = int(self.page_size_cb.get())
        except (TypeError, ValueError):
            n = PAGE_SIZE
        n = max(1, min(100, n))
        if n != self.page_size:
            self.page_size = n
            self.page = 0
            self.render_gallery()

    def render_gallery(self) -> None:
        for w in self.gal_inner.winfo_children():
            w.destroy()
        self._tile_refs.clear()
        items = self.page_slice()
        npages = max(1, (len(self.filtered) + self.page_size - 1) // self.page_size)
        self.page_lbl.config(text=f" page {self.page+1}/{npages}  ({len(self.filtered)} objs) ")
        for i, obj in enumerate(items):
            r, c = divmod(i, self._cols)
            self._make_tile(obj, r, c)
        self.gal_canvas.yview_moveto(0)

    def _make_tile(self, obj, r, c) -> None:
        oid = obj["id"]
        selected = oid in self.selected
        route = self.obj_route(obj)
        bcol = ACCENT if selected else EDGE
        frame = tk.Frame(self.gal_inner, bg=PANEL2, highlightthickness=2,
                         highlightbackground=bcol, highlightcolor=bcol)
        frame.grid(row=r, column=c, padx=4, pady=4, sticky="n")

        ph = load_photo(obj["thumb_path"] or obj["peak_path"], (TILE_W, 96))
        if ph is not None:
            self._tile_refs[oid] = ph
            img = tk.Label(frame, image=ph, bg=PANEL2)
        else:
            img = tk.Label(frame, text="(no thumb)", bg=PANEL2, fg=DIM,
                           width=28, height=5, font=MONO_S)
        img.pack()

        lab, src, conf = self.db.current_label(oid)
        cl = self.db.cluster_of(oid, self.run_id)
        if src in ("human", "corrected"):
            cap = f"#{oid}  ●{lab}"
            ccol = OK
        elif lab and lab != "unknown":
            cap = f"#{oid}  {lab} {conf:.2f}"
            ccol = ROUTE_COLOR.get(route, DIM)
        else:
            cap = f"#{oid}  unknown"
            ccol = UNK
        tk.Label(frame, text=cap, bg=PANEL2, fg=ccol, font=MONO_S).pack(anchor="w", padx=4)
        tk.Label(frame, text=f"{obj['mode']}  cl{cl}", bg=PANEL2, fg=DIM,
                 font=MONO_S).pack(anchor="w", padx=4)

        for widget in (frame, img):
            widget.bind("<Button-1>", lambda e, o=oid: self._tile_click(o, e))
            widget.bind("<Control-Button-1>", lambda e, o=oid: self._tile_ctrl(o))
            widget.bind("<Shift-Button-1>", lambda e, o=oid: self._tile_shift(o))
            widget.bind("<Double-Button-1>", lambda e, o=oid: self._tile_double(o))

    def _idx_in_filtered(self, oid: int) -> int:
        for i, o in enumerate(self.filtered):
            if o["id"] == oid:
                return i
        return -1

    def _tile_click(self, oid, ev=None) -> None:
        self.selected = {oid}
        self.anchor_idx = self._idx_in_filtered(oid)
        self.set_current(oid)
        self.render_gallery()

    def _tile_ctrl(self, oid) -> None:
        if oid in self.selected:
            self.selected.discard(oid)
        else:
            self.selected.add(oid)
        self.anchor_idx = self._idx_in_filtered(oid)
        self.set_current(oid)
        self.render_gallery()

    def _tile_shift(self, oid) -> None:
        j = self._idx_in_filtered(oid)
        if self.anchor_idx is None:
            self.anchor_idx = j
        lo, hi = sorted((self.anchor_idx, j))
        for o in self.filtered[lo:hi + 1]:
            self.selected.add(o["id"])
        self.set_current(oid)
        self.render_gallery()

    def _tile_double(self, oid) -> None:
        self.set_current(oid)
        self.view_mode.set("Play")
        self.start_play()

    def select_page(self) -> None:
        for o in self.page_slice():
            self.selected.add(o["id"])
        self.render_gallery()
        self._update_sel_lbl()

    # ---------------------------------------------------------------- detail
    def set_current(self, oid: int) -> None:
        self.current_id = oid
        self.stop_play()
        self._load_frames(oid)
        obj = self._obj(oid)
        self._cur_frames = self._frames.get(obj["clip_path"], []) if obj else []
        self._play_idx = 0
        if self._cur_frames:
            self.scrub.configure(to=max(1, len(self._cur_frames) - 1))
        self._load_bpad(oid)
        self.show_view()
        self.show_features(oid)
        self.show_prediction(oid)
        self.show_current_label(oid)
        self._update_file_status(oid)
        self._refresh_trim_ui()
        self._update_sel_lbl()

    def _update_file_status(self, oid: int) -> None:
        """Show the clip's on-disk path plus a live present/missing/unreadable
        status, so a mislabeled or moved clip is obvious at a glance instead
        of only surfacing as a cryptic player error after clicking play."""
        obj = self._obj(oid)
        cp = obj["clip_path"] if obj else None
        if not cp:
            self.file_lbl.config(text="(no clip path recorded)", foreground=DIM)
            return
        status = self._decode_status.get(cp)
        if status is None:
            # _load_frames() always runs first in set_current(), but fall back
            # to a direct check just in case this is ever called standalone.
            status = "ok" if Path(cp).exists() else "missing"
        tag, color = {
            "ok":         ("\u2713 on disk", OK),
            "missing":    ("\u2717 MISSING", ACCENT),
            "unreadable": ("\u26a0 present, unreadable", WARN),
        }[status]
        self.file_lbl.config(text=f"{tag}   {cp}", foreground=color)

    def _open_clip_folder(self) -> None:
        """Click the file-status line to reveal the clip's folder — the
        fastest way to actually confirm whether a file is sitting there."""
        obj = self._obj(self.current_id) if self.current_id is not None else None
        cp = obj["clip_path"] if obj else None
        if not cp:
            return
        folder = Path(cp).parent
        target = folder if folder.exists() else Path(cp)
        if not target.exists():
            self.status.config(text=f"can't open — neither the clip nor its folder exist: {folder}")
            return
        try:
            if sys.platform == "win32":
                os.startfile(str(target))
            elif sys.platform == "darwin":
                subprocess.Popen(["open", str(target)])
            else:
                subprocess.Popen(["xdg-open", str(target)])
        except Exception as e:
            self.status.config(text=f"couldn't open folder: {e}")

    def _load_bpad(self, oid: int) -> None:
        obj = self._obj(oid)
        cp = obj["clip_path"] if obj else None
        try:
            self._bpad = core.black_padding_fractions(cp) if (cp and Path(cp).exists()) else []
        except Exception:
            self._bpad = []

    def _cur_trim(self) -> tuple:
        obj = self._obj(self.current_id)
        n = len(getattr(self, "_cur_frames", [])) or (obj["n_frames"] or 1)
        tr = self.db.get_trim(obj)
        return (tr if tr else (0, n - 1)), n, (tr is not None)

    def _refresh_trim_ui(self) -> None:
        if self.current_id is None:
            return
        (s, e), n, explicit = self._cur_trim()
        self._trim_se = (s, e, n)
        self.trim_lbl.config(text=f"{s}\u2013{e} / {n-1}" + ("" if explicit else "  (full)"))
        self._draw_bpad(s, e, n)

    def _draw_bpad(self, s: int, e: int, n: int) -> None:
        c = self.bpad; c.delete("all")
        bp = getattr(self, "_bpad", [])
        m = len(bp)
        if m == 0:
            c.create_text(PLAYER_W // 2, 8, text="(no clip)", fill=DIM, font=MONO_S)
            return
        tw = PLAYER_W / m
        for i, b in enumerate(bp):
            x0 = i * tw
            col = OK if b <= 0.05 else (WARN if b <= 0.15 else ACCENT)
            if s <= i <= e:
                c.create_rectangle(x0, 2, x0 + tw, 14, fill=col, outline="")
            else:
                c.create_rectangle(x0, 4, x0 + tw, 12, fill=PANEL2, outline=DIM)
        c.create_line(s * tw, 0, s * tw, 16, fill=FG, width=2)
        c.create_line((e + 1) * tw, 0, (e + 1) * tw, 16, fill=FG, width=2)
        self._draw_bpad_cursor()

    def _draw_bpad_cursor(self) -> None:
        c = self.bpad
        c.delete("cursor")
        bp = getattr(self, "_bpad", [])
        if not bp:
            return
        tw = PLAYER_W / len(bp)
        x = (self._play_idx + 0.5) * tw
        c.create_line(x, 0, x, 16, fill="#e8eef5", width=1, tags="cursor")

    def _apply_trim(self, s: int, e: int) -> None:
        oid = self.current_id
        if oid is None:
            return
        n = len(getattr(self, "_cur_frames", [])) or 1
        s = max(0, min(int(s), n - 1)); e = max(s, min(int(e), n - 1))
        self.db.set_trim(oid, s, e)
        try:
            core.recompute_object(self.db, self._obj(oid))
        except Exception as ex:
            print("recompute:", ex)
        self._tile_refs.pop(oid, None)
        self._refresh_trim_ui()
        self.show_features(oid)
        self.render_gallery()
        self.status.config(text=f"trim {s}\u2013{e} applied — features + thumbnail regenerated")

    def trim_in(self) -> None:
        (_, e), _, _ = self._cur_trim()
        self._apply_trim(self._play_idx, e)

    def trim_out(self) -> None:
        (s, _), _, _ = self._cur_trim()
        self._apply_trim(s, self._play_idx)

    def trim_auto(self) -> None:
        obj = self._obj(self.current_id)
        if obj is None:
            return
        try:
            s, e = core.suggest_trim(obj["clip_path"])
            self._apply_trim(s, e)
        except Exception as ex:
            print("auto-trim:", ex)

    def trim_clear(self) -> None:
        if self.current_id is None:
            return
        self.db.set_trim(self.current_id, None, None)
        try:
            core.recompute_object(self.db, self._obj(self.current_id))
        except Exception as ex:
            print("recompute:", ex)
        self._tile_refs.pop(self.current_id, None)
        self._refresh_trim_ui()
        self.show_features(self.current_id)
        self.render_gallery()
        self.status.config(text="trim cleared — using full clip")

    def _update_sel_lbl(self) -> None:
        self.sel_lbl.config(text=f"{len(self.selected)} selected" if self.selected else "")

    def _obj(self, oid):
        return self.db.conn.execute("SELECT * FROM objects WHERE id=?", (oid,)).fetchone()

    def _load_frames(self, oid: int) -> None:
        obj = self._obj(oid)
        if obj is None:
            return
        cp = obj["clip_path"]
        if cp in self._frames:
            # LRU touch: move to the end so it isn't evicted next
            self._frames[cp] = self._frames.pop(cp)
            return
        frames: List[Image.Image] = []
        if not cp or not Path(cp).exists():
            self._decode_status[cp] = "missing"
        else:
            cap = core._open_capture(cp)
            while True:
                ok, fr = cap.read()
                if not ok:
                    break
                frames.append(cv2_to_pil(fr, (PLAYER_W, PLAYER_H)))
            cap.release()
            # File is present but the backend couldn't decode a single frame
            # (bad codec tag, corrupt header, etc.) — worth telling apart from
            # "genuinely missing" in the UI, since the fix is different.
            self._decode_status[cp] = "ok" if frames else "unreadable"
        while len(self._frames) >= self._frames_cap:   # evict oldest
            evicted = self._frames.pop(next(iter(self._frames)))
            # break the lingering strong ref that used to defeat eviction
            if getattr(self, "_cur_frames", None) is evicted:
                self._cur_frames = []
        self._frames[cp] = frames

    def _show_frame(self, pil_img: Image.Image) -> None:
        """Blit a PIL frame into the player using ONE persistent PhotoImage.

        PhotoImage.paste() updates the existing Tk image in place, so playback
        uses a single GDI bitmap for the app's whole lifetime instead of one
        per decoded frame (which exhausted Windows' 10k GDI-object limit)."""
        if self._player_ph is None:
            self._player_ph = ImageTk.PhotoImage(pil_img)
            self._player_item = None
        else:
            self._player_ph.paste(pil_img)
        if self._player_item is None or not self.player.find_withtag("frame"):
            self._player_item = self.player.create_image(
                PLAYER_W // 2, PLAYER_H // 2, image=self._player_ph, tags="frame")

    def show_view(self) -> None:
        if self.current_id is None:
            return
        obj = self._obj(self.current_id)
        mode = self.view_mode.get()
        self.player.delete("all")
        if mode == "Play":
            cp = obj["clip_path"]; frames = self._frames.get(cp, [])
            if not frames:
                status = self._decode_status.get(cp)
                if status == "unreadable":
                    msg = "clip found, but this backend couldn't\ndecode any frames from it"
                elif status == "missing":
                    msg = "clip not found on disk"
                else:
                    msg = "clip not loaded yet"   # _load_frames hasn't run for this object
                self.player.create_text(PLAYER_W//2, PLAYER_H//2,
                                        text=msg, fill=DIM, justify="center")
                self.scrub.configure(to=1); return
            self.scrub.configure(to=max(1, len(frames) - 1))
            self._play_idx = min(self._play_idx, len(frames) - 1)
            self._show_frame(frames[self._play_idx])
            self._cur_frames = frames
        elif mode == "Crop":
            ph = self._load_crop(obj["crop_path"])
            if ph is None:
                self.player.create_text(PLAYER_W//2, PLAYER_H//2,
                                        text="(no crop — press Reprocess\nto generate object crops)",
                                        fill=DIM, justify="center")
            else:
                self._static_ph = ph
                self.player.create_image(PLAYER_W//2, PLAYER_H//2, image=ph)
                # faint centroid crosshair
                self.player.create_line(PLAYER_W//2 - 8, PLAYER_H//2, PLAYER_W//2 + 8,
                                        PLAYER_H//2, fill="#2f5d3a")
                self.player.create_line(PLAYER_W//2, PLAYER_H//2 - 8, PLAYER_W//2,
                                        PLAYER_H//2 + 8, fill="#2f5d3a")
        else:
            key = {"Montage": "thumb_path", "Peak": "peak_path", "Diff": "diff_path"}[mode]
            ph = load_photo(obj[key], (PLAYER_W, PLAYER_H))
            if ph is None:
                self.player.create_text(PLAYER_W//2, PLAYER_H//2, text="(no image)", fill=DIM)
            else:
                self._static_ph = ph
                self.player.create_image(PLAYER_W//2, PLAYER_H//2, image=ph)

    def _load_crop(self, path) -> Optional["ImageTk.PhotoImage"]:
        """Load the small object crop and upscale it (nearest-neighbor) so a
        few-pixel object is actually visible. Fixed window => scale is honest."""
        if not path or not Path(path).exists():
            return None
        try:
            img = Image.open(path)
            scale = max(1, int(min(PLAYER_W, PLAYER_H) / max(1, max(img.size))))
            img = img.resize((img.width * scale, img.height * scale), Image.NEAREST)
            return ImageTk.PhotoImage(img)
        except Exception:
            return None

    def toggle_play(self) -> None:
        if self._playing:
            self.stop_play()
        else:
            self.view_mode.set("Play")
            self.start_play()

    def start_play(self) -> None:
        self.show_view()
        frames = getattr(self, "_cur_frames", [])
        if not frames:
            return
        self._playing = True
        self.play_btn.config(text="❚❚ pause")
        self._advance()

    def stop_play(self) -> None:
        self._playing = False
        self.play_btn.config(text="▶ play")
        if self._play_job is not None:
            try:
                self.after_cancel(self._play_job)
            except Exception:
                pass
            self._play_job = None

    def _advance(self) -> None:
        if not self._playing:
            return
        frames = getattr(self, "_cur_frames", [])
        if not frames:
            return
        self._play_idx = (self._play_idx + 1) % len(frames)
        self._show_frame(frames[self._play_idx])
        self.scrub.set(self._play_idx)
        self._draw_bpad_cursor()
        self._play_job = self.after(45, self._advance)

    def _on_scrub(self, val) -> None:
        if self.view_mode.get() != "Play":
            return
        frames = getattr(self, "_cur_frames", [])
        if not frames:
            return
        idx = int(float(val))
        idx = max(0, min(idx, len(frames) - 1))
        self._play_idx = idx
        self._draw_bpad_cursor()
        if not self._playing:
            self._show_frame(frames[idx])

    def show_features(self, oid: int) -> None:
        self.feat_tree.delete(*self.feat_tree.get_children())
        obj = self._obj(oid)
        feats = json.loads(obj["features"]) if obj["features"] else {}
        for col in core.FEATURE_COLUMNS:
            if col in feats:
                self.feat_tree.insert("", "end", text=col, values=(f"{feats[col]:.3f}",))

    def show_prediction(self, oid: int) -> None:
        c = self.pred_canvas; c.delete("all")
        p = self.db.latest_prediction(oid)
        proba = json.loads(p["proba"]) if (p and p["proba"]) else {}
        if not proba:
            c.create_text(197, 70, text="no model yet — train to score", fill=DIM, font=MONO_S)
            return
        items = sorted(proba.items(), key=lambda kv: -kv[1])[:6]
        x0, barmax, y, h, gap = 88, 230, 8, 16, 6
        for label, prob in items:
            c.create_text(x0 - 6, y + h/2, text=label[:11], anchor="e", fill=FG, font=MONO_S)
            c.create_rectangle(x0, y, x0 + 1, y + h, outline=EDGE)
            c.create_rectangle(x0, y, x0 + barmax * prob, y + h, fill=ACCENT, outline="")
            c.create_text(x0 + barmax * prob + 4, y + h/2, text=f"{prob:.2f}",
                          anchor="w", fill=DIM, font=MONO_S)
            y += h + gap
        c.create_text(197, y + 6, text=f"ood={p['ood_score']:.2f}  conf={p['confidence']:.2f}",
                      fill=DIM, font=MONO_S)

    def show_current_label(self, oid: int) -> None:
        lab, src, conf = self.db.current_label(oid)
        if src in ("human", "corrected"):
            self.cur_lbl.config(text=f"LABEL: {lab}   ({src})", foreground=OK)
        elif lab and lab != "unknown":
            self.cur_lbl.config(text=f"AI: {lab}  {conf:.2f}", foreground=WARN)
        else:
            self.cur_lbl.config(text="UNLABELED", foreground=UNK)

    # ----------------------------------------------------------- label ops
    def assign_label(self, label: str) -> None:
        if self._busy:
            return
        targets = list(self.selected) if self.selected else (
            [self.current_id] if self.current_id is not None else [])
        if not targets:
            self.status.config(text="nothing selected to label")
            return
        if label not in [r["label"] for r in self.db.taxonomy()]:
            self.db.add_label_class(label)
            self.refresh_taxonomy()
        n_corr = 0
        for oid in targets:
            prev, psrc, _ = self.db.current_label(oid)
            # A correction overrides a *confident* AI class or a prior human label.
            # First-time labeling of an 'unknown' (or unscored) object is NOT one.
            correction = (prev is not None and prev != "unknown"
                          and prev != label and psrc in ("ai", "human", "corrected"))
            self.db.add_human_label(oid, label, correction=correction, prev_label=prev)
            n_corr += int(correction)
        self.status.config(text=f"labeled {len(targets)} as '{label}'"
                                + (f"  ({n_corr} corrections)" if n_corr else ""))
        self._advance_after_label(targets)

    def _advance_after_label(self, labeled_ids) -> None:
        # move focus to the next not-yet-labeled item in the filtered list
        last = labeled_ids[-1]
        idx = self._idx_in_filtered(last)
        nxt = None
        for o in self.filtered[idx + 1:]:
            if o["id"] not in labeled_ids:
                nxt = o["id"]; break
        self.selected.clear()
        self.apply_filters(keep_page=True)   # re-filter, but stay on the same page
        if nxt is not None and self._idx_in_filtered(nxt) >= 0:
            self._tile_click(nxt)
        self.update_stats()

    def act_add_class(self) -> None:
        name = simpledialog.askstring("New class", "Label name:", parent=self)
        if not name:
            return
        hk = simpledialog.askstring("Hotkey", f"Single-key hotkey for '{name}' (optional):",
                                    parent=self)
        self.db.add_label_class(name.strip(), (hk or "").strip()[:1] or None)
        self.refresh_taxonomy()

    def act_label_cluster(self) -> None:
        if self.current_id is None:
            messagebox.showinfo("Cluster", "Select an object first.", parent=self)
            return
        cl = self.db.cluster_of(self.current_id, self.run_id)
        if cl is None:
            messagebox.showinfo("Cluster", "This object has no cluster. Re-cluster first.", parent=self)
            return
        label = simpledialog.askstring("Batch label cluster",
                                       f"Label ALL unlabeled objects in cluster {cl} as:",
                                       parent=self)
        if not label:
            return
        if label not in [r["label"] for r in self.db.taxonomy()]:
            self.db.add_label_class(label); self.refresh_taxonomy()
        cnt = 0
        for o in self.db.all_objects():
            if self.db.human_label(o["id"]) is not None:
                continue
            if self.db.cluster_of(o["id"], self.run_id) == cl:
                self.db.add_human_label(o["id"], label); cnt += 1
        self.status.config(text=f"cluster {cl}: labeled {cnt} as '{label}'")
        self.apply_filters(keep_page=True); self.update_stats()

    # --------------------------------------------------------- background jobs
    def _set_busy(self, busy: bool, msg: str = "") -> None:
        self._busy = busy
        self.status.config(text=msg or ("working…" if busy else "ready"))
        self.config(cursor="watch" if busy else "")
        self.update_idletasks()

    def _progress(self, done: int, total: int, msg: str) -> None:
        # Called from the worker thread — only touch the queue, never Tk widgets.
        self._job_queue.put(("progress", done, total, msg))

    def _run_job(self, fn, done_msg, on_done=None) -> None:
        """Run fn() off the UI thread. done_msg is either a fixed string or a
        callable taking fn()'s return value (for a result-dependent status
        line, e.g. "removed N ghost objects"). on_done, if given, runs on the
        main thread after a successful completion with that same return
        value — lets one job (e.g. a ghost scan) trigger a follow-up
        confirmation dialog and a second job, without new plumbing per case.
        """
        if self._busy:
            return
        self._set_busy(True, "starting…")
        self._job_queue = queue.Queue()

        def worker():
            err = None
            result = None
            try:
                result = fn()
            except Exception as e:
                err = e
                traceback.print_exc()
            self._job_queue.put(("done", err, done_msg, result, on_done))

        threading.Thread(target=worker, daemon=True).start()
        self._poll_job()

    def _poll_job(self) -> None:
        """Runs on the main thread; drains worker messages and updates the UI."""
        finished = False
        try:
            while True:
                item = self._job_queue.get_nowait()
                if item[0] == "progress":
                    _, done, total, msg = item
                    self.progress.configure(maximum=max(1, total), value=done)
                    self.status.config(text=f"{msg}  {done}/{total}")
                elif item[0] == "done":
                    _, err, done_msg, result, on_done = item
                    self.progress.configure(value=0)
                    msg = done_msg(result) if callable(done_msg) else done_msg
                    self._set_busy(False, f"error: {err}" if err else msg)
                    self.run_id = self.db.latest_cluster_run()
                    self.refresh_cluster_filter()
                    self.refresh_taxonomy()
                    self.apply_filters()
                    self.update_stats()
                    finished = True
                    if err is None and on_done is not None:
                        on_done(result)
        except queue.Empty:
            pass
        if not finished:
            self.after(60, self._poll_job)

    def act_scan(self) -> None:
        d = filedialog.askdirectory(title="Select clips folder to scan",
                                    initialdir=str(self.clips_dir or "."))
        if not d:
            return
        self.clips_dir = Path(d)
        def job():
            core.cmd_scan(self.db, Path(d), use_emb=False, progress_cb=self._progress)
            core.cmd_classify(self.db, self.model_dir, progress_cb=self._progress)
            core.cmd_cluster(self.db)
        self._run_job(job, "scan + classify + cluster complete")

    def act_classify(self) -> None:
        self._run_job(lambda: core.cmd_classify(self.db, self.model_dir,
                                                progress_cb=self._progress),
                      "classify complete")

    def act_cluster(self) -> None:
        self._run_job(lambda: core.cmd_cluster(self.db), "re-cluster complete")

    def act_train(self) -> None:
        def job():
            core.cmd_train(self.db, self.model_dir)
            core.cmd_classify(self.db, self.model_dir, progress_cb=self._progress)
            core.cmd_cluster(self.db)
        self._run_job(job, "train + re-classify complete")

    def act_export(self) -> None:
        d = filedialog.askdirectory(title="Export labeled dataset to…")
        if not d:
            return
        self._run_job(lambda: core.cmd_export(self.db, Path(d)), f"exported to {d}")

    def act_ingest(self) -> None:
        d = filedialog.askdirectory(title="Ingest fleet uploads (clips + sidecars) from…")
        if not d:
            return
        def job():
            core.cmd_ingest_uploads(self.db, Path(d), progress_cb=self._progress)
            core.cmd_classify(self.db, self.model_dir, progress_cb=self._progress)
            core.cmd_cluster(self.db)
        self._run_job(job, "fleet uploads ingested")

    def act_export_model(self) -> None:
        d = filedialog.askdirectory(title="Export portable model bundle to… (USB for the fleet)")
        if not d:
            return
        self._run_job(lambda: core.export_model_bundle(self.db, self.model_dir, Path(d)),
                      "model bundle exported — copy it to the nodes")

    def act_auto_trim_all(self) -> None:
        """Bulk-apply the same black-padding auto-trim used by the detail panel's
        'auto' button to every clip in the library."""
        overwrite = messagebox.askyesnocancel(
            "Auto-trim library",
            "Auto-trim ALL clips using the same black-padding heuristic as the "
            "detail panel's 'auto' button?\n\n"
            "Yes = also overwrite clips that already have a manual trim\n"
            "No = only trim clips that don't have a trim set yet\n"
            "Cancel = abort",
            parent=self)
        if overwrite is None:
            return
        only_untrimmed = not overwrite

        def job():
            core.cmd_auto_trim(self.db, only_untrimmed=only_untrimmed,
                               progress_cb=self._progress)
        self._run_job(job, "auto-trim complete")

    def act_reprocess(self) -> None:
        if not messagebox.askyesno(
                "Reprocess library",
                "Regenerate features + thumbnails for ALL objects using the current "
                "datablock mask and each object's trim?\n\n"
                "Run this once to strip the burned-in 'Frame ####' text from "
                "already-ingested clips. May take a while on a large library.",
                parent=self):
            return
        self._run_job(lambda: core.cmd_reprocess(self.db, progress_cb=self._progress),
                      "reprocess complete")

    def act_cleanup(self) -> None:
        """Find 'ghost' objects — DB rows whose source clip no longer exists
        on disk (deleted externally, e.g. via run_browser's Delete Run, or
        moved/renamed) — and offer to remove them plus their now-orphaned
        thumbnail/peak/diff/crop images. Never touches a file that still
        exists; this only cleans up references to files already gone."""
        def after_scan(ghosts):
            n = len(ghosts)
            if n == 0:
                messagebox.showinfo(
                    "Cleanup",
                    "No ghost objects found \u2014 every clip on record still exists on disk.",
                    parent=self)
                return
            preview = "\n".join(f"  \u2022 {g['clip_name']}" for g in ghosts[:15])
            more = f"\n  \u2026 and {n - 15} more" if n > 15 else ""
            if not messagebox.askyesno(
                    "Cleanup \u2014 ghost objects found",
                    f"{n} object(s) reference clips that no longer exist on disk:\n\n"
                    f"{preview}{more}\n\n"
                    "Delete these objects (and their labels/predictions/thumbnails)?\n\n"
                    "This only removes DB rows and thumbnail images for clips that "
                    "are already gone \u2014 it never touches a file that still exists.",
                    parent=self):
                return
            self._run_job(
                lambda: core.cmd_cleanup(self.db, delete=True, progress_cb=self._progress),
                lambda summary: (f"cleanup complete \u2014 removed {summary['n_deleted']} "
                                 f"ghost object(s), {summary['n_files_removed']} orphaned "
                                 f"image(s)"))

        self._run_job(lambda: core.find_ghost_objects(self.db),
                      lambda ghosts: f"scanned \u2014 {len(ghosts)} ghost object(s) found",
                      on_done=after_scan)

    def open_mask_dialog(self) -> None:
        """Tune the datablock blackout region with a live preview on the current
        clip, persist it, and optionally reprocess the library."""
        win = tk.Toplevel(self); win.title("Datablock mask"); win.configure(bg=PANEL)
        win.transient(self); win.grab_set()
        raw = None
        if self.current_id is not None:
            obj = self._obj(self.current_id); cp = obj["clip_path"]
            if cp and Path(cp).exists():
                cap = core._open_capture(cp); ok, fr = cap.read(); cap.release()
                if ok:
                    raw = fr
        prev = tk.Canvas(win, width=320, height=320, bg="#000",
                         highlightthickness=1, highlightbackground=EDGE)
        prev.grid(row=0, column=0, columnspan=4, padx=10, pady=10)
        hv = tk.DoubleVar(value=round(core.OVERLAY_MASK_H_FRAC * 100, 1))
        keep = {"ph": None}

        def redraw(*_):
            prev.delete("all")
            hp = max(0.0, min(0.6, hv.get() / 100.0))
            if raw is not None:
                img = Image.fromarray(cv2.cvtColor(raw, cv2.COLOR_BGR2RGB))
                img.thumbnail((320, 320))
                ph = ImageTk.PhotoImage(img); keep["ph"] = ph
                W, H = img.width, img.height
                prev.create_image(160, 160, image=ph)
                x0 = 160 - W / 2
                x1 = 160 + W / 2
                y0 = (160 - H / 2) + H * (1 - hp)
                prev.create_rectangle(x0, y0, x1, 160 + H / 2,
                                      outline=ACCENT, width=2)
                prev.create_text(x1 - 3, y0 - 2, text="blacked out (full width)",
                                 fill=ACCENT, anchor="se", font=MONO_S)
            else:
                prev.create_text(160, 160, text="select an object first\nto preview the mask",
                                 fill=DIM, justify="center")

        ttk.Label(win, text="bottom %", style="Panel.TLabel").grid(row=1, column=0, sticky="e")
        sh = ttk.Spinbox(win, from_=0, to=50, increment=1, textvariable=hv, width=6, command=redraw)
        sh.grid(row=1, column=1, padx=2)
        ttk.Label(win, text="(spans full width)", style="Dim.TLabel").grid(row=1, column=2, columnspan=2, sticky="w")
        sh.bind("<KeyRelease>", redraw)

        def save(reprocess: bool):
            core.OVERLAY_MASK_H_FRAC = max(0.0, min(0.6, hv.get() / 100.0))
            self.db.set_config("overlay_h_frac", core.OVERLAY_MASK_H_FRAC)
            win.destroy()
            if reprocess:
                self.act_reprocess()
            else:
                self.status.config(text="datablock mask saved — use Reprocess to "
                                        "apply it to existing thumbnails")

        ttk.Button(win, text="Save", command=lambda: save(False)).grid(row=2, column=0, pady=8)
        ttk.Button(win, text="Save & Reprocess", command=lambda: save(True)
                   ).grid(row=2, column=1, columnspan=2)
        ttk.Button(win, text="Cancel", command=win.destroy).grid(row=2, column=3)
        redraw()

    # ---------------------------------------------------------------- misc
    def update_stats(self) -> None:
        objs = self.db.all_objects()
        total = len(objs)
        labeled = sum(1 for o in objs if self.db.human_label(o["id"]) is not None)
        routes = {"unknown": 0, "verify": 0, "auto": 0, "human": 0}
        dist: Dict[str, int] = {}
        for o in objs:
            r = self.obj_route(o); routes[r] += 1
            lab, src, _ = self.db.current_label(o["id"])
            if src in ("human", "corrected") and lab:
                dist[lab] = dist.get(lab, 0) + 1
        mv = self.db.latest_model()
        self.model_lbl.config(text=(f"model v{mv['version']} [{mv['backend']}] {mv['n_train']} train"
                                    if mv else "model: none (cold start)"))
        top = "  ".join(f"{k}:{v}" for k, v in sorted(dist.items(), key=lambda kv: -kv[1])[:6])
        self.stats_lbl.config(text=(
            f"objects   {total}\nlabeled   {labeled}\n"
            f"unknown   {routes['unknown']}\nverify    {routes['verify']}\n"
            f"auto      {routes['auto']}\n\n{top}"))

    def refresh_all(self) -> None:
        self.refresh_taxonomy()
        self.refresh_cluster_filter()
        self.apply_filters()
        self.update_stats()

    def prev_page(self) -> None:
        if self.page > 0:
            self.page -= 1; self.render_gallery()

    def next_page(self) -> None:
        if (self.page + 1) * self.page_size < len(self.filtered):
            self.page += 1; self.render_gallery()

    def _on_key(self, ev) -> None:
        # ignore typing in entry/combobox/dialog fields
        w = self.focus_get()
        if isinstance(w, (tk.Entry, ttk.Entry, ttk.Combobox)):
            return
        ch = ev.char
        k = ev.keysym.lower()
        if k == "bracketleft":
            self.trim_in(); return
        if k == "bracketright":
            self.trim_out(); return
        if k == "backslash":
            self.trim_clear(); return
        if ch and ch in self.hotmap:
            self.assign_label(self.hotmap[ch]); return
        if k == "space":
            self.toggle_play()
        elif k == "right":
            self._step_current(1)
        elif k == "left":
            self._step_current(-1)
        elif k == "b":
            self.act_label_cluster()
        elif k == "n":
            self.act_add_class()
        elif k == "t":
            self.act_train()
        elif k == "e":
            self.act_export()
        elif k == "a":   # accept AI label
            if self.current_id is not None:
                p = self.db.latest_prediction(self.current_id)
                if p and p["pred_label"] != "unknown":
                    self.assign_label(p["pred_label"])

    def _step_current(self, delta: int) -> None:
        if not self.filtered:
            return
        idx = self._idx_in_filtered(self.current_id) if self.current_id else -1
        idx = max(0, min(len(self.filtered) - 1, idx + delta))
        nxt = self.filtered[idx]["id"]
        # page-follow
        self.page = idx // self.page_size
        self.render_gallery()
        self._tile_click(nxt)

    def _on_close(self) -> None:
        self.stop_play()
        try:
            self.db.close()
        except Exception:
            pass
        self.destroy()


# ===========================================================================
def main() -> int:
    ap = argparse.ArgumentParser(description="Sky Object Labeling Workbench (GUI)")
    ap.add_argument("--db", type=Path, default=core.DEFAULT_DB)
    ap.add_argument("--models", type=Path, default=None)
    ap.add_argument("--clips", type=Path, default=None)
    args = ap.parse_args()
    model_dir = args.models or (Path(args.db).parent / "models")
    app = App(Path(args.db), model_dir, args.clips)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
