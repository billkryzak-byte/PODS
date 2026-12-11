#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
clip_vault.py — Clip Vault (design doc v1.1, Section 9 "Clip Vault
(simplified run_browser)", Fig. 4).

A fresh window built around run_browser.py's existing scanning/
classification/playback functions, used purely as a library —
NOT a subclass of RunBrowserApp. run_browser.py's RunRow/RunBrowserApp
render one row per whole session with an aggregate thumbnail; the Vault
needs one card per *individual clip* inside an expandable session row,
which is a different enough widget shape that overriding RunBrowserApp's
build methods would fight the grain rather than reuse it. Everything
that actually does work (discover_runs, gather_clips, make_thumbnail,
open_video_player, build_summary_video, enhance_summary_video) is
imported straight from run_browser.py unchanged. Tag chips use their
own bulk query (_load_labels_with_confidence below) instead of
run_browser's load_clip_labels(), since the doc's chips show a
confidence number ("satellite 0.62") that function doesn't return.

Layout:
  - Sessions newest-first as expandable rows (header always visible;
    clip cards load lazily on first expand — some AutoCollect sessions
    on a real night run into the hundreds of clips, so nothing scans or
    thumbnails until a row is actually opened).
  - Each clip card: thumbnail (generated in a background thread pool),
    an AI tag chip (label + confidence, amber/unlabeled sorted first —
    "that's what the user came for"), a time/lens/duration line, and
    PLAY. Tapping a chip cycles a manual correction.
  - Session-level "..." menu: build summary, enhance, open folder,
    delete run (confirm) — the doc calls these out as per-card actions,
    but build/enhance/delete are unambiguously whole-session operations
    in the underlying functions (they take the full clip list or the
    run folder), so they live on the session header, not each clip.
    Build/enhance progress and the resulting summary's play button also
    surface directly on the header (the "main line") rather than only
    inside the menu, since that's the one part of a session the operator
    is watching regardless of whether the row is expanded.
  - A checkbox on each session header lets several be selected at once
    for a single bulk "DELETE SELECTED" pass from the top toolbar,
    alongside each row's own single "Delete run…" menu action.
  - Filters: ALL / DETECTIONS (not yet AI-labeled) / AI-LABELED.
"""

from __future__ import annotations

import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import tkinter as tk
from tkinter import messagebox, ttk

import cv2
from PIL import Image, ImageTk

import pods_theme as pt
from run_browser import (
    ENHANCED_NAME,
    RunInfo,
    SKYLABEL_LOCAL_DB,
    SUMMARY_NAME,
    UNLABELED,
    build_summary_video,
    discover_runs,
    enhance_summary_video,
    gather_clips,
    load_cache,
    open_path,
    open_video_player,
    run_classification,
    save_cache,
)

APP_DIR = Path(__file__).resolve().parent

CARDS_PER_PAGE = 500         # cards rendered before a "N more" button appears
THUMB_WORKERS = 6
FILTER_OPTIONS = ["ALL", "DETECTIONS", "AI-LABELED"]

# Tag-chip colors. Unlabeled/unknown sorts first and reads amber — "that's
# what the user came for" (design doc Section 7).
_CHIP_UNLABELED_BG = '#3f2d0a'
_CHIP_UNLABELED_FG = pt.AMBER
_CHIP_LABELED_BG = '#0f2e1a'
_CHIP_LABELED_FG = pt.GREEN


def _load_labels_with_confidence(clips: "list[Path]",
                                 db_path: Path = SKYLABEL_LOCAL_DB) -> "dict[Path, tuple[str, float]]":
    """Like run_browser.load_clip_labels() but also returns confidence —
    that function only returns the label string, and the design doc's tag
    chips show both ("satellite 0.62"). Mirrors its exact batched,
    read-only query pattern (chunked IN-lists, mode=ro so a concurrent
    sky_label_gui session is never affected, human/corrected label wins
    over the latest AI prediction) rather than querying per-clip."""
    import sqlite3
    result = {c: (UNLABELED, 0.0) for c in clips}
    if not db_path.exists() or not clips:
        return result

    def _chunked(conn, sql_tmpl, values, chunk=500):
        for i in range(0, len(values), chunk):
            part = values[i:i + chunk]
            q = ",".join("?" * len(part))
            yield from conn.execute(sql_tmpl.format(q=q), part)

    try:
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        conn = sqlite3.connect(uri, uri=True)
        conn.row_factory = sqlite3.Row
        try:
            paths = [str(c.resolve()) for c in clips]
            resolved = {str(c.resolve()): c for c in clips}
            id_by_path = {}
            for row in _chunked(conn, "SELECT id, clip_path FROM objects WHERE clip_path IN ({q})", paths):
                clip = resolved.get(row["clip_path"])
                if clip is not None:
                    id_by_path[row["id"]] = clip
            if not id_by_path:
                return result
            ids = list(id_by_path.keys())
            human_by_id = {}
            for row in _chunked(conn, "SELECT object_id, label FROM labels WHERE source IN "
                                      "('human','corrected') AND object_id IN ({q}) ORDER BY id ASC", ids):
                human_by_id[row["object_id"]] = row["label"]
            pred_by_id = {}
            for row in _chunked(conn, "SELECT object_id, pred_label, confidence FROM predictions "
                                      "WHERE object_id IN ({q}) ORDER BY model_ver ASC", ids):
                pred_by_id[row["object_id"]] = (row["pred_label"], row["confidence"])
            for oid, clip in id_by_path.items():
                if oid in human_by_id:
                    result[clip] = (human_by_id[oid], 1.0)
                elif oid in pred_by_id:
                    label, conf = pred_by_id[oid]
                    result[clip] = (label, float(conf))
        finally:
            conn.close()
    except Exception:
        pass
    return result


def _clip_duration_seconds(path: Path) -> float:
    try:
        cap = cv2.VideoCapture(str(path))
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        if n > 0 and fps > 0:
            return n / fps
    except Exception:
        pass
    return 0.0


def _lens_of(run_info: RunInfo) -> str:
    name = f"{run_info.run_dir.name} {run_info.path.name}".upper()
    if "TELE" in name:
        return "TELE"
    if "WIDE" in name:
        return "WIDE"
    return "—"


_CARD_WIDTH = 176
_CARD_PAD = 3
_CARD_SLOT_WIDTH = _CARD_WIDTH + 2 * _CARD_PAD  # grid()'s padx on both sides


class ClipCard(tk.Frame):
    """One clip: thumbnail, AI tag chip, time/lens/duration, PLAY."""

    def __init__(self, parent, clip: Path, lens: str, on_relabel):
        super().__init__(parent, bg=pt.PANEL, highlightthickness=1,
                         highlightbackground=pt.CARD_BORDER, width=_CARD_WIDTH, height=190)
        self.pack_propagate(False)
        self.clip = clip
        self._on_relabel = on_relabel
        self._photo = None

        self.thumb_lbl = tk.Label(self, bg=pt.THUMB_BG, text="…", fg=pt.TXT, font=pt.FS)
        self.thumb_lbl.pack(fill='both', expand=True, padx=4, pady=(4, 2))
        self.thumb_lbl.bind('<Button-1>', lambda e: self.play())

        self.chip_var = tk.StringVar(value="…")
        self.chip = tk.Label(self, textvariable=self.chip_var, font=pt.FSB,
                             bg=_CHIP_UNLABELED_BG, fg=_CHIP_UNLABELED_FG,
                             padx=6, pady=1, cursor='hand2')
        self.chip.pack(fill='x', padx=4, pady=(0, 2))
        self.chip.bind('<Button-1>', self._cycle_label)

        # Duration is filled in later by the thumbnail worker thread
        # (set_duration): probing it here means a synchronous cv2 container
        # open per card, and at 500 cards per page that froze the whole GUI
        # for seconds on every expand / "more" click / filter toggle.
        self._lens = lens
        self.info_lbl = tk.Label(self, text=lens, font=pt.FS, fg=pt.TXT, bg=pt.PANEL)
        self.info_lbl.pack(fill='x', padx=4)

        tk.Button(self, text="▶ PLAY", font=pt.FSB, bg=pt.CYAN, fg='black',
                 relief='flat', bd=0, cursor='hand2',
                 command=self.play).pack(fill='x', padx=4, pady=(2, 4))

        self._label = UNLABELED
        self._confidence = 0.0

    def set_thumbnail(self, png_bytes: "bytes | None") -> None:
        if not png_bytes:
            self.thumb_lbl.configure(text="no preview", image='')
            return
        try:
            import io
            img = Image.open(io.BytesIO(png_bytes))
            self._photo = ImageTk.PhotoImage(img)
            self.thumb_lbl.configure(image=self._photo, text='')
        except Exception:
            self.thumb_lbl.configure(text="no preview", image='')

    def set_duration(self, dur: float) -> None:
        if dur:
            self.info_lbl.configure(text=f"{self._lens}  ·  {dur:0.1f}s")

    def set_label(self, label: str, confidence: float) -> None:
        self._label = label
        self._confidence = confidence
        if label == UNLABELED:
            self.chip_var.set("unknown ⁇")
            self.chip.configure(bg=_CHIP_UNLABELED_BG, fg=_CHIP_UNLABELED_FG)
        else:
            self.chip_var.set(f"{label} {confidence:.2f}" if confidence else label)
            self.chip.configure(bg=_CHIP_LABELED_BG, fg=_CHIP_LABELED_FG)

    def play(self) -> None:
        try:
            open_video_player(self.clip)
        except Exception as e:
            messagebox.showerror("Play failed", str(e))

    _CYCLE = ["unknown", "satellite", "aircraft", "bird", "insect"]

    def _cycle_label(self, _event=None) -> None:
        try:
            i = self._CYCLE.index(self._label if self._label != UNLABELED else "unknown")
        except ValueError:
            i = 0
        nxt = self._CYCLE[(i + 1) % len(self._CYCLE)]
        self.set_label(nxt if nxt != "unknown" else UNLABELED, 1.0)
        self._on_relabel(self.clip, nxt)


class SessionRow(tk.Frame):
    """One session as an expandable row: header always visible, clip
    cards load lazily (scan + label lookup + thumbnails) on first
    expand."""

    def __init__(self, parent, app: "ClipVaultApp", info: RunInfo):
        super().__init__(parent, bg=pt.BG)
        self.app = app
        self.info = info
        self._expanded = False
        self._loaded = False
        self._building = False
        self._enhancing = False
        self._build_on_done = None    # set by ClipVaultApp._build_all_summaries
        self._clips: "list[Path]" = []
        self._cards: "dict[Path, ClipCard]" = {}

        header = tk.Frame(self, bg=pt.PANEL, highlightthickness=1,
                          highlightbackground=pt.CARD_BORDER, cursor='hand2')
        header.pack(fill='x', pady=(0, 2))

        self.select_var = tk.BooleanVar(value=False)
        select_cb = tk.Checkbutton(
            header, variable=self.select_var, bg=pt.PANEL, activebackground=pt.PANEL,
            selectcolor=pt.BTNBG, highlightthickness=0, bd=0, cursor='hand2',
            command=lambda: self.app._on_selection_changed())
        select_cb.pack(side='left', padx=(8, 0), pady=8)

        self.caret = tk.Label(header, text="▸", font=pt.FSB, fg=pt.CYAN, bg=pt.PANEL, width=2)
        self.caret.pack(side='left', padx=(4, 0), pady=8)
        title = f"{info.display_name}"
        sub = f"{info.kind}  ·  {info.clip_count} clip(s)"
        title_lbl = tk.Label(header, text=title, font=pt.FSB, fg=pt.TXTBR, bg=pt.PANEL, anchor='w')
        title_lbl.pack(side='left', padx=(4, 10), pady=8)
        sub_lbl = tk.Label(header, text=sub, font=pt.FS, fg=pt.TXT, bg=pt.PANEL, anchor='w')
        sub_lbl.pack(side='left', pady=8)

        # Build/enhance progress text — the "main line" readout the module
        # docstring describes, live for the whole build/enhance pass instead
        # of only a start/"check the folder shortly" popup.
        self.summary_status_var = tk.StringVar(value="")
        summary_status_lbl = tk.Label(
            header, textvariable=self.summary_status_var, font=pt.FS, fg=pt.TXT,
            bg=pt.PANEL, anchor='w')
        summary_status_lbl.pack(side='left', padx=(10, 0), pady=8, fill='x', expand=True)

        menu_btn = tk.Menubutton(header, text="⋮", font=pt.FSB, fg=pt.TXTBR, bg=pt.PANEL,
                                 activebackground=pt.BTNACT, relief='flat', bd=0, cursor='hand2')
        menu = tk.Menu(menu_btn, tearoff=0, bg=pt.PANEL, fg=pt.TXTBR,
                      activebackground=pt.BTNACT)
        menu.add_command(label="Build summary video", command=self._build_summary)
        menu.add_command(label="Enhance summary", command=self._enhance_summary)
        menu.add_command(label="Open folder", command=lambda: open_path(self.info.path))
        menu.add_separator()
        menu.add_command(label="Delete run…", command=self._delete_run)
        menu_btn.configure(menu=menu)
        menu_btn.pack(side='right', padx=8)
        self._menu_btn = menu_btn

        # Both toggle visibility with pack()/pack_forget() as build/enhance
        # state changes; anchoring each to menu_btn (always packed, never
        # forgotten) via before= keeps them immediately left of the menu
        # regardless of how many times they've been shown/hidden.
        self.summary_progress = ttk.Progressbar(header, mode='indeterminate', length=90)
        self.play_summary_btn = tk.Button(
            header, text="▶ SUMMARY", font=pt.FS, bg=pt.BTNBG, fg=pt.CYAN,
            relief='flat', bd=0, cursor='hand2', command=self._play_summary)
        self._sync_summary_ui()

        for w in (header, title_lbl, sub_lbl):
            w.bind('<Button-1>', self._toggle)
        self.caret.bind('<Button-1>', self._toggle)

        self.body = tk.Frame(self, bg=pt.BG)
        self.grid_holder = tk.Frame(self.body, bg=pt.BG)
        self.grid_holder.pack(fill='both', expand=True, padx=(20, 0))
        self.more_btn = None
        # Shown instead of an empty card grid when the session genuinely has
        # no clips, or has clips but none match the current filter.
        self._empty_var = tk.StringVar(value="")
        self._empty_lbl = tk.Label(
            self.body, textvariable=self._empty_var, font=pt.FS, fg=pt.TXT,
            bg=pt.BG, anchor='w')
        # Column count reflows with the holder's width instead of a fixed 5,
        # so cards use the full window on a wide screen and don't get
        # clipped/cramped on a narrow one.
        self.col_count = 5
        self.grid_holder.bind('<Configure>', self._on_resize)

    def _on_resize(self, event) -> None:
        cols = max(1, event.width // _CARD_SLOT_WIDTH)
        if cols == self.col_count:
            return
        self.col_count = cols
        for i, card in enumerate(self._cards.values()):
            r, c = divmod(i, self.col_count)
            card.grid(row=r, column=c, padx=3, pady=3, sticky='n')

    def _toggle(self, _event=None) -> None:
        self._expanded = not self._expanded
        if self._expanded:
            self.caret.configure(text="▾")
            self.body.pack(fill='x', pady=(0, 6))
            if not self._loaded:
                self._load()
        else:
            self.caret.configure(text="▸")
            self.body.pack_forget()

    def _load(self) -> None:
        self._loaded = True
        threading.Thread(target=self._load_worker, daemon=True).start()

    def _load_worker(self) -> None:
        clips = gather_clips(self.info.path)
        labels = _load_labels_with_confidence(clips)
        self.app.root.after(0, self._on_scanned, clips, labels)

    def _on_scanned(self, clips: "list[Path]", labels: dict) -> None:
        # Unknown/unlabeled first — "that's what the user came for" (design
        # doc Section 7). Stable sort keeps each group in its original
        # (mtime) order, just splits unlabeled to the front.
        self._labels = labels
        self._clips = sorted(
            clips, key=lambda c: 0 if labels.get(c, (UNLABELED, 0.0))[0] == UNLABELED else 1)
        self._render_batch()

    def _matches_filter(self, clip: Path) -> bool:
        f = self.app.filter_var.get()
        if f == "ALL":
            return True
        label, _conf = self._labels.get(clip, (UNLABELED, 0.0))
        if f == "DETECTIONS":
            return label == UNLABELED
        if f == "AI-LABELED":
            return label != UNLABELED
        return True

    def _render_batch(self) -> None:
        """Render up to CARDS_PER_PAGE more cards that aren't already shown
        and match the current filter. Used for both the initial expand and
        the 'show more' button — there's only one rendering path."""
        if self.more_btn is not None:
            self.more_btn.destroy()
            self.more_btn = None
        lens = _lens_of(self.info)
        shown_clips = set(self._cards.keys())
        pending = [c for c in self._clips if c not in shown_clips and self._matches_filter(c)]
        batch = pending[:CARDS_PER_PAGE]
        row = len(self._cards)
        for i, clip in enumerate(batch):
            r, c = divmod(row + i, self.col_count)
            card = ClipCard(self.grid_holder, clip, lens, self.app.relabel_clip)
            card.grid(row=r, column=c, padx=3, pady=3, sticky='n')
            self._cards[clip] = card
        self._fetch_thumbnails(batch)
        matching_total = sum(1 for c in self._clips if self._matches_filter(c))
        remaining = matching_total - len(self._cards)
        if remaining > 0:
            self.more_btn = tk.Button(
                self.body, text=f"{min(remaining, CARDS_PER_PAGE)} more", font=pt.FS,
                bg=pt.BTNBG, fg=pt.TXTBR, relief='flat', bd=0, cursor='hand2',
                command=self._render_batch)
            self.more_btn.pack(anchor='w', padx=(20, 0), pady=4)
        if self._cards:
            self._empty_lbl.pack_forget()
        else:
            self._empty_var.set(
                f"No clips match the \"{self.app.filter_var.get()}\" filter."
                if self._clips else "No clips found in this collection.")
            self._empty_lbl.pack(anchor='w', padx=(20, 0), pady=6)

    def _fetch_thumbnails(self, clips: "list[Path]") -> None:
        for clip in clips:
            card = self._cards.get(clip)
            if card is None:
                continue
            label, conf = self._labels.get(clip, (UNLABELED, 0.0))
            card.set_label(label, conf)
            self.app.thumb_pool.submit(self._thumb_worker, clip)

    def _thumb_worker(self, clip: Path) -> None:
        # A clip belonging to a still-running AutoCollect session can be
        # read here mid-write (or mid the embed_clip_metadata ffmpeg remux
        # that follows it) — cv2 fails to decode a half-written file, which
        # would otherwise leave the card permanently stuck on "no preview"
        # even after the file finishes. Retry a couple of times first.
        from run_browser import make_thumbnail
        png = None
        for attempt in range(3):
            png = make_thumbnail(clip)
            if png:
                break
            if attempt < 2:
                time.sleep(0.6)
        # Duration is probed here too (another cv2 open) so the card's
        # constructor stays free of per-clip file I/O — see ClipCard.
        dur = _clip_duration_seconds(clip)
        self.app.root.after(0, self._apply_thumb, clip, png, dur)

    def _apply_thumb(self, clip: Path, png: "bytes | None", dur: float = 0.0) -> None:
        card = self._cards.get(clip)
        if card is not None:
            card.set_thumbnail(png)
            card.set_duration(dur)

    def reapply_filter(self) -> None:
        if not self._loaded:
            return
        for card in self._cards.values():
            card.destroy()
        self._cards.clear()
        if self.more_btn is not None:
            self.more_btn.destroy()
            self.more_btn = None
        self._render_batch()

    # -- session-level "..." menu actions --------------------------------
    def _sync_summary_ui(self) -> None:
        """Reflect self.info.summary_path/enhanced_path on the header (the
        "main line"): a play button once a summary exists, positioned just
        left of the "..." menu."""
        if self.info.summary_path:
            self.play_summary_btn.configure(
                text="▶ ENHANCED SUMMARY" if self.info.enhanced_path else "▶ SUMMARY")
            self.play_summary_btn.pack(side='right', before=self._menu_btn, padx=(0, 4))
        else:
            self.play_summary_btn.pack_forget()

    def _play_summary(self) -> None:
        path = self.info.enhanced_path or self.info.summary_path
        if not path:
            return
        try:
            open_video_player(path)
        except Exception as e:
            messagebox.showerror("Play failed", str(e))

    def _build_summary(self, on_done=None) -> bool:
        """Kick off a summary build. Returns whether it actually started —
        callers driving a batch (ClipVaultApp._build_all_summaries) need to
        know immediately if a build was skipped (already building/enhancing,
        no clips) since on_done will then never fire. on_done, if given, is
        called with the final ok bool once the build finishes; it also
        suppresses the "no clips" popup, which only makes sense for a
        single manual build."""
        if self._building or self._enhancing:
            return False
        clips = gather_clips(self.info.path)
        if not clips:
            if on_done is None:
                messagebox.showinfo("Build summary", "No clips in this session.")
            return False
        self._building = True
        self._build_on_done = on_done
        self.summary_status_var.set("building summary…")
        self.summary_progress.pack(side='right', before=self._menu_btn, padx=(0, 6))
        self.summary_progress.start(12)

        def log_cb(msg: str) -> None:
            try:
                self.app.root.after(0, lambda: self.summary_status_var.set(str(msg)[:70]))
            except tk.TclError:
                pass   # app closed mid-build (run_browser's copy guards the same way)

        def worker() -> None:
            out = self.info.path / SUMMARY_NAME
            ok, msg = build_summary_video(clips, out, log=log_cb)
            try:
                self.app.root.after(0, self._on_build_done, ok, msg, out)
            except tk.TclError:
                pass

        threading.Thread(target=worker, daemon=True).start()
        return True

    def _on_build_done(self, ok: bool, msg: str, out_path: Path) -> None:
        self._building = False
        if ok:
            self.info.summary_path = out_path
        # Widget updates before the callback, guarded: if this row was
        # destroyed while the build ran (deleted, or the list refreshed),
        # a bare TclError here would otherwise abort this callback before
        # cb(ok) fires and permanently wedge a Build All batch.
        try:
            self.summary_progress.stop()
            self.summary_progress.pack_forget()
            if ok:
                self.summary_status_var.set(
                    "✅ summary built" + (f" — {msg}" if msg != "ok" else ""))
            else:
                self.summary_status_var.set(f"❌ build failed: {msg}")
            self._sync_summary_ui()
        except tk.TclError:
            pass
        cb, self._build_on_done = self._build_on_done, None
        if cb is not None:
            cb(ok)

    def _enhance_summary(self) -> None:
        if self._building or self._enhancing:
            return
        src = self.info.summary_path
        if not src:
            messagebox.showinfo("Enhance", "Build the summary first.")
            return
        self._enhancing = True
        self.summary_status_var.set("enhancing summary…")
        self.summary_progress.pack(side='right', before=self._menu_btn, padx=(0, 6))
        self.summary_progress.start(12)

        def log_cb(msg: str) -> None:
            try:
                self.app.root.after(0, lambda: self.summary_status_var.set(str(msg)[:70]))
            except tk.TclError:
                pass

        def worker() -> None:
            out = self.info.path / ENHANCED_NAME
            ok, msg = enhance_summary_video(src, out, log=log_cb)
            try:
                self.app.root.after(0, self._on_enhance_done, ok, msg, out)
            except tk.TclError:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def _on_enhance_done(self, ok: bool, msg: str, out_path: Path) -> None:
        self._enhancing = False
        if ok:
            self.info.enhanced_path = out_path
        try:
            self.summary_progress.stop()
            self.summary_progress.pack_forget()
            if ok:
                self.summary_status_var.set("✅ enhanced summary built")
            else:
                self.summary_status_var.set(f"❌ enhance failed: {msg}")
            self._sync_summary_ui()
        except tk.TclError:
            pass

    def _delete_files(self) -> None:
        """Remove this session's folder + any matching AutoCollect
        downloads/ original file. No confirmation here — callers (the
        per-row menu and the app's bulk delete) own that."""
        import shutil
        shutil.rmtree(self.info.path)
        for orig in self.info.original_paths:
            try:
                orig.unlink()
            except OSError:
                pass

    def _delete_run(self) -> None:
        if self._building or self._enhancing:
            # ffmpeg is actively reading clips from / writing the summary
            # into this folder — an rmtree now would half-delete the session
            # before hitting the writer-locked file.
            messagebox.showinfo(
                "Delete run", "A summary is being built for this session — "
                "wait for it to finish (or restart the app) first.")
            return
        if not messagebox.askyesno(
                "Delete run", f"Permanently delete {self.info.display_name} and all its clips?"):
            return
        try:
            self._delete_files()
        except OSError as e:
            messagebox.showerror("Delete failed", str(e))
            return
        self.app._forget_row(self)
        self.destroy()


class ClipVaultApp:
    def __init__(self, root: tk.Tk):
        self.root = root
        self.root.title("PODS — Clip Vault")
        self.root.configure(bg=pt.BG)
        self.root.geometry("1100x760")
        self.thumb_pool = ThreadPoolExecutor(max_workers=THUMB_WORKERS)
        self.filter_var = tk.StringVar(value="ALL")
        self._rows: "list[SessionRow]" = []
        self._cache = load_cache()
        self._ai_label_running = False
        self._build_all_running = False
        self._build_all_queue: "list[SessionRow]" = []
        self._build_all_total = 0
        self._build_all_processed = 0
        self._build_all_succeeded = 0

        top = tk.Frame(root, bg=pt.BG); top.pack(fill='x', padx=12, pady=(10, 4))
        tk.Label(top, text="CLIP VAULT", font=pt.FT, fg=pt.CYAN, bg=pt.BG).pack(side='left')
        for opt in FILTER_OPTIONS:
            b = tk.Radiobutton(
                top, text=opt, variable=self.filter_var, value=opt, font=pt.FSB,
                fg=pt.TXT, bg=pt.BG, selectcolor=pt.PANEL, activebackground=pt.BG,
                activeforeground=pt.TXTBR, indicatoron=False, padx=10, pady=4,
                relief='flat', command=self._on_filter_changed)
            b.pack(side='left', padx=(14, 0))
        tk.Button(top, text="⟳ REFRESH", font=pt.FSB, bg=pt.BTNBG, fg=pt.TXTBR,
                 relief='flat', bd=0, cursor='hand2',
                 command=self.refresh).pack(side='right')
        self._ai_label_btn = tk.Button(
            top, text="\U0001f916 AI LABEL CLIPS", font=pt.FSB, bg=pt.BTNBG, fg=pt.CYAN,
            relief='flat', bd=0, cursor='hand2', command=self._ai_label_clips)
        self._ai_label_btn.pack(side='right', padx=(0, 8))
        self._build_all_btn = tk.Button(
            top, text="\U0001f3ac BUILD ALL SUMMARIES", font=pt.FSB, bg=pt.BTNBG, fg=pt.CYAN,
            relief='flat', bd=0, cursor='hand2', command=self._build_all_summaries)
        self._build_all_btn.pack(side='right', padx=(0, 8))
        self._delete_selected_btn = tk.Button(
            top, text="\U0001f5d1 DELETE SELECTED", font=pt.FSB, bg='#3b1e1e', fg='#fca5a5',
            activebackground='#7f1d1d', relief='flat', bd=0, cursor='hand2',
            state='disabled', command=self._delete_selected)
        self._delete_selected_btn.pack(side='right', padx=(0, 8))

        canvas = tk.Canvas(root, bg=pt.BG, highlightthickness=0)
        vsb = tk.Scrollbar(root, orient='vertical', command=canvas.yview)
        self.list_frame = tk.Frame(canvas, bg=pt.BG)
        self.list_frame.bind(
            '<Configure>', lambda e: canvas.configure(scrollregion=canvas.bbox('all')))
        list_window = canvas.create_window((0, 0), window=self.list_frame, anchor='nw')
        # Without this, list_frame (and everything packed with fill='x' inside
        # it, including each session's clip-card grid) sizes itself to its
        # own content width instead of the canvas's actual width, so wide
        # content — five columns of clip cards — gets cut off rather than
        # wrapping or using the full window.
        canvas.bind('<Configure>', lambda e: canvas.itemconfigure(list_window, width=e.width))
        canvas.configure(yscrollcommand=vsb.set)
        canvas.pack(side='left', fill='both', expand=True, padx=(12, 0), pady=4)
        vsb.pack(side='right', fill='y')
        canvas.bind('<Enter>', lambda e: canvas.bind_all(
            '<MouseWheel>', lambda ev: canvas.yview_scroll(int(-ev.delta / 120), 'units')))
        canvas.bind('<Leave>', lambda e: canvas.unbind_all('<MouseWheel>'))

        # Shown in place of the (otherwise blank) list whenever there's
        # nothing to show it instead — scanning, or genuinely no clips yet.
        self._empty_var = tk.StringVar(value="")
        self._empty_lbl = tk.Label(
            self.list_frame, textvariable=self._empty_var, font=pt.FSB,
            fg=pt.TXT, bg=pt.BG, anchor='w', justify='left', wraplength=600)

        self.refresh()

    def _on_filter_changed(self) -> None:
        for row in self._rows:
            row.reapply_filter()

    def _forget_row(self, row: "SessionRow") -> None:
        if row in self._rows:
            self._rows.remove(row)
        if not self._rows:
            self._empty_var.set(
                "No clips found. Run AutoCollect, or Detect File / Detect "
                "Folder in PODS Main, to create some — then hit ⟳ REFRESH.")
            self._empty_lbl.pack(fill='x', padx=6, pady=24)

    # -- multi-select bulk delete from the rollup -------------------------
    def _on_selection_changed(self) -> None:
        n = sum(1 for r in self._rows if r.select_var.get())
        if n > 0:
            self._delete_selected_btn.configure(
                text=f"\U0001f5d1 DELETE SELECTED ({n})", state='normal')
        else:
            self._delete_selected_btn.configure(
                text="\U0001f5d1 DELETE SELECTED", state='disabled')

    def _delete_selected(self) -> None:
        selected = [r for r in self._rows if r.select_var.get()]
        if not selected:
            return
        busy = [r for r in selected if r._building or r._enhancing]
        if busy:
            messagebox.showinfo(
                "Delete selected",
                "A summary is being built for: "
                + ", ".join(r.info.display_name for r in busy)
                + "\n\nWait for it to finish, then delete.")
            selected = [r for r in selected if r not in busy]
            if not selected:
                return
        total_clips = sum(r.info.clip_count for r in selected)
        names = "\n".join(f"  • {r.info.display_name}" for r in selected[:10])
        if len(selected) > 10:
            names += f"\n  … and {len(selected) - 10} more"
        if not messagebox.askyesno(
                "Delete selected",
                f"Permanently delete {len(selected)} collection(s) "
                f"({total_clips} clip(s) total)?\n\n{names}"):
            return
        # The actual filesystem work runs on a worker thread — rmtree over
        # several large collections can take seconds (HDD, antivirus), and
        # freezing the UI right after a destructive confirm invites a
        # force-kill mid-delete. Rows are only destroyed back on the main
        # thread once their files are actually gone.
        self._delete_selected_btn.configure(text="… deleting", state='disabled')

        def worker() -> None:
            deleted, errors = [], []
            for row in selected:
                try:
                    row._delete_files()
                    deleted.append(row)
                except OSError as e:
                    errors.append(f"{row.info.display_name}: {e}")
            self.root.after(0, finish, deleted, errors)

        def finish(deleted: "list[SessionRow]", errors: "list[str]") -> None:
            for row in deleted:
                self._forget_row(row)
                row.destroy()
            self._on_selection_changed()   # restores the button text/state
            if errors:
                messagebox.showerror("Some deletes failed", "\n".join(errors))

        threading.Thread(target=worker, daemon=True).start()

    # -- build summaries for every collection, skipping ones that already
    # have one -- one at a time (not in parallel: concurrent ffmpeg/NVENC
    # encodes fight over the same GPU encoder), reusing each row's own
    # _build_summary so its main-line progress readout works exactly like a
    # single manual build. ------------------------------------------------
    def _build_all_summaries(self) -> None:
        if self._build_all_running:
            return
        queue = [r for r in self._rows if not r.info.summary_path]
        if not queue:
            messagebox.showinfo("Build All Summaries",
                                "Every collection already has a summary.")
            return
        self._build_all_queue = queue
        self._build_all_total = len(queue)
        self._build_all_processed = 0
        self._build_all_succeeded = 0
        self._build_all_running = True
        self._build_all_btn.configure(state='disabled')
        self._build_all_next()

    def _build_all_next(self) -> None:
        if not self._build_all_queue:
            self._build_all_running = False
            self._build_all_btn.configure(
                text="\U0001f3ac BUILD ALL SUMMARIES", state='normal')
            messagebox.showinfo(
                "Build All Summaries",
                f"Done — built {self._build_all_succeeded}/{self._build_all_total} summaries.")
            return
        row = self._build_all_queue.pop(0)
        self._build_all_btn.configure(
            text=f"… building {self._build_all_processed + 1}/{self._build_all_total}")
        # Re-check right before use rather than trusting the snapshot taken
        # when the queue was built: the row may have been deleted, or
        # already gotten a summary from a manual build, in the meantime.
        if row not in self._rows or row.info.summary_path:
            self._build_all_processed += 1
            self.root.after(0, self._build_all_next)
            return
        started = row._build_summary(on_done=self._on_build_all_row_done)
        if not started:
            self._build_all_processed += 1
            self.root.after(0, self._build_all_next)

    def _on_build_all_row_done(self, ok: bool) -> None:
        self._build_all_processed += 1
        if ok:
            self._build_all_succeeded += 1
        self.root.after(0, self._build_all_next)

    def relabel_clip(self, clip: Path, new_label: str) -> None:
        """Store a manual correction the same way sky_label.DB.add_human_label
        would (source='corrected'). Best-effort: only touches the LOCAL DB,
        never the reference one."""
        try:
            import sky_label as core
            db = core.DB(SKYLABEL_LOCAL_DB)
            obj = db.get_object_by_path(str(clip.resolve()))
            if obj is None:
                return
            prev, _src, _conf = db.current_label(obj["id"])
            db.add_human_label(obj["id"], new_label, correction=True, prev_label=prev)
        except Exception:
            pass

    def _builds_in_flight(self) -> bool:
        return (self._build_all_running
                or any(r._building or r._enhancing for r in self._rows))

    def refresh(self) -> None:
        if self._builds_in_flight():
            # Rebuilding the list would destroy rows whose build workers are
            # still running (and orphan a Build All batch mid-chain).
            messagebox.showinfo(
                "Refresh", "A summary build is running — wait for it to "
                "finish, then refresh.")
            return
        for row in self._rows:
            row.destroy()
        self._rows.clear()
        self._empty_lbl.pack_forget()
        self._empty_var.set("Scanning for clips…")
        self._empty_lbl.pack(fill='x', padx=6, pady=24)
        threading.Thread(target=self._scan_worker, daemon=True).start()

    def _scan_worker(self) -> None:
        cache = dict(self._cache)
        infos = list(discover_runs(cache, force=False))
        save_cache(cache)
        infos.sort(key=lambda i: i.sort_date, reverse=True)
        self.root.after(0, self._on_scanned, infos)

    def _on_scanned(self, infos: "list[RunInfo]") -> None:
        self._empty_lbl.pack_forget()
        if not infos:
            self._empty_var.set(
                "No clips found. Run AutoCollect, or Detect File / Detect "
                "Folder in PODS Main, to create some — then hit ⟳ REFRESH.")
            self._empty_lbl.pack(fill='x', padx=6, pady=24)
            return
        for info in infos:
            row = SessionRow(self.list_frame, self, info)
            row.pack(fill='x')
            self._rows.append(row)

    # ------------------------------------------------------------------
    # AI LABEL CLIPS — batch-classifies every clip in the vault against
    # Billy's shipped reference model (moved here from PODS Main: this is
    # a clip-library operation, not a mission control). See
    # run_browser.run_classification()'s own docstring for the
    # reference/local database split and auto-trim behavior.
    # ------------------------------------------------------------------
    def _ai_label_clips(self) -> None:
        if self._ai_label_running:
            return
        cache = load_cache()
        infos = list(discover_runs(cache, force=False))
        save_cache(cache)
        clips: "list[Path]" = []
        for info in infos:
            clips.extend(gather_clips(info.path))
        if not clips:
            messagebox.showinfo("AI Label Clips", "No clips found.")
            return
        self._ai_label_running = True
        self._ai_label_btn.configure(text=f"… LABELING 0/{len(clips)}", state='disabled')
        threading.Thread(target=self._ai_label_worker, args=(clips,), daemon=True).start()

    def _ai_label_worker(self, clips: "list[Path]") -> None:
        def progress(done, total, phase):
            self.root.after(0, self._ai_label_progress, done, total)
        try:
            labels, status = run_classification(clips, progress_cb=progress)
        except Exception as e:
            self.root.after(0, self._ai_label_done, False, 0, str(e))
            return
        newly_labeled = sum(1 for lbl in labels.values() if lbl != UNLABELED)
        self.root.after(0, self._ai_label_done, True, newly_labeled, status)

    def _ai_label_progress(self, done: int, total: int) -> None:
        self._ai_label_btn.configure(text=f"… LABELING {done}/{total}")

    def _ai_label_done(self, ok: bool, labeled_count: int, status: str) -> None:
        self._ai_label_running = False
        self._ai_label_btn.configure(text="\U0001f916 AI LABEL CLIPS", state='normal')
        if not ok:
            messagebox.showerror("AI Label Clips", f"Labeling failed: {status}")
            return
        # Rebuild so every card's chip reflects the labels just written —
        # simplest correct option; refresh() already fully rebuilds on a
        # normal REFRESH click, so this isn't a new UX pattern. Skipped
        # silently if a summary build is in flight (refresh() would pop a
        # dialog and destroying rows would break the build): stale chips
        # until the next manual refresh beat a surprise popup.
        if not self._builds_in_flight():
            self.refresh()


def main() -> None:
    root = tk.Tk()
    ClipVaultApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
