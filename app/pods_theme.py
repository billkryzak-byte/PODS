#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pods_theme — visual language for the PODS Main shell (design doc v1.1,
Section 1 "Design principles" + Section 12 "Corner style" decision).

Builds on dcnt.py's existing dark palette (already near-black blue) rather
than replacing it, since do.py/dcnt.py's own screens keep their current
look unchanged in this phase. This module adds the pieces the doc calls
for that don't exist yet: a cyan glow accent distinct from dcnt's blue
ACCENT, and bigger type for the "one big obvious action" buttons.

Hard 90-degree corners: every widget here is either a plain tk widget
(already square) or drawn with Canvas.create_rectangle (no rounded
corners available in Tkinter anyway) — so "no rounded rectangles
anywhere" is satisfied by construction, not by a special flag.
"""

from __future__ import annotations

import dcnt

# Reused as-is from dcnt's palette (already "near-black blue").
BG = dcnt.BG
PANEL = dcnt.PANEL
BTNBG = dcnt.BTNBG
BTNFG = dcnt.BTNFG
BTNACT = dcnt.BTNACT
TXT = dcnt.TXT
TXTBR = dcnt.TXTBR
CARD_BORDER = '#1f2937'
THUMB_BG = '#0f172a'

# Status semantics (Section 1): green = good, amber = working, red = stop.
GREEN = dcnt.GREEN
AMBER = dcnt.ORANGE
RED = dcnt.RED
PURPLE = dcnt.PURPLE

# New: cyan glow accent for the "one big obvious action" surfaces (joystick,
# mission bar, active-state highlights) — distinct from dcnt's blue ACCENT,
# which stays as-is on dcnt/do.py's own screens.
CYAN = '#22d3ee'
CYAN_DIM = '#0e7490'
CYAN_GLOW_BORDER = '#155e63'

# Disabled / greyed-out state (interlock matrix, Section 6).
DISABLED_BG = '#1e293b'
DISABLED_FG = '#475569'

FM = dcnt.FM    # Consolas 11 bold — section labels
FT = dcnt.FT    # Consolas 13 bold — titles
FL = dcnt.FL    # Consolas 10 — body
FS = dcnt.FS    # Consolas 9 — small
FSB = dcnt.FSB  # Consolas 9 bold — small bold

# Bigger type for the "one big obvious action per moment" buttons/cards —
# the whole point is these read at a glance from arm's length in the dark.
F_ACTION = ('Consolas', 14, 'bold')
# Compact variant for secondary/utility buttons (e.g. the action dock's 2x2
# grid) — those are frequent small taps, not the one big obvious action.
F_ACTION_SM = ('Consolas', 10, 'bold')
F_MISSION = ('Consolas', 16, 'bold')
F_CARD_LABEL = ('Consolas', 9)
F_CARD_VALUE = ('Consolas', 15, 'bold')

# Futuristic/HUD-style type — Agency FB ships with Windows and reads as
# angular sci-fi readout text, distinct from F_ACTION (used elsewhere for
# ordinary big buttons like VIEW CLIPS/EXPORT ZIP, which stays Consolas).
F_HUD = ('Agency FB', 14, 'bold')       # Focus + cycles-count readouts
F_HUD_BTN = ('Agency FB', 14, 'bold')   # START / STOP REC / STOP ALL
