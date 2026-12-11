"""
app.engine — importable, GUI-free pieces of the ProPixel research suite.

Phase 1 of the PODS refactor (see PODS_Design_Document_v1.1.pdf, Section 12)
pulls reusable logic out of the historically monolithic scripts so future
modules (PODS Main, Clip Vault, AI Labeler, Installer/Wizard) can import it
directly instead of reaching into a Tkinter-heavy top-level script.

Each script that used to own this code (dcnt.py, PODS.py, sky_label.py)
still re-exports the same names at the same place, so every existing
entry point and .bat launcher keeps working unchanged.
"""
