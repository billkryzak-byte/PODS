# PODS — ProPixel Optical Detection System

PODS drives a **Dwarf 3** smart telescope from a Windows PC to watch the sky,
detect and follow objects (aircraft, satellites, faint few-pixel targets, flashes
and streaks), record them, and build a labeled dataset from what it collects.

It talks to the Dwarf 3 directly over its Wi-Fi (STA mode) WebSocket/protobuf
API and reads both of its live video streams over RTSP (TELE and WIDE).

## Applications

| Launcher | What it does |
|---|---|
| `PODS Main.bat` | The main console: scope control (joystick, speed, focus, GOTO, gamepad), live TELE and WIDE video, **Safety Management** (Sun Safety on/off and Sun Safe settings), **SKY TRACK** (watch, lock and follow) and an activity feed with STOP ALL. Recorded clips open in Clip Vault from the CLIP RUNS button in the top bar. |
| `First-Flight Wizard.bat` | First-run setup: putting the Dwarf in STA mode, finding its IP on the network, and a live connection checklist. PODS Main opens it automatically if it has no remembered IP. |
| `Clip Vault.bat` | Browse recorded runs and individual detected clips, with thumbnails, tags and playback. |
| `Video Analyzer.bat` | Forensic single-video player with a motion-vector trail overlay; exports the overlay burned into a new video. |
| `PODS Main (debug).bat` | Same as PODS Main, but writes a startup log (`pods_launch_debug.log`) and keeps the window open, for diagnosing launch problems. |

Command-line tools in `app/`:

- `sky_label.py` / `sky_label_gui.py`: labeling workbench. A triage classifier auto-labels known objects and routes unknowns to a human review queue; corrected labels retrain it.
- `sky_vlm.py`: optional local vision-language model that proposes candidate labels for a human to accept or reject.
- `sky_track_replay.py`: run the SKY TRACK detector/tracker on a recorded video, with no telescope. Useful for tuning.
- `tools_ircut.py`: read or set the TELE IR-cut filter alongside a running PODS.

## Requirements

- Windows 10 or 11
- Python 3.11 to 3.14 on `PATH`
- A Dwarf 3 on the same network as the PC (STA mode)
- An NVIDIA GPU is recommended. Without one, PODS runs on the CPU, more slowly, especially AI labeling.

## Install

1. Install Python from <https://www.python.org/downloads/> and tick **Add python.exe to PATH**.
2. Run `install.bat`.

The installer checks the system, creates a local `.venv`, installs PyTorch
(CUDA 12.8 for RTX 50-series, CUDA 12.1 for older NVIDIA cards, otherwise CPU),
installs `requirements-base.txt` and `requirements-optional.txt`, and creates
Desktop and Start-menu shortcuts. It can resume if interrupted.

To remove PODS, run `Uninstall.bat`. **It deletes this whole folder, including
captured recordings and the label database**, so copy out anything you want to keep first.

## SKY TRACK

SKY TRACK (a card in PODS Main) watches the TELE field, locks on when a moving
object is confirmed, steers the Dwarf to keep it centred, records it, then
returns to the watch spot and re-arms.

- **ARM WATCH / DISARM** starts and stops it. **CALIBRATE** measures how the image moves when the mount moves; run it with clouds or a landmark in view before relying on tracking.
- Detects bright points, coloured navigation lights and dark silhouettes (jets against daytime sky). Stars are rejected: a track whose target is never seen moving is ended as "stationary (star)".
- A target that flies in and then hovers stays tracked.
- When the target passes behind clutter such as tree branches, SKY TRACK stops accepting measurements and coasts on the predicted path for up to 4 s, then picks the target up again if it reappears.
- It will not lock onto a cloud: before locking, it checks whether the sky texture around the candidate moves with it. Once locked, a track can still drift onto a cloud.
- A picture-in-picture crop of the tracked object is shown bottom-right in the TELE view.
- Moving the mount by hand while armed pauses SKY TRACK; it re-arms about 1.5 s after the slew stops, with the new position as the watch spot.
- Each track is saved to `app/TrackRuns/run_<date>_<time>/` as an MP4 plus a CSV of measurements.
- Settings and calibration are stored in `app/sky_track_config.json`.

### Sun guard

The TELE camera must never point at the Sun. PODS finds the Sun in the WIDE
view (a clipped core surrounded by bright sky in every direction) and draws
rings around it there:

| Ring | Rule |
|---|---|
| 4° (red) | If the TELE aim comes this close, PODS ends any track and slews directly away from the Sun until it is 15° clear, then stops and disarms. |
| 6° (amber) | No arming, and no tracking motion towards the Sun. |

PODS also reads the WIDE camera's live auto-exposure. The real Sun forces it
to its minimum (index 0); a sunlit white fence measured index 6 (12 Dec 2026).
A bright patch seen while the exposure is above index 2 is not treated as the
Sun. If the reading is missing, old, or has just been falling, the patch is
treated as the Sun.

Two image tests reject sunlit white walls that also drive the exposure to its
minimum: the Sun's glare fades with distance from its core (a wall stays flat
white), and a strip narrower than the Sun's disc is not the Sun.

**Automatic moves** (return to the watch spot, GOTO, HOME, ZENITH, AUTO CAL)
are capped at a slow speed while the Sun is up, checked ten times a second,
and stopped if the Sun comes within 10° of the aim. AUTO CAL drives the slant
down first, so its long azimuth sweep looks at the ground.

**Pointing.** With the site's latitude and longitude set in Safety Management,
PODS knows where the Sun is. The first unmistakable view of the Sun in WIDE
anchors the mount's dead-reckoned heading. After that a bright patch more than
20° from the Sun's position is not treated as the Sun, the return to the watch
spot is routed to stay 14° from the Sun (or refused if it cannot), and when
the Sun is more than 3° below the horizon nothing is treated as the Sun and
automatic moves run at full speed. **SUN CALIBRATE** in Safety Management sets
the mount's true heading and slant from the Sun: aim so the Sun is in the WIDE
view (outside the red ring), let the mount stop, and press it. **Dwarf faces** (same card) is the compass bearing the
Dwarf points at with its pan centred, so it does not have to face north; it is
remembered and AUTO CAL uses it. PODS starts AUTO CAL after each connect,
and SKY TRACK will not arm with Move mount until pointing is calibrated.

**AIRCRAFT** (right rail) lists aircraft over the site from ADS-B and has an
aircraft tracking mode. Positions come from adsb.lol; the request is made with
the site rounded to 0.1 deg (about 10 km), every 3 s while the list is on, and
bearing, height above the horizon and range are worked out locally
(`engine/adsb.py`). **TRACK AIRCRAFT** picks the highest eligible aircraft,
slews ahead of it on a Sun-safe path, records, and lets SKY TRACK lock on when
it flies into the TELE field; then it goes to the next one. Aircraft within
20 deg of the Sun are never chosen. Whether the aircraft shows up in the
2.9 deg TELE field depends on pointing accuracy (dead reckoning, a few
degrees), so SUN CALIBRATE first and expect misses. Aircraft in the WIDE field
are labelled on it, and a yellow rectangle on WIDE marks the TELE field
(drawn at the WIDE centre; the offset between the two lenses is not measured).

If the WIDE feed is lost, PODS stops rather than moves. Each time the guard
acts, it saves the WIDE frame it acted on to `app/TrackRuns/sun_guard/`.
Ring sizes assume a 45° WIDE field of view, which has not been verified.

The three distances (move away inside, no arming inside, move away until) are
set in the **Safety Management** card in PODS Main and are remembered. The
same card has the **Sun Safety** On/Off switch. Off means SKY TRACK does not
stop, move away or refuse to arm for the Sun; the Sun is still circled in the
WIDE view, labelled SUN SAFETY OFF. It asks for confirmation, and is always
On again when PODS starts.

## Repository layout

```
install.bat, *.bat      launchers and installer entry point
tools/install_gui.py    installer (stdlib only)
app/                    applications (see above)
app/engine/             GUI-free modules: Dwarf protocol, network discovery,
                        sky tracker, label database, video I/O, export
app/tests/              unit tests and offline evaluation scripts
assets/                 logo and icon
```

## Tests

From `app/`:

```
..\.venv\Scripts\python.exe -m unittest tests.test_sky_tracker -v
```

These run without a telescope or camera.

## Not in this repository

Recordings, downloads, track clips, the label database, trained model files,
local settings (`app/config.json`, `app/ip_history.json`) and the Python
environment stay on the local machine (see `.gitignore`).
