# Privacy Guard

A Windows tray app that watches your webcam and hides your screen when someone else appears behind you. It learns which person in view is you, waits until another person has been there long enough to be more than a passer-by, and then minimizes every window so they see only the desktop.

Everything runs on your own computer. No camera images are uploaded, and nothing is saved unless you turn on snapshots.

## How it works

1. **Camera.** OpenCV reads the webcam at 10 frames per second (adjustable). If the camera drops out, for example after sleep, the app reopens it.
2. **Person detection.** A YOLO11 nano model (Ultralytics, about 6 MB) finds people in every second frame. It runs on an ordinary CPU; no graphics card is needed.
3. **Tracking.** A lightweight tracker matches people between frames by box overlap and distance, so each person keeps the same ID. The largest, most central person who stays in view for 5 checks in a row becomes the *primary user*: you.
4. **Intrusion decision.** Anyone else must be seen in 4 checks in a row and for at least half a second. Very small detections (under 1.5% of the picture) are ignored, and nothing triggers while your own track is lost, which avoids false alarms when you lean out of view.
5. **Privacy action.** Windows minimizes all application windows. Unlike Win + D, this never brings the windows back if it runs twice. A 5-second cooldown follows, and the tray icon and a notification tell you what happened.

The tray menu starts, pauses and restarts monitoring, shows the current status, opens the settings window and opens the data folder.

## Tech stack

- **Python 3.11+**
- **Ultralytics YOLO11 + PyTorch** for person detection
- **OpenCV** for the camera
- **PySide6 (Qt)** for the tray icon and settings window
- **pywin32** for the Windows desktop action, and the Windows registry for "start with Windows"
- **Streamlit** (optional) for a live camera preview with each person's box and role drawn on it
- **pytest**, **Ruff** and **GitHub Actions** for testing

## Project structure

```
privacy-guard/
├── src/privacy_guard/
│   ├── camera/           # webcam access
│   ├── detection/        # YOLO person detector, tracker, intrusion rules
│   ├── monitoring/       # background thread that runs the pipeline and reconnects the camera
│   ├── privacy/          # the Windows "show desktop" action
│   ├── configuration/    # typed, validated settings
│   ├── ui/               # tray app, settings window, Streamlit preview
│   └── utils/            # paths, logging, start with Windows
├── config/settings.yaml  # default settings
├── assets/icons/         # tray icons
├── scripts/              # build, preview and run helpers
└── tests/                # unit tests and a real-model test
```

## Getting started (Windows)

```bat
git clone https://github.com/Ramim-Siddiqui/privacy-guard.git
cd privacy-guard
python -m venv .venv
.venv\Scripts\activate

:: Optional: the CPU build of PyTorch keeps the download small
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

pip install -e .
privacy-guard
```

`python -m privacy_guard` starts it too. The Privacy Guard icon appears in the system tray, near the clock, and monitoring starts straight away.

On the first start the app downloads the `yolo11n.pt` weights (about 6 MB) into `%LOCALAPPDATA%\Privacy Guard\models`. After that it works offline.

If the camera cannot be opened, check **Windows Settings > Privacy & security > Camera** and make sure **Let desktop apps access your camera** is on.

### Live preview

To see what the app sees, with a box and a role for each person:

```bat
pip install -e ".[preview]"
python scripts\run_streamlit.py
```

The preview runs the real privacy action, so it will minimize its own browser window when a second person is confirmed.

## Settings

Open **Settings** from the tray menu. Changes are saved to `%LOCALAPPDATA%\Privacy Guard\config\settings.yaml`. If monitoring is running, the app offers to restart it so the changes take effect. The file is checked when it loads: an unknown setting or a wrong value is reported by name instead of being ignored.

| Setting | Default | Meaning |
|---|---|---|
| `camera.device_index` | `0` | Which camera to use |
| `camera.target_fps` | `10` | Frames read per second |
| `detection.confidence` | `0.50` | How sure the model must be that it sees a person |
| `detection.inference_interval` | `2` | Run detection on every Nth frame |
| `tracking.primary_confirmation_frames` | `5` | Checks in a row before someone becomes the primary user |
| `intrusion.consecutive_frames` | `4` | Checks in a row before another person triggers the action |
| `intrusion.minimum_visible_seconds` | `0.5` | How long the other person must be visible |
| `intrusion.cooldown_seconds` | `5.0` | Pause after each trigger |
| `privacy.play_sound` | `false` | Play a Windows sound when triggered |
| `privacy.save_snapshot` | `false` | Save a camera image of each trigger |
| `application.start_with_windows` | `false` | Start the app when you sign in |

Two environment variables help with testing: `PRIVACY_GUARD_CONFIG` points to a different settings file, and `PRIVACY_GUARD_DATA_DIR` moves all app data (settings, models, logs and snapshots) to another folder.

## Privacy

- Camera images are processed in memory and then dropped. Nothing is uploaded.
- The only network use is the one-time model download from the Ultralytics GitHub releases. Ultralytics' own anonymous usage analytics are switched off inside the app.
- Snapshots are off by default. If you turn them on, the images are saved only to `%LOCALAPPDATA%\Privacy Guard\snapshots`. They show whoever triggered the action, so tell the people around you.
- Logs in `%LOCALAPPDATA%\Privacy Guard\logs` record events such as "privacy action executed", never images. Each log file is capped at 5 MB.

## Tests

```bat
pip install -e ".[dev]"
pytest
```

The unit tests replace the camera, the model and Windows with fakes, so they never open your webcam or minimize your windows. They cover the settings checks, tracking, the intrusion rules, camera reconnects, the desktop action and start with Windows. When Ultralytics is installed, `tests/test_model_smoke.py` also runs the real YOLO model on a sample photo of two people and checks that the second person triggers the action.

GitHub Actions runs the unit tests on Windows with Python 3.11, 3.12 and 3.13, plus a full install with the real model, the Qt windows and the Streamlit preview.

## Building a Windows app

```bat
pip install -e ".[build]"
python scripts\build_windows.py
```

This uses PyInstaller to create `dist\PrivacyGuard\PrivacyGuard.exe`. Expect a large folder, because it bundles PyTorch.

## Limitations

- Windows only: the privacy action uses the Windows shell.
- The camera has to face you. Poor light lowers detection quality.
- The first person who stays in view long enough becomes the primary user. If you leave and someone else sits down, they become the primary user once your track expires.
- A person in a poster, photo or mirror behind you can count as a second person.
- The action minimizes windows; it does not lock the computer.

## License

All rights reserved. See [LICENSE](LICENSE).

The app depends on Ultralytics YOLO, which is licensed under AGPL-3.0. Anyone who shares a built version of this app with others must follow the AGPL or hold an Ultralytics Enterprise License.
