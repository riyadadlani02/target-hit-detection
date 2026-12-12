# Master Control System v1.0

The range operator's console for flex-target hit detection. One card per lane shows the target with
every hit marked and scored. `master_control.py` is the console, `target_hits.py` the detector, and
`test_target_hits.py` the detector's self-check.

Not yet run on Windows. Everything below was written for the Toughbook FZ-40 and checked on macOS only.
Run `setup_windows.bat` on the Toughbook before a range day: it ends with the self-check, which must pass.

## Setup on the Toughbook (once)

1. Install Python 3.11 (64-bit) from python.org. Tick "Add python.exe to PATH" and "py launcher".
2. Copy this folder to the Toughbook, for example to `C:\MasterControl`.
3. Double-click `setup_windows.bat`. It needs internet this once. It:
   - makes a private Python environment in `.venv`;
   - installs the packages in `requirements.txt` (a few hundred MB to download, mostly PyTorch);
   - downloads Meta SAM 2.1 for hole outlines;
   - runs the self-check.
4. It ends with "Setup finished". If it says "SELF-CHECK FAILED", do not use it on the range.

After this the Toughbook works with no internet.

## Cameras

Each lane's camera is set in `lanes.json` under `"source"`:

- a camera on the NanoStation Wi-Fi link: its stream address, for example
  `"rtsp://user:password@192.168.1.21:554/stream1"` (the camera's manual gives the exact form);
- a USB camera: its number, `0` for the first;
- `null`: no camera on that lane yet;
- a video file name: replays a recording, which is useful for training and for checking a setup.

A live camera that drops off the Wi-Fi reconnects by itself every second.

## Running

Double-click `run_master_control.bat`. A minimised console window opens with the program. If the
program ever stops, its error message is in that window.

For each lane, before firing:

1. Setup, then pick the lane. On its camera picture, mark a box just inside the sheet, the ring centre,
   the outer ring's top, right, bottom and left as they look on screen, the head centre, then the
   outline of the figure. The camera can look up at the target from its base, and can be upside down:
   setup fits the printed rings and straightens each frame square-on to the sheet before detection.
   If the rings cannot be matched to the clicks, setup says so; mark them again.
2. Click "LaneId" on the card to enter the firer.
3. Start.

Configure > Target - Region Scores sets, for each target:

- the points for each region;
- the range in metres;
- the type of exercise:
  - Grouping classifies by group size;
  - General classifies by total score;
- whether a classification is shown.

Mode > Reset clears every lane so detection starts again from the beginning.

Trainees and the Configure lists are kept in `range.db`. Every hit is written to `hits.csv`.
Both sit beside `lanes.json`.
