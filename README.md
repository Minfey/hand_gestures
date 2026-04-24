# hand_gestures

Webcam hand tracking with MediaPipe. Detects 21 landmarks per hand, classifies
gestures, fires predefined shell commands, and includes a gesture reaction
mini-game. Multi-person (up to N hands), async LIVE_STREAM inference, MJPG
high-FPS capture.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

First run auto-downloads the MediaPipe `hand_landmarker.task` model (~8 MB).

## Run

```bash
python hand_tracker.py                                 # defaults
python hand_tracker.py --fps 120 --hands 6             # 3 people, 120 fps request
python hand_tracker.py --det-conf 0.2 --redetect-ms 250  # aggressive multi-hand pickup
```

Keys: `q` quit · `g` toggle mini-game · `r` reset score.

## Gestures

**Single hand**: `fist`, `open_palm`, `point`, `peace`, `three`, `four`, `gun`,
`shaka`, `rock`, `ok`, `pinch`, `thumbs_up`, `thumbs_down`.

**Two-hand combos** (paired by proximity + opposite handedness): `double_fist`,
`clap`, `double_palm`, `heart`, `frame`, `double_peace`, `prayer`.

## Binding your own scripts

Edit `GESTURE_ACTIONS` in `hand_tracker.py`. Each value is a `subprocess` argv
list:

```python
GESTURE_ACTIONS = {
    "open_palm": ["open", "-a", "Spotify"],
    "fist":      ["osascript", "-e", "tell app \"Spotify\" to pause"],
    "peace":     ["bash", "/path/to/my_script.sh"],
}
```

A gesture must be held stable for `HOLD_FRAMES` frames and has a 2-second
per-gesture cooldown. Actions are suppressed while the mini-game is active.

## Mini-game

Press `g`. A random target gesture appears in the top banner — match it within
5 seconds for `+1`, miss for `-1`. Press `r` to reset, `g` again to exit.
