"""
Hand landmark detection + gesture-triggered scripts + mini-game.
Async LIVE_STREAM inference, multi-person, high-FPS capture.

Setup:
    python3 -m venv venv
    source venv/bin/activate
    pip install mediapipe opencv-python

Run:
    python hand_tracker.py
    python hand_tracker.py --fps 120 --width 1280 --height 720 --hands 6

Keys:
    q  quit
    g  toggle gesture reaction mini-game
    r  reset game score

Notes on FPS:
- The script requests the camera at the given FPS using MJPG. The actual rate
  depends on your camera — most built-in MacBook cams cap at 30–60 fps. The
  script prints what the driver reports and shows measured FPS on the HUD.
- Inference runs async on a background thread (LIVE_STREAM mode), so capture and
  display are not blocked by the model. Overlays show the most recent result.
"""

import argparse
import math
import os
import random
import subprocess
import threading
import time
import urllib.request
from collections import deque

import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

MODEL_URL = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

# --- Landmark indices ---
WRIST = 0
THUMB_IP, THUMB_TIP = 3, 4
INDEX_MCP, INDEX_PIP, INDEX_TIP = 5, 6, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP = 9, 10, 12
RING_MCP, RING_PIP, RING_TIP = 13, 14, 16
PINKY_MCP, PINKY_PIP, PINKY_TIP = 17, 18, 20

FINGER_JOINTS = [
    (INDEX_TIP, INDEX_PIP, INDEX_MCP),
    (MIDDLE_TIP, MIDDLE_PIP, MIDDLE_MCP),
    (RING_TIP, RING_PIP, RING_MCP),
    (PINKY_TIP, PINKY_PIP, PINKY_MCP),
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

HAND_COLORS = [
    (0, 220, 0), (220, 120, 0), (200, 0, 200), (0, 200, 220),
    (220, 220, 0), (220, 0, 120),
]


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        print(f"Downloading hand landmarker model to {MODEL_PATH} ...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("  done.")


# --- Geometry helpers ---
def dist(a, b):
    return math.hypot(a.x - b.x, a.y - b.y)


def palm_size(lm):
    return dist(lm[WRIST], lm[MIDDLE_MCP]) or 1e-6


def centroid(lm):
    return (sum(p.x for p in lm) / len(lm), sum(p.y for p in lm) / len(lm))


def fingers_up(lm, handedness):
    extended = [lm[tip].y < lm[pip].y for tip, pip, _ in FINGER_JOINTS]
    if handedness == "Right":
        thumb = lm[THUMB_TIP].x < lm[THUMB_IP].x
    else:
        thumb = lm[THUMB_TIP].x > lm[THUMB_IP].x
    return [thumb] + extended


def classify_hand(lm, handedness):
    flags = fingers_up(lm, handedness)
    t, i, m, r, p = flags
    scale = palm_size(lm)

    if dist(lm[THUMB_TIP], lm[INDEX_TIP]) < 0.35 * scale and m and r and p:
        return "ok"
    if dist(lm[THUMB_TIP], lm[INDEX_TIP]) < 0.35 * scale and not (m or r or p):
        return "pinch"
    if t and p and not (i or m or r):
        return "shaka"
    if i and p and not (m or r):
        return "rock"
    if t and not (i or m or r or p):
        return "thumbs_up" if lm[THUMB_TIP].y < lm[WRIST].y else "thumbs_down"
    if not any(flags):
        return "fist"
    if all(flags):
        return "open_palm"
    if i and not (m or r or p):
        return "point"
    if i and m and not (r or p):
        return "peace"
    if i and m and r and not p:
        return "three"
    if i and m and r and p and not t:
        return "four"
    if t and i and not (m or r or p):
        return "gun"
    return None


def classify_combo(h1, h2):
    lL, gL = h1["lm"], h1["gesture"]
    lR, gR = h2["lm"], h2["gesture"]
    scale = (palm_size(lL) + palm_size(lR)) / 2
    if gL == "fist" and gR == "fist":
        return "double_fist"
    if gL == "open_palm" and gR == "open_palm":
        if dist(lL[MIDDLE_MCP], lR[MIDDLE_MCP]) < 1.5 * scale:
            return "clap"
        return "double_palm"
    if dist(lL[INDEX_TIP], lR[INDEX_TIP]) < 0.5 * scale and dist(lL[THUMB_TIP], lR[THUMB_TIP]) < 0.8 * scale:
        return "heart"
    if gL in ("gun", "point") and gR in ("gun", "point"):
        return "frame"
    if gL == "peace" and gR == "peace":
        return "double_peace"
    if dist(lL[MIDDLE_MCP], lR[MIDDLE_MCP]) < 0.7 * scale and dist(lL[INDEX_TIP], lR[INDEX_TIP]) < 0.7 * scale:
        return "prayer"
    return None


GESTURE_ACTIONS = {
    "open_palm":    ["say", "hello"],
    "fist":         ["say", "stop"],
    "peace":        ["say", "peace"],
    "point":        ["say", "pointing"],
    "three":        ["say", "three"],
    "four":         ["say", "four"],
    "shaka":        ["say", "shaka"],
    "gun":          ["say", "bang"],
    "rock":         ["say", "rock on"],
    "ok":           ["say", "okay"],
    "pinch":        ["say", "pinch"],
    "thumbs_up":    ["say", "nice"],
    "thumbs_down":  ["say", "boo"],
    "double_fist":  ["say", "double fist"],
    "clap":         ["say", "clap"],
    "double_palm":  ["say", "double palm"],
    "heart":        ["say", "love"],
    "frame":        ["say", "framed"],
    "double_peace": ["say", "double peace"],
    "prayer":       ["say", "prayer"],
}

COOLDOWN_SEC = 2.0
HOLD_FRAMES = 6


# --- Mini-game ---
GAME_POOL = [
    "open_palm", "fist", "peace", "point", "three", "four",
    "rock", "ok", "thumbs_up", "thumbs_down", "gun", "shaka",
]
GAME_DURATION_PER_TARGET = 5.0


class Game:
    def __init__(self):
        self.active = False
        self.score = 0
        self.best = 0
        self.target = None
        self.deadline = 0.0
        self.flash = None

    def toggle(self):
        self.active = not self.active
        if self.active:
            self._new_target()
        else:
            self.best = max(self.best, self.score)

    def reset(self):
        self.best = max(self.best, self.score)
        self.score = 0
        if self.active:
            self._new_target()

    def _new_target(self):
        prev = self.target
        pool = [g for g in GAME_POOL if g != prev] or GAME_POOL
        self.target = random.choice(pool)
        self.deadline = time.monotonic() + GAME_DURATION_PER_TARGET

    def update(self, current):
        if not self.active:
            return
        now = time.monotonic()
        if self.target in current:
            self.score += 1
            self.flash = ("hit", now + 0.35)
            self._new_target()
        elif now >= self.deadline:
            self.score = max(0, self.score - 1)
            self.flash = ("miss", now + 0.35)
            self._new_target()

    def draw(self, frame):
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 90), (30, 30, 30), -1)
        remaining = max(0.0, self.deadline - time.monotonic())
        cv2.putText(frame, f"TARGET: {self.target}", (16, 38),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 255, 255), 2)
        cv2.putText(frame, f"Score: {self.score}   Best: {max(self.best, self.score)}",
                    (16, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        bar_w = int((remaining / GAME_DURATION_PER_TARGET) * (w - 32))
        cv2.rectangle(frame, (16, 82), (16 + bar_w, 88), (0, 200, 0), -1)
        if self.flash and time.monotonic() < self.flash[1]:
            color = (0, 255, 0) if self.flash[0] == "hit" else (0, 0, 255)
            cv2.rectangle(frame, (0, 0), (w, h), color, 12)


# --- Drawing ---
def draw_hand(frame, lm, color, label):
    h, w = frame.shape[:2]
    pts = [(int(p.x * w), int(p.y * h)) for p in lm]
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, pts[a], pts[b], color, 2)
    for x, y in pts:
        cv2.circle(frame, (x, y), 3, (0, 0, 255), -1)
    cv2.putText(frame, label, (pts[WRIST][0] - 40, pts[WRIST][1] + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)


def pair_hands_for_combos(hands):
    pairs, used, candidates = [], set(), []
    for i in range(len(hands)):
        for j in range(i + 1, len(hands)):
            ci, cj = centroid(hands[i]["lm"]), centroid(hands[j]["lm"])
            d = math.hypot(ci[0] - cj[0], ci[1] - cj[1])
            scale = (palm_size(hands[i]["lm"]) + palm_size(hands[j]["lm"])) / 2
            if d < 4.0 * scale and hands[i]["handedness"] != hands[j]["handedness"]:
                candidates.append((d, i, j))
    candidates.sort()
    for _, i, j in candidates:
        if i in used or j in used:
            continue
        pairs.append((hands[i], hands[j]))
        used.add(i); used.add(j)
    return pairs


# --- Async inference state ---
class InferenceState:
    def __init__(self):
        self.lock = threading.Lock()
        self.latest = None  # (landmarks_list, handedness_list)
        self.last_ts = 0

    def set(self, result, ts):
        if ts < self.last_ts:
            return
        self.last_ts = ts
        lms = list(result.hand_landmarks) if result and result.hand_landmarks else []
        hds = list(result.handedness) if result and result.handedness else []
        with self.lock:
            self.latest = (lms, hds)

    def get(self):
        with self.lock:
            return self.latest


def build_landmarker(num_hands, state, det_conf, track_conf):
    def _cb(result, image, timestamp_ms):
        state.set(result, timestamp_ms)
    options = mp_vision.HandLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
        running_mode=mp_vision.RunningMode.LIVE_STREAM,
        num_hands=num_hands,
        min_hand_detection_confidence=det_conf,
        min_hand_presence_confidence=det_conf,
        min_tracking_confidence=track_conf,
        result_callback=_cb,
    )
    return mp_vision.HandLandmarker.create_from_options(options)


def open_camera(index, width, height, fps):
    # AVFoundation on macOS; fallback to default.
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)  # minimize latency
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hands", type=int, default=4)
    ap.add_argument("--fps", type=int, default=120)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--det-conf", type=float, default=0.3, help="detection confidence (lower = more hands, more false positives)")
    ap.add_argument("--track-conf", type=float, default=0.3)
    ap.add_argument("--redetect-ms", type=int, default=400, help="force redetection interval to catch missed hands")
    args = ap.parse_args()

    ensure_model()

    cap = open_camera(args.camera, args.width, args.height, args.fps)
    if not cap.isOpened():
        raise SystemExit("Could not open webcam. Grant camera permission in System Settings > Privacy & Security > Camera.")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    actual_fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"Camera reports: {actual_w}x{actual_h} @ {actual_fps:.1f} fps (requested {args.width}x{args.height} @ {args.fps})")
    print(f"num_hands={args.hands}  det_conf={args.det_conf}  track_conf={args.track_conf}")

    state = InferenceState()
    landmarker = build_landmarker(args.hands, state, args.det_conf, args.track_conf)

    recent = deque(maxlen=HOLD_FRAMES)
    last_fired = {}
    game = Game()

    t0 = time.monotonic()
    frame_times = deque(maxlen=60)
    last_redetect = 0
    last_hand_count = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        ts_ms = int((time.monotonic() - t0) * 1000)

        # Submit frame asynchronously. Inference result comes back via callback.
        try:
            landmarker.detect_async(mp_img, ts_ms)
        except Exception:
            pass

        # Periodically rebuild landmarker if we're seeing fewer hands than requested
        # (tracking in LIVE_STREAM mode sticks to whatever it first detected — rebuilding
        # forces the detector to re-scan the full frame).
        if (ts_ms - last_redetect > args.redetect_ms and last_hand_count < args.hands):
            last_redetect = ts_ms
            try:
                landmarker.close()
            except Exception:
                pass
            landmarker = build_landmarker(args.hands, state, args.det_conf, args.track_conf)

        # Render using the latest async result (may be 1-2 frames stale)
        latest = state.get()
        hands = []
        if latest:
            lms_list, hds_list = latest
            for idx, (lm, hd) in enumerate(zip(lms_list, hds_list)):
                raw = hd[0].category_name
                handedness = "Right" if raw == "Left" else "Left"
                gesture = classify_hand(lm, handedness)
                hands.append({
                    "lm": lm,
                    "handedness": handedness,
                    "gesture": gesture,
                    "color": HAND_COLORS[idx % len(HAND_COLORS)],
                })
        last_hand_count = len(hands)

        for h in hands:
            draw_hand(frame, h["lm"], h["color"], f"{h['handedness']}: {h['gesture'] or '-'}")

        combos = []
        for h1, h2 in pair_hands_for_combos(hands):
            c = classify_combo(h1, h2)
            if c:
                combos.append(c)
                ch, cw = frame.shape[:2]
                c1, c2 = centroid(h1["lm"]), centroid(h2["lm"])
                cv2.line(frame, (int(c1[0] * cw), int(c1[1] * ch)),
                         (int(c2[0] * cw), int(c2[1] * ch)), (255, 255, 0), 2)

        current = set([h["gesture"] for h in hands if h["gesture"]] + combos)
        game.update(current)

        recent.append(frozenset(current))
        stable = set()
        if len(recent) == HOLD_FRAMES:
            stable = set.intersection(*[set(s) for s in recent])
        if not game.active:
            now = time.monotonic()
            for g in stable:
                if g in GESTURE_ACTIONS and now - last_fired.get(g, 0) >= COOLDOWN_SEC:
                    last_fired[g] = now
                    print(f"[fire] {g} -> {GESTURE_ACTIONS[g]}")
                    try:
                        subprocess.Popen(GESTURE_ACTIONS[g])
                    except Exception as e:
                        print(f"  failed: {e}")

        # FPS measurement
        now = time.monotonic()
        frame_times.append(now)
        fps = 0.0
        if len(frame_times) >= 2:
            fps = (len(frame_times) - 1) / (frame_times[-1] - frame_times[0])

        hud = ", ".join(sorted(current)) if current else "-"
        cv2.putText(frame, hud, (12, frame.shape[0] - 44),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(frame,
                    f"hands: {len(hands)}/{args.hands}  fps: {fps:.1f}  |  g=game  r=reset  q=quit",
                    (12, frame.shape[0] - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        if game.active:
            game.draw(frame)

        cv2.imshow("hand tracker", frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("g"):
            game.toggle()
        elif key == ord("r"):
            game.reset()

    cap.release()
    cv2.destroyAllWindows()
    try:
        landmarker.close()
    except Exception:
        pass


if __name__ == "__main__":
    main()
