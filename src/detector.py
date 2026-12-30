import http.client
import itertools
import os
import ssl
import threading
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"
MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
    "selfie_segmenter.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_segmenter/float16/latest/selfie_segmenter.tflite",
    "yolov8n.pt": "https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt",
}
FRIENDLY_NAMES = {"cup": "mug", "cell phone": "phone", "remote": "remote control"}
TABLE_OBJECTS = ["cup", "bottle", "cell phone", "book", "remote", "mouse", "keyboard",
                 "scissors", "spoon", "fork", "bowl", "banana", "apple", "orange"]
PALM_IDS = [0, 5, 9, 13, 17]
_download = threading.Lock()


def friendly(name):
    return FRIENDLY_NAMES.get(name, name)


def ensure_model(name):
    path = MODEL_DIR / name
    with _download:
        if not path.exists():
            MODEL_DIR.mkdir(exist_ok=True)
            partial = path.with_suffix(".part")
            partial.write_bytes(_fetch(MODEL_URLS[name]))
            os.replace(partial, path)
    return path


@dataclass
class Hand:
    points: np.ndarray
    aspect: float = 16 / 9
    others: tuple = ()
    world: np.ndarray = None    # 3D joint positions, so finger poses survive a tilted hand
    label: str = ""             # what the model calls this hand
    side: str = ""              # which of your hands it is: "Left" or "Right"

    @property
    def shape(self):
        """Best points for judging finger poses."""
        return self.square if self.world is None else self.world

    @property
    def square(self):
        """Points in units of frame height, so distances are not stretched."""
        return self.points * np.array([self.aspect, 1.0])

    @property
    def palm_center(self):
        return self.points[PALM_IDS].mean(axis=0)

    @property
    def wrist(self):
        return self.points[0]

    @property
    def grasp_point(self):
        return (self.points[4] + self.points[8]) / 2


@dataclass
class Detection:
    name: str
    box: np.ndarray
    confidence: float


def _fetch(url, tries=4):
    """Downloads a model, trying again if the connection drops."""
    context = None
    for attempt in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60, context=context) as response:
                return response.read()
        except (OSError, http.client.HTTPException) as exc:
            if attempt == tries - 1:
                raise RuntimeError(f"Could not download {url}. Check the internet, or copy the file "
                                   f"into the models folder yourself. ({exc})") from exc
            import certifi
            context = ssl.create_default_context(cafile=certifi.where())
            time.sleep(2 * (attempt + 1))


def mp_image(bgr, widest=640):
    import mediapipe as mp
    if bgr.shape[1] > widest:
        bgr = cv2.resize(bgr, (widest, round(bgr.shape[0] * widest / bgr.shape[1])), interpolation=cv2.INTER_AREA)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


BRIDGE = 0.25   # seconds a hand is remembered through a missed or blurred picture


def user_side(label, mirrored, swap=False):
    """The model names hands the opposite way round in a mirrored (selfie) picture."""
    if not label:
        return ""
    if mirrored != swap:
        return "Left" if label == "Right" else "Right"
    return label


def _gap(hand):
    views = (hand.square, hand.shape)
    return max(np.linalg.norm(p[4] - p[8]) / max(np.linalg.norm(p[9] - p[0]), 1e-6) for p in views)


class HandDetector:
    def __init__(self):
        from mediapipe.tasks.python import BaseOptions, vision
        model = ensure_model("hand_landmarker.task").read_bytes()
        self._landmarker = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model),
            running_mode=vision.RunningMode.VIDEO, num_hands=1,   # a second hand doubles the delay
            min_hand_detection_confidence=0.35, min_hand_presence_confidence=0.35,
            min_tracking_confidence=0.35))
        self._stamp = 0
        self._last_palm = None
        self._seen = 0.0
        self._previous = []
        self._held = None

    def __call__(self, frame):
        self._stamp = max(self._stamp + 1, int(frame.t * 1000))
        h, w = frame.image.shape[:2]
        found = self._landmarker.detect_for_video(mp_image(frame.image), self._stamp)
        hands = [Hand(np.array([[p.x, p.y] for p in marks]), w / h,
                      world=np.array([[p.x, p.y, p.z] for p in world]), label=sides[0].category_name)
                 for marks, world, sides in zip(found.hand_landmarks, found.hand_world_landmarks, found.handedness)]
        if frame.t - self._seen > 0.5:
            self._last_palm, self._previous = None, []
        if not hands:
            return self._held if self._held is not None and frame.t - self._seen <= BRIDGE else None
        if self._last_palm is None:
            best = max(hands, key=lambda hd: np.ptp(hd.square, axis=0).prod())
        else:
            best = min(hands, key=lambda hd: np.linalg.norm(hd.palm_center - self._last_palm))
        moved = [min((np.linalg.norm(hd.palm_center - p) for p in self._previous), default=0.0) for hd in hands]
        mover = int(np.argmax(moved))
        if 0.02 < moved[mover] < 0.2 and moved[hands.index(best)] < 0.005:
            best = hands[mover]
        pinching = [hd for hd in hands if _gap(hd) < 0.38]
        if pinching and _gap(best) > 0.58:
            best = pinching[0]
        best.others = tuple(hd for hd in hands if hd is not best)
        self._seen = frame.t
        self._previous = [hd.palm_center for hd in hands]
        self._last_palm = best.palm_center
        self._held = best
        return best


class ObjectDetector:
    def __init__(self, allowed):
        import torch
        from ultralytics import YOLO
        torch.set_num_threads(min(2, max(1, (os.cpu_count() or 2) // 2)))
        self._model = YOLO(str(ensure_model("yolov8n.pt")))
        self._ids = {name: i for i, name in self._model.names.items()}
        self.allowed = allowed

    def __call__(self, frame):
        classes = [self._ids[n] for n in list(self.allowed) if n in self._ids]
        if not classes:
            return []
        h, w = frame.image.shape[:2]
        out = self._model.predict(frame.image, classes=classes, conf=0.35, imgsz=480, verbose=False)[0]
        return [Detection(self._model.names[int(c)], np.array(xyxy) / [w, h, w, h], float(p))
                for xyxy, c, p in zip(out.boxes.xyxy.tolist(), out.boxes.cls.tolist(), out.boxes.conf.tolist())]


class BoxKalman:
    """Constant-velocity filter over (centre x, centre y, width, height)."""

    def __init__(self, z, t):
        self.x = np.concatenate([z, np.zeros(4)])
        self.p = np.diag([0.01] * 4 + [0.1] * 4)
        self.t = t

    def update(self, z, t):
        dt = min(max(t - self.t, 1e-3), 0.5)
        self.t = t
        f = np.eye(8)
        f[:4, 4:] = np.eye(4) * dt
        x = f @ self.x
        p = f @ self.p @ f.T + np.diag([1e-4] * 4 + [1e-2] * 4) * dt
        h = np.eye(4, 8)
        gain = p @ h.T @ np.linalg.inv(h @ p @ h.T + np.eye(4) * 2e-4)
        self.x = x + gain @ (z - h @ x)
        self.p = (np.eye(8) - gain @ h) @ p


def to_cxcywh(box):
    x0, y0, x1, y1 = box
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])


@dataclass
class Track:
    id: int
    name: str
    filter: BoxKalman
    last_seen: float
    hits: int = 1
    hidden: bool = False
    virtual: bool = False

    @property
    def center(self):
        return self.filter.x[:2].copy()

    @property
    def size(self):
        return np.abs(self.filter.x[2:4])

    @property
    def box(self):
        half = self.size / 2
        return np.concatenate([self.center - half, self.center + half])

    def contains(self, point, margin=0.0):
        return bool(np.all(np.abs(point - self.center) <= self.size / 2 + margin))


class ObjectTracker:
    """Keeps objects steady and remembers them while a hand is covering them."""

    def __init__(self):
        self.tracks = []
        self._ids = itertools.count(1)

    def update(self, detections, t):
        unmatched = list(self.tracks)
        for det in sorted(detections, key=lambda d: -d.confidence):
            z = to_cxcywh(det.box)
            near = [tr for tr in unmatched if tr.name == det.name
                    and np.linalg.norm(tr.center - z[:2]) < max(0.12, float(tr.size.max()))]
            if near:
                track = min(near, key=lambda tr: np.linalg.norm(tr.center - z[:2]))
                unmatched.remove(track)
                track.filter.update(z, t)
                track.last_seen, track.hidden = t, False
                track.hits += 1
            else:
                self.tracks.append(Track(next(self._ids), det.name, BoxKalman(z, t), t))

    def visible(self, t, hand=None, keep_id=None):
        alive = []
        for tr in self.tracks:
            age = t - tr.last_seen
            covered = hand is not None and any(tr.contains(p, 0.06) for p in hand.points)
            if age > 0.9:
                tr.hidden = True
                tr.filter.x[4:] = 0
                if covered:
                    tr.last_seen = max(tr.last_seen, t - 1.0)
                    age = t - tr.last_seen
            limit = 4.0 if tr.id == keep_id else 2.0
            if age <= limit:
                alive.append(tr)
        self.tracks = alive
        return sorted((tr for tr in alive if tr.hits >= 3 or tr.id == keep_id),
                      key=lambda tr: tr.center[0])


class SteadyPoint:
    def __init__(self):
        self._filter = None

    def __call__(self, point, t):
        z = np.array([point[0], point[1], 0.0, 0.0])
        if self._filter is None or t - self._filter.t > 0.5:
            self._filter = BoxKalman(z, t)
        else:
            self._filter.update(z, t)
        return self._filter.x[:2].copy()


class OneEuro:
    """Steady when the hand is still, quick when it moves."""

    def __init__(self, min_cutoff=1.7, beta=15.0):
        self.min_cutoff, self.beta = min_cutoff, beta
        self.value = self.speed = self.t = None

    @staticmethod
    def _alpha(cutoff, dt):
        return 1 / (1 + 1 / (2 * np.pi * cutoff * dt))

    def __call__(self, x, t):
        if self.value is None or t - self.t > 0.3:
            self.value, self.speed, self.t = x.copy(), np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.speed += self._alpha(1.0, dt) * ((x - self.value) / dt - self.speed)
        alpha = self._alpha(self.min_cutoff + self.beta * np.abs(self.speed), dt)
        self.value = self.value + alpha * (x - self.value)
        self.t = t
        return self.value.copy()
