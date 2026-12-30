from collections import deque
from dataclasses import dataclass

import numpy as np

from .detector import ensure_model, mp_image


class BlinkDetector:
    """Recognises two quick blinks, or two slow ones.

    "Shut" is measured from how your eyes normally look, so glasses, narrow eyes, dim light
    or looking down at the screen do not stop it working.
    """

    def __init__(self, sensitivity=5):
        self.set_sensitivity(sensitivity)
        self.reset()
        self._last_fired = -10.0

    def set_sensitivity(self, level):
        k = (min(max(level, 1), 10) - 1) / 9
        self.rise = 0.42 - 0.24 * k
        self.min_shut = 0.10 - 0.08 * k
        self.max_shut = 1.0
        self.window = 1.3 + 0.3 * k

    def reset(self):
        self._shut_since = None
        self._first = None
        self._open = deque()

    @property
    def waiting(self):
        """True after the first blink, while the second one is awaited."""
        return self._first is not None

    def _resting(self, t, value):
        self._open.append((t, value))
        while t - self._open[0][0] > 4.0:
            self._open.popleft()
        if len(self._open) < 10:
            return 0.05
        return min(sorted(v for _, v in self._open)[len(self._open) // 5], 0.45)

    def update(self, t, left, right):
        both = min(left, right)     # a wink is not a blink
        rest = self._resting(t, both)
        if self._shut_since is None:
            if self._first is not None and t - self._first > self.window + self.max_shut:
                self._first = None
            if both >= rest + self.rise:
                self._shut_since = t
            return False
        if both >= rest + self.rise * 0.6:
            return False
        start, self._shut_since = self._shut_since, None
        if not self.min_shut <= t - start <= self.max_shut:
            self._first = None
            return False
        if self._first is not None and 0.12 < start - self._first <= self.window:
            self._first = None
            if t - self._last_fired < 1.5:
                return False
            self._last_fired = t
            return True
        self._first = start
        return False


def eye_ratios(points):
    """Height over width of each eye, from face-mesh points in pixels."""
    def one(a, b, c, d, e, g):
        height = np.linalg.norm(points[b] - points[g]) + np.linalg.norm(points[c] - points[e])
        return float(height / max(2 * np.linalg.norm(points[a] - points[d]), 1e-6))
    return one(33, 160, 158, 133, 153, 144), one(362, 385, 387, 263, 373, 380)


class Lids:
    """A second opinion on closed eyes: how flat each eye is compared with its usual shape."""

    def __init__(self):
        self.seen = deque()

    def __call__(self, t, ratios):
        self.seen.append((t, ratios))
        while t - self.seen[0][0] > 4.0:
            self.seen.popleft()
        if len(self.seen) < 8:
            return 0.0, 0.0
        usual = np.percentile([r for _, r in self.seen], 80, axis=0)
        return tuple(np.clip((1 - np.array(ratios) / np.maximum(usual, 1e-6)) * 2, 0, 1))


def gaze_from_shapes(shapes):
    """Rough gaze as (right, down) on the mirrored picture, each about -1..1."""
    g = shapes.get
    x = (g("eyeLookOutLeft", 0) + g("eyeLookInRight", 0)
         - g("eyeLookInLeft", 0) - g("eyeLookOutRight", 0)) / 2
    y = (g("eyeLookDownLeft", 0) + g("eyeLookDownRight", 0)
         - g("eyeLookUpLeft", 0) - g("eyeLookUpRight", 0)) / 2
    return float(x), float(y)


@dataclass
class Face:
    center: np.ndarray
    eyes: np.ndarray
    gaze: tuple
    double_blink: bool


class FaceTracker:
    def __init__(self, blink):
        from mediapipe.tasks.python import BaseOptions, vision
        model = ensure_model("face_landmarker.task").read_bytes()
        self._landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=model),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            output_face_blendshapes=True))
        self.blink = blink
        self.lids = Lids()
        self._stamp = 0
        self._seen = 0.0

    def __call__(self, frame):
        self._stamp = max(self._stamp + 1, int(frame.t * 1000))
        found = self._landmarker.detect_for_video(mp_image(frame.image), self._stamp)
        if not found.face_landmarks:
            if frame.t - self._seen > 0.6:     # one missed picture must not lose the first blink
                self.blink.reset()
            return None
        self._seen = frame.t
        marks = found.face_landmarks[0]
        shapes = {c.category_name: c.score for c in found.face_blendshapes[0]}
        h, w = frame.image.shape[:2]
        shut = self.lids(frame.t, eye_ratios(np.array([[p.x * w, p.y * h] for p in marks])))
        fired = self.blink.update(frame.t, max(shapes.get("eyeBlinkLeft", 0), shut[0]),
                                  max(shapes.get("eyeBlinkRight", 0), shut[1]))
        eyes = np.array([[marks[i].x, marks[i].y] for i in (33, 133, 362, 263)])
        center = np.array([marks[1].x, marks[1].y])
        return Face(center, eyes, gaze_from_shapes(shapes), fired)
