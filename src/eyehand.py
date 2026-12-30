import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .analytics import DATA_FILE

SUSTAIN = 0.15
MOVING_CM_PER_S = 6.0
SIDES = {-1: "left", 1: "right"}


@dataclass
class EyeHandTrial:
    item: str
    side: str
    eyes_s: float
    hand_s: float
    when: float = field(default_factory=time.time)

    @property
    def gap(self):
        """Positive means the eyes got there before the hand started."""
        return self.hand_s - self.eyes_s


def screen_side(x):
    return -1 if x < 0.42 else 1 if x > 0.58 else 0


class EyeCalibration:
    """Look at a dot on the left, middle and right so later glances can be told apart."""

    STEPS = (("left", 0.08), ("middle", 0.5), ("right", 0.92))
    SECONDS, SETTLE, SMALLEST_DIFFERENCE = 2.5, 1.0, 0.04

    def __init__(self):
        self.started = None
        self.samples = [[], [], []]

    @property
    def active(self):
        return self.started is not None

    def start(self, t):
        self.started, self.samples = t, [[], [], []]

    def cancel(self):
        self.started = None

    def step(self, t):
        return min(int((t - self.started) / self.SECONDS), 2)

    def update(self, t, gaze_x):
        """Returns None while running, then (left_limit, right_limit), or () if the eyes were unclear."""
        if not self.active:
            return None
        if t - self.started >= 3 * self.SECONDS:
            self.started = None
            if min(len(s) for s in self.samples) < 4:
                return ()
            left, middle, right = (float(np.median(s)) for s in self.samples)
            if middle - left < self.SMALLEST_DIFFERENCE or right - middle < self.SMALLEST_DIFFERENCE:
                return ()
            return ((left + middle) / 2, (middle + right) / 2)
        if gaze_x is not None and (t - self.started) % self.SECONDS >= self.SETTLE:
            self.samples[self.step(t)].append(gaze_x)
        return None


class EyeHandTimer:
    """From the moment a target is shown: when did the eyes reach its side, and when did the hand set off."""

    def __init__(self):
        self.key = None

    def start(self, t, key, item, target_x):
        self.key, self.item, self.side, self.cue = key, item, screen_side(target_x), t
        self.eyes_s = self.hand_s = None
        self._eyes_since = self._hand_since = self._last = None

    def cancel(self):
        self.key = None

    def update(self, t, gaze_x=None, limits=None, hand_cm=None):
        if self.key is None:
            return
        if self.eyes_s is None and self.side and limits and gaze_x is not None:
            looking = -1 if gaze_x < limits[0] else 1 if gaze_x > limits[1] else 0
            if looking != self.side:
                self._eyes_since = None
            else:
                self._eyes_since = t if self._eyes_since is None else self._eyes_since
                if t - self._eyes_since >= SUSTAIN:
                    self.eyes_s = max(0.0, self._eyes_since - self.cue)
        if hand_cm is not None:
            stamp, point = hand_cm
            if self._last is not None and stamp > self._last[0]:
                speed = np.linalg.norm(point - self._last[1]) / (stamp - self._last[0])
                if speed < MOVING_CM_PER_S:
                    self._hand_since = None
                else:
                    self._hand_since = self._last[0] if self._hand_since is None else self._hand_since
                    if self.hand_s is None and stamp - self._hand_since >= SUSTAIN:
                        self.hand_s = max(0.0, self._hand_since - self.cue)
            if self._last is None or stamp > self._last[0]:
                self._last = (stamp, point)

    def finish(self):
        """A trial is kept only when both moments were really seen."""
        complete = self.key is not None and self.eyes_s is not None and self.hand_s is not None
        trial = EyeHandTrial(self.item, SIDES[self.side], round(self.eyes_s, 2), round(self.hand_s, 2)) \
            if complete else None
        self.key = None
        return trial


class EyeHandLog:
    def __init__(self, path=DATA_FILE.with_name("eye_hand.json")):
        self.path = Path(path)
        try:
            self.trials = [EyeHandTrial(**r) for r in json.loads(self.path.read_text("utf-8"))]
        except (OSError, ValueError, TypeError):
            self.trials = []

    def add(self, trial):
        self.trials = [*self.trials, trial][-300:]
        self.path.parent.mkdir(exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps([asdict(t) for t in self.trials]), "utf-8")
        temp.replace(self.path)
