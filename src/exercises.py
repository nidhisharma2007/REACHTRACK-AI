import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .analytics import DATA_FILE

LOG_FILE = DATA_FILE.with_name("exercises.json")
RADIUS = 0.085
HOLD_STILL = 0.3
FREE_GOAL = (0.50, 0.90)    # shown in virtual rooms before anything is chosen


@dataclass(frozen=True)
class Exercise:
    title: str
    item: str
    goal: tuple
    place: str


EXERCISES = [
    Exercise("Bring the mug to the middle", "cup", (0.50, 0.90), "in the middle"),
    Exercise("Move the bottle to the right", "bottle", (0.85, 0.89), "on the right"),
    Exercise("Move the phone to the left", "cell phone", (0.15, 0.90), "on the left"),
    Exercise("Put the notebook at the back", "notebook", (0.50, 0.81), "at the back"),
    Exercise("Carry the mug across the table", "cup", (0.85, 0.90), "on the right"),
]


@dataclass
class Result:
    title: str
    success: bool
    seconds: float
    misses: int
    off_cm: float
    path: list = field(default_factory=list)
    when: float = field(default_factory=time.time)


def gap(a, b):
    """Distance on screen, in picture-height units."""
    return float(np.hypot((a[0] - b[0]) * 16 / 9, a[1] - b[1]))


def base_of(obj):
    return np.array([obj.center[0], obj.center[1] + obj.size[1] / 2])


class ExerciseLog:
    def __init__(self, path=LOG_FILE):
        self.path = Path(path)
        try:
            self.results = [Result(**r) for r in json.loads(self.path.read_text("utf-8"))]
        except (OSError, ValueError, TypeError):
            self.results = []

    def add(self, result):
        self.results = [*self.results, result][-300:]
        self.path.parent.mkdir(exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps([asdict(r) for r in self.results]), "utf-8")
        temp.replace(self.path)


class ExerciseRunner:
    """Reach for an object, carry it to the goal zone, let go inside the zone."""

    def __init__(self, log):
        self.log = log
        self.current = None
        self.stage = "idle"
        self.message = ""

    @property
    def active(self):
        return self.stage in ("reach", "carry", "check")

    def start(self, exercise, t):
        self.current, self.stage = exercise, "reach"
        self.started, self.misses, self.path = t, 0, []
        self.off_cm = 0.0
        self.message = f"Reach for the {self.name} and pinch it."
        return f"{exercise.title}. Reach for the {self.name}."

    def cancel(self):
        self.stage, self.message = "idle", ""

    @property
    def name(self):
        return {"cup": "mug", "cell phone": "phone"}.get(self.current.item, self.current.item)

    def update(self, t, obj, held, palm=None, cm=None):
        """obj is the exercise object, held says whether it is in the hand. Returns words to speak."""
        if not self.active or obj is None:
            return None
        if palm is not None:
            self.path.append([round(float(palm[0]), 3), round(float(palm[1]), 3)])
        away = gap(base_of(obj), self.current.goal)
        if self.stage == "reach" and held:
            self.stage = "carry"
            self.message = f"Carry the {self.name} to the circle {self.current.place}."
            return f"Good. Now carry it to the circle {self.current.place}."
        if self.stage == "carry":
            if held:
                inside = away <= RADIUS
                self.message = "Now open your fingers to let go." if inside else self._hint(obj)
                return None
            self.stage, self.released = "check", t
        if self.stage == "check":
            if held:
                self.stage = "carry"
            elif t - self.released >= HOLD_STILL:
                self.off_cm = away * cm if cm else 0.0
                if away <= RADIUS:
                    return self._finish(t, True)
                self.misses += 1
                self.stage = "reach"
                self.message = f"Nearly. Pick up the {self.name} again."
                return "Nearly there. Pick it up again and place it inside the circle."
        return None

    def _hint(self, obj):
        dx, dy = np.asarray(self.current.goal) - base_of(obj)
        if abs(dx) * 16 / 9 >= abs(dy):
            return "A little more to the right." if dx > 0 else "A little more to the left."
        return "A little lower." if dy > 0 else "A little higher."

    def _finish(self, t, success):
        self.stage = "done"
        self.message = "Placed! Well done."
        self.log.add(Result(self.current.title, success, round(t - self.started, 1), self.misses,
                            round(self.off_cm, 1), self.path[::3][-200:]))
        return "Wonderful. You placed it exactly in the goal."
