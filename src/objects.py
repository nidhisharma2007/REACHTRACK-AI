from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QColor, QImage, QRadialGradient

ASSETS = Path(__file__).resolve().parent.parent / "assets"
TABLE_FLOOR = 0.78
GRAB_PADDING = 45.0
SNAP_DISTANCE = 110.0
PICK_HOLD = 0.3      # seconds a pinch must be held still to choose a real thing
PICK_STILL = 0.04    # how far it may drift meanwhile (share of the picture)
LATE_GRAB = 0.7      # seconds a pinch made just short of an object can still catch it


@dataclass
class PracticeObject:
    id: int
    name: str
    center: np.ndarray
    size: np.ndarray
    hidden: bool = False
    virtual: bool = True
    base: np.ndarray = None

    def depth(self):
        """Resize with table depth, keeping the bottom where it is."""
        if self.base is None:
            return
        bottom = self.center[1] + self.size[1] / 2
        self.size = self.base * np.clip(0.8 + (bottom - 0.8) * 1.8, 0.78, 1.08)
        self.center = np.array([self.center[0], bottom - self.size[1] / 2])

    @property
    def box(self):
        half = self.size / 2
        return np.concatenate([self.center - half, self.center + half])

    def contains(self, point, margin=0.0):
        return bool(np.all(np.abs(point - self.center) <= self.size / 2 + margin))

    def move(self, center):
        half = self.size / 2
        self.center = np.clip(center, half, 1 - half)

    def settle(self):
        """Rest on the table if let go above it."""
        lift = TABLE_FLOOR - (self.center[1] + self.size[1] / 2)
        if lift > 0:
            self.move(self.center + (0, lift))
        self.depth()


def make_object(number, name, x, bottom, height):
    image = sprite(name)
    size = np.array([height * 720 * image.width() / max(image.height(), 1) / 1280, height])
    return PracticeObject(number, name, np.array([x, bottom - height / 2]), size, base=size)


def practice_objects():
    layout = (("cup", .27, .90, .17), ("bottle", .39, .89, .31),
              ("cell phone", .61, .91, .23), ("notebook", .73, .89, .21))
    return [make_object(-i, name, x, bottom, height) for i, (name, x, bottom, height) in enumerate(layout, 1)]


def edge_distance(point, rect):
    dx = max(rect[0] - point[0], 0, point[0] - rect[2])
    dy = max(rect[1] - point[1], 0, point[1] - rect[3])
    return float(np.hypot(dx, dy))


def pick_object(point_px, objects, to_px):
    """Object under the pinch (with some padding), else the nearest close by."""
    inside, near = [], []
    for obj in objects:
        x0, y0, x1, y1 = obj.box
        rect = (*to_px((x0, y0)), *to_px((x1, y1)))
        padded = (rect[0] - GRAB_PADDING, rect[1] - GRAB_PADDING, rect[2] + GRAB_PADDING, rect[3] + GRAB_PADDING)
        middle = np.hypot((rect[0] + rect[2]) / 2 - point_px[0], (rect[1] + rect[3]) / 2 - point_px[1])
        if edge_distance(point_px, padded) == 0:
            inside.append((middle, obj))
        elif edge_distance(point_px, rect) <= SNAP_DISTANCE:
            near.append((edge_distance(point_px, rect), obj))
    found = inside or near
    return min(found, key=lambda pair: pair[0])[1] if found else None


class GrabController:
    def __init__(self):
        self.held = None
        self.hover = None
        self.picked = None
        self.spot = None
        self.free_pick = False
        self._was_active = False
        self._offset = np.zeros(2)
        self._lost_since = None
        self._reach_until = -1.0
        self._ready, self._since, self._at = False, None, None

    def _deliberate(self, t, grip, pressed):
        """True once per real pinch: hand seen open, then finger and thumb held together."""
        if grip.pinch is None:      # a mouse click is already deliberate
            return pressed
        if not grip.pinch:
            self._since = None
            self._ready = self._ready or not grip.active
        elif self._ready:
            if self._since is None or np.linalg.norm(grip.point - self._at) > PICK_STILL:
                self._since, self._at = t, grip.point.copy()
            elif t - self._since >= PICK_HOLD:
                self._ready, self._since = False, None
                return True
        return False

    def arm(self):
        self._was_active = False

    def release(self):
        self._reach_until = -1.0
        self.held, event = None, "released" if self.held is not None else None
        return event

    def update(self, t, grip, objects, to_px):
        if grip is None:
            self.hover, self._was_active = None, True
            self._ready, self._since = False, None
            self._lost_since = t if self._lost_since is None else self._lost_since
            return self.release() if t - self._lost_since > 0.5 else None
        self._lost_since = None
        pressed, self._was_active = grip.active and not self._was_active, grip.active
        if pressed:
            self._reach_until = t + LATE_GRAB
        elif not grip.active:
            self._reach_until = -1.0
        deliberate = self._deliberate(t, grip, pressed)
        obj = next((o for o in objects if o.id == self.held), None)
        if self.held is not None:
            if not grip.active or obj is None:
                return self.release()
            if obj.virtual:
                obj.move(grip.point + self._offset)
            return None
        candidate = pick_object(to_px(grip.point), objects, to_px)
        self.hover = candidate.id if candidate else None
        if deliberate and candidate and not candidate.virtual:
            self.picked = candidate.id
            return "picked"
        if deliberate and candidate is None and self.free_pick:
            self.spot = grip.point.copy()
            return "marked"
        if candidate and candidate.virtual and grip.active and (pressed or t < self._reach_until):
            self.held, self.hover = candidate.id, None
            self._offset = candidate.center - grip.point
            return "grabbed"
        return None


_SPRITES = {}


def sprite(name):
    if name not in _SPRITES:
        _SPRITES[name] = QImage(str(ASSETS / f"{name.replace(' ', '_')}.png"))
    return _SPRITES[name]


def paint_object(p, rect, name, lifted=False):
    drop = 18 if lifted else 0
    for scale, alpha in ((0.62, 150), (1.0, 90)):
        reach = rect.width() * scale * (0.8 if lifted else 1.0)
        p.save()
        p.translate(rect.center().x() + rect.width() * 0.08 + drop / 2, rect.bottom() - 3 + drop)
        p.scale(1, 0.18)
        shadow = QRadialGradient(QPointF(0, 0), reach)
        shadow.setColorAt(0, QColor(0, 0, 0, alpha // (2 if lifted else 1)))
        shadow.setColorAt(1, QColor(0, 0, 0, 0))
        p.setPen(Qt.NoPen)
        p.setBrush(shadow)
        p.drawEllipse(QPointF(0, 0), reach, reach)
        p.restore()
    p.drawImage(rect, sprite(name))
