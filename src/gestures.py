from collections import deque
from dataclasses import dataclass

import numpy as np

TIPS, PIPS = [8, 12, 16, 20], [6, 10, 14, 18]
PINCH_ENTER, PINCH_EXIT = 0.48, 0.60
PINCH_OPEN = 0.70                           # must open this far to let go of a held object
ENTER_FRAMES, EXIT_FRAMES = 2, 4
SMOOTHING = 0.85                            # hand points are already filtered; more would only add lag
SLIDE_STEP = 0.06
ROOM_HOLD = 0.4
SWIPE_TIME, SWIPE_DISTANCE = 0.65, 0.12     # seconds, share of the picture width
REACHING_SWIPE_DISTANCE = 0.20              # during a reach, so moving to an object is not a swipe


def hand_scale(hand):
    p = hand.square
    return max(float(np.linalg.norm(p[9] - p[0])), 1e-6)


def pinch_ratio(hand):
    """Thumb to first finger, in palm lengths. The flat and 3D views must both agree it is closed."""
    views = (hand.square, hand.shape)
    return max(float(np.linalg.norm(p[4] - p[8])) / max(float(np.linalg.norm(p[9] - p[0])), 1e-6) for p in views)


def pinch_closed(hand):
    """Forgiving: a clear pinch in the picture counts even if the 3D estimate is a bit off."""
    flat, deep = (float(np.linalg.norm(p[4] - p[8])) / max(float(np.linalg.norm(p[9] - p[0])), 1e-6)
                  for p in (hand.square, hand.shape))
    return max(flat, deep) < PINCH_ENTER or (flat < 0.30 and deep < 0.65)


def pinch_open(hand):
    """Strict: both views must show the fingers apart, so one bad frame does not drop the object."""
    flat, deep = (float(np.linalg.norm(p[4] - p[8])) / max(float(np.linalg.norm(p[9] - p[0])), 1e-6)
                  for p in (hand.square, hand.shape))
    return min(flat, deep) > 0.55 and max(flat, deep) > PINCH_OPEN


def is_thumb_up(hand):
    """Thumbs up: thumb points upwards, well away from the other four folded fingers."""
    p, seen = hand.shape, hand.square
    size = max(float(np.linalg.norm(p[9] - p[0])), 1e-6)
    folded = all(np.linalg.norm(p[t] - p[0]) < 1.15 * np.linalg.norm(p[j] - p[0]) for t, j in zip(TIPS, PIPS))
    rise = seen[2] - seen[4]                     # picture coordinates: up is smaller y
    upwards = rise[1] > 0 and rise[1] > 0.8 * abs(rise[0]) and seen[4][1] < seen[5][1]
    return bool(folded and upwards and np.linalg.norm(p[4] - p[5]) > 0.6 * size and pinch_ratio(hand) > PINCH_EXIT)


def is_fist(hand):
    p = hand.shape
    return all(np.linalg.norm(p[t] - p[0]) < np.linalg.norm(p[j] - p[0]) for t, j in zip(TIPS, PIPS))


def fingers_out(hand):
    p = hand.shape
    return sum(np.linalg.norm(p[t] - p[0]) > 1.15 * np.linalg.norm(p[j] - p[0])
               for t, j in zip(TIPS, PIPS))


def is_pinching(hand, limit=PINCH_ENTER):
    return pinch_ratio(hand) < limit


def is_two_fingers(hand):
    """A V sign: first two fingers up and apart, the other two folded."""
    p, size = hand.square, hand_scale(hand)
    up = [np.linalg.norm(p[t] - p[0]) > 1.15 * np.linalg.norm(p[j] - p[0]) for t, j in zip(TIPS, PIPS)]
    return up == [True, True, False, False] and np.linalg.norm(p[8] - p[12]) > 0.2 * size \
        and pinch_ratio(hand) > PINCH_EXIT


def is_open_palm(hand):
    p, size = hand.square, hand_scale(hand)
    upright = all(p[t][1] < p[0][1] - 0.8 * size for t in TIPS)
    spread = np.linalg.norm(p[8] - p[20]) > 0.8 * size
    return fingers_out(hand) == 4 and upright and spread and pinch_ratio(hand) > PINCH_EXIT


@dataclass(frozen=True)
class Grip:
    active: bool
    point: np.ndarray
    fist: bool = False
    pinch: bool = None      # thumb and first finger truly touching; None for the mouse


def is_true_pinch(hand):
    """Strict, for choosing real things: a fist or a relaxed, curled hand does not count."""
    flat, deep = (float(np.linalg.norm(p[4] - p[8])) / max(float(np.linalg.norm(p[9] - p[0])), 1e-6)
                  for p in (hand.square, hand.shape))
    return not is_fist(hand) and (max(flat, deep) < 0.38 or (flat < 0.22 and deep < 0.55))


class GestureRecognizer:
    def __init__(self, stop_hold=1.0):
        self.stop_hold = stop_hold
        self.grip = None
        self._active = False
        self._count = 0
        self._point = None
        self._seen = -10.0
        self._stop_since = None
        self._stop_from = None
        self._palm_armed = True
        self._blocked_until = 0.0
        self._trail = deque()
        self._swipe_after = 0.0
        self._born = None
        self.swipe_distance = SWIPE_DISTANCE
        self._room_since = None
        self._room_seen = -10.0
        self._room_armed = True
        self._two_since = None
        self._two_seen = 0.0
        self._anchor = None

    def update(self, t, hand):
        if hand is None:
            self._stop_since = None
            if t - self._seen > 0.45:      # a blurred moment must not cancel a swipe
                self._trail.clear()
                self._born = None
            if t - self._seen > 0.6 and self._anchor is not None:
                self._two_since, self._anchor = None, None
                self._seen = t
                return ["v_cancel"]
            if t - self._seen > (0.9 if self._active else 0.5):   # hold on through motion blur
                self._active, self._count, self._point, self.grip = False, 0, None, None
            return []
        self._seen = t
        self._born = t if self._born is None else self._born
        events = []
        self._pinch(t, hand)
        self._palm(t, hand, events)
        self._swipe(t, hand, events)
        self._two(t, hand, events)
        self._room(t, hand, events)
        return events

    def _pinch(self, t, hand):
        fist = is_fist(hand) and not is_thumb_up(hand)      # a thumbs up must not grab
        if self._active:
            wants_change = pinch_open(hand) and not fist
            needed = EXIT_FRAMES
        else:
            wants_change = pinch_closed(hand) or fist
            needed = ENTER_FRAMES
        self._count = self._count + 1 if wants_change else 0
        if self._count >= needed:
            self._active, self._count = not self._active, 0
            if not self._active:
                self._palm_armed, self._blocked_until = False, t + 2.0
        raw = hand.grasp_point
        self._point = raw.copy() if self._point is None else SMOOTHING * raw + (1 - SMOOTHING) * self._point
        self.grip = Grip(self._active, self._point.copy(), fist, is_true_pinch(hand))

    def _palm(self, t, hand, events):
        if not is_open_palm(hand) or self._active:
            self._stop_since = None
            if not is_open_palm(hand):
                self._palm_armed = True
            return
        if not self._palm_armed or t < self._blocked_until:
            return
        center = hand.palm_center * [hand.aspect, 1]
        if self._stop_since is None or np.linalg.norm(center - self._stop_from) > 0.3 * hand_scale(hand):
            self._stop_since, self._stop_from = t, center
        elif t - self._stop_since >= self.stop_hold:
            events.append("stop")
            self._stop_since, self._palm_armed = None, False

    def _two(self, t, hand, events):
        """V sign opens the object row, sliding moves along it, lowering the fingers chooses."""
        if is_thumb_up(hand) and hand.side != "Left":
            self._two_seen = t          # not "fingers lowered", so nothing gets chosen
            if self._anchor is None:
                self._two_since = None
            return
        showing = not self._active and is_two_fingers(hand) and t >= self._room_seen + 0.6
        if showing:
            self._two_seen = t
            x = hand.palm_center[0]
            self._two_since = t if self._two_since is None else self._two_since
            if self._anchor is None:
                if t - self._two_since >= 0.3:
                    self._anchor = x
                    events.append("v_open")
                return
            while abs(x - self._anchor) >= SLIDE_STEP:
                side = 1 if x > self._anchor else -1
                self._anchor += side * SLIDE_STEP
                events.append("v_right" if side > 0 else "v_left")
        elif self._anchor is None:
            if t - self._two_seen > 0.2:     # one bad picture must not restart the wait
                self._two_since = None
        elif t - self._two_seen > 0.45:
            self._two_since, self._anchor = None, None
            events.append("v_choose")

    def _room(self, t, hand, events):
        """A right-hand thumbs up changes the room, once each time."""
        if hand.side != "Left" and not self._active and is_thumb_up(hand):
            self._room_seen = t
            self._room_since = t if self._room_since is None else self._room_since
            if self._room_armed and t - self._room_since >= ROOM_HOLD:
                if self._anchor is not None:
                    events.append("v_cancel")
                    self._two_since, self._anchor = None, None
                events.append("next_room")
                self._room_armed = False
        elif t - self._room_seen > 0.35:
            self._room_since, self._room_armed = None, True

    def _swipe(self, t, hand, events):
        """A sideways flick of an open hand. "swipe" is a normal one, "flick" a long one."""
        if self._active and fingers_out(hand) < 3:     # an open hand is not holding anything
            self._trail.clear()
            return
        if self._trail and np.linalg.norm(hand.palm_center - self._trail[-1][1]) > 0.3:
            self._trail.clear()       # a sudden jump is the tracker, not your hand
        # Fingers blur while moving, so only some of the pictures need to look open.
        self._trail.append((t, hand.palm_center.copy(), fingers_out(hand) >= 3))
        while self._trail and t - self._trail[0][0] > SWIPE_TIME:
            self._trail.popleft()
        if t < self._swipe_after or t - self._born < 0.2 or sum(s[2] for s in self._trail) * 3 < len(self._trail):
            return      # a hand just coming into view is not a swipe
        for _, start, _ in self._trail:
            dx, dy = self._trail[-1][1] - start
            if abs(dx) > self.swipe_distance and abs(dy) < 0.8 * abs(dx):
                side = "right" if dx > 0 else "left"
                events.append(f"swipe_{side}")
                self._swipe_after = t + 1.5
                self._trail.clear()
                return

