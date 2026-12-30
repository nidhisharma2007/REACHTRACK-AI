from dataclasses import dataclass
from enum import Enum

import numpy as np

from .detector import friendly
from .gestures import fingers_out, is_pinching


class State(Enum):
    READY = "Ready"
    LISTENING = "Listening"
    CHOSEN = "Object Chosen"
    GUIDING = "Guiding Your Hand"
    REACHED = "Got It!"


@dataclass
class Cue:
    text: str
    urgent: bool = False


@dataclass
class Guidance:
    offset: np.ndarray
    distance_cm: float
    closeness: float
    on_target: bool


PHRASES = {
    "hello": "Hey there! Blink twice once, and I'll stay with you.",
    "listening": "I'm on, and I'll stay on. Look at what you want, or pinch it.",
    "next": "Ready for the next one.",
    "nothing": "I can't see anything to grab yet. Put something on the table.",
    "wait": "Okay, I'll wait. Blink twice when you need me.",
    "over": "No problem, let's start over.",
    "show_hand": "Show me your hand.",
    "grab": "Perfect, grab it gently now!",
    "done": "Nice move! Right where you wanted it.",
    "timeout": "No rush. Pick one whenever you like.",
}
NEARLY = "Great hand movement! Keep reaching forward toward the {}... almost there."
MOVES = {(1, 0): "to the right", (-1, 0): "to the left", (0, -1): "higher", (0, 1): "lower"}


def direction_phrase(offset, aspect, distance_cm):
    dx, dy = offset[0] * aspect, offset[1]
    key = (int(np.sign(dx)), 0) if abs(dx) >= abs(dy) else (0, int(np.sign(dy)))
    where = MOVES[key]
    if distance_cm < 12:
        return f"A little {where}." if key[0] else f"A tiny bit {where}."
    return f"Move your palm slowly {where}."


def common_phrases(names):
    moves = [f"Move your palm slowly {w}." for w in MOVES.values()]
    moves += [f"A little {MOVES[k]}." for k in ((1, 0), (-1, 0))]
    moves += [f"A tiny bit {MOVES[k]}." for k in ((0, -1), (0, 1))]
    objects = [line.format(friendly(n)) for n in names
               for line in ("Got the {}!", "That's the {}.", "Reach for the {} now.", NEARLY)]
    return [*PHRASES.values(), *moves, *objects]


def px_scale(hand):
    """Hand-height units per centimetre, using the palm as a ruler."""
    p = hand.square
    if hand.world is not None:
        # World points are the model's own 3D estimate in metres. Comparing the same palm bones
        # flat (x, y) in both works for any hand size and for a tilted hand.
        ends, starts = [5, 9, 17, 17], [0, 0, 0, 5]
        flat_cm = 100 * np.linalg.norm(hand.world[ends, :2] - hand.world[starts, :2], axis=1).sum()
        if flat_cm > 8:
            return max(float(np.linalg.norm(p[ends] - p[starts], axis=1).sum() / flat_cm), 1e-4)
    return max(np.linalg.norm(p[9] - p[0]) / 9.0, np.linalg.norm(p[17] - p[5]) / 7.5, 1e-4)


class StateMachine:
    def __init__(self):
        self._need_away = False
        self._ruler = None
        self.awake = False      # switched on once; stays on until paused by hand
        self._done_id = None    # just finished, so it is not picked again by itself
        self.state = State.READY
        self.helped = True
        self.pinch_only = False     # Real World: nothing is chosen by looking or waiting
        self.highlight = None
        self.target = None
        self.guidance = None
        self.entered = 0.0
        self.finished = None
        self._cues = []
        self._reset_marks()

    def _reset_marks(self):
        self._gaze_side, self._gaze_since = None, 0.0
        self._manual_until = 0.0
        self._single_since = None
        self._on_since = None
        self._last_say = 0.0
        self._last_phrase = ""
        self._encouraged = False

    def say(self, text, urgent=False):
        self._cues.append(Cue(text, urgent))

    def _go(self, state, t):
        self.state, self.entered = state, t
        self._reset_marks()
        if state in (State.READY, State.LISTENING):
            self.target = None
            self.guidance = None
            self.helped = True

    def toggle(self, t):
        """Space bar or button: the only way to pause once the coach is on."""
        if self.awake:
            self.sleep(t)
        else:
            self.wake(t)

    def wake(self, t):
        if self.awake:
            return
        self.awake, self._done_id = True, None
        self._go(State.LISTENING, t)
        self.say(PHRASES["listening"], True)

    def sleep(self, t):
        self._abandon()
        self.awake = False
        self._go(State.READY, t)
        self.say(PHRASES["wait"], True)

    def stop(self, t):
        """Start the current round over. The coach stays on."""
        if self.state not in (State.READY, State.LISTENING):
            self._abandon()
            self._go(State.LISTENING, t)
            self.say(PHRASES["over"], True)

    def _abandon(self):
        if self.state is State.GUIDING:
            self.finished = "abandoned"

    def cycle(self, step, objects, t):
        if not objects or self.state not in (State.LISTENING, State.CHOSEN):
            return
        ids = [o.id for o in objects]
        current = self.target if self.state is State.CHOSEN else self.highlight
        index = (ids.index(current) + step) % len(ids) if current in ids else 0
        self.highlight = ids[index]
        self._manual_until = t + 5.0
        self._single_since = None
        if self.state is State.CHOSEN:
            self.choose(objects[index], t)
        else:
            self.say(f"That's the {friendly(objects[index].name)}.", True)

    def choose(self, obj, t, helped=True):
        self.awake, self._done_id = True, None
        self.target = self.highlight = obj.id
        self.helped = helped
        if helped:
            self._go(State.CHOSEN, t)
            self.say(f"Got the {friendly(obj.name)}!", True)
        else:
            self._go(State.GUIDING, t)
            self.say(f"Reach for the {friendly(obj.name)} now.", True)

    def pick(self, obj, t):
        """A real object was pinched or clicked: guide to it once the hand has come away."""
        if obj.id == self.target and self.state in (State.CHOSEN, State.GUIDING):
            return
        self._abandon()
        self.choose(obj, t)
        self._need_away = True

    def start_unaided(self, objects, t):
        if not objects:
            self.say(PHRASES["nothing"], True)
            return False
        obj = next((o for o in objects if o.id == self.highlight), objects[len(objects) // 2])
        self.choose(obj, t, helped=False)
        return True

    def update(self, t, events, hand, objects, gaze=None, held=None):
        for event in events:
            if event == "double_blink":
                self.wake(t)
            elif event == "stop" and not self._is_reaching(hand, objects):
                self.stop(t)

        if held is not None:
            self._on_held(t, held, objects)

        if self.state is State.LISTENING:
            self._listen(t, hand, objects, gaze)
        elif self.state is State.CHOSEN and t - self.entered > 1.6:
            self._go(State.GUIDING, t)
        elif self.state is State.GUIDING:
            self._guide(t, hand, objects)
        elif self.state is State.REACHED and t - self.entered > 4.0 and held is None:
            self._done_id = self.target
            self._go(State.LISTENING if self.awake else State.READY, t)
            if self.awake:
                self.say(PHRASES["next"])

        cues, self._cues = self._cues, []
        return cues

    def _is_reaching(self, hand, objects):
        """A paused reach must not count as "stop": the sign has to be well above the object."""
        if self.state not in (State.CHOSEN, State.GUIDING) or hand is None:
            return False
        obj = next((o for o in objects if o.id == self.target), None)
        return obj is not None and hand.palm_center[1] > obj.center[1] - 0.2

    def _on_held(self, t, held, objects):
        obj = next((o for o in objects if o.id == held), None)
        if obj is None:
            return
        if self.state is State.LISTENING or (self.state is State.CHOSEN and held != self.target):
            self.awake = True
            self.target = self.highlight = held
            self._go(State.REACHED, t)
            self.say(PHRASES["done"], True)
        elif self.state is State.CHOSEN:
            self._go(State.GUIDING, t)
            self._on_held(t, held, objects)
        elif self.state is State.GUIDING and held == self.target:
            self.finished = "reached"
            self._go(State.REACHED, t)
            self.say(PHRASES["done"], True)

    def _listen(self, t, hand, objects, gaze):
        if not objects:
            self.highlight = None
            if t - self.entered > 4 and t - self._last_say > 8:
                self.say(PHRASES["nothing"])
                self._last_say = t
            return
        ids = [o.id for o in objects]
        if self.highlight not in ids:
            self.highlight = ids[len(ids) // 2]
        if not self.pinch_only and len(objects) == 1 and hand is not None and objects[0].id != self._done_id:
            self._single_since = t if self._single_since is None else self._single_since
            if t - self._single_since > 2.0:
                self.choose(objects[0], t)
            return
        self._single_since = None
        if gaze is None or t < self._manual_until or t - self.entered < 1.0:
            self._gaze_side = None
            return
        side = -1 if gaze[0] < -0.3 else 1 if gaze[0] > 0.3 else 0
        if side != self._gaze_side:
            self._gaze_side, self._gaze_since = side, t
        elif t - self._gaze_since > 0.4:
            if side:
                self.highlight = ids[0 if side < 0 else -1]
            if side and not self.pinch_only and t - self._gaze_since > 2.0:
                self.choose(next(o for o in objects if o.id == self.highlight), t)

    def _guide(self, t, hand, objects):
        obj = next((o for o in objects if o.id == self.target), None)
        if obj is None:
            self.guidance = None
            self._abandon()
            self._go(State.LISTENING, t)
            self.say("I lost sight of it. Let's pick again.", True)
            return
        if t - self.entered > 30:
            self._abandon()
            self._done_id = self.target
            self._go(State.LISTENING, t)
            self.say(PHRASES["timeout"], True)
            return
        if hand is None:
            self.guidance, self._on_since, self._ruler = None, None, None
            if self.helped and t - self.entered > 1 and t - self._last_say > 4:
                self.say(PHRASES["show_hand"])
                self._last_say = t
            return

        stretch = np.array([hand.aspect, 1.0])
        point = min((hand.grasp_point, hand.palm_center),
                    key=lambda p: np.linalg.norm((obj.center - p) * stretch))
        offset = obj.center - point
        distance = float(np.linalg.norm(offset * stretch))
        ruler = px_scale(hand)
        self._ruler = ruler if self._ruler is None else 0.8 * self._ruler + 0.2 * ruler     # steady the reading
        distance_cm = distance / self._ruler
        on = obj.contains(point, 0.02)
        self.guidance = Guidance(offset, distance_cm, float(np.clip(1 - distance / 0.6, 0, 1)) if not on else 1.0, on)

        if not on:
            self._need_away = False
        if on and not (self._need_away and t - self.entered < 6):
            self._on_since = t if self._on_since is None else self._on_since
            held = t - self._on_since
            closed = fingers_out(hand) <= 2 or is_pinching(hand, 0.6)
            if (closed and held > 0.3) or held > 1.5:
                self.finished = "reached"
                self._go(State.REACHED, t)
                self.say(PHRASES["done"], True)
                return
        else:
            self._on_since = None

        if not self.helped:
            return
        if on and self._need_away and t - self.entered < 6:
            return
        if not on and self.guidance.closeness > 0.7 and not self._encouraged and t - self._last_say > 1.5:
            self._encouraged, self._last_say = True, t
            self.say(NEARLY.format(friendly(obj.name)))
            return
        if on:
            phrase, gap = PHRASES["grab"], 3.0
        else:
            phrase = direction_phrase(offset, hand.aspect, distance_cm)
            gap = 4.0 if phrase == self._last_phrase else 2.2
        if t - self._last_say >= gap or (on and self._last_phrase != phrase):
            self.say(phrase, on)
            self._last_say, self._last_phrase = t, phrase
