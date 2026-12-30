import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .detector import ensure_model, mp_image

FOLDER = Path(__file__).resolve().parent.parent / "workspaces"
REAL = "Real Room (Live Camera)"
DESK = "Desk Only"
NAMES = [DESK, "Modern Desk", "Bright Room", "Cozy Studio", REAL]
TABLE = 0.70
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10), (10, 11),
         (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18), (18, 19), (19, 20), (0, 17)]


def file_name(name):
    return name.lower().replace(" ", "_")


def load_background(name):
    for suffix in (".jpg", ".png"):
        path = FOLDER / (file_name(name) + suffix)
        if path.exists():
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is not None:
                return image
    return np.full((720, 1280, 3), (70, 60, 50), np.uint8)


def cover(image, w, h):
    ih, iw = image.shape[:2]
    scale = max(w / iw, h / ih)
    big = cv2.resize(image, (max(w, round(iw * scale)), max(h, round(ih * scale))))
    y, x = (big.shape[0] - h) // 2, (big.shape[1] - w) // 2
    return big[y:y + h, x:x + w]


def hand_mask(hand, shape):
    h, w = shape
    mask = np.zeros(shape, np.uint8)
    pts = (hand.points * [w, h]).astype(np.int32)
    thick = max(6, int(np.linalg.norm(pts[9] - pts[0]) * 0.34))
    cv2.fillConvexPoly(mask, cv2.convexHull(pts[[0, 1, 2, 5, 9, 13, 17]]), 255)
    for a, b in BONES:
        cv2.line(mask, tuple(map(int, pts[a])), tuple(map(int, pts[b])), 255, thick)
    arm = pts[0] + (pts[0] - pts[9]) * 0.8
    cv2.line(mask, tuple(map(int, pts[0])), tuple(map(int, arm)), 255, thick * 2)
    return mask


def blend(frame, background, mask):
    """mask is 0..1 at any size; edges are feathered before blending."""
    h, w = frame.shape[:2]
    small = cv2.resize(mask.astype(np.float32), (w // 4, h // 4))
    alpha = cv2.resize(cv2.GaussianBlur(small, (0, 0), 1.6), (w, h))
    return cv2.blendLinear(frame, background, alpha, 1 - alpha)


def arm_mask(hand, shape):
    h, w = shape
    mask = np.zeros(shape, np.uint8)
    pts = (hand.points * [w, h]).astype(np.int32)
    elbow = pts[0] + (pts[0] - pts[9]) * 3
    width = max(8, int(np.linalg.norm(pts[9] - pts[0]) * 0.9))
    cv2.line(mask, tuple(map(int, pts[0])), tuple(map(int, elbow)), 255, width)
    return mask


def layer(frame, background, person, hand=None, desk_in_front=False):
    """Room, then you, then (with one camera facing you) the desk, then your reaching hand."""
    shape = person.shape
    alpha = np.clip((person - 0.5) / 0.35, 0, 1).astype(np.float32)
    reach = np.zeros(shape, np.float32)
    for one in (hand, *hand.others) if hand is not None else ():
        reach = np.maximum(reach, hand_mask(one, shape) / 255.0)
        reach = np.maximum(reach, (arm_mask(one, shape) / 255.0) * alpha).astype(np.float32)
    if desk_in_front:
        alpha[int(shape[0] * TABLE):] = 0
    return blend(frame, background, np.maximum(alpha, reach))


SCALE = 0.82
CANVAS = (960, 540)


def to_room(points):
    """Camera coordinates to room coordinates: you are placed slightly smaller, bottom centre."""
    out = np.array(points, dtype=float)
    out[..., 0] = 0.5 + (out[..., 0] - 0.5) * SCALE
    out[..., 1] = 1 - (1 - out[..., 1]) * SCALE
    return out


def compose(frame, room, person, hand=None, desk_in_front=False):
    """Seat the newest camera picture in the room. `room` is already canvas sized."""
    w, h = room.shape[1], room.shape[0]
    sw, sh = int(w * SCALE), int(h * SCALE)
    small = cv2.resize(frame, (sw, sh))
    alpha = np.clip((cv2.resize(person, (sw // 2, sh // 2)) - 0.45) / 0.35, 0, 1).astype(np.float32)
    reach = np.zeros_like(alpha)
    for one in (hand, *hand.others) if hand is not None else ():
        reach = np.maximum(reach, hand_mask(one, alpha.shape) / 255.0).astype(np.float32)
        reach = np.maximum(reach, (arm_mask(one, alpha.shape) / 255.0) * alpha).astype(np.float32)
    if desk_in_front:
        alpha[max(0, int((TABLE * h - (h - sh)) / 2)):] = 0
    edge = max(2, sw // 40)
    ramp = np.linspace(0, 1, edge, dtype=np.float32)
    alpha[:, :edge] *= ramp
    alpha[:, -edge:] *= ramp[::-1]
    alpha[:edge] *= ramp[:, None]
    alpha = cv2.resize(cv2.GaussianBlur(np.maximum(alpha, reach), (0, 0), 1.2), (sw, sh))
    canvas = room.copy()
    left = (w - sw) // 2
    spot = canvas[h - sh:, left:left + sw]
    canvas[h - sh:, left:left + sw] = cv2.blendLinear(small, spot, alpha, 1 - alpha)
    return canvas


PALM_ON_DESK = 0.17     # largest palm length, as a share of the desk view's height


def desk_reach(hand):
    """(scale, shift) that put your camera hand on the desk: point * scale + shift.

    A small, comfortable movement covers the whole desk, and a hand held close to the
    camera is drawn smaller so it does not hide the objects.
    """
    x, y = hand.palm_center
    target = np.clip([0.5 + (x - 0.5) * 1.4, 0.15 + (y - 0.25) * 1.55], 0.04, 0.96)
    palm = float(np.linalg.norm(hand.square[9] - hand.square[0]))
    scale = min(1.0, PALM_ON_DESK / max(palm, 1e-6))
    return scale, target - hand.palm_center * scale


def skin_match(image, sample):
    """0..1 for how much each pixel looks like the skin found under `sample`."""
    colour = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    seen = colour[sample > 0]
    if len(seen) < 30:
        return np.ones(sample.shape, np.float32)
    middle = np.median(seen, axis=0)
    spread = np.clip(np.median(np.abs(seen - middle), axis=0) * 1.5, (22, 5, 5), (45, 11, 11))
    far = np.sqrt((((colour - middle) / spread) ** 2).sum(axis=2))
    return np.clip((3.2 - far) / 1.2, 0, 1).astype(np.float32)


def cutout_mask(image, hand, person=None):
    """Your hand and forearm only, without the room around them.

    The middle of each finger and of the palm is always kept. The rim around them is kept only
    where it has your skin colour. `person` (0..1) adds a short forearm or sleeve.
    """
    h, w = image.shape[:2]
    pts = (hand.points * [w, h]).astype(np.int32)
    size = max(float(np.linalg.norm(pts[9] - pts[0])), float(np.linalg.norm(pts[17] - pts[5])), 12.0)

    def outline(thick):
        mask = np.zeros((h, w), np.uint8)
        cv2.fillConvexPoly(mask, pts[[0, 1, 5, 9, 13, 17]], 255)
        cv2.polylines(mask, [pts[[0, 1, 5, 9, 13, 17]]], True, 255, max(3, int(size * thick)))
        for a, b in BONES:
            cv2.line(mask, tuple(map(int, pts[a])), tuple(map(int, pts[b])), 255, max(3, int(size * thick)))
        return mask

    core, rim = outline(0.13), outline(0.34)
    alpha = np.maximum(core / 255.0, rim / 255.0 * skin_match(image, core)).astype(np.float32)
    if person is None:
        return alpha
    # A short forearm that fades out, so it does not end in a hard edge.
    for step, strength in enumerate((1.0, 0.8, 0.55, 0.3)):
        start, end = (pts[0] + (pts[0] - pts[9]) * k * 0.45 for k in (step, step + 1))
        piece = np.zeros((h, w), np.uint8)
        cv2.line(piece, tuple(map(int, start)), tuple(map(int, end)), 255, max(8, int(size * 0.55)))
        alpha = np.maximum(alpha, piece / 255.0 * strength * person).astype(np.float32)
    return alpha


def compose_desk(frame, room, person=None, hand=None, patch=False):
    """The empty desk with just your hand on it. No face, chair or room from the camera.

    Only the small area around the hand is worked on, so it keeps up with the camera.
    With `patch`, also returns (your hand with a see-through surround, its place as fractions).
    """
    canvas = room.copy()
    done = (lambda cut=None: (canvas, cut)) if patch else (lambda cut=None: canvas)
    if hand is None:
        return done()
    h, w = canvas.shape[:2]
    pts = hand.points * [w, h]
    size = max(float(np.linalg.norm(pts[9] - pts[0])), float(np.linalg.norm(pts[17] - pts[5])), 12.0)
    around = np.vstack([pts, pts[0] + (pts[0] - pts[9]) * 1.8])      # includes the forearm
    x0, y0 = np.clip(around.min(axis=0) - size * 0.4, 0, [w - 1, h - 1]).astype(int)
    x1, y1 = np.clip(around.max(axis=0) + size * 0.4, 1, [w, h]).astype(int)
    if x1 - x0 < 8 or y1 - y0 < 8:
        return done()
    fh, fw = frame.shape[:2]
    piece = cv2.resize(frame[y0 * fh // h:y1 * fh // h, x0 * fw // w:x1 * fw // w], (x1 - x0, y1 - y0))
    near = None
    if person is not None:
        mh, mw = person.shape
        part = person[y0 * mh // h:max(y1 * mh // h, y0 * mh // h + 1), x0 * mw // w:max(x1 * mw // w, x0 * mw // w + 1)]
        near = np.clip((cv2.resize(part, (x1 - x0, y1 - y0)) - 0.3) / 0.4, 0, 1).astype(np.float32)
    scale, offset = desk_reach(hand)
    left, top = np.round(np.array([x0, y0]) * scale + offset * [w, h]).astype(int)
    tw, th = max(1, round((x1 - x0) * scale)), max(1, round((y1 - y0) * scale))
    # Cut out at the size it will be drawn: a hand close to the camera then costs no more.
    piece = cv2.resize(piece, (tw, th))
    near = None if near is None else cv2.resize(near, (tw, th))
    local = replace(hand, points=(pts - [x0, y0]) / [x1 - x0, y1 - y0])
    alpha = cv2.GaussianBlur(cutout_mask(piece, local, near), (0, 0), 1.0)
    cx0, cy0, cx1, cy1 = max(left, 0), max(top, 0), min(left + tw, w), min(top + th, h)
    if cx1 > cx0 and cy1 > cy0:
        inside = slice(cy0 - top, cy1 - top), slice(cx0 - left, cx1 - left)
        spot = canvas[cy0:cy1, cx0:cx1]
        canvas[cy0:cy1, cx0:cx1] = cv2.blendLinear(piece[inside], spot, alpha[inside], 1 - alpha[inside])
        if patch:
            see_through = np.dstack([piece[inside], (alpha[inside] * 255).astype(np.uint8)])
            return done((see_through, (cx0 / w, cy0 / h, cx1 / w, cy1 / h)))
    return done()


class Compositor:
    """Runs on a worker thread and only finds you in the picture; the screen does the blending."""

    def __init__(self, current):
        from mediapipe.tasks.python import BaseOptions, vision
        model = ensure_model("selfie_segmenter.tflite").read_bytes()
        self._segmenter = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_buffer=model),
            running_mode=vision.RunningMode.VIDEO, output_confidence_masks=True))
        self.current = current
        self._stamp = 0
        self._previous = None

    def close(self):
        self._segmenter.close()

    def __call__(self, frame):
        name = self.current()
        if name == REAL:
            return name, None
        self._stamp = max(self._stamp + 1, int(time.monotonic() * 1000))
        result = self._segmenter.segment_for_video(mp_image(cv2.resize(frame.image, (256, 256))), self._stamp)
        person = np.squeeze(result.confidence_masks[0].numpy_view()).copy()
        if self._previous is not None and self._previous.shape == person.shape:
            person = 0.75 * person + 0.25 * self._previous
        self._previous = person
        return name, person
