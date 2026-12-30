"""Path traces the three practice rooms into workspaces/*.jpg.  Needs numba.
Usage: python tools/render_rooms.py <room> [samples]   (wood.jpg from the three.js examples in assets/)"""
import sys
from pathlib import Path

import cv2
import numpy as np
from numba import njit

ROOT = Path(__file__).resolve().parent.parent
W, H, FOCAL, HORIZON, EYE = 1280, 720, 914.0, 288.0, 1.25


@njit(cache=False, fastmath=True)
def hit(o, d, lo, hi, groups):
    best, which, axis = 1e9, -1, 0
    ix, iy, iz = 1.0 / (d[0] + 1e-12), 1.0 / (d[1] + 1e-12), 1.0 / (d[2] + 1e-12)
    group, i = 0, -1
    while True:
        i += 1
        if group < groups.shape[0] and i == int(groups[group, 0]):
            entry, leave = 0.0, best
            for k in range(3):
                inv = 1.0 / (d[k] + 1e-12)
                a, b = (groups[group, 2 + k] - o[k]) * inv, (groups[group, 5 + k] - o[k]) * inv
                entry, leave = max(entry, min(a, b)), min(leave, max(a, b))
            if entry > leave:
                i = int(groups[group, 1])
            group += 1
        if i >= lo.shape[0]:
            break
        a, b = (lo[i, 0] - o[0]) * ix, (hi[i, 0] - o[0]) * ix
        near, far, ax = min(a, b), max(a, b), 0
        a, b = (lo[i, 1] - o[1]) * iy, (hi[i, 1] - o[1]) * iy
        if min(a, b) > near:
            near, ax = min(a, b), 1
        far = min(far, max(a, b))
        a, b = (lo[i, 2] - o[2]) * iz, (hi[i, 2] - o[2]) * iz
        if min(a, b) > near:
            near, ax = min(a, b), 2
        far = min(far, max(a, b))
        if near <= far and 1e-4 < near < best:
            best, which, axis = near, i, ax
    return best, which, axis


@njit(cache=False, fastmath=True)
def trace(lo, hi, color, glow, kind, wood, lamps, lamp_color, groups, samples):
    out = np.zeros((H, W, 3))
    for py in range(H):
        np.random.seed(py)
        for px in range(W):
            total = np.zeros(3)
            for s in range(samples):
                o = np.array([0.0, EYE, 0.0])
                d = np.array([(px + np.random.random() - W / 2) / FOCAL,
                              (HORIZON - py - np.random.random()) / FOCAL, 1.0])
                d /= np.sqrt(d @ d)
                weight = np.ones(3)
                for bounce in range(3):
                    t, i, axis = hit(o, d, lo, hi, groups)
                    if i < 0:
                        total += weight * 0.6
                        break
                    if glow[i] > 0:
                        if bounce == 0 or kind[i] == 3:
                            total += weight * color[i] * glow[i]
                        break
                    p = o + d * t
                    n = np.zeros(3)
                    n[axis] = -1.0 if d[axis] > 0 else 1.0
                    c = color[i].copy()
                    if kind[i] == 1:
                        u = int(abs(p[0] * 420.0)) % wood.shape[1]
                        v = int(abs((p[2] if axis == 1 else p[1]) * 420.0)) % wood.shape[0]
                        c *= wood[v, u]
                    if kind[i] == 2 and np.random.random() < 0.06:
                        d = d - 2 * (d @ n) * n
                        o = p + n * 2e-4
                        continue
                    weight *= c
                    o = p + n * 2e-4
                    for k in range(lamps.shape[0]):
                        q = lamps[k, :3] + (np.random.random(3) - 0.5) * lamps[k, 3]
                        to = q - o
                        dist = np.sqrt(to @ to)
                        to /= dist
                        facing = n @ to
                        if facing > 0 and hit(o, to, lo, hi, groups)[0] > dist - 0.05:
                            total += weight * lamp_color[k] * facing / (1.0 + dist * dist)
                    r = np.random.random(3) * 2 - 1
                    while r @ r > 1:
                        r = np.random.random(3) * 2 - 1
                    d = n + r / np.sqrt(r @ r)
                    d /= np.sqrt(d @ d) + 1e-9
            out[py, px] = total / samples
    return out


def rgb(r, g, b):
    """sRGB picked colour to the renderer's linear BGR."""
    return (np.array([b, g, r]) / 255.0) ** 2.2


def scene(theme):
    wall, trim, oak, lamp_tint, sun = {
        "modern_desk": ((214, 208, 198), (240, 238, 232), (150, 104, 70), (1.0, 0.8, 0.55), 9.0),
        "bright_room": ((236, 238, 236), (250, 250, 248), (214, 188, 152), (1.0, 0.92, 0.8), 12.0),
        "cozy_studio": ((62, 92, 94), (206, 190, 166), (112, 72, 50), (1.0, 0.68, 0.36), 4.0),
    }[theme]
    rng = np.random.default_rng(sum(map(ord, theme)))
    boxes = []

    def box(x0, y0, z0, x1, y1, z1, c, kind=0, glow=0.0):
        boxes.append(((x0, y0, z0), (x1, y1, z1), c, glow, kind))

    wood = rgb(*oak)
    box(-4, -0.1, -1, 4, 0, 4.4, wood * 0.8, 1)                     # floor
    box(-4, 0, 4.4, 4, 3.2, 4.5, rgb(*wall))                        # back wall
    box(-3.6, 0, -1, -3.5, 3.2, 4.4, rgb(*wall))
    box(3.5, 0, -1, 3.6, 3.2, 4.4, rgb(*wall))
    box(-4, 3.2, -1, 4, 3.3, 4.5, rgb(235, 232, 228))
    box(-1.7, 0.70, 0.75, 1.7, 0.75, 2.11, wood, 1)                  # table top
    for x in (-1.6, 1.52):
        box(x, 0, 1.95, x + 0.08, 0.70, 2.03, wood * 0.6, 1)
    # bookcase
    for x in (-3.05, -1.42):
        box(x, 0, 3.95, x + 0.05, 2.35, 4.4, wood * 0.75, 1)
    for y in (0.05, 0.55, 1.05, 1.55, 2.05, 2.32):
        box(-3.0, y, 3.95, -1.42, y + 0.035, 4.4, wood * 0.75, 1)
    hues = [(150, 50, 45), (40, 70, 110), (210, 170, 90), (60, 105, 80), (225, 220, 205), (90, 60, 80), (45, 45, 50)]
    for y in (0.585, 1.085, 1.585):
        x = -2.95
        while x < -1.55:
            wide, tall = rng.uniform(0.035, 0.08), rng.uniform(0.25, 0.42)
            if rng.random() < 0.82:
                box(x, y, 4.05 + rng.uniform(0, 0.05), x + wide, y + tall, 4.35, rgb(*hues[rng.integers(7)]))
                x += wide + 0.004
            else:
                box(x + 0.03, y, 4.1, x + 0.17, y + 0.16, 4.24, rgb(228, 214, 190), 2)
                x += 0.24
    # window with garden light
    box(1.25, 0.95, 4.36, 2.75, 2.45, 4.39, rgb(198, 222, 240), 3, 1.25)
    box(1.25, 0.95, 4.35, 2.75, 1.38, 4.37, rgb(120, 160, 105), 3, 0.9)
    for x in (1.2, 1.97, 2.74):
        box(x, 0.9, 4.30, x + 0.06, 2.5, 4.36, rgb(*trim))
    for y in (0.9, 1.72, 2.45):
        box(1.2, y, 4.30, 2.8, y + 0.055, 4.36, rgb(*trim))
    box(2.86, 0.3, 4.12, 3.2, 2.7, 4.3, rgb(186, 160, 130))          # curtain
    # sideboard, plant and floating shelf
    box(1.1, 0.12, 3.75, 2.95, 0.82, 4.3, wood * 0.9, 1)
    for x in (1.7, 2.32):
        box(x, 0.16, 3.74, x + 0.012, 0.78, 3.76, wood * 0.25)
    box(2.35, 0.82, 3.85, 2.62, 1.05, 4.1, rgb(176, 92, 62), 2)
    box(1.3, 0.82, 3.9, 1.62, 0.87, 4.2, rgb(40, 70, 110))
    box(1.33, 0.87, 3.92, 1.6, 0.91, 4.18, rgb(225, 220, 205))
    box(-1.1, 2.02, 4.15, 1.0, 2.06, 4.4, wood * 0.8, 1)
    for x, t, c in ((-0.95, .28, (228, 214, 190)), (-0.7, .18, (60, 105, 80)), (0.62, .24, (176, 92, 62))):
        box(x, 2.06, 4.2, x + 0.15, 2.06 + t, 4.33, rgb(*c), 2)
    box(-0.42, 2.06, 4.34, 0.32, 2.52, 4.38, wood * 0.4)             # framed print
    box(-0.37, 2.11, 4.33, 0.27, 2.47, 4.35, rgb(232, 228, 218))
    box(-0.22, 2.18, 4.32, 0.02, 2.36, 4.34, rgb(196, 120, 84))
    # floor lamp
    box(-1.22, 0, 4.0, -1.19, 1.45, 4.03, rgb(30, 30, 32), 2)
    box(-1.34, 1.45, 3.9, -1.07, 1.72, 4.13, np.array(lamp_tint[::-1]), 3, 1.6)
    groups = []

    def cluster(count, centre, spread, size, shade, glow=0.0, kind=0):
        """Many small pieces, skipped together by rays that miss their bounds."""
        start = len(boxes)
        for _ in range(count):
            c = np.array(centre) + np.clip(rng.normal(0, 1, 3), -2, 2) * spread
            s = rng.uniform(*size)
            box(c[0] - s, c[1] - s * 0.55, c[2] - s * 0.3, c[0] + s, c[1] + s * 0.55, c[2] + s * 0.3,
                shade(), kind, glow)
        low = np.min([b[0] for b in boxes[start:]], axis=0)
        high = np.max([b[1] for b in boxes[start:]], axis=0)
        groups.append((start, len(boxes) - 1, *low, *high))

    cluster(260, (2.48, 1.33, 3.97), (0.11, 0.13, 0.08), (0.012, 0.032),
            lambda: rgb(40 + rng.integers(50), 90 + rng.integers(75), 40))
    cluster(110, (1.95, 1.2, 4.345), (0.36, 0.12, 0.003), (0.02, 0.07),
            lambda: rgb(90 + rng.integers(60), 135 + rng.integers(60), 90), 0.9, 3)
    lo, hi, color, glow, kind = (np.array(v, dtype=np.float64) for v in zip(*boxes))
    lamps = np.array([[2.4, 2.6, 2.0, 0.9], [-1.2, 1.9, 3.6, 0.25], [-0.3, 3.0, 1.2, 1.2]])
    lamp_color = np.array([np.array([1.0, 0.95, 0.9]) * sun, np.array(lamp_tint[::-1]) * 1.4,
                           np.array([0.9, 0.93, 1.0]) * sun * 0.45])
    return lo, hi, color, glow, kind.astype(np.int64), lamps, lamp_color, np.array(groups, dtype=np.float64)


def main(theme, samples):
    wood = cv2.imread(str(ROOT / "assets" / "wood.jpg")).astype(np.float64) / 255
    wood = (wood / wood.mean((0, 1))) ** 1.3
    lo, hi, color, glow, kind, lamps, lamp_color, groups = scene(theme)
    image = trace(lo, hi, color, glow, kind, wood, lamps, lamp_color, groups, samples)
    image = np.minimum(image, 4) * (0.30 / np.median(image.mean(2)))
    x = np.clip(image * (2.51 * image + 0.03) / (image * (2.43 * image + 0.59) + 0.14), 0, 1)
    final = (x ** (1 / 2.2) * 255).astype(np.uint8)
    final = cv2.fastNlMeansDenoisingColored(final, None, 5, 7, 7, 21)
    cv2.imwrite(str(ROOT / "workspaces" / f"{theme}.jpg"), final, [cv2.IMWRITE_JPEG_QUALITY, 93])


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 64)
