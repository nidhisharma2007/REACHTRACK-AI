"""Builds workspaces/*.jpg and assets/*.png.

Room panoramas: Poly Haven (CC0): lebombo, st_fagans_interior, brown_photostudio_02 (1k .hdr).
Wood texture: three.js examples (hardwood2_diffuse.jpg).
Usage: python tools/make_assets.py <folder holding those downloads>
"""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
SRC = Path(sys.argv[1])
W, H, TABLE = 1280, 720, 0.72


def hdr(name, key):
    image = cv2.imread(str(SRC / f"{name}.hdr"), cv2.IMREAD_UNCHANGED)
    return image * (key / np.exp(np.log(image.mean(2) + 1e-4).mean()))


def tone(x):
    x = np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0, 1)
    return x ** (1 / 2.2)


def look(pano, yaw, fov=78, horizon=0.40):
    f = W / 2 / np.tan(np.radians(fov) / 2)
    x, y = np.meshgrid(np.arange(W) - W / 2, np.arange(H) - H * horizon)
    lon = np.arctan2(x, f) + np.radians(yaw)
    lat = np.arctan2(y, np.hypot(x, f))
    ph, pw = pano.shape[:2]
    u = ((lon / (2 * np.pi) + 0.5) % 1) * pw
    v = (lat / np.pi + 0.5) * ph
    return cv2.remap(pano, u.astype(np.float32), v.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_WRAP)


def tabletop(room, tint, pale):
    wood = cv2.imread(str(SRC / "wood.jpg")).astype(np.float32) / 255
    wood = np.tile(wood, (2, 3, 1))
    wood = wood * (1 - pale) + pale * (0.55 + 0.45 * wood.mean(2, keepdims=True))
    wood = wood * np.array(tint, np.float32)
    top = int(H * TABLE)
    th, tw = wood.shape[:2]
    corners = np.float32([[0, 0], [tw, 0], [tw, th], [0, th]])
    plane = np.float32([[-60, top], [W + 60, top], [W + 700, H], [-700, H]])
    warped = cv2.warpPerspective(wood, cv2.getPerspectiveTransform(corners, plane), (W, H),
                                 flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT)[top:]
    depth = np.linspace(0, 1, H - top)[:, None, None]
    mirror = cv2.GaussianBlur(room[2 * top - H:top][::-1], (0, 0), 14)
    gloss = 0.22 * (1 - depth) ** 2
    surface = warped * (0.86 + 0.18 * depth) * (1 - gloss) + mirror * gloss
    surface[:3] = surface[:3] * 0.5 + 0.5
    surface[3:9] *= 0.7
    out = room.copy()
    out[top:] = surface
    return out


def rooms():
    plan = (("modern_desk", "lebombo_1k", 62, 0.20, (0.72, 0.80, 0.95), 0.0),
            ("bright_room", "st_fagans_interior_1k", -85, 0.30, (0.97, 0.99, 1.0), 0.7),
            ("cozy_studio", "brown_photostudio_02_1k", 20, 0.20, (0.55, 0.68, 0.90), 0.0))
    for name, source, yaw, key, tint, pale in plan:
        room = tone(look(hdr(source, key), yaw)).astype(np.float32)
        room = cv2.GaussianBlur(room, (0, 0), 1.6)
        out = tabletop(room, tint, pale)
        yy, xx = np.mgrid[0:H, 0:W]
        out *= (1 - 0.22 * ((xx / W - 0.5) ** 2 + (yy / H - 0.5) ** 2) * 2)[..., None]
        cv2.imwrite(str(ROOT / "workspaces" / f"{name}.jpg"), (np.clip(out, 0, 1) * 255).astype(np.uint8),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])


def cylinder(p, radius, half, round_=0.02):
    d = np.stack([np.hypot(p[..., 0], p[..., 2]) - radius + round_, np.abs(p[..., 1]) - half + round_], -1)
    return np.minimum(d.max(-1), 0) + np.linalg.norm(np.maximum(d, 0), axis=-1) - round_


def slab(p, half, round_):
    d = np.abs(p) - np.array(half) + round_
    return np.linalg.norm(np.maximum(d, 0), axis=-1) + np.minimum(d.max(-1), 0) - round_


def at(p, x=0.0, y=0.0, z=0.0):
    return p - np.array([x, y, z])


def turn(p, angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([c * p[..., 0] - s * p[..., 2], p[..., 1], s * p[..., 0] + c * p[..., 2]], -1)


# Each part: (distance, colour in BGR, shine, reflectivity)
def mug(p):
    q = turn(p, -0.25)
    shell = np.maximum(cylinder(q, 0.46, 0.55, 0.05), -cylinder(at(q, y=0.12), 0.39, 0.55, 0.03))
    h = at(q, x=0.47, y=-0.02)
    handle = np.hypot(np.hypot(h[..., 0], h[..., 1]) - 0.28, h[..., 2]) - 0.075
    handle = np.maximum(handle, -h[..., 0] - 0.03)
    return [(np.minimum(shell, handle), (0.10, 0.13, 0.62), 90, 0.10),
            (cylinder(at(q, y=0.36), 0.40, 0.02, 0.005), (0.04, 0.09, 0.18), 120, 0.14)]


def bottle(p):
    body = cylinder(at(p, y=-0.22), 0.34, 0.74, 0.12)
    neck = cylinder(at(p, y=0.66), 0.15, 0.18, 0.02)
    k = 0.16
    h = np.clip(0.5 + 0.5 * (neck - body) / k, 0, 1)
    steel = neck * (1 - h) + body * h - k * h * (1 - h)
    return [(steel, (0.52, 0.36, 0.16), 60, 0.28),
            (cylinder(at(p, y=0.90), 0.18, 0.10, 0.03), (0.78, 0.80, 0.82), 80, 0.5),
            (cylinder(at(p, y=-0.26), 0.348, 0.22, 0.01), (0.90, 0.92, 0.93), 20, 0.03)]


def phone(p):
    q = turn(p, 0.35)
    return [(slab(q, (0.46, 0.94, 0.07), 0.07), (0.20, 0.19, 0.18), 80, 0.35),
            (slab(at(q, z=0.066), (0.42, 0.89, 0.012), 0.01), (0.30, 0.13, 0.05), 300, 0.02)]


def notebook(p):
    q = turn(p, -0.30)
    return [(slab(q, (0.70, 0.90, 0.13), 0.04), (0.36, 0.40, 0.07), 18, 0.03),
            (slab(at(q, x=0.05), (0.69, 0.86, 0.095), 0.01), (0.80, 0.89, 0.94), 8, 0.0),
            (slab(at(q, x=0.46), (0.05, 0.915, 0.145), 0.02), (0.18, 0.62, 0.85), 30, 0.08),
            (slab(at(q, x=-0.1, y=0.35, z=0.13), (0.34, 0.17, 0.006), 0.005), (0.85, 0.90, 0.93), 8, 0.0)]


def ball_of(p, radius, squash=1.0):
    return (np.linalg.norm(p / np.array([1.0, squash, 1.0]), axis=-1) - radius) * min(squash, 1.0)


def apple(p):
    dent = ball_of(at(p, y=0.82), 0.22)
    body = np.maximum(ball_of(at(p, y=-0.05), 0.70, 0.92), -dent)
    stem = cylinder(at(p, x=0.02, y=0.66), 0.035, 0.18, 0.01)
    leaf = ball_of(at(p, x=0.24, y=0.76) * np.array([1.0, 3.2, 2.0]), 0.22) / 3.2
    return [(body, (0.08, 0.10, 0.66), 70, 0.08), (stem, (0.07, 0.16, 0.26), 10, 0.0),
            (leaf, (0.10, 0.48, 0.20), 20, 0.03)]


def ball(p):
    core = ball_of(p, 0.72)
    seam = np.minimum(np.abs(p[..., 0] + 0.25 * p[..., 1]), np.abs(p[..., 1] - 0.2 * p[..., 2])) - 0.035
    return [(core + np.maximum(-seam, 0) * 0, (0.05, 0.36, 0.93), 25, 0.03),
            (np.maximum(ball_of(p, 0.722), seam), (0.92, 0.93, 0.94), 25, 0.03)]


def can(p):
    body = cylinder(p, 0.46, 0.82, 0.07)
    rims = np.minimum(cylinder(at(p, y=0.82), 0.40, 0.05, 0.02), cylinder(at(p, y=-0.82), 0.40, 0.05, 0.02))
    return [(body, (0.20, 0.55, 0.14), 110, 0.22), (rims, (0.80, 0.80, 0.80), 120, 0.55),
            (cylinder(p, 0.463, 0.26, 0.005), (0.90, 0.92, 0.93), 40, 0.08)]


def bowl(p):
    shell = np.maximum(ball_of(at(p, y=0.35), 0.82), -ball_of(at(p, y=0.35), 0.72))
    shell = np.maximum(shell, p[..., 1] - 0.22)
    foot = cylinder(at(p, y=-0.47), 0.36, 0.07, 0.02)
    return [(np.minimum(shell, foot), (0.62, 0.34, 0.14), 90, 0.12)]


def render(shape, path, env, size=360):
    ss = size * 2
    pitch = 0.22
    c, s = np.cos(pitch), np.sin(pitch)
    x, y = np.meshgrid(np.linspace(-1.3, 1.3, ss), np.linspace(1.3, -1.3, ss))
    forward = np.array([0, -s, -c])
    origin = np.stack([x, y * c, -y * s], -1) - forward * 4
    travel = np.zeros((ss, ss))

    def parts(p):
        return shape(p)

    def distance(p):
        return np.min([d for d, *_ in parts(p)], axis=0)

    for _ in range(90):
        travel += np.where(travel < 8, distance(origin + forward * travel[..., None]) * 0.8, 0)
    p = origin + forward * travel[..., None]
    found = parts(p)
    distances = np.stack([d for d, *_ in found])
    hit = distances.min(0) < 0.01
    which = distances.argmin(0)
    colour = np.array([c for _, c, *_ in found])[which]
    shine = np.array([v[2] for v in found])[which]
    mirror = np.array([v[3] for v in found])[which]
    e = 0.003
    normal = np.stack([distance(p + d) - distance(p - d) for d in np.eye(3) * e], -1)
    normal /= np.linalg.norm(normal, axis=-1, keepdims=True) + 1e-9
    occlusion = np.clip(sum((h - distance(p + normal * h)) * w for h, w in ((0.05, 3), (0.12, 2), (0.25, 1))), 0, 0.6)
    light = np.array([-0.55, 0.65, 0.55])
    light = light / np.linalg.norm(light)
    lambert = np.clip(normal @ light, 0, 1)
    halfway = light - forward
    halfway /= np.linalg.norm(halfway)
    gleam = np.clip(normal @ halfway, 0, 1) ** shine * np.clip(shine / 90, 0.1, 1.2)
    bounce = forward - 2 * (normal @ forward)[..., None] * normal
    eh, ew = env.shape[:2]
    u = ((np.arctan2(bounce[..., 0], -bounce[..., 2]) / (2 * np.pi) + 0.5) % 1) * (ew - 1)
    v = np.arccos(np.clip(bounce[..., 1], -1, 1)) / np.pi * (eh - 1)
    seen = env[v.astype(int), u.astype(int)]
    fresnel = mirror + (1 - mirror) * 0.04 + 0.5 * (1 - np.clip(-(normal @ forward), 0, 1)) ** 5
    base = colour ** 2.2
    ambient = 0.35 + 0.25 * np.clip(normal[..., 1], -1, 1)
    linear = base * (ambient + 1.1 * lambert)[..., None] * (1 - occlusion)[..., None]
    linear = linear * (1 - fresnel[..., None] * 0.7) + seen * fresnel[..., None] * 0.7 + gleam[..., None] * 0.6
    rgba = np.dstack([tone(linear) * hit[..., None], hit])
    rgba = cv2.resize(rgba.astype(np.float32), (size, size), interpolation=cv2.INTER_AREA)
    alpha = rgba[..., 3]
    ys, xs = np.nonzero(alpha > 0.02)
    rgba = rgba[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    rgba[..., :3] /= np.maximum(rgba[..., 3:], 1e-3)
    cv2.imwrite(str(path), (np.clip(rgba, 0, 1) * 255).astype(np.uint8))


if __name__ == "__main__":
    if "--extras" not in sys.argv:
        rooms()
    env = cv2.resize(tone(hdr("lebombo_1k", 0.25)).astype(np.float32), (512, 256)) ** 2.2
    for name, shape in (("cup", mug), ("bottle", bottle), ("cell_phone", phone), ("notebook", notebook),
                        ("apple", apple), ("ball", ball), ("can", can), ("bowl", bowl)):
        if "--extras" in sys.argv and name not in ("apple", "ball", "can", "bowl"):
            continue
        render(shape, ROOT / "assets" / f"{name}.png", env)
