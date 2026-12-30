import logging
import time

import numpy as np


def cover_view(image_w, image_h, panel_w, panel_h, center=(0.5, 0.5), zoom=1.0):
    """Visible part of the picture, as fractions, that fills a panel with no black bars."""
    scale = max(panel_w / image_w, panel_h / image_h) * zoom
    size = np.array([panel_w / (image_w * scale), panel_h / (image_h * scale)])
    origin = np.clip(np.asarray(center) - size / 2, 0, 1 - size)
    return (*origin, *size)


def to_panel(point, view, panel_w, panel_h):
    x, y, w, h = view
    return ((point[0] - x) / w * panel_w, (point[1] - y) / h * panel_h)


class VirtualCamera:
    """Smooth digital pan and tilt. All values are fractions of the full picture."""

    def __init__(self, max_zoom=1.35):
        self.max_zoom = max_zoom
        self.center = np.array([0.5, 0.5])
        self.zoom = 1.15
        self.pan = 0.0
        self.tilt = 0.0
        self.visible = None

    def update(self, points, dt):
        goal, zoom = np.array([0.5, 0.5]), min(1.15, self.max_zoom)
        if len(points):
            pts = np.clip(np.asarray(points), 0, 1)
            low, high = pts.min(axis=0), pts.max(axis=0)
            goal = (low + high) / 2
            zoom = float(np.clip(1 / max(float((high - low).max()) + 0.2, 1e-3), 1.0, self.max_zoom))
        goal = goal + np.array([self.pan, self.tilt]) * 0.2
        ease = 1 - np.exp(-dt * 3.0)
        move = goal - self.center
        if np.linalg.norm(move) > 0.015:
            self.center = self.center + move * ease
        self.zoom += (zoom - self.zoom) * ease
        half = 0.5 / self.zoom if self.visible is None else np.asarray(self.visible) / 2
        self.center = np.clip(self.center, half, 1 - half)
        return self.view

    @property
    def view(self):
        size = 1 / self.zoom
        return (*(self.center - size / 2), size, size)


class SerialPanTilt:
    """Optional motor mount. Sends lines like 'P95 T88' to arduino/pan_tilt.ino."""

    def __init__(self, port, baud=115200):
        import serial
        self._link = serial.Serial(port, baud, timeout=0, write_timeout=0.05)
        self.pan = self.tilt = 90.0
        self._last = 0.0

    def follow(self, point):
        now = time.monotonic()
        if now - self._last < 0.15:
            return
        self._last = now
        ex, ey = np.asarray(point) - 0.5
        if abs(ex) > 0.1:
            self.pan = float(np.clip(self.pan + ex * 6, 20, 160))
        if abs(ey) > 0.1:
            self.tilt = float(np.clip(self.tilt + ey * 6, 50, 130))
        try:
            self._link.write(f"P{self.pan:.0f} T{self.tilt:.0f}\n".encode())
        except Exception:
            logging.exception("camera motor did not respond")

    def close(self):
        self._link.close()
