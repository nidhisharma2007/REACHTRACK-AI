import os
import queue
import threading
import time
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


WIDEST = 1280


@dataclass
class Frame:
    seq: int
    t: float
    image: np.ndarray


def put_latest(q, item):
    while True:
        try:
            q.put_nowait(item)
            return
        except queue.Full:
            try:
                q.get_nowait()
            except queue.Empty:
                pass


class Enhancer:
    """Gentle contrast and sharpness boost. Values are shared with the settings sliders."""

    def __init__(self, enabled=True, light=1.8, sharp=0.3):
        self.enabled, self.light, self.sharp = enabled, light, sharp
        self.denoise = False
        self._clahe, self._limit, self._curves = None, None, {}

    def __call__(self, image):
        if not self.enabled:
            return image
        level = float(image[::8, ::8].mean())
        if level < 115:
            gamma = round(max(0.65, level / 115), 2)
            if gamma not in self._curves:
                self._curves[gamma] = (np.linspace(0, 1, 256) ** gamma * 255).astype(np.uint8)
            image = cv2.LUT(image, self._curves[gamma])
        if self.light > 0 and level < 135:     # a well lit picture looks best left natural
            ycc = cv2.cvtColor(image, cv2.COLOR_BGR2YCrCb)   # much quicker than LAB
            if self._limit != self.light:
                self._limit = self.light
                self._clahe = cv2.createCLAHE(clipLimit=self.light, tileGridSize=(8, 8))
            ycc[:, :, 0] = self._clahe.apply(ycc[:, :, 0])
            image = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
        if self.sharp > 0:
            blur = cv2.GaussianBlur(image, (3, 3), 0)   # small kernel: far quicker
            image = cv2.addWeighted(image, 1 + self.sharp, blur, -self.sharp, 0)
        return image


class Denoiser:
    """Averages still areas over time to remove low-light grain; moving areas stay current."""

    def __init__(self):
        self.previous = None

    def __call__(self, image):
        old, self.previous = self.previous, image
        if old is None or old.shape != image.shape:
            return image
        change = cv2.cvtColor(cv2.absdiff(image, old), cv2.COLOR_BGR2GRAY)
        change = cv2.GaussianBlur(change, (0, 0), 3).astype(np.float32)
        fresh = np.clip((change - 4) / 14, 0.3, 1.0)
        self.previous = cv2.blendLinear(image, old, fresh, 1 - fresh)
        return self.previous


class LatestReader:
    """Drains a network camera in the background so the picture never falls behind."""

    def __init__(self, cap):
        self.cap, self.image, self.alive = cap, None, True
        self.fresh = threading.Event()
        self.thread = threading.Thread(target=self._drain, daemon=True)
        self.thread.start()

    def _drain(self):
        while self.alive:
            ok, image = self.cap.read()
            self.image = image if ok else None
            self.fresh.set()
            if not ok:
                break
        self.cap.release()

    def read(self):
        if not self.fresh.wait(3.0):
            return False, None
        self.fresh.clear()
        return self.image is not None, self.image

    def set(self, *args):
        return self.cap.set(*args)

    def release(self):
        self.alive = False
        self.thread.join(timeout=1)


def is_network(source):
    return isinstance(source, str) and source.lower().startswith(("http://", "https://", "rtsp://"))


class CameraThread(threading.Thread):
    """Reads one camera and hands every subscriber only the newest frame."""

    def __init__(self, source=0, width=1280, height=720, fps=30, mirror=True, enhancer=None):
        super().__init__(daemon=True, name=f"camera-{source}")
        self.source, self.width, self.height, self.target_fps = source, width, height, fps
        self.mirror, self.enhancer = mirror, enhancer
        self.latest = None
        self.size = ""
        self._denoise = Denoiser()
        self.show_settings = False
        self._history = deque(maxlen=12)
        self.fps = 0.0
        self.problem = ""
        self.dead = False
        self._queues = []
        self._halt = threading.Event()

    def near(self, t):
        """The recent frame taken closest to time t, so drawings line up with their picture."""
        history = list(self._history)
        return min(history, key=lambda f: abs(f.t - t)) if history else self.latest

    def subscribe(self):
        q = queue.Queue(maxsize=1)
        self._queues.append(q)
        return q

    def _open(self):
        if is_network(self.source):
            return LatestReader(cv2.VideoCapture(self.source, cv2.CAP_FFMPEG,
                                                 [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 4000,
                                                  cv2.CAP_PROP_READ_TIMEOUT_MSEC, 4000]))
        is_camera = isinstance(self.source, int)
        if is_camera and os.name == "nt":
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.source)
        if is_camera:
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            cap.set(cv2.CAP_PROP_AUTOFOCUS, 1)
        return cap

    def run(self):
        cap = self._open()
        seq, failures = 0, 0
        last = began = time.monotonic()
        is_file = not isinstance(self.source, int) and not is_network(self.source)
        while not self._halt.is_set():
            if self.show_settings:
                self.show_settings = False
                cap.set(cv2.CAP_PROP_SETTINGS, 1)
            ok, image = cap.read()
            if not ok:
                failures += 1
                if self.latest is None and time.monotonic() - began > 4 and failures >= 3:
                    self.dead = True
                self.problem = "I can't see your camera."
                cap.release()
                if self._halt.wait(0.05 if is_file else 1.0):
                    break
                cap = self._open()
                continue
            failures, self.problem, self.dead = 0, "", False
            if image.shape[1] > WIDEST:     # the models do not need more, and it halves the work
                image = cv2.resize(image, (WIDEST, round(image.shape[0] * WIDEST / image.shape[1])),
                                   interpolation=cv2.INTER_AREA)
            if self.mirror:
                image = cv2.flip(image, 1)
            self.size = f"{image.shape[1]}x{image.shape[0]}"
            if self.enhancer and self.enhancer.enabled:
                image = self.enhancer(self._denoise(image) if self.enhancer.denoise else image)
            now = time.monotonic()
            seq += 1
            frame = Frame(seq, now, image)
            self.latest = frame
            self._history.append(frame)
            for q in self._queues:
                put_latest(q, frame)
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
            last = now
            if is_file:
                self._halt.wait(1 / 30)
        cap.release()

    def stop(self):
        self._halt.set()
