import logging
import queue
import threading
import time
from dataclasses import dataclass
from typing import Any


@dataclass
class Result:
    seq: int
    t: float
    value: Any


class InferenceWorker(threading.Thread):
    """Runs one model on its own thread. Old frames are dropped, never queued."""

    def __init__(self, name, frames, factory, min_interval=0.0):
        super().__init__(daemon=True, name=name)
        self.frames, self.factory, self.min_interval = frames, factory, min_interval
        self.result = None
        self.ready = False
        self.error = ""
        self.failures = 0
        self.fps = 0.0
        self.delay = 0.0
        self._halt = threading.Event()

    def run(self):
        try:
            process = self.factory()
        except Exception as exc:
            logging.exception("%s could not start", self.name)
            self.error = str(exc)
            return
        self.ready = True
        last = time.monotonic()
        while not self._halt.is_set():
            try:
                frame = self.frames.get(timeout=0.1)
            except queue.Empty:
                continue
            started = time.monotonic()
            try:
                value = process(frame)
            except Exception as exc:
                logging.exception("%s failed", self.name)
                self.error = str(exc)
                self.failures += 1
                self._halt.wait(0.5)
                continue
            now = time.monotonic()
            self.error, self.failures = "", 0
            self.result = Result(frame.seq, frame.t, value)
            self.delay = now - frame.t
            self.fps = 0.9 * self.fps + 0.1 / max(now - last, 1e-3)
            last = now
            spare = self.min_interval - (now - started)
            if spare > 0:
                self._halt.wait(spare)
        close = getattr(process, "close", None)
        if close:
            close()

    def stop(self):
        self._halt.set()
