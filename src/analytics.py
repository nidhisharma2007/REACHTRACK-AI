import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

DATA_FILE = Path(__file__).resolve().parent.parent / "data" / "reaches.json"
RATE = 30.0


@dataclass
class Reach:
    helped: bool
    item: str
    seconds: float
    smoothness: float
    straightness: float
    steadiness: float
    speed: float
    final_cm: float
    when: float = field(default_factory=time.time)
    speed_curve: list = field(default_factory=list)
    path: list = field(default_factory=list)
    distance_curve: list = field(default_factory=list)


def moving_average(values, window):
    if len(values) < window:
        return values.copy()
    padded = np.pad(values, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


def smoothness_score(speed):
    """Spectral arc length of the speed curve, mapped to 0..100."""
    if len(speed) < 8 or speed.max() <= 1e-6:
        return 0.0
    n = int(2 ** (np.ceil(np.log2(len(speed))) + 4))
    freq = np.arange(n) * RATE / n
    mag = np.abs(np.fft.fft(speed, n))
    mag /= mag.max()
    keep = freq <= 10
    freq, mag = freq[keep], mag[keep]
    above = np.nonzero(mag >= 0.05)[0]
    freq, mag = freq[: above[-1] + 1], mag[: above[-1] + 1]
    if len(freq) < 2:
        return 100.0
    arc = -np.sum(np.hypot(np.diff(freq) / (freq[-1] - freq[0]), np.diff(mag)))
    return float(np.clip((arc + 6.0) / 4.5 * 100, 0, 100))


class ReachRecorder:
    def __init__(self):
        self.samples = []
        self.started = None

    @property
    def active(self):
        return self.started is not None

    def start(self, t):
        self.started, self.samples = t, []

    def cancel(self):
        self.started, self.samples = None, []

    def add(self, t, point_cm):
        if self.active and (not self.samples or t > self.samples[-1][0]):
            self.samples.append((t, float(point_cm[0]), float(point_cm[1])))

    def finish(self, t, helped, item, final_cm):
        samples, started = self.samples, self.started
        self.cancel()
        if started is None or len(samples) < 8 or samples[-1][0] - samples[0][0] < 0.25:
            return None
        data = np.array(samples)
        times = np.arange(data[0, 0], data[-1, 0], 1 / RATE)
        raw = np.column_stack([np.interp(times, data[:, 0], data[:, i]) for i in (1, 2)])
        path = np.column_stack([moving_average(raw[:, i], 5) for i in (0, 1)])
        calm = np.column_stack([moving_average(raw[:, i], 11) for i in (0, 1)])
        speed = np.linalg.norm(np.diff(path, axis=0), axis=1) * RATE
        length = float(np.sum(np.linalg.norm(np.diff(path, axis=0), axis=1)))
        straight = float(np.linalg.norm(path[-1] - path[0]))
        wobble = float(np.sqrt(np.mean(np.sum((raw - calm) ** 2, axis=1))))
        return Reach(
            helped=helped, item=item, seconds=round(t - started, 2),
            smoothness=round(smoothness_score(speed), 1),
            straightness=round(min(100.0, 100 * straight / length) if length > 0 else 0.0, 1),
            steadiness=round(float(100 * np.exp(-wobble / 1.5)), 1),
            speed=round(float(np.mean(speed)), 1), final_cm=round(final_cm, 1),
            speed_curve=[round(float(v), 1) for v in speed[::2]],
            path=[[round(float(x), 2), round(float(y), 2)] for x, y in path[::2]])


class ReachHistory:
    def __init__(self, path=DATA_FILE):
        self.path = Path(path)
        self.reaches = []
        if self.path.exists():
            try:
                self.reaches = [Reach(**r) for r in json.loads(self.path.read_text("utf-8"))]
            except (ValueError, TypeError):
                self.path.replace(self.path.with_suffix(".bad"))

    def add(self, reach):
        self.reaches.append(reach)
        self.path.parent.mkdir(exist_ok=True)
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps([asdict(r) for r in self.reaches[-500:]]), "utf-8")
        temp.replace(self.path)

    def last(self, helped):
        return next((r for r in reversed(self.reaches) if r.helped == helped), None)
