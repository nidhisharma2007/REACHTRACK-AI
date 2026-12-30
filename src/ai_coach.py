import asyncio
import hashlib
import logging
import math
import random
import queue
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer
from PySide6.QtGui import (QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen,
                           QRadialGradient)
from PySide6.QtWidgets import QWidget

CACHE = Path(tempfile.gettempdir()) / "reachtrack_voice"
RATE = 24000
VOICE = "en-US-GuyNeural"
OFFLINE_SCRIPT = (
    "import sys, pyttsx3\n"
    "e = pyttsx3.init()\n"
    "e.setProperty('rate', int(sys.argv[2]))\n"
    "e.save_to_file(sys.stdin.read(), sys.argv[1])\n"
    "e.runAndWait()\n"
)


class CoachVoice(threading.Thread):
    """Speaks on a background thread. Stale tips are dropped, never stacked up."""

    def __init__(self, speed=1.0, enabled=True):
        super().__init__(daemon=True, name="voice")
        self.speed, self.enabled = speed, enabled
        self.level = 0.0
        self.text = ""
        self.text_until = 0.0
        self.busy = False
        self.engine = "not used yet"
        self._pending = queue.Queue(maxsize=1)
        self._cancel = threading.Event()
        self._halt = threading.Event()
        self._offline_until = 0.0

    def say(self, text, urgent=False):
        if self.busy and not urgent:
            return
        while not self._pending.empty():
            try:
                self._pending.get_nowait()
            except queue.Empty:
                break
        if urgent:
            self._cancel.set()
        try:
            self._pending.put_nowait((text, urgent, time.monotonic()))
        except queue.Full:
            pass

    def warm_up(self, phrases):
        def work():
            for text in phrases:
                while self.enabled and not self._halt.is_set() and not self._synth_online(text):
                    self._halt.wait(30)
                if self._halt.is_set() or not self.enabled:
                    return
        threading.Thread(target=work, daemon=True).start()

    def _path(self, text, suffix):
        key = hashlib.sha1(f"{VOICE}|{self.speed:.2f}|{text}".encode()).hexdigest()
        return CACHE / f"{key}{suffix}"

    def _synth_online(self, text):
        path = self._path(text, ".mp3")
        if path.exists():
            return path
        if time.monotonic() < self._offline_until:
            return None
        try:
            import edge_tts
            CACHE.mkdir(exist_ok=True)
            partial = path.with_suffix(f".{threading.get_ident()}.part")
            talk = edge_tts.Communicate(text, VOICE, rate=f"{round((self.speed - 1) * 100):+d}%")
            asyncio.run(asyncio.wait_for(talk.save(str(partial)), timeout=4))
            partial.replace(path)
            return path
        except Exception as exc:
            logging.warning("online voice unavailable: %s", exc)
            self._offline_until = time.monotonic() + 60
            return None

    def _synth_offline(self, text):
        path = self._path(text, ".wav")
        if not path.exists():
            CACHE.mkdir(exist_ok=True)
            subprocess.run([sys.executable, "-c", OFFLINE_SCRIPT, str(path), str(int(175 * self.speed))],
                           input=text, text=True, timeout=10, check=True, capture_output=True)
        return path if path.exists() else None

    def _load(self, text, urgent):
        import miniaudio
        for name, synth in (("natural voice (online)", self._synth_online),
                            ("computer voice (offline)", self._synth_offline)):
            if synth == self._synth_online and not urgent and not self._path(text, ".mp3").exists():
                continue
            try:
                path = synth(text)
                if path:
                    sound = miniaudio.decode_file(str(path), nchannels=1, sample_rate=RATE)
                    self.engine = name
                    return np.array(sound.samples, dtype=np.int16)
            except Exception as exc:
                logging.warning("voice failed: %s", exc)
        self.engine = "no voice, captions only"
        return None

    def run(self):
        while not self._halt.is_set():
            try:
                text, urgent, asked = self._pending.get(timeout=0.1)
            except queue.Empty:
                continue
            self._cancel.clear()
            self.busy = True
            self.text, self.text_until = text, time.monotonic() + 60
            samples = self._load(text, urgent) if self.enabled else None
            stale = not urgent and time.monotonic() - asked > 1.5
            if self._pending.empty() and not stale:
                if samples is None:
                    self._mime(len(text) * 0.06 / self.speed)
                else:
                    self._play(samples)
            self.level, self.busy = 0.0, False
            self.text_until = time.monotonic() + 2.5

    def _mime(self, seconds):
        start = time.monotonic()
        while time.monotonic() - start < seconds and not self._interrupted():
            self.level = 0.25 + 0.25 * abs(math.sin((time.monotonic() - start) * 11))
            time.sleep(0.03)

    def _interrupted(self):
        return self._cancel.is_set() or self._halt.is_set()

    def _play(self, samples):
        import miniaudio
        position = [0]

        def stream():
            wanted = yield b""
            while position[0] < len(samples):
                chunk = samples[position[0]:position[0] + wanted]
                position[0] += len(chunk)
                wanted = yield chunk.tobytes()

        try:
            device = miniaudio.PlaybackDevice(output_format=miniaudio.SampleFormat.SIGNED16,
                                              nchannels=1, sample_rate=RATE, buffersize_msec=60)
            generator = stream()
            next(generator)
            device.start(generator)
        except Exception as exc:
            logging.warning("no sound device: %s", exc)
            self._mime(len(samples) / RATE)
            return
        start, total = time.monotonic(), len(samples) / RATE
        try:
            while time.monotonic() - start < total + 0.08 and not self._interrupted():
                i = int((time.monotonic() - start) * RATE)
                window = samples[i:i + RATE // 50].astype(np.float32)
                rms = float(np.sqrt(np.mean(window ** 2))) if len(window) else 0.0
                self.level = min(1.0, rms / 5000)
                time.sleep(0.02)
        finally:
            device.close()

    def stop(self):
        self._halt.set()


class VoiceBar(QWidget):
    """Slim voice panel: a live waveform and the words being spoken."""

    def __init__(self, voice=None, parent=None):
        super().__init__(parent)
        self.voice = voice
        self.levels = [0.0] * 40
        self.clock = 0.0
        self.words = ""
        self.setFixedHeight(40)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.animate)
        self._timer.start(40)

    def animate(self):
        self.clock += 0.04
        level = self.voice.level if self.voice else 0.0
        quiet = max(self.levels) < 0.01 and level < 0.01
        self.levels = self.levels[1:] + [level]
        if not quiet:
            self.update()

    def say(self, words):
        if words != self.words:
            self.words = words
            self.update()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor("#1E293B"))
        p.drawRoundedRect(QRectF(self.rect()), 12, 12)
        for i, level in enumerate(self.levels):
            height = 3 + min(level, 1.0) * 24 * (0.6 + 0.4 * abs(math.sin(i * 1.3 + self.clock * 5)))
            color = QColor("#14B8A6")
            color.setAlpha(90 + int(165 * min(level * 2, 1.0)))
            p.setBrush(color)
            p.drawRoundedRect(QRectF(20 + i * 5, 20 - height / 2, 2.5, height), 1.2, 1.2)
        p.setPen(QColor("#f1f5f9"))
        p.setFont(QFont("Segoe UI", 13, QFont.DemiBold))
        p.drawText(QRectF(236, 0, self.width() - 256, 40), Qt.AlignVCenter | Qt.AlignLeft | Qt.TextWordWrap, self.words)


class CoachWidget(QWidget):
    """Peter, an original cartoon mentor drawn and animated in code."""

    SKIN, SKIN_DARK = QColor("#f1c3a0"), QColor("#d99a78")
    HAIR, HAIR_LIGHT = QColor("#5b4a42"), QColor("#8a756a")

    def __init__(self, voice=None, parent=None):
        super().__init__(parent)
        self.voice = voice
        self.mouth = 0.0
        self.nod = 0.0
        self.clock = 0.0
        self.happy = False
        self._blink_at = 2.0
        self._nod_at, self._nod_start = 4.0, -10.0
        self.levels = [0.0] * 23
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.animate)
        self._timer.start(50)      # 20 pictures a second is smooth and leaves time for tracking

    def animate(self, dt=0.05):
        self.clock += dt
        level = self.voice.level if self.voice else 0.0
        self.mouth += (level - self.mouth) * (0.65 if level > self.mouth else 0.4)
        if self.clock > self._blink_at + 0.16:
            self._blink_at = self.clock + random.uniform(2.0, 4.5)
        if self.clock > self._nod_at:
            self._nod_start = self.clock
            self._nod_at = self.clock + random.uniform(3.0, 6.0) * (0.5 if level > 0.1 else 1)
        age = self.clock - self._nod_start
        self.nod = math.sin(age * math.pi / 0.35) * 4 if 0 <= age < 0.7 else 0.0
        self.levels = self.levels[1:] + [self.mouth]
        self.update()

    def eyes_open(self):
        age = self.clock - self._blink_at
        return abs(age - 0.08) / 0.08 if 0 <= age <= 0.16 else 1.0

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        p.scale(self.width() / 230, self.height() / 340)
        card = QPainterPath()
        card.addRoundedRect(QRectF(1, 1, 228, 338), 12, 12)
        back = QLinearGradient(0, 0, 0, 290)
        back.setColorAt(0, QColor("#24405a"))
        back.setColorAt(1, QColor("#1E293B"))
        p.fillPath(card, back)
        p.setClipPath(card)
        breath = math.sin(self.clock * 1.7) * 2.0
        self._body(p, breath)
        p.save()
        p.translate(115, 118 + breath * 0.7 + self.nod)
        p.rotate(math.sin(self.clock * 0.6) * 1.6)
        self._head(p)
        p.restore()
        p.fillRect(QRectF(0, 278, 230, 62), QColor("#1E293B"))
        for i, level in enumerate(self.levels):
            height = 4 + min(level, 1.0) * 26 * (0.55 + 0.45 * abs(math.sin(i * 1.7)))
            glow = QColor("#14B8A6")
            glow.setAlpha(70)
            for extra, color in ((2, glow), (0, QColor("#2dd4bf"))):
                p.setPen(Qt.NoPen)
                p.setBrush(color)
                p.drawRoundedRect(QRectF(19 + i * 8.5 - extra, 294 - height / 2 - extra,
                                         4 + 2 * extra, height + 2 * extra), 3, 3)
        p.setPen(QColor("white"))
        p.setFont(QFont("Segoe UI", 11, QFont.Bold))
        p.drawText(QRectF(0, 312, 230, 24), Qt.AlignCenter, "Peter, your coach")

    def _fill(self, p, shape, color):
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawPath(shape)

    def _oval(self, p, x, y, rx, ry, color):
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawEllipse(QPointF(x, y), rx, ry)

    def _line(self, p, color, width, path):
        p.setPen(QPen(color, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.setBrush(Qt.NoBrush)
        p.drawPath(path)

    def _curve(self, a, c, b):
        path = QPainterPath(QPointF(*a))
        path.quadTo(QPointF(*c), QPointF(*b))
        return path

    def _body(self, p, breath):
        neck = QPainterPath()
        neck.addRoundedRect(QRectF(95, 158 + breath, 40, 50), 16, 16)
        self._fill(p, neck, self.SKIN_DARK)
        body = QPainterPath(QPointF(20, 290))
        body.cubicTo(28, 218 + breath, 70, 204 + breath, 96, 196 + breath)
        body.quadTo(115, 214 + breath, 134, 196 + breath)
        body.cubicTo(160, 204 + breath, 202, 218 + breath, 210, 290)
        sweater = QLinearGradient(0, 195, 0, 290)
        sweater.setColorAt(0, QColor("#3f9c92"))
        sweater.setColorAt(1, QColor("#236159"))
        self._fill(p, body, sweater)
        for side in (-1, 1):
            flap = QPainterPath(QPointF(115 + side * 20, 194 + breath))
            flap.lineTo(115, 213 + breath)
            flap.lineTo(115 + side * 28, 217 + breath)
            flap.closeSubpath()
            self._fill(p, flap, QColor("#f4f1ea"))

    def _head(self, p):
        for side in (-1, 1):
            self._oval(p, side * 59, 4, 11, 16, self.SKIN)
            self._oval(p, side * 59, 5, 5, 9, self.SKIN_DARK)
        face = QPainterPath(QPointF(0, -68))
        face.cubicTo(46, -68, 62, -38, 59, 4)
        face.cubicTo(57, 48, 30, 73, 0, 74)
        face.cubicTo(-30, 73, -57, 48, -59, 4)
        face.cubicTo(-62, -38, -46, -68, 0, -68)
        skin = QRadialGradient(QPointF(-18, -20), 120)
        skin.setColorAt(0, QColor("#fbdcc0"))
        skin.setColorAt(0.65, self.SKIN)
        skin.setColorAt(1, self.SKIN_DARK)
        self._fill(p, face, skin)
        for side in (-1, 1):
            self._oval(p, side * 37, 26, 14, 9, QColor(232, 120, 110, 55))
        hair = QPainterPath(QPointF(-61, 2))
        hair.cubicTo(-76, -66, -30, -96, 10, -88)
        hair.cubicTo(50, -90, 74, -54, 61, 2)
        hair.cubicTo(56, -22, 52, -32, 44, -44)
        hair.cubicTo(20, -34, -14, -40, -26, -56)
        hair.cubicTo(-32, -40, -52, -34, -61, 2)
        shade = QLinearGradient(0, -90, 0, -20)
        shade.setColorAt(0, self.HAIR_LIGHT)
        shade.setColorAt(1, self.HAIR)
        self._fill(p, hair, shade)
        self._line(p, QColor(255, 255, 255, 45), 4, self._curve((-30, -70), (0, -88), (34, -74)))
        self._eyes(p)
        lift = self.mouth * 3 + (3 if self.happy else 0)
        for side in (-1, 1):
            self._line(p, self.HAIR, 5.5, self._curve(
                (side * 36, -22 - lift), (side * 23, -30 - lift), (side * 10, -24 - lift)))
        self._line(p, self.SKIN_DARK, 3, self._curve((3, -2), (11, 20), (-3, 21)))
        self._mouth(p)

    def _eyes(self, p):
        openness = max(self.eyes_open(), 0.0)
        drift = math.sin(self.clock * 0.45) * 1.5
        for side in (-1, 1):
            x, y, h = side * 23, -6, 11 * openness
            if h < 1.5:
                self._line(p, self.HAIR, 3, self._curve((x - 12, y), (x, y + 6), (x + 12, y)))
                continue
            white = QPainterPath()
            white.addEllipse(QPointF(x, y), 12.5, h)
            self._fill(p, white, QColor("#fdfdfb"))
            p.save()
            p.setClipPath(white, Qt.IntersectClip)
            self._oval(p, x + drift, y + 1, 7.5, 7.5, QColor("#4d7fa6"))
            self._oval(p, x + drift, y + 1, 4, 4, QColor("#1b1b22"))
            self._oval(p, x + drift + 2.5, y - 2, 2.2, 2.2, QColor("white"))
            p.restore()
            self._line(p, QColor("#4a3a34"), 2.6, self._curve((x - 12.5, y - h * 0.3), (x, y - h * 1.5), (x + 12.5, y - h * 0.3)))

    def _mouth(self, p):
        open_by = self.mouth * 20
        width = 21 - self.mouth * 4
        if open_by < 2:
            depth = 16 if self.happy else 10
            self._line(p, QColor("#9c4f48"), 3.5, self._curve((-22, 39), (0, 39 + depth), (22, 39)))
            return
        shape = QPainterPath(QPointF(-width, 41))
        shape.quadTo(QPointF(0, 37), QPointF(width, 41))
        shape.quadTo(QPointF(0, 45 + open_by * 1.7), QPointF(-width, 41))
        self._fill(p, shape, QColor("#5c2029"))
        p.save()
        p.setClipPath(shape, Qt.IntersectClip)
        self._oval(p, 0, 43 + open_by, 13, 7, QColor("#d9646b"))
        p.fillRect(QRectF(-width, 36, width * 2, 7), QColor("#fbfaf6"))
        p.restore()
        self._line(p, QColor("#a9554f"), 2.5, shape)
