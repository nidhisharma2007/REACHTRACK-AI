import math
import time

import cv2
import numpy as np
from PySide6.QtCore import QLineF, QPointF, QRectF, Qt
from PySide6.QtGui import (QColor, QFont, QImage, QPainter, QPainterPath, QPainterPathStroker, QPen,
                           QPolygonF)
from PySide6.QtWidgets import QSizePolicy, QWidget

from .cam_tracking import to_panel
from .detector import SteadyPoint, friendly
from .exercises import RADIUS, FREE_GOAL
from .objects import paint_object, sprite
from .picker import ITEMS
from .state_machine import State
from .workspace import BONES

AMBER, TEAL, GREEN = QColor("#f59e0b"), QColor("#14B8A6"), QColor("#10e07a")
WHITE = QColor(255, 255, 255)
SHADE = QColor(15, 23, 42, 220)
STATUS_COLORS = {State.READY: "#475569", State.LISTENING: "#2563eb", State.CHOSEN: "#7c3aed",
                 State.GUIDING: "#0f766e", State.REACHED: "#15803d"}


def mix(a, b, k):
    return QColor(*(round(x + (y - x) * k) for x, y in
                    zip((a.red(), a.green(), a.blue()), (b.red(), b.green(), b.blue()))))


def closeness_color(k):
    return mix(AMBER, TEAL, k * 2) if k < 0.5 else mix(TEAL, GREEN, (k - 0.5) * 2)


def faded(color, alpha):
    result = QColor(color)
    result.setAlpha(alpha)
    return result


def status_text(state):
    hint = "Blink Twice to Start" if state is State.READY else "Coach On (Space to pause)"
    return f"{state.value.upper()} • {hint}"


def text(p, rect, words, size, ink=WHITE):
    font = QFont("Segoe UI")
    font.setBold(True)
    for points in range(size, 7, -1):
        font.setPointSize(points)
        p.setFont(font)
        if p.fontMetrics().horizontalAdvance(words) <= rect.width():
            break
    p.setPen(ink)
    p.drawText(rect, Qt.AlignCenter | Qt.TextWordWrap, words)


def pill(p, rect, words, fill, size):
    p.setPen(Qt.NoPen)
    p.setBrush(fill)
    p.drawRoundedRect(rect, rect.height() / 2, rect.height() / 2)
    text(p, rect.adjusted(10, 0, -10, 0), words, size)


class CameraPanel(QWidget):
    def __init__(self, title):
        super().__init__()
        self.title = title
        self.scene = {}
        self._source = self._key = self._picture = None
        self.mouse = None
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        self._previous = None
        self._fade_from = 0.0
        self._toast, self._toast_until = "", 0.0
        self._anchor = SteadyPoint()

    def mousePressEvent(self, event):
        self._pointer(event, True)

    def mouseMoveEvent(self, event):
        self._pointer(event, True)

    def mouseReleaseEvent(self, event):
        self._pointer(event, False)

    def _pointer(self, event, down):
        if self.mouse and "view" in self.scene:
            x, y, w, h = self.scene["view"]
            at = event.position()
            self.mouse((x + at.x() / self.width() * w, y + at.y() / self.height() * h), down)

    def show_scene(self, **scene):
        self.scene = scene
        self.update()

    def switch(self, toast):
        now = time.monotonic()
        self._previous = self.grab(self.rect()) if self.isVisible() else None
        self._fade_from, self._toast, self._toast_until = now, toast, now + 2.0

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        p.setRenderHint(QPainter.SmoothPixmapTransform, "machine" in self.scene)
        shape = QPainterPath()
        shape.addRoundedRect(QRectF(self.rect()), 12, 12)
        p.setClipPath(shape)
        p.fillRect(self.rect(), QColor("#1E293B"))
        image = self.scene.get("image")
        if image is None:
            text(p, QRectF(self.rect()).adjusted(20, 0, -20, 0), self.scene.get("message") or "Opening your camera...", 16)
            return
        p.drawImage(QRectF(self.rect()), self._scaled(image))
        self._goal(p)
        self._objects(p)
        self._hand_in_front(p, image)
        self._hand(p)
        self._tether(p)
        self._instruction(p)
        self._carousel(p)
        self._eye_setup(p)
        self._cursor(p)
        self._labels(p)
        self._transition(p)

    def _scaled(self, image):
        """Crop and resize once per new picture. OpenCV does this far faster than the painter."""
        ratio = self.devicePixelRatioF()
        size = (max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio)))
        key = (self.scene["view"], size)
        if self._source is not image or self._key != key:
            h, w = image.shape[:2]
            x, y, vw, vh = self.scene["view"]
            left, top = int(x * w), int(y * h)
            crop = image[top:top + max(1, round(vh * h)), left:left + max(1, round(vw * w))]
            small = cv2.resize(crop, size, interpolation=cv2.INTER_LINEAR)
            self._picture = QImage(small.data, size[0], size[1], small.strides[0], QImage.Format_BGR888).copy()
            self._source, self._key = image, key
        return self._picture

    def place(self, point):
        return QPointF(*to_panel(point, self.scene["view"], self.width(), self.height()))

    def _goal(self, p):
        runner = self.scene.get("exercise")
        idle = runner is None or runner.current is None or runner.stage == "idle"
        if idle and not self.scene.get("virtual"):
            return
        x, y = FREE_GOAL if idle else runner.current.goal
        wide = RADIUS * 9 / 16
        rect = QRectF(self.place((x - wide, y - RADIUS * 0.4)), self.place((x + wide, y + RADIUS * 0.4)))
        color = GREEN if not idle and runner.stage == "done" else QColor("#38bdf8")
        pulse = 0.5 + 0.5 * math.sin(time.monotonic() * 4)
        p.setBrush(faded(color, 70))
        p.setPen(QPen(faded(color, 90), 6 + 10 * pulse))
        p.drawEllipse(rect)
        p.setPen(QPen(color, 3))
        p.drawEllipse(rect)
        top = QPointF(rect.center().x(), rect.center().y() - rect.height() * 2.2)
        p.setPen(QPen(WHITE, 3))
        p.drawLine(rect.center(), top)
        p.setPen(Qt.NoPen)
        p.setBrush(color)
        p.drawPolygon(QPolygonF([top, top + QPointF(34, 10), top + QPointF(0, 20)]))
        pill(p, QRectF(rect.center().x() - 40, rect.bottom() - 6, 80, 22), "GOAL", SHADE, 10)

    def _eye_setup(self, p):
        dot = self.scene.get("dot")
        if dot is None:
            return
        words, x = dot
        p.fillRect(self.rect(), QColor(15, 23, 42, 215))
        at = QPointF(self.width() * x, self.height() * 0.5)
        p.setPen(Qt.NoPen)
        p.setBrush(faded(TEAL, 90))
        p.drawEllipse(at, 30, 30)
        p.setBrush(WHITE)
        p.drawEllipse(at, 9, 9)
        text(p, QRectF(10, self.height() * 0.2, self.width() - 20, 40),
             f"Keep your head still. Look at the {words} dot.", 16)

    def _carousel(self, p):
        picker = self.scene.get("picker")
        if picker is None or not picker.open:
            return
        w, h = self.width(), self.height()
        box = QRectF(10, h * 0.5, w - 20, h * 0.5 - 10)
        p.setPen(Qt.NoPen)
        p.setBrush(QColor(15, 23, 42, 236))
        p.drawRoundedRect(box, 14, 14)
        text(p, QRectF(box.x(), box.y() + 4, box.width(), 22), "Slide left or right. Lower your fingers to choose.", 11)
        slot = box.width() / 5
        for offset in range(-2, 3):
            item, title, _ = ITEMS[(picker.index + offset) % len(ITEMS)]
            card = QRectF(box.x() + (offset + 2) * slot + 6, box.y() + 30, slot - 12, box.height() - 40)
            chosen = offset == 0
            p.setPen(QPen(TEAL, 3) if chosen else Qt.NoPen)
            p.setBrush(QColor(20, 184, 166, 60) if chosen else QColor(30, 41, 59))
            p.drawRoundedRect(card, 12, 12)
            picture = sprite(item)
            room = card.adjusted(8, 8, -8, -28)
            scale = min(room.width() / picture.width(), room.height() / picture.height()) * (1.0 if chosen else 0.75)
            size = QPointF(picture.width() * scale, picture.height() * scale)
            p.drawImage(QRectF(room.center() - size / 2, room.center() + size / 2), picture)
            text(p, QRectF(card.x(), card.bottom() - 26, card.width(), 24), title, 12 if chosen else 10)

    def _instruction(self, p):
        runner = self.scene.get("exercise")
        if runner is not None and runner.message and runner.stage != "idle":
            width = min(430, self.width() - 20)
            pill(p, QRectF((self.width() - width) / 2, 78, width, 34), runner.message, QColor("#1d4ed8"), 12)

    def _objects(self, p):
        machine = self.scene.get("machine")
        if machine is None:
            return
        grab = self.scene.get("grab")
        held_id = grab.held if grab else None
        for obj in sorted(self.scene.get("objects", ()), key=lambda o: o.id == held_id):
            x0, y0, x1, y1 = obj.box
            rect = QRectF(self.place((x0, y0)), self.place((x1, y1)))
            held = grab is not None and obj.id == grab.held
            if obj.virtual:
                paint_object(p, rect, obj.name, held)
            chosen = obj.id == machine.target
            hovering = grab is not None and obj.id == grab.hover
            marked = machine.state is State.LISTENING and obj.id == machine.highlight
            color = GREEN if held or chosen else TEAL if hovering else AMBER if marked else None
            p.setBrush(Qt.NoBrush)
            if color:
                for width, alpha in ((10, 60), (3, 255)):
                    p.setPen(QPen(faded(color, alpha), width, Qt.DashLine if obj.hidden else Qt.SolidLine))
                    p.drawRoundedRect(rect, 12, 12)
            elif not obj.virtual and machine.state is not State.READY:
                p.setPen(QPen(faded(WHITE, 110), 2))
                p.drawRoundedRect(rect, 12, 12)
            if held or chosen or hovering or marked:
                words = f"Grabbed: {friendly(obj.name).title()}" if held else friendly(obj.name).title()
                pill(p, QRectF(rect.center().x() - 90, rect.top() - 32, 180, 26), words, SHADE, 11)

    def _hand_in_front(self, p, image):
        """Repaint your real hand over the drawn objects, so you are seen reaching and holding them.

        This is skipped unless the hand is actually over an object, because it is costly to draw.
        """
        hand, grab = self.scene.get("hand"), self.scene.get("grab")
        drawn = [o for o in self.scene.get("objects", ()) if o.virtual]
        if hand is None or grab is None or not drawn:
            return
        holding = grab.held is not None
        if self.scene.get("patch") is not None:
            if not holding:     # a held object stays in front, so it looks gripped
                cut, (x0, y0, x1, y1) = self.scene["patch"]
                cut = np.ascontiguousarray(cut)
                picture = QImage(cut.data, cut.shape[1], cut.shape[0], cut.strides[0], QImage.Format_ARGB32)
                p.drawImage(QRectF(self.place((x0, y0)), self.place((x1, y1))), picture)
            return
        pts = [self.place(q) for q in hand.points]
        over = QPainterPath()
        around = QPolygonF(pts).boundingRect()
        for obj in drawn:
            x0, y0, x1, y1 = obj.box
            rect = QRectF(self.place((x0, y0)), self.place((x1, y1)))
            if rect.intersects(around):
                over.addRect(rect)
        if over.isEmpty():
            return
        size = math.hypot(pts[9].x() - pts[0].x(), pts[9].y() - pts[0].y())
        outline = QPainterPath()
        for a, b in BONES:
            if holding and not (1 <= b <= 4 or 6 <= b <= 8):
                continue
            outline.moveTo(pts[a])
            outline.lineTo(pts[b])
        stroker = QPainterPathStroker()
        stroker.setWidth(max(10.0, size * 0.24))
        stroker.setCapStyle(Qt.RoundCap)
        shape = stroker.createStroke(outline)
        if not holding:
            shape.addPolygon(QPolygonF([pts[i] for i in (0, 1, 5, 9, 13, 17)]))
        shape.setFillRule(Qt.WindingFill)
        p.save()
        p.setClipPath(over, Qt.IntersectClip)
        p.setClipPath(shape, Qt.IntersectClip)
        p.drawImage(QRectF(self.rect()), self._scaled(image))
        p.restore()

    def _hand(self, p):
        hand = self.scene.get("hand")
        for one in (hand, *hand.others) if hand is not None else ():
            self._skeleton(p, one)

    def _skeleton(self, p, hand):
        pts = [self.place(q) for q in hand.points]
        size = math.hypot(pts[9].x() - pts[0].x(), pts[9].y() - pts[0].y())
        unit = max(1.2, size * 0.014)
        lines = [QLineF(pts[a], pts[b]) for a, b in BONES]
        # One soft pass and one bright pass, each in a single call: quick to draw.
        p.setPen(QPen(faded(TEAL, 60), unit * 4, Qt.SolidLine, Qt.RoundCap))
        p.drawLines(lines)
        p.setPen(QPen(mix(TEAL, WHITE, 0.25), unit * 1.3, Qt.SolidLine, Qt.RoundCap))
        p.drawLines(lines)
        p.setPen(QPen(faded(WHITE, 230), unit * 0.5))
        p.setBrush(QColor(15, 118, 110))
        for i, point in enumerate(pts):
            radius = unit * (1.5 if i in (4, 8, 12, 16, 20) else 1.0)
            p.drawEllipse(point, radius, radius)

    def _cursor(self, p):
        grip, grab = self.scene.get("grip"), self.scene.get("grab")
        if grip is None or grab is None:
            return
        at = self.place(grip.point)
        p.setBrush(Qt.NoBrush)
        if grip.active:
            p.setPen(Qt.NoPen)
            for radius, color in ((18, faded(GREEN, 70)), (10, GREEN)):
                p.setBrush(color)
                p.drawEllipse(at, radius, radius)
        elif grab.hover is not None:
            for width, color in ((9, faded(TEAL, 80)), (3, TEAL)):
                p.setPen(QPen(color, width))
                p.drawEllipse(at, 13, 13)
        else:
            p.setPen(QPen(faded(WHITE, 190), 2.5))
            p.drawEllipse(at, 11, 11)

    def _tether(self, p):
        machine, hand = self.scene.get("machine"), self.scene.get("hand")
        if machine is None or machine.state is not State.GUIDING or not machine.helped:
            return
        guide = machine.guidance
        obj = next((o for o in self.scene["objects"] if o.id == machine.target), None)
        if obj is None or hand is None or guide is None:
            return
        color = closeness_color(guide.closeness)
        start = self.place(self._anchor(hand.palm_center, time.monotonic()))
        end = self.place(obj.center)
        sag = min(60.0, math.hypot(end.x() - start.x(), end.y() - start.y()) * 0.18) * (1 - guide.closeness)
        path = QPainterPath(start)
        path.quadTo(QPointF((start.x() + end.x()) / 2, (start.y() + end.y()) / 2 + sag), end)
        p.setBrush(Qt.NoBrush)
        for width, alpha in ((16, 50), (8, 100), (4, 255)):
            p.setPen(QPen(faded(color, alpha), width, Qt.SolidLine, Qt.RoundCap))
            p.drawPath(path)
        p.drawEllipse(end, 14, 14)
        if not guide.on_target:
            self._arcs(p, guide.offset, color)

    def _arcs(self, p, offset, color):
        pulse = abs(math.sin(time.monotonic() * 3))
        w, h = self.width(), self.height()
        sides = []
        if abs(offset[0]) > 0.05:
            sides.append((QPointF(w - 14 if offset[0] > 0 else 14, h / 2), 0 if offset[0] > 0 else 180))
        if abs(offset[1]) > 0.07:
            sides.append((QPointF(w / 2, h - 14 if offset[1] > 0 else 14), 270 if offset[1] > 0 else 90))
        p.setBrush(Qt.NoBrush)
        for at, angle in sides:
            for ring in range(3):
                radius = 24 + ring * 14 + pulse * 5
                center = QPointF(at.x() - math.cos(math.radians(angle)) * 46,
                                 at.y() + math.sin(math.radians(angle)) * 46)
                p.setPen(QPen(faded(color, 230 - ring * 60), 5 - ring, Qt.SolidLine, Qt.RoundCap))
                p.drawArc(QRectF(center.x() - radius, center.y() - radius, 2 * radius, 2 * radius),
                          (angle - 38) * 16, 76 * 16)

    def _labels(self, p):
        w, h = self.width(), self.height()
        if self.title:
            pill(p, QRectF(10, 10, min(150, w - 20), 26), self.title, SHADE, 10)
        machine = self.scene.get("machine")
        if machine is not None:
            runner = self.scene.get("exercise")
            busy = runner is not None and runner.active
            pill(p, QRectF(10, 42, min(340, w - 20), 30),
                 "EXERCISE • Coach On (Space to pause)" if busy else self.scene.get("blink") or status_text(machine.state),
                 QColor(STATUS_COLORS[State.GUIDING if busy else machine.state]), 11)
            if not (self.scene.get("picker") and self.scene["picker"].open):
                pill(p, QRectF(10, h - 38, 260, 28), f"Hand: {self.scene.get('gesture', 'Ready')}" if self.scene.get("hand") else "Show your hand", SHADE, 10)
            guide = machine.guidance
            if machine.state is State.GUIDING and machine.helped and guide is not None:
                words = "Right there!" if guide.on_target else f"How Close: about {guide.distance_cm:.0f} cm"
                pill(p, QRectF((w - 220) / 2, h - 38, 220, 28), words, SHADE, 10)
        if self.scene.get("message"):
            pill(p, QRectF(10, h - 92, w - 20, 40), self.scene["message"], SHADE, 12)

    def _transition(self, p):
        now = time.monotonic()
        k = (now - self._fade_from) / 0.4
        if self._previous is not None and k < 1:
            p.setOpacity(1 - k)
            p.drawPixmap(self.rect(), self._previous)
            p.setOpacity(1)
        if now < self._toast_until:
            width = min(340, self.width() - 20)
            pill(p, QRectF((self.width() - width) / 2, 86, width, 38), self._toast, SHADE, 12)
