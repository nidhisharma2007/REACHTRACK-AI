import json
import logging
import queue
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, QUrl
from PySide6.QtGui import QColor, QDesktopServices, QFont, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (QCheckBox, QFrame, QGridLayout, QGroupBox, QHBoxLayout, QLabel, QLineEdit,
                               QMainWindow, QPushButton, QScrollArea, QSlider, QSpinBox, QTabWidget,
                               QToolButton, QVBoxLayout, QWidget)

from dataclasses import replace

from . import workspace
from .ai_coach import CoachVoice, CoachWidget
from .analytics import DATA_FILE, ReachHistory, ReachRecorder
from .blink_gaze import BlinkDetector, FaceTracker
from .cam_tracking import SerialPanTilt, VirtualCamera, cover_view, to_panel
from .camera_thread import CameraThread, Enhancer, is_network
from .detector import (TABLE_OBJECTS, HandDetector, ObjectDetector, ObjectTracker, OneEuro, friendly,
                       user_side)
from .eyehand import EyeCalibration, EyeHandLog, EyeHandTimer
from .exercises import EXERCISES, FREE_GOAL, Exercise, ExerciseLog, ExerciseRunner
from .gestures import (REACHING_SWIPE_DISTANCE, SWIPE_DISTANCE, GestureRecognizer, Grip, fingers_out, is_fist,
                       is_thumb_up, is_two_fingers, pinch_ratio)
from .hud import CameraPanel
from .report import save_report
from .objects import GrabController, PracticeObject, practice_objects
from .picker import Picker
from .state_machine import PHRASES, State, StateMachine, common_phrases, px_scale
from .worker import InferenceWorker

SETTINGS_FILE = DATA_FILE.with_name("settings.json")
DEFAULTS = {"blink": 5, "voice_speed": 100, "voice_on": True, "pan": 0, "tilt": 0,
            "objects": ["cup", "bottle", "cell phone", "book", "remote"], "motor_port": "",
            "front_camera": 0, "back_camera": 1, "two_cameras": False,
            "mirror_front": True, "mirror_back": True, "sharp_picture": True, "denoise": False, "eye_limits": [], "light": 12, "sharp": 25,
            "scene": "Desk Only", "layout": 3, "phone_url": "", "phone_blinks": True, "follow_hand": True, "last_room": "Desk Only", "practice_real": False, "swap_hands": False}
STYLE = """
QWidget { background:#0F172A; color:#e2e8f0; font-family:'Segoe UI'; font-size:14px; }
QTabWidget::pane { border:none; }
QTabBar { background:#0F172A; }
QTabBar::tab { background:#1E293B; padding:7px 22px; margin:4px 3px; border-radius:12px; font-weight:600; }
QTabBar::tab:selected { background:#14B8A6; color:#04201d; }
QPushButton, QToolButton { background:#14B8A6; color:#04201d; border:none; border-radius:12px;
    padding:9px 8px; font-weight:700; }
QPushButton:hover, QToolButton:hover { background:#2dd4bf; }
QPushButton#quiet { background:#1E293B; color:#e2e8f0; border:1px solid #334155; }
QPushButton#quiet:hover { border-color:#14B8A6; }
QGroupBox { font-weight:600; border:1px solid #334155; border-radius:12px; margin-top:14px; padding:14px; }
QGroupBox::title { subcontrol-origin:margin; left:12px; }
QFrame#card { background:#1E293B; border-radius:12px; }
QFrame#card QLabel { background:#1E293B; }
QLineEdit, QSpinBox { background:#1E293B; border:1px solid #334155; border-radius:8px; padding:6px; }
QScrollArea { border:none; }
QCheckBox::indicator { width:15px; height:15px; border:2px solid #64748b; border-radius:4px; }
QCheckBox::indicator:checked { background:#14B8A6; border-color:#14B8A6; }
QScrollBar:vertical { background:#0F172A; width:10px; }
QScrollBar::handle:vertical { background:#334155; border-radius:5px; min-height:30px; }
QScrollBar::add-line, QScrollBar::sub-line, QScrollBar::add-page, QScrollBar::sub-page { background:none; height:0; }
QSlider::groove:horizontal { height:6px; background:#334155; border-radius:3px; }
QSlider::handle:horizontal { width:18px; margin:-6px 0; border-radius:9px; background:#14B8A6; }
"""


def load_settings():
    try:
        saved = json.loads(SETTINGS_FILE.read_text("utf-8"))
    except (OSError, ValueError):
        return dict(DEFAULTS)
    if saved.get("layout", 0) < 3:   # settings from an older version: start in the clean desk view
        if saved.get("scene") != workspace.REAL:
            saved["scene"] = workspace.DESK
        saved["last_room"], saved["layout"] = workspace.DESK, 3
    return {**DEFAULTS, **saved}


def label(text, size=14, color="#e2e8f0", bold=False, center=False):
    widget = QLabel(text)
    widget.setWordWrap(True)
    widget.setStyleSheet(f"font-size:{size}px; color:{color}; font-weight:{700 if bold else 400};")
    if center:
        widget.setAlignment(Qt.AlignCenter)
    return widget


def card():
    frame = QFrame()
    frame.setObjectName("card")
    return frame, QVBoxLayout(frame)


def backdrop(widget):
    p = QPainter(widget)
    p.setRenderHint(QPainter.Antialiasing)
    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#1E293B"))
    p.drawRoundedRect(widget.rect(), 12, 12)
    return p


class Chart(QWidget):
    def __init__(self, title, unit, bars=True, color="#14B8A6"):
        super().__init__()
        self.title, self.unit, self.bars, self.color = title, unit, bars, QColor(color)
        self.values = []
        self.setMinimumHeight(150)

    def set_values(self, values):
        self.values = list(values)
        self.update()

    def paintEvent(self, _):
        p = backdrop(self)
        p.setPen(QColor("#f1f5f9"))
        p.setFont(QFont("Segoe UI", 12, QFont.Bold))
        p.drawText(16, 28, self.title)
        area = QRectF(16, 44, self.width() - 32, self.height() - 66)
        p.setFont(QFont("Segoe UI", 9))
        p.setPen(QColor("#94a3b8"))
        if not self.values:
            p.drawText(area, Qt.AlignCenter, "Your reaches will show up here.")
            return
        p.drawText(QRectF(16, 10, area.width(), 22), Qt.AlignRight, self.unit)
        top = 100.0 if self.bars else max(max(self.values) * 1.15, 1.0)
        if self.bars:
            step = area.width() / max(len(self.values), 8)
            for i, value in enumerate(self.values):
                height = max(2.0, (area.height() - 16) * value / top)
                bar = QRectF(area.x() + i * step + 4, area.bottom() - height, step - 8, height)
                p.setPen(Qt.NoPen)
                p.setBrush(self.color)
                p.drawRoundedRect(bar, 5, 5)
                p.setPen(QColor("#f1f5f9"))
                p.drawText(QRectF(bar.x() - 4, bar.y() - 16, bar.width() + 8, 14), Qt.AlignCenter, f"{value:.0f}")
        else:
            span = max(len(self.values) - 1, 1)
            p.setPen(QPen(self.color, 3))
            p.drawPolyline(QPolygonF([QPointF(area.x() + area.width() * i / span,
                                              area.bottom() - area.height() * v / top)
                                      for i, v in enumerate(self.values)]))
            p.setPen(QColor("#94a3b8"))
            for side, words in ((Qt.AlignLeft, "Start"), (Qt.AlignRight, "Finish")):
                p.drawText(QRectF(16, area.bottom() + 4, area.width(), 16), side, words)


class PathView(QWidget):
    def __init__(self, color):
        super().__init__()
        self.color, self.points = QColor(color), []
        self.setMinimumHeight(170)

    def set_path(self, points):
        self.points = list(points)
        self.update()

    def paintEvent(self, _):
        p = backdrop(self)
        p.setPen(QColor("#94a3b8"))
        if len(self.points) < 2:
            p.drawText(self.rect(), Qt.AlignCenter, "Your hand's path will show here.")
            return
        data = np.array(self.points)
        low, high = data.min(axis=0), data.max(axis=0)
        scale = min((self.width() - 100) / max(high[0] - low[0], 1), (self.height() - 60) / max(high[1] - low[1], 1))
        middle = np.array([self.width() / 2, self.height() / 2])
        placed = [QPointF(*((point - (low + high) / 2) * scale + middle)) for point in data]
        p.setPen(QPen(QColor("#475569"), 2, Qt.DashLine))
        p.drawLine(placed[0], placed[-1])
        p.setPen(QPen(self.color, 4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
        p.drawPolyline(QPolygonF(placed))
        p.setPen(QColor("#e2e8f0"))
        for point, words in ((placed[0], "Start"), (placed[-1], "End")):
            p.setBrush(self.color)
            p.drawEllipse(point, 6, 6)
            p.drawText(point + QPointF(9, -7), words)


class Engine:
    """Connects the cameras, the model threads and the event queue."""

    def __init__(self, source, settings, back=None, keep=lambda: None):
        self.settings = settings
        self.enhancer = Enhancer(settings["sharp_picture"], settings["light"] / 10, settings["sharp"] / 100)
        self.enhancer.denoise = settings["denoise"]
        self.dual = back is not None and back != source
        self.front = CameraThread(source, mirror=settings["mirror_front"], enhancer=self.enhancer)
        self.camera = (CameraThread(back, mirror=settings["mirror_back"], enhancer=self.enhancer)
                       if self.dual else self.front)
        self.events = queue.Queue()
        self.reaching = False
        self.blink = BlinkDetector(settings["blink"])
        self.allowed = list(settings["objects"])
        self.hands = InferenceWorker("hands", self.camera.subscribe(), self._hand_job)
        self.face = InferenceWorker("face", self.front.subscribe(), self._face_job, min_interval=0.03)
        self.objects = InferenceWorker("objects", self.camera.subscribe(),
                                       self._object_job, min_interval=0.1)
        self.desk_in_front = not self.dual or is_network(back)
        self.scene = InferenceWorker("background", self.camera.subscribe(),
                                     lambda: workspace.Compositor(lambda: self.settings["scene"]),
                                     min_interval=0.07)
        self.palm = InferenceWorker("front hand", self.front.subscribe(), self._palm_job,
                                    min_interval=0.06) if self.dual else None
        self.workers = [w for w in (self.hands, self.face, self.objects, self.scene, self.palm) if w]

    def _hand_job(self):
        detector, gestures = HandDetector(), GestureRecognizer()

        steady, second = OneEuro(), OneEuro()

        def run(frame):
            hand = detector(frame)
            if hand is not None:
                hand.side = user_side(hand.label, self.camera.mirror, self.settings["swap_hands"])
                hand.points = steady(hand.points, frame.t)
                for other in hand.others[:1]:
                    other.points = second(other.points, frame.t)
            gestures.swipe_distance = REACHING_SWIPE_DISTANCE if self.reaching else SWIPE_DISTANCE
            for event in gestures.update(frame.t, hand):
                self.events.put(event)
            return hand, gestures.grip
        run.close = detector._landmarker.close
        return run

    def _object_job(self):
        detector = ObjectDetector(self.allowed)

        def run(frame):
            return detector(frame) if self.settings["scene"] == workspace.REAL else []
        return run

    def _palm_job(self):
        detector, gestures = HandDetector(), GestureRecognizer()

        def run(frame):
            hand = detector(frame)
            if "stop" in gestures.update(frame.t, hand):
                self.events.put("stop")
            return hand
        run.close = detector._landmarker.close
        return run

    def _face_job(self):
        tracker = FaceTracker(self.blink)

        def run(frame):
            face = tracker(frame)
            if face and face.double_blink:
                self.events.put("double_blink")
            return face
        run.close = tracker._landmarker.close
        return run

    @property
    def cameras(self):
        return [self.front, self.camera] if self.dual else [self.camera]

    def start(self):
        for thread in (*self.cameras, *self.workers):
            thread.start()

    def stop(self):
        for thread in (*self.cameras, *self.workers):
            thread.stop()
        for thread in (*self.cameras, *self.workers):
            if thread.is_alive():
                thread.join(timeout=2)

    def fresh(self, worker, now, limit=0.4):
        result = worker.result if worker else None
        return result.value if result and now - result.t < limit else None

    def drain(self):
        events = []
        while not self.events.empty():
            events.append(self.events.get_nowait())
        return events


class MainWindow(QMainWindow):
    def __init__(self, source=None, engine=None, voice=None, history=None, autostart=True, back=None,
                 log=None):
        super().__init__()
        self.setWindowTitle("REACHTRACK AI – AI-Based Eye and Hand Movement Tracking System (v3.5)")
        self.setStyleSheet(STYLE)
        self.settings = load_settings()
        self.autostart = autostart
        self.override = (source, back)
        self._kept = None
        self.engine = engine or self._make_engine()
        self.voice = voice or CoachVoice(self.settings["voice_speed"] / 100, self.settings["voice_on"])
        self.history = history or ReachHistory()
        self.log = log or ExerciseLog(self.history.path.with_name("exercises.json"))
        self.exercise = ExerciseRunner(self.log)
        self._follow_view = np.array([0.5, 0.5])
        self._rooms = {}
        self._shown_key = self._shown = self._tick_key = None
        self._reach_map = None
        self._patch = None
        self.picker = Picker()
        self.eye_setup = EyeCalibration()
        self.eye_timer = EyeHandTimer()
        self.eye_log = EyeHandLog(self.history.path.with_name("eye_hand.json"))
        self._cued = None
        self._distances = []
        self._phone_seen = None
        self.machine = StateMachine()
        self.tracker = ObjectTracker()
        self.practice = practice_objects()
        self.grabber = GrabController()
        self.recorder = ReachRecorder()
        self._free_goal = False
        self.viewport = VirtualCamera(max_zoom=1.1)
        self.viewport.zoom = 1.0
        self.viewport.pan, self.viewport.tilt = self.settings["pan"] / 100, self.settings["tilt"] / 100
        self.motor = None
        self.objects = []
        self._scale = None
        self._final_cm = 0.0
        self._item = ""
        self._helped = True
        self._mouse = None
        self.spot = None
        self._object_seq = -1
        self._released_until = 0.0
        self._last_tick = time.monotonic()

        self.tabs = QTabWidget()
        self.tabs.addTab(self._live_tab(), "Live Guidance")
        self.tabs.addTab(self._scrolling(self._movement_tab()), "Hand Tracking")
        self.tabs.addTab(self._scrolling(self._exercise_tab()), "Exercises")
        self.tabs.addTab(self._scrolling(self._compare_tab()), "Performance")
        self.tabs.addTab(self._settings_tab(), "Settings")
        central = QWidget()
        row = QHBoxLayout(central)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.tabs, 1)
        row.addWidget(self._camera_dock())
        self.setCentralWidget(central)
        self.resize(1440, 820)
        self.tabs.currentChanged.connect(lambda _: self._arrange())
        self._arrange()
        self._shortcuts()
        self.refresh_results()

        self.timer = QTimer(self)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        if autostart:
            self.engine.start()
            self.voice.start()
            self._warm_voice()
            self.voice.say(PHRASES["hello"], True)
            self.timer.start(12)     # quick to notice news; tick() skips when there is none
            if self.settings["motor_port"]:
                self._connect_motor()

    def _make_engine(self, single=None):
        front, back = self.override
        phone = self.settings["phone_url"].strip()
        if single is not None:
            front, back = single, None
        elif front is None and is_network(phone):
            webcam = self.settings["front_camera"]
            front, back = (webcam, phone) if self.settings["phone_blinks"] else (phone, None)
        elif front is None:
            front = self.settings["front_camera"]
            back = None if not self.settings["two_cameras"] else (
                back if back is not None else self.settings["back_camera"])
        return Engine(front, self.settings, back, keep=lambda: self._kept)

    def restart_engine(self, single=None):
        self.engine.stop()
        self.engine = self._make_engine(single)
        self._object_seq, self.tracker.tracks = -1, []
        self._shown_key = self._tick_key = self._reach_map = None
        self.grabber.release()
        self._arrange()
        if self.autostart:
            self.engine.start()

    def _live_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        row = QHBoxLayout()
        self.front_view = CameraPanel("Front View")
        self.front_view.setMinimumSize(160, 160)
        self.live = CameraPanel("Practice View")
        self.live.mouse = self._mouse_at
        self.live.setMinimumSize(240, 160)
        self.coach = CoachWidget(self.voice)
        row.addWidget(self.front_view, 2)
        row.addWidget(self.live, 5)
        row.addWidget(self.coach, 0, Qt.AlignVCenter)
        layout.addLayout(row, 1)
        self.caption = label("", 18, bold=True, center=True)
        self.caption.setFixedHeight(40)
        layout.addWidget(self.caption)
        buttons = QHBoxLayout()
        for words, action in (("Choose Object (V sign / C)", self.open_picker), ("Start / Stop (Space)", self.toggle),
                              ("Pick Object (Enter)", self.pick), ("", self.switch_mode),
                              ("Change Room (Thumbs up / W)", self.change_workspace)):
            button = QPushButton(words)
            if not words:
                self.mode_button = button
            if not words.startswith("Choose"):
                button.setObjectName("quiet")
            button.setFocusPolicy(Qt.NoFocus)
            button.clicked.connect(lambda _=False, run=action: run())
            buttons.addWidget(button)
        layout.addLayout(buttons)
        return page

    def _mouse_at(self, point, down):
        if down and self._mouse is None:
            self.grabber.arm()
        self._mouse = Grip(down, np.array(point))

    def _camera_dock(self):
        self.dock = QWidget()
        box = QVBoxLayout(self.dock)
        self.dock_views = [CameraPanel("My Camera"), CameraPanel("My Table Camera")]
        for panel in self.dock_views:
            panel.setMinimumSize(1, 1)
            box.addWidget(panel)
        box.addStretch()
        return self.dock

    def _arrange(self):
        """Your camera stays top right on every tab."""
        virtual = self.settings["scene"] != workspace.REAL
        dual = self.engine.dual
        self.front_view.setVisible(dual)
        self.dock.setVisible(True)
        self.dock_views[1].setVisible(False)
        self.live.title = "Practice View" if virtual else "Real World"
        self.mode_button.setText("Real World (Swipe / R)" if virtual else "Virtual Room (Swipe / R)")

    def _place_camera(self):
        width = int(min(340, max(200, self.width() * 0.22)))
        self.dock.setFixedWidth(width)
        for panel in self.dock_views:
            panel.setFixedSize(width - 20, (width - 20) * 9 // 16)
        tall = int(min(340, max(180, self.height() - 260)))
        self.coach.setFixedSize(tall * 230 // 340, tall)
        self.live.setMaximumHeight(max(160, self.live.width() * 9 // 16))

    def _scrolling(self, page):
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        return scroll

    def _movement_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        self.movement_note = label("", 16)
        self.readout = label("Show your hand to see it measured here.", 18, "#2dd4bf", True)
        layout.addWidget(self.readout)
        setup = QPushButton("Set Up My Eyes (8 seconds)")
        setup.clicked.connect(lambda _=False: self.set_up_eyes())
        layout.addWidget(setup)
        self.eye_note = label("", 15, "#e2e8f0")
        layout.addWidget(self.eye_note)
        self.speed_chart = Chart("Speed during your last reach", "centimetres per second", bars=False, color="#38bdf8")
        self.steady_chart = Chart("Steadiness", "out of 100, higher is steadier")
        self.straight_chart = Chart("How Straight You Reached", "out of 100, higher is straighter", color="#a78bfa")
        layout.addWidget(self.movement_note)
        for chart in (self.speed_chart, self.steady_chart, self.straight_chart):
            layout.addWidget(chart, 1)
        return page

    def _exercise_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(label("Choose an exercise. Pick up the object, carry it to the circle and let go inside.", 16))
        for exercise in EXERCISES:
            button = QPushButton(exercise.title)
            button.setObjectName("quiet")
            button.clicked.connect(lambda _=False, e=exercise: self.start_exercise(e))
            layout.addWidget(button)
        coach = QPushButton("Let Peter Choose")
        coach.clicked.connect(lambda _=False: self.start_exercise(EXERCISES[len(self.log.results) % len(EXERCISES)]))
        layout.addWidget(coach)
        self.exercise_note = label("", 16, "#94a3b8")
        layout.addWidget(self.exercise_note)
        layout.addStretch()
        return page

    def _browse(self, events):
        for event in events:
            if event == "v_open" and self.grabber.held is None:
                self.open_picker()
            elif self.picker.open and event in ("v_left", "v_right"):
                self.picker.step(1 if event == "v_right" else -1)
            elif self.picker.open and event == "v_choose":
                self.choose_picked()
            elif event == "v_cancel":
                self.picker.close()

    def open_picker(self):
        if self.settings["scene"] == workspace.REAL:
            self.switch_mode()
        if not self.picker.open:
            self.exercise.cancel()
            self.machine.stop(time.monotonic())
            self.grabber.release()
            self.picker.show()
            self.voice.say("Slide to the object you want.", True)

    def _goal_for(self, held, now):
        """Any object picked up in a virtual room gets the goal that is already showing."""
        obj = next((o for o in self.practice if o.id == held), None)
        running = self.exercise.active
        if obj is None or running and (not self._free_goal or obj.name == self.exercise.current.item):
            return
        self._free_goal = True
        self.exercise.start(Exercise(f"Take the {friendly(obj.name)} to the goal", obj.name, FREE_GOAL,
                                     "in the middle"), now)

    def choose_picked(self):
        exercise, layout = self.picker.choose()
        self.start_exercise(exercise, layout)

    def start_exercise(self, exercise, layout=None):
        now = time.monotonic()
        self._free_goal = False
        if self.settings["scene"] == workspace.REAL:
            self.switch_mode()
        self.machine.stop(now)
        self.grabber.release()
        self.picker.close()
        self.practice = layout or practice_objects()
        self.tabs.setCurrentIndex(0)
        target = next(o for o in self.practice if o.name == exercise.item)
        self.objects = list(self.practice)
        self.machine.choose(target, now)
        self.voice.say(self.exercise.start(exercise, now), True)

    def set_up_eyes(self):
        self.tabs.setCurrentIndex(0)
        self.exercise.cancel()
        self.picker.close()
        self.machine.stop(time.monotonic())
        self.eye_setup.start(time.monotonic())
        self.voice.say("Keep your head still and look at each dot.", True)

    def _eyes_and_hand(self, now, face, hand, objects):
        """Runs the eye setup, and times eyes against hand for each new target."""
        gaze_x = face.gaze[0] if face else None
        if self.eye_setup.active:
            limits = self.eye_setup.update(now, gaze_x)
            if limits is not None:
                if limits:
                    self._store("eye_limits", list(limits))
                self.voice.say("Your eyes are set up." if limits else
                               "I couldn't tell your glances apart. Try again with more light on your face.", True)
                self.refresh_results()
            return
        runner = self.exercise
        if runner.active:
            key = ("exercise", runner.started)
            target = next((o for o in objects if o.name == runner.current.item), None)
        else:
            waiting = self.machine.state in (State.CHOSEN, State.GUIDING)
            key = ("target", self.machine.target) if waiting else None
            target = next((o for o in objects if o.id == self.machine.target), None)
        if key and key != self._cued and target is not None:
            self.eye_timer.start(now, key, friendly(target.name), target.center[0])
        reached = target is not None and (self.grabber.held == target.id or self.machine.state is State.REACHED)
        self._cued = key or (self._cued if reached else None)
        if self.eye_timer.key is None:
            return
        moving = None
        if hand is not None and self.engine.hands.result:
            moving = (self.engine.hands.result.t, hand.palm_center * [hand.aspect, 1] / px_scale(hand))
        self.eye_timer.update(now, gaze_x, self.settings["eye_limits"], moving)
        if reached:
            trial = self.eye_timer.finish()
            if trial:
                self.eye_log.add(trial)
                self.refresh_results()
        elif key is None:
            self.eye_timer.cancel()

    def _run_exercise(self, now, hand):
        runner = self.exercise
        if not runner.active:
            return
        obj = next((o for o in self.practice if o.name == runner.current.item), None)
        if obj is not None and runner.stage == "reach" and self.machine.state in (State.READY, State.LISTENING):
            self.machine.choose(obj, now)
        cm = 1 / px_scale(hand) if hand is not None else None
        words = runner.update(now, obj, obj is not None and self.grabber.held == obj.id,
                              hand.palm_center if hand is not None else None, cm)
        if words:
            self.voice.say(words, True)
        if runner.stage == "done":
            self.refresh_results()
            QTimer.singleShot(5000, lambda: runner.stage == "done" and runner.cancel())

    def save_progress_report(self):
        path = save_report(self.history.reaches, self.log.results, self.history.path.with_name("progress_report.html"),
                           self.eye_log.trials)
        self.report_note.setText(f"Saved. Opening {path.name} from the data folder.")
        if self.autostart:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _compare_tab(self):
        page = QWidget()
        layout = QGridLayout(page)
        self.cards = {}
        for column, (helped, title, color, action) in enumerate((
                (False, "Without Help", "#f59e0b", self.try_unaided),
                (True, "With ReachTrack AI", "#2dd4bf", self.try_helped))):
            frame, box = card()
            box.addWidget(label(title, 22, color, True, True))
            values = {"path": PathView(color)}
            box.addWidget(values["path"], 1)
            for key, name in (("seconds", "Time Taken"), ("smoothness", "Smoothness Score"),
                              ("final_cm", "Reach Accuracy")):
                box.addWidget(label(name, 14, "#94a3b8", center=True))
                values[key] = label("—", 34, color, True, True)
                box.addWidget(values[key])
            values["note"] = label("", 13, "#94a3b8", center=True)
            box.addWidget(values["note"])
            self.cards[helped] = values
            layout.addWidget(frame, 0, column)
            button = QPushButton(f"Try a Reach {'With' if helped else 'Without'} Help")
            button.clicked.connect(lambda _=False, run=action: run())
            layout.addWidget(button, 1, column)
        layout.addWidget(label("Reach Accuracy is how far your hand was from the middle of the object. "
                               "Smaller is better. Distances are estimates.", 13, "#94a3b8", center=True), 2, 0, 1, 2)
        self.progress_chart = Chart("Exercise progress: seconds to place", "lower is quicker", bars=False,
                                    color="#38bdf8")
        self.accuracy_chart = Chart("Distance from the goal centre", "centimetres", bars=False, color="#f59e0b")
        layout.addWidget(self.progress_chart, 3, 0)
        layout.addWidget(self.accuracy_chart, 3, 1)
        save = QPushButton("Save Progress Report")
        save.clicked.connect(lambda _=False: self.save_progress_report())
        layout.addWidget(save, 4, 0, 1, 2)
        self.report_note = label("", 13, "#94a3b8", center=True)
        layout.addWidget(self.report_note, 5, 0, 1, 2)
        return page

    def _slider(self, layout, text, low, high, value, show, changed):
        caption = label(f"{text}: {show(value)}", 15, bold=True)
        slider = QSlider(Qt.Horizontal)
        slider.setRange(low, high)
        slider.setValue(value)

        def moved(v):
            caption.setText(f"{text}: {show(v)}")
            changed(v)
        slider.valueChanged.connect(moved)
        layout.addWidget(caption)
        layout.addWidget(slider)
        return slider

    def _check(self, layout, text, key, then=None):
        box = QCheckBox(text)
        box.setChecked(self.settings[key])
        box.toggled.connect(lambda v: self._store(key, v, then))
        layout.addWidget(box)

    def _store(self, key, value, then=None):
        self.settings[key] = value
        if then:
            then(value)
        self.save_settings()

    def _settings_tab(self):
        page = QWidget()
        layout = QVBoxLayout(page)
        s = self.settings

        cameras = QGroupBox("Cameras")
        box = QVBoxLayout(cameras)
        row = QHBoxLayout()
        for text, key in (("Front View camera number", "front_camera"), ("Back View camera number", "back_camera")):
            spin = QSpinBox()
            spin.setRange(0, 9)
            spin.setValue(s[key])
            spin.valueChanged.connect(lambda v, k=key: self._store(k, v))
            row.addWidget(label(text))
            row.addWidget(spin)
        apply = QPushButton("Use These Cameras")
        apply.clicked.connect(self._apply_cameras)
        row.addWidget(apply)
        row.addStretch()
        box.addLayout(row)
        self._check(box, "I have two cameras (then press Use These Cameras)", "two_cameras")
        self._check(box, "Flip the Front View like a mirror", "mirror_front")
        self._check(box, "Flip the Back View like a mirror (turn off if left and right feel swapped)", "mirror_back")
        adjust = QPushButton("Camera Brightness And Focus (Windows window)")
        adjust.clicked.connect(lambda: setattr(self.engine.front, "show_settings", True))
        box.addWidget(adjust)
        layout.addWidget(cameras)

        phone = QGroupBox("Phone camera (wireless)")
        inner = QVBoxLayout(phone)
        inner.addWidget(label("Put the phone and laptop on the same Wi-Fi, start a camera server app on the phone "
                              "(for example IP Webcam on Android) and type the video address it shows."))
        self.phone_url = QLineEdit(s["phone_url"])
        self.phone_url.setPlaceholderText("http://192.168.1.5:8080/video")
        inner.addWidget(self.phone_url)
        self._check(inner, "Keep using the laptop camera for blinks", "phone_blinks")
        row = QHBoxLayout()
        for words, action in (("Connect Phone", self.connect_phone), ("Use Laptop Camera", self.disconnect_phone)):
            button = QPushButton(words)
            button.clicked.connect(lambda _=False, run=action: run())
            row.addWidget(button)
        inner.addLayout(row)
        self.phone_note = label("")
        inner.addWidget(self.phone_note)
        self._check(inner, "My Camera view follows my hand", "follow_hand")
        layout.addWidget(phone)

        def enhance(attribute, scale):
            return lambda v: setattr(self.engine.enhancer, attribute, v / scale if scale else v)

        self._check(layout, "Make the picture clearer", "sharp_picture", enhance("enabled", 0))
        self._slider(layout, "Lighting boost", 0, 40, s["light"], str,
                     lambda v: self._store("light", v, enhance("light", 10)))
        self._slider(layout, "Sharpness", 0, 60, s["sharp"], str,
                     lambda v: self._store("sharp", v, enhance("sharp", 100)))
        self._slider(layout, "Blink Sensitivity", 1, 10, s["blink"], str,
                     lambda v: self._store("blink", v, self.engine.blink.set_sensitivity))
        speed = self._slider(layout, "Voice Speed", 70, 140, s["voice_speed"], lambda v: f"{v}%",
                             lambda v: self._store("voice_speed", v, lambda x: setattr(self.voice, "speed", x / 100)))
        speed.sliderReleased.connect(self._warm_voice)
        self._check(layout, "Voice guidance out loud", "voice_on", lambda x: setattr(self.voice, "enabled", x))
        self._check(layout, "Swap right and left hand (if the label under the view names the wrong hand)",
                    "swap_hands")
        self._check(layout, "Also show practice objects in Real Room", "practice_real",
                    lambda x: self.grabber.release())

        group = QGroupBox("Object List: things to look for")
        grid = QGridLayout(group)
        for i, name in enumerate(TABLE_OBJECTS):
            check = QCheckBox(friendly(name).title())
            check.setChecked(name in s["objects"])
            check.toggled.connect(lambda on, n=name: self._set_object(n, on))
            grid.addWidget(check, i // 5, i % 5)
        layout.addWidget(group)

        self._slider(layout, "Camera Left / Right", -100, 100, s["pan"], str,
                     lambda v: self._store("pan", v, lambda x: setattr(self.viewport, "pan", x / 100)))
        self._slider(layout, "Camera Up / Down", -100, 100, s["tilt"], str,
                     lambda v: self._store("tilt", v, lambda x: setattr(self.viewport, "tilt", x / 100)))
        row = QHBoxLayout()
        row.addWidget(label("Moving camera stand (optional), plug name such as COM3:"))
        self.port = QLineEdit(s["motor_port"])
        row.addWidget(self.port)
        for words, action in (("Connect", self._connect_motor), ("Test Movement", self._test_motor)):
            button = QPushButton(words)
            button.clicked.connect(lambda _=False, run=action: run())
            row.addWidget(button)
        layout.addLayout(row)
        self.motor_note = label("")
        layout.addWidget(self.motor_note)

        toggle = QToolButton()
        toggle.setText("System Details")
        toggle.setCheckable(True)
        toggle.setArrowType(Qt.RightArrow)
        toggle.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.details = label("", 13, "#94a3b8")
        self.details.setVisible(False)
        toggle.toggled.connect(lambda on: (self.details.setVisible(on),
                                           toggle.setArrowType(Qt.DownArrow if on else Qt.RightArrow)))
        layout.addWidget(toggle)
        layout.addWidget(self.details)
        layout.addStretch()
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(page)
        return scroll

    def _shortcuts(self):
        shortcuts = []
        for key, action in ((Qt.Key_Space, self.toggle), (Qt.Key_Right, lambda: self.picker.step(1) if self.picker.open else self.cycle(1)),
                            (Qt.Key_Left, lambda: self.picker.step(-1) if self.picker.open else self.cycle(-1)),
                            (Qt.Key_Return, self.pick), (Qt.Key_C, self.open_picker),
                            (Qt.Key_Enter, self.pick), (Qt.Key_W, self.change_workspace), (Qt.Key_R, self.switch_mode),
                            (Qt.Key_Escape, self.start_over)):
            shortcut = QShortcut(QKeySequence(key), self)
            shortcut.activated.connect(action)
            shortcuts.append(shortcut)
        self.tabs.currentChanged.connect(lambda tab: [s.setEnabled(tab == 0) for s in shortcuts])

    def start_over(self):
        self.picker.close()
        self.exercise.cancel()
        self.grabber.release()
        self.machine.stop(time.monotonic())

    def connect_phone(self):
        address = self.phone_url.text().strip()
        if not is_network(address):
            self.phone_note.setText("The address should start with http:// or rtsp://")
            return
        self._store("phone_url", address)
        self._phone_seen = None
        self.phone_note.setText("Connecting to your phone...")
        self._apply_cameras()

    def disconnect_phone(self):
        self._store("phone_url", "")
        self.phone_note.setText("Using the laptop camera.")
        self._apply_cameras()

    def _apply_cameras(self):
        self.override = (None, None)
        self.restart_engine()
        self.tabs.setCurrentIndex(0)

    def _warm_voice(self):
        self.voice.warm_up(common_phrases(self.settings["objects"]))

    def toggle(self):
        self.exercise.cancel()
        self.machine.toggle(time.monotonic())

    def cycle(self, step):
        self.machine.cycle(step, self.objects, time.monotonic())

    def pick(self):
        if self.picker.open:
            self.choose_picked()
            return
        if self.machine.state is State.LISTENING:
            self.engine.events.put("pick_key")

    def change_workspace(self, step=1):
        rooms = [n for n in workspace.NAMES if n != workspace.REAL]
        current = self.settings["scene"]
        if current == workspace.REAL:
            name = self.settings["last_room"]
        else:
            name = rooms[((rooms.index(current) if current in rooms else 0) + step) % len(rooms)]
        self._show_scene_named(name, f"Workspace: {name}")

    def switch_mode(self):
        self.exercise.cancel()
        if self.settings["scene"] == workspace.REAL:
            self._show_scene_named(self.settings["last_room"], "Virtual Room")
        else:
            self._show_scene_named(workspace.REAL, "Real World: pinch what you want to reach")

    def _show_scene_named(self, name, toast):
        was_real = self.settings["scene"] == workspace.REAL
        if (name == workspace.REAL) != was_real:
            self.grabber.release()
            self.spot = None
            if self.machine.state in (State.CHOSEN, State.GUIDING):
                self.machine.stop(time.monotonic())
        self.live.switch(toast)
        if name != workspace.REAL:
            self.settings["last_room"] = name
        self._store("scene", name)
        self._arrange()

    def try_unaided(self):
        self.tabs.setCurrentIndex(0)
        self.machine.stop(time.monotonic())
        self.machine.start_unaided(self.objects, time.monotonic())

    def try_helped(self):
        self.tabs.setCurrentIndex(0)
        if self.machine.state is State.READY:
            self.toggle()
        elif self.machine.state is not State.LISTENING:
            self.machine.stop(time.monotonic())

        if self.objects:      # pressing the button is the choice; no pinch or waiting needed
            obj = next((o for o in self.objects if o.id == self.machine.highlight), self.objects[len(self.objects) // 2])
            self.machine.choose(obj, time.monotonic())

    def _set_object(self, name, on):
        chosen = set(self.settings["objects"]) | {name} if on else set(self.settings["objects"]) - {name}
        self.engine.allowed[:] = sorted(chosen)
        self.tracker.tracks = [t for t in self.tracker.tracks if t.name in chosen]
        self._store("objects", sorted(chosen))

    def _connect_motor(self):
        if self.motor:
            self.motor.close()
            self.motor = None
        self._store("motor_port", self.port.text().strip())
        if not self.settings["motor_port"]:
            self.motor_note.setText("")
            return
        try:
            self.motor = SerialPanTilt(self.settings["motor_port"])
            self.motor_note.setText("Camera stand connected.")
        except Exception as exc:
            logging.warning("camera stand: %s", exc)
            self.motor_note.setText("I couldn't find the camera stand. Check the cable and the name.")

    def _test_motor(self):
        if not self.motor:
            self.motor_note.setText("Connect the camera stand first.")
            return
        self.motor_note.setText("Moving the camera stand: right, left, down, up.")
        for i, point in enumerate(((1, .5), (0, .5), (0, .5), (1, .5), (.5, 1), (.5, 0), (.5, 0), (.5, 1))):
            QTimer.singleShot(400 * i, lambda target=point: self.motor and self.motor.follow(target))

    def save_settings(self):
        SETTINGS_FILE.parent.mkdir(exist_ok=True)
        SETTINGS_FILE.write_text(json.dumps(self.settings), "utf-8")

    def status_message(self):
        core = [self.engine.hands, self.engine.face]
        if any(c.problem for c in self.engine.cameras):
            return "I can't see your camera."
        if any(w.failures >= 5 for w in core):
            return "Something stopped working. Please close and reopen me."
        if any(w.error and not w.ready for w in core):
            name = "Hand" if self.engine.hands.error else "Blink"
            return f"{name} tracking didn't start. Close me and run check_setup.py."
        if not all(w.ready or w.error for w in core):
            return "Getting things ready..."
        return ""

    def _fall_back(self):
        dead = [c for c in self.engine.cameras if c.dead]
        alive = [c for c in self.engine.cameras if not c.dead and c.latest is not None]
        now = time.monotonic()
        phone = next((c for c in self.engine.cameras if is_network(c.source)), None)
        if phone is not None:
            latest = phone.latest.t if phone.latest else None
            self._phone_seen = latest or self._phone_seen or now
            if phone.dead or now - self._phone_seen > 8:
                self._phone_seen = None
                self.restart_engine(single=self.settings["front_camera"])
                self.phone_note.setText("I lost the phone camera, so I'm using the laptop camera.")
                self.voice.say("I lost the phone, so I'm using your laptop camera.", True)
                return True
        if self.engine.dual and dead and alive:
            self.restart_engine(single=alive[0].source)
            self.voice.say("I found one camera, so I'll use it for both views.", True)
            return True
        return False

    def _view(self, image, panel, center=(0.5, 0.5), zoom=1.0):
        h, w = image.shape[:2]
        return cover_view(w, h, panel.width(), panel.height(), center, zoom)

    def tick(self):
        now = time.monotonic()
        if self._fall_back():
            return
        engine = self.engine
        frame, front = engine.camera.latest, engine.front.latest
        self._place_camera()
        if frame is None:
            message = self.status_message() or "Opening your camera..."
            self.live.show_scene(message=message)
            self.front_view.show_scene(message=message)
            return
        seen = engine.hands.result
        key = (frame.seq, seen.seq if seen else 0)
        if key == self._tick_key and self._mouse is None and engine.events.empty() and now - self._last_tick < 0.03:
            return
        self._tick_key = key
        dt, self._last_tick = now - self._last_tick, now
        result = engine.objects.result
        if result and result.seq != self._object_seq:
            self._object_seq = result.seq
            self.tracker.update(result.value, result.t)
        hand, grip = engine.fresh(engine.hands, now) or (None, None)
        found = any(t.hits >= 3 for t in self.tracker.tracks)
        engine.objects.min_interval = 0.25 if hand is None else 0.8 if found else 0.35     # leave time for swipes
        engine.scene.min_interval = 0.2
        engine.reaching = self.machine.state is State.GUIDING or self.exercise.active
        virtual = self.settings["scene"] != workspace.REAL
        raw = hand
        desk = self.settings["scene"] == workspace.DESK
        if virtual and hand is not None:
            if desk:
                scale, offset = workspace.desk_reach(hand)
                move = lambda q: q * scale + offset
            else:
                move = workspace.to_room
            self._reach_map = move
            hand = replace(hand, points=move(hand.points), others=tuple(
                replace(o, points=move(o.points)) for o in hand.others))
        if virtual and grip and self._reach_map:
            # Also used while the hand is briefly lost, so a held object does not jump.
            grip = replace(grip, point=self._reach_map(grip.point))
        face = engine.fresh(engine.face, now)
        real = [] if virtual else self.tracker.visible(now, hand, self.machine.target)
        props = self.practice if virtual or self.settings["practice_real"] else []
        if virtual or self.machine.state in (State.READY, State.LISTENING):
            self.spot = None
        marked = [self.spot] if self.spot else []
        self.objects = sorted([*real, *props, *marked], key=lambda o: o.center[0])
        self._kept = hand
        events = engine.drain()
        if raw is not None and (self.grabber.hover is not None or raw.palm_center[1] > 0.4):
            events = [e for e in events if e != "stop"]
        self._browse(events)
        if self.grabber.held is None and not self.picker.open:
            swiped = any(e.startswith("swipe") for e in events)
            if swiped or "next_room" in events:
                if "double_blink" in events:
                    self.machine.wake(now)
                self.switch_mode() if swiped else self.change_workspace()
                return
        if any(w.failures >= 5 for w in (engine.hands, engine.face)):
            events, hand, grip = [], None, None
            if self.machine.awake:
                self.machine.sleep(now)
                self.voice.say("Something stopped working, so I've stopped helping.", True)
                self.recorder.cancel()

        size = (self.live.width(), self.live.height())
        view = self._view(frame.image, self.live, self.viewport.center, self.viewport.zoom)
        held = self.grabber.held
        if self.eye_setup.active:
            events, grip = [], None
        started = self.machine.awake or self.exercise.active
        hold = self._mouse or (grip if started else None)
        self.machine.pinch_only = not virtual
        self.grabber.free_pick = not virtual and self.machine.state is not State.GUIDING
        grabbable = self.objects
        if self.exercise.active and not (virtual and self._free_goal):
            grabbable = [o for o in props if o.name == self.exercise.current.item]
        outcome = self.grabber.update(now, hold, grabbable, lambda q: to_panel(q, view, *size))
        if outcome == "grabbed" and virtual:
            self._goal_for(self.grabber.held, now)
        if outcome == "released":
            self._released_until = now + 1.2
            for obj in props:
                if obj.id == held and virtual:
                    obj.settle()
        elif outcome == "picked":
            chosen = next((o for o in self.objects if o.id == self.grabber.picked), None)
            if chosen:
                self.machine.pick(chosen, now)
        elif outcome == "marked":
            self.spot = PracticeObject(-100, "spot", self.grabber.spot, np.array([0.07, 0.11]), virtual=False)
            self.objects.append(self.spot)
            self.machine.pick(self.spot, now)
        if self._mouse and not self._mouse.active:
            self._mouse = None
        if self.exercise.active and "stop" in events:
            self.exercise.cancel()
        # Blinks only matter until the coach is on; after that, give the time to hand tracking.
        gazing = self.machine.state is State.LISTENING or self.eye_setup.active or self.eye_timer.key is not None
        engine.face.min_interval = 0.03 if not self.machine.awake else 0.1 if gazing else 0.25
        self.process(now, events, hand, face, self.objects)
        self._eyes_and_hand(now, face, raw, self.objects)   # time the real movement, not the drawn one
        self._run_exercise(now, hand)
        self._follow(dt, hand)

        points = []
        if face:
            points.append(face.center)
        if hand:
            points.append(hand.palm_center)
        if self.motor and points and self.machine.state in (State.READY, State.LISTENING):
            self.motor.follow(np.mean(points, axis=0))

        gesture = self._seen_gesture(raw, grip, now)
        self.dock_views[0].title = "My Camera" if raw is None else gesture.split(":")[0]     # always visible
        if self.machine.state is State.READY and not self.exercise.active:
            gesture = gesture if raw is not None else "Blink twice to start"
        scene = engine.fresh(engine.scene, now, 1.0)
        shown = frame.image
        if not virtual and raw is not None and engine.hands.result:
            shown = (engine.camera.near(engine.hands.result.t) or frame).image
        if desk:
            shown = self._desk_picture(frame, raw, scene)
        elif virtual and scene and scene[0] == self.settings["scene"] and scene[1] is not None:
            name = scene[0]
            key = (frame.seq, engine.scene.result.seq, name)
            if key != self._shown_key:
                self._shown_key = key
                self._shown = workspace.compose(frame.image, self._room(name), scene[1], raw, engine.desk_in_front)
            shown = self._shown
        drawn_hand, drawn_grip = hand, self._mouse or grip
        if self.machine.state is State.READY and not self._mouse and not self.exercise.active:
            drawn_grip = None
        message = self.status_message()
        if not message and frame.image[::16, ::16].mean() < 60:
            message = "It's quite dark. Turn on a lamp in front of you."
        if raw is not None:
            self._measure(raw)
        if self.picker.open:
            gesture, drawn_grip = "Choosing an object", None
        if virtual and not desk and engine.scene.error and not engine.scene.ready:
            message = message or "The virtual room couldn't load. Check the internet, then reopen."
        blink = ""
        if not self.machine.awake and engine.face.ready:
            if engine.blink.waiting:
                blink = "READY • Blink 1 of 2 seen, blink again"
            elif face is None:
                blink = "READY • I can't see your eyes (or press Space)"
        self.live.show_scene(image=shown, view=view, blink=blink, patch=self._patch if desk else None, virtual=virtual, machine=self.machine, objects=self.objects, hand=drawn_hand,
                             grip=drawn_grip, grab=self.grabber, exercise=self.exercise, picker=self.picker,
                             dot=self.eye_setup.STEPS[self.eye_setup.step(now)] if self.eye_setup.active else None, gesture=gesture, message=message)
        self._show_front(front, face, raw, now, message)
        self.coach.happy = self.machine.state is State.REACHED
        self.caption.setText(self.voice.text if now < self.voice.text_until else "")
        if self.details.isVisible():
            lines = [f"Camera {c.source}: {c.size}, {c.fps:.0f} pictures per second" for c in engine.cameras]
            lines.append(f"Voice: {self.voice.engine}")
            lines += [f"{w.name.title()}: {w.fps:.0f} per second, {w.delay * 1000:.0f} ms behind"
                      + (f" ({w.error})" if w.error else "") for w in engine.workers]
            self.details.setText("\n".join(lines))

    def _room(self, name):
        if name not in self._rooms:
            self._rooms[name] = workspace.cover(workspace.load_background(name), *workspace.CANVAS)
        return self._rooms[name]

    def _desk_picture(self, frame, hand, scene):
        """Only the desk and your own hand. Nothing else from the camera is ever shown."""
        result = self.engine.hands.result
        if hand is not None and result:
            frame = self.engine.camera.near(result.t) or frame
        key = (frame.seq, result.seq if result else 0, hand is None, workspace.DESK)
        if key != self._shown_key:
            self._shown_key = key
            person = scene[1] if scene and scene[0] == workspace.DESK else None
            self._shown, self._patch = workspace.compose_desk(frame.image, self._room(workspace.DESK), person,
                                                              hand, patch=True)
        return self._shown

    def _seen_gesture(self, hand, grip, now):
        """Say what the app thinks the hand is doing, so a missed gesture can be understood."""
        if hand is None:
            return "Ready"
        if grip and grip.active:
            return "Fist, grabbing" if is_fist(hand) else "Pinched"
        if now < self._released_until:
            return "Released"
        if self.grabber.hover is not None:
            return "Hovering"
        if is_thumb_up(hand):
            return "Thumbs up: hold to change room" if hand.side != "Left" else "Use your right hand"
        if is_two_fingers(hand):
            return "V sign"
        side = f"{hand.side} hand" if hand.side else "Hand"
        return f"{side}, open" if fingers_out(hand) >= 3 else f"{side} seen"

    def _measure(self, hand):
        if self.tabs.currentIndex() != 1:
            return
        x, y = hand.palm_center
        words = [f"Hand position: {'left' if x < 0.4 else 'right' if x > 0.6 else 'middle'}, "
                 f"{'high' if y < 0.4 else 'low' if y > 0.65 else 'level'}",
                 f"Fingers stretched out: {fingers_out(hand)} of 4",
                 f"Thumb and first finger: {'together' if pinch_ratio(hand) < 0.38 else 'apart'}"]
        guide = self.machine.guidance
        if guide is not None and self.machine.state is State.GUIDING:
            words.append(f"Distance to target: about {guide.distance_cm:.0f} cm")
        self.readout.setText("\n".join(words))

    def _follow(self, dt, hand):
        """Pan and tilt the Back View so the hand and target stay centred. Holds still during a drag."""
        if self.grabber.held is not None:
            return
        points = []
        target = next((o for o in self.objects if o.id == self.machine.target), None)
        if self.machine.state in (State.CHOSEN, State.GUIDING) and target is not None and not self.exercise.active:
            points = [target.center] + ([hand.palm_center] if hand else [])
        frame = self.engine.camera.latest
        self.viewport.visible = None
        _, _, w, h = self._view(frame.image, self.live, zoom=self.viewport.zoom)
        self.viewport.visible = (w, h)
        self.viewport.update(points, min(dt, 0.1))

    def _show_front(self, front, face, hand, now, message):
        """Your whole camera picture, with the hand lines drawn exactly on the frame they came from."""
        mine = self.dock_views[0]
        if front is None:
            mine.show_scene(message="Opening your camera...")
            return
        if self.engine.dual:
            hand = self.engine.fresh(self.engine.palm, now)
        elif hand is not None and self.engine.hands.result:
            front = self.engine.front.near(self.engine.hands.result.t) or front
        aim, zoom = np.array([0.5, 0.5]), 1.0
        if self.settings["follow_hand"] and hand is not None:
            aim, zoom = hand.palm_center, 1.35
        self._follow_view += (aim - self._follow_view) * 0.12
        for panel in (mine, self.front_view) if self.engine.dual else (mine,):
            view = self._view(front.image, panel, self._follow_view, zoom)
            panel.show_scene(image=front.image, view=view, hand=hand)

    def process(self, now, events, hand, face, objects):
        before = self.machine.state
        if "pick_key" in events:
            obj = next((o for o in objects if o.id == self.machine.highlight), None)
            if obj and before is State.LISTENING:
                self.machine.choose(obj, now)
        gaze = face.gaze if face and not (self.eye_setup.active or self.picker.open) else None
        for cue in self.machine.update(now, events, hand, objects, gaze, self.grabber.held):
            if not self.exercise.active:
                self.voice.say(cue.text, cue.urgent)

        finished = self.machine.finished == "reached"
        if (self.machine.state is State.GUIDING or finished) and not self.recorder.active:
            self.recorder.start(self.machine.entered)
            self._scale, self._final_cm, self._distances = None, 0.0, []
            self._helped = self.machine.helped
            self._item = next((friendly(o.name) for o in objects if o.id == self.machine.target), "object")
        if not self.recorder.active:
            self.machine.finished = None
            return
        if hand is not None:
            self._scale = self._scale or px_scale(hand)
            stamp = self.engine.hands.result.t if self.engine.hands.result else now
            self.recorder.add(stamp, hand.palm_center * [hand.aspect, 1] / self._scale)
        if self.machine.guidance is not None:
            self._final_cm = self.machine.guidance.distance_cm
            self._distances.append([round(now - self.recorder.started, 2), round(float(self._final_cm), 1)])
        if finished:
            reach = self.recorder.finish(now, self._helped, self._item, self._final_cm)
            if reach:
                reach.distance_curve = self._distances[::3]
                self.history.add(reach)
                self.refresh_results()
        elif self.machine.finished == "abandoned" or self.machine.state is not State.GUIDING:
            self.recorder.cancel()
        self.machine.finished = None

    def refresh_results(self):
        for helped, values in self.cards.items():
            reach = self.history.last(helped)
            count = sum(r.helped == helped for r in self.history.reaches)
            values["path"].set_path(reach.path if reach else [])
            values["seconds"].setText(f"{reach.seconds:.1f} s" if reach else "—")
            values["smoothness"].setText(f"{reach.smoothness:.0f}" if reach else "—")
            values["final_cm"].setText(f"{reach.final_cm:.0f} cm off" if reach else "—")
            values["note"].setText(f"Latest try: the {reach.item}. Tries so far: {count}." if reach else "No tries yet.")
        recent = self.history.reaches[-10:]
        last = recent[-1] if recent else None
        trial = self.eye_log.trials[-1] if self.eye_log.trials else None
        setup = "Your eyes are set up." if self.settings["eye_limits"] else "Set up your eyes to time them."
        self.eye_note.setText(setup if trial is None else
                              f"{setup}\nLast {trial.item} on the {trial.side}: eyes got there after {trial.eyes_s:.1f} s, "
                              f"hand started after {trial.hand_s:.1f} s.")
        results = self.log.results
        self.progress_chart.set_values([r.seconds for r in results[-20:]])
        self.accuracy_chart.set_values([r.off_cm for r in results[-20:]])
        self.exercise_note.setText("\n".join(
            f"{r.title}: placed in {r.seconds:.1f} s, {r.misses} misses, {r.off_cm:.0f} cm from centre"
            for r in results[-5:][::-1]) or "No exercises finished yet.")
        self.movement_note.setText(
            f"Last reach: the {last.item}, {last.seconds:.1f} seconds, average speed {last.speed:.0f} cm each second."
            if last else "Finish a reach to see how your hand moved.")
        self.speed_chart.set_values(last.speed_curve if last else [])
        self.steady_chart.set_values([r.steadiness for r in recent])
        self.straight_chart.set_values([r.straightness for r in recent])

    def closeEvent(self, event):
        self.timer.stop()
        self.engine.stop()
        self.voice.stop()
        if self.motor:
            self.motor.close()
        super().closeEvent(event)
