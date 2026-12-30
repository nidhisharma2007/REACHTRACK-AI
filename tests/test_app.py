"""Drives the whole window with a generated video and stand-in models."""
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import re
import time

import cv2
import numpy as np
from PySide6.QtWidgets import QAbstractButton, QApplication, QGroupBox, QLabel, QTabWidget

from src import gui
from src.ai_coach import CoachVoice
from src.analytics import ReachHistory
from src.blink_gaze import Face
from src.detector import Detection
from src.worker import InferenceWorker
from test_logic import make_hand

BANNED = r"tortuosity|\bEAR\b|kalman|latency|centroid|aperture|\bFOV\b|\bIDLE\b|\bARMED\b"


def test_app_runs_a_full_reach(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(gui, "SETTINGS_FILE", tmp_path / "s.json")
    video = str(tmp_path / "v.avi")
    out = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720))
    for _ in range(900):
        image = np.full((720, 1280, 3), (70, 60, 55), np.uint8)
        cv2.rectangle(image, (0, 500), (1280, 720), (60, 90, 130), -1)
        cv2.rectangle(image, (890, 400), (1010, 530), (220, 220, 230), -1)
        out.write(image)
    out.release()

    engine = gui.Engine(video, {**gui.load_settings(), "practice": False, "scene": "Real Room (Live Camera)"})
    monkeypatch.setattr(gui, "load_settings", lambda: engine.settings)
    start = time.monotonic()
    where = {"x": 0.3, "pose": "open"}
    engine.hands = InferenceWorker("hands", engine.camera.subscribe(),
                                   lambda: lambda f: (make_hand(where["x"], 0.68, where["pose"]), None))
    engine.face = InferenceWorker("face", engine.camera.subscribe(), lambda: lambda f: Face(
        np.array([0.5, 0.3]), np.array([[0.46, 0.28], [0.48, 0.28], [0.52, 0.28], [0.54, 0.28]]), (0, 0), False))
    engine.scene = InferenceWorker("background", engine.camera.subscribe(), lambda: lambda f: (None, None))
    box = np.array([890 / 1280, 400 / 720, 1010 / 1280, 530 / 720])
    engine.objects = InferenceWorker("objects", engine.camera.subscribe(),
                                     lambda: lambda f: [Detection("cup", box, 0.9)])
    engine.workers = [engine.hands, engine.face, engine.objects, engine.scene]
    window = gui.MainWindow(engine=engine, voice=CoachVoice(enabled=False),
                            history=ReachHistory(tmp_path / "r.json"))
    window.show()

    def run(seconds, move=False):
        begin = time.monotonic()
        while time.monotonic() - begin < seconds:
            if move:
                k = min(1.0, (time.monotonic() - begin) / (seconds * 0.8))
                where["x"] = 0.3 + 0.44 * (3 * k * k - 2 * k ** 3)
                where["pose"] = "fist" if k >= 1 else "open"
            app.processEvents()
            time.sleep(0.005)

    shots = os.environ.get("SHOTS")

    def shot(name, tab=0):
        window.tabs.setCurrentIndex(tab)
        app.processEvents()
        if shots:
            window.grab().save(f"{shots}/{name}.png")

    for helped in (False, True):
        where.update(x=0.3, pose="open")
        run(0.6)
        if helped:
            window.try_helped()
            run(4.8)
            where["x"] = 0.45
            run(0.6)
            shot("guiding")
        else:
            window.try_unaided()
        run(3.0, move=True)
        run(1.0)

    assert [r.helped for r in window.history.reaches] == [False, True], window.machine.state
    for name, tab in (("movement", 1), ("compare", 2), ("settings", 3)):
        shot(name, tab)
    texts = [w.text() for w in window.findChildren(QLabel)] + [w.text() for w in window.findChildren(QAbstractButton)]
    texts += [g.title() for g in window.findChildren(QGroupBox)]
    tabs = window.findChild(QTabWidget)
    texts += [tabs.tabText(i) for i in range(tabs.count())]
    assert not [t for t in texts if re.search(BANNED, t, re.I)]
    window.close()
    assert time.monotonic() - start < 40


def test_swipe_opens_real_world_and_exercise_completes(tmp_path, monkeypatch):
    from PySide6.QtWidgets import QApplication

    from src import gui, workspace
    from src.ai_coach import CoachVoice
    from src.analytics import ReachHistory
    from src.exercises import EXERCISES
    from src.objects import practice_objects

    app = QApplication.instance() or QApplication([])
    video = str(tmp_path / "v.avi")
    writer = cv2.VideoWriter(video, cv2.VideoWriter_fourcc(*"MJPG"), 30, (640, 360))
    for _ in range(300):
        writer.write(np.full((360, 640, 3), 120, np.uint8))
    writer.release()
    settings = dict(gui.DEFAULTS)
    monkeypatch.setattr(gui, "load_settings", lambda: settings)
    monkeypatch.setattr(gui, "SETTINGS_FILE", tmp_path / "s.json")
    engine = gui.Engine(video, settings)
    idle = lambda name: gui.InferenceWorker(name, engine.camera.subscribe(), lambda: lambda f: None)
    engine.hands, engine.face, engine.objects, engine.scene = map(idle, ("hands", "face", "objects", "background"))
    engine.workers = [engine.hands, engine.face, engine.objects, engine.scene]
    window = gui.MainWindow(engine=engine, voice=CoachVoice(enabled=False),
                            history=ReachHistory(tmp_path / "r.json"))
    window.show()

    def run(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            app.processEvents()
            time.sleep(0.005)

    run(1.5)
    engine.events.put("swipe_left")
    run(0.3)
    assert settings["scene"] == workspace.REAL
    engine.events.put("swipe_right")
    run(0.3)
    assert settings["scene"] == workspace.DESK

    exercise = EXERCISES[0]
    window.start_exercise(exercise)
    run(0.5)
    mug = next(o for o in window.practice if o.name == exercise.item)
    goal = np.array([exercise.goal[0], exercise.goal[1] - practice_objects()[0].size[1] / 2])
    window._mouse_at(tuple(mug.center), True)
    run(0.3)
    window._mouse_at(tuple(goal), True)
    run(0.3)
    window._mouse_at(tuple(goal), False)
    run(1.0)
    assert window.exercise.stage == "done", window.exercise.message
    window.save_progress_report()
    assert (tmp_path / "progress_report.html").exists()
    window.close()
