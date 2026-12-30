import ast
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pytest

from src.analytics import Reach, ReachHistory
from src.camera_thread import CameraThread
from src.eyehand import EyeCalibration, EyeHandLog, EyeHandTimer
from src.exercises import EXERCISES, ExerciseLog, ExerciseRunner
from src.objects import practice_objects
from src.report import save_report

ROOT = Path(__file__).resolve().parent.parent


@pytest.mark.parametrize("path", sorted(ROOT.glob("src/*.py")), ids=lambda p: p.name)
def test_nothing_is_defined_twice(path):
    tree = ast.parse(path.read_text("utf-8"))
    for node in [tree, *(n for n in tree.body if isinstance(n, ast.ClassDef))]:
        names = [n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
        assert len(names) == len(set(names)), f"duplicate in {path.name}"


def test_exercise_miss_then_success_is_logged(tmp_path):
    log = ExerciseLog(tmp_path / "e.json")
    runner, exercise = ExerciseRunner(log), EXERCISES[0]
    mug = practice_objects()[0]
    runner.start(exercise, 0)
    runner.update(1, mug, True)
    runner.update(2, mug, False)
    runner.update(2.5, mug, False)
    assert runner.stage == "reach" and runner.misses == 1 and not log.results
    runner.update(3, mug, True)
    mug.move(np.array([exercise.goal[0], exercise.goal[1] - mug.size[1] / 2]))
    runner.update(4, mug, False, cm=0.02)
    runner.update(4.5, mug, False, cm=0.02)
    assert runner.stage == "done" and log.results[0].success and log.results[0].misses == 1
    assert ExerciseLog(tmp_path / "e.json").results[0].seconds == 4.5
    text = save_report([], log.results, tmp_path / "r.html").read_text("utf-8")
    assert exercise.title in text and "data:image/png" in text


def test_every_goal_is_on_the_table_and_away_from_its_object():
    for exercise in EXERCISES:
        obj = next(o for o in practice_objects() if o.name == exercise.item)
        assert 0.78 <= exercise.goal[1] <= 0.92
        assert abs(obj.center[0] - exercise.goal[0]) > 0.1 or abs(obj.box[3] - exercise.goal[1]) > 0.05


def test_phone_style_network_camera_stays_current():
    class Stream(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=f")
            self.end_headers()
            try:
                for i in range(600):
                    jpg = cv2.imencode(".jpg", np.full((360, 640, 3), 90, np.uint8))[1].tobytes()
                    self.wfile.write(b"--f\r\nContent-Type: image/jpeg\r\n"
                                     + f"Content-Length: {len(jpg)}\r\n\r\n".encode() + jpg + b"\r\n")
                    time.sleep(1 / 30)
            except OSError:
                pass

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Stream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    camera = CameraThread(f"http://127.0.0.1:{server.server_port}/video")
    camera.start()
    deadline = time.monotonic() + 10
    while (camera.latest is None or camera.latest.seq < 20) and time.monotonic() < deadline:
        time.sleep(0.05)
    assert camera.latest is not None and camera.latest.seq >= 20
    assert time.monotonic() - camera.latest.t < 0.5
    camera.stop()
    camera.join(timeout=3)
    server.shutdown()


def test_eye_setup_and_timing_order(tmp_path):
    setup = EyeCalibration()
    setup.start(0)
    result = None
    for i in range(80):
        t = i * 0.1
        result = setup.update(t, (-0.2, 0.0, 0.2)[min(int(t / 2.5), 2)])
        if result is not None:
            break
    assert result == pytest.approx((-0.1, 0.1))
    timer = EyeHandTimer()
    timer.start(0, "a", "apple", 0.73)
    for i in range(30):
        t = i * 0.1
        hand = np.array([max(t - 1.0, 0) * 20, 0.0])
        timer.update(t, 0.2 if t >= 0.4 else 0.0, result, (t, hand))
    trial = timer.finish()
    assert trial.side == "right" and trial.eyes_s == pytest.approx(0.4, abs=0.05)
    assert trial.hand_s == pytest.approx(1.0, abs=0.15) and trial.gap > 0
    log = EyeHandLog(tmp_path / "eh.json")
    log.add(trial)
    reach = Reach(True, "apple", 2.0, 80, 90, 90, 10, 2, path=[[0, 0], [5, 2]], distance_curve=[[0, 20], [1, 3]])
    text = save_report([reach], [], tmp_path / "r.html", EyeHandLog(tmp_path / "eh.json").trials).read_text("utf-8")
    assert "Eye and hand timing" in text and text.count("data:image/png") >= 4


def test_centre_targets_and_unclear_eyes_are_not_timed():
    setup = EyeCalibration()
    setup.start(0)
    results = [setup.update(i * 0.1, 0.0) for i in range(76)]
    assert results[-1] == ()
    timer = EyeHandTimer()
    timer.start(0, "a", "mug", 0.5)
    for i in range(20):
        timer.update(i * 0.1, 0.0, (-0.1, 0.1), (i * 0.1, np.array([i * 3.0, 0])))
    assert timer.finish() is None
