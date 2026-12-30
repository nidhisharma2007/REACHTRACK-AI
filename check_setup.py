"""Run this if something does not start: python check_setup.py"""
import platform
import sys
import traceback

lines = []


def note(text):
    print(text, flush=True)
    lines.append(text)


def check(title, work):
    try:
        note(f"OK    {title} {work() or ''}")
    except Exception:
        note(f"FAIL  {title}\n{traceback.format_exc()}")


def version(name):
    return lambda: __import__(name).__version__


def model(cls):
    def work():
        from src import blink_gaze, detector
        if cls == "hand":
            detector.HandDetector()
        elif cls == "face":
            blink_gaze.FaceTracker(blink_gaze.BlinkDetector())
        elif cls == "room":
            from src.workspace import Compositor
            Compositor(lambda: "")
        else:
            detector.ObjectDetector(["cup"])
    return work


def camera():
    import cv2
    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(0)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise RuntimeError("camera 0 gave no picture. Close other apps that use the camera.")
    return f"{image.shape[1]}x{image.shape[0]}"


note(f"Python {sys.version.split()[0]} on {platform.platform()}")
for name in ("torch", "numpy", "cv2", "mediapipe", "ultralytics", "PySide6", "matplotlib"):
    check(name, version(name))
for title, cls in (("hand tracking", "hand"), ("blink tracking", "face"), ("virtual room", "room"),
                   ("object finder", "objects")):
    check(title, model(cls))
check("camera", camera)
with open("setup_report.txt", "w", encoding="utf-8") as report:
    report.write("\n".join(lines))
note("Saved setup_report.txt")
