# REACHTRACK AI – AI-Based Eye and Hand Movement Tracking System

A research prototype that watches your desk through a webcam and talks your hand to an object.

> **Research prototype. Not a medical device.** It has not been clinically tested and does not
> diagnose or treat optic ataxia or any other condition. Do not use it to reach for anything hot,
> sharp, heavy, full of liquid or otherwise unsafe. Practise with an empty plastic cup, and have
> someone with you at first.

## Setup on Windows

Use 64-bit Python 3.12 or 3.13. Run these in PowerShell from the project folder:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
python main.py --download-models
python main.py
```

- If `py -3.12` is not found, use `py -3.13` or `python`.
- If PowerShell blocks the activate script, run `Set-ExecutionPolicy -Scope Process RemoteSigned` first.
- Another webcam: `python main.py --camera 1`.
- Allow camera access under Windows Settings, Privacy & security, Camera.

## Easiest way to run on Windows

Double-click `RUN.bat`. It makes a clean private setup, installs everything, checks each part and starts the app.

## If something does not start

Run `python check_setup.py`. It tests each part and writes `setup_report.txt` with the exact error.
MediaPipe 1.0.1 or newer is required; update with `pip install --upgrade -r requirements.txt`.

In Real Room, pinch (or click) any thing you can see to choose it, then reach for it, even if the app cannot name it. Practice objects can be
dragged with your hand or the mouse.

Blink twice **once**. The coach then stays on, in the virtual views and in the Real World, until you press
Space. Pinching does nothing until you have started. One hand is tracked at a time, which keeps the delay low.

## Screen and camera

The large view is your practice room, with Peter beside it. **My Camera** stays at the top right on every tab.
Swipe an open hand, or press **R**, to switch between the virtual room and the real world.

## Choosing an object

Make a V sign (or press **C**), slide along the objects, then lower your fingers. Pinch the object, carry it to
the flag marked **GOAL** and open your hand. Arrow keys and Enter also work.

## Eye and hand timing

Open **Hand Tracking** and press **Set Up My Eyes** once: look at the left, middle and right dots. After that, each
left or right target records when your eyes reached its side and when your hand started moving. The saved
report shows both, with Matplotlib graphs. It is a rough observation from a webcam, not a clinical measurement.
Set up your eyes again if you move your chair or laptop.

## Exercises

Open **Exercises**, choose one, pinch the object, carry it to the blue **GOAL** circle and open your fingers.
Placement is detected in the virtual room. **Performance** shows progress and saves a report.

## Phone camera (wireless)

Put the phone and laptop on the same Wi-Fi. Start a camera server app on the phone (for example IP Webcam
on Android), then type its video address, such as `http://192.168.1.5:8080/video`, in **Settings** and press
**Connect Phone**. If the phone drops out, the app returns to the laptop camera. The view "moves" by
digitally panning and zooming; the phone itself does not turn.

## How to use it

| Do this | What happens |
|---|---|
| Give a right-hand thumbs up (four fingers folded) for half a second | Next room. Lower your thumb and raise it again for the one after. |
| Flick an open hand sideways | Switches Virtual Room / Real World |
| Hold up a V sign for a moment | Opens the row of 8 objects |
| Keep the V and slide left or right | Moves along the row |
| Lower your fingers | Chooses that object and shows its GOAL |
| Blink twice within about a second | Start. Only needed once. The screen shows when the first blink is seen. |
| Look far left or right and keep looking | Highlights that side, then picks it |
| Pinch thumb and first finger, or make a fist, on an object | Grabs it. Move to drag, open to drop. |
| Raise a flat open hand high and hold it still for 1 second | Start the round over (the coach stays on) |

Keys for a helper: Space (start or pause), Left/Right arrows (change object), Enter (pick), W (workspace), Esc (start over).

"Higher" and "lower" mean higher and lower **in the picture**.

In a virtual room, the mug, bottle, phone and notebook can be picked up and moved. Real objects (Real Room only)
move only when you really move them. To grab, start with your hand open, then pinch.

## The views

The app opens in **Desk Only**: a plain backdrop, a wooden desk, the objects and your own hand. Your face,
chair and room are not shown there; your camera picture stays in the top-right corner.

You do not need to stretch to the bottom of the camera picture: a small movement in front of the camera
covers the whole desk, and a hand held close is drawn smaller so it does not hide the objects.

Press **W** to change views: Desk Only, Modern Desk, Bright Room, Cozy Studio. Press **R** or swipe quickly for
the Real World (your own table), where the camera also looks for your real objects.

The objects are 3D renderings. `tools/make_desk.py` draws the plain desk and `tools/render_rooms.py` (needs
`numba`) draws the three rooms. The wood texture is from the three.js examples. The objects are rendered by
`tools/make_assets.py`, using a Poly Haven (CC0) panorama for reflections.

## Before vs. After

Press **Try a Reach Without Help**, then **Try a Reach With Help**. Start each with your hand away from
the object. Keep the object in the same place, take turns, and compare several tries. People improve
with practice, so one pair of reaches does not show that the guidance helped.

## Known limits

- **One camera cannot judge depth well.** A hand can look lined up while it is still in front of or
  behind the object, and "Reached" can then be wrong.
- Centimetre figures are estimates that use your palm size as a ruler.
- Eye direction from a webcam is rough: left, middle or right only.
- Two ordinary blinks close together can also start it. Press Space to pause.
- In Desk Only the edge of your hand can look ragged if the wall behind you is close to your skin colour.
- The object finder only knows common items (mug, bottle, phone, book, remote, mouse and a few more).
  It does not know keys, glasses or pill boxes.
- The scores are simple measures for comparing your own tries, not clinical measures.

## Voice and privacy

Camera pictures are processed on your computer and are not saved. Reach scores are saved in `data/`.
The natural voice (`edge-tts`) sends the sentence to be spoken, including object names, to Microsoft's
online service. Without internet, the Windows computer voice (`pyttsx3`) is used, and captions always show.

## Optional moving camera stand

Upload `arduino/pan_tilt.ino` to an Arduino with two servos (pins 9 and 10, with their own power supply),
then enter its port (for example `COM3`) in Settings. The stand only moves while you are not reaching.
If it moves the wrong way, swap `+` and `-` for that direction in `src/cam_tracking.py`.

## How it is built

Each camera has its own thread and hands every model only the newest picture, so a slow model skips
pictures instead of falling behind. Hands, face, objects, background and the front-view palm each run on
their own thread. `objects.py` handles grabbing, `workspace.py` the backgrounds, `gui.py` ties it together.

## Tests

```powershell
pip install pytest
python -m pytest
```

The tests use generated video and stand-in models. They do not test real cameras or the real hand, face, object or background models.

## Licence note

YOLOv8 (`ultralytics`) is AGPL-3.0 unless you have a commercial licence from Ultralytics.
