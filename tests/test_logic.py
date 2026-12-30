from src.state_machine import px_scale
import numpy as np
import pytest

from src.analytics import ReachHistory, ReachRecorder
from src.blink_gaze import BlinkDetector
from src.cam_tracking import VirtualCamera, cover_view
from src.camera_thread import Denoiser, Enhancer
from src.gestures import Grip
from src.detector import OneEuro
from src.picker import ITEMS, Picker
from src.objects import GrabController, PracticeObject, pick_object, practice_objects, sprite
from src.workspace import FOLDER, NAMES, SCALE, blend, compose, to_room, cover, file_name, layer, load_background
from src.detector import Detection, Hand, ObjectTracker
from src.gestures import GestureRecognizer
from src.state_machine import State, StateMachine


def make_hand(x=0.5, y=0.6, pose="open"):
    pts = np.zeros((21, 2))
    pts[0] = (0, 0)
    for finger, fx in enumerate([-0.05, -0.015, 0.02, 0.055]):
        base = 5 + finger * 4
        heights = [-0.10, -0.14, -0.17, -0.20] if pose != "fist" else [-0.10, -0.12, -0.09, -0.06]
        for j, fy in enumerate(heights):
            pts[base + j] = (fx * (1 + j * 0.2), fy)
    pts[1:5] = [(-0.05, -0.02), (-0.08, -0.04), (-0.10, -0.06), (-0.12, -0.08)]
    if pose == "pinch":
        pts[8] = (-0.08, -0.14)
        pts[4] = (-0.078, -0.138)
    pts = pts / [16 / 9, 1]
    return Hand(pts - pts[[0, 5, 9, 13, 17]].mean(axis=0) + (x, y))


def blink(detector, start, length):
    fired = False
    for t, v in ((start, 0.9), (start + length, 0.05)):
        fired |= detector.update(t, v, v)
    return fired


def test_two_deliberate_blinks_fire():
    d = BlinkDetector()
    assert not blink(d, 1.0, 0.25)
    assert blink(d, 1.6, 0.25)


@pytest.mark.parametrize("pair", [((1.0, 0.03), (1.5, 0.03)), ((1.0, 0.25), (3.0, 0.25)), ((1.0, 1.5), (2.8, 0.25))])
def test_ordinary_blinks_ignored(pair):
    d = BlinkDetector()
    assert not any(blink(d, *b) for b in pair)


def test_wink_ignored():
    d = BlinkDetector()
    assert not any(d.update(t, v, 0.05) for t, v in ((1, .9), (1.3, 0), (1.6, .9), (1.9, 0)))


def run_gesture(hands):
    g, events = GestureRecognizer(), []
    for t, hand in hands:
        events += g.update(t, hand)
    return events


def test_gestures():
    assert run_gesture([(i / 30, make_hand(pose="pinch")) for i in range(15)]) == []
    assert run_gesture([(i / 30, make_hand(y=0.4)) for i in range(45)]) == ["stop"]
    assert run_gesture([(i / 30, make_hand(y=0.7)) for i in range(20)]) == []
    assert run_gesture([(i / 30, make_hand(x=0.3 + i * 0.03)) for i in range(10)]) == ["swipe_right"]
    assert run_gesture([(i / 30, make_hand(pose="fist")) for i in range(45)]) == []


def make_objects(*xs):
    tracker = ObjectTracker()
    dets = [Detection("cup", np.array([x - 0.05, 0.55, x + 0.05, 0.7]), 0.9) for x in xs]
    for i in range(3):
        tracker.update(dets, i * 0.1)
    return tracker, tracker.visible(0.2)


def test_full_reach():
    _, objects = make_objects(0.75)
    m = StateMachine()
    m.update(0, ["double_blink"], None, objects)
    assert m.state is State.LISTENING
    m.update(0.1, [], make_hand(0.3, 0.62), objects)
    m.update(2.3, [], make_hand(0.3, 0.62), objects)
    assert m.state is State.CHOSEN
    m.update(4.0, [], None, objects)
    assert m.state is State.GUIDING
    said = m.update(7.0, [], make_hand(0.3, 0.62), objects)
    assert "right" in said[0].text
    m.update(8.0, [], make_hand(0.75, 0.66, "fist"), objects)
    m.update(8.5, [], make_hand(0.75, 0.66, "fist"), objects)
    assert m.state is State.REACHED and m.finished == "reached"


def test_unaided_reach_stays_quiet_and_blink_stops():
    _, objects = make_objects(0.75)
    m = StateMachine()
    m.start_unaided(objects, 0)
    m.update(0, [], None, objects)
    assert m.update(5, [], make_hand(0.2, 0.6), objects) == []
    m.update(6, ["double_blink"], None, objects)
    assert m.state is State.GUIDING and m.awake    # blinking no longer switches it off
    m.toggle(7)
    assert m.state is State.READY and m.finished == "abandoned"


def test_cycle_and_grab_choose():
    _, objects = make_objects(0.25, 0.75)
    m = StateMachine()
    m.update(0, ["double_blink"], None, objects)
    m.cycle(1, objects, 1)
    picked = m.highlight
    m.update(2, [], None, objects, held=m.highlight)
    assert m.state is State.REACHED and m.target == picked and m.finished is None


def test_object_remembered_while_covered():
    tracker, objects = make_objects(0.5)
    hand = make_hand(0.5, 0.65)
    for i in range(1, 60):
        assert tracker.visible(0.2 + i * 0.1, hand, objects[0].id)
    assert not tracker.visible(20, None)


def reach_along(path):
    r = ReachRecorder()
    r.start(0)
    for i, point in enumerate(path):
        r.add(i / 30, point)
    return r.finish(len(path) / 30, True, "mug", 2.0)


def test_scores_prefer_smooth_reaches(tmp_path):
    s = np.linspace(0, 1, 60)
    ease = 10 * s**3 - 15 * s**4 + 6 * s**5
    smooth = reach_along(np.column_stack([ease * 30, np.zeros(60)]))
    stop_go = s + 0.06 * np.sin(s * 14 * np.pi)
    jerky = reach_along(np.column_stack([stop_go * 30, 3 * np.sin(s * 9 * np.pi)]))
    assert smooth.smoothness > jerky.smoothness
    assert smooth.straightness > jerky.straightness
    history = ReachHistory(tmp_path / "r.json")
    history.add(smooth)
    assert ReachHistory(tmp_path / "r.json").last(True).smoothness == smooth.smoothness


def test_viewport_follows_and_stays_inside():
    cam = VirtualCamera()
    for _ in range(200):
        x, y, w, h = cam.update([(0.95, 0.9)], 0.033)
    assert x > 0.15 and x + w <= 1.0001 and y + h <= 1.0001


def test_paused_or_sideways_reach_keeps_the_target():
    _, objects = make_objects(0.25, 0.75)
    m = StateMachine()
    m.choose(objects[1], 0)
    m.update(0.5, ["swipe_left"], make_hand(), objects)
    assert m.target == objects[1].id
    m.update(2, [], None, objects)
    m.update(3, ["stop"], make_hand(y=0.5), objects)
    assert m.state is State.GUIDING
    m.update(4, ["stop"], make_hand(y=0.3), objects)
    assert m.state is State.LISTENING


def feed(g, pose, count, start=0.0):
    for i in range(count):
        g.update(start + i / 30, make_hand(pose=pose))
    return g.grip.active


def test_pinch_needs_two_frames_and_release_needs_three():
    g = GestureRecognizer()
    assert not feed(g, "pinch", 1)
    assert feed(g, "pinch", 1, 0.1)
    assert feed(g, "open", 3, 0.2)
    assert not feed(g, "open", 1, 0.4)


def test_fist_grabs_and_drop_does_not_reset():
    g = GestureRecognizer()
    assert feed(g, "fist", 3)
    events = []
    for i in range(50):
        events += g.update(0.2 + i / 30, make_hand(y=0.4))
    assert events == []


def test_grab_drag_drop_and_snap():
    props = practice_objects()
    mug, grab = props[0], GrabController()
    to_px = lambda q: (q[0] * 1000, q[1] * 600)
    start = mug.center.copy()
    near = np.array([mug.box[0] - 0.08, start[1]])
    assert grab.update(0, Grip(True, near), props, to_px) == "grabbed"
    grab.update(0.1, Grip(True, near + [0.1, -0.05]), props, to_px)
    assert np.allclose(mug.center, start + [0.1, -0.05])
    assert grab.update(0.2, Grip(False, near), props, to_px) == "released"
    assert np.allclose(mug.center, start + [0.1, -0.05])
    assert pick_object((500, 20), props, to_px) is None


@pytest.mark.parametrize("panel", [(500, 480), (640, 300), (300, 700)])
def test_cover_view_fills_panel_without_stretching(panel):
    x, y, w, h = cover_view(1280, 720, *panel, center=(0.9, 0.1))
    assert x >= 0 and y >= 0 and x + w <= 1.0001 and y + h <= 1.0001
    assert (w * 1280) / (h * 720) == pytest.approx(panel[0] / panel[1])


def test_enhancer_and_workspace_blend():
    image = np.random.default_rng(1).integers(80, 180, (360, 640, 3), np.uint8)
    assert Enhancer()(image).shape == image.shape
    assert Enhancer(enabled=False)(image) is image
    for name in NAMES[:-1]:
        back = cover(load_background(name), 640, 360)
        assert np.array_equal(blend(image, back, np.zeros((180, 320))), back)
        assert np.array_equal(blend(image, back, np.ones((180, 320))), image)


def test_room_assets_ship_and_layers_stack():
    for name in NAMES[:-1]:
        assert (FOLDER / (file_name(name) + ".jpg")).exists()
    frame, room = np.full((360, 640, 3), 200, np.uint8), np.zeros((360, 640, 3), np.uint8)
    person = np.ones((180, 320), np.float32)
    behind_desk = layer(frame, room, person, desk_in_front=True)
    assert behind_desk[50, 320, 0] == 200 and behind_desk[330, 320, 0] == 0
    with_hand = layer(frame, room, person, make_hand(0.5, 0.85), desk_in_front=True)
    assert with_hand[int(0.85 * 360), 320, 0] > 180


def test_practice_objects_have_pictures_and_settle_on_the_table():
    for obj in practice_objects():
        assert not sprite(obj.name).isNull()
        obj.move(np.array([0.5, 0.2]))
        obj.settle()
        assert obj.box[3] >= 0.62 - 1e-9


def test_pinching_a_real_object_chooses_it_and_waits_for_the_hand_to_leave():
    real = PracticeObject(5, "cup", np.array([0.5, 0.6]), np.array([0.1, 0.15]), virtual=False)
    grab, m = GrabController(), StateMachine()
    to_px = lambda q: (q[0] * 1000, q[1] * 600)
    assert grab.update(0, Grip(True, real.center.copy()), [real], to_px) == "picked"
    assert grab.held is None
    m.pick(real, 0)
    assert m.state is State.CHOSEN and m.target == 5
    for i in range(1, 120):
        m.update(i / 30, [], make_hand(0.5, 0.65), [real])
    assert m.state is State.GUIDING


def test_one_euro_steadies_jitter_but_follows_movement():
    f, rng = OneEuro(), np.random.default_rng(0)
    still = [f(np.array([0.5]) + rng.normal(0, 0.003), i / 30)[0] for i in range(90)]
    assert np.std(still[30:]) < 0.0025
    for i in range(90, 100):
        out = f(np.array([0.8]), i / 30)
    assert abs(out[0] - 0.8) < 0.02


def test_pinching_anything_in_the_real_room_marks_that_spot():
    grab = GrabController()
    to_px = lambda q: (q[0] * 1000, q[1] * 600)
    assert grab.update(0, Grip(True, np.array([0.3, 0.3])), [], to_px) is None
    grab.update(0.1, Grip(False, np.array([0.3, 0.3])), [], to_px)
    grab.free_pick = True
    assert grab.update(0.2, Grip(True, np.array([0.3, 0.3])), [], to_px) == "marked"
    assert np.allclose(grab.spot, [0.3, 0.3])


def test_a_hand_that_reappears_already_pinched_grabs_nothing():
    props = practice_objects()
    grab, to_px = GrabController(), lambda q: (q[0] * 1000, q[1] * 600)
    at = props[0].center.copy()
    grab.update(0, None, props, to_px)
    assert grab.update(0.1, Grip(True, at), props, to_px) is None and grab.held is None
    grab.update(0.2, Grip(False, at), props, to_px)
    assert grab.update(0.3, Grip(True, at), props, to_px) == "grabbed"


def test_denoiser_reduces_grain_on_a_still_picture():
    rng, clean = np.random.default_rng(3), np.full((180, 320, 3), 90, np.float32)
    noisy = [np.clip(clean + rng.normal(0, 8, clean.shape), 0, 255).astype(np.uint8) for _ in range(8)]
    denoise = Denoiser()
    for frame in noisy:
        out = denoise(frame)
    assert np.std(out.astype(float) - clean) < 0.7 * np.std(noisy[-1].astype(float) - clean)


def test_you_are_seated_smaller_in_the_room_and_your_hand_stays_with_you():
    assert np.allclose(to_room(np.array([0.5, 1.0])), [0.5, 1.0])
    assert np.allclose(to_room(np.array([1.0, 0.0])), [0.5 + SCALE / 2, 1 - SCALE])
    frame, room = np.full((720, 1280, 3), 200, np.uint8), np.zeros((540, 960, 3), np.uint8)
    seen = compose(frame, room, np.ones((256, 256), np.float32), make_hand(0.5, 0.85), desk_in_front=True)
    assert seen.shape == room.shape and seen[20, 480, 0] == 0 and seen[250, 480, 0] > 180
    x, y = to_room(make_hand(0.5, 0.85).palm_center)
    assert seen[int(y * 540), int(x * 960), 0] > 180


def v_hand(x=0.5):
    hand = make_hand(x, 0.6, "open")
    for tip, pip in ((16, 14), (20, 18)):
        hand.points[tip] = (hand.points[pip] + hand.points[0]) / 2
    return hand


def test_v_sign_opens_slides_and_chooses():
    g, events, t = GestureRecognizer(), [], 0.0
    for x in [0.5] * 20 + [0.57] * 5 + [0.64] * 5 + [0.55] * 5:
        events += g.update(t, v_hand(x))
        t += 1 / 30
    for _ in range(20):
        events += g.update(t, make_hand(0.57, 0.6))
        t += 1 / 30
    assert [e for e in events if e.startswith("v_")] == ["v_open", "v_right", "v_right", "v_left", "v_choose"]


def test_picker_offers_eight_objects_with_a_goal_on_the_other_side():
    picker = Picker()
    assert len(ITEMS) == 8
    for i in range(8):
        picker.show()
        picker.index = i
        exercise, layout = picker.choose()
        obj = layout[0]
        assert not sprite(obj.name).isNull() and obj.name == exercise.item and not picker.open
        assert abs(obj.center[0] - exercise.goal[0]) > 0.3 and 0.78 <= exercise.goal[1] <= 0.92


def test_one_double_blink_keeps_the_coach_on_round_after_round():
    _, objects = make_objects(0.25, 0.75)
    m = StateMachine()
    m.update(0, ["double_blink"], None, objects)
    for round_start in (1, 20):
        m.choose(objects[0], round_start)
        m.update(round_start + 2, [], None, objects)
        m.update(round_start + 3, [], None, objects, held=objects[0].id)
        assert m.state is State.REACHED
        m.update(round_start + 8, ["double_blink", "stop"], None, objects)
        assert m.state is State.LISTENING and m.awake
    m.choose(objects[0], 40)
    m.update(42, [], None, objects)
    m.update(80, [], None, objects)                    # left alone too long
    assert m.state is State.LISTENING and m.awake
    m.toggle(81)
    assert m.state is State.READY and not m.awake


def test_just_finished_object_is_not_chosen_again_by_itself():
    _, objects = make_objects(0.5)
    m = StateMachine()
    m.wake(0)
    m.choose(objects[0], 0)
    m.update(2, [], None, objects)
    m.update(3, [], None, objects, held=objects[0].id)
    for i in range(80, 300):
        m.update(i / 10, [], None, objects)
    assert m.state is State.LISTENING


def test_desk_view_shows_only_the_desk_and_your_hand():
    from src.workspace import DESK, compose_desk, desk_reach
    room = cover(load_background(DESK), 960, 540)
    frame = np.full((720, 1280, 3), (0, 255, 0), np.uint8)       # everything from the camera is green
    person = np.ones((256, 256), np.float32)
    assert np.array_equal(compose_desk(frame, room, person, None), room)
    hand = make_hand(0.5, 0.7)
    seen = compose_desk(frame, room, person, hand)
    scale, offset = desk_reach(hand)
    x, y = hand.palm_center * scale + offset
    assert seen[int(y * 540), int(x * 960)][1] > 240             # your hand is there
    assert np.array_equal(seen[:100], room[:100])                # your head and room are not


def test_comfortable_movement_reaches_the_whole_desk_and_big_hands_are_drawn_smaller():
    from src.workspace import PALM_ON_DESK, desk_reach
    for x, y in ((0.2, 0.75), (0.8, 0.75), (0.5, 0.25)):
        hand = make_hand(x, y)
        scale, offset = desk_reach(hand)
        at = hand.palm_center * scale + offset
        assert np.allclose(at, np.clip([0.5 + (x - 0.5) * 1.4, 0.15 + (y - 0.25) * 1.55], 0.04, 0.96))
    near = make_hand()
    near.points = (near.points - near.palm_center) * 3 + near.palm_center
    scale, _ = desk_reach(near)
    assert np.linalg.norm(near.square[9] - near.square[0]) * scale == pytest.approx(PALM_ON_DESK)


def swipe(xs, pose="open", start=0.5):
    g, events = GestureRecognizer(), []
    for i in range(15):                      # the hand is already in view
        events += g.update(i / 30, make_hand(xs[0], 0.6, pose))
    for i, x in enumerate(xs):
        events += g.update(start + i / 30, make_hand(x, 0.6, pose))
    return [e for e in events if e.startswith("swipe")]


def test_quick_and_gentle_swipes_work_but_slow_moves_do_not():
    assert swipe([0.3 + i * 0.05 for i in range(7)]) == ["swipe_right"]      # quick
    assert swipe([0.7 - i * 0.017 for i in range(14)]) == ["swipe_left"]     # ordinary
    assert swipe([0.3 + i * 0.006 for i in range(45)]) == []                 # slow reach


def test_a_hand_entering_the_picture_is_not_a_swipe():
    assert run_gesture([(i / 30, make_hand(x=0.05 + i * 0.04)) for i in range(5)]) == []


def test_nothing_is_chosen_by_itself_while_no_hand_is_shown():
    _, objects = make_objects(0.5)
    m = StateMachine()
    m.wake(0)
    for i in range(100):
        m.update(i / 10, [], None, objects)
    assert m.state is State.LISTENING


def test_reaching_needs_a_longer_swipe():
    from src.gestures import REACHING_SWIPE_DISTANCE
    g, events = GestureRecognizer(), []
    g.swipe_distance = REACHING_SWIPE_DISTANCE
    for i in range(15):
        events += g.update(i / 30, make_hand(0.3, 0.6))
    for i in range(14):                                     # an ordinary reach sideways
        events += g.update(0.5 + i / 30, make_hand(0.3 + i * 0.015, 0.6))
    assert not [e for e in events if e.startswith("swipe")]
    for i in range(8):
        events += g.update(1.5 + i / 30, make_hand(0.5 - i * 0.05, 0.6))
    assert "swipe_left" in events


def blink_at(rest, shut, length, gap=0.4, rate=15):
    """Two blinks sampled like a real camera. Returns how often the detector fired."""
    d, fired = BlinkDetector(), 0
    for i in range(int(6 * rate)):
        t = i / rate
        closed = 3.0 <= t < 3.0 + length or 3.0 + gap <= t < 3.0 + gap + length
        fired += d.update(t, shut if closed else rest, shut if closed else rest)
    return fired


@pytest.mark.parametrize("rest,shut,length", [(0.05, 0.9, 0.14), (0.05, 0.45, 0.2), (0.4, 0.8, 0.2),
                                              (0.05, 0.9, 0.5)])
def test_double_blink_works_for_quick_slow_faint_and_narrow_eyes(rest, shut, length):
    assert blink_at(rest, shut, length, gap=max(0.4, length + 0.2)) == 1


def test_open_eyes_never_fire_and_flat_eyes_count_as_shut():
    from src.blink_gaze import Lids
    d = BlinkDetector()
    assert not any(d.update(i / 30, 0.3, 0.3) for i in range(300))
    lids = Lids()
    for i in range(30):
        lids(i / 15, (0.28, 0.24))
    assert min(lids(2.1, (0.07, 0.06))) > 0.9 and max(lids(2.2, (0.28, 0.24))) < 0.1


def thumb_hand(side="Right"):
    hand = make_hand(0.5, 0.6, "fist")
    wrist = hand.points[0]
    for i, (dx, dy) in zip((1, 2, 3, 4), ((-0.03, -0.05), (-0.045, -0.10), (-0.05, -0.16), (-0.055, -0.22))):
        hand.points[i] = wrist + [dx * 9 / 16, dy]
    hand.side = side
    return hand


def test_thumbs_up_changes_room_once_each_time_and_never_grabs():
    g, events = GestureRecognizer(), []
    for i in range(90):
        events += g.update(i / 30, thumb_hand())
    assert events == ["next_room"] and not g.grip.active
    for i in range(30):
        events += g.update(3 + i / 30, make_hand())
    for i in range(30):
        events += g.update(4 + i / 30, thumb_hand())
    assert events.count("next_room") == 2


def test_thumbs_up_closes_the_object_row_without_choosing():
    g, events = GestureRecognizer(), []
    for i in range(45):
        events += g.update(i / 15, v_hand() if i < 10 else thumb_hand())
    assert events == ["v_open", "v_cancel", "next_room"]


@pytest.mark.parametrize("fps", [30, 10, 7])
def test_swipe_survives_blur_and_a_missed_picture(fps):
    g, events = GestureRecognizer(), []
    for i in range(fps):
        events += g.update(i / fps, make_hand(0.35, 0.7))
    for i in range(1, fps // 2 + 2):
        hand = None if i == 2 else make_hand(0.35 + min(0.2, 0.5 * i / fps), 0.7, "fist" if i == 1 else "open")
        events += g.update((fps + i) / fps, hand)
    assert "swipe_right" in events


def test_left_hand_and_other_poses_do_not_change_room():
    for hand in (thumb_hand("Left"), make_hand(), make_hand(pose="fist"), v_hand(), make_hand(pose="pinch")):
        assert "next_room" not in run_gesture([(i / 30, hand) for i in range(45)])


def test_distance_uses_the_3d_hand_size():
    hand = make_hand()
    cm = hand.square / px_scale(hand)
    hand.world = np.column_stack([cm / 100 * 1.25, np.zeros(21)])     # a hand a quarter larger
    assert px_scale(hand) == pytest.approx(np.linalg.norm(cm[9] - cm[0]) and px_scale(make_hand()) / 1.25, rel=0.15)


def test_pinch_just_short_of_an_object_still_catches_it():
    props, grab = practice_objects(), GrabController()
    to_px = lambda q: (q[0] * 1000, q[1] * 600)
    far = np.array([0.02, 0.2])
    grab.update(0, Grip(False, far), props, to_px)
    assert grab.update(0.1, Grip(True, far), props, to_px) is None
    assert grab.update(0.4, Grip(True, props[0].center.copy()), props, to_px) == "grabbed"


def test_hand_names_follow_the_mirror_setting():
    from src.detector import user_side
    assert user_side("Right", True) == "Left" and user_side("Left", True) == "Right"
    assert user_side("Right", False) == "Right" and user_side("Right", True, swap=True) == "Right"


def test_face_tracker_fires_on_a_double_blink_even_if_the_model_score_stays_low():
    from types import SimpleNamespace as N

    from src.blink_gaze import FaceTracker, Lids
    from src.camera_thread import Frame
    eyes = ((33, 160, 158, 133, 153, 144), (362, 385, 387, 263, 373, 380))

    def face(opening):
        marks = [N(x=0.5, y=0.5) for _ in range(478)]
        for a, b, c, d, e, g in eyes:
            marks[a], marks[d] = N(x=0.40, y=0.5), N(x=0.46, y=0.5)
            for top, bottom in ((b, g), (c, e)):
                marks[top], marks[bottom] = N(x=0.43, y=0.5 - opening), N(x=0.43, y=0.5 + opening)
        shapes = [N(category_name=n, score=0.05) for n in ("eyeBlinkLeft", "eyeBlinkRight")]
        return N(face_landmarks=[marks], face_blendshapes=[shapes])

    tracker = FaceTracker.__new__(FaceTracker)
    tracker.blink, tracker.lids, tracker._stamp, tracker._seen = BlinkDetector(), Lids(), 0, 0.0
    fired = []
    for i in range(90):
        shut = 45 <= i < 48 or 54 <= i < 57
        tracker._landmarker = N(detect_for_video=lambda image, stamp, s=shut: face(0.002 if s else 0.015))
        fired.append(tracker(Frame(i, i / 15, np.zeros((360, 640, 3), np.uint8))).double_blink)
    assert sum(fired) == 1


def test_real_pick_needs_open_hand_then_held_pinch():
    import numpy as np
    from src.gestures import Grip
    from src.objects import GrabController
    grab, at = GrabController(), np.array([0.5, 0.5])
    grab.free_pick = True
    go = lambda t, active, pinch: grab.update(t, Grip(active, at, False, pinch), [], lambda q: q * 1000)
    assert go(0.0, True, False) is None and go(0.5, True, False) is None   # fist never chooses
    go(0.6, False, False)
    assert go(0.7, True, True) is None                                     # too brief
    assert go(1.1, True, True) == "marked"
    assert go(1.6, True, True) is None                                     # only once
