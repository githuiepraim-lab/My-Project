import json, math, os, time, types
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import QRect, Qt
from PyQt6.QtGui import QColor, QImage, QPainter
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

_APP = QApplication.instance() or QApplication([])
from core import object3d as O
from test_gestures import hand, OPEN, POSES            # synthetic hands from the gesture tests


def paint(scene, yaw=0.5, pitch=0.3, zoom=1.0, labels=True, w=800, h=500):
    im = QImage(w, h, QImage.Format.Format_RGB32); im.fill(QColor(8, 12, 20))
    p = QPainter(im); O.render(p, O.build(scene), QRect(0, 0, w, h), yaw, pitch, zoom, labels); p.end()
    return im


def lit(im, x0=0, x1=None):
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine() // 4, 4)[:, :im.width(), :3]
    return (a[:, x0:x1].sum(2) > 150)


def test_specs_are_validated_clamped_and_never_crash_the_renderer():
    s = O.parse_spec({"name": "X" * 99, "facts": ["a", "", "b"] + ["z"] * 20, "parts": [
        {"shape": "sphere", "pos": [99, float("nan"), -99], "size": [50], "color": "red"}, {"shape": "teapot"}, "junk",
        {"shape": "box", "pos": "bad", "size": [0, -3, "x"], "color": "#FF00aa", "label": "L" * 90}]})
    assert len(s.name) == 40 and s.facts == ["a", "b"] + ["z"] * 5 and len(s.parts) == 2
    a, b = s.parts
    assert a.pos == (3.0, 0.0, -3.0) and a.size == (3.0, 3.0, 3.0) and a.color == "#888888" and b.color == "#FF00aa" and len(b.label) == 40
    assert all(0.02 <= v <= 3 for v in b.size)
    assert len(O.parse_spec({"parts": [{"shape": "box"}] * 500}).parts) == O.MAX_PARTS
    fenced = "Sure:\n```json\n" + json.dumps({"name": "n", "parts": [{"shape": "cone"}]}) + "\n```"
    assert O.parse_spec(fenced).parts[0].shape == "cone"
    for bad in ("no json", "{}", {"parts": [{"shape": "x"}]}, "[1,2]"):
        with pytest.raises(ValueError): O.parse_spec(bad)


@pytest.mark.parametrize("shape", O.SHAPES)
def test_every_shape_makes_a_valid_mesh(shape):
    v, f = O.mesh(O.Part(shape, (0, 0, 0), (0.5, 0.7, 0.5), "#ffffff"))
    assert f.max() < len(v) and f.min() >= 0 and np.isfinite(v).all() and len(f) > 6


def test_sphere_points_lie_on_the_sphere_and_big_scenes_drop_detail():
    v, _ = O.mesh(O.Part("sphere", (0, 0, 0), (1, 1, 1), "#fff"))
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0, atol=1e-6)
    big = O.parse_spec({"parts": [{"shape": "sphere", "size": [0.2], "pos": [i % 5 - 2, i // 5 - 2, 0]} for i in range(60)]})
    assert len(O.build(big)[1]) <= O.MAX_FACES * 1.2


def test_projection_is_perspective_and_zoom_scales():
    V = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1.0]])
    xy, P, _ = O.project(V, 0, 0, 1.0, 800, 500)
    assert tuple(xy[0]) == (400.0, 250.0)
    assert abs(O.project(np.array([[1.0, 0, 0]]), 0, 0, 2.0, 800, 500)[0][0][0] - 400) == pytest.approx(2 * abs(xy[1][0] - 400))
    near = O.project(np.array([[1.0, 0, -1.5]]), 0, 0, 1.0, 800, 500)[0][0][0]; far = O.project(np.array([[1.0, 0, 1.5]]), 0, 0, 1.0, 800, 500)[0][0][0]
    assert (near - 400) * (far - 400) > 0 and abs(near - 400) != abs(far - 400)            # nearer vs farther points differ in size


def test_every_builtin_parses_and_draws_and_names_are_found_loosely():
    for name in O.BUILTIN:
        sc = O.find_builtin(name); im = paint(sc)
        assert lit(im).sum() > 3000, name
    assert O.find_builtin("the solar system").name == "Solar system" and O.find_builtin("a 3D atom").name == "Atom" and O.find_builtin("sandwich") is None


def test_rotating_changes_the_picture_and_labels_sit_in_columns_at_the_edges():
    sc = O.find_builtin("solar system")
    a, b = paint(sc, yaw=0.0), paint(sc, yaw=1.5)
    assert (lit(a) != lit(b)).sum() > 500
    nolabels = paint(sc, labels=False)
    diff = lit(paint(sc, labels=True)) & ~lit(nolabels)
    cols = np.where(diff.any(0))[0]
    assert cols.size and (cols < 800 * 0.35).any() or (cols > 800 * 0.65).any()           # callouts live toward the left/right edges, not on the model
    paint(sc, zoom=3.0); paint(sc, zoom=0.35, pitch=1.4)                                    # extremes do not crash


def test_view_has_inertia_clamps_zoom_and_spins_when_idle():
    v = O.ObjectView(); y0 = v.yaw
    v.nudge(3.0, 0.0)
    for _ in range(10): v.step(0.033)
    assert v.yaw > y0 + 0.3 and abs(v.vyaw) < 3.0                                            # keeps turning, then slows
    for _ in range(200): v.zoom_by(1.5)
    assert v.zoom == 3.0
    for _ in range(200): v.zoom_by(0.5)
    assert v.zoom == 0.35
    w = O.ObjectView(); y = w.yaw
    for _ in range(120): w.step(0.05)                                                        # 6 s untouched
    assert w.yaw > y + 0.5
    w.reset(); assert (w.zoom, w.vyaw) == (1.0, 0.0)


def test_a_moving_hand_turns_the_object_but_a_steady_hand_does_not():
    v = O.ObjectView(); y0 = v.yaw
    for i in range(12): v.apply_hands([hand(cx=0.3 + i * 0.03, **OPEN)], 1 / 15); v.step(1 / 15)
    assert v.yaw > y0 + 0.4                                                                  # moved right -> it turned
    s = O.ObjectView(); rnd = np.random.RandomState(1)
    for _ in range(30): s.apply_hands([hand(cx=0.5 + rnd.uniform(-0.002, 0.002), cy=0.5 + rnd.uniform(-0.002, 0.002), **OPEN)], 1 / 15); s.step(1 / 15)
    assert abs(s.vyaw) < 0.2 and abs(s.vpitch) < 0.2                                         # tremor ignored (idle spin has not started yet either)


def test_two_hands_apart_zoom_in_and_together_zoom_out_and_leaving_resets_tracking():
    v = O.ObjectView()
    for gap in np.linspace(0.2, 0.6, 12): v.apply_hands([hand(cx=0.5 - gap / 2, **OPEN), hand(cx=0.5 + gap / 2, **OPEN)], 1 / 15)
    big = v.zoom; assert big > 1.4
    for gap in np.linspace(0.6, 0.2, 12): v.apply_hands([hand(cx=0.5 - gap / 2, **OPEN), hand(cx=0.5 + gap / 2, **OPEN)], 1 / 15)
    assert v.zoom < big * 0.8
    assert v.apply_hands([], 1 / 15) is False and v._prev is None and v._prev_dist is None


class FakeHub:
    def __init__(self, text): self.text, self.calls = text, 0
    def ask(self, req): self.calls += 1; return types.SimpleNamespace(text=self.text)


def test_make_spec_uses_builtins_without_the_ai_and_asks_the_ai_for_anything_else():
    h = FakeHub(json.dumps({"name": "Heart", "facts": ["Pumps blood."], "parts": [{"shape": "sphere", "size": [1], "color": "#cc2233", "label": "ventricle"}]}))
    assert O.make_spec(h, "the solar system").name == "Solar system" and h.calls == 0
    assert O.make_spec(h, "human heart").name == "Heart" and h.calls == 1
    with pytest.raises(ValueError): O.make_spec(FakeHub("I cannot"), "thing")


# ── on the camera stage ───────────────────────────────────────────────────────────────────
from core.camera_stage import CameraStage


class Cam:
    def __init__(self): self.released = False
    def read(self): return True, np.zeros((90, 160, 3), np.uint8)
    def release(self): self.released = True


class Tracker:
    def __init__(self, seq): self.seq, self.k = seq, 0
    def detect(self, rgb, ts):
        h = self.seq[min(self.k, len(self.seq) - 1)]; self.k += 1; return [h] if h else []


def wait(cond, secs=3):
    t = time.time()
    while time.time() - t < secs:
        _APP.processEvents()
        if cond(): return True
        time.sleep(0.02)
    return False


def test_stage_shows_the_object_with_facts_and_gestures_turn_and_zoom_it():
    st = CameraStage(capture=lambda: Cam(), tracker=Tracker([None]))
    st.resize(960, 540); st.start(fullscreen=False)
    st.show_object(O.find_builtin("solar system"))
    assert st.queue.items[0] == "Solar system." and len(st.queue.items) >= 3 and st.scene is not None
    st.repaint(); assert lit(st.grab().toImage(), 100, 860).sum() > 4000                     # the object is drawn over the camera
    y0, z0 = st.view.yaw, st.view.zoom
    for i in range(12): st._on_hands([hand(cx=0.3 + i * 0.03, **OPEN)])
    assert st.view.vyaw > 0.5
    st._gesture("spread"); st._gesture("thumbs_up"); assert st.view.zoom > z0 * 1.5
    st._gesture("pinch_in"); st._gesture("thumbs_down")
    st._gesture("fist_hold"); assert (st.view.zoom, st.view.vyaw) == (1.0, 0.0)              # a fist resets the view
    n = st._fact_i; st._gesture("swipe_left"); assert st._fact_i == (n + 1) % len(st._facts) and st.queue.items[0] == st._facts[st._fact_i]
    st._gesture("swipe_right"); assert st._fact_i == n
    st._gesture("peace"); assert st._labels is False
    st.close_stage()


def test_gestures_in_the_stage_never_press_keys_in_other_programs(monkeypatch):
    import core.gestures as G
    monkeypatch.setattr(G, "_pyautogui", lambda: (_ for _ in ()).throw(AssertionError("a keypress escaped the camera view")))
    st = CameraStage(capture=lambda: Cam(), tracker=Tracker([None]))
    for g in G.GESTURES: st._gesture(g)
    seq = [hand(ratio=1.1, fingers=("index",))] * 6 + [hand(ratio=r, fingers=("index",)) for r in np.linspace(1.1, 0.1, 7)] + [hand(ratio=0.1, fingers=("index",))] * 4
    for h in seq: st._on_hands([h])


def test_tracker_failure_is_reported_on_screen_and_the_camera_still_works():
    class Broken:
        def detect(self, *a): raise RuntimeError("model missing")
    st = CameraStage(capture=lambda: Cam(), tracker=Broken()); st.start(fullscreen=False)
    assert wait(lambda: "gestures off" in st.gesture_note and st._img is not None); st.close_stage()


def test_mouse_and_wheel_work_without_a_camera_hand():
    st = CameraStage(capture=lambda: Cam(), tracker=Tracker([None])); st.resize(800, 500); st.start(fullscreen=False)
    st.show_object(O.find_builtin("atom"))
    QTest.mousePress(st, Qt.MouseButton.LeftButton, pos=st.rect().center()); QTest.mouseMove(st, st.rect().center() + __import__("PyQt6.QtCore", fromlist=["QPoint"]).QPoint(80, 0))
    assert st.view.vyaw > 0
    z = st.view.zoom; st.wheelEvent(types.SimpleNamespace(angleDelta=lambda: types.SimpleNamespace(y=lambda: 120))); assert st.view.zoom > z
    st.hide_object(); assert st.scene is None; st.close_stage()


def test_tool_and_app_wiring(monkeypatch):
    import actions.show_object as A
    got = []; pl = types.SimpleNamespace(camera_object=got.append)
    monkeypatch.setattr("core.ai.get_hub", lambda: FakeHub("x"))
    out = A.show_object({"object": "solar system"}, pl)
    spec = json.loads(got[0]); assert "Showing a 3D Solar system" in out and spec["parts"] and spec["facts"]
    assert A.show_object({"mode": "hide"}, pl) == "3D object hidden." and got[-1] == "" and "Which object" in A.show_object({}, pl)
    assert "app window" in A.show_object({"object": "x"}, None) and "could not build" in A.show_object({"object": "mystery"}, pl)
    ui = pytest.importorskip("ui"); sig = []
    ui.JarvisUI.camera_object(types.SimpleNamespace(_win=types.SimpleNamespace(_object_sig=types.SimpleNamespace(emit=sig.append))), "{}"); assert sig == ["{}"]
    shown, opened = [], []
    fake = types.SimpleNamespace(_log=types.SimpleNamespace(append_log=print), _on_camstage=lambda c, t: opened.append(c), _camera_stage=types.SimpleNamespace(show_object=shown.append, hide_object=lambda: shown.append("hidden")))
    ui.MainWindow._on_object(fake, json.dumps(spec)); assert opened == ["open"] and shown[0].name == "Solar system"
    ui.MainWindow._on_object(fake, ""); assert shown[-1] == "hidden"
    from pathlib import Path
    from core.action_loader import discover_actions
    d = {x["name"]: x for x in discover_actions(Path("actions"), logger=lambda s: None).get_tool_declarations()}
    assert "3D" in d["show_object"]["description"]
