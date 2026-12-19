import os, time, types
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest

pytest.importorskip("PyQt6")
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QColor, QImage
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication

_APP = QApplication.instance() or QApplication([])
from core import camera_stage as CS
from core import object3d as O
from core.camera_stage import CameraStage, SlideQueue, slide_seconds, split_slides


def test_text_becomes_short_sentence_aware_slides():
    s = split_slides("Here is the plan. First, open the file and check every line of the report carefully before sending it to the team today. Done!")
    assert s[0] == "Here is the plan." and s[-1] == "Done!" and all(len(x.split()) <= 14 for x in s)
    assert split_slides("   ") == [] and split_slides("...") == []
    assert len(split_slides("word " * 50)) >= 4 and split_slides("A\nB\nC") == ["A", "B", "C"]


def test_slide_timing_scales_with_length_and_has_a_floor():
    assert slide_seconds("Hi") == CS.MIN_S and slide_seconds("word " * 14) > CS.MIN_S


def test_slides_fade_in_hold_fade_out_and_advance():
    q = SlideQueue(); q.add("First slide. Second slide.", 100.0)
    t, a = q.current(100.0); assert t == "First slide." and a == 0.0
    assert q.current(100.0 + CS.FADE_IN / 2)[1] == pytest.approx(0.5, abs=0.05) and q.current(101.5)[1] == 1.0
    end = 100.0 + slide_seconds("First slide.")
    assert 0 < q.current(end + CS.FADE_OUT / 2)[1] < 1
    t2, _ = q.current(end + CS.FADE_OUT + 0.5)
    assert t2 == "Second slide." and q.current(end + 60) == ("", 0.0)                       # runs out cleanly


def test_the_queue_keeps_only_the_latest_slides():
    q = SlideQueue(); q.add("word. " * 50, 0.0)
    assert len(q.items) == CS.KEEP


class Cam:
    def __init__(self, n=10**6): self.n, self.released, self.i = n, False, 0
    def read(self):
        self.i += 1; f = np.zeros((90, 160, 3), np.uint8); f[...] = (40, 160, 80); return self.i <= self.n, f
    def release(self): self.released = True


def wait(cond, secs=3):
    t = time.time()
    while time.time() - t < secs:
        _APP.processEvents()
        if cond(): return True
        time.sleep(0.02)
    return False


def grab(stage): return stage.grab().toImage()


def lit(im, x0=0, x1=None):
    a = np.frombuffer(im.constBits().asstring(im.sizeInBytes()), np.uint8).reshape(im.height(), im.bytesPerLine() // 4, 4)[:, :im.width(), :3]
    return a[:, x0:x1].sum(2) > 330


def test_the_stage_goes_full_screen_shows_the_picture_and_floats_slides():
    cam = Cam(); st = CameraStage(capture=lambda: cam, fleet=lambda: "3 AIs connected")
    st.resize(960, 540); st.start(fullscreen=False)
    assert wait(lambda: st._img is not None)
    st.repaint(); im = grab(st); c = im.pixelColor(480, 100)
    assert c.green() > 120 and c.red() < 110                                   # the camera picture fills the screen
    before = grab(st)
    st.say("The report is ready and the numbers look good."); time.sleep(CS.FADE_IN + 0.2); _APP.processEvents(); st.repaint()
    after = grab(st)
    assert any(before.pixelColor(x, y) != after.pixelColor(x, y) for x in range(30, 200, 10) for y in range(120, 400, 20))     # the slide shows in the LEFT panel, not over the picture's middle
    st.close_stage(); assert cam.released


def test_escape_closes_it_and_releases_the_camera():
    cam = Cam(); st = CameraStage(capture=lambda: cam); closed = []; st.closed.connect(lambda: closed.append(1))
    st.start(fullscreen=False); wait(lambda: st._img is not None)
    QTest.keyClick(st, Qt.Key.Key_Escape)
    assert closed and cam.released and not st.isVisible()


def test_a_missing_camera_does_not_stop_the_screen_and_a_stopped_one_is_shown(monkeypatch):
    import cv2
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: types.SimpleNamespace(isOpened=lambda: False))
    st = CameraStage(tracker=types.SimpleNamespace(detect=lambda r, t: [])); st.resize(800, 500); st.start(fullscreen=False)
    assert st.isVisible() and "No camera" in st.error and st._thread is None and st.tracker is None        # still opens: 3D and words work without a camera
    st.show_object(O.find_builtin("atom")); st.repaint(); assert lit(grab(st), 250, 550).sum() > 500; st.close_stage()
    st = CameraStage(capture=lambda: Cam(2)); st.start(fullscreen=False)
    assert wait(lambda: "stopped" in st.error); st.close_stage()


def test_tool_and_app_wiring():
    import actions.camera_stage as A
    calls = []; pl = types.SimpleNamespace(camera_stage=lambda c, t="": calls.append((c, t)))
    assert "full screen" in A.camera_stage({"mode": "open"}, pl) and "closed" in A.camera_stage({"mode": "close"}, pl) and A.camera_stage({"mode": "say", "text": "hi"}, pl)
    assert calls == [("open", ""), ("close", ""), ("say", "hi")] and "app window" in A.camera_stage({}, None)
    ui = pytest.importorskip("ui"); got = []
    ui.JarvisUI.camera_stage(types.SimpleNamespace(_win=types.SimpleNamespace(_camstage_sig=types.SimpleNamespace(emit=lambda c, t: got.append((c, t))))), "open", "hello")
    assert got == [("open", "hello")]
    said, face = [], types.SimpleNamespace(react_to_text=lambda t: None)
    fake = types.SimpleNamespace(hud=types.SimpleNamespace(_avatar=face), _pet=None, _camera_stage=types.SimpleNamespace(isVisible=lambda: True, say=said.append))
    ui.MainWindow._on_say(fake, "Opening your report now."); assert said == ["Opening your report now."]            # assistant words become slides
    from pathlib import Path
    from core.action_loader import discover_actions
    d = {x["name"]: x for x in discover_actions(Path("actions"), logger=lambda s: None).get_tool_declarations()}
    assert "FULL SCREEN" in d["camera_stage"]["description"]


# ── side panels: slides on the left, earlier conversation on the right, both minimisable ──────────────
def _stage(history=None):
    st = CameraStage(capture=lambda: Cam(), tracker=types.SimpleNamespace(detect=lambda r, t: []), history=history if history is not None else [])
    st.resize(1200, 675); st.start(fullscreen=False); wait(lambda: st._img is not None); st.repaint(); return st


def _diff(a, b, xs, ys): return any(a.pixelColor(x, y) != b.pixelColor(x, y) for x in xs for y in ys)


def test_words_float_in_side_panels_and_the_middle_stays_clear():
    st = _stage([("You", "hello"), ("JARVIS", "Hi there, how can I help?")])
    base = grab(st); st.say("A long sentence for the side panel to show clearly."); time.sleep(CS.FADE_IN + 0.2); _APP.processEvents(); st.repaint(); after = grab(st)
    assert _diff(base, after, range(30, 250, 8), range(110, 420, 15))                        # left panel changed
    assert not _diff(base, after, range(420, 780, 20), range(150, 520, 20))                  # the middle (picture / 3D object) was left alone
    assert set(st._hit) >= {"left_min", "right_min", "left", "right"}
    st.close_stage()


def test_earlier_conversation_is_shown_on_the_right_and_scrolls():
    hist = [("You" if i % 2 == 0 else "JARVIS", f"message number {i}") for i in range(30)]
    st = _stage(hist); with_hist = grab(st)
    st.history = []; st.repaint(); empty = grab(st)
    assert _diff(with_hist, empty, range(960, 1180, 8), range(110, 560, 15))                 # history text sits in the right panel
    st.history = hist; st.repaint(); a = grab(st)
    st.wheelEvent(types.SimpleNamespace(angleDelta=lambda: types.SimpleNamespace(y=lambda: 120), position=lambda: st._hit["right"].center())); st.repaint()
    assert st.hist_scroll == 1 and _diff(a, grab(st), range(960, 1180, 8), range(110, 560, 15))       # scrolled back to older messages
    st._gesture("swipe_down"); assert st.hist_scroll == 0
    st._gesture("swipe_up"); st._gesture("swipe_up"); assert st.hist_scroll == 2
    st.close_stage()


def test_panels_minimise_to_tabs_by_click_key_and_gesture_and_the_object_gets_wider():
    st = _stage([("You", "x")]); st.show_object(O.find_builtin("solar system"))
    rects = []; real = st._O3.render
    st._O3 = types.SimpleNamespace(**{**vars(O), "render": lambda p, d, rect, *a, **k: (rects.append(rect.width()), real(p, d, rect, *a, **k))[1]}) if False else st._O3
    import core.object3d as O3mod
    orig = O3mod.render; O3mod.render = lambda p, d, rect, *a, **k: (rects.append(rect.width()), orig(p, d, rect, *a, **k))[1]
    st.repaint(); open_w = rects[-1]
    st.mousePressEvent(types.SimpleNamespace(position=lambda: st._hit["left_min"].center())); assert st.left_open is False
    st.mousePressEvent(types.SimpleNamespace(position=lambda: st._hit["right_min"].center())); assert st.right_open is False
    st.repaint(); assert {"left_tab", "right_tab"} <= set(st._hit) and "left_min" not in st._hit
    st.repaint(); assert rects[-1] > open_w * 1.4                                            # the model (and its labels) get the room the panels gave up
    st.mousePressEvent(types.SimpleNamespace(position=lambda: st._hit["left_tab"].center())); assert st.left_open is True              # a tab brings the panel back
    QTest.keyClick(st, Qt.Key.Key_M); assert (st.left_open, st.right_open) == (False, False)
    QTest.keyClick(st, Qt.Key.Key_M); assert (st.left_open, st.right_open) == (True, True)
    QTest.keyClick(st, Qt.Key.Key_H); assert st.right_open is False
    st._gesture("three"); assert st.left_open is False
    st._gesture("ok"); assert st.right_open is True
    O3mod.render = orig; st.close_stage()


def test_app_records_both_sides_of_the_conversation_for_the_stage():
    ui = pytest.importorskip("ui")
    fake = types.SimpleNamespace(_conversation=[], hud=types.SimpleNamespace(_avatar=types.SimpleNamespace(react_to_text=lambda t: None)), _pet=None, _camera_stage=None)
    ui.MainWindow._on_heard(fake, "show me an engine"); ui.MainWindow._on_say(fake, "Here is an engine.")
    assert fake._conversation == [("You", "show me an engine"), ("JARVIS", "Here is an engine.")]
    for i in range(200): ui.MainWindow._on_heard(fake, str(i))
    assert len(fake._conversation) == 80
    got = []; ui.JarvisUI.heard(types.SimpleNamespace(_win=types.SimpleNamespace(_heard_sig=types.SimpleNamespace(emit=got.append))), "hi"); assert got == ["hi"]
    assert "ui.heard(full_in)" in open("main.py", encoding="utf-8").read()
