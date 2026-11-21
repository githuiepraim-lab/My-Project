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


def test_the_stage_goes_full_screen_shows_the_picture_and_floats_slides():
    cam = Cam(); st = CameraStage(capture=lambda: cam, fleet=lambda: "3 AIs connected")
    st.resize(960, 540); st.start(fullscreen=False)
    assert wait(lambda: st._img is not None)
    st.repaint(); im = grab(st); c = im.pixelColor(480, 100)
    assert c.green() > 120 and c.red() < 110                                   # the camera picture fills the screen
    before = grab(st)
    st.say("The report is ready and the numbers look good."); time.sleep(CS.FADE_IN + 0.2); _APP.processEvents(); st.repaint()
    after = grab(st)
    assert any(before.pixelColor(x, 400) != after.pixelColor(x, 400) for x in range(200, 760, 20))     # a slide panel floats over it
    st.close_stage(); assert cam.released


def test_escape_closes_it_and_releases_the_camera():
    cam = Cam(); st = CameraStage(capture=lambda: cam); closed = []; st.closed.connect(lambda: closed.append(1))
    st.start(fullscreen=False); wait(lambda: st._img is not None)
    QTest.keyClick(st, Qt.Key.Key_Escape)
    assert closed and cam.released and not st.isVisible()


def test_a_busy_camera_gives_a_clear_error_and_a_stopped_one_is_shown(monkeypatch):
    import cv2
    monkeypatch.setattr(cv2, "VideoCapture", lambda *a, **k: types.SimpleNamespace(isOpened=lambda: False))
    with pytest.raises(RuntimeError, match="could not be opened"): CameraStage().start(fullscreen=False)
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
