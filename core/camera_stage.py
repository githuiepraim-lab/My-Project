"""
CAMERA STAGE: ask JARVIS to open the camera and it takes the whole screen. What the assistant says floats over the
picture as short slides that fade in and out. Press Esc (or say "close the camera") to leave. Nothing is recorded or
sent anywhere; the picture is only shown.
"""
from __future__ import annotations

import re
import sys
import threading
import time
from dataclasses import dataclass, field

from PyQt6.QtCore import QPointF, QRect, QRectF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPixmap
from PyQt6.QtWidgets import QWidget

MAX_WORDS, MIN_S, PER_WORD_S, FADE_IN, FADE_OUT, KEEP = 14, 2.8, 0.38, 0.45, 0.6, 14


def split_slides(text: str, max_words: int = MAX_WORDS) -> list[str]:
    """Break text into short slides, at sentence ends where possible."""
    slides = []
    for sent in re.split(r"(?<=[.!?:;])\s+|\n+", " ".join(str(text).split()) if "\n" not in str(text) else str(text)):
        words = sent.split()
        while words:
            take = words[:max_words] if len(words) <= max_words + 4 else words[:max_words]
            slides.append(" ".join(take)); words = words[len(take):]
    return [s for s in slides if re.search(r"\w", s)]


def slide_seconds(slide: str) -> float:
    return max(MIN_S, PER_WORD_S * len(slide.split()))


@dataclass
class SlideQueue:
    items: list[str] = field(default_factory=list)
    started: float = 0.0
    shown_since: float = 0.0

    def add(self, text: str, now: float) -> None:
        self.items = (self.items + split_slides(text))[-KEEP:]
        if self.items and self.shown_since == 0.0:
            self.shown_since = now

    def clear(self) -> None:
        self.items, self.shown_since = [], 0.0

    def current(self, now: float) -> tuple[str, float]:
        """(slide text, opacity 0..1) at `now`; advances through the queue as each slide's time is up."""
        while self.items:
            age, dur = now - self.shown_since, slide_seconds(self.items[0])
            if age < dur + FADE_OUT:
                a = min(1.0, age / FADE_IN) if age < FADE_IN else (1.0 if age < dur else max(0.0, 1 - (age - dur) / FADE_OUT))
                return self.items[0], max(0.0, a)
            self.items.pop(0); self.shown_since = now if not self.items else self.shown_since + dur + FADE_OUT
        self.shown_since = 0.0
        return "", 0.0


class CameraStage(QWidget):
    _frame = pyqtSignal(object)
    _hands = pyqtSignal(object)
    closed = pyqtSignal()

    def __init__(self, camera_index: int = 0, capture=None, fleet=lambda: "", tracker=None, parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet("background:black;")
        self.camera_index, self._capture_factory, self._fleet = camera_index, capture, fleet
        self.queue = SlideQueue()
        self._img: QImage | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error = ""
        self._frame.connect(self._on_frame)
        self._hands.connect(self._on_hands)
        # 3D object on the stage + gestures that work INSIDE the camera view (they turn the object; system actions pause)
        from core import gestures as G
        from core import object3d as O3
        self._G, self._O3 = G, O3
        self.tracker, self.gesture_note = tracker, ""
        self.engine = G.GestureEngine(require_arm=False)
        self.view, self.scene, self._built, self._labels, self._last_hands, self._facts, self._fact_i = O3.ObjectView(), None, None, True, [], [], 0
        self._t_last, self._drag = time.monotonic(), None
        self._tick = QTimer(self); self._tick.timeout.connect(self._advance); self._tick.start(33)

    def say(self, text: str) -> None:
        """Float `text` over the picture as slides."""
        self.queue.add(text, time.monotonic())

    # ── the 3D object ───────────────────────────────────────────────────────
    def show_object(self, scene, announce: bool = True) -> None:
        """Float a 3D model over the camera picture; its facts appear as slides."""
        self.scene, self._built = scene, (scene.built if getattr(scene, "built", None) is not None else self._O3.build(scene))
        self.view.reset(); self._facts, self._fact_i = list(scene.facts), 0
        if announce:
            self.queue.clear(); self.say(scene.name + "."); [self.say(f) for f in scene.facts[:3]]

    def hide_object(self) -> None:
        self.scene = self._built = None

    def _advance(self) -> None:
        now = time.monotonic(); self.view.step(min(0.1, now - self._t_last)); self._t_last = now; self.update()

    def _on_hands(self, hands) -> None:
        self._last_hands = hands
        now = time.monotonic()
        if self.scene is not None:
            self.view.apply_hands(hands, 1 / 15)
        for ev in self.engine.update(hands, now):
            self._gesture(ev.gesture)

    def _gesture(self, g: str) -> None:
        """Gestures inside the camera view act on the object and slides, never on other programs."""
        if g == "pinch_in":
            self.view.zoom_by(0.7)
        elif g == "spread":
            self.view.zoom_by(1.4)
        elif g in ("swipe_left", "swipe_right") and self._facts:
            self._fact_i = (self._fact_i + (1 if g == "swipe_left" else -1)) % len(self._facts)
            self.queue.clear(); self.say(self._facts[self._fact_i])
        elif g == "fist_hold":
            self.view.reset()
        elif g == "peace":
            self._labels = not self._labels
        elif g in ("thumbs_up", "thumbs_down"):
            self.view.zoom_by(1.25 if g == "thumbs_up" else 0.8)

    def mousePressEvent(self, e) -> None:
        self._drag = e.position()

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None and self.scene is not None:
            self.view.nudge((e.position().x() - self._drag.x()) * 0.02, (e.position().y() - self._drag.y()) * 0.02); self._drag = e.position()

    def mouseReleaseEvent(self, e) -> None:
        self._drag = None

    def wheelEvent(self, e) -> None:
        self.view.zoom_by(1.1 if e.angleDelta().y() > 0 else 0.9)

    def start(self, fullscreen: bool = True) -> None:
        if self.tracker is None:
            try:
                self.tracker = self._G.MediaPipeHands(num_hands=2)
            except Exception as ex:
                self.gesture_note = f"gestures off: {str(ex)[:60]}"
        cap = self._open()
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, args=(cap,), daemon=True, name="camera-stage"); self._thread.start()
        self.showFullScreen() if fullscreen else self.show()
        self.raise_(); self.activateWindow()

    def _open(self):
        if self._capture_factory:
            return self._capture_factory()
        import cv2
        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW) if sys.platform == "win32" else cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            raise RuntimeError(f"camera {self.camera_index} could not be opened (is another program using it?)")
        return cap

    def _loop(self, cap) -> None:
        import cv2
        n, t0 = 0, time.monotonic()
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "the camera stopped giving pictures"; break
                frame = cv2.flip(frame, 1)
                self._frame.emit(frame)
                if self.tracker is not None and n % 2 == 0:              # hand tracking at ~15 fps
                    try:
                        self._hands.emit(self.tracker.detect(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), int((time.monotonic() - t0) * 1000)))
                    except Exception as ex:
                        self.gesture_note = f"gestures off: {str(ex)[:60]}"; self.tracker = None
                n += 1
                time.sleep(1 / 30)
        finally:
            try: cap.release()
            except Exception: pass

    def _on_frame(self, bgr) -> None:
        h, w = bgr.shape[:2]
        self._img = QImage(bgr.data, w, h, w * 3, QImage.Format.Format_BGR888).copy()

    def close_stage(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        self._tick.stop(); self.hide(); self.closed.emit()

    def keyPressEvent(self, e) -> None:
        if e.key() == Qt.Key.Key_Escape:
            self.close_stage()

    def paintEvent(self, _e) -> None:
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing); p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, QColor(0, 0, 0))
        if self._img is not None:                                    # fill the screen with the picture (cropped, not stretched)
            pm = QPixmap.fromImage(self._img).scaled(W, H, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap((W - pm.width()) // 2, (H - pm.height()) // 2, pm)
        elif self.error:
            p.setPen(QColor(255, 120, 120)); p.setFont(QFont("Arial", 20)); p.drawText(self.rect(), int(Qt.AlignmentFlag.AlignCenter), self.error)
        p.setFont(QFont("Arial", max(10, H // 70), QFont.Weight.Bold)); p.setPen(QColor(0, 230, 255, 230))
        p.drawText(24, 40, "● LIVE" + (f"   ·   {self._fleet()}" if self._fleet() else "")); p.setPen(QColor(255, 255, 255, 150)); p.drawText(24, 40 + H // 40, "Esc to close")
        if self._built is not None:                                   # the 3D object floats in the middle, over a gentle dimming
            p.fillRect(0, 0, W, H, QColor(0, 0, 0, 90))
            self._O3.render(p, self._built, QRect(int(W * 0.1), int(H * 0.06), int(W * 0.8), int(H * 0.72)), self.view.yaw, self.view.pitch, self.view.zoom, self._labels)
            p.setPen(QColor(255, 255, 255, 150)); p.setFont(QFont("Arial", max(10, H // 70)))
            p.drawText(24, H - 24, "Move a hand to turn · two hands apart/together to zoom · fist = reset · swipe = next fact · peace = labels" + (f"   [{self.gesture_note}]" if self.gesture_note else ""))
        if self._last_hands:                                          # show what the camera sees of your hands
            p.setPen(QColor(0, 230, 255, 120))
            for hd in self._last_hands:
                pts = [QPointF(x * W, y * H) for x, y, _ in hd.landmarks]
                for a_, b_ in self._G.CONNECTIONS:
                    p.drawLine(pts[a_], pts[b_])
        text, a = self.queue.current(time.monotonic())
        if text and a > 0:
            f = QFont("Arial", max(18, H // 22), QFont.Weight.DemiBold); p.setFont(f)
            r = p.boundingRect(QRectF(W * 0.12, 0, W * 0.76, H), int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter), text)
            box = QRectF(r.left() - 36, H * 0.70 - 24 - (r.height() if r.height() > H * 0.2 else 0) + (1 - a) * 24, r.width() + 72, r.height() + 48)
            path = QPainterPath(); path.addRoundedRect(box, 26, 26)
            p.setOpacity(a); p.fillPath(path, QColor(5, 12, 22, 190)); p.setPen(QColor(0, 220, 255, 160)); p.drawPath(path)
            p.setPen(QColor(255, 255, 255)); p.drawText(box.adjusted(36, 24, -36, -24), int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter), text)
        p.end()
