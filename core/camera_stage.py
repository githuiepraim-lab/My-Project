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

    def __init__(self, camera_index: int = 0, capture=None, fleet=lambda: "", tracker=None, history=None, parent=None) -> None:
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
        self.history = history if history is not None else []          # [(who, text)] shared with the app: the earlier conversation
        self.left_open = self.right_open = True                       # the side panels minimise to a tab at the screen edge
        self.hist_scroll, self._hit = 0, {}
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
        elif g == "three":
            self.left_open = not self.left_open
        elif g == "ok":
            self.right_open = not self.right_open
        elif g in ("swipe_up", "swipe_down"):
            self.hist_scroll = max(0, min(max(0, len(self.history) - 1), self.hist_scroll + (1 if g == "swipe_up" else -1)))
        elif g in ("thumbs_up", "thumbs_down"):
            self.view.zoom_by(1.25 if g == "thumbs_up" else 0.8)

    def mousePressEvent(self, e) -> None:
        pos = e.position()
        for key, attr in (("left_min", "left_open"), ("left_tab", "left_open"), ("right_min", "right_open"), ("right_tab", "right_open")):
            r = self._hit.get(key)
            if r is not None and r.contains(pos):
                setattr(self, attr, not getattr(self, attr)); return
        self._drag = pos

    def mouseMoveEvent(self, e) -> None:
        if self._drag is not None and self.scene is not None:
            self.view.nudge((e.position().x() - self._drag.x()) * 0.02, (e.position().y() - self._drag.y()) * 0.02); self._drag = e.position()

    def mouseReleaseEvent(self, e) -> None:
        self._drag = None

    def wheelEvent(self, e) -> None:
        r = self._hit.get("right")
        if r is not None and self.right_open and r.contains(e.position()):          # over the history: scroll it
            self.hist_scroll = max(0, min(max(0, len(self.history) - 1), self.hist_scroll + (1 if e.angleDelta().y() > 0 else -1)))
        else:
            self.view.zoom_by(1.1 if e.angleDelta().y() > 0 else 0.9)

    def start(self, fullscreen: bool = True) -> None:
        if self.tracker is None:
            try:
                self.tracker = self._G.MediaPipeHands(num_hands=2)
            except Exception as ex:
                self.gesture_note = f"gestures off: {str(ex)[:60]}"
        try:
            cap = self._open()
        except Exception as ex:                                        # no camera (busy, blocked, desktop PC): the 3D view and the words still work
            cap, self.error, self.tracker = None, f"No camera ({str(ex)[:70]}): showing the screen without it", None
        self._stop.clear()
        if cap is not None:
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
        elif e.key() == Qt.Key.Key_M:                                  # M: minimise / restore both side panels
            both = self.left_open or self.right_open
            self.left_open = self.right_open = not both
        elif e.key() == Qt.Key.Key_A:                                  # A: pause / resume the object's animation
            self.view.anim_on = not self.view.anim_on
        elif e.key() == Qt.Key.Key_H:
            self.right_open = not self.right_open

    def paintEvent(self, _e) -> None:
        p = QPainter(self); p.setRenderHint(QPainter.RenderHint.Antialiasing); p.setRenderHint(QPainter.RenderHint.TextAntialiasing)
        W, H = self.width(), self.height()
        p.fillRect(0, 0, W, H, QColor(0, 0, 0))
        if self._img is not None:                                    # fill the screen with the picture (cropped, not stretched)
            pm = QPixmap.fromImage(self._img).scaled(W, H, Qt.AspectRatioMode.KeepAspectRatioByExpanding, Qt.TransformationMode.SmoothTransformation)
            p.drawPixmap((W - pm.width()) // 2, (H - pm.height()) // 2, pm)
        else:                                                          # no picture (yet, or no camera): a calm dark-blue backdrop, with the reason if there is one
            from PyQt6.QtGui import QLinearGradient
            g = QLinearGradient(0, 0, 0, H); g.setColorAt(0, QColor(8, 20, 38)); g.setColorAt(1, QColor(2, 6, 14)); p.fillRect(0, 0, W, H, g)
            if self.error:
                p.setPen(QColor(255, 190, 120)); p.setFont(QFont("Arial", max(10, H // 70))); p.drawText(24, 40 + H // 22, self.error)
        p.setFont(QFont("Arial", max(10, H // 70), QFont.Weight.Bold)); p.setPen(QColor(0, 230, 255, 230))
        p.drawText(24, 40, "● LIVE" + (f"   ·   {self._fleet()}" if self._fleet() else "")); p.setPen(QColor(255, 255, 255, 150)); p.drawText(24, 40 + H // 40, "Esc to close")
        pw, top, bot = int(W * 0.23), 70, 60
        L, R = QRectF(16, top, pw, H - top - bot), QRectF(W - 16 - pw, top, pw, H - top - bot)
        edge_l, edge_r = (L.right() + 16 if self.left_open else 64), (R.left() - 16 if self.right_open else W - 64)
        if self._built is not None:                                   # the 3D object floats in the middle, between the side panels
            p.fillRect(0, 0, W, H, QColor(0, 0, 0, 90))
            self._O3.render(p, self._built, QRect(int(edge_l), int(H * 0.06), int(edge_r - edge_l), int(H * 0.72)), self.view.yaw, self.view.pitch, self.view.zoom, self._labels, self.view.t)
            credit = getattr(self.scene, "credit", "") or getattr(self.scene, "source", "")
            if credit:
                p.setPen(QColor(255, 255, 255, 130)); p.setFont(QFont("Arial", max(9, H // 80))); p.drawText(int(edge_l), int(H * 0.80), f"Model: {credit}")
        p.setPen(QColor(255, 255, 255, 150)); p.setFont(QFont("Arial", max(10, H // 70)))
        p.drawText(24, H - 24, "Hand = turn · two hands = zoom · fist = reset · swipe ←→ facts, ↑↓ history · 3 fingers = hide/show text · OK = history · M = minimise · A = pause motion · Esc = close"
                   + (f"   [{self.gesture_note}]" if self.gesture_note else ""))
        if self._last_hands:                                          # what the camera sees of your hands
            p.setPen(QColor(0, 230, 255, 120))
            for hd in self._last_hands:
                pts = [QPointF(x * W, y * H) for x, y, _ in hd.landmarks]
                for a_, b_ in self._G.CONNECTIONS:
                    p.drawLine(pts[a_], pts[b_])
        self._hit = {}
        self._side_panel(p, L, "Now", self.left_open, "left", W, H)
        self._side_panel(p, R, "Earlier", self.right_open, "right", W, H)
        p.end()

    def _side_panel(self, p, rect, title: str, open_: bool, side: str, W: int, H: int) -> None:
        """A translucent text panel: LEFT = the slide being said, RIGHT = the earlier conversation. Click its – (or press M) to minimise it to a tab."""
        from PyQt6.QtGui import QFontMetrics
        if not open_:
            tab = QRectF(0 if side == "left" else W - 44, H * 0.42, 44, 110)
            path = QPainterPath(); path.addRoundedRect(tab, 14, 14); p.fillPath(path, QColor(5, 12, 22, 200)); p.setPen(QColor(0, 220, 255, 170)); p.drawPath(path)
            p.setFont(QFont("Arial", max(11, H // 60), QFont.Weight.Bold)); p.setPen(QColor(0, 230, 255))
            p.drawText(tab, int(Qt.AlignmentFlag.AlignCenter), "💬" if side == "left" else "🕘")
            self._hit[side + "_tab"] = tab
            return
        path = QPainterPath(); path.addRoundedRect(rect, 22, 22)
        p.fillPath(path, QColor(5, 12, 22, 170)); p.setPen(QColor(0, 220, 255, 140)); p.drawPath(path)
        p.setFont(QFont("Arial", max(11, H // 60), QFont.Weight.Bold)); p.setPen(QColor(0, 230, 255))
        p.drawText(QRectF(rect.left() + 16, rect.top() + 8, rect.width() - 60, 30), int(Qt.AlignmentFlag.AlignVCenter), title.upper())
        btn = QRectF(rect.right() - 40, rect.top() + 8, 30, 30); p.drawText(btn, int(Qt.AlignmentFlag.AlignCenter), "–")
        self._hit[side + "_min"], self._hit[side] = btn, rect
        inner = QRectF(rect.left() + 16, rect.top() + 48, rect.width() - 32, rect.height() - 60)
        if side == "left":
            text, a = self.queue.current(time.monotonic())
            if text and a > 0:
                p.setOpacity(a); p.setFont(QFont("Arial", max(15, H // 38), QFont.Weight.DemiBold)); p.setPen(QColor(255, 255, 255))
                p.drawText(inner.adjusted(0, (1 - a) * 18, 0, 0), int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft), text)
                p.setOpacity(1)
            if len(self.queue.items) > 1:
                p.setFont(QFont("Arial", max(9, H // 85))); p.setPen(QColor(255, 255, 255, 120)); p.drawText(inner, int(Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignRight), f"+{len(self.queue.items) - 1} more")
            return
        f = QFont("Arial", max(10, H // 75)); p.setFont(f); fm = QFontMetrics(f)
        msgs = self.history[:len(self.history) - self.hist_scroll] if self.hist_scroll else self.history
        y = inner.bottom()
        for who, text in reversed(msgs[-40:]):
            line = f"{who}: {text}"
            h = fm.boundingRect(0, 0, int(inner.width()), 4000, int(Qt.TextFlag.TextWordWrap), line).height() + 10
            if y - h < inner.top():
                break
            p.setPen(QColor(120, 230, 255) if who == "JARVIS" else QColor(255, 210, 120))
            p.drawText(QRectF(inner.left(), y - h, inner.width(), h), int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignTop), line)
            y -= h
        if not msgs:
            p.setPen(QColor(255, 255, 255, 110)); p.drawText(inner, int(Qt.TextFlag.TextWordWrap), "Earlier conversation will appear here.")
