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

from PyQt6.QtCore import QRectF, Qt, QTimer, pyqtSignal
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
    closed = pyqtSignal()

    def __init__(self, camera_index: int = 0, capture=None, fleet=lambda: "", parent=None) -> None:
        super().__init__(parent, Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint)
        self.setStyleSheet("background:black;")
        self.camera_index, self._capture_factory, self._fleet = camera_index, capture, fleet
        self.queue = SlideQueue()
        self._img: QImage | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.error = ""
        self._frame.connect(self._on_frame)
        self._tick = QTimer(self); self._tick.timeout.connect(self.update); self._tick.start(33)

    def say(self, text: str) -> None:
        """Float `text` over the picture as slides."""
        self.queue.add(text, time.monotonic())

    def start(self, fullscreen: bool = True) -> None:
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
        try:
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok:
                    self.error = "the camera stopped giving pictures"; break
                self._frame.emit(cv2.flip(frame, 1))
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
        text, a = self.queue.current(time.monotonic())
        if text and a > 0:
            f = QFont("Arial", max(18, H // 22), QFont.Weight.DemiBold); p.setFont(f)
            r = p.boundingRect(QRectF(W * 0.12, 0, W * 0.76, H), int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter), text)
            box = QRectF(r.left() - 36, H * 0.70 - 24 - (r.height() if r.height() > H * 0.2 else 0) + (1 - a) * 24, r.width() + 72, r.height() + 48)
            path = QPainterPath(); path.addRoundedRect(box, 26, 26)
            p.setOpacity(a); p.fillPath(path, QColor(5, 12, 22, 190)); p.setPen(QColor(0, 220, 255, 160)); p.drawPath(path)
            p.setPen(QColor(255, 255, 255)); p.drawText(box.adjusted(36, 24, -36, -24), int(Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignCenter), text)
        p.end()
