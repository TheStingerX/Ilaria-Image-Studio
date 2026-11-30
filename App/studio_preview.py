import sys
from pathlib import Path

from PySide6.QtCore import Qt, QRect, QSize
from PySide6.QtGui import QImage, QPainter, QColor
from PySide6.QtWidgets import QWidget, QSizePolicy
from PIL import Image, ImageOps


def thumbnail(path):
    with Image.open(path) as original:
        original.thumbnail((1400, 1000), Image.Resampling.LANCZOS)
        image = ImageOps.exif_transpose(original).convert("RGBA")
        return QImage(image.tobytes(), image.width, image.height, image.width * 4,
                      QImage.Format.Format_RGBA8888).copy()


class Comparison(QWidget):
    def __init__(self):
        super().__init__()
        self.images = [None, None]
        self.signature = None
        self.error = ""
        self.fraction = 0.5
        self.bounds = QRect()
        self.setMinimumHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Original and result comparison")
        self.setToolTip("Drag the divider, or use the left and right arrow keys.")

    def set_files(self, *paths):
        signature = []
        for path in paths:
            try:
                signature.append((path, path.stat().st_mtime_ns) if path else None)
            except OSError:
                signature.append((path, None))
        if signature == self.signature:
            return
        self.signature = signature
        self.error = ""
        for i, path in enumerate(paths):
            self.images[i] = None
            if path:
                try:
                    self.images[i] = thumbnail(path)
                except (OSError, ValueError, Image.DecompressionBombError) as exc:
                    self.error = f"{path.name}: {exc}"
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#141622"))
        painter.setPen(QColor("#eef0fa"))
        original, result = self.images
        if self.error or original is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.error or "Select an image")
            return
        size = original.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        self.bounds = QRect(0, 0, size.width(), size.height())
        self.bounds.moveCenter(self.rect().center())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.bounds, original)
        if result is not None:
            x = self.bounds.left() + round(self.fraction * self.bounds.width())
            painter.save()
            painter.setClipRect(QRect(x, 0, self.width()-x, self.height()))
            painter.fillRect(self.bounds, QColor("#141622"))
            painter.drawImage(self.bounds, result)
            painter.restore()
            painter.setPen(QColor("#b6a5ff"))
            painter.drawLine(x, self.bounds.top(), x, self.bounds.bottom())
            painter.setBrush(QColor("#b6a5ff"))
            painter.drawEllipse(x-4, self.bounds.center().y()-9, 8, 18)

    def move_divider(self, event):
        if self.images[1] is not None and self.bounds.width():
            self.fraction = max(0, min(1, (event.position().x()-self.bounds.x())/self.bounds.width()))
            self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.move_divider(event)

    def mouseMoveEvent(self, event):
        if event.buttons() & Qt.MouseButton.LeftButton:
            self.move_divider(event)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.fraction = max(0, min(1, self.fraction + (0.02 if event.key() == Qt.Key.Key_Right else -0.02)))
            self.update()
        else:
            super().keyPressEvent(event)
