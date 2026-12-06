import sys
from pathlib import Path

from PySide6.QtCore import Qt, QRect, QPointF
from PySide6.QtGui import QImage, QPainter, QColor
from PySide6.QtWidgets import QWidget, QSizePolicy
from PIL import Image, ImageOps


def preview_image(path, full=False):
    from studio_raw import RAW_EXT, decode
    source = decode(path, preview=not full) if path.suffix.lower() in RAW_EXT else Image.open(path)
    with source as original:
        if not full:
            original.thumbnail((1400, 1000), Image.Resampling.LANCZOS)
        image = ImageOps.exif_transpose(original).convert("RGBA")
        return QImage(image.tobytes(), image.width, image.height, image.width * 4,
                      QImage.Format.Format_RGBA8888).copy()


class Comparison(QWidget):
    def __init__(self):
        super().__init__()
        self.images = [None, None]
        self.signature = None
        self.full = [False, False]
        self.zoom = 1.0
        self.offset = QPointF()
        self.pan_at = None
        self.error = ""
        self.fraction = 0.5
        self.bounds = QRect()
        self.setMinimumHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Original and result comparison")
        self.setToolTip("Scroll to zoom. Right-drag to pan. Double-click to fit. Left-drag to compare.")

    def set_files(self, *paths):
        signature = []
        for path in paths:
            try:
                signature.append((path, path.stat().st_mtime_ns) if path else None)
            except OSError:
                signature.append((path, None))
        if signature == self.signature:
            return
        previous = self.signature or [None, None]
        if signature[0] != previous[0]:
            self.zoom = 1.0
            self.offset = QPointF()
        self.signature = signature
        self.error = ""
        for i, path in enumerate(paths):
            if previous[i] == signature[i] and self.images[i] is not None:
                continue
            self.images[i] = None
            self.full[i] = False
            if path:
                self.load(i, self.zoom > 1)
        self.update()

    def load(self, i, full):
        path = self.signature[i][0]
        if i == 1:
            proxy = path.with_suffix(path.suffix + '.preview.png')
            if proxy.is_file():
                path = proxy
        try:
            self.images[i] = preview_image(path, full)
            self.full[i] = full
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            self.error = f"{path.name}: {exc}"

    def image_rect(self):
        fit = self.images[0].size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
        w, h = max(1, round(fit.width()*self.zoom)), max(1, round(fit.height()*self.zoom))
        limit_x, limit_y = max(0, (w-self.width())/2), max(0, (h-self.height())/2)
        self.offset = QPointF(max(-limit_x, min(limit_x, self.offset.x())),
                              max(-limit_y, min(limit_y, self.offset.y())))
        return QRect(round((self.width()-w)/2+self.offset.x()),
                     round((self.height()-h)/2+self.offset.y()), w, h)

    def wheelEvent(self, event):
        if self.images[0] is None:
            return
        steps = event.pixelDelta().y()/100 if event.pixelDelta().y() else event.angleDelta().y()/120
        old = self.zoom
        self.zoom = max(1.0, min(32.0, old * 1.25**max(-16, min(16, steps))))
        if self.zoom != old:
            anchor = event.position() - QPointF(self.width()/2, self.height()/2)
            self.offset = anchor + (self.offset-anchor)*(self.zoom/old)
            if self.zoom > 1:
                for i, image in enumerate(self.images):
                    if image is not None and not self.full[i]:
                        self.load(i, True)
            self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.zoom = 1.0
            self.offset = QPointF()
            self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#141622"))
        painter.setPen(QColor("#eef0fa"))
        original, result = self.images
        if self.error or original is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.error or "Select an image")
            return
        self.bounds = self.image_rect()
        visible = self.bounds.intersected(self.rect())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(self.bounds, original)
        if result is not None:
            x = visible.left() + round(self.fraction * (visible.width()-1))
            painter.save()
            painter.setClipRect(QRect(x, 0, self.width()-x, self.height()))
            painter.fillRect(self.bounds, QColor("#141622"))
            painter.drawImage(self.bounds, result)
            painter.restore()
            painter.setPen(QColor("#b6a5ff"))
            painter.drawLine(x, self.bounds.top(), x, self.bounds.bottom())
            painter.setBrush(QColor("#b6a5ff"))
            painter.drawEllipse(x-4, visible.center().y()-9, 8, 18)

    def move_divider(self, event):
        visible = self.bounds.intersected(self.rect())
        if self.images[1] is not None and visible.width() > 1:
            self.fraction = max(0, min(1, (event.position().x()-visible.x())/(visible.width()-1)))
            self.update()

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton and self.zoom > 1:
            self.pan_at = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        if event.button() == Qt.MouseButton.LeftButton:
            self.move_divider(event)

    def mouseMoveEvent(self, event):
        if self.pan_at is not None and event.buttons() & Qt.MouseButton.RightButton:
            self.offset += event.position() - self.pan_at
            self.pan_at = event.position()
            self.update()
        elif event.buttons() & Qt.MouseButton.LeftButton:
            self.move_divider(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton:
            self.pan_at = None
            self.setCursor(Qt.CursorShape.SplitHCursor)

    def keyPressEvent(self, event):
        if event.key() in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.fraction = max(0, min(1, self.fraction + (0.02 if event.key() == Qt.Key.Key_Right else -0.02)))
            self.update()
        else:
            super().keyPressEvent(event)
