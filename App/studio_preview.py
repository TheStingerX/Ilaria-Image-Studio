from pathlib import Path
from PySide6.QtCore import QIODevice, QPointF, QRect, QRectF, QSaveFile, Qt, Signal
from PySide6.QtGui import QColor, QFontMetrics, QImage, QPainter, QPainterPath, QPen, QPixmap
from PySide6.QtWidgets import (
    QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout, QMenu, QPushButton,
    QSizePolicy, QSpinBox, QVBoxLayout, QWidget,
)
from PIL import Image, ImageOps

_HANDLE_CURSORS = {
    "nw": Qt.CursorShape.SizeFDiagCursor,
    "se": Qt.CursorShape.SizeFDiagCursor,
    "ne": Qt.CursorShape.SizeBDiagCursor,
    "sw": Qt.CursorShape.SizeBDiagCursor,
    "n": Qt.CursorShape.SizeVerCursor,
    "s": Qt.CursorShape.SizeVerCursor,
    "w": Qt.CursorShape.SizeHorCursor,
    "e": Qt.CursorShape.SizeHorCursor,
    "move": Qt.CursorShape.SizeAllCursor,
}


def _open_rgba(path, full=False):
    from studio_raw import RAW_EXT, decode
    path = Path(path)
    is_raw = path.suffix.lower() in RAW_EXT
    source = decode(path, preview=not full) if is_raw else Image.open(path)
    with source as original:
        if not full:
            if not is_raw and getattr(original, "format", None) == "JPEG":
                original.draft("RGB", (1400, 1000))
            original.thumbnail((1400, 1000), Image.Resampling.LANCZOS)
        image = ImageOps.exif_transpose(original)
        if image.mode != "RGBA":
            image = image.convert("RGBA")
        return image.copy() if image is original else image


def preview_image(path, full=False):
    image = _open_rgba(path, full=full)
    raw_bytes = image.tobytes()
    qimg = QImage(raw_bytes, image.width, image.height, image.width * 4,
                  QImage.Format.Format_RGBA8888)
    return QPixmap.fromImage(qimg)


def _file_signature(path):
    if not path:
        return None
    try:
        return (path, path.stat().st_mtime_ns)
    except OSError:
        return (path, None)


def _draw_visible_pixmap(painter, pixmap, bounds, viewport_clip):
    """Draw only the visible sub-rect of a pixmap (supports QRect and QRectF)."""
    bounds_f = QRectF(bounds)
    clip_f = QRectF(viewport_clip)
    visible = bounds_f.intersected(clip_f)
    if visible.isEmpty() or bounds_f.width() <= 0 or bounds_f.height() <= 0:
        return
    sx = pixmap.width() / float(bounds_f.width())
    sy = pixmap.height() / float(bounds_f.height())
    src = QRectF(
        (visible.x() - bounds_f.x()) * sx,
        (visible.y() - bounds_f.y()) * sy,
        visible.width() * sx,
        visible.height() * sy,
    )
    painter.drawPixmap(visible, pixmap, src)


def _draw_badge(painter, pane, text, align_right=False, scale=1.0):
    min_w = round(64 * scale)
    min_h = round(36 * scale)
    if not text or pane.width() < min_w or pane.height() < min_h:
        return
    font = painter.font()
    font.setPixelSize(max(10, round(12 * scale)))
    font.setWeight(font.Weight.DemiBold)
    painter.setFont(font)
    metrics = QFontMetrics(font)
    max_text_w = max(24, pane.width() - round(36 * scale))
    shown = metrics.elidedText(text, Qt.TextElideMode.ElideMiddle, max_text_w)
    tw = metrics.horizontalAdvance(shown)
    th = metrics.height()
    pad_x, pad_y = round(9 * scale), round(4 * scale)
    bw, bh = tw + pad_x * 2, th + pad_y * 2
    margin = round(10 * scale)
    bx = (pane.right() - margin - bw + 1) if align_right else (pane.left() + margin)
    by = pane.top() + margin
    rect = QRectF(bx, by, bw, bh)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor(17, 19, 29, 205))
    painter.setPen(QPen(QColor(78, 69, 120, 220), max(1.0, scale)))
    radius = 8.0 * scale
    painter.drawRoundedRect(rect, radius, radius)
    painter.setPen(QColor("#eef0fa"))
    painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, shown)
    painter.restore()


def _draw_roi_tag(painter, rect, bounds, text):
    if not text or bounds.width() < 60 or bounds.height() < 30:
        return
    font = painter.font()
    font.setPixelSize(11)
    font.setWeight(font.Weight.DemiBold)
    painter.setFont(font)
    metrics = QFontMetrics(font)
    pad_x, pad_y = 7, 3
    bw = metrics.horizontalAdvance(text) + pad_x * 2
    bh = metrics.height() + pad_y * 2
    tx = max(bounds.left() + 4, min(bounds.right() - bw - 3, rect.left()))
    ty = rect.top() - bh - 7
    if ty < bounds.top() + 4:
        ty = min(bounds.bottom() - bh - 3, rect.bottom() + 7)
    if ty + bh > bounds.bottom() - 2:
        ty = max(bounds.top() + 4, rect.top() + 7)
    tag_rect = QRectF(tx, ty, bw, bh)
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    painter.setBrush(QColor(17, 19, 29, 220))
    painter.setPen(QPen(QColor("#b6a5ff"), 1.0))
    painter.drawRoundedRect(tag_rect, 6.0, 6.0)
    painter.setPen(QColor("#eef0fa"))
    painter.drawText(tag_rect, Qt.AlignmentFlag.AlignCenter, text)
    painter.restore()


def _roi_handles(rect, include_edges=True):
    cx = (rect.left() + rect.right()) * 0.5
    cy = (rect.top() + rect.bottom()) * 0.5
    pts = [
        ("nw", QPointF(rect.left(), rect.top())),
        ("ne", QPointF(rect.right(), rect.top())),
        ("sw", QPointF(rect.left(), rect.bottom())),
        ("se", QPointF(rect.right(), rect.bottom())),
    ]
    if include_edges:
        pts.extend([
            ("n", QPointF(cx, rect.top())),
            ("s", QPointF(cx, rect.bottom())),
            ("w", QPointF(rect.left(), cy)),
            ("e", QPointF(rect.right(), cy)),
        ])
    return pts


def _draw_roi_handles(painter, rect, hovered=None):
    show_edges = rect.width() >= 28.0 and rect.height() >= 28.0
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    for name, pt in _roi_handles(rect, include_edges=show_edges):
        active = (name == hovered)
        is_corner = len(name) == 2
        half = (4.8 if is_corner else 4.0) if active else (3.8 if is_corner else 3.0)
        box = QRectF(pt.x() - half, pt.y() - half, half * 2.0, half * 2.0)
        painter.setBrush(QColor("#ffffff") if active else QColor("#b6a5ff"))
        painter.setPen(QPen(QColor("#11131d"), 1.3))
        if is_corner:
            painter.drawRoundedRect(box, 2.0, 2.0)
        else:
            painter.drawEllipse(box)
    painter.restore()


def _crop_base_to_roi(base_pil, roi, target_w, target_h):
    ow, oh = base_pil.size
    x0, y0, x1, y1 = roi
    x0, x1 = max(0, min(ow - 1, x0)), max(1, min(ow, x1))
    y0, y1 = max(0, min(oh - 1, y0)), max(1, min(oh, y1))
    cropped = base_pil.crop((x0, y0, x1, y1))
    if cropped.size != (target_w, target_h):
        cropped = cropped.resize((target_w, target_h), Image.Resampling.LANCZOS)
    return cropped


def _composite_roi_only_pil(canvas_size, roi_pil, roi, orig_size):
    """Place an enhanced ROI crop at its real position on a solid dark backdrop (outside cropped away)."""
    ow, oh = max(1, orig_size[0]), max(1, orig_size[1])
    tw, th = canvas_size
    x0, y0, x1, y1 = roi
    dx0 = max(0, min(tw - 1, round((x0 / float(ow)) * tw)))
    dy0 = max(0, min(th - 1, round((y0 / float(oh)) * th)))
    dx1 = max(dx0 + 1, min(tw, round((x1 / float(ow)) * tw)))
    dy1 = max(dy0 + 1, min(th, round((y1 / float(oh)) * th)))
    patch = roi_pil.resize((dx1 - dx0, dy1 - dy0), Image.Resampling.LANCZOS)
    out = Image.new("RGBA", (tw, th), (20, 22, 34, 255))
    out.alpha_composite(patch, (dx0, dy0))
    return out


def render_comparison_image(left_path, right_path, output_path, *,
                            side_by_side=False, fraction=0.5,
                            labels=("", ""), max_side=8192,
                            base_path=None, slot_rois=(None, None)):
    """Export a high-resolution Split or Side-by-side comparison image with corner badges.

    When comparing a single shared ROI (e.g. Original vs ROI or Model A ROI vs Model B ROI),
    the exported image stays tightly cropped to that ROI at full enhanced resolution.
    """
    l_roi, r_roi = (slot_rois[0], slot_rois[1]) if slot_rois else (None, None)
    left_pil = _open_rgba(left_path, full=True)
    right_pil = _open_rgba(right_path, full=True)
    has_roi = (l_roi is not None or r_roi is not None) and base_path is not None
    shared_roi = None
    if has_roi:
        if l_roi == r_roi:
            shared_roi = l_roi
        elif l_roi is None:
            shared_roi = r_roi
        elif r_roi is None:
            shared_roi = l_roi

    base_pil = None
    orig_size = None
    distinct_rois = has_roi and shared_roi is None
    if shared_roi is not None:
        base_pil = _open_rgba(base_path, full=True)
        orig_size = base_pil.size
        # Tightly crop any full-frame slot to the same ROI at the ROI result's native resolution.
        roi_pils = [p for p, r in ((left_pil, l_roi), (right_pil, r_roi)) if r is not None]
        tile_w = max(p.width for p in roi_pils)
        tile_h = max(p.height for p in roi_pils)
        # Convert full-frame split fraction into ROI-local fraction.
        u0 = shared_roi[0] / float(max(1, orig_size[0]))
        u1 = shared_roi[2] / float(max(1, orig_size[0]))
        if u1 > u0:
            fraction = max(0.0, min(1.0, (float(fraction) - u0) / (u1 - u0)))
    elif distinct_rois:
        base_pil = _open_rgba(base_path, full=True)
        orig_size = base_pil.size
        scales = [1.0]
        for pil, roi in ((left_pil, l_roi), (right_pil, r_roi)):
            rw = max(1, roi[2] - roi[0])
            rh = max(1, roi[3] - roi[1])
            scales.append(max(pil.width / float(rw), pil.height / float(rh)))
        eff = max(scales)
        tile_w = max(1, round(orig_size[0] * eff))
        tile_h = max(1, round(orig_size[1] * eff))
    else:
        tile_w = max(left_pil.width, right_pil.width)
        tile_h = max(left_pil.height, right_pil.height)

    gap = max(2, round(min(tile_w, tile_h) * 0.003)) if side_by_side else 0
    total_w = (tile_w * 2 + gap) if side_by_side else tile_w
    total_h = tile_h
    if max(total_w, total_h) > max_side:
        ratio = max_side / float(max(total_w, total_h))
        tile_w = max(1, round(tile_w * ratio))
        tile_h = max(1, round(tile_h * ratio))
        gap = max(2, round(gap * ratio)) if side_by_side else 0
        total_w = (tile_w * 2 + gap) if side_by_side else tile_w
        total_h = tile_h

    if shared_roi is not None:
        if l_roi is None:
            left_pil = _crop_base_to_roi(left_pil, shared_roi, tile_w, tile_h)
        elif left_pil.size != (tile_w, tile_h):
            left_pil = left_pil.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        if r_roi is None:
            right_pil = _crop_base_to_roi(right_pil, shared_roi, tile_w, tile_h)
        elif right_pil.size != (tile_w, tile_h):
            right_pil = right_pil.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
    elif distinct_rois:
        left_pil = _composite_roi_only_pil((tile_w, tile_h), left_pil, l_roi, orig_size)
        right_pil = _composite_roi_only_pil((tile_w, tile_h), right_pil, r_roi, orig_size)
    else:
        if left_pil.size != (tile_w, tile_h):
            left_pil = left_pil.resize((tile_w, tile_h), Image.Resampling.LANCZOS)
        if right_pil.size != (tile_w, tile_h):
            right_pil = right_pil.resize((tile_w, tile_h), Image.Resampling.LANCZOS)

    raw_left = left_pil.tobytes()
    raw_right = right_pil.tobytes()
    q_left = QImage(raw_left, tile_w, tile_h, tile_w * 4, QImage.Format.Format_RGBA8888)
    q_right = QImage(raw_right, tile_w, tile_h, tile_w * 4, QImage.Format.Format_RGBA8888)

    canvas = QImage(total_w, total_h, QImage.Format.Format_RGBA8888)
    canvas.fill(QColor("#141622"))
    badge_scale = max(1.0, min(4.0, min(tile_w, tile_h) / 600.0))
    lbl_left = labels[0] if labels and len(labels) > 0 else ""
    lbl_right = labels[1] if labels and len(labels) > 1 else ""

    def _draw_export_roi_outline(painter, roi, offset_x, clip_rect):
        if not distinct_rois or roi is None:
            return
        ow, oh = max(1, orig_size[0]), max(1, orig_size[1])
        x0, y0, x1, y1 = roi
        rr = QRectF(
            offset_x + (x0 / float(ow)) * tile_w,
            (y0 / float(oh)) * tile_h,
            max(1.0, ((x1 - x0) / float(ow)) * tile_w),
            max(1.0, ((y1 - y0) / float(oh)) * tile_h),
        )
        painter.save()
        painter.setClipRect(clip_rect)
        painter.setPen(QPen(QColor(182, 165, 255, 210), max(1.25, badge_scale * 1.25), Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rr)
        painter.restore()

    painter = QPainter(canvas)
    try:
        if side_by_side:
            left_pane = QRect(0, 0, tile_w, tile_h)
            right_pane = QRect(tile_w + gap, 0, tile_w, tile_h)
            painter.drawImage(left_pane, q_left)
            painter.fillRect(QRect(tile_w, 0, gap, tile_h), QColor("#373c54"))
            painter.drawImage(right_pane, q_right)
            _draw_export_roi_outline(painter, l_roi, 0, left_pane)
            _draw_export_roi_outline(painter, r_roi, tile_w + gap, right_pane)
            _draw_badge(painter, left_pane, lbl_left, align_right=False, scale=badge_scale)
            _draw_badge(painter, right_pane, lbl_right, align_right=True, scale=badge_scale)
        else:
            frac = max(0.0, min(1.0, float(fraction)))
            split_x = max(0, min(tile_w, round(frac * tile_w)))
            if split_x > 0:
                lrect = QRect(0, 0, split_x, tile_h)
                painter.drawImage(lrect, q_left, lrect)
                _draw_export_roi_outline(painter, l_roi or r_roi, 0, lrect)
            if split_x < tile_w:
                rrect = QRect(split_x, 0, tile_w - split_x, tile_h)
                painter.drawImage(rrect, q_right, rrect)
                _draw_export_roi_outline(painter, r_roi or l_roi, 0, rrect)
            line_w = max(2, round(badge_scale * 1.5))
            painter.fillRect(QRect(max(0, split_x - line_w // 2), 0, line_w, tile_h), QColor("#b6a5ff"))
            pad = round(6 * badge_scale)
            _draw_badge(painter, QRect(0, 0, max(0, split_x - pad), tile_h),
                        lbl_left, align_right=False, scale=badge_scale)
            _draw_badge(painter, QRect(split_x + pad, 0, max(0, tile_w - split_x - pad), tile_h),
                        lbl_right, align_right=True, scale=badge_scale)
    finally:
        painter.end()

    dest = Path(output_path)
    ext = dest.suffix.lower()
    if ext in (".jpg", ".jpeg"):
        fmt = "JPG"
        out_img = canvas.convertToFormat(QImage.Format.Format_RGB888)
        quality = 94
    elif ext == ".webp":
        fmt = "WEBP"
        out_img = canvas
        quality = 94
    else:
        fmt = "PNG"
        out_img = canvas
        quality = -1

    saver = QSaveFile(str(dest))
    try:
        if not saver.open(QIODevice.OpenModeFlag.WriteOnly):
            raise OSError(saver.errorString())
        if not out_img.save(saver, fmt, quality):
            raise OSError(f"Failed to encode comparison image as {fmt}.")
        if not saver.commit():
            raise OSError(saver.errorString())
    except OSError:
        saver.cancelWriting()
        raise
    return dest


class EditRoiDialog(QDialog):
    """Compact pixel-exact ROI coordinates & quick actions dialog."""

    def __init__(self, parent, roi, source_size):
        super().__init__(parent)
        self.setWindowTitle("Edit ROI")
        self.setMinimumWidth(330)
        ow, oh = max(2, int(source_size[0])), max(2, int(source_size[1]))
        self._ow, self._oh = ow, oh
        min_w = min(8, max(2, ow // 4))
        min_h = min(8, max(2, oh // 4))
        x0, y0, x1, y1 = roi if roi else (ow // 4, oh // 4, (ow * 3) // 4, (oh * 3) // 4)
        rw = max(min_w, min(ow, x1 - x0))
        rh = max(min_h, min(oh, y1 - y0))
        x0 = max(0, min(ow - rw, x0))
        y0 = max(0, min(oh - rh, y0))

        root = QVBoxLayout(self)
        root.setSpacing(10)
        form = QFormLayout()
        form.setSpacing(8)
        self.x_spin = QSpinBox()
        self.x_spin.setRange(0, ow - min_w)
        self.x_spin.setSuffix(" px")
        self.x_spin.setValue(x0)
        self.y_spin = QSpinBox()
        self.y_spin.setRange(0, oh - min_h)
        self.y_spin.setSuffix(" px")
        self.y_spin.setValue(y0)
        self.w_spin = QSpinBox()
        self.w_spin.setRange(min_w, ow)
        self.w_spin.setSuffix(" px")
        self.w_spin.setValue(rw)
        self.h_spin = QSpinBox()
        self.h_spin.setRange(min_h, oh)
        self.h_spin.setSuffix(" px")
        self.h_spin.setValue(rh)
        form.addRow("X (left)", self.x_spin)
        form.addRow("Y (top)", self.y_spin)
        form.addRow("Width", self.w_spin)
        form.addRow("Height", self.h_spin)
        root.addLayout(form)

        quick = QHBoxLayout()
        quick.setSpacing(6)
        for text, fn in (("Center", self._center), ("Square 1:1", self._square), ("Swap W↔H", self._swap)):
            btn = QPushButton(text)
            btn.setObjectName("chip")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(fn)
            quick.addWidget(btn)
        quick.addStretch()
        root.addLayout(quick)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.x_spin.valueChanged.connect(self._clamp_wh)
        self.y_spin.valueChanged.connect(self._clamp_wh)
        self.w_spin.valueChanged.connect(self._clamp_xy)
        self.h_spin.valueChanged.connect(self._clamp_xy)

    def _clamp_wh(self):
        if self.x_spin.value() + self.w_spin.value() > self._ow:
            self.w_spin.blockSignals(True)
            self.w_spin.setValue(max(self.w_spin.minimum(), self._ow - self.x_spin.value()))
            self.w_spin.blockSignals(False)
        if self.y_spin.value() + self.h_spin.value() > self._oh:
            self.h_spin.blockSignals(True)
            self.h_spin.setValue(max(self.h_spin.minimum(), self._oh - self.y_spin.value()))
            self.h_spin.blockSignals(False)

    def _clamp_xy(self):
        if self.x_spin.value() + self.w_spin.value() > self._ow:
            self.x_spin.blockSignals(True)
            self.x_spin.setValue(max(0, self._ow - self.w_spin.value()))
            self.x_spin.blockSignals(False)
        if self.y_spin.value() + self.h_spin.value() > self._oh:
            self.y_spin.blockSignals(True)
            self.y_spin.setValue(max(0, self._oh - self.h_spin.value()))
            self.y_spin.blockSignals(False)

    def _center(self):
        self.x_spin.setValue(max(0, (self._ow - self.w_spin.value()) // 2))
        self.y_spin.setValue(max(0, (self._oh - self.h_spin.value()) // 2))

    def _square(self):
        cx = self.x_spin.value() + self.w_spin.value() * 0.5
        cy = self.y_spin.value() + self.h_spin.value() * 0.5
        side = min(self._ow, self._oh, round((self.w_spin.value() + self.h_spin.value()) * 0.5))
        side = max(self.w_spin.minimum(), self.h_spin.minimum(), side)
        self.w_spin.setValue(side)
        self.h_spin.setValue(side)
        self.x_spin.setValue(max(0, min(self._ow - side, round(cx - side * 0.5))))
        self.y_spin.setValue(max(0, min(self._oh - side, round(cy - side * 0.5))))

    def _swap(self):
        cx = self.x_spin.value() + self.w_spin.value() * 0.5
        cy = self.y_spin.value() + self.h_spin.value() * 0.5
        nw = max(self.w_spin.minimum(), min(self._ow, self.h_spin.value()))
        nh = max(self.h_spin.minimum(), min(self._oh, self.w_spin.value()))
        self.w_spin.setValue(nw)
        self.h_spin.setValue(nh)
        self.x_spin.setValue(max(0, min(self._ow - nw, round(cx - nw * 0.5))))
        self.y_spin.setValue(max(0, min(self._oh - nh, round(cy - nh * 0.5))))

    def roi(self):
        x0, y0 = self.x_spin.value(), self.y_spin.value()
        return (x0, y0, min(self._ow, x0 + self.w_spin.value()), min(self._oh, y0 + self.h_spin.value()))


def _smooth_path(points):
    """Build a quadratic Bézier midpoint-smoothed QPainterPath from >= 2 QPointF points."""
    path = QPainterPath(points[0])
    if len(points) == 2:
        path.lineTo(points[1])
        return path
    for i in range(1, len(points) - 1):
        mid = QPointF(
            (points[i].x() + points[i + 1].x()) * 0.5,
            (points[i].y() + points[i + 1].y()) * 0.5,
        )
        path.quadTo(points[i], mid)
    path.lineTo(points[-1])
    return path


def _paint_hint_stroke(painter, stroke, origin_x, origin_y, sx, sy, sr):
    """Render one color or smooth feathered eraser stroke onto an ARGB32 hint layer."""
    radius, r, g, b, pts = stroke
    if not pts:
        return
    is_eraser = int(r) < 0
    rad_w = max(3.5, float(radius) * sr)
    wpts = [QPointF(origin_x + px * sx, origin_y + py * sy) for px, py in pts]
    if is_eraser:
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
        # Soft two-ring feather makes erasing feel silky smooth with antialiased edges.
        passes = ((rad_w * 2.08, 125), (rad_w * 1.62, 255))
        if len(wpts) == 1:
            pt = wpts[0]
            painter.setPen(Qt.PenStyle.NoPen)
            for diam, alpha in passes:
                painter.setBrush(QColor(0, 0, 0, alpha))
                painter.drawEllipse(pt, diam * 0.5, diam * 0.5)
        else:
            path = _smooth_path(wpts)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for diam, alpha in passes:
                pen = QPen(QColor(0, 0, 0, alpha), diam, Qt.PenStyle.SolidLine,
                           Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.drawPath(path)
    else:
        painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
        col = QColor(int(r), int(g), int(b), 255)
        if len(wpts) == 1:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(col)
            painter.drawEllipse(wpts[0], rad_w, rad_w)
        else:
            path = _smooth_path(wpts)
            pen = QPen(col, rad_w * 2.0, Qt.PenStyle.SolidLine,
                       Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)


def _render_hints_layer(strokes, layer_w, layer_h, origin_x, origin_y, sx, sy, sr, with_outline=True):
    """Render all color + eraser strokes onto a premultiplied ARGB32 QImage with crisp dark rim."""
    img = QImage(layer_w, layer_h, QImage.Format.Format_ARGB32_Premultiplied)
    img.fill(0)
    if not strokes:
        return img
    p = QPainter(img)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    for stroke in strokes:
        _paint_hint_stroke(p, stroke, origin_x, origin_y, sx, sy, sr)
    p.end()
    if not with_outline:
        return img
    # Build a subtle 1px dark rim that follows erased curved cutouts smoothly.
    silhouette = img.copy()
    sp = QPainter(silhouette)
    sp.setCompositionMode(QPainter.CompositionMode.CompositionMode_SourceIn)
    sp.fillRect(silhouette.rect(), QColor(17, 19, 29, 175))
    sp.end()
    out = QImage(layer_w, layer_h, QImage.Format.Format_ARGB32_Premultiplied)
    out.fill(0)
    op = QPainter(out)
    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        op.drawImage(dx, dy, silhouette)
    op.drawImage(0, 0, img)
    op.end()
    return out


def _hints_have_visible_pixels(hints, source_size):
    """Return True if any non-erased hint pixels remain across the full image."""
    if not hints or not any(int(s[1]) >= 0 for s in hints):
        return False
    if not source_size or source_size[0] <= 0 or source_size[1] <= 0:
        return True
    ow, oh = int(source_size[0]), int(source_size[1])
    scale = min(1.0, 256.0 / float(max(ow, oh)))
    tw, th = max(16, round(ow * scale)), max(16, round(oh * scale))
    sx = tw / float(ow)
    sy = th / float(oh)
    probe = _render_hints_layer(hints, tw, th, 0.0, 0.0, sx, sy, 0.5 * (sx + sy), with_outline=False)
    buf = bytes(probe.constBits())
    # In ARGB32_Premultiplied on little-endian Windows, byte index 3 of each 4-byte pixel is alpha.
    return max(buf[3::4], default=0) >= 32


def count_color_hints(hints):
    """Count visible color strokes (excluding smooth eraser masks)."""
    return sum(1 for s in (hints or ()) if int(s[1]) >= 0)


class Comparison(QWidget):
    view_changed = Signal(float)
    roi_changed = Signal(object)
    roi_mode_changed = Signal(bool)
    roi_action = Signal(str)  # "enhance", "compare", "edit", "clear"
    hints_changed = Signal(object)
    hint_mode_changed = Signal(bool)
    hint_eraser_changed = Signal(bool)
    hint_color_picked = Signal(object)
    hint_radius_changed = Signal(int)

    def __init__(self):
        super().__init__()
        self.images = [None, None]
        self.signature = None
        self.full = [False, False]
        self.slot_rois = [None, None]
        self.base_signature = None
        self.base_image = None
        self.base_full = False
        self.labels = ("", "")
        self.side_by_side = False
        self.zoom = 1.0
        self.offset = QPointF()
        self.pan_at = None
        self._rclick_origin = None
        self._rclick_moved = False
        self.error = ""
        self.fraction = 0.5
        self.bounds = QRect()
        self.source_size = None
        self.roi = None
        self.roi_mode = False
        self.roi_editable = True
        self.show_roi_overlay = True
        self._roi_op = None  # None, "create", "move", "nw".."e"
        self._roi_before = None
        self._roi_live = None
        self._roi_anchor_src = None
        self._roi_drag_start_w = None
        self._roi_drag_bounds = None
        self._roi_hover = None
        self.hint_mode = False
        self.hint_eraser = False
        self.hint_color = QColor("#e8c458")
        self.hint_radius = 16
        self.color_hints = ()
        self._hint_undo_stack = []
        self.show_hints = True
        self._hint_active_pts = None
        self._hint_active_eraser = False
        self._hint_drag_bounds = None
        self._hint_cursor_pos = None
        self._hint_layer_cache = (None, None)
        self._hint_live_layer = None
        self._hint_live_meta = None
        self.setMinimumHeight(56)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.SplitHCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("Original and result comparison")
        self._update_tooltip()

    def _update_tooltip(self):
        if self.hint_mode:
            if self.hint_eraser:
                self.setToolTip(
                    "Eraser active: left-click/drag to erase color hints · "
                    "B switches to brush · Ctrl+scroll or [ ] resizes · Ctrl+Z undo · Esc exits."
                )
            else:
                self.setToolTip(
                    "Left-click/drag to paint color hints · E toggles eraser · Right-click a hint to delete it · "
                    "Alt+click picks color · Ctrl+scroll or [ ] resizes · Ctrl+Z undo · Esc exits."
                )
        elif self.roi_mode:
            self.setToolTip("Drag to draw ROI (Shift: square, Alt: from center, Esc: cancel).")
        elif self.roi is not None and self.roi_editable:
            self.setToolTip(
                "Drag inside ROI to move · Drag handles/edges to resize (Shift: keep ratio, Alt: from center) · "
                "Right-click for presets · Arrow keys nudge · Del clears."
            )
        elif self.side_by_side:
            self.setToolTip("Scroll to zoom both panes. Drag to pan. Double-click to fit. Right-click for ROI presets.")
        else:
            self.setToolTip("Scroll to zoom. Right-drag to pan. Right-click for ROI menu. Double-click to fit. Left-drag to compare.")

    def set_roi_editable(self, enabled):
        enabled = bool(enabled)
        if enabled == self.roi_editable:
            return
        self.roi_editable = enabled
        if not enabled:
            self._cancel_roi_drag()
            self._roi_hover = None
            self._cancel_hint_drag()
        self._update_idle_cursor()
        self._update_tooltip()
        self.update()

    def set_side_by_side(self, enabled):
        enabled = bool(enabled)
        if enabled == self.side_by_side:
            return
        self.side_by_side = enabled
        self._update_idle_cursor()
        self._update_tooltip()
        self.update()

    def set_source_size(self, size):
        self.source_size = tuple(size) if size else None

    def set_roi_mode(self, enabled):
        enabled = bool(enabled)
        if enabled == self.roi_mode:
            return
        if enabled and self.hint_mode:
            self.set_hint_mode(False)
        self.roi_mode = enabled
        if not enabled:
            self._cancel_roi_drag()
        self._update_idle_cursor()
        self._update_tooltip()
        self.roi_mode_changed.emit(self.roi_mode)
        self.update()

    def set_hint_mode(self, enabled):
        enabled = bool(enabled)
        if enabled == self.hint_mode:
            return
        if enabled and self.roi_mode:
            self.set_roi_mode(False)
        self.hint_mode = enabled
        self._roi_hover = None
        if not enabled:
            self._cancel_hint_drag()
            self._hint_cursor_pos = None
        self._update_idle_cursor()
        self._update_tooltip()
        self.hint_mode_changed.emit(self.hint_mode)
        self.update()

    def _cancel_hint_drag(self):
        self._hint_active_pts = None
        self._hint_active_eraser = False
        self._hint_drag_bounds = None
        self._hint_live_layer = None
        self._hint_live_meta = None

    def set_hint_eraser(self, enabled):
        enabled = bool(enabled)
        if enabled == self.hint_eraser:
            return
        self.hint_eraser = enabled
        self._cancel_hint_drag()
        self._update_tooltip()
        self.hint_eraser_changed.emit(self.hint_eraser)
        if self.hint_mode:
            self.update()

    def _push_hint_undo(self, snapshot):
        self._hint_undo_stack.append(snapshot)
        if len(self._hint_undo_stack) > 50:
            del self._hint_undo_stack[0]

    def can_undo_hints(self):
        return bool(self._hint_undo_stack) or bool(self.color_hints)

    def clear_hint_history(self):
        self._hint_undo_stack.clear()

    def set_hint_color(self, color):
        qc = QColor(color)
        if qc.isValid():
            self.hint_color = qc
            if self.hint_mode:
                self.update()

    def set_hint_radius(self, radius, emit=False):
        val = max(2, min(128, int(round(radius))))
        if val != self.hint_radius:
            self.hint_radius = val
            if emit:
                self.hint_radius_changed.emit(val)
            if self.hint_mode:
                self.update()

    def set_show_hints(self, visible):
        visible = bool(visible)
        if visible != self.show_hints:
            self.show_hints = visible
            self.update()

    def set_color_hints(self, hints, emit=False):
        norm = tuple(hints) if hints else ()
        if norm == self.color_hints:
            return
        self.color_hints = norm
        if emit:
            self.hints_changed.emit(self.color_hints)
        self.update()

    def undo_color_hint(self):
        if not self.roi_editable:
            return
        if self._hint_undo_stack:
            self.color_hints = self._hint_undo_stack.pop()
            self.hints_changed.emit(self.color_hints)
            self.update()
            return
        if not self.color_hints:
            return
        self.color_hints = self.color_hints[:-1]
        self.hints_changed.emit(self.color_hints)
        self.update()

    def clear_color_hints(self, emit=True, record_undo=False):
        had = bool(self.color_hints)
        if record_undo and had:
            self._push_hint_undo(self.color_hints)
        elif not emit:
            self._hint_undo_stack.clear()
        self.color_hints = ()
        self._cancel_hint_drag()
        self._hint_layer_cache = (None, None)
        if emit and had:
            self.hints_changed.emit(())
        self.update()

    def _remove_hint_at(self, src_pt, bounds):
        if not self.color_hints or src_pt is None:
            return False
        size = self._effective_source_size()
        px_per_w = (size[0] / float(max(1, bounds.width()))) if size else 1.0
        extra = max(4.0, 7.0 * px_per_w)
        tx, ty = src_pt
        for idx in range(len(self.color_hints) - 1, -1, -1):
            radius, r_ch, _, _, pts = self.color_hints[idx]
            if int(r_ch) < 0:
                continue
            tol2 = (float(radius) + extra) ** 2
            for px, py in pts:
                if (tx - px) ** 2 + (ty - py) ** 2 <= tol2:
                    self._push_hint_undo(self.color_hints)
                    remaining = self.color_hints[:idx] + self.color_hints[idx + 1:]
                    if not _hints_have_visible_pixels(remaining, size):
                        remaining = ()
                    self.color_hints = remaining
                    self._hint_layer_cache = (None, None)
                    self.hints_changed.emit(self.color_hints)
                    self.update()
                    return True
        return False

    def _pick_color_at(self, pos):
        bounds, pane = self._roi_target_bounds(pos)
        if bounds.width() <= 0 or bounds.height() <= 0:
            return
        slot = 0
        if self.images[1] is not None:
            if self.side_by_side:
                slot = 1 if pos.x() >= self._pane_rects()[1].x() else 0
            else:
                sx = self._split_line_x(bounds)
                if sx is not None and pos.x() >= sx:
                    slot = 1
        pix = self.images[slot]
        if pix is None:
            return
        roi = self.slot_rois[slot]
        if roi is not None:
            rrect = self._source_roi_to_widget_rect(roi, bounds)
            if rrect.contains(pos) and rrect.width() > 0 and rrect.height() > 0:
                u = (pos.x() - rrect.x()) / rrect.width()
                v = (pos.y() - rrect.y()) / rrect.height()
            else:
                pix = self._resolved_base_pixmap()
                if pix is None:
                    return
                u = (pos.x() - bounds.x()) / float(bounds.width())
                v = (pos.y() - bounds.y()) / float(bounds.height())
        else:
            u = (pos.x() - bounds.x()) / float(bounds.width())
            v = (pos.y() - bounds.y()) / float(bounds.height())
        ix = max(0, min(pix.width() - 1, int(u * pix.width())))
        iy = max(0, min(pix.height() - 1, int(v * pix.height())))
        col = pix.toImage().pixelColor(ix, iy)
        if col.isValid():
            self.hint_color = QColor(col.red(), col.green(), col.blue())
            self.hint_color_picked.emit(self.hint_color)
            self.update()

    def set_roi(self, roi, emit=False):
        norm = self._clamp_roi(roi) if roi is not None else None
        if norm == self.roi:
            return
        self.roi = norm
        self._update_tooltip()
        if emit:
            self.roi_changed.emit(self.roi)
        self.update()

    def clear_roi(self, emit=True):
        had = self.roi is not None
        self.roi = None
        self._roi_hover = None
        self._cancel_roi_drag()
        if self.roi_mode:
            self.set_roi_mode(False)
        self._update_tooltip()
        self._update_idle_cursor()
        if emit and had:
            self.roi_changed.emit(None)
        self.update()

    def set_show_roi_overlay(self, visible):
        visible = bool(visible)
        if visible != self.show_roi_overlay:
            self.show_roi_overlay = visible
            self.update()

    def _min_roi_dims(self, ow, oh):
        return min(8, max(2, ow // 4)), min(8, max(2, oh // 4))

    def _clamp_roi(self, roi):
        if roi is None:
            return None
        x0, y0, x1, y1 = (int(round(v)) for v in roi)
        size = self._effective_source_size()
        if not size:
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        ow, oh = size
        min_w, min_h = self._min_roi_dims(ow, oh)
        x0, x1 = min(x0, x1), max(x0, x1)
        y0, y1 = min(y0, y1), max(y0, y1)
        rw = max(min_w, min(ow, x1 - x0))
        rh = max(min_h, min(oh, y1 - y0))
        x0 = max(0, min(ow - rw, x0))
        y0 = max(0, min(oh - rh, y0))
        return (x0, y0, x0 + rw, y0 + rh)

    def nudge_roi(self, dx, dy):
        if self.roi is None or not self.roi_editable:
            return
        size = self._effective_source_size()
        if not size:
            return
        ow, oh = size
        x0, y0, x1, y1 = self.roi
        rw, rh = x1 - x0, y1 - y0
        nx0 = max(0, min(ow - rw, x0 + int(dx)))
        ny0 = max(0, min(oh - rh, y0 + int(dy)))
        self.set_roi((nx0, ny0, nx0 + rw, ny0 + rh), emit=True)

    def center_roi(self):
        if self.roi is None or not self.roi_editable:
            return
        size = self._effective_source_size()
        if not size:
            return
        ow, oh = size
        x0, y0, x1, y1 = self.roi
        rw, rh = x1 - x0, y1 - y0
        nx0 = max(0, (ow - rw) // 2)
        ny0 = max(0, (oh - rh) // 2)
        self.set_roi((nx0, ny0, nx0 + rw, ny0 + rh), emit=True)

    def swap_roi_aspect(self):
        if self.roi is None or not self.roi_editable:
            return
        x0, y0, x1, y1 = self.roi
        cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        self.apply_roi_size(y1 - y0, x1 - x0, center=(cx, cy))

    def apply_roi_size(self, w, h, center=None):
        if not self.roi_editable:
            return
        size = self._effective_source_size()
        if not size:
            return
        ow, oh = size
        min_w, min_h = self._min_roi_dims(ow, oh)
        rw = max(min_w, min(ow, int(round(w))))
        rh = max(min_h, min(oh, int(round(h))))
        if center is not None:
            cx, cy = float(center[0]), float(center[1])
        elif self.roi is not None:
            cx = (self.roi[0] + self.roi[2]) * 0.5
            cy = (self.roi[1] + self.roi[3]) * 0.5
        else:
            cx, cy = ow * 0.5, oh * 0.5
        nx0 = max(0, min(ow - rw, round(cx - rw * 0.5)))
        ny0 = max(0, min(oh - rh, round(cy - rh * 0.5)))
        if self.roi_mode:
            self.set_roi_mode(False)
        self.set_roi((nx0, ny0, nx0 + rw, ny0 + rh), emit=True)

    def apply_roi_aspect(self, ratio_w, ratio_h):
        if not self.roi_editable:
            return
        size = self._effective_source_size()
        if not size:
            return
        ow, oh = size
        ratio = float(ratio_w) / max(1e-6, float(ratio_h))
        if self.roi is not None:
            x0, y0, x1, y1 = self.roi
            cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
            area = max(64.0, float((x1 - x0) * (y1 - y0)))
            rw = (area * ratio) ** 0.5
            rh = rw / ratio
        else:
            cx, cy = ow * 0.5, oh * 0.5
            rw = ow * 0.55
            rh = rw / ratio
        if rw > ow:
            rw = float(ow)
            rh = rw / ratio
        if rh > oh:
            rh = float(oh)
            rw = rh * ratio
        self.apply_roi_size(rw, rh, center=(cx, cy))

    def apply_roi_fraction(self, frac, center=None):
        size = self._effective_source_size()
        if not size:
            return
        frac = max(0.05, min(1.0, float(frac)))
        self.apply_roi_size(size[0] * frac, size[1] * frac, center=center)

    def reset_zoom(self):
        changed = self.zoom != 1.0 or not self.offset.isNull()
        self.zoom = 1.0
        self.offset = QPointF()
        self._update_idle_cursor()
        if changed:
            self.view_changed.emit(self.zoom)
            self.update()

    def zoom_to_roi(self, margin=0.14):
        """Zoom and center the preview directly onto the active ROI with comfortable breathing room."""
        roi = self.roi or self.slot_rois[1] or self.slot_rois[0]
        ref = self._reference_pixmap()
        size = self._effective_source_size()
        if not roi or ref is None or not size:
            return
        pane = self._pane_rects()[0] if (self.side_by_side and self.images[1] is not None) else self.rect()
        if pane.width() < 20 or pane.height() < 20:
            return
        fit = ref.size().scaled(pane.size(), Qt.AspectRatioMode.KeepAspectRatio)
        ow, oh = float(size[0]), float(size[1])
        x0, y0, x1, y1 = roi
        rw1 = max(1.0, fit.width() * (x1 - x0) / ow)
        rh1 = max(1.0, fit.height() * (y1 - y0) / oh)
        usable = max(0.2, 1.0 - 2.0 * margin)
        target = min((pane.width() * usable) / rw1, (pane.height() * usable) / rh1)
        self.zoom = max(1.0, min(32.0, target))
        nx = ((x0 + x1) * 0.5) / ow - 0.5
        ny = ((y0 + y1) * 0.5) / oh - 0.5
        self.offset = QPointF(-nx * fit.width() * self.zoom, -ny * fit.height() * self.zoom)
        if self.zoom > 1.0:
            for i, image in enumerate(self.images):
                if image is not None and not self.full[i]:
                    self.load(i, True)
            self._ensure_base_loaded(True)
        self._update_idle_cursor()
        self.view_changed.emit(self.zoom)
        self.update()

    def _resolved_base_pixmap(self):
        """Return full-frame base pixmap used behind in-context ROI results."""
        if self.base_signature is not None and self.signature is not None:
            for i in (0, 1):
                if (self.slot_rois[i] is None
                        and self.signature[i] == self.base_signature
                        and self.images[i] is not None):
                    return self.images[i]
        if self.base_image is not None:
            return self.base_image
        for i in (0, 1):
            if self.slot_rois[i] is None and self.images[i] is not None:
                return self.images[i]
        return None

    def _reference_pixmap(self):
        if any(self.slot_rois):
            base = self._resolved_base_pixmap()
            if base is not None:
                return base
        return self.images[0] if self.images[0] is not None else self.images[1]

    def _effective_source_size(self):
        if self.source_size and self.source_size[0] > 0 and self.source_size[1] > 0:
            return self.source_size
        ref = self._reference_pixmap()
        if ref is not None and ref.width() > 0 and ref.height() > 0:
            return (ref.width(), ref.height())
        return None

    def _widget_pt_to_source(self, pt, bounds):
        size = self._effective_source_size()
        if not size or bounds.width() <= 0 or bounds.height() <= 0:
            return None
        ow, oh = size
        sx = (pt.x() - bounds.x()) / float(bounds.width()) * ow
        sy = (pt.y() - bounds.y()) / float(bounds.height()) * oh
        return (max(0.0, min(float(ow), sx)), max(0.0, min(float(oh), sy)))

    def _source_roi_to_widget_rect(self, roi, bounds):
        size = self._effective_source_size()
        if not size or not roi or bounds.width() <= 0 or bounds.height() <= 0:
            return QRectF()
        ow, oh = size
        x0, y0, x1, y1 = roi
        rx0 = bounds.x() + (x0 / float(ow)) * bounds.width()
        ry0 = bounds.y() + (y0 / float(oh)) * bounds.height()
        rx1 = bounds.x() + (x1 / float(ow)) * bounds.width()
        ry1 = bounds.y() + (y1 / float(oh)) * bounds.height()
        return QRectF(rx0, ry0, max(1.0, rx1 - rx0), max(1.0, ry1 - ry0))

    def _split_line_x(self, bounds):
        visible = bounds.intersected(self.rect())
        if visible.width() <= 1:
            return None
        return visible.left() + round(self.fraction * (visible.width() - 1))

    def _hit_test_roi(self, pos, bounds, pane):
        """Return handle name ('nw'..'e'), 'move', or None for `pos` in widget coordinates."""
        if not self.roi_editable or self.roi is None or bounds.width() <= 0 or bounds.height() <= 0:
            return None
        rect = self._source_roi_to_widget_rect(self.roi, bounds)
        if rect.isEmpty():
            return None
        px, py = pos.x(), pos.y()
        hit_r = 8.5
        show_edges = rect.width() >= 28.0 and rect.height() >= 28.0
        for name, pt in _roi_handles(rect, include_edges=show_edges):
            if abs(px - pt.x()) <= hit_r and abs(py - pt.y()) <= hit_r:
                return name
        # Keep the vertical split divider easy to grab even when it passes through the ROI.
        if not self.roi_mode and not self.side_by_side and self.images[1] is not None:
            sx = self._split_line_x(bounds)
            if sx is not None and abs(px - sx) <= 9.0:
                return None
        # Allow resizing by dragging anywhere along the four borders.
        edge_tol = 5.0
        in_x = (rect.left() - edge_tol) <= px <= (rect.right() + edge_tol)
        in_y = (rect.top() - edge_tol) <= py <= (rect.bottom() + edge_tol)
        if in_x and abs(py - rect.top()) <= edge_tol:
            return "n"
        if in_x and abs(py - rect.bottom()) <= edge_tol:
            return "s"
        if in_y and abs(px - rect.left()) <= edge_tol:
            return "w"
        if in_y and abs(px - rect.right()) <= edge_tol:
            return "e"
        if rect.contains(pos) and pane.contains(round(px), round(py)):
            return "move"
        return None

    def _compute_drag_roi(self, cur_src, modifiers):
        size = self._effective_source_size()
        if not size or self._roi_op is None or cur_src is None:
            return None
        ow, oh = size
        min_w, min_h = self._min_roi_dims(ow, oh)
        cx_s, cy_s = cur_src
        keep_ratio = bool(modifiers & Qt.KeyboardModifier.ShiftModifier)
        from_center = bool(modifiers & Qt.KeyboardModifier.AltModifier)
        op = self._roi_op

        if op == "create":
            ax, ay = self._roi_anchor_src
            dx, dy = cx_s - ax, cy_s - ay
            if keep_ratio:
                side = max(abs(dx), abs(dy))
                dx = side if dx >= 0 else -side
                dy = side if dy >= 0 else -side
            if from_center:
                hx, hy = abs(dx), abs(dy)
                if keep_ratio:
                    hside = min(hx, ax, ow - ax, ay, oh - ay)
                    x0, x1 = ax - hside, ax + hside
                    y0, y1 = ay - hside, ay + hside
                else:
                    hx = min(hx, ax, ow - ax)
                    hy = min(hy, ay, oh - ay)
                    x0, x1 = ax - hx, ax + hx
                    y0, y1 = ay - hy, ay + hy
            else:
                x1_t = max(0.0, min(float(ow), ax + dx))
                y1_t = max(0.0, min(float(oh), ay + dy))
                if keep_ratio:
                    side = min(abs(x1_t - ax), abs(y1_t - ay))
                    x1_t = ax + (side if dx >= 0 else -side)
                    y1_t = ay + (side if dy >= 0 else -side)
                x0, x1 = min(ax, x1_t), max(ax, x1_t)
                y0, y1 = min(ay, y1_t), max(ay, y1_t)
            ix0, iy0, ix1, iy1 = round(x0), round(y0), round(x1), round(y1)
            ix0, ix1 = max(0, min(ow, ix0)), max(0, min(ow, ix1))
            iy0, iy1 = max(0, min(oh, iy0)), max(0, min(oh, iy1))
            if (ix1 - ix0) < min_w or (iy1 - iy0) < min_h:
                return None
            return (ix0, iy0, ix1, iy1)

        sx0, sy0, sx1, sy1 = self._roi_before
        if op == "move":
            ax, ay = self._roi_anchor_src
            rw, rh = sx1 - sx0, sy1 - sy0
            nx0 = max(0, min(ow - rw, round(sx0 + (cx_s - ax))))
            ny0 = max(0, min(oh - rh, round(sy0 + (cy_s - ay))))
            return (nx0, ny0, nx0 + rw, ny0 + rh)

        # Edge / corner resize
        x0, y0, x1, y1 = float(sx0), float(sy0), float(sx1), float(sy1)
        mid_x = (sx0 + sx1) * 0.5
        mid_y = (sy0 + sy1) * 0.5
        aspect = (sx1 - sx0) / float(max(1, sy1 - sy0))

        if from_center:
            if "w" in op:
                hx = max(min_w * 0.5, min(mid_x, ow - mid_x, mid_x - cx_s))
                x0, x1 = mid_x - hx, mid_x + hx
            elif "e" in op:
                hx = max(min_w * 0.5, min(mid_x, ow - mid_x, cx_s - mid_x))
                x0, x1 = mid_x - hx, mid_x + hx
            if "n" in op:
                hy = max(min_h * 0.5, min(mid_y, oh - mid_y, mid_y - cy_s))
                y0, y1 = mid_y - hy, mid_y + hy
            elif "s" in op:
                hy = max(min_h * 0.5, min(mid_y, oh - mid_y, cy_s - mid_y))
                y0, y1 = mid_y - hy, mid_y + hy
            if keep_ratio and len(op) == 2:
                rw, rh = x1 - x0, y1 - y0
                if rw / max(1e-6, rh) > aspect:
                    rw = rh * aspect
                else:
                    rh = rw / aspect
                max_w = 2.0 * min(mid_x, ow - mid_x)
                max_h = 2.0 * min(mid_y, oh - mid_y)
                scale = min(1.0, max_w / max(1.0, rw), max_h / max(1.0, rh))
                rw, rh = max(float(min_w), rw * scale), max(float(min_h), rh * scale)
                x0, x1 = mid_x - rw * 0.5, mid_x + rw * 0.5
                y0, y1 = mid_y - rh * 0.5, mid_y + rh * 0.5
        else:
            if "w" in op:
                x0 = max(0.0, min(x1 - min_w, cx_s))
            elif "e" in op:
                x1 = min(float(ow), max(x0 + min_w, cx_s))
            if "n" in op:
                y0 = max(0.0, min(y1 - min_h, cy_s))
            elif "s" in op:
                y1 = min(float(oh), max(y0 + min_h, cy_s))
            if keep_ratio and len(op) == 2:
                ax_c = x1 if "w" in op else x0
                ay_c = y1 if "n" in op else y0
                rw, rh = x1 - x0, y1 - y0
                if rw / max(1e-6, rh) > aspect:
                    rh = rw / aspect
                else:
                    rw = rh * aspect
                max_w = ax_c if "w" in op else (ow - ax_c)
                max_h = ay_c if "n" in op else (oh - ay_c)
                fit = min(1.0, max_w / max(1.0, rw), max_h / max(1.0, rh))
                rw = max(float(min_w), rw * fit)
                rh = max(float(min_h), rh * fit)
                x0, x1 = (ax_c - rw, ax_c) if "w" in op else (ax_c, ax_c + rw)
                y0, y1 = (ay_c - rh, ay_c) if "n" in op else (ay_c, ay_c + rh)

        return self._clamp_roi((x0, y0, x1, y1))

    def _cancel_roi_drag(self):
        self._roi_op = None
        self._roi_before = None
        self._roi_live = None
        self._roi_anchor_src = None
        self._roi_drag_start_w = None
        self._roi_drag_bounds = None

    def _update_idle_cursor(self):
        if self.hint_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
            return
        if self._roi_op is not None:
            if self._roi_op == "create":
                self.setCursor(Qt.CursorShape.CrossCursor)
            else:
                self.setCursor(_HANDLE_CURSORS.get(self._roi_op, Qt.CursorShape.ArrowCursor))
            return
        if self._roi_hover is not None:
            self.setCursor(_HANDLE_CURSORS[self._roi_hover])
            return
        if self.roi_mode:
            self.setCursor(Qt.CursorShape.CrossCursor)
        elif self.side_by_side:
            self.setCursor(Qt.CursorShape.OpenHandCursor if self.zoom > 1 else Qt.CursorShape.ArrowCursor)
        else:
            self.setCursor(Qt.CursorShape.SplitHCursor)

    def _load_path(self, path, full):
        proxy = path.with_suffix(path.suffix + ".preview.png")
        if proxy.is_file():
            path = proxy
        return preview_image(path, full)

    def _ensure_base_loaded(self, full):
        if self.base_signature is None or not any(self.slot_rois):
            self.base_image = None
            self.base_full = False
            return
        if self.signature is not None:
            for i in (0, 1):
                if (self.slot_rois[i] is None
                        and self.signature[i] == self.base_signature
                        and self.images[i] is not None):
                    self.base_image = None
                    self.base_full = False
                    return
        if self.base_image is not None and (not full or self.base_full):
            return
        try:
            self.base_image = self._load_path(self.base_signature[0], full)
            self.base_full = full
        except (OSError, ValueError, Image.DecompressionBombError):
            self.base_image = None
            self.base_full = False

    def _maybe_center_split_on_roi(self, roi):
        size = self._effective_source_size()
        if not roi or not size or size[0] <= 0:
            return
        ow = float(size[0])
        u0 = roi[0] / ow
        u1 = roi[2] / ow
        if not (u0 < self.fraction < u1):
            self.fraction = max(0.05, min(0.95, 0.5 * (u0 + u1)))

    def set_files(self, *paths, reset_view=None, labels=None, source_size=None,
                  show_roi=None, slot_rois=None, base_path=None):
        if source_size is not None:
            self.source_size = tuple(source_size)
        if show_roi is not None:
            self.show_roi_overlay = bool(show_roi)
        new_slot_rois = (
            [tuple(int(v) for v in r) if r is not None else None for r in slot_rois]
            if slot_rois is not None else [None, None]
        )
        while len(new_slot_rois) < 2:
            new_slot_rois.append(None)
        signature = [_file_signature(p) for p in paths]
        new_base_sig = _file_signature(base_path) if any(new_slot_rois) else None
        new_labels = tuple(labels) if labels is not None else self.labels
        files_changed = signature != self.signature
        labels_changed = new_labels != self.labels
        rois_changed = new_slot_rois != self.slot_rois
        base_changed = new_base_sig != self.base_signature
        if not files_changed and not labels_changed and not rois_changed and not base_changed:
            if show_roi is not None:
                self.update()
            return
        had_slot_roi = any(self.slot_rois)
        prev_slot_rois = list(self.slot_rois)
        self.labels = new_labels
        self.slot_rois = new_slot_rois
        if base_changed:
            self.base_signature = new_base_sig
            self.base_image = None
            self.base_full = False
        zoom_reset = False
        if files_changed:
            previous = self.signature or [None, None]
            should_reset = (signature[0] != previous[0]) if reset_view is None else bool(reset_view)
            if should_reset:
                if self.zoom != 1.0:
                    zoom_reset = True
                self.zoom = 1.0
                self.offset = QPointF()
                self._hint_undo_stack.clear()
                self._update_idle_cursor()
            self.signature = signature
            self.error = ""
            for i, path in enumerate(paths):
                if previous[i] == signature[i] and self.images[i] is not None:
                    continue
                self.images[i] = None
                self.full[i] = False
                if path:
                    self.load(i, self.zoom > 1)
        self._ensure_base_loaded(self.zoom > 1)
        active_roi = self.slot_rois[1] or self.slot_rois[0]
        if active_roi is not None and (not had_slot_roi or new_slot_rois != prev_slot_rois):
            self._maybe_center_split_on_roi(active_roi)
        if zoom_reset:
            self.view_changed.emit(self.zoom)
        self.update()

    def load(self, i, full):
        path = self.signature[i][0]
        try:
            self.images[i] = self._load_path(path, full)
            self.full[i] = full
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            self.error = f"{path.name}: {exc}"

    def _pane_rects(self):
        mid = self.width() // 2
        return (QRect(0, 0, max(1, mid - 1), self.height()),
                QRect(mid + 1, 0, max(1, self.width() - mid - 1), self.height()))

    def _image_rect_for(self, pane):
        ref = self._reference_pixmap()
        fit = ref.size().scaled(pane.size(), Qt.AspectRatioMode.KeepAspectRatio)
        w, h = max(1, round(fit.width() * self.zoom)), max(1, round(fit.height() * self.zoom))
        limit_x, limit_y = max(0.0, (w - pane.width()) / 2.0), max(0.0, (h - pane.height()) / 2.0)
        self.offset = QPointF(max(-limit_x, min(limit_x, self.offset.x())),
                              max(-limit_y, min(limit_y, self.offset.y())))
        return QRect(round(pane.x() + (pane.width() - w) / 2.0 + self.offset.x()),
                     round(pane.y() + (pane.height() - h) / 2.0 + self.offset.y()), w, h)

    def image_rect(self):
        return self._image_rect_for(self.rect())

    def wheelEvent(self, event):
        if self.images[0] is None:
            return
        steps = event.pixelDelta().y() / 100 if event.pixelDelta().y() else event.angleDelta().y() / 120
        if self.hint_mode and (event.modifiers() & Qt.KeyboardModifier.ControlModifier):
            delta = 2 if steps > 0 else (-2 if steps < 0 else 0)
            if abs(self.hint_radius) >= 24:
                delta *= 2
            if delta:
                self.set_hint_radius(self.hint_radius + delta, emit=True)
            event.accept()
            return
        old = self.zoom
        self.zoom = max(1.0, min(32.0, old * 1.25 ** max(-16, min(16, steps))))
        if self.zoom != old:
            pane = self.rect()
            if self.side_by_side and self.images[1] is not None:
                left_p, right_p = self._pane_rects()
                pane = right_p if event.position().x() >= right_p.x() else left_p
            center = QPointF(pane.x() + pane.width() / 2.0, pane.y() + pane.height() / 2.0)
            anchor = event.position() - center
            self.offset = anchor + (self.offset - anchor) * (self.zoom / old)
            if self.zoom > 1:
                for i, image in enumerate(self.images):
                    if image is not None and not self.full[i]:
                        self.load(i, True)
                self._ensure_base_loaded(True)
            self._update_idle_cursor()
            self.view_changed.emit(self.zoom)
            self.update()
        event.accept()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and not self.roi_mode and not self.hint_mode:
            # Double-clicking a ROI handle doesn't accidentally reset zoom; double-clicking elsewhere fits.
            bounds, pane = self._roi_target_bounds(event.position())
            hit = self._hit_test_roi(event.position(), bounds, pane)
            if hit in _HANDLE_CURSORS and hit != "move":
                return
            self.reset_zoom()

    def _draw_slot(self, painter, i, bounds, clip_rect):
        pixmap = self.images[i]
        if pixmap is None:
            return
        roi = self.slot_rois[i]
        other_roi = self.slot_rois[1 - i]
        reveal_full = (self._roi_op is not None or self.roi_mode)
        if roi is None:
            if other_roi is not None and not reveal_full:
                # Keep the comparison cropped cleanly to the ROI at its real position & scale.
                roi_rect = self._source_roi_to_widget_rect(other_roi, bounds)
                patch_clip = roi_rect.intersected(QRectF(clip_rect))
                if not patch_clip.isEmpty():
                    _draw_visible_pixmap(painter, pixmap, bounds, patch_clip)
                return
            _draw_visible_pixmap(painter, pixmap, bounds, clip_rect)
            return
        if reveal_full:
            base = self._resolved_base_pixmap()
            if base is not None:
                _draw_visible_pixmap(painter, base, bounds, clip_rect)
        roi_rect = self._source_roi_to_widget_rect(roi, bounds)
        patch_clip = roi_rect.intersected(QRectF(clip_rect))
        if patch_clip.isEmpty():
            return
        painter.fillRect(patch_clip, QColor("#141622"))
        _draw_visible_pixmap(painter, pixmap, roi_rect, patch_clip)

    def _draw_roi_overlay(self, painter, bounds, clip_rect):
        visible = bounds.intersected(clip_rect)
        if visible.isEmpty():
            return
        if self._roi_op is not None and self._roi_live is not None:
            rx0, ry0, rx1, ry1 = self._roi_live
            rect = self._source_roi_to_widget_rect(self._roi_live, bounds)
            clipped_roi = rect.intersected(QRectF(visible))
            if clipped_roi.isEmpty():
                return
            painter.save()
            painter.setClipRect(visible)
            outer = QPainterPath()
            outer.addRect(QRectF(visible))
            hole = QPainterPath()
            hole.addRect(clipped_roi)
            painter.fillPath(outer.subtracted(hole), QColor(8, 10, 18, 110))
            painter.setPen(QPen(QColor("#b6a5ff"), 1.6, Qt.PenStyle.SolidLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(rect)
            painter.restore()
            _draw_roi_handles(painter, rect, hovered=self._roi_op if self._roi_op != "create" else None)
            _draw_roi_tag(painter, rect, visible, f"{rx1 - rx0}×{ry1 - ry0} px · ({rx0}, {ry0})")
            return

        result_rois = []
        for r in self.slot_rois:
            if r is not None and r not in result_rois:
                result_rois.append(r)
        if result_rois:
            painter.save()
            painter.setClipRect(clip_rect)
            # Subtle ghost frame showing full original image bounds when outside is cropped away.
            if not self.roi_mode:
                painter.setPen(QPen(QColor(55, 60, 84, 130), 1.0))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawRect(QRectF(bounds).adjusted(0.5, 0.5, -0.5, -0.5))
            painter.setClipRect(visible)
            painter.setPen(QPen(QColor(182, 165, 255, 200), 1.25, Qt.PenStyle.DashLine))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            for r in result_rois:
                rect = self._source_roi_to_widget_rect(r, bounds)
                if not rect.intersected(QRectF(visible)).isEmpty():
                    painter.drawRect(rect)
            painter.restore()
            active = self.roi if self.roi is not None else result_rois[-1]
            arect = self._source_roi_to_widget_rect(active, bounds)
            if not arect.intersected(QRectF(visible)).isEmpty():
                if self.roi is not None and self.roi_editable:
                    painter.save()
                    painter.setClipRect(clip_rect)
                    _draw_roi_handles(painter, arect, hovered=self._roi_hover)
                    painter.restore()
                _draw_roi_tag(painter, arect, visible, f"ROI {active[2] - active[0]}×{active[3] - active[1]}")
            return

        if self.roi is None or not self.show_roi_overlay:
            return
        rect = self._source_roi_to_widget_rect(self.roi, bounds)
        clipped_roi = rect.intersected(QRectF(visible))
        if clipped_roi.isEmpty():
            return
        painter.save()
        painter.setClipRect(visible)
        outer = QPainterPath()
        outer.addRect(QRectF(visible))
        hole = QPainterPath()
        hole.addRect(clipped_roi)
        painter.fillPath(outer.subtracted(hole), QColor(8, 10, 18, 85))
        painter.setPen(QPen(QColor("#b6a5ff"), 1.5, Qt.PenStyle.DashLine))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(rect)
        painter.restore()
        if self.roi_editable:
            painter.save()
            painter.setClipRect(clip_rect)
            _draw_roi_handles(painter, rect, hovered=self._roi_hover)
            painter.restore()
        _draw_roi_tag(painter, rect, visible, f"ROI {self.roi[2] - self.roi[0]}×{self.roi[3] - self.roi[1]}")

    def _init_live_hint_layer(self, bounds, pane):
        """Prepare an incremental offscreen ARGB32 buffer for butter-smooth O(1) brush/eraser drags."""
        size = self._effective_source_size()
        visible = bounds.intersected(pane)
        if not size or visible.isEmpty() or bounds.width() <= 0 or bounds.height() <= 0:
            self._hint_live_layer = None
            self._hint_live_meta = None
            return
        ow, oh = float(size[0]), float(size[1])
        sx = bounds.width() / ow
        sy = bounds.height() / oh
        sr = 0.5 * (sx + sy)
        ox = float(bounds.x() - visible.x())
        oy = float(bounds.y() - visible.y())
        img = _render_hints_layer(
            self.color_hints, visible.width(), visible.height(), ox, oy, sx, sy, sr,
            with_outline=False,
        )
        self._hint_live_layer = img
        self._hint_live_meta = (QRect(visible), ox, oy, sx, sy, sr)

    def _stamp_live_hint(self, pts_slice):
        if self._hint_live_layer is None or self._hint_live_meta is None or not pts_slice:
            return
        _, ox, oy, sx, sy, sr = self._hint_live_meta
        if self._hint_active_eraser:
            stroke = (self.hint_radius, -1, -1, -1, pts_slice)
        else:
            c = self.hint_color
            stroke = (self.hint_radius, c.red(), c.green(), c.blue(), pts_slice)
        p = QPainter(self._hint_live_layer)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        _paint_hint_stroke(p, stroke, ox, oy, sx, sy, sr)
        p.end()

    def _draw_hints_overlay(self, painter, bounds, clip_rect):
        """Render color hint strokes/eraser cutouts (cached + incremental) and brush cursor."""
        size = self._effective_source_size()
        if not size or bounds.width() <= 0 or bounds.height() <= 0:
            return
        visible = bounds.intersected(clip_rect)
        if visible.isEmpty():
            return
        has_result = self.images[1] is not None
        draw_strokes = self.show_hints and (self.hint_mode or not has_result)
        ow, oh = float(size[0]), float(size[1])
        sx = bounds.width() / ow
        sy = bounds.height() / oh
        sr = 0.5 * (sx + sy)
        opacity = 0.84 if self.hint_mode else 0.65

        if self._hint_active_pts is not None and draw_strokes:
            if (self._hint_live_layer is not None and self._hint_live_meta is not None
                    and self._hint_live_meta[0] == visible):
                painter.save()
                painter.setOpacity(opacity)
                painter.drawImage(visible.topLeft(), self._hint_live_layer)
                painter.restore()
            else:
                # Side-by-side mirror pane renders cleanly from the live stroke list.
                ox = float(bounds.x() - visible.x())
                oy = float(bounds.y() - visible.y())
                if self._hint_active_eraser:
                    live = (self.hint_radius, -1, -1, -1, tuple(self._hint_active_pts))
                else:
                    c = self.hint_color
                    live = (self.hint_radius, c.red(), c.green(), c.blue(), tuple(self._hint_active_pts))
                img = _render_hints_layer(
                    (*self.color_hints, live), visible.width(), visible.height(),
                    ox, oy, sx, sy, sr, with_outline=False,
                )
                painter.save()
                painter.setOpacity(opacity)
                painter.drawImage(visible.topLeft(), img)
                painter.restore()
        elif draw_strokes and self.color_hints:
            ox = float(bounds.x() - visible.x())
            oy = float(bounds.y() - visible.y())
            ckey = (
                self.color_hints,
                visible.width(), visible.height(),
                round(ox, 2), round(oy, 2),
                round(sx, 5), round(sy, 5),
            )
            if self._hint_layer_cache[0] != ckey or self._hint_layer_cache[1] is None:
                rendered = _render_hints_layer(
                    self.color_hints, visible.width(), visible.height(),
                    ox, oy, sx, sy, sr, with_outline=True,
                )
                self._hint_layer_cache = (ckey, rendered)
            painter.save()
            painter.setOpacity(opacity)
            painter.drawImage(visible.topLeft(), self._hint_layer_cache[1])
            painter.restore()

        if self.hint_mode and self.roi_editable and self._hint_cursor_pos is not None:
            cp = self._hint_cursor_pos
            if QRectF(visible).contains(cp):
                rad_w = max(4.2, float(self.hint_radius) * sr)
                painter.save()
                painter.setClipRect(clip_rect)
                painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
                if self.hint_eraser:
                    painter.setBrush(QColor(255, 138, 163, 45))
                    painter.setPen(QPen(QColor(17, 19, 29, 230), 2.8))
                    painter.drawEllipse(cp, rad_w, rad_w)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor("#ff9cb0"), 1.4, Qt.PenStyle.DashLine))
                    painter.drawEllipse(cp, rad_w, rad_w)
                    arm = min(4.5, max(2.0, rad_w * 0.3))
                    painter.setPen(QPen(QColor("#ff9cb0"), 1.3))
                    painter.drawLine(QPointF(cp.x() - arm, cp.y() - arm), QPointF(cp.x() + arm, cp.y() + arm))
                    painter.drawLine(QPointF(cp.x() - arm, cp.y() + arm), QPointF(cp.x() + arm, cp.y() - arm))
                else:
                    fc = QColor(self.hint_color)
                    fc.setAlpha(95)
                    painter.setBrush(fc)
                    painter.setPen(QPen(QColor(17, 19, 29, 230), 2.6))
                    painter.drawEllipse(cp, rad_w, rad_w)
                    painter.setBrush(Qt.BrushStyle.NoBrush)
                    painter.setPen(QPen(QColor(255, 255, 255, 235), 1.2))
                    painter.drawEllipse(cp, rad_w, rad_w)
                painter.restore()

    def paintEvent(self, event):
        painter = QPainter(self)
        bg = QColor("#141622")
        painter.fillRect(self.rect(), bg)
        painter.setPen(QColor("#eef0fa"))
        left_img, right_img = self.images
        if self.error or left_img is None:
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self.error or "Select an image")
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        if self.side_by_side and right_img is not None:
            left_p, right_p = self._pane_rects()
            left_bounds = self._image_rect_for(left_p)
            right_bounds = self._image_rect_for(right_p)
            self.bounds = left_bounds
            self._draw_slot(painter, 0, left_bounds, left_p)
            self._draw_slot(painter, 1, right_bounds, right_p)
            self._draw_roi_overlay(painter, left_bounds, left_p)
            self._draw_roi_overlay(painter, right_bounds, right_p)
            self._draw_hints_overlay(painter, left_bounds, left_p)
            self._draw_hints_overlay(painter, right_bounds, right_p)
            mid = self.width() // 2
            painter.fillRect(QRect(mid - 1, 0, 2, self.height()), QColor("#373c54"))
            _draw_badge(painter, left_p, self.labels[0], align_right=False)
            _draw_badge(painter, right_p, self.labels[1], align_right=True)
            return
        self.bounds = self.image_rect()
        visible = self.bounds.intersected(self.rect())
        if right_img is None:
            self._draw_slot(painter, 0, self.bounds, self.rect())
            self._draw_roi_overlay(painter, self.bounds, self.rect())
            self._draw_hints_overlay(painter, self.bounds, self.rect())
            return
        x = visible.left() + round(self.fraction * (visible.width() - 1))
        left_clip = QRect(0, 0, x, self.height())
        right_clip = QRect(x, 0, self.width() - x, self.height())
        self._draw_slot(painter, 0, self.bounds, left_clip)
        self._draw_slot(painter, 1, self.bounds, right_clip)
        self._draw_roi_overlay(painter, self.bounds, self.rect())
        self._draw_hints_overlay(painter, self.bounds, self.rect())
        line_top, line_bot = visible.top(), visible.bottom()
        if any(self.slot_rois) and self._roi_op is None and not self.roi_mode:
            union_r = QRectF()
            for r in self.slot_rois:
                if r is not None:
                    rr = self._source_roi_to_widget_rect(r, self.bounds)
                    union_r = rr if union_r.isEmpty() else union_r.united(rr)
            roi_vis = union_r.intersected(QRectF(visible))
            if not roi_vis.isEmpty():
                line_top = round(roi_vis.top())
                line_bot = round(roi_vis.bottom())
        painter.setPen(QColor("#b6a5ff"))
        painter.drawLine(x, line_top, x, line_bot)
        painter.setBrush(QColor("#b6a5ff"))
        line_cy = (line_top + line_bot) // 2
        pill_h = min(18, max(8, (line_bot - line_top) // 2))
        painter.drawEllipse(x - 4, line_cy - pill_h // 2, 8, pill_h)
        _draw_badge(painter, QRect(0, 0, max(0, x - 6), self.height()), self.labels[0], align_right=False)
        _draw_badge(painter, QRect(x + 6, 0, max(0, self.width() - x - 6), self.height()), self.labels[1], align_right=True)

    def move_divider(self, event):
        visible = self.bounds.intersected(self.rect())
        if not self.side_by_side and self.images[1] is not None and visible.width() > 1:
            self.fraction = max(0.0, min(1.0, (event.position().x() - visible.x()) / (visible.width() - 1)))
            self.update()

    def _roi_target_bounds(self, pos):
        if self.side_by_side and self.images[1] is not None:
            left_p, right_p = self._pane_rects()
            pane = right_p if pos.x() >= right_p.x() else left_p
            return self._image_rect_for(pane), pane
        return self.image_rect(), self.rect()

    def _show_roi_menu(self, widget_pos, global_pos):
        if self.images[0] is None or not self.roi_editable:
            return
        bounds, _ = self._roi_target_bounds(widget_pos)
        click_src = self._widget_pt_to_source(widget_pos, bounds)
        size = self._effective_source_size()
        menu = QMenu(self)
        if self.roi is not None:
            x0, y0, x1, y1 = self.roi
            menu.addAction("Enhance ROI", lambda: self.roi_action.emit("enhance"))
            menu.addAction("Compare models on ROI", lambda: self.roi_action.emit("compare"))
            menu.addSeparator()
            menu.addAction("Zoom to ROI", self.zoom_to_roi)
            fit_act = menu.addAction("Reset zoom (fit)", self.reset_zoom)
            fit_act.setEnabled(self.zoom > 1.0)
            menu.addSeparator()
            menu.addAction("Center ROI", self.center_roi)
            swap_act = menu.addAction("Swap width ↔ height", self.swap_roi_aspect)
            swap_act.setEnabled((x1 - x0) != (y1 - y0))

            size_menu = menu.addMenu("Resize preset")
            for px in (128, 256, 384, 512, 768, 1024):
                if size and px <= max(size[0], size[1]):
                    size_menu.addAction(f"{px}×{px} px", lambda p=px: self.apply_roi_size(p, p))
            size_menu.addSeparator()
            for pct in (25, 50, 75):
                size_menu.addAction(f"{pct}% of image", lambda q=pct: self.apply_roi_fraction(q / 100.0))

            ar_menu = menu.addMenu("Aspect ratio")
            for title, rw, rh in (("1:1 (Square)", 1, 1), ("4:3", 4, 3), ("3:2", 3, 2), ("16:9", 16, 9), ("9:16", 9, 16)):
                ar_menu.addAction(title, lambda a=rw, b=rh: self.apply_roi_aspect(a, b))

            menu.addAction("Edit coordinates…", lambda: self.roi_action.emit("edit"))
            menu.addSeparator()
            menu.addAction("Draw new ROI", lambda: self.set_roi_mode(True))
            menu.addAction("Clear ROI", lambda: self.clear_roi(emit=True))
        else:
            menu.addAction("Select ROI (drag)", lambda: self.set_roi_mode(True))
            quick = menu.addMenu("Quick ROI here")
            for px in (128, 256, 384, 512, 768):
                if size and px <= max(size[0], size[1]):
                    quick.addAction(f"{px}×{px} px", lambda p=px, c=click_src: self.apply_roi_size(p, p, center=c))
            quick.addSeparator()
            for pct in (25, 50):
                quick.addAction(f"{pct}% of image", lambda q=pct, c=click_src: self.apply_roi_fraction(q / 100.0, center=c))
            if self.zoom > 1.0:
                menu.addSeparator()
                menu.addAction("Reset zoom (fit)", self.reset_zoom)
        menu.exec(global_pos)

    def mousePressEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton and self.images[0] is not None:
            self._rclick_origin = event.position()
            self._rclick_moved = False
            if self.zoom > 1:
                self.pan_at = event.position()
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return

        if event.button() == Qt.MouseButton.LeftButton and self.images[0] is not None:
            bounds, pane = self._roi_target_bounds(event.position())
            visible = bounds.intersected(pane)
            if self.hint_mode and self.roi_editable and not visible.isEmpty():
                if event.modifiers() & Qt.KeyboardModifier.AltModifier:
                    self._pick_color_at(event.position())
                    return
                src_pt = self._widget_pt_to_source(event.position(), bounds)
                if src_pt is not None:
                    if self.hint_eraser and not count_color_hints(self.color_hints):
                        return
                    self._hint_drag_bounds = bounds
                    self._hint_cursor_pos = event.position()
                    self._hint_active_eraser = self.hint_eraser
                    pt = (round(src_pt[0], 1), round(src_pt[1], 1))
                    self._hint_active_pts = [pt]
                    self._init_live_hint_layer(bounds, pane)
                    self._stamp_live_hint((pt,))
                    self.update()
                    return
            if self.roi_editable and not visible.isEmpty():
                hit = self._hit_test_roi(event.position(), bounds, pane)
                if self.roi_mode:
                    if hit is not None and hit != "move":
                        src_pt = self._widget_pt_to_source(event.position(), bounds)
                        self._roi_op = hit
                        self._roi_before = self.roi
                        self._roi_live = self.roi
                        self._roi_anchor_src = src_pt
                        self._roi_drag_start_w = event.position()
                        self._roi_drag_bounds = bounds
                        self._update_idle_cursor()
                        self.update()
                        return
                    src_pt = self._widget_pt_to_source(event.position(), bounds)
                    if src_pt is not None:
                        self._roi_op = "create"
                        self._roi_before = self.roi
                        self._roi_live = None
                        self._roi_anchor_src = src_pt
                        self._roi_drag_start_w = event.position()
                        self._roi_drag_bounds = bounds
                        self._update_idle_cursor()
                        self.update()
                        return
                elif hit is not None:
                    src_pt = self._widget_pt_to_source(event.position(), bounds)
                    if src_pt is not None:
                        self._roi_op = hit
                        self._roi_before = self.roi
                        self._roi_live = self.roi
                        self._roi_anchor_src = src_pt
                        self._roi_drag_start_w = event.position()
                        self._roi_drag_bounds = bounds
                        self._update_idle_cursor()
                        self.update()
                        return

        if self.zoom > 1 and self.side_by_side and event.button() == Qt.MouseButton.LeftButton:
            self.pan_at = event.position()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        elif event.button() == Qt.MouseButton.LeftButton:
            self.move_divider(event)

    def mouseMoveEvent(self, event):
        if self._hint_active_pts is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            bounds = self._hint_drag_bounds or self.bounds
            cur_src = self._widget_pt_to_source(event.position(), bounds)
            self._hint_cursor_pos = event.position()
            if cur_src is not None:
                lx, ly = self._hint_active_pts[-1]
                nx, ny = round(cur_src[0], 1), round(cur_src[1], 1)
                step = max(0.6, self.hint_radius * 0.14)
                if (nx - lx) ** 2 + (ny - ly) ** 2 >= step ** 2:
                    self._hint_active_pts.append((nx, ny))
                    if len(self._hint_active_pts) == 2:
                        self._stamp_live_hint(tuple(self._hint_active_pts))
                    else:
                        p0, p1, p2 = self._hint_active_pts[-3:]
                        m0 = ((p0[0] + p1[0]) * 0.5, (p0[1] + p1[1]) * 0.5)
                        m1 = ((p1[0] + p2[0]) * 0.5, (p1[1] + p2[1]) * 0.5)
                        self._stamp_live_hint((m0, p1, m1))
            self.update()
            return
        if self._roi_op is not None and (event.buttons() & Qt.MouseButton.LeftButton):
            bounds = self._roi_drag_bounds or self.bounds
            cur_src = self._widget_pt_to_source(event.position(), bounds)
            self._roi_live = self._compute_drag_roi(cur_src, event.modifiers())
            self.update()
            return
        if self._rclick_origin is not None and (event.buttons() & Qt.MouseButton.RightButton):
            delta = event.position() - self._rclick_origin
            if abs(delta.x()) >= 4.0 or abs(delta.y()) >= 4.0:
                self._rclick_moved = True
        panning_btn = Qt.MouseButton.RightButton | (Qt.MouseButton.LeftButton if self.side_by_side else Qt.MouseButton.NoButton)
        if self.pan_at is not None and (event.buttons() & panning_btn):
            self.offset += event.position() - self.pan_at
            self.pan_at = event.position()
            self.update()
            return
        if not self.side_by_side and (event.buttons() & Qt.MouseButton.LeftButton):
            self.move_divider(event)
            return
        # Hover hit-testing for ROI handles / edges / interior.
        if event.buttons() == Qt.MouseButton.NoButton and self.images[0] is not None:
            if self.hint_mode:
                self._hint_cursor_pos = event.position()
                self.update()
                return
            bounds, pane = self._roi_target_bounds(event.position())
            hit = self._hit_test_roi(event.position(), bounds, pane)
            if self.roi_mode and hit == "move":
                hit = None
            if hit != self._roi_hover:
                self._roi_hover = hit
                self._update_idle_cursor()
                self.update()

    def leaveEvent(self, event):
        changed = False
        if self._roi_hover is not None:
            self._roi_hover = None
            changed = True
        if self._hint_cursor_pos is not None:
            self._hint_cursor_pos = None
            changed = True
        if changed:
            self._update_idle_cursor()
            self.update()
        super().leaveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton and self._hint_active_pts is not None:
            pts = tuple(self._hint_active_pts)
            was_eraser = self._hint_active_eraser
            self._cancel_hint_drag()
            if pts:
                if was_eraser:
                    stroke = (int(self.hint_radius), -1, -1, -1, pts)
                    candidate = (*self.color_hints, stroke)
                    self._push_hint_undo(self.color_hints)
                    if not _hints_have_visible_pixels(candidate, self._effective_source_size()):
                        self.color_hints = ()
                    else:
                        self.color_hints = candidate
                else:
                    self._push_hint_undo(self.color_hints)
                    c = self.hint_color
                    stroke = (int(self.hint_radius), c.red(), c.green(), c.blue(), pts)
                    self.color_hints = (*self.color_hints, stroke)
                self._hint_layer_cache = (None, None)
                self.hints_changed.emit(self.color_hints)
            self.update()
            return
        if event.button() == Qt.MouseButton.LeftButton and self._roi_op is not None:
            op = self._roi_op
            before = self._roi_before
            bounds = self._roi_drag_bounds or self.bounds
            start_w = self._roi_drag_start_w or event.position()
            cur_src = self._widget_pt_to_source(event.position(), bounds)
            result = self._compute_drag_roi(cur_src, event.modifiers())
            moved_w = max(abs(event.position().x() - start_w.x()), abs(event.position().y() - start_w.y()))
            self._cancel_roi_drag()
            if op == "create":
                if moved_w >= 5.0 and result is not None:
                    self.roi = result
                    self.set_roi_mode(False)
                    self._update_tooltip()
                    self.roi_changed.emit(self.roi)
            elif result is not None and result != before:
                self.roi = result
                self._update_tooltip()
                self.roi_changed.emit(self.roi)
            self._update_idle_cursor()
            self.update()
            return

        if event.button() == Qt.MouseButton.RightButton:
            was_click = self._rclick_origin is not None and not self._rclick_moved
            self._rclick_origin = None
            self._rclick_moved = False
            if self.pan_at is not None:
                self.pan_at = None
                self._update_idle_cursor()
            if was_click:
                if self.hint_mode and self.roi_editable:
                    bounds, _ = self._roi_target_bounds(event.position())
                    src_pt = self._widget_pt_to_source(event.position(), bounds)
                    if not self._remove_hint_at(src_pt, bounds):
                        menu = QMenu(self)
                        if self.hint_eraser:
                            menu.addAction("Switch to Brush (B)", lambda: self.set_hint_eraser(False))
                        else:
                            menu.addAction("Switch to Eraser (E)", lambda: self.set_hint_eraser(True))
                        menu.addSeparator()
                        u_act = menu.addAction("Undo (Ctrl+Z)", self.undo_color_hint)
                        u_act.setEnabled(self.can_undo_hints())
                        c_act = menu.addAction("Clear all hints", lambda: self.clear_color_hints(emit=True, record_undo=True))
                        c_act.setEnabled(bool(self.color_hints))
                        menu.addSeparator()
                        menu.addAction("Done painting hints", lambda: self.set_hint_mode(False))
                        menu.exec(event.globalPosition().toPoint())
                else:
                    self._show_roi_menu(event.position(), event.globalPosition().toPoint())
            return

        if event.button() == Qt.MouseButton.LeftButton and self.pan_at is not None:
            self.pan_at = None
            self._update_idle_cursor()

    def keyPressEvent(self, event):
        key = event.key()
        mods = event.modifiers()
        if key == Qt.Key.Key_Escape:
            if self._hint_active_pts is not None:
                self._cancel_hint_drag()
                self.update()
                event.accept()
                return
            if self.hint_mode:
                self.set_hint_mode(False)
                event.accept()
                return
            if self._roi_op is not None:
                self._cancel_roi_drag()
                self._update_idle_cursor()
                self.update()
                event.accept()
                return
            if self.roi_mode:
                self.set_roi_mode(False)
                event.accept()
                return
        if self.hint_mode and self.roi_editable:
            if key == Qt.Key.Key_Z and (mods & Qt.KeyboardModifier.ControlModifier):
                self.undo_color_hint()
                event.accept()
                return
            if key == Qt.Key.Key_E and mods == Qt.KeyboardModifier.NoModifier:
                self.set_hint_eraser(not self.hint_eraser)
                event.accept()
                return
            if key == Qt.Key.Key_B and mods == Qt.KeyboardModifier.NoModifier:
                self.set_hint_eraser(False)
                event.accept()
                return
            if key == Qt.Key.Key_BracketLeft:
                self.set_hint_radius(self.hint_radius - (4 if self.hint_radius >= 24 else 2), emit=True)
                event.accept()
                return
            if key == Qt.Key.Key_BracketRight:
                self.set_hint_radius(self.hint_radius + (4 if self.hint_radius >= 24 else 2), emit=True)
                event.accept()
                return
        if self.roi is not None and self.roi_editable and key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.clear_roi(emit=True)
            event.accept()
            return
        if self.roi is not None and self.roi_editable and key in (
            Qt.Key.Key_Left, Qt.Key.Key_Right, Qt.Key.Key_Up, Qt.Key.Key_Down,
        ):
            has_split = (not self.side_by_side and self.images[1] is not None and not self.roi_mode)
            nudge_override = bool(mods & (Qt.KeyboardModifier.ShiftModifier | Qt.KeyboardModifier.AltModifier | Qt.KeyboardModifier.ControlModifier))
            if not has_split or nudge_override or key in (Qt.Key.Key_Up, Qt.Key.Key_Down):
                step = 10 if (mods & Qt.KeyboardModifier.ShiftModifier) else 1
                dx = -step if key == Qt.Key.Key_Left else (step if key == Qt.Key.Key_Right else 0)
                dy = -step if key == Qt.Key.Key_Up else (step if key == Qt.Key.Key_Down else 0)
                self.nudge_roi(dx, dy)
                event.accept()
                return
        if not self.side_by_side and key in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            self.fraction = max(0.0, min(1.0, self.fraction + (0.02 if key == Qt.Key.Key_Right else -0.02)))
            self.update()
        else:
            super().keyPressEvent(event)
