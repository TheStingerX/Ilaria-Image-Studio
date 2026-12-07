import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from PIL import Image, ImageOps
from PySide6.QtCore import (QAbstractAnimation, QEasingCurve, QIODevice, QPropertyAnimation,
                            QSaveFile, QStandardPaths, QThread, Qt, Signal)
from PySide6.QtGui import QColor, QCursor, QIcon, QImage, QKeySequence, QPixmap, QShortcut
from PySide6.QtWidgets import (QApplication, QCheckBox, QColorDialog, QComboBox, QFileDialog,
                               QFrame, QGridLayout, QHBoxLayout, QLabel, QLineEdit,
                               QListView, QListWidget, QListWidgetItem, QMainWindow,
                               QProgressBar, QPushButton, QSizePolicy, QSlider, QSplitter,
                               QVBoxLayout, QWidget)
from studio_bgremove import BG_MODELS, DEFAULT_BG_MODEL
from studio_checkpoints_dialog import CheckpointsDialog
from studio_colorize import COLORIZERS
from studio_compare_dialog import (CompareDialog, ModelPurposeDelegate, PURPOSE_STYLES,
                                   ROLE_PURPOSE, effective_scale)
from studio_engine import (CUSTOM_MODELS, CV_MODELS, ILLUSTRATION, JANAI_V3, MODELS,
                           checkpoint, clear_model_cache, download, enhance,
                           is_fixed_scale, missing_weights, model_purpose, native_scale,
                           opencl_gpu, refresh_custom_models, supports_cuda_half)
from studio_export_dialog import ExportAdjustDialog
from studio_faces import DEFAULT_FACE_MODEL, FACE_MODELS, has_fidelity
from studio_model_dialog import ModelDialog
from studio_options import (ENCODING, FORMATS, ExportOptions, ModelOptions, PostOptions,
                            TargetSize)
from studio_preview import (Comparison, EditRoiDialog, _open_rgba, count_color_hints,
                            render_comparison_image)
from studio_raw import RAW_EXT
from studio_settings import (SETTINGS_PATH, decode_export_options, decode_model_options,
                             decode_post_options, decode_target_size, encode_dataclass,
                             load_settings, save_settings)
from studio_vram import vram_info

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff",
             ".tga", ".ppm", ".avif", ".gif") + RAW_EXT
FLEX_SCALES = ("1×", "2×", "3×", "4×", "5×", "6×", "8×")
HINT_PALETTE = (
    ("Skin", "#f2c6a6"),
    ("Blonde", "#e8c458"),
    ("Brown", "#6e472f"),
    ("Red", "#d94848"),
    ("Blue", "#3b78d8"),
    ("Green", "#4ea85a"),
    ("Purple", "#9b6be8"),
    ("Pink", "#f08ab8"),
    ("Neutral (remove tint)", "#e6e6e6"),
)
STYLE = (ASSETS / "style.qss").read_text(encoding="utf-8-sig")
for token, filename in (("__CHEVRON__", "chevron.png"), ("__CHEVRON_UP__", "chevron-up.svg"),
                        ("__CHECKBOX_TICK__", "checkbox-tick.svg")):
    STYLE = STYLE.replace(token, (ASSETS / filename).as_posix())
STYLE += (
    "\nQComboBox#modelSelector { combobox-popup: 0; }"
    "\nQListView#outputFormats::item { padding: 5px 10px; border-radius: 6px; }"
    "\nQListView#outputFormats::item:hover { background: #252940; color: #eef0fa; }"
    "\nQListView#outputFormats::item:selected { background: #3b345c; color: #f4edff; }"
    "\nQPushButton#chip:checked { background: #3b345c; border-color: #b6a5ff; color: #f4edff; }"
    "\nQMenu { background: #191c29; border: 1px solid #373c54; border-radius: 10px; padding: 5px; color: #eef0fa; }"
    "\nQMenu::item { padding: 6px 18px 6px 12px; border-radius: 6px; }"
    "\nQMenu::item:selected { background: #3b345c; color: #f4edff; }"
    "\nQMenu::item:disabled { color: #6e748b; }"
    "\nQMenu::separator { height: 1px; background: #2d3044; margin: 4px 8px; }"
)


class ModelList(QListView):
    def __init__(self):
        super().__init__()
        self.setObjectName("outputFormats")
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.setItemDelegate(ModelPurposeDelegate(self))
        self.setVerticalScrollMode(QListView.ScrollMode.ScrollPerPixel)
        bar = self.verticalScrollBar()
        self.motion = QPropertyAnimation(bar, b"value", self)
        self.motion.setDuration(150)
        self.motion.setEasingCurve(QEasingCurve.Type.OutCubic)
        bar.sliderPressed.connect(self.motion.stop)

    def wheelEvent(self, event):
        bar = self.verticalScrollBar()
        pixels = event.pixelDelta().y()
        angle = event.angleDelta().y()
        if pixels:
            self.motion.stop()
            bar.setValue(bar.value() - pixels)
        elif angle:
            lines = QApplication.wheelScrollLines()
            delta = round(angle / 120 * lines * self.sizeHintForRow(0))
            base = bar.value()
            if self.motion.state() == QAbstractAnimation.State.Running:
                remaining = self.motion.endValue() - base
                if remaining * delta < 0:
                    base = self.motion.endValue()
            self.motion.stop()
            target = max(bar.minimum(), min(bar.maximum(), base - delta))
            self.motion.setStartValue(bar.value())
            self.motion.setEndValue(target)
            self.motion.start()
        else:
            super().wheelEvent(event)
            return
        event.accept()

    def keyPressEvent(self, event):
        self.motion.stop()
        super().keyPressEvent(event)

    def hideEvent(self, event):
        self.motion.stop()
        super().hideEvent(event)


class ModelCombo(QComboBox):
    def showPopup(self):
        view = self.view()
        hint_w = view.sizeHintForColumn(0) + max(view.verticalScrollBar().sizeHint().width(), 12) + 24
        target_w = max(self.width(), 580, hint_w)
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            target_w = min(target_w, max(self.width(), screen.availableGeometry().width() - 32))
        view.setMinimumWidth(target_w)
        super().showPopup()
        container = view.window()
        if container is not None and container is not self.window() and container.width() < target_w:
            container.resize(target_w, container.height())
            if screen is not None:
                avail = screen.availableGeometry()
                if container.x() + container.width() > avail.right():
                    container.move(max(avail.left(), avail.right() - container.width()), container.y())


def label(text, style=""):
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


def _parse_scale(text, default=4):
    try:
        return max(1, int(str(text).rstrip("×x ").strip()))
    except (TypeError, ValueError):
        return default


def _fmt_bytes(num):
    if num is None or num < 0:
        return ""
    if num >= 1024 ** 3:
        return f"{num / (1024 ** 3):.2f} GB"
    if num >= 1024 ** 2:
        return f"{num / (1024 ** 2):.1f} MB"
    return f"{max(1, round(num / 1024))} KB"


def _fmt_eta(seconds):
    sec = max(1, round(float(seconds)))
    mins, s = divmod(sec, 60)
    hrs, m = divmod(mins, 60)
    return f"{hrs}:{m:02d}:{s:02d}" if hrs else f"{m}:{s:02d}"


def _probe_image_meta(path):
    """Return (width, height, n_frames, size_bytes) quickly without full decode when possible."""
    try:
        size_bytes = path.stat().st_size
    except OSError:
        return None
    try:
        if path.suffix.lower() in RAW_EXT:
            from studio_raw import decode
            with decode(path, preview=True) as img:
                img = ImageOps.exif_transpose(img)
                return (img.width, img.height, 1, size_bytes)
        with Image.open(path) as img:
            w, h = img.size
            try:
                orient = img.getexif().get(274, 1)
                if orient in (5, 6, 7, 8):
                    w, h = h, w
            except Exception:
                pass
            frames = int(getattr(img, "n_frames", 1) or 1) if getattr(img, "is_animated", False) else 1
            return (w, h, frames, size_bytes)
    except Exception:
        return None


def _copy_atomic(source, destination):
    target = QSaveFile(str(destination))
    try:
        if not target.open(QIODevice.OpenModeFlag.WriteOnly):
            raise OSError(target.errorString())
        with source.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                if target.write(chunk) != len(chunk):
                    raise OSError(target.errorString())
        if not target.commit():
            raise OSError(target.errorString())
    except OSError:
        target.cancelWriting()
        raise


def _unique_target(folder, filename):
    stem = Path(filename).stem
    suffix = Path(filename).suffix
    number = 1
    while True:
        tag = "" if number == 1 else f"_{number}"
        candidate = folder / f"{stem}{tag}{suffix}"
        if not candidate.exists():
            return candidate
        number += 1


def _short_colorizer(name):
    return name.split(" (", 1)[0] if name else ""


def _short_bg(name):
    return name.split(" (", 1)[0] if name else ""


def _short_profile(profile):
    return profile.replace("IllustrationJaNai V3 ", "JaNai V3 ")


def _key_roi(key):
    return key[21] if (key is not None and len(key) > 21) else None


def _format_result_label(key, sibling_keys, timings, include_time=True):
    # Support 23-tuple (with color hints), 22-tuple, and legacy 12-tuple keys cleanly.
    hints = key[22] if len(key) >= 23 else ()
    if len(key) >= 22:
        (_, profile, scale, fmt, denoise, faces, tree, opts, encoding,
         color_on, color_model, color_strength, face_model, face_strength,
         face_fidelity, dejpeg, bg_remove, bg_model, target_size,
         post, _export_key, roi) = key[:22]
    else:
        (_, profile, scale, fmt, denoise, faces, tree, opts, encoding,
         color_on, color_model, color_strength) = key
        face_model, face_strength, face_fidelity = DEFAULT_FACE_MODEL, 100, 5
        dejpeg, bg_remove, bg_model = False, False, ""
        target_size, post, roi = TargetSize(), PostOptions(), None

    size_tag = target_size.label(_parse_scale(scale)) if target_size.is_custom() else scale
    parts = [f"{_short_profile(profile)} · {size_tag}"]
    if roi:
        parts.append("ROI")
    if color_on:
        ctag = _short_colorizer(color_model)
        if color_strength < 100:
            ctag += f" {color_strength}%"
        if hints:
            nh = count_color_hints(hints)
            if nh:
                ctag += f" +{nh}h"
        parts.append(ctag)
    if bg_remove:
        parts.append("no-bg")
    if faces:
        ftag = "CodeFormer" if face_model == "CodeFormer" else "faces"
        if face_strength < 100:
            ftag += f" {face_strength}%"
        if face_model == "CodeFormer" and face_fidelity != 5:
            ftag += f" f={face_fidelity / 10:.1f}"
        parts.append(ftag)
    if dejpeg:
        parts.append("De-JPEG")
    if tree:
        parts.append("TreeNet")
    if post.is_active():
        parts.append("FX")
    if profile == "Photos" and denoise < 1.0:
        parts.append(f"d={denoise:.1f}")
    base = " · ".join(parts)

    # Disambiguate if another cached result for the same image shares this summary label.
    def _summary_sig(k):
        if len(k) >= 22:
            h_len = count_color_hints(k[22]) if len(k) >= 23 else 0
            return (k[1], k[2], k[4], k[5], k[6], k[9], k[10], k[11],
                    k[12], k[13], k[14], k[15], k[16], k[18], k[19].is_active(), bool(k[21]), h_len)
        return (k[1], k[2], k[4], k[5], k[6], k[9], k[10], k[11])

    my_sig = _summary_sig(key)
    same = [k for k in sibling_keys if k != key and _summary_sig(k) == my_sig]
    if same:
        extra = []
        if len(key) >= 22:
            if bg_remove and any(len(k) >= 22 and k[17] != bg_model for k in same):
                extra.append(_short_bg(bg_model))
            if post.is_active() and any(len(k) >= 22 and k[19] != post for k in same):
                fx = []
                if post.sharpen:
                    fx.append(f"sh={post.sharpen}")
                if post.grain:
                    fx.append(f"gr={post.grain}")
                if post.contrast != 100:
                    fx.append(f"ct={post.contrast}")
                if post.saturation != 100:
                    fx.append(f"sat={post.saturation}")
                if fx:
                    extra.append(" ".join(fx))
            if roi and any(len(k) >= 22 and k[21] != roi for k in same):
                extra.append(f"{roi[2] - roi[0]}×{roi[3] - roi[1]}")
            if hints and any((k[22] if len(k) >= 23 else ()) != hints for k in same):
                extra.append(f"hints #{abs(hash(hints)) % 100:02d}")
        if any(k[7].alpha_mode != opts.alpha_mode for k in same):
            extra.append(opts.alpha_mode.replace("Use selected AI model", "AI alpha"))
        if any((k[7].auto_tile, k[7].tile) != (opts.auto_tile, opts.tile) for k in same):
            extra.append("auto tile" if opts.auto_tile else f"tile {opts.tile}")
        if any(k[7].half != opts.half for k in same):
            extra.append("FP16" if opts.half else "FP32")
        if any(k[7].mirror != opts.mirror for k in same):
            extra.append("mirror" if opts.mirror else "no-mirror")
        if any(k[7].blend != opts.blend for k in same):
            extra.append(f"blend {opts.blend}%")
        if any(k[7].preserve_chroma != opts.preserve_chroma for k in same):
            extra.append("src chroma" if opts.preserve_chroma else "model chroma")
        if any((k[3], k[8]) != (fmt, encoding) for k in same):
            extra.append(f"{fmt} {encoding}".strip())
        if extra:
            base += " [" + ", ".join(extra) + "]"
    if include_time and key in timings:
        base += f" ({timings[key]:.1f}s)"
    return base


def _unlink_preview(path):
    for candidate in (path, path.with_suffix(path.suffix + ".preview.png")):
        try:
            candidate.unlink(missing_ok=True)
        except OSError:
            pass


def card(heading, compact=False):
    frame = QFrame()
    frame.setObjectName("card")
    layout = QVBoxLayout(frame)
    vertical_margin = 8 if compact else 16
    layout.setContentsMargins(10, vertical_margin, 10, vertical_margin)
    layout.setSpacing(4 if compact else 10)
    layout.addWidget(label(heading, "section"))
    return frame, layout


class Studio(QMainWindow):
    def __init__(self, settings_path=None):
        super().__init__()
        self._settings_path = Path(settings_path) if settings_path is not None else SETTINGS_PATH
        self.setWindowTitle("Ilaria Image Studio")
        self.maximized_before_fullscreen = False
        self.fullscreen_shortcut = QShortcut(QKeySequence("F11"), self)
        self.fullscreen_shortcut.activated.connect(self.toggle_fullscreen)
        self.paste_shortcut = QShortcut(QKeySequence.StandardKey.Paste, self)
        self.paste_shortcut.activated.connect(self.paste_from_clipboard)
        self.copy_shortcut = QShortcut(QKeySequence.StandardKey.Copy, self)
        self.copy_shortcut.activated.connect(self.copy_result_to_clipboard)
        self.undo_hint_shortcut = QShortcut(QKeySequence.StandardKey.Undo, self)
        self.undo_hint_shortcut.activated.connect(self._undo_hint_shortcut)
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        available = screen.availableGeometry()
        compact = True
        self.folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation))
        self.open_folder = self.folder
        self.setAcceptDrops(True)
        self.worker = None
        self.previews = TemporaryDirectory(prefix="ilaria-image-studio-")
        self.sources = []
        self.source_roots = {}
        self.results = {}
        self.timings = {}
        self.errors = {}
        self.compare_pair = {}
        self.rois = {}
        self.color_hints = {}
        self._meta_cache = {}
        self._clip_counter = 0
        self._job_t0 = None
        self._base_status = ""
        self._last_preview_source = None
        self.active_source = None
        self.job_settings = None
        self.profile_options = {}
        self.post_options = PostOptions()
        self.target_size = TargetSize()
        self.export_options = ExportOptions()
        self.opencl_name = opencl_gpu()
        refresh_custom_models()

        panel = QWidget()
        self.setCentralWidget(panel)
        layout = QVBoxLayout(panel)
        vertical_margin = 6 if compact else 22
        layout.setContentsMargins(12, vertical_margin, 12, vertical_margin)
        layout.setSpacing(6 if compact else 13)
        self.heading = label("Ilaria Image Studio", "compactTitle" if compact else "title")
        self.engine_description = label("", "muted")
        header = QHBoxLayout()
        header.setSpacing(12)
        self.header_image = QLabel()
        self.header_image.setAccessibleName("Ilaria")
        portrait_size = 42 if compact else 50
        self.header_image.setFixedSize(portrait_size, portrait_size)
        portrait = QPixmap(str(ROOT / "icon.png"))
        self.header_image.setPixmap(portrait.scaled(
            portrait_size, portrait_size, Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation
        ))
        header.addWidget(self.header_image, alignment=Qt.AlignmentFlag.AlignVCenter)
        self.heading.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        header.addWidget(self.heading, 1)

        layout.addLayout(header)
        self.engine_description.setWordWrap(True)
        layout.addWidget(self.engine_description)

        opening = QHBoxLayout()
        layout.addLayout(opening)
        self.add_button = self.button(opening, "Open images", self.choose_images)
        self.add_folder_button = self.button(opening, "Add folder", self.choose_folder)
        self.filename = label("Drop images or a folder here (or press Ctrl+V to paste)", "muted")
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        opening.addWidget(self.filename, 1)

        config_frame, config = card("Processing", compact)
        layout.addWidget(config_frame)
        selectors = QGridLayout()
        selectors.setHorizontalSpacing(10)
        selectors.setVerticalSpacing(4)
        selectors.setColumnStretch(0, 3)
        selectors.setColumnStretch(1, 1)
        selectors.setColumnStretch(2, 1)
        config.addLayout(selectors)
        self.selectors = selectors
        model_hdr = QHBoxLayout()
        model_hdr.setContentsMargins(0, 0, 0, 0)
        model_hdr.setSpacing(8)
        model_hdr.addWidget(label("Model profile", "muted"))
        model_hdr.addStretch(1)
        self.model_purpose_badge = QLabel("")
        self.model_purpose_badge.setObjectName("modelPurposeBadge")
        self.model_purpose_badge.setVisible(False)
        self._last_purpose_key = None
        model_hdr.addWidget(self.model_purpose_badge)
        selectors.addLayout(model_hdr, 0, 0)
        self.engine = ModelCombo()
        self.engine.setObjectName("modelSelector")
        self.engine.setView(ModelList())
        self.engine.setMaxVisibleItems(10)
        self.engine.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.engine.setMinimumContentsLength(8)
        self._populate_engine_combo()
        selectors.addWidget(self.engine, 1, 0)
        self.scale_label = label("Scale", "muted")
        selectors.addWidget(self.scale_label, 0, 1)
        self.scale = QComboBox()
        self.scale.addItems(FLEX_SCALES)
        self.scale.setCurrentText("4×")
        selectors.addWidget(self.scale, 1, 1)
        self.device_label = label("CPU / GPU", "muted")
        selectors.addWidget(self.device_label, 0, 2)
        self.device = QComboBox()
        self.device.setAccessibleName("CPU / GPU")
        self.device.addItem("Auto", "Auto")
        self.device.addItem("CPU", "CPU")
        self.device.addItem("GPU (CUDA)", "CUDA")
        selectors.addWidget(self.device, 1, 2)

        # Compact cleanup & Photos denoise row
        cleanup_row = QHBoxLayout()
        cleanup_row.setSpacing(12)
        self.tree = QCheckBox("Reduce noise (TreeNet)")
        self.tree.setToolTip("Denoise with TreeNetDenoiseHeavy before upscaling. Rendered images use an experimental RGB conversion.")
        cleanup_row.addWidget(self.tree)
        self.dejpeg = QCheckBox("De-JPEG (SCUNet)")
        self.dejpeg.setToolTip("Remove JPEG / social-media compression artifacts with 1× SCUNet Real GAN before upscaling.")
        cleanup_row.addWidget(self.dejpeg)
        self.denoise_label = label("Denoise 1.0", "muted")
        cleanup_row.addWidget(self.denoise_label)
        self.denoise = QSlider(Qt.Orientation.Horizontal)
        self.denoise.setRange(0, 10)
        self.denoise.setValue(10)
        self.denoise.setMinimumWidth(110)
        self.denoise.setAccessibleName("Denoise strength")
        cleanup_row.addWidget(self.denoise, 1)
        self.cleanup_spacer = QWidget()
        self.cleanup_spacer.setObjectName("transparent")
        self.cleanup_spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        cleanup_row.addWidget(self.cleanup_spacer, 1)
        config.addLayout(cleanup_row)

        # Face restoration row (inline model, strength, fidelity)
        face_row = QHBoxLayout()
        face_row.setSpacing(10)
        self.faces = QCheckBox("Restore faces")
        self.faces.setToolTip("Detect and enhance faces using GFPGAN 1.4 or CodeFormer.")
        face_row.addWidget(self.faces)
        self.face_model = QComboBox()
        self.face_model.setAccessibleName("Face restoration model")
        self.face_model.addItems(FACE_MODELS)
        self.face_model.setToolTip("GFPGAN 1.4 is fast and crisp. CodeFormer supports a fidelity weight slider for natural likeness.")
        face_row.addWidget(self.face_model)
        self.face_strength_label = label("Strength 100%", "muted")
        face_row.addWidget(self.face_strength_label)
        self.face_strength = QSlider(Qt.Orientation.Horizontal)
        self.face_strength.setRange(0, 100)
        self.face_strength.setSingleStep(5)
        self.face_strength.setPageStep(10)
        self.face_strength.setValue(100)
        self.face_strength.setMinimumWidth(105)
        self.face_strength.setAccessibleName("Face restoration strength")
        face_row.addWidget(self.face_strength, 1)
        self.face_fidelity_label = label("Fidelity 0.5", "muted")
        face_row.addWidget(self.face_fidelity_label)
        self.face_fidelity = QSlider(Qt.Orientation.Horizontal)
        self.face_fidelity.setRange(0, 10)
        self.face_fidelity.setValue(5)
        self.face_fidelity.setMinimumWidth(95)
        self.face_fidelity.setAccessibleName("CodeFormer fidelity weight")
        self.face_fidelity.setToolTip("Lower = stronger enhancement, higher = closer to original face.")
        face_row.addWidget(self.face_fidelity, 1)
        self.face_spacer = QWidget()
        self.face_spacer.setObjectName("transparent")
        self.face_spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        face_row.addWidget(self.face_spacer, 1)
        config.addLayout(face_row)

        # Background removal row
        bg_row = QHBoxLayout()
        bg_row.setSpacing(10)
        self.bg_remove = QCheckBox("Remove background")
        self.bg_remove.setToolTip("Cut out the foreground to a transparent RGBA background (combined with any existing alpha).")
        bg_row.addWidget(self.bg_remove)
        self.bg_model = QComboBox()
        self.bg_model.setAccessibleName("Background removal model")
        self.bg_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.bg_model.setMinimumContentsLength(22)
        self.bg_model.addItems(BG_MODELS)
        bg_row.addWidget(self.bg_model, 1)
        self.bg_spacer = QWidget()
        self.bg_spacer.setObjectName("transparent")
        self.bg_spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        bg_row.addWidget(self.bg_spacer, 1)
        config.addLayout(bg_row)

        # Colorization row
        color_row = QHBoxLayout()
        color_row.setSpacing(10)
        self.colorize = QCheckBox("Colorize B&&W")
        self.colorize.setToolTip("Colorize black-and-white photos, illustrations, or manga while preserving upscaled sharpness.")
        color_row.addWidget(self.colorize)
        self.colorize_model = QComboBox()
        self.colorize_model.setAccessibleName("Colorization model")
        self.colorize_model.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.colorize_model.setMinimumContentsLength(22)
        self.colorize_model.addItems(COLORIZERS)
        self.colorize_model.setToolTip(
            "DDColor for realistic photos, DDColor Artistic for vibrant illustrations, "
            "DeOldify Stable for balanced landscapes/scenes, DeOldify Artistic for warm vintage photos, "
            "Manga Colorization v2 for B&W manga and lineart."
        )
        color_row.addWidget(self.colorize_model, 1)
        self.color_strength_label = label("Color 100%", "muted")
        color_row.addWidget(self.color_strength_label)
        self.color_strength = QSlider(Qt.Orientation.Horizontal)
        self.color_strength.setRange(0, 100)
        self.color_strength.setSingleStep(5)
        self.color_strength.setPageStep(10)
        self.color_strength.setValue(100)
        self.color_strength.setMinimumWidth(130)
        self.color_strength.setAccessibleName("Color intensity")
        color_row.addWidget(self.color_strength, 1)
        self.color_spacer = QWidget()
        self.color_spacer.setObjectName("transparent")
        self.color_spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        color_row.addWidget(self.color_spacer, 1)
        config.addLayout(color_row)

        self.vram = label("", "muted")
        self.vram.setWordWrap(True)
        config.addWidget(self.vram)
        self.weights = label("", "muted")
        self.weights.setWordWrap(True)
        model_actions = QHBoxLayout()
        model_actions.setSpacing(6)
        config.addLayout(model_actions)
        model_actions.addWidget(self.weights, 1)
        self.checkpoints_button = self.button(model_actions, "Checkpoints…", self.open_checkpoints_dialog)
        self.checkpoints_button.setToolTip("Inspect downloaded checkpoints, import custom Spandrel / ONNX models, download or delete weights.")
        self.export_adjust_button = self.button(model_actions, "Adjust && export", self.open_export_adjust)
        self.export_adjust_button.setToolTip("Post-processing adjustments, custom target resolution, EXIF/ICC preservation, filename template, and subfolder batch options.")
        self.settings_button = self.button(model_actions, "Model settings", self.edit_options)
        self.get_model = self.button(config, "Download checkpoint", lambda: self.run(True))

        frame = QFrame()
        frame.setObjectName("card")
        preview = QVBoxLayout(frame)
        pv_margin = 8 if compact else 16
        preview.setContentsMargins(10, pv_margin, 10, pv_margin)
        preview.setSpacing(4 if compact else 10)
        preview_header = QHBoxLayout()
        preview_header.setSpacing(6)
        preview_header.addWidget(label("Preview", "section"))
        preview_header.addStretch()
        self.hint_button = self.button(preview_header, "Color hints", self.toggle_hint_mode)
        self.hint_button.setObjectName("chip")
        self.hint_button.setCheckable(True)
        self.hint_button.setToolTip("Paint optional color dots/strokes to guide B&W colorization.")
        self.hint_button.setVisible(False)
        self.roi_button = self.button(preview_header, "Select ROI", self.toggle_roi_mode)
        self.roi_button.setObjectName("chip")
        self.roi_button.setCheckable(True)
        self.roi_button.setToolTip("Draw a Region of Interest (drag inside to move, handles to resize, right-click for presets).")
        self.roi_zoom_button = self.button(preview_header, "Zoom ROI", self.compare_zoom_to_roi)
        self.roi_zoom_button.setObjectName("chip")
        self.roi_zoom_button.setToolTip("Zoom and center the preview on the active ROI (double-click to fit).")
        self.roi_zoom_button.setVisible(False)
        self.roi_clear_button = self.button(preview_header, "Clear ROI", self.clear_active_roi)
        self.roi_clear_button.setObjectName("chip")
        self.roi_clear_button.setToolTip("Clear the active Region of Interest for this image.")
        self.roi_clear_button.setVisible(False)
        self.view_mode_button = self.button(preview_header, "View: Split", self.toggle_view_mode)
        self.view_mode_button.setObjectName("chip")
        self.view_mode_button.setToolTip("Toggle between split slider and synchronized side-by-side comparison.")
        self.view_mode_button.setVisible(False)
        self.export_compare_button = self.button(preview_header, "Export split…", self.export_comparison)
        self.export_compare_button.setObjectName("chip")
        self.export_compare_button.setToolTip("Save the current Split or Side-by-side comparison with model badges as one image.")
        self.export_compare_button.setVisible(False)
        self.compare_button = self.button(preview_header, "Compare models", self.open_compare_dialog)
        self.compare_button.setObjectName("chip")
        self.compare_button.setToolTip("Run multiple downloaded upscalers or colorizers on the selected image and compare results.")
        preview.addLayout(preview_header)

        self.compare_bar = QWidget()
        self.compare_bar.setObjectName("transparent")
        cmp_layout = QHBoxLayout(self.compare_bar)
        cmp_layout.setContentsMargins(0, 0, 0, 2)
        cmp_layout.setSpacing(8)
        cmp_layout.addWidget(label("Left", "muted"))
        self.compare_left = QComboBox()
        self.compare_left.setAccessibleName("Left comparison image")
        self.compare_left.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.compare_left.setMinimumContentsLength(14)
        self.compare_left.currentIndexChanged.connect(self._compare_selection_changed)
        cmp_layout.addWidget(self.compare_left, 1)
        self.swap_button = self.button(cmp_layout, "⇄", self.swap_comparison)
        self.swap_button.setObjectName("iconBtn")
        self.swap_button.setAccessibleName("Swap left and right images")
        self.swap_button.setToolTip("Swap left and right comparison images.")
        cmp_layout.addWidget(label("Right", "muted"))
        self.compare_right = QComboBox()
        self.compare_right.setAccessibleName("Right comparison image")
        self.compare_right.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.compare_right.setMinimumContentsLength(14)
        self.compare_right.currentIndexChanged.connect(self._compare_selection_changed)
        cmp_layout.addWidget(self.compare_right, 1)
        self.compare_bar.setVisible(False)
        preview.addWidget(self.compare_bar)

        self.hint_bar = QWidget()
        self.hint_bar.setObjectName("transparent")
        hint_layout = QHBoxLayout(self.hint_bar)
        hint_layout.setContentsMargins(0, 0, 0, 2)
        hint_layout.setSpacing(6)
        hint_layout.addWidget(label("Color", "muted"))
        self.hint_color_btn = QPushButton("")
        self.hint_color_btn.setFixedSize(28, 22)
        self.hint_color_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.hint_color_btn.setAccessibleName("Pick custom hint color")
        self.hint_color_btn.setToolTip("Click to choose any custom color (or Alt+click on the preview).")
        self.hint_color_btn.clicked.connect(self.pick_hint_color)
        hint_layout.addWidget(self.hint_color_btn)
        self._swatch_buttons = []
        for cname, chex in HINT_PALETTE:
            sw = QPushButton("")
            sw.setFixedSize(18, 18)
            sw.setCursor(Qt.CursorShape.PointingHandCursor)
            sw.setToolTip(cname)
            sw.setAccessibleName(f"Preset color {cname}")
            sw.setStyleSheet(
                f"QPushButton {{ background: {chex}; border: 1px solid #484f6e; border-radius: 9px; "
                f"padding: 0; min-height: 0; }} QPushButton:hover {{ border: 2px solid #ffffff; }}"
            )
            sw.clicked.connect(lambda _=False, hx=chex: self._set_hint_color(QColor(hx)))
            hint_layout.addWidget(sw)
            self._swatch_buttons.append(sw)
        self.hint_eraser_btn = self.button(hint_layout, "Eraser", self.toggle_hint_eraser)
        self.hint_eraser_btn.setObjectName("chip")
        self.hint_eraser_btn.setCheckable(True)
        self.hint_eraser_btn.setToolTip("Erase parts of color hint strokes or dots (shortcut: E, B for brush).")
        self.hint_size_label = label("Brush 16px", "muted")
        hint_layout.addWidget(self.hint_size_label)
        self.hint_size = QSlider(Qt.Orientation.Horizontal)
        self.hint_size.setRange(2, 128)
        self.hint_size.setValue(16)
        self.hint_size.setMinimumWidth(85)
        self.hint_size.setMaximumWidth(150)
        self.hint_size.setAccessibleName("Color hint brush size")
        self.hint_size.setToolTip("Hint brush radius in source pixels (also Ctrl+scroll or [ ] keys).")
        self.hint_size.valueChanged.connect(self._on_hint_radius_slider)
        hint_layout.addWidget(self.hint_size)
        self.hint_show = QCheckBox("Show")
        self.hint_show.setChecked(True)
        self.hint_show.setToolTip("Show or hide color hint markers on the preview.")
        self.hint_show.toggled.connect(lambda on: self.compare.set_show_hints(on))
        hint_layout.addWidget(self.hint_show)
        hint_layout.addStretch()
        self.hint_undo_btn = self.button(hint_layout, "Undo", lambda: self.compare.undo_color_hint())
        self.hint_undo_btn.setObjectName("chip")
        self.hint_undo_btn.setToolTip("Undo last color hint stroke (Ctrl+Z).")
        self.hint_clear_btn = self.button(hint_layout, "Clear hints", self.clear_active_hints)
        self.hint_clear_btn.setObjectName("chip")
        self.hint_clear_btn.setToolTip("Remove all color hints for this image (right-click a dot to remove one).")
        self.hint_bar.setVisible(False)
        preview.addWidget(self.hint_bar)
        layout.addWidget(frame, 2)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.setObjectName("transparent")
        self.splitter.setChildrenCollapsible(False)
        self.queue_panel = QWidget()
        self.queue_panel.setObjectName("transparent")
        self.queue_panel.setMinimumWidth(185)
        queue_layout = QVBoxLayout(self.queue_panel)
        queue_layout.setContentsMargins(0, 0, 0, 0)
        queue_layout.setSpacing(6)
        self.queue_heading = label("Queue", "muted")
        self.queue_heading.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        queue_layout.addWidget(self.queue_heading)
        self.queue = QListWidget()
        self.queue.setAccessibleName("Image queue")
        self.queue.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.queue.currentRowChanged.connect(self._queue_row_changed)
        self.remove_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Delete), self.queue)
        self.remove_shortcut.setContext(Qt.ShortcutContext.WidgetShortcut)
        self.remove_shortcut.activated.connect(self.remove_selected)
        queue_layout.addWidget(self.queue, 1)
        queue_actions = QHBoxLayout()
        queue_actions.setSpacing(6)
        self.remove_button = self.button(queue_actions, "Remove", self.remove_selected)
        self.remove_button.setToolTip("Remove the selected image from the queue.")
        queue_actions.addStretch()
        queue_layout.addLayout(queue_actions)
        self.compare = Comparison()
        self.compare.view_changed.connect(self._update_preview_info)
        self.compare.roi_changed.connect(self._on_roi_changed)
        self.compare.roi_mode_changed.connect(self._on_roi_mode_changed)
        self.compare.roi_action.connect(self._on_roi_action)
        self.compare.hints_changed.connect(self._on_hints_changed)
        self.compare.hint_mode_changed.connect(self._on_hint_mode_changed)
        self.compare.hint_eraser_changed.connect(self._on_hint_eraser_changed)
        self.compare.hint_color_picked.connect(self._set_hint_color)
        self.compare.hint_radius_changed.connect(self._on_hint_radius_from_preview)
        self._update_hint_color_swatch(self.compare.hint_color)
        self.splitter.addWidget(self.queue_panel)
        self.splitter.addWidget(self.compare)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.queue_panel.setVisible(False)
        preview.addWidget(self.splitter, 1)

        self.preview_info = label("", "muted")
        self.preview_info.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.preview_info.setVisible(False)
        preview.addWidget(self.preview_info)

        export = QHBoxLayout()
        layout.addLayout(export)
        self.save_as = self.button(export, "Save", self.save_copy)
        self.save_all = self.button(export, "Save all", self.save_all_copies)
        self.save_all.setVisible(False)
        self.clear = self.button(export, "Clear", self.clear_result)
        self.clear.setToolTip("Clear the image and its results from the preview.")
        export.addStretch()
        actions = QHBoxLayout()
        layout.addLayout(actions)
        actions.addStretch()
        export.addWidget(label("Output format", "muted"))
        self.format = QComboBox()
        self.format.addItems(FORMATS)
        export.addWidget(self.format)
        self.encoding_label = label("PNG compression", "muted")
        export.addWidget(self.encoding_label)
        self.encoding = QComboBox()
        self.encoding.setAccessibleName("Export encoding")
        export.addWidget(self.encoding)
        self.update_encoding()
        self.cancel = self.button(actions, "Cancel", self.stop)
        self.start = self.button(actions, "Enhance image", lambda: self.run(False))
        self.start.setObjectName("primary")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        layout.addWidget(self.bar)
        self.status = label("Open images to begin.", "muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self._restore_settings()

        self.device.currentIndexChanged.connect(self.refresh)
        self.tree.toggled.connect(self.refresh)
        self.dejpeg.toggled.connect(self.refresh)
        self.bg_remove.toggled.connect(self.refresh)
        self.bg_model.currentTextChanged.connect(self.refresh)
        self.colorize.toggled.connect(self.refresh)
        self.colorize_model.currentTextChanged.connect(self.refresh)
        self.color_strength.valueChanged.connect(self.refresh)
        self.faces.toggled.connect(self.refresh)
        self.face_model.currentTextChanged.connect(self.refresh)
        self.face_strength.valueChanged.connect(self.refresh)
        self.face_fidelity.valueChanged.connect(self.refresh)
        self.denoise.valueChanged.connect(self.refresh)
        self.engine.currentTextChanged.connect(self.model_changed)
        self.scale.currentTextChanged.connect(self.refresh)
        self.format.currentTextChanged.connect(self.update_encoding)
        self.encoding.currentTextChanged.connect(self.refresh)
        self.refresh()
        self.resize(min(1080, available.width() - 24), min(820, available.height() - 48))

    @staticmethod
    def button(layout, title, action):
        button = QPushButton(title)
        button.clicked.connect(action)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(button)
        return button

    def _populate_engine_combo(self):
        self.engine.clear()
        self.engine.addItems(MODELS)
        for index, profile in enumerate(MODELS):
            dev = "CPU" if profile in CV_MODELS and not self.opencl_name else "Auto"
            summary, details = vram_info(profile, dev, ModelOptions())
            purpose = model_purpose(profile)
            tip = summary + "\n" + details
            if purpose:
                self.engine.setItemData(index, purpose, ROLE_PURPOSE)
                tip = f"Best for: {purpose[0]}\n{tip}"
            self.engine.setItemData(index, tip, Qt.ItemDataRole.ToolTipRole)

    def _update_model_purpose_badge(self, profile):
        purpose = model_purpose(profile)
        if purpose == self._last_purpose_key:
            return
        self._last_purpose_key = purpose
        if not purpose:
            self.model_purpose_badge.setVisible(False)
            self.model_purpose_badge.setText("")
            return
        tag_text, kind = purpose
        bg, border, fg = PURPOSE_STYLES.get(kind, PURPOSE_STYLES["custom"])
        self.model_purpose_badge.setText(tag_text)
        self.model_purpose_badge.setToolTip(f"Best for: {tag_text}")
        self.model_purpose_badge.setStyleSheet(
            f"background: {bg}; color: {fg}; border: 1px solid {border}; "
            f"border-radius: 7px; padding: 1px 8px; font-size: 11px; font-weight: 600;"
        )
        self.model_purpose_badge.setVisible(True)

    def _reload_engine_combo(self, select_profile=None):
        previous = self.engine.currentText()
        refresh_custom_models()
        self.engine.blockSignals(True)
        self._populate_engine_combo()
        target = select_profile if (select_profile and select_profile in MODELS) else (
            previous if previous in MODELS else next(iter(MODELS))
        )
        self.engine.setCurrentText(target)
        self.engine.blockSignals(False)
        if target != previous:
            self.model_changed(target)
        else:
            self.refresh()

    def _apply_scale_choices(self, profile, keep_scale=None):
        cv = profile in CV_MODELS
        self.device.blockSignals(True)
        self.device.setItemText(2, "GPU (OpenCL)" if cv else "GPU (CUDA)")
        self.device.setItemData(2, "OpenCL" if cv else "CUDA")
        self.device.model().item(2).setEnabled(not cv or bool(self.opencl_name))
        if cv and self.device.currentData() == "OpenCL" and not self.opencl_name:
            self.device.setCurrentText("CPU")
        self.device.blockSignals(False)
        self.scale.blockSignals(True)
        self.scale.clear()
        if is_fixed_scale(profile):
            self.scale.addItem(f"{native_scale(profile)}×")
        else:
            self.scale.addItems(FLEX_SCALES)
            if keep_scale and keep_scale in FLEX_SCALES:
                self.scale.setCurrentText(keep_scale)
            elif profile == "RealESRGAN_x2plus":
                self.scale.setCurrentText("2×")
            elif profile in CUSTOM_MODELS:
                ns = f"{native_scale(profile)}×"
                self.scale.setCurrentText(ns if ns in FLEX_SCALES else "4×")
            else:
                self.scale.setCurrentText("4×")
        self.scale.blockSignals(False)

    def _restore_settings(self):
        data = load_settings(self._settings_path)
        if not data:
            return
        widgets = (self.engine, self.scale, self.device, self.format, self.encoding,
                   self.tree, self.dejpeg, self.denoise, self.faces, self.face_model,
                   self.face_strength, self.face_fidelity, self.bg_remove, self.bg_model,
                   self.colorize, self.colorize_model, self.color_strength)
        for w in widgets:
            w.blockSignals(True)
        try:
            folder_raw = data.get("folder")
            if isinstance(folder_raw, str) and Path(folder_raw).is_dir():
                self.folder = Path(folder_raw)
            open_raw = data.get("open_folder")
            if isinstance(open_raw, str) and Path(open_raw).is_dir():
                self.open_folder = Path(open_raw)
            raw_opts = data.get("profile_options")
            if isinstance(raw_opts, dict):
                self.profile_options = {
                    str(k): decode_model_options(v) for k, v in raw_opts.items()
                }
            self.post_options = decode_post_options(data.get("post_options"))
            self.target_size = decode_target_size(data.get("target_size"))
            self.export_options = decode_export_options(data.get("export_options"))

            profile = data.get("engine")
            if isinstance(profile, str) and profile in MODELS:
                self.engine.setCurrentText(profile)
            cur_profile = self.engine.currentText()
            self._apply_scale_choices(cur_profile, keep_scale=data.get("scale"))
            dev_val = data.get("device")
            if isinstance(dev_val, str):
                idx = self.device.findData(dev_val)
                if idx >= 0 and self.device.model().item(idx).isEnabled():
                    self.device.setCurrentIndex(idx)
            fmt = data.get("format")
            if isinstance(fmt, str) and fmt in FORMATS:
                self.format.setCurrentText(fmt)
            self.update_encoding()
            enc = data.get("encoding")
            if isinstance(enc, str) and self.encoding.findText(enc) >= 0:
                self.encoding.setCurrentText(enc)

            if isinstance(data.get("denoise"), int):
                self.denoise.setValue(max(0, min(10, data["denoise"])))
            self.tree.setChecked(bool(data.get("tree", False)))
            self.dejpeg.setChecked(bool(data.get("dejpeg", False)))
            self.faces.setChecked(bool(data.get("faces", False)))
            f_mod = data.get("face_model")
            if isinstance(f_mod, str) and f_mod in FACE_MODELS:
                self.face_model.setCurrentText(f_mod)
            if isinstance(data.get("face_strength"), int):
                self.face_strength.setValue(max(0, min(100, data["face_strength"])))
            if isinstance(data.get("face_fidelity"), int):
                self.face_fidelity.setValue(max(0, min(10, data["face_fidelity"])))
            self.bg_remove.setChecked(bool(data.get("bg_remove", False)))
            b_mod = data.get("bg_model")
            if isinstance(b_mod, str) and b_mod in BG_MODELS:
                self.bg_model.setCurrentText(b_mod)
            self.colorize.setChecked(bool(data.get("colorize", False)))
            c_mod = data.get("colorize_model")
            if isinstance(c_mod, str) and c_mod in COLORIZERS:
                self.colorize_model.setCurrentText(c_mod)
            if isinstance(data.get("color_strength"), int):
                self.color_strength.setValue(max(0, min(100, data["color_strength"])))
            side = bool(data.get("side_by_side", False))
            self.compare.set_side_by_side(side)
            self.view_mode_button.setText("View: Side-by-side" if side else "View: Split")
        finally:
            for w in widgets:
                w.blockSignals(False)

    def _save_settings(self):
        payload = {
            "engine": self.engine.currentText(),
            "scale": self.scale.currentText(),
            "device": self.device.currentData(),
            "format": self.format.currentText(),
            "encoding": self.encoding.currentText(),
            "denoise": self.denoise.value(),
            "tree": self.tree.isChecked(),
            "dejpeg": self.dejpeg.isChecked(),
            "faces": self.faces.isChecked(),
            "face_model": self.face_model.currentText(),
            "face_strength": self.face_strength.value(),
            "face_fidelity": self.face_fidelity.value(),
            "bg_remove": self.bg_remove.isChecked(),
            "bg_model": self.bg_model.currentText(),
            "colorize": self.colorize.isChecked(),
            "colorize_model": self.colorize_model.currentText(),
            "color_strength": self.color_strength.value(),
            "side_by_side": self.compare.side_by_side,
            "folder": str(self.folder),
            "open_folder": str(self.open_folder),
            "profile_options": {k: encode_dataclass(v) for k, v in self.profile_options.items()},
            "post_options": encode_dataclass(self.post_options),
            "target_size": encode_dataclass(self.target_size),
            "export_options": encode_dataclass(self.export_options),
        }
        save_settings(payload, self._settings_path)

    def _meta_for(self, path):
        if path is None:
            return None
        try:
            mtime = path.stat().st_mtime_ns
        except OSError:
            return None
        cache_key = (path, mtime)
        if cache_key not in self._meta_cache:
            if len(self._meta_cache) > 256:
                self._meta_cache.clear()
            self._meta_cache[cache_key] = _probe_image_meta(path)
        return self._meta_cache[cache_key]

    def update_encoding(self):
        presets = ENCODING.get(self.format.currentText(), {})
        self.encoding.blockSignals(True)
        self.encoding.clear()
        self.encoding.addItems(list(presets))
        self.encoding.blockSignals(False)
        fmt = self.format.currentText()
        caption = f"{fmt} compression" if fmt in ("PNG", "TIFF", "TGA") else f"{fmt} encoding"
        hint = ("PNG compression only changes file size and encoding time. Upscaling and image quality stay the same."
                if fmt == "PNG" else f"Controls how the finished image is encoded as {fmt}.")
        self.encoding_label.setText(caption)
        self.encoding_label.setToolTip(hint)
        self.encoding_label.setVisible(bool(presets))
        self.encoding.setAccessibleName(caption)
        self.encoding.setToolTip(hint)
        self.encoding.setVisible(bool(presets))
        if hasattr(self, "start") and not self.format.signalsBlocked():
            self.refresh()

    def toggle_fullscreen(self):
        if self.isFullScreen():
            if self.maximized_before_fullscreen:
                self.showMaximized()
            else:
                self.showNormal()
        else:
            self.maximized_before_fullscreen = self.isMaximized()
            self.showFullScreen()

    def paste_from_clipboard(self):
        if self.worker or isinstance(QApplication.focusWidget(), QLineEdit):
            return
        mime = QApplication.clipboard().mimeData()
        if mime is None:
            return
        if mime.hasUrls():
            local = [u.toLocalFile() for u in mime.urls() if u.isLocalFile()]
            if local:
                self.add_files(local)
                return
        if mime.hasImage():
            qimg = QApplication.clipboard().image()
            if not qimg.isNull():
                self._clip_counter += 1
                dest = Path(self.previews.name) / f"clipboard_{self._clip_counter}.png"
                if qimg.save(str(dest), "PNG"):
                    self.add_files([dest])
                    self.status.setText(f"Pasted image from clipboard ({qimg.width()}×{qimg.height()}).")
                    return
        self.status.setText("Clipboard does not contain an image or file.")

    def copy_result_to_clipboard(self):
        if isinstance(QApplication.focusWidget(), QLineEdit):
            return
        _, path = self._displayed_result(self.selection())
        if path is None or not path.is_file():
            self.status.setText("No enhanced result to copy yet.")
            return
        try:
            pil = _open_rgba(path, full=True)
            raw = pil.tobytes()
            qimg = QImage(raw, pil.width, pil.height, pil.width * 4, QImage.Format.Format_RGBA8888).copy()
            QApplication.clipboard().setImage(qimg)
            self.status.setText(f"Copied result to clipboard ({pil.width}×{pil.height}).")
        except Exception as exc:
            self.status.setText(f"Copy failed: {exc}")

    def open_checkpoints_dialog(self):
        if self.worker:
            return
        dialog = CheckpointsDialog(self)
        dialog.exec()
        if dialog.models_changed:
            self._reload_engine_combo(select_profile=dialog.imported_profile)
            self._save_settings()

    def open_export_adjust(self):
        if self.worker:
            return
        profile = self.engine.currentText()
        sample_model = checkpoint(profile).stem
        dialog = ExportAdjustDialog(
            self,
            self.post_options,
            self.target_size,
            self.export_options,
            sample_model=sample_model,
            sample_scale=_parse_scale(self.scale.currentText()),
            sample_fmt=self.format.currentText(),
            colorized=self.colorize.isChecked(),
            bg_removed=self.bg_remove.isChecked(),
        )
        if dialog.exec():
            self.post_options = dialog.post_options()
            self.target_size = dialog.target_size()
            self.export_options = dialog.export_options()
            self._save_settings()
            self.refresh()

    def edit_options(self):
        profile = self.engine.currentText()
        native = native_scale(profile)
        is_onnx = profile == ILLUSTRATION or (
            profile in CUSTOM_MODELS and CUSTOM_MODELS[profile].suffix.lower() == ".onnx"
        )
        cur_scale = _parse_scale(self.scale.currentText(), native)
        needs_resize = self.target_size.is_custom() or cur_scale != native
        dialog = ModelDialog(
            self, profile, self.profile_options.get(profile, ModelOptions()),
            profile not in CV_MODELS and not is_onnx,
            self.device.currentData(), needs_resize, is_onnx,
        )
        if profile not in CV_MODELS and not is_onnx:
            import torch
            reason = ""
            if not supports_cuda_half(profile):
                reason = "This architecture supports full precision only in the current backend."
            elif self.device.currentData() == "CPU":
                reason = "Select Auto or GPU (CUDA) to use FP16."
            elif not torch.cuda.is_available():
                reason = "A CUDA-enabled PyTorch build and a compatible NVIDIA GPU are required."
            dialog.half.setEnabled(not reason)
            dialog.half.setToolTip(reason or "Run model weights and inference in FP16 on the NVIDIA GPU.")
            if reason:
                dialog.half.setText("FP16 unavailable")
                explanation = QLabel(reason)
                explanation.setWordWrap(True)
                explanation.setObjectName("muted")
                dialog.layout().insertRow(dialog.layout().getWidgetPosition(dialog.half)[0] + 1, explanation)
        if dialog.exec():
            self.profile_options[profile] = dialog.options()
            self._save_settings()
            self.refresh()

    def model_changed(self, profile):
        cv = profile in CV_MODELS
        self._apply_scale_choices(profile)
        self.device.blockSignals(True)
        self.device.setCurrentText("Auto" if (not cv or self.opencl_name) else "CPU")
        self.device.blockSignals(False)
        self.refresh()

    def toggle_roi_mode(self, checked):
        source = self.selection()
        if self.worker or source is None:
            self.roi_button.blockSignals(True)
            self.roi_button.setChecked(False)
            self.roi_button.blockSignals(False)
            return
        if checked:
            self.compare.set_roi_mode(True)
            self.status.setText("Drag on the preview to select a Region of Interest (Esc to cancel).")
        else:
            self.compare.set_roi_mode(False)

    def _on_roi_mode_changed(self, active):
        self.roi_button.blockSignals(True)
        self.roi_button.setChecked(active)
        self.roi_button.blockSignals(False)

    def _on_roi_changed(self, roi):
        source = self.selection()
        if source is None:
            return
        if roi is None:
            self.rois.pop(source, None)
            self.compare_pair.pop(source, None)
            self.status.setText("ROI cleared.")
        else:
            self.rois[source] = roi
            self.compare_pair.pop(source, None)
            self.status.setText(
                f"ROI: {roi[2] - roi[0]}×{roi[3] - roi[1]} px at ({roi[0]}, {roi[1]}) · "
                "Drag to move/resize · Right-click for presets"
            )
        self.refresh()

    def compare_zoom_to_roi(self):
        if self.selection() is not None:
            self.compare.zoom_to_roi()

    def _on_roi_action(self, action):
        if self.worker is not None:
            return
        if action == "enhance" and self.start.isEnabled():
            self.run(False)
        elif action == "compare":
            self.open_compare_dialog()
        elif action == "edit":
            self.edit_active_roi()
        elif action == "clear":
            self.clear_active_roi()

    def edit_active_roi(self):
        source = self.selection()
        if self.worker or source is None:
            return
        meta = self._meta_for(source)
        if not meta:
            return
        dlg = EditRoiDialog(self, self.rois.get(source), (meta[0], meta[1]))
        if dlg.exec():
            self._on_roi_changed(dlg.roi())

    def clear_active_roi(self):
        source = self.selection()
        if self.worker or source is None:
            return
        self.rois.pop(source, None)
        self.compare_pair.pop(source, None)
        self.compare.clear_roi(emit=False)
        self.status.setText("ROI cleared.")
        self.refresh()

    def _update_hint_color_swatch(self, qc):
        self.hint_color_btn.setStyleSheet(
            f"QPushButton {{ background: {qc.name()}; border: 2px solid #eef0fa; border-radius: 6px; "
            f"padding: 0; min-height: 0; }} QPushButton:hover {{ border-color: #b6a5ff; }}"
        )

    def _set_hint_color(self, qc):
        if qc is None or not qc.isValid():
            return
        self.compare.set_hint_color(qc)
        self._update_hint_color_swatch(qc)
        if self.compare.hint_eraser:
            self.compare.set_hint_eraser(False)

    def _refresh_hint_size_label(self):
        tool = "Eraser" if self.compare.hint_eraser else "Brush"
        self.hint_size_label.setText(f"{tool} {self.hint_size.value()}px")

    def toggle_hint_eraser(self, checked):
        self.compare.set_hint_eraser(bool(checked))

    def _on_hint_eraser_changed(self, active):
        self.hint_eraser_btn.blockSignals(True)
        self.hint_eraser_btn.setChecked(active)
        self.hint_eraser_btn.blockSignals(False)
        self._refresh_hint_size_label()
        if self.compare.hint_mode:
            self.status.setText(
                "Eraser active: drag over color hints to erase · B switches to brush · Ctrl+scroll resizes · Ctrl+Z undo."
                if active else
                "Brush active: click or drag to place color hints · E toggles eraser · Alt+click picks color · Ctrl+Z undo."
            )

    def pick_hint_color(self):
        chosen = QColorDialog.getColor(self.compare.hint_color, self, "Choose hint color")
        if chosen.isValid():
            self._set_hint_color(chosen)

    def _on_hint_radius_slider(self, value):
        self._refresh_hint_size_label()
        self.compare.set_hint_radius(value, emit=False)

    def _on_hint_radius_from_preview(self, value):
        self.hint_size.blockSignals(True)
        self.hint_size.setValue(value)
        self.hint_size.blockSignals(False)
        self._refresh_hint_size_label()

    def toggle_hint_mode(self, checked):
        source = self.selection()
        if self.worker or source is None:
            self.hint_button.blockSignals(True)
            self.hint_button.setChecked(False)
            self.hint_button.blockSignals(False)
            return
        if checked:
            if not self.colorize.isChecked():
                self.colorize.blockSignals(True)
                self.colorize.setChecked(True)
                self.colorize.blockSignals(False)
            self.compare.set_hint_mode(True)
            self.status.setText(
                "Click or drag to place color hints · Right-click a hint to erase · "
                "Alt+click picks color · Ctrl+scroll resizes brush · Esc finishes."
            )
            self.refresh()
        else:
            self.compare.set_hint_mode(False)
            self.refresh()

    def _on_hint_mode_changed(self, active):
        self.hint_button.blockSignals(True)
        self.hint_button.setChecked(active)
        self.hint_button.blockSignals(False)
        self.hint_bar.setVisible(active and self.selection() is not None)

    def _on_hints_changed(self, hints):
        source = self.selection()
        if source is None:
            return
        norm = tuple(hints) if hints else ()
        n_col = count_color_hints(norm)
        if norm and n_col:
            self.color_hints[source] = norm
            self.status.setText(f"{n_col} color hint{'s' if n_col != 1 else ''} ready. Click Enhance or Compare models.")
        else:
            self.color_hints.pop(source, None)
            self.status.setText("Color hints cleared.")
        self.compare_pair.pop(source, None)
        self.refresh()

    def _undo_hint_shortcut(self):
        if self.worker is None and self.compare.hint_mode and not isinstance(QApplication.focusWidget(), QLineEdit):
            self.compare.undo_color_hint()

    def clear_active_hints(self):
        source = self.selection()
        if self.worker or source is None:
            return
        if source in self.color_hints:
            self.compare.clear_color_hints(emit=True, record_undo=True)
        else:
            self.compare.clear_color_hints(emit=False)
            self.refresh()

    def _queue_row_changed(self, *_):
        if self.compare.roi_mode:
            self.compare.set_roi_mode(False)
        self.compare.clear_hint_history()
        self.refresh()

    def _prune_unused_previews(self, candidates):
        active = set(self.results.values())
        for path in candidates:
            if path not in active:
                _unlink_preview(path)

    def remove_selected(self):
        if self.worker or not self.sources:
            return
        row = self.queue.currentRow()
        if not (0 <= row < len(self.sources)):
            row = 0
        source = self.sources.pop(row)
        self.queue.blockSignals(True)
        self.queue.takeItem(row)
        if self.sources:
            self.queue.setCurrentRow(min(row, len(self.sources) - 1))
        self.queue.blockSignals(False)
        removed = [path for key, path in self.results.items() if key[0] == source]
        self.results = {key: path for key, path in self.results.items() if key[0] != source}
        self.timings = {key: sec for key, sec in self.timings.items() if key[0] != source}
        self.errors = {key: err for key, err in self.errors.items() if key[0] != source}
        self.compare_pair.pop(source, None)
        self.source_roots.pop(source, None)
        self.rois.pop(source, None)
        self.color_hints.pop(source, None)
        self._prune_unused_previews(removed)
        self.refresh()
        if not self.sources:
            self.bar.setValue(0)
            self.status.setText("Open images to begin.")
        else:
            count = len(self.sources)
            self.status.setText(f"{count} image{'s' if count != 1 else ''} in queue.")

    def clear_result(self):
        if self.worker:
            return
        old_paths = list(self.results.values())
        self.results = {}
        self.timings = {}
        self.errors = {}
        self.compare_pair = {}
        self.source_roots = {}
        self.rois = {}
        self.color_hints = {}
        self.sources = []
        self.active_source = None
        self.compare.clear_roi(emit=False)
        self.compare.clear_color_hints(emit=False)
        self.compare.set_hint_mode(False)
        self.queue.blockSignals(True)
        self.queue.clear()
        self.queue.blockSignals(False)
        self._prune_unused_previews(old_paths)
        self.refresh()
        self.bar.setValue(0)
        self.status.setText("Open images to begin.")

    def _cached_keys_for(self, source):
        if source is None:
            return []
        return [key for key, path in self.results.items() if key[0] == source and path and path.is_file()]

    def _resolve_compare_pair(self, source, current_key, cached_keys):
        valid = set(cached_keys)
        default_right = current_key if current_key in valid else (cached_keys[-1] if len(cached_keys) >= 2 else None)
        if source in self.compare_pair:
            left_key, right_key = self.compare_pair[source]
            if left_key is None and right_key is None:
                return None, None
            if left_key is not None and left_key not in valid:
                left_key = None
            if right_key is not None and right_key not in valid:
                right_key = default_right
            return left_key, right_key
        return None, (current_key if current_key in valid else None)

    def _displayed_result(self, source):
        if source is None:
            return None, None
        cached_keys = self._cached_keys_for(source)
        current_key = self.key(source)
        left_key, right_key = self._resolve_compare_pair(source, current_key, cached_keys)
        for candidate in (right_key, left_key, current_key):
            if candidate is not None:
                path = self.results.get(candidate)
                if path and path.is_file():
                    return candidate, path
        return None, None

    def toggle_view_mode(self):
        side = not self.compare.side_by_side
        self.compare.set_side_by_side(side)
        self.view_mode_button.setText("View: Side-by-side" if side else "View: Split")

    def export_comparison(self):
        source = self.selection()
        if source is None:
            return
        current_key = self.key(source)
        left_path, right_path, cmp_labels, _, slot_rois = self._sync_compare_bar(source, current_key)
        if left_path is None or right_path is None:
            return
        mode_tag = "sidebyside" if self.compare.side_by_side else "split"
        default_name = f"{source.stem}_{mode_tag}.png"
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export comparison image", str(self.folder / default_name),
            "PNG (*.png);;JPEG (*.jpg *.jpeg);;WebP (*.webp)",
        )
        if not filename:
            return
        try:
            dest = render_comparison_image(
                left_path, right_path, filename,
                side_by_side=self.compare.side_by_side,
                fraction=self.compare.fraction,
                labels=cmp_labels,
                base_path=source if any(slot_rois) else None,
                slot_rois=slot_rois,
            )
            self.folder = dest.parent
            self.status.setText(f"Saved comparison: {dest}")
        except Exception as exc:
            self.status.setText(f"Export comparison failed: {exc}")

    def _compare_selection_changed(self, *_):
        source = self.selection()
        if source is None or self.compare_left.count() == 0 or self.compare_right.count() == 0:
            return
        left_key = self.compare_left.currentData()
        right_key = self.compare_right.currentData()
        current_key = self.key(source)
        if left_key is None and right_key == current_key:
            self.compare_pair.pop(source, None)
        else:
            self.compare_pair[source] = (left_key, right_key)
        self.refresh()

    def swap_comparison(self):
        source = self.selection()
        if source is None:
            return
        cached_keys = self._cached_keys_for(source)
        if not cached_keys:
            return
        left_key, right_key = self._resolve_compare_pair(source, self.key(source), cached_keys)
        self.compare_pair[source] = (right_key, left_key)
        self.refresh()

    def _sync_compare_bar(self, source, current_key):
        cached_keys = self._cached_keys_for(source)
        show_bar = source is not None and len(cached_keys) >= 2
        self.compare_bar.setVisible(show_bar)
        left_key, right_key = self._resolve_compare_pair(source, current_key, cached_keys)
        labels_by_key = {k: _format_result_label(k, cached_keys, self.timings) for k in cached_keys}
        if show_bar:
            left_items = [("Original", None)] + [(labels_by_key[k], k) for k in cached_keys]
            right_items = [(labels_by_key[k], k) for k in cached_keys] + [("Original", None)]
            for box, entries, selected in ((self.compare_left, left_items, left_key),
                                           (self.compare_right, right_items, right_key)):
                box.blockSignals(True)
                box.clear()
                target_idx = 0
                for idx, (text, data) in enumerate(entries):
                    box.addItem(text, data)
                    box.setItemData(idx, text, Qt.ItemDataRole.ToolTipRole)
                    if data == selected:
                        target_idx = idx
                box.setCurrentIndex(target_idx)
                box.blockSignals(False)
        left_roi = _key_roi(left_key)
        right_roi = _key_roi(right_key)
        left_path = source if left_key is None else self.results.get(left_key)
        right_path = source if (right_key is None and left_key is not None) else (
            self.results.get(right_key) if right_key is not None else None
        )
        left_lbl = "Original" if left_key is None else labels_by_key.get(left_key, "")
        right_lbl = ("Original" if right_key is None else labels_by_key.get(right_key, "")) if right_path is not None else ""
        return left_path, right_path, (left_lbl, right_lbl), labels_by_key, (left_roi, right_roi)

    def _build_settings(self, *, profile=None, scale_text=None, denoise=None,
                        color_on=None, color_model=None, color_strength=None,
                        roi=None, color_hints=None):
        prof = profile if profile is not None else self.engine.currentText()
        sc_txt = scale_text if scale_text is not None else self.scale.currentText()
        den = denoise if denoise is not None else (self.denoise.value() / 10.0 if prof == "Photos" else 1.0)
        faces = self.faces.isChecked()
        f_mod = self.face_model.currentText() if faces else ""
        f_str = self.face_strength.value() if faces else 100
        f_fid = self.face_fidelity.value() if (faces and has_fidelity(f_mod)) else 5
        c_on = self.colorize.isChecked() if color_on is None else bool(color_on)
        c_mod = (color_model if color_model is not None else self.colorize_model.currentText()) if c_on else ""
        c_str = (color_strength if color_strength is not None else self.color_strength.value()) if c_on else 100
        c_hints = tuple(color_hints) if (c_on and color_hints) else ()
        bg_on = self.bg_remove.isChecked()
        bg_mod = self.bg_model.currentText() if bg_on else ""
        norm_target = self.target_size if self.target_size.is_custom() else TargetSize()
        export_key = (self.export_options.preserve_metadata, self.export_options.naming_pattern)
        return (
            prof, sc_txt, self.format.currentText(), den,
            faces, self.tree.isChecked(),
            self.profile_options.get(prof, ModelOptions()),
            self.encoding.currentText(),
            c_on, c_mod, c_str,
            f_mod, f_str, f_fid,
            self.dejpeg.isChecked(),
            bg_on, bg_mod,
            norm_target, self.post_options, export_key,
            roi,
            c_hints,
        )

    @staticmethod
    def _with_roi(settings, roi, hints=()):
        c_on = settings[8]
        return (*settings[:20], roi, tuple(hints) if (c_on and hints) else ())

    def open_compare_dialog(self):
        source = self.selection()
        if self.worker or source is None:
            return
        preferred_scale = _parse_scale(self.scale.currentText())
        denoise = self.denoise.value() / 10.0
        faces = self.faces.isChecked()
        face_model = self.face_model.currentText()
        tree = self.tree.isChecked()
        dejpeg = self.dejpeg.isChecked()
        bg_on = self.bg_remove.isChecked()
        bg_model = self.bg_model.currentText()
        color_on = self.colorize.isChecked()
        color_model = self.colorize_model.currentText()
        color_strength = self.color_strength.value() or 100
        roi = self.rois.get(source)
        hints = self.color_hints.get(source, ())

        cached_profiles = set()
        for profile in MODELS:
            sc = effective_scale(profile, preferred_scale)
            st_val = denoise if profile == "Photos" else 1.0
            settings = self._build_settings(profile=profile, scale_text=f"{sc}×", denoise=st_val,
                                            roi=roi, color_hints=hints)
            if self.result_for(source, settings) is not None:
                cached_profiles.add(profile)

        cached_colorizers = set()
        for cname in COLORIZERS:
            settings = self._build_settings(color_on=True, color_model=cname,
                                            color_strength=color_strength, roi=roi, color_hints=hints)
            if self.result_for(source, settings) is not None:
                cached_colorizers.add(cname)

        dialog = CompareDialog(
            self, self.engine.currentText(), preferred_scale, denoise,
            faces, tree, color_on, color_model, cached_profiles,
            face_model=face_model, dejpeg=dejpeg,
            bg_remove=bg_on, bg_model=bg_model,
            cached_colorizers=cached_colorizers,
            start_on_colorizers=color_on,
        )
        accepted = bool(dialog.exec())
        if dialog.models_changed:
            self.refresh()
        if not accepted:
            return
        chosen = dialog.selected_items()
        if len(chosen) < 2:
            return
        self.run_comparison(source, chosen, mode=dialog.compare_mode())

    def run_comparison(self, source, items, mode="upscalers"):
        preferred_scale = _parse_scale(self.scale.currentText())
        denoise = self.denoise.value() / 10.0
        faces = self.faces.isChecked()
        face_model = self.face_model.currentText()
        face_strength = self.face_strength.value() / 100.0
        face_fidelity = self.face_fidelity.value() / 10.0
        tree = self.tree.isChecked()
        dejpeg = self.dejpeg.isChecked()
        bg_on = self.bg_remove.isChecked()
        bg_model = self.bg_model.currentText()
        color_on = self.colorize.isChecked()
        color_model = self.colorize_model.currentText()
        color_strength_pct = self.color_strength.value()
        fmt = self.format.currentText()
        encoding = self.encoding.currentText()
        ui_device = self.device.currentData()
        roi = self.rois.get(source)
        hints = self.color_hints.get(source, ())

        ordered_keys = []
        pending_tasks = []
        if mode == "colorizers":
            profile = self.engine.currentText()
            sc = _parse_scale(self.scale.currentText())
            st_val = denoise if profile == "Photos" else 1.0
            opts = self.profile_options.get(profile, ModelOptions())
            eff_col_pct = color_strength_pct if color_strength_pct > 0 else 100
            if profile in CV_MODELS:
                task_dev = "CPU" if (ui_device == "CPU" or not self.opencl_name) else "Auto"
            else:
                task_dev = "Auto" if ui_device == "OpenCL" else ui_device
            for cname in items:
                settings = self._build_settings(
                    profile=profile, scale_text=f"{sc}×", denoise=st_val,
                    color_on=True, color_model=cname, color_strength=eff_col_pct,
                    roi=roi, color_hints=hints,
                )
                full_key = self.key(source, settings)
                ordered_keys.append(full_key)
                if self.result_for(source, settings) is None:
                    pending_tasks.append((
                        cname, profile, sc, task_dev, st_val, opts,
                        True, cname, eff_col_pct / 100.0, settings,
                    ))
        else:
            for profile in items:
                sc = effective_scale(profile, preferred_scale)
                st_val = denoise if profile == "Photos" else 1.0
                opts = self.profile_options.get(profile, ModelOptions())
                settings = self._build_settings(
                    profile=profile, scale_text=f"{sc}×", denoise=st_val,
                    roi=roi, color_hints=hints,
                )
                full_key = self.key(source, settings)
                ordered_keys.append(full_key)
                if self.result_for(source, settings) is None:
                    if profile in CV_MODELS:
                        task_dev = "CPU" if (ui_device == "CPU" or not self.opencl_name) else "Auto"
                    else:
                        task_dev = "Auto" if ui_device == "OpenCL" else ui_device
                    pending_tasks.append((
                        profile, profile, sc, task_dev, st_val, opts,
                        color_on, color_model, color_strength_pct / 100.0, settings,
                    ))

        if not pending_tasks:
            self.compare_pair[source] = (ordered_keys[0], ordered_keys[1])
            self.status.setText(f"Comparing {len(ordered_keys)} cached results.")
            self.refresh()
            return
        if self.compare.hint_mode:
            self.compare.set_hint_mode(False)
        self._pending_compare = (source, ordered_keys)
        self.active_source = source
        self._job_t0 = time.perf_counter()
        self.worker = CompareJob(
            source, pending_tasks, fmt, Path(self.previews.name),
            face_enhance=faces, tree=tree, encoding=encoding,
            face_model=face_model, face_strength=face_strength, face_fidelity=face_fidelity,
            dejpeg=dejpeg, bg_remove=bg_on, bg_model=bg_model,
            target_size=self.target_size if self.target_size.is_custom() else None,
            post=self.post_options, export_options=self.export_options, roi=roi,
            color_hints=hints or None,
        )
        self.worker.progress.connect(self._on_job_progress)
        self.worker.message.connect(self._on_job_message)
        self.worker.result.connect(self.record_keyed)
        self.worker.finished.connect(self.finished)
        self.bar.setValue(0)
        self._set_job_status(f"Comparing 1/{len(pending_tasks)}: {pending_tasks[0][0]}")
        self.refresh()
        self.worker.start()

    def save_copy(self):
        _, source = self._displayed_result(self.selection())
        if source is None:
            return
        filename, _ = QFileDialog.getSaveFileName(self, "Save result as", str(self.folder / source.name),
                                                  f"Image (*{source.suffix})")
        if not filename:
            return
        dest = Path(filename)
        if dest.resolve() == source.resolve():
            return
        try:
            _copy_atomic(source, dest)
            self.folder = dest.parent
            self.status.setText(f"Saved: {filename}")
        except OSError as exc:
            self.status.setText(str(exc))

    def save_all_copies(self, target_dir=None):
        base = self.current_settings()
        ready = []
        for src in self.sources:
            st = self._with_roi(base, self.rois.get(src), self.color_hints.get(src, ()))
            path = self.result_for(src, st)
            if path is not None:
                ready.append((src, path))
        if not ready:
            return
        if target_dir is None:
            chosen = QFileDialog.getExistingDirectory(self, "Save all results to folder", str(self.folder))
            if not chosen:
                return
            target_dir = Path(chosen)
        else:
            target_dir = Path(target_dir)
        saved = 0
        errors = []
        keep_tree = self.export_options.keep_folder_structure
        for src, result_path in ready:
            dest_dir = target_dir
            if keep_tree and src in self.source_roots:
                try:
                    rel_parent = src.relative_to(self.source_roots[src]).parent
                    if str(rel_parent) not in ("", "."):
                        dest_dir = target_dir / rel_parent
                        dest_dir.mkdir(parents=True, exist_ok=True)
                except (ValueError, OSError):
                    dest_dir = target_dir
            dest = _unique_target(dest_dir, result_path.name)
            try:
                if dest.resolve() != result_path.resolve():
                    _copy_atomic(result_path, dest)
                saved += 1
            except OSError as exc:
                errors.append(f"{result_path.name}: {exc}")
        self.folder = target_dir
        if errors:
            self.status.setText(f"Saved {saved} of {len(ready)} images ({len(errors)} failed: {errors[0]})")
        else:
            self.status.setText(f"Saved {saved} image{'s' if saved != 1 else ''} to {target_dir}")

    def selection(self):
        if not self.sources:
            return None
        row = self.queue.currentRow()
        if 0 <= row < len(self.sources):
            return self.sources[row]
        return self.sources[0]

    def current_settings(self, source=None):
        target = source if source is not None else self.selection()
        return self._build_settings(roi=self.rois.get(target), color_hints=self.color_hints.get(target, ()))

    def key(self, source, settings=None):
        st = settings if settings is not None else self.current_settings(source)
        return (source, *st)

    def result_for(self, source, settings=None):
        if source is None:
            return None
        path = self.results.get(self.key(source, settings))
        return path if path and path.is_file() else None

    def strength(self):
        return self.denoise.value() / 10.0 if self.engine.currentText() == "Photos" else 1.0

    def _update_preview_info(self, *_):
        source = self.selection()
        if source is None:
            self.preview_info.setVisible(False)
            return
        src_meta = self._meta_for(source)
        if not src_meta:
            self.preview_info.setVisible(False)
            return
        sw, sh, n_frames, sbytes = src_meta
        roi = self.rois.get(source)
        eff_w, eff_h = ((roi[2] - roi[0], roi[3] - roi[1]) if roi else (sw, sh))
        _, res_path = self._displayed_result(source)
        res_meta = self._meta_for(res_path) if res_path else None
        scale_val = _parse_scale(self.scale.currentText())
        est_w, est_h = self.target_size.resolve(eff_w, eff_h, scale_val)
        parts = [f"{sw}×{sh} ({_fmt_bytes(sbytes)})"]
        if res_meta:
            rw, rh, r_frames, rbytes = res_meta
            parts[0] += f" → {rw}×{rh} ({_fmt_bytes(rbytes)})"
            if r_frames > 1:
                parts.append(f"{r_frames} frames")
            elif n_frames > 1:
                parts.append(f"{n_frames} frames")
        else:
            parts[0] += f" → ~{est_w}×{est_h}"
            if n_frames > 1:
                parts.append(f"{n_frames} frames")
        if roi:
            parts.append(f"ROI {eff_w}×{eff_h}")
        n_hints = count_color_hints(self.color_hints.get(source, ())) if self.colorize.isChecked() else 0
        if n_hints:
            parts.append(f"{n_hints} color hint{'s' if n_hints != 1 else ''}")
        parts.append(f"Zoom {round(self.compare.zoom * 100)}%")
        self.preview_info.setText(" · ".join(parts))
        self.preview_info.setVisible(True)

    def _sync_queue(self, base_settings):
        total = len(self.sources)
        show_queue = total > 1
        was_visible = self.queue_panel.isVisible()
        if show_queue != was_visible:
            self.queue_panel.setVisible(show_queue)
            if show_queue:
                width = max(560, self.splitter.width())
                self.splitter.setSizes([230, max(320, width - 230)])
        name_counts = {}
        for src in self.sources:
            name_counts[src.name] = name_counts.get(src.name, 0) + 1
        done_count = 0
        fail_count = 0
        for row, src in enumerate(self.sources):
            item = self.queue.item(row)
            st = self._with_roi(base_settings, self.rois.get(src), self.color_hints.get(src, ()))
            label_name = f"{src.parent.name}/{src.name}" if name_counts[src.name] > 1 else src.name
            has_res = self.result_for(src, st) is not None
            err = self.errors.get(self.key(src, st))
            if has_res:
                done_count += 1
            elif err:
                fail_count += 1
            if src == self.active_source:
                text = f"⋯ {label_name}"
                tip = f"{src}\nProcessing..."
            elif has_res:
                text = f"✓ {label_name}"
                tip = f"{src}\nReady"
            elif err:
                text = f"✕ {label_name}"
                tip = f"{src}\nError: {err}"
            else:
                text = label_name
                tip = str(src)
            if self.rois.get(src):
                r = self.rois[src]
                tip += f"\nROI: {r[2] - r[0]}×{r[3] - r[1]} px"
            if item.text() != text:
                item.setText(text)
            if item.toolTip() != tip:
                item.setToolTip(tip)
        if show_queue:
            parts = [f"{total}"]
            if done_count:
                parts.append(f"{done_count} ready")
            if fail_count:
                parts.append(f"{fail_count} failed")
            self.queue_heading.setText("Queue (" + " · ".join(parts) + ")")
        return done_count

    def refresh(self, *_):
        profile = self.engine.currentText()
        self._update_model_purpose_badge(profile)
        source = self.selection()
        settings = self.current_settings(source)
        faces_on = self.faces.isChecked()
        face_model = self.face_model.currentText()
        show_fidelity = faces_on and has_fidelity(face_model)
        dejpeg_on = self.dejpeg.isChecked()
        bg_on = self.bg_remove.isChecked()
        bg_model = self.bg_model.currentText()
        color_on = self.colorize.isChecked()
        color_model = self.colorize_model.currentText()

        missing = missing_weights(
            profile, self.strength(), faces_on, self.tree.isChecked(),
            color_on, color_model,
            face_model=face_model, dejpeg=dejpeg_on,
            bg_remove=bg_on, bg_model=bg_model,
        )
        effective_device = "CPU" if profile in CV_MODELS and not self.opencl_name else self.device.currentData()
        summary, details = vram_info(
            profile, effective_device,
            self.profile_options.get(profile, ModelOptions()),
            self.tree.isChecked(), faces_on,
            profile == "Photos" and self.strength() < 1,
            color_model if color_on else None,
            face_model=face_model, dejpeg=dejpeg_on,
            bg_model=bg_model if bg_on else None,
        )
        self.vram.setText(summary)
        self.vram.setToolTip(details)
        ready = not missing
        idle = self.worker is None
        total = len(self.sources)
        done_count = self._sync_queue(settings)
        pending_count = total - done_count

        is_photos = profile == "Photos"
        self.denoise_label.setText(f"Denoise {self.strength():.1f}")
        self.denoise_label.setVisible(is_photos)
        self.denoise.setVisible(is_photos)
        self.denoise.setEnabled(idle)
        self.cleanup_spacer.setVisible(not is_photos)
        self.tree.setEnabled(idle)
        self.dejpeg.setEnabled(idle)

        self.faces.setEnabled(idle)
        self.face_model.setVisible(faces_on)
        self.face_model.setEnabled(idle)
        self.face_strength_label.setText(f"Strength {self.face_strength.value()}%")
        self.face_strength_label.setVisible(faces_on)
        self.face_strength.setVisible(faces_on)
        self.face_strength.setEnabled(idle)
        self.face_fidelity_label.setText(f"Fidelity {self.face_fidelity.value() / 10:.1f}")
        self.face_fidelity_label.setVisible(show_fidelity)
        self.face_fidelity.setVisible(show_fidelity)
        self.face_fidelity.setEnabled(idle)
        self.face_spacer.setVisible(not faces_on)

        self.bg_remove.setEnabled(idle)
        self.bg_model.setVisible(bg_on)
        self.bg_model.setEnabled(idle)
        self.bg_spacer.setVisible(not bg_on)

        self.colorize.setEnabled(idle)
        self.colorize_model.setVisible(color_on)
        self.colorize_model.setEnabled(idle)
        self.color_strength_label.setText(f"Color {self.color_strength.value()}%")
        self.color_strength_label.setVisible(color_on)
        self.color_strength.setVisible(color_on)
        self.color_strength.setEnabled(idle)
        self.color_spacer.setVisible(not color_on)

        custom_target = self.target_size.is_custom()
        if custom_target:
            self.scale_label.setText(f"Scale (target: {self.target_size.label(_parse_scale(self.scale.currentText()))})")
            self.scale.setToolTip("Overridden by custom target output size in Adjust & export")
        else:
            self.scale_label.setText("Scale")
            self.scale.setToolTip("Output upscale factor (8× uses a two-pass upscale on compatible models).")

        adjust_active = self.post_options.is_active() or custom_target
        self.export_adjust_button.setText("Adjust && export •" if adjust_active else "Adjust && export")

        self.engine_description.setText(
            "Original left · Result right · Drag to compare · Scroll to zoom · Right-drag to pan · "
            "Double-click to fit · Ctrl+V paste · Ctrl+C copy"
        )
        self.weights.setText(checkpoint(profile).name if ready else "Download required: " + ", ".join(p.name for p in missing))
        self.get_model.setVisible(not ready)
        self.get_model.setEnabled(idle and not ready)

        active_roi = self.rois.get(source) if source is not None else None
        if total <= 1:
            self.start.setText("Enhance ROI" if active_roi else "Enhance image")
        elif done_count == 0:
            self.start.setText(f"Enhance all ({total})")
        elif pending_count > 0:
            self.start.setText(f"Enhance remaining ({pending_count})")
        else:
            self.start.setText(f"Re-enhance all ({total})")
        self.start.setEnabled(idle and ready and total > 0)
        self.cancel.setEnabled(not idle)
        for widget in (self.add_button, self.add_folder_button, self.remove_button, self.device,
                       self.engine, self.format, self.encoding, self.settings_button,
                       self.checkpoints_button, self.export_adjust_button):
            widget.setEnabled(idle)
        self.scale.setEnabled(idle and not custom_target)

        active_hints = self.color_hints.get(source, ()) if source is not None else ()
        active_hint_count = count_color_hints(active_hints)
        if not color_on and self.compare.hint_mode:
            self.compare.set_hint_mode(False)
        self.hint_button.setVisible(color_on or bool(active_hint_count))
        self.hint_button.setEnabled(idle and source is not None)
        self.hint_button.setText(f"Color hints ({active_hint_count})" if active_hint_count else "Color hints")
        self.hint_bar.setVisible(self.compare.hint_mode and source is not None)
        self.hint_eraser_btn.setEnabled(idle)
        self.hint_undo_btn.setEnabled(idle and self.compare.can_undo_hints())
        self.hint_clear_btn.setEnabled(idle and bool(active_hints))
        self.hint_color_btn.setEnabled(idle)
        self.hint_size.setEnabled(idle)
        for sw in self._swatch_buttons:
            sw.setEnabled(idle)

        self.compare_button.setEnabled(idle and source is not None)
        self.roi_button.setEnabled(idle and source is not None)
        self.roi_zoom_button.setVisible(active_roi is not None)
        self.roi_zoom_button.setEnabled(active_roi is not None)
        self.roi_clear_button.setVisible(active_roi is not None)
        self.roi_clear_button.setEnabled(idle and active_roi is not None)
        self.compare.set_roi_editable(idle)
        if source is None:
            self.filename.setText("Drop images or a folder here (or press Ctrl+V to paste)")
            self.filename.setToolTip("")
        elif total == 1:
            self.filename.setText(source.name)
            self.filename.setToolTip(str(source))
        else:
            row = max(0, self.queue.currentRow())
            self.filename.setText(f"{source.name}  ({row + 1} of {total})")
            self.filename.setToolTip(str(source))
        self.device_label.setText("CPU / GPU")
        self.device.setToolTip((self.opencl_name or "No OpenCL GPU detected") if profile in CV_MODELS else "Use CUDA with a supported NVIDIA GPU.")
        self.device.setEnabled(idle)

        current_key = self.key(source, settings) if source is not None else None
        left_path, right_path, cmp_labels, labels_by_key, slot_rois = self._sync_compare_bar(source, current_key)
        self.view_mode_button.setVisible(right_path is not None)
        self.export_compare_button.setVisible(right_path is not None)
        self.export_compare_button.setEnabled(idle and right_path is not None)
        save_key, save_path = self._displayed_result(source)
        self.save_as.setEnabled(save_path is not None)
        self.save_as.setToolTip(f"Save: {labels_by_key[save_key]}" if save_key in labels_by_key else "")
        self.save_all.setVisible(total > 1)
        self.save_all.setText(f"Save all ({done_count})" if done_count else "Save all")
        self.save_all.setEnabled(idle and done_count > 0)
        self.clear.setText("Clear all" if total > 1 else "Clear")
        self.clear.setToolTip("Clear all images and cached results from the queue." if total > 1
                              else "Clear the image and its results from the preview.")
        self.clear.setEnabled(idle and total > 0)
        self.remove_button.setEnabled(idle and source is not None)

        reset_view = source != self._last_preview_source
        self._last_preview_source = source
        src_meta = self._meta_for(source) if source is not None else None
        src_size = (src_meta[0], src_meta[1]) if src_meta else None
        self.compare.set_roi(active_roi, emit=False)
        self.compare.set_color_hints(active_hints, emit=False)
        self.compare.set_files(
            left_path, right_path, reset_view=reset_view, labels=cmp_labels,
            source_size=src_size, show_roi=True, slot_rois=slot_rois,
            base_path=source if any(slot_rois) else None,
        )
        self._update_preview_info()

    def add_files(self, paths):
        if self.worker:
            return
        candidates = []  # list of (resolved_path, root_dir_or_None)
        raw_list = list(paths)
        recursive = self.export_options.include_subfolders
        for raw in raw_list:
            path = Path(raw).resolve()
            if path.is_dir():
                try:
                    iterator = path.rglob("*") if recursive else path.iterdir()
                    entries = sorted(
                        (e for e in iterator if e.is_file() and e.suffix.lower() in IMAGE_EXT),
                        key=lambda entry: str(entry.relative_to(path)).lower(),
                    )
                except OSError:
                    continue
                candidates.extend((entry, path) for entry in entries)
            elif path.is_file() and path.suffix.lower() in IMAGE_EXT:
                candidates.append((path, None))
        existing = set(self.sources)
        added_rows = []
        first_dup_row = None
        self.queue.blockSignals(True)
        for path, root_dir in candidates:
            if path in existing:
                if first_dup_row is None:
                    first_dup_row = self.sources.index(path)
                continue
            existing.add(path)
            added_rows.append(len(self.sources))
            self.sources.append(path)
            if root_dir is not None:
                self.source_roots[path] = root_dir
            self.queue.addItem(QListWidgetItem(path.name))
        if added_rows:
            self.queue.setCurrentRow(added_rows[0])
        elif first_dup_row is not None:
            self.queue.setCurrentRow(first_dup_row)
        self.queue.blockSignals(False)
        if added_rows:
            total = len(self.sources)
            added = len(added_rows)
            self.status.setText("Ready to enhance." if total == 1
                                else f"Added {added} image{'s' if added != 1 else ''} ({total} in queue).")
            self.refresh()
        elif first_dup_row is not None:
            self.status.setText("Already in queue.")
            self.refresh()
        elif raw_list:
            self.status.setText("No supported images found.")

    def dragEnterEvent(self, event):
        if not self.worker and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_files(url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile())
        event.acceptProposedAction()

    def choose_images(self):
        filt = "Images (" + " ".join("*" + ext for ext in IMAGE_EXT) + ")"
        paths, _ = QFileDialog.getOpenFileNames(self, "Open images", str(self.open_folder), filt)
        if paths:
            self.open_folder = Path(paths[0]).resolve().parent
            self.add_files(paths)

    def choose_folder(self):
        chosen = QFileDialog.getExistingDirectory(self, "Add folder of images", str(self.open_folder))
        if chosen:
            self.open_folder = Path(chosen).resolve()
            self.add_files([chosen])

    def _set_job_status(self, text):
        self._base_status = text
        self.status.setText(text)

    def _on_job_message(self, text):
        self._base_status = text
        self.status.setText(text)

    def _on_job_progress(self, pct):
        pct = max(0, min(100, int(pct)))
        self.bar.setValue(pct)
        if self.worker is not None and self._job_t0 is not None and 2 <= pct < 100 and self._base_status:
            elapsed = time.perf_counter() - self._job_t0
            if elapsed >= 1.5:
                eta = elapsed * (100.0 - pct) / float(pct)
                self.status.setText(f"{self._base_status} · {pct}% · ETA {_fmt_eta(eta)}")

    def run(self, downloading):
        base_settings = self.current_settings()
        if downloading:
            files = []
        elif len(self.sources) == 1:
            files = list(self.sources)
        else:
            pending = [
                src for src in self.sources
                if self.result_for(src, self._with_roi(base_settings, self.rois.get(src), self.color_hints.get(src, ()))) is None
            ]
            files = pending if pending else list(self.sources)
        if not downloading and not files:
            return
        if self.compare.roi_mode:
            self.compare.set_roi_mode(False)
        if self.compare.hint_mode:
            self.compare.set_hint_mode(False)
        rois_snapshot = {src: self.rois.get(src) for src in files if src in self.rois}
        hints_snapshot = (
            {src: self.color_hints[src] for src in files if self.color_hints.get(src)}
            if self.colorize.isChecked() else {}
        )
        for src in files:
            st = self._with_roi(base_settings, rois_snapshot.get(src), hints_snapshot.get(src, ()))
            self.errors.pop(self.key(src, st), None)
        self.job_settings = base_settings
        self._job_rois = rois_snapshot
        self._job_hints = hints_snapshot
        self.active_source = files[0] if files else None
        self._job_t0 = time.perf_counter()
        self.worker = Job(
            downloading, files, self.engine.currentText(), _parse_scale(self.scale.currentText()),
            self.format.currentText(), self.device.currentData(), Path(self.previews.name),
            denoise=self.strength(), face_enhance=self.faces.isChecked(), tree=self.tree.isChecked(),
            options=self.profile_options.get(self.engine.currentText(), ModelOptions()),
            encoding=self.encoding.currentText(),
            colorize=self.colorize.isChecked(), colorize_model=self.colorize_model.currentText(),
            color_strength=self.color_strength.value() / 100.0,
            face_model=self.face_model.currentText(),
            face_strength=self.face_strength.value() / 100.0,
            face_fidelity=self.face_fidelity.value() / 10.0,
            dejpeg=self.dejpeg.isChecked(),
            bg_remove=self.bg_remove.isChecked(),
            bg_model=self.bg_model.currentText(),
            target_size=self.target_size if self.target_size.is_custom() else None,
            post=self.post_options,
            export_options=self.export_options,
            rois=rois_snapshot,
            color_hints=hints_snapshot,
        )
        self.worker.progress.connect(self._on_job_progress)
        self.worker.message.connect(self._on_job_message)
        self.worker.item_started.connect(self.item_started)
        self.worker.result.connect(self.record)
        self.worker.item_failed.connect(self.record_error)
        self.worker.finished.connect(self.finished)
        self.bar.setValue(0)
        if downloading:
            self._set_job_status("Downloading checkpoint")
        elif len(files) == 1:
            tag = "ROI of " if files[0] in rois_snapshot else ""
            self._set_job_status(f"Enhancing {tag}{files[0].name}")
        else:
            self._set_job_status(f"Enhancing 1/{len(files)}: {files[0].name}")
        self.refresh()
        self.worker.start()

    def item_started(self, index, total, source):
        self.active_source = source
        if total > 1:
            self._set_job_status(f"Enhancing {index + 1}/{total}: {source.name}")
        else:
            tag = "ROI of " if source in getattr(self, "_job_rois", {}) else ""
            self._set_job_status(f"Enhancing {tag}{source.name}")
        self.refresh()

    def record(self, source, path, elapsed=None):
        roi = getattr(self, "_job_rois", {}).get(source)
        hints = getattr(self, "_job_hints", {}).get(source, ())
        key = self.key(source, self._with_roi(self.job_settings, roi, hints))
        self.record_keyed(source, path, key, elapsed)
        if source in self.compare_pair:
            left_key, _ = self.compare_pair[source]
            self.compare_pair[source] = (left_key, key)
            self.refresh()

    def record_keyed(self, source, path, key, elapsed=None):
        previous = self.results.get(key)
        self.results[key] = path
        if elapsed is not None:
            self.timings[key] = float(elapsed)
        self.errors.pop(key, None)
        if previous and previous != path:
            self._prune_unused_previews([previous])
        self.refresh()

    def record_error(self, source, detail):
        roi = getattr(self, "_job_rois", {}).get(source)
        hints = getattr(self, "_job_hints", {}).get(source, ())
        key = self.key(source, self._with_roi(self.job_settings, roi, hints))
        self.errors[key] = detail
        self.refresh()

    def finished(self):
        pending = getattr(self, "_pending_compare", None)
        self._pending_compare = None
        if pending is not None:
            cmp_source, ordered_keys = pending
            ready_keys = [k for k in ordered_keys if (p := self.results.get(k)) and p.is_file()]
            if len(ready_keys) >= 2:
                self.compare_pair[cmp_source] = (ready_keys[0], ready_keys[1])
            elif len(ready_keys) == 1:
                self.compare_pair[cmp_source] = (None, ready_keys[0])
        self.active_source = None
        self.job_settings = None
        self._job_rois = {}
        self._job_hints = {}
        self._job_t0 = None
        self.worker.deleteLater()
        self.worker = None
        self.refresh()

    def stop(self):
        if self.worker:
            self.worker.requestInterruption()
            self._set_job_status("Cancelling")

    def closeEvent(self, event):
        if self.worker:
            self.stop()
            event.ignore()
        else:
            self._save_settings()
            clear_model_cache()
            self.previews.cleanup()
            event.accept()


class Job(QThread):
    progress = Signal(int)
    message = Signal(str)
    item_started = Signal(int, int, object)
    result = Signal(object, object, float)
    item_failed = Signal(object, str)

    def __init__(self, downloading, *args, denoise, face_enhance, tree, options, encoding,
                 colorize=False, colorize_model="", color_strength=1.0,
                 face_model=DEFAULT_FACE_MODEL, face_strength=1.0, face_fidelity=0.5,
                 dejpeg=False, bg_remove=False, bg_model=DEFAULT_BG_MODEL,
                 target_size=None, post=None, export_options=None, rois=None, color_hints=None):
        super().__init__()
        self.downloading = downloading
        self.args = args
        self.denoise = denoise
        self.options = options
        self.encoding = encoding
        self.tree = tree
        self.face_enhance = face_enhance
        self.colorize = colorize
        self.colorize_model = colorize_model
        self.color_strength = color_strength
        self.face_model = face_model
        self.face_strength = face_strength
        self.face_fidelity = face_fidelity
        self.dejpeg = dejpeg
        self.bg_remove = bg_remove
        self.bg_model = bg_model
        self.target_size = target_size
        self.post = post
        self.export_options = export_options
        self.rois = dict(rois or {})
        self.color_hints = dict(color_hints or {})

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError("Cancelled.")

    def run(self):
        files, profile, scale, fmt, device, folder = self.args
        total = len(files)
        done = 0
        failed = 0
        item_t0 = [time.perf_counter()]

        def on_item(index, count, source):
            item_t0[0] = time.perf_counter()
            self.item_started.emit(index, count, source)

        def on_complete(source, path):
            nonlocal done
            done += 1
            self.result.emit(source, path, time.perf_counter() - item_t0[0])

        def on_error(source, exc):
            nonlocal failed
            failed += 1
            self.item_failed.emit(source, str(exc))

        common_kw = dict(
            colorize=self.colorize, colorize_model=self.colorize_model,
            color_strength=self.color_strength,
            face_model=self.face_model, face_strength=self.face_strength,
            face_fidelity=self.face_fidelity,
            dejpeg=self.dejpeg, bg_remove=self.bg_remove, bg_model=self.bg_model,
            target_size=self.target_size, post=self.post,
            export_options=self.export_options,
        )

        try:
            if self.downloading:
                download(
                    profile, self.progress.emit, self.check, self.denoise, self.face_enhance,
                    self.tree, self.colorize, self.colorize_model,
                    face_model=self.face_model, dejpeg=self.dejpeg,
                    bg_remove=self.bg_remove, bg_model=self.bg_model,
                )
                message = "Checkpoint ready."
            elif (not self.rois and not self.color_hints) or total == 1:
                single_roi = self.rois.get(files[0]) if total == 1 else None
                single_hints = self.color_hints.get(files[0]) if total == 1 else None
                enhance(files, profile, scale, fmt, device, folder,
                        self.progress.emit, self.check, on_complete,
                        self.denoise, self.face_enhance, self.tree, self.options, self.encoding,
                        on_item=on_item, on_error=on_error, roi=single_roi,
                        color_hints=single_hints, **common_kw)
                message = self._summary_message(total, done, failed)
            else:
                # Per-file ROI / color hints in batch: run one by one (model sessions stay cached across calls).
                for idx, src in enumerate(files):
                    self.check()
                    on_item(idx, total, src)

                    def on_prog(val, i=idx):
                        self.progress.emit(int((i + val / 100.0) * 100.0 / total))

                    try:
                        enhance([src], profile, scale, fmt, device, folder,
                                on_prog, self.check, on_complete,
                                self.denoise, self.face_enhance, self.tree, self.options, self.encoding,
                                roi=self.rois.get(src), color_hints=self.color_hints.get(src), **common_kw)
                    except InterruptedError:
                        raise
                    except Exception as exc:
                        on_error(src, exc)
                        self.progress.emit(int((idx + 1) * 100.0 / total))
                message = self._summary_message(total, done, failed)
            self.progress.emit(100)
            self.message.emit(message)
        except InterruptedError:
            if not self.downloading and total > 1 and done > 0:
                self.message.emit(f"Cancelled. {done} of {total} images ready.")
            else:
                self.message.emit("Cancelled.")
        except Exception as exc:
            self.message.emit(str(exc))

    @staticmethod
    def _summary_message(total, done, failed):
        if total <= 1:
            return "Preview ready. Click Save to export."
        if failed == 0:
            return f"{done} images ready. Click Save all to export."
        if done == 0:
            return f"All {failed} images failed. Hover items in the queue for details."
        return f"{done} of {total} images ready ({failed} failed). Hover failed items for details."


class CompareJob(QThread):
    progress = Signal(int)
    message = Signal(str)
    result = Signal(object, object, object, float)

    def __init__(self, source, tasks, fmt, folder, *, face_enhance, tree, encoding,
                 face_model=DEFAULT_FACE_MODEL, face_strength=1.0, face_fidelity=0.5,
                 dejpeg=False, bg_remove=False, bg_model=DEFAULT_BG_MODEL,
                 target_size=None, post=None, export_options=None, roi=None, color_hints=None):
        super().__init__()
        self.source = source
        self.tasks = tasks
        self.fmt = fmt
        self.folder = folder
        self.face_enhance = face_enhance
        self.tree = tree
        self.encoding = encoding
        self.face_model = face_model
        self.face_strength = face_strength
        self.face_fidelity = face_fidelity
        self.dejpeg = dejpeg
        self.bg_remove = bg_remove
        self.bg_model = bg_model
        self.target_size = target_size
        self.post = post
        self.export_options = export_options
        self.roi = roi
        self.color_hints = color_hints

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError("Cancelled.")

    def run(self):
        total = len(self.tasks)
        done = 0
        failed = []
        try:
            for idx, (label_name, profile, scale, device, denoise, options,
                      col_on, col_model, col_strength, settings) in enumerate(self.tasks):
                self.check()
                self.message.emit(f"Comparing {idx + 1}/{total}: {label_name}")
                t0 = time.perf_counter()
                full_key = (self.source, *settings)

                def on_prog(value, i=idx):
                    self.progress.emit(int((i + value / 100.0) * 100.0 / total))

                def on_done(src, path, k=full_key, start=t0):
                    nonlocal done
                    done += 1
                    self.result.emit(src, path, k, time.perf_counter() - start)

                try:
                    enhance([self.source], profile, scale, self.fmt, device, self.folder,
                            on_prog, self.check, on_done, denoise, self.face_enhance, self.tree,
                            options, self.encoding,
                            colorize=col_on, colorize_model=col_model, color_strength=col_strength,
                            face_model=self.face_model, face_strength=self.face_strength,
                            face_fidelity=self.face_fidelity,
                            dejpeg=self.dejpeg, bg_remove=self.bg_remove, bg_model=self.bg_model,
                            target_size=self.target_size, post=self.post,
                            export_options=self.export_options, roi=self.roi,
                            color_hints=self.color_hints)
                except InterruptedError:
                    raise
                except Exception as exc:
                    failed.append(f"{label_name}: {exc}")
                    self.progress.emit(int((idx + 1) * 100.0 / total))
            self.progress.emit(100)
            if not failed:
                self.message.emit("Comparison ready. Switch Left / Right to compare models.")
            elif done > 0:
                self.message.emit(f"Comparison finished ({done}/{total} ready; failed: {failed[0]}).")
            else:
                self.message.emit(f"Comparison failed: {failed[0]}")
        except InterruptedError:
            self.message.emit(f"Comparison cancelled ({done} of {total} ready)." if done else "Cancelled.")


if __name__ == "__main__":
    if sys.platform == 'win32':
        from ctypes import windll
        windll.shell32.SetCurrentProcessExplicitAppUserModelID('Ilaria.ImageStudio')
    app = QApplication(sys.argv)
    app.setApplicationName("Ilaria Image Studio")
    app.setApplicationDisplayName("Ilaria Image Studio")
    app.setWindowIcon(QIcon(str(ROOT / "icon.ico")))
    app.setStyleSheet(STYLE)
    studio = Studio()
    studio.setWindowIcon(app.windowIcon())
    studio.showMaximized()
    sys.exit(app.exec())
