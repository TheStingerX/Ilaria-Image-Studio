import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from PySide6.QtCore import QThread, Qt, Signal, QUrl, QSize, QPropertyAnimation, QEasingCurve, QAbstractAnimation
from PySide6.QtGui import QKeySequence, QShortcut, QCursor, QPixmap, QIcon, QImageReader, QDesktopServices
from PySide6.QtWidgets import (QApplication, QCheckBox, QSlider, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QListView, QMainWindow, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSplitter, QVBoxLayout, QWidget)
from studio_options import ModelOptions, FORMATS, ENCODING
from studio_model_dialog import ModelDialog
from studio_vram import vram_info
from studio_preview import Comparison
from studio_raw import RAW_EXT
from studio_colorize import COLORIZERS
from PySide6.QtCore import QStandardPaths, QSaveFile, QIODevice
from studio_engine import supports_cuda_half, opencl_gpu, JANAI_V3, ILLUSTRATION, CV_MODELS, MODELS, download, enhance

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "assets"
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff") + RAW_EXT
STYLE = (ASSETS / "style.qss").read_text(encoding="utf-8-sig")
for token, filename in (("__CHEVRON__", "chevron.png"), ("__CHEVRON_UP__", "chevron-up.svg"),
                        ("__CHECKBOX_TICK__", "checkbox-tick.svg")):
    STYLE = STYLE.replace(token, (ASSETS / filename).as_posix())
STYLE += "\nQComboBox#modelSelector { combobox-popup: 0; }"


class ModelList(QListView):
    def __init__(self):
        super().__init__()
        self.setObjectName("outputFormats")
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


def label(text, style=""):
    widget = QLabel(text)
    widget.setObjectName(style)
    widget.setTextFormat(Qt.TextFormat.PlainText)
    return widget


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
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Ilaria Image Upscaler")
        self.maximized_before_fullscreen = False
        self.fullscreen_shortcut = QShortcut(QKeySequence("F11"), self)
        self.fullscreen_shortcut.activated.connect(self.toggle_fullscreen)
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        available = screen.availableGeometry()
        compact = True
        self.folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation))
        self.open_folder = self.folder
        self.setAcceptDrops(True)
        self.worker = None
        self.previews = TemporaryDirectory(prefix="ilaria-image-")
        self.sources = []
        self.results = {}
        self.errors = {}
        self.active_source = None
        self.job_settings = None
        self.profile_options = {}
        self.opencl_name = opencl_gpu()
        panel = QWidget()
        self.setCentralWidget(panel)
        layout = QVBoxLayout(panel)
        vertical_margin = 6 if compact else 22
        layout.setContentsMargins(12, vertical_margin, 12, vertical_margin)
        layout.setSpacing(6 if compact else 13)
        self.heading = label("Ilaria Image Upscaler", "compactTitle" if compact else "title")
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
        self.filename = label("Drop images or a folder here", "muted")
        self.filename.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        opening.addWidget(self.filename, 1)
        config_frame, config = card("Processing", compact)
        layout.addWidget(config_frame)
        selectors = QGridLayout()
        selectors.setHorizontalSpacing(10)
        selectors.setVerticalSpacing(6)
        selectors.setColumnStretch(0, 1)
        selectors.setColumnStretch(1, 1)
        config.addLayout(selectors)
        self.selectors = selectors
        selectors.addWidget(label("Model profile", "muted"), 0, 0)
        self.engine = QComboBox()
        self.engine.setObjectName("modelSelector")
        self.engine.setView(ModelList())
        self.engine.setMaxVisibleItems(8)

        self.engine.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.engine.setMinimumContentsLength(8)
        self.engine.addItems(MODELS)
        for index, profile in enumerate(MODELS):
            summary, details = vram_info(profile, "CPU" if profile in CV_MODELS and not self.opencl_name else "Auto", ModelOptions())
            self.engine.setItemData(index, summary + "\n" + details, Qt.ItemDataRole.ToolTipRole)
        selectors.addWidget(self.engine, 1, 0)
        selectors.addWidget(label("Scale", "muted"), 0, 1)
        self.scale = QComboBox()
        self.scale.addItems([f"{n}×" for n in range(1, 7)])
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
        options = QHBoxLayout()
        config.addLayout(options)
        self.tree = QCheckBox("Reduce noise (TreeNetDenoiseHeavy)")
        self.tree.setToolTip("Denoise before upscaling. Rendered images use an experimental RGB conversion.")
        config.addWidget(self.tree)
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
        self.colorize_model.setToolTip("DDColor for realistic photos, DDColor Artistic for vibrant illustrations, DeOldify for vintage photos, Manga Colorization v2 for B&W manga and lineart.")
        color_row.addWidget(self.colorize_model, 1)
        self.color_strength_label = label("Color 100%", "muted")
        color_row.addWidget(self.color_strength_label)
        self.color_strength = QSlider(Qt.Orientation.Horizontal)
        self.color_strength.setRange(0, 100)
        self.color_strength.setSingleStep(5)
        self.color_strength.setPageStep(10)
        self.color_strength.setValue(100)
        self.color_strength.setMinimumWidth(140)
        self.color_strength.setAccessibleName("Color intensity")
        color_row.addWidget(self.color_strength, 1)
        self.color_spacer = QWidget()
        self.color_spacer.setObjectName("transparent")
        self.color_spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        color_row.addWidget(self.color_spacer, 1)
        config.addLayout(color_row)
        self.faces = QCheckBox("Restore faces (GFPGAN 1.4)")
        options.addWidget(self.faces)
        self.denoise_label = label("Denoise", "muted")
        options.addWidget(self.denoise_label)
        self.denoise = QSlider(Qt.Orientation.Horizontal)
        self.denoise.setRange(0, 10)
        self.denoise.setValue(10)
        self.denoise.setAccessibleName("Denoise strength")
        options.addWidget(self.denoise, 1)
        self.vram = label("", "muted")
        self.vram.setWordWrap(True)
        config.addWidget(self.vram)
        self.weights = label("", "muted")
        self.weights.setWordWrap(True)
        model_actions = QHBoxLayout()
        config.addLayout(model_actions)
        model_actions.addWidget(self.weights, 1)
        self.settings_button = self.button(model_actions, "Model settings", self.edit_options)
        self.get_model = self.button(config, "Download checkpoint", lambda: self.run(True))

        config.addStretch()
        frame, preview = card("Preview", compact)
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
        self.queue.currentRowChanged.connect(self.refresh)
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
        self.splitter.addWidget(self.queue_panel)
        self.splitter.addWidget(self.compare)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.queue_panel.setVisible(False)
        preview.addWidget(self.splitter, 1)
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
        self.device.currentIndexChanged.connect(self.refresh)
        self.tree.toggled.connect(self.refresh)
        self.colorize.toggled.connect(self.refresh)
        self.colorize_model.currentTextChanged.connect(self.refresh)
        self.color_strength.valueChanged.connect(self.refresh)
        self.faces.toggled.connect(self.refresh)
        self.denoise.valueChanged.connect(self.refresh)
        self.engine.currentTextChanged.connect(self.model_changed)
        self.scale.currentTextChanged.connect(self.refresh)
        self.format.currentTextChanged.connect(self.update_encoding)
        self.encoding.currentTextChanged.connect(self.refresh)
        self.refresh()
        self.resize(min(1050, available.width()-24), min(780, available.height()-48))

    @staticmethod
    def button(layout, title, action):
        button = QPushButton(title)
        button.clicked.connect(action)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(button)
        return button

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
        if hasattr(self, "start"):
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

    def edit_options(self):
        profile = self.engine.currentText()
        native = 2 if profile in ("RealESRGAN_x2plus", ILLUSTRATION) else 4
        if profile in CV_MODELS:
            native = CV_MODELS[profile][1]
        if profile in JANAI_V3:
            native = JANAI_V3[profile][1]
        dialog = ModelDialog(self, profile, self.profile_options.get(profile, ModelOptions()),
                             profile not in CV_MODELS and profile != ILLUSTRATION,
                             self.device.currentData(), int(self.scale.currentText()[0]) != native, profile == ILLUSTRATION)
        if profile not in CV_MODELS and profile != ILLUSTRATION:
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
                from PySide6.QtWidgets import QLabel
                explanation = QLabel(reason)
                explanation.setWordWrap(True)
                explanation.setObjectName("muted")
                dialog.layout().insertRow(dialog.layout().getWidgetPosition(dialog.half)[0] + 1, explanation)
        if dialog.exec():
            self.profile_options[profile] = dialog.options()
            self.refresh()

    def model_changed(self, profile):
        cv = profile in CV_MODELS
        self.device.setItemText(2, "GPU (OpenCL)" if cv else "GPU (CUDA)")
        self.device.setItemData(2, "OpenCL" if cv else "CUDA")
        self.device.model().item(2).setEnabled(not cv or bool(self.opencl_name))
        self.scale.clear()
        if profile in JANAI_V3:
            self.scale.addItem(f"{JANAI_V3[profile][1]}×")
            self.device.setCurrentText("Auto")
        elif profile == ILLUSTRATION:
            self.scale.addItem("2×")
            self.device.setCurrentText("Auto")
        elif profile in CV_MODELS:
            self.scale.addItem(f"{CV_MODELS[profile][1]}×")
            self.device.setCurrentText("Auto" if self.opencl_name else "CPU")
        else:
            self.scale.addItems([f"{n}×" for n in range(1, 7)])
            self.scale.setCurrentText("4×")
            if profile == "RealESRGAN_x2plus":
                self.scale.setCurrentText("2×")
            self.device.setCurrentText("Auto")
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
        self.errors = {key: err for key, err in self.errors.items() if key[0] != source}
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
        self.errors = {}
        self.sources = []
        self.active_source = None
        self.queue.blockSignals(True)
        self.queue.clear()
        self.queue.blockSignals(False)
        self._prune_unused_previews(old_paths)
        self.refresh()
        self.bar.setValue(0)
        self.status.setText("Open images to begin.")

    def save_copy(self):
        source = self.result_for(self.selection())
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

    def save_all_copies(self):
        ready = [(src, path) for src in self.sources if (path := self.result_for(src)) is not None]
        if not ready:
            return
        chosen = QFileDialog.getExistingDirectory(self, "Save all results to folder", str(self.folder))
        if not chosen:
            return
        target_dir = Path(chosen)
        saved = 0
        errors = []
        for _, result_path in ready:
            dest = _unique_target(target_dir, result_path.name)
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

    def current_settings(self):
        profile = self.engine.currentText()
        color_on = self.colorize.isChecked()
        return (profile, self.scale.currentText(), self.format.currentText(),
                self.strength(), self.faces.isChecked(), self.tree.isChecked(),
                self.profile_options.get(profile, ModelOptions()), self.encoding.currentText(),
                color_on, self.colorize_model.currentText() if color_on else "",
                self.color_strength.value() if color_on else 100)

    def key(self, source, settings=None):
        return (source, *(settings if settings is not None else self.current_settings()))

    def result_for(self, source, settings=None):
        if source is None:
            return None
        path = self.results.get(self.key(source, settings))
        return path if path and path.is_file() else None

    def strength(self):
        return self.denoise.value()/10 if self.engine.currentText() == "Photos" else 1.0

    def _sync_queue(self, settings):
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
            label_name = f"{src.parent.name}/{src.name}" if name_counts[src.name] > 1 else src.name
            has_res = self.result_for(src, settings) is not None
            err = self.errors.get(self.key(src, settings))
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
        from studio_engine import checkpoint, missing_weights
        profile = self.engine.currentText()
        settings = self.current_settings()
        color_on = self.colorize.isChecked()
        color_model = self.colorize_model.currentText()
        missing = missing_weights(profile, self.strength(), self.faces.isChecked(), self.tree.isChecked(),
                                  color_on, color_model)
        effective_device = "CPU" if profile in CV_MODELS and not self.opencl_name else self.device.currentData()
        summary, details = vram_info(profile, effective_device,
                                     self.profile_options.get(profile, ModelOptions()),
                                     self.tree.isChecked(), self.faces.isChecked(),
                                     profile == "Photos" and self.strength() < 1,
                                     color_model if color_on else None)
        self.vram.setText(summary)
        self.vram.setToolTip(details)
        ready = not missing
        idle = self.worker is None
        total = len(self.sources)
        done_count = self._sync_queue(settings)
        pending_count = total - done_count
        self.denoise_label.setText(f"Denoise {self.strength():.1f}")
        self.denoise_label.setVisible(profile == "Photos")
        self.denoise.setVisible(profile == "Photos")
        self.denoise.setEnabled(idle)
        self.faces.setEnabled(idle)
        self.tree.setEnabled(idle)
        self.colorize.setEnabled(idle)
        self.colorize_model.setVisible(color_on)
        self.colorize_model.setEnabled(idle)
        self.color_strength_label.setText(f"Color {self.color_strength.value()}%")
        self.color_strength_label.setVisible(color_on)
        self.color_strength.setVisible(color_on)
        self.color_strength.setEnabled(idle)
        self.color_spacer.setVisible(not color_on)
        self.engine_description.setText("Original left · Result right · Drag to compare · Scroll to zoom · Right-drag to pan · Double-click to fit")
        self.weights.setText(checkpoint(profile).name if ready else "Download required: " + ", ".join(p.name for p in missing))
        self.get_model.setVisible(not ready)
        self.get_model.setEnabled(idle and not ready)
        if total <= 1:
            self.start.setText("Enhance image")
        elif done_count == 0:
            self.start.setText(f"Enhance all ({total})")
        elif pending_count > 0:
            self.start.setText(f"Enhance remaining ({pending_count})")
        else:
            self.start.setText(f"Re-enhance all ({total})")
        self.start.setEnabled(idle and ready and total > 0)
        self.cancel.setEnabled(not idle)
        for widget in (self.add_button, self.add_folder_button, self.remove_button, self.device,
                       self.engine, self.scale, self.format, self.encoding, self.settings_button):
            widget.setEnabled(idle)
        source = self.selection()
        if source is None:
            self.filename.setText("Drop images or a folder here")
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
        result = self.result_for(source, settings)
        self.save_as.setEnabled(result is not None)
        self.save_all.setVisible(total > 1)
        self.save_all.setText(f"Save all ({done_count})" if done_count else "Save all")
        self.save_all.setEnabled(idle and done_count > 0)
        self.clear.setText("Clear all" if total > 1 else "Clear")
        self.clear.setToolTip("Clear all images and cached results from the queue." if total > 1
                              else "Clear the image and its results from the preview.")
        self.clear.setEnabled(idle and total > 0)
        self.remove_button.setEnabled(idle and source is not None)
        self.compare.set_files(source, result)

    def add_files(self, paths):
        if self.worker:
            return
        candidates = []
        raw_list = list(paths)
        for raw in raw_list:
            path = Path(raw).resolve()
            if path.is_dir():
                try:
                    entries = sorted(path.iterdir(), key=lambda entry: entry.name.lower())
                except OSError:
                    continue
                candidates.extend(entry for entry in entries if entry.is_file() and entry.suffix.lower() in IMAGE_EXT)
            elif path.is_file() and path.suffix.lower() in IMAGE_EXT:
                candidates.append(path)
        existing = set(self.sources)
        added_rows = []
        first_dup_row = None
        self.queue.blockSignals(True)
        for path in candidates:
            if path in existing:
                if first_dup_row is None:
                    first_dup_row = self.sources.index(path)
                continue
            existing.add(path)
            added_rows.append(len(self.sources))
            self.sources.append(path)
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
        filt = "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff " + " ".join("*" + ext for ext in RAW_EXT) + ")"
        paths, _ = QFileDialog.getOpenFileNames(self, "Open images", str(self.open_folder), filt)
        if paths:
            self.open_folder = Path(paths[0]).resolve().parent
            self.add_files(paths)

    def choose_folder(self):
        chosen = QFileDialog.getExistingDirectory(self, "Add folder of images", str(self.open_folder))
        if chosen:
            self.open_folder = Path(chosen).resolve()
            self.add_files([chosen])

    def run(self, downloading):
        settings = self.current_settings()
        if downloading:
            files = []
        elif len(self.sources) == 1:
            files = list(self.sources)
        else:
            pending = [src for src in self.sources if self.result_for(src, settings) is None]
            files = pending if pending else list(self.sources)
        if not downloading and not files:
            return
        for src in files:
            self.errors.pop(self.key(src, settings), None)
        self.job_settings = settings
        self.active_source = files[0] if files else None
        self.worker = Job(downloading, files, self.engine.currentText(), int(self.scale.currentText()[0]),
                          self.format.currentText(), self.device.currentData(), Path(self.previews.name),
                          denoise=self.strength(), face_enhance=self.faces.isChecked(), tree=self.tree.isChecked(),
                          options=self.profile_options.get(self.engine.currentText(), ModelOptions()), encoding=self.encoding.currentText(),
                          colorize=self.colorize.isChecked(), colorize_model=self.colorize_model.currentText(),
                          color_strength=self.color_strength.value() / 100.0)
        self.worker.progress.connect(self.bar.setValue)
        self.worker.message.connect(self.status.setText)
        self.worker.item_started.connect(self.item_started)
        self.worker.result.connect(self.record)
        self.worker.item_failed.connect(self.record_error)
        self.worker.finished.connect(self.finished)
        self.bar.setValue(0)
        if downloading:
            self.status.setText("Downloading checkpoint")
        elif len(files) == 1:
            self.status.setText(f"Enhancing {files[0].name}")
        else:
            self.status.setText(f"Enhancing 1/{len(files)}: {files[0].name}")
        self.refresh()
        self.worker.start()

    def item_started(self, index, total, source):
        self.active_source = source
        if total > 1:
            self.status.setText(f"Enhancing {index + 1}/{total}: {source.name}")
        else:
            self.status.setText(f"Enhancing {source.name}")
        self.refresh()

    def record(self, source, path):
        key = self.key(source, self.job_settings)
        previous = self.results.get(key)
        self.results[key] = path
        self.errors.pop(key, None)
        if previous and previous != path:
            self._prune_unused_previews([previous])
        self.refresh()

    def record_error(self, source, detail):
        key = self.key(source, self.job_settings)
        self.errors[key] = detail
        self.refresh()

    def finished(self):
        self.active_source = None
        self.job_settings = None
        self.worker.deleteLater()
        self.worker = None
        self.refresh()

    def stop(self):
        if self.worker:
            self.worker.requestInterruption()
            self.status.setText("Cancelling")

    def closeEvent(self, event):
        if self.worker:
            self.stop()
            event.ignore()
        else:
            self.previews.cleanup()
            event.accept()


class Job(QThread):
    progress = Signal(int)
    message = Signal(str)
    item_started = Signal(int, int, object)
    result = Signal(object, object)
    item_failed = Signal(object, str)

    def __init__(self, downloading, *args, denoise, face_enhance, tree, options, encoding,
                 colorize=False, colorize_model="", color_strength=1.0):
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

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError("Cancelled.")

    def run(self):
        total = len(self.args[0])
        done = 0
        failed = 0

        def on_complete(source, path):
            nonlocal done
            done += 1
            self.result.emit(source, path)

        def on_error(source, exc):
            nonlocal failed
            failed += 1
            self.item_failed.emit(source, str(exc))

        try:
            if self.downloading:
                download(self.args[1], self.progress.emit, self.check, self.denoise, self.face_enhance,
                         self.tree, self.colorize, self.colorize_model)
                message = "Checkpoint ready."
            else:
                enhance(*self.args, self.progress.emit, self.check, on_complete,
                        self.denoise, self.face_enhance, self.tree, self.options, self.encoding,
                        on_item=self.item_started.emit, on_error=on_error,
                        colorize=self.colorize, colorize_model=self.colorize_model,
                        color_strength=self.color_strength)
                if total <= 1:
                    message = "Preview ready. Click Save to export."
                elif failed == 0:
                    message = f"{done} images ready. Click Save all to export."
                elif done == 0:
                    message = f"All {failed} images failed. Hover items in the queue for details."
                else:
                    message = f"{done} of {total} images ready ({failed} failed). Hover failed items for details."
            self.progress.emit(100)
            self.message.emit(message)
        except InterruptedError:
            if not self.downloading and total > 1 and done > 0:
                self.message.emit(f"Cancelled. {done} of {total} images ready.")
            else:
                self.message.emit("Cancelled.")
        except Exception as exc:
            self.message.emit(str(exc))


if __name__ == "__main__":
    if sys.platform == 'win32':
        from ctypes import windll
        windll.shell32.SetCurrentProcessExplicitAppUserModelID('Ilaria.ImageUpscaler.Studio')
    app = QApplication(sys.argv)
    app.setWindowIcon(QIcon(str(ROOT / "icon.ico")))
    app.setStyleSheet(STYLE)
    studio = Studio()
    studio.setWindowIcon(app.windowIcon())
    studio.showMaximized()
    sys.exit(app.exec())
