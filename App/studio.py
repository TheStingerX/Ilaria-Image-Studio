import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from PySide6.QtCore import QThread, Qt, Signal, QUrl, QSize, QPropertyAnimation, QEasingCurve, QAbstractAnimation
from PySide6.QtGui import QCursor, QPixmap, QIcon, QImageReader, QDesktopServices
from PySide6.QtWidgets import (QApplication, QCheckBox, QSlider, QComboBox, QFileDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget, QListView, QMainWindow, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QVBoxLayout, QWidget)
from studio_preview import Comparison
from studio_raw import RAW_EXT
from PySide6.QtCore import QStandardPaths, QSaveFile, QIODevice
from studio_engine import CV_MODELS, MODELS, download, enhance

ROOT = Path(__file__).resolve().parent
STYLE = """
QWidget { background: #11131d; color: #eef0fa; font: 14px 'Segoe UI'; }
QFrame#card { background: #191c29; border: 1px solid #2d3044; border-radius: 16px; }
QFrame#card QLabel, QFrame#card QWidget#controls, QSlider { background: transparent; }
QLabel#title { font-size: 40px; font-weight: 700; }
QLabel#compactTitle { font-size: 34px; font-weight: 700; }
QLabel#brand { color: #b6a5ff; font-size: 13px; font-weight: 700; }
QLabel#muted { color: #aeb5cb; }
QLabel#section { font-size: 19px; font-weight: 650; }
QPushButton, QComboBox {
  background: #24283a; border: 1px solid #373c54; border-radius: 9px; padding: 7px 12px; min-height: 22px;
}
QComboBox { border-radius: 14px; padding-right: 32px; }
QComboBox#modelSelector { combobox-popup: 0; }
QComboBox::drop-down {
  subcontrol-origin: padding; subcontrol-position: top right;
  width: 28px; border: none; background: transparent;
}
QComboBox::down-arrow { image: url("__CHEVRON__"); width: 12px; height: 8px; }
QComboBox QAbstractItemView {
  background: #191c29; border: 1px solid #373c54; border-radius: 10px;
  padding: 4px; selection-background-color: #3b345c; selection-color: #f4edff;
  outline: none;
}
QAbstractItemView#modelProfiles QScrollBar:vertical {
  background: #191c29; width: 9px; margin: 3px 0; border: none;
}
QAbstractItemView#modelProfiles QScrollBar::handle:vertical {
  background: #606482; border-radius: 4px; min-height: 24px;
}
QAbstractItemView#modelProfiles QScrollBar::handle:vertical:hover { background: #a592ff; }
QAbstractItemView#modelProfiles QScrollBar::add-line:vertical,
QAbstractItemView#modelProfiles QScrollBar::sub-line:vertical { height: 0; border: none; }
QAbstractItemView#modelProfiles QScrollBar::add-page:vertical,
QAbstractItemView#modelProfiles QScrollBar::sub-page:vertical { background: transparent; }
QPushButton:hover, QComboBox:hover { border-color: #a592ff; background: #313450; }
QPushButton:pressed { background: #414364; }
QPushButton:disabled { color: #858aa0; background: #212433; border-color: #303347; }
QPushButton#primary { background: #b6a5ff; color: #161229; font-weight: 700; border-color: #b6a5ff; }
QPushButton#primary:hover { background: #cebdff; }
QPushButton#primary:disabled { background: #333048; color: #a6a0b9; border-color: #393550; }
QListWidget { background: #141622; border: 1px solid #32354c; border-radius: 10px; padding: 5px; outline: none; }
QListWidget::item { padding: 9px; border-radius: 6px; }
QListWidget::item:selected { background: #3b345c; color: #f4edff; }
QProgressBar { background: #25283b; border: 0; border-radius: 4px; }
QProgressBar::chunk { background: #b6a5ff; border-radius: 4px; }
QSlider::groove:horizontal { height: 4px; background: #383b53; border-radius: 2px; }
QSlider::handle:horizontal { background: #b6a5ff; width: 14px; margin: -5px 0; border-radius: 7px; }
"""


STYLE = STYLE.replace("__CHEVRON__", (ROOT / "chevron.png").as_posix())


class ModelList(QListView):
    def __init__(self):
        super().__init__()
        self.setObjectName("modelProfiles")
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
        screen = QApplication.screenAt(QCursor.pos()) or QApplication.primaryScreen()
        available = screen.availableGeometry()
        compact = True
        self.folder = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.DownloadLocation))
        self.setAcceptDrops(True)
        self.worker = None
        self.previews = TemporaryDirectory(prefix="ilaria-image-")
        self.results = {}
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

        self.source = None
        opening = QHBoxLayout()
        layout.addLayout(opening)
        self.add_button = self.button(opening, "Open image…", self.choose_image)
        self.filename = label("Drop an image here", "muted")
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
        self.faces = QCheckBox("Restore faces (GFPGAN 1.4)")
        options.addWidget(self.faces)
        self.denoise_label = label("Denoise", "muted")
        options.addWidget(self.denoise_label)
        self.denoise = QSlider(Qt.Orientation.Horizontal)
        self.denoise.setRange(0, 10)
        self.denoise.setValue(10)
        self.denoise.setAccessibleName("Denoise strength")
        options.addWidget(self.denoise, 1)
        self.weights = label("", "muted")
        self.weights.setWordWrap(True)
        config.addWidget(self.weights)
        self.get_model = self.button(config, "Download checkpoint", lambda: self.run(True))

        config.addStretch()
        frame, preview = card("Preview", compact)
        layout.addWidget(frame, 2)
        self.compare = Comparison()
        preview.addWidget(self.compare, 1)
        export = QHBoxLayout()
        layout.addLayout(export)
        self.save_as = self.button(export, "Save…", self.save_copy)
        export.addStretch()
        actions = QHBoxLayout()
        layout.addLayout(actions)
        actions.addStretch()
        export.addWidget(label("Output format", "muted"))
        self.format = QComboBox()
        self.format.addItems(["PNG", "JPEG", "WebP"])
        export.addWidget(self.format)
        self.cancel = self.button(actions, "Cancel", self.stop)
        self.start = self.button(actions, "Enhance image", lambda: self.run(False))
        self.start.setObjectName("primary")
        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(7)
        layout.addWidget(self.bar)
        self.status = label("Open an image to begin.", "muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.tree.toggled.connect(self.refresh)
        self.faces.toggled.connect(self.refresh)
        self.denoise.valueChanged.connect(self.refresh)
        self.engine.currentTextChanged.connect(self.model_changed)
        self.scale.currentTextChanged.connect(self.refresh)
        self.format.currentTextChanged.connect(self.refresh)
        self.refresh()
        self.resize(min(1050, available.width()-24), min(780, available.height()-48))

    @staticmethod
    def button(layout, title, action):
        button = QPushButton(title)
        button.clicked.connect(action)
        button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addWidget(button)
        return button

    def model_changed(self, profile):
        self.scale.clear()
        if profile in CV_MODELS:
            self.scale.addItem(f"{CV_MODELS[profile][1]}×")
            self.device.setCurrentText("CPU")
        else:
            self.scale.addItems([f"{n}×" for n in range(1, 7)])
            self.scale.setCurrentText("4×")
            if profile == "RealESRGAN_x2plus":
                self.scale.setCurrentText("2×")
            self.device.setCurrentText("Auto")
        self.refresh()

    def save_copy(self):
        source = self.results[self.key(self.selection())]
        filename, _ = QFileDialog.getSaveFileName(self, "Save result as", str(self.folder / source.name),
                                                  f"Image (*{source.suffix})")
        if not filename:
            return
        if Path(filename).resolve() == source.resolve():
            return
        target = QSaveFile(filename)
        try:
            if not target.open(QIODevice.OpenModeFlag.WriteOnly):
                raise OSError(target.errorString())
            with source.open("rb") as stream:
                while chunk := stream.read(1024 * 1024):
                    if target.write(chunk) != len(chunk):
                        raise OSError(target.errorString())
            if not target.commit():
                raise OSError(target.errorString())
            self.status.setText(f"Saved: {filename}")
        except OSError as exc:
            target.cancelWriting()
            self.status.setText(str(exc))

    def selection(self):
        return self.source

    def key(self, source):
        return (source, self.engine.currentText(), self.scale.currentText(), self.format.currentText(),
                self.strength(), self.faces.isChecked(), self.tree.isChecked())

    def strength(self):
        return self.denoise.value()/10 if self.engine.currentText() == "Photos" else 1.0

    def refresh(self, *_):
        from studio_engine import checkpoint, missing_weights
        profile = self.engine.currentText()
        missing = missing_weights(profile, self.strength(), self.faces.isChecked(), self.tree.isChecked())
        ready = not missing
        idle = self.worker is None
        self.denoise_label.setText(f"Denoise {self.strength():.1f}")
        self.denoise_label.setVisible(profile == "Photos")
        self.denoise.setVisible(profile == "Photos")
        self.denoise.setEnabled(idle)
        self.faces.setEnabled(idle)
        self.tree.setEnabled(idle)
        self.engine_description.setText("Original left · Result right · Drag to compare · Scroll to zoom · Right-drag to pan · Double-click to fit")
        self.weights.setText(checkpoint(profile).name if ready else "Download required: " + ", ".join(p.name for p in missing))
        self.get_model.setVisible(not ready)
        self.get_model.setEnabled(idle and not ready)
        self.start.setEnabled(idle and ready and self.source is not None)
        self.cancel.setEnabled(not idle)
        for widget in (self.add_button, self.device, self.engine, self.scale, self.format):
            widget.setEnabled(idle)
        source = self.selection()
        self.device_label.setText("CPU / GPU · CPU only" if profile in CV_MODELS else "CPU / GPU")
        self.device.setEnabled(idle and profile not in CV_MODELS)
        result = self.results.get(self.key(source))
        self.save_as.setEnabled(bool(result and result.is_file()))
        self.compare.set_files(source, result)

    def add_files(self, paths):
        if self.worker:
            return
        for raw in paths:
            path = Path(raw).resolve()
            if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff") + RAW_EXT:
                self.source = path
                self.filename.setText(path.name)
                self.filename.setToolTip(str(path))
                self.status.setText("Ready to enhance.")
                self.refresh()
                break

    def dragEnterEvent(self, event):
        if not self.worker and event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event):
        self.add_files(url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile())
        event.acceptProposedAction()

    def choose_image(self):
        path, _ = QFileDialog.getOpenFileName(self, "Open image", "", "Images (*.png *.jpg *.jpeg *.webp *.bmp *.tif *.tiff " + " ".join("*"+ext for ext in RAW_EXT) + ")")
        if path:
            self.add_files([path])

    def run(self, downloading):
        files = [self.source] if self.source else []
        self.worker = Job(downloading, files, self.engine.currentText(), int(self.scale.currentText()[0]),
                          self.format.currentText(), self.device.currentData(), Path(self.previews.name),
                          denoise=self.strength(), face_enhance=self.faces.isChecked(), tree=self.tree.isChecked())
        self.worker.progress.connect(self.bar.setValue)
        self.worker.message.connect(self.status.setText)
        self.worker.result.connect(self.record)
        self.worker.finished.connect(self.finished)
        self.bar.setValue(0)
        self.status.setText("Downloading checkpoint…" if downloading else "Enhancing images…")
        self.refresh()
        self.worker.start()

    def record(self, source, path):
        self.results[self.key(source)] = path
        self.refresh()

    def finished(self):
        self.worker.deleteLater()
        self.worker = None
        self.refresh()

    def stop(self):
        if self.worker:
            self.worker.requestInterruption()
            self.status.setText("Cancelling…")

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
    result = Signal(object, object)

    def __init__(self, downloading, *args, denoise, face_enhance, tree):
        super().__init__()
        self.downloading = downloading
        self.args = args
        self.denoise = denoise
        self.tree = tree
        self.face_enhance = face_enhance

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError("Cancelled.")

    def run(self):
        try:
            if self.downloading:
                download(self.args[1], self.progress.emit, self.check, self.denoise, self.face_enhance, self.tree)
                message = "Checkpoint ready."
            else:
                enhance(*self.args, self.progress.emit, self.check, self.result.emit, self.denoise, self.face_enhance, self.tree)
                message = "Preview ready. Click Save… to export."
            self.progress.emit(100)
            self.message.emit(message)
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
    studio.show()
    sys.exit(app.exec())
