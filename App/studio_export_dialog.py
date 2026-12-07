"""Dialog for post-processing adjustments, custom target resolution, metadata, and batch export naming."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QHBoxLayout,
    QLabel, QLineEdit, QPushButton, QSlider, QSpinBox, QTabWidget, QVBoxLayout,
    QWidget,
)
from studio_options import (
    DEFAULT_NAMING, ExportOptions, PostOptions, TargetSize, format_export_stem,
)


class ExportAdjustDialog(QDialog):
    def __init__(self, parent, post: PostOptions, target: TargetSize, export: ExportOptions,
                 sample_model="realesr-general-x4v3", sample_scale=4, sample_fmt="PNG",
                 colorized=False, bg_removed=False):
        super().__init__(parent)
        self.setWindowTitle("Adjust & export settings")
        self.setMinimumWidth(510)
        self._sample = (sample_model, sample_scale, sample_fmt, colorized, bg_removed)

        root = QVBoxLayout(self)
        tabs = QTabWidget()
        tabs.setUsesScrollButtons(False)
        root.addWidget(tabs, 1)

        # --- Tab 1: Post-processing ---
        adj_tab = QWidget()
        adj_tab.setObjectName("transparent")
        adj_layout = QFormLayout(adj_tab)
        adj_layout.setSpacing(10)

        def make_slider(lo, hi, value, suffix="%"):
            row = QHBoxLayout()
            slider = QSlider(Qt.Orientation.Horizontal)
            slider.setRange(lo, hi)
            slider.setValue(value)
            val_lbl = QLabel(f"{value}{suffix}")
            val_lbl.setObjectName("muted")
            val_lbl.setMinimumWidth(42)
            slider.valueChanged.connect(lambda v: val_lbl.setText(f"{v}{suffix}"))
            row.addWidget(slider, 1)
            row.addWidget(val_lbl)
            return slider, row

        self.sharpen, row = make_slider(0, 100, post.sharpen)
        self.sharpen.setToolTip("Subtle Unsharp Mask applied after upscaling.")
        adj_layout.addRow("Sharpen", row)
        self.grain, row = make_slider(0, 100, post.grain)
        self.grain.setToolTip("Fine luminance film grain to reduce smooth/waxy AI look on photos.")
        adj_layout.addRow("Film grain", row)
        self.contrast, row = make_slider(50, 150, post.contrast)
        adj_layout.addRow("Contrast", row)
        self.saturation, row = make_slider(0, 200, post.saturation)
        adj_layout.addRow("Saturation", row)

        reset_row = QHBoxLayout()
        reset_btn = QPushButton("Reset adjustments")
        reset_btn.setObjectName("chip")
        reset_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        reset_btn.clicked.connect(self._reset_post)
        reset_row.addWidget(reset_btn)
        reset_row.addStretch()
        adj_layout.addRow(reset_row)
        tabs.addTab(adj_tab, "Post-processing")

        # --- Tab 2: Target size & Export ---
        exp_tab = QWidget()
        exp_tab.setObjectName("transparent")
        exp_layout = QFormLayout(exp_tab)
        exp_layout.setSpacing(10)

        self.size_mode = QComboBox()
        self.size_mode.addItem("Use scale selector (default)", "scale")
        self.size_mode.addItem("Fit max side (px)", "max_side")
        self.size_mode.addItem("Exact width × height (px)", "exact")
        idx = self.size_mode.findData(target.mode)
        self.size_mode.setCurrentIndex(max(0, idx))
        exp_layout.addRow("Output size", self.size_mode)

        presets_row = QHBoxLayout()
        for title, mode, w, h in (
            ("1080p", "exact", 1920, 1080),
            ("1440p", "exact", 2560, 1440),
            ("4K", "exact", 3840, 2160),
            ("Max 2048", "max_side", 2048, 2048),
            ("Max 4096", "max_side", 4096, 4096),
        ):
            chip = QPushButton(title)
            chip.setObjectName("chip")
            chip.setCursor(Qt.CursorShape.PointingHandCursor)
            chip.clicked.connect(lambda _=False, m=mode, pw=w, ph=h: self._apply_preset(m, pw, ph))
            presets_row.addWidget(chip)
        presets_row.addStretch()
        exp_layout.addRow("Presets", presets_row)

        dims_row = QHBoxLayout()
        self.width_spin = QSpinBox()
        self.width_spin.setRange(16, 32768)
        self.width_spin.setSuffix(" px")
        self.width_spin.setValue(target.width)
        self.height_spin = QSpinBox()
        self.height_spin.setRange(16, 32768)
        self.height_spin.setSuffix(" px")
        self.height_spin.setValue(target.height)
        dims_row.addWidget(self.width_spin)
        self.x_lbl = QLabel("×")
        self.x_lbl.setObjectName("muted")
        dims_row.addWidget(self.x_lbl)
        dims_row.addWidget(self.height_spin)
        self.width_label = QLabel("Dimensions")
        exp_layout.addRow(self.width_label, dims_row)

        self.keep_aspect = QCheckBox("Keep aspect ratio (fit inside box)")
        self.keep_aspect.setChecked(target.keep_aspect)
        exp_layout.addRow(self.keep_aspect)

        self.preserve_meta = QCheckBox("Preserve EXIF metadata && ICC color profile")
        self.preserve_meta.setChecked(export.preserve_metadata)
        self.preserve_meta.setToolTip("Keeps camera EXIF (with Orientation reset after auto-rotate) and embedded ICC profiles on supported formats.")
        exp_layout.addRow(self.preserve_meta)

        self.naming = QLineEdit(export.naming_pattern or DEFAULT_NAMING)
        self.naming.setPlaceholderText(DEFAULT_NAMING)
        self.naming.setToolTip("Tokens: {name}, {model}, {scale}, {w}, {h}, {fmt}, {color}, {bg}")
        exp_layout.addRow("Filename pattern", self.naming)

        self.naming_preview = QLabel("")
        self.naming_preview.setObjectName("muted")
        self.naming_preview.setWordWrap(True)
        exp_layout.addRow("Example", self.naming_preview)

        self.include_sub = QCheckBox("Include subfolders in Add folder / folder drop")
        self.include_sub.setChecked(export.include_subfolders)
        exp_layout.addRow(self.include_sub)

        self.keep_tree = QCheckBox("Keep subfolder structure in Save all")
        self.keep_tree.setChecked(export.keep_folder_structure)
        exp_layout.addRow(self.keep_tree)

        tabs.addTab(exp_tab, "Target size && Export")

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

        self.size_mode.currentIndexChanged.connect(self._sync_size_fields)
        self.width_spin.valueChanged.connect(self._update_example)
        self.height_spin.valueChanged.connect(self._update_example)
        self.naming.textChanged.connect(self._update_example)
        self._sync_size_fields()

    def _reset_post(self):
        self.sharpen.setValue(0)
        self.grain.setValue(0)
        self.contrast.setValue(100)
        self.saturation.setValue(100)

    def _apply_preset(self, mode, w, h):
        idx = self.size_mode.findData(mode)
        if idx >= 0:
            self.size_mode.setCurrentIndex(idx)
        self.width_spin.setValue(w)
        self.height_spin.setValue(h)
        self._sync_size_fields()

    def _sync_size_fields(self, *_):
        mode = self.size_mode.currentData()
        self.width_spin.setEnabled(mode != "scale")
        self.height_spin.setVisible(mode == "exact")
        self.x_lbl.setVisible(mode == "exact")
        self.keep_aspect.setVisible(mode == "exact")
        self.width_label.setText("Max side" if mode == "max_side" else "Dimensions")
        self._update_example()

    def _update_example(self, *_):
        model, scale, fmt, colorized, bg_removed = self._sample
        t = self.target_size()
        rw, rh = t.resolve(512, 512, scale)
        stem = format_export_stem(
            self.naming.text(),
            name="photo",
            model=model,
            scale_label=t.label(scale),
            width=rw,
            height=rh,
            fmt=fmt,
            colorized=colorized,
            bg_removed=bg_removed,
        )
        ext = "jpg" if fmt == "JPEG" else fmt.lower()
        self.naming_preview.setText(f"{stem}.{ext}  (tokens: {{name}} {{model}} {{scale}} {{w}} {{h}} {{fmt}} {{color}} {{bg}})")

    def post_options(self):
        return PostOptions(
            sharpen=self.sharpen.value(),
            grain=self.grain.value(),
            contrast=self.contrast.value(),
            saturation=self.saturation.value(),
        )

    def target_size(self):
        return TargetSize(
            mode=self.size_mode.currentData(),
            width=self.width_spin.value(),
            height=self.height_spin.value(),
            keep_aspect=self.keep_aspect.isChecked(),
        )

    def export_options(self):
        pattern = self.naming.text().strip() or DEFAULT_NAMING
        return ExportOptions(
            preserve_metadata=self.preserve_meta.isChecked(),
            naming_pattern=pattern,
            include_subfolders=self.include_sub.isChecked(),
            keep_folder_structure=self.keep_tree.isChecked(),
        )
