from PySide6.QtWidgets import QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFormLayout, QLabel, QSpinBox
from studio_options import ModelOptions, TILE_SIZES


class ModelDialog(QDialog):
    def __init__(self, parent, profile, options, torch_model, device, resizes, onnx_model):
        super().__init__(parent)
        self.setWindowTitle("Model settings")
        layout = QFormLayout(self)
        heading = QLabel(profile)
        heading.setObjectName("section")
        layout.addRow(heading)

        def choice(title, entries, value):
            box = QComboBox()
            box.addItems([str(n) for n in entries])
            box.setCurrentText(str(value))
            layout.addRow(title, box)
            return box

        self.auto_tile = QCheckBox("Automatic tile size")
        self.auto_tile.setChecked(options.auto_tile)
        self.auto_tile.setToolTip("Automatically pick a tile size from available GPU VRAM (or system RAM) and step down if memory runs low.")
        layout.addRow(self.auto_tile)
        self.tile = choice("Tile size (px)", TILE_SIZES, options.tile)
        self.tile.setToolTip("Smaller tiles reduce peak inference memory; larger tiles (up to 1024 px) are faster on high-VRAM GPUs.")
        def tile_state():
            self.tile.setEnabled(not self.auto_tile.isChecked())
        self.auto_tile.toggled.connect(tile_state)
        tile_state()
        self.padding = choice("Tile context (px)", (16,24,40,64), options.padding)
        self.padding.setToolTip("Extra pixels around each tile help avoid visible seams.")
        self.blend = QSpinBox()
        self.blend.setRange(0,100)
        self.blend.setSuffix(" %")
        self.blend.setValue(options.blend)
        self.blend.setToolTip("100% uses the model output; 0% uses the resized input before face restoration.")
        layout.addRow("Model contribution", self.blend)
        self.resample = choice("Resize filter", ("LANCZOS","BICUBIC","BILINEAR","NEAREST"), options.resample)
        self.resample.setToolTip("Used when resizing to a different scale, blending the input, or keeping source chroma.")
        self.alpha = choice("Alpha upscaling", ("Anti-aliased edges", "Lanczos", "Smooth edges", "Use selected AI model"),
                            options.alpha_mode)
        self.alpha.setToolTip("Anti-aliased edges removes stair-stepping and sharpens blurry cutout edges while preserving soft transparency. Smooth edges softens stair-steps; AI uses dual-background inference to align RGB and alpha cleanly.")
        self.mirror = QCheckBox("Average original and mirrored inference")
        self.mirror.setChecked(options.mirror)
        self.half = QCheckBox("Use FP16 on CUDA")
        self.half.setChecked(options.half)
        if torch_model:
            layout.addRow(self.mirror)
            layout.addRow(self.half)
            self.half.setEnabled(device != "CPU")
        self.threads = None
        if onnx_model:
            self.threads = choice("ONNX CPU threads (0 = auto)", (0,1,2,4,8), options.threads)
        self.chroma = QCheckBox("Keep source chroma")
        self.chroma.setToolTip("Use the enhanced luminance with the resized input colors.")
        self.chroma.setChecked(options.preserve_chroma)
        layout.addRow(self.chroma)
        def filter_state():
            self.resample.setEnabled(resizes or self.blend.value() < 100 or self.chroma.isChecked())
        self.blend.valueChanged.connect(filter_state)
        self.chroma.toggled.connect(filter_state)
        filter_state()
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addRow(buttons)

    def options(self):
        return ModelOptions(int(self.tile.currentText()),int(self.padding.currentText()),self.blend.value(),
                            self.resample.currentText(),self.mirror.isChecked(),self.half.isChecked(),
                            int(self.threads.currentText()) if self.threads else 0,self.chroma.isChecked(),
                            self.alpha.currentText(),self.auto_tile.isChecked())
