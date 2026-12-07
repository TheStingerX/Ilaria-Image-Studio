"""Checkpoint manager dialog: inspect disk usage, import custom models, download, or delete weights."""
from PySide6.QtCore import Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit,
    QListWidget, QListWidgetItem, QMessageBox, QProgressBar, QPushButton,
    QVBoxLayout,
)
from studio_engine import (
    CUSTOM_EXT, all_checkpoint_entries, clear_model_cache, fetch_weight,
    import_custom_model, refresh_custom_models,
)


def _fmt_bytes(num):
    if num <= 0:
        return "—"
    if num >= 1024 ** 3:
        return f"{num / (1024 ** 3):.2f} GB"
    if num >= 1024 ** 2:
        return f"{num / (1024 ** 2):.1f} MB"
    return f"{max(1, round(num / 1024))} KB"


class _DownloadWorker(QThread):
    progress = Signal(int)
    done = Signal(bool, str)

    def __init__(self, entry):
        super().__init__()
        self.entry = entry

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError("Cancelled.")

    def run(self):
        try:
            path = self.entry["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            fetch_weight(self.entry["profile"], path, self.entry["url"], self.progress.emit, self.check)
            self.progress.emit(100)
            self.done.emit(True, f"Downloaded {path.name}.")
        except Exception as exc:
            self.done.emit(False, str(exc))


class CheckpointsDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Checkpoint manager")
        self.setMinimumSize(640, 480)
        self.models_changed = False
        self.imported_profile = None
        self.worker = None
        self.entries = []

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        head = QHBoxLayout()
        title = QLabel("Checkpoint manager")
        title.setObjectName("section")
        head.addWidget(title)
        head.addStretch()
        self.summary = QLabel("")
        self.summary.setObjectName("muted")
        head.addWidget(self.summary)
        layout.addLayout(head)

        filters = QHBoxLayout()
        filters.setSpacing(8)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Filter models or filenames…")
        self.search.textChanged.connect(self._apply_filter)
        filters.addWidget(self.search, 1)
        self.category = QComboBox()
        self.category.addItems([
            "All", "Installed only", "Upscaler", "Custom", "Colorizer",
            "Face restoration", "Background removal", "Denoise / Cleanup",
        ])
        self.category.currentTextChanged.connect(self._apply_filter)
        filters.addWidget(self.category)
        layout.addLayout(filters)

        self.list = QListWidget()
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.currentRowChanged.connect(self._sync_buttons)
        layout.addWidget(self.list, 1)

        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setVisible(False)
        layout.addWidget(self.bar)

        self.status = QLabel("Manage downloaded checkpoints or import custom Spandrel / ONNX models.")
        self.status.setObjectName("muted")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        actions = QHBoxLayout()
        actions.setSpacing(8)
        self.import_btn = QPushButton("Import custom…")
        self.import_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.import_btn.setToolTip("Copy a .pth, .safetensors, .pt, .ckpt, or .onnx model into App/checkpoints/custom.")
        self.import_btn.clicked.connect(self._import_custom)
        actions.addWidget(self.import_btn)
        self.download_btn = QPushButton("Download")
        self.download_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.download_btn.clicked.connect(self._download_selected)
        actions.addWidget(self.download_btn)
        self.delete_btn = QPushButton("Delete")
        self.delete_btn.setObjectName("danger")
        self.delete_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.delete_btn.clicked.connect(self._delete_selected)
        actions.addWidget(self.delete_btn)
        actions.addStretch()
        self.cancel_btn = QPushButton("Cancel download")
        self.cancel_btn.setVisible(False)
        self.cancel_btn.clicked.connect(self._cancel_download)
        actions.addWidget(self.cancel_btn)
        self.close_btn = QPushButton("Close")
        self.close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.close_btn.clicked.connect(self.accept)
        actions.addWidget(self.close_btn)
        layout.addLayout(actions)

        self.reload_entries()

    def reload_entries(self):
        refresh_custom_models()
        self.entries = all_checkpoint_entries()
        installed = [e for e in self.entries if e["installed"]]
        total_size = sum(e["size"] for e in installed)
        self.summary.setText(f"{len(installed)}/{len(self.entries)} installed · {_fmt_bytes(total_size)}")
        self._apply_filter()

    def _apply_filter(self, *_):
        query = self.search.text().strip().lower()
        cat = self.category.currentText()
        prev_file = self._selected_entry()["filename"] if self._selected_entry() else None
        self.list.blockSignals(True)
        self.list.clear()
        select_row = -1
        for entry in self.entries:
            if cat == "Installed only" and not entry["installed"]:
                continue
            if cat not in ("All", "Installed only") and entry["category"] != cat:
                continue
            if query and query not in entry["label"].lower() and query not in entry["filename"].lower():
                continue
            badge = "✓" if entry["installed"] else "○"
            size_txt = _fmt_bytes(entry["size"]) if entry["installed"] else "not downloaded"
            text = f"{badge} [{entry['category']}] {entry['label']}  ({size_txt})"
            item = QListWidgetItem(text)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            item.setToolTip(f"{entry['path']}\nStatus: {size_txt}")
            if prev_file and entry["filename"] == prev_file:
                select_row = self.list.count()
            self.list.addItem(item)
        if select_row >= 0:
            self.list.setCurrentRow(select_row)
        elif self.list.count() > 0:
            self.list.setCurrentRow(0)
        self.list.blockSignals(False)
        self._sync_buttons()

    def _selected_entry(self):
        item = self.list.currentItem()
        return item.data(Qt.ItemDataRole.UserRole) if item is not None else None

    def _sync_buttons(self, *_):
        busy = self.worker is not None
        entry = self._selected_entry()
        self.import_btn.setEnabled(not busy)
        self.search.setEnabled(not busy)
        self.category.setEnabled(not busy)
        self.close_btn.setEnabled(not busy)
        self.cancel_btn.setVisible(busy)
        self.bar.setVisible(busy)
        self.download_btn.setEnabled(not busy and entry is not None and not entry["installed"] and bool(entry["url"]))
        self.delete_btn.setEnabled(not busy and entry is not None and entry["installed"])

    def _import_custom(self):
        filt = "AI models (" + " ".join("*" + ext for ext in CUSTOM_EXT) + ")"
        path, _ = QFileDialog.getOpenFileName(self, "Import custom model", "", filt)
        if not path:
            return
        self.status.setText("Validating custom model…")
        try:
            title = import_custom_model(path)
        except Exception as exc:
            self.status.setText(str(exc))
            QMessageBox.warning(self, "Import failed", str(exc))
            return
        self.models_changed = True
        self.imported_profile = title
        self.status.setText(f"Imported: {title}")
        self.reload_entries()

    def _download_selected(self):
        entry = self._selected_entry()
        if not entry or entry["installed"] or not entry["url"] or self.worker:
            return
        self.bar.setValue(0)
        self.status.setText(f"Downloading {entry['filename']}…")
        self.worker = _DownloadWorker(entry)
        self.worker.progress.connect(self.bar.setValue)
        self.worker.done.connect(self._download_finished)
        self._sync_buttons()
        self.worker.start()

    def _cancel_download(self):
        if self.worker:
            self.worker.requestInterruption()
            self.status.setText("Cancelling download…")

    def _download_finished(self, ok, message):
        self.worker.deleteLater()
        self.worker = None
        if ok:
            self.models_changed = True
        self.status.setText(message)
        self.reload_entries()

    def _delete_selected(self):
        entry = self._selected_entry()
        if not entry or not entry["installed"] or self.worker:
            return
        reply = QMessageBox.question(
            self,
            "Delete checkpoint",
            f"Delete {entry['filename']} ({_fmt_bytes(entry['size'])}) from disk?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        clear_model_cache()
        try:
            entry["path"].unlink(missing_ok=True)
        except OSError as exc:
            self.status.setText(str(exc))
            return
        self.models_changed = True
        self.status.setText(f"Deleted {entry['filename']}.")
        self.reload_entries()

    def closeEvent(self, event):
        if self.worker:
            self._cancel_download()
            event.ignore()
        else:
            event.accept()
