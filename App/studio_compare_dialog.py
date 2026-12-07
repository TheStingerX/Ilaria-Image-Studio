"""Dialog to select (and optionally download) upscalers or colorizers to compare on the current image."""
from PySide6.QtCore import QRectF, QSize, Qt, QThread, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication, QDialog, QDialogButtonBox, QHBoxLayout, QLabel, QListWidget,
    QListWidgetItem, QProgressBar, QPushButton, QStyle, QStyledItemDelegate,
    QStyleOptionViewItem, QTabWidget, QVBoxLayout, QWidget,
)
from studio_bgremove import DEFAULT_BG_MODEL
from studio_colorize import COLORIZERS, weight_name as colorizer_weight
from studio_engine import (
    CKPT_DIR, EXTRA_URLS, MODELS, fetch_weight, is_fixed_scale,
    missing_weights, model_purpose, native_scale, primary_weight_url,
)

ROLE_NAME = Qt.ItemDataRole.UserRole
ROLE_MISSING = Qt.ItemDataRole.UserRole + 1
ROLE_READY = Qt.ItemDataRole.UserRole + 2
ROLE_PURPOSE = Qt.ItemDataRole.UserRole + 10

PURPOSE_STYLES = {
    "photo": ("#172e28", "#28594b", "#7ee2b8"),
    "anime": ("#2a2542", "#473c73", "#d8caff"),
    "fast": ("#332919", "#5c4928", "#f5c97a"),
    "custom": ("#1a283b", "#2e4a6d", "#8ec8ff"),
}


class ModelPurposeDelegate(QStyledItemDelegate):
    """Paints a right-aligned purpose pill without altering DisplayRole text."""

    _PAD_X = 7
    _RIGHT_MARGIN = 10
    _GAP = 12

    @staticmethod
    def _badge_font(base_font):
        font = QFont(base_font)
        font.setPixelSize(11)
        font.setWeight(QFont.Weight.DemiBold)
        return font

    def sizeHint(self, option, index):
        size = super().sizeHint(option, index)
        purpose = index.data(ROLE_PURPOSE)
        if not purpose:
            return size
        tag_text = purpose[0]
        fm = QFontMetrics(self._badge_font(option.font))
        bw = fm.horizontalAdvance(tag_text) + self._PAD_X * 2
        return QSize(size.width() + bw + self._GAP + self._RIGHT_MARGIN + 8, max(size.height(), 30))

    def paint(self, painter, option, index):
        purpose = index.data(ROLE_PURPOSE)
        if not purpose:
            super().paint(painter, option, index)
            return
        tag_text, kind = purpose
        bg, border, fg = PURPOSE_STYLES.get(kind, PURPOSE_STYLES["custom"])

        opt = QStyleOptionViewItem(option)
        self.initStyleOption(opt, index)
        widget = opt.widget
        style = widget.style() if widget is not None else QApplication.style()

        bfont = self._badge_font(opt.font)
        bfm = QFontMetrics(bfont)
        bw = bfm.horizontalAdvance(tag_text) + self._PAD_X * 2
        bh = min(max(16, opt.rect.height() - 6), bfm.height() + 5)

        text_rect = style.subElementRect(QStyle.SubElement.SE_ItemViewItemText, opt, widget)
        badge_right = opt.rect.right() - self._RIGHT_MARGIN
        badge_left = badge_right - bw
        show_badge = badge_left >= text_rect.left() + 48
        if show_badge and opt.text:
            avail_w = max(24, badge_left - self._GAP - text_rect.left())
            if opt.fontMetrics.horizontalAdvance(opt.text) > avail_w:
                elide = opt.textElideMode if opt.textElideMode != Qt.TextElideMode.ElideNone else Qt.TextElideMode.ElideMiddle
                opt.text = opt.fontMetrics.elidedText(opt.text, elide, avail_w)

        style.drawControl(QStyle.ControlElement.CE_ItemViewItem, opt, painter, widget)
        if not show_badge:
            return

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if not (opt.state & QStyle.StateFlag.State_Enabled) or index.data(ROLE_READY) is False:
            painter.setOpacity(0.58)
        top = opt.rect.top() + (opt.rect.height() - bh) / 2.0
        pill = QRectF(badge_left, top, bw, bh)
        painter.setBrush(QColor(bg))
        painter.setPen(QPen(QColor(border), 1.0))
        painter.drawRoundedRect(pill.adjusted(0.5, 0.5, -0.5, -0.5), 7.0, 7.0)
        painter.setFont(bfont)
        painter.setPen(QColor(fg))
        painter.drawText(pill, Qt.AlignmentFlag.AlignCenter, tag_text)
        painter.restore()


def effective_scale(profile, preferred_scale):
    if is_fixed_scale(profile):
        return native_scale(profile)
    return max(1, min(8, int(preferred_scale)))


def _can_download(profile, missing_paths):
    if not missing_paths:
        return False
    primary = primary_weight_url(profile)
    return all(bool(EXTRA_URLS.get(p.name, primary)) for p in missing_paths)


class _CompareDownloadWorker(QThread):
    progress = Signal(int)
    status = Signal(str)
    done = Signal(bool, str, str, str)  # ok, message, mode, item_name

    def __init__(self, mode, item_name, profile, missing_paths):
        super().__init__()
        self.mode = mode
        self.item_name = item_name
        self.profile = profile
        self.missing_paths = list(missing_paths)

    def check(self):
        if self.isInterruptionRequested():
            raise InterruptedError("Cancelled.")

    def run(self):
        total = len(self.missing_paths)
        primary = primary_weight_url(self.profile)
        try:
            for idx, path in enumerate(self.missing_paths):
                self.check()
                url = EXTRA_URLS.get(path.name, primary)
                if not url:
                    raise ValueError(f"Missing custom model file: {path.name}")
                prefix = f"Downloading ({idx + 1}/{total}): " if total > 1 else "Downloading "
                self.status.emit(f"{prefix}{path.name}…")
                path.parent.mkdir(parents=True, exist_ok=True)

                def on_prog(val, i=idx):
                    self.progress.emit(min(99, int((i + val / 100.0) * 100.0 / total)))

                fetch_weight(self.profile, path, url, on_prog, self.check)
            self.progress.emit(100)
            self.done.emit(True, f"Downloaded {self.item_name}. Ready to compare.", self.mode, self.item_name)
        except Exception as exc:
            self.done.emit(False, str(exc), self.mode, self.item_name)


class CompareDialog(QDialog):
    def __init__(self, parent, current_profile, preferred_scale, denoise, face_enhance,
                 tree, colorize, colorize_model, cached_profiles,
                 face_model="GFPGAN 1.4", dejpeg=False, bg_remove=False, bg_model="",
                 cached_colorizers=None, start_on_colorizers=False):
        super().__init__(parent)
        self.setWindowTitle("Compare models")
        self.setMinimumSize(680, 490)
        self._current_profile = current_profile
        self._preferred_scale = preferred_scale
        self._denoise = denoise
        self._face_enhance = face_enhance
        self._tree = tree
        self._colorize = colorize
        self._colorize_model = colorize_model
        self._cached_profiles = set(cached_profiles or ())
        self._face_model = face_model
        self._dejpeg = dejpeg
        self._bg_remove = bg_remove
        self._bg_model = bg_model or DEFAULT_BG_MODEL
        self._cached_colorizers = set(cached_colorizers or ())
        self.models_changed = False
        self.worker = None

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        heading = QLabel("Compare models")
        heading.setObjectName("section")
        layout.addWidget(heading)

        subtitle = QLabel(
            "Select 2 or more downloaded models to run on the current image (or active ROI). "
            "Click any not-downloaded model to download it here. Cached results are reused automatically."
        )
        subtitle.setObjectName("muted")
        subtitle.setWordWrap(True)
        layout.addWidget(subtitle)

        self.tabs = QTabWidget()
        self.tabs.setUsesScrollButtons(False)
        layout.addWidget(self.tabs, 1)

        # --- Tab 1: Upscalers ---
        up_tab = QWidget()
        up_tab.setObjectName("transparent")
        up_lay = QVBoxLayout(up_tab)
        up_lay.setContentsMargins(6, 8, 6, 6)
        self.list = QListWidget()
        self.list.setAccessibleName("Upscaling models to compare")
        self.list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.list.setItemDelegate(ModelPurposeDelegate(self.list))
        up_lay.addWidget(self.list, 1)
        self.up_hint = QLabel("Select a not-downloaded model above and click Download to compare more upscalers.")
        self.up_hint.setObjectName("muted")
        self.up_hint.setWordWrap(True)
        up_lay.addWidget(self.up_hint)
        self.tabs.addTab(up_tab, "Upscalers")

        # --- Tab 2: Colorizers ---
        col_tab = QWidget()
        col_tab.setObjectName("transparent")
        col_lay = QVBoxLayout(col_tab)
        col_lay.setContentsMargins(6, 8, 6, 6)
        self.color_list = QListWidget()
        self.color_list.setAccessibleName("Colorization models to compare")
        self.color_list.setTextElideMode(Qt.TextElideMode.ElideMiddle)
        self.color_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        col_lay.addWidget(self.color_list, 1)
        col_note = QLabel(f"Uses current upscaler ({current_profile}) and color intensity slider.")
        col_note.setObjectName("muted")
        col_note.setWordWrap(True)
        col_lay.addWidget(col_note)
        self.tabs.addTab(col_tab, "Colorizers")

        quick = QHBoxLayout()
        quick.setSpacing(6)
        self.all_btn = QPushButton("Select all ready")
        self.all_btn.setObjectName("chip")
        self.all_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.all_btn.clicked.connect(lambda: self._set_all(Qt.CheckState.Checked))
        self.none_btn = QPushButton("Clear")
        self.none_btn.setObjectName("chip")
        self.none_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.none_btn.clicked.connect(lambda: self._set_all(Qt.CheckState.Unchecked))
        self.download_btn = QPushButton("Download")
        self.download_btn.setObjectName("chip")
        self.download_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.download_btn.setToolTip("Download the highlighted model checkpoint.")
        self.download_btn.clicked.connect(self._download_selected)
        self.cancel_dl_btn = QPushButton("Cancel download")
        self.cancel_dl_btn.setObjectName("chip")
        self.cancel_dl_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.cancel_dl_btn.setVisible(False)
        self.cancel_dl_btn.clicked.connect(self._cancel_download)
        self.count_label = QLabel("")
        self.count_label.setObjectName("muted")
        quick.addWidget(self.all_btn)
        quick.addWidget(self.none_btn)
        quick.addWidget(self.download_btn)
        quick.addWidget(self.cancel_dl_btn)
        quick.addStretch()
        quick.addWidget(self.count_label)
        layout.addLayout(quick)

        self.bar = QProgressBar()
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(6)
        self.bar.setVisible(False)
        layout.addWidget(self.bar)

        self.dl_status = QLabel("")
        self.dl_status.setObjectName("muted")
        self.dl_status.setWordWrap(True)
        self.dl_status.setVisible(False)
        layout.addWidget(self.dl_status)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self.run_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        self.run_button.setText("Run comparison")
        self.run_button.setObjectName("primary")
        self.close_button = buttons.button(QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

        self._populate_lists(initial=True)
        if start_on_colorizers and self._ready_color_count >= 2:
            self.tabs.setCurrentIndex(1)

        self.list.itemChanged.connect(self._update_state)
        self.list.currentRowChanged.connect(self._update_state)
        self.color_list.itemChanged.connect(self._update_state)
        self.color_list.currentRowChanged.connect(self._update_state)
        self.tabs.currentChanged.connect(self._update_state)
        self._update_state()

    @staticmethod
    def _checked_names(widget):
        out = set()
        for row in range(widget.count()):
            item = widget.item(row)
            if (item.flags() & Qt.ItemFlag.ItemIsUserCheckable) and item.checkState() == Qt.CheckState.Checked:
                out.add(item.data(ROLE_NAME))
        return out

    def _populate_lists(self, initial=False, auto_check=None, focus_name=None):
        """Rebuild upscaler and colorizer lists, preserving checked selections."""
        muted_fg = QColor("#8c92ab")
        checked_up = set() if initial else self._checked_names(self.list)
        checked_col = set() if initial else self._checked_names(self.color_list)
        if auto_check:
            amode, aname = auto_check
            (checked_col if amode == "colorizers" else checked_up).add(aname)

        # --- Upscalers ---
        ready_profiles, missing_profiles = [], []
        for profile in MODELS:
            strength = self._denoise if profile == "Photos" else 1.0
            miss = missing_weights(
                profile, strength, self._face_enhance, self._tree,
                self._colorize, self._colorize_model,
                face_model=self._face_model, dejpeg=self._dejpeg,
                bg_remove=self._bg_remove, bg_model=self._bg_model,
            )
            (missing_profiles if miss else ready_profiles).append((profile, miss))
        if initial:
            ready_set = {p for p, _ in ready_profiles}
            if self._current_profile in ready_set:
                checked_up.add(self._current_profile)
                for p, _ in ready_profiles:
                    if p != self._current_profile:
                        checked_up.add(p)
                        break

        self.list.blockSignals(True)
        self.list.clear()
        focus_up = -1
        for profile, _ in ready_profiles:
            scale = effective_scale(profile, self._preferred_scale)
            tags = [f"{scale}×"]
            if profile in self._cached_profiles:
                tags.append("cached")
            item = QListWidgetItem(f"{profile}  ({' · '.join(tags)})")
            item.setData(ROLE_NAME, profile)
            item.setData(ROLE_MISSING, [])
            item.setData(ROLE_READY, True)
            purpose = model_purpose(profile)
            if purpose:
                item.setData(ROLE_PURPOSE, purpose)
                item.setToolTip(f"Best for: {purpose[0]}")
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if profile in checked_up else Qt.CheckState.Unchecked)
            if focus_name and profile == focus_name:
                focus_up = self.list.count()
            self.list.addItem(item)
        for profile, miss in missing_profiles:
            scale = effective_scale(profile, self._preferred_scale)
            item = QListWidgetItem(f"○ {profile}  ({scale}× · not downloaded)")
            item.setData(ROLE_NAME, profile)
            item.setData(ROLE_MISSING, miss)
            item.setData(ROLE_READY, False)
            purpose = model_purpose(profile)
            if purpose:
                item.setData(ROLE_PURPOSE, purpose)
            item.setForeground(muted_fg)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            dl_tip = "Click Download to fetch: " + ", ".join(p.name for p in miss)
            item.setToolTip(f"Best for: {purpose[0]}\n{dl_tip}" if purpose else dl_tip)
            if focus_name and profile == focus_name:
                focus_up = self.list.count()
            self.list.addItem(item)
        if focus_up >= 0:
            self.list.setCurrentRow(focus_up)
        self.list.blockSignals(False)
        self.up_hint.setVisible(len(ready_profiles) < 2)
        self.tabs.setTabText(0, f"Upscalers ({len(ready_profiles)})")

        # --- Colorizers ---
        ready_cols, missing_cols = [], []
        base_missing = missing_weights(
            self._current_profile,
            self._denoise if self._current_profile == "Photos" else 1.0,
            self._face_enhance, self._tree, False, self._colorize_model,
            face_model=self._face_model, dejpeg=self._dejpeg,
            bg_remove=self._bg_remove, bg_model=self._bg_model,
        )
        for cname in COLORIZERS:
            cpath = CKPT_DIR / colorizer_weight(cname)
            miss = list(base_missing)
            if not cpath.is_file() or cpath.stat().st_size == 0:
                miss.append(cpath)
            (missing_cols if miss else ready_cols).append((cname, miss))
        if initial:
            ready_cset = {c for c, _ in ready_cols}
            if self._colorize_model in ready_cset:
                checked_col.add(self._colorize_model)
            for cname, _ in ready_cols:
                if len(checked_col) < 2:
                    checked_col.add(cname)

        self.color_list.blockSignals(True)
        self.color_list.clear()
        focus_col = -1
        for cname, _ in ready_cols:
            tag = "cached" if cname in self._cached_colorizers else "ready"
            item = QListWidgetItem(f"{cname}  ({tag})")
            item.setData(ROLE_NAME, cname)
            item.setData(ROLE_MISSING, [])
            item.setData(ROLE_READY, True)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if cname in checked_col else Qt.CheckState.Unchecked)
            if focus_name and cname == focus_name:
                focus_col = self.color_list.count()
            self.color_list.addItem(item)
        for cname, miss in missing_cols:
            item = QListWidgetItem(f"○ {cname}  (not downloaded)")
            item.setData(ROLE_NAME, cname)
            item.setData(ROLE_MISSING, miss)
            item.setData(ROLE_READY, False)
            item.setForeground(muted_fg)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            item.setToolTip("Click Download to fetch: " + ", ".join(p.name for p in miss))
            if focus_name and cname == focus_name:
                focus_col = self.color_list.count()
            self.color_list.addItem(item)
        if focus_col >= 0:
            self.color_list.setCurrentRow(focus_col)
        self.color_list.blockSignals(False)
        self._ready_color_count = len(ready_cols)
        self.tabs.setTabText(1, f"Colorizers ({len(ready_cols)})")

    def _active_list(self):
        return self.color_list if self.tabs.currentIndex() == 1 else self.list

    def compare_mode(self):
        return "colorizers" if self.tabs.currentIndex() == 1 else "upscalers"

    def _set_all(self, state):
        if self.worker is not None:
            return
        widget = self._active_list()
        widget.blockSignals(True)
        for row in range(widget.count()):
            item = widget.item(row)
            if item.flags() & Qt.ItemFlag.ItemIsUserCheckable:
                item.setCheckState(state)
        widget.blockSignals(False)
        self._update_state()

    def _highlighted_download(self):
        item = self._active_list().currentItem()
        if item is None or item.data(ROLE_READY):
            return None
        name = item.data(ROLE_NAME)
        miss = item.data(ROLE_MISSING) or []
        mode = self.compare_mode()
        profile = self._current_profile if mode == "colorizers" else name
        if not _can_download(profile, miss):
            return None
        return mode, name, profile, miss

    def _download_selected(self):
        if self.worker is not None:
            return
        target = self._highlighted_download()
        if target is None:
            return
        mode, name, profile, miss = target
        self.bar.setValue(0)
        self.bar.setVisible(True)
        self.dl_status.setText(f"Downloading {miss[0].name}…")
        self.dl_status.setVisible(True)
        self.worker = _CompareDownloadWorker(mode, name, profile, miss)
        self.worker.progress.connect(self.bar.setValue)
        self.worker.status.connect(self.dl_status.setText)
        self.worker.done.connect(self._download_finished)
        self._update_state()
        self.worker.start()

    def _cancel_download(self):
        if self.worker is not None:
            self.worker.requestInterruption()
            self.dl_status.setText("Cancelling download…")

    def _download_finished(self, ok, message, mode, name):
        self.worker.deleteLater()
        self.worker = None
        self.bar.setVisible(False)
        self.dl_status.setText(message)
        self.dl_status.setVisible(True)
        if ok:
            self.models_changed = True
            self._populate_lists(initial=False, auto_check=(mode, name), focus_name=name)
        else:
            self._populate_lists(initial=False, focus_name=name)
        self._update_state()

    def _update_state(self, *_):
        busy = self.worker is not None
        picked = len(self.selected_items())
        self.count_label.setText(f"{picked} selected")
        self.run_button.setEnabled(not busy and picked >= 2)
        self.close_button.setEnabled(not busy)
        self.all_btn.setEnabled(not busy)
        self.none_btn.setEnabled(not busy)
        self.tabs.setEnabled(not busy)
        dl_info = None if busy else self._highlighted_download()
        self.download_btn.setVisible(not busy)
        self.download_btn.setEnabled(dl_info is not None)
        if dl_info is not None:
            self.download_btn.setToolTip("Download: " + ", ".join(p.name for p in dl_info[3]))
        else:
            self.download_btn.setToolTip("Highlight a not-downloaded model to download its checkpoint.")
        self.cancel_dl_btn.setVisible(busy)

    def selected_items(self):
        widget = self._active_list()
        chosen = []
        for row in range(widget.count()):
            item = widget.item(row)
            if (item.flags() & Qt.ItemFlag.ItemIsUserCheckable) and item.checkState() == Qt.CheckState.Checked:
                chosen.append(item.data(ROLE_NAME))
        return chosen

    def selected_profiles(self):
        return self.selected_items()

    def reject(self):
        if self.worker is not None:
            self._cancel_download()
            return
        super().reject()

    def closeEvent(self, event):
        if self.worker is not None:
            self._cancel_download()
            event.ignore()
        else:
            event.accept()
