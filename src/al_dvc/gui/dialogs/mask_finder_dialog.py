"""Automatic mask: the regions that cannot be tracked, proposed and then chosen.

A small tool window next to the slices. Two things it can find:

* regions without texture inside the material -- a void, an inclusion, a destroyed zone -- where the
  speckle that correlation needs is missing. The search proposes candidates; the slices show them
  (red: to exclude, amber: kept), a click on a region or on its row toggles it, and *Apply* turns the
  choice into one undoable operation of the mask;
* the sample against its background, by an intensity threshold (Otsu) -- the tool this button always was.

The window never computes on the UI thread: it starts the jobs of the state and follows their signals.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QColor, QIcon, QImage, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from al_dvc.core.config import length_unit

from ..app_state import AppState
from ..i18n import tr_noop
from ..mask_editor import MaskOp
from ..mask_finder import EXCLUDED, KEPT, TOOLS
from ..theme import current_colors
from ..widgets import guard_wheel

METHODS = ("texture", "threshold")
PAINT_SWATCH = {"leave": "#ff3fd0", "keep": "#3fdc5a", "erase": None}  # as the strokes on the slices
BRUSH_RANGE = (1, 100)  # voxels
COLUMNS = ("exclude", "index", "size", "kind")
SENSITIVITY_DEFAULT = 50  # percent
# stage names the jobs report, as shown to the user (anything else is shown as it comes)
STAGES = {
    "threshold": tr_noop("threshold"),
    "fill holes": tr_noop("filling holes"),
    "largest component": tr_noop("largest piece"),
    "done": tr_noop("done"),
    "features": tr_noop("describing the blocks"),
    "train": tr_noop("learning from the strokes"),
    "predict": tr_noop("applying what was learnt"),
    "feature size": tr_noop("measuring the speckle size"),
    "texture": tr_noop("measuring the local texture"),
    "scale": tr_noop("choosing the scale"),
    "regions": tr_noop("finding the regions"),
    "mask": tr_noop("tracing the boundaries"),
}
KINDS = {"dark": tr_noop("dark"), "flat": tr_noop("no texture")}
# what the search says about its own result (al_dvc.mask.NOTES)
NOTES = {
    "nonfinite": tr_noop("Voxels that are not numbers were treated as having no texture."),
    "uneven_texture": tr_noop(
        "The texture of the material is uneven even at the largest scale tried: look at the candidates with care."
    ),
    "scale_raised": tr_noop("The scale asked for is below what the voxels resolve; a larger one was used."),
    "feature_fallback": tr_noop(
        "The speckle size could not be measured and a default was used: set the scale by hand if the regions look wrong."
    ),
}
ADJUST_DELAY_MS = 350  # after the last move of the sensitivity slider
OVERVIEW_PIXELS = 300  # the longer side of the overview picture
OVERVIEW_COLOURS = {KEPT: (255, 184, 26), EXCLUDED: (255, 64, 64)}  # as on the slices
OVERVIEW_ALPHA = {KEPT: 0.55, EXCLUDED: 0.75}


def overview_image(projection, background, classes) -> tuple[np.ndarray, int]:
    """``(rgb, stride)``: every candidate seen along z over the grey values, y upwards as on the slices.

    ``projection`` is the label seen first along z, ``background`` the grey values on any coarser grid
    (or ``None``), ``classes`` the look-up table of :meth:`Candidates.classes`. ``rgb`` is uint8
    ``(rows, columns, 3)`` and shows every ``stride``-th voxel.
    """
    stride = max(1, -(-max(projection.shape) // OVERVIEW_PIXELS))
    small = projection[::stride, ::stride]
    rows, cols = small.shape
    grey = np.full((rows, cols), 40.0, dtype=np.float32)
    if background is not None and background.size:
        b = np.asarray(background, dtype=np.float32)
        b = b[np.ix_(np.arange(rows) * b.shape[0] // rows, np.arange(cols) * b.shape[1] // cols)]
        finite = b[np.isfinite(b)]
        if finite.size:
            lo, hi = np.percentile(finite, (1.0, 99.5))
            grey = np.clip((np.nan_to_num(b, nan=lo) - lo) / max(float(hi - lo), 1e-12), 0.0, 1.0) * 200.0 + 20.0
    rgb = np.repeat(grey[..., None], 3, axis=2)
    cls = np.asarray(classes)[small]
    for value, colour in OVERVIEW_COLOURS.items():
        where = cls == value
        if where.any():
            a = OVERVIEW_ALPHA[value]
            rgb[where] = (1.0 - a) * rgb[where] + a * np.asarray(colour, dtype=np.float32)
    return np.ascontiguousarray(rgb[::-1].astype(np.uint8)), stride


class _Overview(QLabel):
    """The overview picture; a click reports where on the picture it fell, as fractions from its top left."""

    clicked = Signal(float, float)

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        pix = self.pixmap()
        if pix is None or pix.isNull() or event.button() != Qt.MouseButton.LeftButton:
            return
        w, h = pix.width() / pix.devicePixelRatio(), pix.height() / pix.devicePixelRatio()
        x = event.position().x() - (self.width() - w) / 2.0
        y = event.position().y() - (self.height() - h) / 2.0
        if 0 <= x < w and 0 <= y < h:
            self.clicked.emit(x / w, y / h)


__all__ = ["MaskFinderDialog", "stage_text"]


def stage_text(widget: QWidget, stage: str) -> str:
    """A job's stage name in the user's language."""
    return widget.tr(STAGES[stage]) if stage in STAGES else str(stage)


class MaskFinderDialog(QDialog):
    """The automatic-mask tool window; non-modal, so the slices stay usable while it is open."""

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        self._finder = state.finder
        self._filling = False
        self.setModal(False)
        self.setWindowFlag(Qt.WindowType.Tool, True)
        self.setMinimumWidth(430)

        self.method = QComboBox()
        for key in METHODS:
            self.method.addItem(key, key)
        self._method_label = QLabel()
        self._pages = QStackedWidget()

        # ---- regions without texture
        self.sensitivity = QSlider(Qt.Orientation.Horizontal)
        self.sensitivity.setRange(0, 100)
        self.sensitivity.setValue(SENSITIVITY_DEFAULT)
        self._sensitivity_value = QLabel()
        self._sensitivity_value.setFixedWidth(34)
        self.auto_scale = QCheckBox()
        self.auto_scale.setChecked(True)
        self.scale = QDoubleSpinBox()
        self.scale.setDecimals(2)
        self.scale.setRange(0.01, 1.0e6)
        self.scale.setValue(10.0)
        self.scale.setFixedWidth(100)
        self.scale.setEnabled(False)
        self._scale_unit = QLabel()
        self.normalise = QCheckBox()
        self._btn_find = QPushButton()
        self._progress = QProgressBar()
        self._progress.setRange(0, 1000)
        self._progress.setTextVisible(False)
        self._progress.setFixedHeight(6)
        self._status = QLabel()
        self._status.setObjectName("hint")
        self._status.setWordWrap(True)
        self._notes = QLabel()
        self._notes.setWordWrap(True)
        self._notes.setVisible(False)
        self._adjust = QTimer(self)  # a moved sensitivity slider searches again, once it rests
        self._adjust.setSingleShot(True)
        self._adjust.setInterval(ADJUST_DELAY_MS)
        self._adjust.timeout.connect(self._on_adjusted)
        self.table = QTableWidget(0, len(COLUMNS))
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.setShowGrid(False)
        self.table.setMinimumHeight(150)
        header = self.table.horizontalHeader()
        header.setHighlightSections(False)
        for c in (0, 1, 3):
            header.setSectionResizeMode(c, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        self._btn_all = QPushButton()
        self._btn_none = QPushButton()
        self._overview = _Overview()
        self._overview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._overview.setVisible(False)
        self._overview.clicked.connect(self._on_overview_clicked)
        self._overview_stride = 1
        self._hint = QLabel()
        self._hint.setObjectName("hint")
        self._hint.setWordWrap(True)
        self._btn_apply = QPushButton()
        self._btn_apply.setProperty("class", "btn-primary")
        self._btn_apply.setMinimumHeight(30)
        self._labels = {k: QLabel() for k in ("sensitivity", "scale")}

        texture = QWidget()
        t_layout = QVBoxLayout(texture)
        t_layout.setContentsMargins(0, 0, 0, 0)
        t_layout.setSpacing(8)
        form = QFormLayout()
        form.setVerticalSpacing(8)
        s_row = QHBoxLayout()
        s_row.addWidget(self.sensitivity, stretch=1)
        s_row.addWidget(self._sensitivity_value)
        form.addRow(self._labels["sensitivity"], s_row)
        sc_row = QHBoxLayout()
        sc_row.addWidget(self.auto_scale)
        sc_row.addWidget(self.scale)
        sc_row.addWidget(self._scale_unit)
        sc_row.addStretch(1)
        form.addRow(self._labels["scale"], sc_row)
        t_layout.addLayout(form)
        t_layout.addWidget(self.normalise)
        t_layout.addWidget(self._btn_find)
        t_layout.addWidget(self._build_paint_group())
        t_layout.addWidget(self._progress)
        t_layout.addWidget(self._status)
        t_layout.addWidget(self._notes)
        t_layout.addWidget(self._overview)
        t_layout.addWidget(self.table, stretch=1)
        pick = QHBoxLayout()
        pick.addWidget(self._btn_all)
        pick.addWidget(self._btn_none)
        pick.addStretch(1)
        t_layout.addLayout(pick)
        t_layout.addWidget(self._hint)
        t_layout.addWidget(self._btn_apply)

        # ---- sample against the background
        self.keep_largest = QCheckBox()
        self.keep_largest.setChecked(True)
        self.fill_holes = QCheckBox()
        self.fill_holes.setChecked(True)
        self._threshold_note = QLabel()
        self._threshold_note.setObjectName("hint")
        self._threshold_note.setWordWrap(True)
        self._btn_threshold = QPushButton()
        self._btn_threshold.setProperty("class", "btn-primary")
        self._btn_threshold.setMinimumHeight(30)
        self._threshold_status = QLabel()
        self._threshold_status.setObjectName("hint")
        self._threshold_status.setWordWrap(True)
        threshold = QWidget()
        th_layout = QVBoxLayout(threshold)
        th_layout.setContentsMargins(0, 0, 0, 0)
        th_layout.setSpacing(8)
        th_layout.addWidget(self._threshold_note)
        th_layout.addWidget(self.keep_largest)
        th_layout.addWidget(self.fill_holes)
        th_layout.addWidget(self._btn_threshold)
        th_layout.addWidget(self._threshold_status)
        th_layout.addStretch(1)

        self._pages.addWidget(texture)
        self._pages.addWidget(threshold)
        self._btn_close = QPushButton()
        outer = QVBoxLayout(self)
        outer.setSpacing(10)
        top = QHBoxLayout()
        top.addWidget(self._method_label)
        top.addWidget(self.method, stretch=1)
        outer.addLayout(top)
        outer.addWidget(self._pages, stretch=1)
        bottom = QHBoxLayout()
        bottom.addStretch(1)
        bottom.addWidget(self._btn_close)
        outer.addLayout(bottom)
        guard_wheel(self)

        self.method.currentIndexChanged.connect(self._pages.setCurrentIndex)
        self.sensitivity.valueChanged.connect(self._on_sensitivity)
        self.auto_scale.toggled.connect(lambda on: self.scale.setEnabled(not on))
        self._btn_find.clicked.connect(self._on_find)
        self._btn_all.clicked.connect(lambda: self._finder.set_all(True))
        self._btn_none.clicked.connect(lambda: self._finder.set_all(False))
        self._btn_apply.clicked.connect(self._on_apply)
        self._btn_threshold.clicked.connect(self._on_threshold)
        self._btn_close.clicked.connect(self.close)
        self.table.itemChanged.connect(self._on_item_changed)
        self.table.currentCellChanged.connect(lambda row, _c, _pr, _pc: self._on_row_selected(row))
        self._finder.changed.connect(self.refresh)
        self._finder.changed.connect(self._refresh_paint)
        self._finder.strokes_changed.connect(self._refresh_paint)
        self._finder.tool_changed.connect(self._sync_paint_tool)
        self._finder.search_state.connect(self._on_search_state)
        self._finder.progress.connect(self._on_progress)
        self._state.auto_mask_state.connect(self._on_threshold_state)
        self._state.volumes_changed.connect(self.refresh)
        self._state.current_frame_changed.connect(lambda _i: self.refresh())
        self._state.params_changed.connect(self._update_unit)
        self.retranslate_ui()
        self.refresh()

    # ------------------------------------------------------------------ the search
    def params(self):
        """The search parameters on the controls, as :class:`al_dvc.mask.TextureMaskParams`."""
        from al_dvc.mask import TextureMaskParams

        return TextureMaskParams(
            scale=None if self.auto_scale.isChecked() else float(self.scale.value()),
            sensitivity=self.sensitivity.value() / 100.0,
            normalise_slices=self.normalise.isChecked(),
        )

    def _on_sensitivity(self, value: int) -> None:
        self._sensitivity_value.setText(str(int(value)))
        if self._finder.visible() is not None or self._finder.running():
            self._adjust.start()  # there is a result on screen: it follows the slider

    def _on_adjusted(self) -> None:
        """The sensitivity was moved: find the regions again in the texture already measured (no new read)."""
        if self._finder.running():
            self._adjust.start()  # once the search under way has ended
            return
        try:
            params = self.params()
        except ValueError:
            return
        cand = self._finder.visible()
        if cand is None or not self._finder.measured(params):
            return  # other settings changed too: that is a new search, started with the button
        if abs(float(cand.result.params.sensitivity) - params.sensitivity) > 1e-9:
            self._finder.start(params)

    def _on_find(self) -> None:
        self._adjust.stop()
        if self._finder.running():
            self._finder.cancel()
            self._status.setText(self.tr("Cancelling..."))
            return
        if not self._state.volumes:
            return
        try:
            params = self.params()
        except ValueError as exc:
            self._status.setText(str(exc))
            return
        self._finder.clear()
        self._finder.start(params)

    def _on_search_state(self, state: str) -> None:
        running = state == "started"
        self._btn_find.setText(self.tr("Cancel") if running else self.tr("Find regions"))
        self._progress.setValue(0 if running else self._progress.value())
        if state == "started":
            self._status.setText(self.tr("Searching..."))
        elif state == "cancelled":
            self._status.setText(self.tr("Search cancelled."))
        elif state == "failed":
            self._status.setText(self.tr("The search failed; see the log."))
        elif state == "finished":
            self._progress.setValue(1000)
        self.refresh()

    def _on_progress(self, fraction: float, stage: str) -> None:
        self._progress.setValue(int(round(1000 * min(max(float(fraction), 0.0), 1.0))))
        self._status.setText(self.tr("Searching: {stage}").format(stage=stage_text(self, stage)))

    # ------------------------------------------------------------------ the candidates
    def refresh(self) -> None:
        """The table, the summary and the buttons from the finder's candidates."""
        cand = self._finder.visible()
        running = self._finder.running()
        has_volume = bool(self._state.volumes)
        self._filling = True
        try:
            regions = () if cand is None else cand.regions
            self.table.setRowCount(len(regions))
            total = float(cand.labels.size) if cand is not None else 1.0
            for row, region in enumerate(regions):
                label = int(region.label)
                check = QTableWidgetItem()
                check.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                check.setCheckState(Qt.CheckState.Checked if label in cand.excluded else Qt.CheckState.Unchecked)
                check.setData(Qt.ItemDataRole.UserRole, label)
                size = self.tr("{n} voxels ({pct:.2f} %)").format(n=int(region.voxels), pct=100.0 * int(region.voxels) / total)
                if getattr(region, "touches_border", False):
                    size += " · " + self.tr("at the border")
                kind = str(getattr(region, "kind", "") or "")
                cells = [check, QTableWidgetItem(str(label)), QTableWidgetItem(size)]
                cells.append(QTableWidgetItem(self.tr(KINDS[kind]) if kind in KINDS else kind))
                for c, item in enumerate(cells):
                    if c:
                        item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                        item.setData(Qt.ItemDataRole.UserRole, label)
                    if c == 1:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    self.table.setItem(row, c, item)
        finally:
            self._filling = False
        self._btn_find.setEnabled(has_volume)
        for w in (self._btn_all, self._btn_none):
            w.setEnabled(cand is not None and bool(cand.regions) and not running)
        self._btn_apply.setEnabled(
            cand is not None and bool(cand.excluded) and not running and not self._state.auto_mask_running()
        )
        self._btn_threshold.setEnabled(has_volume)
        if cand is not None and not running:
            if not cand.regions:
                self._status.setText(
                    self.tr("No region without texture was found. Raise the sensitivity to look for fainter ones.")
                )
            else:
                share = 100.0 * cand.excluded_voxels() / total
                self._status.setText(
                    self.tr("{n} region(s) found, {k} to exclude ({pct:.2f} % of the volume).").format(
                        n=len(cand.regions), k=len(cand.excluded), pct=share
                    )
                )
            scale = getattr(cand.result.params, "scale", None)
            if scale is not None and self.auto_scale.isChecked():
                self.scale.setValue(float(scale))  # the scale the search chose, shown for the next adjustment
        self._draw_overview(None if running else cand)
        notes = [] if cand is None else [self.tr(NOTES[n]) for n in getattr(cand.result, "notes", ()) if n in NOTES]
        self._notes.setText("\n".join(notes))
        self._notes.setStyleSheet(f"color: {current_colors().WARNING};")
        self._notes.setVisible(bool(notes))
        self._update_unit()

    def _on_item_changed(self, item: QTableWidgetItem) -> None:
        if self._filling or item.column() != 0:
            return
        label = item.data(Qt.ItemDataRole.UserRole)
        if label is not None:
            self._finder.set_excluded(int(label), item.checkState() == Qt.CheckState.Checked)

    def _draw_overview(self, cand) -> None:
        """Every candidate in one picture, so that none has to be looked for slice by slice."""
        if cand is None or cand.projection is None or not cand.regions:
            self._overview.setVisible(False)
            return
        rgb, self._overview_stride = overview_image(cand.projection, cand.background, cand.classes())
        rows, cols, _ = rgb.shape
        image = QImage(rgb.data, cols, rows, 3 * cols, QImage.Format.Format_RGB888).copy()
        pix = QPixmap.fromImage(image)
        if max(rows, cols) < OVERVIEW_PIXELS // 2:  # a small volume: enlarged, voxels kept square
            pix = pix.scaled(
                OVERVIEW_PIXELS // 2,
                OVERVIEW_PIXELS // 2,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.FastTransformation,
            )
        self._overview.setPixmap(pix)
        self._overview.setVisible(True)

    def _on_overview_clicked(self, fx: float, fy: float) -> None:
        """A click on the overview goes to the region there: its row is selected and the slices move to it."""
        cand = self._finder.visible()
        if cand is None or cand.projection is None:
            return
        ny, nx = cand.projection.shape
        x = min(int(fx * nx), nx - 1)
        y = min(int((1.0 - fy) * ny), ny - 1)  # the picture has y upwards
        label = int(cand.projection[y, x])
        for row, region in enumerate(cand.regions):
            if int(region.label) == label:
                self.table.setCurrentCell(row, 2)
                self._on_row_selected(row)
                return

    def _on_row_selected(self, row: int) -> None:
        """The slices move to the region of the selected row."""
        cand = self._finder.visible()
        if self._filling or cand is None or not (0 <= row < len(cand.regions)):
            return
        z, y, x = (int(v) for v in cand.regions[row].seed)
        for axis, index in (("z", z), ("y", y), ("x", x)):
            self._state.set_slice(axis, index)

    def _on_apply(self) -> None:
        cand = self._finder.visible()
        if cand is None:
            return
        n, voxels = len(cand.excluded), cand.excluded_voxels()
        try:
            done = self._finder.apply()
        except Exception as exc:
            self._state.log(f"the regions could not be applied to the mask: {exc}", "error")
            return
        if done:
            self._state.log(
                self.tr("{n} region(s) excluded from the mask ({voxels} voxels); undo reverses it.").format(n=n, voxels=voxels)
            )
            self._status.setText(self.tr("Applied to the mask. Undo on the mask toolbar reverses it."))

    # ------------------------------------------------------------------ the intensity threshold
    def _on_threshold(self) -> None:
        if self._state.auto_mask_running():
            self._state.cancel_auto_mask()
            self._threshold_status.setText(self.tr("Cancelling..."))
            return
        if not self._state.volumes:
            return
        op = MaskOp(
            "threshold", mode="replace", keep_largest=self.keep_largest.isChecked(), fill_holes=self.fill_holes.isChecked()
        )
        worker = self._state.start_auto_mask(op)
        if worker is not None:
            worker.progress.connect(
                lambda _f, stage: self._threshold_status.setText(
                    self.tr("Automatic mask: {stage}").format(stage=stage_text(self, stage))
                )
            )

    def _on_threshold_state(self, state: str) -> None:
        running = state == "started"
        self._btn_threshold.setText(self.tr("Cancel") if running else self.tr("Compute the mask"))
        if state == "finished":
            self._threshold_status.setText(self.tr("Done: the mask of this frame was replaced (undo reverses it)."))
        elif state == "cancelled":
            self._threshold_status.setText(self.tr("Automatic mask cancelled."))
        elif state == "failed":
            self._threshold_status.setText(self.tr("Automatic mask failed; see the log."))
        self.refresh()

    # ------------------------------------------------------------------ teaching by painting
    def _build_paint_group(self) -> QGroupBox:
        self.paint_group = QGroupBox()
        self.paint_buttons: dict[str, QPushButton] = {}
        for key in TOOLS:
            button = QPushButton()
            button.setCheckable(True)
            colour = PAINT_SWATCH[key]
            if colour is not None:
                swatch = QPixmap(12, 12)
                swatch.fill(QColor(colour))
                button.setIcon(QIcon(swatch))
            button.clicked.connect(lambda checked, k=key: self._finder.set_tool(k if checked else None))
            self.paint_buttons[key] = button
        self.brush = QSpinBox()
        self.brush.setRange(*BRUSH_RANGE)
        self.brush.setValue(int(round(self._finder.brush)))
        self.brush.setFixedWidth(64)
        self.brush.valueChanged.connect(lambda v: self._finder.set_brush(float(v)))
        self._brush_label = QLabel()
        self.undo_stroke = QPushButton()
        self.clear_strokes = QPushButton()
        self.undo_stroke.clicked.connect(self._finder.undo_stroke)
        self.clear_strokes.clicked.connect(self._finder.clear_strokes)
        self.paint_status = QLabel()
        self.paint_status.setObjectName("hint")
        self.paint_status.setWordWrap(True)
        self.borrowed_note = QLabel()
        self.borrowed_note.setWordWrap(True)
        self.borrowed_note.setVisible(False)
        self._paint_hint = QLabel()
        self._paint_hint.setObjectName("hint")
        self._paint_hint.setWordWrap(True)
        box = QVBoxLayout(self.paint_group)
        box.setSpacing(6)
        tools = QHBoxLayout()
        for key in TOOLS:
            tools.addWidget(self.paint_buttons[key])
        tools.addStretch(1)
        box.addLayout(tools)
        row = QHBoxLayout()
        row.addWidget(self._brush_label)
        row.addWidget(self.brush)
        row.addStretch(1)
        row.addWidget(self.undo_stroke)
        row.addWidget(self.clear_strokes)
        box.addLayout(row)
        box.addWidget(self._paint_hint)
        box.addWidget(self.paint_status)
        box.addWidget(self.borrowed_note)
        self._refresh_paint()
        return self.paint_group

    def _sync_paint_tool(self) -> None:
        """The buttons follow the finder's tool (one at most is down), the box its brush."""
        for key, button in self.paint_buttons.items():
            button.blockSignals(True)
            button.setChecked(self._finder.tool == key)
            button.blockSignals(False)
        if self._finder.tool is not None:
            try:
                self._finder.set_search_params(self.params())  # a stroke searches with the window's settings
            except ValueError:
                pass
        if int(round(self._finder.brush)) != self.brush.value():
            self.brush.blockSignals(True)
            self.brush.setValue(int(round(self._finder.brush)))
            self.brush.blockSignals(False)

    def _refresh_paint(self) -> None:
        strokes = self._finder.strokes
        has = bool(strokes)
        self.undo_stroke.setEnabled(has)
        self.clear_strokes.setEnabled(has)
        cand = self._finder.visible()
        model = cand.model if cand is not None and cand.strokes else None
        if not has:
            self.paint_status.setText("")
        else:
            n_leave = sum(1 for s in strokes if s.label == 1)
            text = self.tr("{n} stroke(s): {a} to leave out, {b} to keep.").format(
                n=len(strokes), a=n_leave, b=len(strokes) - n_leave
            )
            if model is not None:
                text += " " + self.tr("Learnt from {a} + {b} blocks.").format(a=model.leave_out, b=model.keep)
            self.paint_status.setText(text)
        borrowed = model.borrowed if model is not None and has else None
        if borrowed == "keep":
            self.borrowed_note.setText(
                self.tr("No material painted yet: the textured parts stand in for it. Paint some material to keep.")
            )
        elif borrowed == "leave out":
            self.borrowed_note.setText(self.tr("Nothing painted to leave out yet: the parts without texture stand in for it."))
        self.borrowed_note.setStyleSheet(f"color: {current_colors().WARNING};")
        self.borrowed_note.setVisible(borrowed is not None)

    # ------------------------------------------------------------------ window
    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._adjust.stop()
        self._finder.cancel()
        self._finder.forget()  # candidates nobody can see any more must not keep catching the clicks on the slices
        super().closeEvent(event)

    def _update_unit(self) -> None:
        self._scale_unit.setText(length_unit(self._state.para))

    def retranslate_ui(self) -> None:
        self.setWindowTitle(self.tr("Automatic mask"))
        self._method_label.setText(self.tr("Find"))
        self.method.setItemText(0, self.tr("Regions without texture (voids, inclusions)"))
        self.method.setItemText(1, self.tr("The sample against its background"))
        self._labels["sensitivity"].setText(self.tr("Sensitivity"))
        self.sensitivity.setToolTip(
            self.tr("Higher finds fainter and smaller regions, and more false ones; lower keeps only the clear ones")
        )
        self._sensitivity_value.setText(str(self.sensitivity.value()))
        self._labels["scale"].setText(self.tr("Scale"))
        self.auto_scale.setText(self.tr("automatic"))
        self.scale.setToolTip(
            self.tr(
                "Size of the neighbourhood the texture is judged in: several speckle spacings. A region smaller than "
                "this cannot be told from the gaps between speckles"
            )
        )
        self.normalise.setText(self.tr("Even out the brightness of the slices"))
        self.normalise.setToolTip(
            self.tr("For confocal stacks that get darker with depth: each slice is scaled before the search. Leave off for CT")
        )
        self._btn_find.setText(self.tr("Cancel") if self._finder.running() else self.tr("Find regions"))
        self.table.setHorizontalHeaderLabels([self.tr("Exclude"), self.tr("#"), self.tr("Size"), self.tr("Kind")])
        self._btn_all.setText(self.tr("Exclude all"))
        self._btn_none.setText(self.tr("Keep all"))
        self._hint.setText(
            self.tr(
                "Click a region on the slices to exclude it or keep it. Red: excluded from the analysis. Amber: found, but kept."
            )
        )
        self._overview.setToolTip(self.tr("Every region found, seen along z. Click one to go to it on the slices."))
        self._btn_apply.setText(self.tr("Apply to the mask"))
        self._threshold_note.setText(
            self.tr(
                "Intensity threshold (Otsu): for a sample that is brighter than what surrounds it, such as a CT scan "
                "in air. It replaces the mask of this frame."
            )
        )
        self.keep_largest.setText(self.tr("Keep only the largest piece"))
        self.fill_holes.setText(self.tr("Fill enclosed holes"))
        self._btn_threshold.setText(self.tr("Cancel") if self._state.auto_mask_running() else self.tr("Compute the mask"))
        self._btn_close.setText(self.tr("Close"))
        self.paint_group.setTitle(self.tr("Teach by painting"))
        names = {"leave": self.tr("Leave out"), "keep": self.tr("Keep"), "erase": self.tr("Erase")}
        tips = {
            "leave": self.tr("Paint over what cannot be tracked (drag on a slice)"),
            "keep": self.tr("Paint over material to keep (drag on a slice)"),
            "erase": self.tr("Click a stroke on the slices to remove it"),
        }
        for key, button in self.paint_buttons.items():
            button.setText(names[key])
            button.setToolTip(tips[key])
        self._brush_label.setText(self.tr("Brush"))
        self.brush.setToolTip(self.tr("Radius of the brush, in voxels"))
        self.brush.setSuffix(" vx")
        self.undo_stroke.setText(self.tr("Undo stroke"))
        self.clear_strokes.setText(self.tr("Clear strokes"))
        self._paint_hint.setText(self.tr("Paint over what to leave out and over what to keep: the regions follow your strokes."))
        self.paint_group.setToolTip(
            self.tr(
                "When the regions found are not the ones you mean, paint a few strokes over what to leave out and "
                "over what to keep: the regions are then learnt from your strokes. A void found by the search keeps "
                "its outline; your strokes decide whether it is left out. Choose a tool again to stop painting."
            )
        )
        self._refresh_paint()
        self._update_unit()
