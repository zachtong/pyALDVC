"""Region-of-interest tools: an icon toolbar for drawing masks on the slice viewer.

Row 1: shape tools (rectangle, ellipse, polygon, brush; click the active one again to stop
drawing) and the brush size. Row 2: how a shape combines with the mask (replace, add, cut) and
which slices it reaches (depth). Row 3: automatic mask from the intensity, undo / redo, invert,
fill, clear, remove, save. Row 4: which frames receive the mask, visibility, coverage.

The toolbar owns the drawing settings; the viewer reads :meth:`MaskToolbar.settings` when the
mouse touches a slice and turns the gesture into a :class:`~al_dvc.gui.mask_editor.MaskOp`.
"""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..app_state import AppState
from ..icons import tool_button
from ..mask_editor import MaskOp
from ..mask_editor import mask_coverage as _coverage
from ..theme import current_colors
from ..theme_manager import connect_theme
from ..widgets import guard_wheel

TOOLS = ("none", "rectangle", "ellipse", "polygon", "brush")
MODES = ("add", "cut", "replace")  # combo order kept for callers that address modes by index
DEPTHS = ("all", "current", "range")
TARGETS = ("current", "all")
MASK_FILTER = "Mask volumes (*.tif *.tiff *.npy);;All files (*)"
EDIT_BUTTONS = ("undo", "redo", "invert", "fill", "clear", "remove")  # icons; the rest have words


@dataclass(frozen=True)
class DrawSettings:
    tool: str
    mode: str
    depth: str
    depth_range: tuple[int, int]
    radius: int


class MaskToolbar(QWidget):
    """Tool / mode / depth selection and the edit buttons (icons)."""

    settings_changed = Signal()  # tool, mode, depth, brush or target changed: a gesture in progress is void

    def __init__(self, state: AppState, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._state = state
        # hidden combos hold the current tool and mode so that callers can address them by name / index
        self.tool = QComboBox()
        for key in TOOLS:
            self.tool.addItem(key, key)
        self.mode = QComboBox()
        for key in MODES:
            self.mode.addItem(key, key)
        self.tool.hide()
        self.mode.hide()
        self.tool_buttons = {k: tool_button(k, checkable=True) for k in TOOLS if k != "none"}
        self.mode_buttons = {k: tool_button(k, checkable=True) for k in MODES}
        self._tool_group = QButtonGroup(self)
        self._tool_group.setExclusive(False)  # exclusivity with "none" is handled by hand
        for k, b in self.tool_buttons.items():
            self._tool_group.addButton(b)
            b.clicked.connect(lambda checked, key=k: self._on_tool_button(key, checked))
        self._mode_group = QButtonGroup(self)
        self._mode_group.setExclusive(True)
        for k, b in self.mode_buttons.items():
            self._mode_group.addButton(b)
            b.clicked.connect(lambda _c, key=k: self.mode.setCurrentIndex(MODES.index(key)))
        self.mode_buttons["add"].setChecked(True)
        self.depth = QComboBox()
        for key in DEPTHS:
            self.depth.addItem(key, key)
        self.depth.setMinimumWidth(110)
        self.depth_from = QSpinBox()
        self.depth_to = QSpinBox()
        for s in (self.depth_from, self.depth_to):
            s.setRange(0, 100000)
            s.setFixedWidth(56)
        self.radius = QSpinBox()
        self.radius.setRange(1, 200)
        self.radius.setValue(4)
        self.radius.setFixedWidth(56)
        self.target = QComboBox()
        for key in TARGETS:
            self.target.addItem(key, key)
        self.target.setMinimumWidth(110)
        # the selector only says where future drawing goes; copying the mask to every frame is an explicit,
        # undoable action of its own
        self._btn_copy_all = tool_button("copy")  # icon only: the row must fit beside "Show mask"
        self.show_mask = QCheckBox()
        self.show_mask.setChecked(state.show_mask)
        self._btn = {k: tool_button(k) for k in EDIT_BUTTONS}
        # labelled: a wand icon went unnoticed, and loading a mask file sat under the volume list as "Set mask..."
        self._btn["auto"] = QPushButton()
        self._btn["auto"].setMinimumHeight(30)
        self._btn["load"] = QPushButton()
        self._btn["save"] = QPushButton()
        self._labels = {k: QLabel() for k in ("tool", "mode", "depth", "to", "radius", "target")}
        self._labels["to"].setText("-")
        # which frame a drawing goes to: users took the frame on screen for the reference and drew the region of
        # interest on a deformed frame, where a mask only hides that frame's voxels
        self.drawing_on = QLabel()
        self.drawing_on.setWordWrap(True)
        self._status = QLabel()
        self._status.setObjectName("hint")
        # the row must never widen the column: the hint takes what is left and is elided by the tooltip
        self._status.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        row1 = QHBoxLayout()
        row1.setSpacing(2)
        row1.addWidget(self._labels["tool"])
        for k in ("rectangle", "ellipse", "polygon", "brush"):
            row1.addWidget(self.tool_buttons[k])
        row1.addSpacing(8)
        row1.addWidget(self._labels["radius"])
        row1.addWidget(self.radius)
        row1.addStretch(1)
        row2 = QHBoxLayout()
        row2.setSpacing(2)
        row2.addWidget(self._labels["mode"])
        for k in ("replace", "add", "cut"):
            row2.addWidget(self.mode_buttons[k])
        row2.addStretch(1)
        row_depth = QHBoxLayout()  # its own row: the depth controls are wider than the mode buttons
        row_depth.setSpacing(2)
        row_depth.addWidget(self._labels["depth"])
        row_depth.addWidget(self.depth)
        row_depth.addWidget(self.depth_from)
        row_depth.addWidget(self._labels["to"])
        row_depth.addWidget(self.depth_to)
        row_depth.addStretch(1)
        row3 = QHBoxLayout()
        row3.setSpacing(2)
        for k in EDIT_BUTTONS:
            row3.addWidget(self._btn[k])
            if k in ("redo", "clear"):
                row3.addSpacing(8)
        row3.addStretch(1)
        row_auto = QHBoxLayout()
        row_auto.addWidget(self._btn["auto"], stretch=1)
        row_files = QHBoxLayout()
        row_files.addWidget(self._btn["load"])
        row_files.addWidget(self._btn["save"])
        row4 = QHBoxLayout()
        row4.setSpacing(6)
        row4.addWidget(self._labels["target"])
        row4.addWidget(self.target)
        row4.addWidget(self._btn_copy_all)
        row4.addWidget(self.show_mask)
        row4.addWidget(self._status, 1)
        layout.addWidget(self.drawing_on)
        for row in (row_auto, row1, row2, row_depth, row3, row_files, row4):
            layout.addLayout(row)
        for key in ("tool", "mode", "depth", "target"):
            self._labels[key].setFixedWidth(58)
        guard_wheel(self)

        self._finder_dialog = None  # the automatic-mask tool window, created when first opened
        self._btn["auto"].clicked.connect(self._on_auto_clicked)
        self._state.auto_mask_state.connect(self._on_auto_state)
        self._state.save_mask_state.connect(self._on_save_state)
        self._btn["undo"].clicked.connect(self._state.undo_mask)
        self._btn["redo"].clicked.connect(self._state.redo_mask)
        self._btn["invert"].clicked.connect(lambda: self._state.apply_mask_op(MaskOp("invert")))
        self._btn["fill"].clicked.connect(lambda: self._state.apply_mask_op(MaskOp("fill")))
        self._btn["clear"].clicked.connect(lambda: self._state.apply_mask_op(MaskOp("empty")))
        self._btn["remove"].clicked.connect(lambda: self._state.remove_mask())
        self._btn["save"].clicked.connect(self._on_save)
        self._btn["load"].clicked.connect(self._on_load)
        self.target.currentIndexChanged.connect(self._on_target_index)
        self._btn_copy_all.clicked.connect(self._on_copy_all)
        self.show_mask.toggled.connect(lambda v: self._state.set_mask_display(show=bool(v)))
        self.depth.currentIndexChanged.connect(self._on_depth_changed)
        for s in (self.depth_from, self.depth_to, self.radius):
            s.valueChanged.connect(lambda _v: self.settings_changed.emit())
        self.tool.currentIndexChanged.connect(self._on_tool_index)
        self.mode.currentIndexChanged.connect(self._on_mode_index)
        self._state.mask_changed.connect(self.refresh)
        self._state.volumes_changed.connect(self.refresh)
        self._state.current_frame_changed.connect(lambda _i: self.refresh())
        connect_theme(lambda _name: self._update_drawing_on())
        self.retranslate_ui()
        self.refresh()

    # ------------------------------------------------------------------ settings
    def settings(self) -> DrawSettings:
        return DrawSettings(
            tool=str(self.tool.currentData()),
            mode=str(self.mode.currentData()),
            depth=str(self.depth.currentData()),
            depth_range=(int(self.depth_from.value()), int(self.depth_to.value())),
            radius=int(self.radius.value()),
        )

    def set_tool(self, tool: str) -> None:
        if tool not in TOOLS:
            raise ValueError(f"tool must be one of {TOOLS}, got {tool!r}")
        self.tool.setCurrentIndex(TOOLS.index(tool))

    def set_mode(self, mode: str) -> None:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        self.mode.setCurrentIndex(MODES.index(mode))

    def set_depth(self, kind: str, first: int | None = None, last: int | None = None) -> None:
        if kind not in DEPTHS:
            raise ValueError(f"depth must be one of {DEPTHS}, got {kind!r}")
        self.depth.setCurrentIndex(DEPTHS.index(kind))
        if first is not None:
            self.depth_from.setValue(int(first))
        if last is not None:
            self.depth_to.setValue(int(last))

    def _on_tool_button(self, key: str, checked: bool) -> None:
        self.set_tool(key if checked else "none")

    def _on_tool_index(self, index: int) -> None:
        current = TOOLS[index]
        for k, b in self.tool_buttons.items():
            b.blockSignals(True)
            b.setChecked(k == current)
            b.blockSignals(False)
        self._update_enabled()
        self.settings_changed.emit()

    def _on_mode_index(self, index: int) -> None:
        current = MODES[index]
        for k, b in self.mode_buttons.items():
            b.blockSignals(True)
            b.setChecked(k == current)
            b.blockSignals(False)
        self.settings_changed.emit()

    def _on_depth_changed(self, _index: int) -> None:
        self._update_enabled()
        self.settings_changed.emit()

    def _on_target_index(self, index: int) -> None:
        self._state.set_mask_display(target=TARGETS[index])
        self._update_drawing_on()
        self.settings_changed.emit()

    def _on_copy_all(self) -> None:
        """Every frame receives a copy of this frame's mask (one undo step)."""
        copy_all = getattr(self._state, "copy_mask_to_all_frames", None)
        if copy_all is None:
            self._state.log("copying the mask to every frame is not available in this build", "warning")
            return
        copy_all()
        self._state.log(self.tr("Mask copied to all {n} frames (undo reverses it).").format(n=len(self._state.volumes)))

    # ------------------------------------------------------------------ actions
    def _on_auto_clicked(self) -> None:
        """The automatic-mask window; while the intensity threshold is being computed the button reads
        Cancel and does that."""
        if self._state.auto_mask_running():
            self._on_auto()
            return
        self.open_finder()

    def open_finder(self):
        """Show the automatic-mask tool window (regions without texture, or the sample against its background)."""
        from ..dialogs.mask_finder_dialog import MaskFinderDialog

        if self._finder_dialog is None:
            self._finder_dialog = MaskFinderDialog(self._state, self.window())
        self._finder_dialog.show()
        self._finder_dialog.raise_()
        self._finder_dialog.activateWindow()
        return self._finder_dialog

    def _on_auto(self) -> None:
        """Mask from the intensity of the current frame: Otsu threshold, holes filled, largest component kept.

        The work runs on a worker thread; while it does, the automatic-mask button reads Cancel and does that.
        """
        if self._state.auto_mask_running():
            self._state.cancel_auto_mask()
            self._status.setText(self.tr("Cancelling the automatic mask..."))
            return
        if not self._state.volumes:
            return
        worker = self._state.start_auto_mask()
        if worker is not None:
            worker.progress.connect(self._on_auto_progress)

    def _on_auto_progress(self, _fraction: float, stage: str) -> None:
        from ..dialogs.mask_finder_dialog import stage_text

        self._status.setText(self.tr("Automatic mask: {stage}").format(stage=stage_text(self, stage)))

    def _on_auto_state(self, state: str) -> None:
        """Start: the button becomes Cancel and the other edits wait. End: the buttons come back."""
        btn = self._btn["auto"]
        if state == "started":
            self._auto_idle = (btn.text(), btn.toolTip())  # the button's own label, set at construction
            btn.setText(self.tr("Cancel"))
            btn.setToolTip(self.tr("Stop computing the automatic mask"))
            self.refresh()  # the edit buttons (undo, redo, invert, ...) follow the job in refresh(), not _update_enabled()
            return
        idle = getattr(self, "_auto_idle", None)
        if idle is not None:
            btn.setText(idle[0])
            btn.setToolTip(idle[1])
        self.refresh()
        if state == "finished":
            mask = self._state.current_mask()
            if mask is not None:
                self._state.log(self.tr("Automatic mask: material {pct:.1f}% of the volume").format(pct=100.0 * _coverage(mask)))
        elif state == "cancelled":
            self._status.setText(self.tr("Automatic mask cancelled."))
        else:
            self._status.setText(self.tr("Automatic mask failed; see the log."))

    def _on_load(self) -> None:
        """A mask file for the frame on screen (True = material); for frame 0 it is the region of interest."""
        from PySide6.QtWidgets import QMessageBox

        from ..widgets import headless
        from .volume_panel import VOLUME_FILTER

        if not self._state.volumes:
            return
        frame = self._state.current_frame
        path, _ = QFileDialog.getOpenFileName(self, self.tr("Mask volume (True = material)"), "", VOLUME_FILTER)
        if not path:
            return
        problem = self._state.mask_size_problem(frame, path)
        if problem:
            self._state.log(problem, "error")
            if not headless():
                QMessageBox.warning(self, self.tr("Mask not attached"), problem)
            return
        self._state.set_mask(frame, path=path)

    def _on_save(self) -> None:
        if self._state.current_mask() is None:
            return
        entry = self._state.volumes[self._state.current_frame] if self._state.volumes else None
        default = (entry.path.rsplit(".", 1)[0] + "_mask.tif") if entry is not None and entry.path else "mask.tif"
        path, _ = QFileDialog.getSaveFileName(self, self.tr("Save mask"), default, MASK_FILTER)
        if path:
            try:
                self._state.start_save_mask(path)  # the write runs on a worker thread; _on_save_state follows it
            except Exception as exc:
                self._state.log(f"saving the mask failed: {exc}", "error")

    def _on_save_state(self, state: str, path: str) -> None:
        if state == "started":
            self._status.setText(self.tr("Saving the mask..."))
        elif state == "finished":
            self._state.log(self.tr("Mask saved: {path}").format(path=path))
            self._status.setText("")
        else:
            self._status.setText(self.tr("Saving the mask failed; see the log."))
        self.refresh()

    # ------------------------------------------------------------------ view
    def _update_drawing_on(self) -> None:
        """Say which frame a drawing goes to, and what a mask there does."""
        volumes = self._state.volumes
        if not volumes:
            self.drawing_on.setText("")
            self.drawing_on.setVisible(False)
            return
        frame = min(self._state.current_frame, len(volumes) - 1)
        name = volumes[frame].name
        colors = current_colors()
        if getattr(self._state, "mask_target", "current") == "all":
            text = self.tr("Drawing on every frame: the region of interest (frame 0) and the masks of the other frames.")
            colour = colors.TEXT_SECONDARY
        elif frame == 0:
            text = self.tr("Drawing on frame 0 ({name}): the region of interest of the analysis.").format(name=name)
            colour = colors.TEXT_SECONDARY
        else:
            text = self.tr(
                "Drawing on frame {n} ({name}), not the reference: this mask only hides voxels of this frame from "
                "the correlation. The region of interest is drawn on frame 0."
            ).format(n=frame, name=name)
            colour = colors.WARNING
        self.drawing_on.setText(text)
        self.drawing_on.setStyleSheet(f"color: {colour};")
        self.drawing_on.setVisible(True)

    def refresh(self) -> None:
        self._update_drawing_on()
        if self.show_mask.isChecked() != bool(self._state.show_mask):  # the state may hide the mask (results)
            self.show_mask.blockSignals(True)
            self.show_mask.setChecked(bool(self._state.show_mask))
            self.show_mask.blockSignals(False)
        ed = self._state.mask_editor
        has_volume = bool(self._state.volumes)
        running = self._state.auto_mask_running()  # the automatic mask is being computed: it owns the history
        self._btn["undo"].setEnabled(ed is not None and ed.can_undo and not running)
        self._btn["redo"].setEnabled(ed is not None and ed.can_redo and not running)
        self._btn["auto"].setEnabled(has_volume)  # start, or cancel while it runs
        self._btn["load"].setEnabled(has_volume)
        for key in ("invert", "fill", "clear"):
            self._btn[key].setEnabled(has_volume and not running)
        mask = self._state.current_mask() if has_volume else None
        self._btn["save"].setEnabled(mask is not None and not self._state.save_mask_running())
        self._btn["remove"].setEnabled(mask is not None)
        self._btn_copy_all.setEnabled(mask is not None and len(self._state.volumes) > 1)
        if mask is None:
            self._status.setText(self.tr("no mask") if has_volume else "")
        else:
            cov = 100.0 * _coverage(mask)
            n_ops = len(ed.ops) if ed is not None else 0
            self._status.setText(self.tr("material {cov:.1f} %, {n} operation(s)").format(cov=cov, n=n_ops))
        self._status.setToolTip(self._status.text())
        self._update_enabled()

    def _update_enabled(self) -> None:
        has_volume = bool(self._state.volumes)
        drawing = has_volume and self.tool.currentData() != "none"
        for b in self.tool_buttons.values():
            b.setEnabled(has_volume)
        for w in (self.target, self.show_mask):
            w.setEnabled(has_volume)
        for b in self.mode_buttons.values():
            b.setEnabled(drawing)
        self.depth.setEnabled(drawing)
        rng = drawing and self.depth.currentData() == "range"
        self.depth_from.setEnabled(rng)
        self.depth_to.setEnabled(rng)
        brush = drawing and self.tool.currentData() == "brush"
        self.radius.setEnabled(brush)
        self.radius.setVisible(brush)
        self._labels["radius"].setVisible(brush)

    def retranslate_ui(self) -> None:
        self._labels["tool"].setText(self.tr("Draw"))
        self._labels["mode"].setText(self.tr("Mode"))
        self._labels["depth"].setText(self.tr("Depth"))
        self._labels["radius"].setText(self.tr("Brush"))
        self._labels["target"].setText(self.tr("Mask for"))
        self.target.setToolTip(
            self.tr(
                "Which frames receive the drawn mask. The reference mask (frame 0) defines the region of interest\n"
                "and the analysed box; a mask on a deformed frame only excludes its own voxels. Choose all frames\n"
                "when the same region applies to every scan."
            )
        )
        tools = {
            "rectangle": self.tr("Rectangle"),
            "ellipse": self.tr("Ellipse"),
            "polygon": self.tr("Polygon"),
            "brush": self.tr("Brush"),
        }
        for k, b in self.tool_buttons.items():
            b.setToolTip(tools[k] + self.tr(" (click again to stop drawing)"))
        modes = {
            "replace": self.tr("Replace: the shape becomes the mask"),
            "add": self.tr("Add: the shape joins the mask"),
            "cut": self.tr("Cut: the shape is removed from the mask"),
        }
        for k, b in self.mode_buttons.items():
            b.setToolTip(modes[k])
        depths = {"all": self.tr("All slices"), "current": self.tr("Current slice"), "range": self.tr("Range")}
        for i, key in enumerate(DEPTHS):
            self.depth.setItemText(i, depths[key])
        self.depth.setToolTip(self.tr("Slices along the normal of the plane you draw on that the shape is applied to"))
        self.target.setItemText(0, self.tr("This frame"))
        self.target.setItemText(1, self.tr("All frames"))
        self._btn_copy_all.setText(self.tr("Copy to all frames"))
        self._btn_copy_all.setToolTip(
            self.tr("Copy to all frames: give every frame this frame's mask (the undo button reverses it)")
        )
        tips = {
            "auto": self.tr(
                "Open the automatic-mask window: find the regions without texture, or the sample against its background"
            ),
            "load": self.tr("Load a mask file (True = material) for the frame on screen"),
            "undo": self.tr("Undo"),
            "redo": self.tr("Redo"),
            "invert": self.tr("Invert"),
            "fill": self.tr("Select the entire volume"),
            "clear": self.tr("Empty mask: nothing is analysed until you draw"),
            "remove": self.tr("No mask: the whole volume is analysed"),
            "save": self.tr("Save mask..."),
        }
        for key, text in tips.items():
            self._btn[key].setToolTip(text)
        if not self._state.auto_mask_running():
            self._btn["auto"].setText(self.tr("Find untrackable regions..."))
        self._btn["load"].setText(self.tr("Load mask..."))
        self._btn["save"].setText(self.tr("Save mask..."))
        self.show_mask.setText(self.tr("Show mask"))
        if self._finder_dialog is not None:
            self._finder_dialog.retranslate_ui()
        self.refresh()
