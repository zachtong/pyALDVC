"""Import dialog: which volumes of a file become frames.

Shown when a file added to the sequence holds more than one volume (several channels, time points or
scenes) or when its axes had to be guessed from its shape; never for a plain stack. It says what the
file holds, lets the user pick the channel, the time points and the scene, correct the axis roles, and
shows a slice of what the choice reads, so a channel is chosen by looking at it and not by its number.

The preview is read on a daemon thread (a cloud drive downloads a file on the first byte read; a daemon
only reads and never keeps the application from closing) and reaches the dialog through a queued signal.
"""

from __future__ import annotations

import contextlib
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from al_dvc.io.layout import LUMINANCE, VolumeLayout

from ..import_plan import ImportChoice, default_choice, file_voxel_size, frame_options, summary_fields
from ..theme import current_colors

PREVIEW_SIZE = 340  # px, the longer side of the preview slice
PREVIEW_DELAY_MS = 150  # a run of quick changes reads once
PREVIEW_MAX_BYTES = 2 * 1024**3  # a volume above this is previewed on request only
SAMPLE_NAMES = ("red", "green", "blue", "alpha")

__all__ = ["ImportDialog", "slice_pixmap"]


def slice_pixmap(slice2d, size: int = PREVIEW_SIZE) -> QPixmap | None:
    """Grey picture of a 2-D slice, stretched between its 1st and 99.9th percentile; ``None`` when it cannot be drawn."""
    try:
        sl = np.asarray(slice2d, dtype=np.float32)
        if sl.ndim != 2 or sl.size == 0:
            return None
        finite = sl[np.isfinite(sl)]
        if finite.size == 0:
            return None
        lo, hi = np.percentile(finite, (1.0, 99.9))
        if hi <= lo:
            hi = lo + 1.0
        img = np.clip((np.nan_to_num(sl, nan=lo) - lo) / (hi - lo) * 255.0, 0, 255).astype(np.uint8)
        img = np.ascontiguousarray(img[::-1])  # origin at the bottom, like the slice viewer
        h, w = img.shape
        qimg = QImage(img.data, w, h, w, QImage.Format.Format_Grayscale8).copy()
        return QPixmap.fromImage(qimg).scaled(
            size, size, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation
        )
    except Exception:  # a preview must never break the import
        return None


def _volume_bytes(layout: VolumeLayout) -> int:
    nz, ny, nx = layout.volume_shape
    try:
        item = np.dtype(layout.dtype).itemsize if layout.dtype else 4
    except TypeError:
        item = 4
    return int(nz) * int(ny) * int(nx) * int(item)


class ImportDialog(QDialog):
    """Choice of the channel, the time points, the scene and the axes of one file.

    ``layout`` is the header description :func:`al_dvc.io.inspect_volume` gave; ``remaining`` is how many
    other files are being added with this one (they can take the same choice). After ``exec()``,
    :meth:`choice` is what the user chose and :attr:`layout` the layout that choice was made on (the
    scene or the axes may have been changed).
    """

    _preview_ready = Signal(int, object, str)  # (request, (volume, lowest, highest) or None, error text)

    def __init__(self, path: str, layout: VolumeLayout, remaining: int = 0, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._path = str(path)
        self._layout = layout
        self._file_axes = layout.axes  # as first read: what "reset" goes back to
        self._file_guessed = layout.guessed
        self._remaining = max(0, int(remaining))
        self._request = 0
        self._volume = None
        self._problem = ""
        self._awaiting = False  # a preview is scheduled or being read
        self.setModal(True)
        self.setMinimumWidth(860)

        self._name = QLabel()
        self._name.setObjectName("sectionTitle")
        self._name.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._summary = QLabel()
        self._summary.setWordWrap(True)
        self._scene = QComboBox()
        self._axes = QLineEdit()
        self._axes.setMaxLength(8)
        self._axes.setFixedWidth(110)
        self._axes_reset = QPushButton()
        self._axes_note = QLabel()
        self._axes_note.setObjectName("hint")
        self._axes_note.setWordWrap(True)
        self._time_as_z = QPushButton()
        self._channel = QComboBox()
        self._all_times = QRadioButton()
        self._one_time = QRadioButton()
        self._time_group = QButtonGroup(self)
        self._time_group.addButton(self._all_times)
        self._time_group.addButton(self._one_time)
        self._time = QSpinBox()
        self._time.setFixedWidth(90)
        self._voxel = QLabel()
        self._voxel.setWordWrap(True)
        self._use_voxel = QCheckBox()
        self._apply_all = QCheckBox()
        self._apply_all.setChecked(True)
        self._frames = QLabel()
        self._frames.setObjectName("hint")
        self._frames.setWordWrap(True)
        self._error = QLabel()
        self._error.setObjectName("error")
        self._error.setWordWrap(True)
        self._image = QLabel()
        self._image.setFixedSize(PREVIEW_SIZE, PREVIEW_SIZE)
        self._image.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._image.setWordWrap(True)
        colors = current_colors()
        self._image.setStyleSheet(
            f"background: {colors.BG_CANVAS}; border: 1px solid {colors.BORDER}; color: {colors.TEXT_MUTED}; padding: 8px;"
        )
        self._error.setStyleSheet(f"color: {colors.DANGER};")
        self._z = QSlider(Qt.Orientation.Horizontal)
        self._z_label = QLabel()
        self._z_label.setObjectName("hint")
        self._values = QLabel()
        self._values.setObjectName("hint")
        self._values.setWordWrap(True)
        self._load_preview = QPushButton()
        self._load_preview.setVisible(False)
        self._btn_cancel = QPushButton()
        self._btn_add = QPushButton()
        self._btn_add.setProperty("class", "btn-primary")
        self._btn_add.setMinimumHeight(30)
        self._btn_add.setDefault(True)
        self._labels = {k: QLabel() for k in ("scene", "axes", "channel", "time", "voxel")}

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        form.setVerticalSpacing(10)
        form.addRow(self._labels["scene"], self._scene)
        axes_row = QHBoxLayout()
        axes_row.addWidget(self._axes)
        axes_row.addWidget(self._axes_reset)
        axes_row.addWidget(self._time_as_z)
        axes_row.addStretch(1)
        axes_box = QVBoxLayout()
        axes_box.setSpacing(2)
        axes_box.addLayout(axes_row)
        axes_box.addWidget(self._axes_note)
        form.addRow(self._labels["axes"], axes_box)
        form.addRow(self._labels["channel"], self._channel)
        time_box = QVBoxLayout()
        time_box.setSpacing(4)
        time_box.addWidget(self._all_times)
        one = QHBoxLayout()
        one.addWidget(self._one_time)
        one.addWidget(self._time)
        one.addStretch(1)
        time_box.addLayout(one)
        self._time_widgets = (self._labels["time"], self._all_times, self._one_time, self._time)
        form.addRow(self._labels["time"], time_box)
        voxel_box = QVBoxLayout()
        voxel_box.setSpacing(2)
        voxel_box.addWidget(self._voxel)
        voxel_box.addWidget(self._use_voxel)
        form.addRow(self._labels["voxel"], voxel_box)

        left = QVBoxLayout()
        left.setSpacing(10)
        self._summary.setMinimumWidth(430)
        left.addWidget(self._name)
        left.addWidget(self._summary)
        left.addLayout(form)
        left.addWidget(self._apply_all)
        left.addWidget(self._frames)
        left.addWidget(self._error)
        left.addStretch(1)

        right = QVBoxLayout()
        right.setSpacing(6)
        right.addWidget(self._image, alignment=Qt.AlignmentFlag.AlignHCenter)
        z_row = QHBoxLayout()
        z_row.addWidget(self._z, stretch=1)
        z_row.addWidget(self._z_label)
        right.addLayout(z_row)
        right.addWidget(self._values)
        right.addWidget(self._load_preview, alignment=Qt.AlignmentFlag.AlignHCenter)
        right.addStretch(1)

        body = QHBoxLayout()
        body.setSpacing(18)
        body.addLayout(left, stretch=1)
        body.addLayout(right)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self._btn_cancel)
        buttons.addWidget(self._btn_add)
        outer = QVBoxLayout(self)
        outer.setSpacing(12)
        outer.addLayout(body)
        outer.addLayout(buttons)

        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(PREVIEW_DELAY_MS)
        self._preview_timer.timeout.connect(self._start_preview)

        self.retranslate_ui()
        self._fill(default_choice(layout))

        self._scene.currentIndexChanged.connect(self._on_scene_changed)
        self._axes.editingFinished.connect(self._on_axes_edited)
        self._axes_reset.clicked.connect(self._on_axes_reset)
        self._time_as_z.clicked.connect(self._on_time_as_z)
        self._channel.currentIndexChanged.connect(self._selection_changed)
        self._time.valueChanged.connect(self._selection_changed)
        self._all_times.toggled.connect(self._selection_changed)
        self._z.valueChanged.connect(self._show_slice)
        self._load_preview.clicked.connect(lambda: self._start_preview(force=True))
        self._btn_cancel.clicked.connect(self.reject)
        self._btn_add.clicked.connect(self.accept)
        self._preview_ready.connect(self._on_preview_ready)
        self._btn_add.setFocus()  # not the axes field: Enter adds, and a stray key must not edit the axes
        self._schedule_preview()

    # ------------------------------------------------------------------ what was chosen
    @property
    def layout_chosen(self) -> VolumeLayout:
        """The layout the choice was made on (after a change of scene or axes)."""
        return self._layout

    def choice(self) -> ImportChoice:
        layout = self._layout
        return ImportChoice(
            channel=self._channel.currentData() if layout.n_channels > 1 else None,
            scene=self._scene.currentIndex() if layout.n_scenes > 1 else None,
            axes=layout.axes if self._axes_overridden() else None,  # the file's own axes are not stored
            time=self._time.value() - 1 if layout.n_times > 1 else None,
            all_times=layout.n_times > 1 and self._all_times.isChecked(),
            use_voxel_size=self._use_voxel.isChecked() and file_voxel_size(layout) is not None,
            apply_to_all=self._remaining > 0 and self._apply_all.isChecked(),
        )

    def set_choice(self, choice: ImportChoice) -> None:
        """Put ``choice`` on the widgets (tests, and a remembered choice)."""
        self._fill(choice)
        self._schedule_preview()

    # ------------------------------------------------------------------ filling
    def _fill(self, choice: ImportChoice) -> None:
        """Rebuild every list from the layout and select what ``choice`` names (clamped to what exists)."""
        layout = self._layout
        widgets = (self._scene, self._channel, self._time, self._all_times, self._one_time, self._axes)
        for w in widgets:
            w.blockSignals(True)
        self._scene.clear()
        for i, name in enumerate(layout.scenes):
            self._scene.addItem(f"{i + 1}: {name}" if name.strip() else self.tr("scene {n}").format(n=i + 1))
        self._scene.setCurrentIndex(min(max(layout.scene, 0), max(0, layout.n_scenes - 1)))
        self._channel.clear()
        if layout.is_colour:
            self._channel.addItem(self.tr("luminance (grey value of the colour image)"), LUMINANCE)
            for i in range(layout.n_channels):
                name = SAMPLE_NAMES[i] if i < len(SAMPLE_NAMES) else str(i + 1)
                self._channel.addItem(self._sample_name(name), i)
        else:
            for i in range(layout.n_channels):
                named = i < len(layout.channel_names) and layout.channel_names[i].strip()
                text = f"{i + 1}: {layout.channel_names[i].strip()}" if named else self.tr("channel {n}").format(n=i + 1)
                self._channel.addItem(text, i)
        wanted = choice.channel if choice.channel is not None else (LUMINANCE if layout.is_colour else 0)
        row = self._channel.findData(wanted)
        self._channel.setCurrentIndex(row if row >= 0 else 0)
        self._time.setRange(1, max(1, layout.n_times))
        self._time.setValue(min(max(1, (choice.time or 0) + 1), max(1, layout.n_times)))
        self._all_times.setChecked(bool(choice.all_times))
        self._one_time.setChecked(not choice.all_times)
        self._axes.setText(layout.axes)
        for w in widgets:
            w.blockSignals(False)
        size = file_voxel_size(layout)
        self._use_voxel.setVisible(size is not None)
        self._use_voxel.setChecked(size is not None and choice.use_voxel_size)
        self._apply_all.setChecked(choice.apply_to_all)
        self._update_texts()

    def _sample_name(self, name: str) -> str:
        return {
            "red": self.tr("red"),
            "green": self.tr("green"),
            "blue": self.tr("blue"),
            "alpha": self.tr("alpha"),
        }.get(name, name)

    def _update_texts(self) -> None:
        """Everything that depends on the layout or on the choice: summary, visibility, notes, the frame count."""
        layout = self._layout
        f = summary_fields(layout)
        parts = []
        if layout.n_scenes > 1:
            parts.append(self.tr("{n} scenes").format(n=f["scenes"]))
        if layout.n_channels > 1:
            parts.append(self.tr("colour image") if layout.is_colour else self.tr("{n} channels").format(n=f["channels"]))
        if layout.n_times > 1:
            parts.append(self.tr("{n} time points").format(n=f["times"]))
        parts.append(self.tr("volumes of {nx} × {ny} × {nz} voxels (x × y × z)").format(nx=f["nx"], ny=f["ny"], nz=f["nz"]))
        parts.append(f["dtype"])
        self._summary.setText(" · ".join(parts))
        for w in (self._labels["scene"], self._scene):
            w.setVisible(layout.n_scenes > 1)
        for w in (self._labels["channel"], self._channel):
            w.setVisible(layout.n_channels > 1)
        for w in self._time_widgets:
            w.setVisible(layout.n_times > 1)
        self._time.setEnabled(self._one_time.isChecked())
        self._all_times.setText(self.tr("every time point, one frame each ({n} frames)").format(n=layout.n_times))
        if layout.guessed:
            self._axes_note.setText(
                self.tr(
                    "Guessed from the array's shape, the file does not name its axes. Check them: "
                    "T time, C channel, Z, Y, X, S colour samples; one letter per axis, in the stored order {shape}."
                ).format(shape=" × ".join(str(s) for s in layout.shape))
            )
        elif layout.axes != self._file_axes:
            self._axes_note.setText(
                self.tr("Changed from the file's own axes ({axes}); stored order {shape}.").format(
                    axes=self._file_axes, shape=" × ".join(str(s) for s in layout.shape)
                )
            )
        else:
            self._axes_note.setText(
                self.tr("As named by the file; stored order {shape}. Edit only if the file is wrong.").format(
                    shape=" × ".join(str(s) for s in layout.shape)
                )
            )
        self._axes_reset.setVisible(layout.axes != self._file_axes)
        # a z-stack saved as a time series is the usual mistake: one click reads the time axis as Z
        self._time_as_z.setVisible("Z" not in layout.axes and "T" in layout.axes and layout.n_times > 1)
        size = layout.voxel_size
        if size is None or all(s is None for s in size):
            self._voxel.setText(self.tr("not recorded in the file"))
        else:
            text = " × ".join("?" if s is None else f"{float(s):g}" for s in size)
            self._voxel.setText(f"{text} {layout.unit}".strip() + " " + self.tr("(x × y × z)"))
        n = len(frame_options(layout, self._choice_for_count()))
        text = self.tr("This file gives {n} frame(s).").format(n=n)
        if layout.volume_shape[0] <= 1:  # nothing to correlate in depth: usually the Z axis is under another name
            text += " " + self.tr("Each frame is a single slice, not a volume: check the axes.")
        self._frames.setText(text)
        self._apply_all.setVisible(self._remaining > 0)
        self._apply_all.setText(self.tr("Same choice for the other {n} file(s) being added").format(n=self._remaining))
        self._error.setText(self._problem)
        self._error.setVisible(bool(self._problem))
        self._btn_add.setEnabled(not self._problem)

    def _choice_for_count(self) -> ImportChoice:
        return ImportChoice(all_times=self._layout.n_times > 1 and self._all_times.isChecked(), time=0)

    # ------------------------------------------------------------------ scene and axes
    def _inspect(self, scene: int | None, axes: str | None) -> bool:
        """Read the header again for another scene or other axes; False (with the reason shown) when it fails."""
        from al_dvc.io.volume_io import inspect_volume

        try:
            layout = inspect_volume(self._path, scene=scene, axes=axes or None, deep=True)
            if layout is None:
                raise ValueError("the file's contents are known only once it is read")
        except Exception as exc:
            self._problem = str(exc)
            self._update_texts()
            return False
        self._problem = ""
        choice, before = self.choice(), self._layout
        if before.n_times <= 1 < layout.n_times:  # a time axis appeared: propose the series, as for a new file
            choice = replace(choice, all_times=True, time=0)
        if file_voxel_size(before) is None and file_voxel_size(layout) is not None:
            choice = replace(choice, use_voxel_size=True)
        self._layout = layout
        self._fill(replace(choice, scene=layout.scene))
        self._schedule_preview()
        return True

    def _current_scene(self) -> int | None:
        return self._scene.currentIndex() if self._layout.n_scenes > 1 else None

    def _on_scene_changed(self, index: int) -> None:
        # a scene has its own axes: an edit made for another scene does not carry over
        if not self._inspect(index, None):
            return
        self._file_axes = self._layout.axes
        self._file_guessed = self._layout.guessed
        self._update_texts()

    def _on_axes_edited(self) -> None:
        text = self._axes.text().strip().upper()
        if text == self._layout.axes and not self._problem:
            self._axes.setText(text)
            return
        self._inspect(self._current_scene(), text)

    def _on_axes_reset(self) -> None:
        self._inspect(self._current_scene(), None)

    def _on_time_as_z(self) -> None:
        self._inspect(self._current_scene(), self._layout.axes.replace("T", "Z"))

    def _selection_changed(self, *_args) -> None:
        self._update_texts()
        self._schedule_preview()

    # ------------------------------------------------------------------ preview
    def preview_options(self) -> dict:
        """Reader options of the volume the preview shows: the chosen channel, the chosen (or first) time point."""
        return frame_options(self._layout, replace(self.choice(), all_times=False))[0]

    def _axes_overridden(self) -> bool:
        return self._layout.guessed or self._layout.axes != self._file_axes

    def _schedule_preview(self) -> None:
        self._request += 1  # whatever is being read is for an older choice
        self._volume = None
        self._image.setPixmap(QPixmap())
        self._values.setText("")
        self._z_label.setText("")
        self._z.setEnabled(False)
        self._load_preview.setVisible(False)
        self._awaiting = not self._problem
        if self._problem:
            self._image.setText("")
            return
        self._image.setText(self.tr("Reading the preview..."))
        self._preview_timer.start()

    def _start_preview(self, force: bool = False) -> None:
        if self._problem:
            return
        too_large = _volume_bytes(self._layout) > PREVIEW_MAX_BYTES
        self._load_preview.setVisible(too_large and not force)
        if too_large and not force:
            self._awaiting = False
            self._image.setText(self.tr("The volume is large: the preview is read on request."))
            return
        self._awaiting = True
        self._image.setText(self.tr("Reading the preview..."))
        self._request += 1
        request, path, options = self._request, self._path, self.preview_options()
        threading.Thread(target=self._read_preview, args=(request, path, options), name="pyaldvc-preview", daemon=True).start()

    def _read_preview(self, request: int, path: str, options: dict) -> None:
        """Thread body: the volume and its value range, queued to the dialog."""
        from al_dvc.io.volume_io import load_volume

        try:
            volume = np.asarray(load_volume(path, **options))
            finite = volume if volume.dtype.kind in "iub" else volume[np.isfinite(volume)]
            result = (volume, float(finite.min()), float(finite.max())) if finite.size else (volume, 0.0, 0.0)
            error = ""
        except Exception as exc:
            result, error = None, str(exc)
        with contextlib.suppress(RuntimeError):  # the dialog was closed while the file was read
            self._preview_ready.emit(request, result, error)

    def _on_preview_ready(self, request: int, result, error: str) -> None:
        if request != self._request:
            return  # for a choice that has been changed since
        self._awaiting = False
        if result is None:
            self._image.setText(self.tr("The preview could not be read: {error}").format(error=error))
            return
        volume, lo, hi = result
        self._volume = volume
        nz = int(volume.shape[0])
        self._z.blockSignals(True)
        self._z.setRange(0, max(0, nz - 1))
        self._z.setValue(nz // 2)
        self._z.blockSignals(False)
        self._z.setEnabled(nz > 1)
        self._values.setText(self.tr("values {lo:g} to {hi:g} ({dtype})").format(lo=lo, hi=hi, dtype=str(volume.dtype)))
        self._show_slice()

    def _show_slice(self, *_args) -> None:
        if self._volume is None:
            return
        z = min(max(0, self._z.value()), self._volume.shape[0] - 1)
        pix = slice_pixmap(self._volume[z])
        if pix is None:
            self._image.setText(self.tr("Nothing to show in this slice."))
        else:
            self._image.setPixmap(pix)
        self._z_label.setText(self.tr("z {z} / {n}").format(z=z + 1, n=self._volume.shape[0]))

    def preview_pending(self) -> bool:
        """True while a preview is awaited (tests wait on this)."""
        return self._awaiting

    def done(self, result: int) -> None:  # noqa: D401 - Qt API
        self._request += 1  # a preview still being read is dropped when it arrives
        self._preview_timer.stop()
        self._volume = None
        super().done(result)

    # ------------------------------------------------------------------ texts
    def retranslate_ui(self) -> None:
        self.setWindowTitle(self.tr("Import: which volumes of the file"))
        self._name.setText(Path(self._path).name)
        self._name.setToolTip(self._path)
        self._labels["scene"].setText(self.tr("Scene"))
        self._labels["axes"].setText(self.tr("Axes"))
        self._labels["channel"].setText(self.tr("Channel"))
        self._labels["time"].setText(self.tr("Time points"))
        self._labels["voxel"].setText(self.tr("Voxel size"))
        self._one_time.setText(self.tr("one time point:"))
        self._use_voxel.setText(self.tr("Use it for the analysis"))
        self._use_voxel.setToolTip(
            self.tr("Copies the file's voxel size and its unit into the parameters: the results are then in that unit")
        )
        self._axes_reset.setText(self.tr("Reset"))
        self._time_as_z.setText(self.tr("Read the time axis as Z"))
        self._time_as_z.setToolTip(
            self.tr("For a z-stack that was saved as a time series: the slices are in the file's time axis")
        )
        self._axes.setToolTip(self.tr("One letter per stored axis: T time, C channel, Z, Y, X, S colour samples"))
        self._load_preview.setText(self.tr("Read the preview"))
        self._btn_cancel.setText(self.tr("Cancel"))
        self._btn_add.setText(self.tr("Add to the sequence"))
        self._update_texts()
