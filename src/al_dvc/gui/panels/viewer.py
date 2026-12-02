"""Three-plane slice viewer: the current volume, result overlays, and mask drawing."""

from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.cm import ScalarMappable
from matplotlib.collections import LineCollection
from matplotlib.colors import ListedColormap, Normalize
from matplotlib.figure import Figure
from matplotlib.patches import Ellipse, Rectangle
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import QCheckBox, QComboBox, QHBoxLayout, QLabel, QPushButton, QSlider, QVBoxLayout, QWidget

from al_dvc.core.config import length_unit
from al_dvc.export.export_utils import field_array
from al_dvc.export.slice_plots import (
    DISPLACEMENT_LIKE,
    apply_equal_scale,
    build_axes,
    decimate_image,
    decimate_region,
    display_stride,
    grey_limits,
    ordered_limits,
    restore_cells,
)

from ..app_state import AppState
from ..flow_layout import ElidedLabel, flow_group, flow_row
from ..lattice_preview import describe, layer_segments, nearest_node, plan_from_result, plan_lattice, subset_rect
from ..mask_editor import MaskOp
from ..mask_finder import EXCLUDED, KEPT
from ..names import field_name
from ..theme import current_colors
from ..theme_manager import connect_theme
from .mask_tools import MaskToolbar

PLANE_OF_AXIS = ("xy", "xz", "yz")  # axes[0], axes[1], axes[2]
NORMAL_OF_PLANE = {"xy": "z", "xz": "y", "yz": "x"}
MASK_TINT = ListedColormap([[1.0, 0.25, 0.25, 1.0]])
MASK_EDGE = "#ff5555"
# candidate regions of the mask search: the ones to exclude in the mask's red, the ones kept in amber
CANDIDATE_TINT = ListedColormap([[1.0, 0.72, 0.1, 1.0], [1.0, 0.25, 0.25, 1.0]])
CANDIDATE_EDGE = {KEPT: "#ffb81a", EXCLUDED: "#ff5555"}
CANDIDATE_ALPHA = {KEPT: 0.30, EXCLUDED: 0.50}
PREVIEW_COLOR = "#ffd166"
LATTICE_COLOR = "#7dd3fc"  # the node grid: light and clearly visible, but thin enough to read the image through it
LATTICE_WIDTH = 1.3
LATTICE_ALPHA = 0.9
HOVER_COLOR = "#f8fafc"  # the subset of the node under the pointer
LATTICE_ON_PLANE = 0.5  # voxels: a lattice layer this close to the slice is drawn at full strength
BRUSH_MIN_MOVE = 0.5  # voxels between recorded stroke points
# the node grid is drawn on a pane only where its lines are at least this far apart on screen: closer, they hide
# the field under them (at a node step of 1 voxel the field looked like one flat colour)
LATTICE_MIN_PIXELS = 5.0
PAINT_MIN_MOVE = 1.0  # voxels between the recorded points of a teaching stroke
STROKE_COLOR = {1: "#ff3fd0", 2: "#3fdc5a"}  # leave out: magenta, keep: green (al_dvc.mask.painted classes)
STROKE_ALPHA = 0.55
STROKE_GID = "pyaldvc-paint-stroke"
BRUSH_CURSOR_MIN_PX = 4.0  # the brush cursor is at least this many pixels across in radius ...
BRUSH_CURSOR_MAX_PX = 120.0  # ... and at most this many
LEFT, MIDDLE, RIGHT = 1, 2, 3
ZOOM_STEP = 1.25  # one notch of the wheel
MIN_VIEW_VOXELS = 8.0  # the closest view shows this many voxels along an axis
AXES_OF_PLANE = {"xy": ("x", "y"), "xz": ("x", "z"), "yz": ("y", "z")}  # (horizontal, vertical)
LAYOUTS = ("row", "column", "grid")  # three slices side by side, stacked, or XY / XZ left and YZ top-right


POINT_DECIMALS = 2  # voxel coordinates of a gesture are kept to 0.01 voxel: the display round trip adds pixel noise


NEAREST_BELOW = 160  # a view of fewer voxels than this across is drawn as voxels, not smoothed


def _extent(hs: slice, vs: slice) -> list[float]:
    """Image extent of the voxels ``hs`` (horizontal) by ``vs`` (vertical): voxel centres are integers."""
    return [hs.start - 0.5, hs.stop - 0.5, vs.start - 0.5, vs.stop - 0.5]


def _voxel_point(event) -> tuple[float, float]:
    """Data coordinates of a mouse event on the slice, rounded to :data:`POINT_DECIMALS`.

    The pixel-to-voxel transform returns 19.9999... for a pointer on voxel 20; rounding makes
    gestures (and the mask operations stored in a session) independent of the canvas size.
    """
    return (round(float(event.xdata), POINT_DECIMALS), round(float(event.ydata), POINT_DECIMALS))


class SliceViewer(QWidget):
    """XY, XZ and YZ slices through the current frame, with sliders for the three positions."""

    def __init__(self, state: AppState, parent: QWidget | None = None, embedded: bool = False) -> None:
        super().__init__(parent)
        self._state = state
        # embedded: the slices of the automatic-mask window. The frame on screen (not the background setting), its
        # mask, the candidate regions and the teaching strokes; no drawing tools, no node grid, no result field.
        self._embedded = bool(embedded)
        self._volume: np.ndarray | None = None
        self._volume_index: int | None = None
        self._vmin = 0.0
        self._vmax = 1.0
        self.figure = Figure(figsize=(9, 3.4), facecolor=current_colors().BG_CANVAS)
        self.canvas = FigureCanvas(self.figure)
        self.axes: list = []
        self.cax = None  # one colorbar axes of fixed position: the image axes never shrink on redraw
        self._cbar = None
        self._build_axes(getattr(state, "slice_layout", LAYOUTS[0]))
        self.layout_combo = QComboBox()
        for key in LAYOUTS:
            self.layout_combo.addItem(key, key)
        self.layout_combo.setCurrentIndex(max(0, LAYOUTS.index(getattr(state, "slice_layout", LAYOUTS[0]))))
        self._layout_label = QLabel()
        self.equal_scale = QCheckBox()
        self.equal_scale.setChecked(bool(getattr(state, "slice_equal_scale", False)))
        self.show_mesh = QCheckBox()  # the node grid, like pyALDIC's Show grid
        self.show_mesh.setChecked(bool(getattr(state, "show_mesh", True)))
        self.show_subset = QCheckBox()  # the subset of the crosshair node and of the node under the pointer
        self.show_subset.setChecked(bool(getattr(state, "show_subset_window", False)))
        self.background_frame = QComboBox()  # which volume is drawn under the field
        # as wide as its longest entry, also once the frames exist ('Reference (frame 0)' was cut)
        self.background_frame.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.background_frame.setMinimumWidth(140)
        self._background_label = QLabel()
        self._config_label = ElidedLabel()  # status line: which configuration the field and image are in
        self._config_label.setObjectName("hint")
        self._updating_background = False
        self._lattice_label = ElidedLabel()  # status line: node count, subset and overlap of the grid
        self._lattice_label.setObjectName("hint")
        self._plan = None  # LatticePlan drawn on the slices, None when hidden or not computable
        self._plan_cache: tuple | None = None  # (key, LatticePlan): the preview costs a pass over the mask
        self._hover_key: tuple | None = None
        self._hover_artist = None
        self.sliders: dict[str, QSlider] = {}
        self._slider_labels: dict[str, QLabel] = {}
        self.mask_tools = None if self._embedded else MaskToolbar(state)
        # drawing gesture in progress: plane, shape, points (h, v), preview artists
        self._gesture: dict | None = None
        # teaching stroke in progress: plane, index, points (h, v), label, radius, preview artists
        self._paint: dict | None = None
        # the part of the volume on screen: visible (lo, hi) per axis in voxel coordinates; an axis that is not
        # there shows whole. One box for the three planes, so zooming on a region in one narrows the others to it.
        self._zoom: dict[str, tuple[float, float]] = {}
        self._zoom_shape: tuple | None = None
        self._candidates_drawn = None  # what the candidate overlay showed at the last redraw
        self._pan: dict | None = None
        self._view_timer = QTimer(self)  # a drag asks for many redraws: one per pass of the event loop
        self._view_timer.setSingleShot(True)
        self._view_timer.setInterval(0)
        self._view_timer.timeout.connect(self._view_changed)
        self.fit_button = QPushButton()
        self.fit_button.setEnabled(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        # the controls wrap onto a second line in a narrow window instead of being drawn over each other; every
        # label follows a box, so no two texts run together on a full line; the grid toggles at the right (pyALDIC)
        self._controls_row = flow_row(
            flow_group(self._background_label, self.background_frame),
            flow_group(self._layout_label, self.layout_combo),
            self.equal_scale,
            self.fit_button,
            None,
            self.show_mesh,
            self.show_subset,
        )
        layout.addWidget(self._controls_row)
        layout.addWidget(self.canvas, stretch=1)
        rows = QHBoxLayout()
        for axis in ("z", "y", "x"):
            col = QVBoxLayout()
            lab = QLabel()
            s = QSlider(Qt.Orientation.Horizontal)
            s.setRange(0, 0)
            s.valueChanged.connect(lambda v, a=axis: self._on_slider(a, v))
            col.addWidget(lab)
            col.addWidget(s)
            rows.addLayout(col)
            self.sliders[axis] = s
            self._slider_labels[axis] = lab
        layout.addLayout(rows)
        # status line under the sliders (like the 3-D view's): the grid on the left, the configuration on the
        # right; both end in "..." when the window is narrow, the whole text is in the tooltip
        status = QHBoxLayout()
        status.setSpacing(16)
        status.addWidget(self._lattice_label, 1)
        status.addWidget(self._config_label)
        layout.addLayout(status)
        self._empty = QLabel()
        self._empty.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty.setObjectName("hint")
        layout.addWidget(self._empty)

        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)
        self.canvas.mpl_connect("key_press_event", self._on_key)
        self.canvas.mpl_connect("scroll_event", self._on_scroll)
        self.fit_button.clicked.connect(self.reset_view)
        self.canvas.mpl_connect("axes_leave_event", lambda _e: self._set_hover(None, None))
        self.canvas.setFocusPolicy(Qt.FocusPolicy.ClickFocus)
        self.background_frame.currentIndexChanged.connect(self._on_background_frame)
        self.layout_combo.currentIndexChanged.connect(lambda i: self.set_layout(LAYOUTS[i]))
        self.equal_scale.toggled.connect(self._on_equal_scale)
        self.show_mesh.toggled.connect(self._on_show_mesh)
        self.show_subset.toggled.connect(self._on_show_subset)
        if self.mask_tools is not None:
            self.mask_tools.settings_changed.connect(self._on_draw_settings_changed)
        self._state.finder.tool_changed.connect(self.update_brush_cursor)
        if self._embedded:  # the controls of the main window's slices do not apply here
            self._controls_row.setVisible(False)
            self._lattice_label.setVisible(False)
            self._config_label.setVisible(False)
        self.canvas.mpl_connect("resize_event", lambda _e: self._on_canvas_resized())

        self._state.volumes_changed.connect(self._on_volumes_changed)
        self._state.current_frame_changed.connect(lambda _i: self._on_volumes_changed())
        self._state.results_changed.connect(self.redraw)
        self._state.display_changed.connect(self._on_display_changed)
        self._state.mask_changed.connect(self.redraw)
        self._state.finder.changed.connect(self._on_candidates_changed)
        self._state.finder.strokes_changed.connect(self.redraw)
        self._state.finder.tool_changed.connect(self._cancel_paint)
        self._state.params_changed.connect(self.redraw)
        connect_theme(self._on_theme_changed)
        self.retranslate_ui()
        self._on_volumes_changed()

    # ------------------------------------------------------------------ layout
    def _build_axes(self, key: str) -> None:
        """Create the three image axes (XY, XZ, YZ) and the colorbar axes for one of :data:`LAYOUTS`.

        The colorbar lives in its own axes so drawing it never steals space from the images.
        """
        self.axes, self.cax = build_axes(self.figure, key)
        self._cbar = None
        self._layout = key

    def set_layout(self, key: str) -> None:
        """Arrange the three slices as a row, a column or a 2 x 2 grid (remembered in the state)."""
        if key == getattr(self, "_layout", None):
            return
        self._cancel_gesture()
        self._build_axes(key)
        if self.layout_combo.currentData() != key:
            self.layout_combo.blockSignals(True)
            self.layout_combo.setCurrentIndex(LAYOUTS.index(key))
            self.layout_combo.blockSignals(False)
        if getattr(self._state, "slice_layout", None) != key:
            self._state.slice_layout = key
        self.redraw()

    @property
    def layout_key(self) -> str:
        return self._layout

    def sync_from_state(self) -> None:
        """Layout, scale and lattice toggles from the state (after a session load)."""
        for box, value in (
            (self.equal_scale, self._state.slice_equal_scale),
            (self.show_mesh, getattr(self._state, "show_mesh", True)),
            (self.show_subset, getattr(self._state, "show_subset_window", False)),
        ):
            box.blockSignals(True)
            box.setChecked(bool(value))
            box.blockSignals(False)
        self.set_layout(self._state.slice_layout)
        self.redraw()

    def _on_draw_settings_changed(self) -> None:
        """A tool, mode, depth or target change ends the gesture in progress: it was started under other settings."""
        if self._gesture is not None:
            self._cancel_gesture()
            self.canvas.draw_idle()

    def _on_equal_scale(self, on: bool) -> None:
        self._state.slice_equal_scale = bool(on)
        self.redraw()

    def _on_show_mesh(self, on: bool) -> None:
        self._state.show_mesh = bool(on)
        self.redraw()

    def _on_show_subset(self, on: bool) -> None:
        self._state.show_subset_window = bool(on)
        self.redraw()

    def _on_canvas_resized(self) -> None:
        """Equal scale depends on the pixel size of the panes: recompute the limits after a resize."""
        if self.equal_scale.isChecked() and self._volume is not None:
            self.redraw()

    # ------------------------------------------------------------------ background frame
    def _fill_background_choices(self) -> None:
        """One entry per frame plus "the selected one"; rebuilt whenever the sequence changes."""
        self._updating_background = True
        try:
            want = self._state.background_frame
            self.background_frame.clear()
            self.background_frame.addItem(self.tr("Selected frame"), None)
            for i in range(len(self._state.volumes)):
                label = self.tr("Reference (frame 0)") if i == 0 else self.tr("Frame {n}").format(n=i)
                self.background_frame.addItem(label, i)
            index = self.background_frame.findData(want)
            if index < 0 and want is not None:
                # the pinned frame is gone: forget it, so adding frames back cannot silently re-apply it
                self._state.background_frame = None
            self.background_frame.setCurrentIndex(index if index >= 0 else 0)
            self.background_frame.setEnabled(bool(self._state.volumes))
        finally:
            self._updating_background = False

    def _on_background_frame(self, _index: int) -> None:
        if self._updating_background:
            return
        self._state.set_display(background_frame=self.background_frame.currentData())

    def _frame_index(self) -> int | None:
        """The volume drawn: the background setting, or the frame on screen when embedded."""
        if self._embedded:
            return self._state.current_frame if self._state.volumes else None
        return self._state.background_index()

    def _update_config_label(self) -> None:
        """Say which configuration is on screen; the field never leaves the reference one."""
        idx = self._frame_index()
        showing = idx is not None and self._state.show_overlay and self._state.result_frame() is not None
        if not showing:
            self._config_label.setText("")
            return
        self._config_label.setText(
            self.tr("(both in the reference configuration)")
            if idx == 0
            else self.tr("(field at reference positions, image deformed)")
        )

    # ------------------------------------------------------------------ data
    def _load_background(self, reset_sliders: bool) -> None:
        """Read the volume the background is set to; ``reset_sliders`` on a new sequence or frame."""
        idx = self._frame_index()
        if idx is None or idx >= len(self._state.volumes):
            self._volume = None
            self._volume_index = None
            self.redraw()
            return
        entry = self._state.volumes[idx]
        if entry.missing and entry.array is None:  # a session's file that was not found: the hint says so, once
            self._volume = None
            self._volume_index = None
            self.redraw()
            return
        try:
            vol = self._state.volume_array(idx)
        except Exception as exc:
            self._state.log(f"cannot load frame {idx}: {exc}", "error")
            self._volume = None
            self._volume_index = None
            self.redraw()
            return
        self._volume = np.asarray(vol)
        self._volume_index = idx
        self._vmin, self._vmax = grey_limits(self._volume)
        nz, ny, nx = self._volume.shape
        if self._zoom_shape != self._volume.shape:  # a volume of another size: the box of the old one means nothing
            self._zoom.clear()
            self._zoom_shape = self._volume.shape
            self.fit_button.setEnabled(False)
        if reset_sliders:
            for axis, n in (("z", nz), ("y", ny), ("x", nx)):
                s = self.sliders[axis]
                s.blockSignals(True)
                s.setRange(0, n - 1)
                cur = self._state.slice_index.get(axis)
                s.setValue(min(cur, n - 1) if cur is not None else n // 2)
                s.blockSignals(False)
                self._state.slice_index[axis] = s.value()
        if self.mask_tools is not None:
            self.mask_tools.depth_from.setMaximum(max(nz, ny, nx) - 1)
            self.mask_tools.depth_to.setMaximum(max(nz, ny, nx) - 1)
        self.redraw()

    def _on_volumes_changed(self) -> None:
        self._cancel_gesture()
        self._fill_background_choices()
        self._load_background(reset_sliders=True)

    def _on_display_changed(self) -> None:
        """A display change only re-reads the volume when it moved the background to another frame."""
        if self._frame_index() != self._volume_index:
            self._load_background(reset_sliders=False)
        else:
            self.redraw()

    def _on_slider(self, axis: str, value: int) -> None:
        self._state.set_slice(axis, int(value))  # emits display_changed -> redraw here and in the 3-D view

    def slice_indices(self) -> tuple[int, int, int]:
        """``(iz, iy, ix)`` of the displayed slices (clipped to the volume)."""
        nz, ny, nx = self._volume.shape if self._volume is not None else (1, 1, 1)
        si = self._state.slice_index
        iz = int(np.clip(si.get("z") if si.get("z") is not None else nz // 2, 0, nz - 1))
        iy = int(np.clip(si.get("y") if si.get("y") is not None else ny // 2, 0, ny - 1))
        ix = int(np.clip(si.get("x") if si.get("x") is not None else nx // 2, 0, nx - 1))
        return iz, iy, ix

    # ------------------------------------------------------------------ drawing
    def _on_theme_changed(self, _name: str) -> None:
        self.redraw()  # every colour of the canvas is read from the theme when it draws

    def _field_grid(self):
        """``(grid (nz, ny, nx) over nodes, mesh, label)`` of the displayed field (the motion of the display
        correction removed, if any) or ``None``."""
        res = self._state.display_result()
        frame = self._state.result_frame()
        if res is None or frame is None or not self._state.show_overlay:
            return None
        try:
            values = field_array(res, frame, self._state.display_field)
        except ValueError:
            return None
        return res.dvc_mesh.to_grid(values), res.dvc_mesh, self._state.display_field

    def redraw(self) -> None:
        c = current_colors()
        self.figure.set_facecolor(c.BG_CANVAS)
        for ax in self.axes:
            ax.clear()
            ax.set_facecolor(c.BG_CANVAS)
            ax.tick_params(colors=c.CANVAS_TEXT, labelsize=7)
            for spine in ax.spines.values():
                spine.set_color(c.CANVAS_SPINE)
        self.cax.clear()
        self.cax.set_visible(False)
        self._cbar = None
        self._plan = None
        self._hover_key = None
        self._hover_artist = None  # gone with the cleared axes
        self._candidates_drawn = self._candidates_key()
        if self._volume is None:
            self._plan_cache = None
            self._empty.setText(self._empty_text())
            self._empty.setVisible(True)
            self.canvas.draw_idle()
            return
        self._empty.setVisible(False)
        self._update_config_label()
        vol = self._volume
        nz, ny, nx = vol.shape
        iz, iy, ix = self.slice_indices()
        self._slider_labels["z"].setText(f"z = {iz}")
        self._slider_labels["y"].setText(f"y = {iy}")
        self._slider_labels["x"].setText(f"x = {ix}")
        # only the part of each slice that is on screen is drawn: zoomed in, the stride falls to one and the
        # voxels themselves are shown
        wz, wy, wx = self._window("z"), self._window("y"), self._window("x")
        panes = [
            (self.axes[0], vol[iz, wy, wx], (wx, wy), "x", "y", f"XY  z = {iz}"),
            (self.axes[1], vol[wz, iy, wx], (wx, wz), "x", "z", f"XZ  y = {iy}"),
            (self.axes[2], vol[wz, wy, ix], (wy, wz), "y", "z", f"YZ  x = {ix}"),
        ]
        overlay = None if self._embedded else self._field_grid()
        res = self._state.results
        for ax, img, (hs, vs), xl, yl, title in panes:
            # a pane is a few hundred pixels wide; sending a 2048^2 slice to it costs matplotlib
            # seconds per frame and nothing that survives the resampling (see region_viewer)
            ax.imshow(
                decimate_image(img, display_stride(img.shape)),
                cmap="gray",
                origin="lower",
                vmin=self._vmin,
                vmax=self._vmax,
                extent=_extent(hs, vs),
                interpolation="nearest" if max(img.shape) <= NEAREST_BELOW else None,
            )
            ax.set_title(title, color=c.CANVAS_TEXT, fontsize=8)
            ax.set_xlabel(xl, color=c.CANVAS_TEXT, fontsize=7)
            ax.set_ylabel(yl, color=c.CANVAS_TEXT, fontsize=7)
        self._draw_mask(iz, iy, ix)
        self._draw_candidates(iz, iy, ix)
        if overlay is not None:
            grid, mesh, label = overlay
            x0, y0, z0 = mesh.x0, mesh.y0, mesh.z0
            hx, hy, hz = mesh.spacing
            finite = grid[np.isfinite(grid)]
            if self._state.color_auto and finite.size:
                vmin, vmax = ordered_limits(float(np.percentile(finite, 1)), float(np.percentile(finite, 99)))
            else:
                vmin, vmax = ordered_limits(self._state.color_min, self._state.color_max)
            kz = int(np.argmin(np.abs(z0 - iz)))
            ky = int(np.argmin(np.abs(y0 - iy)))
            kx = int(np.argmin(np.abs(x0 - ix)))
            overlays = [
                (self.axes[0], grid[kz], [x0[0] - hx / 2, x0[-1] + hx / 2, y0[0] - hy / 2, y0[-1] + hy / 2]),
                (self.axes[1], grid[:, ky, :], [x0[0] - hx / 2, x0[-1] + hx / 2, z0[0] - hz / 2, z0[-1] + hz / 2]),
                (self.axes[2], grid[:, :, kx], [y0[0] - hy / 2, y0[-1] + hy / 2, z0[0] - hz / 2, z0[-1] + hz / 2]),
            ]
            for ax, img, extent in overlays:
                ax.imshow(
                    np.ma.masked_invalid(img),
                    cmap=self._state.colormap,
                    origin="lower",
                    vmin=vmin,
                    vmax=vmax,
                    alpha=self._state.overlay_alpha,
                    extent=extent,
                    interpolation="nearest",
                )
            self.cax.set_visible(True)
            # the bar is drawn from its own mappable: the overlay's alpha would wash the colours out
            bar_mappable = ScalarMappable(norm=Normalize(vmin=vmin, vmax=vmax), cmap=self._state.colormap)
            self.cax.set_axes_locator(None)  # every colorbar wraps the locator again: nested wrappers recurse
            self._cbar = self.figure.colorbar(bar_mappable, cax=self.cax)
            # the unit belongs to the result (its values were scaled with the result's voxel size), not to the
            # editable parameters of the next run
            units = length_unit(res.dvc_para)
            text = field_name(label) + (f" [{units}]" if label in DISPLACEMENT_LIKE else "")
            note = self._state.correction_text()
            if note:
                text += f"\n{note}"
            self._cbar.set_label(text, color=c.WARNING if note else c.CANVAS_TEXT, fontsize=8)
            self._cbar.ax.tick_params(colors=c.CANVAS_TEXT, labelsize=7)
        self._draw_lattice(iz, iy, ix)  # on top of the field, so the grid is legible either way
        # cursor lines showing the other two slice positions
        self.axes[0].axhline(iy, color=c.ACCENT, lw=0.5, alpha=0.6)
        self.axes[0].axvline(ix, color=c.ACCENT, lw=0.5, alpha=0.6)
        self.axes[1].axhline(iz, color=c.ACCENT, lw=0.5, alpha=0.6)
        self.axes[1].axvline(ix, color=c.ACCENT, lw=0.5, alpha=0.6)
        self.axes[2].axhline(iz, color=c.ACCENT, lw=0.5, alpha=0.6)
        self.axes[2].axvline(iy, color=c.ACCENT, lw=0.5, alpha=0.6)
        views = [tuple(self.view_range(a) for a in AXES_OF_PLANE[plane]) for plane in PLANE_OF_AXIS]
        if self.equal_scale.isChecked():
            apply_equal_scale(self.figure, self.axes, [(h[1] - h[0], v[1] - v[0]) for h, v in views])
        else:
            restore_cells(self.axes)
        # every pane shows its part of the view box: the last imshow (the field overlay) must not zoom the view
        # to itself, and the equal-scale layout sets limits of its own
        for ax, (h, v) in zip(self.axes, views):
            ax.set_xlim(*h)
            ax.set_ylim(*v)
        self._draw_strokes(iz, iy, ix)  # last: their width in points needs the final scale of each pane
        self.canvas.draw_idle()
        self.update_brush_cursor()

    # ------------------------------------------------------------------ zoom and pan
    def _axis_length(self, axis: str) -> int:
        nz, ny, nx = self._volume.shape if self._volume is not None else (1, 1, 1)
        return {"z": nz, "y": ny, "x": nx}[axis]

    def view_range(self, axis: str) -> tuple[float, float]:
        """Visible ``(lo, hi)`` along ``axis`` in voxel coordinates; the whole axis is ``(-0.5, n - 0.5)``."""
        return self._zoom.get(axis, (-0.5, self._axis_length(axis) - 0.5))

    def _window(self, axis: str) -> slice:
        """The voxels along ``axis`` that the view touches."""
        lo, hi = self.view_range(axis)
        n = self._axis_length(axis)
        first = min(max(int(np.floor(lo + 0.5)), 0), n - 1)
        return slice(first, min(max(int(np.ceil(hi + 0.5)), first + 1), n))

    def _set_range(self, axis: str, lo: float, hi: float) -> None:
        """Show ``lo .. hi`` along ``axis``: kept inside the volume, never closer than MIN_VIEW_VOXELS."""
        n = float(self._axis_length(axis))
        span = min(max(float(hi) - float(lo), min(MIN_VIEW_VOXELS, n)), n)
        lo = min(max(float(lo) - 0.5 * (span - (float(hi) - float(lo))), -0.5), n - 0.5 - span)
        if span >= n - 1e-9:
            self._zoom.pop(axis, None)
        else:
            self._zoom[axis] = (lo, lo + span)

    def zoom_at(self, plane: str, h: float, v: float, factor: float) -> None:
        """Scale the view of ``plane`` by ``factor`` (below 1: closer) about the point ``(h, v)``, which stays
        where it is on screen. The other planes follow along the axes they share with this one."""
        for axis, centre in zip(AXES_OF_PLANE[plane], (float(h), float(v))):
            lo, hi = self.view_range(axis)
            self._set_range(axis, centre - (centre - lo) * factor, centre + (hi - centre) * factor)
        self._view_changed()

    def reset_view(self) -> None:
        """Show the whole slices again."""
        self._zoom.clear()
        self._view_changed()

    def _view_changed(self) -> None:
        self.fit_button.setEnabled(bool(self._zoom))
        self.redraw()
        if self._gesture is not None:  # its preview went with the cleared axes
            self._gesture["artists"] = []
            self._update_preview()
        if self._paint is not None:
            self._paint["artists"] = []
            self._update_paint_preview()

    def _on_scroll(self, event) -> None:
        if self._volume is None:
            return
        plane = self._plane_at(event)
        if plane is None:
            return
        step = float(getattr(event, "step", 0) or (1.0 if event.button == "up" else -1.0))
        self.zoom_at(plane, event.xdata, event.ydata, ZOOM_STEP ** (-step))

    def _start_pan(self, plane: str, event) -> None:
        ax = self.axes[PLANE_OF_AXIS.index(plane)]
        inverse = ax.transData.inverted()
        origin, unit = inverse.transform((0.0, 0.0)), inverse.transform((1.0, 1.0))
        self._pan = {
            "plane": plane,
            "pixel": (float(event.x), float(event.y)),
            "per_pixel": (float(unit[0] - origin[0]), float(unit[1] - origin[1])),  # voxels per screen pixel
            "start": [self.view_range(a) for a in AXES_OF_PLANE[plane]],
        }

    def _move_pan(self, event) -> None:
        pan = self._pan
        if pan is None or event.x is None or event.y is None:
            return
        moved = (float(event.x) - pan["pixel"][0], float(event.y) - pan["pixel"][1])
        for axis, (lo, hi), d, per in zip(AXES_OF_PLANE[pan["plane"]], pan["start"], moved, pan["per_pixel"]):
            self._set_range(axis, lo - d * per, hi - d * per)
        self._view_timer.start()

    def _draw_lattice(self, iz: int, iy: int, ix: int) -> None:
        """The node grid (layer nearest to every slice) and the subset of the crosshair node.

        Before a run the grid is the lattice the parameters would place, once a region of interest
        exists; after a run it is the mesh the run used, with a node valid where its displacement is
        finite. "Show grid" and "Show subset" are independent, like pyALDIC's toggles; the label with
        the node count is always filled in.
        """
        if self._embedded:
            return
        self._lattice_label.setText("")
        self._lattice_label.setToolTip("")
        if self._volume is None:
            return
        res = self._state.results
        frame = self._state.result_frame()
        if res is not None and frame is not None and tuple(res.volume_shape) == tuple(self._volume.shape):
            plan = plan_from_result(res, frame)
            grid_ready = True
        else:
            para = self._state.para
            voi = self._state.effective_voi()
            key = (
                self._state.mask_revision,
                tuple(self._volume.shape),
                tuple(para.winsize),
                tuple(para.winstepsize),
                None if voi is None else (voi.x, voi.y, voi.z),
            )
            if self._plan_cache is not None and self._plan_cache[0] == key:
                plan = self._plan_cache[1]
            else:
                try:
                    plan = plan_lattice(self._volume.shape, para.winsize, para.winstepsize, voi, self._state.current_mask())
                except ValueError as exc:
                    self._plan_cache = None
                    self._lattice_label.setText(str(exc))
                    self._lattice_label.setToolTip(str(exc))
                    return
                self._plan_cache = (key, plan)  # a slider tick changes neither the mask nor the parameters
            grid_ready = plan.centre_valid is not None  # no region of interest yet: nothing to judge the grid against
        text = describe(plan)
        self._lattice_label.setText(text)
        self._lattice_label.setToolTip(text)  # the toolbar may not have room for the whole line
        want_grid = self.show_mesh.isChecked() and grid_ready
        want_subset = self.show_subset.isChecked()
        if not (want_grid or want_subset):
            return
        self._plan = plan
        panes = (
            (self.axes[0], "xy", iz, (float(ix), float(iy))),
            (self.axes[1], "xz", iy, (float(ix), float(iz))),
            (self.axes[2], "yz", ix, (float(iy), float(iz))),
        )
        steps = dict(zip("xyz", (float(v) for v in plan.winstepsize)))
        hidden = False
        for ax, plane, index, crosshair in panes:
            segments, dist = layer_segments(plan, plane, index)
            on_plane = dist <= LATTICE_ON_PLANE
            h_axis, v_axis = AXES_OF_PLANE[plane]
            if (
                want_grid
                and len(segments)
                and self._grid_spacing_px(ax, plane, steps[h_axis], steps[v_axis]) < LATTICE_MIN_PIXELS
            ):
                hidden = True
            elif want_grid and len(segments):
                alpha = LATTICE_ALPHA if on_plane else 0.5 * LATTICE_ALPHA
                ax.add_collection(LineCollection(segments, colors=LATTICE_COLOR, linewidths=LATTICE_WIDTH, alpha=alpha))
            if not want_subset:
                continue
            node = nearest_node(plan, plane, crosshair[0], crosshair[1], index)
            if node is None:
                continue
            alpha = 0.95 if on_plane else 0.5
            left, bottom, w, h = subset_rect(plan, plane, node)
            ax.add_patch(Rectangle((left, bottom), w, h, fill=False, ec=PREVIEW_COLOR, lw=1.4, alpha=alpha))
            # the next node along the horizontal axis shows how much neighbouring subsets overlap
            step_h = plan.winstepsize[{"xy": 0, "xz": 0, "yz": 1}[plane]]
            neighbour = nearest_node(plan, plane, node[0] + step_h, node[1], index)
            if neighbour is not None and neighbour != node:
                left, bottom, w, h = subset_rect(plan, plane, neighbour)
                ax.add_patch(Rectangle((left, bottom), w, h, fill=False, ec=PREVIEW_COLOR, lw=0.8, ls="--", alpha=0.5 * alpha))
        if hidden:
            note = self.tr("grid hidden where its lines would be under {px:.0f} px apart: zoom in to see it").format(
                px=LATTICE_MIN_PIXELS
            )
            self._lattice_label.setText(f"{text} · {note}")
            self._lattice_label.setToolTip(self._lattice_label.text())

    def _grid_spacing_px(self, ax, plane: str, step_h: float, step_v: float) -> float:
        """Screen pixels between neighbouring grid lines on ``plane``'s pane at the present zoom (the closer of
        the two directions)."""
        h_axis, v_axis = AXES_OF_PLANE[plane]
        h0, h1 = self.view_range(h_axis)
        v0, v1 = self.view_range(v_axis)
        box = ax.bbox
        return min(step_h * box.width / max(h1 - h0, 1e-9), step_v * box.height / max(v1 - v0, 1e-9))

    def _set_hover(self, plane: str | None, node: tuple[float, float] | None) -> None:
        """Outline the subset of the node under the pointer (one artist, replaced as the pointer moves)."""
        key = (plane, node) if node is not None else None
        if key == self._hover_key:
            return
        self._hover_key = key
        if self._hover_artist is not None:
            try:
                self._hover_artist.remove()
            except Exception:
                pass
            self._hover_artist = None
        if key is not None and self._plan is not None:
            ax = self.axes[PLANE_OF_AXIS.index(plane)]
            left, bottom, w, h = subset_rect(self._plan, plane, node)
            self._hover_artist = ax.add_patch(Rectangle((left, bottom), w, h, fill=False, ec=HOVER_COLOR, lw=1.0))
        self.canvas.draw_idle()

    def _hover_lattice(self, event) -> None:
        if self._plan is None or not self.show_subset.isChecked():
            return
        plane = self._plane_at(event)
        if plane is None:
            self._set_hover(None, None)
            return
        iz, iy, ix = self.slice_indices()
        index = {"xy": iz, "xz": iy, "yz": ix}[plane]
        self._set_hover(plane, nearest_node(self._plan, plane, float(event.xdata), float(event.ydata), index))

    def _draw_mask(self, iz: int, iy: int, ix: int) -> None:
        """Tint the excluded (False) region of the mask on the three slices."""
        if not self._state.show_mask:
            return
        mask = self._state.current_mask()
        if mask is None or self._volume is None or mask.shape != self._volume.shape:
            return
        alpha = float(self._state.mask_alpha)
        wz, wy, wx = self._window("z"), self._window("y"), self._window("x")
        slices = (
            (self.axes[0], mask[iz, wy, wx], wx, wy),
            (self.axes[1], mask[wz, iy, wx], wx, wz),
            (self.axes[2], mask[wz, wy, ix], wy, wz),
        )
        for ax, m2d, hs, vs in slices:
            stride = display_stride(m2d.shape)
            small = decimate_region(m2d, stride)  # conservative: an excluded voxel keeps its block excluded
            excluded = np.ma.masked_where(small, np.ones(small.shape, dtype=np.float32))
            ax.imshow(
                excluded,
                cmap=MASK_TINT,
                origin="lower",
                alpha=alpha,
                extent=_extent(hs, vs),
                interpolation="nearest",
            )
            if small.any() and not small.all():
                sv, sh = stride
                ax.contour(
                    hs.start + np.arange(small.shape[1]) * sh,
                    vs.start + np.arange(small.shape[0]) * sv,
                    small.astype(np.float32),
                    levels=[0.5],
                    colors=[MASK_EDGE],
                    linewidths=0.6,
                )

    def _candidates_key(self):
        """What the candidate overlay shows: which search result, and which of its regions are excluded."""
        cand = self._state.finder.visible()
        return None if cand is None else (id(cand.result), frozenset(cand.excluded))

    def _on_candidates_changed(self) -> None:
        # applying the candidates changes the mask (one redraw) and then drops them: nothing new to draw
        if self._candidates_key() != self._candidates_drawn:
            self.redraw()

    def _draw_candidates(self, iz: int, iy: int, ix: int) -> None:
        """The candidate regions of the mask search: tinted, outlined, the excluded ones stronger."""
        cand = self._state.finder.visible()
        if cand is None or self._volume is None or cand.labels.shape != self._volume.shape:
            return
        lut = cand.classes()
        labels = cand.labels
        wz, wy, wx = self._window("z"), self._window("y"), self._window("x")
        slices = (
            (self.axes[0], labels[iz, wy, wx], wx, wy),
            (self.axes[1], labels[wz, iy, wx], wx, wz),
            (self.axes[2], labels[wz, wy, ix], wy, wz),
        )
        for ax, l2d, hs, vs in slices:
            sv, sh = display_stride(l2d.shape)
            small = lut[l2d[::sv, ::sh]]
            if not small.any():
                continue
            for cls in (KEPT, EXCLUDED):
                part = small == cls
                if not part.any():
                    continue
                ax.imshow(
                    np.ma.masked_where(~part, np.full(small.shape, cls, dtype=np.float32)),
                    cmap=CANDIDATE_TINT,
                    vmin=KEPT,
                    vmax=EXCLUDED,
                    origin="lower",
                    alpha=CANDIDATE_ALPHA[cls],
                    extent=_extent(hs, vs),
                    interpolation="nearest",
                )
                if not part.all():
                    ax.contour(
                        hs.start + np.arange(small.shape[1]) * sh,
                        vs.start + np.arange(small.shape[0]) * sv,
                        part.astype(np.float32),
                        levels=[0.5],
                        colors=[CANDIDATE_EDGE[cls]],
                        linewidths=0.9,
                    )

    def _voxel_at(self, plane: str, event) -> tuple[int, int, int]:
        """``(z, y, x)`` of the voxel under the pointer on ``plane``, clipped to the volume."""
        iz, iy, ix = self.slice_indices()
        h, v = int(round(float(event.xdata))), int(round(float(event.ydata)))
        z, y, x = {"xy": (iz, v, h), "xz": (v, iy, h), "yz": (v, h, ix)}[plane]
        nz, ny, nx = self._volume.shape
        return (min(max(z, 0), nz - 1), min(max(y, 0), ny - 1), min(max(x, 0), nx - 1))

    # ------------------------------------------------------------------ teaching by painting
    def _normal_index(self, plane: str) -> int:
        """The slice shown on ``plane``, along its normal."""
        iz, iy, ix = self.slice_indices()
        return {"xy": iz, "xz": iy, "yz": ix}[plane]

    def _stroke_line(self, ax, points, label: int, radius: float, alpha: float = STROKE_ALPHA):
        pts = np.asarray(points, dtype=float)
        if len(pts) == 1:
            pts = np.vstack([pts, pts])
        width = max(1.0, 2.0 * radius * self._points_per_voxel(ax))
        (line,) = ax.plot(
            pts[:, 0],
            pts[:, 1],
            "-",
            color=STROKE_COLOR.get(label, PREVIEW_COLOR),
            lw=width,
            alpha=alpha,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        return line

    def _draw_strokes(self, iz: int, iy: int, ix: int) -> None:
        """The teaching strokes of the slices on screen, each on the slice it was painted on."""
        if self._paint is not None:  # a stroke being painted while the slices were drawn again: its preview went too
            self._paint["artists"] = []
            ax = self.axes[PLANE_OF_AXIS.index(self._paint["plane"])]
            self._paint["artists"].append(
                self._stroke_line(ax, self._paint["points"], self._paint["label"], self._paint["radius"], alpha=0.8)
            )
        strokes = self._state.finder.strokes
        if not strokes or self._volume is None:
            return
        shown = {"xy": iz, "xz": iy, "yz": ix}
        for stroke in strokes:
            if shown.get(stroke.plane) != stroke.index:
                continue
            ax = self.axes[PLANE_OF_AXIS.index(stroke.plane)]
            self._stroke_line(ax, stroke.points, stroke.label, stroke.radius).set_gid(STROKE_GID)

    def update_brush_cursor(self) -> None:
        """With a paint brush chosen, the pointer over the slices is a circle of the brush's size on screen."""
        from PySide6.QtGui import QColor, QCursor, QPainter, QPen, QPixmap

        finder = self._state.finder
        if finder.tool not in ("leave", "keep") or self._volume is None or not self.axes:
            self.canvas.unsetCursor()
            return
        label = 1 if finder.tool == "leave" else 2
        radius = finder.brush * self._points_per_voxel(self.axes[0]) * float(self.figure.dpi) / 72.0
        radius = min(max(radius, BRUSH_CURSOR_MIN_PX), BRUSH_CURSOR_MAX_PX)
        size = int(2 * radius + 4)
        pix = QPixmap(size, size)
        pix.fill(QColor(0, 0, 0, 0))
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(STROKE_COLOR[label]), 2))
        painter.drawEllipse(2, 2, size - 4, size - 4)
        painter.end()
        self.canvas.setCursor(QCursor(pix, size // 2, size // 2))

    def stroke_artists(self, plane: str) -> int:
        """How many teaching strokes are drawn on the pane of ``plane`` (tests)."""
        ax = self.axes[PLANE_OF_AXIS.index(plane)]
        return sum(1 for line in ax.lines if line.get_gid() == STROKE_GID)

    def _paint_event(self, plane: str, event) -> bool:
        """With a paint tool chosen, a left press on a slice starts a stroke or erases: the press is the
        painting's, whatever the drawing tools say. True when the press was taken."""
        from al_dvc.mask.painted import KEEP, LEAVE_OUT

        finder = self._state.finder
        if finder.tool is None:
            return False
        if event.button != LEFT:
            return True
        h, v = _voxel_point(event)
        if finder.tool == "erase":
            finder.erase_at(plane, self._normal_index(plane), h, v, finder.brush)
            return True
        self._cancel_gesture()
        self._paint = {
            "plane": plane,
            "index": self._normal_index(plane),
            "points": [(h, v)],
            "label": LEAVE_OUT if finder.tool == "leave" else KEEP,
            "radius": float(finder.brush),
            "artists": [],
        }
        self._update_paint_preview()
        return True

    def _update_paint_preview(self) -> None:
        g = self._paint
        if g is None:
            return
        self._remove_artists(g)
        ax = self.axes[PLANE_OF_AXIS.index(g["plane"])]
        g["artists"].append(self._stroke_line(ax, g["points"], g["label"], g["radius"], alpha=0.8))
        self.canvas.draw_idle()

    def _move_paint(self, event) -> None:
        g = self._paint
        p = self._plane_point(g["plane"], event)
        if p is None:
            return
        last = g["points"][-1]
        if abs(p[0] - last[0]) + abs(p[1] - last[1]) >= PAINT_MIN_MOVE:
            g["points"].append(p)
            self._update_paint_preview()

    def _finish_paint(self, event) -> None:
        from al_dvc.mask.painted import Stroke

        g = self._paint
        self._paint = None
        p = self._plane_point(g["plane"], event)
        if p is not None and p != g["points"][-1]:
            g["points"].append(p)
        self._remove_artists(g)
        try:
            stroke = Stroke(g["plane"], g["index"], tuple(g["points"]), g["radius"], g["label"])
        except ValueError as exc:
            self._state.log(f"ignored stroke: {exc}", "warning")
            self.canvas.draw_idle()
            return
        self._state.finder.add_stroke(stroke)  # emits strokes_changed -> redraw

    def _cancel_paint(self) -> None:
        if self._paint is not None:
            self._remove_artists(self._paint)
            self._paint = None
            self.canvas.draw_idle()

    def _pick_candidate(self, plane: str, event) -> bool:
        """A left click on a candidate region toggles it between excluded and kept. While candidates are
        shown the click is theirs: nothing is drawn, so a click meant for a region cannot leave a shape."""
        finder = self._state.finder
        if finder.visible() is None:
            return False
        if event.button == LEFT:
            label = finder.label_at(*self._voxel_at(plane, event))
            if label:
                finder.set_excluded(label)
        return True

    # ------------------------------------------------------------------ mouse gestures
    def _plane_at(self, event) -> str | None:
        if event.inaxes is None or event.xdata is None or event.ydata is None:
            return None
        for ax, plane in zip(self.axes, PLANE_OF_AXIS):
            if event.inaxes is ax:
                return plane
        return None

    def _depth_for(self, plane: str) -> tuple[int, int] | None:
        s = self.mask_tools.settings()
        if s.depth == "all":
            return None
        if s.depth == "current":
            iz, iy, ix = self.slice_indices()
            i = {"z": iz, "y": iy, "x": ix}[NORMAL_OF_PLANE[plane]]
            return (i, i)
        first, last = sorted(s.depth_range)
        return (first, last)

    def _gesture_context(self, plane: str) -> dict:
        """What a gesture commits with, frozen when it starts.

        The slice, depth range, mode, brush radius and target are read now; a later change of any
        of them cancels the gesture (:meth:`_on_draw_settings_changed`) instead of being applied
        to a shape drawn under other settings.
        """
        s = self.mask_tools.settings()
        return {
            "tool": s.tool,
            "mode": s.mode,
            "radius": float(s.radius),
            "depth": self._depth_for(plane),
            "target": getattr(self._state, "mask_target", "current"),
        }

    def _on_press(self, event) -> None:
        if self._volume is None:
            return
        plane = self._plane_at(event)
        if plane is not None and event.button == MIDDLE:  # the view, whatever tool is active
            if getattr(event, "dblclick", False):
                self.reset_view()
            else:
                self._start_pan(plane, event)
            return
        if plane is not None and self._paint_event(plane, event):
            return
        if plane is not None and self._pick_candidate(plane, event):
            return
        if self.mask_tools is None:
            return
        s = self.mask_tools.settings()
        if s.tool == "none" or plane is None:
            return
        if self._state.auto_mask_running():  # its result replaces the mask: a shape drawn now would be lost
            self._state.log(self.tr("The automatic mask is being computed: draw once it is done, or cancel it."), "warning")
            return
        try:
            self._state.ensure_mask_editor()
        except ValueError as exc:
            self._state.log(str(exc), "warning")
            return
        p = _voxel_point(event)
        if s.tool == "polygon":
            if event.button == RIGHT or getattr(event, "dblclick", False):
                self._finish_polygon(plane)
                return
            if event.button != LEFT:
                return
            if self._gesture is None or self._gesture["plane"] != plane:
                self._cancel_gesture()
                self._gesture = {
                    "plane": plane,
                    "shape": "polygon",
                    "points": [p],
                    "artists": [],
                    "context": self._gesture_context(plane),
                }
            else:
                self._gesture["points"].append(p)
            self._update_preview()
            return
        if event.button != LEFT:
            return
        self._cancel_gesture()
        self._gesture = {"plane": plane, "shape": s.tool, "points": [p], "artists": [], "context": self._gesture_context(plane)}
        self._update_preview()

    def _on_motion(self, event) -> None:
        if self._pan is not None:
            self._move_pan(event)
            return
        if self._paint is not None:
            self._move_paint(event)
            return
        g = self._gesture
        if g is None:
            self._hover_lattice(event)
            return
        if g["shape"] == "polygon":
            return
        p = self._gesture_point(event)
        if p is None:
            return
        if g["shape"] == "brush":
            last = g["points"][-1]
            if abs(p[0] - last[0]) + abs(p[1] - last[1]) >= BRUSH_MIN_MOVE:
                g["points"].append(p)
        else:
            g["points"] = [g["points"][0], p]
        self._update_preview()

    def _on_release(self, event) -> None:
        if event.button == MIDDLE:
            self._pan = None
            return
        if self._paint is not None:
            if event.button == LEFT:
                self._finish_paint(event)
            return
        g = self._gesture
        if g is None or g["shape"] == "polygon" or event.button != LEFT:
            return
        p = self._gesture_point(event)
        if p is not None:
            if g["shape"] == "brush":
                g["points"].append(p)
            else:
                g["points"] = [g["points"][0], p]
        self._commit_gesture()

    def _plane_extent(self, plane: str) -> tuple[int, int]:
        """``(width, height)`` in voxels of the slice shown on ``plane``."""
        nz, ny, nx = self._volume.shape if self._volume is not None else (1, 1, 1)
        return {"xy": (nx, ny), "xz": (nx, nz), "yz": (ny, nz)}[plane]

    def _gesture_point(self, event) -> tuple[float, float] | None:
        """Voxel coordinates of the pointer for the gesture in progress, even outside its axes.

        A drag that leaves the image is clamped to the slice edge, so a rectangle can be made to
        hug the border without aiming at the last voxel; an event on another plane's axes is
        still mapped onto the gesture's plane through its pixel position.
        """
        g = self._gesture
        if g is None:
            return None
        return self._plane_point(g["plane"], event)

    def _plane_point(self, plane: str, event) -> tuple[float, float] | None:
        """Voxel coordinates of the pointer on ``plane``'s pane, clamped to its slice (see _gesture_point)."""
        ax = self.axes[PLANE_OF_AXIS.index(plane)]
        if event.inaxes is ax and event.xdata is not None and event.ydata is not None:
            h, v = _voxel_point(event)
        else:
            if event.x is None or event.y is None:
                return None
            x, y = ax.transData.inverted().transform((float(event.x), float(event.y)))
            h, v = round(float(x), POINT_DECIMALS), round(float(y), POINT_DECIMALS)
        w, hgt = self._plane_extent(plane)
        return (min(max(h, -0.5), w - 0.5), min(max(v, -0.5), hgt - 0.5))

    def _on_key(self, event) -> None:
        if event.key == "escape":
            self._cancel_gesture()
            self.canvas.draw_idle()
        elif event.key == "enter" and self._gesture is not None and self._gesture["shape"] == "polygon":
            self._finish_polygon(self._gesture["plane"])

    def _finish_polygon(self, plane: str) -> None:
        g = self._gesture
        if g is None or g["shape"] != "polygon" or g["plane"] != plane:
            return
        if len(g["points"]) < 3:
            self._cancel_gesture()
            self.canvas.draw_idle()
            return
        self._commit_gesture()

    def _commit_gesture(self) -> None:
        g = self._gesture
        self._gesture = None
        if g is None:
            return
        self._remove_artists(g)
        pts = g["points"]
        ctx = g.get("context") or self._gesture_context(g["plane"])  # the settings the gesture was started with
        if g["shape"] in ("rectangle", "ellipse") and len(pts) < 2:
            self.canvas.draw_idle()
            return
        try:
            op = MaskOp(
                shape=g["shape"],
                plane=g["plane"],
                points=tuple(pts),
                depth=ctx["depth"],
                mode=ctx["mode"],
                radius=float(ctx["radius"]),
            )
        except ValueError as exc:
            self._state.log(f"ignored shape: {exc}", "warning")
            self.canvas.draw_idle()
            return
        self._state.apply_mask_op(op)  # emits mask_changed -> redraw

    def _cancel_gesture(self) -> None:
        if self._gesture is not None:
            self._remove_artists(self._gesture)
            self._gesture = None
        self._cancel_paint()

    @staticmethod
    def _remove_artists(g: dict) -> None:
        for a in g.get("artists", []):
            try:
                a.remove()
            except Exception:
                pass
        g["artists"] = []

    def _update_preview(self) -> None:
        g = self._gesture
        if g is None:
            return
        self._remove_artists(g)
        ax = self.axes[PLANE_OF_AXIS.index(g["plane"])]
        pts = np.asarray(g["points"], dtype=float)
        if g["shape"] == "rectangle" and len(pts) == 2:
            (h1, v1), (h2, v2) = pts
            g["artists"].append(
                ax.add_patch(
                    Rectangle((min(h1, h2), min(v1, v2)), abs(h2 - h1), abs(v2 - v1), fill=False, ec=PREVIEW_COLOR, lw=1.0)
                )
            )
        elif g["shape"] == "ellipse" and len(pts) == 2:
            (h1, v1), (h2, v2) = pts
            g["artists"].append(
                ax.add_patch(
                    Ellipse(((h1 + h2) / 2, (v1 + v2) / 2), abs(h2 - h1), abs(v2 - v1), fill=False, ec=PREVIEW_COLOR, lw=1.0)
                )
            )
        elif g["shape"] == "polygon":
            closed = np.vstack([pts, pts[:1]]) if len(pts) > 2 else pts
            g["artists"].extend(ax.plot(closed[:, 0], closed[:, 1], "-o", color=PREVIEW_COLOR, lw=1.0, ms=3))
        elif g["shape"] == "brush":
            lw = max(1.0, 2.0 * self.mask_tools.settings().radius * self._points_per_voxel(ax))
            g["artists"].extend(ax.plot(pts[:, 0], pts[:, 1], "-", color=PREVIEW_COLOR, lw=lw, alpha=0.5, solid_capstyle="round"))
        self.canvas.draw_idle()

    def _points_per_voxel(self, ax) -> float:
        """Display points per data unit along x (line widths are in points)."""
        try:
            p0 = ax.transData.transform((0.0, 0.0))
            p1 = ax.transData.transform((1.0, 0.0))
            return float(abs(p1[0] - p0[0])) * 72.0 / float(self.figure.dpi)
        except Exception:
            return 1.0

    def _empty_text(self) -> str:
        """What the empty canvas says: how to start, or that the volume file of the frame is missing."""
        idx = self._frame_index()
        if idx is not None and idx < len(self._state.volumes) and self._state.volumes[idx].missing:
            return self.tr(
                "The volume file of this frame was not found:\n{path}\n\nThe results and settings of the session are "
                "loaded. Move the file back, or open the session again and choose the folder that holds it."
            ).format(path=self._state.volumes[idx].path)
        return self.tr("No volume loaded. Use 'Add volumes...' to start.")

    def retranslate_ui(self) -> None:
        self._empty.setText(self._empty_text())
        self._layout_label.setText(self.tr("Layout"))
        self.equal_scale.setText(self.tr("Same scale"))
        self.show_mesh.setText(self.tr("Show grid"))
        self.show_mesh.setToolTip(
            self.tr(
                "The node grid on the slices: before a run the lattice the parameters would place inside the region "
                "of interest (layer nearest to each slice), after a run the mesh the run used."
            )
        )
        self.show_subset.setText(self.tr("Show subset"))
        self.show_subset.setToolTip(
            self.tr(
                "Outline the subset of the node at the crosshair (dashed: its neighbour, showing the overlap) and of "
                "the node under the pointer, so the subset size can be judged against the texture."
            )
        )
        self.equal_scale.setToolTip(
            self.tr("Draw the three planes with the same voxels-per-pixel scale (smaller slices get padding)")
        )
        self.fit_button.setText(self.tr("Fit"))
        self.fit_button.setToolTip(
            self.tr(
                "Show the whole slices again. Scroll on a slice to zoom at the pointer, drag with the middle button "
                "to move, double-click the middle button to fit."
            )
        )
        for i, text in enumerate((self.tr("Row"), self.tr("Column"), self.tr("2 x 2"))):
            self.layout_combo.setItemText(i, text)
        self.layout_combo.setToolTip(self.tr("Arrangement of the XY / XZ / YZ slices"))
        self._background_label.setText(self.tr("Background"))
        self.background_frame.setToolTip(
            self.tr(
                "Which volume is drawn in grey under the field. The node grid never leaves the reference "
                "configuration, so a value is drawn where its subset started; over a deformed frame the two are a "
                "displacement apart, because the material that was at that position has moved. Choosing the "
                "reference pairs them. The 3-D view's volume slices follow this too."
            )
        )
        self._config_label.setToolTip(self.background_frame.toolTip())
        self._fill_background_choices()
        self._update_config_label()
        if self.mask_tools is not None:
            self.mask_tools.retranslate_ui()
