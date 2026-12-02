"""The node grid on the slices is drawn only where its lines are far enough apart on screen to be seen
past: at a node step of 1 voxel it covered the whole field with lines, and the field looked like one
flat colour with its true colours left only at the edges (reported 2026-12-02)."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
pytest.importorskip("PySide6")

from matplotlib.collections import LineCollection  # noqa: E402

from al_dvc.gui.mask_editor import MaskOp  # noqa: E402
from al_dvc.gui.panels.viewer import LATTICE_MIN_PIXELS  # noqa: E402

SHAPE = (40, 96, 128)


@pytest.fixture(scope="module")
def qapp():
    from al_dvc.gui.app import create_application

    return create_application(["pytest"])


@pytest.fixture()
def window(qapp):
    from al_dvc.gui.app import MainWindow

    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    vol = np.random.default_rng(0).random(SHAPE).astype(np.float32)
    w.state.set_volume_arrays([vol, vol], ["a", "b"])
    w.state.apply_mask_op(MaskOp("rectangle", points=((10, 10), (110, 80)), mode="replace"))  # the grid needs a ROI
    qapp.processEvents()
    yield w
    w.state.dirty = False
    w.close()


def _grids(viewer) -> list[int]:
    viewer.redraw()
    viewer.canvas.draw()
    return [sum(1 for c in ax.collections if isinstance(c, LineCollection)) for ax in viewer.axes]


def test_a_coarse_grid_is_drawn(window):
    window.state.set_params(winsize=16, winstepsize=8)
    assert all(n > 0 for n in _grids(window.viewer))
    assert "zoom" not in window.viewer._lattice_label.text()


def test_a_grid_too_dense_to_see_past_is_not_drawn(window):
    viewer = window.viewer
    window.state.set_params(winsize=16, winstepsize=1)
    assert _grids(viewer) == [0, 0, 0]
    assert "zoom in" in viewer._lattice_label.text()
    for _ in range(14):  # close enough that a voxel takes more than LATTICE_MIN_PIXELS
        ax = viewer.axes[0]
        viewer._on_scroll(SimpleNamespace(inaxes=ax, xdata=60.0, ydata=45.0, button="up", step=1))
    spacing = viewer._grid_spacing_px(viewer.axes[0], "xy", 1, 1)
    assert spacing >= LATTICE_MIN_PIXELS
    assert _grids(viewer)[0] > 0  # zoomed in, the XY grid shows again


def test_the_spacing_follows_the_step_and_the_zoom(window):
    viewer = window.viewer
    viewer.canvas.draw()
    ax = viewer.axes[0]
    one = viewer._grid_spacing_px(ax, "xy", 1, 1)
    assert viewer._grid_spacing_px(ax, "xy", 4, 4) == pytest.approx(4 * one)
    assert viewer._grid_spacing_px(ax, "xy", 4, 1) <= viewer._grid_spacing_px(ax, "xy", 4, 4)  # the closer axis decides
    viewer.zoom_at("xy", 64.0, 48.0, 0.5)
    assert viewer._grid_spacing_px(ax, "xy", 1, 1) == pytest.approx(2 * one, rel=0.05)
