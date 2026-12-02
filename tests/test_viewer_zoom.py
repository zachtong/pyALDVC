"""Zoom and pan of the slice viewer: the wheel zooms at the pointer, the middle button drags, the three
planes share one view box, and a close view draws the voxels themselves."""

import os
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
pytest.importorskip("PySide6")

from al_dvc.gui.panels.viewer import MIN_VIEW_VOXELS, ZOOM_STEP  # noqa: E402

SHAPE = (40, 300, 1500)  # x is longer than a pane draws at full resolution


@pytest.fixture(scope="module")
def qapp():
    from al_dvc.gui.app import create_application

    return create_application(["pytest"])


@pytest.fixture()
def viewer(qapp):
    from al_dvc.gui.app import MainWindow

    window = MainWindow()
    window.resize(1400, 900)
    window.show()
    volume = np.random.default_rng(0).random(SHAPE).astype(np.float32)
    window.state.set_volume_arrays([volume, volume], ["a", "b"])
    qapp.processEvents()
    window.viewer.canvas.draw()
    yield window.viewer
    window.state.dirty = False
    window.close()


def _event(viewer, plane, h, v, **kw):
    ax = viewer.axes[("xy", "xz", "yz").index(plane)]
    x, y = ax.transData.transform((float(h), float(v)))
    return SimpleNamespace(inaxes=ax, xdata=float(h), ydata=float(v), x=float(x), y=float(y), dblclick=False, **kw)


def _scroll(viewer, plane, h, v, step=1):
    viewer._on_scroll(_event(viewer, plane, h, v, button="up" if step > 0 else "down", step=step))
    viewer.canvas.draw()


def _limits(viewer, plane):
    ax = viewer.axes[("xy", "xz", "yz").index(plane)]
    return ax.get_xlim(), ax.get_ylim()


def test_whole_slices_until_zoomed(viewer):
    nz, ny, nx = SHAPE
    assert _limits(viewer, "xy") == ((-0.5, nx - 0.5), (-0.5, ny - 0.5))
    assert _limits(viewer, "xz") == ((-0.5, nx - 0.5), (-0.5, nz - 0.5))
    assert not viewer.fit_button.isEnabled()
    assert viewer.axes[0].images[0].get_array().shape[1] < nx  # decimated: more voxels than the pane has pixels


def test_the_wheel_zooms_at_the_pointer_and_the_planes_follow(viewer):
    nz, ny, nx = SHAPE
    _scroll(viewer, "xy", 600.0, 100.0)
    (x0, x1), (y0, y1) = _limits(viewer, "xy")
    assert x1 - x0 == pytest.approx(nx / ZOOM_STEP) and y1 - y0 == pytest.approx(ny / ZOOM_STEP)
    # the voxel under the pointer stays under the pointer
    assert (600.0 - x0) / (x1 - x0) == pytest.approx((600.0 + 0.5) / nx)
    assert (100.0 - y0) / (y1 - y0) == pytest.approx((100.0 + 0.5) / ny)
    # one view box: XZ shows the same x range, YZ the same y range, z is untouched
    assert _limits(viewer, "xz") == ((x0, x1), (-0.5, nz - 0.5))
    assert _limits(viewer, "yz") == ((y0, y1), (-0.5, nz - 0.5))
    assert viewer.fit_button.isEnabled()
    _scroll(viewer, "xy", 600.0, 100.0, step=-1)  # and back out again
    assert _limits(viewer, "xy") == ((-0.5, nx - 0.5), (-0.5, ny - 0.5)) and not viewer.fit_button.isEnabled()


def test_a_close_view_shows_voxels_and_stops_at_the_limits(viewer):
    nz, ny, nx = SHAPE
    for _ in range(8):
        _scroll(viewer, "xy", 700.0, 150.0)
    (x0, x1), (y0, y1) = _limits(viewer, "xy")
    image = viewer.axes[0].images[0]
    assert image.get_array().shape == (
        viewer._window("y").stop - viewer._window("y").start,
        int(np.ceil(x1 + 0.5)) - int(np.floor(x0 + 0.5)),
    )
    left, right, bottom, top = image.get_extent()
    assert left <= x0 and right >= x1 and bottom <= y0 and top >= y1  # the drawn part covers the view
    for _ in range(40):
        _scroll(viewer, "xy", 700.0, 150.0)
    (x0, x1), (y0, y1) = _limits(viewer, "xy")
    assert x1 - x0 == pytest.approx(MIN_VIEW_VOXELS) and y1 - y0 == pytest.approx(MIN_VIEW_VOXELS)
    assert x0 < 700.0 < x1 and y0 < 150.0 < y1
    for _ in range(60):
        _scroll(viewer, "xy", 700.0, 150.0, step=-1)  # out as far as it goes: never beyond the volume
    assert _limits(viewer, "xy") == ((-0.5, nx - 0.5), (-0.5, ny - 0.5))


def test_the_middle_button_drags_the_view_and_double_click_fits(viewer):
    nz, ny, nx = SHAPE
    for _ in range(4):
        _scroll(viewer, "xy", 700.0, 150.0)
    (x0, x1), (y0, y1) = _limits(viewer, "xy")
    press = _event(viewer, "xy", 700.0, 150.0, button=2)
    viewer._on_press(press)
    assert viewer._pan is not None and viewer._gesture is None
    ax = viewer.axes[0]
    px, py = ax.transData.transform((690.0, 145.0))  # the point under the pointer moves 10 voxels right, 5 up
    viewer._on_motion(SimpleNamespace(inaxes=ax, xdata=None, ydata=None, x=2 * press.x - px, y=2 * press.y - py, button=2))
    viewer._view_timer.stop()
    viewer._view_changed()
    viewer.canvas.draw()
    (a0, a1), (b0, b1) = _limits(viewer, "xy")
    assert a0 - x0 == pytest.approx(-10.0, abs=0.05) and b0 - y0 == pytest.approx(-5.0, abs=0.05)
    assert a1 - a0 == pytest.approx(x1 - x0) and b1 - b0 == pytest.approx(y1 - y0)
    viewer._on_release(SimpleNamespace(button=2))
    assert viewer._pan is None
    # a drag past the edge stops at the edge, with the same magnification
    viewer._set_range("x", -500.0, -500.0 + (x1 - x0))
    assert viewer.view_range("x") == pytest.approx((-0.5, -0.5 + (x1 - x0)))
    viewer._on_press(SimpleNamespace(**{**vars(press), "dblclick": True}))
    viewer.canvas.draw()
    assert _limits(viewer, "xy") == ((-0.5, nx - 0.5), (-0.5, ny - 0.5)) and viewer._pan is None


def test_drawing_and_the_mask_follow_the_zoom(viewer):
    from al_dvc.gui.mask_editor import MaskOp

    state = viewer._state
    for _ in range(6):
        _scroll(viewer, "xy", 700.0, 150.0)
    state.apply_mask_op(MaskOp("rectangle", points=((690, 140), (710, 160)), mode="replace"))
    viewer.canvas.draw()
    (x0, x1), _y = _limits(viewer, "xy")
    assert x1 - x0 < 500  # the mask redraw kept the view
    tint = viewer.axes[0].images[1]
    visible = ~np.ma.getmaskarray(tint.get_array())  # where the excluded tint is drawn
    wx, wy = viewer._window("x"), viewer._window("y")
    expected = ~state.current_mask()[viewer.slice_indices()[0], wy, wx]
    np.testing.assert_array_equal(visible, expected)  # at stride 1 the tint is the mask, voxel for voxel
    # a shape drawn while zoomed lands where the pointer is, in voxel coordinates
    viewer.mask_tools.set_tool("rectangle")
    viewer.mask_tools.set_mode("add")
    viewer._on_press(_event(viewer, "xy", 720.0, 170.0, button=1))
    viewer._on_scroll(_event(viewer, "xy", 720.0, 170.0, button="up", step=1))  # zooming keeps the shape in progress
    assert viewer._gesture is not None
    viewer._on_release(_event(viewer, "xy", 730.0, 180.0, button=1))
    mask = state.current_mask()
    assert mask[0, 175, 725] and mask[0, 150, 700] and not mask[0, 175, 745]


def test_a_volume_of_another_size_starts_unzoomed(viewer, qapp):
    _scroll(viewer, "xy", 600.0, 100.0)
    assert viewer.fit_button.isEnabled()
    small = np.zeros((10, 20, 30), np.float32)
    viewer._state.set_volume_arrays([small, small], ["c", "d"])
    qapp.processEvents()
    viewer.canvas.draw()
    assert _limits(viewer, "xy") == ((-0.5, 29.5), (-0.5, 19.5)) and not viewer.fit_button.isEnabled()
    _scroll(viewer, "xy", 10.0, 10.0)
    viewer.fit_button.click()
    viewer.canvas.draw()
    assert _limits(viewer, "xy") == ((-0.5, 29.5), (-0.5, 19.5))
