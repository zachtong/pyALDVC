"""The automatic-mask tool: candidates proposed by the texture search, chosen by clicking, applied as one
replayable operation of the mask history."""

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
pytest.importorskip("PySide6")

import al_dvc.mask  # noqa: E402
from al_dvc.gui.mask_editor import MaskEditor, MaskOp, texture_op, texture_region, texture_spec  # noqa: E402
from al_dvc.mask import TextureMaskParams, texture_candidates  # noqa: E402
from al_dvc.mask.phantoms import bead_void  # noqa: E402

SHAPE = (64, 112, 112)


def _inside(region, void) -> float:
    """Share of ``region`` that lies in the void. How well the search outlines a void is the business of
    tests/test_texture_mask.py; here it only has to be the void that the window handles."""
    return float(np.count_nonzero(region & void)) / max(1, int(np.count_nonzero(region)))


@pytest.fixture(scope="module")
def qapp():
    from al_dvc.gui.app import create_application

    return create_application(["pytest"])


@pytest.fixture(scope="module")
def phantom():
    """Sparse beads with a spherical void, and the void."""
    volume, void = bead_void(SHAPE, radius=26.0, spacing=6.0, seed=2)
    return volume, void


@pytest.fixture(scope="module")
def found(phantom):
    return texture_candidates(phantom[0])


@pytest.fixture()
def window(qapp, phantom):
    from al_dvc.gui.app import MainWindow

    w = MainWindow()
    w.show()
    w.state.set_volume_arrays([phantom[0], phantom[0].copy()], ["ref", "def"])
    qapp.processEvents()
    yield w
    w.state.finder.cancel()
    _wait(lambda: not w.state.finder.thread_running())
    w.close()


def _wait(done, timeout=120.0):
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    while not done() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()
    assert done(), "timed out"


def _search(window, params=None):
    finder = window.state.finder
    assert finder.start(params) is not None
    _wait(lambda: not finder.running())
    return finder


def _click(viewer, plane, h, v, button=1):
    ax = viewer.axes[("xy", "xz", "yz").index(plane)]
    viewer._on_press(SimpleNamespace(inaxes=ax, xdata=float(h), ydata=float(v), button=button, dblclick=False, x=0, y=0))


# ---------------------------------------------------------------------------- the operation
def test_texture_op_is_canonical_hashable_and_round_trips(found):
    params = found.params.as_dict()
    a = texture_op(params, (1, 1, 1), [(5, 6, 7), (1, 2, 3)])
    b = texture_op(dict(reversed(list(params.items()))), (1.0, 1.0, 1.0), [(1, 2, 3), (5, 6, 7)])
    assert a == b and hash(a) == hash(b) and a.mode == "cut"
    spec = texture_spec(a)
    assert spec["seeds"] == [[1, 2, 3], [5, 6, 7]] and spec["voxel_size"] == [1.0, 1.0, 1.0]
    again = MaskOp.from_dict(a.to_dict())
    assert again == a and isinstance(a.to_dict()["texture"], dict)
    assert "texture" not in MaskOp("invert").to_dict()
    for bad in ({"mode": "add"}, {"texture": None}, {"texture": "{not json"}, {"texture": {"voxel_size": [1, 0, 1]}}):
        with pytest.raises(ValueError):
            MaskOp("texture", **{"mode": "cut", "texture": a.texture, **bad})
    with pytest.raises(ValueError):
        MaskOp("rectangle", points=((0, 0), (1, 1)), texture=a.texture)


def test_a_replay_finds_the_regions_under_the_seeds_again(phantom, found):
    volume, void = phantom
    assert found.regions, "the phantom's void must be found"
    region = found.regions[0]
    op = texture_op(found.params.as_dict(), (1.0, 1.0, 1.0), [region.seed], mode="replace")
    excluded = texture_region(volume, op)
    np.testing.assert_array_equal(excluded, found.labels == region.label)
    assert _inside(excluded, void) > 0.9 and excluded[tuple(s // 2 for s in SHAPE)]
    # an editor without the cached region computes it from the intensities: the same mask
    editor = MaskEditor(SHAPE, volume=volume)
    editor.apply(op)
    np.testing.assert_array_equal(editor.mask, ~excluded)
    cut = MaskEditor(SHAPE, base="full", volume=volume)
    cut.apply(MaskOp("rectangle", points=((0, 0), (60, 111)), mode="replace"))
    before = cut.mask.copy()
    cut.apply(texture_op(found.params.as_dict(), (1.0, 1.0, 1.0), [region.seed]))
    np.testing.assert_array_equal(cut.mask, before & ~excluded)
    assert cut.undo() and np.array_equal(cut.mask, before) and cut.redo()
    with pytest.raises(ValueError, match="intensities"):
        MaskEditor(SHAPE).apply(op)
    # a seed that lies in the material excludes nothing
    nowhere = texture_op(found.params.as_dict(), (1.0, 1.0, 1.0), [(0, 0, 0)], mode="replace")
    assert not texture_region(volume, nowhere).any() or found.labels[0, 0, 0] != 0


def test_the_editor_keeps_several_computed_regions_for_replays(phantom, found, monkeypatch):
    from al_dvc.gui import mask_editor

    volume, _void = phantom
    editor = MaskEditor(SHAPE, base="full", volume=volume)
    threshold = MaskOp("threshold", mode="replace", keep_largest=False, fill_holes=False)
    editor.apply_computed(threshold, np.ones(SHAPE, bool))
    op = texture_op(found.params.as_dict(), (1.0, 1.0, 1.0), [found.regions[0].seed])
    editor.apply_computed(op, found.labels == found.regions[0].label)
    editor.apply(MaskOp("invert"))

    def boom(*_a, **_k):
        raise AssertionError("a replay recomputed a region that was cached")

    monkeypatch.setattr(mask_editor, "texture_region", boom)
    monkeypatch.setattr(mask_editor, "threshold_region", boom)
    assert editor.undo() and editor.undo() and editor.redo()  # replays through both computed operations


# ---------------------------------------------------------------------------- the finder
def test_search_proposes_and_a_click_toggles(window, phantom):
    volume, void = phantom
    state, viewer = window.state, window.viewer
    finder = _search(window)
    cand = finder.visible()
    assert cand is not None and cand.regions and cand.excluded == {r.label for r in cand.regions if r.suggested}
    big = cand.regions[0]
    assert _inside(cand.labels == big.label, void) > 0.9 and big.label in cand.excluded
    assert state.current_mask() is None  # proposing changes nothing

    z, y, x = big.seed
    state.set_slice("z", z)
    viewer.mask_tools.set_tool("rectangle")
    _click(viewer, "xy", x, y)  # on the region: it is kept now, and no rectangle was started
    assert big.label not in cand.excluded and viewer._gesture is None
    _click(viewer, "xy", x, y)
    assert big.label in cand.excluded
    _click(viewer, "xy", x, y, button=3)  # another button does nothing
    assert big.label in cand.excluded
    material = np.argwhere(cand.labels[z] == 0)[0]
    _click(viewer, "xy", material[1], material[0])  # beside the regions: still no drawing while candidates show
    assert viewer._gesture is None and state.mask_editor is None
    viewer.redraw()  # the overlay draws


def test_apply_is_one_undoable_operation(window, phantom):
    volume, void = phantom
    state = window.state
    finder = _search(window)
    cand = finder.visible()
    finder.set_all(False)
    assert not finder.apply() and finder.visible() is not None  # nothing chosen: nothing happens
    big = cand.regions[0]
    finder.set_excluded(big.label, True)
    expected = ~(cand.labels == big.label)
    assert finder.apply()
    assert finder.visible() is None  # the candidates are gone: the slices draw again
    np.testing.assert_array_equal(state.current_mask(), expected)
    editor = state.mask_editor
    assert [op.shape for op in editor.ops] == ["texture"] and editor.ops[0].mode == "replace"
    assert texture_spec(editor.ops[0])["seeds"] == [list(big.seed)]
    assert state.undo_mask() and not state.current_mask().any()  # back to the empty drawing it started from
    assert state.redo_mask()
    np.testing.assert_array_equal(state.current_mask(), expected)
    # on a frame that has a mask the regions are cut out of it
    finder = _search(window)
    state.apply_mask_op(MaskOp("rectangle", points=((0, 0), (60, 111)), mode="replace"))
    base = state.current_mask().copy()
    cand = finder.visible()
    finder.set_all(False)
    finder.set_excluded(cand.regions[0].label, True)
    region = cand.labels == cand.regions[0].label
    assert finder.apply() and state.mask_editor.ops[-1].mode == "cut"
    np.testing.assert_array_equal(state.current_mask(), base & ~region)


def test_candidates_belong_to_their_frame(window):
    state = window.state
    finder = _search(window)
    assert finder.visible() is not None and finder.measured(None)
    state.set_current_frame(1)
    assert finder.visible() is None and finder.candidates is None and not finder.measured(None)
    # a search that ends on another frame is discarded, not shown on the wrong one
    state.set_current_frame(0)
    assert finder.start() is not None
    state.set_current_frame(1)
    _wait(lambda: not finder.running())
    assert finder.candidates is None


def test_sensitivity_is_an_adjustment_not_a_new_read(window, monkeypatch):
    finder = _search(window, TextureMaskParams(sensitivity=0.5))
    assert finder.measured(TextureMaskParams(sensitivity=0.9))
    assert not finder.measured(TextureMaskParams(normalise_slices=True))

    def no_measurement(*_a, **_k):
        raise AssertionError("the texture was measured again for a change of sensitivity")

    monkeypatch.setattr(al_dvc.mask, "texture_field", no_measurement)
    finder = _search(window, TextureMaskParams(sensitivity=0.9))
    assert finder.visible() is not None and finder.visible().result.params.sensitivity == 0.9


def test_cancel_and_failure_leave_the_state_clean(window, monkeypatch):
    from al_dvc.gui import mask_finder

    state, finder = window.state, window.state.finder
    states = []
    finder.search_state.connect(states.append)
    assert finder.start() is not None
    finder.cancel()
    _wait(lambda: not finder.running())
    assert states[0] == "started" and states[-1] in ("cancelled", "finished")

    def broken(self):
        raise RuntimeError("no memory")

    finder.forget()
    monkeypatch.setattr(mask_finder.TextureMaskWorker, "_search", broken)
    states.clear()
    assert finder.start() is not None
    _wait(lambda: not finder.running())
    assert states == ["started", "failed"] and finder.candidates is None
    assert state.current_mask() is None


# ---------------------------------------------------------------------------- the window
def test_the_window_lists_toggles_and_applies(window, phantom):
    from PySide6.QtCore import Qt

    volume, void = phantom
    state, tools = window.state, window.viewer.mask_tools
    tools._btn["auto"].click()
    dialog = tools._finder_dialog
    assert dialog is not None and dialog.isVisible() and not dialog._btn_apply.isEnabled()
    assert dialog.params() == TextureMaskParams(normalise_slices=True)  # the window always evens out the slices
    dialog._btn_find.click()
    assert state.finder.running() and dialog._btn_find.text() == "Cancel"
    _wait(lambda: not state.finder.running())
    cand = state.finder.visible()
    assert dialog.table.rowCount() == len(cand.regions) > 0 and dialog._btn_apply.isEnabled()
    assert dialog.table.item(0, 0).checkState() == Qt.CheckState.Checked
    assert not dialog.scale.isEnabled() and dialog.scale.value() == pytest.approx(cand.result.params.scale, abs=0.01)

    dialog.table.item(0, 0).setCheckState(Qt.CheckState.Unchecked)  # the row's box keeps the region
    assert cand.regions[0].label not in cand.excluded
    state.finder.set_excluded(cand.regions[0].label, True)  # and a click on the slices ticks the box
    assert dialog.table.item(0, 0).checkState() == Qt.CheckState.Checked
    dialog.table.setCurrentCell(0, 2)  # selecting the row moves the slices to the region
    z, y, x = cand.regions[0].seed
    assert (state.slice_index["z"], state.slice_index["y"], state.slice_index["x"]) == (z, y, x)

    dialog.sensitivity.setValue(80)  # the result on screen follows the slider, without a new measurement
    dialog._adjust.stop()
    dialog._on_adjusted()
    assert state.finder.running()
    _wait(lambda: not state.finder.running())
    assert state.finder.visible().result.params.sensitivity == pytest.approx(0.8)

    dialog._btn_none.click()
    assert not dialog._btn_apply.isEnabled()
    dialog._btn_all.click()
    dialog._btn_apply.click()
    mask = state.current_mask()
    assert mask is not None and not mask[tuple(s // 2 for s in SHAPE)] and state.finder.visible() is None
    assert dialog.table.rowCount() == 0

    dialog._btn_find.click()
    _wait(lambda: not state.finder.running())
    assert state.finder.visible() is not None
    dialog.close()  # closing gives the slices back to the drawing tools
    assert state.finder.candidates is None and not state.finder.measured(None)


def test_no_drawing_while_the_threshold_mask_is_computed(window):
    state, viewer = window.state, window.viewer
    viewer.mask_tools.set_tool("rectangle")
    assert state.start_auto_mask() is not None
    _click(viewer, "xy", 10, 10)
    assert viewer._gesture is None
    _wait(lambda: not state.auto_mask_running())
    _click(viewer, "xy", 10, 10)
    assert viewer._gesture is not None
    viewer._cancel_gesture()


# ---------------------------------------------------------------------------- every candidate at once
def test_label_projection_shows_the_first_label_along_z():
    from al_dvc.gui.mask_finder import label_projection

    labels = np.zeros((4, 3, 5), np.uint8)
    labels[2, 1, 1] = 2
    labels[3, 1, 1] = 1  # behind label 2
    labels[1:, 2, 4] = 3
    seen = label_projection(labels)
    assert seen.dtype == labels.dtype and seen.shape == (3, 5)
    assert seen[1, 1] == 2 and seen[2, 4] == 3 and np.count_nonzero(seen) == 2


def test_overview_image_colours_the_classes_and_decimates():
    from al_dvc.gui.dialogs.mask_finder_dialog import OVERVIEW_PIXELS, overview_image
    from al_dvc.gui.mask_finder import EXCLUDED, KEPT

    projection = np.zeros((40, 60), np.uint8)
    projection[5:15, 10:20] = 1
    projection[25:35, 40:50] = 2
    classes = np.array([0, EXCLUDED, KEPT], np.uint8)
    rgb, stride = overview_image(projection, np.linspace(0, 1, 12, dtype=np.float32).reshape(3, 4), classes)
    assert stride == 1 and rgb.shape == (40, 60, 3) and rgb.dtype == np.uint8
    red, amber, grey = rgb[::-1][10, 15], rgb[::-1][30, 45], rgb[::-1][20, 30]  # the picture has y upwards
    assert red[0] > 180 and red[1] < 120 and amber[0] > 180 and amber[1] > 120 and amber[2] < 120
    assert grey[0] == grey[1] == grey[2]
    big = np.zeros((10, 4 * OVERVIEW_PIXELS), np.uint8)
    rgb, stride = overview_image(big, None, classes)
    assert stride == 4 and rgb.shape[1] == OVERVIEW_PIXELS


def test_the_overview_shows_every_region_and_a_click_goes_to_it(window):
    state, tools = window.state, window.viewer.mask_tools
    dialog = tools.open_finder()
    assert not dialog._overview.isVisibleTo(dialog)
    dialog._btn_find.click()
    _wait(lambda: not state.finder.running())
    cand = state.finder.visible()
    assert cand.projection is not None and cand.projection.shape == SHAPE[1:] and cand.background is not None
    assert dialog._overview.isVisibleTo(dialog) and not dialog._overview.pixmap().isNull()
    region = cand.regions[0]
    z, y, x = region.seed
    assert cand.projection[y, x] == region.label
    state.set_slice("z", 0)
    dialog.table.setCurrentCell(-1, -1)
    dialog._on_overview_clicked((x + 0.5) / SHAPE[2], 1.0 - (y + 0.5) / SHAPE[1])
    assert dialog.table.currentRow() == 0 and state.slice_index["z"] == z
    dialog._on_overview_clicked(0.001, 0.001)  # beside every region: nothing moves
    assert state.slice_index["z"] == z
    dialog.close()
