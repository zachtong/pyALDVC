"""The automatic-mask window: its own slices, four steps, the learn button, and a size the screen holds."""

from __future__ import annotations

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from al_dvc.mask.painted import KEEP, LEAVE_OUT, Stroke  # noqa: E402
from al_dvc.mask.phantoms import sphere, two_textures  # noqa: E402

SHAPE = (48, 96, 96)
REGION = sphere(SHAPE, (48.0, 48.0, 24.0), 20.0)
LEAVE = Stroke("xy", 24, ((38.0, 48.0), (58.0, 48.0)), 4.0, LEAVE_OUT)
KEEP_A = Stroke("xy", 24, ((5.0, 8.0), (25.0, 8.0)), 4.0, KEEP)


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
    vol = two_textures(SHAPE, REGION, seed=2)
    w.state.set_volume_arrays([vol, vol.copy()], ["ref.tif", "def.tif"])
    qapp.processEvents()
    dialog = w.viewer.mask_tools.open_finder()
    qapp.processEvents()
    yield w, dialog
    finder = w.state.finder
    finder.cancel()
    _wait(lambda: not finder.thread_running())
    dialog.close()
    w.state.dirty = False
    w.close()


def _wait(done, timeout=120.0):
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    while not done() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()
    assert done(), "timed out"


def _settle(finder):
    _wait(lambda: not finder.running() and not finder.restart_pending())


def test_the_window_has_its_own_slices_and_fits_the_screen(window):
    w, dialog = window
    assert dialog.view is not w.viewer and dialog.view.mask_tools is None  # no drawing tools in it
    assert not dialog.view._controls_row.isVisibleTo(dialog.view)
    area = dialog.screen().availableGeometry()
    assert dialog.width() <= area.width() and dialog.height() <= area.height()
    assert dialog._btn_apply.isVisibleTo(dialog)  # pinned under the steps, never scrolled away
    assert "frame 0" in dialog.windowTitle() and "frame 0" in dialog._btn_apply.text()


def test_the_window_names_the_frame_its_result_goes_to(window):
    w, dialog = window
    w.state.set_current_frame(1)
    assert "frame 1" in dialog.windowTitle() and "frame 1" in dialog._btn_apply.text()
    assert dialog.view._frame_index() == 1  # the slices show the frame on screen, whatever the background


def test_the_guide_line_follows_the_state(window):
    w, dialog = window
    finder = w.state.finder
    first = dialog.guide.text()
    assert "Find regions" in first and "crack" in first
    finder.set_tool("leave")
    assert "Painting" in dialog.guide.text() and dialog.teach.expanded  # a brush opens step 3
    assert dialog.paint_buttons["leave"].isChecked() and dialog._paint_off.isEnabled()
    finder.set_tool(None)
    assert dialog.guide.text() == first and not dialog._paint_off.isEnabled()


def test_strokes_wait_for_the_learn_button(window):
    w, dialog = window
    finder = w.state.finder
    assert not dialog.auto_learn.isChecked() and not finder.auto_learn  # learning is asked for, by default
    assert not dialog.learn_button.isEnabled()
    finder.add_stroke(LEAVE)
    finder.add_stroke(KEEP_A)
    assert not finder.running()
    assert dialog.learn_button.isEnabled() and "2" in dialog.learn_button.text()
    assert "not learnt" in dialog.guide.text()
    dialog.learn_button.click()
    _settle(finder)
    assert not dialog.learn_button.isEnabled() and "Learnt from 2" in dialog.learn_button.text()
    cand = finder.visible()
    assert cand is not None and cand.strokes == (LEAVE, KEEP_A) and cand.regions
    found = cand.labels == cand.regions[0].label
    assert np.count_nonzero(found & REGION) / max(1, np.count_nonzero(found)) > 0.9


def test_learning_after_every_stroke_can_be_turned_on(window):
    w, dialog = window
    finder = w.state.finder
    finder.add_stroke(LEAVE)
    dialog.auto_learn.setChecked(True)  # turning it on learns the strokes already painted
    assert finder.auto_learn and finder.running()
    _settle(finder)
    finder.add_stroke(KEEP_A)
    assert finder.running()
    _settle(finder)
    assert finder.visible().strokes == (LEAVE, KEEP_A)


def test_apply_then_copy_to_all_frames(window):
    w, dialog = window
    finder = w.state.finder
    finder.add_stroke(LEAVE)
    finder.add_stroke(KEEP_A)
    dialog.learn_button.click()
    _settle(finder)
    assert not dialog.copy_all.isVisibleTo(dialog)  # nothing applied yet
    cand = finder.visible()
    found = np.isin(cand.labels, list(cand.excluded))
    dialog._btn_apply.click()
    mask = w.state.current_mask()
    assert mask is not None and np.array_equal(mask, ~found)  # exactly the regions marked red leave the ROI
    assert dialog.copy_all.isVisibleTo(dialog)
    dialog.copy_all.click()
    other = w.state.volumes[1].load_mask()
    assert other is not None and np.array_equal(other, mask)


def test_roi_section_entries(window):
    w, _dialog = window
    tools = w.viewer.mask_tools
    assert tools._btn["auto"].text() == "Find untrackable regions..."
    assert tools._btn["load"].isEnabled() and tools._btn["save"].text() == "Save mask..."
    assert not hasattr(w.volume_panel, "_btn_mask")  # loading a mask moved here from the volume list
