"""Teaching the mask by painting, in the window: strokes on the slices, the search they start, what is
cached between strokes, erasing, applying, and the paint controls of the automatic-mask window.

The phantom is two textures of the same energy: the texture search alone finds nothing in it, so every
region seen here was learnt from the strokes.
"""

import os
import time
from types import SimpleNamespace

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
pytest.importorskip("PySide6")

import al_dvc.mask.painted as painted_module  # noqa: E402
from al_dvc.gui.mask_editor import texture_spec  # noqa: E402
from al_dvc.mask import TextureMaskParams  # noqa: E402
from al_dvc.mask.painted import KEEP, LEAVE_OUT, Stroke  # noqa: E402
from al_dvc.mask.phantoms import sphere, two_textures  # noqa: E402

SHAPE = (64, 128, 128)
CENTRE = (64.0, 64.0, 32.0)  # (x, y, z)
RADIUS = 28.0


@pytest.fixture(scope="module")
def qapp():
    from al_dvc.gui.app import create_application

    return create_application(["pytest"])


@pytest.fixture(scope="module")
def phantom():
    region = sphere(SHAPE, CENTRE, RADIUS)
    return two_textures(SHAPE, region, seed=4), region


@pytest.fixture()
def window(qapp, phantom):
    from al_dvc.gui.app import MainWindow

    w = MainWindow()
    w.resize(1400, 900)
    w.show()
    w.state.set_volume_arrays([phantom[0], phantom[0].copy()], ["ref", "def"])
    w.state.finder.auto_learn = True  # these tests follow every stroke; the button is tested on its own
    qapp.processEvents()
    w.viewer.canvas.draw()
    yield w
    finder = w.state.finder
    finder.cancel()
    _wait(lambda: not finder.thread_running())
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


LEAVE = Stroke("xy", 32, ((50.0, 64.0), (78.0, 64.0)), 4.0, LEAVE_OUT)
KEEP_A = Stroke("xy", 32, ((5.0, 10.0), (30.0, 10.0)), 4.0, KEEP)
KEEP_B = Stroke("xy", 32, ((100.0, 115.0), (122.0, 115.0)), 4.0, KEEP)


def _inside(cand, region) -> float:
    found = cand.labels == cand.regions[0].label
    return float(np.count_nonzero(found & region)) / max(1, int(np.count_nonzero(found)))


# ---------------------------------------------------------------------------- the finder
def test_a_stroke_starts_a_painted_search(window, phantom):
    finder = window.state.finder
    _settle(finder)
    finder.start()
    _settle(finder)
    assert finder.visible() is not None and not finder.visible().regions  # the texture search sees nothing
    for stroke in (LEAVE, KEEP_A, KEEP_B):
        finder.add_stroke(stroke)
    _settle(finder)
    cand = finder.visible()
    assert cand is not None and cand.strokes == (LEAVE, KEEP_A, KEEP_B)
    assert cand.regions and cand.regions[0].suggested and _inside(cand, phantom[1]) > 0.9
    assert cand.model is not None and cand.model.leave_out > 0 and cand.model.keep > 0 and cand.model.borrowed is None


def test_strokes_during_a_search_are_learnt_from_once_it_ends(window):
    finder = window.state.finder
    finder.add_stroke(LEAVE)
    assert finder.running()
    finder.add_stroke(KEEP_A)  # arrives while the first search runs: queued, not lost
    finder.add_stroke(KEEP_B)
    assert finder.restart_pending()
    _settle(finder)
    assert finder.visible().strokes == (LEAVE, KEEP_A, KEEP_B)


def test_what_a_stroke_does_not_change_is_not_computed_again(window, monkeypatch):
    finder = window.state.finder
    for stroke in (LEAVE, KEEP_A, KEEP_B):
        finder.add_stroke(stroke)
    _settle(finder)

    def no(*_a, **_k):
        raise AssertionError("computed again")

    monkeypatch.setattr(painted_module, "texture_field", no)  # the texture is not measured again
    monkeypatch.setattr(painted_module, "block_features", no)  # nor the features
    finder.add_stroke(Stroke("xy", 20, ((10.0, 100.0), (20.0, 100.0)), 3.0, KEEP))
    assert finder._worker is not None and finder._worker._volume is None  # and the frame is not handed over to be read
    _settle(finder)
    assert len(finder.visible().strokes) == 4
    monkeypatch.setattr(painted_module, "train_painted", no)  # a new sensitivity: no training either
    finder.start(TextureMaskParams(sensitivity=0.8))
    _settle(finder)
    assert finder.visible().result.params.sensitivity == pytest.approx(0.8) and len(finder.visible().strokes) == 4


def test_erase_undo_and_clear(window):
    finder = window.state.finder
    for stroke in (LEAVE, KEEP_A, KEEP_B):
        finder.add_stroke(stroke)
    _settle(finder)
    assert not finder.erase_at("xy", 33, 64.0, 64.0, 2.0)  # another slice: nothing
    assert not finder.erase_at("xz", 32, 64.0, 64.0, 2.0)  # another plane: nothing
    assert finder.erase_at("xy", 32, 64.0, 66.0, 1.0)  # within the brush of the leave-out stroke
    assert finder.strokes == [KEEP_A, KEEP_B]
    _settle(finder)
    assert finder.undo_stroke() and finder.strokes == [KEEP_A]
    _settle(finder)
    finder.clear_strokes()
    assert finder.strokes == [] and not finder.undo_stroke()
    _settle(finder)
    cand = finder.visible()
    assert cand is not None and cand.strokes == () and not cand.regions  # the texture search again


def test_apply_carries_the_strokes_and_replays(window, phantom):
    from al_dvc.gui.mask_editor import MaskEditor

    state, finder = window.state, window.state.finder
    for stroke in (LEAVE, KEEP_A, KEEP_B):
        finder.add_stroke(stroke)
    _settle(finder)
    cand = finder.visible()
    expected = ~(cand.labels == cand.regions[0].label)
    assert finder.apply()
    np.testing.assert_array_equal(state.current_mask(), expected)
    op = state.mask_editor.ops[-1]
    spec = texture_spec(op)
    assert [Stroke.from_dict(d) for d in spec["strokes"]] == [LEAVE, KEEP_A, KEEP_B]
    replayed = MaskEditor(SHAPE, volume=phantom[0])  # no cached region: computed from the strokes again
    replayed.apply(op)
    np.testing.assert_array_equal(replayed.mask, expected)
    assert finder.strokes == []  # applied: the next painting starts afresh


def test_strokes_belong_to_their_frame(window):
    finder = window.state.finder
    finder.add_stroke(LEAVE)
    _settle(finder)
    window.state.set_current_frame(1)
    assert finder.strokes == [] and finder.visible() is None


# ---------------------------------------------------------------------------- the slices
def _event(viewer, plane, h, v, button=1):
    ax = viewer.axes[("xy", "xz", "yz").index(plane)]
    x, y = ax.transData.transform((float(h), float(v)))
    return SimpleNamespace(inaxes=ax, xdata=float(h), ydata=float(v), x=float(x), y=float(y), button=button, dblclick=False)


def test_painting_on_the_slices(window):
    state, viewer, finder = window.state, window.viewer, window.state.finder
    state.set_slice("z", 32)
    finder.set_tool("leave")
    finder.brush = 5.0
    viewer.mask_tools.set_tool("rectangle")  # painting wins over the drawing tools
    viewer._on_press(_event(viewer, "xy", 50, 64))
    for h in (55, 60, 66, 72):
        viewer._on_motion(_event(viewer, "xy", h, 64))
    viewer._on_release(_event(viewer, "xy", 78, 64))
    assert viewer._gesture is None and state.mask_editor is None
    (stroke,) = finder.strokes
    assert stroke.plane == "xy" and stroke.index == 32 and stroke.label == LEAVE_OUT and stroke.radius == 5.0
    assert stroke.points[0] == (50.0, 64.0) and stroke.points[-1] == (78.0, 64.0) and len(stroke.points) >= 3
    finder.set_tool("keep")
    state.set_slice("y", 20)
    viewer._on_press(_event(viewer, "xz", 10, 30))
    viewer._on_release(_event(viewer, "xz", 40, 30))
    assert finder.strokes[-1].plane == "xz" and finder.strokes[-1].index == 20 and finder.strokes[-1].label == KEEP
    _settle(finder)
    viewer.redraw()
    viewer.canvas.draw()
    assert viewer.stroke_artists("xy") == 1 and viewer.stroke_artists("xz") == 1  # each on its own slice
    state.set_slice("z", 10)
    viewer.canvas.draw()
    assert viewer.stroke_artists("xy") == 0  # another slice: not drawn
    state.set_slice("z", 32)
    finder.set_tool("erase")
    viewer._on_press(_event(viewer, "xy", 64, 64))
    assert [s.label for s in finder.strokes] == [KEEP]
    finder.set_tool(None)
    _settle(finder)


def test_a_click_toggles_candidates_only_when_not_painting(window):
    viewer, finder = window.viewer, window.state.finder
    window.state.set_slice("z", 32)
    for stroke in (LEAVE, KEEP_A, KEEP_B):
        finder.add_stroke(stroke)
    _settle(finder)
    cand = finder.visible()
    label = cand.regions[0].label
    assert label in cand.excluded
    finder.set_tool("keep")
    viewer._on_press(_event(viewer, "xy", 64, 64))
    viewer._on_release(_event(viewer, "xy", 64, 64))
    assert len(finder.strokes) == 4  # painted, not toggled
    _settle(finder)
    finder.set_tool(None)
    cand = finder.visible()
    before = cand.regions[0].label in cand.excluded
    z, y, x = cand.regions[0].seed
    window.state.set_slice("z", z)
    viewer._on_press(_event(viewer, "xy", x, y))
    assert (cand.regions[0].label in cand.excluded) != before


# ---------------------------------------------------------------------------- the window
def test_the_paint_controls(window):
    tools = window.viewer.mask_tools
    dialog = tools.open_finder()
    finder = window.state.finder
    assert not dialog.teach.expanded  # step 3 is folded until it is wanted
    dialog.teach.toggle()
    buttons = dialog.paint_buttons
    assert set(buttons) == {"leave", "keep", "erase"} and not any(b.isChecked() for b in buttons.values())
    buttons["leave"].click()
    assert finder.tool == "leave" and buttons["leave"].isChecked()
    buttons["keep"].click()
    assert finder.tool == "keep" and not buttons["leave"].isChecked()
    buttons["keep"].click()  # the active one again: back to choosing candidates
    assert finder.tool is None
    dialog.brush.setValue(7)
    assert finder.brush == 7.0
    assert not dialog.undo_stroke.isEnabled() and not dialog.clear_strokes.isEnabled()
    finder.add_stroke(LEAVE)
    assert dialog.undo_stroke.isEnabled() and dialog.clear_strokes.isEnabled()
    _settle(finder)
    assert "1" in dialog.paint_status.text()
    assert dialog.paint_status.text() != "" and dialog.borrowed_note.isVisibleTo(dialog)  # no "keep" painted yet
    finder.add_stroke(KEEP_A)
    _settle(finder)
    assert not dialog.borrowed_note.isVisibleTo(dialog)
    dialog.clear_strokes.click()
    _settle(finder)
    assert finder.strokes == [] and dialog.paint_status.text() == ""
    buttons["erase"].click()
    dialog.close()  # closing leaves the painting mode: the slices draw again
    assert finder.tool is None


def test_strokes_wait_for_the_learn_button(window, phantom):
    """By default a stroke is only recorded; the search runs when the user asks for it."""
    finder = window.state.finder
    finder.auto_learn = False
    for stroke in (LEAVE, KEEP_A, KEEP_B):
        finder.add_stroke(stroke)
    assert not finder.running() and finder.unlearned() and finder.visible() is None
    assert finder.learn()
    _settle(finder)
    assert not finder.unlearned() and finder.visible().strokes == (LEAVE, KEEP_A, KEEP_B)
    assert _inside(finder.visible(), phantom[1]) > 0.9
    finder.undo_stroke()
    assert finder.unlearned() and not finder.running()  # the last result stays until learnt again
