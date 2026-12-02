"""Import of files that hold several volumes: the plan (which frames a file gives), the dialog, and the
volume panel's flow around it."""

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if os.name == "nt":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
pytest.importorskip("PySide6")
tifffile = pytest.importorskip("tifffile")

from al_dvc.gui.import_plan import ImportChoice, default_choice, file_voxel_size, frame_options  # noqa: E402
from al_dvc.io.layout import LUMINANCE, VolumeLayout  # noqa: E402
from al_dvc.io.volume_io import inspect_volume, load_volume  # noqa: E402

NT, NZ, NC, NY, NX = 3, 5, 2, 12, 14


@pytest.fixture(scope="module")
def qapp():
    from al_dvc.gui.app import create_application

    return create_application(["pytest"])


def _hyperstack(path, nt=NT, seed=0):
    """An ImageJ hyperstack (T, Z, C, Y, X) with a calibration; every voxel says which (t, c) it is of."""
    data = np.zeros((nt, NZ, NC, NY, NX), np.uint16)
    for t in range(nt):
        for c in range(NC):
            data[t, :, c] = 100 * (t + 1) + 10 * (c + 1) + seed
    data[..., 3, 4] += 7  # something to see in a slice
    tifffile.imwrite(
        str(path), data, imagej=True, resolution=(1 / 0.5, 1 / 0.5), metadata={"axes": "TZCYX", "spacing": 2.0, "unit": "um"}
    )
    return data


def _wait_preview(dialog, timeout=10.0):
    from PySide6.QtWidgets import QApplication

    deadline = time.monotonic() + timeout
    while dialog.preview_pending() and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.005)
    QApplication.processEvents()
    assert not dialog.preview_pending(), "the preview never arrived"


# ---------------------------------------------------------------------------- the plan (no Qt)
def test_a_plain_stack_gets_no_options():
    layout = VolumeLayout("ZYX", (5, 6, 7))
    assert not layout.needs_choice
    assert frame_options(layout, default_choice(layout)) == [{}]
    assert frame_options(layout, ImportChoice(channel=1, time=3, scene=2, all_times=True)) == [{}]


def test_time_series_becomes_one_frame_per_time_point_in_order():
    layout = VolumeLayout("TZCYX", (4, 5, 2, 6, 7))
    choice = default_choice(layout)
    assert choice.all_times and choice.channel == 0 and choice.axes is None
    assert frame_options(layout, choice) == [{"channel": 0, "time": t} for t in range(4)]
    one = ImportChoice(channel=1, time=2)
    assert frame_options(layout, one) == [{"channel": 1, "time": 2}]


def test_scene_axes_and_colour_in_the_options():
    guessed = VolumeLayout("ZYXC", (5, 6, 7, 2), guessed=True)
    assert default_choice(guessed).axes == "ZYXC"  # a guess the user accepted is stored: a later guess rule cannot change it
    assert frame_options(guessed, default_choice(guessed)) == [{"axes": "ZYXC", "channel": 0}]
    colour = VolumeLayout("ZYXS", (5, 6, 7, 3))
    assert default_choice(colour).channel == LUMINANCE
    assert frame_options(colour, default_choice(colour)) == [{"channel": LUMINANCE}]
    scenes = VolumeLayout("ZYX", (5, 6, 7), scenes=("a", "b"), scene=1)
    assert frame_options(scenes, default_choice(scenes)) == [{"scene": 1}]


@pytest.mark.parametrize(
    "size, unit, expected",
    [
        ((0.5, 0.5, 2.0), "um", ((0.5, 0.5, 2.0), "um")),
        ((0.5, 0.5, None), "um", None),  # no slice spacing: half a calibration is not copied
        ((0.5, 0.5, 2.0), "", None),  # no unit
        ((0.5, 0.0, 2.0), "um", None),
        ((0.5, float("nan"), 2.0), "um", None),
        (None, "um", None),
    ],
)
def test_only_a_complete_calibration_is_offered(size, unit, expected):
    layout = VolumeLayout("ZYX", (5, 6, 7), voxel_size=size, unit=unit)
    assert file_voxel_size(layout) == expected
    assert default_choice(layout).use_voxel_size == (expected is not None)


# ---------------------------------------------------------------------------- the dialog
def test_dialog_proposes_and_previews_the_choice(qapp, tmp_path):
    from al_dvc.gui.dialogs.import_dialog import ImportDialog

    path = tmp_path / "series.tif"
    data = _hyperstack(path)
    layout = inspect_volume(path)
    assert layout.needs_choice and layout.axes == "TZCYX"
    dialog = ImportDialog(str(path), layout, remaining=0)
    choice = dialog.choice()
    assert choice == ImportChoice(channel=0, time=0, all_times=True, use_voxel_size=True, apply_to_all=False)
    assert not dialog._apply_all.isVisibleTo(dialog) and dialog._btn_add.isEnabled()
    _wait_preview(dialog)
    np.testing.assert_array_equal(dialog._volume, data[0, :, 0])  # first time point, first channel

    dialog._channel.setCurrentIndex(1)
    dialog._one_time.setChecked(True)
    dialog._time.setValue(3)
    assert dialog.choice() == ImportChoice(channel=1, time=2, all_times=False, use_voxel_size=True, apply_to_all=False)
    assert dialog.preview_options() == {"channel": 1, "time": 2}
    _wait_preview(dialog)
    np.testing.assert_array_equal(dialog._volume, data[2, :, 1])
    assert frame_options(dialog.layout_chosen, dialog.choice()) == [{"channel": 1, "time": 2}]
    dialog.reject()


def test_dialog_axes_can_be_corrected_and_a_wrong_entry_blocks_the_import(qapp, tmp_path):
    from al_dvc.gui.dialogs.import_dialog import ImportDialog

    path = tmp_path / "unnamed.npy"
    data = np.arange(NZ * NY * NX * 2, dtype=np.uint16).reshape(NZ, NY, NX, 2)
    np.save(path, data)
    layout = inspect_volume(path)
    assert layout.guessed and layout.axes == "ZYXC"
    dialog = ImportDialog(str(path), layout, remaining=2)
    assert dialog.choice().axes == "ZYXC" and dialog.choice().apply_to_all
    assert dialog._apply_all.isVisibleTo(dialog)

    dialog._axes.setText("ZYX")  # one letter short
    dialog._on_axes_edited()
    assert not dialog._btn_add.isEnabled() and dialog._error.text()
    dialog._axes.setText("zyxt")  # the last axis is time, typed in lower case
    dialog._on_axes_edited()
    assert dialog._btn_add.isEnabled() and not dialog._error.text()
    choice = dialog.choice()
    assert choice.axes == "ZYXT" and choice.all_times and choice.channel is None
    frames = frame_options(dialog.layout_chosen, choice)
    assert frames == [{"axes": "ZYXT", "time": 0}, {"axes": "ZYXT", "time": 1}]
    np.testing.assert_array_equal(load_volume(path, **frames[1]), data[..., 1])
    dialog._on_axes_reset()
    assert dialog.choice().axes == "ZYXC"
    dialog.reject()


def test_a_z_stack_saved_as_a_time_series_is_one_click_away(qapp, tmp_path):
    from al_dvc.gui.dialogs.import_dialog import ImportDialog

    path = tmp_path / "wrong.tif"
    data = (np.arange(6 * NY * NX) % 251).astype(np.uint8).reshape(6, NY, NX)
    tifffile.imwrite(str(path), data, imagej=True, metadata={"axes": "TYX"})
    layout = inspect_volume(path)
    assert layout.axes == "TYX" and layout.n_times == 6 and layout.volume_shape == (1, NY, NX)
    dialog = ImportDialog(str(path), layout)
    assert dialog._time_as_z.isVisibleTo(dialog)
    dialog._on_time_as_z()
    assert dialog.layout_chosen.volume_shape == (6, NY, NX) and not dialog._time_as_z.isVisibleTo(dialog)
    choice = dialog.choice()
    assert choice.axes == "ZYX" and not choice.all_times
    (options,) = frame_options(dialog.layout_chosen, choice)
    np.testing.assert_array_equal(load_volume(path, **options), data)
    _wait_preview(dialog)
    dialog.reject()


def test_a_preview_that_fails_says_so_and_does_not_break_the_dialog(qapp, tmp_path, monkeypatch):
    from al_dvc.gui.dialogs import import_dialog
    from al_dvc.io import volume_io

    path = tmp_path / "series.tif"
    _hyperstack(path)

    def broken(*_a, **_k):
        raise OSError("disk went away")

    monkeypatch.setattr(volume_io, "load_volume", broken)
    dialog = import_dialog.ImportDialog(str(path), inspect_volume(path))
    _wait_preview(dialog)
    assert "disk went away" in dialog._image.text() and dialog._btn_add.isEnabled()
    dialog.reject()


def test_a_large_volume_is_previewed_on_request_only(qapp, tmp_path, monkeypatch):
    from al_dvc.gui.dialogs import import_dialog

    path = tmp_path / "series.tif"
    _hyperstack(path)
    monkeypatch.setattr(import_dialog, "PREVIEW_MAX_BYTES", 16)
    dialog = import_dialog.ImportDialog(str(path), inspect_volume(path))
    dialog._start_preview()
    assert not dialog.preview_pending() and dialog._volume is None and dialog._load_preview.isVisibleTo(dialog)
    dialog._load_preview.click()
    _wait_preview(dialog)
    assert dialog._volume is not None and not dialog._load_preview.isVisibleTo(dialog)
    dialog.reject()


# ---------------------------------------------------------------------------- the panel's flow
@pytest.fixture()
def window(qapp):
    from al_dvc.gui.app import MainWindow

    w = MainWindow()
    yield w
    w.state.wait_for_shapes()
    w.close()


def test_one_file_becomes_the_whole_sequence(window, tmp_path):
    path = tmp_path / "series.tif"
    data = _hyperstack(path)
    panel, state = window.volume_panel, window.state
    asked = []

    def chooser(p, layout, remaining):
        asked.append((os.path.basename(p), layout.axes, remaining))
        return ImportChoice(channel=1, all_times=True, use_voxel_size=True), layout

    panel.import_chooser = chooser
    assert panel.import_files([str(path)]) == NT
    assert asked == [("series.tif", "TZCYX", 0)]
    assert [v.name for v in state.volumes] == [f"series.tif [C2 T{t + 1}]" for t in range(NT)]
    assert [panel._list.item(r, 2).text() for r in range(NT)] == [v.name for v in state.volumes]
    assert state.wait_for_shapes()
    assert all(v.shape == (NZ, NY, NX) for v in state.volumes)
    np.testing.assert_array_equal(state.volume_array(2), data[2, :, 1])
    assert tuple(state.para.voxel_size) == (0.5, 0.5, 2.0) and state.para.units == "um"


def test_cancelling_changes_nothing_not_even_a_sequence_to_be_replaced(window, tmp_path):
    from al_dvc.io.volume_io import save_volume

    panel, state = window.volume_panel, window.state
    for n in ("a.npy", "b.npy"):
        save_volume(tmp_path / n, np.zeros((NZ, NY, NX), np.float32))
    calls = []
    panel.import_chooser = lambda *a: calls.append(a) or None
    assert panel.import_files([str(tmp_path / "a.npy"), str(tmp_path / "b.npy")]) == 2
    assert calls == []  # plain stacks: nobody is asked
    path = tmp_path / "series.tif"
    _hyperstack(path)
    assert panel.import_files([str(path)], replace=True) == 0
    assert len(calls) == 1 and [v.name for v in state.volumes] == ["a.npy", "b.npy"]
    assert tuple(state.para.voxel_size) == (1.0, 1.0, 1.0)


def test_the_other_files_take_the_choice_and_their_own_time_points(window, tmp_path):
    panel, state = window.volume_panel, window.state
    _hyperstack(tmp_path / "s1.tif", nt=2)
    _hyperstack(tmp_path / "s2.tif", nt=3)
    asked = []

    def chooser(p, layout, remaining):
        asked.append((os.path.basename(p), remaining))
        return ImportChoice(channel=1, all_times=True, apply_to_all=True), layout

    panel.import_chooser = chooser
    assert panel.import_files([str(tmp_path / "s2.tif"), str(tmp_path / "s1.tif")]) == 5
    assert asked == [("s1.tif", 1)]  # sorted first, asked once
    assert [v.name for v in state.volumes] == [
        "s1.tif [C2 T1]",
        "s1.tif [C2 T2]",
        "s2.tif [C2 T1]",
        "s2.tif [C2 T2]",
        "s2.tif [C2 T3]",
    ]


def test_each_file_is_asked_about_when_the_choice_is_not_shared(window, tmp_path):
    panel, state = window.volume_panel, window.state
    _hyperstack(tmp_path / "s1.tif", nt=2)
    _hyperstack(tmp_path / "s2.tif", nt=2)
    answers = iter([ImportChoice(channel=0, time=1, apply_to_all=False), ImportChoice(channel=1, time=0, apply_to_all=False)])
    panel.import_chooser = lambda p, layout, remaining: (next(answers), layout)
    assert panel.import_files([str(tmp_path / "s1.tif"), str(tmp_path / "s2.tif")]) == 2
    assert [v.options for v in state.volumes] == [{"channel": 0, "time": 1}, {"channel": 1, "time": 0}]


def test_without_a_display_the_defaults_are_taken_and_nobody_is_asked(window, tmp_path):
    path = tmp_path / "series.tif"
    data = _hyperstack(path)
    panel, state = window.volume_panel, window.state
    assert panel.import_chooser is None
    assert panel.import_files([str(path)]) == 1
    assert state.volumes[0].options == {} and state.volumes[0].name == "series.tif"
    np.testing.assert_array_equal(state.volume_array(0), data[0, :, 0])


def test_time_points_stay_in_time_order_under_either_name_ordering(qapp):
    from al_dvc.gui.app_state import AppState

    state = AppState()
    order = [9, 1, 10, 0, 2]
    state.add_volume_paths(["b.tif"] * 5 + ["a.tif"], [{"channel": 1, "time": t} for t in order] + [{}])
    for natural in (False, True):
        state.sort_volumes(natural)
        assert [v.name for v in state.volumes] == ["a.tif"] + [f"b.tif [C2 T{t + 1}]" for t in sorted(order)]
    state.wait_for_shapes()


def test_a_matlab_cell_array_opens_as_a_time_series(window, tmp_path):
    """FIDVC's ``vol{1}``, ``vol{2}``: one file, one frame per cell, in MATLAB's (x, y, z) order."""
    from scipy.io import savemat

    cell = np.empty((1, 3), dtype=object)
    for k in range(3):
        cell[0, k] = np.full((NX, NY, NZ), float(k), dtype=np.float32)  # MATLAB order
    path = tmp_path / "fidvc.mat"
    savemat(str(path), {"vol": cell})
    panel, state = window.volume_panel, window.state
    seen = []

    def chooser(p, layout, remaining):
        seen.append((layout.axes, layout.n_times, layout.volume_shape))
        return default_choice(layout), layout

    panel.import_chooser = chooser
    assert panel.import_files([str(path)]) == 3
    assert seen == [("TXYZ", 3, (NZ, NY, NX))]
    assert [v.name for v in state.volumes] == ["fidvc.mat [T1]", "fidvc.mat [T2]", "fidvc.mat [T3]"]
    for k in range(3):
        frame = state.volume_array(k)
        assert frame.shape == (NZ, NY, NX) and float(frame.max()) == float(k)
