"""Reader options per frame: which channel or time point of its file a frame is, through the window,
a run, a session and a batch."""

import os

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
tifffile = pytest.importorskip("tifffile")

from al_dvc.gui.app_state import AppState, VolumeEntry, selection_suffix  # noqa: E402
from al_dvc.io.volume_io import clean_load_options  # noqa: E402
from al_dvc.synthetic import affine_displacement, generate_speckle_volume, warp_volume_lagrangian  # noqa: E402

SHAPE = (40, 44, 48)


@pytest.fixture(scope="module")
def qapp():
    from al_dvc.gui.app import create_application

    return create_application(["pytest"])


@pytest.fixture(scope="module")
def pair():
    centre = tuple((s - 1) / 2 for s in SHAPE[::-1])
    ref = generate_speckle_volume(SHAPE, sigma=2.0, seed=3)
    dfm = warp_volume_lagrangian(ref, affine_displacement(np.zeros((3, 3)), (0.6, -0.4, 0.3), centre))
    return ref.astype(np.float32), dfm.astype(np.float32)


@pytest.fixture()
def series(tmp_path, pair):
    """One ImageJ hyperstack, two time points and two channels: the speckle is channel 2, channel 1 is noise."""
    ref, dfm = pair
    noise = np.random.default_rng(0).random((2, *SHAPE)).astype(np.float32)
    stack = np.stack([np.stack([noise[0], ref], axis=1), np.stack([noise[1], dfm], axis=1)])  # (T, Z, C, Y, X)
    p = tmp_path / "series.tif"
    tifffile.imwrite(str(p), stack, imagej=True, metadata={"axes": "TZCYX"})
    return p


def test_options_are_checked_and_shown():
    assert clean_load_options(
        {"channel": 1, "time": 0, "scene": 2, "axes": " zcyx ", "mat_key": "vol", "matlab_order": True}
    ) == {
        "channel": 1,
        "time": 0,
        "scene": 2,
        "axes": "ZCYX",
        "mat_key": "vol",
        "matlab_order": True,
    }
    # whatever a hand-edited or newer file holds cannot make a frame unreadable
    bad = {"channel": "1", "time": -1, "scene": True, "axes": 7, "matlab_order": "yes", "dtype": "float32", "x": 1}
    assert clean_load_options(bad) == {}
    assert clean_load_options(None) == {} and clean_load_options([1, 2]) == {}
    assert clean_load_options({"channel": -1}) == {"channel": -1}  # the luminance of a colour image
    assert selection_suffix({}) == "" and selection_suffix({"mat_key": "vol"}) == ""
    assert selection_suffix({"channel": 1, "time": 4}) == " [C2 T5]"
    assert selection_suffix({"scene": 0, "channel": -1}) == " [S1 luminance]"
    entry = VolumeEntry(path="/data/scan.tif", options={"channel": 1})
    assert entry.name == "scan.tif [C2]"
    assert VolumeEntry(path="/data/scan.tif", options={"channel": 1}, label="after").name == "after"


def test_a_frame_reads_its_channel_and_time_point(qapp, series, pair):
    ref, dfm = pair
    state = AppState()
    state.add_volume_paths([str(series)] * 2, options=[{"channel": 1, "time": 0}, {"channel": 1, "time": 1}])
    assert state.wait_for_shapes()
    assert [v.name for v in state.volumes] == ["series.tif [C2 T1]", "series.tif [C2 T2]"]
    assert [v.shape for v in state.volumes] == [SHAPE, SHAPE]  # read from the header, with the options
    assert np.array_equal(state.volume_array(0), ref) and np.array_equal(state.volume_array(1), dfm)
    with pytest.raises(ValueError, match="option sets"):
        state.add_volume_paths([str(series)], options=[{}, {}])
    state.add_volume_paths([str(series)], options={"time": 9, "nonsense": 1})  # checked: only what the reader takes
    assert state.volumes[-1].options == {"time": 9}


def test_a_run_streams_the_chosen_channel(qapp, series, tmp_path):
    from al_dvc.gui.app import MainWindow

    window = MainWindow()
    state = window.state
    state.add_volume_paths([str(series)] * 2, options=[{"channel": 1, "time": 0}, {"channel": 1, "time": 1}])
    assert state.wait_for_shapes()
    state.set_params(winsize=16, winstepsize=8, search_radius=4, admm_max_iter=1, verbose=False)
    state.set_output_dir(tmp_path / "out")
    state.write_checkpoints = False
    window.run_panel.start()
    assert window.run_panel.wait(300_000)
    qapp.processEvents()
    res = state.results
    assert res is not None
    u = np.nanmedian(res.result_disp[0].U, axis=0)
    assert np.allclose(u, (0.6, -0.4, 0.3), atol=0.05)  # the speckle channel, not the noise in channel 1
    window.close()


def test_a_session_keeps_the_options(qapp, series, tmp_path, pair):
    from al_dvc.gui.batch import session_provider
    from al_dvc.gui.session import apply_session, load_session, save_session
    from al_dvc.io.session_bundle import read_session_document

    ref, dfm = pair
    state = AppState()
    options = [{"channel": 1, "time": 0}, {"channel": 1, "time": 1}]
    state.add_volume_paths([str(series)] * 2, options=options)
    assert state.wait_for_shapes()
    path = save_session(state, tmp_path / "s.aldvc")
    assert [v["options"] for v in read_session_document(path)["volumes"]] == options
    data = load_session(path)
    assert [v["options"] for v in data.volumes] == options
    again = AppState()
    apply_session(data, again)
    assert [v.options for v in again.volumes] == options
    assert np.array_equal(again.volume_array(1), dfm)
    prov = session_provider(data)  # a batch run reads the same frames
    assert prov.shape == SHAPE
    assert np.corrcoef(prov.get_normalized(1).ravel(), dfm.ravel())[0, 1] > 0.999
    assert np.corrcoef(prov.get_normalized(0).ravel(), ref.ravel())[0, 1] > 0.999
