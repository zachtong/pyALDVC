"""One volume out of a file that holds several: channels, time points, scenes, in every format."""

import logging

import numpy as np
import pytest

from al_dvc.io import inspect_volume, load_volume, read_volume_shape, volume_io

tifffile = pytest.importorskip("tifffile")
h5py = pytest.importorskip("h5py")


def _stack(shape=(3, 5, 2, 6, 7), seed=0):
    """A ``(T, Z, C, Y, X)`` stack of distinct values."""
    return np.random.default_rng(seed).integers(0, 4000, shape).astype(np.uint16)


def _write_mat73(path, build) -> None:
    """A MATLAB v7.3 file: HDF5 behind a 512-byte header (``build(f)`` fills it)."""
    with h5py.File(str(path), "w", userblock_size=512) as f:
        build(f)
    text = b"MATLAB 7.3 MAT-file, Platform: GLNXA64, Created on: Mon Sep 22 12:00:00 2026 HDF5 schema 1.00 ."
    with open(path, "r+b") as fh:
        fh.write(text.ljust(116, b" ") + b"\x00" * 8 + b"\x00\x02" + b"IM")


def test_inspect_tells_what_a_file_holds_without_reading_it(tmp_path, monkeypatch):
    a = _stack()
    p = tmp_path / "hyper.tif"
    tifffile.imwrite(str(p), a, imagej=True, resolution=(2.0, 2.0), metadata={"axes": "TZCYX", "spacing": 3.0, "unit": "micron"})
    monkeypatch.setattr(tifffile.TiffFile, "asarray", lambda *a, **k: pytest.fail("voxels were read"))
    lay = inspect_volume(p)
    assert (lay.axes, lay.n_times, lay.n_channels, lay.volume_shape) == ("TZCYX", 3, 2, (5, 6, 7))
    assert lay.unit == "um" and lay.voxel_size == pytest.approx((0.5, 0.5, 3.0))
    assert lay.needs_choice
    with pytest.raises(FileNotFoundError):
        inspect_volume(tmp_path / "missing.tif")
    (tmp_path / "x.raw").write_bytes(b"\0" * 8)
    assert inspect_volume(tmp_path / "x.raw") is None  # not a format this package reads


def test_the_first_volume_is_read_by_default_and_said_once(tmp_path, caplog):
    a = _stack()
    p = tmp_path / "hyper.tif"
    tifffile.imwrite(str(p), a, imagej=True, metadata={"axes": "TZCYX"})
    volume_io._defaults_noted.clear()
    with caplog.at_level(logging.WARNING, logger="al_dvc.io.volume_io"):
        first = load_volume(p)
        load_volume(p)
    assert np.array_equal(first, a[0, :, 0])
    notes = [r.getMessage() for r in caplog.records]
    assert len(notes) == 1 and "2 channels" in notes[0] and "3 time points" in notes[0] and "hyper.tif" in notes[0]
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="al_dvc.io.volume_io"):
        chosen = load_volume(p, channel=1, time=2)
    assert np.array_equal(chosen, a[2, :, 1]) and not caplog.records  # a choice was made: nothing to say


def test_arrays_without_axis_names(tmp_path, caplog):
    a = _stack()
    np.save(tmp_path / "tzcyx.npy", a)
    volume_io._defaults_noted.clear()
    with caplog.at_level(logging.WARNING, logger="al_dvc.io.volume_io"):
        assert np.array_equal(load_volume(tmp_path / "tzcyx.npy", channel=1, time=2), a[2, :, 1])
    assert "axes read as TZCYX" in caplog.text  # a guess is always said
    lay = inspect_volume(tmp_path / "tzcyx.npy")
    assert lay.guessed and lay.axes == "TZCYX"
    # the caller knows better
    assert np.array_equal(load_volume(tmp_path / "tzcyx.npy", axes="CZTYX", channel=2, time=1), a[2, :, 1])
    assert not inspect_volume(tmp_path / "tzcyx.npy", axes="CZTYX").guessed
    with pytest.raises(ValueError, match="axes"):
        load_volume(tmp_path / "tzcyx.npy", axes="ZYX")
    np.savez(tmp_path / "pack.npz", first=a[0], other=a[1])
    assert np.array_equal(load_volume(tmp_path / "pack.npz", channel=1), a[0, :, 1])
    assert np.array_equal(load_volume(tmp_path / "pack.npz", mat_key="other", channel=1), a[1, :, 1])
    np.save(tmp_path / "six.npy", np.zeros((2, 2, 2, 2, 4, 4), np.uint8))
    with pytest.raises(ValueError, match="6 axes"):
        load_volume(tmp_path / "six.npy")
    assert read_volume_shape(tmp_path / "six.npy") is None


def test_a_large_array_file_is_mapped_not_loaded(tmp_path, monkeypatch):
    a = _stack()
    np.save(tmp_path / "big.npy", a)
    modes = []
    real = np.load

    def spy(file, mmap_mode=None, **kw):
        modes.append(mmap_mode)
        return real(file, mmap_mode=mmap_mode, **kw)

    monkeypatch.setattr(np, "load", spy)
    out = load_volume(tmp_path / "big.npy", channel=1, time=1)
    assert modes == ["r"] and np.array_equal(out, a[1, :, 1])
    assert isinstance(out, np.ndarray) and not isinstance(out, np.memmap) and out.flags.c_contiguous
    (tmp_path / "big.npy").unlink()  # nothing keeps the file open (Windows would refuse)


def test_hdf5_reads_one_hyperslab(tmp_path, monkeypatch):
    a = _stack()
    with h5py.File(tmp_path / "stack.h5", "w") as f:
        f.create_dataset("meta", data=np.zeros((3, 3)))
        f.create_dataset("images/raw", data=a)
    assert read_volume_shape(tmp_path / "stack.h5") == (5, 6, 7)  # no 3-D dataset: the first with channels or time
    asked = []
    real = h5py.Dataset.__getitem__

    def spy(self, key):
        asked.append(key)
        return real(self, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    out = load_volume(tmp_path / "stack.h5", channel=1, time=2)
    assert np.array_equal(out, a[2, :, 1])
    assert asked == [(2, slice(None), 1, slice(None), slice(None))]


def test_hdf5_prefers_a_3d_dataset(tmp_path):
    a = _stack()
    with h5py.File(tmp_path / "both.h5", "w") as f:
        f.create_dataset("a_stack", data=a)
        f.create_dataset("volume", data=a[1, :, 0])
    assert np.array_equal(load_volume(tmp_path / "both.h5"), a[1, :, 0])  # as before channels were read
    assert np.array_equal(load_volume(tmp_path / "both.h5", mat_key="a_stack", time=2), a[2, :, 0])


def test_mat_arrays_with_channels_and_time(tmp_path):
    from scipy.io import savemat

    a = _stack((3, 5, 2, 6, 7))
    xyzc = np.transpose(a[0], (3, 2, 0, 1))  # MATLAB (x, y, z, c)
    savemat(str(tmp_path / "xyzc.mat"), {"vol": xyzc})
    for kw in ({}, {"channel": 1}):
        got = load_volume(tmp_path / "xyzc.mat", **kw)
        assert np.array_equal(got, a[0, :, kw.get("channel", 0)]), kw
        assert read_volume_shape(tmp_path / "xyzc.mat", **kw) == got.shape
    xyzt = np.zeros((7, 6, 12, 9), np.float32)  # no short axis: twelve slices, nine time points, time last
    xyzt[..., 4] = 4.0
    savemat(str(tmp_path / "xyzt.mat"), {"scan": xyzt})
    lay = inspect_volume(tmp_path / "xyzt.mat")
    assert (lay.axes, lay.n_times, lay.guessed) == ("XYZT", 9, True)
    got = load_volume(tmp_path / "xyzt.mat", time=4)
    assert got.shape == (12, 6, 7) and float(got.min()) == 4.0


def test_mat_cell_array_of_volumes_is_a_time_series(tmp_path):
    """FIDVC writes ``vol{1}``, ``vol{2}``: each element is a time point."""
    from scipy.io import savemat

    vols = [np.full((7, 6, 5), k, np.float32) for k in range(3)]  # MATLAB (x, y, z)
    cell = np.empty((1, 3), dtype=object)
    for k, v in enumerate(vols):
        cell[0, k] = v
    savemat(str(tmp_path / "cell.mat"), {"vol": cell})
    assert read_volume_shape(tmp_path / "cell.mat") is None  # a v5 cell: only the read can tell
    assert inspect_volume(tmp_path / "cell.mat") is None
    deep = inspect_volume(tmp_path / "cell.mat", deep=True)  # what the import dialog asks for
    assert deep.axes == "TXYZ" and deep.n_times == 3 and deep.volume_shape == load_volume(tmp_path / "cell.mat").shape
    # axes edited in the dialog name the cells first; the element is read with the rest
    swapped = load_volume(tmp_path / "cell.mat", time=1, axes="TZYX")
    assert swapped.shape == load_volume(tmp_path / "cell.mat", time=1, axes="ZYX").shape
    first = load_volume(tmp_path / "cell.mat")
    assert first.shape == (5, 6, 7) and float(first.max()) == 0.0
    assert float(load_volume(tmp_path / "cell.mat", time=2).max()) == 2.0
    with pytest.raises(ValueError, match="time point 4.*3 volume"):
        load_volume(tmp_path / "cell.mat", time=3)
    savemat(str(tmp_path / "named.mat"), {"myscan": cell})  # a cell under a name of its own is found too
    assert float(load_volume(tmp_path / "named.mat", time=1).max()) == 1.0


def test_mat73_arrays_and_cells(tmp_path, monkeypatch):
    a = _stack((3, 5, 2, 6, 7))
    czyx = np.transpose(a[0], (1, 0, 2, 3))  # the dataset of a MATLAB (x, y, z, c) array: axes reversed

    def arrays(f):
        f.create_dataset("meta", data=np.zeros((3, 3)))
        f.create_dataset("vol", data=czyx)

    _write_mat73(tmp_path / "v73.mat", arrays)
    assert read_volume_shape(tmp_path / "v73.mat") == (5, 6, 7)
    asked = []
    real = h5py.Dataset.__getitem__

    def spy(self, key):
        asked.append(key)
        return real(self, key)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    assert np.array_equal(load_volume(tmp_path / "v73.mat", channel=1), a[0, :, 1])
    assert asked == [(1, slice(None), slice(None), slice(None))]  # the other channel was never read
    monkeypatch.undo()

    def cells(f):
        refs = f.create_group("#refs#")
        items = [refs.create_dataset(name, data=np.full((5, 6, 7), k, np.float32)) for k, name in enumerate("ab")]
        cell = f.create_dataset("vol", (2, 1), dtype=h5py.ref_dtype)
        for k, ds in enumerate(items):
            cell[k, 0] = ds.ref

    _write_mat73(tmp_path / "cell73.mat", cells)
    assert read_volume_shape(tmp_path / "cell73.mat") == load_volume(tmp_path / "cell73.mat").shape  # from the headers
    layout = inspect_volume(tmp_path / "cell73.mat")
    assert layout.axes[0] == "T" and layout.n_times == 2 and layout.needs_choice
    got = load_volume(tmp_path / "cell73.mat", time=1)
    assert got.shape == (5, 6, 7) and float(got.min()) == 1.0
    assert float(load_volume(tmp_path / "cell73.mat").max()) == 0.0


def test_scenes_and_what_cannot_be_asked(tmp_path):
    a = _stack()
    p = tmp_path / "two.tif"
    with tifffile.TiffWriter(str(p)) as tw:
        tw.write(a[0, :, 0], photometric="minisblack", metadata={"axes": "ZYX"})
        tw.write(a[1, :3, 1], photometric="minisblack", metadata={"axes": "ZYX"})
    assert read_volume_shape(p) == (5, 6, 7) and read_volume_shape(p, scene=1) == (3, 6, 7)
    assert np.array_equal(load_volume(p, scene=1), a[1, :3, 1])
    with pytest.raises(ValueError, match="scene 3"):
        load_volume(p, scene=2)
    np.save(tmp_path / "plain.npy", a[0, :, 0])
    with pytest.raises(ValueError, match="scene 2"):
        load_volume(tmp_path / "plain.npy", scene=1)
    with pytest.raises(ValueError, match="channel 2.*1 channel"):
        load_volume(tmp_path / "plain.npy", channel=1)
    assert np.array_equal(load_volume(tmp_path / "plain.npy", channel=0, time=0, scene=0), a[0, :, 0])


def test_the_provider_passes_the_selection_on(tmp_path):
    from al_dvc.io import FileVolumeProvider

    a = _stack((2, 12, 2, 14, 16))
    paths = []
    for k in range(2):
        p = tmp_path / f"t{k}.tif"
        tifffile.imwrite(str(p), a[k], imagej=True, metadata={"axes": "ZCYX"})
        paths.append(p)
    prov = FileVolumeProvider(paths, load_kwargs={"channel": 1})
    assert prov.shape == (12, 14, 16)
    raw = a[1, :, 1].astype(np.float64)
    got = prov.get_normalized(1)
    assert np.corrcoef(got.ravel(), raw.ravel())[0, 1] > 0.999  # channel 1 of the second file, normalised


def test_the_time_points_of_one_file_are_the_frames_of_a_sequence(tmp_path):
    """One options dict per volume: every frame is the same file at another time point, and the mask file
    (a single volume) is read without the channel or the time point of its frame."""
    from al_dvc.io import FileVolumeProvider

    a = _stack((3, 12, 2, 14, 16))
    series = tmp_path / "series.tif"
    tifffile.imwrite(str(series), a, imagej=True, metadata={"axes": "TZCYX"})
    mask = tmp_path / "mask.npy"
    np.save(mask, np.ones((12, 14, 16), np.uint8))
    options = [{"channel": 1, "time": t} for t in range(3)]
    prov = FileVolumeProvider([series] * 3, load_kwargs=options, mask_paths=[mask] * 3)
    assert len(prov) == 3 and prov.shape == (12, 14, 16)
    for t in range(3):
        got = prov.get_normalized(t)
        assert np.corrcoef(got.ravel(), a[t, :, 1].astype(np.float64).ravel())[0, 1] > 0.999, t
    assert prov.get_mask(2).all()
    with pytest.raises(ValueError, match="2 entries for 3 volumes"):
        FileVolumeProvider([series] * 3, load_kwargs=options[:2])
    with pytest.raises(ValueError, match="time point 4"):
        FileVolumeProvider([series] * 2, load_kwargs=[{"time": 0}, {"time": 3}]).get_normalized(1)
