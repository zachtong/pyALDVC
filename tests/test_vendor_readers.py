"""Microscope vendor formats: Imaris, Nikon ND2, Zeiss CZI, Leica LIF, Olympus OIB / OIF / OIR.

Three layers:

* the logic every format shares (roles of the dimensions, scenes, selection), on a NumPy-backed
  stand-in for a vendor library -- no optional package needed;
* Imaris, on files written here with h5py in the Imaris 5.5 layout;
* real files, compared with what the vendor library itself reads. The repository carries none: set
  ``AL_DVC_SAMPLE_DIR`` to a folder holding ``<format>/<file>`` and the tests run, else they skip.
  The files are public (2026-12):

  ============================================== =====================================================
  ``czi/*.czi``                                  github.com/sebi06/czitools, ``data/``
  ``lif/PR2729_frameOrderCombinedScanTypes.lif`` downloads.openmicroscopy.org/images/Leica-LIF/michael
  ``nd2/header_test2.nd2``                       .../images/ND2/jonas
  ``nd2/b16_14_12.nd2``, ``but3_cont200-1.nd2``  .../images/ND2/aryeh
  ``nd2/Exception_2.nd2``                        .../images/ND2/jonas/jonas_nd2Test
  ``oib/cord_dapi_iba568_60x.oib``               .../images/Olympus-FluoView/imagesc-71616 (renamed)
  ``oir/amy_slice_z_stack_0001.oir``             .../images/Olympus-OIR/etienne (renamed)
  ``oir/DAPI-mCherry_3T_4Z_5Lambda.oir``         .../images/Olympus-OIR/gh-4205/zenodo-12773657 (renamed)
  ``ims/Convallaria_3C_1T_confocal.ims``         .../images/Imaris-IMS/davemason
  ``ims/retina_large.ims``                       .../images/Imaris-IMS/eliana
  ``ims/croppedRetinaLz4.ims``                   .../images/Imaris-IMS/bitplane/lz4
  ============================================== =====================================================
"""

from __future__ import annotations

import os
import sys
import types
from contextlib import contextmanager
from pathlib import Path

import h5py
import numpy as np
import pytest

from al_dvc.io import inspect_volume, load_volume, read_volume_shape, readers, vendor_readers
from al_dvc.io.layout import VolumeSelection
from al_dvc.io.vendor_readers import Source, StoredImage

SAMPLE_DIR = os.environ.get("AL_DVC_SAMPLE_DIR", "")


# ----------------------------------------------------------------------------- stand-in library
class Fake:
    """A vendor file made of NumPy arrays, installed in place of a format's opener."""

    def __init__(self, images: list[tuple[StoredImage, np.ndarray]]):
        self.arrays = {id(image): array for image, array in images}
        self.images = tuple(image for image, _array in images)
        self.fetched: list[dict[str, int]] = []
        self.opened = 0

    @contextmanager
    def open(self, _path: Path):
        self.opened += 1

        def fetch(image, fixed):
            self.fetched.append(dict(fixed))
            return vendor_readers._index_whole(self.arrays[id(image)], image.dims, fixed)

        yield Source(self.images, fetch)


def stored(dims: str | tuple[str, ...], shape: tuple[int, ...], seed: int = 0, **kwargs) -> tuple[StoredImage, np.ndarray]:
    array = np.random.default_rng(seed).integers(0, 4000, size=shape).astype(np.uint16)
    return StoredImage(name=kwargs.pop("name", ""), dims=tuple(dims), shape=shape, dtype="uint16", **kwargs), array


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """``install(images) -> (path, Fake)``: a ``.czi`` path read through the stand-in."""

    def install(images, kind: str = "czi", suffix: str = ".czi"):
        library = Fake(images)
        monkeypatch.setitem(vendor_readers.OPENERS, kind, library.open)
        path = tmp_path / f"scan{suffix}"
        path.write_bytes(b"")
        return path, library

    return install


def test_every_vendor_extension_has_a_reader():
    kinds = {".ims": "ims", ".nd2": "nd2", ".czi": "czi", ".lif": "lif", ".oib": "oif", ".oif": "oif", ".oir": "oir"}
    for suffix, kind in kinds.items():
        assert readers.kind_of(Path(f"scan{suffix}")) == kind
        assert readers.kind_of(Path(f"SCAN{suffix.upper()}")) == kind
        assert suffix in readers.VOLUME_EXT
        assert kind in vendor_readers.OPENERS
    assert readers.kind_of(Path("scan.xyz")) is None
    assert set(vendor_readers.VENDOR_PACKAGES) | {"ims"} == set(vendor_readers.OPENERS)


def test_the_selected_channel_and_time_point_are_what_the_reader_is_asked_for(fake):
    image, array = stored("TCZYX", (3, 2, 4, 5, 6), channel_names=("DAPI", "GFP"), voxel_size=(0.5, 0.5, 2.0), unit="um")
    path, library = fake([(image, array)])
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape, layout.dtype) == ("TCZYX", (3, 2, 4, 5, 6), "uint16")
    assert layout.channel_names == ("DAPI", "GFP")
    assert (layout.voxel_size, layout.unit) == ((0.5, 0.5, 2.0), "um")
    assert layout.scenes == () and not layout.guessed and layout.source == "czi"
    assert library.fetched == []  # a header: nothing was read
    np.testing.assert_array_equal(load_volume(path), array[0, 0])
    np.testing.assert_array_equal(load_volume(path, channel=1, time=2), array[2, 1])
    assert library.fetched == [{"T": 0, "C": 0}, {"T": 2, "C": 1}]
    assert read_volume_shape(path, channel=1, time=2) == (4, 5, 6)


def test_a_dimension_without_a_role_multiplies_the_scenes(fake):
    """Mosaic tiles, stage positions: each index is a scene, so that every volume of the file can be reached."""
    first, a = stored(("T", "M", "Z", "C", "Y", "X"), (2, 3, 4, 2, 5, 6), seed=1, name="TileScan")
    second, b = stored("ZYX", (7, 8, 9), seed=2, name="Overview")
    path, library = fake([(first, a), (second, b)])
    layout = inspect_volume(path)
    assert layout.scenes == ("TileScan, tile 1", "TileScan, tile 2", "TileScan, tile 3", "Overview")
    assert (layout.axes, layout.shape, layout.scene) == ("TZCYX", (2, 4, 2, 5, 6), 0)
    np.testing.assert_array_equal(load_volume(path, scene=2, time=1, channel=1), a[1, 2, :, 1])
    assert library.fetched[-1] == {"M": 2, "T": 1, "C": 1}
    last = inspect_volume(path, scene=3)
    assert (last.axes, last.shape, last.scene) == ("ZYX", (7, 8, 9), 3)
    np.testing.assert_array_equal(load_volume(path, scene=3), b)
    assert read_volume_shape(path, scene=3) == (7, 8, 9)
    with pytest.raises(ValueError, match="scene 5 requested, the file has 4 scene"):
        load_volume(path, scene=4)


def test_a_singleton_dimension_without_a_role_is_dropped(fake):
    image, array = stored(("H", "Z", "Y", "X"), (1, 4, 5, 6))
    path, library = fake([(image, array)])
    assert inspect_volume(path).scenes == ()
    np.testing.assert_array_equal(load_volume(path), array[0])
    assert library.fetched == [{"H": 0}]


def test_a_lambda_scan_is_read_as_channels(fake):
    image, array = stored("TLZYX", (2, 5, 3, 4, 6), spectral=("L",), channel_names=tuple(f"{w} nm" for w in range(420, 670, 50)))
    path, _library = fake([(image, array)])
    layout = inspect_volume(path)
    assert (layout.axes, layout.n_channels, layout.channel_names[1]) == ("TCZYX", 5, "470 nm")
    np.testing.assert_array_equal(load_volume(path, time=1, channel=3), array[1, 3])


def test_a_lambda_axis_next_to_a_channel_axis_becomes_scenes(fake):
    image, array = stored("CLZYX", (2, 3, 4, 5, 6), spectral=("L",))
    path, _library = fake([(image, array)])
    layout = inspect_volume(path)
    assert (layout.axes, layout.scenes) == ("CZYX", ("L 1", "L 2", "L 3"))
    np.testing.assert_array_equal(load_volume(path, scene=2, channel=1), array[1, 2])


def test_colour_samples_are_read_as_luminance_unless_one_is_named(fake):
    image, array = stored("ZYXS", (3, 4, 5, 3))
    path, _library = fake([(image, array)])
    layout = inspect_volume(path)
    assert layout.is_colour and layout.volume_shape == (3, 4, 5)
    rgb = array.astype(np.float32)
    luminance = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    np.testing.assert_allclose(load_volume(path), luminance, rtol=1e-6)
    np.testing.assert_array_equal(load_volume(path, channel=1), array[..., 1])


def test_an_image_without_a_plane_is_not_a_scene(fake):
    line, a = stored("TX", (50, 64), name="line scan")
    image, b = stored("ZYX", (3, 4, 5), seed=3, name="stack")
    path, _library = fake([(line, a), (image, b)])
    assert inspect_volume(path).scenes == ()
    np.testing.assert_array_equal(load_volume(path), b)
    only_lines, _ = fake([(line, a)], kind="lif", suffix=".lif")
    with pytest.raises(ValueError, match="no image with Y and X axes"):
        load_volume(only_lines)


def test_the_axes_of_a_vendor_file_can_be_renamed(fake):
    """A z stack that its writer stored as a time series: ``axes=`` says what the first axis is."""
    image, array = stored("TYX", (6, 4, 5))
    path, _library = fake([(image, array)])
    assert inspect_volume(path).n_times == 6
    assert read_volume_shape(path) == (1, 4, 5)
    assert read_volume_shape(path, axes="ZYX") == (6, 4, 5)
    np.testing.assert_array_equal(load_volume(path, axes="ZYX"), array)
    np.testing.assert_array_equal(load_volume(path, time=4), array[4][None])


def test_matlab_order_transposes_a_vendor_volume_as_for_every_labelled_format(fake):
    image, array = stored("ZYX", (3, 4, 5))
    path, _library = fake([(image, array)])
    np.testing.assert_array_equal(load_volume(path, matlab_order=True), array.transpose(2, 1, 0))
    assert read_volume_shape(path, matlab_order=True) == (5, 4, 3)


def test_channel_names_that_do_not_match_the_axis_are_dropped(fake):
    image, array = stored("CZYX", (2, 3, 4, 5), channel_names=("a", "b", "c", "d"))
    path, _library = fake([(image, array)])
    assert inspect_volume(path).channel_names == ()


def test_a_selection_the_file_does_not_hold_is_refused_before_anything_is_read(fake):
    image, array = stored("TCZYX", (3, 2, 4, 5, 6))
    path, library = fake([(image, array)])
    with pytest.raises(ValueError, match="channel 3 requested, the file has 2 channels"):
        load_volume(path, channel=2)
    with pytest.raises(ValueError, match="time point 4 requested, the file has 3 time points"):
        load_volume(path, time=3)
    assert library.fetched == []


def test_an_array_that_is_not_what_the_header_said_is_an_error(fake):
    image, array = stored("CZYX", (2, 3, 4, 5))
    path, library = fake([(image, array)])
    library.arrays[id(image)] = array[:, :2]
    with pytest.raises(ValueError, match="reader returned an array of shape"):
        vendor_readers.read(path, "czi", VolumeSelection())


# ----------------------------------------------------------------------------- optional packages
def test_a_missing_reader_is_named_with_its_install_line(monkeypatch, tmp_path):
    for suffix, package in ((".nd2", "nd2"), (".czi", "czifile"), (".lif", "liffile"), (".oib", "oiffile"), (".oir", "oirfile")):
        monkeypatch.setitem(sys.modules, package, None)  # the import fails as if the package were absent
        monkeypatch.setattr(vendor_readers, "_python", lambda: (3, 13))
        path = tmp_path / f"scan{suffix}"
        path.write_bytes(b"")
        with pytest.raises(
            ImportError, match=rf"reading {suffix} files needs the optional package '{package}': pip install {package}"
        ):
            load_volume(path)
        with pytest.raises(ImportError, match=package):
            inspect_volume(path)
        assert read_volume_shape(path) is None  # the size check of a sequence leaves the message to the load


def test_a_reader_the_running_python_is_too_old_for_says_so(monkeypatch, tmp_path):
    assert vendor_readers.missing_message(".czi", "czifile", python=(3, 10)) == (
        "reading .czi files needs the optional package 'czifile', which needs Python 3.12 or newer (this is Python 3.10)"
    )
    assert "Python 3.12 or newer (this is Python 3.11)" in vendor_readers.missing_message(".oir", "oirfile", python=(3, 11))
    assert vendor_readers.missing_message(".czi", "czifile", python=(3, 12)).endswith("pip install czifile")
    assert vendor_readers.missing_message(".nd2", "nd2", python=(3, 10)).endswith("pip install nd2")
    monkeypatch.setitem(sys.modules, "oirfile", None)
    monkeypatch.setattr(vendor_readers, "_python", lambda: (3, 10))
    path = tmp_path / "scan.oir"
    path.write_bytes(b"")
    with pytest.raises(ImportError, match=r"needs Python 3\.12 or newer \(this is Python 3\.10\)"):
        load_volume(path)


def test_a_czifile_from_before_its_rewrite_is_not_used(monkeypatch, tmp_path):
    """czifile 2019 installs on Python 3.10 and 3.11 and has another interface: say what is needed."""
    old = types.ModuleType("czifile")
    old.__version__ = "2019.7.2"
    monkeypatch.setitem(sys.modules, "czifile", old)
    path = tmp_path / "scan.czi"
    path.write_bytes(b"")
    monkeypatch.setattr(vendor_readers, "_python", lambda: (3, 13))
    with pytest.raises(ImportError, match=r"in version 2026\.3\.12 or newer \(installed: 2019\.7\.2\): pip install -U czifile"):
        load_volume(path)
    monkeypatch.setattr(vendor_readers, "_python", lambda: (3, 11))
    with pytest.raises(ImportError, match=r"needs Python 3\.12 or newer \(this is Python 3\.11\)"):
        load_volume(path)


def test_olympus_numbers_written_with_a_decimal_comma():
    number = vendor_readers._olympus_number
    assert number("0,207.0") == pytest.approx(0.207)
    assert number("211,761.0") == pytest.approx(211.761)
    assert number(510) == 510.0 and number("1.5") == 1.5 and number(-1527860.0) == -1527860.0
    assert number("um") is None and number(None) is None and number(True) is None


def test_lengths_are_converted_to_micrometres():
    to_um = vendor_readers._to_um
    assert to_um(3.2e-07, "meter") == pytest.approx(0.32)
    assert to_um(510, "nm") == pytest.approx(0.51)
    assert to_um(-2.5, "micrometer") == pytest.approx(2.5)  # a step is a size: its sign is the scan direction
    assert to_um(1.0, "µm") == 1.0
    assert to_um(1.0, "second") is None and to_um(0.0, "um") is None and to_um(None, "um") is None and to_um("x", "um") is None


# ----------------------------------------------------------------------------- Imaris
def _chars(text: str) -> np.ndarray:
    """An Imaris attribute: one byte per array element."""
    return np.frombuffer(text.encode("latin1"), dtype="S1")


def write_ims(path: Path, data: np.ndarray, *, names=(), extent=None, unit: str | None = "um", pad=(0, 3, 5), info: bool = True):
    """``data`` ``(t, c, z, y, x)`` as an Imaris 5.5 file; datasets are padded as Imaris pads them to whole chunks."""
    nt, nc, nz, ny, nx = data.shape
    with h5py.File(str(path), "w") as f:
        level = f.create_group("DataSet").create_group("ResolutionLevel 0")
        f["DataSet"].create_group("ResolutionLevel 1")  # a pyramid level: never the one read
        for t in range(nt):
            for c in range(nc):
                group = level.create_group(f"TimePoint {t}/Channel {c}")
                padded = np.zeros((nz + pad[0], ny + pad[1], nx + pad[2]), dtype=data.dtype)
                padded[:nz, :ny, :nx] = data[t, c]
                padded[nz:], padded[:, ny:], padded[:, :, nx:] = 77, 77, 77  # padding must never reach a volume
                group.create_dataset("Data", data=padded, chunks=True, compression="gzip")
                for letter, n in zip("XYZ", (nx, ny, nz)):
                    group.attrs[f"ImageSize{letter}"] = _chars(str(n))
        if not info:
            return
        meta = f.create_group("DataSetInfo")
        image = meta.create_group("Image")
        for letter, n in zip("XYZ", (nx, ny, nz)):
            image.attrs[letter] = _chars(str(n))
        if unit is not None:
            image.attrs["Unit"] = _chars(unit)
        if extent is not None:
            for k, (lo, hi) in enumerate(extent):
                image.attrs[f"ExtMin{k}"] = _chars(f"{lo:g}")
                image.attrs[f"ExtMax{k}"] = _chars(f"{hi:g}")
        for c in range(nc):
            group = meta.create_group(f"Channel {c}")
            if c < len(names):
                group.attrs["Name"] = _chars(names[c])


def _ims_data(shape=(2, 3, 4, 6, 7), dtype=np.uint16) -> np.ndarray:
    return np.random.default_rng(5).integers(0, 60, size=shape).astype(dtype)


def test_imaris_layout_comes_from_the_header(tmp_path):
    data = _ims_data()
    path = tmp_path / "scan.ims"
    write_ims(path, data, names=("DAPI", "GFP", "mCherry"), extent=((10.0, 13.5), (0.0, 3.0), (-1.0, 7.0)))
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape, layout.dtype, layout.source) == ("TCZYX", (2, 3, 4, 6, 7), "uint16", "ims")
    assert layout.channel_names == ("DAPI", "GFP", "mCherry")
    assert layout.unit == "um" and layout.voxel_size == pytest.approx((0.5, 0.5, 2.0))
    assert layout.needs_choice and layout.scenes == ()
    assert read_volume_shape(path) == (4, 6, 7)


def test_imaris_reads_one_time_point_and_channel_without_the_padding(tmp_path):
    data = _ims_data()
    path = tmp_path / "scan.ims"
    write_ims(path, data)
    np.testing.assert_array_equal(load_volume(path), data[0, 0])
    for t, c in ((1, 2), (0, 1), (1, 0)):
        volume = load_volume(path, time=t, channel=c)
        assert volume.shape == (4, 6, 7) and volume.dtype == np.uint16 and volume.flags["C_CONTIGUOUS"]
        np.testing.assert_array_equal(volume, data[t, c])
    np.testing.assert_array_equal(load_volume(path, time=1, channel=2, dtype=np.float32), data[1, 2].astype(np.float32))


def test_imaris_reads_one_dataset_only(tmp_path, monkeypatch):
    data = _ims_data()
    path = tmp_path / "scan.ims"
    write_ims(path, data)
    read_from: list[tuple[str, tuple]] = []
    original = h5py.Dataset.__getitem__

    def spy(self, key, *args, **kwargs):
        read_from.append((self.name, key))
        return original(self, key, *args, **kwargs)

    monkeypatch.setattr(h5py.Dataset, "__getitem__", spy)
    load_volume(path, time=1, channel=2)
    name = "/DataSet/ResolutionLevel 0/TimePoint 1/Channel 2/Data"
    assert read_from == [(name, (slice(None, 4), slice(None, 6), slice(None, 7)))]
    read_from.clear()
    inspect_volume(path)
    assert read_from == []


def test_imaris_selection_is_checked_against_the_file(tmp_path):
    path = tmp_path / "scan.ims"
    write_ims(path, _ims_data())
    with pytest.raises(ValueError, match="channel 4 requested, the file has 3 channels"):
        load_volume(path, channel=3)
    with pytest.raises(ValueError, match="time point 3 requested, the file has 2 time points"):
        load_volume(path, time=2)
    with pytest.raises(ValueError, match="scene 2 requested, the file has 1 scene"):
        load_volume(path, scene=1)


def test_imaris_voxel_size_only_where_the_file_records_one(tmp_path):
    flat = _ims_data((1, 1, 1, 6, 8))
    path = tmp_path / "flat.ims"
    write_ims(path, flat, extent=((0.0, 4.0), (0.0, 3.0), (0.0, 0.001)), unit="\x00")
    layout = inspect_volume(path)
    assert layout.voxel_size == pytest.approx((0.5, 0.5, None)) and layout.unit == ""  # one slice: no thickness; no unit named
    assert not layout.needs_choice and layout.channel_names == ()
    np.testing.assert_array_equal(load_volume(path), flat[0, 0])
    bare = tmp_path / "bare.ims"
    write_ims(bare, flat, extent=None)
    assert inspect_volume(bare).voxel_size is None and inspect_volume(bare).unit == ""


def test_imaris_without_its_info_group_is_sized_by_the_channel_attributes(tmp_path):
    data = _ims_data((1, 2, 3, 5, 6), np.uint8)
    path = tmp_path / "noinfo.ims"
    write_ims(path, data, info=False)
    assert inspect_volume(path).shape == (1, 2, 3, 5, 6)
    np.testing.assert_array_equal(load_volume(path, channel=1), data[0, 1])


def test_a_file_that_is_not_imaris_says_so(tmp_path):
    path = tmp_path / "other.ims"
    with h5py.File(str(path), "w") as f:
        f.create_dataset("volume", data=np.zeros((2, 3, 4)))
    with pytest.raises(ValueError, match="not an Imaris 5.5 file"):
        load_volume(path)
    assert read_volume_shape(path) is None


def test_imaris_compression_that_needs_a_plugin_names_it(monkeypatch, tmp_path):
    path = tmp_path / "scan.ims"
    write_ims(path, _ims_data((1, 1, 2, 3, 4)))
    monkeypatch.setattr(vendor_readers, "_ims_filters", lambda _dataset: [32004])
    monkeypatch.setattr(h5py.h5z, "filter_avail", lambda _f: False)
    monkeypatch.setitem(sys.modules, "hdf5plugin", None)
    with pytest.raises(ImportError, match="compressed with LZ4, which needs the package 'hdf5plugin': pip install hdf5plugin"):
        load_volume(path)
    assert read_volume_shape(path) == (2, 3, 4)  # the header still reads


# ----------------------------------------------------------------------------- real files
def sample(relative: str) -> Path:
    if not SAMPLE_DIR:
        pytest.skip("AL_DVC_SAMPLE_DIR is not set: no vendor sample files")
    path = Path(SAMPLE_DIR) / relative
    if not path.is_file():
        pytest.skip(f"sample file {relative} is not in AL_DVC_SAMPLE_DIR")
    return path


def _approx(values):
    return pytest.approx(values, rel=1e-6)


def test_czi_time_series_of_two_channel_stacks():
    czifile = pytest.importorskip("czifile")
    path = sample("czi/CellDivision_T3_Z5_CH2_X240_Y170.czi")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape, layout.dtype) == ("TCZYX", (3, 2, 5, 170, 240), "uint16")
    assert layout.channel_names == ("LED555", "LED470") and layout.scenes == ()
    assert layout.unit == "um" and layout.voxel_size == _approx((0.0905766742, 0.0905766742, 0.32))
    whole = czifile.imread(str(path))
    for t, c in ((0, 0), (2, 1), (1, 0)):
        volume = load_volume(path, time=t, channel=c)
        np.testing.assert_array_equal(volume, whole[t, c])
        assert read_volume_shape(path, time=t, channel=c) == volume.shape == (5, 170, 240)
    np.testing.assert_array_equal(load_volume(path), whole[0, 0])


def test_czi_reads_the_selected_volume_only(monkeypatch):
    czifile = pytest.importorskip("czifile")
    path = sample("czi/CellDivision_T3_Z5_CH2_X240_Y170.czi")
    shapes: list[tuple[int, ...]] = []
    original = czifile.CziImage.asarray

    def spy(self, *args, **kwargs):
        shapes.append(tuple(self.shape))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(czifile.CziImage, "asarray", spy)
    load_volume(path, time=2, channel=1)
    assert shapes == [(5, 170, 240)]  # one view of the image, the stack asked for


def test_czi_compressed_with_zstd():
    czifile = pytest.importorskip("czifile")
    path = sample("czi/CellDivision_T3_Z5_CH2_X240_Y170_comp2.czi")
    np.testing.assert_array_equal(load_volume(path, time=1, channel=1), czifile.imread(str(path))[1, 1])


def test_czi_scenes_of_different_sizes():
    czifile = pytest.importorskip("czifile")
    path = sample("czi/S3_1Pos_2Mosaic_T2_Z3_CH2_sm.czi")
    layout = inspect_volume(path)
    assert layout.scenes == ("Scene 0", "Scene 1", "Scene 2") and layout.shape == (2, 2, 3, 122, 295)
    assert layout.channel_names == ("DAPI", "EGFP") and layout.voxel_size == _approx((1.6, 1.6, 1.0))
    assert inspect_volume(path, scene=1).shape == (2, 2, 3, 64, 64)
    with czifile.CziFile(str(path)) as czi:
        scenes = [scene.asarray() for scene in czi.scenes.values()]
    for index, shape in ((0, (3, 122, 295)), (1, (3, 64, 64)), (2, (3, 237, 352))):
        assert read_volume_shape(path, scene=index) == shape
        np.testing.assert_array_equal(load_volume(path, scene=index, time=1, channel=1), scenes[index][1, 1])
    with pytest.raises(ValueError, match="scene 4 requested, the file has 3 scene"):
        load_volume(path, scene=3)


def test_czi_colour_image_is_read_as_luminance():
    czifile = pytest.importorskip("czifile")
    path = sample("czi/Tumor_HE_RGB.czi")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape) == ("YXS", (1200, 1600, 3)) and layout.is_colour
    assert layout.voxel_size == _approx((0.22, 0.22, None))
    whole = czifile.imread(str(path)).astype(np.float32)
    luminance = 0.299 * whole[..., 0] + 0.587 * whole[..., 1] + 0.114 * whole[..., 2]
    volume = load_volume(path)
    assert volume.shape == (1, 1200, 1600)
    np.testing.assert_allclose(volume[0], luminance, rtol=1e-6)
    np.testing.assert_array_equal(load_volume(path, channel=1)[0], whole[..., 1])


def test_lif_tile_scan_gives_a_scene_per_tile():
    liffile = pytest.importorskip("liffile")
    path = sample("lif/PR2729_frameOrderCombinedScanTypes.lif")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape, layout.dtype) == ("TZCYX", (2, 3, 2, 64, 64), "uint8")
    assert layout.scenes == tuple(f"TileScan_001, tile {k}" for k in (1, 2, 3, 4))
    assert layout.channel_names in (("Ch0", "Ch1"), ())  # liffile reports channel names from 2026.4 on
    assert layout.unit == "um" and layout.voxel_size == _approx((3.96825397, 3.96825397, 6.22761492))
    with liffile.LifFile(str(path)) as lif:
        whole = lif.images[0].asarray()  # (T, M, Z, C, Y, X)
    for scene, t, c in ((0, 0, 0), (2, 1, 1), (3, 1, 0)):
        volume = load_volume(path, scene=scene, time=t, channel=c)
        np.testing.assert_array_equal(volume, whole[t, scene, :, c])
        assert read_volume_shape(path, scene=scene) == volume.shape == (3, 64, 64)


def test_lif_reads_frames_where_the_library_can(monkeypatch):
    liffile = pytest.importorskip("liffile")
    path = sample("lif/PR2729_frameOrderCombinedScanTypes.lif")
    if not hasattr(liffile.LifImage, "frames"):
        pytest.skip("this liffile reads an image whole (frame access came with 2026.2.15)")
    monkeypatch.setattr(liffile.LifImage, "asarray", lambda *_a, **_k: pytest.fail("the whole image was read"))
    assert load_volume(path, scene=1, time=1, channel=1).shape == (3, 64, 64)


def test_nd2_time_series_of_stacks():
    nd2 = pytest.importorskip("nd2")
    path = sample("nd2/header_test2.nd2")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape, layout.dtype) == ("TZYX", (4, 5, 520, 696), "uint16")
    assert layout.unit == "um" and layout.voxel_size == _approx((0.128634944, 0.128634944, 0.5))
    whole = nd2.imread(str(path))
    for t in (0, 2, 3):
        np.testing.assert_array_equal(load_volume(path, time=t), whole[t])
    assert read_volume_shape(path, time=3) == (5, 520, 696)


def test_nd2_reads_the_frames_of_the_selection_only(monkeypatch):
    nd2 = pytest.importorskip("nd2")
    path = sample("nd2/header_test2.nd2")
    frames: list[int] = []
    original = nd2.ND2File.read_frame

    def spy(self, index):
        frames.append(int(index))
        return original(self, index)

    monkeypatch.setattr(nd2.ND2File, "read_frame", spy)
    monkeypatch.setattr(nd2.ND2File, "asarray", lambda *_a, **_k: pytest.fail("the whole image was read"))
    load_volume(path, time=2)
    assert frames == [10, 11, 12, 13, 14]


def test_nd2_channels_inside_a_frame():
    nd2 = pytest.importorskip("nd2")
    path = sample("nd2/b16_14_12.nd2")  # the legacy (JPEG 2000) container
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape) == ("TCYX", (50, 2, 1024, 1280))
    assert layout.channel_names == ("phase 40x", "40x1")
    assert layout.voxel_size == _approx((0.154798762, 0.154798762, None))
    with nd2.ND2File(str(path)) as f:
        frame = np.asarray(f.read_frame(7))
    volume = load_volume(path, time=7, channel=1)
    assert volume.shape == (1, 1024, 1280)
    np.testing.assert_array_equal(volume[0], frame[1])


def test_nd2_stage_positions_are_scenes():
    nd2 = pytest.importorskip("nd2")
    path = sample("nd2/but3_cont200-1.nd2")
    layout = inspect_volume(path)
    assert layout.scenes == tuple(f"position {k}" for k in range(1, 6))
    assert (layout.axes, layout.shape, layout.channel_names) == ("CYX", (2, 1040, 1392), ("20phase", "20xDiO"))
    whole = nd2.imread(str(path))  # (P, C, Y, X)
    np.testing.assert_array_equal(load_volume(path, scene=3, channel=1)[0], whole[3, 1])
    np.testing.assert_array_equal(load_volume(path)[0], whole[0, 0])


def test_nd2_axes_the_file_marks_uncalibrated_have_no_size():
    pytest.importorskip("nd2")
    path = sample("nd2/Exception_2.nd2")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape) == ("ZYX", (31, 520, 696)) and not layout.needs_choice
    assert layout.voxel_size == _approx((None, None, 1.0))
    assert load_volume(path).shape == (31, 520, 696)


def test_oib_two_channel_stack(monkeypatch):
    oiffile = pytest.importorskip("oiffile")
    path = sample("oib/cord_dapi_iba568_60x.oib")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape, layout.dtype) == ("ZCYX", (6, 2, 1024, 1024), "uint16")
    assert layout.channel_names == ("DAPI", "Alexa Fluor 594")
    assert layout.unit == "um" and layout.voxel_size == _approx((0.206797852, 0.206797852, 0.51))
    whole = oiffile.imread(str(path))
    if whole.shape == (2, 6, 1024, 1024):  # oiffile up to 2026.2.8 returns the image in file-name order (C, Z)
        whole = whole.transpose(1, 0, 2, 3)
    planes: list[str] = []
    original = oiffile.OifFile.asarray

    def spy(self, series=0, **kwargs):
        planes.append(str(series))
        return original(self, series, **kwargs)

    monkeypatch.setattr(oiffile.OifFile, "asarray", spy)
    volume = load_volume(path, channel=1)
    np.testing.assert_array_equal(volume, whole[:, 1])
    assert planes == [f"Storage00001/s_C002Z{z:03d}.tif" for z in range(1, 7)]  # the six planes of channel 2, no other
    planes.clear()
    np.testing.assert_array_equal(load_volume(path), whole[:, 0])
    assert planes == [f"Storage00001/s_C001Z{z:03d}.tif" for z in range(1, 7)]


def test_oif_with_its_folder_of_planes(tmp_path):
    """The same image unpacked: an ``.oif`` main file next to its ``.oif.files`` folder."""
    oiffile = pytest.importorskip("oiffile")
    path = sample("oib/cord_dapi_iba568_60x.oib")
    oiffile.oib2oif(str(path), location=str(tmp_path), verbose=0)
    unpacked = next(tmp_path.glob("*.oif"))
    layout = inspect_volume(unpacked)
    assert (layout.axes, layout.shape, layout.channel_names) == ("ZCYX", (6, 2, 1024, 1024), ("DAPI", "Alexa Fluor 594"))
    np.testing.assert_array_equal(load_volume(unpacked, channel=1), load_volume(path, channel=1))


def test_oir_lambda_scan_of_stacks_over_time():
    oirfile = pytest.importorskip("oirfile")
    path = sample("oir/DAPI-mCherry_3T_4Z_5Lambda.oir")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape, layout.dtype) == ("TCZYX", (3, 5, 4, 512, 512), "uint16")
    assert layout.channel_names == ("420 nm", "470 nm", "520 nm", "570 nm", "620 nm")
    if hasattr(oirfile.OirFile, "coord_scales"):  # the first releases of oirfile do not give the pixel spacing
        assert layout.unit == "um" and layout.voxel_size == _approx((0.310740285, 0.310740285, 2.67))
    else:
        assert layout.unit == "" and layout.voxel_size is None
    with oirfile.OirFile(str(path)) as oir:
        whole = oir.asarray()  # (T, L, Z, Y, X)
    np.testing.assert_array_equal(load_volume(path, time=1, channel=3), whole[1, 3])
    np.testing.assert_array_equal(load_volume(path), whole[0, 0])
    assert read_volume_shape(path) == (4, 512, 512)


def test_oir_series_stored_along_time_can_be_read_as_a_stack():
    oirfile = pytest.importorskip("oirfile")
    path = sample("oir/amy_slice_z_stack_0001.oir")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape) == ("TYX", (32, 512, 512))
    assert layout.channel_names == ()  # the file lists four channels and holds one: the names say nothing
    if hasattr(oirfile.OirFile, "coord_scales"):
        assert layout.voxel_size == _approx((1.24296114, 1.24296114, None))
    with oirfile.OirFile(str(path)) as oir:
        whole = oir.asarray()
    np.testing.assert_array_equal(load_volume(path, time=5)[0], whole[5])
    np.testing.assert_array_equal(load_volume(path, axes="ZYX"), whole)


def test_imaris_file_with_padded_datasets_and_a_pyramid():
    path = sample("ims/retina_large.ims")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape, layout.dtype) == ("TCZYX", (1, 2, 64, 1567, 2048), "uint8")
    assert layout.channel_names == ("CollagenIV (TxRed)", "GFAP (FITC)")
    assert layout.unit == "um" and layout.voxel_size == _approx((0.0229057617, 0.0228985322, 0.2))
    with h5py.File(str(path), "r") as f:
        stored_data = f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 1/Data"]
        assert stored_data.shape == (64, 1792, 2048)  # padded to whole chunks
        expected = stored_data[:64, :1567, :2048]
    volume = load_volume(path, channel=1)
    assert read_volume_shape(path) == volume.shape == (64, 1567, 2048)
    np.testing.assert_array_equal(volume, expected)


def test_imaris_file_of_single_planes():
    path = sample("ims/Convallaria_3C_1T_confocal.ims")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape) == ("TCZYX", (1, 3, 1, 1024, 1024))
    assert layout.channel_names == ("Red", "Green", "Blue")
    assert layout.unit == "" and layout.voxel_size == _approx((1.20595703, 1.20593750, None))
    with h5py.File(str(path), "r") as f:
        expected = f["DataSet/ResolutionLevel 0/TimePoint 0/Channel 2/Data"][:1]
    np.testing.assert_array_equal(load_volume(path, channel=2), expected)


def test_imaris_file_compressed_with_lz4():
    pytest.importorskip("hdf5plugin")
    path = sample("ims/croppedRetinaLz4.ims")
    layout = inspect_volume(path)
    assert (layout.axes, layout.shape) == ("TCZYX", (1, 2, 64, 109, 143))
    volume = load_volume(path, channel=1)
    assert volume.shape == (64, 109, 143) and volume.dtype == np.uint8
    assert 0 < int(volume.max()) <= 255 and float(volume.std()) > 0  # decoded image data, not zeros
