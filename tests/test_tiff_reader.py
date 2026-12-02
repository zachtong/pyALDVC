"""TIFF series with their axes: the layout from the header, and one channel / time point read by pages."""

import numpy as np
import pytest

from al_dvc.io.layout import LUMINANCE, VolumeSelection
from al_dvc.io.tiff_reader import normalise_unit, read_tiff, tiff_layout

tifffile = pytest.importorskip("tifffile")


def _data(shape, dtype=np.uint16, seed=0):
    return np.random.default_rng(seed).integers(0, 4000 if np.dtype(dtype).itemsize > 1 else 255, shape).astype(dtype)


@pytest.fixture()
def hyperstack(tmp_path):
    a = _data((2, 5, 3, 16, 20))
    p = tmp_path / "ij_tzcyx.tif"
    tifffile.imwrite(p, a, imagej=True, resolution=(1 / 0.5, 1 / 0.25), metadata={"axes": "TZCYX", "spacing": 2.0, "unit": "um"})
    return p, a


def test_imagej_hyperstack_layout_and_scale(hyperstack):
    p, a = hyperstack
    lay = tiff_layout(p)
    assert (lay.axes, lay.shape, lay.dtype, lay.guessed) == ("TZCYX", a.shape, "uint16", False)
    assert (lay.n_times, lay.n_channels, lay.volume_shape) == (2, 3, (5, 16, 20))
    assert lay.unit == "um" and lay.voxel_size == pytest.approx((0.5, 0.25, 2.0))
    assert lay.source == "tiff/imagej" and lay.needs_choice


def test_one_channel_and_time_point_are_read_by_pages(hyperstack, monkeypatch):
    p, a = hyperstack
    lay = tiff_layout(p)
    assert np.array_equal(read_tiff(p, lay), a[0, :, 0])
    assert np.array_equal(read_tiff(p, lay, VolumeSelection(channel=2, time=1)), a[1, :, 2])
    # only the five pages of that channel and time point are decoded, never the series
    asked = []
    real = tifffile.TiffFile.asarray

    def spy(self, key=None, **kw):
        asked.append(key)
        return real(self, key=key, **kw)

    monkeypatch.setattr(tifffile.TiffFile, "asarray", spy)
    monkeypatch.setattr(tifffile.TiffPageSeries, "asarray", lambda *a, **k: pytest.fail("the whole series was read"))
    out = read_tiff(p, lay, VolumeSelection(channel=1, time=1))
    assert np.array_equal(out, a[1, :, 1])
    assert len(asked) == 1 and len(asked[0]) == 5
    with pytest.raises(ValueError, match="channel 4"):
        read_tiff(p, lay, VolumeSelection(channel=3))


def test_imagej_order_with_two_channels(tmp_path):
    a = _data((5, 2, 16, 20))
    p = tmp_path / "zcyx.tif"
    tifffile.imwrite(p, a, imagej=True, metadata={"axes": "ZCYX"})
    lay = tiff_layout(p)
    assert lay.axes == "ZCYX" and lay.voxel_size is None and lay.unit == ""  # ImageJ's default unit is the pixel
    assert np.array_equal(read_tiff(p, lay, VolumeSelection(channel=1)), a[:, 1])


def test_ome_tiff_names_channels_and_sizes(tmp_path):
    a = _data((2, 5, 16, 20))
    p = tmp_path / "czyx.ome.tif"
    meta = {"axes": "CZYX", "Channel": {"Name": ["GFP", "RFP"]}}
    for axis, size in zip("XYZ", (0.5, 0.5, 2.0)):
        meta[f"PhysicalSize{axis}"] = size
        meta[f"PhysicalSize{axis}Unit"] = "µm"
    tifffile.imwrite(p, a, ome=True, metadata=meta)
    lay = tiff_layout(p)
    assert (lay.axes, lay.source, lay.channel_names) == ("CZYX", "tiff/ome", ("GFP", "RFP"))
    assert lay.unit == "um" and lay.voxel_size == pytest.approx((0.5, 0.5, 2.0))
    assert lay.channel_label(1) == "RFP"
    assert np.array_equal(read_tiff(p, lay, VolumeSelection(channel=1)), a[1])


def test_plain_stacks_are_volumes_and_unnamed_axes_are_guessed(tmp_path):
    a = _data((7, 16, 20), np.uint8)
    p = tmp_path / "plain.tif"
    tifffile.imwrite(p, a)
    lay = tiff_layout(p)
    assert (lay.axes, lay.guessed, lay.needs_choice) == ("ZYX", False, False)
    assert np.array_equal(read_tiff(p, lay), a)
    b = _data((7, 2, 16, 20), np.uint8)
    q = tmp_path / "plain4d.tif"
    tifffile.imwrite(q, b)
    lay = tiff_layout(q)
    assert (lay.axes, lay.guessed) == ("ZCYX", True)
    assert np.array_equal(read_tiff(q, lay, VolumeSelection(channel=1)), b[:, 1])
    named = tiff_layout(q, axes="TZYX")  # the caller knows better: seven time points of two slices
    assert (named.axes, named.guessed, named.n_times) == ("TZYX", False, 7)
    assert np.array_equal(read_tiff(q, named, VolumeSelection(time=6)), b[6])
    one = tmp_path / "single.tif"
    tifffile.imwrite(one, a[0])
    assert read_tiff(one, tiff_layout(one)).shape == (1, 16, 20)


def test_rgb_stack_is_luminance_or_a_named_sample(tmp_path):
    a = _data((4, 16, 20, 3), np.uint8)
    p = tmp_path / "rgb.tif"
    tifffile.imwrite(p, a, photometric="rgb")
    lay = tiff_layout(p)
    assert lay.axes == "ZYXS" and lay.is_colour and lay.n_channels == 3
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    assert np.allclose(read_tiff(p, lay), lum, atol=1e-3)
    assert np.allclose(read_tiff(p, lay, VolumeSelection(channel=LUMINANCE)), lum, atol=1e-3)
    assert np.array_equal(read_tiff(p, lay, VolumeSelection(channel=1)), a[..., 1])


def test_compressed_and_appended_pages(tmp_path):
    a = _data((6, 2, 16, 20))
    p = tmp_path / "zlib.tif"
    tifffile.imwrite(p, a, imagej=True, metadata={"axes": "ZCYX"}, compression="zlib")
    assert np.array_equal(read_tiff(p, tiff_layout(p), VolumeSelection(channel=1)), a[:, 1])
    q = tmp_path / "appended.tif"
    for k in range(6):
        tifffile.imwrite(q, a[k, 0], append=True, metadata=None)
    lay = tiff_layout(q)
    assert lay.axes == "ZYX" and np.array_equal(read_tiff(q, lay), a[:, 0])


def test_several_series_are_scenes(tmp_path):
    a, b = _data((5, 16, 20)), _data((3, 8, 10), seed=1)
    p = tmp_path / "two.tif"
    with tifffile.TiffWriter(p) as tw:
        tw.write(a, photometric="minisblack", metadata={"axes": "ZYX"})
        tw.write(b, photometric="minisblack", metadata={"axes": "ZYX"})
    first, second = tiff_layout(p), tiff_layout(p, scene=1)
    assert first.n_scenes == 2 and first.needs_choice and first.volume_shape == (5, 16, 20)
    assert second.scene == 1 and second.volume_shape == (3, 8, 10)
    assert np.array_equal(read_tiff(p, second), b)
    with pytest.raises(ValueError, match="scene 3"):
        tiff_layout(p, scene=2)


def test_units_are_ascii():
    assert [normalise_unit(u) for u in ("µm", "μm", "micron", "\\u00B5m", "um", "mm", "pixel", None)] == [
        "um",
        "um",
        "um",
        "um",
        "um",
        "mm",
        "",
        "",
    ]
    assert normalise_unit("furlong") == "furlong"
