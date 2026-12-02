"""Axis layout of a stored array and the (Z, Y, X) volume a selection takes from it."""

import numpy as np
import pytest

from al_dvc.io.layout import (
    LUMINANCE,
    VolumeLayout,
    VolumeSelection,
    guess_axes,
    resolve_axes,
    take_zyx,
)


def _arr(shape):
    return np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)


@pytest.mark.parametrize(
    "shape, spatial, axes, guessed",
    [
        ((16, 20), "ZYX", "YX", False),
        ((7, 16, 20), "ZYX", "ZYX", False),
        ((20, 16, 7), "XYZ", "XYZ", False),  # a MATLAB array
        ((7, 16, 20, 3), "ZYX", "ZYXC", True),  # channel last
        ((2, 7, 16, 20), "ZYX", "CZYX", True),  # channel first
        ((7, 2, 16, 20), "ZYX", "ZCYX", True),  # ImageJ order without its metadata
        ((20, 16, 7, 2), "XYZ", "XYZC", True),  # MATLAB, channels last
        ((12, 30, 16, 20), "ZYX", "TZYX", True),  # no small axis: a time series
        ((20, 16, 30, 12), "XYZ", "XYZT", True),  # MATLAB time series: time last
        ((5, 7, 2, 16, 20), "ZYX", "TZCYX", True),
        ((5, 2, 7, 16, 20), "ZYX", "TCZYX", True),
        ((4, 4, 16, 20), "ZYX", "CZYX", True),  # a tie between two small axes: the outer one is the channel
        ((4, 16, 20, 4), "ZYX", "ZYXC", True),  # a tie between first and last: the last one, as before
    ],
)
def test_guess_axes(shape, spatial, axes, guessed):
    assert guess_axes(shape, spatial) == (axes, guessed)


def test_guess_axes_refuses_what_it_cannot_read():
    with pytest.raises(ValueError, match="6 axes"):
        guess_axes((2, 2, 2, 2, 8, 8))
    with pytest.raises(ValueError, match="1 axis"):
        guess_axes((8,))


@pytest.mark.parametrize(
    "raw, shape, axes, guessed",
    [
        ("TZCYX", (2, 5, 3, 16, 20), "TZCYX", False),  # ImageJ hyperstack
        ("CZYX", (2, 5, 16, 20), "CZYX", False),  # OME
        ("QYX", (7, 16, 20), "ZYX", False),  # a plain multi-page stack: the pages are the slices
        ("IYX", (7, 16, 20), "ZYX", False),
        ("QYXS", (7, 16, 20, 3), "ZYXS", False),  # RGB stack
        ("QQYX", (7, 2, 16, 20), "ZCYX", True),  # two unknown axes: the small one is the channel
        ("QQYX", (12, 30, 16, 20), "TZYX", True),
        ("QQQYX", (5, 7, 2, 16, 20), "TZCYX", True),
        ("ZQYX", (7, 2, 16, 20), "ZCYX", True),  # Z is known: the other axis is a channel
        ("CQYX", (2, 7, 16, 20), "CZYX", False),  # one unknown axis and Z missing
        ("TYX", (9, 16, 20), "TYX", False),  # a 2-D time series stays one: no Z
        ("YX", (16, 20), "YX", False),
    ],
)
def test_resolve_axes_from_reader_labels(raw, shape, axes, guessed):
    assert resolve_axes(raw, shape) == (axes, guessed)


def test_resolve_axes_checks_an_override():
    assert resolve_axes(None, (7, 2, 16, 20), override="zcyx") == ("ZCYX", False)
    assert resolve_axes("QQYX", (7, 2, 16, 20), override="CZYX") == ("CZYX", False)
    for bad in ("ZYX", "ZZYX", "ZCYQ", "ZCXX", "TCZY"):
        with pytest.raises(ValueError):
            resolve_axes(None, (7, 2, 16, 20), override=bad)


def test_layout_counts_and_volume_shape():
    lay = VolumeLayout(axes="TZCYX", shape=(2, 5, 3, 16, 20), dtype="uint16", channel_names=("a", "b", "c"))
    assert (lay.n_times, lay.n_channels, lay.n_scenes) == (2, 3, 1)
    assert lay.volume_shape == (5, 16, 20)
    assert lay.needs_choice
    assert VolumeLayout(axes="XYZ", shape=(20, 16, 7)).volume_shape == (7, 16, 20)
    assert VolumeLayout(axes="YX", shape=(16, 20)).volume_shape == (1, 16, 20)
    assert VolumeLayout(axes="ZYXS", shape=(7, 16, 20, 3)).n_channels == 3
    plain = VolumeLayout(axes="ZYX", shape=(7, 16, 20))
    assert not plain.needs_choice and plain.channel_label(0) == "channel 1"
    assert lay.channel_label(1) == "b"
    assert VolumeLayout(axes="ZYX", shape=(7, 16, 20), scenes=("s0", "s1")).needs_choice
    assert VolumeLayout(axes="ZCYX", shape=(7, 2, 16, 20), guessed=True).needs_choice
    with pytest.raises(ValueError):
        VolumeLayout(axes="ZYX", shape=(7, 16))  # one letter per axis


def test_take_zyx_selects_and_orders():
    a = _arr((2, 5, 3, 16, 20))
    lay = VolumeLayout(axes="TZCYX", shape=a.shape)
    assert np.array_equal(take_zyx(a, lay, VolumeSelection()), a[0, :, 0])  # the defaults: first time, first channel
    assert np.array_equal(take_zyx(a, lay, VolumeSelection(channel=2, time=1)), a[1, :, 2])
    b = _arr((20, 16, 7, 2))
    out = take_zyx(b, VolumeLayout(axes="XYZC", shape=b.shape), VolumeSelection(channel=1))
    assert out.shape == (7, 16, 20) and np.array_equal(out, b[..., 1].transpose(2, 1, 0))
    c = _arr((16, 20))
    assert take_zyx(c, VolumeLayout(axes="YX", shape=c.shape), VolumeSelection()).shape == (1, 16, 20)
    d = _arr((9, 16, 20))  # a 2-D time series: one slice per time point
    assert np.array_equal(take_zyx(d, VolumeLayout(axes="TYX", shape=d.shape), VolumeSelection(time=4)), d[4][None])


def test_take_zyx_samples_are_luminance_unless_one_is_named():
    rgb = np.zeros((4, 6, 8, 3), dtype=np.uint8)
    rgb[..., 0], rgb[..., 1], rgb[..., 2] = 100, 50, 200
    lay = VolumeLayout(axes="ZYXS", shape=rgb.shape)
    lum = take_zyx(rgb, lay, VolumeSelection())
    assert lum.dtype == np.float32 and lum.shape == (4, 6, 8)
    assert np.allclose(lum, 0.299 * 100 + 0.587 * 50 + 0.114 * 200)
    assert np.array_equal(take_zyx(rgb, lay, VolumeSelection(channel=2)), rgb[..., 2])
    assert np.allclose(take_zyx(rgb, lay, VolumeSelection(channel=LUMINANCE)), lum)
    rgba = np.concatenate([rgb, np.full((4, 6, 8, 1), 255, np.uint8)], axis=-1)  # alpha is ignored
    assert np.allclose(take_zyx(rgba, VolumeLayout(axes="ZYXS", shape=rgba.shape), VolumeSelection()), lum)
    with pytest.raises(ValueError, match="luminance"):
        take_zyx(_arr((2, 4, 6, 8)), VolumeLayout(axes="CZYX", shape=(2, 4, 6, 8)), VolumeSelection(channel=LUMINANCE))


def test_take_zyx_names_what_is_out_of_range():
    a = _arr((5, 2, 16, 20))
    lay = VolumeLayout(axes="ZCYX", shape=a.shape)
    with pytest.raises(ValueError, match="channel 3.*2 channels"):
        take_zyx(a, lay, VolumeSelection(channel=2))  # channels are numbered from 0; the message counts from 1
    with pytest.raises(ValueError, match="time point"):
        take_zyx(a, lay, VolumeSelection(time=1))  # no time axis: only 0 exists
    assert np.array_equal(take_zyx(a, lay, VolumeSelection(time=0, channel=1)), a[:, 1])
    with pytest.raises(ValueError, match="shape"):
        take_zyx(_arr((5, 3, 16, 20)), lay, VolumeSelection())


def test_take_zyx_reads_only_what_it_needs():
    """A lazily indexed source (h5py dataset, memory map) is asked for the selected block only."""

    class Recorder:
        def __init__(self, arr):
            self.arr, self.asked = arr, []
            self.shape = arr.shape

        def __getitem__(self, key):
            self.asked.append(key)
            return self.arr[key]

    a = _arr((3, 5, 2, 16, 20))
    rec = Recorder(a)
    out = take_zyx(rec, VolumeLayout(axes="TZCYX", shape=a.shape), VolumeSelection(channel=1, time=2))
    assert np.array_equal(out, a[2, :, 1])
    assert rec.asked == [(2, slice(None), 1, slice(None), slice(None))]


def test_selection_round_trips_through_keyword_arguments():
    sel = VolumeSelection(channel=1, time=3, scene=None, axes="zcyx")
    assert sel.axes == "ZCYX"
    assert sel.as_kwargs() == {"channel": 1, "time": 3, "axes": "ZCYX"}
    assert VolumeSelection.from_kwargs({"channel": 1, "time": 3, "axes": "ZCYX", "mat_key": "vol"}) == sel
    assert VolumeSelection().as_kwargs() == {} and VolumeSelection().is_default
    assert VolumeSelection(channel="1", time=2.0) == VolumeSelection(channel=1, time=2)  # a YAML file may hold either
    for bad in (dict(channel=-2), dict(time=-1), dict(scene=-1), dict(channel=1.5), dict(channel=True)):
        with pytest.raises(ValueError):
            VolumeSelection(**bad)
