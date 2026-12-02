"""Axis layout of a stored array, and the ``(nz, ny, nx)`` volume a selection takes from it.

A microscope file is rarely one 3-D array: it holds channels, time points, colour samples, and the
order of its axes differs between writers (ImageJ ``TZCYX``, OME ``TCZYX``, MATLAB ``XYZ``...).
This module is the format-independent half of reading one: it names the axes
(:class:`VolumeLayout`), records which channel / time point / scene is wanted
(:class:`VolumeSelection`) and extracts that volume (:func:`take_zyx`). The readers in
:mod:`al_dvc.io.volume_io` supply the layout from a header and the array to index.

Axis letters: ``T`` time, ``C`` channel, ``Z`` ``Y`` ``X`` space, ``S`` colour samples of one pixel
(RGB / RGBA). A file that names its axes is taken at its word. One that does not (NumPy, MATLAB,
HDF5, a TIFF without ImageJ or OME metadata) has its axes guessed from the shape; the layout then
says ``guessed`` so that an application can ask, and ``axes=`` overrides the guess.

No file is opened here and nothing is printed: the module is pure, and used by the tests directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
from numpy.typing import NDArray

__all__ = [
    "AXIS_LETTERS",
    "LUMINANCE",
    "MAX_GUESS_CHANNELS",
    "VolumeLayout",
    "VolumeSelection",
    "guess_axes",
    "resolve_axes",
    "take_zyx",
]

AXIS_LETTERS = "TCZYXS"
LUMINANCE = -1  # ``channel`` value: the ITU-R 601 luminance of the colour samples (the default for RGB)
MAX_GUESS_CHANNELS = 8  # an unnamed axis no longer than this is read as channels, a longer one as time or depth
MAX_AXES = 5
_LUMA = (0.299, 0.587, 0.114)  # ITU-R 601, as the slice-folder reader uses
_SELECTION_KEYS = ("channel", "time", "scene", "axes")


def _count(n: int, noun: str) -> str:
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _axes_count(n: int) -> str:
    return "1 axis" if n == 1 else f"{n} axes"


def _smallest_channel_axis(sizes: Sequence[int], positions: Sequence[int], n_axes: int) -> int | None:
    """Position (out of ``positions``) of the axis most likely to hold channels, or ``None``.

    The shortest axis no longer than :data:`MAX_GUESS_CHANNELS`; among equals the last axis of the
    array, then the first, then the earliest of the others (``(Z, Y, X, C)`` and ``(C, Z, Y, X)`` are
    the two orders a channel axis is written in far more often than any other).
    """
    candidates = [p for p in positions if sizes[p] <= MAX_GUESS_CHANNELS]
    if not candidates:
        return None

    def rank(p: int) -> tuple[int, int, int]:
        return (int(sizes[p]), 0 if p == n_axes - 1 else (1 if p == 0 else 2), p)

    return min(candidates, key=rank)


def guess_axes(shape: Sequence[int], spatial: str = "ZYX") -> tuple[str, bool]:
    """``(axes, guessed)`` for an array that does not name its axes.

    ``spatial`` is the order of the three space axes: ``"ZYX"`` for NumPy-style files, ``"XYZ"`` for
    a MATLAB array. Two and three axes are space and nothing is guessed. With four or five, the
    shortest axis of at most :data:`MAX_GUESS_CHANNELS` is the channel; an axis left over is time,
    written first in ``ZYX`` files and last in ``XYZ`` ones.

    Only an axis that can hold channels is looked at, so that a thin stack is not taken for one: in a
    ``ZYX`` file the last axis (``ZYXC``) or one before the image plane (``CZYX``, ``ZCYX``,
    ``TZCYX``), in an ``XYZ`` file one after the three space axes (``XYZC``, ``XYZCT``).
    """
    sizes = tuple(int(s) for s in shape)
    n = len(sizes)
    if n < 2 or n > MAX_AXES:
        raise ValueError(
            f"cannot read an array with {_axes_count(n)} as a volume (shape {sizes}); name its axes with axes=, e.g. axes='TCZYX'"
        )
    time_first = spatial.upper().index("Z") < spatial.upper().index("X")
    if n == 2:
        return spatial.upper().replace("Z", ""), False
    if n == 3:
        return spatial.upper(), False
    letters: list[str] = [""] * n
    positions = [*range(n - 2), n - 1] if time_first else list(range(3, n))
    channel = _smallest_channel_axis(sizes, positions, n)
    if channel is not None:
        letters[channel] = "C"
    elif n == 5:
        raise ValueError(
            f"cannot tell the channel axis of an array of shape {sizes}; name its axes with axes=, e.g. axes='TCZYX'"
        )
    free = [p for p in range(n) if not letters[p]]
    if len(free) == 4:
        letters[free.pop(0 if time_first else -1)] = "T"
    for p, letter in zip(free, spatial.upper()):
        letters[p] = letter
    return "".join(letters), True


def _checked_override(override: str, shape: Sequence[int]) -> str:
    axes = str(override).strip().upper()
    if len(axes) != len(shape):
        raise ValueError(f"axes='{axes}' names {_axes_count(len(axes))}, the array has {len(shape)} (shape {tuple(shape)})")
    unknown = sorted(set(axes) - set(AXIS_LETTERS))
    if unknown:
        raise ValueError(f"axes='{axes}': unknown axis letter(s) {unknown}; use the letters of {AXIS_LETTERS}")
    if len(set(axes)) != len(axes):
        raise ValueError(f"axes='{axes}' names an axis twice")
    if "Y" not in axes or "X" not in axes:
        raise ValueError(f"axes='{axes}' must contain Y and X")
    return axes


def resolve_axes(
    raw: str | None,
    shape: Sequence[int],
    spatial: str = "ZYX",
    override: str | None = None,
) -> tuple[str, bool]:
    """``(axes, guessed)`` from the labels a reader found (``raw``), a guess, or the caller's ``override``.

    ``raw`` may contain letters this module does not know (tifffile writes ``Q`` for an axis nothing
    names and ``I`` for a plain page sequence). One such axis in a file without ``Z`` is the depth and
    nothing is guessed: that is every plain multi-page stack. More than one is settled as
    :func:`guess_axes` does, and reported as guessed.
    """
    sizes = tuple(int(s) for s in shape)
    if override:
        return _checked_override(override, sizes), False
    if not raw or len(raw) != len(sizes):
        return guess_axes(sizes, spatial)
    letters: list[str] = []
    for ch in raw.upper():
        letters.append(ch if ch in AXIS_LETTERS and ch not in letters else "?")
    if "Y" not in letters or "X" not in letters:
        return guess_axes(sizes, spatial)
    unknown = [p for p, ch in enumerate(letters) if ch == "?"]
    if not unknown:
        return "".join(letters), False
    guessed = False
    need_channel = "C" not in letters and "S" not in letters
    if len(unknown) == 1 and "Z" not in letters:
        letters[unknown[0]] = "Z"
        return "".join(letters), False
    if need_channel:
        channel = _smallest_channel_axis(sizes, unknown, len(sizes))
        if channel is not None:
            letters[channel] = "C"
            unknown.remove(channel)
            guessed = True
    roles = [r for r in ("T", "Z") if r not in letters]
    if len(unknown) > len(roles):
        raise ValueError(
            f"cannot tell the axes of an array of shape {sizes} (labels '{raw}'); name them with axes=, e.g. axes='TCZYX'"
        )
    for p, role in zip(unknown, roles[len(roles) - len(unknown) :]):
        letters[p] = role
        guessed = True
    return "".join(letters), guessed


@dataclass(frozen=True)
class VolumeLayout:
    """What one scene of a file holds, as read from its header.

    Args:
        axes: one letter of :data:`AXIS_LETTERS` per stored axis, in stored order.
        shape: the stored shape.
        dtype: NumPy dtype name of the stored values ("" when the header does not say).
        channel_names: names of the channels, where the file records them.
        voxel_size: physical size of a voxel ``(x, y, z)`` in ``unit``; an entry the file does not
            record is ``None``. ``None`` when it records none.
        unit: unit of ``voxel_size`` ("um", "mm"...), "" when unknown.
        scenes: names of the scenes (series, positions) of the file; empty for a single one.
        scene: index of the scene this layout describes.
        source: the reader that produced it, for messages ("tiff/imagej", "hdf5"...).
        guessed: the axes were inferred from the shape, not read from the file.
    """

    axes: str
    shape: tuple[int, ...]
    dtype: str = ""
    channel_names: tuple[str, ...] = ()
    voxel_size: tuple[float | None, float | None, float | None] | None = None
    unit: str = ""
    scenes: tuple[str, ...] = ()
    scene: int = 0
    source: str = ""
    guessed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", str(self.axes).upper())
        object.__setattr__(self, "shape", tuple(int(s) for s in self.shape))
        object.__setattr__(self, "channel_names", tuple(str(c) for c in self.channel_names))
        object.__setattr__(self, "scenes", tuple(str(s) for s in self.scenes))
        if len(self.axes) != len(self.shape):
            raise ValueError(f"axes '{self.axes}' do not match the shape {self.shape}: one letter per axis")
        if "Y" not in self.axes or "X" not in self.axes:
            raise ValueError(f"axes '{self.axes}' must contain Y and X")

    def size(self, letter: str) -> int:
        """Length of the axis ``letter``; 1 when the array has no such axis."""
        p = self.axes.find(letter)
        return int(self.shape[p]) if p >= 0 else 1

    @property
    def n_channels(self) -> int:
        """Channels to choose from: the channel axis, or the colour samples of a file without one."""
        return self.size("C") if "C" in self.axes else self.size("S")

    @property
    def n_times(self) -> int:
        return self.size("T")

    @property
    def n_scenes(self) -> int:
        return max(1, len(self.scenes))

    @property
    def is_colour(self) -> bool:
        """The choice of ``n_channels`` is among colour samples (RGB), read as luminance by default."""
        return "C" not in self.axes and self.size("S") > 1

    @property
    def volume_shape(self) -> tuple[int, int, int]:
        """``(nz, ny, nx)`` of the volume a selection gives."""
        return (self.size("Z"), self.size("Y"), self.size("X"))

    @property
    def needs_choice(self) -> bool:
        """More than one volume could be meant: several channels, time points or scenes, or guessed axes."""
        return self.n_channels > 1 or self.n_times > 1 or self.n_scenes > 1 or self.guessed

    def channel_label(self, index: int) -> str:
        """Name of channel ``index``: the file's, else "channel 1", "channel 2"..."""
        if 0 <= index < len(self.channel_names) and self.channel_names[index].strip():
            return self.channel_names[index].strip()
        return f"channel {int(index) + 1}"


def _index_or_none(value: Any, name: str, lowest: int = 0) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer (got {value!r})")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer (got {value!r})") from exc
    if number != int(number) or int(number) < lowest:
        raise ValueError(f"{name} must be an integer >= {lowest} (got {value!r})")
    return int(number)


@dataclass(frozen=True)
class VolumeSelection:
    """Which volume of a file is read. Every index counts from 0; ``None`` is the default.

    Args:
        channel: channel index; :data:`LUMINANCE` for the luminance of a colour image.
            Default: channel 0, luminance for a colour image.
        time: time point (default 0).
        scene: scene / series / position (default 0).
        axes: axis letters for a file that does not name its axes, or names them wrongly.
    """

    channel: int | None = None
    time: int | None = None
    scene: int | None = None
    axes: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "channel", _index_or_none(self.channel, "channel", lowest=LUMINANCE))
        object.__setattr__(self, "time", _index_or_none(self.time, "time"))
        object.__setattr__(self, "scene", _index_or_none(self.scene, "scene"))
        axes = None if self.axes is None or not str(self.axes).strip() else str(self.axes).strip().upper()
        object.__setattr__(self, "axes", axes)

    @property
    def is_default(self) -> bool:
        return self.channel is None and self.time is None and self.scene is None and self.axes is None

    def as_kwargs(self) -> dict[str, Any]:
        """The fields that are set, as keyword arguments of :func:`al_dvc.io.load_volume` (JSON-friendly)."""
        return {k: getattr(self, k) for k in _SELECTION_KEYS if getattr(self, k) is not None}

    @classmethod
    def from_kwargs(cls, kwargs: dict[str, Any] | None) -> VolumeSelection:
        """The selection among a reader's keyword arguments; other keys are ignored."""
        kwargs = kwargs or {}
        return cls(**{k: kwargs[k] for k in _SELECTION_KEYS if kwargs.get(k) is not None})


def _luminance(block: NDArray, sample_axis: int) -> NDArray[np.float32]:
    """ITU-R 601 luminance over the colour samples on ``sample_axis``; alpha is ignored."""
    samples = np.moveaxis(np.asarray(block), sample_axis, -1)
    if samples.shape[-1] < 3:  # grey, or grey + alpha
        return samples[..., 0].astype(np.float32)
    rgb = samples[..., :3].astype(np.float32)
    return rgb[..., 0] * _LUMA[0] + rgb[..., 1] * _LUMA[1] + rgb[..., 2] * _LUMA[2]


def selection_index(layout: VolumeLayout, selection: VolumeSelection | None = None) -> tuple[tuple, bool]:
    """``(index, luminance)``: one entry per stored axis (an integer or a full slice), and whether the
    colour samples that remain are to be reduced to their luminance.

    Raises ``ValueError`` naming what the file holds when the selection is out of range.
    """
    sel = selection or VolumeSelection()
    axes = layout.axes
    time = 0 if sel.time is None else sel.time
    if time >= layout.n_times:
        raise ValueError(f"time point {time + 1} requested, the file has {_count(layout.n_times, 'time point')}")
    has_c = "C" in axes
    channel = sel.channel
    if channel == LUMINANCE and (has_c or "S" not in axes):
        raise ValueError("luminance is for colour (RGB) images; this file has no colour samples: name a channel instead")
    if channel is not None and channel != LUMINANCE and channel >= layout.n_channels:
        raise ValueError(f"channel {channel + 1} requested, the file has {_count(layout.n_channels, 'channel')}")
    luminance = False
    index: list = []
    for letter in axes:
        if letter == "T":
            index.append(time)
        elif letter == "C":
            index.append(0 if channel is None else channel)
        elif letter == "S":
            if has_c or channel is None or channel == LUMINANCE:
                index.append(slice(None))
                luminance = True
            else:
                index.append(channel)
        else:
            index.append(slice(None))
    return tuple(index), luminance


def take_zyx(source: Any, layout: VolumeLayout, selection: VolumeSelection | None = None) -> NDArray:
    """The ``(nz, ny, nx)`` volume ``selection`` names in ``source``, an array laid out as ``layout``.

    ``source`` is indexed once, with integers on the time and channel axes and full slices elsewhere,
    so a lazily read one (an HDF5 dataset, a memory map) reads the selected volume and nothing more.
    A file without a Z axis gives one slice. The result may be a view of ``source``.
    """
    if tuple(int(s) for s in source.shape) != layout.shape:
        raise ValueError(f"array of shape {tuple(source.shape)} does not have the layout's shape {layout.shape}")
    index, luminance = selection_index(layout, selection)
    block = np.asarray(source[index])
    kept = [letter for letter, i in zip(layout.axes, index) if isinstance(i, slice)]
    if luminance:
        block = _luminance(block, kept.index("S"))
        kept.remove("S")
    order = [kept.index(letter) for letter in "ZYX" if letter in kept]
    block = np.transpose(block, order)
    if "Z" not in kept:
        block = block[np.newaxis, ...]
    return block
