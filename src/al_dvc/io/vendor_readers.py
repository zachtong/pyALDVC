"""Microscope vendor formats: Imaris, Nikon ND2, Zeiss CZI, Leica LIF, Olympus OIB / OIF / OIR.

Each format is opened by a small adapter that says what the file holds -- its images, their named
dimensions, channel names, voxel size -- and fetches the part of one image that a set of fixed
dimension indices leaves. Everything else is shared: which dimension is time, channel or depth,
what becomes a scene, which volume a :class:`~al_dvc.io.layout.VolumeSelection` names
(:func:`describe_source`, :func:`read_source`).

Roles of the dimensions a vendor library reports:

* ``T C Z Y X S`` are taken at their word (``S``: colour samples).
* A spectral dimension (a lambda scan) is the channel axis of an image that has no other.
* Every other dimension longer than one (mosaic tiles, stage positions, angles...) multiplies the
  scenes: a LIF file with two images of four tiles each has eight scenes.

Imaris needs h5py only. The others need an optional package, imported when such a file is opened:
``nd2``, ``czifile``, ``liffile``, ``oiffile``, ``oirfile`` (all BSD). ``pip install
al-dvc[microscopy]`` installs the ones the running Python can use.
"""

from __future__ import annotations

import importlib
import logging
import sys
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

import numpy as np
from numpy.typing import NDArray

from .layout import VolumeLayout, VolumeSelection, resolve_axes, selection_index, take_zyx
from .tiff_reader import normalise_unit

__all__ = [
    "MIN_PYTHON",
    "VENDOR_EXT",
    "VENDOR_PACKAGES",
    "describe",
    "describe_source",
    "missing_message",
    "read",
    "read_source",
]

logger = logging.getLogger(__name__)

VENDOR_EXT = {".ims": "ims", ".nd2": "nd2", ".czi": "czi", ".lif": "lif", ".oib": "oif", ".oif": "oif", ".oir": "oir"}
VENDOR_PACKAGES = {"nd2": "nd2", "czi": "czifile", "lif": "liffile", "oif": "oiffile", "oir": "oirfile"}  # by reader kind
MIN_PYTHON = {"czifile": (3, 12), "oirfile": (3, 12)}  # the first Python a usable release of the package runs on
MIN_VERSION = {"czifile": "2026.3.12"}  # czifile was rewritten in 2026: the 2019 releases have another interface
HDF5_PLUGIN_FILTERS = {32004: "LZ4", 32001: "Blosc", 32015: "Zstandard", 32008: "Bitshuffle", 307: "bzip2", 32000: "LZF"}
_MEMMAP_BYTES = 1 << 30  # a whole-image reader goes through a temporary memory map above this size
_KNOWN = "TCZYXS"
_EXTRA_NAMES = {"M": "tile", "P": "position", "A": "angle", "R": "rotation", "V": "view", "I": "illumination", "B": "block"}
_TO_UM = {"m": 1e6, "meter": 1e6, "metre": 1e6, "mm": 1e3, "millimeter": 1e3, "um": 1.0, "micrometer": 1.0, "micron": 1.0}
_TO_UM.update({"nm": 1e-3, "nanometer": 1e-3, "cm": 1e4, "centimeter": 1e4})

Fetch = Callable[["StoredImage", dict[str, int]], tuple[NDArray, tuple[str, ...]]]


@dataclass(frozen=True)
class StoredImage:
    """One image of a vendor file, as its library describes it.

    Args:
        name: the image's name in the file ("" for a file that holds one).
        dims: the library's name of each stored dimension, in stored order.
        shape: the stored shape.
        dtype: NumPy dtype name.
        channel_names: names along the channel dimension, where recorded.
        voxel_size: ``(x, y, z)`` in ``unit``, ``None`` entries where not recorded.
        unit: unit of ``voxel_size``.
        spectral: the names this format gives a spectral (lambda) dimension.
        key: whatever the adapter needs to find the image again.
    """

    name: str
    dims: tuple[str, ...]
    shape: tuple[int, ...]
    dtype: str = ""
    channel_names: tuple[str, ...] = ()
    voxel_size: tuple[float | None, float | None, float | None] | None = None
    unit: str = ""
    spectral: tuple[str, ...] = ()
    key: Any = None


@dataclass(frozen=True)
class Source:
    """An open vendor file: its images, and ``fetch(image, fixed)`` returning the array that fixing
    the dimensions ``fixed`` (name -> index) leaves, with the names of its dimensions."""

    images: tuple[StoredImage, ...]
    fetch: Fetch


@dataclass(frozen=True)
class _Scene:
    image: StoredImage
    fixed: dict[str, int]  # the dimensions without a role, and the index each is held at
    label: str


# ----------------------------------------------------------------------------- shared helpers
def _python() -> tuple[int, int]:
    return (int(sys.version_info[0]), int(sys.version_info[1]))


def missing_message(suffix: str, package: str, python: tuple[int, int] | None = None, installed: str = "") -> str:
    """What to tell a user whose Python lacks the reader of a ``suffix`` file."""
    python = _python() if python is None else python
    need = MIN_PYTHON.get(package)
    lead = f"reading {suffix} files needs the optional package '{package}'"
    if need is not None and python < need:
        return f"{lead}, which needs Python {need[0]}.{need[1]} or newer (this is Python {python[0]}.{python[1]})"
    version = MIN_VERSION.get(package)
    if installed and version:
        return f"{lead} in version {version} or newer (installed: {installed}): pip install -U {package}"
    return f"{lead}: pip install {package}"


def _module(kind: str, suffix: str):
    package = VENDOR_PACKAGES[kind]
    try:
        return importlib.import_module(package)
    except ImportError as exc:
        raise ImportError(missing_message(suffix, package)) from exc


def _to_um(value: object, unit: object) -> float | None:
    """A length in micrometres, ``None`` when it is not a positive number in a unit this module knows."""
    factor = _TO_UM.get(normalise_unit(unit).lower())
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if factor is None or not np.isfinite(number) or number == 0.0:
        return None
    return float(f"{abs(number) * factor:.9g}")


def _voxel_um(x: float | None, y: float | None, z: float | None) -> tuple[tuple | None, str]:
    return (None, "") if x is None and y is None and z is None else ((x, y, z), "um")


def _step(coords: Any) -> float | None:
    """Spacing of a regularly sampled coordinate, ``None`` for fewer than two samples or text."""
    try:
        values = np.asarray(coords, dtype=np.float64)
    except (TypeError, ValueError):
        return None
    if values.ndim != 1 or values.size < 2:
        return None
    return float(abs(values[-1] - values[0]) / (values.size - 1))


def _coord_voxel(image: Any, coords_unit: str | None) -> tuple[tuple | None, str]:
    """Voxel size in micrometres of an image that describes its axes by coordinates (czifile, oirfile).

    Current releases give the spacing and its unit (``coord_scales``, ``coord_units``). The first ones
    give coordinates only: for czifile 2026.3 they are in ``coords_unit``; those of oirfile 2026.3 are
    not the pixel positions (``coords_unit=None``), and no size is reported rather than a wrong one.
    A file whose metadata cannot be read has no voxel size; it still reads.
    """
    try:
        if hasattr(image, "coord_scales") and hasattr(image, "coord_units"):
            scales, units = dict(image.coord_scales), dict(image.coord_units)
        elif coords_unit is not None:
            coords = dict(getattr(image, "coords", {}) or {})
            scales = {d: _step(coords.get(d)) for d in "XYZ"}
            units = {d: coords_unit for d in "XYZ"}
        else:
            return None, ""
        return _voxel_um(*(_to_um(scales.get(d), units.get(d, "")) for d in "XYZ"))
    except Exception as exc:
        logger.debug("no voxel size from the metadata: %s", exc)
        return None, ""


def _names(values: Any) -> tuple[str, ...]:
    try:
        return tuple(str(v) for v in values)
    except TypeError:
        return ()


def _index_whole(array: NDArray, dims: tuple[str, ...], fixed: dict[str, int]) -> tuple[NDArray, tuple[str, ...]]:
    """``array`` with the dimensions ``fixed`` names taken out: the fetch of a reader without partial reads."""
    index = tuple(int(fixed[d]) if d in fixed else slice(None) for d in dims)
    return np.asarray(array[index]), tuple(d for d in dims if d not in fixed)


def _roles(image: StoredImage) -> list[str | None]:
    """The axis letter of each stored dimension, ``None`` for one without a role (see the module text)."""
    has_channel = "C" in image.dims
    letters: list[str | None] = []
    for name in image.dims:
        if len(name) == 1 and name in _KNOWN and name not in letters:
            letters.append(name)
        elif name in image.spectral and not has_channel and "C" not in letters:
            letters.append("C")
        else:
            letters.append(None)
    return letters


def _scene_table(images: tuple[StoredImage, ...]) -> list[_Scene]:
    """Every volume-like thing in the file: each image with Y and X, once per index of its role-less dimensions."""
    table: list[_Scene] = []
    for image in images:
        letters = _roles(image)
        if "Y" not in letters or "X" not in letters:
            continue  # a line scan, a histogram: nothing to read as a volume
        extra = [(d, int(n)) for d, n, letter in zip(image.dims, image.shape, letters) if letter is None]
        many = [(d, n) for d, n in extra if n > 1]
        for combo in np.ndindex(*(n for _d, n in many)):
            fixed = {d: 0 for d, _n in extra}
            fixed.update({d: int(i) for (d, _n), i in zip(many, combo)})
            parts = ([image.name] if image.name else []) + [
                f"{_EXTRA_NAMES.get(d, d)} {i + 1}" for (d, _n), i in zip(many, combo)
            ]
            table.append(_Scene(image, fixed, ", ".join(parts)))
    return table


def _scene(source: Source, selection: VolumeSelection, p: Path) -> tuple[_Scene, int, tuple[str, ...]]:
    table = _scene_table(source.images)
    if not table:
        raise ValueError(f"{p}: no image with Y and X axes found in this file")
    index = 0 if selection.scene is None else int(selection.scene)
    if index >= len(table):
        raise ValueError(f"{p}: scene {index + 1} requested, the file has {len(table)} scene(s)")
    names = tuple(s.label or f"scene {i + 1}" for i, s in enumerate(table)) if len(table) > 1 else ()
    return table[index], index, names


def _layout(source: Source, selection: VolumeSelection, p: Path, kind: str) -> tuple[VolumeLayout, _Scene, tuple[str, ...]]:
    """The layout of the selected scene, the scene, and the stored names of the layout's axes."""
    scene, index, names = _scene(source, selection, p)
    image = scene.image
    kept = [(d, int(n), letter) for d, n, letter in zip(image.dims, image.shape, _roles(image)) if letter is not None]
    shape = tuple(n for _d, n, _l in kept)
    axes, _guessed = resolve_axes("".join(letter for _d, _n, letter in kept), shape, override=selection.axes)
    n_channels = shape[axes.index("C")] if "C" in axes else 0
    layout = VolumeLayout(
        axes=axes,
        shape=shape,
        dtype=image.dtype,
        channel_names=image.channel_names if len(image.channel_names) == n_channels else (),
        voxel_size=image.voxel_size,
        unit=image.unit,
        scenes=names,
        scene=index,
        source=kind,
    )
    return layout, scene, tuple(d for d, _n, _l in kept)


def describe_source(source: Source, selection: VolumeSelection, p: Path, kind: str) -> VolumeLayout:
    """Layout of the scene ``selection`` names in an open vendor file."""
    return _layout(source, selection, p, kind)[0]


def read_source(source: Source, selection: VolumeSelection, p: Path, kind: str) -> tuple[NDArray, VolumeLayout]:
    """``(volume, layout)``: the ``(nz, ny, nx)`` volume ``selection`` names in an open vendor file.

    The time point, the channel and the scene are handed to the adapter as fixed dimensions, so a
    reader that can read part of an image reads that volume only. Colour samples stay in what it
    returns and are reduced here, as for a TIFF.
    """
    layout, scene, stored = _layout(source, selection, p, kind)
    index, _luminance = selection_index(layout, selection)  # checks the selection against the file
    fixed = dict(scene.fixed)
    fixed.update({d: int(i) for d, letter, i in zip(stored, layout.axes, index) if letter in "TC" and isinstance(i, int)})
    block, dims = source.fetch(scene.image, fixed)
    letter_of = dict(zip(stored, layout.axes))
    missing = [d for d in dims if d not in letter_of]
    if missing or tuple(block.shape) != tuple(layout.size(letter_of[d]) for d in dims):
        raise ValueError(f"{p}: the {kind} reader returned an array of shape {tuple(block.shape)} with axes {dims}")
    sub = VolumeLayout(axes="".join(letter_of[d] for d in dims), shape=block.shape)
    # the channel axis is already taken; a file without one chooses among its colour samples
    return take_zyx(block, sub, VolumeSelection(channel=None if "C" in layout.axes else selection.channel)), layout


# ----------------------------------------------------------------------------- Imaris (.ims)
def _ims_text(value: Any) -> str:
    """An Imaris attribute as text: they are stored one character per array element."""
    if isinstance(value, bytes):
        text = value.decode("latin1")
    elif isinstance(value, str):
        text = value
    else:
        try:
            text = np.asarray(value).tobytes().decode("latin1")
        except (TypeError, ValueError):
            text = str(value)
    return text.replace("\x00", "").strip()


def _ims_number(attrs: Any, name: str) -> float | None:
    if name not in attrs:
        return None
    try:
        number = float(_ims_text(attrs[name]))
    except ValueError:
        return None
    return number if np.isfinite(number) else None


def _ims_children(group: Any, prefix: str) -> list[str]:
    """Names ``"<prefix> <n>"`` of a group, in the order of ``n``."""
    found = []
    for name in group.keys():
        head, _, tail = name.rpartition(" ")
        if head == prefix and tail.isdigit():
            found.append((int(tail), name))
    return [name for _n, name in sorted(found)]


def _ims_filters(dataset: Any) -> list[int]:
    plist = dataset.id.get_create_plist()
    return [int(plist.get_filter(i)[0]) for i in range(plist.get_nfilters())]


def _ims_ready(dataset: Any, p: Path) -> None:
    """Make sure the compression of ``dataset`` can be undone, loading ``hdf5plugin`` when it is the one needed."""
    import h5py

    unknown = [f for f in _ims_filters(dataset) if not h5py.h5z.filter_avail(f)]
    if not unknown:
        return
    try:
        importlib.import_module("hdf5plugin")  # registers its filters on import
    except ImportError as exc:
        names = ", ".join(HDF5_PLUGIN_FILTERS.get(f, f"HDF5 filter {f}") for f in unknown)
        raise ImportError(
            f"{p}: the data is compressed with {names}, which needs the package 'hdf5plugin': pip install hdf5plugin"
        ) from exc
    still = [f for f in unknown if not h5py.h5z.filter_avail(f)]
    if still:
        raise ValueError(f"{p}: the data is compressed with HDF5 filter(s) {still}, which this installation cannot read")


@contextmanager
def _open_ims(p: Path) -> Iterator[Source]:
    """Imaris 5.5: ``DataSet/ResolutionLevel 0/TimePoint t/Channel c/Data``, one ``(z, y, x)`` dataset per
    time point and channel, padded to whole chunks; the true size is in ``DataSetInfo/Image``."""
    import h5py

    with h5py.File(str(p), "r") as f:
        try:
            level = f["DataSet"]["ResolutionLevel 0"]
            times = _ims_children(level, "TimePoint")
            channels = _ims_children(level[times[0]], "Channel")
            first = level[times[0]][channels[0]]
            data = first["Data"]
        except (KeyError, IndexError) as exc:
            raise ValueError(f"{p}: not an Imaris 5.5 file (no DataSet/ResolutionLevel 0/TimePoint 0/Channel 0/Data)") from exc
        info = f["DataSetInfo"] if "DataSetInfo" in f else {}
        image_attrs = info["Image"].attrs if "Image" in info else {}
        size = []
        for letter, stored in zip("ZYX", data.shape):
            n = _ims_number(image_attrs, letter) or _ims_number(first.attrs, f"ImageSize{letter}") or stored
            size.append(int(min(max(int(n), 1), stored)))  # the dataset is never smaller than the image
        nz, ny, nx = size
        unit = normalise_unit(_ims_text(image_attrs["Unit"])) if "Unit" in image_attrs else ""
        voxel: list[float | None] = []
        for k, n in enumerate((nx, ny, nz)):
            lo, hi = _ims_number(image_attrs, f"ExtMin{k}"), _ims_number(image_attrs, f"ExtMax{k}")
            ok = lo is not None and hi is not None and hi > lo and (k < 2 or nz > 1)  # one slice has no thickness on record
            voxel.append(float(f"{(hi - lo) / n:.9g}") if ok else None)
        names = []
        for name in channels:
            attrs = info[name].attrs if name in info else {}
            names.append(_ims_text(attrs["Name"]) if "Name" in attrs else "")
        has_voxel = any(v is not None for v in voxel)
        image = StoredImage(
            name="",
            dims=("T", "C", "Z", "Y", "X"),
            shape=(len(times), len(channels), nz, ny, nx),
            dtype=str(data.dtype),
            channel_names=tuple(names) if any(names) else (),
            voxel_size=(voxel[0], voxel[1], voxel[2]) if has_voxel else None,
            unit=unit if has_voxel else "",
        )

        def fetch(_image: StoredImage, fixed: dict[str, int]) -> tuple[NDArray, tuple[str, ...]]:
            ts = [fixed["T"]] if "T" in fixed else list(range(len(times)))
            cs = [fixed["C"]] if "C" in fixed else list(range(len(channels)))
            out = np.empty((len(ts), len(cs), nz, ny, nx), dtype=data.dtype)
            for i, t in enumerate(ts):
                for j, c in enumerate(cs):
                    dataset = level[times[t]][channels[c]]["Data"]
                    _ims_ready(dataset, p)
                    out[i, j] = dataset[:nz, :ny, :nx]  # one hyperslab: this time point and channel only
            return _index_whole(out, ("T", "C", "Z", "Y", "X"), {d: 0 for d in ("T", "C") if d in fixed})

        yield Source((image,), fetch)


# ----------------------------------------------------------------------------- Nikon (.nd2)
def _nd2_channel_names(f: Any) -> tuple[str, ...]:
    try:
        return tuple(str(c.channel.name) for c in f.metadata.channels)
    except Exception as exc:  # metadata of an old or unusual file: the image still reads
        logger.debug("no channel names from the ND2 metadata: %s", exc)
        return ()


def _nd2_voxel(f: Any, has_z: bool) -> tuple[tuple | None, str]:
    """ND2 voxel size in micrometres; an axis the file marks as not calibrated is left out."""
    try:
        size = tuple(float(v) for v in f.voxel_size())
    except Exception as exc:
        logger.debug("no voxel size from the ND2 metadata: %s", exc)
        return None, ""
    calibrated = (True, True, True)
    try:
        calibrated = tuple(bool(v) for v in f.metadata.channels[0].volume.axesCalibrated)
    except Exception as exc:
        logger.debug("no calibration flags in the ND2 metadata: %s", exc)
    usable = [_to_um(v, "um") if ok else None for v, ok in zip(size, calibrated)]
    if not has_z:
        usable[2] = None
    return _voxel_um(usable[0], usable[1], usable[2])


def _nd2_frames(f: Any, sizes: dict[str, int], fixed: dict[str, int]) -> tuple[NDArray, tuple[str, ...]] | None:
    """The frames ``fixed`` leaves, read one by one; ``None`` when the file's frames are not laid out
    as its sizes say (the caller then reads the whole image)."""
    loops = list(f.loop_indices)
    if not loops:
        return None
    dims = tuple(sizes)
    loop_dims = [d for d in dims if d in loops[0]]
    frame_dims = [d for d in dims if d not in loop_dims]
    if len(loops) != int(np.prod([sizes[d] for d in loop_dims], dtype=np.int64)):
        return None
    wanted = [i for i, at in enumerate(loops) if all(at.get(d) == fixed[d] for d in loop_dims if d in fixed)]
    kept_loop = [d for d in loop_dims if d not in fixed]
    frame_index = tuple(int(fixed[d]) if d in fixed else slice(None) for d in frame_dims)
    out = None
    for i in wanted:
        frame = np.asarray(f.read_frame(i))
        if frame.shape != tuple(sizes[d] for d in frame_dims):
            return None
        plane = frame[frame_index]
        if out is None:
            out = np.zeros(tuple(sizes[d] for d in kept_loop) + plane.shape, dtype=plane.dtype)
        out[tuple(int(loops[i][d]) for d in kept_loop)] = plane
    if out is None:
        return None
    return out, tuple(kept_loop) + tuple(d for d in frame_dims if d not in fixed)


@contextmanager
def _open_nd2(p: Path) -> Iterator[Source]:
    nd2 = _module("nd2", p.suffix.lower())
    with nd2.ND2File(str(p)) as f:
        sizes = {str(k): int(v) for k, v in f.sizes.items()}
        voxel, unit = _nd2_voxel(f, "Z" in sizes)
        image = StoredImage(
            name="",
            dims=tuple(sizes),
            shape=tuple(sizes.values()),
            dtype=str(f.dtype),
            channel_names=_nd2_channel_names(f),
            voxel_size=voxel,
            unit=unit,
        )

        def fetch(_image: StoredImage, fixed: dict[str, int]) -> tuple[NDArray, tuple[str, ...]]:
            try:
                frames = _nd2_frames(f, sizes, fixed)
            except Exception as exc:  # an index this file does not have: the whole image is the fallback
                logger.debug("%s: frame-wise read failed (%s), reading the whole image", p, exc)
                frames = None
            return frames if frames is not None else _index_whole(np.asarray(f.asarray()), tuple(sizes), fixed)

        yield Source((image,), fetch)


# ----------------------------------------------------------------------------- Zeiss (.czi)
def _czi_channel_names(scene: Any) -> tuple[str, ...]:
    try:
        return _names(scene.channels)
    except Exception as exc:  # metadata an older czifile does not offer: the image still reads
        logger.debug("no channel names from the CZI metadata: %s", exc)
        return ()


@contextmanager
def _open_czi(p: Path) -> Iterator[Source]:
    czifile = _module("czi", p.suffix.lower())
    if not hasattr(czifile, "CziImage"):  # a release from before the 2026 rewrite
        raise ImportError(missing_message(p.suffix.lower(), "czifile", installed=str(getattr(czifile, "__version__", "?"))))
    with czifile.CziFile(str(p)) as czi:
        scenes = list(czi.scenes.values())
        images = []
        for scene in scenes:
            voxel, unit = _coord_voxel(scene, "m")  # CZI scaling is in metres
            images.append(
                StoredImage(
                    name=str(scene.name) if len(scenes) > 1 else "",
                    dims=tuple(str(d) for d in scene.dims),
                    shape=tuple(int(n) for n in scene.shape),
                    dtype=str(scene.dtype),
                    channel_names=_czi_channel_names(scene),
                    voxel_size=voxel,
                    unit=unit,
                    key=scene,
                )
            )

        def fetch(image: StoredImage, fixed: dict[str, int]) -> tuple[NDArray, tuple[str, ...]]:
            scene = image.key
            start = dict(zip(image.dims, scene.start))  # a selection is in the file's own coordinates
            chosen = {d: int(start.get(d, 0)) + int(i) for d, i in fixed.items() if d in image.dims}
            view = scene(**chosen) if chosen else scene
            return np.asarray(view.asarray()), tuple(str(d) for d in view.dims)

        yield Source(tuple(images), fetch)


# ----------------------------------------------------------------------------- Leica (.lif)
def _lif_voxel(coords: dict) -> tuple[tuple | None, str]:
    """LIF coordinates are in metres."""
    return _voxel_um(*(_to_um(_step(coords.get(d)), "m") for d in "XYZ"))


@contextmanager
def _open_lif(p: Path) -> Iterator[Source]:
    liffile = _module("lif", p.suffix.lower())
    with liffile.LifFile(str(p)) as lif:
        images = []
        for item in lif.images:
            coords = dict(getattr(item, "coords", {}) or {})
            voxel, unit = _lif_voxel(coords)
            channel = coords.get("C")
            images.append(
                StoredImage(
                    name=str(getattr(item, "path", "") or item.name),
                    dims=tuple(str(d) for d in item.dims),
                    shape=tuple(int(n) for n in item.shape),
                    dtype=str(item.dtype),
                    channel_names=_names(channel) if channel is not None else (),
                    voxel_size=voxel,
                    unit=unit,
                    spectral=("λ", "Λ"),
                    key=item,
                )
            )

        def fetch(image: StoredImage, fixed: dict[str, int]) -> tuple[NDArray, tuple[str, ...]]:
            item = image.key
            chosen = {d: int(i) for d, i in fixed.items() if d in image.dims}
            if chosen and hasattr(item, "frames"):  # partial reads: liffile 2026.2.15 and newer
                frames = item.frames(**chosen)
                return np.asarray(frames.asarray()), tuple(str(d) for d in frames.sizes)
            return _index_whole(np.asarray(item.asarray()), image.dims, chosen)

        yield Source(tuple(images), fetch)


# ----------------------------------------------------------------------------- Olympus (.oib, .oif)
def _olympus_number(value: object) -> float | None:
    """A number of an Olympus settings file. One written with a decimal comma arrives as text such
    as ``"0,207.0"`` (0.207) and is put right here."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip()
    candidates = [text]
    if "," in text:
        candidates.append((text[:-2] if text.endswith(".0") else text).replace(",", "."))
        candidates.append(text.replace(",", ""))
    for candidate in candidates:
        try:
            return float(candidate)
        except ValueError:
            continue
    return None


def _oif_axis_sizes(mainfile: Any) -> dict[str, float | None]:
    """Voxel size in micrometres per axis code, from the ``Axis <n> Parameters Common`` sections."""
    out: dict[str, float | None] = {}
    for section, values in mainfile.items():
        if not (str(section).startswith("Axis ") and str(section).endswith("Parameters Common")):
            continue
        code = str(values.get("AxisCode", "")).strip().upper()
        n = _olympus_number(values.get("MaxSize"))
        if code not in ("X", "Y", "Z") or not n or n < 1:
            continue
        start, end = _olympus_number(values.get("StartPosition")), _olympus_number(values.get("EndPosition"))
        interval = _olympus_number(values.get("Interval"))
        unit = values.get("UnitName", values.get("PixUnit", ""))
        if code == "Z":
            step = (
                interval
                if interval
                else (abs(end - start) / (n - 1) if n > 1 and start is not None and end is not None else None)
            )
        else:
            step = abs(end - start) / n if start is not None and end is not None else None
        out[code] = _to_um(step, unit)
    return out


def _oif_channel_names(mainfile: Any) -> tuple[str, ...]:
    found = []
    for section, values in mainfile.items():
        words = str(section).split()
        if len(words) == 3 and words[0] == "Channel" and words[1].isdigit() and words[2] == "Parameters":
            name = str(values.get("DyeName", "") or values.get("CH Name", "")).strip()
            found.append((int(words[1]), name))
    return tuple(name for _n, name in sorted(found))


def _oif_planes(oif: Any, dims: tuple[str, ...], shape: tuple[int, ...], fixed: dict[str, int]):
    """The planes ``fixed`` leaves, read from the TIFF file of each; ``None`` when the files are not
    indexed by the image's leading dimensions (the caller then reads the whole image).

    Each file is placed by the names of the dimensions its index counts along, not by their order:
    oiffile up to 2026.2.8 lists the files in file-name order (``C``, ``Z``) while it reports the
    image as the main file describes it (``Z``, ``C``).
    """
    sequence = oif.series[0]
    named = tuple(str(a) for a in getattr(sequence, "axes", "") or ())
    indices = list(getattr(sequence, "indices", ()) or ())
    files = list(sequence)
    lead = dims[: len(named)]
    if not named or sorted(lead) != sorted(named) or len(files) != len(indices):
        return None
    plane_dims, plane_shape = dims[len(lead) :], shape[len(lead) :]
    kept = [d for d in lead if d not in fixed]
    out = None
    for name, at in zip(files, indices):
        position = dict(zip(named, (int(i) for i in at)))
        if any(position[d] != fixed[d] for d in lead if d in fixed):
            continue
        plane = np.asarray(oif.asarray(name))
        if plane.shape != plane_shape:
            return None
        if out is None:  # a plane whose file is missing stays zero, as in the library's own read
            out = np.zeros(tuple(shape[dims.index(d)] for d in kept) + plane_shape, dtype=plane.dtype)
        out[tuple(position[d] for d in kept)] = plane
    return None if out is None else (out, tuple(kept) + plane_dims)


def _oif_whole(oif: Any, dims: tuple[str, ...], shape: tuple[int, ...], p: Path) -> NDArray:
    """The whole image in the order of ``dims``; see :func:`_oif_planes` for why that needs checking."""
    whole = np.asarray(oif.asarray())
    if whole.shape == shape:
        return whole
    named = tuple(str(a) for a in getattr(oif.series[0], "axes", "") or ())
    lead = dims[: len(named)]
    if sorted(lead) == sorted(named):
        moved = np.transpose(whole, [named.index(d) for d in lead] + list(range(len(named), whole.ndim)))
        if moved.shape == shape:
            return moved
    raise ValueError(f"{p}: the image read has shape {whole.shape}, its header says {shape} ({''.join(dims)})")


@contextmanager
def _open_oif(p: Path) -> Iterator[Source]:
    oiffile = _module("oif", p.suffix.lower())
    with oiffile.OifFile(str(p)) as oif:
        dims = tuple(str(a) for a in oif.axes)
        shape = tuple(int(n) for n in oif.shape)
        sizes = _oif_axis_sizes(oif.mainfile)
        voxel, unit = _voxel_um(sizes.get("X"), sizes.get("Y"), sizes.get("Z"))
        image = StoredImage(
            name="",
            dims=dims,
            shape=shape,
            dtype=str(oif.dtype),
            channel_names=_oif_channel_names(oif.mainfile),
            voxel_size=voxel,
            unit=unit,
            spectral=("L",),
        )

        def fetch(_image: StoredImage, fixed: dict[str, int]) -> tuple[NDArray, tuple[str, ...]]:
            try:
                planes = _oif_planes(oif, dims, shape, fixed)
            except Exception as exc:  # file names that do not map to planes: the whole image is the fallback
                logger.debug("%s: plane-wise read failed (%s), reading the whole image", p, exc)
                planes = None
            return planes if planes is not None else _index_whole(_oif_whole(oif, dims, shape, p), dims, fixed)

        yield Source((image,), fetch)


# ----------------------------------------------------------------------------- Olympus (.oir)
def _oir_channel_names(oir: Any, dims: tuple[str, ...]) -> tuple[str, ...]:
    if "C" in dims:
        try:
            ordered = sorted(oir.channels, key=lambda c: getattr(c, "order", 0))
            return tuple(str(c.name) for c in ordered)
        except Exception as exc:
            logger.debug("no channel names from the OIR metadata: %s", exc)
            return ()
    if "L" in dims:  # a lambda scan: the wavelength of each step names it
        try:
            unit = normalise_unit(dict(getattr(oir, "coord_units", {})).get("L", "nm")) or "nm"
            short = {"nanometer": "nm", "micrometer": "um"}.get(unit, unit)
            return tuple(f"{float(v):g} {short}" for v in oir.coords["L"])
        except Exception as exc:
            logger.debug("no wavelengths from the OIR metadata: %s", exc)
    return ()


@contextmanager
def _open_oir(p: Path) -> Iterator[Source]:
    oirfile = _module("oir", p.suffix.lower())
    with oirfile.OirFile(str(p)) as oir:
        dims = tuple(str(d) for d in oir.dims)
        voxel, unit = _coord_voxel(oir, None)
        image = StoredImage(
            name="",
            dims=dims,
            shape=tuple(int(n) for n in oir.shape),
            dtype=str(oir.dtype),
            channel_names=_oir_channel_names(oir, dims),
            voxel_size=voxel,
            unit=unit,
            spectral=("L",),
        )

        def fetch(_image: StoredImage, fixed: dict[str, int]) -> tuple[NDArray, tuple[str, ...]]:
            # oirfile reads an image whole; a large one goes through a temporary file, not through memory
            big = bool(fixed) and int(getattr(oir, "nbytes", 0)) > _MEMMAP_BYTES
            whole = oir.asarray(out="memmap") if big else oir.asarray()
            block, left = _index_whole(whole, dims, fixed)
            return np.array(block), left

        yield Source((image,), fetch)


# ----------------------------------------------------------------------------- dispatch
OPENERS: dict[str, Callable[[Path], Any]] = {
    "ims": _open_ims,
    "nd2": _open_nd2,
    "czi": _open_czi,
    "lif": _open_lif,
    "oif": _open_oif,
    "oir": _open_oir,
}


def describe(p: Path, kind: str, selection: VolumeSelection) -> VolumeLayout:
    """Layout of a vendor file's selected scene, from its header and directory (no voxel is read)."""
    with OPENERS[kind](p) as source:
        return describe_source(source, selection, p, kind)


def read(p: Path, kind: str, selection: VolumeSelection) -> tuple[NDArray, VolumeLayout]:
    """``(volume, layout)`` of a vendor file: the ``(nz, ny, nx)`` volume ``selection`` names."""
    with OPENERS[kind](p) as source:
        volume, layout = read_source(source, selection, p, kind)
        return np.array(volume), layout  # a copy: nothing may refer to the file once it is closed
