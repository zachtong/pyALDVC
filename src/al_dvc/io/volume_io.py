"""Volume file I/O: TIFF stacks (plain, ImageJ hyperstacks, OME-TIFF), MATLAB ``.mat``, NumPy, HDF5,
slice folders, and (optional readers) NIfTI, NRRD and DICOM series.

All loaders return ``(nz, ny, nx)`` arrays (``vol[z, y, x]``). A file that holds more than one volume
-- channels, time points, scenes -- gives the one named by ``channel=``, ``time=`` and ``scene=``
(each counting from 0; by default the first), and :func:`inspect_volume` tells what a file holds
without reading it. The axes of a file that does not name them are guessed from its shape; ``axes=``
overrides the guess. The format readers are in :mod:`al_dvc.io.readers`.

MATLAB ALDVC keeps volumes as ``vol(x, y, z)``. ``load_volume`` therefore
transposes ``.mat`` arrays with ``matlab_order=True`` (default for ``.mat``)
so the *same physical voxel* is addressed as ``vol[z, y, x]`` here.

Unicode-safe: every reader goes through ``pathlib`` / ``open`` rather than
C libraries that choke on non-ASCII Windows paths.
"""

from __future__ import annotations

import glob
import logging
import os
import time
from collections import OrderedDict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
from numpy.typing import NDArray

from ..core.data_structures import VOIRange
from . import readers
from .layout import VolumeLayout, VolumeSelection
from .readers import OPTIONAL_READERS, VOLUME_EXT, ReadRequest
from .readers import is_dicom_folder as _is_dicom_folder  # noqa: F401 -- the name callers and tests know
from .volume_ops import normalize_volume

__all__ = [
    "OPTIONAL_READERS",
    "SELECTION_KEYS",
    "VOLUME_EXT",
    "FileVolumeProvider",
    "VolumeShapeError",
    "clean_load_options",
    "inspect_volume",
    "load_volume",
    "load_volumes",
    "read_volume_shape",
    "resolve_volume_paths",
    "save_volume",
    "shape_text",
    "volume_info",
]

# A header read slower than this was a download (cloud drive) or a slow share: worth saying why the wait
SLOW_HEADER_READ_S = 2.0
SELECTION_KEYS = ("channel", "time", "scene", "axes")  # the loader options that choose a volume inside a file

logger = logging.getLogger(__name__)
_defaults_noted: set[tuple[str, str]] = set()  # (file, what was defaulted): each is said once per process


def _request(mat_key, matlab_order, slice_pattern, channel, time, scene, axes, deep: bool = False) -> ReadRequest:
    return ReadRequest(
        mat_key=mat_key,
        matlab_order=matlab_order,
        slice_pattern=slice_pattern,
        selection=VolumeSelection(channel=channel, time=time, scene=scene, axes=axes),
        deep=deep,
    )


def clean_load_options(options: object) -> dict:
    """The reader options in ``options`` (a mapping from a session, a configuration, a dialog) that
    :func:`load_volume` takes, checked: unknown keys and values of the wrong kind are dropped, so a
    file written by another version or by hand cannot make a frame unreadable."""
    if not isinstance(options, dict):
        return {}
    out: dict = {}
    for key in ("channel", "time", "scene"):
        value = options.get(key)
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool) and int(value) >= (-1 if key == "channel" else 0):
            out[key] = int(value)
    for key in ("axes", "mat_key", "slice_pattern"):
        value = options.get(key)
        if isinstance(value, str) and value.strip():
            out[key] = value.strip().upper() if key == "axes" else value
    if isinstance(options.get("matlab_order"), bool):
        out["matlab_order"] = options["matlab_order"]
    return out


def _note_defaults(p: Path, layout: VolumeLayout, sel: VolumeSelection) -> None:
    """Say, once per file, which volume was taken where the caller did not choose."""
    notes = []
    if layout.guessed and sel.axes is None:
        notes.append(f"axes read as {layout.axes} from the shape {layout.shape} (axes= overrides)")
    if layout.n_channels > 1 and sel.channel is None:
        what = "the luminance of its colour samples" if layout.is_colour else f"{layout.channel_label(0)} (channel=0)"
        notes.append(f"{layout.n_channels} channels, reading {what}")
    if layout.n_times > 1 and sel.time is None:
        notes.append(f"{layout.n_times} time points, reading the first (time=0)")
    if layout.n_scenes > 1 and sel.scene is None:
        notes.append(f"{layout.n_scenes} scenes, reading the first (scene=0)")
    text = "; ".join(notes)
    if text and (str(p), text) not in _defaults_noted:
        _defaults_noted.add((str(p), text))
        logger.warning("%s: %s", p.name, text)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def load_volume(
    path: str | os.PathLike,
    *,
    mat_key: str | None = None,
    matlab_order: bool | None = None,
    slice_pattern: str | None = None,
    dtype: np.dtype | None = None,
    channel: int | None = None,
    time: int | None = None,
    scene: int | None = None,
    axes: str | None = None,
) -> NDArray:
    """Load one volume as a ``(nz, ny, nx)`` array.

    Args:
        path: ``.tif/.tiff`` stack (plain, ImageJ hyperstack, OME-TIFF), ``.mat``, ``.npy``,
            ``.npz`` (first array), ``.h5/.hdf5`` (first 3-D dataset or ``mat_key``),
            ``.nii/.nii.gz`` (nibabel), ``.nrrd`` (pynrrd), a folder of 2-D slices (TIFF, PNG,
            BMP, JPEG; colour slices become luminance) or a folder of DICOM files (pydicom,
            stacked by InstanceNumber).
        mat_key: variable name inside a ``.mat`` file (default: ``vol`` or the
            first 3-D array); member of an ``.npz``; dataset path in an HDF5 file.
        matlab_order: if True, the file stores ``(x, y, z)`` and is transposed
            to ``(z, y, x)``. Defaults to True for ``.mat``, False otherwise.
        slice_pattern: glob for slice folders (default ``*``).
        dtype: optional cast (e.g. ``np.float32``) applied at the end.
        channel: channel of a multi-channel file, from 0 (default 0). A colour (RGB) image
            is read as its luminance unless a sample is named; ``-1`` asks for the luminance.
        time: time point of a time series, from 0 (default 0). For a MATLAB cell array of
            volumes (``vol{1}``, ``vol{2}``...) the element.
        scene: scene / series / position of a file that holds several, from 0 (default 0).
        axes: the role of each stored axis, one letter of ``TCZYXS`` per axis (e.g. ``"TZCYX"``),
            for a file that does not name its axes or names them wrongly.

    A file with several channels, time points or scenes that is read without choosing logs once
    which volume was taken. :func:`inspect_volume` tells what a file holds before it is read.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Volume not found: {p}")
    req = _request(mat_key, matlab_order, slice_pattern, channel, time, scene, axes)
    arr, layout = readers.read(p, req)
    _note_defaults(p, layout, req.selection)
    if readers.flips(readers.kind_of(p), req):
        arr = np.transpose(arr, (2, 1, 0))
    if dtype is not None:
        arr = arr.astype(dtype, copy=False)
    return np.ascontiguousarray(arr)


def inspect_volume(
    path: str | os.PathLike,
    *,
    mat_key: str | None = None,
    matlab_order: bool | None = None,
    slice_pattern: str | None = None,
    scene: int | None = None,
    axes: str | None = None,
    deep: bool = False,
) -> VolumeLayout | None:
    """What ``path`` holds, from its header alone: axes, channels and their names, time points,
    scenes, the voxel size it records. No voxel is read.

    Returns ``None`` when only reading can tell (a MATLAB v5 cell array, a struct, a DICOM folder) and
    for a format this package does not read; with ``deep`` a v5 cell array is read to find out (the
    whole variable: seconds for a large file). A cell array of volumes is described as a time series,
    ``T`` in front of the axes of one volume. Raises ``FileNotFoundError`` for a missing path and the
    reader's own error for a file it cannot open.

    The layout describes the stored array; :func:`read_volume_shape` gives the ``(nz, ny, nx)``
    shape :func:`load_volume` returns.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Volume not found: {p}")
    return readers.describe(p, _request(mat_key, matlab_order, slice_pattern, None, None, scene, axes, deep))


def resolve_volume_paths(spec: str | os.PathLike | Sequence[str | os.PathLike]) -> list[Path]:
    """Expand a glob / directory / list into a sorted list of volume paths."""
    if isinstance(spec, (str, os.PathLike)):
        s = str(spec)
        p = Path(s)
        if p.is_dir():
            files = sorted(q for q in p.iterdir() if q.suffix.lower() in VOLUME_EXT or q.name.lower().endswith(".nii.gz"))
            if not files:
                # a directory of directories (one slice folder per frame)?
                subdirs = sorted(q for q in p.iterdir() if q.is_dir())
                if subdirs:
                    return subdirs
                raise FileNotFoundError(f"No volumes found in {p}")
            return files
        if any(ch in s for ch in "*?["):
            files = sorted(Path(f) for f in glob.glob(s))
            if not files:
                raise FileNotFoundError(f"No files match '{s}'")
            return files
        return [p]
    return [Path(x) for x in spec]


def load_volumes(
    spec: str | os.PathLike | Sequence[str | os.PathLike],
    **kwargs,
) -> list[NDArray]:
    """Load every volume matched by ``spec`` (glob, folder or list), sorted."""
    return [load_volume(p, **kwargs) for p in resolve_volume_paths(spec)]


def save_volume(path: str | os.PathLike, vol: NDArray, *, matlab_order: bool = False) -> None:
    """Write a ``(nz, ny, nx)`` volume as TIFF stack, ``.npy`` or ``.mat``."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.asarray(vol)
    if matlab_order:
        arr = np.transpose(arr, (2, 1, 0))
    suffix = p.suffix.lower()
    if suffix in readers.TIFF_EXT:
        import tifffile

        tifffile.imwrite(str(p), np.ascontiguousarray(arr))
    elif suffix == ".npy":
        np.save(str(p), arr)
    elif suffix == ".mat":
        from scipy.io import savemat

        savemat(str(p), {"vol": arr}, do_compression=True)
    elif suffix in readers.HDF5_EXT:
        import h5py

        with h5py.File(str(p), "w") as f:
            f.create_dataset("volume", data=np.ascontiguousarray(arr), compression="gzip")
    else:
        raise ValueError(f"Unsupported output format '{suffix}'")


# ---------------------------------------------------------------------------
# Size from the header
# ---------------------------------------------------------------------------


class VolumeShapeError(ValueError):
    """The volumes (or masks) of a sequence do not all have the reference volume's shape."""


def shape_text(shape: Sequence[int], sep: str = " x ") -> str:
    """A ``(nz, ny, nx)`` shape the way a volume's size is read: ``nx x ny x nz`` (x, y, z, as ImageJ shows it)."""
    nz, ny, nx = (int(s) for s in shape)
    return f"{nx}{sep}{ny}{sep}{nz}"


def _mismatch_message(reference: Path, ref_shape: Sequence[int], problems: list[str]) -> str:
    return (
        f"volumes of different sizes: every volume and mask of a sequence must have the size of the reference "
        f"{reference.name}, {shape_text(ref_shape)} voxels (x, y, z); these differ:\n  " + "\n  ".join(problems)
    )


def read_volume_shape(
    path: str | os.PathLike,
    *,
    mat_key: str | None = None,
    matlab_order: bool | None = None,
    slice_pattern: str | None = None,
    dtype: np.dtype | None = None,
    channel: int | None = None,
    time: int | None = None,
    scene: int | None = None,
    axes: str | None = None,
) -> tuple[int, int, int] | None:
    """The ``(nz, ny, nx)`` shape :func:`load_volume` returns for ``path``, read from the file's header alone.

    Takes :func:`load_volume`'s options (``dtype``, ``channel`` and ``time`` do not change a shape and are
    ignored). No voxel is read,
    so a 4-GB scan is sized in milliseconds -- unless it sits on a cloud drive (Box Drive, OneDrive) that has
    not synced it yet: those download the whole file on the first read of any byte, 26-45 s for a 3.7-GB scan
    on Box Drive. Callers that must stay responsive read sizes off their main thread.

    Returns ``None`` when the header cannot tell: a DICOM folder, a MATLAB cell or struct, a missing optional
    reader, a header this reader does not understand. :func:`load_volume` then decides and reports.
    Raises ``FileNotFoundError`` when ``path`` does not exist.
    """
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Volume not found: {p}")
    req = _request(mat_key, matlab_order, slice_pattern, None, None, scene, axes)
    try:
        layout = readers.describe(p, req)
    except Exception as exc:  # an unreadable or unusual header: the load decides, and says why
        logger.debug("no size from the header of %s: %s", p, exc)
        return None
    if layout is None:
        return None
    shape = layout.volume_shape
    return shape[::-1] if readers.flips(readers.kind_of(p), req) else shape  # type: ignore[return-value]


def volume_info(path: str | os.PathLike, **load_kwargs) -> dict:
    """Shape/dtype/intensity summary of a volume file (loads it), with what the file holds where its
    header tells: axes, channels, time points, scenes, voxel size. ``load_kwargs`` are
    :func:`load_volume`'s options."""
    arr = load_volume(path, **load_kwargs)
    held: dict = {}
    try:
        keys = ("mat_key", "matlab_order", "slice_pattern", "scene", "axes")
        layout = inspect_volume(path, **{k: v for k, v in load_kwargs.items() if k in keys})
    except Exception as exc:  # the volume was read: a header that cannot be described is not an error here
        logger.debug("no layout for %s: %s", path, exc)
        layout = None
    if layout is not None:
        held = {
            "axes": layout.axes,
            "stored_shape": list(layout.shape),
            "axes_guessed": layout.guessed,
            "channels": layout.n_channels,
            "channel_names": [layout.channel_label(i) for i in range(layout.n_channels)],
            "time_points": layout.n_times,
            "scenes": layout.n_scenes,
            "voxel_size_xyz": None if layout.voxel_size is None else list(layout.voxel_size),
            "unit": layout.unit,
        }
    return {
        **held,
        "path": str(path),
        "shape_zyx": tuple(int(s) for s in arr.shape),
        "dtype": str(arr.dtype),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "mean": float(np.mean(arr, dtype=np.float64)),
        "std": float(np.std(arr, dtype=np.float64)),
        "nbytes": int(arr.nbytes),
    }


# ---------------------------------------------------------------------------
# Lazy (streaming) provider
# ---------------------------------------------------------------------------


def _per_volume_kwargs(load_kwargs, n: int) -> list[dict]:
    """``load_kwargs`` as one dict per volume: a single dict is shared, a sequence is taken as given."""
    if load_kwargs is None or isinstance(load_kwargs, dict):
        return [dict(load_kwargs or {}) for _ in range(n)]
    out = [dict(kw or {}) for kw in load_kwargs]
    if len(out) != n:
        raise ValueError(f"load_kwargs lists {len(out)} entries for {n} volumes")
    return out


class FileVolumeProvider:
    """Streams volumes from disk, normalising on demand with a bounded cache.

    Only ``cache_size`` normalised frames are resident at once (2 is enough
    for both accumulative and incremental tracking), and the raw arrays are
    never kept at all -- which is the whole point next to handing the pipeline a
    list of frames that something else is holding.

    ``mask_paths`` streams the masks the same way; ``masks`` passes arrays for
    the frames whose mask was drawn rather than read from a file, and wins over
    ``mask_paths`` where both are given.

    Every volume and mask must have the reference's shape. The sizes are read from
    the file headers when the provider is made (:func:`read_volume_shape`), so a
    sequence of different sizes is refused with :class:`VolumeShapeError` before
    anything is solved; it used to fail when the run reached the odd frame. A
    missing file raises ``FileNotFoundError`` at once for the same reason -- as a
    missing reference always did. On a cloud drive that has not synced the files,
    reading the headers downloads them before the first frame starts (the run
    reads them all anyway); a slow read is logged with the reason.

    ``load_kwargs`` are :func:`load_volume`'s options: one dict for every volume, or one per volume
    (a channel of each file, the time points of one file as the frames of the sequence).
    """

    def __init__(
        self,
        paths: Iterable[str | os.PathLike],
        voi: VOIRange | None = None,
        mask_paths: Iterable[str | os.PathLike | None] | None = None,
        cache_size: int = 2,
        load_kwargs: dict | Sequence[dict | None] | None = None,
        masks: list | None = None,
    ) -> None:
        self._paths = [Path(p) for p in paths]
        if not self._paths:
            raise ValueError("no volume paths given")
        self._mask_paths = [Path(p) if p is not None else None for p in mask_paths] if mask_paths else None
        if self._mask_paths is not None and len(self._mask_paths) != len(self._paths):
            raise ValueError("mask_paths must match the number of volumes")
        # masks drawn in the application have no file; they are held as arrays and take precedence
        self._masks = list(masks) if masks is not None else None
        if self._masks is not None and len(self._masks) != len(self._paths):
            raise ValueError("masks must match the number of volumes")
        self._kwargs = _per_volume_kwargs(load_kwargs, len(self._paths))
        # a mask file is one volume: it takes the reader options of its frame, not the channel or time point
        self._mask_kwargs = [{k: v for k, v in kw.items() if k not in SELECTION_KEYS} for kw in self._kwargs]
        self._cache: OrderedDict[int, NDArray[np.float32]] = OrderedDict()
        self._mask_cache: OrderedDict[int, NDArray[np.bool_] | None] = OrderedDict()
        self._cache_size = max(1, int(cache_size))
        # the headers first: a mismatch is refused before even the reference is read
        ref_header = read_volume_shape(self._paths[0], **self._kwargs[0])
        if ref_header is not None:
            self._check_shapes(ref_header)
        first = load_volume(self._paths[0], **self._kwargs[0])
        self._shape: tuple[int, int, int] = tuple(int(s) for s in first.shape)  # type: ignore[assignment]
        if ref_header is None:
            self._check_shapes(self._shape)
        elif ref_header != self._shape:  # the header misled; the others are checked when they are read
            logger.warning(
                "%s: the header says %s, the volume is %s; sizes are checked as the frames are read",
                self._paths[0].name,
                shape_text(ref_header),
                shape_text(self._shape),
            )
        self._voi = (voi or VOIRange()).clamp(self._shape)
        self._cache[0] = normalize_volume(first, self._voi)

    def _check_shapes(self, ref_shape: tuple[int, int, int]) -> None:
        """Raise :class:`VolumeShapeError` naming every volume and mask whose size is not ``ref_shape``.

        File sizes come from the headers; a file whose header cannot tell is checked when it is read.
        A drawn mask replaces the mask file of its frame, so it is the one checked there.
        """
        problems: list[str] = []
        for i, p in enumerate(self._paths[1:], start=1):
            shape = self._header_shape(p, self._kwargs[i])
            if shape is not None and shape != ref_shape:
                problems.append(f"{p.name}: {shape_text(shape)}")
        read: dict[Path, tuple[int, int, int] | None] = {}
        for i in range(len(self._paths)):
            drawn = self._masks[i] if self._masks is not None else None
            if drawn is not None:
                shape = tuple(int(s) for s in np.shape(drawn))
                if shape != ref_shape:
                    problems.append(f"mask of frame {i}: {shape_text(shape)}")
                continue
            path = self._mask_paths[i] if self._mask_paths is not None else None
            if path is None or path in read:
                continue
            read[path] = shape = self._header_shape(path, self._mask_kwargs[i])
            if shape is not None and shape != ref_shape:
                problems.append(f"mask {path.name}: {shape_text(shape)}")
        if problems:
            raise VolumeShapeError(_mismatch_message(self._paths[0], ref_shape, problems))

    def _header_shape(self, path: Path, kwargs: dict) -> tuple[int, int, int] | None:
        """:func:`read_volume_shape` with the provider's options; a slow read says why the run has not started."""
        t0 = time.perf_counter()
        shape = read_volume_shape(path, **kwargs)
        elapsed = time.perf_counter() - t0
        if elapsed >= SLOW_HEADER_READ_S:
            logger.info(
                "%s: its size took %.0f s to read; a cloud or network drive probably downloaded the whole file",
                path.name,
                elapsed,
            )
        return shape

    def __len__(self) -> int:
        return len(self._paths)

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._shape

    @property
    def clamped_voi(self) -> VOIRange:
        return self._voi

    @property
    def paths(self) -> list[Path]:
        return list(self._paths)

    def get_normalized(self, idx: int) -> NDArray[np.float32]:
        if idx in self._cache:
            self._cache.move_to_end(idx)
            return self._cache[idx]
        raw = load_volume(self._paths[idx], **self._kwargs[idx])
        if tuple(raw.shape) != self._shape:  # a file the header could not size, or one changed since
            raise VolumeShapeError(
                _mismatch_message(self._paths[0], self._shape, [f"{self._paths[idx].name}: {shape_text(raw.shape)}"])
            )
        vol = normalize_volume(raw, self._voi)
        self._cache[idx] = vol
        while len(self._cache) > self._cache_size:
            self._cache.popitem(last=False)
        return vol

    @property
    def has_masks(self) -> bool:
        """True when at least one frame has a mask, from paths or arrays, without reading any of them."""
        if self._masks is not None and any(m is not None for m in self._masks):
            return True
        return self._mask_paths is not None and any(p is not None for p in self._mask_paths)

    def get_mask(self, idx: int) -> NDArray[np.bool_] | None:
        if self._masks is not None and self._masks[idx] is not None:
            mask = np.asarray(self._masks[idx], dtype=bool)
            if mask.shape != self._shape:
                raise VolumeShapeError(
                    _mismatch_message(self._paths[0], self._shape, [f"mask of frame {idx}: {shape_text(mask.shape)}"])
                )
            return mask
        if self._mask_paths is None or self._mask_paths[idx] is None:
            return None
        if idx in self._mask_cache:
            self._mask_cache.move_to_end(idx)
            return self._mask_cache[idx]
        m = load_volume(self._mask_paths[idx], **self._mask_kwargs[idx])
        mask = np.asarray(m) > (127 if np.issubdtype(m.dtype, np.integer) and m.max() > 1 else 0)
        if mask.shape != self._shape:
            raise VolumeShapeError(
                _mismatch_message(self._paths[0], self._shape, [f"mask {self._mask_paths[idx].name}: {shape_text(mask.shape)}"])
            )
        self._mask_cache[idx] = mask
        while len(self._mask_cache) > self._cache_size:
            self._mask_cache.popitem(last=False)
        return mask
