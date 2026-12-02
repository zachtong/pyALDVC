"""The format readers behind :func:`al_dvc.io.load_volume`: a header and a volume per format.

Every format answers two questions through one pair of functions:

* :func:`describe` -- what does the file hold? A :class:`~al_dvc.io.layout.VolumeLayout` read from
  the header alone (no voxel), or ``None`` where only reading can tell (a MATLAB cell, a DICOM folder).
* :func:`read` -- the ``(nz, ny, nx)`` volume a :class:`ReadRequest` selects.

Both name the axes with the same rule (:func:`al_dvc.io.layout.resolve_axes`), so the size the header
gives is the size the read returns; ``tests/test_volume_shape.py`` holds that for every format.

Files that name their axes (TIFF with ImageJ or OME metadata, NIfTI, the microscope formats of
:mod:`al_dvc.io.vendor_readers`) are taken at their word. Arrays
that do not (NumPy, MATLAB, HDF5, NRRD) have them guessed from the shape, in ``ZYX`` order or, for a
MATLAB-ordered file, ``XYZ``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from . import vendor_readers
from .layout import VolumeLayout, VolumeSelection, resolve_axes, take_zyx
from .tiff_reader import normalise_unit, read_tiff, tiff_layout
from .vendor_readers import VENDOR_EXT, VENDOR_PACKAGES

logger = logging.getLogger(__name__)

TIFF_EXT = {".tif", ".tiff"}
SLICE_EXT = {".tif", ".tiff", ".png", ".bmp", ".jpg", ".jpeg"}
HDF5_EXT = {".h5", ".hdf5", ".hdf"}
NIFTI_EXT = {".nii", ".nii.gz"}
NRRD_EXT = {".nrrd", ".nhdr"}
DICOM_EXT = {".dcm", ".dicom", ""}
MICROSCOPY_EXT = set(VENDOR_EXT)  # Imaris, Nikon, Zeiss, Leica, Olympus: see vendor_readers
VOLUME_EXT = TIFF_EXT | {".mat", ".npy", ".npz"} | HDF5_EXT | NIFTI_EXT | NRRD_EXT | MICROSCOPY_EXT
OPTIONAL_READERS = {"nifti": "nibabel", "nrrd": "pynrrd", "dicom": "pydicom", **VENDOR_PACKAGES}
MAT_NAMES = ("vol", "Img", "img", "volume", "V", "data")  # the variables a .mat is searched for, in this order
_MAT_DTYPES = {"double": "float64", "single": "float32", "logical": "bool"}
_MAT_NUMERIC = {"double", "single", "int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64", "logical"}
_ARRAY_KINDS = {"npy", "npz", "hdf5", "mat"}  # arrays without axis names: MATLAB order renames their axes
_STACK_NDIMS = (4, 5)  # arrays with channels and/or time points


@dataclass(frozen=True)
class ReadRequest:
    """The options of :func:`al_dvc.io.load_volume` that decide what is read."""

    mat_key: str | None = None
    matlab_order: bool | None = None
    slice_pattern: str | None = None
    selection: VolumeSelection = field(default_factory=VolumeSelection)
    deep: bool = False  # describe: read the file when its header cannot tell (a MATLAB v5 cell array)


def kind_of(p: Path) -> str | None:
    """The reader of ``p``: ``folder``, ``hdf5``, ``nifti``, ``nrrd``, ``tiff``, ``mat``, ``npy``, ``npz``,
    or a microscope format (``ims``, ``nd2``, ``czi``, ``lif``, ``oif``, ``oir``)."""
    if p.is_dir():
        return "folder"
    suffix = p.suffix.lower()
    if suffix in HDF5_EXT:
        return "hdf5"
    if p.name.lower().endswith(".nii.gz") or suffix == ".nii":
        return "nifti"
    if suffix in NRRD_EXT:
        return "nrrd"
    if suffix in TIFF_EXT:
        return "tiff"
    if suffix in (".mat", ".npy", ".npz"):
        return suffix[1:]
    return VENDOR_EXT.get(suffix)


def matlab_order_of(kind: str | None, req: ReadRequest) -> bool:
    """``req.matlab_order``, defaulting to True for ``.mat`` and False for everything else."""
    return (kind == "mat") if req.matlab_order is None else bool(req.matlab_order)


def flips(kind: str | None, req: ReadRequest) -> bool:
    """Whether the volume a reader returns is transposed ``(2, 1, 0)`` at the end.

    Arrays without axis names take MATLAB order into their axis names instead (an ``XYZ`` array comes
    out as ``ZYX`` by itself), and so does anything the caller named with ``axes=``. For the formats
    that know their axes, ``matlab_order=True`` keeps meaning what it always did: transpose the result.
    """
    if kind in _ARRAY_KINDS or req.selection.axes:
        return False
    return matlab_order_of(kind, req)


def optional_module(module: str, kind: str):
    try:
        return __import__(module)
    except ImportError as exc:
        pkg = OPTIONAL_READERS[kind]
        raise ImportError(f"reading {kind} volumes needs the optional package '{pkg}': pip install {pkg}") from exc


def _array_layout(shape, dtype, req: ReadRequest, xyz: bool, source: str) -> VolumeLayout:
    axes, guessed = resolve_axes(None, shape, "XYZ" if xyz else "ZYX", override=req.selection.axes)
    return VolumeLayout(axes=axes, shape=tuple(int(s) for s in shape), dtype=str(dtype), source=source, guessed=guessed)


def _single_scene(req: ReadRequest, p: Path) -> None:
    scene = req.selection.scene
    if scene:
        raise ValueError(f"{p}: scene {scene + 1} requested, the file has 1 scene")


# ----------------------------------------------------------------------------- NumPy
def _npy_header(fh) -> tuple[tuple[int, ...], str] | None:
    """``(shape, dtype)`` from a ``.npy`` header, ``fh`` at its magic string; ``None`` for a format
    version without a public header reader."""
    from numpy.lib import format as npy_format

    version = npy_format.read_magic(fh)
    readers = {(1, 0): npy_format.read_array_header_1_0, (2, 0): npy_format.read_array_header_2_0}
    if version not in readers:
        return None
    shape, _fortran, dtype = readers[version](fh)
    return tuple(int(s) for s in shape), str(dtype)


def _npz_header(path: Path, key: str | None) -> tuple[tuple[int, ...], str] | None:
    """Header of the member ``load_volume`` reads (``key``, else the first), resolved as ``np.load``'s archive does."""
    import zipfile

    with zipfile.ZipFile(str(path)) as zf:
        names = zf.namelist()
        files = [n[:-4] if n.endswith(".npy") else n for n in names]
        if not files:
            return None
        key = key or files[0]
        member = key if key in names else (key + ".npy" if key in files else None)
        if member is None:
            return None
        with zf.open(member) as fh:
            return _npy_header(fh)


def _describe_npy(p: Path, req: ReadRequest, xyz: bool) -> VolumeLayout | None:
    with open(p, "rb") as fh:
        head = _npy_header(fh)
    return None if head is None else _array_layout(head[0], head[1], req, xyz, "npy")


def _read_npy(p: Path, req: ReadRequest, xyz: bool) -> tuple[NDArray, VolumeLayout]:
    with open(p, "rb") as fh:
        head = _npy_header(fh)
    if head is not None and len(head[0]) in _STACK_NDIMS:  # several volumes in one file: map it, copy the one asked for
        mapped = np.load(str(p), mmap_mode="r")
        layout = _array_layout(mapped.shape, mapped.dtype, req, xyz, "npy")
        vol = np.array(take_zyx(mapped, layout, req.selection))
        del mapped
        return vol, layout
    arr = np.load(str(p), mmap_mode=None)
    layout = _array_layout(arr.shape, arr.dtype, req, xyz, "npy")
    return take_zyx(arr, layout, req.selection), layout


def _describe_npz(p: Path, req: ReadRequest, xyz: bool) -> VolumeLayout | None:
    head = _npz_header(p, req.mat_key)
    return None if head is None else _array_layout(head[0], head[1], req, xyz, "npz")


def _read_npz(p: Path, req: ReadRequest, xyz: bool) -> tuple[NDArray, VolumeLayout]:
    with np.load(str(p)) as z:
        key = req.mat_key or (z.files[0] if z.files else None)
        if key is None:
            raise ValueError(f"{p}: empty .npz archive")
        arr = z[key]
    layout = _array_layout(arr.shape, arr.dtype, req, xyz, "npz")
    return take_zyx(arr, layout, req.selection), layout


# ----------------------------------------------------------------------------- HDF5
def _hdf5_dataset(f, key: str | None, p: Path):
    """The dataset read from an HDF5 file: ``key``, else the first 3-D one, else the first with four or
    five axes (channels, time points)."""
    import h5py

    if key is not None:
        if key not in f:
            raise KeyError(f"{p}: no dataset '{key}'")
        obj = f[key]
        if not isinstance(obj, h5py.Dataset):
            raise KeyError(f"{p}: '{key}' is a group, not a dataset")
        return obj
    found: dict[int, str] = {}

    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and obj.dtype.kind in "biuf":
            found.setdefault(4 if obj.ndim in _STACK_NDIMS else obj.ndim, name)

    f.visititems(visit)
    name = found.get(3, found.get(4))
    if name is None:
        raise ValueError(f"{p}: no 3-D dataset found (pass mat_key=<dataset path>)")
    return f[name]


def _describe_hdf5(p: Path, req: ReadRequest, xyz: bool) -> VolumeLayout:
    import h5py

    with h5py.File(str(p), "r") as f:
        ds = _hdf5_dataset(f, req.mat_key, p)
        return _array_layout(ds.shape, ds.dtype, req, xyz, "hdf5")


def _read_hdf5(p: Path, req: ReadRequest, xyz: bool) -> tuple[NDArray, VolumeLayout]:
    import h5py

    with h5py.File(str(p), "r") as f:
        ds = _hdf5_dataset(f, req.mat_key, p)
        layout = _array_layout(ds.shape, ds.dtype, req, xyz, "hdf5")
        return np.asarray(take_zyx(ds, layout, req.selection)), layout  # one hyperslab: the selected volume only


# ----------------------------------------------------------------------------- MATLAB
def pick_mat_name(ndims: dict[str, int], key: str | None, cells: frozenset[str] = frozenset()) -> str | None:
    """The variable read from a ``.mat``, from the variables' dimension counts.

    ``key``; else the first of :data:`MAT_NAMES`; else the first 3-D array; else the first array with
    channels or time points (four or five axes); else the first cell array (``cells``).
    """
    if key is not None:
        return key if key in ndims else None
    for name in MAT_NAMES:
        if name in ndims:
            return name
    for wanted in ((3,), _STACK_NDIMS):
        hit = next((name for name, nd in ndims.items() if nd in wanted and name not in cells), None)
        if hit is not None:
            return hit
    return next((name for name in ndims if name in cells), None)


def _mat_variable(names: dict[str, int], key: str | None, cells: frozenset[str], p: Path) -> str:
    name = pick_mat_name(names, key, cells)
    if name is None:
        if key is not None:
            raise KeyError(f"{p}: variable '{key}' not found (available: {sorted(names)})")
        raise ValueError(f"{p}: no 3-D array found (variables: {sorted(names)})")
    return name


def _cell_element(items: list, req: ReadRequest, p: Path):
    """Element ``time`` of a MATLAB cell array of volumes (``vol{1}``, ``vol{2}``...), and the request without it."""
    time = req.selection.time or 0
    if time >= len(items):
        raise ValueError(f"{p}: time point {time + 1} requested, the cell array holds {len(items)} volume(s)")
    return items[time], replace(req, selection=replace(req.selection, time=None, axes=_element_axes(req.selection.axes)))


def _element_axes(axes: str | None) -> str | None:
    """The axes of one element of a cell array, from axes that may name the cells first: a cell array is
    described as ``T`` + the element's axes (:func:`_cell_layout`), so that is what a user edits."""
    return axes[1:] if axes and axes[0] == "T" and "T" not in axes[1:] else axes


def _cell_layout(count: int, shape, dtype, req: ReadRequest, xyz: bool, source: str) -> VolumeLayout | None:
    """A cell array of ``count`` volumes as a time series: ``T`` in front of the element's axes.
    ``None`` when an element has a time axis of its own (nothing this package reads that way)."""
    element = _array_layout(
        shape, dtype, replace(req, selection=replace(req.selection, axes=_element_axes(req.selection.axes))), xyz, source
    )
    if "T" in element.axes:
        return None
    return VolumeLayout(
        axes="T" + element.axes, shape=(int(count), *element.shape), dtype=element.dtype, source=source, guessed=element.guessed
    )


def _mat73_datasets(h5) -> dict:
    """Variables of a v7.3 file, top level and one group down, in file order; MATLAB's own groups are skipped."""
    import h5py

    out = {}
    for k in h5.keys():
        if k.startswith("#"):  # '#refs#', '#subsystem#': storage of cells and objects, not variables
            continue
        obj = h5[k]
        if isinstance(obj, h5py.Dataset):
            out[k] = obj
        elif isinstance(obj, h5py.Group):
            for k2 in obj.keys():
                if isinstance(obj[k2], h5py.Dataset):
                    out[f"{k}/{k2}"] = obj[k2]
    return out


def _describe_mat(p: Path, req: ReadRequest, xyz: bool) -> VolumeLayout | None:
    """``None`` for a cell, a struct or anything else whose content is only known once read."""
    try:
        from scipy.io import whosmat

        listing = whosmat(str(p))
    except NotImplementedError:  # v7.3 is HDF5
        return _describe_mat73(p, req, xyz)
    variables = {name: (tuple(int(s) for s in shape), mclass) for name, shape, mclass in listing}
    cells = frozenset(k for k, v in variables.items() if v[1] == "cell")
    name = pick_mat_name({k: len(v[0]) for k, v in variables.items()}, req.mat_key, cells)
    if name is None:
        return None
    shape, mclass = variables[name]
    if mclass == "cell" and req.deep:  # the elements' sizes are not in the listing: the variable is read
        from scipy.io import loadmat

        items = [np.asarray(v) for v in loadmat(str(p), variable_names=[name])[name].ravel()]
        if not items or items[0].dtype.kind not in "biuf":
            return None
        return _cell_layout(len(items), items[0].shape, items[0].dtype, req, xyz, "mat/cell")
    if mclass not in _MAT_NUMERIC:
        return None
    return _array_layout(shape, _MAT_DTYPES.get(mclass, mclass), req, xyz, "mat")


def _describe_mat73(p: Path, req: ReadRequest, xyz: bool) -> VolumeLayout | None:
    import h5py

    with h5py.File(str(p), "r") as h5:
        datasets = _mat73_datasets(h5)
        cells = frozenset(k for k, d in datasets.items() if d.dtype.kind == "O")
        name = pick_mat_name({k: d.ndim for k, d in datasets.items()}, req.mat_key, cells)
        if name is None:
            return None
        ds = datasets[name]
        if ds.dtype.kind == "O" and ds.size:  # a cell array: the first element's header tells the size of a volume
            first = h5[ds[()].ravel()[0]]
            if not isinstance(first, h5py.Dataset) or first.dtype.kind not in "biuf":
                return None
            return _cell_layout(ds.size, first.shape[::-1], first.dtype, req, xyz, "mat/v7.3 cell")
        if ds.dtype.kind not in "biuf":  # structs, strings
            return None
        return _array_layout(ds.shape[::-1], ds.dtype, req, xyz, "mat/v7.3")  # stored reversed: see _read_mat73


def _read_mat(p: Path, req: ReadRequest, xyz: bool) -> tuple[NDArray, VolumeLayout]:
    try:
        from scipy.io import loadmat

        data = loadmat(str(p))
    except NotImplementedError:
        return _read_mat73(p, req, xyz)
    candidates = {k: v for k, v in data.items() if not k.startswith("__") and isinstance(v, np.ndarray)}
    cells = frozenset(k for k, v in candidates.items() if v.dtype == object)
    arr = candidates[_mat_variable({k: v.ndim for k, v in candidates.items()}, req.mat_key, cells, p)]
    if arr.dtype == object:  # MATLAB cell arrays (vol{1}) come back as object arrays
        arr, req = _cell_element(list(arr.ravel()), req, p)
        while isinstance(arr, np.ndarray) and arr.dtype == object:
            arr = arr.ravel()[0]
    arr = np.asarray(arr)
    layout = _array_layout(arr.shape, arr.dtype, req, xyz, "mat")
    return take_zyx(arr, layout, req.selection), layout


def _read_mat73(p: Path, req: ReadRequest, xyz: bool) -> tuple[NDArray, VolumeLayout]:
    """A v7.3 file is HDF5, and stores a MATLAB array with its axes reversed (the C order of MATLAB's
    column-major layout): an ``(x, y, z)`` array is a ``(z, y, x)`` dataset. The layout is the MATLAB
    array's; the dataset is indexed with its mirror image, so only the selected volume is read."""
    import h5py

    with h5py.File(str(p), "r") as h5:
        datasets = _mat73_datasets(h5)
        cells = frozenset(k for k, d in datasets.items() if d.dtype.kind == "O")
        ds = datasets[_mat_variable({k: d.ndim for k, d in datasets.items()}, req.mat_key, cells, p)]
        if ds.dtype.kind == "O":  # a cell array: object references to its elements
            ref, req = _cell_element(list(ds[()].ravel()), req, p)
            ds = h5[ref]
        if ds.dtype.kind not in "biuf":
            raise ValueError(f"{p}: the variable is not a numeric array (dtype {ds.dtype})")
        layout = _array_layout(ds.shape[::-1], ds.dtype, req, xyz, "mat/v7.3")
        stored = VolumeLayout(axes=layout.axes[::-1], shape=ds.shape)
        return np.asarray(take_zyx(ds, stored, req.selection)), layout


# ----------------------------------------------------------------------------- NIfTI, NRRD
def _nifti_layout(img, req: ReadRequest) -> VolumeLayout:
    """NIfTI stores ``(x, y, z, t, channel)``; its header carries the voxel size."""
    shape = tuple(int(s) for s in img.shape)
    axes, _ = resolve_axes("XYZTC"[: len(shape)], shape, "XYZ", override=req.selection.axes)
    voxel, unit = None, ""
    try:
        zooms = [float(z) for z in img.header.get_zooms()[:3]]
        unit = normalise_unit(img.header.get_xyzt_units()[0])
        if unit and unit != "unknown" and len(zooms) == 3 and all(z > 0 for z in zooms):
            voxel = (zooms[0], zooms[1], zooms[2])
        else:
            unit = ""
    except Exception as exc:  # an unusual header: the volume still reads
        logger.debug("no voxel size from the NIfTI header: %s", exc)
        voxel, unit = None, ""
    return VolumeLayout(axes=axes, shape=shape, dtype=str(img.get_data_dtype()), voxel_size=voxel, unit=unit, source="nifti")


def _describe_nifti(p: Path, req: ReadRequest) -> VolumeLayout:
    return _nifti_layout(optional_module("nibabel", "nifti").load(str(p)), req)


def _read_nifti(p: Path, req: ReadRequest) -> tuple[NDArray, VolumeLayout]:
    img = optional_module("nibabel", "nifti").load(str(p))
    layout = _nifti_layout(img, req)
    return take_zyx(np.asarray(img.dataobj), layout, req.selection), layout


def _nrrd_layout(sizes, dtype, req: ReadRequest) -> VolumeLayout:
    shape = tuple(int(v) for v in sizes)
    axes, guessed = resolve_axes(None, shape, "XYZ", override=req.selection.axes)  # pynrrd reads Fortran order
    return VolumeLayout(axes=axes, shape=shape, dtype=str(dtype), source="nrrd", guessed=guessed)


def _describe_nrrd(p: Path, req: ReadRequest) -> VolumeLayout:
    header = optional_module("nrrd", "nrrd").read_header(str(p))
    return _nrrd_layout(header["sizes"], header.get("type", ""), req)


def _read_nrrd(p: Path, req: ReadRequest) -> tuple[NDArray, VolumeLayout]:
    arr, _header = optional_module("nrrd", "nrrd").read(str(p))
    arr = np.asarray(arr)
    layout = _nrrd_layout(arr.shape, arr.dtype, req)
    return take_zyx(arr, layout, req.selection), layout


# ----------------------------------------------------------------------------- folders: DICOM, slices
def is_dicom_folder(folder: Path) -> bool:
    files = [p for p in folder.iterdir() if p.is_file()]
    if not files:
        return False
    if any(p.suffix.lower() in SLICE_EXT for p in files):
        return False
    if any(p.suffix.lower() in {".dcm", ".dicom"} for p in files):
        return True
    try:
        with open(files[0], "rb") as fh:
            fh.seek(128)
            return fh.read(4) == b"DICM"
    except OSError:
        return False


def _read_dicom_folder(folder: Path) -> NDArray:
    """A folder of single-slice DICOM files, stacked by InstanceNumber (else by slice position, else by name)."""
    pydicom = optional_module("pydicom", "dicom")
    files = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in DICOM_EXT)
    datasets = []
    for p in files:
        try:
            ds = pydicom.dcmread(str(p), force=True)
        except Exception:
            continue
        if hasattr(ds, "pixel_array"):
            datasets.append((p, ds))
    if not datasets:
        raise FileNotFoundError(f"No DICOM slices in {folder}")

    def order(item):
        p, ds = item
        num = getattr(ds, "InstanceNumber", None)
        pos = getattr(ds, "ImagePositionPatient", None)
        return (0, float(num), "") if num is not None else ((1, float(pos[2]), "") if pos is not None else (2, 0.0, p.name))

    datasets.sort(key=order)
    slices = [np.asarray(ds.pixel_array) for _p, ds in datasets]
    shapes = {s.shape for s in slices}
    if len(shapes) != 1:
        raise ValueError(f"{folder}: DICOM slices have inconsistent shapes {sorted(shapes)}")
    return np.stack(slices, axis=0)


def _read_slice(path: Path) -> NDArray:
    if path.suffix.lower() in TIFF_EXT:
        import tifffile

        arr = tifffile.imread(str(path))
    else:
        from PIL import Image

        with Image.open(path) as im:
            arr = np.asarray(im)
    if arr.ndim == 3:
        if arr.shape[-1] in (3, 4):  # colour slice: ITU-R 601 luminance, alpha ignored
            rgb = arr[..., :3].astype(np.float32)
            arr = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
        else:
            arr = arr[..., 0]
    if arr.ndim != 2:
        raise ValueError(f"{path}: expected a 2-D slice, got shape {arr.shape}")
    return arr


def _slice_files(folder: Path, pattern: str | None) -> list[Path]:
    return sorted(p for p in folder.glob(pattern or "*") if p.suffix.lower() in SLICE_EXT)


def _read_slices(folder: Path, pattern: str | None) -> NDArray:
    files = _slice_files(folder, pattern)
    if not files:
        raise FileNotFoundError(f"No slice images matching '{pattern or '*'}' in {folder}")
    slices = [_read_slice(p) for p in files]
    shapes = {s.shape for s in slices}
    if len(shapes) != 1:
        raise ValueError(f"{folder}: slices have inconsistent shapes {sorted(shapes)}")
    return np.stack(slices, axis=0)


def _slices_shape(folder: Path, pattern: str | None) -> tuple[int, ...] | None:
    """Slice count by the first slice's size: :func:`_read_slices` insists that every slice has that size."""
    files = _slice_files(folder, pattern)
    if not files:
        return None
    first = files[0]
    if first.suffix.lower() in TIFF_EXT:
        import tifffile

        with tifffile.TiffFile(str(first)) as tf:
            s = tuple(int(v) for v in tf.series[0].shape) if tf.series else ()
    else:
        from PIL import Image

        with Image.open(first) as im:
            width, height = im.size
            s = (height, width)
    if len(s) == 3:
        s = s[:2]  # colour becomes luminance, another third axis loses all but its first plane (_read_slice)
    return (len(files), *s) if len(s) == 2 else None


def _describe_folder(p: Path, req: ReadRequest) -> VolumeLayout | None:
    if is_dicom_folder(p):
        return None  # only reading the series tells how many slices it holds
    shape = _slices_shape(p, req.slice_pattern)
    return None if shape is None else VolumeLayout(axes="ZYX", shape=shape, source="slices")


def _read_folder(p: Path, req: ReadRequest) -> tuple[NDArray, VolumeLayout]:
    dicom = is_dicom_folder(p)
    arr = _read_dicom_folder(p) if dicom else _read_slices(p, req.slice_pattern)
    layout = VolumeLayout(axes="ZYX", shape=arr.shape, dtype=str(arr.dtype), source="dicom" if dicom else "slices")
    return take_zyx(arr, layout, req.selection), layout


# ----------------------------------------------------------------------------- dispatch
def describe(p: Path, req: ReadRequest) -> VolumeLayout | None:
    """Layout of what :func:`read` would index, from the header alone; ``None`` when the header cannot tell.

    Raises for a file the reader cannot open at all; :func:`al_dvc.io.read_volume_shape` turns that
    into ``None`` as well, :func:`al_dvc.io.inspect_volume` lets it through.
    """
    kind = kind_of(p)
    xyz = matlab_order_of(kind, req)
    if kind == "tiff":
        return tiff_layout(p, req.selection.scene, req.selection.axes)
    if kind in vendor_readers.OPENERS:
        return vendor_readers.describe(p, kind, req.selection)
    if kind is not None:
        _single_scene(req, p)
    if kind == "folder":
        return _describe_folder(p, req)
    if kind == "hdf5":
        return _describe_hdf5(p, req, xyz)
    if kind == "nifti":
        return _describe_nifti(p, req)
    if kind == "nrrd":
        return _describe_nrrd(p, req)
    if kind == "mat":
        return _describe_mat(p, req, xyz)
    if kind == "npy":
        return _describe_npy(p, req, xyz)
    if kind == "npz":
        return _describe_npz(p, req, xyz)
    return None


def read(p: Path, req: ReadRequest) -> tuple[NDArray, VolumeLayout]:
    """``(volume, layout)``: the ``(nz, ny, nx)`` volume ``req`` selects (before :func:`flips`) and the
    layout of the array it was taken from."""
    kind = kind_of(p)
    xyz = matlab_order_of(kind, req)
    if kind == "tiff":
        layout = tiff_layout(p, req.selection.scene, req.selection.axes)
        return read_tiff(p, layout, req.selection), layout
    if kind in vendor_readers.OPENERS:
        return vendor_readers.read(p, kind, req.selection)
    if kind is not None:
        _single_scene(req, p)
    if kind == "folder":
        return _read_folder(p, req)
    if kind == "hdf5":
        return _read_hdf5(p, req, xyz)
    if kind == "nifti":
        return _read_nifti(p, req)
    if kind == "nrrd":
        return _read_nrrd(p, req)
    if kind == "mat":
        return _read_mat(p, req, xyz)
    if kind == "npy":
        return _read_npy(p, req, xyz)
    if kind == "npz":
        return _read_npz(p, req, xyz)
    raise ValueError(f"Unsupported volume format '{p.suffix.lower()}' ({p}).")
