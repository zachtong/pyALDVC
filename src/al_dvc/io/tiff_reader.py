"""TIFF volumes with their axes: ImageJ hyperstacks, OME-TIFF, plain and RGB stacks.

``tifffile`` names the axes of every series it finds (``TZCYX`` for an ImageJ hyperstack, the
``DimensionOrder`` of an OME-TIFF, ``Q`` / ``I`` for pages nothing describes); :func:`tiff_layout`
turns that into a :class:`~al_dvc.io.layout.VolumeLayout` together with the channel names and the
voxel size the file records, from the header alone. :func:`read_tiff` then reads the pages of the
selected channel and time point only, so one channel of a 20-GB time series costs one volume.
"""

from __future__ import annotations

import logging
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from .layout import VolumeLayout, VolumeSelection, resolve_axes, selection_index, take_zyx

__all__ = ["normalise_unit", "read_tiff", "tiff_layout"]

logger = logging.getLogger(__name__)

_MICRO = ("µ", "μ")  # micro sign, Greek mu
_UNIT_NAMES = {"micron": "um", "microns": "um", "micrometer": "um", "micrometre": "um", "um": "um", "nm": "nm", "mm": "mm"}
_UNIT_NAMES.update({"cm": "cm", "m": "m", "inch": "inch", "pixel": "", "pixels": "", "px": "", "voxel": "", "": ""})


def normalise_unit(unit: object) -> str:
    """A length unit as the application writes it: ASCII, ``um`` for every spelling of micrometre."""
    text = str(unit or "").strip()
    for micro in _MICRO:
        text = text.replace(micro, "u")
    text = text.replace("\\u00B5", "u").replace("\\u00b5", "u")
    return _UNIT_NAMES.get(text.lower(), text)


def _positive(value: object) -> float | None:
    try:
        number = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) and number > 0 else None


def _imagej_scale(tf, series) -> tuple[tuple[float | None, float | None, float | None] | None, str]:
    """Voxel size ``(x, y, z)`` of an ImageJ TIFF: the resolution tags (pixels per unit) and ``spacing``."""
    meta = tf.imagej_metadata or {}
    unit = normalise_unit(meta.get("unit", ""))
    page = series.keyframe
    sizes: list[float | None] = []
    for tag in ("XResolution", "YResolution"):
        value = page.tags.get(tag)
        size = None
        if value is not None:
            try:
                num, den = value.value
                size = _positive(den / num) if num else None
            except (TypeError, ValueError, ZeroDivisionError):
                size = None
        sizes.append(size)
    sizes.append(_positive(meta.get("spacing")))
    if not unit:  # "pixel", or nothing: the numbers are not lengths
        return None, ""
    if all(s is None for s in sizes):
        return None, ""
    return (sizes[0], sizes[1], sizes[2]), unit


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _ome_details(xml: str, scene: int) -> tuple[tuple[str, ...], tuple | None, str]:
    """``(channel names, voxel size (x, y, z), unit)`` of image ``scene`` of an OME-XML block."""
    try:
        root = ET.fromstring(xml)
    except ET.ParseError:
        return (), None, ""
    images = [el for el in root if _local(el.tag) == "Image"]
    if not images:
        return (), None, ""
    image = images[scene] if scene < len(images) else images[0]
    pixels = next((el for el in image if _local(el.tag) == "Pixels"), None)
    if pixels is None:
        return (), None, ""
    names = tuple(str(el.get("Name") or "") for el in pixels if _local(el.tag) == "Channel")
    sizes = tuple(_positive(pixels.get(f"PhysicalSize{a}")) for a in "XYZ")
    units = {normalise_unit(pixels.get(f"PhysicalSize{a}Unit", "um")) for a, s in zip("XYZ", sizes) if s is not None}
    if all(s is None for s in sizes) or len(units) != 1:  # none recorded, or mixed units: not worth guessing
        return names, None, ""
    return names, sizes, units.pop()


def _series(tf, scene: int | None, path: Path):
    series = list(tf.series)
    if not series:
        raise ValueError(f"{path}: no image found in this TIFF")
    index = 0 if scene is None else int(scene)
    if index >= len(series):
        raise ValueError(f"{path}: scene {index + 1} requested, the file has {len(series)} scene(s)")
    return series, index


def tiff_layout(path: Path, scene: int | None = None, axes: str | None = None) -> VolumeLayout:
    """Layout of one series of a TIFF, from its header (no pixel is read)."""
    import tifffile

    with tifffile.TiffFile(str(path)) as tf:
        series, index = _series(tf, scene, path)
        s = series[index]
        shape = tuple(int(v) for v in s.shape)
        resolved, guessed = resolve_axes(s.axes, shape, override=axes)
        names: tuple[str, ...] = ()
        voxel, unit = None, ""
        if tf.is_ome and tf.ome_metadata:
            names, voxel, unit = _ome_details(tf.ome_metadata, index)
        elif tf.is_imagej:
            voxel, unit = _imagej_scale(tf, s)
        scenes = tuple((sr.name or f"series {i + 1}") for i, sr in enumerate(series)) if len(series) > 1 else ()
        n_channels = shape[resolved.index("C")] if "C" in resolved else 0
        return VolumeLayout(
            axes=resolved,
            shape=shape,
            dtype=str(s.dtype),
            channel_names=names if len(names) == n_channels else (),  # names that do not match the axis are dropped
            voxel_size=voxel,
            unit=unit,
            scenes=scenes,
            scene=index,
            source=f"tiff/{s.kind or 'generic'}",
            guessed=guessed,
        )


def _page_numbers(lead_shape: tuple[int, ...], lead_index: tuple) -> tuple[NDArray[np.int64], tuple[int, ...]]:
    """Page numbers (C order over the leading axes) of the selected planes, and the shape they fill."""
    ranges = [np.array([i]) if isinstance(i, int) else np.arange(n) for i, n in zip(lead_index, lead_shape)]
    kept = tuple(len(r) for r, i in zip(ranges, lead_index) if not isinstance(i, int))
    if not ranges:
        return np.zeros(1, dtype=np.int64), ()
    grid = np.meshgrid(*ranges, indexing="ij")
    return np.ravel_multi_index([g.ravel() for g in grid], lead_shape).astype(np.int64), kept


def _read_planes(tf, s, layout: VolumeLayout, index: tuple) -> tuple[NDArray, str] | None:
    """The selected planes read page by page, with the axes they come back in; ``None`` when the
    series is not stored one page per plane (the caller then maps or reads the whole series)."""
    page_shape = tuple(int(v) for v in s.keyframe.shape)
    n_lead = len(layout.shape) - len(page_shape)
    if n_lead < 0 or layout.shape[n_lead:] != page_shape:
        return None
    lead_shape = layout.shape[:n_lead]
    if len(s.pages) != int(np.prod(lead_shape, dtype=np.int64)):
        return None
    numbers, kept = _page_numbers(lead_shape, index[:n_lead])
    planes = tf.asarray(key=[int(n) for n in numbers], series=s)
    planes = np.asarray(planes).reshape(kept + page_shape)
    lead_letters = "".join(a for a, i in zip(layout.axes[:n_lead], index[:n_lead]) if not isinstance(i, int))
    return planes, lead_letters + layout.axes[n_lead:]  # a page keeps its colour samples: the caller reduces them


def read_tiff(path: Path, layout: VolumeLayout, selection: VolumeSelection | None = None) -> NDArray:
    """The ``(nz, ny, nx)`` volume ``selection`` names in the TIFF series ``layout`` describes."""
    import tifffile

    sel = selection or VolumeSelection()
    index, _luminance = selection_index(layout, sel)
    with tifffile.TiffFile(str(path)) as tf:
        series, _ = _series(tf, layout.scene, path)
        s = series[layout.scene]
        if all(isinstance(i, slice) for i in index):  # nothing to leave out: one read of the series
            return take_zyx(np.asarray(s.asarray()).reshape(layout.shape), layout, sel)
        read = _read_planes(tf, s, layout, index)
        if read is not None:
            planes, letters = read
            sub = VolumeLayout(axes=letters, shape=planes.shape)
            # the channel axis is already taken; a file without one chooses among its colour samples
            return take_zyx(planes, sub, VolumeSelection(channel=None if "C" in layout.axes else sel.channel))
    try:  # one block instead of pages (an ImageJ hyperstack over 4 GB): map it, copy the selection
        mapped = tifffile.memmap(str(path), series=layout.scene, mode="r")
    except (ValueError, OSError, TypeError) as exc:
        logger.debug("%s cannot be memory-mapped (%s): reading the whole series", path, exc)
        with tifffile.TiffFile(str(path)) as tf:
            whole = np.asarray(tf.series[layout.scene].asarray()).reshape(layout.shape)
        return take_zyx(whole, layout, sel)
    try:
        return np.array(take_zyx(mapped.reshape(layout.shape), layout, sel))
    finally:
        del mapped
