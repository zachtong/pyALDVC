"""Masks drawn on the slice viewer: 2-D shapes on one plane, extruded along its normal.

A :class:`MaskEditor` keeps a boolean volume ``(nz, ny, nx)`` (True = material,
the pipeline's convention) and the list of :class:`MaskOp` that produced it
from a base mask. Every operation is a shape drawn on the XY, XZ or YZ plane
of the viewer, applied to a range of slices along the plane's normal
(one slice, a range, or the whole extent) in ``add`` (union) or ``cut``
(subtract) mode. Because the mask is a pure function of the base and the
operations, undo is "drop the last operation and replay", and a session can
store the operations instead of the volume.

No Qt here: the editor is used by the viewer, by tests and by scripts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import NDArray

from al_dvc.texture.boxes import Box, box_of_mask

PLANES = ("xy", "xz", "yz")
SHAPES = ("rectangle", "ellipse", "polygon", "brush", "threshold", "texture", "invert", "fill", "empty")
MODES = ("add", "cut", "replace")
COMPUTED_SHAPES = ("threshold", "texture")  # a whole-volume region, computed from the intensities
TEXTURE_MODES = ("cut", "replace")  # the regions leave the mask, or the mask becomes everything but them
MAX_CACHED_REGIONS = 3  # computed regions kept for replays: a boolean volume each
# in-plane (horizontal, vertical) axes and the normal of each plane, as (nz, ny, nx) array axes
PLANE_AXES = {"xy": ("x", "y", "z"), "xz": ("x", "z", "y"), "yz": ("y", "z", "x")}
AXIS_INDEX = {"z": 0, "y": 1, "x": 2}
MIN_POLYGON_POINTS = 3
BOUNDARY_EPS = 1e-6
MAX_UNDO_REPLAY_OPS = 200
FULL_BASE = "full"  # base of an editor that starts from the whole volume; no array is stored for it


@dataclass(frozen=True)
class MaskOp:
    """One drawing operation.

    Args:
        shape: one of :data:`SHAPES`. ``invert`` / ``fill`` / ``empty`` ignore the geometry.
        plane: viewer plane the shape was drawn on.
        points: in-plane ``(h, v)`` vertices in voxel coordinates (2 corners for
            rectangle / ellipse, >= 3 for polygon, the stroke for brush).
        depth: inclusive ``(first, last)`` slice range along the plane's normal;
            ``None`` extrudes through the whole volume.
        mode: ``add``, ``cut`` or ``replace`` (the shape becomes the mask).
        radius: brush radius in voxels.
        level: intensity threshold of a ``threshold`` op (``None`` = Otsu on the volume).
        keep_largest / fill_holes: clean-up of a ``threshold`` op.
        texture: what a ``texture`` op excludes, as canonical JSON (see :func:`texture_op`): the
            parameters of the search for regions without texture, the voxel size it ran with, and one
            seed voxel per region the user chose. A string, so the operation stays hashable.
    """

    shape: str
    plane: str = "xy"
    points: tuple[tuple[float, float], ...] = ()
    depth: tuple[int, int] | None = None
    mode: str = "add"
    radius: float = 1.0
    level: float | None = None
    keep_largest: bool = True
    fill_holes: bool = True
    texture: str | None = None

    def __post_init__(self) -> None:
        if self.shape not in SHAPES:
            raise ValueError(f"shape must be one of {SHAPES}, got {self.shape!r}")
        if self.plane not in PLANES:
            raise ValueError(f"plane must be one of {PLANES}, got {self.plane!r}")
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {self.mode!r}")
        if self.shape in ("rectangle", "ellipse") and len(self.points) != 2:
            raise ValueError(f"{self.shape} needs exactly two corner points, got {len(self.points)}")
        if self.shape == "polygon" and len(self.points) < MIN_POLYGON_POINTS:
            raise ValueError(f"polygon needs at least {MIN_POLYGON_POINTS} points, got {len(self.points)}")
        if self.shape == "brush" and (len(self.points) < 1 or self.radius <= 0):
            raise ValueError("brush needs at least one point and a positive radius")
        if self.depth is not None and (len(self.depth) != 2 or self.depth[0] > self.depth[1]):
            raise ValueError(f"depth must be (first, last) with first <= last, got {self.depth}")
        if self.shape == "texture":
            if self.mode not in TEXTURE_MODES:
                raise ValueError(f"a texture operation is {TEXTURE_MODES}, got mode {self.mode!r}")
            object.__setattr__(self, "texture", _canonical_texture(self.texture))
        elif self.texture is not None:
            raise ValueError(f"only a texture operation carries a texture specification, not {self.shape!r}")
        object.__setattr__(self, "points", tuple((float(h), float(v)) for h, v in self.points))
        if self.depth is not None:
            object.__setattr__(self, "depth", (int(self.depth[0]), int(self.depth[1])))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["points"] = [list(p) for p in self.points]
        if self.shape != "threshold":
            for key in ("level", "keep_largest", "fill_holes"):
                d.pop(key, None)
        if self.shape == "texture":
            d["texture"] = json.loads(self.texture)  # readable in a session file
        else:
            d.pop("texture", None)
        d["depth"] = None if self.depth is None else list(self.depth)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MaskOp":
        return cls(
            shape=str(d["shape"]),
            plane=str(d.get("plane", "xy")),
            points=tuple(tuple(p) for p in d.get("points", ())),
            depth=None if d.get("depth") is None else tuple(d["depth"]),
            mode=str(d.get("mode", "add")),
            radius=float(d.get("radius", 1.0)),
            level=None if d.get("level") is None else float(d["level"]),
            keep_largest=bool(d.get("keep_largest", True)),
            fill_holes=bool(d.get("fill_holes", True)),
            texture=d.get("texture"),
        )


# ----------------------------------------------------------------------------- regions without texture
def _canonical_texture(spec) -> str:
    """The texture specification as canonical JSON: equal specifications give equal (hashable) operations."""
    if isinstance(spec, str):
        try:
            spec = json.loads(spec)
        except ValueError as exc:
            raise ValueError(f"the texture specification is not valid JSON: {exc}") from exc
    if not isinstance(spec, dict):
        raise ValueError("a texture operation needs its specification (parameters, voxel size, seeds)")
    try:
        params = dict(spec.get("params") or {})
        voxel_size = [float(v) for v in spec.get("voxel_size", (1.0, 1.0, 1.0))]
        seeds = sorted([int(z), int(y), int(x)] for z, y, x in spec.get("seeds", ()))
        out = {"params": params, "voxel_size": voxel_size, "seeds": seeds}
        if spec.get("strokes"):  # a painted mask: the strokes, in the order they were painted, and its settings
            from al_dvc.mask.painted import PaintParams, Stroke

            out["strokes"] = [Stroke.from_dict(d).to_dict() for d in spec["strokes"]]
            out["paint"] = PaintParams.from_dict(spec.get("paint")).as_dict()
    except (TypeError, ValueError, KeyError) as exc:
        raise ValueError(f"the texture specification is malformed: {exc}") from exc
    if len(voxel_size) != 3 or not all(v > 0.0 for v in voxel_size):
        raise ValueError(f"the voxel size of a texture operation must be three positive numbers, got {voxel_size}")
    return json.dumps(out, sort_keys=True)


def texture_op(params: dict, voxel_size, seeds, mode: str = "cut", strokes=None, paint=None) -> MaskOp:
    """The operation that excludes regions without texture, found by the search or learnt from strokes.

    Args:
        params: ``TextureMaskParams.as_dict()`` of the search, with its automatic values filled in.
        voxel_size: ``(x, y, z)`` the search ran with (its scale is physical).
        seeds: one ``(z, y, x)`` voxel inside each region to exclude. Seeds rather than label numbers:
            a replay that numbers the regions differently still finds the ones the user pointed at.
        mode: ``cut`` removes the regions from the mask, ``replace`` makes the mask everything but them.
        strokes: the :class:`al_dvc.mask.painted.Stroke` the regions were learnt from (a painted mask);
            ``None`` for the texture search.
        paint: the :class:`al_dvc.mask.painted.PaintParams` of a painted mask.
    """
    spec = {"params": params, "voxel_size": list(voxel_size), "seeds": list(seeds)}
    if strokes:
        from al_dvc.mask.painted import PaintParams

        spec["strokes"] = [s.to_dict() for s in strokes]
        spec["paint"] = (paint if paint is not None else PaintParams()).as_dict()
    return MaskOp("texture", mode=mode, texture=json.dumps(spec))


def texture_spec(op: MaskOp) -> dict:
    """``{"params", "voxel_size", "seeds"}`` of a texture operation, with ``"strokes"`` and ``"paint"`` for a
    painted one."""
    if op.shape != "texture" or op.texture is None:
        raise ValueError(f"not a texture operation: {op.shape!r}")
    return json.loads(op.texture)


def texture_region(volume, op: MaskOp, progress=None, stop=None) -> NDArray[np.bool_]:
    """Boolean volume of the voxels a texture operation excludes: the search run again on ``volume``, and
    the regions under the operation's seeds. ``stop()`` cancels between the stages of the search."""
    from al_dvc.mask import TextureMaskParams, regions_at, texture_candidates

    spec = texture_spec(op)
    params = TextureMaskParams.from_dict(spec["params"])
    if spec.get("strokes"):
        from al_dvc.mask.painted import PaintParams, Stroke, painted_candidates

        result, _model = painted_candidates(
            volume,
            tuple(spec["voxel_size"]),
            params,
            strokes=[Stroke.from_dict(d) for d in spec["strokes"]],
            paint=PaintParams.from_dict(spec.get("paint")),
            progress=progress,
            cancelled=stop,
        )
    else:
        result = texture_candidates(volume, tuple(spec["voxel_size"]), params, progress=progress, cancelled=stop)
    chosen = regions_at(result.labels, [tuple(seed) for seed in spec["seeds"]])
    return labels_in(result.labels, chosen)


def labels_in(labels: NDArray, chosen) -> NDArray[np.bool_]:
    """Boolean volume of the voxels whose label is among ``chosen``.

    A look-up table indexed by the label: one pass and no sorting, several times faster on a large
    volume than ``np.isin``, which matters because this runs when the user presses Apply.
    """
    chosen = [int(c) for c in chosen]
    if not chosen:
        return np.zeros(labels.shape, dtype=bool)
    table = np.zeros(max(int(labels.max()), max(chosen)) + 1, dtype=bool)
    table[chosen] = True
    return table[labels]


# ----------------------------------------------------------------------------- intensity threshold
def otsu_threshold(values, bins: int = 256) -> float:
    """Otsu's threshold of the finite values (the level that best separates two intensity classes)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    lo, hi = float(v.min()), float(v.max())
    if hi <= lo:
        return lo
    hist, edges = np.histogram(v, bins=bins, range=(lo, hi))
    hist = hist.astype(np.float64)
    centres = 0.5 * (edges[:-1] + edges[1:])
    w0 = np.cumsum(hist)
    w1 = w0[-1] - w0
    m0 = np.cumsum(hist * centres) / np.maximum(w0, 1e-300)
    m1 = (np.cumsum((hist * centres)[::-1])[::-1] - hist * centres) / np.maximum(w1, 1e-300)
    between = w0[:-1] * w1[:-1] * (m0[:-1] - m1[:-1]) ** 2  # threshold after bin k: classes <= k and > k
    top = np.flatnonzero(between >= between.max() * (1.0 - 1e-9))  # a plateau when the classes are separated by a gap
    k = int((top[0] + top[-1]) // 2)  # its middle keeps the level away from both classes
    return float(edges[k + 1])


def mask_coverage(mask) -> float:
    """Share of ``mask`` that is material.

    ``np.count_nonzero`` rather than ``mask.mean()``: the latter upcasts the boolean volume to
    float64 and is seven times slower on a large scan, for the same number.
    """
    m = np.asarray(mask)
    return float(np.count_nonzero(m)) / float(m.size) if m.size else 0.0


class ThresholdCancelled(Exception):
    """Raised by :func:`threshold_region` when ``stop()`` asked it to give up between two stages."""


def threshold_region(
    volume,
    level: float | None = None,
    keep_largest: bool = True,
    fill_holes: bool = True,
    progress=None,
    stop=None,
):
    """Boolean volume of the voxels above ``level`` (Otsu when ``None``), optionally cleaned up.

    ``progress(fraction, stage)`` is called at the start of each stage and ``stop()`` is consulted
    between them. The stages themselves -- SciPy's hole filling and labelling -- run to completion,
    so a cancel lands at the next stage boundary rather than instantly; on a 512^3 volume that is a
    few seconds, not the whole minute. Filling holes allocates a few boolean volumes and labelling an
    int32 one (4 bytes per voxel): the memory is what it always was, only the UI thread is spared.
    """
    from scipy import ndimage

    def report(fraction: float, stage: str) -> None:
        if progress is not None:
            progress(fraction, stage)

    def check() -> None:
        if stop is not None and stop():
            raise ThresholdCancelled()

    vol = np.asarray(volume)
    if vol.ndim != 3:
        raise ValueError(f"threshold needs a 3-D volume, got shape {vol.shape}")
    report(0.0, "threshold")
    if level is None:
        step = max(1, int(round(vol.size / 2_000_000)))  # sample large volumes for the histogram
        level = otsu_threshold(vol.ravel()[::step])
    region = vol > level
    check()
    if fill_holes and region.any():
        report(0.3, "fill holes")
        region = ndimage.binary_fill_holes(region)
        check()
    if keep_largest and region.any():
        report(0.6, "largest component")
        labels, n = ndimage.label(region)
        if n > 1:
            sizes = ndimage.sum(region, labels, index=np.arange(1, n + 1))
            region = labels == (int(np.argmax(sizes)) + 1)
        check()
    report(1.0, "done")
    return np.asarray(region, dtype=bool)


# ----------------------------------------------------------------------------- 2-D rasterisation
def _plane_grid(h_len: int, v_len: int) -> tuple[NDArray, NDArray]:
    v, h = np.mgrid[0:v_len, 0:h_len]
    return h.astype(np.float64), v.astype(np.float64)


def rasterise_2d(op: MaskOp, h_len: int, v_len: int) -> NDArray[np.bool_]:
    """Boolean ``(v_len, h_len)`` image of the shape; voxel centres are integer coordinates."""
    if op.shape == "rectangle":
        (h1, v1), (h2, v2) = op.points
        out = np.zeros((v_len, h_len), dtype=bool)
        hs, he = sorted((int(round(h1)), int(round(h2))))
        vs, ve = sorted((int(round(v1)), int(round(v2))))
        hs, he = max(hs, 0), min(he, h_len - 1)
        vs, ve = max(vs, 0), min(ve, v_len - 1)
        if hs <= he and vs <= ve:
            out[vs : ve + 1, hs : he + 1] = True
        return out
    if op.shape == "ellipse":
        (h1, v1), (h2, v2) = op.points
        ch, cv = (h1 + h2) / 2.0, (v1 + v2) / 2.0
        a, b = max(abs(h2 - h1) / 2.0, 0.5), max(abs(v2 - v1) / 2.0, 0.5)
        h, v = _plane_grid(h_len, v_len)
        return ((h - ch) / a) ** 2 + ((v - cv) / b) ** 2 <= 1.0
    if op.shape == "polygon":
        from matplotlib.path import Path as MplPath

        h, v = _plane_grid(h_len, v_len)
        path = MplPath(np.asarray(op.points, dtype=np.float64))
        pts = np.column_stack([h.ravel(), v.ravel()])
        # boundary-inclusive for either vertex orientation (matplotlib's radius sign depends on it)
        inside = path.contains_points(pts, radius=BOUNDARY_EPS) | path.contains_points(pts, radius=-BOUNDARY_EPS)
        return inside.reshape(v_len, h_len)
    if op.shape == "brush":
        return _rasterise_stroke(op.points, op.radius, h_len, v_len)
    raise ValueError(f"{op.shape} has no 2-D geometry")


def _rasterise_stroke(points, radius: float, h_len: int, v_len: int) -> NDArray[np.bool_]:
    """Union of discs of ``radius`` swept along the polyline ``points``."""
    out = np.zeros((v_len, h_len), dtype=bool)
    pts = np.asarray(points, dtype=np.float64)
    segments = [(pts[0], pts[0])] if len(pts) == 1 else list(zip(pts[:-1], pts[1:]))
    r2 = radius * radius
    for p, q in segments:
        lo_h = max(int(np.floor(min(p[0], q[0]) - radius)), 0)
        hi_h = min(int(np.ceil(max(p[0], q[0]) + radius)), h_len - 1)
        lo_v = max(int(np.floor(min(p[1], q[1]) - radius)), 0)
        hi_v = min(int(np.ceil(max(p[1], q[1]) + radius)), v_len - 1)
        if lo_h > hi_h or lo_v > hi_v:
            continue
        v, h = np.mgrid[lo_v : hi_v + 1, lo_h : hi_h + 1]
        d = q - p
        seg2 = float(d @ d)
        if seg2 == 0.0:
            t = np.zeros_like(h, dtype=np.float64)
        else:
            t = np.clip(((h - p[0]) * d[0] + (v - p[1]) * d[1]) / seg2, 0.0, 1.0)
        dist2 = (h - (p[0] + t * d[0])) ** 2 + (v - (p[1] + t * d[1])) ** 2
        out[lo_v : hi_v + 1, lo_h : hi_h + 1] |= dist2 <= r2
    return out


def plane_lengths(op: MaskOp, shape: tuple[int, int, int]) -> tuple[int, int]:
    """``(h_len, v_len)`` of the plane ``op`` was drawn on."""
    h_axis, v_axis, _n_axis = PLANE_AXES[op.plane]
    sizes = {"z": shape[0], "y": shape[1], "x": shape[2]}
    return sizes[h_axis], sizes[v_axis]


def op_slab(op: MaskOp, shape: tuple[int, int, int]) -> tuple[int, int, int] | None:
    """``(array axis of the plane normal, first, last)``, inclusive and clipped; None when it is empty."""
    _h_axis, _v_axis, n_axis = PLANE_AXES[op.plane]
    axis = AXIS_INDEX[n_axis]
    n_len = shape[axis]
    first, last = (0, n_len - 1) if op.depth is None else op.depth
    first, last = max(int(first), 0), min(int(last), n_len - 1)
    return None if first > last else (axis, first, last)


def slab_view(mask: NDArray, axis: int, first: int, last: int) -> NDArray:
    """Writable view of the slices ``first .. last`` of ``mask`` along ``axis`` (no copy)."""
    index = [slice(None)] * 3
    index[axis] = slice(first, last + 1)
    return mask[tuple(index)]


def _broadcast_image(img: NDArray, axis: int) -> NDArray:
    """The 2-D ``(v, h)`` image shaped so it broadcasts over a slab whose normal is ``axis``."""
    return img[None] if axis == 0 else (img[:, None, :] if axis == 1 else img[:, :, None])


def _clear_outside(mask: NDArray, axis: int, first: int, last: int) -> None:
    """Set every slice outside ``first .. last`` along ``axis`` to False; allocates nothing."""
    below, above = [slice(None)] * 3, [slice(None)] * 3
    below[axis] = slice(0, first)
    above[axis] = slice(last + 1, None)
    mask[tuple(below)] = False
    mask[tuple(above)] = False


def rasterise(op: MaskOp, shape: tuple[int, int, int]) -> NDArray[np.bool_]:
    """Boolean volume ``(nz, ny, nx)`` covered by ``op`` (geometry shapes only).

    :meth:`MaskEditor.apply` does not use this -- it writes the same image straight through
    :func:`slab_view` -- but the volume is what a caller that wants the region itself asks for.
    """
    region = np.zeros(shape, dtype=bool)
    slab = op_slab(op, shape)
    if slab is not None:
        axis, first, last = slab
        img = rasterise_2d(op, *plane_lengths(op, shape))
        slab_view(region, axis, first, last)[...] = _broadcast_image(img, axis)
    return region


# ----------------------------------------------------------------------------- editor
@dataclass
class MaskEditor:
    """Boolean mask volume as a base plus a replayable list of operations.

    ``base`` is an array, ``None`` (all False) or :data:`FULL_BASE` -- the string form exists so that
    an editor over the whole volume costs one boolean volume instead of the ``ones()`` plus its copy.

    The mask must only be changed through :meth:`apply`, :meth:`undo`, :meth:`redo` and :meth:`reset`:
    they invalidate the cached :meth:`box` and :attr:`count`, and writing into ``mask`` directly would
    leave both stale.
    """

    shape: tuple[int, int, int]
    base: NDArray[np.bool_] | str | None = None
    ops: list[MaskOp] = field(default_factory=list)
    volume: NDArray | None = field(default=None, repr=False)  # intensities for ``threshold`` ops
    mask: NDArray[np.bool_] = field(init=False)
    _redo: list[MaskOp] = field(default_factory=list, init=False, repr=False)
    _full_base: bool = field(default=False, init=False, repr=False)
    _shared: bool = field(default=False, init=False, repr=False)  # a snapshot is out; copy before editing
    # The regions of the computed operations (threshold, texture) in the history, kept so that a replay
    # (an undo of a later operation) reuses them instead of recomputing on the UI thread. A boolean
    # volume each, the most recent MAX_CACHED_REGIONS, dropped when their operation leaves the history.
    _threshold_cache: dict = field(default_factory=dict, init=False, repr=False)
    _replaying: bool = field(default=False, init=False, repr=False)
    _count: int | None = field(default=None, init=False, repr=False)
    _box: Box | None = field(default=None, init=False, repr=False)
    _box_valid: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.shape = tuple(int(s) for s in self.shape)  # type: ignore[assignment]
        if len(self.shape) != 3 or min(self.shape) < 1:
            raise ValueError(f"shape must be (nz, ny, nx) with positive sizes, got {self.shape}")
        self._set_base(self.base, copy=False)
        ops, self.ops = list(self.ops), []
        self.mask = self._base_copy()
        self._invalidate()
        for op in ops:
            self.apply(op)

    def _set_base(self, base, copy: bool) -> None:
        """Store ``base``: an array, ``None`` or :data:`FULL_BASE` (kept symbolic, never materialised)."""
        if isinstance(base, str):
            if base != FULL_BASE:
                raise ValueError(f"base must be an array, None or {FULL_BASE!r}, got {base!r}")
            self._full_base, self.base = True, None
            return
        self._full_base = False
        if base is None:
            self.base = None
            return
        arr = np.asarray(base, dtype=bool)
        if arr.shape != self.shape:
            raise ValueError(f"base mask shape {arr.shape} does not match {self.shape}")
        self.base = arr.copy() if copy else arr

    def _base_copy(self) -> NDArray[np.bool_]:
        if self._full_base:
            return np.ones(self.shape, dtype=bool)
        return np.zeros(self.shape, dtype=bool) if self.base is None else self.base.copy()

    # ------------------------------------------------------------------ cached statistics
    def _invalidate(self) -> None:
        """Every method that writes ``self.mask`` calls this before returning."""
        self._count, self._box, self._box_valid = None, None, False

    @property
    def count(self) -> int:
        """Number of material voxels; scanned at most once per edit."""
        if self._count is None:
            self._count = int(np.count_nonzero(self.mask))
        return self._count

    def snapshot(self) -> NDArray[np.bool_]:
        """A read-only view of the mask that keeps its content while the editor goes on being edited.

        The next in-place edit rebinds ``self.mask`` to a copy, so a worker handed the snapshot keeps
        the region it was given -- a long analysis cannot end up reading a mask the user changed while
        it ran. Nothing is copied unless an edit actually happens, which is the common case, and a
        boolean volume of a large scan is a byte per voxel that should not be spent for nothing.
        """
        self._shared = True
        view = self.mask.view()
        view.flags.writeable = False  # the holder must not write into the editor's array either
        return view

    def _detach(self) -> None:
        """Give up the array a snapshot is holding, before writing into it."""
        if self._shared:
            self.mask = self.mask.copy()
            self._shared = False

    def box(self) -> Box | None:
        """Bounding box ``((x0, x1), (y0, y1), (z0, z1))`` of the material voxels; None when empty.

        Cached, because the viewers and the texture window ask for it many times per edit and once
        per slice-slider tick, and the scan is the volume.
        """
        if not self._box_valid:
            self._box = box_of_mask(self.mask) if self.mask.any() else None
            self._box_valid = True
        return self._box

    # ------------------------------------------------------------------ editing
    def apply(self, op: MaskOp) -> NDArray[np.bool_]:
        """Apply one operation in place; returns the mask."""
        self._detach()
        if op.shape == "invert":
            np.logical_not(self.mask, out=self.mask)
        elif op.shape == "fill":
            self.mask[...] = True
        elif op.shape == "empty":
            self.mask[...] = False
        elif op.shape == "threshold":
            if self.volume is None:
                raise ValueError("a threshold operation needs the volume intensities (MaskEditor.volume)")
            region = self._threshold_cache.get(op)
            if region is None:
                region = threshold_region(self.volume, op.level, op.keep_largest, op.fill_holes)
                self._remember(op, region)
            self._combine(region, op.mode)
        elif op.shape == "texture":
            region = self._threshold_cache.get(op)
            if region is None:
                if self.volume is None:
                    raise ValueError("a texture operation needs the volume intensities (MaskEditor.volume)")
                region = texture_region(self.volume, op)
                self._remember(op, region)
            if op.mode == "replace":  # the mask is everything but the regions
                np.logical_not(region, out=self.mask)
            else:
                self.mask &= ~region
        else:
            self._apply_geometry(op)
        self.ops.append(op)
        self._redo.clear()
        self._prune_threshold_cache()
        self._invalidate()
        return self.mask

    def apply_computed(self, op: MaskOp, region: NDArray[np.bool_]) -> NDArray[np.bool_]:
        """Apply a ``threshold`` or ``texture`` operation whose region was computed elsewhere, typically off
        the UI thread (for a texture operation: the voxels it excludes).

        The operation enters the history like any other and the region is kept for its replays, so an
        undo of a later operation does not compute it again on the UI thread.
        """
        if op.shape not in COMPUTED_SHAPES:
            raise ValueError(f"apply_computed takes a threshold or texture operation, got {op.shape!r}")
        region = np.asarray(region, dtype=bool)
        if region.shape != tuple(self.shape):
            raise ValueError(f"region shape {region.shape} does not match the mask {tuple(self.shape)}")
        self._remember(op, region)
        return self.apply(op)

    def _remember(self, op: MaskOp, region: NDArray[np.bool_]) -> None:
        """Keep a computed region for the replays of its operation; the oldest go beyond MAX_CACHED_REGIONS."""
        cache = {k: v for k, v in self._threshold_cache.items() if k != op}
        cache[op] = region
        while len(cache) > MAX_CACHED_REGIONS:
            cache.pop(next(iter(cache)))
        self._threshold_cache = cache

    def _prune_threshold_cache(self) -> None:
        """Drop cached regions whose operation is no longer in the history (undo stack or redo stack)."""
        if self._replaying:  # the history is being rebuilt: the operations still to come are not in it yet
            return
        if self._threshold_cache:
            live = self.ops + self._redo
            self._threshold_cache = {op: r for op, r in self._threshold_cache.items() if op in live}

    def _combine(self, region: NDArray[np.bool_], mode: str) -> None:
        """Combine a region that really is a whole volume (a ``threshold`` operation's material)."""
        if mode == "replace":
            self.mask[...] = region
        elif mode == "add":
            self.mask |= region
        else:
            self.mask &= ~region

    def _apply_geometry(self, op: MaskOp) -> None:
        """A drawn shape, written straight through the slices it spans.

        The shape is 2-D and extruded, so nothing volume-sized is ever allocated and only the slab
        is touched: a brush dab on one slice of a 384 x 512 x 512 volume costs 0.02 ms instead of the
        22 ms it took to build a full boolean volume and OR it in.
        """
        slab = op_slab(op, self.shape)
        if slab is None:
            if op.mode == "replace":
                self.mask[...] = False  # a replace by nothing is still a replace
            return
        axis, first, last = slab
        img = _broadcast_image(rasterise_2d(op, *plane_lengths(op, self.shape)), axis)
        view = slab_view(self.mask, axis, first, last)
        if op.mode == "replace":
            _clear_outside(self.mask, axis, first, last)
            view[...] = img
        elif op.mode == "add":
            view |= img
        else:
            view &= ~img

    def undo(self) -> bool:
        if not self.ops:
            return False
        op = self.ops.pop()
        self._redo.append(op)
        self._replay()
        self._invalidate()  # _replay with no ops left never reaches apply()
        return True

    def redo(self) -> bool:
        if not self._redo:
            return False
        op = self._redo.pop()
        redo_stack = list(self._redo)
        self.apply(op)
        self._redo = redo_stack
        return True

    def _replay(self) -> None:
        """Rebuild the mask from the base and the remaining operations (keeps the redo stack)."""
        ops, redo = self.ops, list(self._redo)
        if len(ops) > MAX_UNDO_REPLAY_OPS:  # fold the oldest operations into the base to bound the replay cost
            fold, ops = ops[:-MAX_UNDO_REPLAY_OPS], ops[-MAX_UNDO_REPLAY_OPS:]
            self.ops = []
            self.mask = self._base_copy()
            for op in fold:
                self.apply(op)
            self.base, self._full_base = self.mask.copy(), False
        self.ops = []
        self.mask = self._base_copy()  # a fresh array: whatever a snapshot holds stays as it was
        self._shared = False
        self._invalidate()
        self._replaying = True
        try:
            for op in ops:
                self.apply(op)
        finally:
            self._replaying = False
        self._redo = redo
        self._prune_threshold_cache()

    def reset(self, base: NDArray[np.bool_] | str | None = None) -> None:
        """Drop every operation and start again from ``base`` (None: all False, :data:`FULL_BASE`: all True).

        The operation history goes with it, so this is not undoable: use it for a new volume or an
        explicit destructive reset, and express a *replacement* of the region as an operation
        (``fill``, or a ``replace`` shape) so that it can be undone.
        """
        self._set_base(base, copy=True)
        self.ops = []
        self._redo = []
        self._threshold_cache = {}
        self.mask = self._base_copy()  # a fresh array, so a snapshot keeps what it was given
        self._shared = False
        self._invalidate()

    @property
    def can_undo(self) -> bool:
        return bool(self.ops)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    @property
    def coverage(self) -> float:
        """Fraction of voxels that are material (True)."""
        return self.count / float(self.mask.size)

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        """Operations only (the base mask, if any, is not serialised)."""
        return {"shape": list(self.shape), "ops": [op.to_dict() for op in self.ops]}

    @classmethod
    def from_dict(cls, d: dict[str, Any], base: NDArray[np.bool_] | None = None, volume: NDArray | None = None) -> "MaskEditor":
        shape = tuple(int(s) for s in d["shape"])
        return cls(volume=volume, shape=shape, base=base, ops=[MaskOp.from_dict(o) for o in d.get("ops", [])])  # type: ignore[arg-type]
