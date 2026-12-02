"""Teaching the mask by painting: the user's strokes train a classifier on the blocks of the texture field.

The texture search decides by a criterion fixed in advance (texture or none). Where that criterion
does not fit -- two textures that differ only in grey value, a textureless inclusion the user wants
kept, a material whose texture is uneven -- the user paints a few strokes over what to leave out and
over what to keep, and a classifier learns the difference from them (the idea of Trainable Weka
Segmentation, written here: :mod:`al_dvc.mask.forest`).

Everything happens on the grid of blocks the texture field already has (blocks two features wide), not
on the voxels: the strokes are mapped to blocks, every block gets a few features computed from the
field (:data:`FEATURE_NAMES`), the classifier gives each block a probability ``p`` of being left out,
and ``1 - p`` (smoothed by a block) takes the place of the texture level in
:func:`al_dvc.mask.segment_field`. The regions, their boundaries at full resolution, the size floor,
the seeds, the sensitivity are therefore those of the texture search, unchanged.

Except for the regions the texture search finds by itself (:func:`taught_level`): a classifier puts its
boundary between the examples it has, and strokes inside a void are far from its wall, so a void's
outline learnt from strokes moved with the strokes (Dice 0.78 to 0.91 where the search gives 0.925).
A textureless component of the search is therefore taken or left whole, with the search's outline:
the strokes on it decide (or, where none falls, the classifier's mean probability over it). What the
search does not find -- two textures that differ in grey value, a weakly textured zone it does not
seed -- is the classifier's alone.

Memory: the features are one ``(F, cells)`` float32 array. When it would exceed the budget, the grid is
coarsened by an integer factor (``pool``) before the features are computed, and the probability is
repeated back onto the blocks. Nothing here is the size of the volume except the label volume that
:func:`segment_field` makes anyway.

If only one class is painted, examples of the other are borrowed from the texture level: textured
material (level >= 0.75) as what to keep, textureless blocks (level <= 0.25) as what to leave out.
The model says when it did.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, fields, replace
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .forest import Forest, ForestParams, predict_forest, train_forest
from .texture_level import Progress, TextureField, _check, _report, texture_field
from .texture_mask import TextureMaskParams, TextureMaskResult, segment_field, thresholds_for

LEAVE_OUT, KEEP = 1, 2  # stroke classes (0 in a grid of painted cells: not painted)
PLANES = ("xy", "xz", "yz")
PLANE_AXES = {"xy": ("x", "y", "z"), "xz": ("x", "z", "y"), "yz": ("y", "z", "x")}  # (horizontal, vertical, normal)
MARGIN_BLOCKS = 2  # around a textureless region left out, the texture level decides: the classifier's edge is this far off
FILL_SHARE = 0.5  # share of a cell's footprint on the slice a stroke must cover to paint the cell
BORROW_KEEP_LEVEL = 0.75  # textured material, when no "keep" was painted
BORROW_LEAVE_LEVEL = 0.25  # textureless blocks, when no "leave out" was painted
DEFAULT_BUDGET_MB = 400.0

STAGE_FEATURES = "features"
STAGE_TRAIN = "train"
STAGE_PREDICT = "predict"
STAGES = (STAGE_FEATURES, STAGE_TRAIN, STAGE_PREDICT)

FEATURE_NAMES = (
    "texture level",
    "grey",
    "grey, smoothed 1",
    "grey, smoothed 2",
    "grey, smoothed 4",
    "log energy",
    "log energy, smoothed 1.5",
    "log energy, smoothed 4",
    "grey spread 2",
    "grey spread 4",
    "grey gradient 2",
)

__all__ = [
    "FEATURE_NAMES",
    "KEEP",
    "LEAVE_OUT",
    "STAGES",
    "BlockFeatures",
    "PaintParams",
    "PaintedModel",
    "Stroke",
    "block_features",
    "painted_candidates",
    "painted_cells",
    "painted_level",
    "taught_level",
    "train_painted",
]


def _finite(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ValueError(f"{name} must be a number, got {value!r}")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return v


@dataclass(frozen=True)
class Stroke:
    """One brush stroke on a slice.

    Attributes:
        plane: ``xy``, ``xz`` or ``yz``.
        index: the slice, along the plane's normal (z for ``xy``, y for ``xz``, x for ``yz``).
        points: the path, in-plane ``(h, v)`` voxel coordinates (``(x, y)`` on ``xy``).
        radius: of the brush, in voxels.
        label: :data:`LEAVE_OUT` or :data:`KEEP`.
    """

    plane: str
    index: int
    points: tuple[tuple[float, float], ...]
    radius: float
    label: int

    def __post_init__(self) -> None:
        if self.plane not in PLANES:
            raise ValueError(f"plane must be one of {PLANES}, got {self.plane!r}")
        if isinstance(self.index, bool) or not isinstance(self.index, (int, np.integer)) or int(self.index) < 0:
            raise ValueError(f"index must be a slice number >= 0, got {self.index!r}")
        object.__setattr__(self, "index", int(self.index))
        try:
            points = tuple((_finite(h, "a point"), _finite(v, "a point")) for h, v in self.points)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"points must be (h, v) pairs of finite numbers: {exc}") from exc
        if not points:
            raise ValueError("a stroke needs at least one point")
        object.__setattr__(self, "points", points)
        radius = _finite(self.radius, "radius")
        if radius <= 0.0:
            raise ValueError(f"radius must be positive, got {self.radius!r}")
        object.__setattr__(self, "radius", radius)
        if self.label not in (LEAVE_OUT, KEEP) or isinstance(self.label, bool):
            raise ValueError(f"label must be {LEAVE_OUT} (leave out) or {KEEP} (keep), got {self.label!r}")
        object.__setattr__(self, "label", int(self.label))

    def to_dict(self) -> dict:
        return {
            "plane": self.plane,
            "index": self.index,
            "points": [list(p) for p in self.points],
            "radius": self.radius,
            "label": self.label,
        }

    @classmethod
    def from_dict(cls, d: dict) -> Stroke:
        return cls(
            plane=str(d["plane"]),
            index=int(d["index"]),
            points=tuple(tuple(p) for p in d["points"]),
            radius=float(d["radius"]),
            label=int(d["label"]),
        )


@dataclass(frozen=True)
class PaintParams:
    """Settings of the painted mask.

    Attributes:
        forest: of the classifier.
        max_per_class: painted cells used per class at most (drawn with the forest's seed).
        budget_mb: memory the features may take; above it the grid is coarsened.
        smoothing: of the probability, in blocks, before it becomes a level.
    """

    forest: ForestParams = field(default_factory=ForestParams)
    max_per_class: int = 4000
    budget_mb: float = DEFAULT_BUDGET_MB
    smoothing: float = 1.0

    def __post_init__(self) -> None:
        if not isinstance(self.forest, ForestParams):
            raise ValueError(f"forest must be ForestParams, got {type(self.forest).__name__}")
        if (
            isinstance(self.max_per_class, bool)
            or not isinstance(self.max_per_class, (int, np.integer))
            or self.max_per_class < 1
        ):
            raise ValueError(f"max_per_class must be a positive integer, got {self.max_per_class!r}")
        object.__setattr__(self, "max_per_class", int(self.max_per_class))
        budget = _finite(self.budget_mb, "budget_mb")
        if budget <= 0.0:
            raise ValueError(f"budget_mb must be positive, got {self.budget_mb!r}")
        object.__setattr__(self, "budget_mb", budget)
        smoothing = _finite(self.smoothing, "smoothing")
        if smoothing < 0.0:
            raise ValueError(f"smoothing must be at least 0, got {self.smoothing!r}")
        object.__setattr__(self, "smoothing", smoothing)

    def as_dict(self) -> dict:
        out = asdict(self)
        out["forest"] = self.forest.as_dict()
        return out

    @classmethod
    def from_dict(cls, data: dict | None) -> PaintParams:
        """The inverse of :meth:`as_dict`; keys of a newer version are ignored."""
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k in known}
        if "forest" in values:
            values["forest"] = ForestParams.from_dict(values["forest"])
        return cls(**values)


# ----------------------------------------------------------------------------- strokes to cells
def _segment_pixels(p, q, radius: float, h_len: int, v_len: int) -> tuple[NDArray, NDArray]:
    """``(h, v)`` of the pixels within ``radius`` of the segment ``p``-``q`` (inside the plane)."""
    lo_h = max(int(math.floor(min(p[0], q[0]) - radius)), 0)
    hi_h = min(int(math.ceil(max(p[0], q[0]) + radius)), h_len - 1)
    lo_v = max(int(math.floor(min(p[1], q[1]) - radius)), 0)
    hi_v = min(int(math.ceil(max(p[1], q[1]) + radius)), v_len - 1)
    if lo_h > hi_h or lo_v > hi_v:
        return np.empty(0, np.int64), np.empty(0, np.int64)
    v, h = np.mgrid[lo_v : hi_v + 1, lo_h : hi_h + 1]
    d = (q[0] - p[0], q[1] - p[1])
    seg2 = d[0] * d[0] + d[1] * d[1]
    t = np.zeros(h.shape) if seg2 == 0.0 else np.clip(((h - p[0]) * d[0] + (v - p[1]) * d[1]) / seg2, 0.0, 1.0)
    inside = (h - (p[0] + t * d[0])) ** 2 + (v - (p[1] + t * d[1])) ** 2 <= radius * radius
    return h[inside], v[inside]


def _cell_index(voxel: NDArray, block: int, pool: int, cells: int) -> NDArray:
    """Cell of each voxel coordinate along one axis: its block (the last block takes the remainder), pooled."""
    return np.minimum(voxel // block // pool, cells - 1)


def _footprint(cell: NDArray, edge: int, cells: int, size: int) -> NDArray:
    """Voxels along one axis of each cell (``edge`` = block x pool; the last cell takes the remainder)."""
    start = cell * edge
    return np.where(cell == cells - 1, size, start + edge) - start


def painted_cells(strokes: Iterable[Stroke], field: TextureField, pool: int = 1) -> NDArray[np.uint8]:
    """The grid of cells (blocks pooled by ``pool``) with the class of the last stroke over each; 0 elsewhere.

    A stroke covers the pixels of its slice within its radius of its path, as the brush of the drawing
    tools does. A cell takes the stroke's class when the stroke covers at least half of the cell's
    footprint on that slice: a stroke painted up to a wall would otherwise teach that the blocks the
    wall cuts are entirely of its class, and the region would grow by a block (measured: a stroke from
    the centre of a void to its wall made the region 1.58 times too large; with the rule, 1.14). A stroke
    too thin to cover half of any cell (a narrow brush on a coarse grid) paints the cells it covers at
    least half as well as its best one, so that the cells its edge only grazes are still left out.
    Strokes off the volume paint nothing.
    """
    nz, ny, nx = field.shape
    bx, by, bz = field.block
    grid = tuple(-(-n // pool) for n in field.level.shape)
    cells = np.zeros(grid, dtype=np.uint8)
    sizes = {"z": nz, "y": ny, "x": nx}
    blocks = {"z": bz, "y": by, "x": bx}
    order = {"z": 0, "y": 1, "x": 2}
    for stroke in strokes:
        h_axis, v_axis, n_axis = PLANE_AXES[stroke.plane]
        if stroke.index >= sizes[n_axis]:
            continue
        pts = stroke.points if len(stroke.points) > 1 else stroke.points * 2
        h_len, v_len = sizes[h_axis], sizes[v_axis]
        covered = []
        for p, q in zip(pts[:-1], pts[1:]):
            h, v = _segment_pixels(p, q, stroke.radius, h_len, v_len)
            covered.append(h * v_len + v)
        pixels = np.unique(np.concatenate(covered))  # every pixel once, however many segments cover it
        if pixels.size == 0:
            continue
        nh, nv = grid[order[h_axis]], grid[order[v_axis]]
        hc = _cell_index(pixels // v_len, blocks[h_axis], pool, nh)
        vc = _cell_index(pixels % v_len, blocks[v_axis], pool, nv)
        keys, counts = np.unique(hc * nv + vc, return_counts=True)
        kh, kv = keys // nv, keys % nv
        area = _footprint(kh, blocks[h_axis] * pool, nh, h_len) * _footprint(kv, blocks[v_axis] * pool, nv, v_len)
        share = counts / area
        chosen = share >= min(FILL_SHARE, FILL_SHARE * float(share.max()))
        coords = [None, None, None]
        coords[order[h_axis]] = kh[chosen]
        coords[order[v_axis]] = kv[chosen]
        n_cell = _cell_index(np.array(stroke.index), blocks[n_axis], pool, grid[order[n_axis]])
        coords[order[n_axis]] = np.full(int(chosen.sum()), n_cell)
        cells[tuple(coords)] = stroke.label
    return cells


# ----------------------------------------------------------------------------- features
@dataclass(frozen=True, eq=False)
class BlockFeatures:
    """The features of every cell, as columns ``(F, cells)`` in C order over the grid ``(nz, ny, nx)``."""

    values: NDArray[np.float32]
    grid: tuple[int, int, int]
    pool: int

    @property
    def nbytes(self) -> int:
        return int(self.values.nbytes)


def _pool(a: NDArray, k: int) -> NDArray[np.float32]:
    """Mean over ``k`` cells along every axis (the last cell of an axis takes the remainder)."""
    out = np.asarray(a, dtype=np.float32)
    if k == 1:
        return out
    for axis in range(3):
        n = out.shape[axis]
        starts = np.arange(0, n, k)
        counts = np.diff(np.append(starts, n)).astype(np.float32)
        out = np.add.reduceat(out, starts, axis=axis, dtype=np.float32)  # a mean of at most `pool` values
        shape = [1, 1, 1]
        shape[axis] = len(counts)
        out /= counts.reshape(shape)
    return out


def _pool_factor(grid, budget_bytes: float) -> int:
    per_cell = 4 * len(FEATURE_NAMES)
    for k in range(1, max(grid) + 1):
        if per_cell * math.prod(-(-n // k) for n in grid) <= budget_bytes:
            return k
    raise ValueError(
        f"the features of the painted mask do not fit the memory budget of {budget_bytes / 1e6:.3g} MB even on one cell"
    )


def _sigmas(field: TextureField, pool: int, grid, scale: float) -> list[float]:
    """Gaussian widths, per array axis, of ``scale`` cells of the finest axis: equal physical widths."""
    edges = [b * d * pool for b, d in zip(field.block[::-1], field.voxel_size[::-1])]  # (z, y, x)
    finest = min(e for e, n in zip(edges, grid) if n > 1) if any(n > 1 for n in grid) else edges[0]
    return [scale * finest / e if n > 1 else 0.0 for e, n in zip(edges, grid)]


def block_features(field: TextureField, budget_bytes: float = DEFAULT_BUDGET_MB * 1e6) -> BlockFeatures:
    """The features :data:`FEATURE_NAMES` of every cell of the block grid (coarsened to fit ``budget_bytes``).

    Trees do not care about the scale of a feature, so nothing is standardised. Grey values in units of
    the volume, energies as logarithms, widths in cells (equal physical widths on anisotropic voxels).
    """
    if field.block_energy is None:
        raise ValueError("this texture field keeps no block energy (made by an older version): measure it again")
    pool = _pool_factor(field.level.shape, budget_bytes)
    level = _pool(field.level, pool)
    grid = level.shape
    n = int(level.size)
    values = np.empty((len(FEATURE_NAMES), n), dtype=np.float32)
    rows = [values[i].reshape(grid) for i in range(len(FEATURE_NAMES))]

    def smooth(src, scale, out):
        ndimage.gaussian_filter(src, _sigmas(field, pool, grid, scale), output=out, mode="nearest", truncate=3.0)

    rows[0][...] = level
    del level
    grey = _pool(field.block_mean, pool)
    finite = np.isfinite(grey)
    if not finite.all():
        grey[~finite] = float(np.median(grey[finite])) if finite.any() else 0.0
    rows[1][...] = grey
    smooth(grey, 1.0, rows[2])
    smooth(grey, 2.0, rows[3])
    smooth(grey, 4.0, rows[4])
    energy = _pool(field.block_energy, pool)
    positive = energy[energy > 0]
    floor = np.float32(1e-3 * (float(np.median(positive)) if positive.size else 1.0))
    np.log(np.maximum(energy, floor), out=rows[5])
    del energy
    smooth(rows[5], 1.5, rows[6])
    smooth(rows[5], 4.0, rows[7])
    square = grey * grey
    for row, scale in ((8, 2.0), (9, 4.0)):  # sqrt(E[m^2] - E[m]^2) over a window of that width
        mean_sq = ndimage.gaussian_filter(square, _sigmas(field, pool, grid, scale), mode="nearest", truncate=3.0)
        smooth(grey, scale, rows[row])
        np.square(rows[row], out=rows[row])
        np.subtract(mean_sq, rows[row], out=rows[row])
        np.maximum(rows[row], 0.0, out=rows[row])
        np.sqrt(rows[row], out=rows[row])
        del mean_sq
    del square
    ndimage.gaussian_gradient_magnitude(grey, _sigmas(field, pool, grid, 2.0), output=rows[10], mode="nearest", truncate=3.0)
    np.nan_to_num(values, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return BlockFeatures(values=values, grid=tuple(int(g) for g in grid), pool=pool)


# ----------------------------------------------------------------------------- training and prediction
@dataclass(frozen=True, eq=False)
class PaintedModel:
    """The trained classifier and what it learnt from."""

    forest: Forest
    leave_out: int  # cells used as examples of what to leave out
    keep: int  # ... and of what to keep
    borrowed: str | None  # "keep" or "leave out": that class came from the texture level, not from strokes
    pool: int


def _draw(index: NDArray, cap: int, rng: np.random.Generator) -> NDArray:
    if len(index) <= cap:
        return index
    return np.sort(rng.choice(index, size=cap, replace=False))


def train_painted(field: TextureField, features: BlockFeatures, strokes: Iterable[Stroke], paint: PaintParams) -> PaintedModel:
    """Train the classifier on the painted cells (and on borrowed ones when a class was not painted)."""
    strokes = list(strokes)
    if not strokes:
        raise ValueError("paint at least one stroke over what to leave out or what to keep")
    cells = painted_cells(strokes, field, features.pool).ravel()
    leave = np.flatnonzero(cells == LEAVE_OUT)
    keep = np.flatnonzero(cells == KEEP)
    if leave.size == 0 and keep.size == 0:
        raise ValueError("no stroke falls on the volume")
    borrowed = None
    level = features.values[0]
    if keep.size == 0:
        keep = np.flatnonzero((level >= BORROW_KEEP_LEVEL) & (cells == 0))
        borrowed = "keep"
        if keep.size == 0:
            raise ValueError("nothing textured to take as material: paint what to keep as well")
    elif leave.size == 0:
        leave = np.flatnonzero((level <= BORROW_LEAVE_LEVEL) & (cells == 0))
        borrowed = "leave out"
        if leave.size == 0:
            raise ValueError("nothing textureless to take as what to leave out: paint what to leave out as well")
    rng = np.random.default_rng([paint.forest.seed, 7])
    leave = _draw(leave, paint.max_per_class, rng)
    keep = _draw(keep, paint.max_per_class, rng)
    index = np.concatenate([keep, leave])
    x = np.ascontiguousarray(features.values[:, index].T)
    y = np.concatenate([np.zeros(keep.size, np.uint8), np.ones(leave.size, np.uint8)])
    forest = train_forest(x, y, paint.forest)
    return PaintedModel(forest=forest, leave_out=int(leave.size), keep=int(keep.size), borrowed=borrowed, pool=features.pool)


def painted_level(field: TextureField, features: BlockFeatures, model: PaintedModel, paint: PaintParams) -> NDArray[np.float32]:
    """``1 - p`` on the block grid: what the region finder reads in place of the texture level."""
    p = predict_forest(model.forest, features.values, columns=True).reshape(features.grid)
    if features.pool > 1:  # repeated back onto the blocks
        k = features.pool
        p = p[np.ix_(*(np.minimum(np.arange(n) // k, g - 1) for n, g in zip(field.level.shape, features.grid)))]
    if paint.smoothing > 0:
        p = ndimage.gaussian_filter(p, _sigmas(field, 1, field.level.shape, paint.smoothing), mode="nearest", truncate=3.0)
    level = np.subtract(np.float32(1.0), p, dtype=np.float32)
    if field.invalid is not None:
        level[field.invalid] = 0.0  # what cannot be read cannot be tracked, whatever was painted
    return level


def taught_level(
    field: TextureField, painted: NDArray, sensitivity: float, cells: NDArray[np.uint8] | None = None
) -> NDArray[np.float32]:
    """The level the region finder reads: ``painted`` (``1 - p``), except at the regions the texture search
    finds by itself, which are taken or left whole with the search's outline.

    Those regions are the components the search grows (texture level below the grow threshold of
    ``sensitivity``) that it also seeds (their lowest level below the seed threshold), on the block grid.
    One is *left out* when the strokes on it (``cells``, the painted blocks) are mostly "leave out", or,
    when none falls on it, when the classifier's mean ``p`` over it is above one half; it then takes the
    texture level, and so does a margin of :data:`MARGIN_BLOCKS` around it, so that its outline is the
    search's. A region kept is no region at all. Components the search would not seed (a weakly
    textured zone) are not its regions: the classifier alone decides them, as it decides what the
    search does not see at all.
    """
    seed, grow = thresholds_for(sensitivity)
    out = np.array(painted, dtype=np.float32, copy=True)
    components, n = ndimage.label(field.level < grow)
    if n == 0:
        return out
    index = np.arange(1, n + 1)
    # statistics over the blocks of the components only: they are a small part of a large grid, and
    # ndimage's per-label statistics would make float64 copies of all of it
    where = np.flatnonzero(components)
    label = components.ravel()[where]
    lowest = np.full(n + 1, np.inf)
    np.minimum.at(lowest, label, field.level.ravel()[where])
    found = lowest[1:] < seed  # the search's own regions
    if not found.any():
        return out
    size = np.bincount(label, minlength=n + 1)[1:]
    p_mean = np.bincount(label, weights=1.0 - out.ravel()[where], minlength=n + 1)[1:] / size
    leave_out = p_mean > 0.5
    if cells is not None:
        painted_cells_here = cells.ravel()[where]
        n_leave = np.bincount(label, weights=painted_cells_here == LEAVE_OUT, minlength=n + 1)[1:]
        n_keep = np.bincount(label, weights=painted_cells_here == KEEP, minlength=n + 1)[1:]
        leave_out = np.where((n_leave + n_keep) > 0, n_leave > n_keep, leave_out)
    del where, label
    boxes = ndimage.find_objects(components)
    for k in index[found & leave_out]:
        box = tuple(slice(max(0, s.start - MARGIN_BLOCKS), s.stop + MARGIN_BLOCKS) for s in boxes[k - 1])
        near = ndimage.binary_dilation(components[box] == k, iterations=MARGIN_BLOCKS)
        out[box][near] = field.level[box][near]
    for k in index[found & ~leave_out]:  # after: a region kept inside the margin of one left out stays kept
        box = boxes[k - 1]
        out[box][components[box] == k] = 1.0
    return out


def painted_candidates(
    volume=None,
    voxel_size=(1.0, 1.0, 1.0),
    params: TextureMaskParams | None = None,
    *,
    strokes: Iterable[Stroke],
    paint: PaintParams | None = None,
    field: TextureField | None = None,
    features: BlockFeatures | None = None,
    progress: Progress | None = None,
    cancelled=None,
) -> tuple[TextureMaskResult, PaintedModel]:
    """Candidate regions learnt from ``strokes``: the texture field (measured, or ``field``), the features
    (computed, or ``features``), the classifier, and the region finder of the texture search on ``1 - p``.

    Deterministic for the same inputs, so a replay from the strokes and ``result.params`` is exact.
    """
    params = params if params is not None else TextureMaskParams()
    paint = paint if paint is not None else PaintParams()
    strokes = list(strokes)
    if not strokes:
        raise ValueError("paint at least one stroke over what to leave out or what to keep")
    if field is None:
        if volume is None:
            raise ValueError("a volume or its texture field is needed")
        field = texture_field(
            volume,
            voxel_size,
            scale=params.scale,
            feature_size=params.feature_size,
            normalise_slices=params.normalise_slices,
            fine=params.multiscale,  # the regions below the scale are added as in the texture search
            progress=(lambda f, s: _report(progress, 0.6 * f, s)) if progress is not None else None,
            cancelled=cancelled,
        )
    _check(cancelled)
    if features is None or features.pool != _pool_factor(field.level.shape, paint.budget_mb * 1e6):
        _report(progress, 0.6, STAGE_FEATURES)
        features = block_features(field, paint.budget_mb * 1e6)
    _check(cancelled)
    _report(progress, 0.7, STAGE_TRAIN)
    model = train_painted(field, features, strokes, paint)
    _check(cancelled)
    _report(progress, 0.75, STAGE_PREDICT)
    level = painted_level(field, features, model, paint)
    level = taught_level(field, level, params.sensitivity, painted_cells(strokes, field, 1))
    _check(cancelled)
    taught = replace(field, level=level, notes=field.notes + ("painted",), cache={})
    result = segment_field(
        taught,
        params,
        progress=(lambda f, s: _report(progress, 0.8 + 0.2 * f, s)) if progress is not None else None,
        cancelled=cancelled,
    )
    return strokes_decide(result, strokes), model


def strokes_decide(result: TextureMaskResult, strokes: Iterable[Stroke]) -> TextureMaskResult:
    """A region a stroke runs through is left out or kept as the stroke says (both kinds over it: unchanged).

    The classifier already follows the strokes on the regions it decides; this settles the regions it does
    not, the ones found below the scale (``al_dvc.mask.multiscale``), by the same rule the user sees.
    """
    labels = result.labels
    sizes = {"z": labels.shape[0], "y": labels.shape[1], "x": labels.shape[2]}
    said: dict[int, set[int]] = {}
    for stroke in strokes:
        h_axis, v_axis, n_axis = PLANE_AXES[stroke.plane]
        if stroke.index >= sizes[n_axis]:
            continue
        for h, v in stroke.points:
            at = {n_axis: stroke.index, h_axis: int(round(h)), v_axis: int(round(v))}
            if not all(0 <= at[a] < sizes[a] for a in ("z", "y", "x")):
                continue
            k = int(labels[at["z"], at["y"], at["x"]])
            if k > 0:
                said.setdefault(k, set()).add(stroke.label)
    if not said:
        return result
    regions = []
    for r in result.regions:
        kinds = said.get(r.label, set())
        if len(kinds) == 1:
            r = replace(r, suggested=LEAVE_OUT in kinds)
        regions.append(r)
    return replace(result, regions=tuple(regions))
