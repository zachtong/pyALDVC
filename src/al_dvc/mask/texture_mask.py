"""Candidate regions without texture, and the mask that leaves them out.

:func:`texture_candidates` measures the relative texture level of a volume
(:mod:`al_dvc.mask.texture_level`) and returns every connected region where it is low: a label
volume and one :class:`Region` per label. Nothing is chosen for the user beyond a suggestion:
every region above the size floor is kept, none is filled, the largest is not preferred. The
mask is binary; the subsets that straddle its edge are the business of subset splitting.

How a region is found, on the grid of blocks of the texture field:

* *grow*: the blocks whose level is below the grow threshold form connected components
  (6-connected);
* *seed*: a component is a region when its lowest level is below the seed threshold, i.e. when
  a whole analysis window fits (nearly) inside something textureless. Material whose texture is
  merely weaker never gets there, however large it is;
* *wall*: where a sharp step of the grey value surrounds the component (blocks cut by a wall,
  and a mean inside that differs clearly from the material's), the region is taken to that wall
  instead: the blocks on the region's side of the grey value halfway between the two;
* *floor*: components smaller than ``min_region`` are dropped;
* *boundary*: the level (or the grey value) is interpolated to the voxels around each component
  and thresholded there, so the edge of a region is as smooth as the field and not as coarse
  as the blocks.

``sensitivity`` moves both thresholds: the seed threshold from 0.10 to 0.40 of the material's
texture energy and the grow threshold from 0.40 to 0.60. At the default 0.5 the grow threshold is
one half, which puts a straight boundary between texture and none where it is.

*Below the scale* (``multiscale``, on by default): the scale at which the material is even can be
far larger than a void (a 20-voxel pore at a 57-voxel scale). The field then carries a second
measurement on finer blocks, and :mod:`al_dvc.mask.multiscale` looks for regions at a ladder of
smaller scales, each judged against the material at that scale. Those regions are added to the ones
at the scale, where these have none.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields, replace
from typing import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .texture_level import (
    Progress,
    TextureField,
    _check,
    _report,
    as_triple,
    check_volume,
    texture_field,
)

SEED_RANGE = (0.10, 0.40)  # seed threshold at sensitivity 0 and 1
GROW_RANGE = (0.40, 0.60)  # grow threshold at sensitivity 0 and 1
SUGGEST_MARGIN = 0.8  # a region is suggested when its lowest level is below this share of the seed threshold
FLOOR_DIAMETER = 0.5  # automatic size floor: a sphere of this many analysis scales across
DARK_SIGMAS = 2.0  # "dark": mean below that of the surrounding material by this many of its standard deviations
STEP_SIGMAS = 8.0  # the grey value marks the wall of a region when it differs from the material's by this many
WALL_RING_SHARE = 0.2  # ... and this share of the blocks along that wall were found to be cut by a step
SURROUND_LEVEL = 0.75  # blocks at least this textured are "surrounding material"
MASK_SLAB_VOXELS = 16_000_000

STAGE_REGIONS = "regions"
STAGE_MASK = "mask"
STAGES = ("feature size", "texture", "scale", STAGE_REGIONS, STAGE_MASK)  # for translation tables

KIND_DARK = "dark"
KIND_FLAT = "flat"
KINDS = (KIND_DARK, KIND_FLAT)


@dataclass(frozen=True)
class TextureMaskParams:
    """Settings of the texture mask. ``None`` means "choose it"; a result carries the choices made.

    Attributes:
        scale: width of the neighbourhood the texture is measured over, in the units of the voxel
            size (about one subset; four standard deviations of a Gaussian window).
        sensitivity: 0 finds only what is clearly without texture, 1 also what is weakly textured.
        normalise_slices: compensate depth attenuation (confocal); leave off for CT.
        min_region: smallest region kept, as a physical volume.
        feature_size: correlation length of the texture ``(x, y, z)``, physical (advanced).
        multiscale: also search at every smaller scale, down to what the texture allows, so that regions
            smaller than ``scale`` are found too (:mod:`al_dvc.mask.multiscale`).
    """

    scale: float | None = None
    sensitivity: float = 0.5
    normalise_slices: bool = False
    min_region: float | None = None
    feature_size: tuple[float, float, float] | None = None
    multiscale: bool = True

    def __post_init__(self) -> None:
        def number(value, name: str, low: float, strict: bool) -> float:
            if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
                raise ValueError(f"{name} must be a number, got {value!r}")
            v = float(value)
            if not math.isfinite(v) or v < low or (strict and v == low):
                raise ValueError(f"{name} must be {'above' if strict else 'at least'} {low:g}, got {value!r}")
            return v

        if self.scale is not None:
            object.__setattr__(self, "scale", number(self.scale, "scale", 0.0, True))
        s = number(self.sensitivity, "sensitivity", 0.0, False)
        if s > 1.0:
            raise ValueError(f"sensitivity must be between 0 and 1, got {self.sensitivity!r}")
        object.__setattr__(self, "sensitivity", s)
        if not isinstance(self.normalise_slices, (bool, np.bool_)):
            raise ValueError(f"normalise_slices must be true or false, got {self.normalise_slices!r}")
        object.__setattr__(self, "normalise_slices", bool(self.normalise_slices))
        if self.min_region is not None:
            object.__setattr__(self, "min_region", number(self.min_region, "min_region", 0.0, False))
        if self.feature_size is not None:
            object.__setattr__(self, "feature_size", as_triple(self.feature_size, "feature_size"))
        if not isinstance(self.multiscale, (bool, np.bool_)):
            raise ValueError(f"multiscale must be true or false, got {self.multiscale!r}")
        object.__setattr__(self, "multiscale", bool(self.multiscale))

    def as_dict(self) -> dict:
        """Plain values only, ready for JSON."""
        out = asdict(self)
        if out["feature_size"] is not None:
            out["feature_size"] = list(out["feature_size"])
        return out

    @classmethod
    def from_dict(cls, data: dict | None) -> TextureMaskParams:
        """The inverse of :meth:`as_dict`; keys of a newer version are ignored, wrong values are an error.

        Settings saved before the search below the scale existed have no ``multiscale``: they replay without
        it, as they were made.
        """
        data = dict(data or {})
        known = {f.name for f in fields(cls)}
        out = {k: v for k, v in data.items() if k in known}
        out.setdefault("multiscale", False)
        return cls(**out)


@dataclass(frozen=True)
class Region:
    """One candidate region that cannot be tracked."""

    label: int  # value in ``labels``, >= 1, largest region first
    voxels: int
    volume: float  # physical
    centroid: tuple[float, float, float]  # (x, y, z), voxels
    bbox: tuple[slice, slice, slice]  # (z, y, x)
    seed: tuple[int, int, int]  # (z, y, x): the least textured place of the region, a voxel inside it
    touches_border: bool
    kind: str  # "dark": darker than the material around it; "flat": as bright or brighter, but textureless
    suggested: bool  # the proposal: leave this region out
    texture: float  # texture contrast (standard deviation) at the seed, relative to the material: 0 = none
    mean: float  # grey value of the region, in the units of the volume
    surround_mean: float  # grey value of the material around it (NaN when there is none)


@dataclass(frozen=True, eq=False)
class TextureMaskResult:
    """Candidate regions of one volume.

    ``labels`` is ``(nz, ny, nx)``: 0 is textured material, ``k >= 1`` the region ``regions[k - 1]``.
    Its dtype is the smallest unsigned integer that holds the number of regions (``uint8`` up to 255
    regions), not always ``int32``: a label volume of a 2000^3 scan is 8 GB instead of 32.
    """

    labels: NDArray
    regions: tuple[Region, ...]
    params: TextureMaskParams  # with the automatic values filled in, so that a replay is exact
    scale_voxels: tuple[float, float, float]  # (x, y, z)
    thresholds: tuple[float, float]  # (seed, grow), as fractions of the material's texture energy
    spread: float  # relative spread of the texture level inside the material (0.15 is the aim)
    notes: tuple[str, ...] = ()  # codes, see ``al_dvc.mask.NOTES``
    scales: tuple[float, ...] = ()  # the smaller scales searched as well (physical), empty without multiscale

    def mask(self, exclude: Iterable[int] | None = None) -> NDArray[np.bool_]:
        """``True`` = material. ``exclude`` lists the labels to leave out; ``None`` takes the suggested regions."""
        if exclude is None:
            chosen = [r.label for r in self.regions if r.suggested]
        else:
            chosen = [int(k) for k in exclude]
        lut = np.ones(len(self.regions) + 1, dtype=bool)
        for k in chosen:
            if not 1 <= k <= len(self.regions):
                raise ValueError(f"no region {k}: the result has {len(self.regions)} region(s)")
            lut[k] = False
        return lut[self.labels]


def thresholds_for(sensitivity: float) -> tuple[float, float]:
    """``(seed, grow)`` thresholds on the relative texture energy."""
    s = float(sensitivity)
    return (
        SEED_RANGE[0] + s * (SEED_RANGE[1] - SEED_RANGE[0]),
        GROW_RANGE[0] + s * (GROW_RANGE[1] - GROW_RANGE[0]),
    )


def regions_at(labels, seeds: Iterable[tuple[int, int, int]]) -> list[int]:
    """Labels under the seed voxels ``(z, y, x)``, in order, without repeats; seeds on material or outside are dropped."""
    lab = np.asarray(labels) if not hasattr(labels, "shape") else labels
    out: list[int] = []
    for seed in seeds:
        try:
            z, y, x = (int(v) for v in seed)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"a seed is three voxel indices (z, y, x), got {seed!r}") from exc
        if not (0 <= z < lab.shape[0] and 0 <= y < lab.shape[1] and 0 <= x < lab.shape[2]):
            continue
        k = int(lab[z, y, x])
        if k > 0 and k not in out:
            out.append(k)
    return out


# ----------------------------------------------------------------------------- regions on the block grid
def default_min_region(field: TextureField) -> float:
    """Volume of a sphere half an analysis scale across, flattened along an axis the volume is thinner on."""
    d = FLOOR_DIAMETER * field.scale
    edges = [min(d, n * v) for n, v in zip(field.shape[::-1], field.voxel_size)]
    return math.pi / 6.0 * edges[0] * edges[1] * edges[2]


@dataclass
class _BlockRegions:
    """Regions on the block grid, numbered from 1 by the order they were found in."""

    labels: NDArray
    positions: list  # block of the lowest level of each region
    lowest: list  # that level
    step: list  # (sign, threshold, sharp) of the grey-value cue; sign 0 where it is not used
    grey: list  # (mean, surround_mean, darker than the material)


def _surround(grid: NDArray, field: TextureField, distance: NDArray, free: NDArray, window, reach: int) -> tuple[float, float]:
    """Median and robust standard deviation of ``grid`` in the material around a region.

    The material is taken between ``reach`` and ``2 * reach`` blocks from the region: where a wall
    between two grey levels hides the texture level, the textureless core found from the texture
    alone can stop short of the wall, and nearer blocks may still be void.
    """
    near = (distance > reach) & (distance <= 2 * reach) & free[window] & (field.level[window] >= SURROUND_LEVEL)
    values = grid[window][near]
    if values.size < 8:
        values = grid[free & (field.level >= SURROUND_LEVEL)]
    if values.size == 0:
        return float("nan"), float("nan")
    centre = float(np.median(values))
    return centre, 1.4826 * float(np.median(np.abs(values - centre)))


def _block_regions(field: TextureField, seed: float, grow: float, min_region: float) -> _BlockRegions:
    """Seeded components of low texture, each grown to its wall where the grey value shows one."""
    level = field.level
    lab, n = ndimage.label(level < grow)
    out = _BlockRegions(np.zeros(level.shape, dtype=np.int32), [], [], [], [])
    if n == 0:
        return out
    index = np.arange(1, n + 1)
    lowest = np.asarray(ndimage.minimum(level, lab, index))
    counts = np.bincount(lab.ravel(), minlength=n + 1)[1:]
    seeded = index[lowest < seed]
    if seeded.size == 0:
        return out
    seeded = seeded[np.argsort(-counts[seeded - 1], kind="stable")]
    positions = ndimage.minimum_position(level, lab, seeded)
    boxes = ndimage.find_objects(lab)
    free = lab == 0  # blocks of no low-texture component: where material can be
    reach = math.ceil(3.0 * max(field.sigma_blocks)) + 1
    block_volume = math.prod(b * d for b, d in zip(field.block, field.voxel_size))
    for k, pos in zip(seeded, positions):
        pos = tuple(int(v) for v in pos)
        window = tuple(slice(max(0, s.start - 2 * reach), min(m, s.stop + 2 * reach)) for s, m in zip(boxes[k - 1], level.shape))
        own = lab[window] == k
        mean = float(field.local_mean[pos])
        distance = ndimage.distance_transform_edt(~own)
        wide, wide_sd = _surround(field.mean, field, distance, free, window, reach)
        dark = math.isfinite(wide) and float(field.mean[pos]) < wide - DARK_SIGMAS * wide_sd
        around = float("nan")
        sign, threshold, sharp = 0.0, 0.0, False
        grown = own & (out.labels[window] == 0)
        # Where a sharp wall between two grey levels surrounds the region, the grey value marks it
        # better than the texture does (the wall hides the texture level next to it): the block
        # means if they are clean enough, their smoothed version if not.
        for grid, is_sharp in ((field.block_mean, True), (field.local_mean, False)):
            if field.wall is None:
                break
            around, sd = _surround(grid, field, distance, free, window, reach)
            if not (math.isfinite(around) and mean != around and abs(mean - around) > STEP_SIGMAS * sd):
                continue
            direction = 1.0 if mean > around else -1.0
            beyond = direction * (grid[window] - 0.5 * (mean + around)) > 0
            parts, _ = ndimage.label(beyond & (distance <= reach) & (out.labels[window] == 0))
            touched = np.unique(parts[grown])
            candidate = np.isin(parts, touched[touched > 0])
            ring = ndimage.binary_dilation(candidate) & ~ndimage.binary_erosion(candidate, border_value=1)
            if candidate.any() and ring.any() and field.wall[window][ring].mean() >= WALL_RING_SHARE:
                sign, threshold, sharp, grown = direction, 0.5 * (mean + around), is_sharp, candidate
                break
        if sign == 0.0:
            around, _ = _surround(field.local_mean, field, distance, free, window, reach)
        if grown.sum() * block_volume < 0.5 * min_region:  # the exact floor is applied on the voxels
            continue
        number = len(out.positions) + 1
        out.labels[window][grown] = number
        out.positions.append(pos)
        out.lowest.append(float(lowest[k - 1]))
        out.step.append((sign, threshold, sharp))
        out.grey.append((mean, around, dark))
    return out


def _axis_map(n: int, b: int, nc: int):
    """For the voxels of one axis: the two blocks to interpolate between, the weight of the second, and the own block."""
    t = np.clip((np.arange(n) + 0.5) / b - 0.5, 0.0, nc - 1.0)
    i0 = np.minimum(t.astype(np.intp), max(nc - 2, 0))
    w = (t - i0).astype(np.float32)
    i1 = np.minimum(i0 + 1, nc - 1)
    own = np.minimum(np.arange(n) // b, nc - 1)
    return i0, i1, w, own


def _interpolate(grid: NDArray, zmap, ymap, xmap) -> NDArray[np.float32]:
    """Trilinear interpolation of a block field to the voxels selected by three axis maps ``(i0, i1, w)``."""
    (i0z, i1z, wz), (i0y, i1y, wy), (i0x, i1x, wx) = zmap, ymap, xmap
    cy0, cx0 = int(i0y.min()), int(i0x.min())
    part = grid[:, cy0 : int(i1y.max()) + 1, cx0 : int(i1x.max()) + 1]
    q = part[i0z] * (1.0 - wz)[:, None, None] + part[i1z] * wz[:, None, None]
    q = q[:, i0y - cy0, :] * (1.0 - wy)[None, :, None] + q[:, i1y - cy0, :] * wy[None, :, None]
    return q[:, :, i0x - cx0] * (1.0 - wx)[None, None, :] + q[:, :, i1x - cx0] * wx[None, None, :]


def _voxel_labels(field: TextureField, blocks: _BlockRegions, grow: float, progress, cancelled) -> tuple[NDArray, NDArray]:
    """Label volume at full resolution and the voxel count of every label.

    Around every region (its blocks and the ring of blocks next to them) the texture level, and
    the local mean where the region has a grey-value cue, are interpolated to the voxels and
    thresholded there; a voxel takes the label of the region its block belongs to.
    """
    nz, ny, nx = field.shape
    bx, by, bz = field.block
    nzc, nyc, nxc = field.level.shape
    n = len(blocks.positions)
    dtype = np.uint8 if n <= 255 else np.uint16 if n <= 65535 else np.int32
    labels = np.zeros((nz, ny, nx), dtype=dtype)
    counts = np.zeros(n + 1, dtype=np.int64)
    if n == 0:
        return labels, counts
    reach = ndimage.maximum_filter(blocks.labels, size=3, mode="nearest").astype(dtype)
    threshold = np.array([0.0] + [t for _, t, _ in blocks.step], dtype=np.float32)
    cues = []  # (grid, sign per label) for the block means and for their smoothed version
    for grid, is_sharp in ((field.block_mean, True), (field.local_mean, False)):
        sign = np.array([0.0] + [s if sharp == is_sharp else 0.0 for s, _, sharp in blocks.step], dtype=np.float32)
        if np.any(sign != 0):
            cues.append((grid, sign))
    mz, my, mx = _axis_map(nz, bz, nzc), _axis_map(ny, by, nyc), _axis_map(nx, bx, nxc)
    plane_any = reach.any(axis=(1, 2))
    step = max(1, MASK_SLAB_VOXELS // max(1, ny * nx))
    for z0 in range(0, nz, step):
        _check(cancelled)
        z1 = min(nz, z0 + step)
        kz = mz[3][z0:z1]
        if not plane_any[kz[0] : kz[-1] + 1].any():
            continue
        sub = reach[kz[0] : kz[-1] + 1]
        ys = np.flatnonzero(sub.any(axis=(0, 2)))
        xs = np.flatnonzero(sub.any(axis=(0, 1)))
        y0, y1 = int(ys[0]) * by, ny if ys[-1] == nyc - 1 else int(ys[-1] + 1) * by
        x0, x1 = int(xs[0]) * bx, nx if xs[-1] == nxc - 1 else int(xs[-1] + 1) * bx
        maps = tuple(tuple(a[lo:hi] for a in m[:3]) for m, lo, hi in ((mz, z0, z1), (my, y0, y1), (mx, x0, x1)))
        own = reach[np.ix_(kz, my[3][y0:y1], mx[3][x0:x1])]
        inside = _interpolate(field.level, *maps) < grow
        for grid, sign in cues:  # a region with a grey-value cue is bounded by it, not by the texture level
            cued = sign[own]
            grey = _interpolate(grid, *maps)
            inside = np.where(cued != 0, cued * (grey - threshold[own]) > 0, inside)
        own[~inside] = 0
        labels[z0:z1, y0:y1, x0:x1] = own
        counts += np.bincount(own.ravel(), minlength=n + 1)
        _report(progress, 0.92 + 0.07 * z1 / nz, STAGE_MASK)
    return labels, counts


def _relabel(labels: NDArray, lut: NDArray) -> None:
    """``labels = lut[labels]`` in place, slab by slab."""
    step = max(1, MASK_SLAB_VOXELS // max(1, labels.shape[1] * labels.shape[2]))
    lut = lut.astype(labels.dtype)
    for z0 in range(0, labels.shape[0], step):
        part = labels[z0 : z0 + step]
        if part.any():
            labels[z0 : z0 + step] = lut[part]


def _seed_voxel(labels: NDArray, label: int, block_pos, field: TextureField) -> tuple[int, int, int]:
    """The voxel at the centre of the block with the lowest level; the nearest voxel of the region if that one is not in it."""
    bx, by, bz = field.block
    target = tuple(min(int(k * b + b // 2), n - 1) for k, b, n in zip(block_pos, (bz, by, bx), field.shape))
    if int(labels[target]) == label:
        return target
    reach = 2 * max(bx, by, bz)
    while True:
        box = tuple(slice(max(0, t - reach), min(n, t + reach + 1)) for t, n in zip(target, field.shape))
        found = np.argwhere(labels[box] == label)
        if found.size:
            found += np.array([s.start for s in box])
            nearest = found[np.argmin(((found - np.array(target)) ** 2).sum(axis=1))]
            return tuple(int(v) for v in nearest)
        if all(s.start == 0 and s.stop == n for s, n in zip(box, field.shape)):
            raise RuntimeError(f"region {label} has no voxel")  # unreachable: empty regions are dropped before
        reach *= 2


def segment_field(
    field: TextureField,
    params: TextureMaskParams | None = None,
    *,
    progress: Progress | None = None,
    cancelled=None,
) -> TextureMaskResult:
    """Candidate regions of a texture field for the sensitivity and size floor of ``params``.

    The scale, feature size and slice normalisation of ``params`` are those the field was made
    with; they are copied from the field into the result.
    """
    params = params if params is not None else TextureMaskParams()
    if field.fine is None or not params.multiscale:
        return _segment(field, params, progress, cancelled)
    main = _segment(field, params, progress, cancelled)
    # an automatic size floor stays automatic: the regions below the scale have a floor of their own
    main = replace(main, params=replace(main.params, min_region=params.min_region))
    return _with_smaller_scales(field, params, main, cancelled)


def _segment(field: TextureField, params: TextureMaskParams, progress, cancelled) -> TextureMaskResult:
    """The regions of ``field`` at its own scale."""
    seed, grow = thresholds_for(params.sensitivity)
    min_region = params.min_region if params.min_region is not None else default_min_region(field)
    _report(progress, 0.9, STAGE_REGIONS)
    blocks = _block_regions(field, seed, grow, min_region)
    found = len(blocks.positions)
    _check(cancelled)
    _report(progress, 0.92, STAGE_MASK)
    labels, counts = _voxel_labels(field, blocks, grow, progress, cancelled)
    voxel_volume = math.prod(field.voxel_size)
    kept = [k for k in range(1, found + 1) if counts[k] > 0 and counts[k] * voxel_volume >= min_region]
    kept.sort(key=lambda k: (-int(counts[k]), k))
    if kept != list(range(1, found + 1)):
        lut = np.zeros(found + 1, dtype=np.int64)
        lut[kept] = np.arange(1, len(kept) + 1)
        _relabel(labels, lut)
        if len(kept) <= 255 < found:
            labels = labels.astype(np.uint8)
    boxes = ndimage.find_objects(labels, max_label=len(kept)) if kept else []
    regions = []
    for new, old in enumerate(kept, start=1):
        _check(cancelled)
        pos = blocks.positions[old - 1]
        box = boxes[new - 1]
        mean, around, dark = blocks.grey[old - 1]
        where = np.argwhere(blocks.labels == old)
        centre = [(float(np.mean(where[:, a])) + 0.5) * b - 0.5 for a, b in zip((2, 1, 0), field.block)]
        centre = [min(max(c, s.start), s.stop - 1.0) for c, s in zip(centre, box[::-1])]
        low = blocks.lowest[old - 1]
        regions.append(
            Region(
                label=new,
                voxels=int(counts[old]),
                volume=float(counts[old] * voxel_volume),
                centroid=(float(centre[0]), float(centre[1]), float(centre[2])),
                bbox=tuple(box),
                seed=_seed_voxel(labels, new, pos, field),
                touches_border=any(s.start == 0 or s.stop == n for s, n in zip(box, field.shape)),
                kind=KIND_DARK if dark else KIND_FLAT,
                suggested=low <= SUGGEST_MARGIN * seed,
                texture=float(math.sqrt(max(low, 0.0))),
                mean=mean,
                surround_mean=around,
            )
        )
    _report(progress, 1.0, STAGE_MASK)
    filled = replace(
        params,
        scale=field.scale,
        min_region=float(min_region),
        feature_size=field.feature_size,
        normalise_slices=field.normalise_slices,
    )
    return TextureMaskResult(
        labels=labels,
        regions=tuple(regions),
        params=filled,
        scale_voxels=field.scale_voxels,
        thresholds=(seed, grow),
        spread=field.spread,
        notes=field.notes,
    )


def _taken_on(fine: TextureField, result: TextureMaskResult, every: bool = False) -> NDArray[np.bool_] | None:
    """Fine blocks whose centre voxel lies in a suggested region of ``result`` (in any of them, with ``every``)."""
    chosen = [r.label for r in result.regions if r.suggested or every]
    if not chosen:
        return None
    lut = np.zeros(len(result.regions) + 1, dtype=bool)
    lut[chosen] = True
    centres = [
        np.minimum(np.arange(n) * b + b // 2, size - 1)
        for n, b, size in zip(fine.block_energy.shape, fine.block[::-1], fine.shape)
    ]
    return lut[result.labels[np.ix_(*centres)]]


def _drop_replaced(main: TextureMaskResult, extra_labels: NDArray) -> TextureMaskResult:
    """``main`` without its regions that were found but not suggested and that a region below the scale mostly
    covers: the smaller scale judged that place against the material and found it clear, so its outline replaces
    the vaguer one."""
    unsure = [r for r in main.regions if not r.suggested]
    if not unsure:
        return main
    covered = np.bincount(main.labels[extra_labels > 0].ravel(), minlength=len(main.regions) + 1)
    drop = {r.label for r in unsure if covered[r.label] > 0.5 * r.voxels}
    if not drop:
        return main
    kept = [r for r in main.regions if r.label not in drop]
    lut = np.zeros(len(main.regions) + 1, dtype=main.labels.dtype)
    for k, r in enumerate(kept, start=1):
        lut[r.label] = k
    return replace(main, labels=lut[main.labels], regions=tuple(replace(r, label=k) for k, r in enumerate(kept, start=1)))


def _with_smaller_scales(field: TextureField, params: TextureMaskParams, main: TextureMaskResult, cancelled) -> TextureMaskResult:
    """``main`` with the regions found below its scale added where it has none, all numbered by size."""
    from .multiscale import composite_level

    fine = field.fine
    _, grow = thresholds_for(params.sensitivity)
    # a painted result is the user's decision: none of its regions is found again or replaced, kept or not
    painted = "painted" in field.notes
    taken = _taken_on(fine, main, every=painted)
    composite, used = composite_level(fine, field.scale, params.sensitivity, grow, taken, cancelled)
    if composite is None:
        return replace(main, scales=used)
    small = replace(fine, level=composite, fine=None, scale=float(used[0]), notes=(), cache={})
    # the size floor of the regions found below the scale follows the smallest scale searched, unless one is set
    extra = _segment(small, replace(params, multiscale=False), None, cancelled)
    if not extra.regions:
        return replace(main, scales=used)
    _check(cancelled)
    if not painted:
        main = _drop_replaced(main, extra.labels)
    n_main, n_extra = len(main.regions), len(extra.regions)
    both = [r for r in main.regions] + [r for r in extra.regions]
    total = n_main + n_extra
    dtype = _label_dtype(total)
    labels = np.zeros(field.shape, dtype=dtype)
    lut_main = np.arange(n_main + 1, dtype=dtype)  # first numbering: the regions at the scale, then the others
    lut_extra = np.concatenate([[0], np.arange(n_main + 1, total + 1)]).astype(dtype)
    labels[...] = lut_main[main.labels]
    free = labels == 0
    labels[free] = lut_extra[extra.labels[free]]  # where the regions at the scale have the voxel, they keep it
    del free
    counts = count_labels(labels, total)
    # number them by their size once merged (largest first), dropping a region that lost every voxel
    order = sorted((k for k in range(1, total + 1) if counts[k] > 0), key=lambda k: (-int(counts[k]), k))
    if order != list(range(1, total + 1)):
        lut = np.zeros(total + 1, dtype=dtype)
        lut[order] = np.arange(1, len(order) + 1)
        _relabel_slabs(labels, lut)
    boxes = ndimage.find_objects(labels, max_label=len(order))
    voxel_volume = math.prod(field.voxel_size)
    regions = []
    for new, old in enumerate(order, start=1):
        region = both[old - 1]
        seed = region.seed
        if int(labels[seed]) != new:  # the seed went to a region at the scale: any voxel of the region will do
            box = boxes[new - 1]
            local = np.argwhere(labels[box] == new)[0]
            seed = tuple(int(v + sl.start) for v, sl in zip(local, box))
        n = int(counts[old])
        regions.append(
            replace(region, label=new, voxels=n, volume=float(n * voxel_volume), bbox=tuple(boxes[new - 1]), seed=seed)
        )
    return replace(main, labels=labels, regions=tuple(regions), scales=used)


COUNT_SLAB_VOXELS = 8_000_000  # labels counted this many voxels at a time (bincount widens them to 64 bits)


def _label_dtype(n: int):
    return np.uint8 if n <= 255 else (np.uint16 if n <= 65535 else np.uint32)


def count_labels(labels: NDArray, n: int) -> NDArray[np.int64]:
    """Voxels of each label ``0..n``, counted slab by slab: a whole-volume ``bincount`` would make a 64-bit copy
    of a label volume that is 8 bits."""
    counts = np.zeros(n + 1, dtype=np.int64)
    per = max(1, COUNT_SLAB_VOXELS // max(1, labels.shape[1] * labels.shape[2]))
    for z in range(0, labels.shape[0], per):
        counts += np.bincount(labels[z : z + per].ravel(), minlength=n + 1)[: n + 1]
    return counts


def _relabel_slabs(labels: NDArray, lut: NDArray) -> None:
    """``labels[...] = lut[labels]`` in place, slab by slab."""
    per = max(1, COUNT_SLAB_VOXELS // max(1, labels.shape[1] * labels.shape[2]))
    for z in range(0, labels.shape[0], per):
        labels[z : z + per] = lut[labels[z : z + per]]


def texture_candidates(
    volume,
    voxel_size=(1.0, 1.0, 1.0),
    params: TextureMaskParams | None = None,
    *,
    progress: Progress | None = None,
    cancelled=None,
) -> TextureMaskResult:
    """Candidate regions without texture in ``volume`` (``(nz, ny, nx)``, any real dtype).

    Args:
        volume: the grey values. Non-finite voxels count as textureless.
        voxel_size: ``(x, y, z)`` or one number; the scale and the size floor are in its units.
        params: :class:`TextureMaskParams`; ``None`` takes the defaults.
        progress: ``progress(fraction, stage)`` with ``stage`` one of :data:`STAGES`.
        cancelled: ``cancelled() -> bool``, asked between the slabs of each stage; yes raises
            :class:`~al_dvc.mask.TextureMaskCancelled`.

    Raises:
        ValueError: the volume is not 3-D, too small, constant, or holds no finite value or no texture.
    """
    params = params if params is not None else TextureMaskParams()
    if not isinstance(params, TextureMaskParams):
        raise ValueError(f"params must be TextureMaskParams, got {type(params).__name__}")
    check_volume(volume)

    def scaled(fraction: float, stage: str) -> None:
        _report(progress, 0.9 * fraction, stage)

    field = texture_field(
        volume,
        voxel_size,
        scale=params.scale,
        feature_size=params.feature_size,
        normalise_slices=params.normalise_slices,
        fine=params.multiscale,
        progress=scaled if progress is not None else None,
        cancelled=cancelled,
    )
    return segment_field(field, params, progress=progress, cancelled=cancelled)
