"""Regions without texture at every scale: the search below the automatic scale.

The automatic scale is the one at which the material's texture is even; a void much smaller than
it is averaged away there (a 20-voxel pore at a 57-voxel scale). This module looks for regions at a
ladder of smaller scales, on a field of finer blocks (:attr:`TextureField.fine`), and keeps only
what is clearly below the material *at that scale*:

* *reference*: the 1 % quantile ``q(s)`` of the level over the material, the blocks that are
  textured (level >= one half) at about twice the scale and lie farther than that from anything else.
  At small scales the gaps between features of the material reach low levels too; ``q(s)`` says
  how low, from the data;
* *usable scale*: a scale whose reference is below ``Q_FLOOR`` is skipped: the material itself is
  not reliably textured there (sparse beads at a window a few beads wide);
* *seed and grow*: a component of the blocks below ``min(grow, GAMMA * q(s))`` is a region when it
  holds a block below ``KAPPA * q(s)``; ``KAPPA`` follows the sensitivity;
* *new only*: the scales are visited from small to large, and a component is taken only where no
  smaller scale (nor the automatic one) has a region already;
* *outline*: a region's edge at its own scale sits inside the true edge (the window averages the
  texture beyond it in). A scale about a third as large carries it outwards, usable for finding or
  not: its window is narrow, so its edge is sharp even at a threshold as low as its own reference
  allows (``GAMMA * q``); only blocks connected to the region and within half the region's scale
  of it may join, so the gaps of a sparse texture farther out stay out.

The result is a *composite level* on the fine blocks: for the blocks of each region taken, and a
margin around them, the level at its scale rescaled so that its grow threshold falls on the grow
threshold of the sensitivity; 1 elsewhere. The region finder of the texture search
(:func:`al_dvc.mask.segment_field`) turns it into voxel outlines, so walls, the size floor and the
smooth boundary apply as at one scale.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from .texture_level import MIN_WEIGHT, SCALE_SIGMAS, TextureField, _check, material_level, relative_level

LADDER = 1.4  # ratio of consecutive scales
REFERENCE_SCALE = 2.0  # the material is judged at this many times the scale
REFERENCE_QUANTILE = 0.01
REFERENCE_GROW = 0.5  # the material of the reference: textured to at least this at twice the scale
Q_FLOOR = 0.35  # a scale whose reference quantile is lower than this is not used
KAPPA_RANGE = (0.10, 0.30)  # seed threshold over the reference, at sensitivity 0 and 1
GAMMA = 0.8  # grow threshold over the reference (at most the grow threshold of the sensitivity)
MIN_REFERENCE_BLOCKS = 1000  # fewer material blocks than this: no reference, the scale is skipped
REFERENCE_SAMPLE = 2_000_000  # the quantile is taken on at most this many blocks (a regular subsample)
MARGIN_BLOCKS = 2  # the composite level keeps the level of a region's scale this far around it
OUTLINE_SCALE_SHARE = 0.35  # a region's outline is drawn at about this share of the scale that found it ...
OUTLINE_REACH = 0.25  # ... which may move its edge outwards by this share of that scale ...
OUTLINE_MAX_BLOCKS = 16  # ... and by at most this many blocks
OUTLINE_MIN_REFERENCE = 0.05  # an outline scale whose reference quantile is below this is not used
FAR_SHARE = 0.01  # a block is far from what is not material when a window of the reference scale holds less
PYRAMID_SIGMA = 2.9  # blocks: a wider Gaussian is applied on a grid averaged down ...
PYRAMID_STEP = 2.0  # ... by its width over this ...
PYRAMID_MIN_SAMPLES = 16  # ... keeping at least this many samples along each axis (the edges stay exact)
MAX_THREADS = 8  # the Gaussian filters run on this many threads at most (scipy releases the GIL)
MIN_CHUNK = 16  # samples along the split axis per thread, besides the halo


def kappa_for(sensitivity: float) -> float:
    lo, hi = KAPPA_RANGE
    return lo + (hi - lo) * float(min(max(sensitivity, 0.0), 1.0))


def ladder(fine: TextureField, top: float) -> list[float]:
    """The scales searched: from the smallest window the fine blocks resolve up to ``top`` (physical)."""
    thick = [n > 1 for n in fine.shape[::-1]]
    smallest = SCALE_SIGMAS * max(b * d for b, d, t in zip(fine.block, fine.voxel_size, thick) if t)
    out, s = [], smallest
    while s <= top * 1.01:
        out.append(float(s))
        s *= LADDER
    return out


def _box_down(a: NDArray, k: tuple[int, int, int]) -> NDArray[np.float32]:
    """Average ``a`` over boxes of ``k`` (z, y, x); the last box of an axis takes what is left (edge-padded)."""
    pad = [(0, (-n) % f) for n, f in zip(a.shape, k)]
    if any(p[1] for p in pad):
        a = np.pad(a, pad, mode="edge")
    nz, ny, nx = (n // f for n, f in zip(a.shape, k))
    return a.reshape(nz, k[0], ny, k[1], nx, k[2]).mean(axis=(1, 3, 5), dtype=np.float32)


def _linear_up(a: NDArray, k: int, n: int, axis: int) -> NDArray[np.float32]:
    """Linear interpolation of box averages of width ``k`` back to ``n`` samples along ``axis``."""
    if k == 1:
        return a
    c = (np.arange(n) + 0.5) / k - 0.5  # each fine sample's position on the coarse grid
    c = np.clip(c, 0.0, a.shape[axis] - 1.0)
    i0 = np.floor(c).astype(np.intp)
    i1 = np.minimum(i0 + 1, a.shape[axis] - 1)
    w = (c - i0).astype(np.float32)
    shape = [1, 1, 1]
    shape[axis] = n
    w = w.reshape(shape)
    return np.take(a, i0, axis=axis) * (1.0 - w) + np.take(a, i1, axis=axis) * w


def smooth(a: NDArray, sigma_zyx, mode: str = "reflect") -> NDArray[np.float32]:
    """A Gaussian of standard deviation ``sigma_zyx`` (in samples), truncated at three: direct when narrow; when
    wider than ``PYRAMID_SIGMA``, on a grid averaged down by about half the width and interpolated back. The box
    average already has the variance ``k**2 / 12``; the Gaussian adds the rest. The level fields at the large
    scales are smooth, so this loses next to nothing and saves most of the time (see the reference test)."""
    a = np.asarray(a, dtype=np.float32)
    sig = [float(s) for s in sigma_zyx]
    if max(sig) <= PYRAMID_SIGMA:
        return gaussian_threads(a, sig, mode)
    k = tuple(
        max(1, min(int(s / PYRAMID_STEP), n // PYRAMID_MIN_SAMPLES)) if s > PYRAMID_SIGMA else 1 for s, n in zip(sig, a.shape)
    )
    small = _box_down(a, k)
    rest = [math.sqrt(max(s * s - f * f / 12.0, 0.0)) / f for s, f in zip(sig, k)]
    small = gaussian_threads(small, rest, mode)
    for axis in range(3):
        small = _linear_up(small, k[axis], a.shape[axis], axis)
    return np.ascontiguousarray(small, dtype=np.float32)


def gaussian_threads(a: NDArray[np.float32], sigma_zyx, mode: str) -> NDArray[np.float32]:
    """``scipy.ndimage.gaussian_filter`` (truncated at three) on several threads: the array is cut along its
    longest axis into slabs with a halo of the kernel's reach, each filtered whole, the halos dropped."""
    threads = min(os.cpu_count() or 1, MAX_THREADS)
    axis = int(np.argmax(a.shape))
    reach = int(3.0 * float(sigma_zyx[axis]) + 0.5) + 1
    n = a.shape[axis]
    parts = min(threads, n // max(MIN_CHUNK, 2 * reach))
    if parts < 2:
        return ndimage.gaussian_filter(a, sigma_zyx, mode=mode, truncate=3.0)
    out = np.empty_like(a)
    cuts = np.linspace(0, n, parts + 1).astype(int)

    def one(i: int) -> None:
        lo, hi = cuts[i], cuts[i + 1]
        a0, a1 = max(0, lo - reach), min(n, hi + reach)
        src = [slice(None)] * 3
        src[axis] = slice(a0, a1)
        part = ndimage.gaussian_filter(a[tuple(src)], sigma_zyx, mode=mode, truncate=3.0)
        keep = [slice(None)] * 3
        keep[axis] = slice(lo - a0, lo - a0 + (hi - lo))
        dst = [slice(None)] * 3
        dst[axis] = slice(lo, hi)
        out[tuple(dst)] = part[tuple(keep)]

    with ThreadPoolExecutor(max_workers=parts) as pool:
        list(pool.map(one, range(parts)))
    return out


def _window(fine: TextureField, scale: float) -> list[float]:
    """Standard deviation (z, y, x) in blocks that, with the box of the block itself, makes a window of ``scale``."""
    sigma_phys = scale / SCALE_SIGMAS
    out = []
    for b, d, n in zip(fine.block[::-1], fine.voxel_size[::-1], fine.block_energy.shape):
        edge = b * d
        out.append(math.sqrt(max(sigma_phys * sigma_phys - edge * edge / 12.0, 0.0)) / edge if n > 1 else 0.0)
    return out


def aggregate_fast(energy: NDArray, weight: NDArray | None, fine: TextureField, scale: float) -> NDArray[np.float32]:
    """:func:`~al_dvc.mask.texture_level.aggregate_energy` with :func:`smooth` (the reference implementation)."""
    sig = _window(fine, scale)
    if weight is None:
        return smooth(energy, sig)
    total = smooth(energy * weight, sig)
    share = smooth(weight, sig)
    plain = share < MIN_WEIGHT
    out = total / np.maximum(share, np.float32(MIN_WEIGHT))
    if plain.any():
        out[plain] = smooth(energy, sig)[plain]
    return out


def level_at(fine: TextureField, scale: float) -> NDArray[np.float32]:
    """Relative texture level of the fine blocks at ``scale`` (physical)."""
    weight = None if fine.wall is None else (~fine.wall).astype(np.float32)
    energy = fine.block_energy
    if energy is None:
        raise ValueError("the fine texture field carries no block energy")
    aggregated = aggregate_fast(energy, weight, fine, scale)
    if fine.normalise_slices and aggregated.shape[0] > 1:
        level = relative_level(aggregated, True)
    else:  # the material's level from a regular subsample: the same number to a fraction of a percent, faster
        step = max(1, aggregated.size // REFERENCE_SAMPLE)
        ref = material_level(aggregated.ravel()[::step])
        if ref <= 0.0:
            raise ValueError("no texture was found in the volume")
        level = aggregated / np.float32(ref)
    if fine.invalid is not None:
        level[fine.invalid] = 0.0
    return level


def _far_from(outside: NDArray[np.bool_], fine: TextureField, scale: float) -> NDArray[np.bool_]:
    """Blocks that a window of ``scale`` around them keeps clear of ``outside`` (a smoothed indicator: cheap,
    where a distance transform of a large grid is not)."""
    sigma = [
        scale / SCALE_SIGMAS / (b * d) if n > 1 else 0.0 for b, d, n in zip(fine.block, fine.voxel_size, outside.shape[::-1])
    ]
    return smooth(outside.astype(np.float32), sigma[::-1], mode="nearest") < FAR_SHARE


def _quantile(values: NDArray, q: float) -> float:
    step = max(1, values.size // REFERENCE_SAMPLE)
    return float(np.quantile(values[::step], q))


@dataclass(frozen=True, eq=False)
class Ladder:
    """What the search below the scale measures, whatever the sensitivity: kept on the fine field, so that a new
    sensitivity only cuts again (the levels as float16, a fraction of a percent off, half the memory)."""

    scales: tuple[float, ...]  # the ladder, physical
    reference: dict  # scale -> q(s), for every scale with enough material to tell
    levels: dict  # scale -> level (float16), for the usable scales and the outline scales they need

    def used(self) -> tuple[float, ...]:
        return tuple(t for t in self.scales if self.reference.get(t, 0.0) >= Q_FLOOR)

    def outline_scale(self, s: float) -> float | None:
        """The scale that draws the outline of a region found at ``s`` (None: its own)."""
        below = [t for t in self.scales if t <= OUTLINE_SCALE_SHARE * s and self.reference.get(t, 0.0) >= OUTLINE_MIN_REFERENCE]
        return below[-1] if below else None

    def level(self, s: float) -> NDArray[np.float32]:
        return self.levels[s].astype(np.float32)


def measure_ladder(fine: TextureField, top: float, cancelled=None) -> Ladder:
    """The levels and references of the ladder up to ``top``; cached on ``fine`` (``fine.cache``)."""
    key = ("ladder", round(float(top), 6))
    cached = fine.cache.get(key) if fine.cache is not None else None
    if cached is not None:
        return cached
    scales = tuple(ladder(fine, top))
    reference: dict[float, float] = {}
    work: dict[float, NDArray[np.float32]] = {}
    keep: dict[float, NDArray[np.float32]] = {}  # float32 until the outline scales are known

    def level(t: float) -> NDArray[np.float32]:
        if t not in work:
            work[t] = level_at(fine, t)
        return work[t]

    for s in scales:
        _check(cancelled)
        here = level(s)
        ref_scale = REFERENCE_SCALE * s
        nearest = min(scales, key=lambda t: abs(math.log(t / ref_scale)))  # 1.4^2 = 1.96: a scale of the ladder
        ref = level(nearest if abs(math.log(nearest / ref_scale)) < 0.1 else ref_scale)
        material = _far_from(ref < REFERENCE_GROW, fine, ref_scale)
        if np.count_nonzero(material) >= MIN_REFERENCE_BLOCKS:
            reference[s] = _quantile(here[material], REFERENCE_QUANTILE)
            if reference[s] >= OUTLINE_MIN_REFERENCE:
                keep[s] = here
        del material
        for old in [t for t in work if t <= s]:  # the ladder only goes up
            del work[old]
    measured = Ladder(scales=scales, reference=reference, levels={})
    needed = set(measured.used())
    needed |= {o for o in (measured.outline_scale(s) for s in measured.used()) if o is not None}
    levels = {t: keep[t].astype(np.float16) for t in sorted(needed) if t in keep}
    del keep
    measured = Ladder(scales=scales, reference=reference, levels=levels)
    if fine.cache is not None:
        fine.cache[key] = measured
    return measured


def composite_level(
    fine: TextureField,
    top: float,
    sensitivity: float,
    grow: float,
    taken: NDArray[np.bool_] | None = None,
    cancelled=None,
) -> tuple[NDArray[np.float32] | None, tuple[float, ...]]:
    """The composite level of the regions found below the automatic scale ``top``, and the scales used.

    Args:
        fine: the field of fine blocks (:attr:`TextureField.fine`).
        top: the largest scale searched (the automatic scale), physical.
        sensitivity: 0..1, as in :class:`~al_dvc.mask.TextureMaskParams`.
        grow: the grow threshold of that sensitivity; the composite puts each region's edge there.
        taken: fine blocks that already belong to a region (of the search at ``top``): not found again.

    Returns ``(None, scales)`` when nothing new is found.
    """
    measured = measure_ladder(fine, top, cancelled)
    used = measured.used()
    if not used:
        return None, used
    kappa = kappa_for(sensitivity)
    shape = fine.block_energy.shape
    found = np.zeros(shape, dtype=bool) if taken is None else taken.copy()
    composite = None
    for s in used:
        _check(cancelled)
        here = measured.level(s)
        q = measured.reference[s]
        seed_s, grow_s = kappa * q, min(grow, GAMMA * q)
        labels, n = ndimage.label(here < grow_s)
        if n == 0:
            continue
        seeded = np.zeros(n + 1, dtype=bool)
        seeded[np.unique(labels[here < seed_s])] = True
        seeded[np.unique(labels[found])] = False  # a smaller scale (or the automatic one) has it already
        seeded[0] = False
        if not seeded.any():
            continue
        hit = seeded[labels]
        low = labels > 0
        del labels
        found |= hit
        if composite is None:
            composite = np.ones(shape, dtype=np.float32)
        # the margin keeps this scale's level where it is above the grow threshold: a low component next to the
        # region that was not seeded stays out of it
        near = ndimage.binary_dilation(hit, iterations=MARGIN_BLOCKS) & (hit | ~low)
        del low
        scaled = np.where(near, here * np.float32(grow / grow_s), np.float32(1.0))
        s_o = measured.outline_scale(s)
        if s_o is not None and s_o in measured.levels:
            q_o = measured.reference[s_o]
            sharp = _sharper_edge(hit, measured.level(s_o), min(grow, GAMMA * q_o), fine, s, grow)
            if sharp is not None:
                np.minimum(scaled, sharp, out=scaled)
        np.minimum(composite, scaled, out=composite)
    return composite, used


def _sharper_edge(hit, level0, grow0: float, fine: TextureField, scale: float, grow: float) -> NDArray[np.float32] | None:
    """``level0`` (of a smaller scale, edge at ``grow0``) around the regions ``hit`` found at ``scale``, rescaled so
    that ``grow0`` falls on ``grow``: its blocks below ``grow0`` that are connected to a region and within
    ``OUTLINE_REACH * scale`` of it; 1 elsewhere."""
    step = min(b * d for b, d, n in zip(fine.block, fine.voxel_size, fine.shape[::-1]) if n > 1)
    reach = int(min(OUTLINE_MAX_BLOCKS, max(1, math.ceil(OUTLINE_REACH * scale / step))))
    zone = ndimage.binary_dilation(hit, iterations=reach)
    low = zone & (level0 < grow0)
    labels, n = ndimage.label(low | hit)
    if n == 0:
        return None
    touching = np.zeros(n + 1, dtype=bool)
    touching[np.unique(labels[hit])] = True
    touching[0] = False
    keep = touching[labels] & zone
    del labels, low, zone
    return np.where(keep, np.minimum(level0 * np.float32(grow / grow0), np.float32(1.0)), np.float32(1.0)).astype(np.float32)
