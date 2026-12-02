"""The texture level of a volume on a coarse grid: the expensive half of the texture mask.

A subset can be tracked where the image has texture and not where it has none (a void, an
inclusion, a destroyed or saturated region). "Texture" is a statistic of a neighbourhood, not of
a voxel, so it is measured in two steps at two scales:

1. *Feature scale.* The volume is smoothed by about half a feature (which removes most of the
   voxel noise and little of the texture) and cut into blocks of about two features. The variance
   inside each block is the texture energy there. A block cut by a sharp wall between two grey
   levels (a dark pore in a bright material) holds the variance of the step, which can be many
   times that of the texture; such blocks are recognised from the means of their neighbours and
   left out, or the wall would hide the void behind it.
2. *Analysis scale.* The block energies are averaged with a Gaussian window wide enough to hold
   many features, so that the energy of the textured material is nearly the same everywhere and
   a region without texture stands out below it. Energies mix linearly, so on a straight boundary
   between texture and none the averaged energy is the mean of the two levels: half the
   material's level is where the boundary is. The width is chosen from the data: the smallest at
   which the material's level is even to about 15 %, which for sparse beads is about five times
   their spacing.

The result, divided by the level of the textured material, is the *relative texture level*: about
1 in the material, near 0 where there is nothing to track. It does not depend on the sensitivity
of the mask, which is why it is a separate step: :func:`al_dvc.mask.segment_field` turns one field
into candidate regions for any sensitivity without reading the volume again.

The block means are kept as well: where a region is bounded by a wall in the grey value, that
wall is a sharper edge than the texture level can give.

The volume is read in slabs and only block sums are kept, so the memory is that of a few slabs and
of the coarse grid whatever the size of the volume.
"""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from dataclasses import field as dataclass_field
from typing import Callable

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage

from al_dvc.texture import THRESHOLDS, analyse_texture, correlation_length

MIN_AXIS = 8  # the two longest axes need this many voxels
PROBE_WINDOW = 64  # edge of the windows the feature size is measured in
PROBE_PER_AXIS = 4  # candidate windows per axis
PROBE_PICKS = 8  # windows analysed
PROBE_PHASE_SIGMA = 4.0  # voxels; smoothing that tells the phases of a window apart
PHASE_SPLIT = 0.8  # share of the smoothed grey values' variance a two-phase split must explain to be one
FEATURE_MIN = 0.5  # voxels; a correlation length below this is voxel noise
FEATURE_MAX = 16.0  # voxels; larger features are not resolved by a 64-voxel window
FEATURE_FALLBACK = 2.0  # voxels, when no correlation length can be measured
CORRELATED_MIN = 0.05  # a correlation at one voxel below this means nothing is correlated beyond a voxel
BLOCK_PER_FEATURE = 2.0  # block edge in correlation lengths
MIN_BLOCK_VOXELS = 8  # a variance of fewer voxels is not a variance
PREFILTER_PER_FEATURE = 0.5  # smoothing before the block variance, in correlation lengths
PREFILTER_MAX = 1.5  # voxels
PREFILTER_MIN = 0.35  # voxels; below this the smoothing is skipped along that axis
SCALE_SIGMAS = 4.0  # the analysis scale is this many standard deviations of the Gaussian window
MAX_COARSE_VOXELS = 24_000_000  # the coarse grid is kept below this (blocks are enlarged)
FINE_SIGMA_VOXELS = 2.0  # the fine blocks resolve a window this many voxels wide (standard deviation)
FINE_MAX_BLOCKS = 8_000_000  # the fine grid is kept below this many blocks (memory of the multi-scale search)
SLAB_VOXELS = 8_000_000  # voxels read per slab, before the halo
WORK_BYTES = 1_500_000_000  # memory the slab workers may use together
SPREAD_TARGET = 0.15  # relative spread of the material's texture level the automatic scale aims at
SCALE_ROUNDS = 4  # the automatic scale is enlarged at most this many times
MAX_SCALE_GROWTH = 8.0  # ... and by at most this factor over its smallest value
MATERIAL_FRACTION = 0.5  # values above this fraction of the 95th percentile count as textured material
PLANE_FLOOR = 0.05  # a slice whose texture energy is below this fraction of the best slice is lost
ENERGY_CAP = 6.0  # a block counts for at most this many times the material's level (walls, hot voxels)
WALL_SHARE = 0.5  # a block is on a wall when a step in the grey value explains this share of its variance ...
WALL_LEVEL = 1.0  # ... and that part alone is this many times the texture energy of the material
MIN_WEIGHT = 0.05  # below this share of usable blocks in a window the plain average is used
LOCAL_MEAN_SIGMA = 1.0  # blocks; smoothing of the block means used to follow a step in the grey value

STAGE_FEATURE = "feature size"
STAGE_TEXTURE = "texture"
STAGE_SCALE = "scale"

NOTE_NONFINITE = "nonfinite"  # non-finite voxels were treated as textureless
NOTE_UNEVEN = "uneven_texture"  # the material's texture level still varies at the largest scale tried
NOTE_SCALE_RAISED = "scale_raised"  # the requested scale was below what the voxel grid resolves
NOTE_FEATURE_FALLBACK = "feature_fallback"  # no correlation length was found; a default was used

Progress = Callable[[float, str], None]


class TextureMaskCancelled(Exception):
    """Raised when the ``cancelled`` callback answers yes."""


@dataclass(frozen=True, eq=False)
class TextureField:
    """Relative texture level of a volume on a grid of blocks.

    ``level`` and ``mean`` are ``(nzc, nyc, nxc)``; block ``k`` along an axis covers voxels
    ``[k * b, (k + 1) * b)`` (the last block also takes the remainder). Tuples are ``(x, y, z)``.
    """

    level: NDArray[np.float32]  # texture energy over that of the textured material (about 1 there)
    mean: NDArray[np.float32]  # grey value averaged over the same window, in the units of the volume
    local_mean: NDArray[np.float32]  # grey value averaged over about three blocks
    block_mean: NDArray[np.float32]  # grey value of each block: as sharp as the grid allows, and as noisy
    invalid: NDArray[np.bool_] | None  # blocks made mostly of non-finite voxels
    wall: NDArray[np.bool_] | None  # blocks on a wall between two grey levels (left out of the texture level)
    block: tuple[int, int, int]
    shape: tuple[int, int, int]  # of the volume, (nz, ny, nx)
    voxel_size: tuple[float, float, float]
    scale: float  # physical
    feature_size: tuple[float, float, float]  # physical
    normalise_slices: bool
    spread: float  # relative spread of the level inside the textured material
    notes: tuple[str, ...] = ()
    # texture energy of each block before any averaging, capped at ENERGY_CAP times the material's level, in the
    # squared grey units of the slab statistics (an arbitrary but fixed scale): what the painted mask learns from
    block_energy: NDArray[np.float32] | None = None
    # the same volume measured on finer blocks, for the search below the scale (al_dvc.mask.multiscale); None when
    # it was not asked for
    fine: TextureField | None = None
    # what is derived from this field and does not depend on the settings applied to it (the ladder of the search
    # below the scale): filled on first use, dropped with the field
    cache: dict | None = dataclass_field(default_factory=dict, compare=False, repr=False)

    @property
    def sigma_blocks(self) -> tuple[float, float, float]:
        """Standard deviation of the analysis window in blocks, ``(x, y, z)``."""
        return tuple(self.scale / SCALE_SIGMAS / (b * d) for b, d in zip(self.block, self.voxel_size))

    @property
    def scale_voxels(self) -> tuple[float, float, float]:
        return tuple(self.scale / d for d in self.voxel_size)


def as_triple(value, name: str) -> tuple[float, float, float]:
    """``(x, y, z)`` from one positive number or three."""
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be one positive number or three (x, y, z), got {value!r}") from exc
    if arr.ndim == 0:
        arr = np.full(3, float(arr))
    if arr.shape != (3,) or not np.all(np.isfinite(arr)) or np.any(arr <= 0):
        raise ValueError(f"{name} must be one positive number or three (x, y, z), got {value!r}")
    return tuple(float(v) for v in arr)


def check_volume(volume):
    """The volume as something that can be sliced, and its shape; a clear error for anything else."""
    vol = volume if all(hasattr(volume, a) for a in ("shape", "dtype", "__getitem__")) else np.asarray(volume)
    shape = tuple(int(s) for s in vol.shape)
    if len(shape) != 3:
        raise ValueError(f"a texture mask needs a 3-D volume (nz, ny, nx), got shape {shape}")
    if 0 in shape:
        raise ValueError(f"the volume is empty: shape {shape}")
    kind = np.dtype(vol.dtype).kind
    if kind not in "biuf":
        raise ValueError(f"a texture mask needs real grey values, got dtype {np.dtype(vol.dtype)}")
    if sorted(shape)[1] < MIN_AXIS:
        raise ValueError(f"the volume is too small for a texture mask: shape {shape} needs {MIN_AXIS} voxels along two axes")
    return vol, shape


def _report(progress: Progress | None, fraction: float, stage: str) -> None:
    if progress is not None:
        progress(float(min(max(fraction, 0.0), 1.0)), stage)


def _check(cancelled) -> None:
    if cancelled is not None and cancelled():
        raise TextureMaskCancelled()


# ----------------------------------------------------------------------------- grey range
def _to_float32(raw: NDArray, centre: float, span: float) -> NDArray[np.float32]:
    """``(raw - centre) / span`` in float32, without a float64 copy for the common integer types."""
    a = np.asarray(raw)
    if a.dtype.kind == "f" and a.dtype.itemsize <= 4 or a.dtype.kind in "biu" and a.dtype.itemsize <= 2:
        out = a.astype(np.float32)
        out -= np.float32(centre)
        out *= np.float32(1.0 / span)
        return out
    # 32/64-bit integers and float64 do not fit float32 before the offset is removed
    out = a.astype(np.float64)
    out -= centre
    out /= span
    with np.errstate(over="ignore", invalid="ignore"):
        return out.astype(np.float32)


def _full_range(vol, shape) -> tuple[float, float, bool]:
    lo, hi, any_finite = math.inf, -math.inf, False
    step = max(1, SLAB_VOXELS // max(1, shape[1] * shape[2]))
    for z0 in range(0, shape[0], step):
        a = np.asarray(vol[z0 : z0 + step])
        if a.dtype.kind == "f":
            a = a[np.isfinite(a)]
        if a.size:
            any_finite = True
            lo, hi = min(lo, float(a.min())), max(hi, float(a.max()))
    return lo, hi, any_finite


def grey_range(vol, shape) -> tuple[float, float]:
    """``(centre, span)`` that bring the grey values to order one; a constant volume is an error."""
    strides = tuple(max(1, math.ceil(n / 128)) for n in shape)
    sample = np.asarray(vol[:: strides[0], :: strides[1], :: strides[2]], dtype=np.float64)
    finite = sample[np.isfinite(sample)]
    if finite.size and float(finite.max()) > float(finite.min()):
        return float(np.median(finite)), float(finite.max()) - float(finite.min())
    lo, hi, any_finite = _full_range(vol, shape)  # the sample missed it, or there is nothing
    if not any_finite:
        raise ValueError("the volume has no finite grey value")
    if hi <= lo:
        raise ValueError("the volume is constant: there is no texture to separate")
    return 0.5 * (lo + hi), hi - lo


# ----------------------------------------------------------------------------- feature size
def _probe_boxes(shape) -> list[tuple[slice, slice, slice]]:
    per_axis = []
    for n in shape:
        w = min(n, PROBE_WINDOW)
        count = int(min(PROBE_PER_AXIS, math.ceil(n / w)))
        starts = np.unique(np.linspace(0, n - w, count).round().astype(int))
        per_axis.append([slice(int(s), int(s) + w) for s in starts])
    return [(a, b, c) for a in per_axis[0] for b in per_axis[1] for c in per_axis[2]]


def _near_median(smooth: NDArray, inside: NDArray | None) -> NDArray[np.bool_] | None:
    """Voxels (of ``inside``) whose smoothed grey value is within three robust standard deviations of the median."""
    values = smooth if inside is None else smooth[inside]
    middle = float(np.median(values))
    sd = 1.4826 * float(np.median(np.abs(values - middle)))
    if sd <= 0:
        return inside
    near = np.abs(smooth - middle) <= 3.0 * sd
    if inside is not None:
        near &= inside
    return None if near.all() else near


def textured_phase(sub: NDArray, sigma: float) -> tuple[NDArray[np.bool_] | None, float]:
    """The part of a window to measure the texture on (``None``: all of it) and the texture energy found there.

    A window across a wall between two grey levels holds two phases; its autocorrelation would
    be that of the wall. The grey values smoothed over ``sigma`` voxels tell the phases apart
    (Otsu's threshold, taken as a real split when it explains most of their variance); the phase
    with the more fine-scale energy is kept, without the voxels on the way to the other one.
    """
    smooth = ndimage.gaussian_filter(sub, sigma, mode="nearest")
    detail = np.square(sub - smooth)
    lo, hi = float(smooth.min()), float(smooth.max())
    phase = None
    if hi > lo:
        hist, edges = np.histogram(smooth, bins=64, range=(lo, hi))
        centres = 0.5 * (edges[:-1] + edges[1:])
        weight = hist.astype(np.float64) / hist.sum()
        w0 = np.cumsum(weight)
        m0 = np.cumsum(weight * centres)
        total = m0[-1]
        with np.errstate(divide="ignore", invalid="ignore"):
            between = (total * w0 - m0) ** 2 / (w0 * (1.0 - w0))
        between[~np.isfinite(between)] = 0.0
        k = int(np.argmax(between))
        variance = float(np.sum(weight * (centres - total) ** 2))
        if variance > 0 and between[k] / variance > PHASE_SPLIT and 0.1 < w0[k] < 0.9:
            low = smooth <= edges[k + 1]
            energy_low = float(detail[low].mean(dtype=np.float64))
            energy_high = float(detail[~low].mean(dtype=np.float64))
            phase = low if energy_low > energy_high else ~low
    phase = _near_median(smooth, phase)
    energy = (
        float(detail.mean(dtype=np.float64) if phase is None else detail[phase].mean(dtype=np.float64))
        if (phase is None or phase.any())
        else 0.0
    )
    return phase, energy


def texture_length(profile) -> float | None:
    """The 1/e correlation length of a profile with the voxel noise taken out (voxels; ``None``: not found).

    White noise adds to the zero lag of the autocorrelation and to nothing else, so against the
    zero lag a noisy texture looks finer than it is, and a mask that trusted that would smooth the
    noise less the more of it there is. From lag 1 on, relative to its value at lag 1, the curve is
    that of the texture alone; a correlation ``exp(-(h / L)**2)`` falls to 1/e of its value at lag 1
    at ``sqrt(L**2 + 1)``, which is inverted here.
    """
    lag, rho = np.asarray(profile.lag, dtype=np.float64), np.asarray(profile.mean, dtype=np.float64)
    if lag.size < 3 or not np.isfinite(rho[1]):
        return None
    if rho[1] < CORRELATED_MIN:
        return FEATURE_MIN
    crossing = correlation_length(lag[1:], rho[1:] / rho[1], THRESHOLDS[0])
    if crossing.value is None:
        return None
    return math.sqrt(max(crossing.value**2 - 1.0, FEATURE_MIN**2))


def estimate_feature_size(vol, shape, centre: float, span: float) -> tuple[tuple[float, float, float], bool]:
    """Correlation length ``(x, y, z)`` in voxels of the textured part of the volume, and whether it was found.

    Windows are spread over the volume and each is reduced to its textured phase
    (:func:`textured_phase`). They are ranked by the fine-scale energy of that phase (a window of
    the void has the lowest), those of the upper half are analysed with :mod:`al_dvc.texture`,
    and the median of their correlation lengths (:func:`texture_length`) is taken axis by axis.
    """
    boxes = _probe_boxes(shape)
    energies = []
    for box in boxes:
        sub = _to_float32(np.asarray(vol[box])[::2, ::2, ::2], centre, span)
        np.nan_to_num(sub, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        energies.append(textured_phase(sub, PROBE_PHASE_SIGMA / 2.0)[1])
    order = np.argsort(energies, kind="stable")
    upper = [int(i) for i in order[len(order) // 2 :] if energies[i] > 0]
    if upper:  # a window of the void that made it into the upper half is left out all the same
        floor = 0.25 * float(np.median([energies[i] for i in upper]))
        upper = [i for i in upper if energies[i] >= floor]
    step = max(1, math.ceil(len(upper) / PROBE_PICKS))
    found: dict[str, list[float]] = {"x": [], "y": [], "z": []}
    for i in upper[::step]:
        sub = _to_float32(np.asarray(vol[boxes[i]]), centre, span)
        np.nan_to_num(sub, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
        phase, _ = textured_phase(sub, PROBE_PHASE_SIGMA)
        if phase is not None and phase.mean() < 0.1:
            continue
        result = analyse_texture(sub, mask=phase)
        if result.status != "ok":
            continue
        for axis, values in found.items():
            length = texture_length(result.profiles[axis])
            if length is not None and math.isfinite(length):
                values.append(float(length))
    lengths = {axis: (float(np.median(v)) if v else None) for axis, v in found.items()}
    known = [v for v in lengths.values() if v is not None]
    fallback = float(np.median(known)) if known else FEATURE_FALLBACK
    out = tuple(float(np.clip(lengths[a] if lengths[a] is not None else fallback, FEATURE_MIN, FEATURE_MAX)) for a in "xyz")
    return out, bool(known)


# ----------------------------------------------------------------------------- blocks
def choose_blocks(
    feature_vox, shape, voxel_size, sigma_limit: float | None = None, max_blocks: int = MAX_COARSE_VOXELS
) -> tuple[int, int, int]:
    """Block edge ``(bx, by, bz)`` in voxels: two features, at least 8 voxels in all, at most ``sigma_limit`` physical."""
    dims = shape[::-1]  # (nx, ny, nz)
    cap = [max(1, n // 2) for n in dims]  # two blocks along an axis wherever it has two voxels
    b = [int(min(max(1, math.ceil(BLOCK_PER_FEATURE * f)), c)) for f, c in zip(feature_vox, cap)]
    if sigma_limit is not None:
        b = [int(max(1, min(bi, math.floor(sigma_limit / d)))) for bi, d in zip(b, voxel_size)]
    while b[0] * b[1] * b[2] < MIN_BLOCK_VOXELS:
        free = [i for i in range(3) if b[i] < cap[i]]
        if not free:
            break
        i = min(free, key=lambda j: (b[j] * voxel_size[j], j))  # grow the physically smallest edge
        b[i] += 1
    coarse = math.prod(max(1, n // bi) for n, bi in zip(dims, b))
    while coarse > max_blocks:
        free = [i for i in range(3) if b[i] < cap[i]]
        if not free:
            break
        i = min(free, key=lambda j: (b[j] * voxel_size[j], j))
        b[i] += 1
        coarse = math.prod(max(1, n // bi) for n, bi in zip(dims, b))
    return b[0], b[1], b[2]


def _block_sum(a: NDArray, b: int, axis: int) -> NDArray[np.float64]:
    """Sums over blocks of ``b`` along ``axis``; the last block takes the remainder."""
    n = a.shape[axis]
    k = max(1, n // b)
    a = np.moveaxis(a, axis, -1)
    head = a[..., : k * b].reshape(a.shape[:-1] + (k, b)).sum(axis=-1, dtype=np.float64)
    if n > k * b:
        head[..., -1] += a[..., k * b :].sum(axis=-1, dtype=np.float64)
    return np.moveaxis(head, -1, axis)


def _block_counts(n: int, b: int) -> NDArray[np.float64]:
    k = max(1, n // b)
    counts = np.full(k, float(b))
    counts[-1] = float(n - (k - 1) * b)
    return counts


@dataclass(frozen=True)
class _Plan:
    shape: tuple[int, int, int]
    block: tuple[int, int, int]  # (bx, by, bz)
    sigma: tuple[float, float, float]  # prefilter (z, y, x) in voxels
    halo: int
    centre: float
    span: float


def _slab_sums(vol, plan: _Plan, k0: int, k1: int, nzc: int):
    """Block sums of the prefiltered grey values and of their squares for block rows ``[k0, k1)`` along z."""
    nz = plan.shape[0]
    bx, by, bz = plan.block
    z0 = k0 * bz
    z1 = nz if k1 >= nzc else k1 * bz
    a0, a1 = max(0, z0 - plan.halo), min(nz, z1 + plan.halo)
    x = _to_float32(np.asarray(vol[a0:a1]), plan.centre, plan.span)
    bad = None
    if not np.isfinite(x).all():
        bad = ~np.isfinite(x)
        x[bad] = 0.0
    if any(s > 0 for s in plan.sigma):
        x = ndimage.gaussian_filter(x, plan.sigma, mode="nearest", truncate=3.0)
    x = x[z0 - a0 : z1 - a0]
    rows = k1 - k0

    def reduce(arr):
        s = _block_sum(arr, bx, 2)
        s = _block_sum(s, by, 1)
        # along z the slab holds whole blocks, except that the last one takes the remainder of the volume
        if s.shape[0] == rows * bz:
            return s.reshape(rows, bz, *s.shape[1:]).sum(axis=1)
        head = s[: (rows - 1) * bz].reshape(rows - 1, bz, *s.shape[1:]).sum(axis=1)
        tail = s[(rows - 1) * bz :].sum(axis=0, keepdims=True)
        return np.concatenate([head, tail], axis=0)

    s1 = reduce(x)
    np.square(x, out=x)
    s2 = reduce(x)
    nbad = reduce(bad[z0 - a0 : z1 - a0].astype(np.float32)) if bad is not None else None
    return k0, s1, s2, nbad


def block_statistics(vol, plan: _Plan, progress: Progress | None, cancelled, span=(0.0, 1.0)):
    """Mean and variance of every block, and the fraction of non-finite voxels (or ``None``)."""
    nz, ny, nx = plan.shape
    bx, by, bz = plan.block
    nzc, nyc, nxc = max(1, nz // bz), max(1, ny // by), max(1, nx // bx)
    rows = max(1, SLAB_VOXELS // max(1, ny * nx * bz))
    slab_voxels = (rows * bz + 2 * plan.halo) * ny * nx
    workers = int(min(os.cpu_count() or 1, 8, max(1, WORK_BYTES // (slab_voxels * 12))))
    starts = list(range(0, nzc, rows))
    mean = np.empty((nzc, nyc, nxc), dtype=np.float32)
    var = np.empty((nzc, nyc, nxc), dtype=np.float32)
    invalid = None
    counts = _block_counts(nz, bz)[:, None, None] * _block_counts(ny, by)[None, :, None] * _block_counts(nx, bx)[None, None, :]

    def store(k0, s1, s2, nbad):
        nonlocal invalid
        n = counts[k0 : k0 + s1.shape[0]]
        m = s1 / n
        mean[k0 : k0 + s1.shape[0]] = m
        var[k0 : k0 + s1.shape[0]] = np.maximum(s2 / n - m * m, 0.0)
        if nbad is not None:
            if invalid is None:
                invalid = np.zeros((nzc, nyc, nxc), dtype=bool)
            invalid[k0 : k0 + s1.shape[0]] = nbad / n >= 0.5

    lo, hi = span
    done = 0
    _report(progress, lo, STAGE_TEXTURE)
    if workers == 1 or len(starts) == 1:
        for k0 in starts:
            _check(cancelled)
            store(*_slab_sums(vol, plan, k0, min(k0 + rows, nzc), nzc))
            done += 1
            _report(progress, lo + (hi - lo) * done / len(starts), STAGE_TEXTURE)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            pending = []
            try:
                for k0 in starts:
                    pending.append(pool.submit(_slab_sums, vol, plan, k0, min(k0 + rows, nzc), nzc))
                for future in pending:  # in order: the result does not depend on which slab finishes first
                    _check(cancelled)
                    store(*future.result())
                    done += 1
                    _report(progress, lo + (hi - lo) * done / len(starts), STAGE_TEXTURE)
            except BaseException:
                for future in pending:
                    future.cancel()
                raise
    if invalid is not None:
        var[invalid] = 0.0
    return mean, var, invalid


# ----------------------------------------------------------------------------- analysis scale
def aggregate(field: NDArray, sigma_phys: float, block, voxel_size) -> NDArray[np.float32]:
    """Gaussian average of a block field with standard deviation ``sigma_phys`` (physical).

    A block already averages over its own edge (a box of variance ``edge**2 / 12``); the Gaussian
    supplies the rest, so the two together have the requested width.
    """
    sig = []
    for b, d, n in zip(block[::-1], voxel_size[::-1], field.shape):  # (z, y, x)
        edge = b * d
        rest = math.sqrt(max(sigma_phys * sigma_phys - edge * edge / 12.0, 0.0)) / edge
        sig.append(rest if n > 1 else 0.0)
    return ndimage.gaussian_filter(field, sig, mode="reflect", truncate=3.0).astype(np.float32, copy=False)


def step_variance(block_mean: NDArray) -> NDArray[np.float32]:
    """The variance inside each block that a step of the grey value across it would explain.

    A block cut by a plane wall between the grey levels ``a`` and ``b``, a share ``f`` of it on the
    ``b`` side, has the mean ``a + f (b - a)`` and the variance ``(b - a)**2 f (1 - f)`` from the step
    alone: the product of the two differences of its mean to the means of its neighbours on either
    side, where these have the same sign. The largest such product over the three axes is returned.
    """
    out = np.zeros(block_mean.shape, dtype=np.float32)
    for axis, n in enumerate(block_mean.shape):
        if n < 3:
            continue
        d = np.diff(block_mean, axis=axis)
        before = tuple(slice(0, n - 2) if a == axis else slice(None) for a in range(3))
        after = tuple(slice(1, n - 1) if a == axis else slice(None) for a in range(3))
        np.maximum(out[after], d[before] * d[after], out=out[after])
    return out


def wall_blocks(step: NDArray, variance: NDArray, level: float) -> NDArray[np.bool_] | None:
    """Blocks that sit on a wall between two grey levels (``None``: there is none).

    The variance inside such a block is that of the step, many times that of the texture when the
    two levels are far apart; averaged in, it would hide a void behind its own wall and make the
    material look uneven. Texture alone seldom puts half of a block's variance into a step as
    large as the texture itself; the blocks of a void never do.
    """
    wall = (step > WALL_SHARE * variance) & (step > WALL_LEVEL * level)
    return wall if wall.any() else None


def aggregate_energy(energy: NDArray, weight: NDArray | None, sigma_phys: float, block, voxel_size) -> NDArray[np.float32]:
    """:func:`aggregate` of the block energies over the blocks of weight 1 (a normalised average)."""
    if weight is None:
        return aggregate(energy, sigma_phys, block, voxel_size)
    total = aggregate(energy * weight, sigma_phys, block, voxel_size)
    share = aggregate(weight, sigma_phys, block, voxel_size)
    plain = share < MIN_WEIGHT
    out = total / np.maximum(share, np.float32(MIN_WEIGHT))
    if plain.any():
        out[plain] = aggregate(energy, sigma_phys, block, voxel_size)[plain]
    return out


def material_level(values: NDArray) -> float:
    """The texture energy of the textured material.

    A plain median would be the level of the void wherever the void is the larger part. The first
    guess is the median of what is within a factor two of the top; the second is the median of what
    lies above that guess less twice the spread seen above it, which leaves out the transition
    towards a void that the first guess still counts.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    v = v[np.isfinite(v)]
    if v.size == 0:
        return 0.0
    top = float(np.percentile(v, 95.0))
    if top <= 0.0:
        return 0.0
    first = float(np.median(v[v > MATERIAL_FRACTION * top]))
    spread = spread_above(v, first)
    refined = v[v > first * max(1.0 - 2.0 * spread, MATERIAL_FRACTION)]
    return float(np.median(refined)) if refined.size else first


def spread_above(values: NDArray, level: float) -> float:
    """Relative spread of the material's texture level, from the values above ``level`` only.

    The values below belong to the voids and to the way into them. Of the values above, the median
    is used (the upper quartile of the material, 0.6745 standard deviations out) and not their
    RMS: what is left of a wall between two grey levels sits in the far upper tail.
    """
    v = np.asarray(values, dtype=np.float64).ravel()
    up = v[v > level]
    if up.size == 0 or level <= 0:
        return 0.0
    return float((np.median(up) - level) / (0.6745 * level))


def plane_levels(energy: NDArray) -> NDArray[np.float64]:
    """Material level of every z plane, as a smooth curve fitted through the planes.

    Depth attenuation is smooth, a void is not: a quadratic in the logarithm of the level is fitted
    with bisquare weights, so planes that are mostly void do not pull the curve down, and the
    void is not normalised away. Levels below ``PLANE_FLOOR`` of the best plane are held at that floor.
    """
    nzc = energy.shape[0]
    raw = np.array([material_level(energy[k]) for k in range(nzc)])
    good = raw > 0
    if not good.any():
        return raw
    if good.sum() < 4:
        return np.full(nzc, float(np.median(raw[good])))
    z = np.linspace(-1.0, 1.0, nzc)
    zg, y = z[good], np.log(raw[good])
    degree = 2 if good.sum() >= 6 else 1
    w = np.ones_like(y)
    coef = np.polyfit(zg, y, degree)
    for _ in range(8):
        r = y - np.polyval(coef, zg)
        s = 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-6
        u = r / (4.685 * s)
        w_new = np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)
        if np.count_nonzero(w_new > 1e-6) < degree + 2:
            break
        w = w_new
        coef = np.polyfit(zg, y, degree, w=np.sqrt(w))
    fit = np.exp(np.polyval(coef, z))
    return np.maximum(fit, PLANE_FLOOR * float(fit.max()))


def relative_level(energy: NDArray, normalise_slices: bool) -> NDArray[np.float32]:
    """The aggregated energy over the material's level (one number, or one per z plane)."""
    if normalise_slices and energy.shape[0] > 1:
        levels = plane_levels(energy)
        if not np.any(levels > 0):
            raise ValueError("no texture was found in the volume")
        return (energy / levels[:, None, None]).astype(np.float32)
    level = material_level(energy)
    if level <= 0.0:
        raise ValueError("no texture was found in the volume")
    return (energy / np.float32(level)).astype(np.float32)


def _round_sig(value: float, digits: int = 4) -> float:
    return float(f"{value:.{digits}g}")


# ----------------------------------------------------------------------------- entry point
def texture_field(
    volume,
    voxel_size=(1.0, 1.0, 1.0),
    scale: float | None = None,
    feature_size=None,
    normalise_slices: bool = False,
    *,
    fine: bool = False,
    progress: Progress | None = None,
    cancelled=None,
    _max_blocks: int = MAX_COARSE_VOXELS,
) -> TextureField:
    """Relative texture level of ``volume`` (``(nz, ny, nx)``) on a grid of blocks.

    Args:
        volume: any real dtype; an array or anything that slices like one (a memory map).
        voxel_size: ``(x, y, z)`` or one number.
        scale: width of the neighbourhood the texture is measured over, physical units
            (four standard deviations of a Gaussian window). ``None`` chooses it: the smallest
            width at which the material's texture level is even to about 15 %.
        feature_size: correlation length of the texture ``(x, y, z)`` or one number, physical;
            ``None`` measures it with :mod:`al_dvc.texture`.
        normalise_slices: divide every z slice by its own material level (depth attenuation).
        fine: also measure the volume on fine blocks (:attr:`TextureField.fine`), for the search below the
            scale; a second pass over the volume.
        progress: ``progress(fraction, stage)``.
        cancelled: ``cancelled() -> bool``, asked between slabs; yes raises :class:`TextureMaskCancelled`.
    """
    vol, shape = check_volume(volume)
    d = as_triple(voxel_size, "voxel_size")
    if scale is not None and not (isinstance(scale, (int, float)) and math.isfinite(scale) and scale > 0):
        raise ValueError(f"scale must be a positive number, got {scale!r}")
    notes: list[str] = []
    _report(progress, 0.0, STAGE_FEATURE)
    centre, span = grey_range(vol, shape)
    _check(cancelled)
    if feature_size is None:
        feature_vox, found = estimate_feature_size(vol, shape, centre, span)
        if not found:
            notes.append(NOTE_FEATURE_FALLBACK)
    else:
        physical = as_triple(feature_size, "feature_size")
        feature_vox = tuple(float(np.clip(f / di, FEATURE_MIN, FEATURE_MAX)) for f, di in zip(physical, d))
    _check(cancelled)

    dims = shape[::-1]
    thick = [n > 1 for n in dims]
    block = choose_blocks(feature_vox, shape, d, None if scale is None else scale / SCALE_SIGMAS, _max_blocks)
    if fine:  # two passes: the progress of the first goes to its half
        outer = progress
        progress = (lambda f, stage: outer(0.5 * f, stage)) if outer is not None else None
    sigma_min = max(b * di for b, di, t in zip(block, d, thick) if t)  # a window narrower than a block is no window
    if scale is not None and scale / SCALE_SIGMAS < sigma_min:
        notes.append(NOTE_SCALE_RAISED)
    prefilter = [
        min(PREFILTER_PER_FEATURE * f, PREFILTER_MAX) if t and b > 1 else 0.0 for f, b, t in zip(feature_vox, block, thick)
    ]
    prefilter = [s if s >= PREFILTER_MIN else 0.0 for s in prefilter]
    plan = _Plan(
        shape=shape,
        block=block,
        sigma=(prefilter[2], prefilter[1], prefilter[0]),
        halo=int(3.0 * prefilter[2] + 0.5) if prefilter[2] > 0 else 0,
        centre=centre,
        span=span,
    )
    mean_c, var_c, invalid = block_statistics(vol, plan, progress, cancelled, span=(0.05, 0.85))
    if invalid is not None:
        notes.append(NOTE_NONFINITE)
    _check(cancelled)

    _report(progress, 0.85, STAGE_SCALE)
    scale_min = SCALE_SIGMAS * sigma_min
    # a block on a wall between two grey levels, or on a hot voxel, has many times the energy of the texture
    step = step_variance(mean_c)
    first = material_level(aggregate(var_c, sigma_min, block, d))
    wall, weight = None, None
    for _ in range(2):  # the walls raise the first estimate of the level they are judged against
        wall = wall_blocks(step, var_c, first)
        weight = None if wall is None else (~wall).astype(np.float32)
        if wall is None:
            break
        first = material_level(aggregate_energy(var_c, weight, sigma_min, block, d))
    del step
    if first <= 0.0:
        raise ValueError("no texture was found in the volume")
    np.minimum(var_c, np.float32(ENERGY_CAP * first), out=var_c)
    extent = max(n * di for n, di in zip(dims, d))
    scale_max = max(scale_min, min(MAX_SCALE_GROWTH * scale_min, 0.5 * extent))
    if scale is not None:
        used = max(float(scale), scale_min)
        level = relative_level(aggregate_energy(var_c, weight, used / SCALE_SIGMAS, block, d), normalise_slices)
        spread = spread_above(level, material_level(level))
    else:
        used = _round_sig(scale_min)
        for _ in range(SCALE_ROUNDS + 1):
            _check(cancelled)
            level = relative_level(aggregate_energy(var_c, weight, used / SCALE_SIGMAS, block, d), normalise_slices)
            spread = spread_above(level, material_level(level))
            if spread <= SPREAD_TARGET:
                break
            # the spread of an average over n independent features falls as n ** -0.5, n as scale ** 3
            grown = _round_sig(min(used * float(np.clip((spread / SPREAD_TARGET) ** (2.0 / 3.0), 1.15, 2.0)), scale_max))
            if grown <= used * 1.01:
                break
            used = grown
        else:
            level = relative_level(aggregate_energy(var_c, weight, used / SCALE_SIGMAS, block, d), normalise_slices)
            spread = spread_above(level, material_level(level))
    if spread > 1.5 * SPREAD_TARGET:
        notes.append(NOTE_UNEVEN)
    if invalid is not None:
        level[invalid] = 0.0
    mean_s = aggregate(mean_c, used / SCALE_SIGMAS, block, d)
    mean_s *= np.float32(span)
    mean_s += np.float32(centre)
    local = ndimage.gaussian_filter(mean_c, [LOCAL_MEAN_SIGMA if n > 1 else 0.0 for n in mean_c.shape], mode="reflect")
    local *= np.float32(span)
    local += np.float32(centre)
    mean_c *= np.float32(span)
    mean_c += np.float32(centre)
    _report(progress, 1.0, STAGE_SCALE)
    fine_field = None
    if fine:
        fine_scale = SCALE_SIGMAS * FINE_SIGMA_VOXELS * min(d)
        fine_block = choose_blocks(feature_vox, shape, d, fine_scale / SCALE_SIGMAS, FINE_MAX_BLOCKS)
        if tuple(fine_block) == tuple(block):
            fine_field = "same"  # the blocks are as fine as they get: the field is its own fine field
        else:
            fine_field = texture_field(
                vol,
                d,
                scale=fine_scale,
                feature_size=tuple(float(f * di) for f, di in zip(feature_vox, d)),
                normalise_slices=normalise_slices,
                progress=(lambda f, stage: outer(0.5 + 0.5 * f, stage)) if outer is not None else None,
                cancelled=cancelled,
                _max_blocks=FINE_MAX_BLOCKS,
            )
    field = TextureField(
        level=level,
        mean=mean_s,
        local_mean=local,
        block_mean=mean_c,
        invalid=invalid,
        wall=wall,
        block=block,
        shape=shape,
        voxel_size=d,
        scale=float(used),
        feature_size=tuple(float(f * di) for f, di in zip(feature_vox, d)),
        normalise_slices=bool(normalise_slices),
        spread=float(spread),
        notes=tuple(notes),
        block_energy=var_c,
    )
    if fine_field == "same":
        if outer is not None:
            outer(1.0, STAGE_SCALE)
        return replace(field, fine=replace(field, cache={}))
    return replace(field, fine=fine_field) if fine_field is not None else field
