"""Synthetic volumes with a known textureless region, for the tests and the report of the texture mask.

Every function is deterministic for a given seed and returns ``float32`` volumes ``(nz, ny, nx)``;
region masks are ``True`` inside the region that has no texture.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage


def _grid(shape, voxel_size=(1.0, 1.0, 1.0)):
    dx, dy, dz = voxel_size
    z, y, x = np.ogrid[0 : shape[0], 0 : shape[1], 0 : shape[2]]
    return z * dz, y * dy, x * dx


def sphere(shape, centre, radius: float, voxel_size=(1.0, 1.0, 1.0)) -> NDArray[np.bool_]:
    """A ball of physical ``radius`` about ``centre`` ``(x, y, z)`` (physical)."""
    z, y, x = _grid(shape, voxel_size)
    cx, cy, cz = centre
    return (x - cx) ** 2 + (y - cy) ** 2 + (z - cz) ** 2 <= radius**2


def box(shape, lo, hi) -> NDArray[np.bool_]:
    """Voxels ``lo <= (x, y, z) < hi``."""
    out = np.zeros(shape, dtype=bool)
    out[lo[2] : hi[2], lo[1] : hi[1], lo[0] : hi[0]] = True
    return out


def l_shape(shape, corner, arm: int, width: int, depth: tuple[int, int]) -> NDArray[np.bool_]:
    """An L in the xy plane: two arms of length ``arm`` and thickness ``width`` from ``corner`` ``(x, y)``, over ``depth``."""
    x0, y0 = corner
    out = np.zeros(shape, dtype=bool)
    out[depth[0] : depth[1], y0 : y0 + width, x0 : x0 + arm] = True
    out[depth[0] : depth[1], y0 : y0 + arm, x0 : x0 + width] = True
    return out


def bead_field(
    shape,
    spacing: float = 6.0,
    radius: float = 1.0,
    seed: int = 0,
    empty: NDArray | None = None,
    voxel_size=(1.0, 1.0, 1.0),
) -> NDArray[np.float32]:
    """Gaussian beads of unit height at random positions, one per ``spacing**3`` of volume on average.

    ``spacing`` and ``radius`` (the Gaussian's standard deviation) are physical; no bead has its
    centre where ``empty`` is true. The background is zero: see :func:`finish`.
    """
    rng = np.random.default_rng(seed)
    dx, dy, dz = voxel_size
    nz, ny, nx = shape
    n = rng.poisson(nz * ny * nx * dx * dy * dz / spacing**3)
    centres = np.column_stack([rng.integers(0, nz, n), rng.integers(0, ny, n), rng.integers(0, nx, n)])
    if empty is not None:
        centres = centres[~np.asarray(empty, dtype=bool)[centres[:, 0], centres[:, 1], centres[:, 2]]]
    vol = np.zeros(shape, dtype=np.float32)
    np.add.at(vol, (centres[:, 0], centres[:, 1], centres[:, 2]), 1.0)
    sigma = (radius / dz, radius / dy, radius / dx)
    vol = ndimage.gaussian_filter(vol, sigma, mode="constant")
    peak = float(np.prod([np.sqrt(2.0 * np.pi) * s for s in sigma]))  # height of one blurred unit impulse, inverted
    return (vol * peak).astype(np.float32)


def speckle_field(shape, sigma: float = 1.5, seed: int = 0) -> NDArray[np.float32]:
    """Dense speckle: smoothed white noise with zero mean and unit standard deviation."""
    rng = np.random.default_rng(seed)
    vol = ndimage.gaussian_filter(rng.standard_normal(shape).astype(np.float32), sigma, mode="wrap")
    vol -= vol.mean()
    vol /= vol.std()
    return vol.astype(np.float32)


def finish(vol, background: float = 0.05, noise: float = 0.01, seed: int = 1) -> NDArray[np.float32]:
    """Add a constant background and white noise."""
    rng = np.random.default_rng(seed)
    out = np.asarray(vol, dtype=np.float32) + np.float32(background)
    out += (noise * rng.standard_normal(out.shape)).astype(np.float32)
    return out


def bead_void(
    shape=(64, 112, 112),
    radius: float = 26.0,
    spacing: float = 6.0,
    seed: int = 0,
    noise: float = 0.01,
    voxel_size=(1.0, 1.0, 1.0),
    centre=None,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Sparse beads on a dark background with a spherical void: the collagen-with-a-cavity case."""
    dx, dy, dz = voxel_size
    if centre is None:
        centre = ((shape[2] - 1) * dx / 2, (shape[1] - 1) * dy / 2, (shape[0] - 1) * dz / 2)
    void = sphere(shape, centre, radius, voxel_size)
    vol = bead_field(shape, spacing=spacing, seed=seed, empty=void, voxel_size=voxel_size)
    return finish(vol, noise=noise, seed=seed + 1), void


def speckle_with_region(
    shape, region: NDArray, grey: float, contrast: float = 0.15, mean: float = 0.5, noise: float = 0.01, seed: int = 0
) -> NDArray[np.float32]:
    """Dense speckle (``mean`` +/- ``contrast``) with ``region`` replaced by the flat grey value ``grey``."""
    vol = mean + contrast * speckle_field(shape, seed=seed)
    vol[np.asarray(region, dtype=bool)] = grey
    return finish(vol, background=0.0, noise=noise, seed=seed + 1)


def two_textures(
    shape, region: NDArray, inside: float = 0.3, outside: float = 0.7, contrast: float = 0.15, noise: float = 0.01, seed: int = 0
) -> NDArray[np.float32]:
    """One dense speckle everywhere, around the grey value ``inside`` in ``region`` and ``outside`` elsewhere.

    Both parts have the same texture energy, so the texture criterion sees no region at all; only the
    grey value tells them apart. The case where the user has to say what to leave out.
    """
    base = np.where(np.asarray(region, dtype=bool), np.float32(inside), np.float32(outside))
    vol = base + np.float32(contrast) * speckle_field(shape, seed=seed)
    return finish(vol, background=0.0, noise=noise, seed=seed + 1)


def coarse_speckle_with_pores(
    shape=(96, 128, 128),
    pores=(((40.0, 50.0, 40.0), 12.0), ((90.0, 85.0, 60.0), 9.0)),
    sigma: float = 3.0,
    grey: float = 0.1,
    seed: int = 0,
) -> tuple[NDArray[np.float32], NDArray[np.bool_]]:
    """Dense, coarse speckle with small flat dark pores (``((x, y, z), radius)``): the material's texture is
    even only at a scale (about 48 voxels here) twice a pore's diameter, so a search at that scale alone
    averages the pores away. Returns the volume and the pores."""
    region = np.zeros(shape, dtype=bool)
    for centre, radius in pores:
        region |= sphere(shape, centre, radius)
    vol = 0.5 + 0.15 * speckle_field(shape, sigma=sigma, seed=seed)
    vol[region] = grey
    return finish(vol, background=0.0, noise=0.01, seed=seed + 1), region


def attenuate(vol, floor: float = 0.3) -> NDArray[np.float32]:
    """Multiply slice ``z`` by a factor that falls exponentially from 1 at ``z = 0`` to ``floor`` at the last slice."""
    nz = vol.shape[0]
    gain = np.exp(np.log(floor) * np.arange(nz) / max(nz - 1, 1)).astype(np.float32)
    return (np.asarray(vol, dtype=np.float32) * gain[:, None, None]).astype(np.float32)


def dice(a, b) -> float:
    """Dice overlap of two boolean volumes (1 when both are empty)."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    total = int(a.sum()) + int(b.sum())
    return 1.0 if total == 0 else 2.0 * int((a & b).sum()) / total


def boundary_error(found, truth, voxel_size=(1.0, 1.0, 1.0)) -> tuple[float, float]:
    """Mean and 95th-percentile distance (physical) from the surface of ``found`` to the surface of ``truth``."""
    found, truth = np.asarray(found, dtype=bool), np.asarray(truth, dtype=bool)
    sampling = voxel_size[::-1]
    surface_f = found & ~ndimage.binary_erosion(found, border_value=1)
    surface_t = truth & ~ndimage.binary_erosion(truth, border_value=1)
    if not surface_f.any() or not surface_t.any():
        return float("nan"), float("nan")
    distance = ndimage.distance_transform_edt(~surface_t, sampling=sampling)
    d = distance[surface_f]
    return float(d.mean()), float(np.percentile(d, 95))
