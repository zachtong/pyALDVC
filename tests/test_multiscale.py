"""The search below the scale (al_dvc.mask.multiscale): regions smaller than the automatic scale, the
fast filters against their references, the merge with the regions at the scale, and the cache."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import ndimage

from al_dvc.mask import TextureMaskParams, segment_field, texture_candidates, texture_field
from al_dvc.mask import multiscale as ms
from al_dvc.mask import phantoms as ph
from al_dvc.mask.texture_level import aggregate_energy


@pytest.fixture(scope="module")
def pores():
    return ph.coarse_speckle_with_pores()


@pytest.fixture(scope="module")
def pores_result(pores):
    return texture_candidates(pores[0])


def _left_out(result) -> np.ndarray:
    return ~result.mask()


# ----------------------------------------------------------------------------- the fast filters
@pytest.mark.parametrize(
    "shape, sigma, mode",
    [
        ((50, 120, 120), (1.0, 2.0, 2.0), "reflect"),
        ((160, 40, 40), (2.5, 1.0, 1.0), "nearest"),
        ((12, 20, 30), (1, 1, 1), "reflect"),
    ],
)
def test_threaded_gaussian_is_the_gaussian(shape, sigma, mode):
    a = np.random.default_rng(1).random(shape).astype(np.float32)
    ref = ndimage.gaussian_filter(a, sigma, mode=mode, truncate=3.0)
    assert np.array_equal(ms.gaussian_threads(a, sigma, mode), ref)


@pytest.mark.parametrize("scale", [8.0, 16.0, 32.0, 64.0])
def test_fast_aggregate_matches_the_reference(scale):
    """The pyramid Gaussian of a wide window against texture_level.aggregate_energy, on a smooth energy field."""
    rng = np.random.default_rng(0)
    energy = np.ascontiguousarray(ndimage.gaussian_filter(rng.gamma(2.0, 1.0, (40, 96, 96)).astype(np.float32), 1.0))
    weight = (rng.random(energy.shape) > 0.05).astype(np.float32)
    fine = SimpleNamespace(block=(2, 2, 2), voxel_size=(1.0, 1.0, 1.0), block_energy=energy)
    ref = aggregate_energy(energy, weight, scale / 4.0, fine.block, fine.voxel_size)
    fast = ms.aggregate_fast(energy, weight, fine, scale)
    assert np.max(np.abs(fast - ref)) / float(np.mean(ref)) < 0.02
    assert np.mean(np.abs(fast - ref)) / float(np.mean(ref)) < 0.002


def test_kappa_follows_the_sensitivity():
    assert ms.kappa_for(0.0) == pytest.approx(ms.KAPPA_RANGE[0])
    assert ms.kappa_for(1.0) == pytest.approx(ms.KAPPA_RANGE[1])
    assert ms.kappa_for(0.2) < ms.kappa_for(0.8)


# ----------------------------------------------------------------------------- small pores in a coarse speckle
def test_one_scale_averages_small_pores_away(pores):
    """The problem this module solves: the automatic scale is twice a pore across, and finds nothing."""
    vol, _ = pores
    single = texture_candidates(vol, params=TextureMaskParams(multiscale=False))
    assert single.params.scale > 40.0 and not any(r.suggested for r in single.regions)


def test_the_search_below_the_scale_finds_them(pores, pores_result):
    vol, truth = pores
    result = pores_result
    assert result.scales and min(result.scales) < result.params.scale
    left = _left_out(result)
    labels, n = ndimage.label(truth)
    assert n == 2
    for k in (1, 2):  # each pore, the smaller one too
        assert left[labels == k].mean() >= 0.7
    assert ph.dice(left, truth) >= 0.8
    assert np.count_nonzero(left & ~truth) <= 0.3 * np.count_nonzero(truth)
    assert all(r.suggested and r.kind == "dark" for r in result.regions)


def test_regions_are_numbered_by_size_and_their_seeds_lie_inside(pores_result):
    result = pores_result
    sizes = [r.voxels for r in result.regions]
    assert sizes == sorted(sizes, reverse=True)
    assert [r.label for r in result.regions] == list(range(1, len(result.regions) + 1))
    counts = np.bincount(result.labels.ravel(), minlength=len(result.regions) + 1)
    for r in result.regions:
        assert counts[r.label] == r.voxels
        assert result.labels[r.seed] == r.label


def test_replay_is_exact(pores, pores_result):
    vol, _ = pores
    filled = pores_result.params
    replay = texture_candidates(vol, params=TextureMaskParams.from_dict(json.loads(json.dumps(filled.as_dict()))))
    assert np.array_equal(replay.labels, pores_result.labels)
    assert replay.regions == pores_result.regions and replay.scales == pores_result.scales


def test_a_new_sensitivity_reuses_the_ladder(pores):
    vol, _ = pores
    field = texture_field(vol, fine=True)
    first = segment_field(field, TextureMaskParams(sensitivity=0.3))
    assert field.fine.cache, "the ladder is kept on the fine field"
    again = segment_field(field, TextureMaskParams(sensitivity=0.3))
    fresh = segment_field(texture_field(vol, fine=True), TextureMaskParams(sensitivity=0.3))
    assert np.array_equal(again.labels, first.labels) and np.array_equal(fresh.labels, first.labels)


def test_cautious_finds_no_more_than_thorough(pores):
    vol, _ = pores
    field = texture_field(vol, fine=True)
    cautious = _left_out(segment_field(field, TextureMaskParams(sensitivity=0.0))).sum()
    thorough = _left_out(segment_field(field, TextureMaskParams(sensitivity=1.0))).sum()
    assert cautious <= thorough


# ----------------------------------------------------------------------------- what must stay as it was
def test_sparse_beads_without_a_void_give_nothing():
    """Gaps between sparse beads are low at small scales; judged against the material there, they are not regions."""
    beads = ph.finish(ph.bead_field((96, 128, 128), spacing=6.0, seed=3), seed=4)
    result = texture_candidates(beads)
    assert not any(r.suggested for r in result.regions)


def test_a_void_the_scale_finds_keeps_its_outline():
    """Where the search at the scale already has a region, the smaller scales add nothing over it."""
    vol, void = ph.bead_void((96, 176, 176), radius=38.0, spacing=5.0)  # the void of test_texture_mask
    single = texture_candidates(vol, params=TextureMaskParams(multiscale=False))
    multi = texture_candidates(vol)
    assert any(r.suggested for r in single.regions)
    assert ph.dice(_left_out(multi), void) >= ph.dice(_left_out(single), void) - 0.01


def test_without_multiscale_nothing_changes(pores):
    vol, _ = pores
    field = texture_field(vol, fine=True)
    plain = segment_field(field, TextureMaskParams(multiscale=False))
    coarse = segment_field(texture_field(vol), TextureMaskParams(multiscale=False))
    assert np.array_equal(plain.labels, coarse.labels) and plain.scales == ()


def test_old_settings_replay_without_it():
    """A mask operation saved before this existed has no 'multiscale' key: it replays exactly as it was made."""
    assert not TextureMaskParams.from_dict({"sensitivity": 0.5}).multiscale


def test_the_ladder_spans_fine_to_top(pores):
    field = texture_field(pores[0], fine=True)
    scales = ms.ladder(field.fine, field.scale)
    assert scales[0] < scales[-1] <= field.scale * 1.01
    assert all(b / a == pytest.approx(ms.LADDER) for a, b in zip(scales, scales[1:]))
    assert max(field.fine.block) <= max(field.block)


# ----------------------------------------------------------------------------- painting keeps them
def test_painting_keeps_the_regions_below_the_scale_and_strokes_decide_them(pores):
    """Teaching by painting learns at the scale; the small pores the ladder finds stay, and a stroke on one decides it."""
    from al_dvc.mask.painted import KEEP, LEAVE_OUT, Stroke, painted_candidates

    vol, truth = pores
    labels, _ = ndimage.label(truth)
    z, y, x = (int(round(c)) for c in ndimage.center_of_mass(labels == 2))  # the smaller pore
    away = Stroke("xy", 20, ((5.0, 5.0), (30.0, 5.0)), 3.0, KEEP)  # material, far from both pores
    left, _model = painted_candidates(vol, strokes=[away, Stroke("xy", 20, ((100.0, 100.0), (110.0, 100.0)), 3.0, LEAVE_OUT)])
    assert left.scales and _left_out(left)[labels == 2].mean() >= 0.7  # still found, still left out
    z1, y1, x1 = (int(round(c)) for c in ndimage.center_of_mass(labels == 1))
    strokes = [
        away,
        Stroke("xy", z1, ((x1 - 3.0, y1), (x1 + 3.0, y1)), 2.0, LEAVE_OUT),  # the larger pore: leave it out
        Stroke("xy", z, ((x - 2.0, y), (x + 2.0, y)), 2.0, KEEP),  # the smaller one: keep it
    ]
    kept, _model = painted_candidates(vol, strokes=strokes)
    assert _left_out(kept)[labels == 2].mean() <= 0.05  # the stroke keeps it
    assert _left_out(kept)[labels == 1].mean() >= 0.7  # and the other one is left out


def test_counting_by_slabs_is_bincount():
    from al_dvc.mask import texture_mask as tm

    labels = np.random.default_rng(2).integers(0, 7, (37, 40, 50)).astype(np.uint8)
    old = tm.COUNT_SLAB_VOXELS
    tm.COUNT_SLAB_VOXELS = 4000  # several slabs
    try:
        assert np.array_equal(tm.count_labels(labels, 6), np.bincount(labels.ravel(), minlength=7))
    finally:
        tm.COUNT_SLAB_VOXELS = old
