"""Texture mask: candidate regions without texture on phantoms with a known answer.

The phantoms are small (3 million voxels) and the regions are a few analysis scales across, which
is where the method is meant to work; how it degrades below that is shown in ``reports/texture_mask.pdf``.
Accuracy bounds are stated in the units that set them: the tracer spacing for beads, the
correlation length for dense speckle.
"""

from __future__ import annotations

import json

import numpy as np
import pytest
from scipy import ndimage

from al_dvc.gui.mask_editor import otsu_threshold, threshold_region
from al_dvc.mask import (
    KINDS,
    NOTE_NONFINITE,
    NOTE_UNEVEN,
    STAGES,
    TextureMaskCancelled,
    TextureMaskParams,
    regions_at,
    segment_field,
    texture_candidates,
    texture_field,
    thresholds_for,
)
from al_dvc.mask import phantoms as ph

SHAPE = (96, 176, 176)  # (nz, ny, nx)
CENTRE = (87.5, 87.5, 47.5)  # (x, y, z)
RADIUS = 38.0
SPACING = 5.0  # mean distance between beads, voxels
SPECKLE_LENGTH = 3.0  # 1/e correlation length of the dense speckle, voxels


@pytest.fixture(scope="module")
def bead_void():
    return ph.bead_void(SHAPE, radius=RADIUS, spacing=SPACING)


@pytest.fixture(scope="module")
def bead_result(bead_void):
    return texture_candidates(bead_void[0])


@pytest.fixture(scope="module")
def three_regions():
    truth = ph.sphere(SHAPE, (45, 45, 47), 30) | ph.sphere(SHAPE, (130, 128, 47), 28)
    truth |= ph.l_shape(SHAPE, (100, 10), 70, 28, (10, 86))
    return truth


def found(result) -> np.ndarray:
    return np.asarray(result.labels) > 0


# ----------------------------------------------------------------------------- parameters
def test_params_round_trip_through_json():
    p = TextureMaskParams(scale=40, sensitivity=0.3, normalise_slices=True, min_region=1e3, feature_size=(2, 2, 6))
    again = TextureMaskParams.from_dict(json.loads(json.dumps(p.as_dict())))
    assert again == p
    assert again.feature_size == (2.0, 2.0, 6.0)
    # settings saved before the search below the scale existed replay without it, as they were made
    assert TextureMaskParams.from_dict({}) == TextureMaskParams(multiscale=False)
    assert TextureMaskParams().multiscale and TextureMaskParams.from_dict({"multiscale": True}).multiscale
    assert TextureMaskParams.from_dict({"sensitivity": 0.2, "added_in_a_later_version": 1}).sensitivity == 0.2


@pytest.mark.parametrize(
    "kwargs",
    [
        {"sensitivity": 1.5},
        {"sensitivity": -0.1},
        {"sensitivity": float("nan")},
        {"sensitivity": "high"},
        {"scale": 0},
        {"scale": -3.0},
        {"scale": float("inf")},
        {"min_region": -1},
        {"feature_size": (1, 2)},
        {"feature_size": (1, 0, 1)},
        {"normalise_slices": "yes"},
    ],
)
def test_params_refuse_nonsense(kwargs):
    with pytest.raises(ValueError):
        TextureMaskParams(**kwargs)


def test_sensitivity_raises_both_thresholds():
    seeds, grows = zip(*(thresholds_for(s) for s in (0.0, 0.25, 0.5, 0.75, 1.0)))
    assert list(seeds) == sorted(seeds) and list(grows) == sorted(grows)
    assert all(s < g for s, g in zip(seeds, grows))
    assert thresholds_for(0.5)[1] == pytest.approx(0.5)  # half the material's energy: a straight boundary stays put


# ----------------------------------------------------------------------------- the case it is for
def test_the_existing_threshold_mask_fails_on_sparse_beads(bead_void):
    """Global Otsu on the grey values separates beads from background, not material from void."""
    vol, void = bead_void
    plain = vol > otsu_threshold(vol.ravel())
    assert plain[~void].mean() < 0.3  # it selected the beads: most of the material is left out with the void
    sample = threshold_region(vol)  # the automatic mask as shipped: Otsu, holes filled, largest component
    assert sample[~void].mean() < 0.05  # one cluster of touching beads is all that is kept
    assert ph.dice(~sample, void) < 0.3


def test_spherical_void_in_sparse_beads(bead_void, bead_result):
    vol, void = bead_void
    assert len(bead_result.regions) == 1
    region = bead_result.regions[0]
    assert region.suggested and region.kind == "dark" and not region.touches_border
    assert ph.dice(found(bead_result), void) >= 0.9
    mean_error, p95 = ph.boundary_error(found(bead_result), void)
    assert mean_error <= 0.5 * SPACING  # the wall of a void among beads is known to about half their spacing
    assert p95 <= 1.0 * SPACING
    assert region.texture < 0.1  # nothing left to track in the middle of it
    # the scale chosen: a few bead spacings, far below the void
    assert 3 * SPACING <= bead_result.params.scale <= 8 * SPACING
    assert bead_result.scale_voxels == pytest.approx((bead_result.params.scale,) * 3)


def test_result_describes_its_regions(bead_void, bead_result):
    vol, void = bead_void
    labels = bead_result.labels
    assert labels.shape == vol.shape and labels.dtype == np.uint8
    region = bead_result.regions[0]
    assert region.label == 1 and region.kind in KINDS
    assert region.voxels == int((labels == 1).sum())
    assert region.volume == pytest.approx(region.voxels)
    assert labels[region.bbox].any() and int((labels[region.bbox] == 1).sum()) == region.voxels
    assert np.allclose(region.centroid, CENTRE, atol=4.0)
    assert labels[region.seed] == 1
    assert void[region.seed]  # the least textured place is inside the true void
    assert region.mean < region.surround_mean
    mask = bead_result.mask()
    assert mask.dtype == bool and np.array_equal(mask, labels == 0)
    assert bead_result.mask(exclude=[]).all()
    assert np.array_equal(bead_result.mask(exclude=[1]), mask)
    with pytest.raises(ValueError):
        bead_result.mask(exclude=[2])


@pytest.mark.parametrize("seed", [3, 4])
@pytest.mark.parametrize("texture", ["beads", "speckle"])
def test_a_fully_textured_volume_has_no_region_at_any_sensitivity(texture, seed):
    if texture == "beads":
        vol = ph.finish(ph.bead_field(SHAPE, spacing=SPACING, seed=seed))
    else:
        vol = ph.finish(0.5 + 0.15 * ph.speckle_field(SHAPE, seed=seed), background=0.0)
    field = texture_field(vol)
    for sensitivity in (0.0, 0.5, 1.0):
        result = segment_field(field, TextureMaskParams(sensitivity=sensitivity))
        assert result.regions == ()
        assert not result.labels.any() and result.mask().all()


def test_sensitivity_grows_the_regions_and_never_shrinks_them(bead_void):
    vol, void = bead_void
    field = texture_field(vol)
    previous = None
    sizes = []
    for sensitivity in (0.0, 0.25, 0.5, 0.75, 1.0):
        now = found(segment_field(field, TextureMaskParams(sensitivity=sensitivity)))
        if previous is not None:
            assert not (previous & ~now).any()
        previous = now
        sizes.append(int(now.sum()))
    assert sizes[0] < sizes[2] < sizes[-1]
    assert sizes[0] > 0.6 * void.sum()  # the void is found at every sensitivity


def test_segmenting_a_field_is_the_whole_computation(bead_void, bead_result):
    again = segment_field(texture_field(bead_void[0], fine=True))  # the default search also measures fine blocks
    assert np.array_equal(again.labels, bead_result.labels)
    assert again.regions == bead_result.regions and again.params == bead_result.params


# ----------------------------------------------------------------------------- dense speckle, grey-value walls
@pytest.mark.parametrize("grey, kind", [(0.1, "dark"), (0.9, "flat"), (0.5, "flat")])
def test_flat_region_in_dense_speckle(grey, kind):
    """Darker, brighter or as bright as the speckle (mean 0.5, standard deviation 0.15): flat is what matters."""
    truth = ph.sphere(SHAPE, CENTRE, RADIUS)
    result = texture_candidates(ph.speckle_with_region(SHAPE, truth, grey))
    assert len(result.regions) == 1
    assert result.regions[0].kind == kind and result.regions[0].suggested
    assert ph.dice(found(result), truth) >= 0.9
    assert ph.boundary_error(found(result), truth)[0] <= SPECKLE_LENGTH


def test_a_wall_far_brighter_than_the_texture_does_not_hide_the_void():
    """A CT pore: the step at the wall is 13 times the texture's standard deviation."""
    truth = ph.sphere(SHAPE, CENTRE, RADIUS)
    vol = 0.5 + 0.03 * ph.speckle_field(SHAPE, seed=0)
    vol[truth] = 0.1
    result = texture_candidates(ph.finish(vol, background=0.0, noise=0.003))
    assert len(result.regions) == 1 and result.regions[0].kind == "dark"
    assert ph.dice(found(result), truth) >= 0.95
    assert ph.boundary_error(found(result), truth)[0] <= 1.5  # the grey value marks the wall to about a voxel


@pytest.mark.parametrize("grey", [0.1, 0.5])
def test_every_region_is_kept_and_none_is_filled(three_regions, grey):
    """Two spheres and an L: three labels, each over its own region, largest first."""
    result = texture_candidates(ph.speckle_with_region(SHAPE, three_regions, grey))
    assert len(result.regions) == 3
    sizes = [r.voxels for r in result.regions]
    assert sizes == sorted(sizes, reverse=True)
    truth_labels, n = ndimage.label(three_regions)
    assert n == 3
    matched = set()
    for k in range(1, 4):
        own = truth_labels == k
        label = int(np.bincount(result.labels[own]).argmax())
        assert label > 0
        matched.add(label)
        assert ph.dice(result.labels == label, own) >= 0.8
    assert matched == {1, 2, 3}
    assert ph.dice(found(result), three_regions) >= 0.85


@pytest.mark.parametrize("texture", ["beads", "speckle same", "speckle dark"])
def test_textured_core_of_a_hollow_region_stays_material(texture):
    """No hole filling: a textured ball inside a textureless shell is material."""
    core = ph.sphere(SHAPE, CENTRE, 26)
    hollow = ph.sphere(SHAPE, CENTRE, 64) & ~core
    if texture == "beads":
        vol = ph.finish(ph.bead_field(SHAPE, spacing=SPACING, empty=hollow))
    else:
        vol = ph.speckle_with_region(SHAPE, hollow, 0.5 if texture == "speckle same" else 0.1)
    result = texture_candidates(vol)
    assert len(result.regions) == 1 and result.regions[0].touches_border
    assert result.labels[47, 87, 87] == 0
    assert (result.labels[ph.sphere(SHAPE, CENTRE, 16)] == 0).all()
    assert ph.dice(found(result), hollow) >= 0.9


def test_region_on_the_border(three_regions):
    slab = ph.box(SHAPE, (0, 0, 0), (60, 176, 96))
    for grey in (0.1, 0.5):
        result = texture_candidates(ph.speckle_with_region(SHAPE, slab, grey))
        assert len(result.regions) == 1 and result.regions[0].touches_border
        assert ph.dice(found(result), slab) >= 0.97


def test_a_small_region_needs_more_sensitivity_or_is_left_alone():
    """Below about one analysis scale across, a void is no longer told from a thin patch of the texture."""
    small = ph.sphere(SHAPE, (40, 40, 47), 14)
    both = small | ph.sphere(SHAPE, CENTRE, RADIUS)
    vol = ph.finish(ph.bead_field(SHAPE, spacing=SPACING, empty=both))
    field = texture_field(vol)
    default = segment_field(field)
    assert len(default.regions) == 1 and not default.labels[small].any()
    sensitive = segment_field(field, TextureMaskParams(sensitivity=1.0))
    assert len(sensitive.regions) == 2
    assert sensitive.labels[47, 40, 40] == 2
    floored = segment_field(field, TextureMaskParams(sensitivity=1.0, min_region=20_000.0))
    assert len(floored.regions) == 1  # the size floor removes it again
    assert floored.params.min_region == 20_000.0 and default.params.min_region > 0


# ----------------------------------------------------------------------------- depth attenuation
def test_depth_attenuation_needs_the_slice_normalisation(bead_void):
    vol, void = bead_void
    dim = ph.attenuate(vol, 0.3)  # the last slice has 30 % of the signal of the first
    plain = texture_candidates(dim)
    assert ph.dice(found(plain), void) < 0.5  # the dim half of the volume is taken for a void
    assert found(plain)[~void].sum() > void.sum()
    assert NOTE_UNEVEN in plain.notes  # ... and the result says that something is off
    normalised = texture_candidates(dim, params=TextureMaskParams(normalise_slices=True))
    assert len(normalised.regions) == 1 and normalised.params.normalise_slices
    assert ph.dice(found(normalised), void) >= 0.9
    assert NOTE_UNEVEN not in normalised.notes


def test_slice_normalisation_does_not_remove_a_void_from_an_even_volume(bead_void, bead_result):
    vol, void = bead_void
    result = texture_candidates(vol, params=TextureMaskParams(normalise_slices=True))
    assert len(result.regions) == 1
    assert ph.dice(found(result), void) >= 0.9
    assert ph.dice(found(result), found(bead_result)) >= 0.95


# ----------------------------------------------------------------------------- voxels, types, odd inputs
def test_anisotropic_voxels():
    """Slices three times as far apart as the pixels: the scale and the void are physical."""
    voxel = (1.0, 1.0, 3.0)
    shape = (40, 176, 176)
    vol, void = ph.bead_void(shape, radius=RADIUS, spacing=SPACING, voxel_size=voxel)
    result = texture_candidates(vol, voxel)
    assert len(result.regions) == 1
    sx, sy, sz = result.scale_voxels
    assert sx == sy == pytest.approx(result.params.scale) and sz == pytest.approx(result.params.scale / 3.0)
    assert ph.dice(found(result), void) >= 0.9
    assert ph.boundary_error(found(result), void, voxel)[0] <= 0.5 * SPACING + 0.5 * voxel[2]
    region = result.regions[0]
    assert region.volume == pytest.approx(region.voxels * 3.0)
    # the same grey values read as cubic voxels are a different, squashed object: the voxel size matters
    assert texture_candidates(vol).params.scale != pytest.approx(result.params.scale, rel=0.02)


@pytest.mark.parametrize(
    "dtype, gain, offset",
    [
        (np.uint8, 200.0, 0.0),
        (np.uint16, 40000.0, 1000.0),
        (np.int16, 20000.0, -15000.0),
        (np.float64, 1.0e6, -3.0e5),
        (np.float32, 1.0e-4, 0.0),
    ],
)
def test_grey_value_type_and_range_do_not_matter(bead_void, bead_result, dtype, gain, offset):
    vol, void = bead_void
    scaled = vol.astype(np.float64) * gain + offset
    if np.dtype(dtype).kind != "f":
        scaled = np.clip(np.rint(scaled), np.iinfo(dtype).min, np.iinfo(dtype).max)
    result = texture_candidates(scaled.astype(dtype))
    assert len(result.regions) == 1
    assert ph.dice(found(result), void) >= 0.9
    assert ph.dice(found(result), found(bead_result)) >= 0.95
    region = result.regions[0]
    assert region.mean == pytest.approx(bead_result.regions[0].mean * gain + offset, abs=0.02 * gain)


def test_inverted_contrast_gives_the_same_regions(bead_void, bead_result):
    vol, _ = bead_void
    result = texture_candidates(1.0 - vol)
    assert ph.dice(found(result), found(bead_result)) >= 0.99
    assert result.regions[0].kind == "flat"  # the void is now brighter than the material around it


def test_boolean_and_list_volumes(bead_void):
    vol, void = bead_void
    result = texture_candidates(vol > 0.3)
    assert ph.dice(found(result), void) >= 0.9
    small = texture_candidates(vol[:16, :32, :32].tolist())
    assert small.labels.shape == (16, 32, 32)


def test_non_finite_voxels_are_a_region(bead_void):
    vol = ph.finish(ph.bead_field(SHAPE, spacing=SPACING, seed=2))
    block = ph.box(SHAPE, (60, 60, 20), (120, 130, 80))
    for bad in (np.nan, np.inf):
        holed = vol.copy()
        holed[block] = bad
        result = texture_candidates(holed)
        assert NOTE_NONFINITE in result.notes
        assert len(result.regions) == 1
        assert ph.dice(found(result), block) >= 0.9


@pytest.mark.parametrize(
    "volume, message",
    [
        (np.full((32, 64, 64), 7, dtype=np.uint16), "constant"),
        (np.full((32, 64, 64), np.nan, dtype=np.float32), "no finite"),
        (np.zeros((64, 64)), "3-D"),
        (np.zeros((2, 3, 64, 64)), "3-D"),
        (np.ones((4, 4, 4)), "too small"),
        (np.ones((64, 3, 3)), "too small"),
        (np.zeros((16, 16, 16), dtype=complex), "real grey values"),
        (np.empty((0, 16, 16)), "empty"),
    ],
)
def test_unusable_volumes_are_refused_with_a_reason(volume, message):
    with pytest.raises(ValueError, match=message):
        texture_candidates(volume)


@pytest.mark.parametrize("voxel_size", [0, (1, 1), (1, -1, 1), "big", (1, 1, float("nan"))])
def test_unusable_voxel_sizes_are_refused(bead_void, voxel_size):
    with pytest.raises(ValueError, match="voxel_size"):
        texture_candidates(bead_void[0][:16, :32, :32], voxel_size)


def test_params_must_be_params(bead_void):
    with pytest.raises(ValueError, match="TextureMaskParams"):
        texture_candidates(bead_void[0][:16, :32, :32], params={"sensitivity": 0.5})


@pytest.mark.parametrize("slices", [1, 3, 12])
def test_a_volume_thinner_than_the_scale(bead_void, slices):
    """A few slices (or one): the analysis is in-plane, and a void through the slab is still found."""
    vol, void = bead_void
    z0 = 48 - slices // 2
    thin, truth = vol[z0 : z0 + slices], void[z0 : z0 + slices]
    result = texture_candidates(thin)
    assert result.labels.shape == thin.shape
    assert result.scale_voxels[2] > slices or slices == 12
    assert len(result.regions) == 1 and result.regions[0].touches_border
    assert ph.dice(found(result), truth) >= 0.8


def test_white_noise_is_texture_without_regions():
    rng = np.random.default_rng(0)
    result = texture_candidates(rng.random((32, 64, 64)).astype(np.float32))
    assert result.regions == ()


def test_memory_mapped_volume(tmp_path, bead_void, bead_result):
    path = tmp_path / "vol.npy"
    np.save(path, bead_void[0])
    result = texture_candidates(np.load(path, mmap_mode="r"))
    assert np.array_equal(result.labels, bead_result.labels)


# ----------------------------------------------------------------------------- replay, seeds, progress
def test_same_input_same_labels_and_exact_replay(bead_void, bead_result):
    vol, _ = bead_void
    again = texture_candidates(vol)
    assert np.array_equal(again.labels, bead_result.labels)
    assert again.regions == bead_result.regions
    filled = bead_result.params
    # the size floor stays automatic with the search below the scale: each scale has its own
    assert filled.scale is not None and filled.feature_size is not None and filled.multiscale
    assert filled.min_region is None
    replay = texture_candidates(vol, params=TextureMaskParams.from_dict(json.loads(json.dumps(filled.as_dict()))))
    assert np.array_equal(replay.labels, bead_result.labels)
    assert replay.params == filled


def test_seeds_find_their_regions_again(three_regions):
    vol = ph.speckle_with_region(SHAPE, three_regions, 0.5)
    field = texture_field(vol)
    result = segment_field(field)
    seeds = [r.seed for r in result.regions]
    assert regions_at(result.labels, seeds) == [1, 2, 3]
    assert regions_at(result.labels, [seeds[2], seeds[0], seeds[2]]) == [3, 1]
    assert regions_at(result.labels, [(0, 0, 170), (-1, 0, 0), (999, 0, 0)]) == []  # material, and outside
    with pytest.raises(ValueError):
        regions_at(result.labels, [(1, 2)])
    for region in result.regions:
        assert three_regions[region.seed]
    # the seed is the least textured place: it does not move with the sensitivity
    other = segment_field(field, TextureMaskParams(sensitivity=0.9))
    assert [r.seed for r in other.regions] == seeds
    chosen = regions_at(other.labels, seeds[:2])
    assert chosen == [1, 2]
    assert not other.mask(exclude=chosen)[seeds[0]] and other.mask(exclude=chosen)[seeds[2]]


def test_progress_and_cancel(bead_void):
    vol, _ = bead_void
    seen = []
    texture_candidates(vol, progress=lambda fraction, stage: seen.append((fraction, stage)))
    fractions = [f for f, _ in seen]
    assert fractions == sorted(fractions) and fractions[0] == 0.0 and fractions[-1] == 1.0
    assert {s for _, s in seen} <= set(STAGES) and seen[-1][1] == STAGES[-1]
    with pytest.raises(TextureMaskCancelled):
        texture_candidates(vol, cancelled=lambda: True)
    calls = []

    def after_a_while() -> bool:
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(TextureMaskCancelled):
        texture_candidates(vol, cancelled=after_a_while)


def test_a_given_scale_is_used_and_a_hopeless_one_is_reported(bead_void, bead_result):
    vol, void = bead_void
    wide = texture_candidates(vol, params=TextureMaskParams(scale=60.0))
    assert wide.params.scale == 60.0 and wide.spread < bead_result.spread
    # a wider window rounds the void off more: still one region, smaller than at the automatic scale
    assert len(wide.regions) == 1 and wide.regions[0].voxels < bead_result.regions[0].voxels
    narrow = texture_candidates(vol, params=TextureMaskParams(scale=12.0))
    assert NOTE_UNEVEN in narrow.notes  # too few beads in a window: the material itself looks patchy
    assert len(narrow.regions) > 1
