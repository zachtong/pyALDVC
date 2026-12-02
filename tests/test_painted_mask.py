"""Teaching the mask by painting: strokes to blocks, block features, the trained classifier through the
region finder, the memory rule, determinism and replay.

The phantoms are the cases the texture criterion cannot decide by construction: two textures of the same
energy, and a textureless region the user wants kept. On a case the texture search handles, painting
must do about as well as the search.
"""

import dataclasses

import numpy as np
import pytest
from scipy import ndimage

from al_dvc.mask import TextureMaskCancelled, texture_candidates, texture_field
from al_dvc.mask.painted import (
    FEATURE_NAMES,
    KEEP,
    LEAVE_OUT,
    PaintParams,
    Stroke,
    block_features,
    painted_candidates,
    painted_cells,
    taught_level,
    train_painted,
)
from al_dvc.mask.phantoms import bead_void, dice, speckle_field, speckle_with_region, sphere, two_textures

SHAPE = (96, 176, 176)
CENTRE = (88.0, 88.0, 48.0)  # (x, y, z)
RADIUS = 38.0


def _stroke(label, x0, x1, y, z, radius=4.0):
    return Stroke(plane="xy", index=z, points=((x0, y), (x1, y)), radius=radius, label=label)


@pytest.fixture(scope="module")
def two_texture_case():
    region = sphere(SHAPE, CENTRE, RADIUS)
    return two_textures(SHAPE, region, seed=3), region


@pytest.fixture(scope="module")
def two_texture_field(two_texture_case):
    return texture_field(two_texture_case[0])


def _inside_and_outside():
    return [_stroke(LEAVE_OUT, 70, 106, 88, 48), _stroke(KEEP, 10, 40, 20, 48), _stroke(KEEP, 140, 170, 150, 48)]


# ---------------------------------------------------------------------------- strokes
def test_strokes_are_checked_and_round_trip():
    s = Stroke("xz", 7, ((1.0, 2.0), (3.5, 4.0)), 2.5, KEEP)
    assert Stroke.from_dict(s.to_dict()) == s and hash(s) == hash(Stroke.from_dict(s.to_dict()))
    assert Stroke("xy", 0, [(1, 2)], 1, LEAVE_OUT).points == ((1.0, 2.0),)
    for bad in (
        {"plane": "ab"},
        {"index": -1},
        {"points": ()},
        {"radius": 0.0},
        {"label": 3},
        {"radius": float("nan")},
        {"points": ((1.0, float("inf")),)},
    ):
        with pytest.raises(ValueError):
            Stroke(**{**{"plane": "xy", "index": 0, "points": ((1.0, 1.0),), "radius": 1.0, "label": KEEP}, **bad})
    p = PaintParams(max_per_class=100, budget_mb=50.0)
    assert PaintParams.from_dict(p.as_dict()) == p and PaintParams.from_dict({**p.as_dict(), "newer": 2}) == p
    for bad in ({"max_per_class": 0}, {"budget_mb": 0.0}, {"smoothing": -1.0}):
        with pytest.raises(ValueError):
            PaintParams(**bad)


def _brute_cells(field, covered_hv, n_index, plane, pool=1):
    """Cells (z, y, x) whose footprint on the slice the covered pixels fill at least half of (else the fullest)."""
    nz, ny, nx = field.shape
    bx, by, bz = field.block
    grid = tuple(-(-n // pool) for n in field.level.shape)
    edge = {"x": bx * pool, "y": by * pool, "z": bz * pool}
    size = {"x": nx, "y": ny, "z": nz}
    axis = {"z": 0, "y": 1, "x": 2}
    h_axis, v_axis, n_axis = {"xy": ("x", "y", "z"), "xz": ("x", "z", "y"), "yz": ("y", "z", "x")}[plane]
    share = {}
    for h, v in zip(*covered_hv):
        key = (min(h // edge[h_axis], grid[axis[h_axis]] - 1), min(v // edge[v_axis], grid[axis[v_axis]] - 1))
        share[key] = share.get(key, 0) + 1
    for (ch, cv), count in list(share.items()):
        fh = (size[h_axis] if ch == grid[axis[h_axis]] - 1 else (ch + 1) * edge[h_axis]) - ch * edge[h_axis]
        fv = (size[v_axis] if cv == grid[axis[v_axis]] - 1 else (cv + 1) * edge[v_axis]) - cv * edge[v_axis]
        share[(ch, cv)] = count / (fh * fv)
    threshold = min(0.5, 0.5 * max(share.values()))
    out = set()
    for (ch, cv), value in share.items():
        if value >= threshold:
            cell = [0, 0, 0]
            cell[axis[h_axis]], cell[axis[v_axis]] = ch, cv
            cell[axis[n_axis]] = min(n_index // edge[n_axis], grid[axis[n_axis]] - 1)
            out.add(tuple(cell))
    return out


def test_a_stroke_paints_the_blocks_it_mostly_covers(two_texture_field):
    """A cell takes the class of a stroke that covers at least half of its footprint on the slice."""
    field = two_texture_field
    stroke = _stroke(LEAVE_OUT, 30.5, 61.0, 50.0, 40, radius=5.0)
    cells = painted_cells([stroke], field, pool=1)
    assert cells.shape == field.level.shape and cells.dtype == np.uint8
    yy, xx = np.mgrid[0 : SHAPE[1], 0 : SHAPE[2]]
    t = np.clip((xx - 30.5) / 30.5, 0.0, 1.0)
    covered = (xx - (30.5 + t * 30.5)) ** 2 + (yy - 50.0) ** 2 <= 25.0
    want = _brute_cells(field, (xx[covered], yy[covered]), 40, "xy")
    assert {tuple(c) for c in np.argwhere(cells == LEAVE_OUT)} == want
    assert want  # a stroke ten voxels wide fills some blocks of six to seven
    # a stroke too thin to fill half of any block paints the cells it covers at least half as well as its best one
    thin = painted_cells([_stroke(KEEP, 30.5, 61.0, 50.0, 40, radius=0.5)], field, pool=1)
    covered = (xx - (30.5 + t * 30.5)) ** 2 + (yy - 50.0) ** 2 <= 0.25
    assert {tuple(c) for c in np.argwhere(thin == KEEP)} == _brute_cells(field, (xx[covered], yy[covered]), 40, "xy")
    assert thin.any()


def test_planes_map_to_their_axes_and_later_strokes_win(two_texture_field):
    field = two_texture_field
    bx, by, bz = field.block
    # each a disc over the middle of one block, so that block is filled
    xz = Stroke("xz", 100, ((10 * bx + bx / 2, 5 * bz + bz / 2),), 6.0, LEAVE_OUT)  # (x, z) on the plane y = 100
    yz = Stroke("yz", 120, ((8 * by + by / 2, 3 * bz + bz / 2),), 6.0, KEEP)  # (y, z) on the plane x = 120
    cells = painted_cells([xz, yz], field, pool=1)
    assert cells[5, 100 // by, 10] == LEAVE_OUT and cells[3, 8, 120 // bx] == KEEP
    over = Stroke("xz", 100, ((10 * bx + bx / 2, 5 * bz + bz / 2),), 6.0, KEEP)
    assert painted_cells([xz, over], field, pool=1)[5, 100 // by, 10] == KEEP
    outside = [Stroke("xy", 500, ((10.0, 10.0),), 2.0, KEEP), Stroke("xy", 3, ((-50.0, -50.0),), 2.0, KEEP)]
    assert not painted_cells(outside, field, pool=1).any()  # off the volume: nothing, and no error
    pooled = painted_cells([Stroke("xz", 100, ((10 * bx + bx, 5 * bz + bz),), 12.0, LEAVE_OUT)], field, pool=2)
    assert pooled.shape == tuple(-(-n // 2) for n in field.level.shape)
    assert pooled[5 // 2, 100 // by // 2, 10 // 2] == LEAVE_OUT


# ---------------------------------------------------------------------------- features and memory
def test_block_features_are_finite_float32_columns(two_texture_field):
    f = block_features(two_texture_field)
    n = int(np.prod(two_texture_field.level.shape))
    assert f.pool == 1 and f.grid == two_texture_field.level.shape
    assert f.values.shape == (len(FEATURE_NAMES), n) and f.values.dtype == np.float32 and f.values.flags.c_contiguous
    assert np.all(np.isfinite(f.values))
    np.testing.assert_array_equal(f.values[0], two_texture_field.level.ravel())  # the texture level comes first
    assert f.nbytes == f.values.nbytes


def test_the_memory_rule_pools_the_grid(two_texture_field):
    full = block_features(two_texture_field)
    budget = full.nbytes / 5.0
    small = block_features(two_texture_field, budget_bytes=budget)
    assert small.pool >= 2 and small.nbytes <= budget
    assert small.grid == tuple(-(-n // small.pool) for n in two_texture_field.level.shape)
    with pytest.raises(ValueError, match="memory"):
        block_features(two_texture_field, budget_bytes=10)


# ---------------------------------------------------------------------------- what painting can do
def test_two_textures_of_the_same_energy_need_painting(two_texture_case, two_texture_field):
    volume, region = two_texture_case
    assert not texture_candidates(volume).regions  # the texture criterion sees nothing, by construction
    result, model = painted_candidates(volume, strokes=_inside_and_outside(), field=two_texture_field)
    assert model.borrowed is None and model.leave_out > 0 and model.keep > 0
    assert result.regions and result.regions[0].suggested
    found = result.labels == result.regions[0].label
    assert dice(found, region) > 0.9


def test_a_textureless_region_can_be_kept():
    """A dark void to leave out and a bright, flat inclusion to keep (a stiff particle the subsets split around)."""
    # 48 voxels apart, more than the analysis scale (about 28): closer, the search joins them into one region
    void = sphere(SHAPE, (40.0, 88.0, 48.0), 24.0)
    inclusion = sphere(SHAPE, (136.0, 88.0, 48.0), 24.0)
    volume = speckle_with_region(SHAPE, void, grey=0.1, seed=5)
    volume[inclusion] = 0.9 + 0.01 * np.random.default_rng(6).standard_normal(int(inclusion.sum())).astype(np.float32)
    searched = texture_candidates(volume)
    assert len(searched.regions) == 2  # the texture search proposes both
    by_void = max(searched.regions, key=lambda r: dice(searched.labels == r.label, void))
    reference = dice(searched.labels == by_void.label, void)
    strokes = [
        _stroke(LEAVE_OUT, 30, 50, 88, 48),
        _stroke(KEEP, 126, 146, 88, 48),
        _stroke(KEEP, 5, 60, 160, 48),
        _stroke(KEEP, 80, 96, 30, 48),
    ]
    result, _model = painted_candidates(volume, strokes=strokes)
    suggested = [r for r in result.regions if r.suggested]
    assert len(suggested) == 1
    found = result.labels == suggested[0].label
    assert dice(found, void) > reference - 0.03 and not (found & inclusion).any()


def test_painting_does_about_as_well_as_the_search_where_the_search_works():
    """A void among sparse beads, one stroke inside it at ten places, two strokes of material far away.

    A classifier puts its boundary between the examples it has, and strokes inside a void are far from
    its wall: learnt alone, the outline moved with the stroke (Dice 0.78 to 0.91 here). A textureless
    region the search finds keeps the search's outline; the painting only decides whether it is left
    out, so every stroke gives the same region.
    """
    volume, void = bead_void(SHAPE, radius=RADIUS, spacing=5.0, seed=2)
    field = texture_field(volume)
    searched = texture_candidates(volume)
    reference = dice(searched.labels == searched.regions[0].label, void)
    keeps = [_stroke(KEEP, 5, 30, 15, 48), _stroke(KEEP, 150, 172, 160, 20)]
    scores = []
    for y in (78, 83, 88, 93, 98):
        for x0, x1 in ((72, 104), (70, 106)):
            result, _model = painted_candidates(volume, strokes=[_stroke(LEAVE_OUT, x0, x1, y, 48)] + keeps, field=field)
            scores.append(dice(result.labels == result.regions[0].label, void) if result.regions else 0.0)
    assert min(scores) > reference - 0.01
    assert max(scores) - min(scores) < 0.01  # the outline no longer depends on where the stroke fell


def test_one_painted_class_borrows_the_other_from_the_texture_level():
    """Only "leave out" painted: the examples of material come from the textured blocks. The void is found,
    and only the void, with the search's outline (learnt alone it was drawn in to 60 % of the volume)."""
    volume, void = bead_void(SHAPE, radius=RADIUS, spacing=5.0, seed=2)
    searched = texture_candidates(volume)
    reference = dice(searched.labels == searched.regions[0].label, void)
    result, model = painted_candidates(volume, strokes=[_stroke(LEAVE_OUT, 70, 106, 88, 48)])
    assert model.borrowed == "keep" and model.keep > 0
    assert len(result.regions) == 1 and result.regions[0].suggested
    assert dice(result.labels == result.regions[0].label, void) > reference - 0.01
    with pytest.raises(ValueError, match="paint"):  # nothing textureless to borrow from: the user must paint it
        painted_candidates(two_textures(SHAPE, np.zeros(SHAPE, bool), seed=1), strokes=[_stroke(KEEP, 10, 40, 20, 48)])


def test_a_textureless_region_is_taken_or_left_whole():
    """The search's textureless regions are atoms of the painting: a stroke on one edge of a void takes it
    all; a void painted as material yields no region at all, whatever the classifier says inside it."""
    volume, void = bead_void(SHAPE, radius=RADIUS, spacing=5.0, seed=2)
    searched = texture_candidates(volume)
    whole = searched.labels == searched.regions[0].label
    edge = [_stroke(LEAVE_OUT, 60, 75, 88, 48, radius=3.0), _stroke(KEEP, 5, 30, 15, 48), _stroke(KEEP, 150, 172, 160, 20)]
    result, _ = painted_candidates(volume, strokes=edge)
    np.testing.assert_array_equal(result.labels == result.regions[0].label, whole)
    kept = [_stroke(KEEP, 70, 106, 88, 48), _stroke(LEAVE_OUT, 5, 30, 15, 48)]  # the material "to leave out"
    result, _ = painted_candidates(volume, strokes=kept)
    depth = ndimage.distance_transform_edt(void)
    edge = min(texture_field(volume).block)
    for region in result.regions:  # the void stays out of every region but for the edge of the region next to it
        inside = (result.labels == region.label) & void
        assert depth[inside].max(initial=0.0) < edge and np.count_nonzero(inside) < 0.05 * np.count_nonzero(void)


def test_a_weakly_textured_zone_the_search_passes_over_is_found_when_painted():
    """A zone of speckle at 60 % of the contrast (texture level about 0.35): below the threshold the regions
    grow to, but above the one they must reach, so the search proposes nothing. Painted, it is left out."""
    zone = sphere(SHAPE, CENTRE, RADIUS)
    volume = 0.5 + 0.15 * speckle_field(SHAPE, seed=8)
    volume[zone] = 0.5 + 0.6 * (volume[zone] - 0.5)
    volume = volume.astype(np.float32)
    assert not texture_candidates(volume).regions
    result, _ = painted_candidates(volume, strokes=_inside_and_outside())
    assert result.regions and result.regions[0].suggested
    assert dice(result.labels == result.regions[0].label, zone) > 0.85


def test_taught_level_follows_the_rules(two_texture_field):
    """On the block grid: a region the search finds (level below the seed threshold somewhere) is left out
    with the texture level (and its margin too) or kept as no region at all; the strokes on it decide,
    else the classifier's mean p. Everywhere else, weakly textured components included, the level is 1 - p."""
    field = two_texture_field
    shape = field.level.shape
    level = np.ones(shape, np.float32)
    a, b, c, d = (np.zeros(shape, bool) for _ in range(4))
    a[4:8, 4:8, 4:8] = True
    b[4:8, 14:18, 18:22] = True
    c[11:14, 4:8, 20:24] = True
    d[11:14, 14:18, 10:14] = True
    level[a | b | c] = 0.1  # found by the search
    level[d] = 0.35  # grown but never seeded: not the search's
    field = dataclasses.replace(field, level=level)
    p = np.zeros(shape, np.float32)
    cells = np.zeros(shape, np.uint8)
    p[5:7, 5:7, 5:7] = 0.9  # the classifier is sure of a little of a ...
    cells[6, 6, 6] = LEAVE_OUT  # ... and a stroke on it says: leave it out
    p[b] = 0.2
    p[5, 15, 19] = 0.8  # a pocket the classifier is unsure of, in b ...
    cells[6, 16, 20] = KEEP  # ... painted as material
    p[c] = 0.9  # not painted: another void of the same kind, the classifier's mean decides
    p[d] = 0.7
    p[10:12, 20:23, 2:5] = 0.9  # a textured region the classifier leaves out
    out = taught_level(field, 1.0 - p, sensitivity=0.5, cells=cells)
    np.testing.assert_allclose(out[a], level[a])
    np.testing.assert_allclose(out[c], level[c])
    assert np.all(out[b] == 1.0)
    near = (ndimage.binary_dilation(a, iterations=2) & ~a) | (ndimage.binary_dilation(c, iterations=2) & ~c)
    np.testing.assert_allclose(out[near], level[near])  # the margin of a region left out follows the texture level
    rest = ~(a | b | c | near)
    np.testing.assert_allclose(out[rest], (1.0 - p)[rest])  # d included: the classifier's
    # without the strokes, a (mean p small) is kept and b too; c is still left out
    out = taught_level(field, 1.0 - p, sensitivity=0.5)
    assert np.all(out[a] == 1.0) and np.all(out[b] == 1.0)
    np.testing.assert_allclose(out[c], level[c])


def test_no_stroke_and_strokes_off_the_volume_are_refused(two_texture_case, two_texture_field):
    volume, _ = two_texture_case
    with pytest.raises(ValueError, match="stroke"):
        painted_candidates(volume, strokes=[], field=two_texture_field)
    with pytest.raises(ValueError, match="stroke"):
        painted_candidates(volume, strokes=[Stroke("xy", 900, ((5.0, 5.0),), 2.0, KEEP)], field=two_texture_field)


def test_a_pooled_grid_still_finds_the_region(two_texture_case, two_texture_field):
    volume, region = two_texture_case
    budget = block_features(two_texture_field).nbytes / 10.0
    paint = PaintParams(budget_mb=budget / 1e6)
    result, model = painted_candidates(volume, strokes=_inside_and_outside(), paint=paint, field=two_texture_field)
    assert model.pool >= 2
    assert dice(result.labels == result.regions[0].label, region) > 0.85


# ---------------------------------------------------------------------------- determinism, replay, cancel
def test_same_strokes_same_labels(two_texture_case, two_texture_field):
    volume, _ = two_texture_case
    a, _ = painted_candidates(volume, strokes=_inside_and_outside(), field=two_texture_field)
    b, _ = painted_candidates(volume, strokes=_inside_and_outside())  # the field measured again
    np.testing.assert_array_equal(a.labels, b.labels)
    assert [r.seed for r in a.regions] == [r.seed for r in b.regions]


def test_train_painted_reports_what_it_learnt_from(two_texture_field):
    features = block_features(two_texture_field)
    model = train_painted(two_texture_field, features, _inside_and_outside(), PaintParams(max_per_class=5))
    assert model.leave_out == 5 and model.keep == 5 and model.pool == 1  # capped per class
    full = train_painted(two_texture_field, features, _inside_and_outside(), PaintParams())
    assert full.leave_out > 5 and full.keep > 5
    assert model.forest.features == len(FEATURE_NAMES)


def test_cancel_between_stages(two_texture_case):
    volume, _ = two_texture_case
    calls = []

    def cancelled():
        calls.append(1)
        return len(calls) > 3

    with pytest.raises(TextureMaskCancelled):
        painted_candidates(volume, strokes=_inside_and_outside(), cancelled=cancelled)


def test_replay_through_the_mask_operation(two_texture_case, two_texture_field):
    from al_dvc.gui.mask_editor import MaskEditor, texture_op, texture_region, texture_spec

    volume, _ = two_texture_case
    strokes = _inside_and_outside()
    paint = PaintParams()
    result, _ = painted_candidates(volume, strokes=strokes, paint=paint, field=two_texture_field)
    region = result.regions[0]
    op = texture_op(result.params.as_dict(), (1.0, 1.0, 1.0), [region.seed], mode="replace", strokes=strokes, paint=paint)
    spec = texture_spec(op)
    assert [Stroke.from_dict(s) for s in spec["strokes"]] == strokes and spec["paint"] == paint.as_dict()
    excluded = texture_region(volume, op)
    np.testing.assert_array_equal(excluded, result.labels == region.label)
    editor = MaskEditor(SHAPE, volume=volume)
    editor.apply(op)
    np.testing.assert_array_equal(editor.mask, ~excluded)
    # an operation without strokes is the texture search, as before
    plain = texture_op(result.params.as_dict(), (1.0, 1.0, 1.0), [region.seed])
    assert "strokes" not in texture_spec(plain)
