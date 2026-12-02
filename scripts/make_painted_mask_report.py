#!/usr/bin/env python
"""Report on teaching the mask by painting (``al_dvc.mask.painted``). Writes ``reports/painted_mask.pdf``.

    python scripts/make_painted_mask_report.py [--out reports/painted_mask.pdf] [--quick]

Pages
    1. What it does, the design, and the numbers measured on the following pages.
    2. Two textures of the same energy and different grey value: the texture search sees nothing;
       three strokes find the region.
    3. A void to leave out and a bright, flat inclusion to keep: the search proposes both, painting
       keeps the inclusion.
    4. Why a textureless region keeps the search's outline: the outline learnt from strokes alone moves
       with the strokes; taken whole, it does not.
    5. A weakly textured zone the search passes over; the memory rule (a coarser grid).
    6. The classifier: accuracy against the best possible, and a rare class with and without balanced
       subsets.
    7. Run time and memory, per stroke and per frame, up to 100 x 1024 x 1024 and at the block-grid cap.
    8. Limits.

All phantoms are synthetic and seeded. Reports are generated, never hand-edited.
"""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from al_dvc import __version__  # noqa: E402
from al_dvc.mask import TextureMaskParams, segment_field, texture_candidates, texture_field  # noqa: E402
from al_dvc.mask import forest as fo  # noqa: E402
from al_dvc.mask import painted as pm  # noqa: E402
from al_dvc.mask import phantoms as ph  # noqa: E402
from al_dvc.mask.painted import KEEP, LEAVE_OUT, PaintParams, Stroke  # noqa: E402
from al_dvc.mask.texture_level import TextureField  # noqa: E402

SHAPE = (96, 176, 176)
CENTRE = (88.0, 88.0, 48.0)
RADIUS = 38.0
TRUTH = "#00c2ff"
FOUND = "#ff3b30"
OTHER = "#ffd60a"
STROKE = {LEAVE_OUT: "#ff3fd0", KEEP: "#3fdc5a"}
PAGE = (11.0, 8.5)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 12,
        "figure.titleweight": "bold",
    }
)


def stroke(label, x0, x1, y, z=48, r=4.0):
    return Stroke("xy", z, ((float(x0), float(y)), (float(x1), float(y))), r, label)


def first(result) -> np.ndarray:
    return np.asarray(result.labels) == result.regions[0].label if result.regions else np.zeros(result.labels.shape, bool)


def outline(ax, mask2d, colour, width=1.2):
    if mask2d.any() and not mask2d.all():
        ax.contour(mask2d.astype(float), levels=[0.5], colors=[colour], linewidths=width)


def image(ax, img, title, cmap="gray", vmin=None, vmax=None):
    handle = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", interpolation="nearest")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return handle


def draw_strokes(ax, strokes, z):
    for s in strokes:
        if s.plane == "xy" and s.index == z:
            pts = np.asarray(s.points)
            ax.plot(pts[:, 0], pts[:, 1], "-", color=STROKE[s.label], lw=2.4 * s.radius / 2, alpha=0.8, solid_capstyle="round")


def note(fig, text, y=0.02, size=8.0):
    fig.text(0.06, y, text, fontsize=size, family="monospace", va="bottom")


def legend(fig, entries, y=0.075):
    handles = [plt.Line2D([], [], color=c, lw=2) for c, _ in entries]
    fig.legend(handles, [t for _, t in entries], loc="lower center", ncol=len(entries), frameon=False, bbox_to_anchor=(0.5, y))


def without_whole_regions():
    """The design as first written: 1 - p alone, no textureless region of the search kept whole."""

    class _Patch:
        def __enter__(self):
            self.saved = pm.taught_level
            pm.taught_level = lambda field, painted, sensitivity, cells=None: np.array(painted, dtype=np.float32)

        def __exit__(self, *exc):
            pm.taught_level = self.saved

    return _Patch()


# ----------------------------------------------------------------------------- pages
def page_two_textures(numbers):
    region = ph.sphere(SHAPE, CENTRE, RADIUS)
    volume = ph.two_textures(SHAPE, region, seed=3)
    searched = texture_candidates(volume)
    strokes = [stroke(LEAVE_OUT, 72, 104, 88), stroke(KEEP, 10, 40, 20), stroke(KEEP, 140, 170, 150)]
    field = texture_field(volume)
    result, model = pm.painted_candidates(volume, strokes=strokes, field=field)
    features = pm.block_features(field)
    p = 1.0 - pm.painted_level(field, features, model, PaintParams())
    d = ph.dice(first(result), region)
    b = ph.boundary_error(first(result), region)
    numbers["two textures"] = (len(searched.regions), d, b[0])
    z = 48
    fig, axes = plt.subplots(2, 3, figsize=PAGE)
    fig.subplots_adjust(left=0.05, right=0.97, wspace=0.55, hspace=0.3, bottom=0.17)
    fig.suptitle("Two textures of the same energy, different grey value: only painting can tell them apart")
    image(axes[0, 0], volume[z], f"grey values, slice z = {z}")
    outline(axes[0, 0], region[z], TRUTH)
    ax = axes[0, 1]
    image(ax, volume[z], f"texture search alone: {len(searched.regions)} region(s)")
    outline(ax, region[z], TRUTH)
    ax = axes[0, 2]
    image(ax, volume[z], f"three strokes: Dice {d:.3f}")
    draw_strokes(ax, strokes, z)
    outline(ax, region[z], TRUTH)
    outline(ax, first(result)[z], FOUND)
    bz = min(z // field.block[2], field.level.shape[0] - 1)
    handle = image(axes[1, 0], field.level[bz], "texture level (blocks): even, as built", cmap="turbo", vmin=0, vmax=1.5)
    fig.colorbar(handle, ax=axes[1, 0], fraction=0.046)
    handle = image(axes[1, 1], p[bz], "probability of 'leave out' learnt (blocks)", cmap="turbo", vmin=0, vmax=1)
    fig.colorbar(handle, ax=axes[1, 1], fraction=0.046)
    ax = axes[1, 2]
    names = pm.FEATURE_NAMES
    used = np.bincount(model.forest.feature[model.forest.feature >= 0], minlength=len(names))
    ax.barh(range(len(names)), used, color="#6366f1")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("splits using the feature (32 trees)")
    ax.set_title("what the trees split on")
    legend(
        fig,
        [
            (TRUTH, "true region"),
            (FOUND, "learnt region"),
            (STROKE[LEAVE_OUT], "stroke: leave out"),
            (STROKE[KEEP], "stroke: keep"),
        ],
    )
    note(
        fig,
        f"Learnt from {model.leave_out} + {model.keep} blocks (leave out + keep); blocks {field.block} voxels; "
        f"boundary error mean {b[0]:.2f} / 95 % {b[1]:.2f} voxels.\n"
        "The grey value tells the two apart and the wall between them places the edge; the texture level carries nothing here.",
    )
    return fig


def page_kept_inclusion(numbers):
    void = ph.sphere(SHAPE, (40.0, 88.0, 48.0), 24.0)
    inclusion = ph.sphere(SHAPE, (136.0, 88.0, 48.0), 24.0)
    volume = ph.speckle_with_region(SHAPE, void, grey=0.1, seed=5)
    volume[inclusion] = 0.9 + 0.01 * np.random.default_rng(6).standard_normal(int(inclusion.sum())).astype(np.float32)
    searched = texture_candidates(volume)
    strokes = [stroke(LEAVE_OUT, 30, 50, 88), stroke(KEEP, 126, 146, 88), stroke(KEEP, 5, 60, 160), stroke(KEEP, 80, 96, 30)]
    result, _model = pm.painted_candidates(volume, strokes=strokes)
    suggested = [r for r in result.regions if r.suggested]
    found = result.labels == suggested[0].label
    search_void = max(ph.dice(searched.labels == r.label, void) for r in searched.regions)
    numbers["kept inclusion"] = (
        len(searched.regions),
        len(suggested),
        ph.dice(found, void),
        search_void,
        int((found & inclusion).sum()),
    )
    z = 48
    fig, axes = plt.subplots(1, 3, figsize=PAGE)
    fig.suptitle("A void to leave out, a bright flat inclusion to keep (a stiff particle the subsets split around)")
    image(axes[0], volume[z], "grey values")
    outline(axes[0], void[z], TRUTH)
    outline(axes[0], inclusion[z], OTHER)
    image(axes[1], volume[z], f"texture search: {len(searched.regions)} regions, both suggested")
    for r in searched.regions:
        outline(axes[1], (searched.labels == r.label)[z], FOUND)
    image(axes[2], volume[z], f"painted: {len(suggested)} region left out, Dice {ph.dice(found, void):.3f}")
    draw_strokes(axes[2], strokes, z)
    outline(axes[2], found[z], FOUND)
    legend(fig, [(TRUTH, "void"), (OTHER, "inclusion"), (FOUND, "region left out")], y=0.12)
    note(
        fig,
        f"The search's Dice on the void: {search_void:.3f}; painted: {ph.dice(found, void):.3f} "
        "(the same outline: it is the search's).\n"
        f"Voxels of the inclusion in the region left out: {int((found & inclusion).sum())}.",
        y=0.04,
    )
    return fig


def page_whole_regions(numbers):
    volume, void = ph.bead_void(SHAPE, radius=RADIUS, spacing=5.0, seed=2)
    field = texture_field(volume)
    searched = texture_candidates(volume)
    reference = ph.dice(first(searched), void)
    keeps = [stroke(KEEP, 5, 30, 15), stroke(KEEP, 150, 172, 160, z=20)]
    places = [(y, x0, x1) for y in (78, 83, 88, 93, 98) for x0, x1 in ((72, 104), (70, 106))]
    cases = {}
    for name, ctx in (("learnt alone", without_whole_regions), ("taken whole", None)):
        scores = []
        for y, x0, x1 in places:
            strokes = [stroke(LEAVE_OUT, x0, x1, y)] + keeps
            if ctx is None:
                r, _ = pm.painted_candidates(volume, strokes=strokes, field=field)
            else:
                with ctx():
                    r, _ = pm.painted_candidates(volume, strokes=strokes, field=field)
            scores.append(ph.dice(first(r), void))
        extra = []
        for strokes in ([stroke(LEAVE_OUT, 55, 121, 88)] + keeps, [stroke(LEAVE_OUT, 70, 106, 88)]):
            if ctx is None:
                r, _ = pm.painted_candidates(volume, strokes=strokes, field=field)
            else:
                with ctx():
                    r, _ = pm.painted_candidates(volume, strokes=strokes, field=field)
            extra.append((ph.dice(first(r), void), np.count_nonzero(first(r)) / np.count_nonzero(void), r))
        cases[name] = (scores, extra)
    numbers["whole"] = (
        reference,
        cases["learnt alone"][0],
        cases["taken whole"][0],
        [e[0] for e in cases["learnt alone"][1]],
        [e[0] for e in cases["taken whole"][1]],
    )
    z = 48
    fig, axes = plt.subplots(2, 3, figsize=PAGE)
    fig.subplots_adjust(wspace=0.3, hspace=0.35, bottom=0.1)
    fig.suptitle("A void among sparse beads: the outline learnt from strokes moves with them; the search's does not")
    ax = axes[0, 0]
    x = np.arange(len(places))
    ax.plot(x, cases["learnt alone"][0], "o-", color="#ff9f0a", label="learnt alone (1 - p)")
    ax.plot(x, cases["taken whole"][0], "s-", color=FOUND, label="the search's region, taken whole")
    ax.axhline(reference, color=TRUTH, ls="--", lw=1, label=f"texture search alone ({reference:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels([f"y{y}\n{x1 - x0}" for y, x0, x1 in places], fontsize=6)
    ax.set_xlabel("stroke inside the void (row, length)")
    ax.set_ylabel("Dice")
    ax.set_ylim(0.6, 1.0)
    ax.legend(loc="lower left")
    ax.set_title("ten strokes, two strokes of material far away")
    labels = ["stroke to the wall", "only 'leave out'"]
    for col, (name, colour) in enumerate((("learnt alone", "#ff9f0a"), ("taken whole", FOUND))):
        for row, (dice, ratio, r) in enumerate(cases[name][1]):
            ax = axes[row, col + 1]
            image(ax, volume[z], f"{name}, {labels[row]}\nDice {dice:.3f}, size x{ratio:.2f}")
            outline(ax, void[z], TRUTH)
            outline(ax, first(r)[z], colour)
    axes[1, 0].axis("off")
    axes[1, 0].text(
        0.0,
        0.95,
        "A classifier puts its boundary between the examples\n"
        "it has. Strokes inside a void are far from its wall:\n"
        "the outline is drawn in, or, with a stroke that\n"
        "reaches the wall, pushed out, and it moves from one\n"
        "stroke to the next.\n\n"
        "Decided with the maintainer (2026-12-02): a\n"
        "textureless region the search finds itself is taken\n"
        "or left whole, with the search's outline; the strokes\n"
        "on it decide which. What the search does not find\n"
        "is the classifier's alone.",
        va="top",
        fontsize=8.5,
    )
    legend(fig, [(TRUTH, "true void"), ("#ff9f0a", "learnt alone"), (FOUND, "taken whole")], y=0.02)
    return fig


def page_weak_and_pooled(numbers):
    zone = ph.sphere(SHAPE, CENTRE, RADIUS)
    volume = 0.5 + 0.15 * ph.speckle_field(SHAPE, seed=8)
    volume[zone] = 0.5 + 0.6 * (volume[zone] - 0.5)
    volume = volume.astype(np.float32)
    searched = texture_candidates(volume)
    strokes = [stroke(LEAVE_OUT, 72, 104, 88), stroke(KEEP, 10, 40, 20), stroke(KEEP, 140, 170, 150)]
    field = texture_field(volume)
    weak, _ = pm.painted_candidates(volume, strokes=strokes, field=field)
    numbers["weak"] = (len(searched.regions), ph.dice(first(weak), zone))
    region = ph.sphere(SHAPE, CENTRE, RADIUS)
    two = ph.two_textures(SHAPE, region, seed=3)
    tfield = texture_field(two)
    full = pm.block_features(tfield).nbytes
    pools, dices, sizes = [], [], []
    for fraction in (1.0, 1 / 5, 1 / 10, 1 / 30, 1 / 100):
        paint = PaintParams(budget_mb=full * fraction / 1e6 * 1.0001)
        r, model = pm.painted_candidates(two, strokes=strokes, paint=paint, field=tfield)
        pools.append(model.pool)
        dices.append(ph.dice(first(r), region) if r.regions else 0.0)
        sizes.append(full * fraction / 1e6)
    numbers["pooled"] = list(zip(pools, dices))
    z = 48
    fig, axes = plt.subplots(1, 3, figsize=PAGE)
    fig.subplots_adjust(bottom=0.25, wspace=0.3)
    fig.suptitle("A weakly textured zone, and the memory rule")
    image(axes[0], volume[z], f"speckle at 60 % contrast inside: search finds {len(searched.regions)}")
    outline(axes[0], zone[z], TRUTH)
    image(axes[1], volume[z], f"painted: Dice {ph.dice(first(weak), zone):.3f}")
    draw_strokes(axes[1], strokes, z)
    outline(axes[1], zone[z], TRUTH)
    outline(axes[1], first(weak)[z], FOUND)
    ax = axes[2]
    ax.plot(pools, dices, "o-", color=FOUND)
    for pool, dice, size in zip(pools, dices, sizes):
        ax.annotate(f"{size:.2f} MB", (pool, dice), textcoords="offset points", xytext=(4, -10), fontsize=7)
    ax.set_xlabel("pool factor (cells of pool^3 blocks)")
    ax.set_ylabel("Dice, two-texture phantom")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("feature budget shrunk: the grid coarsens")
    note(
        fig,
        "The zone's texture level (about 0.35) is below the threshold regions grow to but never below the one they must reach:\n"
        "not the search's region, so the classifier alone decides it. Its outline is learnt, so it moves with the strokes like\n"
        "any learnt outline. Right: the budget shrunk on purpose, to show the rule: the grid coarsens and the learnt\n"
        "region with it; past a pool of 3 the few cells the strokes fill no longer make a region. With the shipped 400 MB\n"
        "the pool never exceeds 2: the block grid of the texture field is capped at 24 M blocks, which pooled by 2 take 132 MB.",
        y=0.03,
    )
    return fig


def page_classifier(numbers):
    from scipy.stats import norm

    rng = np.random.default_rng(0)

    def blobs(n0, n1, shift, seed):
        r = np.random.default_rng(seed)
        x0 = r.normal(0, 1, (n0, 6))
        x1 = r.normal(0, 1, (n1, 6))
        x1[:, 2] += shift
        return np.vstack([x0, x1]).astype(np.float32), np.r_[np.zeros(n0), np.ones(n1)].astype(np.uint8)

    shifts = [0.5, 1.0, 1.5, 2.0, 3.0, 4.0]
    acc = []
    for s in shifts:
        x, y = blobs(400, 400, s, 1)
        tx, ty = blobs(5000, 5000, s, 9)
        p = fo.predict_forest(fo.train_forest(x, y, fo.ForestParams(seed=1)), tx)
        acc.append(np.mean((p > 0.5) == ty.astype(bool)))
    tx, ty = blobs(5000, 5000, 2.0, 99)
    ratios = [1, 5, 10, 25, 50]
    balanced, weighted = [], []
    for ratio in ratios:
        for store, patched in ((balanced, False), (weighted, True)):
            saved = fo.balanced_subset
            if patched:
                fo.balanced_subset = lambda y, params, tree: np.arange(len(y))
            try:
                r = []
                for seed in range(3):
                    x, y = blobs(2000, max(2000 // ratio, 10), 2.0, seed)
                    p = fo.predict_forest(fo.train_forest(x, y, fo.ForestParams(seed=seed)), tx)
                    r.append(np.mean(p[ty == 1] > 0.5))
                store.append(float(np.mean(r)))
            finally:
                fo.balanced_subset = saved
    numbers["classifier"] = (acc, [norm.cdf(s / 2) for s in shifts], balanced, weighted)
    _ = rng
    fig, axes = plt.subplots(1, 2, figsize=PAGE)
    fig.suptitle("The classifier: extremely randomised trees written for the painted mask")
    ax = axes[0]
    ax.plot(shifts, [norm.cdf(s / 2) for s in shifts], "--", color=TRUTH, label="best possible (Bayes)")
    ax.plot(shifts, acc, "o-", color=FOUND, label="32 trees, depth 12")
    ax.set_xlabel("separation of the two classes (standard deviations, one feature of six)")
    ax.set_ylabel("accuracy on 10 000 samples")
    ax.legend()
    ax.set_title("accuracy against the best possible")
    ax = axes[1]
    ax.plot(ratios, balanced, "o-", color=FOUND, label="balanced subsets per tree (as shipped)")
    ax.plot(ratios, weighted, "s-", color="#ff9f0a", label="class weights only")
    ax.axhline(norm.cdf(1.0), ls="--", color=TRUTH, label="best possible (0.84)")
    ax.set_xscale("log")
    ax.set_xlabel("samples of the larger class per sample of the rarer")
    ax.set_ylabel("recall of the rarer class")
    ax.set_ylim(0, 1)
    ax.legend(loc="lower left")
    ax.set_title("a class painted with few strokes")
    note(
        fig,
        "Prediction and training are numba kernels with plain references that build the same forest bit for bit\n"
        "(tests/test_forest.py). "
        "The random numbers are drawn per tree from the seed, so a replay of the strokes gives the same forest on every machine.",
        y=0.03,
    )
    return fig


def _time(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return out, dt, peak


def _per_stroke(field, strokes, paint) -> tuple:
    """``(blocks, t features, peak features, t train, t predict, t whole, t regions, peak per stroke)``."""
    features, t_feat, m_feat = _time(lambda: pm.block_features(field, paint.budget_mb * 1e6))
    pm.train_painted(field, features, strokes, paint)  # the kernels loaded
    model, t_train, _ = _time(lambda: pm.train_painted(field, features, strokes, paint))
    level, t_pred, m_pred = _time(lambda: pm.painted_level(field, features, model, paint))
    cells = pm.painted_cells(strokes, field, 1)
    level, t_whole, m_whole = _time(lambda: pm.taught_level(field, level, 0.5, cells))
    _, t_seg, m_seg = _time(lambda: segment_field(replace(field, level=level), TextureMaskParams()))
    return field.level.size, t_feat, m_feat, t_train, t_pred, t_whole, t_seg, max(m_pred, m_whole, m_seg)


def page_performance(numbers, quick):
    sizes = [(64, 128, 128), (96, 256, 256), (100, 512, 512)] + ([] if quick else [(100, 1024, 1024)])
    rows = []
    for shape in sizes:
        r = min(shape[1], shape[2]) * 0.2
        region = ph.sphere(shape, (shape[2] / 2, shape[1] / 2, shape[0] / 2), r)
        vol = (np.clip(ph.two_textures(shape, region, seed=1), 0, 1) * 4000).astype(np.uint16)
        del region
        field = texture_field(vol)
        cx, cy, cz = shape[2] / 2, shape[1] / 2, shape[0] // 2
        strokes = [
            Stroke("xy", cz, ((cx - r / 2, cy), (cx + r / 2, cy)), 4.0, LEAVE_OUT),
            Stroke("xy", cz, ((5.0, 5.0), (shape[2] / 4, 5.0)), 4.0, KEEP),
        ]
        rows.append((shape, *_per_stroke(field, strokes, PaintParams())))
        del vol, field
    grid = (96, 500, 500)
    a = np.random.default_rng(0).random(grid, dtype=np.float32)
    big = TextureField(
        level=a, mean=a, local_mean=a, block_mean=a, invalid=None, wall=None, block=(4, 4, 4), shape=tuple(4 * g for g in grid),
        voxel_size=(1.0, 1.0, 1.0), scale=20.0, feature_size=(2.0, 2.0, 2.0), normalise_slices=False, spread=0.1,
        notes=(), block_energy=a,
    )  # fmt: skip
    feats, t_bf, m_bf = _time(lambda: pm.block_features(big, PaintParams().budget_mb * 1e6))
    strokes = [
        Stroke("xy", 100, ((100.0, 100.0), (900.0, 100.0)), 10.0, LEAVE_OUT),
        Stroke("xy", 200, ((100.0, 1500.0), (1900.0, 1500.0)), 10.0, KEEP),
    ]
    model = pm.train_painted(big, feats, strokes, PaintParams())
    lv, t_bp, m_bp = _time(lambda: pm.painted_level(big, feats, model, PaintParams()))
    numbers["performance"] = rows
    numbers["cap"] = (t_bf, m_bf, feats.pool, feats.nbytes / 1e6, t_bp, m_bp)
    fig, axes = plt.subplots(1, 2, figsize=PAGE, gridspec_kw={"width_ratios": [1, 1.7]})
    fig.subplots_adjust(left=0.07, right=0.99, wspace=0.12)
    fig.suptitle("Run time and memory (two-texture phantoms, uint16)")
    ax = axes[0]
    voxels = [np.prod(r[0]) for r in rows]
    for i, (name, colour) in enumerate(
        (
            ("features (once per frame)", "#6366f1"),
            ("train (per stroke)", "#3fdc5a"),
            ("predict + smooth (per stroke)", "#ff9f0a"),
            ("search's regions whole (per stroke)", "#ff3fd0"),
            ("regions at full resolution (per stroke)", FOUND),
        )  # fmt: skip
    ):
        ax.plot(voxels, [r[2 + [0, 2, 3, 4, 5][i]] for r in rows], "o-", color=colour, label=name)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("voxels")
    ax.set_ylabel("seconds")
    ax.legend(fontsize=7)
    ax.set_title("time per step")
    axes[1].axis("off")
    lines = [
        "shape (z, y, x)     blocks   features        train  predict whole  regions  peak",
        "                                              (ms)   (ms)    (ms)   (ms)     per stroke",
    ]
    for shape, blocks, tf, mf, tt, tp, tw, ts, mp in rows:
        lines.append(
            f"{str(shape):18s} {blocks / 1e6:5.2f} M {tf:5.2f} s {mf:4.0f} MB {1e3 * tt:6.0f} {1e3 * tp:6.0f} "
            f"{1e3 * tw:6.0f} {1e3 * ts:6.0f}   {mp:5.0f} MB"
        )
    lines += [
        "",
        f"At the block-grid cap (24 M blocks): features {t_bf:.2f} s, peak {m_bf:.0f} MB, kept {feats.nbytes / 1e6:.0f} MB",
        f"(pool {feats.pool}); predict, smoothing and mapping back {t_bp:.2f} s, peak {m_bp:.0f} MB.",
        "",
        "Peak memory is what the step allocates (tracemalloc), on top of the volume and its texture field.",
        "Every step runs on the finder's worker thread; the window spends 20 to 40 ms per stroke.",
        "Through the window at 100 x 1024 x 1024: first stroke 2.5 s (the texture measured), later",
        "strokes 1.1 to 1.7 s, a new sensitivity 0.9 s (measured 2026-12-02, offscreen).",
    ]
    axes[1].text(0.02, 0.95, "\n".join(lines), family="monospace", fontsize=7.0, va="top")
    return fig


def page_limits(numbers):
    fig = plt.figure(figsize=PAGE)
    fig.suptitle("Limits")
    text = [
        "* A textureless region the search finds is taken or left whole: painting cannot cut a void in two, nor",
        "  move its outline. Cut it afterwards with the drawing tools.",
        "* A region the classifier decides (two textures, a weak zone) has a learnt outline: it depends on the strokes,",
        "  within about one block (two speckle sizes). Paint near the edge, on both sides, to place it.",
        "* Everything is decided on blocks two speckles wide; the outline at full resolution comes from interpolating",
        "  the block values and from a grey-value wall where there is one.",
        "* The classifier sees one frame. Strokes belong to the frame they were painted on; a sequence is painted",
        "  frame by frame, or the mask of one frame is copied to the others.",
        "* With only one class painted, the other is borrowed from the texture level: textured blocks as material,",
        "  textureless ones as what to leave out. On a volume that is textured everywhere, 'keep' alone is refused.",
        "* A stroke covers a cell when it fills at least half of the cell's footprint on its slice (or half of what its",
        "  best cell gets): a stroke painted up to a wall no longer teaches that the blocks the wall cuts are of its class.",
        "* Not tried on real data yet: the collagen-void scan is awaited.",
    ]
    fig.text(0.06, 0.88, "\n".join(text), fontsize=9.5, va="top")
    return fig


def page_summary(numbers, elapsed):
    n_search, d_two, b_two = numbers["two textures"]
    n_inc, n_sug, d_inc, d_inc_search, overlap = numbers["kept inclusion"]
    reference, alone, whole, alone_extra, whole_extra = numbers["whole"]
    n_weak, d_weak = numbers["weak"]
    acc, bayes, balanced, weighted = numbers["classifier"]
    t_bf, m_bf, pool, kept, t_bp, m_bp = numbers["cap"]
    big = numbers["performance"][-1]
    fig = plt.figure(figsize=PAGE)
    fig.suptitle(f"Teaching the mask by painting  (pyALDVC {__version__})")
    lines = [
        "WHAT IT DOES",
        "  The user paints strokes 'leave out' / 'keep' on the slices; a classifier learns from them on the blocks of the",
        "  texture field, and its probability p takes the place of the texture level in the region finder (1 - p). A",
        "  textureless region the texture search finds itself is taken or left whole, with the search's outline.",
        "",
        "HOW",
        "  1 strokes -> cells   a cell takes a stroke's class when the stroke fills half of its footprint on the slice",
        "  2 features           11 per block: texture level, grey (raw, smoothed 1/2/4), log energy (raw, 1.5, 4),",
        "                       grey spread (2, 4), grey gradient (2); grid coarsened to stay within 400 MB",
        "  3 classifier         32 extremely randomised trees, depth 12, balanced subset per tree, seeded",
        "  4 probability        smoothed by one block; 1 - p is the level",
        "  5 search's regions   strokes on them (else mean p) decide; left out: texture level, the search's outline",
        "  6 regions            the texture search's segment_field, unchanged",
        "",
        "MEASURED (this report)",
        f"  two textures, same energy     search: {n_search} region(s); painted Dice {d_two:.3f}, boundary {b_two:.2f} voxels",
        f"  void out, flat inclusion kept search: {n_inc} regions; painted: {n_sug} left out, Dice {d_inc:.3f} "
        f"(search {d_inc_search:.3f}),",
        f"                                {overlap} voxels of the inclusion in it",
        f"  void, ten strokes inside      learnt alone Dice {min(alone):.3f} to {max(alone):.3f}; "
        f"taken whole {min(whole):.3f} to {max(whole):.3f} (search {reference:.3f})",
        f"  stroke to the wall            learnt alone {alone_extra[0]:.3f}; taken whole {whole_extra[0]:.3f}",
        f"  'leave out' only painted      learnt alone {alone_extra[1]:.3f}; taken whole {whole_extra[1]:.3f}",
        f"  weak zone (60 % contrast)     search: {n_weak} region(s); painted Dice {d_weak:.3f}",
        f"  classifier - best possible    accuracy {min(a - b for a, b in zip(acc, bayes)):+.3f} "
        f"to {max(a - b for a, b in zip(acc, bayes)):+.3f}",
        f"  rare class 1:50, recall       balanced subsets {balanced[-1]:.2f}, weights only {weighted[-1]:.2f} (best 0.84)",
        f"  {str(big[0]):28s}  features {big[2]:.2f} s; per stroke train {big[4]:.3f} + predict {big[5]:.2f}",
        f"                                + whole {big[6]:.2f} + regions {big[7]:.2f} s",
        f"  block-grid cap (24 M blocks)  features {t_bf:.2f} s, peak {m_bf:.0f} MB, kept {kept:.0f} MB (pool {pool}); "
        f"predict {t_bp:.2f} s",
        "",
        f"Generated by scripts/make_painted_mask_report.py in {elapsed:.0f} s. Synthetic phantoms, fixed seeds.",
    ]
    fig.text(0.04, 0.92, "\n".join(lines), family="monospace", fontsize=7.6, va="top")
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "reports" / "painted_mask.pdf"))
    ap.add_argument("--quick", action="store_true", help="no 100 x 1024 x 1024 volume")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    numbers: dict = {}
    pages = [
        page_two_textures(numbers),
        page_kept_inclusion(numbers),
        page_whole_regions(numbers),
        page_weak_and_pooled(numbers),
        page_classifier(numbers),
        page_performance(numbers, args.quick),
        page_limits(numbers),
    ]
    summary = page_summary(numbers, time.perf_counter() - t0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        for fig in [summary, *pages]:
            pdf.savefig(fig)
            plt.close(fig)
    print(f"wrote {out} ({len(pages) + 1} pages) in {time.perf_counter() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
