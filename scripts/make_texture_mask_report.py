#!/usr/bin/env python
"""Report on the texture mask (``al_dvc.mask``). Writes ``reports/texture_mask.pdf``.

    python scripts/make_texture_mask_report.py [--out reports/texture_mask.pdf] [--quick]

Pages
    1. What it does, the defaults, and the numbers measured on the following pages.
    2. The case it is for: a spherical void among sparse beads. The shipped threshold mask (Otsu)
       against the texture mask, and the relative texture level they are read from.
    3. Sensitivity: the regions at 0, 0.5 and 1, their size and overlap, and the negative control.
    4. Accuracy against the size of the void relative to the analysis scale, and against noise.
    5. Dense speckle: darker, brighter and equally bright flat regions, a wall far above the texture,
       several regions with a non-convex one, a hollow region.
    6. Depth attenuation with and without the slice normalisation; anisotropic voxels; grey-value types.
    7. Run time and peak memory against the size of the volume.
    8. Limits and failures.

All phantoms are synthetic and seeded. Reports are generated, never hand-edited.
"""

from __future__ import annotations

import argparse
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from al_dvc import __version__  # noqa: E402
from al_dvc.gui.mask_editor import threshold_region  # noqa: E402
from al_dvc.mask import TextureMaskParams, segment_field, texture_candidates, texture_field, thresholds_for  # noqa: E402
from al_dvc.mask import phantoms as ph  # noqa: E402
from al_dvc.mask import texture_level as tl  # noqa: E402
from al_dvc.mask import texture_mask as tm  # noqa: E402

SHAPE = (96, 176, 176)
CENTRE = (87.5, 87.5, 47.5)
RADIUS = 38.0
SPACING = 5.0
TRUTH = "#00c2ff"
FOUND = "#ff3b30"
OTHER = "#ffd60a"
PAGE = (11.0, 8.5)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "DejaVu Sans"],
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "axes.titlesize": 9.5,
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "figure.titlesize": 12,
        "figure.titleweight": "bold",
    }
)


def found(result) -> np.ndarray:
    return np.asarray(result.labels) > 0


def outline(ax, mask2d, colour, width=1.2, style="-"):
    if mask2d.any() and not mask2d.all():
        ax.contour(mask2d.astype(float), levels=[0.5], colors=[colour], linewidths=width, linestyles=style)


def image(ax, img, title, cmap="gray", vmin=None, vmax=None, aspect="equal"):
    handle = ax.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, origin="lower", interpolation="nearest", aspect=aspect)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return handle


def score(result, truth, voxel=(1.0, 1.0, 1.0)) -> tuple[float, float, float]:
    got = found(result)
    mean, p95 = ph.boundary_error(got, truth, voxel) if got.any() else (float("nan"), float("nan"))
    return ph.dice(got, truth), mean, p95


def legend(fig, entries, y=0.035):
    handles = [plt.Line2D([], [], color=c, lw=2, ls=s) for _, c, s in entries]
    fig.legend(handles, [n for n, _, _ in entries], loc="lower center", ncol=len(entries), frameon=False, bbox_to_anchor=(0.5, y))


def note(fig, text, y=0.02, size=8.0):
    fig.text(0.06, y, text, fontsize=size, va="bottom", family="monospace")


# ----------------------------------------------------------------------------- pages
def page_bead_void(numbers):
    vol, void = ph.bead_void(SHAPE, radius=RADIUS, spacing=SPACING)
    field = texture_field(vol)
    result = segment_field(field)
    shipped = threshold_region(vol)
    dice, mean, p95 = score(result, void)
    numbers["bead"] = (dice, mean, p95, result.params.scale, field.spread, field.block)
    numbers["otsu"] = (ph.dice(~shipped, void), float(shipped[~void].mean()))
    z = SHAPE[0] // 2
    fig, axes = plt.subplots(2, 3, figsize=PAGE)
    fig.suptitle("Spherical void among sparse beads (radius 38 voxels, one bead per 5 x 5 x 5 voxels)")
    image(axes[0, 0], vol[z], "grey values, slice z = 48", vmax=0.6)
    outline(axes[0, 0], void[z], TRUTH)
    image(axes[0, 1], shipped[z], "shipped automatic mask (Otsu, fill, largest)\nwhite = kept as sample")
    outline(axes[0, 1], void[z], TRUTH)
    image(axes[0, 2], vol[z], f"texture mask: Dice {dice:.3f}", vmax=0.6)
    outline(axes[0, 2], void[z], TRUTH)
    outline(axes[0, 2], found(result)[z], FOUND)
    bz = field.block[2]
    handle = image(
        axes[1, 0], field.level[z // bz], "relative texture level (blocks), same slice", cmap="turbo", vmin=0, vmax=1.5
    )
    fig.colorbar(handle, ax=axes[1, 0], fraction=0.046, pad=0.03)
    y = SHAPE[1] // 2
    image(axes[1, 1], vol[:, y, :], "grey values, section y = 88", vmax=0.6)
    outline(axes[1, 1], void[:, y, :], TRUTH)
    outline(axes[1, 1], found(result)[:, y, :], FOUND)
    ax = axes[1, 2]
    centre_row = field.level[z // bz, field.level.shape[1] // 2, :]
    x = (np.arange(centre_row.size) + 0.5) * field.block[0] - 0.5
    ax.plot(x, centre_row, color="k", lw=1.2)
    seed, grow = result.thresholds
    ax.axhline(grow, color=FOUND, lw=1, ls="--", label=f"grow threshold {grow:.2f}")
    ax.axhline(seed, color=OTHER, lw=1, ls="--", label=f"seed threshold {seed:.2f}")
    ax.axvspan(CENTRE[0] - RADIUS, CENTRE[0] + RADIUS, color=TRUTH, alpha=0.15, label="true void")
    ax.set_xlabel("x (voxel)")
    ax.set_ylabel("relative texture level")
    ax.set_title("level along the line through the centre")
    ax.legend(frameon=False)
    legend(fig, [("true void", TRUTH, "-"), ("texture mask", FOUND, "-")], y=0.07)
    note(
        fig,
        f"Global Otsu separates beads from background: the shipped mask keeps {100 * numbers['otsu'][1]:.1f} % of the material; "
        f"Dice of what it leaves out against the void {numbers['otsu'][0]:.2f}.\n"
        f"Texture mask: scale {result.params.scale:.1f} voxels (chosen), blocks {field.block}, spread of the material's level "
        f"{field.spread:.3f}; boundary error mean {mean:.2f}, 95 % {p95:.2f} voxels.",
    )
    fig.subplots_adjust(left=0.04, right=0.97, top=0.9, bottom=0.14, hspace=0.25, wspace=0.15)
    return fig, (vol, void, field, result)


def page_sensitivity(numbers, bead, quick):
    vol, void, field, _ = bead
    z = SHAPE[0] // 2
    levels = np.linspace(0.0, 1.0, 5 if quick else 11)
    sizes, dices = [], []
    for s in levels:
        r = segment_field(field, TextureMaskParams(sensitivity=float(s)))
        sizes.append(found(r).sum() / void.sum())
        dices.append(ph.dice(found(r), void))
    negative = {}
    for name in ("beads", "speckle"):
        counts = np.zeros(levels.size, dtype=int)
        seeds = range(2) if quick else range(6)
        for seed in seeds:
            if name == "beads":
                clean = ph.finish(ph.bead_field(SHAPE, spacing=SPACING, seed=10 + seed))
            else:
                clean = ph.finish(0.5 + 0.15 * ph.speckle_field(SHAPE, seed=10 + seed), background=0.0)
            clean_field = texture_field(clean)
            for i, s in enumerate(levels):
                counts[i] += len(segment_field(clean_field, TextureMaskParams(sensitivity=float(s))).regions)
        negative[name] = (counts, len(seeds))
    numbers["negative"] = {k: (int(v[0].sum()), v[1]) for k, v in negative.items()}
    fig = plt.figure(figsize=PAGE)
    fig.suptitle("Sensitivity: one control, two thresholds")
    grid = fig.add_gridspec(2, 3, left=0.06, right=0.97, top=0.88, bottom=0.14, hspace=0.35, wspace=0.28)
    ax = fig.add_subplot(grid[0, 0])
    image(ax, vol[z], "regions at sensitivity 0, 0.5 and 1", vmax=0.6)
    outline(ax, void[z], TRUTH)
    for s, colour in ((0.0, OTHER), (0.5, FOUND), (1.0, "#34c759")):
        outline(ax, found(segment_field(field, TextureMaskParams(sensitivity=s)))[z], colour)
    ax = fig.add_subplot(grid[0, 1])
    s = np.linspace(0, 1, 50)
    seed, grow = zip(*(thresholds_for(v) for v in s))
    ax.plot(s, grow, color=FOUND, label="grow: edge of a region")
    ax.plot(s, seed, color=OTHER, label="seed: a region must reach below")
    ax.axhline(0.5, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("sensitivity")
    ax.set_ylabel("threshold on the relative texture energy")
    ax.set_title("what the control moves")
    ax.legend(frameon=False)
    ax = fig.add_subplot(grid[0, 2])
    ax.plot(levels, sizes, "o-", color="k", label="found / true volume")
    ax.plot(levels, dices, "s-", color=FOUND, label="Dice")
    ax.axhline(1.0, color="0.6", lw=0.8, ls=":")
    ax.set_xlabel("sensitivity")
    ax.set_ylim(0.6, 1.2)
    ax.set_title("bead void: the region grows, never shrinks")
    ax.legend(frameon=False)
    ax = fig.add_subplot(grid[1, 0])
    for (name, (counts, n)), colour in zip(negative.items(), ("k", FOUND)):
        ax.plot(levels, counts, "o-", color=colour, label=f"{name}, {n} volumes")
    ax.set_xlabel("sensitivity")
    ax.set_ylabel("regions found (sum over the volumes)")
    ax.set_ylim(-0.5, 5)
    ax.set_title("negative control: fully textured volumes")
    ax.legend(frameon=False)
    ax = fig.add_subplot(grid[1, 1:])
    values = field.level.ravel()
    ax.hist(values, bins=120, range=(0, 2), color="0.35")
    for s, colour in ((0.0, OTHER), (0.5, FOUND), (1.0, "#34c759")):
        a, b = thresholds_for(s)
        ax.axvline(a, color=colour, lw=1, ls="--")
        ax.axvline(b, color=colour, lw=1.4)
    ax.set_yscale("log")
    ax.set_xlabel("relative texture level of a block (bead void): 1 = material, 0 = nothing to track")
    ax.set_ylabel("blocks")
    ax.set_title("the material sits near 1, the void near 0; dashed = seed, solid = grow, for sensitivity 0 / 0.5 / 1")
    note(
        fig,
        "At the default 0.5 the grow threshold is half the material's texture energy: energies mix linearly, so a\n"
        "straight boundary between texture and none is put where it is. A convex region is rounded off by about\n"
        "(scale/4)^2 / radius; raising the sensitivity moves the edge outwards. The automatic scale keeps the\n"
        "material's own level above every seed threshold.",
    )
    return fig


def page_size_and_noise(numbers, quick):
    radii = (10, 14, 18, 22, 28, 34, 40) if quick else (8, 10, 12, 14, 16, 18, 20, 22, 25, 28, 31, 34, 37, 40)
    seeds = (0,) if quick else (0, 1, 2)
    rows = {0.5: [], 1.0: []}
    scales = []
    for radius in radii:
        per = {0.5: [], 1.0: []}
        for seed in seeds:
            vol, void = ph.bead_void(SHAPE, radius=radius, spacing=SPACING, seed=seed)
            field = texture_field(vol)
            scales.append(field.scale)
            for s in per:
                r = segment_field(field, TextureMaskParams(sensitivity=s))
                d, mean, _ = score(r, void)
                per[s].append((len(r.regions) > 0, d, mean))
        for s in per:
            a = np.array(per[s], dtype=float)
            errors = a[a[:, 0] > 0, 2]
            rows[s].append((a[:, 0].mean(), a[:, 1].mean(), errors.mean() if errors.size else np.nan))
    scale = float(np.median(scales))
    ratio = 2 * np.array(radii) / scale
    numbers["size"] = (scale, ratio, {s: np.array(v) for s, v in rows.items()})
    noises = (0.01, 0.2, 0.5, 0.8) if quick else (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8)
    noise_rows = {0.5: [], 1.0: []}
    for sigma in noises:
        vol, void = ph.bead_void(SHAPE, radius=RADIUS, spacing=SPACING, noise=sigma)
        field = texture_field(vol)
        for s in noise_rows:
            r = segment_field(field, TextureMaskParams(sensitivity=s))
            noise_rows[s].append((score(r, void)[0], r.regions[0].texture if r.regions else np.nan))
    numbers["noise"] = (noises, {s: np.array(v) for s, v in noise_rows.items()})
    fig, axes = plt.subplots(2, 3, figsize=PAGE)
    fig.suptitle("How small a void, how much noise")
    colours = {0.5: FOUND, 1.0: "#34c759"}
    for s, values in rows.items():
        a = np.array(values)
        axes[0, 0].plot(ratio, a[:, 0], "o-", color=colours[s], label=f"sensitivity {s}")
        axes[0, 1].plot(ratio, a[:, 1], "o-", color=colours[s], label=f"sensitivity {s}")
        axes[0, 2].plot(ratio, a[:, 2] / SPACING, "o-", color=colours[s], label=f"sensitivity {s}")
    for ax, title, ylabel in (
        (axes[0, 0], "found at all", "share of the volumes"),
        (axes[0, 1], "Dice (0 when not found)", "Dice"),
        (axes[0, 2], "mean boundary error where found", "bead spacings"),
    ):
        ax.set_xlabel("void diameter / analysis scale")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.axvline(1.0, color="0.6", lw=0.8, ls=":")
        ax.legend(frameon=False)
    for s, values in noise_rows.items():
        a = np.array(values)
        axes[1, 0].plot(noises, a[:, 0], "o-", color=colours[s], label=f"sensitivity {s}")
        axes[1, 1].plot(noises, a[:, 1], "o-", color=colours[s], label=f"sensitivity {s}")
    axes[1, 0].set_title("Dice against voxel noise (void of radius 38)")
    axes[1, 0].set_xlabel("noise standard deviation / bead peak")
    axes[1, 0].set_ylabel("Dice")
    axes[1, 0].legend(frameon=False)
    axes[1, 1].set_title("texture contrast left in the void")
    axes[1, 1].set_xlabel("noise standard deviation / bead peak")
    axes[1, 1].set_ylabel("texture s.d. at the seed / material")
    for s in (0.5, 1.0):
        axes[1, 1].axhline(np.sqrt(thresholds_for(s)[0]), color=colours[s], lw=0.8, ls="--")
    axes[1, 1].legend(frameon=False)
    vol, void = ph.bead_void(SHAPE, radius=RADIUS, spacing=SPACING, noise=0.5)
    image(axes[1, 2], vol[SHAPE[0] // 2], "noise 0.5 of the bead peak, sensitivity 1", vmax=1.5)
    outline(axes[1, 2], void[SHAPE[0] // 2], TRUTH)
    outline(axes[1, 2], found(texture_candidates(vol, params=TextureMaskParams(sensitivity=1.0)))[SHAPE[0] // 2], "#34c759")
    note(
        fig,
        f"Beads one per {SPACING:g}^3 voxels, analysis scale {scale:.1f} voxels (median of the automatic choice), "
        f"{len(seeds)} volume(s) per radius.\n"
        "A void is found when a whole analysis window fits inside it: from a little over one scale across at the default,\n"
        "about one at sensitivity 1. Dashed lines (bottom centre): the seed thresholds; a void in which noise leaves\n"
        "more texture contrast than that is not found.",
    )
    fig.subplots_adjust(left=0.07, right=0.97, top=0.9, bottom=0.15, hspace=0.38, wspace=0.3)
    return fig


def page_speckle(numbers):
    truth = ph.sphere(SHAPE, CENTRE, RADIUS)
    z = SHAPE[0] // 2
    cases = [
        (f"flat region, grey {g} (speckle 0.5 +/- 0.15)", ph.speckle_with_region(SHAPE, truth, g), truth) for g in (0.1, 0.9, 0.5)
    ]
    pore = 0.5 + 0.03 * ph.speckle_field(SHAPE, seed=0)
    pore[truth] = 0.1
    cases.append(("pore: wall 13 x the texture s.d.", ph.finish(pore, background=0.0, noise=0.003), truth))
    three = (
        ph.sphere(SHAPE, (45, 45, 47), 30) | ph.sphere(SHAPE, (130, 128, 47), 28) | ph.l_shape(SHAPE, (100, 10), 70, 28, (10, 86))
    )
    cases.append(("two spheres and an L, dark", ph.speckle_with_region(SHAPE, three, 0.1), three))
    hollow = ph.sphere(SHAPE, CENTRE, 64) & ~ph.sphere(SHAPE, CENTRE, 26)
    cases.append(("hollow region, same grey: the core stays", ph.speckle_with_region(SHAPE, hollow, 0.5), hollow))
    fig, axes = plt.subplots(2, 3, figsize=PAGE)
    fig.suptitle("Dense speckle: flat regions of any grey value, sharp walls, several regions, no hole filling")
    lines = []
    for ax, (title, vol, target) in zip(axes.ravel(), cases):
        result = texture_candidates(vol)
        d, mean, p95 = score(result, target)
        kinds = ", ".join(r.kind for r in result.regions)
        image(ax, vol[z], f"{title}\nDice {d:.3f}, {len(result.regions)} region(s): {kinds}", vmin=0.0, vmax=1.0)
        outline(ax, target[z], TRUTH)
        outline(ax, found(result)[z], FOUND)
        lines.append(
            f"{title:<46s} Dice {d:.3f}  boundary error mean {mean:.2f} / 95 % {p95:.2f} voxels  scale {result.params.scale:.1f}"
        )
        numbers.setdefault("speckle", []).append((title, d, mean, p95))
    legend(fig, [("true region", TRUTH, "-"), ("texture mask", FOUND, "-")], y=0.115)
    note(fig, "\n".join(lines), size=7.5)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.2, hspace=0.25, wspace=0.08)
    return fig


def page_attenuation_voxels_types(numbers):
    vol, void = ph.bead_void(SHAPE, radius=RADIUS, spacing=SPACING)
    dim = ph.attenuate(vol, 0.3)
    plain = texture_candidates(dim)
    normalised = texture_candidates(dim, params=TextureMaskParams(normalise_slices=True))
    numbers["attenuation"] = (score(plain, void)[0], score(normalised, void)[0])
    y = SHAPE[1] // 2
    fig = plt.figure(figsize=PAGE)
    fig.suptitle("Depth attenuation, anisotropic voxels, grey-value types")
    grid = fig.add_gridspec(2, 3, left=0.05, right=0.97, top=0.88, bottom=0.2, hspace=0.35, wspace=0.22)
    for col, (title, result) in enumerate((("without normalisation", plain), ("with slice normalisation", normalised))):
        ax = fig.add_subplot(grid[0, col])
        image(ax, dim[:, y, :], f"signal falls to 30 % with depth; {title}\nDice {score(result, void)[0]:.3f}", vmax=0.5)
        outline(ax, void[:, y, :], TRUTH)
        outline(ax, found(result)[:, y, :], FOUND)
    ax = fig.add_subplot(grid[0, 2])
    plan = tl._Plan(
        SHAPE, normalised_block := texture_field(dim, normalise_slices=True).block, (1.0, 1.0, 1.0), 3, *tl.grey_range(dim, SHAPE)
    )
    _, var, _ = tl.block_statistics(dim, plan, None, None)
    energy = tl.aggregate(var, normalised.params.scale / 4.0, normalised_block, (1.0, 1.0, 1.0))
    raw = np.array([tl.material_level(energy[k]) for k in range(energy.shape[0])])
    fit = tl.plane_levels(energy)
    depth = (np.arange(raw.size) + 0.5) * normalised_block[2]
    ax.semilogy(depth, raw / raw.max(), "o", color="k", ms=4, label="level of each plane of blocks")
    ax.semilogy(depth, fit / raw.max(), color=FOUND, label="robust quadratic fit (log)")
    ax.semilogy(depth, np.exp(2 * np.log(0.3) * depth / SHAPE[0]), color=TRUTH, ls="--", label="true attenuation squared")
    ax.set_xlabel("z (voxel)")
    ax.set_ylabel("material texture energy, relative")
    ax.set_title("what each slice is divided by")
    ax.legend(frameon=False)

    voxel = (1.0, 1.0, 3.0)
    shape = (40, 176, 176)
    avol, avoid = ph.bead_void(shape, radius=RADIUS, spacing=SPACING, voxel_size=voxel)
    right = texture_candidates(avol, voxel)
    wrong = texture_candidates(avol)
    numbers["aniso"] = (score(right, avoid, voxel), right.params.scale, right.scale_voxels, score(wrong, avoid, voxel)[0])
    ax = fig.add_subplot(grid[1, 0])
    image(ax, avol[:, 88, :], "voxels 1 x 1 x 3: section y = 88\n(drawn with square pixels)", vmax=0.6, aspect=3.0)
    outline(ax, avoid[:, 88, :], TRUTH)
    outline(ax, found(right)[:, 88, :], FOUND)
    outline(ax, found(wrong)[:, 88, :], OTHER, style="--")
    ax = fig.add_subplot(grid[1, 1])
    image(ax, avol[20], "same volume, slice z = 20", vmax=0.6)
    outline(ax, avoid[20], TRUTH)
    outline(ax, found(right)[20], FOUND)
    outline(ax, found(wrong)[20], OTHER, style="--")
    ax = fig.add_subplot(grid[1, 2])
    ax.axis("off")
    base = found(texture_candidates(vol))
    lines = ["same phantom stored as        Dice: void   float32 result"]
    for dtype, gain, offset in (
        (np.uint8, 200.0, 0.0),
        (np.uint16, 4e4, 1e3),
        (np.int16, 2e4, -1.5e4),
        (np.float64, 1e6, -3e5),
        (bool, 0, 0),
    ):
        if dtype is bool:
            stored = vol > 0.3
        else:
            scaled = vol.astype(np.float64) * gain + offset
            if np.dtype(dtype).kind != "f":
                scaled = np.clip(np.rint(scaled), np.iinfo(dtype).min, np.iinfo(dtype).max)
            stored = scaled.astype(dtype)
        r = texture_candidates(stored)
        both = (ph.dice(found(r), void), ph.dice(found(r), base))
        lines.append(f"{np.dtype(dtype).name:<10s} x{gain:<8g}{offset:+9g}   {both[0]:.3f}        {both[1]:.3f}")
    inverted = found(texture_candidates(1.0 - vol))
    lines.append(f"{'inverted contrast':<28s}   {ph.dice(inverted, void):.3f}        {ph.dice(inverted, base):.3f}")
    numbers["types"] = lines
    ax.text(-0.12, 1.0, "\n".join(lines), family="monospace", fontsize=7.4, va="top", transform=ax.transAxes)
    legend(
        fig,
        [
            ("true void", TRUTH, "-"),
            ("texture mask", FOUND, "-"),
            ("anisotropic volume read with voxel size 1 x 1 x 1", OTHER, "--"),
        ],
        y=0.105,
    )
    (da, ma, pa), scale, scale_vox, dwrong = numbers["aniso"]
    note(
        fig,
        "Attenuation: without normalisation the dim half of the volume is below the material's level and is taken for a void "
        f"(Dice {numbers['attenuation'][0]:.2f});\n"
        f"the result carries the note 'uneven_texture'. With it, Dice {numbers['attenuation'][1]:.3f}. "
        "Off by default: a CT scan has no such trend, and a slab-like void must not be normalised away.\n"
        f"Anisotropic voxels: scale {scale:.1f} physical = {scale_vox[0]:.1f} x {scale_vox[1]:.1f} x {scale_vox[2]:.1f} voxels; "
        f"Dice {da:.3f}, boundary error {ma:.2f} (physical). Read as cubic voxels: Dice {dwrong:.3f}.",
        size=7.6,
    )
    return fig


def _measure(volume, voxel=(1.0, 1.0, 1.0)):
    tracemalloc.start()
    t0 = time.perf_counter()
    field = texture_field(volume, voxel)
    t1 = time.perf_counter()
    result = segment_field(field)
    t2 = time.perf_counter()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    t3 = time.perf_counter()
    segment_field(field, TextureMaskParams(sensitivity=0.8))
    again = time.perf_counter() - t3
    return t1 - t0, t2 - t1, again, peak, result, field


def page_performance(numbers, quick):
    sizes = [(48, 96, 96), (96, 176, 176), (128, 256, 256)]
    if not quick:
        sizes += [(192, 384, 384), (256, 512, 512)]
    rows = []
    for shape in sizes:
        centre = tuple((s - 1) / 2 for s in shape[::-1])
        vol, _ = ph.bead_void(shape, radius=min(shape) * 0.4, spacing=SPACING, centre=centre)
        t_field, t_seg, t_again, peak, result, field = _measure(vol)
        rows.append((shape, "float32", vol.nbytes, t_field, t_seg, t_again, peak, result.labels.nbytes, field.level.size))
        del vol
    if not quick:
        shape, voxel = (100, 1024, 1024), (1.2, 1.2, 5.0)
        void = ph.sphere(shape, (614.0, 614.0, 250.0), 250.0, voxel)
        vol = ph.finish(ph.bead_field(shape, spacing=14.0, radius=1.4, empty=void, voxel_size=voxel))
        vol16 = np.clip(vol * 20000 + 500, 0, 65535).astype(np.uint16)
        del vol
        t_field, t_seg, t_again, peak, result, field = _measure(vol16, voxel)
        d, mean, p95 = score(result, void, voxel)
        numbers["confocal"] = (d, mean, p95, field.scale, field.block, t_field + t_seg, peak)
        rows.append((shape, "uint16", vol16.nbytes, t_field, t_seg, t_again, peak, result.labels.nbytes, field.level.size))
        del vol16
    numbers["performance"] = rows
    voxels = np.array([np.prod(r[0]) for r in rows], dtype=float)
    fig = plt.figure(figsize=PAGE)
    grid = fig.add_gridspec(2, 2, left=0.08, right=0.97, top=0.9, bottom=0.05, hspace=0.3, wspace=0.22, height_ratios=(1.25, 1.0))
    axes = [fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), fig.add_subplot(grid[1, :])]
    fig.suptitle("Run time and peak memory against the size of the volume")
    axes[0].loglog(voxels, [r[3] + r[4] for r in rows], "o-", color="k", label="first run (texture + regions)")
    axes[0].loglog(voxels, [r[5] for r in rows], "s-", color=FOUND, label="another sensitivity, same field")
    axes[0].set_xlabel("voxels")
    axes[0].set_ylabel("seconds")
    axes[0].set_title("time")
    axes[0].legend(frameon=False)
    axes[1].loglog(voxels, [r[6] / 1e6 for r in rows], "o-", color="k", label="peak allocated (labels included)")
    axes[1].loglog(voxels, [r[7] / 1e6 for r in rows], "s--", color=FOUND, label="label volume (uint8)")
    axes[1].loglog(voxels, [r[2] / 1e6 for r in rows], "^:", color="0.5", label="the volume itself")
    axes[1].set_xlabel("voxels")
    axes[1].set_ylabel("MB")
    axes[1].set_title("memory")
    axes[1].legend(frameon=False)
    axes[2].axis("off")
    lines = ["shape (z, y, x)      dtype     first run   another sensitivity   peak MB   label volume MB    blocks"]
    for shape, dtype, _, t_field, t_seg, t_again, peak, label_bytes, blocks in rows:
        first, peak_mb, label_mb = t_field + t_seg, peak / 1e6, label_bytes / 1e6
        lines.append(
            f"{str(shape):<19s} {dtype:<8s} {first:8.2f} s {t_again:18.2f} s {peak_mb:9.0f} {label_mb:17.0f} {blocks:>9d}"
        )
    rate = voxels[-1] / (rows[-1][3] + rows[-1][4])
    cap = tl.MAX_COARSE_VOXELS / 1e6
    lines += [
        "",
        f"Throughput of the largest volume: {rate / 1e6:.0f} million voxels / s (slab workers on up to 8 threads).",
        "Peak memory is what the computation allocates, the label volume included, on top of the volume itself.",
        "",
        f"Not measured, from the design: 2000^3 voxels (8e9) at that rate take about {8e9 / rate / 60:.0f} min. The slab",
        f"workers use at most {tl.WORK_BYTES / 1e9:.1f} GB together, the block grid is capped at {cap:.0f} million blocks",
        "(five float32 fields, about 0.5 GB), and the uint8 label volume is 8 GB. No float copy of the volume is made",
        "at any size.",
    ]
    axes[2].text(0.0, 0.95, "\n".join(lines), family="monospace", fontsize=7.8, va="top", transform=axes[2].transAxes)
    return fig


def page_limits(numbers):
    z = SHAPE[0] // 2
    fig, axes = plt.subplots(2, 3, figsize=PAGE)
    fig.suptitle("Limits and failures")
    lines = []

    def case(ax, title, vol, truth, params=None, section=None):
        result = texture_candidates(vol, params=params)
        d = ph.dice(found(result), truth)
        cut = (slice(None), section, slice(None)) if section is not None else (z,)
        image(ax, vol[cut], f"{title}\n{len(result.regions)} region(s), Dice {d:.2f}", vmax=float(np.percentile(vol, 99.9)))
        outline(ax, truth[cut], TRUTH)
        suggested = np.isin(result.labels, [r.label for r in result.regions if r.suggested])
        outline(ax, suggested[cut], FOUND)
        outline(ax, (found(result) & ~suggested)[cut], OTHER)
        notes = ", ".join(result.notes) or "-"
        lines.append(f"{title.splitlines()[0]:<52s} regions {len(result.regions):>2d}  Dice {d:.2f}  notes {notes}")
        return result

    small = ph.sphere(SHAPE, (40, 40, 47), 12) | ph.sphere(SHAPE, (120, 110, 47), 30)
    case(
        axes[0, 0],
        "a void below one scale across is missed",
        ph.finish(ph.bead_field(SHAPE, spacing=SPACING, empty=small)),
        small,
    )

    rng = np.random.default_rng(5)
    patch = ph.sphere(SHAPE, CENTRE, 40)
    beads = ph.bead_field(SHAPE, spacing=SPACING, seed=7, empty=patch)
    thin = ph.bead_field(SHAPE, spacing=SPACING * (1 / 0.2) ** (1 / 3), seed=8, empty=~patch)
    case(
        axes[0, 1],
        "a patch with a fifth of the beads\nis taken for a void",
        ph.finish(beads + thin),
        patch,
    )

    wall = ph.box(SHAPE, (40, 20, 0), (80, 156, 96)) | ph.box(SHAPE, (92, 20, 0), (140, 156, 96))
    case(
        axes[0, 2],
        "two voids 12 voxels apart join into one region\n(the wall between them is thinner than the scale)",
        ph.finish(ph.bead_field(SHAPE, spacing=SPACING, seed=3, empty=wall)),
        wall,
    )

    vol, void = ph.bead_void(SHAPE, radius=RADIUS, spacing=SPACING)
    case(
        axes[1, 0],
        "a scale forced below the bead statistics\n(12 voxels; automatic: about 29)",
        vol,
        void,
        TextureMaskParams(scale=12.0),
    )

    hot = vol.copy()
    inside = np.argwhere(void)
    picks = inside[rng.choice(len(inside), size=int(void.sum() / SPACING**3), replace=False)]
    hot[picks[:, 0], picks[:, 1], picks[:, 2]] += 1.0
    case(
        axes[1, 1],
        "no failure: single hot voxels in the void, as many\nand as bright as the beads, are not taken for beads",
        hot,
        void,
    )

    sparse, sparse_void = ph.bead_void(SHAPE, radius=RADIUS, spacing=11.0)
    case(axes[1, 2], "beads 11 voxels apart: the scale passes the void\n(void 76 across)", sparse, sparse_void)
    numbers["limits"] = lines
    legend(fig, [("true region", TRUTH, "-"), ("found and suggested", FOUND, "-"), ("found, not suggested", OTHER, "-")], y=0.125)
    note(fig, "\n".join(lines), size=7.4)
    fig.subplots_adjust(left=0.03, right=0.97, top=0.88, bottom=0.22, hspace=0.3, wspace=0.08)
    return fig


def page_summary(numbers, elapsed):
    fig = plt.figure(figsize=PAGE)
    fig.suptitle(f"Texture mask: candidate regions without texture  (pyALDVC {__version__})")
    seed, grow = thresholds_for(0.5)
    dice, mean, p95, scale, spread, block = numbers["bead"]
    scale_size, ratio, size_rows = numbers["size"]
    first_found = next((r for r, row in zip(ratio, size_rows[0.5]) if row[0] >= 0.99), float("nan"))
    speckle = numbers["speckle"]
    negative = ", ".join(f"{k}: {v[0]} region(s) in {v[1]} volumes" for k, v in numbers["negative"].items())
    measured = [
        (
            "bead void, radius 38, beads 1 per 5^3",
            f"Dice {dice:.3f}, boundary error {mean:.2f} voxels mean, {p95:.2f} at 95 %; scale {scale:.1f}",
        ),
        (
            "shipped Otsu mask, same volume",
            f"keeps {100 * numbers['otsu'][1]:.1f} % of the material; Dice of the rest against the void {numbers['otsu'][0]:.2f}",
        ),
        ("negative control, all sensitivities", negative),
        (
            "smallest void always found (default)",
            f"{first_found:.2f} scales across (scale {scale_size:.1f} voxels = {scale_size / SPACING:.1f} bead spacings)",
        ),
        (
            "dense speckle, flat regions",
            "Dice " + ", ".join(f"{d:.3f}" for _, d, _, _ in speckle[:3]) + " (dark, bright, same grey)",
        ),
        ("pore, wall 13 x the texture s.d.", f"Dice {speckle[3][1]:.3f}, boundary error {speckle[3][2]:.2f} voxels"),
        (
            "depth attenuation to 30 %",
            f"Dice {numbers['attenuation'][0]:.2f} plain, {numbers['attenuation'][1]:.3f} with slice normalisation",
        ),
        ("voxels 1 x 1 x 3", f"Dice {numbers['aniso'][0][0]:.3f}"),
    ]
    if "confocal" in numbers:
        d, m, p, s, b, t, peak = numbers["confocal"]
        measured.append(
            (
                "100 x 1024 x 1024 uint16, 1.2 x 1.2 x 5",
                f"Dice {d:.3f}, boundary {m:.1f} (physical), scale {s:.0f}, blocks {b}; {t:.1f} s, {peak / 1e6:.0f} MB peak",
            )
        )
    pad = " " * 19
    seeds = f"{tm.SEED_RANGE[0]:.2f}..{tm.SEED_RANGE[1]:.2f}"
    grows = f"{tm.GROW_RANGE[0]:.2f}..{tm.GROW_RANGE[1]:.2f}"
    lines = [
        "WHAT IT DOES",
        "  texture_candidates(volume, voxel_size, params) -> label volume + one Region per candidate. The caller",
        "  chooses which to leave out; result.mask() takes the suggested ones. Every region above the size floor",
        "  is kept, none is filled.",
        "",
        "HOW",
        "  1 feature size   correlation length per axis (al_dvc.texture, voxel noise taken out) on up to",
        f"{pad}{tl.PROBE_PICKS} windows of {tl.PROBE_WINDOW}^3, each reduced to its textured phase: a wall between two",
        f"{pad}grey levels is no feature",
        f"  2 block energy   smooth by {tl.PREFILTER_PER_FEATURE} features (<= {tl.PREFILTER_MAX} voxels); variance in blocks",
        f"{pad}of {tl.BLOCK_PER_FEATURE:g} features; blocks cut by a wall are left out (a step explains more",
        f"{pad}than {tl.WALL_SHARE:g} of the variance and exceeds the material's level); energies are",
        f"{pad}capped at {tl.ENERGY_CAP:g} x the material's level",
        "  3 analysis scale Gaussian average, scale = 4 sigma; automatic: the smallest scale at which the",
        f"{pad}material's level is even to {tl.SPREAD_TARGET:g}",
        "  4 relative level energy / level of the textured material (optionally per slice: robust",
        f"{pad}log-quadratic fit along z)",
        "  5 regions        components below the grow threshold that reach below the seed threshold; size",
        f"{pad}floor = a sphere {tm.FLOOR_DIAMETER:g} scales across; a region inside a sharp grey-value",
        f"{pad}wall ({tm.STEP_SIGMAS:g} s.d. contrast, wall blocks along it) is taken to that wall",
        "  6 voxels         level / grey value interpolated to the voxels around each region, thresholded there",
        f"  sensitivity 0..1 seed {seeds}, grow {grows} of the",
        f"{pad}material's energy; default 0.5 -> {seed:.2f} / {grow:.2f}",
        "",
        "MEASURED (this report)",
        *(f"  {name:<41s} {value}" for name, value in measured),
        "",
        "LIMITS (page 8)",
        "  A void is found from about one analysis scale across; for sparse beads the scale is about five bead spacings",
        "  and the wall is known to about a third of a spacing. Voids closer together than the scale join. A patch with",
        "  a fifth of the texture is taken for a void. Depth attenuation needs normalise_slices. Voxel noise is tolerated",
        "  up to about half the bead peak (more at higher sensitivity). Not covered: occlusion shadows, dead slices,",
        "  in-plane shading. Real data: none yet (the collagen scan is awaited).",
        "",
        f"Generated by scripts/make_texture_mask_report.py in {elapsed:.0f} s. Synthetic phantoms, fixed seeds.",
    ]
    fig.text(0.04, 0.93, "\n".join(lines), family="monospace", fontsize=7.6, va="top")
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "reports" / "texture_mask.pdf"))
    ap.add_argument("--quick", action="store_true", help="fewer volumes per curve, no large volumes")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    numbers: dict = {}
    pages = []
    fig, bead = page_bead_void(numbers)
    pages.append(fig)
    pages.append(page_sensitivity(numbers, bead, args.quick))
    del bead
    pages.append(page_size_and_noise(numbers, args.quick))
    pages.append(page_speckle(numbers))
    pages.append(page_attenuation_voxels_types(numbers))
    pages.append(page_performance(numbers, args.quick))
    pages.append(page_limits(numbers))
    pages.insert(0, page_summary(numbers, time.perf_counter() - t0))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out) as pdf:
        for fig in pages:
            pdf.savefig(fig)
            plt.close(fig)
    print(f"wrote {out} ({len(pages)} pages, {time.perf_counter() - t0:.0f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
