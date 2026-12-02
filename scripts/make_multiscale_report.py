#!/usr/bin/env python
"""Report on the search below the scale (``al_dvc.mask.multiscale``). Writes ``reports/multiscale_mask.pdf``.

    python scripts/make_multiscale_report.py [--out reports/multiscale_mask.pdf] [--bench DIR] [--quick]

Pages
    1. What it does, how, and the numbers measured on the following pages.
    2. Small pores in a coarse speckle: the automatic scale averages them away; the ladder finds them.
    3. The reference q(s) along the ladder, per volume: which scales are used and why.
    4. Real volumes (the benchmark, when ``--bench`` or ``PYALDVC_MASK_BENCH`` names it): one scale against
       the ladder, scored against the truth; outlines where the ladder changes the result.
    5. Sensitivity: what cautious, default and thorough find, per volume.
    6. Run time and memory up to 100 x 1024 x 1024, a first search and a new sensitivity.
    7. Limits.

The benchmark folder holds one folder per case with ``volume.tif``, ``truth_mask.tif`` (1 material,
0 leave out, 2 not scored) and ``case.json`` (``voxel_size_xyz``). Without it the real-volume pages say
so. Phantoms are synthetic and seeded. Reports are generated, never hand-edited.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402
from scipy import ndimage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from al_dvc import __version__  # noqa: E402
from al_dvc.mask import TextureMaskParams, segment_field, texture_candidates, texture_field  # noqa: E402
from al_dvc.mask import multiscale as ms  # noqa: E402
from al_dvc.mask import phantoms as ph  # noqa: E402

TRUTH = "#ff9f0a"
FOUND = "#00c2ff"
SINGLE = "#ff3b30"
PAGE = (11.0, 8.5)
CONFOCAL_HINTS = ("confocal", "fluorescence", "light-sheet", "shg")  # case.json modality: slices evened out
SENSITIVITIES = (0.0, 0.5, 1.0)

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


# ----------------------------------------------------------------------------- helpers
def outline(ax, mask2d, colour, width=1.2):
    if mask2d.any() and not mask2d.all():
        ax.contour(mask2d.astype(float), levels=[0.5], colors=[colour], linewidths=width)


def image(ax, img, title):
    lo, hi = np.percentile(img, [1, 99])
    ax.imshow(img, cmap="gray", vmin=lo, vmax=hi, origin="lower", interpolation="nearest", aspect="auto")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])


def legend(fig, entries, y=0.06):
    handles = [plt.Line2D([], [], color=c, lw=2) for c, _ in entries]
    fig.legend(handles, [t for _, t in entries], loc="lower center", ncol=len(entries), frameon=False, bbox_to_anchor=(0.5, y))


def left_out(result) -> np.ndarray:
    return ~result.mask()


def score(truth: np.ndarray, leave: np.ndarray) -> dict:
    """Voxel Dice on the scored voxels, the share of each truth object found, false regions, false voxels."""
    scored = truth != 2
    t0, t1 = (truth == 0) & scored, (truth == 1) & scored
    tp, fn, fp = int((t0 & leave).sum()), int((t0 & ~leave).sum()), int((t1 & leave).sum())
    labels, n = ndimage.label(truth == 0)
    shares = [float(leave[labels == k].mean()) for k in range(1, n + 1)] if n <= 50 else []
    return {
        "dice": 2 * tp / max(1, 2 * tp + fp + fn) if t0.any() else None,
        "objects": shares,
        "found": sum(s >= 0.5 for s in shares),
        "fp_percent": 100.0 * fp / max(1, int(t1.sum())),
    }


def false_regions(result, truth) -> int:
    return sum(1 for r in result.regions if r.suggested and not (truth[result.labels == r.label] == 0).any())


def bench_cases(bench: Path | None) -> list[Path]:
    if bench is None or not bench.is_dir():
        return []
    return sorted(p for p in bench.iterdir() if (p / "case.json").exists() and (p / "volume.tif").exists())


def load_case(d: Path):
    import tifffile

    meta = json.loads((d / "case.json").read_text(encoding="utf-8"))
    vol = tifffile.imread(d / "volume.tif")
    truth = tifffile.imread(d / "truth_mask.tif")
    vs = tuple(float(v) for v in meta.get("voxel_size_xyz", (1.0, 1.0, 1.0)))
    modality = str(meta.get("modality", "")).lower()
    normalise = any(h in modality for h in CONFOCAL_HINTS)
    return vol, truth, vs, normalise


def _timed(fn):
    tracemalloc.start()
    t0 = time.perf_counter()
    out = fn()
    dt = time.perf_counter() - t0
    peak = tracemalloc.get_traced_memory()[1] / 1e6
    tracemalloc.stop()
    return out, dt, peak


# ----------------------------------------------------------------------------- pages
def page_pores(numbers):
    vol, truth = ph.coarse_speckle_with_pores()
    single = texture_candidates(vol, params=TextureMaskParams(multiscale=False))
    field = texture_field(vol, fine=True)
    multi = segment_field(field)
    measured = ms.measure_ladder(field.fine, field.scale)
    labels, n = ndimage.label(truth)
    s_multi, s_single = (
        score(np.where(truth, 0, 1).astype(np.uint8), left_out(multi)),
        score(np.where(truth, 0, 1).astype(np.uint8), left_out(single)),
    )
    numbers["pores"] = (field.scale, s_single, s_multi, multi.scales)
    fig = plt.figure(figsize=PAGE)
    fig.suptitle("Small pores in a coarse speckle: one scale averages them away, the ladder finds them")
    grid = fig.add_gridspec(2, 3, left=0.05, right=0.98, top=0.88, bottom=0.14, hspace=0.32, wspace=0.18)
    for k in range(1, n + 1):
        z, y, x = (int(round(c)) for c in ndimage.center_of_mass(labels == k))
        r = int(round((3 * np.count_nonzero(labels == k) / (4 * np.pi)) ** (1 / 3)))
        ax = fig.add_subplot(grid[0, k - 1])
        image(ax, vol[z], f"pore {k}: radius {r} voxels, xy z={z}")
        outline(ax, truth[z], TRUTH, 1.6)
        outline(ax, left_out(single)[z], SINGLE)
        outline(ax, left_out(multi)[z], FOUND)
        ax.set_xlim(x - 40, x + 40)
        ax.set_ylim(y - 40, y + 40)
    ax = fig.add_subplot(grid[0, 2])
    scales = list(measured.scales)
    q = [measured.reference.get(s, np.nan) for s in scales]
    ax.plot(scales, q, "o-", color="#6366f1", label="reference q(s) of the material")
    for k in range(1, n + 1):
        lows = []
        for s in scales:
            lev = ms.level_at(field.fine, s)
            centres = [
                np.minimum(np.arange(m) * b + b // 2, size - 1)
                for m, b, size in zip(lev.shape, field.fine.block[::-1], vol.shape)
            ]
            inside = (labels == k)[np.ix_(*centres)]
            lows.append(float(lev[inside].min()) if inside.any() else np.nan)
        ax.plot(scales, lows, "s--", label=f"lowest level in pore {k}")
    ax.axhline(ms.Q_FLOOR, color="0.5", lw=0.8, ls=":")
    ax.text(scales[0], ms.Q_FLOOR + 0.02, "Q_FLOOR: a scale below it is not used", fontsize=7, color="0.4")
    ax.axvline(field.scale, color=SINGLE, lw=0.8)
    ax.text(field.scale, 0.02, " automatic scale", color=SINGLE, fontsize=7, rotation=90, va="bottom")
    ax.set_xscale("log")
    ax.set_xlabel("scale (voxels)")
    ax.set_ylabel("relative texture level")
    ax.legend(fontsize=6.5, loc="upper left")
    ax.set_title("the ladder")
    ax = fig.add_subplot(grid[1, :])
    ax.axis("off")
    across = [int(2 * (3 * np.count_nonzero(labels == k) / (4 * np.pi)) ** (1 / 3)) for k in range(1, n + 1)]
    lines = [
        f"automatic scale {field.scale:.0f} voxels (even material); pores {', '.join(map(str, across))} voxels across",
        f"one scale:        pores found {s_single['found']}/{n}, Dice {s_single['dice']:.3f}",
        f"with the ladder:  pores found {s_multi['found']}/{n}, Dice {s_multi['dice']:.3f}, share of each pore "
        f"{', '.join(f'{v:.2f}' for v in s_multi['objects'])}, false voxels {s_multi['fp_percent']:.3f} % of the material",
        f"scales used: {', '.join(f'{s:.0f}' for s in multi.scales)} voxels",
        "",
        "Each pore is found at the smallest usable scale at which a window fits inside it; its outline is drawn at about a",
        "third of that scale. At the automatic scale the lowest level inside a pore (dashed) is near the material's own.",
    ]
    ax.text(0.0, 1.0, "\n".join(lines), family="monospace", fontsize=8, va="top")
    legend(fig, [(TRUTH, "truth"), (SINGLE, "one scale"), (FOUND, "with the ladder")], y=0.02)
    return fig


def page_reference(numbers, cases):
    fig, ax = plt.subplots(figsize=PAGE)
    fig.subplots_adjust(left=0.08, right=0.72, top=0.9, bottom=0.1)
    fig.suptitle("The reference q(s): 1 % quantile of the material's level at each scale of the ladder")
    rows = []

    def entries():
        yield "phantom: coarse speckle", ph.coarse_speckle_with_pores()[0], (1.0, 1.0, 1.0), False
        for d in cases:
            v, _truth, vs, normalise = load_case(d)
            yield d.name, v, vs, normalise

    for name, v, vs, normalise in entries():
        field = texture_field(v, vs, normalise_slices=normalise, fine=True)
        measured = ms.measure_ladder(field.fine, field.scale)
        voxel = min(vs)
        xs = [s / voxel for s in measured.scales]
        ys = [measured.reference.get(s, np.nan) for s in measured.scales]
        line = ax.plot(xs, ys, "o-", label=name)[0]
        used = [s / voxel for s in measured.used()]
        ax.plot(used, [measured.reference[s] for s in measured.used()], "o", color=line.get_color(), ms=8, mfc="none")
        rows.append((name, field.scale / voxel, [f"{s:.0f}" for s in used]))
        del field, v
    ax.axhline(ms.Q_FLOOR, color="0.4", lw=1, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("scale (voxels of the smallest edge)")
    ax.set_ylabel("q(s)")
    ax.legend(fontsize=7, loc="lower right")
    text = ["used scales (ringed), voxels", ""]
    for name, top, used in rows:
        text.append(f"{name}")
        text.append(f"  automatic {top:.0f}; used {', '.join(used) if used else 'none'}")
    text += [
        "",
        "At small scales the gaps between the features of",
        "the material itself reach low levels (sparse beads,",
        "fibres): q(s) is low there, and those scales are",
        "skipped. A void is a region only where it is",
        "clearly below the material at the same scale.",
    ]
    fig.text(0.74, 0.9, "\n".join(text), family="monospace", fontsize=7, va="top")
    numbers["reference"] = rows
    return fig


def page_bench(numbers, cases):
    if not cases:
        fig = plt.figure(figsize=PAGE)
        fig.suptitle("Real volumes")
        fig.text(0.06, 0.8, "No benchmark folder given (--bench or PYALDVC_MASK_BENCH): these pages are empty.", fontsize=10)
        numbers["bench"] = []
        return [fig]
    rows, shown = [], []
    for d in cases:
        vol, truth, vs, normalise = load_case(d)
        res = {}
        for multiscale in (False, True):
            params = TextureMaskParams(normalise_slices=normalise, multiscale=multiscale)
            result, dt, peak = _timed(lambda p=params, v=vol: texture_candidates(v, vs, p))
            res[multiscale] = (result, score(truth, left_out(result)), false_regions(result, truth), dt, peak)
        rows.append((d.name, vol.shape, res[False][1:], res[True][1:], res[True][0].scales, min(vs)))
        if res[True][1]["dice"] is not None and (res[True][1]["found"] > res[False][1]["found"]):
            shown.append((d.name, vol, truth, left_out(res[False][0]), left_out(res[True][0])))
        del vol
    numbers["bench"] = rows
    fig = plt.figure(figsize=PAGE)
    fig.suptitle("Real volumes: one scale against the ladder (default settings; confocal slices evened out)")
    lines = [
        "case                 shape (z, y, x)        one scale                         with the ladder",
        "                                            Dice   found  false  fp %   s      Dice   found  false  fp %    s    MB",
    ]
    for name, shape, one, two, scales, _ in rows:

        def cell(r):
            s, nf, dt, _peak = r
            dice = "  -  " if s["dice"] is None else f"{s['dice']:.3f}"
            return f"{dice}  {s['found']}/{len(s['objects'])}    {nf:3d}  {s['fp_percent']:5.3f} {dt:5.1f}"

        lines.append(f"{name:20s} {str(shape):22s} {cell(one)}   {cell(two)} {two[3]:5.0f}")
    lines += [
        "",
        "found: truth objects with at least half their voxels left out. false: suggested regions with no voxel to",
        "leave out. fp %: material voxels left out, in % of the material. MB: peak memory the search allocated",
        "(tracemalloc), on top of the volume. Voxels within 2 of a truth boundary, and undecided parts, are not scored.",
    ]
    fig.text(0.03, 0.9, "\n".join(lines), family="monospace", fontsize=7.4, va="top")
    figs = [fig]
    for name, vol, truth, one, two in shown:
        f = plt.figure(figsize=PAGE)
        f.suptitle(f"{name}: what the ladder adds")
        labels, n = ndimage.label(truth == 0)
        sizes = ndimage.sum(np.ones_like(labels), labels, index=np.arange(1, n + 1))
        k = int(np.argmax(sizes)) + 1
        z, y, x = (int(round(c)) for c in ndimage.center_of_mass(labels == k))
        views = [
            (vol[z], truth[z], one[z], two[z], f"xy z={z}"),
            (vol[:, y, :], truth[:, y, :], one[:, y, :], two[:, y, :], f"xz y={y}"),
            (vol[:, :, x], truth[:, :, x], one[:, :, x], two[:, :, x], f"yz x={x}"),
        ]
        for i, (img, t, a, b, title) in enumerate(views):
            ax = f.add_axes([0.03 + i * 0.325, 0.15, 0.3, 0.7])
            image(ax, img, title)
            outline(ax, t == 0, TRUTH, 1.6)
            outline(ax, a, SINGLE)
            outline(ax, b, FOUND)
        legend(f, [(TRUTH, "truth (leave out)"), (SINGLE, "one scale"), (FOUND, "with the ladder")])
        figs.append(f)
        del vol
    return figs


def page_sensitivity(numbers, cases):
    def entries():
        yield ("phantom: coarse speckle", *ph.coarse_speckle_with_pores(), (1.0, 1.0, 1.0), False)
        for d in cases:
            yield (d.name, *load_case(d))

    rows = []
    for name, vol, truth, vs, normalise in entries():
        if truth.dtype == bool:
            truth = np.where(truth, 0, 1).astype(np.uint8)
        field = texture_field(vol, vs, normalise_slices=normalise, fine=True)
        row = []
        for s in SENSITIVITIES:
            r = segment_field(field, TextureMaskParams(sensitivity=s, normalise_slices=normalise))
            sc = score(truth, left_out(r))
            row.append((sc, false_regions(r, truth)))
        rows.append((name, row))
        del field, vol
    numbers["sensitivity"] = rows
    fig = plt.figure(figsize=PAGE)
    fig.suptitle("Sensitivity: cautious (0), default (0.5), thorough (1)")
    lines = ["case                     " + "".join(f"{f'sensitivity {s:.1f}':30s}" for s in SENSITIVITIES)]
    lines.append("                         " + "found  false  Dice   fp %       " * len(SENSITIVITIES))
    for name, row in rows:
        cells = []
        for sc, nf in row:
            dice = "  -  " if sc["dice"] is None else f"{sc['dice']:.3f}"
            cells.append(f"{sc['found']}/{len(sc['objects']):<3d}  {nf:3d}   {dice}  {sc['fp_percent']:6.3f}    ")
        lines.append(f"{name:24s} " + "".join(cells))
    lines += [
        "",
        f"The seed threshold below the scale is KAPPA x q(s), KAPPA from {ms.KAPPA_RANGE[0]} (cautious) to "
        f"{ms.KAPPA_RANGE[1]} (thorough);",
        "the grow threshold and the search at the scale follow the sensitivity as before.",
    ]
    fig.text(0.03, 0.9, "\n".join(lines), family="monospace", fontsize=7.6, va="top")
    return fig


def page_performance(numbers, quick):
    sizes = [(64, 128, 128), (96, 256, 256), (100, 512, 512)] + ([] if quick else [(100, 1024, 1024)])
    rows = []
    for shape in sizes:
        r = shape[1] * 0.08
        pores = (
            ((shape[2] * 0.3, shape[1] * 0.4, shape[0] * 0.5), r),
            ((shape[2] * 0.7, shape[1] * 0.6, shape[0] * 0.5), 0.75 * r),
        )
        vol, _ = ph.coarse_speckle_with_pores(shape, pores=pores)
        vol = (np.clip(vol, 0, 1) * 4000).astype(np.uint16)
        _, t_one, m_one = _timed(lambda v=vol: texture_candidates(v, params=TextureMaskParams(multiscale=False)))
        field, t_field, m_field = _timed(lambda v=vol: texture_field(v, fine=True))
        _, t_first, m_first = _timed(lambda f=field: segment_field(f, TextureMaskParams()))
        _, t_again, m_again = _timed(lambda f=field: segment_field(f, TextureMaskParams(sensitivity=0.7)))
        cache = sum(sum(v.nbytes for v in m.levels.values()) for m in field.fine.cache.values()) / 1e6
        rows.append(
            (shape, t_one, m_one, t_field, m_field, t_first, m_first, t_again, m_again, cache, field.fine.block_energy.size)
        )
        del vol, field
    numbers["performance"] = rows
    fig, axes = plt.subplots(1, 2, figsize=PAGE, gridspec_kw={"width_ratios": [1, 1.8]})
    fig.subplots_adjust(left=0.07, right=0.99, wspace=0.12)
    fig.suptitle("Run time and memory (coarse speckle with two pores, uint16)")
    ax = axes[0]
    voxels = [np.prod(r[0]) for r in rows]
    ax.plot(voxels, [r[1] for r in rows], "o-", color=SINGLE, label="one scale, whole search")
    ax.plot(voxels, [r[3] + r[5] for r in rows], "o-", color=FOUND, label="with the ladder, first search")
    ax.plot(voxels, [r[7] for r in rows], "o--", color="#6366f1", label="new sensitivity (ladder kept)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("voxels")
    ax.set_ylabel("seconds")
    ax.legend(fontsize=7)
    axes[1].axis("off")
    lines = [
        "shape (z, y, x)       one scale       fields (2 passes)   regions (first)    new sensitivity   ladder kept",
        "                      s      MB       s      MB           s      MB          s      MB",
    ]
    for shape, t1, m1, tf, mf, tg, mg, ta, ma, cache, blocks in rows:
        lines.append(
            f"{str(shape):20s} {t1:5.1f} {m1:6.0f}   {tf:5.1f} {mf:6.0f}       {tg:5.1f} {mg:6.0f}      {ta:5.1f} {ma:6.0f}   "
            f"{cache:5.0f} MB ({blocks / 1e6:.1f} M blocks)"
        )
    lines += [
        "",
        "MB: peak memory the step allocates (tracemalloc), on top of the volume. The fine grid is held below",
        f"{8} M blocks; the levels of the scales used are kept as float16 on the fine field, so a new sensitivity",
        "only cuts again. Gaussian windows wider than three blocks run on an averaged-down grid (max error 0.1 %",
        "against the direct filter, see tests/test_multiscale.py), all of them on up to 8 threads.",
        "Everything runs on the finder's worker thread; the window stays responsive.",
    ]
    axes[1].text(0.0, 0.95, "\n".join(lines), family="monospace", fontsize=6.8, va="top")
    return fig


def page_limits(numbers):
    fig = plt.figure(figsize=PAGE)
    fig.suptitle("Limits")
    text = [
        "* A thin crack is not found at any scale: a window that fits inside it is narrower than the texture's own",
        "  features, where the material is not reliably textured either. Draw cracks with the shape tools.",
        "* A region is found at a scale only if a window of that scale fits (nearly) inside it: about 1.25 scales",
        "  across. The smallest usable scale depends on the texture (sparse beads: several bead spacings).",
        "* Featureless parts of a sample holder or of the space around the sample are found as such; parts with",
        "  ring artefacts or noise of their own may not be. The 'sample against its background' method covers them.",
        "* An outline is drawn at about a third of the scale that found the region, so it is as sharp as that",
        "  scale allows; it may follow a fibre-free gap a little way into the material next to a void.",
        "* The reference is the 1 % quantile of the material at each scale; a volume that is mostly void (less than",
        "  1000 blocks of material far from it) gives no reference at that scale, and the scale is skipped.",
        "* Settings saved before this existed replay without it, as they were made; a size typed in searches that",
        "  size alone.",
    ]
    fig.text(0.06, 0.88, "\n".join(text), fontsize=9.5, va="top")
    return fig


def page_summary(numbers, elapsed):
    top, one, two, scales = numbers["pores"]
    big = numbers["performance"][-1]
    fig = plt.figure(figsize=PAGE)
    fig.suptitle(f"The search below the scale  (pyALDVC {__version__})")
    lines = [
        "WHAT IT DOES",
        "  The automatic scale is the one at which the material's texture is even; a void much smaller than it is",
        "  averaged away there. The search now also looks at a ladder of smaller scales (x1.4), on a second",
        "  measurement of finer blocks, and keeps what is clearly below the material at that same scale.",
        "",
        "HOW (al_dvc.mask.multiscale)",
        "  1 reference   q(s): 1 % quantile of the level over material blocks (level >= 0.5 at 2s, far from the rest)",
        f"  2 usable      a scale is used when q(s) >= {ms.Q_FLOOR}; below, the material's own gaps reach low levels",
        f"  3 seed, grow  seed below KAPPA q(s) (KAPPA {ms.KAPPA_RANGE[0]}..{ms.KAPPA_RANGE[1]} with the sensitivity),"
        f" grow below {ms.GAMMA} q(s)",
        "  4 new only    small to large; a region is taken where no smaller scale (nor the automatic one) has one",
        f"  5 outline     drawn at about {ms.OUTLINE_SCALE_SHARE} of its scale, within {ms.OUTLINE_REACH} of that scale",
        "  6 regions     the texture search's own region finder on the composite level: walls, size floor, smooth edge",
        "",
        "MEASURED (this report)",
        f"  pores in a coarse speckle    automatic scale {top:.0f}: one scale found {one['found']}/{len(one['objects'])}; "
        f"the ladder {two['found']}/{len(two['objects'])}, Dice {two['dice']:.3f}",
    ]
    for name, shape, a, b, sc, _voxel in numbers["bench"]:
        da = "  -  " if a[0]["dice"] is None else f"{a[0]['dice']:.3f}"
        db = "  -  " if b[0]["dice"] is None else f"{b[0]['dice']:.3f}"
        lines.append(
            f"  {name:28s} one scale Dice {da}, found {a[0]['found']}/{len(a[0]['objects'])}, false {a[1]};  "
            f"ladder {db}, found {b[0]['found']}/{len(b[0]['objects'])}, false {b[1]}, {b[2]:.1f} s"
        )
    lines += [
        f"  {str(big[0]):28s} one scale {big[1]:.1f} s; ladder: fields {big[3]:.1f} s + regions {big[5]:.1f} s,",
        f"                               new sensitivity {big[7]:.1f} s; ladder kept {big[9]:.0f} MB",
        "",
        f"Generated by scripts/make_multiscale_report.py in {elapsed:.0f} s. Synthetic phantoms, fixed seeds.",
    ]
    fig.text(0.04, 0.92, "\n".join(lines), family="monospace", fontsize=7.4, va="top")
    return fig


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(ROOT / "reports" / "multiscale_mask.pdf"))
    ap.add_argument("--bench", default=os.environ.get("PYALDVC_MASK_BENCH"), help="benchmark folder (see the module docstring)")
    ap.add_argument("--quick", action="store_true", help="no 100 x 1024 x 1024 volume")
    args = ap.parse_args(argv)
    t0 = time.perf_counter()
    cases = bench_cases(Path(args.bench) if args.bench else None)
    numbers: dict = {}
    pages = [page_pores(numbers), page_reference(numbers, cases)]
    pages += page_bench(numbers, cases)
    pages += [page_sensitivity(numbers, cases), page_performance(numbers, args.quick), page_limits(numbers)]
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
