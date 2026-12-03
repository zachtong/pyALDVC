# pyALDVC user guide

## 1. Data preparation

* Volumes must share one shape `(nz, ny, nx)`; any integer or float dtype
  works (normalisation is per frame over the VOI).
* Supported inputs: multi-page TIFF, a folder of 2-D slices, MATLAB `.mat`
  (`vol` variable, MATLAB `(x, y, z)` order is permuted automatically),
  `.npy`/`.npz`.
* A file that holds more than one volume gives the one you name:
  `load_volume(path, channel=1, time=3)` (both counted from 0; the first by
  default, and the log says once which one was taken). ImageJ hyperstacks
  and OME-TIFF are read with the axes they record, one channel and time
  point at a time, so a long time series costs one volume of memory. For an
  array without axis names (`.npy`, `.mat`, HDF5) the channel axis is
  guessed from the shape; `axes="TZCYX"` says it outright. A MATLAB cell
  array of volumes (`vol{1}`, `vol{2}`) is a time series. A colour (RGB)
  stack is read as its luminance. `inspect_volume(path)` and
  `al-dvc info path` tell what a file holds: axes, channels and their
  names, time points, the voxel size it records.
* In a configuration file the same options go under `load_kwargs`, e.g.
  `load_kwargs: {channel: 1}`; in a script, `FileVolumeProvider(paths,
  load_kwargs=[{"time": 0}, {"time": 1}])` makes the time points of one
  file the frames of the sequence.
* In the application, adding a file that holds several channels, time
  points or scenes (or whose axes had to be guessed) opens the **import
  dialog**: it says what the file holds, shows a slice of the volume the
  choice reads, and asks for the channel, the scene and the time points --
  one of them, or every time point as a frame, which turns one time-lapse
  file into the whole sequence. The axis letters can be corrected there
  (a z-stack saved as a time series is one click: *Read the time axis as
  Z*), and the voxel size the file records can be copied into the
  parameters. The choice can be shared by the other files added with it. A
  plain stack is added as before, without a dialog. A frame's name carries
  its choice (`scan.czi [C2 T5]`).
* Microscope files are read directly: Imaris `.ims` (nothing to install),
  Nikon `.nd2`, Zeiss `.czi`, Leica `.lif`, Olympus `.oib` / `.oif` /
  `.oir` after `pip install "al-dvc[microscopy]"`. Channel names, the voxel
  size and the scenes (LIF images, CZI scenes, ND2 positions, tiles) come
  from the file. `.czi` and `.oir` need Python 3.12 or newer; on an older
  Python the application says so when such a file is opened. `.oir` files
  are read whole (the others read only the chosen volume). Not read:
  OME-Zarr, Airyscan raw data, pyramid levels other than the full
  resolution.
* A boolean mask volume (`True` = material) per frame or one shared mask
  restricts the correlation to the specimen. Nodes whose subset covers less
  than `min_valid_ratio` of valid voxels are skipped and later inpainted;
  elements touching them are dropped from the global step.
* Keep the volume of interest (`voi`) at least `winsize/2 + 5` voxels away
  from the borders you care about: the gradient stencil and the tricubic
  sampler need a 5-voxel margin.

### Drawing and finding the region of interest

The mask toolbar under the slices draws on any of the three planes: a
rectangle, ellipse, polygon or brush, added to the mask, cut from it, or
replacing it, through all slices, the current slice or a range. The mask of
frame 0 is the region of interest; a mask on another frame only excludes its
own voxels. Every edit can be undone, and a session keeps the drawing.

**Zoom and pan.** Scroll on a slice to zoom about the pointer; drag with the
middle mouse button to move; double-click the middle button, or press *Fit*,
to see the whole slices again. The three planes share one view box, so
zooming on a region in the XY plane narrows the XZ and YZ planes to it as
well. Zoomed in, the slices are drawn at full resolution (one screen square
per voxel once a view is narrow enough), which is how to check that a mask
edge sits on the wall it should. The drawing tools work at any zoom.

**Mask files.** *Load mask...* and *Save mask...* sit with the drawing tools:
a mask file (True = material) loaded on frame 0 is the region of interest; on
another frame it hides that frame's own voxels. The volume list's context menu
still offers *Set mask from file...* for any frame.

**Automatic mask.** *Find untrackable regions...* opens a window of its own,
with its own slices (zoom, pan and the brush work there as in the main window)
and four numbered steps on the right. The line under the slices always says
what to do next; the title and the *Apply* button name the frame the result
goes to. The window opens at a size the screen holds; the steps scroll and
the *Apply* step stays at the bottom.

1. *Find.* *Regions without texture (voids, inclusions)* looks for the places
   where a subset would have nothing to track: a void or a dark inclusion
   among the beads, a bright but uniform inclusion, a featureless zone, the
   empty space around a sample. *Find regions* searches the frame on screen
   in the background (a progress bar; *Cancel* stops it).
   - *Detection*, from *cautious* to *thorough* (default in the middle):
     thorough also takes weakly textured zones and smaller regions, with more
     false ones. Moving it redraws the regions in about a second without
     reading the volume again.
   - *Advanced* > *Smallest region found*: *automatic* searches every size,
     from the smallest the texture allows up to the scale at which the
     material is even (see below). A size typed in is searched alone, and
     regions much smaller than it are not found.
   - A confocal stack that gets darker with depth is evened out slice by
     slice before the search, always: it costs a CT scan next to nothing.
   - Thin cracks are not found at any size: draw them with the shape tools.
2. *Check.* The regions are drawn on the slices, red when they will be left
   out and amber when they are kept; a click on one (or its tick in the list)
   switches it. The picture above the list shows every region at once, seen
   along z; a click there brings the slices to that region. *Mark every
   region to be left out / kept* do what they say.
3. *Not right? Teach it with a brush* (folded until wanted) is for what the
   search cannot decide: two materials with the same texture and different
   grey values, a textureless inclusion to keep (a stiff particle the subsets
   split around), a zone whose texture is only weaker. Choose *Leave out*
   (magenta) or *Keep* (green) and drag on a slice; the pointer is a circle of
   the brush's size, and the frame around the slices takes the brush's
   colour. Paint a few strokes, then press *Learn from the strokes*: the
   button is highlighted and counts the strokes not learnt yet. *Learn after
   every stroke* does it after each one instead. *Erase* removes the stroke
   you click; *Off* stops painting; *Undo stroke* and *Clear strokes* do what
   they say.
   - A void the texture search finds itself keeps the search's outline; your
     strokes only decide whether it is left out, and a void you did not paint
     follows the classifier (so painting one void also takes the others of
     its kind). It is taken or left whole: cut it with the drawing tools
     afterwards if you need to.
   - Everything else -- the second texture, a weakly textured zone -- is the
     classifier's: its outline is learnt, so paint a little on both sides of
     the edge you care about.
   - With only one kind painted, the other is borrowed from the texture (the
     window says so); paint both for better edges.
4. *Apply.* On frame 0, *Apply to the region of interest* takes the red
   regions out of it; on another frame, the button says that frame's mask
   only hides its own voxels. It is one operation of the mask history (undo
   reverses it); painted strokes are stored with it, so a session rebuilds
   the same mask. After applying, *Copy this mask to all frames* gives every
   frame the same mask.

*The sample against its background*, the other choice at the top, is the
intensity threshold (Otsu), optionally keeping the largest piece and filling
enclosed holes. It suits a bright sample in air; on sparse beads it picks the
beads, not the material.

**How the sizes are searched.** The texture is judged over a window; the
automatic window is the one at which the material's texture is even (about
one subset; for sparse beads about five bead spacings). A void much smaller
than that window is averaged away in it, so the search also looks at a ladder
of smaller windows (each 1.4 times the last), down to the smallest at which
the material itself is still reliably textured: at each, a region must be
clearly less textured than the material *at that same size*, so the gaps
between sparse beads or fibres are not taken for voids. A region found at a
small window is outlined at an even smaller one, so its edge is sharp. On a
1024 x 1024 x 100 stack the first search takes about 8 s, a new detection
setting about 1 s. From a script, `al_dvc.mask.texture_candidates(volume,
voxel_size)` returns the candidate regions (`TextureMaskParams(multiscale=False)`
searches the one window only) and `result.mask()` the mask without the
suggested ones.

### A synthetic case to try

`python scripts/make_synthetic_case.py` writes `datasets/synthetic_crack/` (ignored by git): a
speckled block with a crack that stops at a front,
two pores and a per-frame region of interest, plus the exact displacement of every frame. Load the
four files of `volumes/` and the matching masks, run with subset 32 and step 8, and compare a run
with "Window splitting" (subset section, on by default) on and off: the displacement next to the crack changes, the far field does
not. The folder's own `README.md` says how to evaluate the truth.

## 2. Choosing parameters

| situation | suggestion |
|---|---|
| speckle / pore size `d` voxels | `winsize >= 4-5 d` (at least ~2-3 features per axis in a subset) |
| smooth strain fields | `winstepsize = winsize / 2`; larger subsets lower noise |
| strain gradients / localisation | smaller `winsize` (16-24) and `winstepsize = winsize / 4`; expect the first-order subset bias when the field curvature is large (see the validation report) |
| noisy scans (SNR < 5) | `prefilter_sigma = 0.6-1.0`, larger `winsize` |
| large motion (> 10 voxels) | leave `init_guess_method="pyramid"`, `global_shift=True`; raise `search_radius` only if the log reports many clipped peaks |
| very large motion between frames | `reference_mode="incremental"` |
| many frames, small increments | `init_guess_method="previous"` |
| anisotropic voxels | give `winsize` / `winstepsize` per axis, e.g. `(32, 32, 16)`, and `voxel_size` |
| classical local DVC | `use_global_step=False` |

`beta` is tuned automatically per reference frame. `mu = 1e-3` rarely
needs changing; if the ADMM updates in the report do not decrease,
increase `admm_max_iter`.

## 3. Reading the results

`result.result_disp[k]` holds, for frame pair `k`:

* `U` -- displacement of the pair in voxels, `(N, 3)` = `[u, v, w]`.
* `U_accum` -- cumulative displacement from frame 0 (equal to `U` in
  accumulative mode).
* `F` -- displacement gradient `(N, 3, 3)`, `F[n, i, j] = du_i/dx_j`.
* `zncc`, `status`, `n_iter` (in `admm.local_info`) -- per-node quality.
* `U_local`, `F_local` -- the local IC-GN result before the global step.

`result.result_strain[k]` holds the strain in physical units with a
`strain_valid` flag; `StrainResult.field("exx")` returns the array with
unreliable nodes set to NaN. `result.dvc_mesh.to_grid(array)` reshapes any
per-node array to the `(nz, ny, nx)` node grid.

Status codes: 0 converged, 1 max iterations, 2 warped subset left the
volume, 3 invalid subset (mask / texture), 4 singular update, 5 NaN,
6 skipped, 7 stalled. `outlier` marks the nodes that converged but were
rejected by the median test and replaced: their value is not a measurement.

### The 3-D view

The **3-D view** tab draws the field on the node grid in one of four modes:
orthogonal **slices** at the slice viewer's positions, the node **points**,
**iso-surfaces**, or the **deformed lattice** (the valid cells moved by the
displacement times *Warp scale*). In the iso-surface mode, *Surfaces* sets how
many are drawn: one lies at the *Iso level* (a fraction of the colour range);
several are spread evenly over the colour range (0 to 120 with 5 surfaces: 20,
40, 60, 80, 100), each in the colour of its value on the colour bar, and the
status line lists the levels. *Cut away a quarter* removes the quarter of the
surfaces that faces the camera, split at the centre of the node grid in x and
y, so the inner surfaces show; the quarter follows the camera row (and a mouse
turn, once the mouse is released), and an orbit keeps it. The scene takes the
*Overlay opacity* of the results panel: at 1, the iso-surfaces, the points and
the deformed lattice are opaque. The same pictures from a script:

```python
from al_dvc.gui.view3d_scene import CameraSpec, SceneOptions, facing_quadrant, render_png

camera = CameraSpec(preset="iso", azimuth=-95.0, elevation=-5.0)
opts = SceneOptions(field="disp_magnitude", frame=len(result.result_disp) - 1, mode="surface",
                    iso_levels=5, iso_cutaway=True, cutaway_quadrant=facing_quadrant(camera),
                    clim=(0.0, 120.0), background="#ffffff")
render_png(result, "iso_surfaces.png", opts, camera=camera)
```

### Statistics of the results

*Analysis > Post-processing...* (Ctrl+T, or *Post-processing...* in the results
panel) opens the post-processing window, which holds the strain and the statistics
of the result, one tab each; it opens on the tab last shown (the **Strain** tab the
first time). The statistics are on its **Analysis** tab:

* **Statistics of** -- displacement, its uncertainty, the strain tensor,
  principal or equivalent strains, the local rotation, det F or ZNCC. The
  table gives, per component, the nodes used, mean, standard deviation
  (population, divided by N, as the DVC Challenge 2.0 paper), median, robust
  standard deviation (1.4826 x MAD), 5th/95th percentiles, min, max, RMS, and
  the **95 % confidence interval of the mean** with the effective number of
  independent nodes (see below). **Statistics over** restricts all of it to a
  region.
* **Regions** -- add a box, sphere, cylinder or slab (typed corners, centre,
  radius, axis), or draw a rectangle, ellipse or polygon on one of the slices:
  a drawn outline goes through the whole node grid along the slice's normal,
  and its depth can be edited. Regions are in voxels of the reference volume,
  bounds included; each has a name, a colour and a node count, and is outlined
  on the slices (the selected one thicker). Esc cancels a drawing.
* **Nodes used** -- by default only measured nodes: converged, and not
  rejected by the median test. A ZNCC floor, edge layers and cut subsets can
  be left out too; the line below says how many nodes each rule removed.
* **Rigid-body motion** -- remove the translation (the mean displacement,
  as the DVC Challenge 2.0 noise floor does), the rigid motion (translation
  and rotation, fitted exactly in physical units) or the affine part
  (leaving the non-affine displacement). The fitted translation, rotation
  and residual are shown. Removing a rotation recomputes the strain from
  `R^T (I + H) - I`: the Green-Lagrange strain does not change, the
  infinitesimal strain loses the rotation's `cos(theta) - 1`. The stored
  result never changes. **Fitted over** a region -- a grip, an undeformed
  part -- fits the motion there and removes it from the whole field. **Also in
  the main window and exports** shows the corrected field on the slices and in
  the 3-D view and writes it to CSV, ParaView, the images and the report, with
  a badge in the results panel (*As measured* turns it off) and a
  `<basename>_correction.json` next to the files; npz and mat keep the result
  as measured.
* **Over frames** computes the statistics of every frame (mean ± std, mean
  ± 95 % CI, median ± robust std, ...), of one region or of every region side
  by side (*Compare regions*); a frame using fewer than the chosen share of a
  region's nodes is left as a gap. **Regions** compares the field on the
  slices across the regions for the current frame (mean with its interval).
  **Profile** gives the mean and std of each node layer along x, y or z, for
  the current frame or every frame. **Line** samples the field between two
  points (typed, or picked on the slices) and, over all frames, gives the
  field at the two ends and a **virtual extensometer**: the length between
  the two material points, strain `L/L0 - 1`, which no rigid motion changes.
  **Noise floor** gives, for a static or known-translation
  pair, the bias and noise floor per component, `u_rms`, the same after a
  rigid fit, the strain mean and standard deviation, MAER/SDER, the virtual
  strain gauge and, with several static frames, the spatial and temporal
  standard deviations of the iDICs Good Practices Guide; **Homogeneous**
  gives the affine fit of the region (F, rotation, infinitesimal and
  Green-Lagrange strain) beside the mean of the nodal strains.
* *Save as CSV* writes the data of the tab on screen (the series, the
  regions, the profile, the line and extensometer); the summary goes to JSON,
  a chart to PNG, and the table to the clipboard. Every file records the node
  rules, the region, the motion removed, where it was fitted, and the
  definitions. Regions, the correction and these settings are saved with the
  session.

Node values are correlated (subsets overlap; the global step and the strain
fit smooth), so `std/sqrt(N)` is far too small to be the uncertainty of a
mean. The interval shown uses the effective number of independent nodes,
estimated from the autocorrelation of the field after a plane is removed (a
real gradient across the region is the field, not uncertainty). On simulated
correlated noise it covers the true mean 91-95 % of the time, 85-90 % when the
region spans only two or three correlation lengths: read it as a lower bound
then. The same statistics from a script:

```python
from al_dvc.analysis import NodeFilter, frame_stats, noise_floor

fs = frame_stats(result, 0, ("disp_u", "exx"), NodeFilter(min_zncc=0.8), motion="rigid")
print(fs.stats["exx"].mean, fs.fit.rotation_deg)
print(noise_floor(result, 0).displacement.noise)

from al_dvc.analysis import Region, extensometer, mean_confidence

grip = Region(1, "grip", "box", {"lo": [0, 0, 0], "hi": [40, 500, 500]})
fs = frame_stats(result, 0, ("exx",), motion="rigid", fit_region=grip.node_mask(result), with_ci=True)
print(fs.stats["exx"].mean, "+-", fs.stats["exx"].ci95)
print(extensometer(result, (40, 60, 70), (120, 60, 70)).strain)
```

From the command line, `al-dvc stats run.npz --regions session.aldvc --region gauge
--fit-region grip --motion rigid --ci` (or `--compare` for every region side by side).

## 4. Diagnosing problems

* **Many nodes with status 2** -- the deformed subset leaves the volume:
  shrink the VOI, or the initial guess is wrong (check the global shift in
  the log and the `U0` field in the report).
* **Low median ZNCC (< 0.7)** -- noise, decorrelation or a wrong initial
  guess; try `prefilter_sigma`, a larger subset, or incremental tracking.
* **Speckled strain maps** -- increase `strain_plane_fit_halfwidth` or
  `strain_smoothing`; consider `winsize` larger.
* **Slow first frame** -- Numba compiles on first use; call
  `al_dvc.warmup()` at start-up (results are cached on disk).
* **Memory** -- the pipeline holds one reference volume, its three gradient
  volumes and one deformed volume in float32 (~22 bytes per voxel); use
  `FileVolumeProvider` to stream long sequences.

## 5. Exports

| function | output |
|---|---|
| `export_npz` | one archive with mesh, all frames, all fields, parameters |
| `export_mat` | MATLAB struct with Python and MATLAB (interleaved) layouts |
| `export_vtk` | one `.vti` per frame plus a `.pvd` time series for ParaView |
| `export_csv` | per-node table per frame |
| `export_report` | multi-page PDF with parameters, timings, convergence and field slices |
| `export_run_summary` | JSON with the parameters and per-frame statistics |

## 6. Parameter reference

`dvcpara_default(**overrides)` returns a validated, immutable `DVCPara`.
The most useful fields:

| field | default | meaning |
|---|---|---|
| `winsize`, `winstepsize` | 32, 16 | subset size and node spacing (voxels; scalar or `(x, y, z)`) |
| `voi` | whole volume | `VOIRange(x=(lo, hi), y=..., z=...)` inclusive voxel ranges |
| `voxel_size`, `units` | 1, "voxel" | physical scale for exported displacements and strains |
| `init_guess_method` | `"pyramid"` | `pyramid` / `ncc` / `zero` / `previous` |
| `search_radius` | 8 | NCC search half-width (coarsest pyramid level); expands automatically for clipped peaks |
| `init_subset` | None (= min(winsize, 16)) | NCC template size |
| `interp_method` | `"bspline"` | `bspline` (cubic B-spline on pre-filtered coefficients, +4 bytes/voxel) / `cubic` (Keys, = MATLAB `ba_interp3`) / `linear` |
| `icgn_tol`, `icgn_max_iter` | 1e-2, 100 | IC-GN relative gradient-norm tolerance (MATLAB criterion) and iteration cap |
| `icgn_dp_tol` | 1e-3 | IC-GN parameter-increment tolerance in voxels (gradient terms scaled by `winsize/2`) |
| `icgn_patience` | 5 | give up on a node after this many iterations without improvement (status `stalled`); 0 disables |
| `use_global_step` | True | False = plain local subset DVC |
| `mu`, `beta` | 1e-3, auto | ADMM penalties (`beta=None` triggers the L-curve sweep) |
| `beta_criterion` | `"matlab"` | L-curve score: `matlab` (`|u-u_hat| + h^2 |F-grad u_hat|`, MATLAB rule) or `normalized` |
| `admm_max_iter`, `admm_tol` | 4, 1e-2 | ADMM iterations / stopping (voxels) |
| `subpb2_method` | `"fem"` | `fem` or `fd` global discretisation |
| `dual_update` | `"accumulate"` | standard scaled ADMM; `reset` reproduces the MATLAB FEM path |
| `prefilter_sigma` | 0 | Gaussian pre-smoothing of every volume (helps low-SNR data) |
| `strain_method` | `"plane_fit"` | `plane_fit` / `fem` / `fd` / `direct` |
| `strain_plane_fit_halfwidth` | 1 | plane-fit window half-width in nodes |
| `strain_type` | `"infinitesimal"` | `green_lagrange`, `euler_almansi`, `hencky` |
| `reference_mode` | `"accumulative"` | or `"incremental"`; `frame_schedule` for custom trees |
| `subset_stride` | 1 | sample every k-th subset voxel per axis: k^3 fewer voxels per IC-GN iteration (local steps 5x faster at k = 2 with subset 32), the same result on clean data, about 3x the noise-induced error (a subset with k^3 fewer voxels), the smoothing bias of the full span; 2 is a good choice for subsets of 32 and more on data with a decent SNR |
| `subset_split` | True | a subset that touches a hole, the region edge or a crack keeps only the part connected to its centre (6-connected, decided at full resolution), and the node grid is cut at the same boundaries, so the global step, the inpainting, the median test and the strain fit stay on one side of it; `min_valid_ratio` then applies to the kept part and the kept share of every subset is exported as `split_fraction`. The integer search still correlates the whole template, so a subset that lost more than 10 % of its voxels takes its starting displacement from its own side of the boundary instead. Available on every backend, GPU included. Without a region of interest nothing is split and the run is identical to one with the option off; it is also skipped, with a warning, when the packed rows would need more than 512 MB |
| `init_coarse_factor` | 1 | > 1: the NCC search and a 12-DOF IC-GN run on every k-th node per axis only (k^3 fewer nodes) and the displacement *and* gradient are interpolated to all nodes as the initial guess of the full pass, which then starts within ~0.1 voxel with the local gradient in place; 2 is a good choice for smooth fields on dense grids (confocal example: initial guess 50 -> 17 s, run 233 -> 206 s, same result; on clean synthetic data the full pass also needs fewer iterations) |
| `icgn_noise_hessian` | False | *Advanced > Noise-corrected steps.* An acceleration, not in the MATLAB ALDVC: Gauss-Newton steps with the noise-corrected Hessian once a node is in its fine-convergence phase (capped at half of the diagonal). The stored Hessian is inflated by the reference-gradient noise, which makes the plain steps too short; same fixed point, about 2x fewer iterations on noisy data (real confocal scan: 4 instead of 7 per ADMM pass), no change on clean data. **Use it only when both scans carry comparable noise** (repeated scans with the same settings). The noise is estimated from the residual, which cannot tell the two scans apart: with a clearly cleaner reference -- an averaged or longer reference scan, or synthetic noise added to a copy of the reference, as in the DVC Challenge noise-floor test -- it over-corrects and many subsets stop without converging (static test, 2 % noise in the deformed volume only: 52 % of the nodes converged with it under AL-DVC and 10 % with Local DVC alone, 100 % without) |
| `icgn_predictive_stop` | True | one-step look-ahead: when the IC-GN steps contract and the predicted next step is below `icgn_dp_tol`, apply the current step and stop instead of spending one more sampling pass to confirm (13-30 % fewer iterations on smooth fields, same solution within `icgn_dp_tol`) |
| `backend` | `auto` | `auto` runs the local solvers on an NVIDIA GPU when `numba-cuda` and a CUDA device are present and falls back to the CPU otherwise; `cuda` insists on the GPU (error when unusable); `numba` / `numpy` force the CPU |
| `n_threads` | 0 (all) | Numba thread count (CPU backend) |
| `gradient_mode` | `"stored"` | `on_the_fly` drops the three gradient volumes (21 -> 9 bytes per voxel) for scans that do not fit otherwise; about 15-20 % slower local step |

## 7. GPU acceleration

```bash
pip install "al-dvc[gpu]"          # numba-cuda with the CUDA 12 wheels; needs an NVIDIA driver
pip install --upgrade "al-dvc[gpu]"   # later: update, GPU packages included
```

With an NVIDIA GPU the local solvers (Hessian precompute, 12-DOF IC-GN, the
3-DOF ADMM passes) run as CUDA kernels compiled at first use for the installed
card (any compute capability the CUDA 12 toolchain supports, Maxwell and
newer; the RTX 5090 included). Results agree with the CPU kernels to about
1e-5 voxel (float32 sampling, float64 solves); the local steps are 25-40x
faster on an RTX 5090 than on a 24-core CPU. Installations without the `gpu` flavour,
without a driver or without a usable device are unaffected: `backend="auto"`
(the default) probes CUDA once and uses the CPU kernels otherwise, and the GUI
shows which backend it picked: the GPU's name, or why the CPU runs, under
*Performance* in the parameters and in the status bar (the technical reason of
a GPU backend that did not start is in the tooltip and the console). The
portable Windows bundle is CPU-only: for GPU acceleration, install pyALDVC with
pip as above.

## 8. Command line

The same analysis without the window, for scripts and clusters:

```bash
al-dvc synth data/synth --shape 96 96 96 --mode stretch --value 0.02   # synthetic test pair
al-dvc run --volumes data/synth -o results --winsize 24 --step 12 --export npz vtk report
al-dvc run config.yaml                                                 # see examples/scripting/
al-dvc plot results/aldvc.npz --field exx --frame 1
al-dvc batch study/*.aldvc --export npz summary report              # sessions saved by the GUI, one after another
al-dvc texture scan/ref.tif                                            # correlation lengths and a subset suggestion
al-dvc texture scan/ref.tif --sweep --rve-criterion cv-window          # RVE sweep with the DVC Challenge 2.0 test
al-dvc texture scan/ref.tif --sweep --estimator window                 # the raw window estimator (geometric decay kept)
al-dvc info scan/*.tif
al-dvc stats results/aldvc.npz --motion rigid --noise-floor -o stats     # statistics per frame (CSV + JSON)
```

## 9. Scripting

Everything the application does is also available from Python (`al_dvc.run_aldvc`) for
automated studies; see `examples/tutorial_real_data.ipynb`.

## 10. Settings

The **Settings** menu, right after *View*, holds what the application remembers from one start to the
next:

* **Theme** -- *Dark* (the default) or *Light*: a white window with light grey side columns, and white
  slice and chart canvases with black ticks, labels and titles. The switch is immediate, no restart,
  in every open window: the post-processing, texture, guide, export and batch windows follow, and so do
  the icons, the console and every canvas. The 3-D view and the texture plots switch their background
  with the theme (dark or white) until you pick one in their own *Background* list; your choice then
  stays. The demonstrations in the texture analysis guide are pre-rendered and keep their dark frame.
* **Language** -- seven languages, switched immediately.
* **Notify when a task finishes** -- also shows a message box when a task finishes (a run, the strain,
  a texture analysis, an export, a 3-D recording); the taskbar entry flashes either way.

The theme is saved in the application settings (`ui/theme`: `dark` or `light`) and applied before the
window opens at the next start. The environment variable `PYALDVC_THEME=light` (or `dark`) starts in that
theme whatever was saved, e.g. for screenshots in a fixed look.

## 11. Sessions

*File > Save session* writes everything the window holds into one `.aldvc` file, and *File > Open
session* (or *Recent sessions*, a file dropped on the window, `al-dvc study.aldvc`) brings it back as it
was: after a computation nothing has to be run again.

**What is saved.** The volumes (their order, labels and which one is the reference), every frame's region
of interest, the parameters (advanced ones and the compute backend included), the output folder, and:

* the **results** of the run, every frame: displacement, gradients, the local pass, the initial guess,
  ZNCC, the uncertainty, status and outlier flags, the mesh and the parameters the run used -- and which
  volume each result belongs to, so a reordered list still shows every field on its own frame;
* the **strain** computed in the post-processing window, with the settings it was computed with
  (method, measure, fit window, smoothing, edge trim); the controls as you left them, even if you changed
  them after computing (the window then says so, as before);
* the **statistics**: regions, the region the motion is fitted over, the rigid-body or affine motion
  removed in the views, and every setting of the tab;
* the **texture analysis**: region, centre, cube, sweep settings, the autocorrelation and RVE results
  (still marked current or from a previous input, as they were) and the plot settings;
* the **display**: field, frame, colour map and range, overlay, slice positions, layout, same scale,
  background frame, grid and subset, mask tint; the **3-D view**: mode, surfaces, iso level, cut-away,
  warp, arrows, volume slices, outline, background, camera (preset, turn, tilt, zoom) and animation;
  the tab on screen, and whether the post-processing and texture windows were open (they open again).

**What is not saved**: the voxels of the volumes (a session refers to them; they are often gigabytes),
application preferences (theme, language, window geometry, notifications -- see *Settings*), the drawing
tool of the moment, undo histories, the export dialog's choices, and statistics that are computed when
their tab is used (series over frames, noise floor, profiles, line), which come back from the saved
result and settings as soon as the tab is shown. A run or a strain computation still going when you save
is not part of the session.

The file is written next to its target and moved over it only when complete, so a failed save (a full
disk) leaves the previous file as it was. Saving and opening run in the background with a progress bar in
the status bar; the window stays usable. A session with results is about the size of those results (a
100,000-node, 10-frame result with strain: about 350 MB); masks take a few kilobytes to megabytes.
Changes made since the last save -- including a new run, a strain or texture computation -- are offered
for saving before a session is replaced or the application closes.

**Moving a project.** A session remembers each volume by its full path, its path relative to the session
file and a fingerprint (name and size). When you open it, each volume is looked for:

1. where it was;
2. at the same place relative to the session file (the project folder was moved or copied as a whole,
   also when the volumes lived outside the session's folder, e.g. `../data`);
3. in a folder next to the session named like the volumes' old folder, then in the session's own folder;
4. with the same move as a volume already found elsewhere (the rest of a series follows the first one).

A file found elsewhere is used only if its name and size match, so another scan that happens to share
the name is never taken silently. If volumes are still missing, the application asks once for the folder
that now holds the first of them and looks there (and in the folders next to it) for the others. The
console lists what was found where; the next save records the new places.

**Missing volumes.** Volumes that cannot be found stay in the list, marked with a warning sign and
"File not found" in their tooltip. Everything else is restored: results, masks, parameters, strain,
statistics and display; the post-processing, the statistics and the 3-D view work on the results. Only
views that need the grey values show a hint instead of the image. Move the files back, or open the
session again and point to their folder.

**Older sessions** (pyALDVC 1.1.0 and before) are plain JSON files with drawn masks in a
`<name>_masks` folder next to them; they still open, moved or not, and saving them writes the new format.
A session written by a newer pyALDVC is refused with a message rather than guessed at.

**Inside the file.** A session is a zip archive: `session.json` (the settings, readable), `results.npz`,
`masks.npz` and `texture.npz`. Reading one never executes code (`allow_pickle=False`). The result can be
read without the application:

```python
from al_dvc.io.session_bundle import SessionBundle
from al_dvc.io.session_serialize import load_result_npz

with SessionBundle("study.aldvc") as bundle, bundle.member("results.npz") as f:
    result = load_result_npz(f)  # the PipelineResult, exactly as it was in the window
print(result.n_frames, result.result_strain[0].exx[:5])
```

`al-dvc stats run.npz --regions study.aldvc` takes the regions of a session, and `al-dvc batch study/*.aldvc`
runs sessions (moved projects are found the same way; the result a session holds is left untouched).
