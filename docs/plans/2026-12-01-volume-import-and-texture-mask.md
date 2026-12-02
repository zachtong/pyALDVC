# Volume import and automatic texture mask — implementation plan

Status: phases A1 to A4, B and C implemented 2026-12-01 / 02 (uncommitted). Open points are listed per phase.

Goal: every pre-processing step happens inside the application. A user opens whatever the
microscope or the scanner wrote, picks the channel and time points, and gets a mask of the region
that cannot be tracked without drawing it slice by slice. Two features, in this order, because the
second needs the first: a mask tool cannot be trusted on a file whose channel was picked silently.

Decisions taken with the maintainer (2026-12-01):

1. First version of the mask tool covers "texture / no texture" only (a dark void or inclusion
   inside a speckled material, a destroyed region). Occlusion shadows and dead slices come later.
2. Interaction: the algorithm proposes candidate regions, the user clicks to keep or exclude.
3. The import step comes first and vendor formats are to be supported.
4. Edge mesh refinement (octree) is not planned now; see section 5.

## 1. What was wrong

| where | defect |
|---|---|
| `io.volume_io._squeeze_to_3d` | a 4-D array was reduced by taking element 0 of its first or last axis when that axis had 1, 3 or 4 entries, without a word; anything else (2 channels, `ZCYX`, five axes) was an error |
| TIFF reader | read `series[0]` whole and ignored the axes tifffile reports: an ImageJ `TZCYX` hyperstack could not be read, and reading one channel loaded all of them |
| HDF5 / MATLAB | only 3-D datasets were found; a v7.3 file had every variable loaded to pick one; v7.3 cell arrays (`vol{1}`) failed |
| GUI | no path passes loader options: `VolumeEntry.load`, the header check, the run panel's provider, sessions and batch all call the loader bare |
| automatic mask | global Otsu on raw intensity, `fill_holes`, `keep_largest`: a sample-vs-background tool. On sparse beads it selects the beads; an enclosed void is filled; a second region is dropped |

## 2. Phase A — import

### A1. Format-independent axis model and readers (done)

* `io/layout.py` (pure, no I/O): `VolumeLayout` (axes letters `TCZYXS`, shape, dtype, channel
  names, voxel size `(x, y, z)` + unit, scenes, `guessed`), `VolumeSelection` (`channel`, `time`,
  `scene`, `axes`), `resolve_axes` / `guess_axes`, `take_zyx` (one index operation, so a lazily
  read source reads the selected volume only).
* `io/tiff_reader.py`: layout from the tifffile series (ImageJ, OME, plain, RGB), channel names and
  voxel size from OME-XML or the ImageJ tags, page-wise read of one channel / time point, memory
  map for hyperstacks stored as one block, whole-series read as the last resort.
* `io/readers.py`: one `describe` (header) / `read` pair per format, sharing the axis rule, so the
  size the header reports is the size the read returns.
* `io/volume_io.py`: `load_volume(..., channel=, time=, scene=, axes=)`, `inspect_volume`,
  `read_volume_shape` with the same options. A default that was taken silently before is logged
  once per file.

Rules worth knowing:

* A file that names its axes is taken at its word. An array that does not has its channel axis
  guessed: the shortest axis of at most 8 entries among the positions a channel axis is written in
  (`ZYXC`, `CZYX`, `ZCYX`, `TZCYX`; `XYZC`, `XYZCT` for MATLAB order). An axis left over is time.
  The layout says `guessed`; `axes=` overrides.
* Colour samples (`S`, RGB) are read as ITU-R 601 luminance unless a sample is named. This is what
  slice folders always did; RGB TIFF stacks used to give the red sample.
* A MATLAB cell array of volumes is a time series: `time=k` reads `vol{k+1}`.
* `matlab_order=True` renames the axes of an unnamed array (`XYZ...`); for formats that know their
  axes it still transposes the result, as before.

### A2. Per-volume options through the application (done)

`VolumeEntry.options: dict` (the selection plus `mat_key` / `matlab_order`), checked by
`clean_load_options`, used by `load`, the header thread, the run panel and
`batch.session_provider`, and stored in sessions (`prepare_save`, `_bundle_volumes`, `_volume`,
`_entries`). `FileVolumeProvider` takes one options dict per volume; masks are read without the
channel / time selection. `AppState.add_volume_paths(paths, options=)` is the entry point the
dialog of A3 will call. A frame's name carries its selection (`scan.tif [C2 T5]`).

A session saves no size for a frame read with `scene` or `axes` (the check that finds a moved file
reads the header without options); the size is read again when the session opens.

### A3. Import dialog (done)

`gui/import_plan.py` (no Qt: `ImportChoice`, `frame_options`, `default_choice`, `file_voxel_size`),
`gui/dialogs/import_dialog.py`, and `VolumePanel._plan_import` around `import_files`. Opened when a
file added to the list `needs_choice` (several channels, time points or scenes, or guessed axes);
never for a plain stack. The header is read off the UI thread (cloud drives download on the first
byte), the preview on a daemon thread. Contents: what the file holds, the axis letters (always
editable, with a one-click fix for a z-stack saved as a time series), the channels with their names,
the time points (one, or every time point as a frame), the scene, a preview slice with a z slider,
the voxel size found in the file (offered for the parameters only when complete and with its unit),
and "same choice for the other files". Without a display the defaults are taken and no header is
read. The volume table shows the entry's name (`scan.tif [C2 T5]`); sorting keeps time points in
order. A MATLAB cell array is described as a time series (`T` + the element's axes; a v5 file is
read for that, `inspect_volume(deep=True)`).

Not done: changing the choice of a frame already in the list (remove and add again); a choice of the
variable / dataset of a `.mat` or HDF5 file that holds several (`mat_key` from a script only).

### A4. Vendor formats (done, see the limits)

`io/vendor_readers.py`, dispatched from `io/readers.py`; `pip install "al-dvc[microscopy]"`. Each
format was run on public sample files (listed in `tests/test_vendor_readers.py`, which skips those
tests without `AL_DVC_SAMPLE_DIR`). Lazy except `.oir`. Unverified for lack of a sample: `.nd2` with
z and several channels, `.oir` with a channel axis, a microscope-written `.oif`, Airyscan / pyramid
`.czi`. OME-Zarr is not done (zarr is not a dependency, and a directory format collides with the
slice-folder and DICOM-folder detection).

Hard dependencies stay tifffile and h5py. Research 2026-12-01 (PyPI, repositories):

| format | reader | licence | note |
|---|---|---|---|
| Imaris `.ims` | h5py, documented layout | BSD | no new dependency; one dataset per time point and channel |
| Nikon `.nd2` | `nd2` | BSD-3 | Python >= 3.10; pulls dask and ome-types |
| Zeiss `.czi` | `czifile` >= 2026.3.12 | BSD-3 | Python >= 3.12 only; API marked unstable |
| Leica `.lif` | `liffile` | BSD-3 | partial reads need >= 2026.2.15 (Python >= 3.11) |
| Olympus `.oib/.oif/.oir` | `oiffile`, `oirfile` | BSD-3 | `oirfile` is Python >= 3.12, whole-image reads |
| OME-Zarr | `zarr` | MIT | optional |

Optional, imported lazily, each behind the existing "pip install X" message. Not used: `bioio`
(dropped Python 3.10, about 30 transitive packages, plugin discovery undocumented for frozen
builds), `aicspylibczi` / `bioio-czi` / `readlif` (GPL), `pylibCZIrw` (LGPL: not bundled).
Each reader needs a real sample file before it ships; none is tested without one.

## 3. Phase B — texture mask (algorithm, no GUI) (done)

`al_dvc/mask/`: `texture_level.py` (the measurement), `texture_mask.py` (parameters, regions,
segmentation), `phantoms.py` (phantoms, `dice`, `boundary_error`). `tests/test_texture_mask.py` (67
tests), `scripts/make_texture_mask_report.py` -> `reports/texture_mask.pdf` (8 pages).

As built (it departs from the first sketch, which was a union of mean and standard-deviation
hysteresis with morphology):

1. The criterion is texture energy alone. A threshold on the grey value has no natural scale and
   would flag depth that is dark but textured; the grey value only places the edge of a region that
   sits inside a sharp wall.
2. Feature size from `al_dvc.texture` on up to 8 windows of 64^3; variance in blocks of two features
   after smoothing by half a feature; blocks cut by a grey-level wall are left out; energies capped.
3. The block energies are averaged with a Gaussian of `scale` = 4 sigma; the automatic scale is the
   smallest at which the material's level is even to 0.15 (about 5 bead spacings for sparse beads).
4. Relative level = energy / the material's level (per slice with `normalise_slices`).
5. Regions: connected components below the grow threshold that reach below the seed threshold, a
   size floor, no morphology, no hole filling, every component kept. The boundary is the level
   interpolated to the voxels and thresholded (or the grey-value wall where there is one).
6. `sensitivity` moves the two thresholds: seed 0.10 .. 0.40, grow 0.40 .. 0.60 (default 0.25 / 0.50).
7. Two steps: `texture_field` (a pass over the volume, slab by slab, bounded memory) and
   `segment_field(field, params)` (no volume needed). `texture_candidates` is both.
8. `labels` is the smallest unsigned type that holds the region count (uint8 up to 255 regions).

Measured on phantoms: sparse-bead spherical void Dice 0.944, boundary error 1.4 voxels (the shipped
Otsu mask keeps 0.1 % of the material there); negative controls give no region at any sensitivity;
100 x 1024 x 1024 uint16 in 2 to 5 s with 536 MB peak. Limits: a void is found from about 1.1 scales
across; voids closer than the scale join; a patch with a fifth of the beads is taken for a void;
depth attenuation needs `normalise_slices`; 2000^3 was not run. No real data yet.

## 4. Phase C — mask tool in the GUI (done)

`gui/mask_finder.py` (`MaskFinder`, owned by `AppState.finder`: the search on a worker thread, the
candidates of the frame on screen, the user's choice), `gui/dialogs/mask_finder_dialog.py` (the tool
window the "auto" button opens: regions without texture, or the old Otsu threshold), the candidate
overlay and the pick branch in `SliceViewer`, and a `texture` kind of `MaskOp`
(`mask_editor.texture_op`: parameters, voxel size and one seed voxel per chosen region as canonical
JSON, so the operation is hashable and replays without label numbers).

* Candidates are drawn red (to exclude) or amber (found, kept); a click on a region or its row
  toggles it; while candidates show, a click never starts a drawing.
* The measurement (`texture_field`, a pass over the volume) is kept per frame and settings; moving the
  sensitivity only runs `segment_field` again, without reading the frame.
* Apply: one undoable operation. A frame without a mask gets everything but the regions (`replace`);
  a frame with a mask loses them from it (`cut`).
* Candidates belong to a frame by its identity; a change of frame or sequence drops them, and a
  search that ends on another frame is discarded.

Fixed on the way: the Otsu result is matched to its frame by identity, not by row; no shape can be
started while it is computed; the computed-region cache holds three entries and survives a replay
through several computed operations; stage names are translated.

Added after the first screenshots, for the review of candidates:

* Zoom and pan in the slice viewer (`SliceViewer.zoom_at`, `view_range`, `_window`): the wheel zooms
  at the pointer, the middle button drags, a double middle click or the *Fit* button shows everything.
  One view box for the three planes. Only the visible part of a slice is drawn, so a close view shows
  the voxels themselves; the mask tint and the candidate overlay follow. `tests/test_viewer_zoom.py`.
* An overview in the finder window: every candidate seen along z (`label_projection`, made on the
  worker thread; `overview_image`). A click goes to the region.
* Apply uses a look-up table instead of `np.isin` and draws the slices once.

Measured at 100 x 1024 x 1024 uint16: first search 2.8 to 3.6 s (worker thread), a change of
sensitivity about 1.1 s, a click on a region 120 ms, a slice step 130 ms (85 ms without candidates:
the viewer's own redraw), Apply 0.7 s the first time (0.3 s of it is a numba kernel of the lattice
preview loading), undo 0.25 s.

Not done: the search on every frame of a sequence at once (a deformed frame's own void moves; today
the mask of one frame is copied to the others or searched frame by frame); a brush to correct a
candidate's outline before applying (the drawing tools do that after).

## 5. Edge mesh refinement — not now

An octree with hanging nodes breaks the node-index contract (`n = iz*ny*nx + iy*nx + ix`) that the
FD operators, the median test, the inpainting, the plane-fit strain, the tiling, the exports and
the viewers rely on. It would not make subsets smaller; it buys node density near a boundary for
less than the 8x of halving the step everywhere. Decide with a measurement first: a spherical
cavity under uniaxial tension has a closed-form solution (Goodier), which is the collagen-void
experiment; compare step h against h/2 as a function of the distance to the cavity wall.

## 6. Phase D — teaching by painting (designed 2026-12-02, not started)

Decided with the maintainer: do it, implement it ourselves (no Weka, which is Java and GPL; no new
dependency, so the classifier is written here), and treat run time and memory as requirements that
are measured at every step, at 100 x 1024 x 1024 at least.

The idea is Trainable Weka Segmentation's: the user paints a few strokes over what must be left out
and over the material, a classifier learns from them, and the result follows the user's examples
instead of a criterion fixed in advance. It complements the texture search (which needs no input)
where the texture criterion does not fit: uneven texture, regions defined by structure.

Design:

* **Grid.** Classify the blocks of the `TextureField` (two features wide: 4 million blocks for
  10^8 voxels), not the voxels. Everything volume-sized stays what it is today.
* **Features per block** (float32, about 11): the field's `level` (so the classifier starts from what
  the texture search knows, slice normalisation included); the block mean raw and smoothed at 1, 2, 4
  blocks; the log of the block energy raw and smoothed at 1.5 and 4 blocks; the local standard
  deviation of the block mean at 2 and 4 blocks; the gradient magnitude of the mean at 2 blocks.
  The raw block energy is not kept by `texture_field` today (`var_c` is local to it): add
  `block_energy` to `TextureField`. Trees do not care about the scale of a feature, so nothing is
  standardised and any dtype works.
* **Memory rule.** Features are one `(F, nzc, nyc, nxc)` array kept with the field while the finder
  window is open: 183 MB at 4.16 M blocks. Above a budget (about 400 MB) the classification grid is
  the block grid pooled by an integer factor, and the probability is repeated back onto the block
  grid. Released when the window closes (`MaskFinder.forget`).
* **Classifier.** Extremely randomised trees, written here: about 32 trees, depth 12, a random
  threshold per candidate feature, Gini. Training in NumPy on the painted blocks (capped at a few
  thousand per class, drawn with a fixed seed so that a replay is exact). Prediction is a numba kernel
  through `al_dvc._numba_compat` over flattened trees, with a NumPy reference used by the tests
  (project rule: every kernel has one).
* **From probability to regions.** `p` (to leave out) is smoothed by one block and becomes a level:
  `dataclasses.replace(field, level=1 - p)` goes through the existing `segment_field`, so the
  boundary refinement, the size floor, the seeds, the regions, the candidate overlay, the click to
  keep or exclude and Apply are all reused unchanged, and the sensitivity slider still works.
* **Strokes.** Stored as geometry (plane, slice index, points, radius, class), rasterised on the
  slice with the editor's `_rasterise_stroke` and mapped to blocks (`voxel // block`, the last block
  takes the remainder). The texture operation's JSON carries the strokes, so `texture_region`
  replays a trained result: field, features, train (seeded), predict, segment, seeds.
* **GUI.** In the finder window: paint "leave out" / paint "keep" / erase, brush size, clear strokes.
  While a paint class is active a drag on the slices paints (it wins over the candidate pick);
  strokes are drawn on their slice (magenta: leave out, green: keep). A stroke starts a search on the
  worker thread: train, predict, segment, with the features cached.
* **Targets** at 100 x 1024 x 1024: features once, under 3 s; train under 0.3 s; predict under 0.5 s;
  about 2 s from a stroke to the new candidates, never on the UI thread.
* **Tests and report.** Phantoms where the texture criterion fails by construction (two textures of
  the same energy and different grey value; a region the user wants kept although it has no
  texture); determinism; replay; the memory rule; timings. A page added to `reports/texture_mask.pdf`
  or a report of its own.

### Phase D, done (2026-12-02): the maintainer chose option B

`mask/painted.py` `taught_level`: a component the search grows *and seeds* (its lowest level below the
seed threshold) is taken or left whole: the strokes on it decide (more "leave out" than "keep" cells),
else the classifier's mean p over it; left out, it takes the texture level in it and in a margin of
two blocks, so its outline is the search's; kept, it is no region. Components the search would not
seed (a weakly textured zone) and everything it does not grow are the classifier's (`1 - p`). Measured:
ten strokes in a void, Dice 0.925 each (the search's); "leave out" alone 0.925; two textures 0.976;
the weak zone 0.887; the kept inclusion 0.849 as the search. Statistics over the component blocks only:
0.25 s and 240 MB at the 24 M-block cap.

GUI: `MaskFinder` holds the strokes (per frame), the paint tool and the brush, and caches the texture
field, the block features and the trained probability, so a stroke costs a training and a prediction and
a new sensitivity neither; a stroke during a search is queued. `SliceViewer` paints (a left drag with a
paint tool chosen, before the candidate pick and the drawing tools), erases (a click), and draws the
strokes on their slice. The automatic-mask window has a "Teach by painting" group. `texture_op` carries
the strokes and the paint settings; `texture_region` replays them. Tests: `test_forest.py` (16),
`test_painted_mask.py` (18), `test_painted_finder.py` (9). Report: `reports/painted_mask.pdf` (8 pages).
Through the window at 100 x 1024 x 1024: 20 to 40 ms of the UI thread per stroke; candidates after
1.1 to 1.7 s (2.5 s for the first stroke); a new sensitivity 0.9 s.

### Phase D, as far as it went before the decision (kept for the record)

Built and tested: `mask/forest.py` (extremely randomised trees, numba training and prediction with
plain references that build the same forest bit for bit; 16 tests), `mask/painted.py` (strokes to
cells, block features, training, `1 - p` through `segment_field`; 15 tests),
`TextureField.block_energy`, `phantoms.two_textures`, texture operations that carry strokes and
replay them. Not started: the GUI.

Changed from the design, inside its scope:

* Every tree is grown on a class-balanced subset (all samples of the smaller class, as many of the
  larger). Class weights alone left a rare class almost unseen (recall 0.3 against an ideal 0.84 at
  50 to 1 with overlapping classes); balanced subsets give 0.83.
* A stroke paints a cell when it covers at least half of the cell's footprint on its slice (or half of
  what its best cell gets, for a narrow brush on a coarse grid), not when it touches any voxel of it:
  a stroke painted up to a wall made the region 1.58 times too large.
* The pooled means accumulate in float32 (the float64 temporaries took the feature step over its
  budget at 24 M blocks).

Measured at 100 x 1024 x 1024 uint16: block features 0.06 to 0.12 s (0.4 to 0.8 M blocks); train 0.01 s;
predict 0.03 to 0.04 s; a stroke to new candidates 0.47 to 0.73 s, most of it the existing full
resolution step of `segment_field`. At the block-grid cap (24 M blocks, pooled by 2): features 0.89 s,
peak 324 MB, kept 132 MB; predict, smoothing and mapping back 0.76 s.

The problem, and the decision it needs: with `1 - p` as the level (the design), the outline of a
textureless region (a void) depends on where the strokes fall, because a classifier puts its
boundary between the examples it has and the examples are far from the wall. On a void among sparse
beads, ten strokes at different places in the void (two strokes of material far away) gave Dice 0.78
to 0.91, median 0.82, where the texture search alone gives 0.925; painting only "leave out" gave 0.74;
the half-coverage rule and the choice of features move the error between cases without removing it
(eleven variants tried). Proposed (B): where the texture search itself finds a textureless component,
the painting only decides whether that component is left out (mean `p` over it above one half) and
its outline stays the search's; everywhere else (two textures of the same energy, textured regions)
`1 - p` decides as designed. Prototype: Dice 0.925 for all ten strokes, the stroke to the wall and
"leave out" alone; two textures 0.973 as before; the kept inclusion 0.849 as the search. The price: a
textureless component is taken or left whole; painting cannot cut a void in two. One test,
`test_painting_does_about_as_well_as_the_search_where_the_search_works`, fails under the design and
is left failing until this is decided.

## 7. State of the working tree (2026-12-02)

Nothing is committed. Last full run of the tests: 780 passed, 21 skipped, before the zoom, the
overview and `tests/test_texture_mask.py` existed; since then the files touched were run one by one
(`test_mask_finder`, `test_viewer_zoom`, `test_import_dialog`, `test_texture_mask`, `test_i18n`,
`test_roi_tools`, `test_mask_tools`, `test_mask_editor`, the io tests) and pass. Run the whole suite
before anything else.

Still to write: the user guide's section on the automatic mask and on zoom, the changelog entries
for the mask tool, the zoom and `al_dvc.mask`. Open from earlier: the relaxed bound in
`tests/test_noise_hessian.py` awaits the maintainer's word; the reports and tutorials that still
describe the cubic interpolation as the default; a slight widening of a region's outline next to the
border of the volume, seen in a screenshot and not investigated.

Vendor sample files (public, about 230 MB) and the translation sources are in the session's
scratchpad, which a reboot may clear; `AL_DVC_SAMPLE_DIR` points the vendor tests at the samples.
