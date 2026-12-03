# Changelog

All notable changes to pyALDVC are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

## [1.4.1] - 2026-12-02

### Changed
- **"Split at boundaries" is now "Window splitting", in the Subset & search section.** It decides what a
  subset at a hole, a crack or the region edge correlates, and was easy to miss under the folded
  *Advanced* section. It is on by default, as before; the tooltip says what *off* does (every in-mask
  voxel of the subset is used, material on the far side of a hole or crack included).
- **The automatic mask always evens out the brightness of the slices;** the check box is gone. Without it a
  confocal stack that darkens with depth gave a void Dice of 0.04 and left out 21 % of the material; with it,
  0.82 and 0.15 %. On CT scans it changes next to nothing (five volumes identical, one 0.90 -> 0.86). Scripts
  keep `TextureMaskParams(normalise_slices=...)`.

## [1.4.0] - 2026-12-02

### Added
- **The automatic mask finds regions smaller than its scale.** The scale at which the material's texture
  is even can be several times a void (a 20-voxel pore at a 57-voxel scale), which averaged the void
  away. The search now also looks at a ladder of smaller scales, each judged against the material at
  that same scale, and draws each region's outline at a finer one (`al_dvc.mask.multiscale`,
  `TextureMaskParams.multiscale`, on by default). On real volumes with known truths: a spherical void
  in a confocal collagen gel, the air around a CT cylinder and the pores of a synthetic block are now
  found (none were at default settings); the negative controls stay clean. A new detection setting
  reuses what was measured and takes about a second. Teaching by painting keeps these regions, and a
  stroke on one decides it. For scripts: `texture_candidates` now measures the volume twice by default
  (`TextureMaskParams(multiscale=False)` for the former search); mask operations saved before replay
  exactly as they were made.

### Changed
- **The automatic-mask window is a guided, self-contained tool.** It has its own slices (zoom, pan,
  painting), four numbered steps (find, check, teach with a brush, apply) in a column that fits the
  screen, a line that says what to do next, and the frame the result goes to in its title. Teaching
  by painting learns when you press *Learn from the strokes* (or after every stroke, if chosen); the
  brush shows as a circle of its size. *Copy this mask to all frames* follows an apply.
- **Mask entries moved to the region-of-interest section:** *Find untrackable regions...* replaces the
  wand icon, and *Load mask...* (formerly *Set mask...* under the volume list) sits next to *Save mask...*.

### Fixed
- **The Windows bundle of 1.3.0 was not released: its 3-D view still lacked the VTK modules.** The list of the
  modules to bundle came from a probe that rendered a scene before it imported pyvista's lazy modules; the
  GitHub Windows runners cannot render (no OpenGL 3.2), the probe failed, the build went on without the
  modules and printed why where the build log hid it. 1.3.0's stricter self-test caught it and the bundle
  was not attached. The imports are now a probe of their own that must succeed (the build stops otherwise),
  the render probe is optional, and the build log shows the spec's notes. The self-test renders in a child
  process (`--render-probe`): VTK crashes rather than fails on a machine without OpenGL 3.2, which took the
  whole self-test down on the runner; a render that cannot be done there is reported, and the modules are
  still all checked.

## [1.3.0] - 2026-12-02

### Added
- **Files that hold more than one volume.** `load_volume(path, channel=, time=, scene=)` reads one
  channel, time point or scene (counted from 0), and `inspect_volume(path)` tells from the header what a
  file holds: its axes, the channels and their names, the time points, the voxel size it records.
  ImageJ hyperstacks and OME-TIFF are read with the axes they record, and only the pages of the selected
  channel and time point are decoded; HDF5 and MATLAB v7.3 files read one hyperslab; a large `.npy` is
  memory-mapped. An array that does not name its axes has its channel axis guessed from the shape
  (`axes="TZCYX"` overrides), and a MATLAB cell array of volumes is a time series. `FileVolumeProvider`
  takes one set of reader options per volume, so the time points of one file can be the frames of a
  sequence; in the application every frame carries its options, through a run, a session and a batch.
- **Import dialog.** Adding a file that holds several channels, time points or scenes, or whose axes had
  to be guessed, opens a dialog that says what the file holds and shows a slice of what the choice reads.
  It asks for the channel, the scene and the time points (one, or every time point as a frame: one
  time-lapse file becomes the sequence), lets the axis letters be corrected (a z-stack saved as a time
  series is one click) and offers the voxel size the file records for the parameters. The other files
  added with it can take the same choice. A plain stack is added as before, without a dialog; so is every
  file when there is no display. The volume list shows which channel and time point a frame is
  (`scan.czi [C2 T5]`) and keeps the time points of a file in order when it is sorted.
- **Microscope formats.** Imaris `.ims` (through h5py, nothing to install), Nikon `.nd2`, Zeiss `.czi`,
  Leica `.lif`, Olympus `.oib` / `.oif` / `.oir` are read with their channel names, voxel size and scenes
  (LIF images, CZI scenes, ND2 positions, tiles), one chosen volume at a time except `.oir`.
  `pip install "al-dvc[microscopy]"` installs the readers (`nd2`, `czifile`, `liffile`, `oiffile`,
  `oirfile`, all BSD, and `hdf5plugin` for LZ4-compressed Imaris files); a missing one is named when such
  a file is opened. `.czi` and `.oir` need Python 3.12 or newer. Each reader was run on public sample
  files of its format (`tests/test_vendor_readers.py` lists them; the tests that need them skip without
  `AL_DVC_SAMPLE_DIR`). Not verified for lack of a sample: an `.nd2` with both a z-stack and several
  channels, an `.oir` with a channel axis, a microscope-written `.oif`, Airyscan and pyramid `.czi`.
- **A MATLAB cell array of volumes is described as a time series.** `inspect_volume` reads the count and
  the size of the volumes from a v7.3 file's header; a v5 file has to be read for that
  (`inspect_volume(path, deep=True)`, which the import dialog does), so FIDVC's `vol{1}`, `vol{2}` open in
  the import dialog like any time-lapse file.
- **Automatic mask of the regions that cannot be tracked.** The mask toolbar's automatic-mask button opens
  a tool window. Its new search finds the regions without texture -- a void or an inclusion among the
  beads, a bright but uniform inclusion, a destroyed zone -- from the local texture energy, not from the
  grey value, and proposes every one it finds: they are drawn on the slices (red: to be excluded, amber:
  kept), a click on a region or on its row switches it, and a picture of every region seen along z leads
  to each. *Apply to the mask* adds one undoable operation; it stores its settings and a voxel inside each
  chosen region, so a session rebuilds it exactly. A sensitivity slider redraws the regions in about a
  second without reading the volume again; a confocal stack that gets darker with depth can have its
  slices evened out first. The search runs in the background and can be cancelled: on a 1024 x 1024 x 100
  stack it takes 3 to 4 s and about 0.5 GB on top of the volume. The intensity threshold the button ran
  before is the window's second search, with its two clean-ups now optional.
- **`al_dvc.mask`.** `texture_candidates(volume, voxel_size, params)` returns a label volume of the
  candidate regions and one `Region` per label (size, bounding box, a seed voxel, whether it touches the
  border, dark or flat, whether it is suggested); `result.mask(exclude)` is the mask without them, and
  `regions_at(labels, seeds)` finds the regions again in a replay. `texture_field` (the pass over the
  volume) and `segment_field` (the regions for a sensitivity) are the two halves. Any dtype, anisotropic
  voxels, NaN, memory-mapped volumes; memory bounded by slabs, not by the size of the volume.
  `reports/texture_mask.pdf` (`scripts/make_texture_mask_report.py`) shows it on synthetic phantoms: a
  spherical void among sparse beads is found with Dice 0.94 and a mean boundary error of 1.4 voxels, where
  the intensity threshold keeps 0.1 % of the material; fully textured volumes give no region at any
  sensitivity. Limits it states: a region must be about one analysis scale across (about five bead
  spacings for sparse beads), two regions closer than the scale join, a patch with a fifth of the beads
  is taken for a void, depth attenuation needs the slice normalisation. Not yet tried on real data.
- **Teaching the automatic mask by painting.** In the automatic-mask window, *Leave out* and *Keep* brushes
  paint strokes on the slices; every stroke trains a classifier on the strokes so far and the candidate
  regions follow, for the cases the texture criterion cannot decide: two textures of the same energy and
  different grey value, a textureless inclusion to keep, a weakly textured zone. The classifier is written
  here (`al_dvc.mask.forest`: extremely randomised trees, a class-balanced subset per tree, numba kernels
  with plain references that build the same forest bit for bit; no new dependency) and works on the blocks
  of the texture field with eleven features per block, within a 400 MB feature budget. A textureless region
  the texture search finds itself keeps the search's outline and the strokes on it decide whether it is
  left out: learnt from strokes, a void's outline moved with the strokes (Dice 0.78 to 0.92 over ten
  strokes, against 0.925 for the search), taken whole it does not. On a two-texture phantom the search
  finds nothing and three strokes find the region with Dice 0.976. At 100 x 1024 x 1024 the window spends
  20 to 40 ms per stroke, the regions follow in 1.1 to 1.7 s (2.5 s for the first stroke, which measures
  the texture). The strokes are stored in the mask operation, so a session replays them exactly.
  `al_dvc.mask.painted.painted_candidates(volume, strokes=...)` does the same from a script;
  `reports/painted_mask.pdf` (`scripts/make_painted_mask_report.py`) shows the cases, the choice of the
  search's outline, the classifier, the memory rule and the timings. `TextureField` keeps the block energy
  (`block_energy`) the features are made from.
- **Zoom and pan on the slices.** The wheel zooms about the pointer, the middle button drags, a double
  middle click or the new *Fit* button shows the whole slices. The three planes share one view box. Only
  the visible part of a slice is drawn, so a close view shows every voxel instead of a decimated picture;
  the mask, the candidate regions and the drawing tools follow the zoom.

### Changed
- **A volume is no longer picked out of a file without a word.** A 4-D array used to be reduced to the
  first entry of its first or last axis when that axis had 1, 3 or 4 entries, silently, and anything
  else was an error. The first channel and time point are still the default, and the log now says once
  per file which was taken; two channels, `ZCYX` order and five axes are read. A colour (RGB) TIFF stack
  is read as its luminance, as slice folders always were; it used to give the red sample.
- **MATLAB v7.3 files** are read one variable at a time (every variable used to be loaded to pick one),
  and a v7.3 cell array (`vol{1}`) is read; it used to fail.
- **The default sub-voxel interpolation is the cubic B-spline** (`interp_method="bspline"`, was `"cubic"`).
  The deformed volume is sampled through its pre-filtered B-spline coefficients, which costs one more
  float32 array of the deformed volume (4 bytes per voxel; `memory_model` and the memory line of the GUI
  count it). `interp_method="cubic"` is the Keys cubic convolution of the MATLAB ALDVC, as before. A saved
  session or a configuration that names its interpolation keeps it; one that does not now gets the B-spline.

### Fixed
- **Manual colour range of a nearly uniform field.** Switching the post-processing window from the automatic
  to the manual range copied the limits into boxes with four decimals; a strain field uniform to 1e-5 (limits
  0.009957 and 0.010005) became 0.0100 to 0.0100. The boxes now take as many decimals as the span needs.
- **A field computed at a node step of 1 voxel looked like one flat colour.** The node grid on the slices drew a
  line at every voxel and covered the field; only the edges of the region showed its colours. The grid is now
  drawn only where its lines are at least 5 pixels apart on screen, and the status line says when it is
  hidden; zoomed in far enough, it comes back. The computation itself was right at every step.
- **It was easy to draw the region of interest on the wrong frame.** Drawing goes to the frame on screen, and
  a mask on a deformed frame only hides that frame's voxels from the correlation; the region of interest is
  the mask of frame 0. The mask toolbar now says which frame a drawing goes to, in the warning colour when it
  is not the reference.
- **The 3-D view did not start in the portable Windows version 1.2.1** ("pyvista not available: Cannot import
  name 'vtkImageEllipsoidSource' from 'vtkmodules.vtkImagingSources'"). pyvista 0.48 imports most VTK modules
  on the first use of one of their classes; the bundle collected only the modules one test scene loaded and
  lacked 33 of the 49 pyvista may load. The build now imports every module of pyvista's own list
  (`pyvista._vtk`) when it collects them (67 VTK modules instead of 26). The self-test treated pyvista as
  optional and reported the failure as passed, so the release check let the bundle through: pyvista is a
  required dependency, and the self-test now fails when it cannot be imported or when any of those modules
  is missing. The pip installation was not affected.
- **Automatic mask (intensity threshold).** Its result was matched to the frame by its row, so a frame
  removed or reordered while it was computed could receive another frame's mask; it is now matched by the
  frame's identity. A shape could be drawn while it was computed and was then lost under the result; the
  slices refuse to start one until it is done. Undoing an operation after two computed ones (threshold,
  texture) computed the earlier one again on the UI thread; three computed regions are now kept for
  replays. The stage names it shows are translated.
- **CI aborted at exit on Python 3.10 with PySide6 6.12.0.** Every test passed, then the process stopped with
  "Fatal Python error: none_dealloc: deallocating None" while Python shut down. PySide6 6.12.0 releases
  `None` once too often; on Python 3.10 and 3.11, where `None` is not yet immortal, a process that switched
  the theme with several windows open (`tests/test_theme.py`, run in one process) aborts when it exits.
  Reproduced on Ubuntu with Python 3.10: PySide6 6.12.0 aborts, 6.11.2 exits cleanly with the same numba,
  VTK and NumPy. Python 3.10 and 3.11 now install PySide6 below 6.12; Python 3.12 and later are not
  affected and keep the latest.

## [1.2.1] - 2026-10-21

### Changed
- **Website and README brought up to 1.2.0.** The features now name what 1.1.0 and 1.2.0 added: the light
  theme, node points and nested iso-surfaces with a cut-away in the 3-D view, PNG frames as a recording
  format, and sessions that keep the results and find moved projects. The "New in 0.10" tag is gone; strain
  is computed in the post-processing window (not "its own window"); the statistics screenshot is the
  *Analysis* tab. The README's accuracy table has the website's rows (translation and 2 % strain apart, GPU
  against CPU added) and the hydrogel run time reads 71 s in both. The application screenshots on the
  website are captured again with 1.2.0 (`scripts/make_site_screens.py`).
- **Package metadata.** The PyPI summary names the software as the citation does ("pyALDVC: Augmented
  Lagrangian Digital Volume Correlation in Python") instead of "AL-DVC ... (3D)"; Jin Yang is listed as an
  author, as in `CITATION.cff` and the licence, and the contact e-mail is the maintainer's;
  `confocal-microscopy` joins the keywords. `CITATION.cff`
  no longer lists the DOI of version 0.9.0 (the concept DOI resolves to the latest release) and gives the
  website.

## [1.2.0] - 2026-09-24

### Added
- **A session keeps everything after a computation.** *Save session* now stores the results of the run (every
  frame: displacement, gradients, local pass, initial guess, ZNCC, uncertainty, status and outlier flags, mesh,
  the parameters used) and which volume each result belongs to, the strain computed in the post-processing
  window with its settings, the statistics (regions, fit region, the motion removed in the views, every
  setting), the texture analysis (region, centre, cube, sweep settings, autocorrelation and RVE results, plot
  settings), the display (field, frame, colour map and range, overlay, slice positions, layout, background,
  grid, subset, mask tint), the 3-D view (mode, surfaces, cut-away, warp, arrows, slices, background, camera,
  animation) and which windows were open. *Open session* restores all of it without recomputing: the run
  state is *done* (export, post-processing and 3-D view available), the post-processing window shows the
  saved strain, the statistics the saved regions and correction, and the session opens without unsaved
  changes. Arrays come back bit for bit, dtypes included.
- **Moved projects are found again.** A session refers to every volume by its path, its path relative to the
  session file and a fingerprint (name, size, shape). Opening looks where the file was, at the same place
  relative to the session, in a folder next to it named like the old one and in the session's folder, then
  applies the move of one volume to the others; a file elsewhere is used only when its name and size match.
  Volumes still missing make the window ask once for their folder. Volumes that stay missing are kept in the
  list, marked, and everything else is restored; views that need the grey values say what is missing and how
  to fix it. The output folder and the exported archive are resolved the same way.
- Saving and opening run in the background with a progress bar in the status bar; the window stays usable.
  A session file dropped on the window opens it.
- `al_dvc.io.session_serialize` (a faithful archive of any result record: arrays deduplicated, dtypes and
  memory order kept, `allow_pickle=False`), `al_dvc.io.session_bundle` and `al_dvc.io.session_paths`, usable
  without the application (the user guide shows how to read the result of a session from a script).
- `scripts/make_session_report.py` writes `reports/session.pdf`: what is saved, the round trip of a completed
  run (largest difference of every array: 0), the moved-project scenarios, sizes and times against nodes x
  frames, the longest pause of the window while a large session is saved and opened, mask storage, and the
  main and post-processing windows before saving and after reopening.

### Changed
- **Session format 3.** A `.aldvc` file is now a zip bundle: `session.json` (readable settings), `results.npz`,
  `masks.npz`, `texture.npz`. It is written to a temporary file and moved over the old one when complete, so a
  failed save leaves the previous file intact. Sessions of pyALDVC 1.1.0 and earlier (JSON, drawn masks in a
  `<name>_masks` folder) still open, moved or not, and are saved in the new format; a session from a newer
  pyALDVC is refused with a message.
- Masks are stored in the session (every distinct composed mask once, bit-packed), no longer as files in a
  `<name>_masks` folder beside it.
- A finished run, a strain computation and a texture analysis now count as unsaved changes: closing or
  replacing the session offers to save them.
- A batch run reads its sessions without their results and finds moved volumes as the window does;
  `al-dvc stats --regions` reads the regions from sessions of every format.

### Fixed
- Opening a session whose files had been moved showed nothing: the volumes are now searched for (see above)
  and the results, masks and settings are restored even while volumes are missing.
- Results were never restored from a session (the console said so); they are now part of it.
- The overlay switch and the slice positions of the main window were not saved with a session.

## [1.1.0] - 2026-09-24

### Added
- **Several iso-surfaces in the 3-D view.** In the *Iso-surface* mode, *Surfaces* (1 to 10) draws that many
  nested surfaces spread evenly over the colour range, at `lo + k/(n+1) (hi - lo)` (0 to 120 with 5 surfaces:
  20, 40, 60, 80, 100), each in the colour of its value on the colour bar; the status line lists the levels.
  *Iso level* still places a single surface and is greyed out while several are drawn. From a script:
  `SceneOptions(mode="surface", iso_levels=5)`; `SceneInfo.iso_levels` holds the levels drawn.
- **Cut away a quarter.** Removes the quarter of the iso-surfaces that faces the camera, split at the centre of
  the node grid in x and y, so the inner surfaces can be seen. The quarter is an option of the scene, not read
  from the camera: the view takes it from the camera row (and from a mouse turn, once the mouse is released),
  and an orbit keeps it, so the cut turns with the object. From a script: `iso_cutaway=True` with
  `cutaway_quadrant`, the signs of x and y of the removed quarter; the default `(1, 1)` faces the isometric
  camera and `facing_quadrant(camera)` gives the one facing any camera.
- **The 3-D view report** (`scripts/make_view3d_report.py`) has pages on the nested iso-surfaces of a rotation,
  the cut-away from several cameras, and the drawing at full opacity before and after the fix below.
- **A light theme and a Settings menu.** *Settings > Theme* switches between *Dark* (the default, unchanged)
  and *Light* at once, without a restart: a white window with light grey side columns, white slice and chart
  canvases with black ticks, labels, spines and titles, dark icons and spin-box arrows, the indigo accent kept,
  and a tinted selection in tables. Every open window follows (post-processing, texture, guide, export,
  batch); the 3-D view and the texture plots switch their background too, unless one was picked by hand. The
  choice is saved (`ui/theme`) and applied before the window opens; `PYALDVC_THEME` overrides it for scripts.
  `scripts/make_theme_report.py` writes `reports/theme.pdf` (every window in both themes, switch timings).

### Changed
- **Language and notifications moved to Settings.** The *Language* submenu and *Notify when a task finishes*
  left the *View* menu for the new *Settings* menu; they work and are saved as before. *View* keeps the
  columns and the layout.
- **The slice viewer's node count and configuration note moved under the sliders.** The line with the node
  grid (nodes, subset, overlap) and the note on the background's configuration now form a status line under
  the sliders, like the 3-D view's, and end in "..." when the window is narrow (the whole text is in the
  tooltip). The controls above the slices read *Background*, *Layout*, *Same scale*, then *Show grid* and
  *Show subset* at the right, as in pyALDIC.
- **The centre column starts 20 px wider** (the right column at its minimum of 340 px), so the viewer's
  controls fit on one line in the default 1440 px window.
- **The README, the website and the user guide say how to update** an install made with pip:
  `pip install --upgrade al-dvc`, or `pip install --upgrade "al-dvc[gpu]"` for the GPU flavour.

### Fixed
- **Controls drawn over each other.** In the default 1440 px window, and in smaller ones, the viewer's row of
  controls (check-box texts cut off, the configuration note drawn across the *Background* list) and the 3-D
  view's camera and animation rows (labels touching their boxes, the speed unit cut) were squeezed; the
  viewer's row was, with its long node-grid line, even in a full-HD window. Those rows now wrap onto a second
  line when they run out of room and stay on one line otherwise (a new flow layout,
  `al_dvc.gui.flow_layout`); nothing is squeezed down to the smallest window of 1200 px, which
  `tests/test_flow_layout.py` checks at 1200, 1440 and 1920 px.
- **The post-processing window's fit-window row was cut.** The three widths overlapped and *Cube* showed as
  "(" at any window size: the row did not fit beside its label. It now goes under its label.
- **The viewer's Background list cut "Reference (frame 0)".** It took its width before any frame was loaded;
  it follows its entries now.
- **Running the tests or the report scripts overwrote the user's settings.** The window layout, the recent
  sessions (cleared by a test) and toggles such as natural sorting were kept in a store that ignored the tests'
  temporary folder, and the report and screenshot scripts wrote every store. That store now follows the same
  redirect (`al_dvc.gui.settings_store`), and every offscreen run (tests, report and screenshot scripts) keeps
  its settings in a temporary folder of its own. The application itself reads and writes the same place as
  before, so no setting is lost.
- **The texture plots' toolbar icons were black on the dark background.** matplotlib chose them before the
  stylesheet reached the toolbar. They are now drawn in the theme's text colour, light in the dark theme and
  dark in the light one, from matplotlib's own images: matplotlib 3.11 picks the colour itself at every paint
  and would draw white icons on the light theme's white window.
- **Iso-surfaces, the deformed lattice and the node points were drawn translucent at full opacity.** Every
  field was given a transparent colour for unmeasured nodes, and such a colour puts the whole mesh into VTK's
  translucent pass whether it holds an unmeasured node or not: nested surfaces and the far faces of the deformed
  lattice blended through the near ones (the centre of the hydrogel's indentation dimple looked dark red instead
  of dark purple). Only the field slices, which hold unmeasured nodes outside the region of interest, keep that
  colour, and their pictures are unchanged pixel for pixel. The 3-D view draws with the results panel's
  *Overlay opacity*; set it to 1 for opaque surfaces.

## [1.0.1] - 2026-09-24

### Changed
- **One entry to the post-processing window.** Strain and statistics are two tabs of one window, but the
  results panel had two buttons at different levels (*Strain post-processing...* highlighted, *Statistics...*
  plain) and the Analysis menu two items. Both are now one *Post-processing...* (Ctrl+T), as in pyALDIC,
  next to *Texture analysis...*; the window opens on the tab last shown, the strain tab the first time.
- **The compute backend line says why the CPU runs.** It showed a raw exception, e.g. `CPU only
  (ModuleNotFoundError: No module named 'numba.cuda')`. It now reads, in the parameter panel: the portable
  version, CPU-only by design, with the pip command for NVIDIA GPU acceleration; GPU acceleration not installed,
  with the same command; no NVIDIA GPU or driver found; or the GPU backend did not start, with the technical
  reason in the tooltip and the console. The status bar shows `CPU` or `GPU: <name>`, and the self-test uses
  the same words (a GPU backend that is installed but does not start still fails it).
- **README**: the first heading is the full name of the software, with the website's headline below it;
  the portable bundle's line says it is CPU-only and how to get GPU acceleration.

### Fixed
- **No occupancy warning on the console when the GPU is probed.** numba-cuda highlights its warning text
  with a terminal escape sequence, so the filter on the message never matched; it now allows one.
- **Website screenshots** show the current results column (`scripts/make_site_screens.py`, which can also
  capture the main window before the run, with the panels' rectangles, for annotated figures).

## [1.0.0] - 2026-09-24

The first stable release: the method, the application, the command line and the library are complete for
the analyses pyALDVC was built for, and the results agree with the MATLAB ALDVC. The project now has a website,
https://zachtong.github.io/pyALDVC/, with case studies and the principles behind each tool.

### Added
- **The project website** (`site/`, published by `.github/workflows/pages.yml`): cases on DVC Challenge 2.0
  data (foam compression by micro-CT, hydrogel indentation by confocal microscopy, a synthetic rigid-body
  rotation), the features, how the method, tracking, texture analysis, error analysis and rigid-body removal
  work, the application, accuracy and speed, install and citation. Its media and figures are generated by
  `scripts/make_site_media.py`, `make_site_figures.py` and `make_site_screens.py`.
- **A redesigned README** in the website's style, with a link to the website at the top: result animations, the
  key numbers, a case gallery, the features, how it works, install and citation; the full guide stays in
  `docs/user_guide.md`. Its buttons and numbers strip are drawn with the site's style sheet by
  `scripts/make_readme_images.py`.

### Changed
- **The noise-corrected Gauss-Newton steps are an advanced option, off by default.** They halve the
  subset iterations on noisy scans with the same answer, but assume that both scans carry comparable
  noise; with a clearly cleaner reference -- an averaged scan, or synthetic noise added to a copy of
  the reference as in the DVC Challenge noise-floor test -- they over-correct and many subsets stopped
  without converging (static test with 2 % noise in the deformed scan only: 52 % of the nodes converged
  with AL-DVC and 10 % with Local DVC alone, instead of 100 %). The MATLAB ALDVC has no such step.
  *Advanced > Noise-corrected steps* turns them on and says when they apply. Sessions saved by an
  earlier version open with them off and say so; to reproduce their results, or to resume checkpoints
  written by an earlier version (the application would otherwise start such a run over), tick the option
  first. On the confocal example (1024 x 1024 x 306 voxels, 79,200 nodes) the default run takes 34 s on
  an RTX 5090 and 5.0 min on a 24-core CPU (about 32 s and 4.0 min with the option on), and slightly
  more nodes converge with it off.

## [0.10.0] - 2026-09-23

### Added
- **Statistics of results** (`al_dvc.analysis`, the *Analysis* tab, `al-dvc stats`), phase 1 of
  `docs/plans/2026-09-23-result-statistics.md`. Per field and frame: nodes used, mean, standard
  deviation (population, as the DVC Challenge 2.0 paper), median, robust standard deviation, 5th/95th
  percentiles, min, max, RMS. Nodes: measured ones by default (converged, not rejected by the median
  test), with a ZNCC floor, edge layers and cut subsets as options and the count each rule removed.
  Rigid-body motion: translation, rigid (exact weighted Kabsch in physical units, reflection-guarded) or
  affine, removed as a view -- the stored result never changes -- with the strain recomputed from
  `R^T (I + H) - I`, exact because the plane fit is linear. Noise floor of a static or known-translation
  pair in the paper's definitions (bias, noise floor, `u_rms`), after a rigid fit too, strain precision
  (mean, std, MAER/SDER), the virtual strain gauge size (iDICs GPG Eq. 7.3) and, with several static
  frames, the spatial and temporal standard deviations. The homogeneous deformation of the region (affine
  fit, polar decomposition) beside the mean of the nodal strains. Series over frames, histograms,
  CSV/JSON/PNG exports that record their definitions. `reports/statistics.pdf`
  (`scripts/make_statistics_report.py`).
- **Regions, profiles, an extensometer and confidence intervals** (phase 2 of the statistics plan).
  Regions -- box, sphere, cylinder, slab, or a rectangle, ellipse or polygon drawn on a slice and
  extruded through the node grid -- named, coloured, outlined on the slices, compared in a table and a
  chart, and saved with the session. The motion can be fitted over one region (a grip) and removed from
  the whole field. The 95 % confidence interval of each mean from the effective number of independent
  nodes (autocorrelation of the field minus its plane, corrected for the removed plane and summed with a
  fitted tail; covers 91-95 % on simulated correlated noise). Series per region with a gap threshold;
  layer profiles along x, y or z; a line sampled between two points in every frame, with the field at
  its ends and a virtual extensometer (`L/L0 - 1`, blind to rigid motion). CSV files for each; `al-dvc
  stats --regions --region --fit-region --compare --ci`.
- **The corrected field in the main window and the exports.** *Also in the main window and exports*
  shows the field with the motion removed on the slices and in the 3-D view and writes it to CSV,
  ParaView, the images and the report, with a badge (*As measured* turns it off) and a
  `<basename>_correction.json`; npz and mat keep the result as measured.
- **Results record the median-test outliers** (`FrameResult.outlier`): nodes that converged but were
  rejected and replaced. Saved in checkpoints, `.npz` and `.mat`. `result_from_npz` rebuilds a full
  result from an archive.

### Changed
- **The strain window is the post-processing window**, with a *Strain* and an *Analysis* tab; the two
  show the same frame.

### Fixed
- **Small rotations are measured to full precision.** The local rotation angle came from
  `arccos((tr R - 1) / 2)`, which loses half the digits near zero (1e-4 deg read with a 4e-5 relative
  error); it is `atan2` of the axial vector and the cosine now.
- **The 3-D view placed the field in voxels and everything else in physical units**, so with a voxel
  size other than 1 the field floated off the slices, the outline and the volume planes.
- **The length unit belongs to the voxel size.** A voxel size with the unit still "voxel" labelled every
  length in voxels; the parameter panel now asks for the unit, a run refuses to start without it, and
  older results with that pair label their lengths "?".
- **The converged fraction counts the region's nodes only.** Nodes outside the region of interest never
  had a subset to converge; counting them made a clean run read as 60 % converged (run summary, results
  panel, batch table, self-test).
- **The strain window listed det F and the rotation twice.**

## [0.9.1] - 2026-09-23

### Changed
- **The automatic mask no longer freezes the window.** The Otsu threshold, hole filling and
  largest-component pass ran on the UI thread: past a few hundred voxels an edge the window hung for
  tens of seconds and nothing could be cancelled. They run on a worker thread now, the button reads
  *Cancel* meanwhile (a cancel lands at the next stage, since SciPy's fill and label run to
  completion), the other edits wait, and the result enters the drawing history as an ordinary
  operation -- undo works, and an undo of a later operation reuses the computed region instead of
  computing the threshold again on the UI thread. A result for a frame the user has since left is
  discarded rather than applied to the wrong frame, and closing the window waits for the job like
  every other. The memory it uses is unchanged (`docs/large_volume_limits.md`, section 4).
- **Saving a mask no longer freezes the window either.** The write ran on the UI thread with no
  feedback. It runs on a worker thread now, the *Save mask* button waits for it, and the file holds
  the mask as it was when the save started: a drawing made meanwhile is kept, and the editor's
  history is only restarted when nothing was drawn. A contiguous boolean mask is written through a
  uint8 view, so nothing volume-sized is allocated for the conversion. No cancel, by design -- a
  half-written file is worse than a wait.
- **A batch run streams its frames from disk.** The batch loaded every volume and every mask of a
  session into memory before the run started, while the interactive run had long been reading them
  through the streaming provider with two normalised frames resident -- so a session of N frames
  cost N frames of memory before the first correlation. `session_provider` now hands the run a
  `FileVolumeProvider`; mask files stream with it, and a drawn mask is rebuilt from its operations
  up front (a threshold operation needs the intensities), reading that frame once and keeping only
  the boolean mask.
- **`para.tile_local` has a control in the parameter panel.** A *Local-step tile* spin box in the
  performance section (0 = off), and the memory line says when the local steps are boxed. The two
  margins stay config-file settings.
- **`al-dvc` alone opens the application**, as pyALDIC's `al-dic` opens its window. `al-dvc
  session.aldvc` opens a saved session in it and `al-dvc --self-test` checks the installation; the
  commands (`al-dvc run`, `batch`, `texture`, ...) are unchanged, and `al-dvc-gui` keeps working for
  shortcuts made with 0.9. On a Linux machine without a display (an SSH session on a cluster) `al-dvc`
  alone lists the commands instead of letting Qt abort.

### Fixed
- **The GPU backend started on NumPy 2.5 as the CPU one, silently.** numba-cuda 0.30.4, the latest
  release, registers an overload for `np.row_stack` when it compiles a kernel, and NumPy 2.5 removed
  `np.row_stack` (numba itself guards the same line; numba-cuda does not yet). A fresh
  `pip install "al-dvc[gpu]"` resolves NumPy 2.5, so on an RTX 5090 every run fell back to the CPU
  kernels while the self-test reported `[ok] Compute backend: CPU kernels` -- with a hint to install the
  extra that was installed. The `[gpu]` extra now requires `numpy<2.5` until numba-cuda guards the line.
- **The self-test fails a GPU backend that is installed but does not start.** The probe now says why the
  backend is off -- numba-cuda missing, no CUDA device or driver, or a device whose CUDA stack failed --
  and only the last is a failure: a machine without a GPU still passes on the CPU kernels. The failure
  names the NumPy 2.5 cause and its fix when that is the reason.
- **The GPU occupancy warning is silenced again.** numba-cuda raises its own `NumbaPerformanceWarning`
  class, so the filter on numba's class let "Grid size 1 will likely result in GPU under-utilization"
  through onto the console of every small run and of the self-test. The message itself is filtered now.
- **Volumes of different sizes are caught when they are added, not when the run reaches them.** The
  window recorded only the file paths, and the streaming provider checked a frame when the run read
  it: on a micro-CT sequence of 1856-slice scans with one of 1857, the run failed 2 min 25 s in, after
  the first frame had been solved. `read_volume_shape()` now sizes a volume from its file header alone
  (TIFF, NumPy, HDF5, MATLAB v5 and v7.3, NIfTI, NRRD, slice folders; `None` where only the voxels can
  tell, such as DICOM), and every entry point uses it: the Shape column shows every size as soon as a
  volume is added (x × y × z), the volumes that differ from the reference are marked and reported in a
  dialog, *Run* refuses the sequence and names them, a mask file of another size is not attached, and
  `FileVolumeProvider` -- behind GUI runs, `al-dvc run` and batch sessions -- raises `VolumeShapeError`
  naming every volume that differs before a voxel is read (a missing file is reported then too, as a
  missing reference always was). The window reads the headers on a background thread: a cloud drive
  downloads a file it has not synced on the first read of any byte, 26-45 s per 3.7-GB scan on Box
  Drive, and a read that slow is explained in the console. `reports/volume_size.pdf`
  (`scripts/make_volume_size_report.py`).

## [0.9.0] - 2026-09-21

### Added
- **The RVE sweep can decide stability the way DVC Challenge 2.0 does.** Step 2 of the texture
  analysis has a *Stability test* selector: the plateau test it always had, or the sliding-window
  coefficient-of-variation test of the DVC Challenge 2.0 analysis (Tong et al., Supplementary
  Material S2.2): four consecutive sizes whose lengths vary by less than 5 % (1/e), 10 % (0.1) or
  20 % (0.01) or by less than half a voxel, persisting over every later window, reporting the first
  size of the earliest such window. `decide_cv_window` is a port of the reference implementation
  distributed with that dataset, checked against a verbatim copy of its loop on six hundred random
  size sequences, and keeps its population standard deviation. `sweep_concentric` and `sweep_sizes`
  take `criterion="cv_window"` and record the criterion and its parameters in the sweep's
  settings; the CLI has `--rve-criterion cv-window` and `--cv-window`.
- **The concentric sweep and `analyse_cube` take an `estimator`.** `"window"`, the raw estimator
  that the DVC Challenge 2.0 analysis used (mean-subtracted, zero-padded, normalised by the zero
  lag), reproduces that analysis to floating-point rounding; the default stays the overlap-corrected
  one. The report's new page puts the two side by side on the same sweep: the raw estimator carries
  the geometric decay of the overlap, which shrinks as the cube grows, so part of what it shows as
  convergence with size is that bias fading. CLI: `--estimator window`.

## [0.8.0] - 2026-09-11

### Added
- **Guards that keep the large-volume work from rotting.** `tests/test_large_volume_guards.py` pins the
  *shape* of the optimisations rather than their speed: how many bytes an operation allocates and how
  many times a function is called. Both are deterministic, so unlike a timing threshold they can run
  on a CI runner of any speed -- which is why the `perf` tests are excluded and these are not. Eight
  guards: a depth-limited mask op allocates nothing volume-sized, an editor over the whole volume holds
  one boolean volume and not two, a run without a mask carries a 1x1x1 placeholder rather than an
  all-ones volume, the whole-volume reference bundle is built once per reference, one texture-window
  edit scans the volume for its bounding box once (it used to be twelve times), one edit repaints the
  region viewer once, the lattice preview is not recomputed on a slider tick, and the grey window is
  sampled once per volume rather than once per redraw.
  `scripts/check_guards.py` reverts each optimisation in the source, checks that the matching guard
  fails, and puts the source back -- a guard that passes with and without the change it protects reads
  as coverage while asserting nothing. All eight catch their regression today; the script refuses to
  run unless `src/` is clean, so an interrupted check costs one `git checkout`.
- **The background image under a field has its own frame.** The node grid never leaves the reference
  configuration, so a field value is drawn where its subset started; drawn over the selected
  deformed frame the two are a displacement apart, because the material that was at that position
  has moved. The slice tab has a `Background` combo -- *Selected frame* (the default, unchanged
  behaviour), *Reference (frame 0)*, or any frame -- and the 3-D tab's volume slices follow the same
  setting, so the two tabs cannot disagree. A hint next to it says which configuration is on screen.
  The choice is saved in the session, and a pinned frame that the sequence no longer has is
  forgotten rather than re-applied later. The strain window and the image export already paired the
  field with the reference volume; this makes the main window able to do the same.
  `docs/field_configuration.md` records where each display draws its field and why option 2 of three
  was the one taken.
- **`para.tile_local`: solve the local steps over sub-boxes of the volume.** Every local kernel
  addresses `f`, `gx`, `gy`, `gz`, `mask` and `g` relative to a node centre and none of them reduces
  across nodes, so a block of nodes can be solved against a crop of the volumes with the crop's
  origin subtracted from the coordinates -- no kernel signature changes, in any of the three
  backends. `tile_local` is the target box edge in voxels; 0, the default, is a single whole-volume
  box, which is the untiled path by construction.
  - What it buys: the reference gradients, the reference mask and the box of the deformed frame are
    bounded by the box instead of the scan, and on the GPU that is the whole upload. Measured on a
    256^3 pair with subset 32 and step 16: the precompute peak falls from 12.8 to 8.0 bytes per voxel
    at `tile_local=192` (27 boxes) and to 3.3 at 128 (343 boxes), and the GPU's resident set falls in
    the same proportion -- 21 bytes per voxel of the box rather than of the scan, so 1024^3 needs
    about 1.2 GB of VRAM instead of 22.5 GB.
  - What it costs: a box holds the node span plus the halo, and small boxes are mostly halo, so their
    voxels are loaded several times over. The same measurement: 2.1x the wall clock at 192, 10x at
    128. It is a lever for a scan that does not fit, not a free win, which is why it is off unless
    asked for.
  - The halo is derived, not guessed: `winsize/2 + 3` for the reference (the gradient stencil), and
    for the deformed side the displacement actually present in the initial guess, the subset's own
    stretch (`tile_strain_margin`), the search radius, the interpolation margin and
    `tile_disp_margin`. A subset that leaves its *box* rather than the volume is a short halo, not an
    out-of-bounds node, and the two are told apart by which faces the box cut: those nodes are
    re-solved on the whole volume and logged.
  - The answer does not change. The precompute is bit-identical tiled and untiled -- `H`, `L`, the
    means, the valid mask and the subset-splitting rows -- across both gradient modes, with and
    without a mask. The solve is identical in status, iteration count and ZNCC, and the displacement
    moves by at most 1e-14 voxels against a convergence tolerance of 1e-3, because a tile-local `x0`
    rounds `x0 + P[9]` differently. A whole run reproduces the same field to 1e-14.
  - The B-spline coefficients stay global and the box is cut out of the coefficients, not out of the
    grey values, so `interp_method="bspline"` is exact under tiling rather than approximate.
  - Not solved by this: the provider still serves whole normalised frames, so the host floor is
    unchanged at about 13 bytes per voxel and 2048^3 is still out of reach. That needs a provider
    that serves boxes. `docs/large_volume_limits.md` records that and everything else the
    optimisation work left behind, with file references and what a fix would take.

### Changed
- **Large volumes: the application stops doing whole-volume work for local changes.** Measured on a
  384^3 volume (a 3 GB scan is about fifteen times that): drawing a region rectangle in the texture
  window 320 -> 131 ms, moving a slice slider 262 -> 50 ms, undo 144 -> 26 ms, and the mask operation
  behind a one-slice brush stroke 12 -> 0.008 ms -- what is left of a drawing gesture is the redraw,
  not the mask. A masked run's peak volume memory falls from 53 to 14 GB at 1024^3 and from 422 to
  112 GB at 2048^3. `scripts/bench_large_volume.py` measures it and
  `scripts/make_large_volume_report.py` draws `reports/large_volume.pdf`.
  - `subset_valid_fraction` counted each node's valid voxels through a full `(nz+1, ny+1, nx+1)`
    int64 summed-area table -- a measured 24.1 bytes per voxel, 26 GB at 1024^3, and it runs twice
    per reference since subset splitting became the default. A z-slab sweep over 2-D integral images
    gives the same integers with `O(ny * nx)` memory: 1753 -> 110 ms and 24.06 -> 0.06 bytes/voxel.
  - A mask operation is written through the slices it spans instead of building a full boolean
    volume and combining it: a one-slice rectangle 12.00 -> 0.01 ms, a brush stroke 12.91 -> 0.73 ms.
    The bounding box and the voxel count are cached on the editor instead of being recomputed by
    each of the twelve callers per edit, and an all-True base is symbolic, so an editor over the
    whole volume holds one boolean volume instead of two.
  - Both slice viewers keep their matplotlib artists and update the data, and draw slices at the
    pane's own resolution: one canvas draw of three 2048^2 slices with the mask tint and outline is
    2.69 s at full resolution and 0.14 s decimated. The region reduction is conservative -- a sample
    counts as inside only when every voxel it covers is -- so thin exclusions survive.
  - `effective_voi` and the lattice preview are cached on `mask_revision` instead of running four
    and one whole-volume passes per slider tick, and the preview stopped copying the boolean mask to
    uint8 (57 -> 29 ms before caching). The grey window samples evenly spaced indices, which a fixed
    stride could alias onto a single voxel column, and the strain window samples it once per volume.
  - The window no longer pins every frame it has shown: a run over files streams them through
    `FileVolumeProvider` (with `masks=` for the ones drawn in the application), browsing keeps a
    bounded number of frames (`PYALDVC_CACHE_FRAMES` overrides it), and the finished worker releases
    its inputs instead of holding them for the life of the window.
  - A run without a mask carries a 1x1x1 mask placeholder instead of an all-ones volume, in RAM and
    in VRAM; the frame loop releases the previous reference before building the next; the masked
    deformed volume is copied once instead of twice; and the pyramid's reference standard deviation
    is accumulated per slice instead of materialising `f - mean`.
- **`gradient_mode` defaults to `"auto"`**: the three gradient volumes (12 bytes per voxel, 12.9 GB
  at 1024^3) are kept until they would need more than 8 GB -- about 880^3 -- and dropped for the
  in-kernel stencil above that. Below the threshold nothing changes. It is resolved once, where the
  volume shape is known, so bundles, the memory model and checkpoint metadata never see `"auto"`.
  `memory_model` also stops charging a byte per voxel for a mask that does not exist.
- **Texture analysis: one region, one centre, concentric cubes.** The window that slid inside a
  larger range is no longer the analysis the application runs. A cube is now compared with a copy
  of itself shifted by each lag, and every lag is divided by the number of voxel pairs that still
  overlap -- the correction the original DVC Challenge scripts lacked, and which is exactly the
  factor `prod_j (1 - |h_j| / N_j)` that made a small region read a shorter correlation length.
  Nothing outside the analysed cube is read, so each size of the RVE sweep rests on its own voxels
  alone and the sweep can be read as a convergence study. Lags are reported to a quarter of the
  cube edge, and lags keeping less than 30 % of the pairs are dropped (`min_overlap`, was 50 %),
  which leaves the reported lag cube complete in every direction.
- The three steps changed with it: step 1 (the region) is now optional -- it says where the
  analysis may look, defaults to the whole volume and bounds every cube; step 2 takes a centre
  point picked on the slices and sweeps concentric cubes around it, drawing them on the three
  slices; step 3 analyses the cube step 2 settled on, and no longer has a window of its own. The
  window-size input and "use this size" button are gone. New API: `analyse_cube`,
  `sweep_concentric(vol, centre, bounds, start, step, count)`, `concentric_sizes`,
  `concentric_boxes`, `cube_box`, `cube_limits`, `max_lag_for`, `box_centre`. `analyse_range` and
  `sliding_autocorrelation` stay in the library as the reference the report compares against.
- CLI: `al-dvc texture` takes `--centre X Y Z`, `--size`, `--region` (was `--range`) and
  `--sweep-count`; `--window` is gone. The exported JSON reports `centre`, `size`, `box`,
  `max_lag`, `min_overlap` and `fill` instead of `range`/`window`.
- The synthetic case generator stretches the grey values of the material over the whole range
  (one window for every frame), so the speckle has about three times the contrast it had.

### Fixed
- **The texture analysis no longer lets the region move under a running job.** The sweep was handed
  the mask editor's own array while region editing stayed enabled, so a shape added mid-sweep changed
  the input of the cube sizes that had not been analysed yet -- and the source tag could detect that
  afterwards but never reconstruct what had actually been correlated. `MaskEditor.snapshot()` now
  returns a read-only view and the next edit rebinds the editor to a copy, so the worker keeps the
  region it was given and nothing is copied unless an edit really happens. A boolean volume of a
  large scan is a byte per voxel, which is why this is copy-on-write rather than a copy at dispatch.
- **A drag on the slices of another step no longer redraws the region.** The drawing tools live on
  step 1's page, but the canvas kept the last tool and mode, so a navigation-like drag on step 2 with
  *Replace* selected silently threw away a carefully drawn region. The viewer has an explicit
  editable state: step 1 draws, the other steps browse and (in step 2) pick a centre.
- **Whole volume and a typed bounding box can be undone.** Both went through `MaskEditor.reset`,
  which drops the operations and the redo stack, so the Undo button beside them could not bring back
  a region that had taken real work to draw. They are ordinary operations now -- a `fill`, and a
  rectangle extruded through z -- which is also exactly the box, verified over three hundred random
  boxes. Copying an arbitrary DVC region of interest still replaces the base and says so: a boolean
  volume cannot be carried in a `MaskOp`.
- **An unusable typed bounding box is reported instead of ignored.** `normalise_box` rejects a width
  below two voxels and the handler swallowed that and returned, so the spin boxes showed one range
  while the region -- and therefore the analysis -- was still the previous one. The bounds are three
  pairs of spin boxes that report every keystroke, so snapping them back would fight the typist:
  instead the message says what the rule is and what is still in use, and both analyses are disabled
  until the bounds are a box again.
- **An RVE-only result can be exported.** The exports were enabled only when an autocorrelation
  result existed, so completing step 2 and wanting its plot or its numbers meant running an unrelated
  step 3 first. The PNG now follows the plot on the tab you are looking at, the JSON summary accepts a
  sweep with no autocorrelation, and the profiles CSV stays what its name says -- the
  autocorrelation's own export.
- **The exported summary says what each analysis came from.** `save_json` always wrote the retained
  autocorrelation, sweep and recommendation together with no record of their inputs, so an
  autocorrelation of one volume beside a sweep of another -- which the window allows, and warns about
  on screen -- was indistinguishable once saved, and two volumes of the same geometry exported
  identically. There is now a `provenance` block per analysis: volume name and uid, region box and
  revision, centre, spacing, the captured units, the analysis box or sweep settings, whether it still
  describes the current input, and a `same_input` flag when both are present.
- **The cube info names every capped axis.** The reduction notice tested the largest axis, so a cube
  clipped on one axis only -- 64 x 64 x 24 against a scalar control reading 64 -- said nothing at all.
- **A finished RVE sweep no longer overwrites a cube size it does not describe.** `_on_sweep_finished`
  wrote the stable size into step 3 whenever one existed, before any staleness check, and forced the
  view to the RVE tab -- so a sweep of a region the user had already replaced quietly became the
  analysed cube, labelled as coming from the RVE analysis. It now writes only when the sweep still
  describes the current input *and* the user has not typed a size since dispatch; otherwise the
  sweep is kept, the log says which case it was, and the controls and the current tab are left
  alone. The provenance label is also cleared when the reference volume changes, so it cannot credit
  the analysis of another volume. The manual *Use size* action already had this check.
- **The texture window's buttons settle whatever order the worker's signals arrive in.** The result,
  cancel and failure signals are emitted from inside `QThread.run`, so a slot can reach the UI while
  the thread is still alive -- and the refresh declines to act then, which could leave *Apply* and
  *Use size* disabled until some later input change happened to refresh them. The native `finished`
  signal now performs the final refresh, with the worker bound into the connection so a termination
  from a job that has since been replaced is ignored.
- **The subset-split byte budget is decided for the whole reference, not per tile.** When the packed
  keep rows exceeded `MAX_SPLIT_BYTES` part-way through a tiled plan, splitting was switched off from
  that tile onward and the keep rows were dropped for the whole reference -- but the tiles that had
  already run kept the Hessian, mean and ZNCC denominator they had built over their *kept component
  alone*. Those nodes then correlated the full subset window against a normalisation built from a
  subset of it, while the nodes of the later tiles used the full window throughout. Nothing raised
  and nothing was logged past the one warning; the numbers were simply wrong, and inconsistently so
  between tiles. `plan_split` now sizes the keep rows for the whole reference before any tile runs,
  so the decision is one decision, and `split_rows` takes the per-node in-mask fraction it computed
  rather than sweeping the mask again. Reachable on a masked run large enough to be tiled whose
  candidate subsets need more than 512 MB of keep rows.

- The node grid drawn on the slices and the deformed lattice in the 3-D view joined nodes that
  the mask separates, so a crack or a hole looked bridged even though the solver had cut the
  mesh there. Both now stop at the boundary: the slice preview marks the cut edges with the
  same bridging test the solver uses (also before a run, while the subset and step are being
  chosen), and the 3-D lattice draws only the elements the mesh kept. Whether a node column
  happened to land inside the crack decided how it looked before, which is why it seemed to
  depend on the subset size and the step.

## [0.7.0] - 2026-09-07

### Added
- Subset splitting at boundaries (`subset_split`, on by default): a subset whose window
  contains masked voxels keeps only the 6-connected in-mask component around its centre, so
  a subset next to a hole, the region edge or a crack no longer mixes the two sides. Same
  rule for every boundary, computed once per reference at full resolution and stored as
  packed bits for the affected nodes only; `min_valid_ratio` then applies to the kept part.
  Results carry `split_fraction` per node (kept share, exported to NumPy, MATLAB and
  ParaView and checkpointed like ZNCC). The node grid is cut at the same boundaries:
  every hex8 element whose corners the mask separates inside its box is dropped (the
  3-D port of pyALDIC's `mark_bridging`), and the cut edges keep the finite-difference
  operators, the bad-node inpainting, the median test and the strain plane fit on one
  side, so the global step no longer smooths a jump away. On two rigid bodies
  separated by a masked wall the displacement error next to the wall drops from 0.38
  to 0.02 voxel (`reports/subset_split.pdf`). Check box "Split at boundaries" in the
  advanced parameters. All three backends (numba, NumPy reference, CUDA) share the same
  gate, and the initial guess of a cut subset is taken from its own side of the boundary
  instead of the integer search, whose template still spans it. A run without a region of
  interest is unchanged; a run with one now honours its boundaries by default, so its
  displacement next to a hole, an edge or a crack differs from 0.6.0. The split is skipped
  with a warning when the packed keep rows would need more than 512 MB.

## [0.6.0] - 2026-09-07

### Added
- Built-in texture analysis guide (Help menu, and "How it works" in the texture window):
  short text, the autocorrelation and subset formulas, and pre-rendered demonstrations of
  one analysis inside a region, the RVE sweep and the step from the 1/e length to the
  subset. Regenerated by `scripts/make_guide_animations.py`.

### Changed
- Subset suggestion: 4 times the 1/e length per axis by default (was 2.5), adjustable in
  step 3 of the texture window; the window and the guide say it is a recommended start, not
  a guarantee.
- Strain, texture and guide windows are independent windows: they no longer stay pinned
  above the main window.
- RVE result shown as a headline (the window) and one stable length per threshold instead
  of a paragraph; the RVE plots keep their legends outside the axes.
- Texture analysis window rebuilt around three steps, each with its own tab and parameter page
  and a strip at the top showing what every step produced: 1. Region, drawn inside the window
  on its own slice viewer (rectangle, ellipse, polygon, brush; orange outside the region, so it
  cannot be mistaken for the red DVC mask) or copied with "Same as DVC ROI"; 2. Representative
  volume element (RVE), with the radial autocorrelation of every window size and the length
  against the size in one tab, and one click to make the stable size the window of step 3;
  3. Autocorrelation. The autocorrelation lengths and the subset suggestion stay in view on
  every step. Drawing the range on the main window's slices is gone.
- Node grid on the slices drawn thicker and brighter.

- Texture analysis rebuilt around an analysis range and a sliding window. The range is a
  box of the volume (whole volume, the region of interest's bounding box, or drawn on the
  slices as dashed rectangles); a window centred in it is compared with its shifted copies,
  the shifts reaching (range - window) / 2 per axis with a constant number of voxel pairs,
  so no estimator choice, maximum lag or minimum overlap is needed any more. The window
  size analysis comes first: concentric windows of growing size, the stable size written
  into the window with one click. `al-dvc texture` takes `--range` and `--window`.
- Texture analysis window redesigned: the autocorrelation analysis and the window size
  analysis are two parallel analyses with their own parameters, buttons and progress;
  the window size analysis reports the size from which the correlation length is stable
  and writes it into the analysis window with one click. Plots: larger fonts, dark /
  white / grey background, linear or log scale, each curve and the ± 1 std band can be
  switched off (the band is in the legend), threshold lines are labelled, zoom and pan
  with a reset. The correlation lengths and the subset suggestion are highlighted boxes;
  the table says "not reached", "no profile" or "plateau" instead of symbols; every
  parameter has a tooltip that says what it does.
- Strain window: the fit window is chosen as its full size per axis (3 x 3 x 3,
  5 x 5 x 3, ...) with a Cube lock; smoothing steps are half a node; every parameter
  has a tooltip.
- 3-D view: the Frames animation plays the reference state (no displacement) followed
  by the result frames, and a "Smooth" option interpolates the displacement and the
  field between consecutive frames, so the deformed lattice moves like the real
  deformation; it replaces the separate "Deformed lattice" animation. Speed is in
  frames per second. Each of the three slices (XY, XZ, YZ) has its own check box in
  the Slices mode (also for the volume slices). A slice sweep is only offered when
  the Slices mode or the volume slices are on; the mode is never switched behind the
  user's back.
- Volume import: a "Natural order (1, 2, ..., 10)" check box (remembered) chooses
  between numeric and character order, like pyALDIC, and re-sorts the list; an
  import keeps one volume type only (the most numerous one) and reports the files
  it skipped; Add folder (or a dropped folder) replaces the sequence instead of
  appending to it.
- Subset step is set per axis like the subset size (three boxes and a "Same"
  lock), so an anisotropic step from the texture analysis is visible and
  survives edits.
- Mask tool hints say what Fill, Clear and Remove mask mean for the analysis.

### Fixed
- 3-D view went blank after an animation was paused on the reference state or when the
  reference volume was selected; it now shows the paused frame, or the undeformed lattice
  for the reference volume, instead of a hint.
- 3-D view crashed the application (access violation inside VTK) on large scans when
  the volume slices were on and the scene was rebuilt, for example by the frames
  animation or a mode change. The orientation axes widget was destroyed and
  recreated on every rebuild; it is now created once per window. Volume slices are
  drawn as textured quads (four vertices and one image per plane) instead of
  million-point surfaces, with a shared grey window and smooth interpolation.
  A native crash now writes the Python stack of every thread to
  `pyaldvc_crash.log` next to the application log.
- The left column is at least as wide as its widest row, so the Add folder button,
  the region column of the volume table and the mask hint are no longer cut off.
- Region of interest persistence: a drawn mask is saved next to the session as a
  composed mask file, so a region drawn before switching frames is no longer
  lost, and a mask saved with "Save mask" is no longer inverted or doubled when
  the session is reopened. Undo history stays in memory; sessions of older
  versions are still replayed.
- "Mask for: All frames" no longer overwrites the other frames' masks the moment
  it is selected; it only says where the next drawing operations go. A new
  "Copy to all frames" button does the copy explicitly, and the undo button
  reverses it.
- Results keep the identity of the volumes they were computed from: removing,
  adding or reordering volumes after a run no longer pairs a field with the
  wrong image; a volume without a result says so (slices, 3-D view, results
  panel). The volume list is locked while a run is active.
- A run, a strain computation or a texture analysis that finishes after its
  session, result or sequence was replaced is discarded with a message instead
  of being published into the new context. Opening a session during a run is
  refused.
- Strain: the metadata of a computed strain comes from the parameters the
  worker used, not from controls edited meanwhile (which are disabled during
  the computation); a cancel that arrives during the last frame is honoured;
  the buttons settle on every outcome; the settings start from the result's
  own parameters.
- Texture analysis: the result is tagged with its input (reference volume,
  region revision, calibration, settings); a suggestion from a previous input
  cannot be applied, exports say so, and units come from the analysis time.
  An empty or mismatching region stops with a message instead of silently
  taking the whole volume; a cancel without the sweep is honoured; the sweep
  plot states each threshold's verdict; file errors are reported.
- 3-D view: the frames animation advances by elapsed time (it advanced
  cumulatively at the tick rate); changing the animation kind or the result
  while paused starts afresh; a hidden view pauses; a mouse drag, a camera
  preset, Turn / Tilt / Zoom, speed, direction or axis changes continue the
  running animation from what is on screen; screenshots of a paused animation
  show the paused frame; a frames recording draws every field on its own
  volume; MP4 recordings stream to disk and every format has a frame limit
  shown in the dialog; Play is refused while recording, the Record button
  cancels a recording, and the preview resumes afterwards.
- Export dialog: the job's settings are frozen while it runs and the completion
  message names the folder actually written; no fields selected is rejected;
  the frame range says which formats it applies to; base names must be file
  names; existing files are replaced only after a question; a failure after
  some formats were written lists what was written.
- Batch: CSV and VTK outputs carry the session name (two sessions sharing a
  folder no longer overwrite each other); threshold masks replay; the buttons
  settle on the thread's own end; queueing the current session says the saved
  file is used.
- Sessions: written atomically, validated completely before the document is
  replaced, newer formats refused with a message; New / Open / Exit ask before
  unsaved edits are lost; the session remembers the results archive the export
  dialog wrote.
- Application exit cancels and waits for every worker (strain, texture,
  recording, export, batch, run) while the window stays responsive, and stays
  open when a thread does not stop.
- Display: a loaded session restores the colour range, alpha, overlay and
  lattice toggles into the controls; reversed colour limits are corrected;
  the field label uses the result's units; drawing gestures commit with the
  slice, depth, mode and tool they started with; files are added in natural
  order (frame2 before frame10).

## [0.5.0] - 2026-09-05

### Added
- Completion notifications: a finished run, strain, texture analysis, export or
  recording flashes the taskbar and opens a non-modal message (View menu,
  "Notify when a task finishes", remembered).
- 3-D view: Space plays / pauses, Home resets the camera; a mouse drag or wheel
  is written back into the Turn / Tilt / Zoom boxes, and animations, recordings
  and screenshots start from the camera on screen.

### Fixed
- 3-D view: the colour bar has its own narrow renderer beside the scene, so it
  never overlaps the volume; its title wraps to the bar's width.
- 3-D view animations read the controls on every tick: changing the mode, the
  arrows, the volume slices or the field while an animation plays takes effect
  at once (the old playback kept the options it started with, so a frames
  animation stayed on the deformed lattice). The frames animation moves the
  application's current frame, so the Slices tab and the Frame box follow, and
  stop returns to the starting frame. Rebuilding the scene no longer resets a
  camera the user has turned; changing the mode keeps the camera too.
- 3-D view: the record control is a labelled button; while frames are rendered
  the status says the view resumes afterwards.

### Changed
- Typography: three levels, sentence case throughout. Column and box titles
  (Volumes, Region of interest, Parameters, Run, Post-processing, Display,
  Export, Summary) are 12 px bold in the primary colour; the folding
  sub-sections (Subset & search, Solver, ...) are 11 px bold in the secondary
  colour; field labels are regular; hints are 11 px muted. The upper-case
  sub-section titles and letter spacing are gone.
- 3-D view: the control rows share a label column, so Mode, Background and
  Animate line up.
- 3-D view: a camera row (turn, tilt, zoom, reset on top of the presets) and an
  animation row. Orbit about x, y or z, the result frames in sequence, a slice
  sweep along an axis, or the deformed lattice growing to its warp scale and
  back; direction and speed are set per kind, play / pause / stop run live in
  the interactive and the static backend. "Record" writes the same sequence
  off-screen as GIF (always), MP4 (with imageio-ffmpeg) or PNG frames at the
  view's size, 1280 x 960 or 1920 x 1440, with frame rate, duration and loop
  settings, a progress bar and cancel (`gui/view3d_animation.py`).
- The results column opens with a "Post-processing" box holding the texture
  analysis and strain buttons (texture needs only a volume); the summary is two
  lines with the per-frame details folded away, so the buttons stay in view.
- Texture analysis (`al_dvc.texture`, the "Texture analysis" window under
  Analysis / Ctrl+X, and `al-dvc texture`): the autocorrelation of the
  reference volume inside the region of interest, profiles along x, y, z and
  over spherical shells with physical distances, correlation lengths at 1/e,
  0.1 and 0.01 with a status per threshold, the noise floor, a periodicity
  check, a size sweep that analyses several positions per sub-volume size and
  decides a plateau against the largest sizes, and a subset / step suggestion
  per axis with "Apply to parameters". The estimator divides every lag by its
  overlap count (the finite-window estimate of the DVC Challenge scripts is
  kept for comparison), the inverse FFT is shifted before the lags are cut
  (the scripts cut first and mislabelled the negative lags whenever the FFT
  length exceeded 2N-1), negative correlations are kept, and a Boolean sphere
  model with its closed-form correlation validates the lengths to about 2 %
  (`reports/texture.pdf`, `docs/texture_analysis_plan.md`).

### Changed
- 3-D view: the colour bar is drawn with the interface font file (Segoe UI or
  Arial on Windows, DejaVu Sans elsewhere) instead of VTK's built-in "arial".
- Slices: the node grid follows pyALDIC's toggles. "Show grid" (on by default)
  draws a thin, pale grid instead of the thick yellow one: before a run the
  lattice the parameters would place inside the region of interest, after a
  run the mesh the run used, drawn over the field. "Show subset" (off by
  default) outlines the subset of the crosshair node, its neighbour dashed,
  and the subset of the node under the pointer; it works without the grid.
- The volume selected in the list is the displayed frame: its result (frame
  k = deformed volume k) is overlaid, the reference volume shows no field, and
  the Frame box of the results panel selects the volume. A finished run selects
  the first deformed volume and hides the mask tint (the mask checkbox brings
  it back).
- The slice colour bar is drawn from its own opaque mappable; it no longer
  inherits the overlay's transparency (it looked faded).
- 3-D view: the colour bar moves left as its title gets longer, so the title is
  never clipped at the viewport edge; the deformed lattice keeps only cells
  whose 8 nodes are valid (a cell with one NaN corner was drawn transparent)
  and, when no such cell exists, draws the valid nodes and says so; switching
  the mode re-frames the camera.
- The README hero band is the designed `assets/banner-master.png` (volume,
  node lattice, displacement, logo); `scripts/make_branding.py` copies it
  and renders its own banner only when the master is missing.

## [0.4.1] - 2026-09-05

### Fixed
- The Windows bundle failed its self-test: PyInstaller left out numba's
  compiled helpers `numba._devicearray` and `numba.mviewbuf`, so the frozen
  application could not import numba and every kernel fell back to NumPy. They
  are now listed as hidden imports, and the self-test reports the underlying
  import error instead of "numba is not installed".

## [0.4.0] - 2026-09-05

The application matured: readable parameters in seven languages, a node-lattice
preview and per-axis subsets, strain and export windows, the 3-D view, branding.

### Fixed
- Starting a second GUI run with checkpoints enabled failed with
  `CheckpointMismatch`; the GUI now uses `resume="auto"`.
- Unchecking "Whole volume" left a 0..0 VOI and the run failed inside the
  worker; parameters are validated before a run starts (readable message).
- numba-cuda driver messages (`cuMemFree` at INFO) and occupancy warnings no
  longer flood the log; the CUDA probe is serialised across threads and the
  run log names the compute backend (`Compute backend: cuda (...)`).

### Changed
- Local IC-GN kernels are about 3x faster: the tricubic sampler allocated three
  `np.empty(4)` weight arrays per sampled voxel (a heap allocation each in
  Numba, 137 -> 52 ns per sample with scalar weights), the ZNCC numerator is
  accumulated in the gradient pass, and per-voxel divisions became
  multiplications. Results unchanged to 3e-14 with identical iteration counts;
  256^3 / subset 32 / step 8: local step 14.9 -> 4.6 s, ADMM local steps 5.6 ->
  1.6 s; the 1024x1024x306 micro-CT example (79,200 nodes) runs in 3.6 min
  (3.2 min with `init_coarse_factor=2`) instead of 12.5 min with unchanged
  agreement to the MATLAB code.
- The NCC pyramid refines the finer levels with radius 2 instead of 4
  (`pyramid_fine_radius`, auto-expand still covers clipped peaks): initial
  guess 4.7 -> 2.2 s at 19,683 nodes with the same error.
- `ListVolumeProvider` normalises frames on demand (LRU of three) instead of
  holding a float32 copy of every frame of a sequence.

### Added
- Node-lattice preview on the slices: once a region of interest is drawn and
  "Node lattice" is checked, the slice viewer draws the lattice the run will
  place as a dark-yellow grid (the layer nearest to each slice, dimmed when
  the layer is off the slice, stopping at the region's edge), outlines the
  subset of the node at the crosshair with its
  neighbour's subset dashed to show the overlap, and outlines the subset of
  the node under the pointer. A line above the slices gives the grid size, the
  node count, the subset edges and the overlap, or the pipeline's message when
  the subset does not fit. The preview updates with every parameter, region or
  slice change and is hidden while a result is overlaid
  (`gui/lattice_preview.py`, `reports/subset.pdf`).
- Non-cubic subsets in the application: the subset size is three boxes
  (x, y, z) with a "Cube" lock, on by default, so one value still sets a cubic
  subset; unlocked, each axis is set on its own (flat or elongated subsets,
  e.g. for anisotropic voxels). The solver kernels already took per-axis
  half-widths; tests now cover them (Numba against the NumPy reference, the
  pipeline on the affine field with 13 x 17 x 25 and 25 x 17 x 13 subsets).
- Branding: application icon (`assets/icon`, SVG / PNG / ICO, shown in the window
  title bar and used by the Windows bundle), a README hero banner, screenshots
  and a workflow GIF, all rendered offscreen from synthetic data by
  `scripts/make_branding.py`; the README opens with the banner, badges, the
  language list, "Why pyALDVC?" and the key features. The icon comes from the
  hand-made master `assets/icon/pyALDVC-master.png` (the designed "A + cube"
  mark, which is the official icon; the built-in SVG is only a fallback); the demo data is an open-cell foam with a
  localised vortex under compression, whose displacement magnitude is a torus
  (rings on the slices, a doughnut iso-surface in the 3-D view); the 3-D view's
  colour bar is titled with the readable field name.
- Readable names everywhere (`gui/names.py`): every choice shows a translated
  label and keeps the solver's key as item data (Cubic / B-spline / Linear,
  Pyramid search / Single-level search / Zero displacement / Previous frame,
  Accumulative / Incremental, Local DVC / AL-DVC, Precomputed / On the fly,
  Automatic / GPU (CUDA) / CPU, Plane fitting / Finite elements / Finite
  differences / Solver gradient, Infinitesimal / Green-Lagrange / Euler-Almansi /
  Hencky); result fields are named in words (Displacement magnitude, Von Mises
  strain...) and node statuses too. The parameter panel is regrouped: Subset &
  search, Solver (tracking mode, solver Local DVC / AL-DVC), Units, Performance
  (compute backend, CPU threads, gradient memory) and Advanced (global step
  discretisation, sampling stride, coarse lattice, pre-smoothing, ADMM and
  IC-GN settings), every row with a tooltip; strain settings live in the strain
  window only. Combo items of every panel, the 3-D view included, follow a
  language switch. `PYALDVC_LANGUAGE` pins the language; tests keep their
  settings in a temporary folder.
- Drawing a shape may leave the image: the pointer is clamped to the slice
  edge, so a rectangle that hugs the border no longer needs the last voxel
  to be hit exactly.
- The 2 x 2 arrangement (XY / XZ left, YZ top-right) is the default layout of
  the slice viewer, the strain window and the exported slice images.
- Region of interest: an icon toolbar (vector icons rendered from inline SVG in
  the theme colours) replaces the combos and the four rows of text buttons;
  shape tools are toggles, modes are Replace / Add / Cut, the edit actions are
  one row of icons. "Automatic mask" segments the material in one click (Otsu
  threshold, holes filled, largest connected component) as a replayable
  `threshold` operation that sessions restore. `MaskOp` gained the `replace`
  mode.
- 3-D view: three slice sliders under the view (shared with the Slices tab);
  the "Warped grid" mode is now "Deformed lattice": only cells whose nodes are
  valid are warped and they are drawn with their edges, so a region of interest
  no longer produces an empty or two-faced picture.
### Added
- Languages: Traditional Chinese, Japanese, German, French and Spanish join
  English and Simplified Chinese (`View > Language`; the system locale picks
  the closest shipped language, e.g. `de_AT` -> German, `zh_HK` -> Traditional
  Chinese). `al_dvc.gui.i18n_tools` extracts the `tr()` strings from the code
  and audits every table; `tools/i18n_extract.py` reports coverage, lists
  missing strings or adds them to a table; a test keeps every shipped language
  complete.
- Strain post-processing window (`Analysis > Strain post-processing...`,
  Ctrl+T, or the button of the results panel): strain method, measure,
  plane-fit window and smoothing chosen after the run, computed on a worker
  thread with cancel, shown on a private three-plane canvas with its own frame
  navigation, colour range and layout; the result is written back so the main
  viewer and the exports see it. The GUI run no longer computes strain inline
  (`compute_strain=False`), like pyALDIC.
- Export dialog (`Analysis > Export results...`, Ctrl+E): destination and base
  name, formats (npz, mat, CSV, ParaView, PDF report, slice images), field and
  frame selection, image layout / colormap / DPI, progress on a worker thread,
  "Open folder". `al_dvc.export.slice_plots` draws the three planes for the
  canvases and the PNG export alike.
- Menu shortcuts: F5 run, Esc stop, Ctrl+N / Ctrl+O / Ctrl+S / Ctrl+Shift+S
  sessions.
- "Same scale" option for the three planes (slice viewer, strain window,
  image export): one voxels-per-pixel scale for XY, XZ and YZ, each pane shrunk
  to its slice and centred in its cell (`slice_plots.apply_equal_scale`);
  remembered in the session.
- Volume formats: HDF5 (`.h5` / `.hdf5`, first 3-D dataset or `mat_key`, also
  written by `save_volume`), NIfTI (`.nii`, `.nii.gz`; needs `nibabel`), NRRD
  (needs `pynrrd`), DICOM folders (needs `pydicom`, stacked by InstanceNumber)
  with a clear message naming the missing optional package; colour slices are
  converted to luminance instead of keeping the red channel; folder resolution
  and the file dialog know the new extensions.
- Left column: section titles stay pinned at the top while scrolling (stacked,
  click to jump back); the volume table shows a thumbnail of the middle slice;
  the batch dialog uses the same groups, primary button and console style as
  the main window.
- Volumes panel: a table (frame, name, shape, region) showing which frame
  carries the region of interest or its own mask, frame reordering (Up / Down,
  context menu), drag and drop of files or folders, a placeholder in the empty
  list, a hint line telling whether a region of interest crops the analysis.
- The mask tools moved from the canvas toolbar into a "Region of interest"
  section of the left column (pyALDIC's sidebar layout); the window fits
  1200 x 700.
- Window layout is remembered between sessions (geometry and column widths,
  QSettings); `View` menu toggles the data and results columns (Ctrl+1 / Ctrl+2)
  and resets the layout; minimum window size 1100 x 680. Canvas fonts follow
  the theme. Field lists show readable names (u, v, w, |u|, exx, von Mises...)
  with frame previous / next buttons; the run status shows the elapsed time and
  an estimate of the time left. Tooltips on tracking mode, global step,
  gradient storage, initial guess, interpolation and threads.
- `reports/postprocessing.pdf` (`scripts/make_postprocessing_report.py`):
  strain window and export dialog screenshots, strain timings per method,
  export timings.

### Changed
- Initial guess: only nodes with a usable reference subset are correlated
  (the others are inpainted), the coarsest pyramid level searches the
  requested radius scaled to its voxels instead of the full radius in coarse
  voxels, the sub-voxel peak neighbourhoods are gathered without a Python
  loop, and on CUDA the direct kernel is used for any offset count when the
  template fits in shared memory (no FFT fallback). Micro-CT example at step 8
  with a partial mask on the RTX 5090: initial guess 95 s -> about 40 s.
- Slice viewer: the three slices can be arranged as a row, a column or a
  2 x 2 grid (XY / XZ left, YZ top-right; remembered in the session); the
  colorbar has its own axes, so changing a slice no longer shrinks the images.
  Displacement fields are NaN outside the valid nodes like strain (the
  inpainted values outside the region of interest are not shown or exported
  with `trimmed=True`). Default colormap `turbo`. The Slices / 3-D view
  switch is a prominent segmented control; the mask toolbar's target reads
  "Mask for: This frame / All frames" with an explanation.
- 3-D view: controls follow the mode (slice positions shared with the Slices
  tab, iso level, warp scale; arrow settings only with arrows), a background
  selector (dark / black / grey / white) with contrast-aware text, and a slim
  centred scalar bar in a plain sans-serif font.
- GUI layout after pyALDIC: run controls, results, exports and the console on
  the right, folding parameter sections with fixed-width inputs on the left
  (`Subset & search`, `Solver`, `Strain & units`, `Performance`, `Advanced`),
  inputs that react to the mouse wheel only when focused, the subset size shown
  as the odd voxel span. Results stay in memory and exports ask for their
  destination; the output folder and the VOI spin boxes are gone from the
  panel: the analysed box follows the region of interest drawn on the slices
  (`voi_from_mask`). Checkpoints are an advanced option, off by default.
- Two install flavours only: `pip install al-dvc` is the complete CPU
  application (PySide6, pyvista and pyvistaqt are regular dependencies now),
  `pip install al-dvc[gpu]` adds the CUDA backend. The `gui`, `gui3d`, `viz`
  and `dev` extras are gone.

### Added
- CUDA backend (`al_dvc.solver.cuda_kernels`, extra `gpu` = `numba-cuda[cu12]`):
  the Hessian precompute, the 12-DOF IC-GN and the 3-DOF ADMM kernels as
  numba-cuda kernels, one thread block per node, float32 sampling and
  reductions with float64 solves, masks / NaN voxels / stride / noise
  correction / look-ahead stop identical to the CPU kernels (same statuses and
  iteration counts, displacements within ~1e-5 voxel). `backend="auto"` (new
  default) uses the GPU when numba-cuda and a CUDA device are present and
  falls back to the CPU kernels otherwise; `cuda` / `numba` / `numpy` force a
  backend; the GUI has a backend selector with the detected device. RTX 5090
  vs 24-core CPU: 12-DOF kernel 28x, 3-DOF 39x; the micro-CT example runs in
  23 s instead of 190 s with the same agreement to MATLAB; `reports/gpu.pdf`
  (`scripts/make_gpu_report.py`), `tests/test_cuda_backend.py` (skipped without
  a GPU). The portable Windows bundle stays CPU-only.
- `icgn_predictive_stop` (default on): the IC-GN kernels apply the current step
  and stop when the steps contract by at least 2x and the predicted next step
  `dp_k^2 / dp_{k-1}` is below `icgn_dp_tol`, instead of spending one more
  sampling pass to confirm convergence: 13 % (12-DOF) and 31 % (3-DOF) fewer
  iterations on smooth synthetic fields, 3-DOF ADMM passes on the micro-CT
  example 4.1 / 4.0 / 3.9 -> 3.6 / 3.4 / 3.3 iterations, same solution within
  `icgn_dp_tol`. `tests/test_predictive_stop.py`.
- `init_coarse_factor` (`al_dvc.solver.coarse_init`): the NCC pyramid and a
  12-DOF IC-GN run on every k-th node per axis; displacement and gradient are
  interpolated trilinearly to all nodes as the initial guess of the full pass
  (pyALDIC's seed-propagation idea without the sequential wave). Also a GUI
  advanced parameter; `tests/test_coarse_init.py`.
- `icgn_noise_hessian` (default on): the IC-GN kernels subtract the expected
  reference-gradient noise inflation `c s^2 (I3 (x) M)` from the stored Hessian
  once a node's step is below half a voxel (`s^2` from the current ZNCC, the
  model of `uncertainty.py`), capped at half of the translation diagonal. The
  fixed point is unchanged; noisy synthetic data converge in 2x fewer iterations
  (SNR ~ 5: 16 -> 8 iterations per node), clean data are untouched, and the
  ADMM local passes on the micro-CT example need 4 instead of 7 iterations per
  node with the same agreement to MATLAB. `tests/test_noise_hessian.py`.
- `subset_stride`: sample every k-th subset voxel per axis (k^3 fewer samples
  per IC-GN iteration; the Hessian, the statistics and the uncertainty model
  use the sampled set); 4.7x faster local steps at k = 2 with subset 32.
  Also in the GUI's advanced parameters.
- `scripts/make_optimization_report.py` (`reports/optimization.pdf`): before /
  after stage timings, thread scaling, stride trade-off, initial-guess variants
  and the rejected experiments (fastmath on the search kernel, FFT correlation
  at the fine pyramid level, a trilinear-start IC-GN, skipping the finest
  pyramid level).

## [0.3.1] - 2026-09-03

GUI follow-ups: a 3-D view, mask drawing on the slices, batch runs.

### Added
- 3-D view tab in the GUI (`al_dvc.gui.view3d_scene`, `panels/view3d.py`,
  pyvista + pyvistaqt): field slices, node points, iso-surface,
  warped lattice, displacement arrows, volume slices, camera presets and PNG
  screenshots; interactive pyvistaqt widget with an off-screen fallback;
  `scripts/make_view3d_report.py` (`reports/view3d.pdf`).
- Mask drawing on the slice viewer (`al_dvc.gui.mask_editor`,
  `panels/mask_tools.py`): rectangle, ellipse, polygon and brush on any of the
  three slices, extruded through all slices / the current slice / a range, add
  or cut, invert / fill / clear, undo / redo, apply to the current or all
  frames, save as a mask volume; sessions store the drawing operations;
  `scripts/make_mask_tools_report.py` (`reports/mask_tools.pdf`).
- Batch runs: `al_dvc.gui.batch` (`run_session_file`, `BatchRunner`), the
  `File > Batch run...` dialog (job table, progress, log, stop, open a finished
  session) and the CLI `al-dvc batch a.aldvc b.aldvc --export npz summary`;
  `scripts/make_batch_report.py` (`reports/batch.pdf`).

### Fixed
- Windows bundle: the VTK modules pyvista loads lazily are collected by a
  build-time probe (a static analysis found 19 of them and the frozen 3-D view
  reported pyvista as missing); the self-test names the import failure.

## [0.3.0] - 2026-09-03

"Usable without code": a standalone graphical application and a portable
Windows bundle that needs no Python installation.

### Added
- Graphical application `al-dvc-gui` (`al-dvc gui`, `pip install al-dvc[gui]`):
  PySide6 window with volume/mask list, parameter form (memory estimate,
  VOI, advanced ADMM/IC-GN settings), background pipeline worker with progress,
  stop and log, three-plane slice viewer with displacement / uncertainty /
  strain overlays, result summary, exports (npz, mat, csv, vti, PDF), session
  files (`.aldvc`), English / Simplified Chinese, background kernel warm-up,
  self-test; offscreen tests and `scripts/make_gui_report.py` (`reports/gui.pdf`).
- Portable Windows bundle: `packaging/pyaldvc.spec` + `tools/build_exe.py`
  (PyInstaller onedir, `pyALDVC.exe` and `pyALDVC-console.exe --self-test`),
  `tests/test_frozen_bundle.py` driving the built executable, and
  `.github/workflows/build-exe.yml` attaching `pyALDVC-<version>-win64.zip`
  to every `v*` release.

## [0.2.0] - 2026-09-03

"Real-scan ready": validated against the MATLAB code on a micro-CT scan,
with masks on the deformed frame, per-node uncertainty, checkpoints and a
large-volume mode.

### Added
- Large-volume mode `gradient_mode="on_the_fly"`: the kernels evaluate the
  7-point stencil on the reference at the subset voxels instead of reading three
  stored gradient volumes; resident memory drops from 21 to 9 bytes per voxel
  (a 1500^3 scan fits in 32 GB) for about 15-20 % more local-step time. The
  pipeline logs the memory model (`memory_model`) at start;
  `scripts/make_large_volume_report.py` measures both modes.
- Per-frame checkpoints: `run_aldvc(..., checkpoint_dir=DIR)` writes one
  `frame_<k>.npz` per finished frame pair (plus `meta.json`) and reuses them on
  a later call; a directory written with other parameters, volumes, schedule
  or grid is rejected (`CheckpointMismatch`) unless `resume=False`. CLI:
  `al-dvc run --checkpoint DIR [--restart]`. `scripts/make_checkpoint_report.py`.
- Deformed-frame masks: a frame's mask now also applies when the frame is the
  deformed one. Masked voxels are NaN in the sampled volume, subset voxels whose
  interpolation stencil touches them drop out of the node's correlation (the
  subset statistics are recomputed on the remaining voxels), nodes that keep less
  than half their voxels are reported `invalid_subset`, and the NCC search treats
  masked voxels as featureless. `scripts/make_mask_report.py` shows the effect
  (`reports/deformed_mask.pdf`).
- `FrameResult.U_std`: per-node standard deviation of u, v, w from the IC-GN
  normal equations (noise-corrected Hessian, see `al_dvc.solver.uncertainty`),
  exported as `disp_std_u/v/w`, `disp_std` (npz `U_std`, vti `displacement_std`,
  mat `ResultDispStd`) and shown in the PDF report; `scripts/make_uncertainty_report.py`
  calibrates it against synthetic noise (`reports/uncertainty.pdf`).
- `al_dvc.io.matlab_results`: reader for the MATLAB ALDVC `results_ws*_st*.mat`
  files (0-based coordinates, `(N, 3)` / `(N, 3, 3)` layouts) and node matching.
- `scripts/compare_matlab.py`: node-wise cross-validation against the MATLAB
  results shipped with the reference code, with a solver-equivalence check
  (both codes' local solutions refined by the same kernel) and a ZNCC
  objective comparison; writes `reports/matlab_crossval_<tag>.pdf`.
  On the micro-CT example both codes' local solutions coincide to 0.001
  voxel once refined by the same kernel and the final fields agree to
  0.005 / 0.006 / 0.02 voxel (median, u / v / w); on the diverged `eyes`
  example pyALDVC reports the failure through status codes instead of
  returning an 86-voxel field.
- `icgn_dp_tol`: separate IC-GN parameter-increment tolerance (default 1e-3
  voxel); `icgn_tol` keeps the MATLAB relative gradient-norm meaning.
- `icgn_patience` and status code `stalled` (7): IC-GN gives up on a node after
  five iterations without objective improvement instead of running to the
  100-iteration cap; textureless regions no longer dominate the run time.
- The IC-GN kernels walk the active nodes in a block-cyclic order, so spatial
  clusters of skipped or hard nodes (masks, inpainted nodes, textureless
  layers, node subsets) no longer leave most threads idle (79k-node scan:
  local step 115 -> ~350 nodes/s together with the stall rule).
- Numba kernels for volume normalisation and the 7-point gradient;
  `compute_gradients_np` and `voi_mean_std` expose the NumPy reference and
  the VOI statistics.

### Changed
- The automatic `beta` selection uses the MATLAB L-curve score
  `|u-u_hat| + h^2 |F-grad u_hat|` by default (`beta_criterion="matlab"`); the
  previous z-normalised score remains available as `"normalized"`.
- IC-GN stops on the increment criterion at 1e-3 voxel instead of 1e-2. On
  real CT data with weak z-texture the looser value left a 0.03-0.05 voxel
  unconverged residual in `w`; the cost is about twice the local iterations.
- Pre-processing of a 1024x1024x306 scan (321 M voxels) drops from about
  30 s to 1.1 s (parallel Numba normalisation 0.2 s and gradients 0.9 s; the
  SciPy gradient alone took 9 s).

## [0.1.0] - 2026-09-02

Initial release: a complete Python port of the MATLAB ALDVC pipeline with
the pyALDIC architecture.

### Added
- `DVCPara` parameter set with validation, scalar-to-(x,y,z) broadcasting,
  JSON/YAML round trip; no interactive prompts anywhere.
- Volume I/O: TIFF stacks, slice folders, MATLAB `.mat` (v5/v7.3 with axis
  permutation), NumPy; streaming `FileVolumeProvider` with a bounded cache.
- Uniform hex8 node grid with VOI/mask trimming and subset-coverage tests.
- Numba kernels: tricubic (Keys), cubic B-spline and trilinear sampling;
  12-DOF and 3-DOF IC-GN with in-place subset reads, per-node Cholesky
  factors and status codes; NumPy reference implementations for testing.
- Initial guess: Hann-windowed phase-correlation global shift, texture-aware
  coarse-to-fine NCC pyramid with a Numba spatial-domain ZNCC kernel (FFT
  engine for large search windows), node-wise search-radius expansion,
  sub-voxel quadratic peaks, PCE quality factor, universal median test and
  harmonic (spring) inpainting.
- Global step: FEM (hex8, 2x2x2 Gauss) and finite-difference operator sets
  assembled once per mesh; Jacobi-PCG multi-RHS solver (direct LU for small
  meshes); lumped-mass nodal gradient; MATLAB-compatible L-curve `beta`
  auto-tuning; scaled ADMM with `accumulate` or `reset` dual updates.
- Strain: masked 3D Savitzky-Golay plane fit, finite differences, FEM nodal
  gradient, direct ADMM gradient; four strain measures and derived
  quantities in physical units; edge-trim validity flags.
- Multi-frame tracking with `FrameSchedule` and cubic cumulative composition.
- Exports: `.npz`, `.mat` (Python and MATLAB layouts), CSV, VTK `.vti` +
  `.pvd`, PDF report, parameter/summary JSON/YAML.
- CLI `al-dvc run|synth|info|plot`; synthetic data generator with exact
  Lagrangian warps; validation and benchmark scripts producing PDF reports.
- 110 pytest tests (kernel-vs-reference, operators, search, strain, full
  pipeline against analytic ground truth, exports, CLI).
