# pyALDVC design document

pyALDVC is a Python re-implementation of the MATLAB **Augmented Lagrangian
Digital Volume Correlation (ALDVC)** code (Yang, Hazlett, Landauer, Franck,
*Exp. Mech.* 2020), built on the architecture of **pyALDIC** (the 2D sibling).
This document records the decisions that were made *before* code was written
and the contracts that every module must respect.

Sections 1-3 describe the algorithm as it exists in MATLAB and what changes.
Sections 4-8 are the Python contracts. Section 9 is the roadmap, section 10 the cross-validation against the MATLAB code.

---

## 1. What ALDVC computes

Given a reference volume `f(X)` and a deformed volume `g(x)`, ALDVC solves
for a nodal displacement field `u` and a nodal displacement-gradient field
`F = grad(u)` on a regular grid of nodes by alternating two subproblems with
the Alternating Direction Method of Multipliers (ADMM):

* **Subproblem 1 (local)** -- at every node an affine subset warp is fitted
  with the inverse-compositional Gauss-Newton (IC-GN) method and a
  zero-normalised sum of squared differences (ZNSSD) criterion.
  The very first pass fits all 12 affine parameters (9 gradient + 3
  translation). Later ADMM passes hold `F` fixed at the global estimate and
  fit only the 3 translations, with a proximal penalty
  `mu/2 * |u - (u_hat + v)|^2` pulling the node toward the global solution.
* **Subproblem 2 (global)** -- a globally kinematically compatible field
  `u_hat` is found by minimising
  `beta/2 * |grad(u_hat) - (F - W)|^2 + mu/2 * |u_hat - (u - v)|^2`
  over the whole grid (finite-element or finite-difference discretisation).
* **Dual update** -- `W <- W + (grad(u_hat) - F)`, `v <- v + (u_hat - u)`.

Only 3-4 ADMM iterations are needed in practice. The output is `u_hat`
(smooth, compatible) and `grad(u_hat)` (the strain input).

## 2. MATLAB pipeline, section by section

| MATLAB section | What it does | Python module |
|---|---|---|
| S2 `ReadImageLarge3`, `funNormalizeImg3` | load `.mat` volumes, normalise by VOI mean/std | `io.volume_io`, `io.volume_ops` |
| S3 `IntegerSearch3Multigrid`, `funIntegerSearch3(Multigrid)` | FFT cross-correlation initial guess (`xcorr`, `phasecorr`, multigrid `bigxcorr`, windowed `bigxcorrUni`), q-factors (PCE, PPE), 27-point quadratic sub-voxel fit | `solver.integer_search` |
| S3 `RemoveOutliers3` | universal median test (Westerweel & Scarano), `inpaint_nans3` | `solver.init_disp`, `utils.outlier_detection`, `utils.inpaint` |
| S3 `MeshSetUp3`, `Init3` | 8-node hexahedral mesh on the grid, interleave `U0` | `mesh.grid_mesh` |
| S4 `LocalICGN3`, `funICGN3` | 12-DOF IC-GN per node, `stencil7` gradients, `ba_interp3` tricubic sampling | `solver.numba_kernels`, `solver.local_icgn` |
| S5 `Subpb23` / FD operator `funDerivativeOp3` + L-curve beta sweep | global step, beta auto-tuning | `solver.subpb2_solver`, `solver.global_operators`, `solver.beta_tuning` |
| S6 `Subpb13`, `funICGN_Subpb13` | 3-DOF IC-GN with fixed F and proximal penalty | `solver.subpb1_solver` |
| S7 `interp3(...,'makima')` composition | cumulative displacement in incremental mode | `core.pipeline._compose_cumulative` |
| S8 `ComputeStrain3`, `funGlobal_NodalStrainAvg3`, `funPlaneFit3`, `funDerivativeOp3` | strain from `u_hat`: direct / FD / plane fit / FEM; infinitesimal, Green-Lagrange, Euler-Almansi, Hencky; unit conversion | `strain.*` |
| `PlotFiles/*` | figures | `viz.*`, `export.export_report` |

### 2.1 Things the MATLAB code does that pyALDVC deliberately changes

1. **No interactive prompts.** Every `input()` becomes a validated parameter
   with a documented default (`DVCPara`). Runs are reproducible and scriptable.
2. **Per-node subset caching is impossible in 3D.** pyALDIC pre-extracts every
   subset (`(N, S, S)` arrays). In 3D that is `N * S^3` voxels -- for
   `N = 3e4, S = 33` that is 1.1e9 voxels per array, ~35 GB in float32. The
   kernels therefore read the reference volume, its three gradient volumes
   and the mask **in place**; only the per-node 12x12 Hessian, subset mean and
   normalisation are cached (`N * 147` doubles).
3. **Global step solved with PCG, not a direct solve.** The global operator is
   `beta * L + mu * M` with `beta ~ 1e-2..3e-1 * h^2 * mu`, so the system is
   `mu * (M + O(1) * L~)` and extremely well conditioned (kappa <~ 10).
   Jacobi-preconditioned CG converges in ~10-20 iterations. This avoids the
   O(N^2) fill-in of a 3D sparse LU. The three displacement components share
   one scalar operator, so they are solved together as a 3-column RHS.
4. **Operators assembled once, beta enters as a scalar.** The stiffness-like
   `Kg = int grad(N)^T grad(N)`, mass `M = int N^T N` and the three
   gradient-mass matrices `G_j = int (dN/dx_j)^T N` are assembled once per
   mesh. The beta sweep (L-curve tuning) and every ADMM iteration reuse them.
   The FD path uses the same interface with `Kg = sum_j D_j^T D_j`, `M = I`,
   `G_j = D_j^T` (`D_j` = central-difference operators), so FEM and FD are two
   operator sets behind one solver.
5. **Dual variables accumulate by default** (standard scaled ADMM). MATLAB's
   FD path accumulates, its FEM path resets `W = grad(u_hat) - F` every
   iteration; pyALDIC resets too. Both are available
   (`dual_update = "accumulate" | "reset"`); the synthetic report compares them.
6. **Initial guess.** `bigxcorr` multigrid is replaced by an explicit
   coarse-to-fine pyramid: an optional global rigid pre-shift by phase
   correlation (Hann-windowed, on a downsampled VOI), then per-node
   normalised cross-correlation on block-averaged levels. The number of
   coarse levels is chosen automatically so that (a) the search window fits
   and (b) the downsampled volume keeps at least 35 % of the full-resolution
   contrast -- block averaging washes out speckle whose correlation length is
   smaller than the block, and correlating such a level only yields random
   peaks. The template is `min(winsize, 16)` per axis unless `init_subset`
   is given (the NCC only has to find the integer peak; IC-GN refines with
   the full subset). When more than 5 % of the peaks sit on the search
   boundary, *only those nodes* are re-searched with a doubled radius; a peak
   on a side where the window was clamped to the volume boundary is not
   counted as clipped. Two interchangeable engines compute the NCC maps:
   a Numba spatial-domain kernel (one multiply-add per template voxel and
   offset, window sums from a per-node summed-area table, parallel over
   nodes) and an FFT engine (zero-padded to fast 2,3,5-smooth lengths,
   denominators from a Numba summed-area table on the valid region). The
   direct kernel is used while `offsets x template voxels <= 3e7` (it is
   3-5x faster there); both agree to 1e-7.
7. **Masks (VOI volumes).** Nodes and voxels outside a boolean mask are
   excluded from the ZNSSD sums (masked subsets), from the FEM assembly
   (elements touching an invalid node are dropped) and from the strain
   neighbourhoods. The MATLAB code has no mask support.
8. **Explicit node status codes** replace the `stepwithinwhile > MaxIterNum`
   convention: `0` converged, `1` max-iter, `2` out of bounds, `3` invalid
   subset (mask / low texture), `4` singular Hessian, `5` NaN.
9. **Strain on a grid is a filter.** The MATLAB plane fit (`funPlaneFit3`)
   solves a least-squares problem per node in a triple loop. On a regular
   grid the weighted plane fit is a separable convolution (3D
   Savitzky-Golay); with a validity mask it is 14 convolutions plus a batched
   4x4 solve. Same numbers, orders of magnitude faster.
10. **Frame schedule** (accumulative / incremental / custom reference tree)
    is taken from pyALDIC, replacing `trackingMode` + `newFFTSearch`.
11. **Local steps can run in tiles.** Every local kernel addresses `f`, `gx`,
   `gy`, `gz`, `mask` and `g` relative to a node centre and none reduces across
   nodes, so a block of nodes can be solved against a crop of the volumes with
   the crop's origin subtracted from the coordinates -- no kernel signature
   changes in any backend. `para.tile_local` (0 = off) is the target box edge;
   the halo is derived from the subset, the gradient stencil, the measured
   initial guess, the subset stretch, the search radius and the interpolation
   margin, and a subset that leaves its *box* rather than the volume is re-solved
   whole rather than reported out of bounds. The precompute is bit-identical
   tiled; the solve moves the displacement by ~1e-14 voxels, because a
   tile-local `x0` rounds `x0 + P[9]` differently. See `al_dvc.solver.tiling`
   and `reports/large_volume.pdf`.
12. **IC-GN stopping rule.** MATLAB stops when the gradient norm of the ZNSSD
   functional has dropped below `tol` times its *initial* value. From an
   integer initial guess that takes ~28 iterations and reaches ~0.04 voxel in
   the weakly textured z direction of a CT scan; from a sub-voxel initial
   guess the same rule is far stricter. pyALDVC keeps that criterion
   (`icgn_tol`) and adds the DIC-standard parameter-increment criterion
   `icgn_dp_tol` (1e-3 voxel), which is the one that normally fires.
   `scripts/compare_matlab.py` shows that when both codes' local solutions
   are refined by the same kernel they coincide to 1e-3 voxel, i.e. the two
   IC-GN implementations minimise the same functional; the stored solutions
   differ only by how early each code stopped and by the outlier rules.

## 3. Numerical choices and why

| Choice | pyALDVC | Rationale |
|---|---|---|
| Image gradient | 7-point central stencil (`[-1/60, 3/20, -3/4, 0, 3/4, -3/20, 1/60]`), zero in a 3-voxel border | identical to MATLAB `stencil7` and pyALDIC; O(h^6) |
| Pre-smoothing | optional Gaussian `prefilter_sigma` applied to every normalised volume before gradients/correlation | the stencil amplifies white noise ~1.1x; at SNR < 5 a 0.8-voxel blur lowers displacement RMSE by ~1.5-2x (validation report) |
| Sub-voxel interpolation | `cubic` = Keys cubic convolution (a = -0.5, what `ba_interp3` does), `bspline` = cubic B-spline on pre-filtered coefficients (most accurate, SciPy `spline_filter`), `linear` = trilinear (fastest) | user-selectable; default `bspline` (was `cubic` up to 1.2.1): the interpolating spline has the smaller sub-voxel error and costs 4 bytes per voxel for the coefficient array. Pass `interp_method="cubic"` for MATLAB parity |
| ZNSSD statistics | over mask-valid voxels of the subset; `bottom = sqrt(sum (f - mean)^2)` (= MATLAB `sqrt((n-1)*var)` with the sample variance) | MATLAB convention, keeps `b` scaling identical and ZNCC <= 1 |
| IC-GN convergence | relative gradient norm `< icgn_tol` (MATLAB criterion, 1e-2) OR absolute `< 1e-5` OR parameter increment `|dP| < icgn_dp_tol` (1e-3 voxel, gradient terms scaled by `winsize/2`) | the MATLAB relative criterion depends on the starting point (from a sub-voxel initial guess it is far stricter than from an integer one), so the increment criterion is the operative one. At 1e-2 (the pyALDIC value) it leaves 0.03-0.05 voxel unconverged along weakly textured directions of real CT data; 1e-3 costs about twice the local iterations (7 -> 13 on the `20190504_cut` scan) and is the DIC-literature value |
| IC-GN stall detection | a 12-DOF node is abandoned (status `stalled`, best-ZNCC iterate returned) after `icgn_patience` (5) iterations that do not raise the ZNCC by 1e-4; a 3-DOF node after that many iterations that do not shrink the step norm | on the `20190504_cut` scan the top six node layers lie outside the specimen: there MATLAB and pyALDVC both produced garbage and pyALDVC spent 30-40 iterations per node (max 100), more than doubling the run time. The 3-DOF rule cannot use the ZNCC because the proximal term legitimately lowers it |
| Parallel scheduling | the IC-GN kernels walk the list of active nodes in a block-cyclic order over 64 stripes (`SCHEDULE_LANES`), so every static `prange` chunk touches all regions of the grid while still processing runs of consecutive nodes | Numba's static chunks are contiguous index ranges, i.e. grid slabs: on the `20190504_cut` scan the six textureless top layers made their threads 4-6x slower than the rest and set the wall time (115 instead of ~450 nodes/s); masks, inpainted nodes skipped in the 3-DOF passes and node subsets cluster the same way. `numba.set_parallel_chunksize` had no measurable effect with the OpenMP layer, and querying the thread count inside a kernel disables on-disk caching, hence the thread-independent schedule. The remaining imbalance is the P-core/E-core speed ratio of hybrid CPUs |
| Warp composition | 4x4 homogeneous, `W(P) <- W(P) W(dP)^-1`, inverse via 3x3 cofactors | closed form, no `np.linalg` in kernels |
| Hessian solve | in-kernel Cholesky (12x12 SPD) with fallback to pivoted Gaussian elimination | no allocations in the hot loop |
| Global step | hex8 FEM with 2x2x2 Gauss (exact for trilinear on rectangular cells) or FD; scalar operator, PCG (Jacobi) reused for u, v, w | see 2.3, 2.4 |
| beta tuning | MATLAB list `[sqrt(1e-5), 1e-2, sqrt(1e-3), 1e-1, sqrt(1e-1)] * mean(h)^2 * mu`; score `|u-u_hat| + h^2 |F-grad u_hat|` with the discrete minimum (`beta_criterion="matlab"`, default) or a z-normalised sum with log-quadratic refinement (`"normalized"`) | parity with MATLAB. On the `20190504_cut` scan the normalised score picked 0.0054 where MATLAB picked 0.0202, and the final field's ZNCC was lower with the smaller beta (less weight on the gradient term makes `grad(u_hat)` a worse subset warp) |
| Nodal gradient of `u_hat` | lumped-mass L2 projection `F_ij = M_L^-1 G_j^T u_i` (FEM) or `D_j u_i` (FD) | exact for linear fields, O(h^2), one sparse mat-vec per component |
| Cumulative composition | cubic spline on the node grid after odd-reflection padding (10 nodes) | reproduces linear fields to 1e-5 up to the grid edge; MATLAB uses `makima` |
| Strain plane fit | weighted 3-D Savitzky-Golay via 14 correlations + batched 4x4 solves | identical numbers to the MATLAB per-node loop, vectorised; masks enter as zero weights |
| Outlier test | universal median test (3x3x3, eps = 0.1 voxel), threshold default 2.0 | Westerweel & Scarano 2005 |
| NaN filling | spring model: sparse Laplacian solve with known nodes as Dirichlet data (= `inpaint_nans3` method 0/1) | exact analogue, vectorised |
| Displacement uncertainty | `Cov(P) = 2 s^2 H0^-1 + c s^4 H0^-1 (I3 (x) M) H0^-1` with `s^2 = (1 - ZNCC) bottomf^2 / n` from the residual, `H0 = H - c s^2 (I3 (x) M)` the noise-corrected Hessian, `c` the stencil noise gain and `M` the subset moment matrix; translation block -> `U_std` | zero extra cost (the Hessians are stored anyway); the plain `2 s^2 H^-1` estimate is 2-3x too small at SNR 3 because the noisy reference gradient inflates `H` and the gradient-noise x deformed-noise product adds variance. Calibrated 20-35 % below the empirical error for SNR >= 3 (`reports/uncertainty.pdf`) |
| Deformed-frame masks | masked voxels of the deformed frame are NaN in the sampled array; a subset voxel whose interpolation stencil touches one is dropped from that node's ZNSSD and the subset statistics are recomputed on the remaining voxels every iteration; a node keeping fewer than 27 voxels or less than half of its reference-valid voxels is `invalid_subset`; the NCC search sees masked voxels as featureless (0) | no kernel signature change, no extra memory unless a mask is given; the valid-fraction rule keeps the optimiser from sliding subsets into the mask (fewer voxels would otherwise lower the normalised residual for free). Nodes next to a corrupted region recover the clean-data accuracy (`reports/deformed_mask.pdf`) |
| Precision | volumes float32 in memory, all kernel accumulations float64 | halves RAM, no accuracy loss (verified in tests) |
| Pre-processing | normalisation statistics and the 7-point gradient in parallel Numba kernels (`voi_mean_std`, `_gradient_stencil7`), NumPy/SciPy references kept for tests | the SciPy `correlate1d` path took 30 s on a 1024x1024x306 scan, more than the whole local step for 80k nodes |

### What the pyramid search correlates

`pyramid_search` correlates only the nodes whose reference subset is valid
(`mesh.node_valid`, i.e. inside the mask and well conditioned); the rest are
inpainted between levels like failed peaks. The coarsest level searches
`coarse_radius(radius, factor)` = ceil(radius / factor) + 1 coarse voxels
(at least 2), so the requested fine-voxel radius is covered once and the
auto-expansion handles under-estimated motion; the former "full radius in
coarse voxels" rule made that level the most expensive part of a run. On
CUDA the direct ZNCC kernel handles any offset count when the template fits
in shared memory, so the expansion re-searches never fall back to the CPU FFT.

### Coarse-lattice initial guess

`coarse_init.py` (`init_coarse_factor = k > 1`) runs the NCC pyramid and the
12-DOF IC-GN on every k-th node per axis (a `DVCMesh` of its own built with
`mesh_setup` on the sub-sampled axes, `node_valid` taken from the fine mesh)
and interpolates `U` and `F` trilinearly (`RegularGridInterpolator`, linear
extrapolation for the boundary layers the stride drops, NaN coarse nodes
filled from the nearest finite one) to every node as the start of the full
pass, which then begins within ~0.1 voxel with the local gradient already in
place. This is pyALDIC's seed-propagation idea (solve few nodes, propagate
U and F) in a parallel-friendly form: no sequential wave, every node still
runs the full IC-GN. The NCC cost drops by k^3 (confocal example: initial
guess 50 -> 17 s, run 233 -> 206 s with the same result); on clean synthetic
data the fine pass also needs fewer iterations (2.9 -> 1.8), on the noisy
scan it does not. Frames that reuse a previous solution (`previous`) skip it.

### CUDA backend

`cuda_kernels.py` holds numba-cuda versions of `precompute_nodes`,
`icgn_12dof_parallel` and `icgn_3dof_parallel` with the same contracts. One
thread block (256 threads) solves one node: the threads stride over the
subset voxels, sampled values go to a per-block scratch row, the ZNSSD
statistics and the 12 gradient components are block-reduced in shared
memory, and thread 0 runs the per-iteration control (12x12 Cholesky in
float64, warp composition, the stopping, stall, noise-correction and
look-ahead rules) and broadcasts the decision. Sampling and accumulation are
float32 (consumer GPUs run float64 at 1/64 rate); the per-thread partial sums
cover ~100 voxels, so the displacement agrees with the CPU kernels to ~1e-5
voxel with identical statuses and iteration counts. Launches are chunked
(2048 nodes) so a display GPU never runs one kernel for more than a fraction
of a second (Windows TDR) and progress can be reported; reference volumes
are uploaded once per array object and cached across the ADMM passes.
Everything is imported lazily and `cuda_available()` compiles a probe kernel
once, so a CPU-only installation never touches CUDA; `backend="auto"`
falls back to the CPU kernels, `"cuda"` raises when the GPU is unusable. The
kernels are compiled at first use for the installed card, so any NVIDIA GPU
the CUDA 12 toolchain supports works (the CPU kernels remain the reference).
Not on the GPU yet: the NCC initial guess and the global step; the portable
Windows bundle is CPU-only.

### Look-ahead stopping

The increment criterion (`icgn_dp_tol`) discards the step that is already
below the tolerance, so a node's last iteration is a full sampling pass spent
on confirming convergence. With `icgn_predictive_stop` the kernels apply the
current step and stop when the steps contract by at least
`PREDICT_CONTRACTION` (2x) and the predicted next step `dp_k^2 / dp_{k-1}` is
below `icgn_dp_tol`; the result is at most that predicted step from the
discarded-step solution and in practice closer to the fixed point. Smooth
fields converge in one iteration less (12-DOF 13 %, 3-DOF 31 % fewer
iterations); noisy data, whose steps do not contract regularly, are hardly
affected.

### Noise-corrected Gauss-Newton steps

IC-GN keeps the reference-subset Hessian `H = sum J J^T` fixed. With noisy
data `E[H] = H0 + c s^2 (I3 (x) M)` (section 6 of `uncertainty.py`: `c` the
variance gain of the gradient stencil, `s^2` the per-voxel residual variance,
`M` the subset moment matrix), so the plain steps are too short by the
inflation and the iteration converges linearly (16 iterations per node at
SNR ~ 5 instead of 6). Once a node's step is below `NOISE_CORR_STEP` (0.5
voxel, so that `1 - ZNCC` measures noise rather than misalignment), the
kernels solve with `H - c s^2 (n_valid / n_full) pattern` (re-factored per
iteration, 12x12 Cholesky, negligible), keeping at least half of the
translation diagonal: real CT noise is neither white nor Gaussian, and the
full correction over-shoots there (steps oscillate, the 3-DOF passes take more
iterations and the ADMM stops early on a worse answer), while the half cap
gives the same agreement with the MATLAB result as no correction and 6.8 /
4.1 / 4.0 / 3.9 IC-GN iterations per ADMM pass instead of 8.1 / 7.3 / 6.9 /
6.5 on the confocal example. The fixed point `b = 0` does not depend on the Hessian,
so the solution is the same; `icgn_noise_hessian=False` restores the plain
steps (the 3-DOF ADMM kernel corrects its translation block the same way).

Since 0.10.1 the correction is **off by default** and sits in the application's
advanced settings. The MATLAB ALDVC has no such step, and the correction rests
on an assumption the data do not always meet: `s^2` is taken from the residual,
`1 - ZNCC`, which measures the noise of both volumes together and is split
evenly between them. With a clearly cleaner reference (an averaged scan, or
synthetic noise added to a copy of it -- the DVC Challenge noise-floor protocol)
the reference Hessian is barely inflated, the correction removes up to half of
its diagonal anyway, the steps overshoot by up to 2x and oscillate, and the
patience test stops the node as stalled. Measured on a static 96^3 speckle pair
with 2 % Gaussian noise in the deformed volume only (subset 16, step 8, 729
nodes): 52 % of the nodes converged with AL-DVC and 10 % with the local solver
alone when the correction was on, 100 % without it; with the same noise in both
volumes every setting converged. A node that does not converge is filled from
its converged neighbours (local pass) or takes the global estimate (ADMM
passes); in a static test that smooth fill is close to zero, so the noise floor
measured that way looked better than it was. `U_std` uses the same equal-noise
model and overestimates the error of a clean-reference pair whichever setting is
used: about 5-7x at the median, more than 25x at the 90th percentile, and up to
tens of voxels at a few nodes (same test; with the noise in both volumes it
tracks the error).

## 4. Coordinate and layout contracts

These are the rules every module follows. Violations are bugs.

* **Volumes** are `(nz, ny, nx)` NumPy arrays indexed `vol[z, y, x]`. This
  is what `tifffile` returns for a page stack and what `napari`/`pyvista`
  expect. MATLAB ALDVC stores `vol(x, y, z)`; `load_volume_mat` permutes
  axes so that the *same physical voxel* is addressed by `vol[z, y, x]`.
* **Node coordinates** are `(N, 3)` float64 with columns `[x, y, z]`, in
  voxels, 0-based. The physical position is `coords * voxel_size`.
* **Grid fields** are `(nz, ny, nx)`, the same axis order as volumes, so a
  displacement grid can be overlaid on the volume with no permutation.
  Node index `n = iz * ny * nx + iy * nx + ix`, i.e. `field.reshape(nz, ny, nx)`.
* **Displacement** `U` is `(N, 3)` with columns `[u, v, w]` = displacements
  along `x`, `y`, `z`. `U.ravel()` is the interleaved DOF vector
  `[u0, v0, w0, u1, ...]` used by the global solver.
* **Displacement gradient** `F` is `(N, 3, 3)` with `F[n, i, j] = du_i/dx_j`
  (deformation gradient minus identity). `F.ravel()` is row-major
  `[F11, F12, F13, F21, ...]`. (MATLAB interleaves column-major
  `[F11, F21, F31, F12, ...]`; the `.mat` exporter writes both.)
* **Warp parameters** `P` is `(12,)`: `P[0:9] = F.ravel()`, `P[9:12] = U`.
  The warp of a subset point with offset `X = x - x0` from the node is
  `x_def = x0 + P[9:12] + (I + F) X`.
* **Subset** `winsize = (wx, wy, wz)` (even integers); the subset spans
  `x0 - wx/2 .. x0 + wx/2` inclusive, i.e. `wx + 1` voxels per axis.
* **Elements** are hex8 `(E, 8)` int64 with the standard ordering
  `n0=(ix,iy,iz), n1=(ix+1,iy,iz), n2=(ix+1,iy+1,iz), n3=(ix,iy+1,iz)`,
  `n4..n7` the same with `iz+1`. `-1` marks a dropped element row.
* **Masks** are boolean `(nz, ny, nx)`, `True` = valid material.

## 5. Package layout

```
src/al_dvc/
  __init__.py, __main__.py, _numba_compat.py, cli.py
  core/     config.py (DVCPara, defaults, validation)
            data_structures.py (VOIRange, FrameSchedule, DVCMesh, FrameResult,
                                StrainResult, PipelineResult, VolumeProvider)
            pipeline.py (run_aldvc)
  io/       volume_io.py (tiff / mat / npy / slice folders; lazy providers)
            volume_ops.py (normalise, gradients, VOI clamp, prefilter)
            session_bundle.py, session_serialize.py, session_paths.py (session files)
  mesh/     grid_mesh.py (uniform hex8 grid, mask trimming, neighbours)
            hex8.py (shape functions, Gauss points)
  solver/   interp_kernels.py (numba tricubic / bspline / trilinear)
            numba_kernels.py (12-DOF + 3-DOF IC-GN, Hessian precompute)
            reference_kernels.py (NumPy reference of the above, for tests)
            local_icgn.py (S4 dispatcher), subpb1_solver.py (S6 local)
            global_operators.py (FEM / FD operator sets), subpb2_solver.py
            beta_tuning.py, integer_search.py (NCC, global shift, pyramid)
            init_disp.py (outlier removal + inpainting of the initial guess)
  strain/   compute_strain.py, gradient_methods.py, strain_types.py
  utils/    outlier_detection.py, inpaint.py, grid_interp.py, validation.py
  export/   export_npz.py, export_mat.py, export_csv.py, export_vtk.py,
            export_params.py, export_report.py
  viz/      slices.py (matplotlib orthogonal slices), volume.py (pyvista, optional)
```

## 6. Memory and performance model

Let `V = nz*ny*nx` (voxels), `N` nodes, `S = prod(winsize + 1)` subset voxels.

| Resident array | dtype | size |
|---|---|---|
| reference volume (normalised) | float32 | 4V |
| reference gradients gx, gy, gz (`gradient_mode="stored"`; 0 with `"on_the_fly"`, where the kernels evaluate the stencil on f) | float32 | 12V |
| deformed volume (normalised) | float32 | 4V |
| cubic B-spline coefficients of the deformed volume (`interp_method="bspline"`, the default; none with `cubic` or `linear`) | float32 | 4V |
| masks (optional) | uint8 | 2V |
| per-node cache: H (12x12), meanf, bottomf, n_valid | float64 | 147N * 8 |
| per-node results U, F, status, iter, zncc | float64 | ~13N * 8 |
| global operators Kg, M, G_x, G_y, G_z | CSR float64 | ~27N nnz each |

Total 25 V bytes (13 V with `gradient_mode="on_the_fly"`, at 15-20 % more
local-step time). A 512^3 volume pair costs 3.4 GB (1.7 GB); 1024^3 costs
26.8 GB (14.0 GB); 1536^3 costs 91 GB (47 GB). `interp_method="cubic"` or
`"linear"` saves the coefficient array, 4 V. `memory_model` computes these
numbers and the pipeline logs them at start. Frames stream from disk through
`VolumeProvider` so only one reference and one deformed volume are resident;
`ListVolumeProvider` (in-memory sequences, the GUI) normalises on demand and
keeps three normalised frames, not one per frame.

Kernel cost per IC-GN iteration: `N * S / stride^3` samples, each a 64-tap
tricubic read plus ~30 flops; about 2.1 ns per sampled voxel and iteration
wall clock on 24 threads (15x over one thread). The sampler keeps its 4-tap
weights in scalars: a `np.empty(4)` per axis and sample is a heap allocation
in Numba and made the sampler 2.6x slower. The ZNCC numerator is accumulated
in the gradient pass (one read of the reference and its gradients per voxel
and iteration). `subset_stride = k` samples every k-th voxel per axis of the
subset (k^3 fewer samples; the Hessian, the ZNSSD statistics and the
uncertainty moment matrix use the sampled set): the noise sensitivity of a
subset with k^3 fewer voxels, the smoothing bias of the full span. Measured
numbers are in `reports/performance.pdf` (`scripts/benchmark_performance.py`)
and the optimisation study in `reports/optimization.pdf`
(`scripts/make_optimization_report.py`, which also records what was tried and
rejected: fastmath on the search kernel, FFT correlation at the fine pyramid
level, a trilinear-start IC-GN, skipping the finest pyramid level). The global
step is negligible (PCG on a well-conditioned scalar system); the NCC initial
guess costs ~0.1 ms per node and level with the direct kernel (fine levels
search radius 2, `pyramid_fine_radius`, and expand automatically when a peak
is clipped).

Parallelism: numba `prange` over nodes (no GIL, no per-node allocation in the
loop except one `S`-sized scratch buffer per node), `scipy.fft` with
`workers=-1` for the NCC search, sparse BLAS for the global step.

## 7. Robustness features

* Input validation at the boundary (`validate_dvcpara`, `validate_volumes`):
  shapes, dtypes, NaN/Inf, VOI in bounds, `winsize` vs volume size,
  `winstepsize` vs `winsize`, mask coverage.
* Node validity from the mask and subset coverage (`min_valid_ratio`);
* Subset splitting at boundaries (`subset_split`, on by default; without a mask
  nothing is split): a subset whose
  window holds masked voxels keeps the 6-connected in-mask component around its
  centre (flood fill at full resolution, packed keep bits for the affected nodes
  only, `docs/plans/2026-09-07-subset-splitting.md`); the hex8 mesh drops every
  element whose corners are separated by the mask inside its box (pyALDIC's
  `mark_bridging` in 3-D) and `DVCMesh.edge_ok (N, 3)` records the cut +x/+y/+z
  edges, which the FD operators, the inpainting, the median test and the strain
  fit respect. Every zero of the mask is a boundary: the region edge, holes,
  cracks; a crack front leaves the window and the element connected, as in 2-D.
  The three backends share the gate (the CUDA kernels read the same packed rows
  from the device), and a cut subset takes its initial guess from its own side
  because the integer search still correlates the whole template;
  low-texture subsets rejected by a Cholesky check on the Hessian.
* Out-of-bounds warps, singular updates and NaNs terminate a node with a
  status code instead of an exception; bad nodes are inpainted from good
  neighbours (`fill_nan_spring`) and reported.
* Universal median test on the NCC initial guess and on the local IC-GN field.
* Search-radius auto-expansion when NCC peaks sit on the search boundary;
  optional global rigid pre-shift for large motions; multi-level pyramid.
* Bounded caches (reference bundle, precompute cache) so long incremental
  sequences run in flat memory; partial results are returned on cancel.
* Deterministic: no random numbers in the pipeline.

## 8. Public API

```python
from al_dvc import dvcpara_default, run_aldvc, load_volumes, warmup
warmup()                                   # optional: compile the Numba kernels up front
para = dvcpara_default(winsize=32, winstepsize=16, voxel_size=(1, 1, 1))
result = run_aldvc(para, volumes, masks=None, progress_fn=None, stop_fn=None, compute_strain=True)
result.result_disp[k].U        # (N, 3) voxels, pair k
result.result_disp[k].U_accum  # (N, 3) cumulative from frame 0
result.result_disp[k].admm     # beta, ADMM residuals, per-pass IC-GN diagnostics
result.result_strain[k].exx    # (N,) etc.; .field("exx") NaNs out unreliable nodes
result.dvc_mesh.coordinates    # (N, 3)
result.dvc_mesh.grid_shape     # (nz, ny, nx) of the node grid
```

`DVCPara.__post_init__` broadcasts scalars to `(x, y, z)` triples and
validates, so `dataclasses.replace(para, winsize=24)` is as safe as
`dvcpara_default(winsize=24)`.

CLI: `al-dvc run config.yaml`, `al-dvc synth ...`, `al-dvc info volume.tif`,
`al-dvc plot results.npz --field exx --slice z`.

## 9. Roadmap

| Phase | Content |
|---|---|
| **0.1 (this)** | core library, numba CPU backend, FEM/FD global step, pyramid NCC, masks, strain, exports (npz/mat/csv/vtk/pdf), CLI, synthetic validation reports |
| 0.1.x | real-data hardening: node-wise cross-validation against the MATLAB ALDVC results shipped with the reference code (`scripts/compare_matlab.py`, `reports/matlab_crossval.pdf`), memory / throughput profile on a full 1024x1024x306 confocal pair, robustness on the `eyes` data set (where the MATLAB IC-GN does not converge), GitHub repository + CI |
| 0.2 (released 2026-09-03) | "real-scan ready": deformed-frame masks in the kernel, per-node displacement uncertainty from the stored Hessian factors, per-frame checkpoints and resume, large-volume mode with on-the-fly gradients, tutorial notebook, PyPI publishing workflow (trusted publishing; the first upload needs the one-time PyPI setup described in `.github/workflows/publish.yml`). A coarse-to-fine IC-GN was considered and deferred: the current pipeline already converges at 100 % of the nodes for 30 degree rotations and 20 % strains on synthetic speckle, so the remaining hard cases (`eyes`) need larger subsets and a deformation-aware initial guess rather than resolution levels |
| 0.3 (released 2026-09-03) | standalone PySide6 GUI in `al_dvc.gui` (see section 11): `AppState` + panels + worker thread + sessions + JSON-dictionary i18n + kernel warm-up + self-test, three-plane slice viewer with node-grid overlays; portable Windows bundle (PyInstaller spec, build script, frozen-bundle tests, release workflow attaching `pyALDVC-<version>-win64.zip` to each tag) |
| 0.3.1 | GUI follow-ups: pyvista 3-D view, mask drawing on the slice viewer, batch runs over several sessions (dialog and `al-dvc batch`) |
| 0.4 | GPU backend (numba.cuda: tricubic sampling + per-node IC-GN, one block per node; global step stays on the CPU). A 2-3 day prototype measures the real speed-up first; Blackwell (sm_120) support in numba-cuda must be confirmed |
| later | adaptive octree mesh (3D analogue of pyALDIC's quadtree) with hanging-node hex elements; second-order (30-DOF) subset shape functions to remove the first-order curvature bias; enriched shape functions at a crack front, where the window stays connected and subset splitting cannot help |

Decisions recorded 2026-09-02: GUI before GPU (the CPU code already handles the
82,800-node reference case in minutes, whereas nobody has used the code on real
scans yet); the GUI is a standalone pyALDVC application, not a mode inside
pyALDIC.


## 10. Cross-validation against the MATLAB code

`scripts/compare_matlab.py` runs pyALDVC on the data set shipped with the
MATLAB code (`DVC_images/20190504_cut_01/02.mat`, confocal, 1024x1024x306
uint16) with the parameters of `results_ws32_st8.mat` (subset 32, step 8,
finite-difference global step, cubic interpolation, `dual_update="reset"`,
`beta` from the L-curve) on exactly the MATLAB node positions, and compares
node by node. The lowest MATLAB node layer touches the volume border and is
dropped by the margin rule; 79,200 of the 82,800 nodes remain. The report is
`reports/matlab_crossval_ws32_st8.pdf`.

Two comparisons are independent of either code's stopping rule and outlier
handling and therefore decisive:

* **Solver equivalence.** Both codes' local IC-GN solutions are refined by the
  pyALDVC kernel to an increment tolerance of 1e-4. On 15,769 interior nodes
  the refined solutions differ by a median of 0.0001 / 0.0001 / 0.0012 voxel
  (u / v / w) and the gradients by 4e-5. The two implementations minimise the
  same functional. 7 % of the nodes end in distinct optima, almost all in
  `w`, because the scan has 7x less gradient energy along z than in-plane
  (mean squared gradient 0.57 / 0.50 / 0.08) and the ZNSSD surface is flat
  along z (Hessian uncertainty proxy `sqrt(H^-1)` 2.5x larger for `w`).
* **Objective values.** The ZNCC of every stored solution, evaluated with the
  pyALDVC kernel on the 61,699 nodes converged in both codes: local solutions
  0.9243 (pyALDVC) vs 0.9228 (MATLAB), refined 0.9269 vs 0.9267, final AL-DVC
  fields 0.9210 vs 0.9200. pyALDVC is never below MATLAB.

Node-wise differences pyALDVC - MATLAB on the 54,401 interior nodes converged
in both codes (voxel; gradients dimensionless):

| quantity | median abs (u, v, w) | rms (u, v, w) | > 0.1 voxel |
|---|---|---|---|
| local IC-GN | 0.0044, 0.0049, 0.041 | 0.080, 0.089, 0.224 | 23 % |
| final AL-DVC | 0.0048, 0.0055, 0.020 | 0.066, 0.070, 0.195 | 13 % |
| final gradient F | 8.8e-4 (mean of 9) | 9.5e-3 | 22 % (> 1e-2) |

The in-plane agreement (0.005 voxel) is at the level of the convergence
tolerances. The `w` differences come from three sources, all understood:
both codes stop early along the flat z direction (MATLAB's relative-gradient
rule moves by 0.04 voxel when refined, pyALDVC's increment rule at 1e-2 by
0.03, which is why `icgn_dp_tol` is now 1e-3); the outlier rules differ
(MATLAB's `RemoveOutliers3` and pyALDVC's universal median test both flag
10-15 % of the nodes on this scan, not the same ones); and the distinct optima
above.

Other findings from the same run:

* The automatic `beta` equals the MATLAB value (0.02024) with the MATLAB
  L-curve score; the z-normalised score picked 0.0054 and gave a lower final
  ZNCC, hence the change of default.
* The six upper node layers of the MATLAB VOI lie outside the specimen. MATLAB
  reports |U| > 10 voxel at 60-80 % of those nodes; pyALDVC marks them
  `stalled` / `out_of_bounds` (6,191 + 910 of 79,200) after a few iterations
  instead of iterating to the cap. pyALDVC converges 72,027 nodes in the first
  pass with 8.2 mean iterations, MATLAB 62,256 with 27.9.
* MATLAB's finite-difference global step spreads an outlier node into a
  cross-shaped artefact along the grid axes; the pyALDVC field is smooth
  there.
* Wall time on the 24-core workstation: 3.6 min for the 79,200 nodes with the
  defaults, 3.2 min with `init_coarse_factor=2` (12.5 min before the 0.3.2
  work): initial guess 51 s (17 s coarse), local IC-GN 71 s, three 3-DOF passes
  89 s with the noise-corrected Hessian and the look-ahead stop (4.4 / 4.1 /
  3.9 iterations per pass instead of 7.3 / 6.9 / 6.5); on the RTX 5090 with the
  CUDA backend 23 s (initial guess 9.9 s, precompute 2.7 s, local IC-GN 2.6 s,
  three 3-DOF passes 6.2 s) with the same node-wise agreement. Those runs had
  the noise-corrected steps on, the default then. Measured again on 2026-09-23
  (automatic beta, `scripts/compare_matlab.py --beta auto`): with the steps off,
  the new default, 300 s on the CPU and 33.9 s on the GPU on an idle machine
  (309 s and 34.0 s under load); with them on, 240 s and 32.5 s (under load).
  With them off the first pass converged 72,069 nodes instead of 69,464
  (61,724 instead of 59,327 converged in both codes) and the interior agreement
  with MATLAB was 0.0048 / 0.0055 / 0.0202 voxel instead of 0.0050 / 0.0057 /
  0.0206. Even with the steps on, these runs are slower than the 0.3.x figures
  above (not investigated yet). The first cross-validation, before
  the 0.3.2 work, took 12.5 min (initial guess 58 s, 12-DOF pass 218 s, three
  3-DOF passes 471 s, global steps < 1 s) plus 3.9 min for the equivalence
  check on 18,108 sampled nodes. Before the stall rule and the block-cyclic
  schedule the 12-DOF pass alone took 688 s.

The second MATLAB result file, `results_ws30_st30.mat` (`eyes_0/1`, OCT
volumes of an optic nerve head with a large, non-affine deformation; subset
30, step 30, 1,155 nodes), is a diverged run: every MATLAB node hit the
100-iteration cap and the stored displacement has a median magnitude of 86
voxel (up to 527) in a 496-voxel-wide volume. It cannot serve as a reference
and is used as a robustness case (`reports/matlab_crossval_ws30_st30.pdf`):
pyALDVC does not solve it either with these parameters (134 of 1,155 nodes
converge, 511 reach the iteration cap, 510 stall, the median test flags
almost every node), but it says so through the status codes and returns a
smooth field close to the phase-correlation shift instead of a diverged
one. The ZNCC of the pyALDVC fields is 0.30 against 0.09-0.12 for the MATLAB
fields. Solving this case would need a coarse-to-fine strategy for the
whole IC-GN (not only the initial guess) and larger subsets; it is on the
roadmap as a real-scan feature.

## 11. Graphical application

`al_dvc.gui` follows the pyALDIC architecture: one observable `AppState`
(volumes and masks, `DVCPara`, run state, results, display settings) with Qt
signals; panels that only read and write the state (`VolumePanel`,
`ParamPanel`, `RunPanel`, `SliceViewer`, `ResultsPanel`); a `PipelineWorker`
`QThread` that calls `run_aldvc` with `progress_fn` / `stop_fn` and returns the
`PipelineResult` (partial on stop); `session.py` for `.aldvc` sessions (a zip bundle with the
results, see *Sessions* below); `KernelWarmup` compiling the kernels on a daemon
thread shortly after the window opens; `self_test.py` for installation checks
(`al-dvc --self-test`); two colour themes (`theme.py`: the pyALDIC dark theme, copied, and a
light one) and Windows title-bar helpers.

Themes are palettes (`theme.Colors`: `DARK`, `LIGHT`) behind one stylesheet builder; the dark
stylesheet is kept byte for byte (`tests/test_theme.py` holds its hash). `theme_manager.ThemeManager`
switches the running application (*Settings > Theme*, saved as `ui/theme` in `QSettings()`): it
rebuilds the application stylesheet, fills again every widget style made with `themed(widget,
template)` (`{FIELD}` placeholders of `Colors`) and every icon set with `icons.set_icon`, picks the
matplotlib toolbar icons again, colours the title bars and emits `theme_changed`. Canvases and
charts read `current_colors()` when they draw, never at import, and redraw on that signal
(`connect_theme`); a combo whose default depends on the theme (the 3-D and texture-plot
backgrounds) uses `ThemeDefault`, which follows the theme until the user picks an entry. In the light
theme plain containers are transparent, so the side columns (object name `sideColumn`) and group
boxes show through them.

The window follows pyALDIC's three columns: volumes and parameters on the
left (`CollapsibleSection`s with fixed-width labels and inputs; a `WheelGuard`
event filter lets the mouse wheel change a spin box or combo only while it has
focus, so scrolling the panel never edits a value), the slice viewer and the
3-D view in the middle, and on the right the run controls, the results panel
and the `ConsoleLog` at the bottom. Results stay in memory; every export asks
for a file or folder (headless: `state.output_dir`). The analysed box is not a
parameter: `AppState.effective_voi` turns the region of interest drawn on the
slices into `voi_from_mask` (bounding box grown by the subset half-width, the
search range and `VOI_EXTRA_MARGIN`), which is what pyALDIC does with its ROI
rectangle; an explicit `DVCPara.voi` (scripts, sessions) still wins. Checkpoints
are an advanced option (`write_checkpoints`, off by default) and the GUI runs
with `resume="auto"`: compatible checkpoints are reused, a directory written by
a different run is replaced instead of raising `CheckpointMismatch`.

Differences from pyALDIC, all consequences of the data being 3-D:

* the viewer draws the XY, XZ and YZ planes of the current volume with
  sliders, and node-grid fields as blocks on the node layer nearest to each
  plane (`mesh.to_grid`, extent from the node axes). The three axes are laid
  out by a `GridSpec` as a row, a column or a 2 x 2 grid (`LAYOUTS`; XY / XZ
  in the left column, YZ top-right) and the colorbar owns a fixed axes, so a
  redraw never changes the image sizes. With "Same scale" on,
  `apply_equal_scale` computes the largest voxels-per-pixel scale at which every
  slice fits its cell and shrinks each axes to its slice at that scale (the
  cells are remembered on the axes as `pyaldvc_cell`; `restore_cells` undoes it). `field_array` returns NaN at nodes
  the reference precompute marked invalid, for displacement as for strain:
  the solver inpaints those nodes only so that the global step has a complete
  lattice, and the overlay shows the region of interest alone;
* the left column is pyALDIC's sidebar: a volume table (frame, name, shape,
  region status) with drag and drop and reordering (`AppState.move_volume`),
  the region-of-interest tools as a compact form, and the folding parameter
  sections; `File > Recent sessions` and the window layout live in `QSettings`
  (`SETTINGS_ORG` / `SETTINGS_APP`), the status bar names the compute backend;
* strain is a post-processing step: the GUI runs the pipeline with
  `compute_strain=False` and `StrainWindow` (an independent `QMainWindow`)
  computes it on a worker thread from `result_disp` with its own parameters,
  then publishes `replace(result, result_strain=...)` through
  `AppState.set_results`; it draws on `FieldSliceCanvas`, a canvas with private
  display state, so it never changes the main window's field or colour range
  (pyALDIC's decoupling contract). `ExportDialog` gathers destination, formats,
  fields and frames and runs `run_export` on a worker thread;
  `export.slice_plots.draw_field_planes` is the one drawing routine behind the
  canvases and the PNG export;
* the 3-D tab shows only the controls of its mode, shares the slice positions
  with the slice viewer through `AppState.slice_index`, and offers a
  background colour with contrast-aware scalar-bar text (`foreground_for`);
* masks are loaded as volumes or drawn on the slices (see below);
* translations are JSON dictionaries answered by a `QTranslator` subclass,
  which removes the Qt Linguist tool chain (pyALDIC ships `.qm` catalogs);
  `gui/names.py` holds the user-facing names of every choice value and result
  field (`tr_noop`-marked so the tables know them); combos store the solver key
  as item data and show `names.label`, never a backend identifier;
  seven languages ship (`i18n.SUPPORTED_LANGUAGES`), the system locale maps
  onto the closest one (`LanguageManager.base_language`), and
  `i18n_tools.extract_sources` reads the `tr()` literals out of the code so
  `tools/i18n_extract.py` and `tests/test_i18n.py` can keep every table complete;
* dialogs go through `MainWindow._message`, which logs instead of blocking
  under the offscreen platform, so the whole application is testable headless
  (`tests/test_gui.py`, `QT_QPA_PLATFORM=offscreen`; on Windows the offscreen
  platform needs `QT_QPA_FONTDIR=C:\Windows\Fonts` to render text).

### Mask drawing

The toolbar lives in the "Region of interest" section as icon buttons
(`gui/icons.py`: inline SVG rendered through `QSvgRenderer` in the theme
colours, so no bitmap assets ship). Shape tools are exclusive toggles (click the
active one to stop drawing); a shape combines with the mask as `replace`,
`add` or `cut`. A `threshold` operation (`otsu_threshold`, `threshold_region`:
Otsu level, holes filled, largest component) is the "automatic mask"; it is
replayed from the frame's intensities, which `MaskEditor.volume` carries and the
session loader supplies when such an operation is present.

`mask_editor.py` (no Qt) represents a drawn mask as a base volume plus a
replayable list of `MaskOp`: a 2-D shape (rectangle, ellipse, polygon,
brush) on the XY, XZ or YZ plane, extruded along the plane's normal through
all slices, the current slice or a range, in `add` or `cut` mode, plus
`invert` / `fill` / `empty`. Rasterisation is NumPy (polygons via
`matplotlib.path`, boundary-inclusive); undo drops the last operation and
replays, folding operations older than `MAX_UNDO_REPLAY_OPS` into the base.
`AppState` owns one editor for the current frame (`ensure_mask_editor`,
`apply_mask_op`, `undo_mask`, `save_mask`, `mask_target` = current or all
frames) and pushes the mask into the `VolumeEntry` objects the pipeline reads,
together with the operations (`mask_ops`, the undo history). Sessions store the
composed mask itself; the operations are replayed only for sessions of format 1.
`panels/mask_tools.py` is the toolbar; the viewer turns mouse gestures on any
of the three axes into operations (drag for rectangle / ellipse / brush,
clicks + right-click for polygons, Esc cancels) with a live preview, and
tints the excluded region red. Tests drive the gestures with synthetic
matplotlib mouse events, so the whole path is covered headless.

### Automatic mask window

`dialogs/mask_finder_dialog.py` is a window of its own (not a tool palette) holding a `SliceViewer`
in *embedded* mode: no drawing toolbar, node grid or result field, and the frame on screen rather
than the background setting. The steps are a scrolling column; the apply step is pinned under it,
and the window opens at most 90 % of the screen's available area. A guide line under the slices
follows the finder's state; the frame around the slices and the pointer (a circle of the brush's
size on screen, `SliceViewer.update_brush_cursor`) follow the paint tool. `MaskFinder.auto_learn`
(off by default) decides whether a stroke starts a search; otherwise `MaskFinder.learn()` does,
and `unlearned()` tells the window to highlight the button.

### Texture search below the scale

`mask/multiscale.py`. With `TextureMaskParams.multiscale` (the default; settings saved without the
key replay without it), `texture_field(..., fine=True)` measures the volume twice: on the blocks of
the automatic scale and on fine blocks (a window of two voxels, at most 8 M blocks), kept as
`TextureField.fine`. `segment_field` segments at the scale as before, then adds the regions of
`composite_level`: along a ladder of scales (x1.4) from the finest the fine blocks resolve up to the
automatic scale, the reference `q(s)` is the 1 % quantile of the level over material blocks (level
>= 0.5 at twice the scale, beyond reach of anything else); a scale is used when `q(s) >= 0.35`; a
component of level `< min(grow, 0.8 q)` is a region when it holds a block `< kappa q` (`kappa`
0.1..0.3 with the sensitivity) and no smaller scale, nor a suggested region at the scale, has it
already. Its outline is carried outwards by the level at about a third of its scale (blocks below
that scale's own `0.8 q`, connected to it, within a quarter of its scale). The regions enter the
ordinary region finder as a composite level on the fine blocks (rescaled so each scale's grow
threshold falls on the sensitivity's), so walls, the size floor and smooth boundaries apply; a
region found at the scale but not suggested is replaced where a smaller scale covers most of it.
The ladder (references and float16 levels) depends on the volume only and is cached on the fine
field (`TextureField.cache`), so a new sensitivity cuts again in about a second. Gaussian windows
wider than three blocks run on an averaged-down grid, all on up to 8 threads
(`gaussian_threads`, exact; `smooth`, 0.1 % of the direct filter). Measured in
`reports/multiscale_mask.pdf` (`scripts/make_multiscale_report.py`, with an optional benchmark of
real volumes and truths).

### 3-D view

`view3d_scene.py` turns a result into pyvista datasets without Qt: the node
lattice is a `pyvista.ImageData` (node spacing as voxel spacing, first node as
origin) whose point order `n = iz*ny*nx + iy*nx + ix` is VTK's, so per-node
arrays attach without reordering; non-converged nodes carry NaN, which the
field slices draw transparent and the other modes leave out (only a mesh that
holds NaN gets a transparent NaN colour: it moves the whole mesh into VTK's
translucent pass, even at opacity 1). `build_scene(plotter, result,
SceneOptions, volume)` draws one of four modes (orthogonal field slices at the
slice-viewer positions, node points, one to ten iso-surfaces over the colour
range -- one at a fraction of it, several evenly spread, each carrying its
level as its value -- optionally without the quarter facing the camera
(`cutaway_quadrant`, split at the node grid's centre; `facing_quadrant(camera)`
picks it, since the camera is pointed after the scene is built), the lattice
warped by the displacement), optional displacement glyphs on a strided subset
(capped at 20,000), the volume outline and the image volume's three slices as
grey planes (subsampled above 4 Mpixel). `render_image` / `render_png` run
the same code off-screen. `panels/view3d.py` embeds a `pyvistaqt.QtInteractor`
when Qt has an OpenGL context and otherwise falls back to the off-screen
renderer with camera presets (the offscreen platform of the tests, some
remote desktops), so the whole panel is testable headless. The panel follows
the shared display state (field, frame, colour map, range, opacity) and the
slice sliders, and only re-renders while its tab is visible. pyvista and
pyvistaqt are regular dependencies; should they be missing the tab shows the
install command, and the self-test fails. pyvista (0.45 and later) imports
most VTK modules on the first use of one of their classes, listed in
`pyvista._vtk`: `view3d_scene.missing_vtk_modules` imports them all, the
self-test fails on any that is missing, and the portable bundle collects
them (`packaging/pyaldvc.spec`). The bundle of 1.2.1 lacked 33 of them and
its 3-D tab could not start.

### Batch runs

`batch.py` (no widgets) runs a list of `.aldvc` files in order:
`run_session_file` loads the session without its result (`load_session(path,
results=False)`), finds its volumes (a moved project too), reads its masks (the
composed masks it holds; mask files and drawn operations of older sessions),
runs the pipeline with the session's
parameters and checkpoints, and writes the requested exports (`npz`,
`summary`, `report`, `vtk`, `mat`, `csv`) into the session's output folder;
every failure is recorded in the returned `BatchJob` so the next session
starts. `BatchRunner` adds per-job and overall progress callbacks and a stop
flag (the running session stops early through the pipeline's `stop_fn`, the
rest is skipped). The dialog (`dialogs/batch_dialog.py`) wraps the runner in
a `QThread`, shows a job table with status / nodes / convergence / time, two
progress bars and a log, and can open a finished session in the window; the
CLI `al-dvc batch` uses the same runner and exits non-zero when a job failed.
A batch only reads its session files; a result a session holds is left as it is.

### Sessions

A `.aldvc` file (session format 3) is a zip bundle (`io/session_bundle.py`) with four members:

| member | content |
|---|---|
| `session.json` | human-readable document: `format`, `pyaldvc`, `para_revision`, `saved`; `volumes` (per volume: `path`, `relative`, `fingerprint`, `label`, `uid`, `mask`, `mask_source`); `para`, `write_checkpoints`, `output_dir` and `results_path` (references); `results` (`result_uids`, counts); `display`; `analysis` (regions, correction, settings); `views` (`main`, `view3d`, `post`, `texture`); `texture` |
| `results.npz` | the `PipelineResult`, faithfully (`io/session_serialize.py`) |
| `masks.npz` | every distinct composed mask, `np.packbits` of the boolean volume plus its shape; `texture_region` |
| `texture.npz` | `{"result": TextureResult, "sweep": SizeSweep}` |

The archives are stored uncompressed in the bundle (they compress their own members), so
`SessionBundle.member` hands `np.load` a seekable window onto the bundle file (the member's data offset is
read from its local header) instead of extracting a copy. `write_bundle` streams each archive into the zip
(a zip written to an unseekable stream uses data descriptors), writes the document last so it can describe
what the writers stored, and moves the temporary file over the target with `os.replace` only when
complete: a failure leaves the previous file untouched.

**Faithful encoding.** `session_serialize.encode` walks a dataclass tree and returns `(arrays, root)`:
arrays go into the archive, deduplicated by content (dtype, shape, memory order, bytes; the mesh shared by
every frame, `U_accum` equal to `U`, frames sharing a mask are stored once) and by identity; everything else
becomes a JSON manifest (`__manifest__` in the archive): `{"__dataclass__": name, "fields": ...}` for the
records of `registry()` only (`PipelineResult`, `DVCPara`, `DVCMesh`, `FrameResult`, `StrainResult`,
`FrameSchedule`, `VOIRange`, `ADMMInfo`, `LocalSolveInfo` and the texture records), `__tuple__`, `__slice__`,
`__dict__` (string keys) or `__items__` (other keys: the texture results key on thresholds),
`__npscalar__` (dtype kept), `__float__` for non-finite numbers (the manifest is strict JSON). Decoding
checks every marker, refuses records outside the registry and field names a record does not have, limits
the nesting depth, and reads the archive with `allow_pickle=False`: a hostile file raises `SessionError`
and never executes code. Integer and boolean members are deflated; floating-point members only when a 1 MB
sample shrinks by 15 % (measured noise compresses 4 % at zlib level 1 for 3.4 times the time).

**References and relocation** (`io/session_paths.py`, no Qt, used by the batch runner too). A volume is a
reference `{path, relative, fingerprint}`: absolute path, path relative to the session file (always, `..`
included; `None` across Windows drives), and `{name, kind, size | n_files, shape, dtype}`. `resolve`
applies, per reference: the saved path (accepted even when its fingerprint changed, and reported); the
relative path from the session's folder; `<session folder>/<old parent name>/<name>`;
`<session folder>/<name>`; then, for what is still missing, the move of every reference already found
elsewhere (the longest common tail of the old and new paths is kept, the prefix swapped). A candidate
other than the saved path must match name and size (or, without a size, the header shape). The window asks
once for the folder of the first missing volume (`MainWindow.locate_volumes_folder`, never under the
offscreen platform) and `relocate_into` searches it by name, plus the moves from the old parent and
grandparent folder to the chosen one. Output folder and exported archive: `resolve_folder`. Formats 1 and
2 carry no fingerprint; their files are matched by name.

**Save and open.** `session.prepare_save` (UI thread, cheap) takes the snapshot: references and
fingerprints, the document, the result object (immutable), per volume the mask array (the live editor's
copy-on-write snapshot for the current frame) or its file, and the window settings from
`session_views.collect` (with the texture analysis under `texture_data`). `write_session` (worker) reads
mask files one at a time, packs every distinct mask, and writes the bundle. `load_session` (worker) reads
and checks everything, decodes the archives and resolves the references; `apply_session` (UI thread)
replaces the document of `AppState` in one step -- volumes with their saved `uid` (so `result_uids` maps
every result to its frame again) and their saved size (no header read for an unchanged file), masks
(frames that shared a mask share one array), the result, the run state `DONE` -- and marks it clean;
`session_views.restore` then puts the window settings back, into the windows that exist or, for the
post-processing and texture windows, when they are created (`AppState.ui_state`). `session_ops.SessionOps`
runs both jobs on a `QThread` with a progress bar in the status bar; `wait=True` (scripts, tests, the
unsaved-changes prompt) returns when the job is done while processing events. A save clears the unsaved
flag when it starts and restores it if it fails, so a change made during the write stays unsaved.

**Compatibility.** Loading sniffs the content: a zip is format 3, anything else is read as the JSON of
formats 1 and 2 (volumes and mask files relative to the session or absolute, drawn masks as composed files
in `<name>_masks/` or, format 1, as drawing operations replayed on load); saving writes format 3. A format
newer than `FORMAT_VERSION` is refused. `al-dvc stats --regions` reads the document of either
(`read_session_document`).

### Portable Windows bundle

`packaging/pyaldvc.spec` freezes the application with PyInstaller into a
onedir tree (`pyALDVC.exe` windowed, `pyALDVC-console.exe` with a console for
`--self-test [report]` and tracebacks). The spec mirrors pyALDIC's: data
files are collected under their package path (`al_dvc/gui/arrows`,
`al_dvc/gui/translations`) so `Path(__file__).parent` resolves inside the
bundle; numba's threading-layer modules, the Qt SVG plugin and the matplotlib
`qtagg`/`agg`/`pdf` backends are hidden imports; `vcomp140.dll` is bundled so
numba keeps the OpenMP layer; unused Qt modules, rival bindings and the TLS
stack are excluded. pyvista imports most `vtkmodules` lazily, so the spec runs
a probe (import pyvista and pyvistaqt, render one scene with every feature
the panel uses) and adds the modules that were loaded as hidden imports;
the `vtk` facade package, which would pull in every VTK module, stays
excluded, and so do `numba_cuda` and the CUDA wheels: the bundle is CPU-only
(pip users add the `cuda` extra). With VTK the bundle is about 620 MB unpacked. `packaging/rthook_pyaldvc.py` gives matplotlib a writable
configuration directory, and `packaging/pyaldvc_launcher.py` is the entry
script (kept out of the package so `al_dvc/__main__.py` is never collected as
a second entry point). `tools/build_exe.py` runs PyInstaller with the pinned
`packaging/requirements-build.txt`, lists the unresolved-import warnings,
and zips `dist-exe/pyALDVC/` as `pyALDVC-<version>-win64.zip`;
`tests/test_frozen_bundle.py` drives the built executable from a separate
process (self-test, non-ASCII working directory) when `PYALDVC_FROZEN_EXE`
is set. `.github/workflows/build-exe.yml` builds, tests and attaches the zip
to the release of every `v*` tag, independently of the PyPI workflow.
