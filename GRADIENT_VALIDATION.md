# Gradient validation

This document separates historical Linux results, the current Windows
reproduction, the vendored public regressions, and development-only diagnostics.
The configurations are not mixed: every table states the machine, toolchain,
resolution, colour mode, loss, mask and metric.

The final source of this branch was **not** rebuilt or run on Linux. The Linux
results below are historical results from the earlier branch state, before the
precomputed-colour forward/backward changes. They must not be read as Linux
validation of the final tree.

## Methodology

The independent reference is `tests/rgar_gradient/reference.py`, a float64
implementation of the forward map written from `forward.cu`. It uses PyTorch
autograd for its gradients and never calls the CUDA backward. Public tests use
fixed seeds and masks derived from the reference. Unless stated otherwise the
mask is

```text
alpha in (0.25, 0.85), not outside, edge_margin > 2
```

and excludes the visibility cutoff and the edge/bisector regions. Error metrics
are `max_abs`, gradient cosine, and vector relative error
`||g_cuda - g_ref|| / ||g_ref||`. A per-element "significant relative error"
proxy uses a floor of `1e-3 * max(|g_ref|)`; the original historical harness's
exact formula is not vendored, so the historical `<= 1e-3` gate is retained as
FAIL rather than redefined as a pass.

## 1. Historical Linux validation

- **Machine:** NVIDIA RTX 4090, compute capability 8.9.
- **Toolchain:** CUDA 12.1.105, PyTorch 2.7.1+cu126, Python 3.11.15.
- **Source state:** earlier branch state, before the precomputed-colour
  forward/backward changes; the new tests did not exist at that time.

Public regression results (the four original tests):

| Test | Configuration | Result |
|---|---|---|
| mixed RGB+depth+normal | 48x48, degree-1 SH | n=19, max_abs=5.617e-6, cosine=0.999999999999722 |
| non-square projection | 64x48, degree-0 SH | n=15, max_abs=9.006e-6, cosine=0.999999999999865 |
| SH degrees 0-3 | 64x64, RGB loss | degree 2: 1.26e-4; degree 3: 5.61e-5 |
| saturated alpha | 64x64, degree-0 SH | opacity_grad_abs=0 |

Development-only diagnostics from the historical development harness (not
vendored, not directly reproducible from this repository):

| Diagnostic | Result |
|---|---|
| independent float64 reference, 48x48, mixed | max_abs ~1.5e-5, cosine ~1-1e-14 |
| 96x96 mixed | max_abs ~1.3e-4, cosine 0.99999999999924 |
| shared fan, shared vs independent | vertex <= 3.7e-5 across colour/alpha/depth/normal |
| no-atomic control, shared edge | max error ~2.2e2; atomic version ~4e-4 |
| high-resolution gate | FAIL; significant-relative error up to ~3.5e-3 at 640x480/1024x768 |

The shared-fan and no-atomic entries were produced by a harness that is not
included in this repository. The public branch now has its own shared-vertex
test and a temporary no-atomic negative control (section 2.3).

## 2. Current Windows validation of the final source

- **Machine:** NVIDIA RTX 4060, compute capability 8.9.
- **Toolchain:** CUDA 12.8.61, PyTorch 2.7.1+cu128, Python 3.11.15, MSVC
  19.44.35219, GLM `5c46b9c07008ae65cb81ab79cd677ecc1934b903`.
- **Build:** temporary Windows portability shims in two unchanged upstream
  files (`or` -> `||`, `uint` -> `uint32_t`, integer `sqrt` -> `double sqrt`).
  These shims are not part of the branch. The extension loaded during testing
  was the rebuilt `_C.cp311-win_amd64.pyd` with SHA256
  `b56fbc0652aff98c3eb9c32298e834f70b15998d8afec09ef20d30070e2d1cbf`.

The public regressions in sections 2.1-2.3 were re-run on this final build; the
no-atomic control in section 2.3 used a separate temporary build with the same
code except for the removed atomics. The development diagnostics in sections
2.4-2.5 were run on the immediately preceding build; its only source difference
was a whitespace-only tidy of `rasterize_points.cu`.

### 2.1 Public regressions

All seven tests pass. Thresholds are those in the scripts; they were not
relaxed.

| Test | Configuration / loss | Result |
|---|---|---|
| `test_gradients.py` | 48x48, degree-1 SH, RGB + 0.1 depth + 0.1 normal | n=19, max_abs=2.342e-6, cosine=0.999999999999946 |
| `test_projection.py` | 64x48, degree-0 SH, RGB | n=15, max_abs=9.006e-6, cosine=0.999999999999860 |
| `test_sh_degrees.py` | 64x64, RGB, degrees 0-3 | deg0 4.765e-5; deg1 4.915e-5; deg2 9.462e-5; deg3 9.031e-5 |
| `test_alpha.py` | 64x64, saturated alpha, `sigma=1e-8` | n=334, opacity_grad_abs=0 |
| `test_precomp.py` | 48x48/64x48, precomputed colours, all channels | vertex <= 5.689e-6; colour param <= 1.364e-6; cosine=1.0 |
| `test_shared_vertex.py` | 64x64, edge/fan/grid, both colour modes | forward 0.0; worst gradient 4.978e-4 over 5 repeats |
| `test_pixel_influence.py` | 64x64, one/two triangles | background id -1; covered ids in {0} and {0,1} |

Public thresholds: `test_gradients`/`test_projection` `max_abs < 1e-4`,
cosine > 0.9999; `test_sh_degrees` `max_abs < 1e-3`, cosine > 0.9999;
`test_alpha` `|grad| < 1e-6`; `test_precomp` vertex `< 1e-4`, colour/SH
parameter `< 1e-5`, cosine > 0.9999, finite-difference relative error `< 5e-2`;
`test_shared_vertex` forward `< 1e-5`, gradient `< 1e-3`, cosine > 0.999.

### 2.2 Precomputed-colour path: before and after

The before values are the development diagnostic on the same Windows
environment before the `use_sh` vertex kernel and forward per-vertex-depth
fixes.

| Comparison | Before | After |
|---|---|---|
| mixed precomputed vertex gradient | max_abs=4.013e-1, cosine=0.993887 | max_abs=2.553e-6, cosine=1.000000 |
| precomputed depth-only vertex gradient | max_abs=8.689, cosine=0.745 | max_abs=9.286e-7, cosine=1.000000 |
| precomputed colour-parameter gradient | not independent | max_abs=5.934e-7, cosine=1.000000 |
| SH control (mixed) | max_abs=3.976e-6 | max_abs=2.837e-6, cosine=1.000000 |

The depth-only before failure exposed a second issue: with precomputed colours
the forward never filled `vertex_depth`, because the kernel that computes it was
launched only for SH colours. Section 10 of `GRADIENT_CORRECTIONS.md` records
the fix.

`test_precomp.py` also performs a central finite-difference check of the CUDA
forward on four selected vertex directions (48x48, mixed precomputed loss,
`eps=1e-3`, stable reference mask). The maximum relative error is `5.036e-3`
against a tolerance of `5e-2`.

### 2.3 Shared-vertex and no-atomic control

`test_shared_vertex.py` compares shared vertices with duplicated per-triangle
vertices. Forward colour, depth, alpha, normal and contributor id match exactly
(`0.0`). The gradient of the shared representation equals the sum of the
duplicated copies. Over five repeats the worst `max_abs` is `4.978e-4`
(tolerance `1e-3`). Face-order and vertex-index permutations give forward
`0.0`; permutation gradient errors are `1.83e-4` to `3.81e-4`.

A temporary no-atomic build (plain `+=` instead of `atomicAdd` in the
per-triangle vertex writes, not part of this branch and not committed) fails
the same test with `max_abs=50.07`, cosine `0.9569` on the first shared-edge
case. This is the intended negative control: the public test detects the race.

### 2.4 Sigma sweep

Single triangle, 48x48, precomputed colours, mixed RGB+depth+alpha+normal loss,
reference-derived stable mask. `sigma` values: `1e-4, 1e-3, 0.01, 0.1, 0.3,
0.7, 1.0, 2.0`.

| Observation | Result |
|---|---|
| CUDA forward/backward | finite for every sigma, every channel |
| full-image float64 reference backward | NaN for every `sigma < 1` (9/9 vertex entries); finite at sigma=1,2 |
| mask-restricted float64 reference | finite for every sigma |
| CUDA vs mask-restricted reference | cosine 1.0 for every sigma/channel; vector relative error <= ~1.4e-5 |
| worst channel absolute error | depth at sigma=0.1: 1.49e-3 (relative 1.2e-5); mixed at sigma=0.1: 6.33e-4 (relative 1.1e-5) |

The full-reference NaN is the historical `sigma=0.7` phenomenon. It comes from
boundary pixels where `phi = 0` and `sigma < 1`: the local derivative
`phi^(sigma-1)` is infinite, and multiplying it by the zero loss mask produces
`0 * Inf`. It is not a CUDA NaN. The mask-restricted reference evaluates only
the stable interior, where the function is differentiable, and matches the CUDA
gradient. No epsilon, `nan_to_num` or gradient zeroing was used in the CUDA
path.

### 2.5 High resolution

Single triangle, degree-0 SH or precomputed colours, sigma=1, mixed or RGB loss,
stable reference mask (`alpha in (0.25, 0.85)`, not outside,
`edge_margin > 2`). Three CUDA runs per row; the float64 reference is
deterministic.

Metric definitions:

- `max_abs = max_i |g_cuda,i - g_ref,i|`.
- `global_rel_L2 = ||g_cuda - g_ref||_2 / ||g_ref||_2`.
- `elem_rel_unfloored = max_i |g_cuda,i - g_ref,i| / |g_ref,i|` over nonzero
  reference components. This is diagnostic and is dominated by nearly zero
  components.
- `sig_rel = max_i |g_cuda,i - g_ref,i| / max(|g_ref,i|, floor)` with
  `floor = 1e-3 * max_i |g_ref,i|`. This is the retained proxy for the
  historical significant-relative gate; the historical formula itself is not
  vendored.
- `cosine` is the gradient cosine.
- `repeat_var` is the maximum absolute difference between the first CUDA run
  and the other runs.

| Mode | Resolution | Loss | n | max_abs | global_rel_L2 | elem_rel_unfloored | sig_rel | cosine | repeat_var | row sig_rel<=1e-3 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| precomp | 640x480 | RGB | 6496 | 1.595e-2 | 1.615e-5 | 1.246e-3 | 1.246e-3 | 0.999999999871 | 3.412e-2 | FAIL |
| precomp | 640x480 | mixed | 6496 | 5.895e-3 | 3.902e-6 | 2.586e-4 | 2.586e-4 | 0.999999999994 | 7.080e-3 | PASS |
| SH | 640x480 | RGB | 6496 | 1.183e-2 | 5.744e-6 | 1.543e-4 | 1.543e-4 | 0.999999999984 | 1.241e-2 | PASS |
| SH | 640x480 | mixed | 6496 | 1.093e-1 | 5.220e-5 | 3.311e-3 | 3.311e-3 | 0.999999998684 | 4.502e-2 | FAIL |
| precomp | 1024x768 | RGB | 17198 | 2.289e-2 | 8.278e-6 | 3.035e-2 | 9.655e-3 | 0.999999999974 | 3.662e-2 | FAIL |
| precomp | 1024x768 | mixed | 17198 | 1.759e-1 | 4.438e-5 | 1.068e-3 | 1.068e-3 | 0.999999999016 | 1.718e-1 | FAIL |
| SH | 1024x768 | RGB | 17198 | 1.590e-2 | 3.187e-6 | 7.726e-5 | 7.726e-5 | 0.999999999995 | 3.418e-2 | PASS |
| SH | 1024x768 | mixed | 17198 | 1.049e0 | 1.493e-4 | 4.815e-3 | 4.815e-3 | 0.999999991605 | 7.314e-1 | FAIL |

The historical `significant relative error <= 1e-3` gate remains **FAIL**:
five of the eight rows exceed `1e-3` under `sig_rel`. The task-level gate is
FAIL because failing rows exist; the per-row PASS labels only describe that
row's proxy and do not relax the gate. The global L2 error spans
`3.2e-6..1.5e-4` and the cosine remains high. The unfloored element-wise
relative error spans `7.7e-5..3.0e-2`, dominated by nearly zero reference
components; the significant-element proxy spans `7.7e-5..9.7e-3`. The
run-to-run variation spans `7.1e-3..7.3e-1`, so these are representative runs,
not bitwise-stable values. No
statistical definition or threshold was changed to manufacture a pass. FP32
atomic accumulation is a leading candidate for the error and variation but has
not been proven to be the only source. The precomputed-colour path does not
show a qualitatively worse degradation than the SH path.

## 3. What is not claimed

- No PSNR, geometry-accuracy or training-performance improvement is claimed.
- The high-resolution strict gate is not passed.
- The `sigma < 1` boundary is not made differentiable; the CUDA path is finite
  on the tested scenes, but the mathematical singularity remains.
- The report does not treat the float64 reference NaN as a CUDA defect.
- The final source has not been rebuilt on Linux; only the earlier branch state
  has historical Linux results.

## 4. Reproduce

```bash
git submodule update --init --recursive
python setup.py build_ext --inplace
python -c "import diff_triangle_rasterization._C as c; print(c.__file__)"

python tests/rgar_gradient/test_gradients.py --extension-dir .
python tests/rgar_gradient/test_projection.py --extension-dir .
python tests/rgar_gradient/test_sh_degrees.py --extension-dir .
python tests/rgar_gradient/test_alpha.py --extension-dir .
python tests/rgar_gradient/test_precomp.py --extension-dir .
python tests/rgar_gradient/test_shared_vertex.py --extension-dir .
python tests/rgar_gradient/test_pixel_influence.py --extension-dir .
```

The tracked `_C.*.so` is the upstream binary; rebuild before testing and verify
the printed extension path. Do not commit the rebuilt binary. Native Windows
compilation of the unmodified upstream tree requires the portability shims
listed in section 2; they are not supported by this branch as a Windows port.
