# Known limitations

1. **High-resolution numerical gate is not met.** The historical
   `significant relative error <= 1e-3` criterion still fails at 640x480 and
   1024x768. The original formula is not part of the vendored tests. The
   current run distinguishes:
   `max_abs`; global relative L2 (about `3e-6..1.5e-4`); unfloored
   element-wise relative (about `8e-5..3e-2`, dominated by nearly zero
   reference components); and a significant-element relative proxy
   `sig_rel = max |diff| / max(|ref|, 1e-3 * max|ref|)`. Five of eight
   high-resolution rows exceed `1e-3` under `sig_rel` (up to `9.7e-3`); the
   task-level gate is FAIL. The run-to-run variation is `7e-3..7.3e-1`, so the
   values are representative rather than bitwise-stable. FP32 atomic accumulation is a
   leading candidate for the error and variation but has not been proven to be
   the only source.
2. **FP32 atomic accumulation is non-deterministic.** Shared-vertex gradients
   are summed with atomics, so repeated runs differ. `test_shared_vertex.py`
   repeats the comparison five times and reports the range; it does not claim
   bitwise reproducibility.
3. **`sigma < 1` has a real boundary singularity.** The shape derivative
   contains `sigma / phi`; at `phi = 0` it is not differentiable for
   `sigma < 1`. No epsilon or `nan_to_num` is added to the CUDA path. In the
   historical/current sigma sweep (`1e-4` to `2.0`) the CUDA forward and
   backward were finite on the tested scenes, but this is not a guarantee for
   all scenes. The full-image float64 reference produces NaN for `sigma < 1`
   because boundary pixels contribute `0 * Inf`; the historical `sigma=0.7`
   NaN is this reference artefact, not a confirmed CUDA NaN. A mask-restricted
   reference is finite and matches the CUDA gradient.
4. **Small-triangle normal normalisation is inconsistent.** `forward.cu`
   normalises with `max(cross_length, 1e-4)`, while the newly enabled
   normal-to-vertex Jacobian in `backward.cu` uses the untruncated
   `1 / cross_length`. The vendored tests use ordinary, non-degenerate
   triangles. This pre-existing inconsistency is not changed by this branch;
   it can affect pathologically small triangles that pass the face-orientation
   cull.
5. **Depth is linear camera-space z.** The depth forward and backward use
   `vertex_depth = p_view.z`. This branch does not implement a
   perspective-correct depth parameterisation.
6. **Channel 6 is an auxiliary contributor id.** It stores the median-depth
   contributor index. This branch only initialises it to `-1` for pixels with
   no contributor; it does not add an output channel, and the upstream
   7-channel output layout is unchanged.
7. **Shared-topology coverage is finite.** The vendored test covers a shared
   edge, a four-triangle fan and a 3x3 grid in SH and precomputed-colour modes,
   including face-order/vertex-index permutations and five repeats. It does not
   exhaustively cover high-valence vertices, arbitrary grids, multi-layer
   normal compositing, or all degeneracy patterns.
8. **CUDA sanitizer validation is not complete.** The public branch has not been
   run under `compute-sanitizer` / `cuda-memcheck` across all kernels and
   configurations.
9. **Windows build limitation.** The final source was built and tested on
   Windows only with temporary, semantics-preserving shims in two unchanged
   upstream files (`or` -> `||`, `uint` -> `uint32_t`, integer `sqrt` ->
   `double sqrt`). Those shims are not part of the branch. Native Windows/MSVC
   compilation of the unmodified upstream tree is therefore not claimed as
   supported. The final source was not rebuilt on Linux; the historical Linux
   results belong to the earlier branch state.
10. **The validation is synthetic.** It uses one triangle, a shared fan and a
    small grid. It does not cover real scenes, datasets, densification, or
    training schedules.
11. **No PSNR, geometry-accuracy or training-performance improvement is
    claimed.** Correct gradients are necessary, not sufficient, for better
    reconstruction.
12. **No upstream test suite exists.** The vendored regressions are new and are
    not a replacement for a full CI suite.
