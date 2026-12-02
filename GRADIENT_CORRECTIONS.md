# Gradient corrections for the triangle rasterizer

This branch corrects the backward pass of the upstream 7-channel differentiable
triangle rasterizer at
`1886fbe3b6c4076b7792bee407ed374e823deeef`.

The geometry and shading model of the forward pass are unchanged. The SH
evaluation and the rendering equations are untouched. The forward does now
compute the per-vertex camera-space depth in **both** colour modes; previously
that buffer was filled only when SH coefficients were used, which left the
precomputed-colour depth output and its backward path reading uninitialised
data (section 10).

Upstream issue #1 already reports the missing NDC-to-pixel scale. This branch
addresses that issue and the other independent backward errors found during the
same review. Channel 6 of the auxiliary output is a contributor id.

---

## 1. Projection Jacobian: missing `W/2, H/2`

**Source:** `cuda_rasterizer/backward.cu`, `BACKWARD::preprocess` and
`computeVertexColorsCUDA`.

Forward stores projected vertices in pixel coordinates:

```cuda
p_image[...] = { ndc2Pix(p.x, W), ndc2Pix(p.y, H) };
```

with `ndc2Pix(v, S) = ((v + 1) * S - 1) / 2`, so `dp_image/dndc = S/2`. The
pixel-space adjoints must therefore be scaled by `W/2` and `H/2` before the
NDC-to-vertex VJP.

**Fix:** apply `0.5f * W` and `0.5f * H` in both places that convert pixel-space
adjoints to vertex gradients.

**Why it matters:** the geometry gradient was under-scaled by the image size,
and the x/y directions were distorted for non-square images.

## 2. Barycentric adjoint is accumulated but not consumed

**Source:** `cuda_rasterizer/backward.cu` render kernel and the vertex-level
backward kernel; `rasterizer_impl.cu` / `backward.*` plumbing.

The render kernel accumulates `dL_dpoints2D` per vertex with atomics, but the
original code never converted that buffer to 3D vertex gradients.

**Fix:** the vertex-level backward kernel (`computeVertexColorsCUDA`) applies
the projection VJP to `dL_dpoints2D` exactly once per vertex. This kernel is now
launched in both SH and precomputed-colour modes; SH colour evaluation inside it
remains guarded by `use_sh`. `BACKWARD::preprocess` also receives the pointer
for interface completeness but does not consume it.

The projection VJP is not applied twice: the per-triangle `loss_points_x/y` in
`preprocess` carries only the 2D normal/offset terms and `dL_dd`, while
`dL_dpoints2D` carries the barycentric terms.

## 3. Shared-vertex writes are non-atomic

**Source:** `cuda_rasterizer/backward.cu`, `preprocessCUDA` vertex accumulation.

`preprocessCUDA` runs one thread per triangle. Different triangles can share a
vertex, so `dL_dvertices3D[vertex] += ...` is a read-modify-write race. The
render kernel already used atomics for its per-vertex accumulation, and
`computeVertexColorsCUDA` has one thread per vertex and therefore needs none.

**Fix:** use `atomicAdd` for every per-vertex write performed by the
per-triangle kernel, including the newly enabled normal Jacobian and the
existing depth/normal/offset paths.

## 4. Missing shape-normalization derivative

**Source:** `cuda_rasterizer/backward.cu`, render and preprocess kernels.

Forward uses

```text
q     = 1 / dist          (phi_center.x stored by the forward)
Cx    = (phi_x * q)^sigma
alpha = min(0.999, w * Cx)
```

where `dist` is the signed distance from the triangle incenter to its edges.
For the incenter, `|dist| = r = 2A/P` (area over semiperimeter). The backward
differentiated `phi_x` but not the shape normalization.

**Fix:** accumulate `dL_dd = dL/d(dist)` in the render kernel and propagate it
through `preprocess`:

```text
dCx/d(dist) = -sigma * Cx / dist
d(dist)/dP  = -2 * (dA * P - A * dP) / P^2
```

The sign follows from `dist = -r = -2A/P`; the area and perimeter derivatives
use the projected vertex positions. The implementation also checks
`area > 1e-12` and `perimeter > 1e-8` before dividing.

## 5. Alpha clamp inconsistency

**Source:** `forward.cu` vs `backward.cu`.

Forward clamps alpha at `0.999`; backward recomputed it at `0.99`. Above the
clamp, forward has zero derivative, but backward still propagated an alpha
adjoint.

**Fix:** use `0.999` in backward and set the complete alpha adjoint to zero when
the pre-clamp value is saturated, after all colour, depth, normal and background
contributions have been accumulated.

## 6. Missing SH view-direction vertex gradient

**Source:** `cuda_rasterizer/backward.cu`, `computeColorFromSH`.

For a vertex position `pos`, the SH colour depends on the normalized view
direction

```text
d = pos - campos
u = d / |d|
du/dpos = (I - u u^T) / |d|
```

The backward computed `dRGBdx/dy/dz` but never wrote this chain-rule term to the
vertex.

**Fix:** add `dL_dvertices3D[idx] += (dL_ddir - u * dot(u, dL_ddir)) / |d|` for
`deg > 0`, using the same clamp mask as the SH coefficient gradients. The term
is added once per vertex.

## 7. Missing barycentric depth-interpolation derivative

**Source:** `cuda_rasterizer/backward.cu`, render kernel.

Forward interpolates depth with the same barycentrics as colour:

```text
depth = b2 * z0 + b0 * z1 + b1 * z2
```

The backward had the direct vertex-depth and compositing paths but not the
dependence of `depth` on the vertex 2D positions.

**Fix:** add

```cuda
const float dL_dw_depth = dL_ddepth * (alpha * T);
dL_db0 += dL_dw_depth * z1;   // b0 belongs to vertex 1
dL_db1 += dL_dw_depth * z2;   // b1 belongs to vertex 2
dL_db2 += dL_dw_depth * z0;   // b2 belongs to vertex 0
```

The direct `dL_dvertice_depth` path is unchanged. The depth here is the current
linear camera-space z (`vertex_depth = p_view.z`); this is not a
perspective-correct depth parameterization.

## 8. Normal-to-vertex Jacobian is computed but discarded

**Source:** `cuda_rasterizer/backward.cu`, `preprocessCUDA`.

The code computes `dL_dp0x ... dL_dp2z`, including the cross-product,
normalization and view-rotation terms, and then never wrote them.

**Fix:** `atomicAdd` the nine values to the three vertex gradients. The
per-2D-coverage normal/offset path (which produces `dL_dnormals` and
`dL_doffsets`) is a different path and is not double counted.

## 9. Uninitialised `pixel_influence`

**Source:** `cuda_rasterizer/forward.cu`.

`int pixel_influence;` was written only when `T > 0.5`. Pixels with no
contributor could return undefined data in auxiliary channel 6.

**Fix:** initialise to `-1`. This is an output-initialisation fix, not a
gradient change. Channel 6 remains a contributor id.

## 10. Per-vertex depth was not computed for precomputed colours

**Source:** `cuda_rasterizer/forward.cu`, `forward.h`, `rasterizer_impl.cu`.

The forward kernel `computeVertexColorsCUDA` computes both the SH-decoded vertex
colour and `vertex_depth[idx] = p_view.z`. It was launched only when
`colors_precomp == nullptr`. In precomputed-colour mode, `geomState.vertex_depth`
was therefore uninitialised while the render kernel (and the backward) read it
for depth interpolation.

**Evidence:** with precomputed colours, a depth-only loss originally gave a
vertex-gradient mismatch of `max_abs = 8.689`, and the barycentric depth term of
`dL_dpoints2D` was zero. After the fix, the same comparison is `6.8e-06`.

**Fix:** add a `use_sh` flag to `FORWARD::computeVertexColors` /
`computeVertexColorsCUDA`, always launch it, evaluate SH only when `use_sh` is
true, and always compute `vertex_depth`. The SH forward path is byte-for-byte
equivalent in its colour evaluation; the only behaviour change is that the
depth buffer is now valid in precomputed-colour mode. This fixes the forward
depth output and makes the backward depth path meaningful in both modes.

## 11. Test-reference corrections

- `tests/rgar_gradient/reference.py` now treats `colors_precomp` as linear RGB,
  exactly as `forward.cu` does. It no longer applies `SH_C0 * colors + 0.5`,
  which is the SH DC convention.
- The reference docstring now points at the actual baseline commit
  `1886fbe3b6c4076b7792bee407ed374e823deeef`.
- The public tests use fixed seeds, reference-derived masks, and no hardcoded
  PASS.

## Scope and non-goals

- Only the upstream 7-channel implementation is targeted.
- No private research code is included.
- The depth fix targets the current linear camera-space z, not
  perspective-correct depth.
- The forward's small-triangle normal normalization clamp (`max(cross_length,
  1e-4)`) is not changed; see `KNOWN_LIMITATIONS.md`.
- See `GRADIENT_VALIDATION.md` for measured results and
  `KNOWN_LIMITATIONS.md` for the remaining numerical limits.
