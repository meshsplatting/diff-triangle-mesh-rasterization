# Public gradient regression

Self-contained tests for the backward-gradient corrections. They do not depend
on private data, checkpoints, external research code, or absolute paths. The
independent float64 reference (`reference.py`) implements the forward map and
uses PyTorch autograd; it never calls the CUDA backward.

Build the extension from source first. The tracked `_C.*.so` is the upstream
binary and is not the corrected build.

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

Coverage:

- mixed RGB + depth + normal, degree-1 SH, 48x48;
- NDC-to-pixel scale, non-square 64x48;
- SH degrees 0-3, 64x64;
- saturated-alpha opacity gradient;
- precomputed colours: RGB/depth/alpha/normal/mixed, non-square, slanted
  triangle, non-uniform colours, unique minimum opacity, colour-parameter and
  vertex-position gradients, and a finite-difference check;
- shared vertices: shared edge, four-triangle fan and 3x3 grid, shared vs
  duplicated representations, both colour modes, face-order and vertex-index
  permutations, repeated runs for FP32 atomic variation;
- contributor-id initialisation: `-1` for pixels with no contributor, valid ids
  for covered pixels, other channels unchanged.

Expected: `PASS` for each. Known limitations: synthetic scenes, stable interior
masks, high-resolution FP32 gate not met, `sigma < 1` boundary singularity, and
the other items in `KNOWN_LIMITATIONS.md`. A GPU, CUDA, and a PyTorch build with
CUDA support are required.
