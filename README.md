# Differential Triangle Rasterization

Used as the rasterization engine for the paper "MeshSplatting: Differentiable Rendering with Opaque Meshes". If you can make use of it in your own research, please be so kind to cite us.

```bibtex
@article{Held2025MeshSplatting,
title = {MeshSplatting: Differentiable Rendering with Opaque Meshes},
author = {Held, Jan and Son, Sanghyun and Vandeghen, Renaud and Rebain, Daniel and Gadelha, Matheus and Zhou, Yi and Cioppa, Anthony and G Lin, Ming C. and Van Droogenbroeck, Marc and Tagliasacchi, Andrea},
journal = {arXiv},
year = {2025}
}
```

And related work that strongly motivated and inspired MeshSplatting:

```bibtex
@article{Held2025Triangle,
title = {Triangle Splatting for Real-Time Radiance Field Rendering},
author = {Held, Jan and Vandeghen, Renaud and Deliege, Adrien and Hamdi, Abdullah and Cioppa, Anthony and Giancola, Silvio and Vedaldi, Andrea and Ghanem, Bernard and Tagliasacchi, Andrea and Van Droogenbroeck, Marc},
journal = {arXiv},
year = {2025},
}
```

```bibtex
@article{kerbl3Dgaussians,
title = {3D Gaussian Splatting for Real-Time Radiance Field Rendering},
author = {Kerbl, Bernhard and Kopanas, Georgios and Leimk{\"u}hler, Thomas and Drettakis, George},
journal      = {ACM Transactions on Graphics},
number       = {4},
volume       = {42},
month        = {July},
year         = {2023},
url          = {https://repo-sam.inria.fr/fungraph/3d-gaussian-splatting/}
}
```

## Building from source and regression tests

This branch includes backward-gradient corrections for the 7-channel
rasterizer. See `GRADIENT_CORRECTIONS.md`, `GRADIENT_VALIDATION.md` and
`KNOWN_LIMITATIONS.md`. The tracked `_C.*.so` is the upstream binary; rebuild
the extension before running the tests and verify the loaded path.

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

Do not commit the rebuilt binary.
