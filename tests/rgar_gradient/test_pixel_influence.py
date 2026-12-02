#!/usr/bin/env python3
"""Contributor-id initialisation regression.

Channel 6 of the auxiliary output stores the contributor id (the triangle index
used for the median-depth sample).  Pixels with no contributor must contain -1
after the initialisation fix; covered pixels must contain a valid triangle id.
Channel 6 stores a contributor id; this test checks its initialisation and does
not treat it as a differentiable output.

Run from the repository root after building the extension:

    python tests/rgar_gradient/test_pixel_influence.py --extension-dir .
"""
import argparse
import math
import os
import sys

p = argparse.ArgumentParser()
p.add_argument("--extension-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
a = p.parse_args()
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(a.extension_dir))

import torch

from harness import make_camera
from diff_triangle_rasterization import TriangleRasterizationSettings, TriangleRasterizer

CHANNEL_CONTRIBUTOR = 6  # DISTORTION_OFFSET in auxiliary.h


def render(cam, vertices, faces, weights, shs):
    settings = TriangleRasterizationSettings(
        image_height=cam.image_height, image_width=cam.image_width,
        tanfovx=math.tan(cam.FoVx * .5), tanfovy=math.tan(cam.FoVy * .5),
        bg=torch.zeros(3, device="cuda"), scale_modifier=1.,
        viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
        sh_degree=0, campos=cam.camera_center, prefiltered=False, debug=False)
    raster = TriangleRasterizer(settings)
    scaling = torch.zeros(faces.shape[0], dtype=torch.float32, device="cuda")
    out = raster(vertices=vertices, triangles_indices=faces, vertex_weights=weights,
                 sigma=1.0, shs=shs, colors_precomp=None, scaling=scaling)
    return out[3]


def check_scene(name, cam, vertices, faces, weights, shs, expected_ids):
    aux = render(cam, vertices, faces, weights, shs)
    alpha = aux[1]
    contrib = aux[CHANNEL_CONTRIBUTOR]
    covered = alpha > 0
    uncovered = ~covered

    assert bool(covered.any()) and bool(uncovered.any()), f"{name}: expected covered and uncovered pixels"
    assert torch.all(contrib[uncovered] == -1), f"{name}: uncovered pixels are not -1"
    assert torch.all(contrib[covered] >= 0), f"{name}: covered pixel has a negative id"
    assert torch.all(contrib[covered] < faces.shape[0]), f"{name}: id is out of range"
    assert float((contrib - contrib.round()).abs().max()) < 1e-6, f"{name}: non-integer id"
    ids = set(int(x) for x in contrib[covered].unique().cpu().tolist())
    assert ids == expected_ids, f"{name}: ids {ids} != expected {expected_ids}"

    # The other channels keep their forward semantics: zero for pixels with no
    # contributor and finite for covered pixels.
    for ch in (0, 1, 5):
        assert float(aux[ch][uncovered].abs().max()) == 0.0, f"{name}: channel {ch} background not zero"
    assert float(aux[2:5][:, uncovered].abs().max()) == 0.0, f"{name}: normal background not zero"
    assert bool(torch.isfinite(aux[:, covered]).all()), f"{name}: non-finite covered output"

    print(f"{name:16s} covered={int(covered.sum()):4d} uncovered={int(uncovered.sum()):4d} "
          f"ids={sorted(ids)} background_contrib={int(contrib[uncovered][0].item())}")


def main():
    torch.manual_seed(0)
    cam = make_camera(64, 64)
    shs = torch.zeros(4, 16, 3, device="cuda")
    shs[:, 0, :] = torch.tensor([[.8, .2, .1], [.1, .7, .2], [.2, .1, .9], [.3, .5, .4]], device="cuda")
    weights = torch.full((4,), 0.8, device="cuda")

    # One triangle: every covered pixel must report id 0.
    V1 = torch.tensor([[-.6, -.6, 0.], [.6, -.6, .2], [.6, .6, -.1]], device="cuda")
    F1 = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
    check_scene("single", cam, V1, F1, weights[:3], shs[:3], {0})

    # Two disjoint triangles: both ids must appear; background stays -1.
    V2 = torch.tensor([
        [-.9, -.3, 0.], [-.2, -.3, .1], [-.2, .3, -.1],
        [.2, -.3, .05], [.9, -.3, -.05], [.9, .3, .1],
    ], device="cuda")
    F2 = torch.tensor([[0, 1, 2], [3, 4, 5]], dtype=torch.int32, device="cuda")
    shs6 = torch.zeros(6, 16, 3, device="cuda")
    shs6[:, 0, :] = torch.tensor([
        [.8, .2, .1], [.1, .7, .2], [.2, .1, .9],
        [.3, .5, .4], [.6, .3, .5], [.4, .6, .2],
    ], device="cuda")
    weights6 = torch.full((6,), 0.8, device="cuda")
    check_scene("two-triangles", cam, V2, F2, weights6, shs6, {0, 1})

    print("PASS")


if __name__ == "__main__":
    main()
