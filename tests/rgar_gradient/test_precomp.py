#!/usr/bin/env python3
"""Precomputed-colour gradient regression.

Compares the CUDA analytic gradients with the independent float64 reference for
precomputed colours.  Covers RGB, depth, normal, alpha, mixed losses, a
non-square image, a slanted triangle, non-uniform vertex colours and a unique
minimum opacity.  Also checks the vertex and colour parameter gradients and a
central finite-difference check on selected vertex directions.

Before the vertex-level VJP fix, the precomputed-colour vertex gradient had
max_abs ~4.0e-01 and cosine ~0.9939 against the float64 reference; the SH path
was already matching at ~4e-06.  This test is expected to pass only after both
the backward VJP and forward per-vertex depth paths run for precomputed colours.

Run from the repository root after building the extension:

    python tests/rgar_gradient/test_precomp.py --extension-dir .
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
from reference import render_single
from diff_triangle_rasterization import TriangleRasterizationSettings, TriangleRasterizer

torch.manual_seed(0)

VERTEX_TOL = 1e-4
PARAM_TOL = 1e-5
COSINE_TOL = 0.9999
FD_REL_TOL = 5e-2


def settings_for(cam, degree=1):
    return TriangleRasterizationSettings(
        image_height=cam.image_height, image_width=cam.image_width,
        tanfovx=math.tan(cam.FoVx * .5), tanfovy=math.tan(cam.FoVy * .5),
        bg=torch.zeros(3, device="cuda"), scale_modifier=1.,
        viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
        sh_degree=degree, campos=cam.camera_center, prefiltered=False, debug=False)


def cuda_render(cam, v, faces, weights, colors=None, shs=None, degree=1):
    raster = TriangleRasterizer(settings_for(cam, degree))
    scaling = torch.zeros(faces.shape[0], dtype=torch.float32, device="cuda")
    return raster(vertices=v, triangles_indices=faces, vertex_weights=weights,
                  sigma=1.0, shs=shs, colors_precomp=colors, scaling=scaling)


def cuda_loss(out, q, channels):
    rgb, aux = out[0], out[3]
    total = 0.0
    if "rgb" in channels:
        total = total + (q * rgb).sum()
    if "depth" in channels:
        total = total + 0.1 * (q[0] * aux[0]).sum()
    if "alpha" in channels:
        total = total + 0.1 * (q[0] * aux[1]).sum()
    if "normal" in channels:
        total = total + 0.1 * (q[0][None] * aux[2:5]).sum()
    return total


def ref_loss(r, q, channels):
    total = 0.0
    if "rgb" in channels:
        total = total + (q * r["rgb"]).sum()
    if "depth" in channels:
        total = total + 0.1 * (q[0] * r["depth"]).sum()
    if "alpha" in channels:
        total = total + 0.1 * (q[0] * r["alpha"]).sum()
    if "normal" in channels:
        total = total + 0.1 * (q[0][None] * r["normal"]).sum()
    return total


def grad_or_zero(param, shape_like):
    if param is None or param.grad is None:
        return torch.zeros_like(shape_like.detach().double().cpu())
    return param.grad.detach().cpu().double()


def stats(a, b):
    a = a.detach().double().flatten()
    b = b.detach().double().flatten()
    err = float((a - b).abs().max())
    if a.norm() == 0 and b.norm() == 0:
        return err, 1.0
    cos = float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30))
    return err, cos


def run_case(name, cam, V, faces, logits, colors, channels, shs=None, degree=1):
    weights = torch.sigmoid(logits)
    is_sh = shs is not None
    ref_sh = shs.double() if is_sh else None
    ref_colors = colors.double() if not is_sh else None

    r0 = render_single(V.double(), logits.double(), ref_colors, 1., cam,
                       shs=ref_sh, deg=degree)
    mask = (r0["alpha"] > .25) & (r0["alpha"] < .85) & (~r0["outside"]) & (r0["edge_margin"] > 2)
    assert bool(mask.any()), f"{name}: empty stable mask"
    q = torch.zeros((1, cam.image_height, cam.image_width), device="cuda")
    q[0, mask] = 1.

    v = V.clone().requires_grad_(True)
    cparam = colors.clone().requires_grad_(True) if not is_sh else None
    sparam = shs.clone().requires_grad_(True) if is_sh else None
    out = cuda_render(cam, v, faces, weights, colors=cparam, shs=sparam, degree=degree)
    cuda_loss(out, q, channels).backward()
    gv = v.grad.detach().cpu().double()
    gp = grad_or_zero(sparam if is_sh else cparam, shs if is_sh else colors)

    Vr = V.double().clone().requires_grad_(True)
    Cr = colors.double().clone().requires_grad_(True) if not is_sh else None
    Sr = shs.double().clone().requires_grad_(True) if is_sh else None
    r = render_single(Vr, logits.double(), Cr, 1., cam, q=q, shs=Sr, deg=degree)
    ref_loss(r, q, channels).backward()
    gr = Vr.grad.detach().cpu().double()
    gpr = grad_or_zero(Sr if is_sh else Cr, shs if is_sh else colors)

    verr, vcos = stats(gv, gr)
    perr, pcos = stats(gp, gpr)
    label = "SH " if is_sh else "precomp "
    print(f"{label}{name:22s} channels={'+'.join(channels):20s} n={int(mask.sum()):3d} "
          f"vertex max_abs={verr:.3e} cos={vcos:.12f} | param max_abs={perr:.3e} cos={pcos:.12f}")
    assert verr < VERTEX_TOL, f"{name}: vertex max_abs {verr} >= {VERTEX_TOL}"
    assert vcos > COSINE_TOL, f"{name}: vertex cosine {vcos} <= {COSINE_TOL}"
    assert perr < PARAM_TOL, f"{name}: parameter max_abs {perr} >= {PARAM_TOL}"
    assert pcos > COSINE_TOL, f"{name}: parameter cosine {pcos} <= {COSINE_TOL}"
    return q


def finite_difference_check(cam, V, faces, logits, colors, q, eps=1e-3):
    weights = torch.sigmoid(logits)
    channels = ("rgb", "depth", "alpha", "normal")

    v = V.clone().requires_grad_(True)
    out = cuda_render(cam, v, faces, weights, colors=colors)
    cuda_loss(out, q, channels).backward()
    ga = v.grad.detach().cpu()

    coords = [(0, 0), (0, 1), (1, 0), (2, 2)]
    max_rel = 0.0
    for (i, j) in coords:
        vp = V.clone(); vp[i, j] += eps
        vm = V.clone(); vm[i, j] -= eps
        with torch.no_grad():
            lp = float(cuda_loss(cuda_render(cam, vp, faces, weights, colors=colors), q, channels))
            lm = float(cuda_loss(cuda_render(cam, vm, faces, weights, colors=colors), q, channels))
        fd = (lp - lm) / (2.0 * eps)
        an = float(ga[i, j])
        rel = abs(fd - an) / max(abs(an), 1e-2)
        max_rel = max(max_rel, rel)
        print(f"  FD v[{i},{j}] analytic={an:.6e} fd={fd:.6e} rel={rel:.3e}")
    print(f"  FD max relative error={max_rel:.3e} (tol {FD_REL_TOL})")
    assert max_rel < FD_REL_TOL, f"finite-difference mismatch: {max_rel}"


def main():
    logits = torch.tensor([math.log(.65 / .35), math.log(.8 / .2), math.log(.9 / .1)], device="cuda")
    colors = torch.tensor([[.8, .2, .1], [.1, .7, .2], [.2, .1, .9]], device="cuda")
    shs = torch.zeros(3, 16, 3, device="cuda")
    shs[:, 0, :] = colors
    shs[:, 1, :] = torch.tensor([[.05, .02, .01], [.03, .04, .02], [.01, .02, .05]], device="cuda")

    cam = make_camera(48, 48)
    V = torch.tensor([[-.6, -.6, 0.], [.6, -.6, .25], [.6, .6, -.15]], device="cuda")
    faces = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")

    q = None
    for channels in (("rgb",), ("depth",), ("alpha",), ("normal",),
                     ("rgb", "depth", "alpha", "normal")):
        q = run_case("slanted-48x48", cam, V, faces, logits, colors, channels)

    cam_rect = make_camera(64, 48)
    Vr = torch.tensor([[-.6, -.5, 0.], [.6, -.5, .2], [.5, .6, -.1]], device="cuda")
    run_case("non-square-64x48", cam_rect, Vr, faces, logits, colors,
             ("rgb", "depth", "alpha", "normal"))

    run_case("sh-control", cam, V, faces, logits, colors,
             ("rgb", "depth", "alpha", "normal"), shs=shs, degree=1)

    finite_difference_check(cam, V, faces, logits, colors, q)
    print("PASS")


if __name__ == "__main__":
    main()
