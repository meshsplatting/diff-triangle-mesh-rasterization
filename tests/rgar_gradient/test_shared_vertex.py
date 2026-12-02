#!/usr/bin/env python3
"""Shared-vertex gradient regression.

Compares a mesh whose triangles share vertices with an equivalent mesh in which
every triangle owns private copies of its three vertices.  The forward outputs
must match, and the shared-vertex gradient must equal the sum of the gradients
of the corresponding private copies.  This exercises the atomic accumulation in
the per-triangle backward kernel.

Covers a two-triangle shared edge, a four-triangle fan and a 3x3 grid, in both
SH (degree 1) and precomputed-colour modes.  Face-order and vertex-index
permutations are checked on the grid.  Repeated runs report the FP32 atomic
non-determinism range.

Run from the repository root after building the extension:

    python tests/rgar_gradient/test_shared_vertex.py --extension-dir .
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

torch.manual_seed(0)

FORWARD_TOL = 1e-5
GRAD_TOL = 1e-3
COSINE_TOL = 0.999
REPEATS = 5


def settings_for(cam, degree=1):
    return TriangleRasterizationSettings(
        image_height=cam.image_height, image_width=cam.image_width,
        tanfovx=math.tan(cam.FoVx * .5), tanfovy=math.tan(cam.FoVy * .5),
        bg=torch.zeros(3, device="cuda"), scale_modifier=1.,
        viewmatrix=cam.world_view_transform, projmatrix=cam.full_proj_transform,
        sh_degree=degree, campos=cam.camera_center, prefiltered=False, debug=False)


def render(cam, vertices, faces, weights, colors=None, shs=None, degree=1):
    raster = TriangleRasterizer(settings_for(cam, degree))
    scaling = torch.zeros(faces.shape[0], dtype=torch.float32, device="cuda")
    return raster(vertices=vertices, triangles_indices=faces, vertex_weights=weights,
                  sigma=1.0, shs=shs, colors_precomp=colors, scaling=scaling)


def loss(out):
    color, aux = out[0], out[3]
    return (color.sum() + 0.1 * aux[1].sum() + 0.1 * aux[0].sum()
            + 0.1 * aux[2:5].sum())


def stats(a, b):
    err = float((a - b).abs().max())
    aa, bb = a.double().flatten(), b.double().flatten()
    if aa.norm() == 0 and bb.norm() == 0:
        return err, 1.0
    cos = float(torch.dot(aa, bb) / (aa.norm() * bb.norm() + 1e-30))
    return err, cos


def aggregate(g, flat_index, n):
    out = torch.zeros((n,) + tuple(g.shape[1:]), device=g.device, dtype=g.dtype)
    out.index_add_(0, flat_index, g)
    return out


def duplicate(V, F, Wt, C=None, S=None):
    flat = F.reshape(-1).long()
    Vd = V.detach()[flat].clone().requires_grad_(True)
    Wd = Wt.detach()[flat].clone().requires_grad_(True)
    Cd = C.detach()[flat].clone().requires_grad_(True) if C is not None else None
    Sd = S.detach()[flat].clone().requires_grad_(True) if S is not None else None
    Fd = torch.arange(3 * F.shape[0], dtype=torch.int32, device=F.device).reshape(-1, 3)
    return Vd, Fd, Wd, Cd, Sd, flat


def forward_errors(out_s, out_d):
    aux_s, aux_d = out_s[3], out_d[3]
    return {
        "color": float((out_s[0] - out_d[0]).abs().max()),
        "depth": float((aux_s[0] - aux_d[0]).abs().max()),
        "alpha": float((aux_s[1] - aux_d[1]).abs().max()),
        "normal": float((aux_s[2:5] - aux_d[2:5]).abs().max()),
        "contrib": float((aux_s[6] - aux_d[6]).abs().max()),
    }


def one_comparison(cam, V, F, Wt, C=None, S=None, degree=1, label=""):
    mode = "SH" if S is not None else "precomp"

    Vs = V.clone().requires_grad_(True)
    Ws = Wt.clone().requires_grad_(True)
    Cs = C.clone().requires_grad_(True) if C is not None else None
    Ss = S.clone().requires_grad_(True) if S is not None else None
    out_s = render(cam, Vs, F, Ws, colors=Cs, shs=Ss, degree=degree)
    assert float(out_s[3][1].max()) > 0.01, f"{label}: scene has no coverage"
    loss(out_s).backward()

    Vd, Fd, Wd, Cd, Sd, flat = duplicate(V, F, Wt, C, S)
    out_d = render(cam, Vd, Fd, Wd, colors=Cd, shs=Sd, degree=degree)
    loss(out_d).backward()

    ferr = forward_errors(out_s, out_d)
    gv = (Vs.grad, aggregate(Vd.grad, flat, V.shape[0]))
    gw = (Ws.grad, aggregate(Wd.grad, flat, V.shape[0]))
    if S is not None:
        gp = (Ss.grad, aggregate(Sd.grad, flat, V.shape[0]))
        pname = "sh"
    else:
        gp = (Cs.grad, aggregate(Cd.grad, flat, V.shape[0]))
        pname = "color"

    gverr, gvcos = stats(*gv)
    gwerr, gwcos = stats(*gw)
    gperr, gpcos = stats(*gp)
    print(f"{label:22s} {mode:8s} fwd color={ferr['color']:.2e} depth={ferr['depth']:.2e} "
          f"alpha={ferr['alpha']:.2e} normal={ferr['normal']:.2e} contrib={ferr['contrib']:.2e} | "
          f"vertex={gverr:.2e} weights={gwerr:.2e} {pname}={gperr:.2e} "
          f"cos={min(gvcos, gwcos, gpcos):.9f}")

    assert max(ferr.values()) < FORWARD_TOL, f"{label}: forward mismatch {ferr}"
    assert gverr < GRAD_TOL and gvcos > COSINE_TOL, f"{label}: vertex grad {gverr} {gvcos}"
    assert gwerr < GRAD_TOL and gwcos > COSINE_TOL, f"{label}: weight grad {gwerr} {gwcos}"
    assert gperr < GRAD_TOL and gpcos > COSINE_TOL, f"{label}: {pname} grad {gperr} {gpcos}"
    return max(gverr, gwerr, gperr)


def build_attrs(n, device="cuda"):
    W = torch.linspace(0.35, 0.85, n, device=device)
    C = torch.stack([
        torch.linspace(0.2, 0.8, n, device=device),
        torch.linspace(0.7, 0.3, n, device=device),
        torch.linspace(0.4, 0.9, n, device=device),
    ], dim=1)
    S = torch.zeros(n, 16, 3, device=device)
    S[:, 0, :] = C
    S[:, 1, :] = 0.15 * torch.stack([
        torch.linspace(-1.0, 1.0, n, device=device),
        torch.linspace(1.0, -1.0, n, device=device),
        torch.linspace(-0.5, 0.5, n, device=device),
    ], dim=1)
    return W, C, S


def make_configs():
    # Two triangles sharing edge 0-2.
    V2 = torch.tensor([[-.6, -.6, 0.], [.6, -.6, .1], [.6, .6, -.05], [-.6, .6, .15]], device="cuda")
    F2 = torch.tensor([[0, 1, 2], [0, 2, 3]], dtype=torch.int32, device="cuda")

    # Four-triangle fan around vertex 0.
    Vf = torch.tensor([
        [0., 0., 0.],
        [-.65, -.55, .06], [.6, -.6, -.05], [.65, .55, .1], [-.55, .65, -.1],
    ], device="cuda")
    Ff = torch.tensor([[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]], dtype=torch.int32, device="cuda")

    # 3x3 grid, 8 triangles.
    coords = torch.tensor([-.7, 0., .7], device="cuda")
    verts = []
    for i in range(3):
        for j in range(3):
            verts.append([coords[j].item(), coords[i].item(), 0.04 * ((i + j) % 3) - 0.04])
    Vg = torch.tensor(verts, device="cuda")
    faces = []
    for i in range(2):
        for j in range(2):
            a = i * 3 + j
            b = (i + 1) * 3 + j
            c = (i + 1) * 3 + j + 1
            d = i * 3 + j + 1
            faces.append([a, b, c])
            faces.append([a, c, d])
    Fg = torch.tensor(faces, dtype=torch.int32, device="cuda")
    return [("edge", V2, F2), ("fan", Vf, Ff), ("grid", Vg, Fg)]


def grads_for(cam, V, F, Wt, C=None, S=None):
    Vs = V.clone().requires_grad_(True)
    Ws = Wt.clone().requires_grad_(True)
    Cs = C.clone().requires_grad_(True) if C is not None else None
    Ss = S.clone().requires_grad_(True) if S is not None else None
    out = render(cam, Vs, F, Ws, colors=Cs, shs=Ss)
    loss(out).backward()
    param = Ss.grad if S is not None else Cs.grad
    return Vs.grad, Ws.grad, param


def permutation_checks(cam, V, F, Wt, C, S):
    for mode, colors, shs in (("precomp", C, None), ("SH", None, S)):
        base = render(cam, V.clone(), F, Wt, colors=colors, shs=shs)
        g0 = grads_for(cam, V, F, Wt, C=colors, S=shs)

        # Face-order permutation. The contributor-id channel is intentionally
        # excluded: it stores the triangle's index, which changes with the face
        # order even though the rendered geometry does not.
        Fp = F[torch.randperm(F.shape[0], generator=torch.Generator(device="cpu").manual_seed(3)).to(F.device)]
        out_p = render(cam, V.clone(), Fp, Wt, colors=colors, shs=shs)
        ferr = forward_errors(base, out_p); ferr.pop("contrib")
        f_err = max(ferr.values())
        gp = grads_for(cam, V, Fp, Wt, C=colors, S=shs)
        fp_grad = max(stats(a, b)[0] for a, b in zip(g0, gp))
        assert f_err < FORWARD_TOL, f"face permutation forward {f_err}"
        assert fp_grad < GRAD_TOL, f"face permutation gradient {fp_grad}"

        # Vertex-index permutation; map gradients back to the original order.
        perm = torch.randperm(V.shape[0], generator=torch.Generator(device="cpu").manual_seed(5)).to(V.device)
        inv = torch.empty_like(perm)
        inv[perm] = torch.arange(V.shape[0], device=V.device)
        V2, W2 = V[perm], Wt[perm]
        C2 = C[perm] if colors is not None else None
        S2 = S[perm] if shs is not None else None
        F2 = inv[F.long()].to(torch.int32)
        out_v = render(cam, V2.clone(), F2, W2, colors=C2, shs=S2)
        verr = forward_errors(base, out_v); verr.pop("contrib")
        v_err = max(verr.values())
        gv = grads_for(cam, V2, F2, W2, C=C2, S=S2)
        gv_back = []
        for g in gv:
            gb = torch.empty_like(g)
            gb[perm] = g
            gv_back.append(gb)
        vp_grad = max(stats(a, b)[0] for a, b in zip(g0, gv_back))
        assert v_err < FORWARD_TOL, f"vertex permutation forward {v_err}"
        assert vp_grad < GRAD_TOL, f"vertex permutation gradient {vp_grad}"
        print(f"{'permutations':22s} {mode:8s} face_fwd={f_err:.2e} face_grad={fp_grad:.2e} "
              f"vertex_fwd={v_err:.2e} vertex_grad={vp_grad:.2e}")


def main():
    cam = make_camera(64, 64)
    configs = make_configs()
    worst = 0.0
    for name, V, F in configs:
        W, C, S = build_attrs(V.shape[0])
        for rep in range(REPEATS):
            worst = max(worst, one_comparison(cam, V, F, W, C=C, label=f"{name} rep{rep}"))
            worst = max(worst, one_comparison(cam, V, F, W, S=S, label=f"{name} rep{rep}"))

    Vg, Fg = configs[-1][1], configs[-1][2]
    _, Cg, _ = build_attrs(Vg.shape[0])
    _, _, Sg = build_attrs(Vg.shape[0])
    Wg = torch.linspace(0.35, 0.85, Vg.shape[0], device="cuda")
    permutation_checks(cam, Vg, Fg, Wg, Cg, Sg)

    print(f"worst gradient max_abs over {REPEATS} repeats = {worst:.3e} (tol {GRAD_TOL})")
    print("PASS")


if __name__ == "__main__":
    main()
