#!/usr/bin/env python3
"""Minimal public regression for the corrected triangle backward pass.

Run from the repository root after building the extension:

    python tests/rgar_gradient/test_gradients.py --extension-dir .
"""
import argparse, math, os, sys
p = argparse.ArgumentParser()
p.add_argument("--extension-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
a = p.parse_args()
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))
sys.path.insert(0, os.path.abspath(a.extension_dir))
import torch
from harness import make_camera, render_tri
from reference import render_single

torch.manual_seed(0)
cam = make_camera(48, 48)
V = torch.tensor([[-.6, -.6, 0], [.6, -.6, .25], [.6, .6, -.15]], device="cuda")
F = torch.tensor([[0, 1, 2]], dtype=torch.int32, device="cuda")
L = torch.tensor([math.log(.65/.35), math.log(.8/.2), math.log(.9/.1)], device="cuda")
S = torch.zeros(3, 16, 3, device="cuda")
S[:, 0, :] = torch.tensor([[.8,.2,.1],[.1,.7,.2],[.2,.1,.9]], device="cuda")
r0 = render_single(V.double(), L.double(), None, 1., cam, shs=S.double(), deg=0)
mask = (r0['alpha'] > .25) & (r0['alpha'] < .85) & (~r0['outside']) & (r0['edge_margin'] > 2)
q = torch.zeros((1, 48, 48), device="cuda"); q[0, mask] = 1.

# RGB + depth + normal, degree 1 SH (covers SH DC/rest and all three outputs).
S[:, 1, :] = torch.tensor([[.05,.02,.01],[.03,.04,.02],[.01,.02,.05]], device="cuda")
v = torch.nn.Parameter(V.clone())
out = render_tri(cam, v, F, torch.sigmoid(L.reshape(3,1)), S, sigma=1., sh_degree=1)
loss = (q * out['color']).sum() + .1 * (q[0] * out['others'][0]).sum() + .1 * (q[0][None] * out['others'][2:5]).sum()
loss.backward()
gc = v.grad.detach().cpu().double()

Vr = V.double().clone().requires_grad_(True)
r = render_single(Vr, L.double(), None, 1., cam, q=q, shs=S.double(), deg=1)
lr = (q * r['rgb']).sum() + .1 * (q[0] * r['depth']).sum() + .1 * (q[0][None] * r['normal']).sum()
lr.backward()
gr = Vr.grad.detach().cpu().double()
err = float((gc - gr).abs().max())
cos = float(torch.dot(gc.flatten(), gr.flatten()) / (gc.norm() * gr.norm() + 1e-30))
print(f"n={int(mask.sum())} max_abs={err:.3e} cosine={cos:.15f}")
assert err < 1e-4, f"gradient mismatch: {err}"
assert cos > 0.9999, f"cosine too low: {cos}"
print("PASS")
