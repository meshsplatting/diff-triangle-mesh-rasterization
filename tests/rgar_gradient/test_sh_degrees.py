#!/usr/bin/env python3
"""Check SH degrees 0-3 against the float64 reference."""
import argparse, math, os, sys
p=argparse.ArgumentParser(); p.add_argument("--extension-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))); a=p.parse_args()
sys.path.insert(0,os.path.abspath(os.path.dirname(__file__))); sys.path.insert(0,os.path.abspath(a.extension_dir))
import torch
from harness import make_camera, render_tri
from reference import render_single
cam=make_camera(64,64)
V=torch.tensor([[-.6,-.6,0],[.6,-.6,0],[.6,.6,0]],device='cuda'); F=torch.tensor([[0,1,2]],dtype=torch.int32,device='cuda')
L=torch.tensor([math.log(.9/.1)]*3,device='cuda'); g=torch.Generator(device='cuda').manual_seed(7)
S=torch.randn(3,16,3,generator=g,device='cuda')*.25; S[:,0,:]=torch.tensor([[.8,.2,.1],[.1,.7,.2],[.2,.1,.9]],device='cuda')
Sf=S.float()
for deg in range(4):
 r0=render_single(V.double(),L.double(),None,1.,cam,shs=Sf.double(),deg=deg)
 mask=(r0['alpha']>.2)&(r0['alpha']<.9)&(~r0['outside'])&(r0['edge_margin']>1.5)
 q=torch.zeros((1,64,64),device='cuda'); q[0,mask]=1.
 v=torch.nn.Parameter(V.clone()); out=render_tri(cam,v,F,torch.sigmoid(L.reshape(3,1)),Sf,1.,deg); (q*out['color']).sum().backward(); gc=v.grad.detach().cpu().double()
 Vr=V.double().clone().requires_grad_(True); r=render_single(Vr,L.double(),None,1.,cam,q=q,shs=Sf.double(),deg=deg); (q*r['rgb']).sum().backward(); gr=Vr.grad.detach().cpu().double()
 err=float((gc-gr).abs().max()); cos=float(torch.dot(gc.flatten(),gr.flatten())/(gc.norm()*gr.norm()+1e-30)); print(f"deg{deg} n={int(mask.sum())} max_abs={err:.3e} cos={cos:.12f}"); assert err<1e-3 and cos>0.9999
print("PASS")
