#!/usr/bin/env python3
"""Check the NDC-to-pixel scale on a non-square image (64x48)."""
import argparse, math, os, sys
p=argparse.ArgumentParser(); p.add_argument("--extension-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))); a=p.parse_args()
sys.path.insert(0,os.path.abspath(os.path.dirname(__file__))); sys.path.insert(0,os.path.abspath(a.extension_dir))
import torch
from harness import make_camera, render_tri
from reference import render_single
cam=make_camera(64,48)
V=torch.tensor([[-.6,-.5,0],[.6,-.5,.2],[.5,.6,-.1]],device='cuda'); F=torch.tensor([[0,1,2]],dtype=torch.int32,device='cuda')
L=torch.tensor([math.log(.65/.35),math.log(.8/.2),math.log(.9/.1)],device='cuda'); S=torch.zeros(3,16,3,device='cuda'); S[:,0,:]=torch.tensor([[.8,.2,.1],[.1,.7,.2],[.2,.1,.9]],device='cuda')
r0=render_single(V.double(),L.double(),None,1.,cam,shs=S.double(),deg=0)
mask=(r0['alpha']>.3)&(r0['alpha']<.8)&(~r0['outside'])&(r0['edge_margin']>2)
q=torch.zeros((1,48,64),device='cuda'); q[0,mask]=1.
v=torch.nn.Parameter(V.clone()); out=render_tri(cam,v,F,torch.sigmoid(L.reshape(3,1)),S,1.,0); (q*out['color']).sum().backward(); gc=v.grad.detach().cpu().double()
Vr=V.double().clone().requires_grad_(True); r=render_single(Vr,L.double(),None,1.,cam,q=q,shs=S.double(),deg=0); (q*r['rgb']).sum().backward(); gr=Vr.grad.detach().cpu().double()
err=float((gc-gr).abs().max()); cos=float(torch.dot(gc.flatten(),gr.flatten())/(gc.norm()*gr.norm()+1e-30))
print(f"64x48 n={int(mask.sum())} max_abs={err:.3e} cosine={cos:.15f}"); assert err<1e-4 and cos>0.9999; print("PASS")
