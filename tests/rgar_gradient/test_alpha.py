#!/usr/bin/env python3
"""Saturated alpha must have zero opacity gradient."""
import argparse, math, os, sys
p=argparse.ArgumentParser(); p.add_argument("--extension-dir", default=os.path.abspath(os.path.join(os.path.dirname(__file__),"..",".."))); a=p.parse_args()
sys.path.insert(0,os.path.abspath(os.path.dirname(__file__))); sys.path.insert(0,os.path.abspath(a.extension_dir))
import torch
from harness import make_camera, render_tri
cam=make_camera(64,64); V=torch.tensor([[-.6,-.6,0],[.6,-.6,0],[.6,.6,0]],device='cuda'); F=torch.tensor([[0,1,2]],dtype=torch.int32,device='cuda')
ps=[.9999,.99995,.99999]; sig=1e-8; L=torch.tensor([math.log(p/(1-p)) for p in ps],device='cuda'); S=torch.zeros(3,16,3,device='cuda'); S[:,0,:]=.5
o=render_tri(cam,V,F,torch.sigmoid(L.reshape(3,1)),S,sigma=sig,sh_degree=0); sel=(o['alpha'][0]>.99); q=torch.zeros((3,64,64),device='cuda'); q[:,sel]=1.
v=torch.nn.Parameter(L.clone().reshape(3,1)); out=render_tri(cam,V,F,torch.sigmoid(v),S,sigma=sig,sh_degree=0); (q*out['color']).sum().backward(); err=float(v.grad.abs().max()); print(f"saturated n={int(sel.sum())} opacity_grad_abs={err:.3e}"); assert err<1e-6; print("PASS")
