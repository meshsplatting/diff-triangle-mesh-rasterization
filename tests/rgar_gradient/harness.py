import math
from types import SimpleNamespace
import numpy as np
import torch
from diff_triangle_rasterization import TriangleRasterizationSettings, TriangleRasterizer

def make_camera(W=96,H=96,fov=0.9,znear=.01,zfar=100.):
    # camera at [0,0,-3] looking +z: p_view = p + [0,0,3]
    view=torch.tensor([[1.,0,0,0],[0,1,0,0],[0,0,1,3.],[0,0,0,1.]],dtype=torch.float32)
    f=1./math.tan(fov/2.); aspect=W/H
    proj=torch.tensor([[f/aspect,0,0,0],[0,f,0,0],
                       [0,0,(zfar+znear)/(zfar-znear),2*zfar*znear/(zfar-znear)],
                       [0,0,1,0]],dtype=torch.float32)
    view_cuda=view.T.contiguous(); proj_cuda=proj.T.contiguous(); full=(view_cuda@proj_cuda).contiguous()
    cam=SimpleNamespace(image_width=W,image_height=H,FoVx=fov,FoVy=fov,znear=znear,zfar=zfar,
                        world_view_transform=view_cuda.cuda(),full_proj_transform=full.cuda(),
                        camera_center=torch.tensor([0.,0.,-3.],device='cuda'))
    return cam

def render_tri(cam,vertices,faces,weights,shs,sigma=1.,sh_degree=0,bg=0.):
    V=vertices.shape[0]; P=faces.shape[0]
    settings=TriangleRasterizationSettings(image_height=cam.image_height,image_width=cam.image_width,
        tanfovx=math.tan(cam.FoVx*.5),tanfovy=math.tan(cam.FoVy*.5),
        bg=torch.full((3,),float(bg),device='cuda'),scale_modifier=1.,
        viewmatrix=cam.world_view_transform,projmatrix=cam.full_proj_transform,
        sh_degree=sh_degree,campos=cam.camera_center,prefiltered=False,debug=False)
    raster=TriangleRasterizer(settings)
    scaling=torch.zeros(P,dtype=torch.float32,device='cuda')
    color,radii,scaling,others,mb,was=raster(vertices=vertices,triangles_indices=faces,
        vertex_weights=weights.squeeze(),sigma=sigma,shs=shs,colors_precomp=None,scaling=scaling)
    return dict(color=color,alpha=others[1:2],others=others,radii=radii,was=was,scaling=scaling,max_blending=mb,depth=others)
