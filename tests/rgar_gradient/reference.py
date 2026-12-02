"""Independent float64 reference for the single-triangle forward path.

This is written from the actual forward.cu at commit
1886fbe3b6c4076b7792bee407ed374e823deeef, not from a simplified model. It is a
diagnostic module only; it does not modify the rasterizer.
"""
import math
import torch


def _flat(m):
    return m.detach().to(torch.float64).reshape(-1)


def transform_point4x4(p, m):
    """CUDA transformPoint4x4 with row-major flattened matrix."""
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    return torch.stack([
        m[0] * x + m[4] * y + m[8] * z + m[12],
        m[1] * x + m[5] * y + m[9] * z + m[13],
        m[2] * x + m[6] * y + m[10] * z + m[14],
        m[3] * x + m[7] * y + m[11] * z + m[15],
    ], dim=-1)


def ndc2pix(v, S):
    return ((v + 1.0) * S - 1.0) * 0.5


def project(V, cam):
    """Project three world vertices to the CUDA pixel-coordinate convention."""
    m = _flat(cam.full_proj_transform)
    ph = transform_point4x4(V, m)              # [3,4]
    pw = 1.0 / (ph[:, 3] + 0.0000001)
    p = ph[:, :3] * pw[:, None]
    xy = torch.stack([ndc2pix(p[:, 0], cam.image_width),
                      ndc2pix(p[:, 1], cam.image_height)], dim=1)
    return xy, pw, ph


def geometry(V, cam):
    """Return the exact forward.cu preprocess intermediates for one triangle."""
    xy, pw, _ = project(V, cam)
    center = V.mean(dim=0)
    center_xy, _, _ = project(center[None], cam)
    center_xy = center_xy[0]
    dist_points = torch.linalg.norm(xy - center_xy[None], dim=1).max()

    A, B, C = xy[0], xy[1], xy[2]
    a = torch.linalg.norm(B - C)  # opposite A
    b = torch.linalg.norm(A - C)  # opposite B
    c = torch.linalg.norm(A - B)  # opposite C
    incenter = (a * A + b * B + c * C) / (a + b + c)

    normals = []
    offsets = []
    dists = []
    for i in range(3):
        p1 = xy[i]
        p2 = xy[(i + 1) % 3]
        nx = p2[1] - p1[1]
        ny = -(p2[0] - p1[0])
        norm = torch.sqrt(nx * nx + ny * ny)
        normal = torch.stack([nx / norm, ny / norm])
        offset = -(normal[0] * p1[0] + normal[1] * p1[1])
        dist = normal[0] * incenter[0] + normal[1] * incenter[1] + offset
        if dist > 0:
            normal = -normal
            offset = -offset
            dist = -dist
        normals.append(normal)
        offsets.append(offset)
        dists.append(dist)
    phi_center_min = dists[-1]  # forward.cu leaves the last edge's dist
    k = 1.0 / phi_center_min
    return dict(xy=xy, center_xy=center_xy, dist_points=dist_points,
                incenter=incenter, normals=torch.stack(normals),
                offsets=torch.stack(offsets), edge_dist_incenter=torch.stack(dists),
                phi_center_min=phi_center_min, k=k)


def render_single(V, logits, colors, sigma, cam, q=None, bg=0.0,
                  alpha_max=0.999, detach_k=False, detach_color_interp=False, detach_interp=False,
                  shs=None, deg=0):
    """Differentiable float64 render of one triangle.

    V: [3,3] world vertices; logits: [3] opacity logits; colors: [3,3] RGB.
    q: [3,H,W] or [H,W] fixed pixel weights (zero outside the test region).
    Returns a dict with full images and branch diagnostics.
    """
    dev = cam.full_proj_transform.device
    V = V.to(device=dev, dtype=torch.float64)
    logits = logits.to(device=dev, dtype=torch.float64)
    if colors is not None:
        colors = colors.to(device=dev, dtype=torch.float64)
    H, W = cam.image_height, cam.image_width
    g = geometry(V, cam)
    xy = g['xy']

    ys, xs = torch.meshgrid(
        torch.arange(H, dtype=torch.float64, device=V.device),
        torch.arange(W, dtype=torch.float64, device=V.device),
        indexing='ij')
    pix = torch.stack([xs, ys], dim=-1)  # [H,W,2]

    # pixel-to-edge signed distances; inside means all <= 0
    ed = (pix[..., None, :] * g['normals'][None, None, :, :]).sum(-1) + g['offsets'][None, None, :]
    outside = (ed > 0).any(dim=-1)
    max_val = ed.max(dim=-1).values
    k_used = g['k'].detach() if detach_k else g['k']
    phi_final = max_val * k_used
    Cx = torch.clamp(phi_final, min=0.0) ** sigma
    weights = torch.sigmoid(logits)
    min_weight = weights.min()
    alpha_raw = min_weight * Cx
    alpha = torch.clamp(alpha_raw, max=alpha_max)
    alpha = torch.where(outside, torch.zeros_like(alpha), alpha)
    visible = alpha >= (1.0 / 255.0)
    alpha = torch.where(visible, alpha, torch.zeros_like(alpha))

    # SH -> RGB exactly as computeColorFromSH; the rasterizer interpolates
    # decoded per-vertex RGB, not raw coefficients.
    sh_c0 = 0.28209479177387814
    if shs is None:
        # Precomputed colours are consumed directly by forward.cu; they are not
        # SH DC coefficients and must not be shifted by SH_C0 / 0.5.
        colors_rgb = colors
    else:
        sh = shs.to(device=dev, dtype=torch.float64)
        d = V - cam.camera_center.to(device=dev, dtype=torch.float64)[None, :]
        d = d / (d.norm(dim=1, keepdim=True) + 1e-30)
        x, y, z = d[:, 0], d[:, 1], d[:, 2]
        # constants from cuda_rasterizer/auxiliary.h
        C1 = 0.4886025119029199
        C2 = [1.0925484305920792, -1.0925484305920792, 0.31539156525252005,
              -1.0925484305920792, 0.5462742152960396]
        C3 = [-0.5900435899266435, 2.890611442640554, -0.4570457994644658,
              0.3731763325901154, -0.4570457994644658, 1.445305721320277,
              -0.5900435899266435]
        result = sh_c0 * sh[:, 0, :]
        if deg > 0:
            result = result - C1 * y[:, None] * sh[:, 1, :] + C1 * z[:, None] * sh[:, 2, :] - C1 * x[:, None] * sh[:, 3, :]
            if deg > 1:
                xx, yy, zz = x*x, y*y, z*z
                xy_sh, yz_sh, xz_sh = x*y, y*z, x*z
                result = (result + C2[0]*xy_sh[:,None]*sh[:,4,:] + C2[1]*yz_sh[:,None]*sh[:,5,:]
                          + C2[2]*(2*zz-xx-yy)[:,None]*sh[:,6,:] + C2[3]*xz_sh[:,None]*sh[:,7,:]
                          + C2[4]*(xx-yy)[:,None]*sh[:,8,:])
                if deg > 2:
                    result = (result + C3[0]*y[:,None]*(3*xx-yy)[:,None]*sh[:,9,:] + C3[1]*(xy_sh*z)[:,None]*sh[:,10,:]
                              + C3[2]*y[:,None]*(4*zz-xx-yy)[:,None]*sh[:,11,:] + C3[3]*z[:,None]*(2*zz-3*xx-3*yy)[:,None]*sh[:,12,:]
                              + C3[4]*x[:,None]*(4*zz-xx-yy)[:,None]*sh[:,13,:] + C3[5]*z[:,None]*(xx-yy)[:,None]*sh[:,14,:]
                              + C3[6]*x[:,None]*(xx-3*yy)[:,None]*sh[:,15,:])
        colors_rgb = torch.clamp(result + 0.5, min=0.0)
    colors_interp = colors_rgb.detach() if detach_color_interp else colors_rgb

    # barycentric coordinates exactly as renderCUDA
    uv0, uv1, uv2 = xy[0], xy[1], xy[2]
    v0 = uv1 - uv0
    v1 = uv2 - uv0
    v2 = pix - uv0[None, None, :]
    denom = v0[0] * v1[1] - v1[0] * v0[1]
    b0 = (v2[..., 0] * v1[1] - v1[0] * v2[..., 1]) / denom
    b1 = (-v2[..., 0] * v0[1] + v0[0] * v2[..., 1]) / denom
    b2 = 1.0 - b0 - b1
    interp = (b2[..., None] * colors_interp[0][None, None, :]
              + b0[..., None] * colors_interp[1][None, None, :]
              + b1[..., None] * colors_interp[2][None, None, :])
    if detach_interp:
        interp = interp.detach()
    rgb = alpha[..., None] * interp + (1.0 - alpha[..., None]) * bg
    # Camera-space z per vertex and the same barycentric depth interpolation
    # used by renderCUDA (single-triangle depth compositing).
    view = cam.world_view_transform.to(device=dev, dtype=torch.float64).T
    ones = torch.ones(V.shape[0], 1, dtype=torch.float64, device=dev)
    p_view = (view @ torch.cat([V, ones], dim=1).T).T
    zv = p_view[:, 2]
    depth_interp = (b2 * zv[0] + b0 * zv[1] + b1 * zv[2])
    depth_out = alpha * depth_interp
    # Camera-space face normal, flipped toward the camera, composited with
    # alpha (single triangle; matches forward.cu:498-536, 630-631).
    e1 = V[1] - V[0]
    e2 = V[2] - V[0]
    cross_w = torch.cross(e1, e2, dim=0)
    n_view = (view[:3, :3] @ cross_w)
    n_len = n_view.norm()
    n_view = n_view / (n_len + 1e-30)
    center_v = (view @ torch.cat([V.mean(dim=0), torch.ones(1, dtype=torch.float64, device=dev)]))[:3]
    c_len = center_v.norm()
    c_norm = center_v / (c_len + 1e-30)
    cosv = -(c_norm * n_view).sum()
    if cosv > 0:
        n_view = -n_view
    normal_out = -n_view[:, None, None] * alpha[None, :, :]

    if q is None:
        q = torch.ones_like(alpha)
    else:
        q = q.to(device=V.device, dtype=torch.float64)
    if q.dim() == 2:
        q = q[..., None]
    else:
        q = q.permute(1, 2, 0)
    loss = (q * rgb).sum()

    # diagnostics: active edge = argmax edge distance (closest edge)
    active_edge = ed.argmax(dim=-1)
    sorted_ed = torch.sort(ed, dim=-1).values
    edge_margin = sorted_ed[..., -1] - sorted_ed[..., -2]
    return dict(rgb=rgb.permute(2, 0, 1), alpha=alpha, alpha_raw=alpha_raw, depth=depth_out, normal=normal_out,
                Cx=Cx, max_val=max_val, phi_final=phi_final, edge_dists=ed,
                edge_margin=edge_margin, active_edge=active_edge,
                outside=outside, visible=visible, bary=torch.stack([b2, b0, b1], dim=-1),
                interp=interp.permute(2, 0, 1), loss=loss,
                min_weight=min_weight, weights=weights, geometry=g)
