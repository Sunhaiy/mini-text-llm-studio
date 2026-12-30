"""
100% From-Scratch Clothed & Haired High-Precision 3D Human Diffusion Trainer (`train_human_3d_diffusion.py`)
Upgraded with FULL 3D WARDROBE + 3D HAIR + MULTI-COLOR OUTFITS (all diffused from scratch by HumanDiT3D!):
  - 13,718-vertex anatomical human body (`naver/anny`, Apache 2.0) + real pose-following 3D Hair, Top/Sleeves,
    Pleated A-Line Skirt / Long Dress / Pants / Shorts, and Shoes (~20,000+ verts, full RGB per-part colors!)
  - Structured 88-dim Clothed Human Genome (11 semantic tokens x 8 dims):
      [0]  Phenotype   : gender, age, muscle, weight, height, proportions, skin_warm, skin_light
      [1]  Torso Sculpt: vshape, pectoral, waist, hips, shoulder, bust, stomach_tone, pregnant
      [2]  Face Sculpt : head_w, chin_w, chin_prom, nose_d, nose_w, lip_vol, eye_scale, brow_ang
      [3]  Expression  : smile, frown, jaw_open, brow_down, brow_up, eye_wide, eye_squint, cheek_puff
      [4]  Spine/Head  : spine01_rx, spine01_ry, spine04_rx, spine04_ry, neck_rx, head_rx, head_ry, head_rz
      [5]  Left Arm    : l_clav_z, l_uarm_x, l_uarm_y, l_uarm_z, l_larm_x, l_larm_y, l_larm_z, l_wrist_x
      [6]  Right Arm   : r_clav_z, r_uarm_x, r_uarm_y, r_uarm_z, r_larm_x, r_larm_y, r_larm_z, r_wrist_x
      [7]  Legs Pose   : l_uleg_x, l_uleg_y, l_uleg_z, l_lleg_x, r_uleg_x, r_uleg_y, r_uleg_z, r_lleg_x
      [8]  Hair & Fit  : hair_len, hair_vol, sleeve_len, bottom_is_skirt, skirt_or_pants_len, skirt_flare, is_dress, has_shoes
      [9]  Hair & Top  : hair_r, hair_g, hair_b, top_r, top_g, top_b, collar_v, cloth_on
      [10] Bot & Shoes : bot_r, bot_g, bot_b, shoe_r, shoe_g, shoe_b, skirt_pleats, reserved
  - Trains 100% from scratch in ~3-5 minutes on Colab A100!
"""
from __future__ import annotations

import argparse
import copy
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_3d_diffusion import RMSNormNoWeight, sinusoidal_timestep_embedding
from train_text_to_3d_diffusion import DiT3DTextBlock, FrozenTextEncoder


HUMAN_PRESETS = {
    "tiny_smoke": dict(d_model=128, n_heads=4, n_layers=2, n_samples=256, steps=20, batch_size=32, lr=1e-3),
    "mid_25m":    dict(d_model=384, n_heads=6, n_layers=10, n_samples=36000, steps=5500, batch_size=128, lr=4e-4),
    "large_55m":  dict(d_model=512, n_heads=8, n_layers=12, n_samples=50000, steps=7500, batch_size=128, lr=3e-4),
}

GENOME_DIM = 88  # 11 tokens x 8 dims


@dataclass
class HumanDiTConfig:
    num_tokens: int = 11      # 11 structured anatomical + wardrobe tokens x 8 dims = 88 dims!
    token_dim: int = 8
    text_dim: int = 384       # intfloat/multilingual-e5-small
    max_text_len: int = 44
    d_model: int = 384
    n_heads: int = 6
    n_layers: int = 10
    text_encoder_name: str = "intfloat/multilingual-e5-small"
    genome_mean: Optional[List[float]] = None
    genome_std: Optional[List[float]] = None


# =============================================================================
# 1. POSE-INVARIANT 3D CLOTHING & 3D HAIR BUILDER ON TOP OF ANNY
# =============================================================================
def _rot4(rx: float = 0.0, ry: float = 0.0, rz: float = 0.0, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = torch.tensor([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]], dtype=torch.float32, device=device)
    Ry = torch.tensor([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=torch.float32, device=device)
    Rz = torch.tensor([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float32, device=device)
    M = torch.eye(4, dtype=torch.float32, device=device)
    M[:3, :3] = Rz @ Ry @ Rx
    return M.unsqueeze(0)


def _compute_vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    p0, p1, p2 = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    fn = np.cross(p1 - p0, p2 - p0)
    vn = np.zeros_like(verts)
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    norms = np.linalg.norm(vn, axis=1, keepdims=True)
    return vn / np.maximum(norms, 1e-6)


def _extract_shell(verts: np.ndarray, vnorms: np.ndarray, faces: np.ndarray, vmask: np.ndarray, offset: float) -> Tuple[np.ndarray, np.ndarray]:
    """Extract clean posed clothing/hair shell by selecting triangles in vmask and offsetting outward along normals."""
    fmask = vmask[faces[:, 0]] & vmask[faces[:, 1]] & vmask[faces[:, 2]]
    sub_f = faces[fmask]
    if len(sub_f) == 0:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)
    uniq, inv = np.unique(sub_f.reshape(-1), return_inverse=True)
    sv = verts[uniq] + vnorms[uniq] * float(offset)
    sf = inv.reshape(-1, 3).astype(np.int32)
    return sv.astype(np.float32), sf


def _build_pleated_skirt_mesh(
    verts: np.ndarray,
    rest_v: np.ndarray,
    bone_poses: np.ndarray,
    bone_labels: List[str],
    skirt_len: float,
    flare: float,
    pleat_amp: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build a smooth, non-clipping, pleated A-line 3D skirt / long dress draped cleanly around the posed waist & legs!
    """
    def _bpos(name: str) -> np.ndarray:
        return bone_poses[bone_labels.index(name), :3, 3]

    p_pelvis = _bpos("spine05")
    p_chest = _bpos("spine01")
    p_knee_l = _bpos("lowerleg01.L")
    p_knee_r = _bpos("lowerleg01.R")
    p_foot_l = _bpos("foot.L")
    p_foot_r = _bpos("foot.R")

    z_pelvis = float(p_pelvis[2])
    z_waist = z_pelvis + 0.34 * float(p_chest[2] - z_pelvis)
    z_knee = 0.5 * float(p_knee_l[2] + p_knee_r[2])
    z_ankle = 0.5 * float(p_foot_l[2] + p_foot_r[2])

    # skirt_len: 0.0 -> mini skirt (above mid-thigh), 0.5 -> knee skirt, 1.0 -> flowing long dress to ankle!
    z_bottom = (z_waist - 0.55 * (z_waist - z_knee)) * (1.0 - skirt_len) + (z_ankle + 0.04) * skirt_len
    z_bottom = max(z_ankle + 0.03, min(z_waist - 0.16, z_bottom))

    # Measure actual posed torso width/depth at waist so skirt fits ANY weight/gender/pregnant body!
    waist_band = np.abs(verts[:, 2] - z_waist) < 0.045
    if waist_band.sum() > 16:
        wb = verts[waist_band]
        cx0 = float(0.5 * (wb[:, 0].min() + wb[:, 0].max()))
        cy0 = float(0.5 * (wb[:, 1].min() + wb[:, 1].max()))
        rx0 = float(0.5 * (wb[:, 0].max() - wb[:, 0].min())) + 0.014
        ry0 = float(0.5 * (wb[:, 1].max() - wb[:, 1].min())) + 0.014
    else:
        cx0, cy0, rx0, ry0 = float(p_pelvis[0]), float(p_pelvis[1]), 0.15, 0.11

    n_rings = 18
    n_seg = 48
    thetas = np.linspace(0.0, 2.0 * math.pi, n_seg, endpoint=False)
    ct, st = np.cos(thetas), np.sin(thetas)
    pleats = np.sin(14.0 * thetas)

    ring_verts = []
    for ri in range(n_rings):
        t = ri / (n_rings - 1)
        z = z_waist * (1.0 - t) + z_bottom * t

        # Auto-measure posed body/leg cross-section at height z so legs NEVER clip through the skirt!
        band = np.abs(verts[:, 2] - z) < 0.055
        if band.sum() > 12:
            bv = verts[band]
            # Exclude arms/hands that hang out to the far sides at hip level
            core = (np.abs(bv[:, 0] - cx0) < rx0 + 0.28 + 0.25 * t)
            if core.sum() > 10:
                bv = bv[core]
            cx = float(0.5 * (bv[:, 0].min() + bv[:, 0].max()))
            cy = float(0.5 * (bv[:, 1].min() + bv[:, 1].max()))
            need_rx = float(0.5 * (bv[:, 0].max() - bv[:, 0].min())) + 0.024
            need_ry = float(0.5 * (bv[:, 1].max() - bv[:, 1].min())) + 0.024
        else:
            cx, cy, need_rx, need_ry = cx0, cy0, rx0, ry0

        # Smooth A-line flare curve + gentle pleated folds
        flare_add = (0.06 + 0.22 * flare) * (t ** 1.15)
        rx = max(rx0 + flare_add, need_rx + 0.015 * t)
        ry = max(ry0 + flare_add * 0.92, need_ry + 0.015 * t)
        cx_s = cx0 * (1.0 - t * 0.65) + cx * (t * 0.65)
        cy_s = cy0 * (1.0 - t * 0.65) + cy * (t * 0.65)

        wave = (0.004 + 0.016 * pleat_amp) * (t ** 1.2) * pleats
        xs = cx_s + (rx + wave) * ct
        ys = cy_s + (ry + wave) * st
        zs = np.full(n_seg, z, dtype=np.float32)
        ring_verts.append(np.stack([xs, ys, zs], axis=1))

    sv = np.vstack(ring_verts).astype(np.float32)
    faces = []
    # Right-handed outward CCW winding (matching anny!)
    for ri in range(n_rings - 1):
        r0 = ri * n_seg
        r1 = (ri + 1) * n_seg
        for si in range(n_seg):
            sn = (si + 1) % n_seg
            a, b, c, d = r0 + si, r0 + sn, r1 + si, r1 + sn
            faces.append([a, c, b])
            faces.append([b, c, d])
    return sv, np.asarray(faces, dtype=np.int32)


def _build_flowing_back_hair(
    bone_poses: np.ndarray,
    bone_labels: List[str],
    hair_len: float,
    hair_vol: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate smooth flowing back/side hair curtain anchored to the posed head bone for medium/long hairstyles."""
    if hair_len < 0.30:
        return np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.int32)

    H = bone_poses[bone_labels.index("head")]  # [4, 4] world transform of head bone
    R = H[:3, :3]
    head_pos = H[:3, 3]
    # Head local center is roughly +0.08m above head bone base
    # Sweep an open back/side arc around the back of the head (+Y is back, -Y is face!)
    n_rings = 14
    n_seg = 24
    # Angles from -15 deg (right temple) around +Y (back of head, 90 deg) to 195 deg (left temple)
    thetas = np.linspace(-0.22, math.pi + 0.22, n_seg)
    ct, st = np.cos(thetas), np.sin(thetas)
    # Strands wave gently
    wave_s = np.sin(10.0 * thetas)

    drop_len = 0.14 + 0.44 * ((hair_len - 0.30) / 0.70)  # ear-length bob -> waist-length long hair!
    r_base = 0.106 + 0.018 * hair_vol

    ring_verts = []
    for ri in range(n_rings):
        t = ri / (n_rings - 1)
        # Local head coords: x=left/right, y=front(-)/back(+), z=up(+)
        rx = r_base * (1.0 + 0.18 * math.sin(t * math.pi * 0.85))
        ry = r_base * (1.08 + 0.14 * t)
        # Taper slightly at tips and drape softly downward in world -Z
        lx = rx * ct + 0.006 * t * wave_s
        ly = ry * st + 0.025 * t
        lz = 0.135 - t * drop_len * 0.35
        pts_local = np.stack([lx, ly, np.full_like(lx, lz)], axis=1)
        pts_world = (pts_local @ R.T) + head_pos
        # Gravity drapes the lower hair straighter down along world -Z!
        pts_world[:, 2] -= (t ** 1.15) * drop_len * 0.65
        pts_world[:, 1] += 0.02 * (t ** 1.2)
        ring_verts.append(pts_world)

    hv = np.vstack(ring_verts).astype(np.float32)
    faces = []
    for ri in range(n_rings - 1):
        r0 = ri * n_seg
        r1 = (ri + 1) * n_seg
        for si in range(n_seg - 1):
            a, b, c, d = r0 + si, r0 + si + 1, r1 + si, r1 + si + 1
            faces.append([a, c, b])
            faces.append([b, c, d])
    return hv, np.asarray(faces, dtype=np.int32)


def genome_to_clothed_human(
    genome_88: np.ndarray, anny_model
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Tuple[int, int, int]]]:
    """
    Decode an 88-dim Clothed Human Genome into a multi-part, full-color 3D human mesh:
      Returns: (verts [V, 3], faces [F, 3], face_colors [F, 3] uint8, palette_dict)
    """
    g = np.asarray(genome_88, dtype=np.float32).reshape(GENOME_DIM)
    dev = next(anny_model.buffers()).device if any(True for _ in anny_model.buffers()) else torch.device("cpu")

    def _c(val: float, lo: float, hi: float) -> float:
        return float(max(lo, min(hi, val)))

    def _t(val: float, lo: float, hi: float) -> torch.Tensor:
        return torch.tensor([_c(val, lo, hi)], dtype=torch.float32, device=dev)

    def _rgb(r_v: float, g_v: float, b_v: float) -> Tuple[int, int, int]:
        return (
            int(max(18, min(248, round(_c(r_v, 0.0, 1.0) * 255)))),
            int(max(18, min(248, round(_c(g_v, 0.0, 1.0) * 255)))),
            int(max(18, min(248, round(_c(b_v, 0.0, 1.0) * 255)))),
        )

    # 1. Core Phenotypes
    pheno = {
        "gender":      _t(g[0], 0.0, 1.0),
        "age":         _t(g[1], 0.08, 1.0),
        "muscle":      _t(g[2], 0.0, 1.0),
        "weight":      _t(g[3], 0.0, 1.0),
        "height":      _t(g[4], 0.0, 1.0),
        "proportions": _t(g[5], 0.0, 1.0),
    }

    warm, light = _c(g[6], 0.0, 1.0), _c(g[7], 0.14, 0.96)
    skin_rgb = (
        int(max(65, min(248, 72 + 174 * light + 16 * warm))),
        int(max(48, min(224, 52 + 158 * light + 4 * warm))),
        int(max(36, min(206, 42 + 146 * light - 14 * warm))),
    )

    avail_local = set(getattr(anny_model, "local_change_labels", []))
    raw_local = {
        "torso-vshape-incr":          _c(g[8], -0.6, 0.8),
        "torso-muscle-pectoral-incr": _c(g[9], -0.5, 0.9),
        "measure-waist-circ-incr":    _c(g[10], -0.6, 0.8),
        "measure-hips-circ-incr":     _c(g[11], -0.6, 0.8),
        "measure-shoulder-dist-incr": _c(g[12], -0.6, 0.8),
        "measure-bust-circ-incr":     _c(g[13], -0.5, 0.8),
        "stomach-tone-incr":          _c(g[14], -0.5, 0.8),
        "stomach-pregnant-incr":      _c(g[15], 0.0, 1.0),
        "head-scale-horiz-incr":      _c(g[16], -0.5, 0.5),
        "chin-width-incr":            _c(g[17], -0.5, 0.5),
        "chin-prominent-incr":        _c(g[18], -0.5, 0.5),
        "nose-scale-depth-incr":      _c(g[19], -0.5, 0.6),
        "nose-width1-incr":           _c(g[20], -0.5, 0.5),
        "mouth-upperlip-volume-incr": _c(g[21], -0.4, 0.6),
        "mouth-lowerlip-volume-incr": _c(g[21], -0.4, 0.6),
        "l-eye-scale-incr":           _c(g[22], -0.4, 0.5),
        "r-eye-scale-incr":           _c(g[22], -0.4, 0.5),
        "eyebrows-angle-up":          _c(g[23], -0.5, 0.5),
    }
    local_kw = {k: torch.tensor([v], dtype=torch.float32, device=dev) for k, v in raw_local.items() if k in avail_local}

    avail_fa = set(getattr(anny_model, "facial_action_labels", []))
    raw_fa = {
        "mouthSmileLeft": _c(g[24], 0.0, 1.0), "mouthSmileRight": _c(g[24], 0.0, 1.0),
        "mouthFrownLeft": _c(g[25], 0.0, 1.0), "mouthFrownRight": _c(g[25], 0.0, 1.0),
        "jawOpen":        _c(g[26], 0.0, 0.9),
        "browDownLeft":   _c(g[27], 0.0, 1.0), "browDownRight":   _c(g[27], 0.0, 1.0),
        "browInnerUp":    _c(g[28], 0.0, 1.0),
        "eyeWideLeft":    _c(g[29], 0.0, 1.0), "eyeWideRight":    _c(g[29], 0.0, 1.0),
        "eyeSquintLeft":  _c(g[30], 0.0, 1.0), "eyeSquintRight":  _c(g[30], 0.0, 1.0),
        "cheekPuff":      _c(g[31], 0.0, 0.8),
    }
    fa_kw = {k: torch.tensor([v], dtype=torch.float32, device=dev) for k, v in raw_fa.items() if k in avail_fa}

    pose_kw = {
        "spine01":      _rot4(_c(g[32], -0.45, 0.75), _c(g[33], -0.45, 0.45), 0.0, dev),
        "spine04":      _rot4(_c(g[34], -0.40, 0.65), _c(g[35], -0.45, 0.45), 0.0, dev),
        "neck01":       _rot4(_c(g[36], -0.45, 0.45), 0.0, 0.0, dev),
        "head":         _rot4(_c(g[37], -0.50, 0.50), _c(g[38], -0.65, 0.65), _c(g[39], -0.45, 0.45), dev),
        "clavicle.L":   _rot4(0.0, 0.0, _c(g[40], -0.25, 0.35), dev),
        "upperarm01.L": _rot4(_c(g[41], -0.8, 1.6), _c(g[42], -0.9, 0.9), _c(g[43], -0.95, 1.65), dev),
        "lowerarm01.L": _rot4(_c(g[44], -0.15, 2.2), _c(g[45], -0.8, 0.8), _c(g[46], -0.9, 1.2), dev),
        "wrist.L":      _rot4(_c(g[47], -0.6, 0.6), 0.0, 0.0, dev),
        "clavicle.R":   _rot4(0.0, 0.0, _c(g[48], -0.35, 0.25), dev),
        "upperarm01.R": _rot4(_c(g[49], -0.8, 1.6), _c(g[50], -0.9, 0.9), _c(g[51], -1.65, 0.95), dev),
        "lowerarm01.R": _rot4(_c(g[52], -0.15, 2.2), _c(g[53], -0.8, 0.8), _c(g[54], -1.2, 0.9), dev),
        "wrist.R":      _rot4(_c(g[55], -0.6, 0.6), 0.0, 0.0, dev),
        "upperleg01.L": _rot4(_c(g[56], -1.2, 0.8), _c(g[57], -0.45, 0.45), _c(g[58], -0.45, 0.35), dev),
        "lowerleg01.L": _rot4(_c(g[59], 0.0, 1.75), 0.0, 0.0, dev),
        "upperleg01.R": _rot4(_c(g[60], -1.2, 0.8), _c(g[61], -0.45, 0.45), _c(g[62], -0.35, 0.45), dev),
        "lowerleg01.R": _rot4(_c(g[63], 0.0, 1.75), 0.0, 0.0, dev),
    }

    with torch.no_grad():
        out = anny_model(
            pose_parameters=pose_kw,
            phenotype_kwargs=pheno,
            local_changes_kwargs=local_kw,
            facial_actions=fa_kw,
            pose_parameterization="local-bone",
        )
    body_v = out["vertices"][0].detach().cpu().numpy().astype(np.float32)
    rest_v = out["rest_vertices"][0].detach().cpu().numpy().astype(np.float32)
    rest_b = out["rest_bone_heads"][0].detach().cpu().numpy().astype(np.float32)
    bone_poses = out["bone_poses"][0].detach().cpu().numpy().astype(np.float32)
    body_f = anny_model.faces.detach().cpu().numpy().astype(np.int32)
    vnorms = _compute_vertex_normals(body_v, body_f)

    # Primary bone name per vertex (pose-invariant!)
    w = anny_model.vertex_bone_weights.detach().cpu().numpy()
    b_idx = anny_model.vertex_bone_indices.detach().cpu().numpy()
    primary_b = b_idx[np.arange(len(w)), w.argmax(axis=1)]
    blabels = anny_model.bone_labels
    rb_head = rest_b[blabels.index("head")]
    rb_neck = rest_b[blabels.index("neck01")]
    rb_pelvis = rest_b[blabels.index("spine05")]
    rb_knee = rest_b[blabels.index("lowerleg01.L")]
    rb_foot = rest_b[blabels.index("foot.L")]
    rb_uarm_l = rest_b[blabels.index("upperarm01.L")]
    rb_larm_l = rest_b[blabels.index("lowerarm01.L")]

    def _bone_set_mask(prefixes: Tuple[str, ...]) -> np.ndarray:
        ids = {i for i, nm in enumerate(blabels) if any(nm.startswith(p) for p in prefixes)}
        return np.isin(primary_b, list(ids))

    # Decode wardrobe & hair parameters [64..87]
    hair_len = _c(g[64], 0.0, 1.0)
    hair_vol = _c(g[65], 0.15, 1.0)
    sleeve_len = _c(g[66], 0.0, 1.0)
    is_skirt = g[67] >= 0.45
    bot_len = _c(g[68], 0.1, 1.0)
    skirt_flare = _c(g[69], 0.05, 1.0)
    is_dress = g[70] >= 0.50
    has_shoes = g[71] >= 0.35

    hair_rgb = _rgb(g[72], g[73], g[74])
    top_rgb = _rgb(g[75], g[76], g[77])
    collar_v = _c(g[78], 0.0, 1.0)
    cloth_on = g[79] >= 0.25
    bot_rgb = top_rgb if (is_dress and is_skirt) else _rgb(g[80], g[81], g[82])
    shoe_rgb = _rgb(g[83], g[84], g[85])
    pleat_amp = _c(g[86], 0.0, 1.0)

    # Assemble multi-part mesh (body + hair + top + skirt/pants + shoes)
    all_v = [body_v]
    all_f = [body_f]
    all_fc = [np.tile(np.array(skin_rgb, dtype=np.uint8), (len(body_f), 1))]
    v_off = len(body_v)

    def _append_part(pv: np.ndarray, pf: np.ndarray, col: Tuple[int, int, int]):
        nonlocal v_off
        if len(pv) == 0 or len(pf) == 0:
            return
        all_v.append(pv)
        all_f.append(pf + v_off)
        all_fc.append(np.tile(np.array(col, dtype=np.uint8), (len(pf), 1)))
        v_off += len(pv)

    # 1. 3D Hair Cap + Flowing Hair Curtain
    m_head = _bone_set_mask(("head",))
    # Scalp cap: top of skull + back of head (never cover face eyes/nose/mouth at front -Y!)
    scalp_mask = m_head & (
        (rest_v[:, 2] > rb_head[2] + 0.055)
        | ((rest_v[:, 1] > rb_head[1] + 0.012) & (rest_v[:, 2] > rb_head[2] - 0.035))
        | ((np.abs(rest_v[:, 0]) > 0.058) & (rest_v[:, 1] > rb_head[1] - 0.025) & (rest_v[:, 2] > rb_head[2] + 0.010))
    )
    hv_cap, hf_cap = _extract_shell(body_v, vnorms, body_f, scalp_mask, offset=0.016 + 0.012 * hair_vol)
    _append_part(hv_cap, hf_cap, hair_rgb)
    hv_flow, hf_flow = _build_flowing_back_hair(bone_poses, blabels, hair_len, hair_vol)
    _append_part(hv_flow, hf_flow, hair_rgb)

    if cloth_on:
        # 2. 3D Top (T-shirt / Sleeveless / Long-sleeve / Dress bodice)
        m_torso = _bone_set_mask(("spine", "clavicle", "shoulder", "breast", "pelvis"))
        neck_cut_z = rb_neck[2] - 0.018 - 0.045 * collar_v * (rest_v[:, 1] < 0.0).astype(np.float32)
        waist_cut_z = rb_pelvis[2] - 0.035
        top_mask = m_torso & (rest_v[:, 2] >= waist_cut_z) & (rest_v[:, 2] <= neck_cut_z)

        if sleeve_len > 0.18:
            m_uarm = _bone_set_mask(("upperarm",))
            arm_span = abs(rb_larm_l[0] - rb_uarm_l[0]) + 1e-4
            if sleeve_len < 0.65:
                # Short sleeve along upperarm
                cut_x = abs(rb_uarm_l[0]) + arm_span * (0.25 + 0.70 * ((sleeve_len - 0.18) / 0.47))
                top_mask = top_mask | (m_uarm & (np.abs(rest_v[:, 0]) <= cut_x))
            else:
                # Long sleeve down forearms
                m_larm = _bone_set_mask(("lowerarm",))
                top_mask = top_mask | m_uarm | m_larm

        tv, tf = _extract_shell(body_v, vnorms, body_f, top_mask, offset=0.013)
        _append_part(tv, tf, top_rgb)

        # 3. 3D Skirt / Dress OR Pants / Shorts
        if is_skirt:
            sk_v, sk_f = _build_pleated_skirt_mesh(body_v, rest_v, bone_poses, blabels, bot_len, skirt_flare, pleat_amp)
            _append_part(sk_v, sk_f, bot_rgb)
            # Also add subtle matching inner shorts under mini-skirts for clean aesthetics
            m_hip = _bone_set_mask(("pelvis", "spine05", "upperleg")) & (rest_v[:, 2] <= rb_pelvis[2] + 0.07) & (rest_v[:, 2] >= rb_pelvis[2] - 0.16)
            iv, inf = _extract_shell(body_v, vnorms, body_f, m_hip, offset=0.010)
            _append_part(iv, inf, bot_rgb)
        else:
            m_legs = _bone_set_mask(("pelvis", "spine05", "upperleg", "lowerleg"))
            z_top_p = rb_pelvis[2] + 0.08
            z_bot_p = (rb_knee[2] + 0.12) * (1.0 - bot_len) + (rb_foot[2] + 0.03) * bot_len
            pants_mask = m_legs & (rest_v[:, 2] <= z_top_p) & (rest_v[:, 2] >= z_bot_p)
            pv, pf = _extract_shell(body_v, vnorms, body_f, pants_mask, offset=0.015)
            _append_part(pv, pf, bot_rgb)

        # 4. 3D Shoes
        if has_shoes:
            m_feet = _bone_set_mask(("foot", "toe")) | (_bone_set_mask(("lowerleg",)) & (rest_v[:, 2] <= rb_foot[2] + 0.04))
            sh_v, sh_f = _extract_shell(body_v, vnorms, body_f, m_feet, offset=0.011)
            _append_part(sh_v, sh_f, shoe_rgb)

    verts_out = np.vstack(all_v).astype(np.float32)
    faces_out = np.vstack(all_f).astype(np.int32)
    fcols_out = np.vstack(all_fc).astype(np.uint8)
    # Stand feet cleanly on Z = 0
    verts_out[:, 2] -= float(verts_out[:, 2].min())

    palette = {"skin": skin_rgb, "hair": hair_rgb, "top": top_rgb, "bottom": bot_rgb, "shoes": shoe_rgb}
    return verts_out, faces_out, fcols_out, palette


def export_clothed_human_mesh(
    verts: np.ndarray, faces: np.ndarray, face_colors: np.ndarray, out_glb: Path, out_obj: Path
) -> Tuple[Optional[str], Optional[str]]:
    out_glb.parent.mkdir(parents=True, exist_ok=True)
    obj_lines = [f"# Generated by 100% From-Scratch Clothed HumanDiT3D ({len(verts)} verts, {len(faces)} faces)\n"]
    for v in verts:
        obj_lines.append(f"v {v[0]:.5f} {v[1]:.5f} {v[2]:.5f}\n")
    for f in faces:
        obj_lines.append(f"f {int(f[0])+1} {int(f[1])+1} {int(f[2])+1}\n")
    out_obj.write_text("".join(obj_lines), encoding="utf-8")

    glb_str = None
    try:
        import trimesh
        fc_rgba = np.concatenate([face_colors, np.full((len(face_colors), 1), 255, dtype=np.uint8)], axis=1)
        mesh = trimesh.Trimesh(vertices=verts, faces=faces, face_colors=fc_rgba, process=False)
        mesh.export(str(out_glb))
        glb_str = str(out_glb)
    except Exception:
        pass
    return glb_str, str(out_obj)


# =============================================================================
# 2. RICH CLOTHED + HAIRED 3D HUMAN DATASET GENERATOR (36,000+ BILINGUAL SAMPLES!)
# =============================================================================
POSE_LIBRARY = [
    ("自然优雅站立", "standing naturally", {43: -0.62, 51: 0.62, 44: 0.14, 52: 0.14}),
    ("T字标准站姿", "standing in a T-pose", {43: 0.18, 51: -0.18, 44: 0.05, 52: 0.05}),
    ("举起右手热情挥手打招呼", "waving the right hand hello", {43: -0.60, 44: 0.15, 49: 0.45, 51: -1.15, 52: 1.05, 38: -0.12}),
    ("举起左手挥手致意", "waving the left hand hello", {51: 0.60, 52: 0.15, 41: 0.45, 43: 1.15, 44: 1.05, 38: 0.12}),
    ("高举双臂欢呼庆祝", "raising both arms high in celebration", {41: 0.35, 43: 1.35, 44: 0.25, 49: 0.35, 51: -1.35, 52: 0.25, 37: -0.15}),
    ("双手叉腰自信站立", "standing confidently with hands on hips", {43: -0.25, 44: 1.35, 46: -0.45, 51: 0.25, 52: 1.35, 54: 0.45, 58: -0.10, 62: 0.10}),
    ("大步向前走路", "walking forward", {41: 0.48, 43: -0.58, 44: 0.35, 49: -0.35, 51: 0.58, 52: 0.25, 56: -0.45, 59: 0.18, 60: 0.36, 63: 0.32}),
    ("向前奔跑冲刺", "running forward", {32: 0.15, 41: 0.85, 43: -0.52, 44: 1.25, 49: -0.48, 51: 0.52, 52: 1.10, 56: -0.78, 59: 0.52, 60: 0.50, 63: 0.90}),
    ("微微鞠躬礼貌致意", "bowing forward politely", {32: 0.38, 34: 0.24, 36: 0.14, 43: -0.58, 51: 0.58, 44: 0.18, 52: 0.18}),
    ("双手抱胸冷静站立", "standing with arms crossed", {41: 0.65, 43: -0.42, 44: 1.55, 46: -0.50, 49: 0.68, 51: 0.42, 52: 1.55, 54: 0.50}),
    ("双脚微开英雄霸气站姿", "standing in a heroic stance", {34: -0.08, 43: -0.46, 51: 0.46, 44: 0.26, 52: 0.26, 58: -0.16, 62: 0.16}),
]

COLOR_PALETTE = [
    ("红色", "red",       (0.84, 0.18, 0.22)),
    ("粉色", "pink",      (0.92, 0.52, 0.66)),
    ("白色", "white",     (0.92, 0.93, 0.95)),
    ("黑色", "black",     (0.14, 0.15, 0.18)),
    ("蓝色", "blue",      (0.20, 0.44, 0.82)),
    ("天蓝色", "sky blue",(0.42, 0.72, 0.94)),
    ("绿色", "green",     (0.22, 0.62, 0.38)),
    ("黄色", "yellow",    (0.92, 0.78, 0.22)),
    ("紫色", "purple",    (0.56, 0.32, 0.78)),
    ("卡其色", "beige",   (0.78, 0.68, 0.52)),
    ("灰色", "gray",      (0.48, 0.50, 0.54)),
    ("橙色", "orange",    (0.90, 0.46, 0.18)),
]

HAIR_COLORS = [
    ("乌黑", "black",  (0.12, 0.11, 0.12)),
    ("深棕", "brown",  (0.32, 0.20, 0.13)),
    ("金色", "blonde", (0.84, 0.70, 0.36)),
    ("酒红", "red",    (0.58, 0.18, 0.16)),
    ("银白", "silver white", (0.82, 0.84, 0.88)),
    ("浅粉", "pastel pink",  (0.88, 0.56, 0.70)),
]


def synthesize_clothed_human_dataset(n_samples: int, seed: int = 42) -> Tuple[np.ndarray, List[str]]:
    rng = np.random.default_rng(seed)
    genomes = np.zeros((n_samples, GENOME_DIM), dtype=np.float32)
    texts: List[str] = []

    for i in range(n_samples):
        g = np.zeros(GENOME_DIM, dtype=np.float32)

        # 1. Gender
        gen_cat = int(rng.choice([0, 1], p=[0.46, 0.54]))
        if gen_cat == 0:
            g[0] = float(rng.uniform(0.0, 0.20))
            gen_zh = rng.choice(["男生", "男性", "男士", "小伙子"])
            gen_en = rng.choice(["man", "young man", "male"])
        else:
            g[0] = float(rng.uniform(0.80, 1.0))
            gen_zh = rng.choice(["女生", "女孩", "女性", "小姐姐"])
            gen_en = rng.choice(["girl", "woman", "female"])

        # 2. Age
        age_cat = int(rng.choice([0, 1, 2, 3], p=[0.10, 0.62, 0.16, 0.12]))
        if age_cat == 0:
            g[1] = float(rng.uniform(0.18, 0.32))
            gen_zh, gen_en = ("小男孩", "little boy") if gen_cat == 0 else ("小女孩", "little girl")
            age_zh, age_en = "可爱的", "cute"
        elif age_cat == 1:
            g[1] = float(rng.uniform(0.45, 0.60))
            age_zh, age_en = rng.choice(["年轻的", ""]), rng.choice(["young", ""])
        elif age_cat == 2:
            g[1] = float(rng.uniform(0.66, 0.78))
            age_zh, age_en = "中年的", "middle-aged"
        else:
            g[1] = float(rng.uniform(0.85, 1.0))
            gen_zh, gen_en = ("老爷爷", "elderly man") if gen_cat == 0 else ("老奶奶", "elderly woman")
            age_zh, age_en = "慈祥的", "elderly"

        # 3. Build
        build_cat = int(rng.choice([0, 1, 2, 3], p=[0.28, 0.34, 0.22, 0.16]))
        if build_cat == 0:
            g[2], g[3] = float(rng.uniform(0.18, 0.42)), float(rng.uniform(0.08, 0.28))
            g[10] = float(rng.uniform(-0.4, -0.15))
            build_zh, build_en = rng.choice(["纤瘦苗条的", "苗条的", ""]), rng.choice(["slim", "slender", ""])
        elif build_cat == 1:
            g[2], g[3] = float(rng.uniform(0.35, 0.56)), float(rng.uniform(0.35, 0.55))
            build_zh, build_en = rng.choice(["身材匀称的", ""]), rng.choice(["average-build", ""])
        elif build_cat == 2:
            g[2], g[3] = float(rng.uniform(0.75, 1.0)), float(rng.uniform(0.38, 0.60))
            g[8], g[9], g[12], g[14] = float(rng.uniform(0.25, 0.65)), float(rng.uniform(0.30, 0.70)), float(rng.uniform(0.20, 0.60)), float(rng.uniform(0.30, 0.70))
            build_zh, build_en = rng.choice(["强壮肌肉的", "健美宽肩的"]), rng.choice(["muscular", "athletic strong"])
        else:
            g[2], g[3] = float(rng.uniform(0.22, 0.48)), float(rng.uniform(0.74, 0.96))
            g[10], g[11] = float(rng.uniform(0.25, 0.65)), float(rng.uniform(0.25, 0.60))
            build_zh, build_en = rng.choice(["微胖圆润的", "丰满的"]), rng.choice(["chubby", "plump"])

        # 4. Height & Skin
        g[4] = float(rng.uniform(0.15, 0.92))
        g[5] = float(rng.uniform(0.35, 0.68))
        h_zh = "高挑" if g[4] > 0.72 else ("娇小" if g[4] < 0.30 else "")
        h_en = "tall" if g[4] > 0.72 else ("petite" if g[4] < 0.30 else "")
        g[6], g[7] = float(rng.uniform(0.32, 0.72)), float(rng.uniform(0.55, 0.90))
        g[16:24] = rng.normal(0.0, 0.14, size=8).clip(-0.4, 0.4)

        # 5. Expression
        exp_cat = int(rng.choice([0, 1, 2, 3], p=[0.42, 0.36, 0.12, 0.10]))
        if exp_cat == 0:
            exp_zh, exp_en = "", ""
        elif exp_cat == 1:
            g[24], g[30] = float(rng.uniform(0.55, 0.95)), float(rng.uniform(0.20, 0.50))
            exp_zh, exp_en = rng.choice(["面带微笑", "开心微笑"]), rng.choice(["smiling warmly", "with a happy smile"])
        elif exp_cat == 2:
            g[24], g[26] = float(rng.uniform(0.75, 1.0)), float(rng.uniform(0.45, 0.75))
            exp_zh, exp_en = "开心大笑", "laughing happily"
        else:
            g[25], g[27] = float(rng.uniform(0.40, 0.80)), float(rng.uniform(0.55, 0.95))
            exp_zh, exp_en = "严肃酷酷的表情", "serious expression"

        # 6. Pose: strong 35% upright natural standing so prompts without pose words ALWAYS stand straight!
        if rng.random() < 0.35:
            p_idx = 0
            mention_pose = rng.random() < 0.45  # Often omit pose words for natural standing!
        else:
            p_idx = int(rng.integers(1, len(POSE_LIBRARY)))
            mention_pose = True
        pose_zh, pose_en, pose_map = POSE_LIBRARY[p_idx]
        for k, val in pose_map.items():
            g[k] = float(val + rng.normal(0.0, 0.03))

        # 7. Hair (style + color)
        hc_zh, hc_en, hc_rgb = HAIR_COLORS[int(rng.integers(0, len(HAIR_COLORS)))]
        if gen_cat == 1:
            hstyle = int(rng.choice([0, 1, 2], p=[0.18, 0.27, 0.55]))
        else:
            hstyle = int(rng.choice([0, 1, 2], p=[0.75, 0.18, 0.07]))
        if hstyle == 0:
            g[64] = float(rng.uniform(0.05, 0.24))
            hs_zh, hs_en = f"{hc_zh}短发", f"short {hc_en} hair"
        elif hstyle == 1:
            g[64] = float(rng.uniform(0.38, 0.58))
            hs_zh, hs_en = f"{hc_zh}齐肩发", f"medium {hc_en} hair"
        else:
            g[64] = float(rng.uniform(0.72, 1.0))
            hs_zh, hs_en = f"{hc_zh}长发", f"long {hc_en} hair"
        g[65] = float(rng.uniform(0.45, 0.90))
        g[72], g[73], g[74] = hc_rgb

        # 8. Clothing & Colors (ALWAYS dressed cleanly!)
        g[79] = 1.0  # cloth_on = True
        g[71] = 1.0  # has_shoes = True
        g[78] = float(rng.uniform(0.25, 0.85))
        tc_zh, tc_en, tc_rgb = COLOR_PALETTE[int(rng.integers(0, len(COLOR_PALETTE)))]
        bc_zh, bc_en, bc_rgb = COLOR_PALETTE[int(rng.integers(0, len(COLOR_PALETTE)))]
        sc_zh, sc_en, sc_rgb = COLOR_PALETTE[int(rng.choice([2, 3, 9, 10]))]  # white/black/beige/gray shoes

        # Female wears skirt/dress ~68% of the time; male wears pants/shorts ~95%
        wear_skirt = (rng.random() < 0.68) if gen_cat == 1 else (rng.random() < 0.05)

        slv = int(rng.choice([0, 1, 2], p=[0.22, 0.44, 0.34]))
        g[66] = float([0.08, 0.42, 0.92][slv])
        slv_zh = ["无袖背心", "短袖T恤", "长袖上衣"][slv]
        slv_en = ["sleeveless top", "t-shirt", "long-sleeve sweater"][slv]

        if wear_skirt:
            g[67] = 1.0  # is_skirt = True
            is_dress = rng.random() < 0.55
            g[70] = 1.0 if is_dress else 0.0
            is_long = rng.random() < 0.52
            g[68] = float(rng.uniform(0.68, 0.96) if is_long else rng.uniform(0.18, 0.42))
            g[69] = float(rng.uniform(0.45, 0.95))  # lovely flare
            g[86] = float(rng.uniform(0.40, 0.95))  # pleats
            if is_dress:
                bc_rgb = tc_rgb
                outfit_zh = f"穿{tc_zh}{'长连衣裙' if is_long else '短连衣裙'}" if rng.random() < 0.65 else f"穿{tc_zh}{'长裙' if is_long else '裙子'}"
                outfit_en = f"wearing a {tc_en} {'long dress' if is_long else 'short dress'}"
            else:
                outfit_zh = f"穿{tc_zh}{slv_zh}和{bc_zh}{'百褶长裙' if is_long else '百褶短裙'}"
                outfit_en = f"wearing a {tc_en} {slv_en} and a {bc_en} {'long skirt' if is_long else 'mini skirt'}"
        else:
            g[67] = 0.0  # pants / shorts
            g[70] = 0.0
            is_long_p = rng.random() < 0.72
            g[68] = float(rng.uniform(0.82, 1.0) if is_long_p else rng.uniform(0.15, 0.35))
            outfit_zh = f"穿{tc_zh}{slv_zh}和{bc_zh}{'长裤' if is_long_p else '短裤'}"
            outfit_en = f"wearing a {tc_en} {slv_en} and {bc_en} {'pants' if is_long_p else 'shorts'}"

        g[75], g[76], g[77] = tc_rgb
        g[80], g[81], g[82] = bc_rgb
        g[83], g[84], g[85] = sc_rgb
        genomes[i] = g

        # 9. Natural bilingual text (including concise everyday phrases like "给我一个穿裙子的女生"!)
        if rng.random() < 0.62:
            if not mention_pose and rng.random() < 0.35:
                # Short natural Chinese style: "一个穿红色裙子的女生" / "穿蓝色T恤和黑色长裤的男生"
                base = f"一个{outfit_zh}的{h_zh}{build_zh}{gen_zh}"
                if rng.random() < 0.5:
                    base += f"，{hs_zh}"
                if exp_zh:
                    base += f"，{exp_zh}"
                texts.append(base)
            else:
                parts = [f"一位{h_zh}{build_zh}{age_zh}{gen_zh}", outfit_zh]
                if rng.random() < 0.7:
                    parts.append(hs_zh)
                if mention_pose:
                    parts.append(f"正在{pose_zh}")
                if exp_zh:
                    parts.append(exp_zh)
                texts.append("，".join(parts))
        else:
            who = " ".join(w for w in [h_en, build_en, age_en, gen_en] if w)
            parts = [f"a {who}", outfit_en]
            if rng.random() < 0.7:
                parts.append(f"with {hs_en}")
            if mention_pose:
                parts.append(pose_en)
            if exp_en:
                parts.append(exp_en)
            texts.append(", ".join(parts))

    return genomes, texts


# =============================================================================
# 3. 100% FROM-SCRATCH HUMAN DIFFUSION TRANSFORMER (HumanDiT3D)
# =============================================================================
class HumanDiT3D(nn.Module):
    def __init__(self, cfg: HumanDiTConfig):
        super().__init__()
        self.cfg = cfg
        self.x_in = nn.Linear(cfg.token_dim, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.num_tokens, cfg.d_model) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.txt_seq_proj = nn.Sequential(nn.Linear(cfg.text_dim, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.txt_pool_proj = nn.Sequential(nn.Linear(cfg.text_dim, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.null_txt_seq = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.null_txt_pool = nn.Parameter(torch.randn(1, cfg.d_model) * 0.02)
        self.blocks = nn.ModuleList([DiT3DTextBlock(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNormNoWeight(cfg.d_model)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_model, 2 * cfg.d_model))
        self.x_out = nn.Linear(cfg.d_model, cfg.token_dim)

        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.x_out.weight)
        nn.init.zeros_(self.x_out.bias)

    def forward(self, z_t, t, txt_seq_raw, txt_pool_raw, txt_mask=None, uncond_mask=None):
        B, L, _ = txt_seq_raw.shape
        txt_seq = self.txt_seq_proj(txt_seq_raw.type_as(z_t))
        txt_pool = self.txt_pool_proj(txt_pool_raw.type_as(z_t))
        if uncond_mask is not None and uncond_mask.any():
            um_p = uncond_mask.view(B, 1)
            um_s = uncond_mask.view(B, 1, 1)
            txt_pool = torch.where(um_p, self.null_txt_pool.expand(B, -1).type_as(txt_pool), txt_pool)
            txt_seq = torch.where(um_s, self.null_txt_seq.expand(B, L, -1).type_as(txt_seq), txt_seq)
            if txt_mask is not None:
                txt_mask = torch.where(um_p, torch.ones_like(txt_mask), txt_mask)

        t_vec = self.t_mlp(sinusoidal_timestep_embedding(t, self.cfg.d_model).type_as(z_t))
        cond = t_vec + txt_pool
        x = self.x_in(z_t) + self.pos_emb
        for blk in self.blocks:
            x = blk(x, cond, txt_seq, txt_mask)
        sh, sc = self.final_adaLN(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + sc) + sh
        return self.x_out(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def sample_ode(self, txt_seq_raw, txt_pool_raw, txt_mask, steps: int = 32, cfg_scale: float = 4.5, seed: Optional[int] = None, return_trajectory_steps: Optional[List[int]] = None):
        B = txt_seq_raw.size(0)
        device = txt_seq_raw.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(int(seed))
        z = torch.randn((B, self.cfg.num_tokens, self.cfg.token_dim), device=device, dtype=txt_seq_raw.dtype, generator=gen)
        all_true = torch.ones((B,), dtype=torch.bool, device=device)

        snaps: Dict[int, torch.Tensor] = {}
        snap_set = set(return_trajectory_steps or [])
        if 0 in snap_set:
            snaps[0] = z.clone()

        dt = 1.0 / max(1, steps)
        for i in range(steps):
            t_val = 1.0 - i * dt
            t_b = torch.full((B,), t_val, device=device, dtype=z.dtype)
            v_cond = self.forward(z, t_b, txt_seq_raw, txt_pool_raw, txt_mask, uncond_mask=None)
            if abs(cfg_scale - 1.0) > 1e-3:
                v_uncond = self.forward(z, t_b, txt_seq_raw, txt_pool_raw, txt_mask, uncond_mask=all_true)
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = v_cond
            z = z + dt * v
            if (i + 1) in snap_set:
                snaps[i + 1] = z.clone()
        return z, snaps


def main():
    p = argparse.ArgumentParser(description="100% From-Scratch Clothed & Haired 3D Human Diffusion Trainer")
    p.add_argument("--preset", choices=list(HUMAN_PRESETS.keys()), default="mid_25m")
    p.add_argument("--save_dir", default="./runs/clothed_human_3d_diffusion")
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--n_samples", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--log_every", type=int, default=200)
    p.add_argument("--save_every", type=int, default=1500)
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args()

    spec = HUMAN_PRESETS["tiny_smoke" if args.smoke_test else args.preset]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True

    n_samples = args.n_samples or spec["n_samples"]
    total_steps = args.steps or spec["steps"]
    bs = args.batch_size or spec["batch_size"]
    log_every = 5 if args.smoke_test else args.log_every

    print(f"👗 正在构建 {n_samples:,} 个穿衣+发型+配色+表情+动作全套 3D 人类中英双语训练集...")
    genomes_np, texts = synthesize_clothed_human_dataset(n_samples, seed=42)
    for k in range(3):
        print(f"   示例 {k+1}: {texts[k]}")

    g_mean = genomes_np.mean(axis=0)
    g_std = np.maximum(genomes_np.std(axis=0), 0.05)
    genomes_norm = ((genomes_np - g_mean) / g_std).reshape(n_samples, 11, 8).astype(np.float32)

    if args.smoke_test:
        text_dim, max_tlen, txt_name = 64, 16, "smoke_dummy"
        seq_cache = torch.randn((n_samples, max_tlen, text_dim), dtype=torch.float16)
        pool_cache = torch.randn((n_samples, text_dim), dtype=torch.float16)
        mask_cache = torch.ones((n_samples, max_tlen), dtype=torch.bool)
    else:
        txt_name = "intfloat/multilingual-e5-small"
        max_tlen = 44
        txt_enc = FrozenTextEncoder(txt_name, device=device, max_len=max_tlen)
        text_dim = txt_enc.dim
        print(f"⚡ 正在预编码 {n_samples:,} 条穿衣人类描述（约 20 秒）...")
        sq_l, pl_l, mk_l = [], [], []
        for s in range(0, n_samples, 256):
            sq, pl, mk = txt_enc.encode_batch(texts[s : s + 256])
            sq_l.append(sq.half().cpu())
            pl_l.append(pl.half().cpu())
            mk_l.append(mk.bool().cpu())
        seq_cache = torch.cat(sq_l, dim=0)
        pool_cache = torch.cat(pl_l, dim=0)
        mask_cache = torch.cat(mk_l, dim=0)
        del txt_enc
        if device.type == "cuda":
            torch.cuda.empty_cache()

    genomes_gpu = torch.from_numpy(genomes_norm).to(device)
    cfg = HumanDiTConfig(
        text_dim=text_dim, max_text_len=max_tlen,
        d_model=spec["d_model"], n_heads=spec["n_heads"], n_layers=spec["n_layers"],
        text_encoder_name=txt_name,
        genome_mean=g_mean.tolist(), genome_std=g_std.tolist(),
    )
    model = HumanDiT3D(cfg).to(device)
    ema_model = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=spec["lr"], weight_decay=0.02, betas=(0.9, 0.95))

    print(f"\n🚀 启动 100% 从零自研『穿衣+发型高精度 3D 人类扩散模型』训练！参数={model.num_parameters()/1e6:.2f}M | 步数={total_steps:,}\n")
    model.train()
    t0 = time.perf_counter()
    ema_decay = 0.995

    for step in range(1, total_steps + 1):
        idx_cpu = torch.randint(0, n_samples, (bs,))
        z0 = genomes_gpu[idx_cpu.to(device)]
        t_seq = seq_cache[idx_cpu].to(device, non_blocking=True)
        t_pool = pool_cache[idx_cpu].to(device, non_blocking=True)
        t_mask = mask_cache[idx_cpu].to(device, non_blocking=True)
        uncond_mask = torch.rand((bs,), device=device) < 0.12

        t = torch.sigmoid(torch.randn((bs,), device=device) * 0.85).clamp(1e-4, 1.0 - 1e-4)
        eps = torch.randn_like(z0)
        t_b = t.view(bs, 1, 1)
        z_t = (1.0 - t_b) * z0 + t_b * eps
        v_target = z0 - eps

        warmup = max(20, int(total_steps * 0.04))
        cur_lr = spec["lr"] * (step / warmup) if step <= warmup else spec["lr"] * (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, total_steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            v_pred = model(z_t, t, t_seq, t_pool, t_mask, uncond_mask=uncond_mask)
            loss = F.mse_loss(v_pred.float(), v_target.float())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
        opt.step()

        with torch.no_grad():
            for pe, pc in zip(ema_model.parameters(), model.parameters()):
                pe.mul_(ema_decay).add_(pc, alpha=1.0 - ema_decay)

        if step == 1 or step % log_every == 0 or step == total_steps:
            dt = time.perf_counter() - t0
            eta = (total_steps - step) * (dt / step) / 60.0
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(f"[ClothedHumanDiT {step:4d}/{total_steps}] flow_loss={loss.item():.4f} | lr={cur_lr:.2e} | gnorm={gnorm:.2f} | PeakVRAM={vram:.1f}GB | ETA≈{eta:.1f}min")

        if step % args.save_every == 0 and step < total_steps:
            torch.save({"config": asdict(cfg), "model": model.state_dict(), "ema_model": ema_model.state_dict(), "step": step}, save_dir / "human_dit_latest.pt")

    final_p = save_dir / "human_dit_final.pt"
    torch.save({"config": asdict(cfg), "model": model.state_dict(), "ema_model": ema_model.state_dict(), "step": total_steps}, final_p)
    print(f"\n🎉 穿衣+发型 3D 人类扩散模型训练完成！权重保存在: {final_p}")

    if args.smoke_test:
        import anny
        anny_m = anny.Anny(local_changes="default", facial_actions="all")
        # Test a girl wearing a red pleated dress + long black hair!
        g_test = genomes_np[0].copy()
        g_test[0] = 0.95; g_test[64] = 0.90; g_test[67] = 1.0; g_test[68] = 0.78; g_test[70] = 1.0; g_test[79] = 1.0; g_test[75:78] = [0.85, 0.18, 0.22]
        verts, faces, fcols, pal = genome_to_clothed_human(g_test, anny_m)
        glb_p, obj_p = export_clothed_human_mesh(verts, faces, fcols, save_dir / "smoke_dressed.glb", save_dir / "smoke_dressed.obj")
        print(f"✅ CLOTHED HUMAN 3D SMOKE TEST PASSED! verts={len(verts)}, faces={len(faces)}, palette={pal}, glb={glb_p}")


if __name__ == "__main__":
    main()
