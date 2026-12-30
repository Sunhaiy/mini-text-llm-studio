"""
100% From-Scratch Colored Image-to-3D Latent Diffusion Trainer (`train_img_to_3d_diffusion.py`)
Mini Hunyuan3D-2 / TRELLIS Architecture Trained FROM SCRATCH on REAL Clothed Rigged 3D Characters!

Dataset (100% Verified Public Hugging Face, gated=False):
  - 3D Meshes  : `Linzhan/Objaverse-XL-Rigged-Animated` (7,355 real rigged clothed 3D characters .glb with 1024px PBR textures!)
  - 2D Renders : `Linzhan/Objaverse-XL-Rigged-Animated-Renders` (matched multi-view .mp4 renders -> crisp 224x224 frames!)

Architecture:
  - Vision Eye : Frozen `facebook/dinov2-base` (extracts 257 local visual patch tokens [257 x 768] — exact eye used by Hunyuan3D/TRELLIS!)
  - Stage 1 (100% From Scratch): `ColoredShape3DVAE`
      * Upgraded 64x64x64 4-channel volume [Occupancy + True Surface RGB] <-> 8x8x8x16 = 512 Colored 3D Latent Tokens!
      * Weighted BCE + Soft Dice (crisp geometry) + Surface-Masked L1 Color Loss (true hair/clothes/skin colors!)
  - Stage 2 (100% From Scratch): `ImageDiT3DFlow`
      * Bidirectional 3D Self-Attention (512 3D tokens) + DINOv2 Image Cross-Attention (257 image patches) + SwiGLU + AdaLN-Zero
      * Rectified Flow Matching + Logit-Normal timesteps + CFG + EMA
"""
from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import math
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from train_3d_diffusion import (
    ResBlock3D,
    RMSNormNoWeight,
    sinusoidal_timestep_embedding,
    laplacian_smooth_mesh,
)
from train_text_to_3d_diffusion import DiT3DTextBlock


IMG3D_PRESETS = {
    "tiny_smoke": dict(d_model=128, n_heads=4, n_layers=2, vae_steps=6, dit_steps=6, vae_bs=4, dit_bs=8, vae_lr=1e-3, dit_lr=5e-4),
    "mid_65m":    dict(d_model=512, n_heads=8, n_layers=12, vae_steps=2000, dit_steps=6000, vae_bs=24, dit_bs=48, vae_lr=5e-4, dit_lr=3e-4),
    "large_150m": dict(d_model=768, n_heads=12, n_layers=16, vae_steps=2600, dit_steps=9000, vae_bs=24, dit_bs=48, vae_lr=4e-4, dit_lr=2.5e-4),
}


@dataclass
class ImgDiT3DConfig:
    grid_res: int = 64
    latent_res: int = 8       # 8x8x8 = 512 Colored 3D Latent Tokens!
    latent_ch: int = 16
    img_dim: int = 768        # facebook/dinov2-base
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 12
    latent_scale: float = 1.0
    vision_encoder_name: str = "facebook/dinov2-base"

    @property
    def num_tokens(self) -> int:
        return self.latent_res ** 3


# =============================================================================
# 1. GPU COLORED 3D POINT CLOUD -> SMOOTH 64x64x64 [OCCUPANCY + RGB] VOLUME
# =============================================================================
class ColoredPointCloudToVolume64(nn.Module):
    """Ultra-fast GPU rasterizer: [B, N, 3] xyz + [B, N, 3] rgb in [0,1] -> [B, 4, 64, 64, 64] (occ + smooth RGB)."""

    def __init__(self, res: int = 64, sigma: float = 1.05):
        super().__init__()
        self.res = res
        coords = torch.arange(-2, 3, dtype=torch.float32)
        g1 = torch.exp(-(coords ** 2) / (2.0 * sigma * sigma))
        g1 = g1 / g1.sum()
        g3 = g1[:, None, None] * g1[None, :, None] * g1[None, None, :]
        g3_occ = g3 / g3.max()
        self.register_buffer("k_occ", g3_occ.view(1, 1, 5, 5, 5))
        self.register_buffer("k_rgb", g3.view(1, 1, 5, 5, 5).repeat(3, 1, 1, 1, 1))

    @torch.no_grad()
    def forward(self, pts: torch.Tensor, rgb: torch.Tensor, augment: bool = False) -> torch.Tensor:
        """
        pts: [B, N, 3] (glTF Y-up -> auto-converted to Z-up!)
        rgb: [B, N, 3] in [0, 1]
        Returns: [B, 4, R, R, R] -> ch0 = occupancy [0,1], ch1..3 = RGB [0,1]
        """
        B, N, _ = pts.shape
        R = self.res
        p = pts.float()
        c = rgb.float().clamp(0.0, 1.0)

        pmin = p.amin(dim=1, keepdim=True)
        pmax = p.amax(dim=1, keepdim=True)
        ctr = (pmin + pmax) * 0.5
        span = (pmax - pmin).amax(dim=-1, keepdim=True).clamp(min=1e-4)
        p = (p - ctr) / (span * 0.5) * 0.84

        # glTF Y-up -> standard Z-up (x, -z, y)
        p = torch.stack([p[..., 0], -p[..., 2], p[..., 1]], dim=-1)

        if augment:
            sc = torch.empty((B, 1, 1), device=p.device).uniform_(0.95, 1.03)
            p = p * sc

        idx = ((p + 1.0) * 0.5 * (R - 1)).round().long().clamp(1, R - 2)
        flat = idx[..., 0] * (R * R) + idx[..., 1] * R + idx[..., 2]  # [B, N]

        V = R * R * R
        cnt = torch.zeros((B, V), device=p.device, dtype=torch.float32)
        cnt.scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float32))
        occ_raw = (cnt > 0).float().view(B, 1, R, R, R)

        # Accumulate mean surface RGB per occupied voxel
        rgb_sum = torch.zeros((B, 3, V), device=p.device, dtype=torch.float32)
        for ch in range(3):
            rgb_sum[:, ch, :].scatter_add_(1, flat, c[..., ch])
        rgb_raw = (rgb_sum / cnt.unsqueeze(1).clamp(min=1.0)).view(B, 3, R, R, R) * occ_raw

        # Smooth occupancy + normalized Gaussian color diffusion around the shell
        occ_s = torch.tanh(F.conv3d(occ_raw, self.k_occ, padding=2) * 1.45).clamp(0.0, 1.0)
        w_den = F.conv3d(occ_raw, self.k_rgb[:1], padding=2).clamp(min=1e-4)
        rgb_num = F.conv3d(rgb_raw, self.k_rgb, padding=2, groups=3)
        rgb_s = (rgb_num / w_den).clamp(0.0, 1.0) * (occ_s > 0.05).float()
        return torch.cat([occ_s, rgb_s], dim=1)  # [B, 4, R, R, R]


# =============================================================================
# 2. STAGE 1: 100% FROM-SCRATCH COLORED 64^3 3D SHAPE+COLOR VAE
# =============================================================================
class ColoredShape3DVAE(nn.Module):
    """Compresses 4x64x64x64 (Geometry + RGB) <-> 16x8x8x8 = 512 Colored 3D Latent Tokens."""

    def __init__(self, latent_ch: int = 16):
        super().__init__()
        self.latent_ch = latent_ch
        # 64 -> 32 -> 16 -> 8
        self.enc = nn.Sequential(
            nn.Conv3d(4, 32, 3, stride=2, padding=1),
            ResBlock3D(32),
            nn.Conv3d(32, 64, 3, stride=2, padding=1),
            ResBlock3D(64),
            nn.Conv3d(64, 128, 3, stride=2, padding=1),
            ResBlock3D(128),
            ResBlock3D(128),
            nn.GroupNorm(8, 128),
            nn.SiLU(),
            nn.Conv3d(128, latent_ch * 2, 1),
        )
        # 8 -> 16 -> 32 -> 64 (trilinear upsample + conv avoids checkerboard!)
        self.dec_in = nn.Sequential(
            nn.Conv3d(latent_ch, 128, 3, padding=1),
            ResBlock3D(128),
            ResBlock3D(128),
        )
        self.up1 = nn.Sequential(nn.Conv3d(128, 64, 3, padding=1), ResBlock3D(64))
        self.up2 = nn.Sequential(nn.Conv3d(64, 32, 3, padding=1), ResBlock3D(32))
        self.up3 = nn.Sequential(
            nn.Conv3d(32, 24, 3, padding=1),
            ResBlock3D(24),
            nn.GroupNorm(8, 24),
            nn.SiLU(),
            nn.Conv3d(24, 4, 3, padding=1),  # ch0=occ logits, ch1..3=RGB logits
        )

    def encode(self, vol4: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = self.enc(vol4).chunk(2, dim=1)
        return mu, logvar.clamp(-10.0, 4.0)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return mu
        return mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        h = self.dec_in(z)
        h = self.up1(F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False))
        h = self.up2(F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False))
        return self.up3(F.interpolate(h, scale_factor=2, mode="trilinear", align_corners=False))

    def forward(self, vol4: torch.Tensor):
        mu, logvar = self.encode(vol4)
        z = self.reparameterize(mu, logvar)
        return self.decode(z), mu, logvar

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())


def colored_vae_loss(out_logits: torch.Tensor, target4: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor, kl_w: float = 1e-4):
    occ_logits = out_logits[:, 0:1].float()
    rgb_pred = torch.sigmoid(out_logits[:, 1:4].float())
    occ_tgt = target4[:, 0:1].float()
    rgb_tgt = target4[:, 1:4].float()

    # 1. Surface Geometry Loss (Weighted BCE + Soft Dice)
    bce = F.binary_cross_entropy_with_logits(occ_logits, occ_tgt, reduction="none")
    w = 1.0 + 4.0 * (occ_tgt > 0.25).float()
    bce_loss = (bce * w).mean()

    probs = torch.sigmoid(occ_logits)
    inter = (probs * occ_tgt).sum(dim=(1, 2, 3, 4))
    denom = probs.sum(dim=(1, 2, 3, 4)) + occ_tgt.sum(dim=(1, 2, 3, 4)) + 1e-5
    dice_loss = (1.0 - (2.0 * inter + 1e-5) / denom).mean()

    # 2. Surface-Masked RGB Color Loss (only supervise color on/near the actual 3D character surface!)
    surf_mask = (occ_tgt > 0.15).float()
    rgb_l1 = (torch.abs(rgb_pred - rgb_tgt) * surf_mask).sum() / (surf_mask.sum() * 3.0 + 1e-5)

    # 3. KL regularization
    kl_loss = -0.5 * torch.mean(1.0 + logvar.float() - mu.float().pow(2) - logvar.float().exp())
    total = bce_loss + 0.85 * dice_loss + 1.5 * rgb_l1 + kl_w * kl_loss
    return total, (1.0 - dice_loss.item()), rgb_l1.item()


# =============================================================================
# 3. STAGE 2: 100% FROM-SCRATCH IMAGE-TO-3D DiT FLOW MATCHING
# =============================================================================
class ImageDiT3DFlow(nn.Module):
    """512 Colored 3D Latent Tokens attending to 257 DINOv2 Image Patch Tokens via Cross-Attention!"""

    def __init__(self, cfg: ImgDiT3DConfig):
        super().__init__()
        self.cfg = cfg
        self.x_in = nn.Linear(cfg.latent_ch, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.num_tokens, cfg.d_model) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(cfg.d_model, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))

        self.img_seq_proj = nn.Sequential(nn.Linear(cfg.img_dim, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.img_pool_proj = nn.Sequential(nn.Linear(cfg.img_dim, cfg.d_model), nn.SiLU(), nn.Linear(cfg.d_model, cfg.d_model))
        self.null_img_seq = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.null_img_pool = nn.Parameter(torch.randn(1, cfg.d_model) * 0.02)

        self.blocks = nn.ModuleList([DiT3DTextBlock(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNormNoWeight(cfg.d_model)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_model, 2 * cfg.d_model))
        self.x_out = nn.Linear(cfg.d_model, cfg.latent_ch)

        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.x_out.weight)
        nn.init.zeros_(self.x_out.bias)

    def forward(self, z_t, t, img_seq_raw, img_pool_raw, uncond_mask=None):
        B, L, _ = img_seq_raw.shape
        iseq = self.img_seq_proj(img_seq_raw.type_as(z_t))
        ipool = self.img_pool_proj(img_pool_raw.type_as(z_t))

        if uncond_mask is not None and uncond_mask.any():
            um_p = uncond_mask.view(B, 1)
            um_s = uncond_mask.view(B, 1, 1)
            ipool = torch.where(um_p, self.null_img_pool.expand(B, -1).type_as(ipool), ipool)
            iseq = torch.where(um_s, self.null_img_seq.expand(B, L, -1).type_as(iseq), iseq)

        t_vec = self.t_mlp(sinusoidal_timestep_embedding(t, self.cfg.d_model).type_as(z_t))
        cond = t_vec + ipool
        x = self.x_in(z_t) + self.pos_emb
        for blk in self.blocks:
            x = blk(x, cond, iseq, txt_mask=None)
        sh, sc = self.final_adaLN(cond).unsqueeze(1).chunk(2, dim=-1)
        x = self.final_norm(x) * (1.0 + sc) + sh
        return self.x_out(x)

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def sample_ode_image(self, img_seq_raw, img_pool_raw, steps: int = 36, cfg_scale: float = 5.0, seed: Optional[int] = None, return_trajectory_steps: Optional[List[int]] = None):
        B = img_seq_raw.size(0)
        device = img_seq_raw.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(int(seed))
        z = torch.randn((B, self.cfg.num_tokens, self.cfg.latent_ch), device=device, dtype=img_seq_raw.dtype, generator=gen)
        all_true = torch.ones((B,), dtype=torch.bool, device=device)

        snaps: Dict[int, torch.Tensor] = {}
        snap_set = set(return_trajectory_steps or [])
        if 0 in snap_set:
            snaps[0] = z.clone()

        dt = 1.0 / max(1, steps)
        for i in range(steps):
            t_val = 1.0 - i * dt
            t_b = torch.full((B,), t_val, device=device, dtype=z.dtype)
            v_cond = self.forward(z, t_b, img_seq_raw, img_pool_raw, uncond_mask=None)
            if abs(cfg_scale - 1.0) > 1e-3:
                v_uncond = self.forward(z, t_b, img_seq_raw, img_pool_raw, uncond_mask=all_true)
                v = v_uncond + cfg_scale * (v_cond - v_uncond)
            else:
                v = v_cond
            z = z + dt * v
            if (i + 1) in snap_set:
                snaps[i + 1] = z.clone()
        return z, snaps


# =============================================================================
# 4. COLORED MARCHING CUBES EXTRACTION + DINOv2 FROZEN EYE
# =============================================================================
def colored_volume_to_mesh(vol4: np.ndarray, level: float = 0.46, smooth_iters: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract smooth watertight 3D mesh + REAL RGB FACE COLORS from decoded [4, 64, 64, 64] volume!
    Returns: (verts [V,3], faces [F,3], face_colors [F,3] uint8)
    """
    from skimage.measure import marching_cubes

    occ = np.asarray(vol4[0], dtype=np.float32)
    rgb = np.asarray(vol4[1:4], dtype=np.float32)  # [3, R, R, R] in [0, 1]
    R = occ.shape[0]
    padded = np.pad(occ, 1, mode="constant", constant_values=0.0)
    vmin, vmax = float(padded.min()), float(padded.max())
    iso = level if vmax > level else max(vmin + 0.05, vmax * 0.65)
    if vmax - vmin < 1e-4:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.int32), np.zeros((0, 3), np.uint8)

    verts_vox, faces, _, _ = marching_cubes(padded, level=iso)
    # Sample decoded RGB volume at exact Marching Cubes vertex coordinates!
    vc_idx = np.clip(np.round(verts_vox - 1.0).astype(np.int32), 0, R - 1)
    v_rgb = rgb[:, vc_idx[:, 0], vc_idx[:, 1], vc_idx[:, 2]].T  # [V, 3] in [0,1]
    f_rgb = np.clip(v_rgb[faces].mean(axis=1) * 255.0, 15, 250).astype(np.uint8)

    verts = (verts_vox - 1.0) / max(1, R - 1) * 2.0 - 1.0
    if smooth_iters > 0:
        verts = laplacian_smooth_mesh(verts, faces, iterations=smooth_iters, lam=0.40)
    return verts.astype(np.float32), faces.astype(np.int32), f_rgb


class FrozenDINOv2Eye:
    """Frozen facebook/dinov2-base extracting 257 crisp visual patch tokens [B, 257, 768]."""

    def __init__(self, model_name: str = "facebook/dinov2-base", device: torch.device = torch.device("cpu")):
        from transformers import AutoImageProcessor, AutoModel

        self.model_name = model_name
        self.device = device
        print(f"👁️ 加载视觉编码器 {model_name} (仅作2D看图特征提取，3D大脑 100% 从零训!)...")
        self.proc = AutoImageProcessor.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode_images(self, pil_imgs: List[Image.Image]) -> Tuple[torch.Tensor, torch.Tensor]:
        inp = self.proc(images=[im.convert("RGB") for im in pil_imgs], return_tensors="pt").to(self.device)
        out = self.model(**inp).last_hidden_state.float()  # [B, 257, 768]
        seq = F.normalize(out, p=2, dim=-1)
        pool = F.normalize(out[:, 0, :], p=2, dim=-1)
        return seq, pool


# =============================================================================
# 5. PARALLEL DOWNLOADER FOR Linzhan/Objaverse-XL-Rigged-Animated (+ RENDERS!)
# =============================================================================
def _sample_glb_xyz_rgb(glb_path: Path, n_pts: int = 4096) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    import trimesh

    sc = trimesh.load(str(glb_path))
    geoms = []
    items = list(sc.geometry.items()) if isinstance(sc, trimesh.Scene) else [("m", sc)]
    for name, g in items:
        if not isinstance(g, trimesh.Trimesh) or len(g.faces) == 0 or len(g.vertices) == 0:
            continue
        g_copy = g.copy()
        if isinstance(sc, trimesh.Scene):
            nodes = sc.graph.geometry_nodes.get(name, [])
            if nodes:
                try:
                    mat, _ = sc.graph.get(nodes[0])
                    g_copy.apply_transform(mat)
                except Exception:
                    pass
        # Extract true PBR texture RGB per vertex without crashing on PBRMaterial!
        vc = None
        mat_obj = getattr(g_copy.visual, "material", None)
        tex = getattr(mat_obj, "baseColorTexture", None)
        uv = getattr(g_copy.visual, "uv", None)
        if tex is not None and uv is not None and len(uv) == len(g_copy.vertices):
            try:
                arr = np.asarray(tex.convert("RGB"), dtype=np.uint8)
                H, W, _ = arr.shape
                u = np.clip((uv[:, 0] % 1.0) * (W - 1), 0, W - 1).astype(np.int32)
                v = np.clip((1.0 - (uv[:, 1] % 1.0)) * (H - 1), 0, H - 1).astype(np.int32)
                vc = arr[v, u]
            except Exception:
                vc = None
        if vc is None:
            bcf = getattr(mat_obj, "baseColorFactor", None)
            if bcf is not None and len(bcf) >= 3:
                c3 = np.clip(np.asarray(bcf[:3], dtype=np.float32) * (255.0 if max(bcf[:3]) <= 1.0 else 1.0), 0, 255).astype(np.uint8)
                vc = np.tile(c3, (len(g_copy.vertices), 1))
            else:
                try:
                    vis = g_copy.visual.to_color()
                    vc = np.asarray(vis.vertex_colors, dtype=np.uint8)[:, :3]
                except Exception:
                    vc = np.full((len(g_copy.vertices), 3), 185, dtype=np.uint8)
        g_copy.visual = trimesh.visual.ColorVisuals(g_copy, vertex_colors=vc)
        geoms.append(g_copy)

    if not geoms:
        return None
    merged = trimesh.util.concatenate(geoms)
    if len(merged.faces) == 0:
        return None
    pts, fidx = trimesh.sample.sample_surface(merged, n_pts)
    if not np.isfinite(pts).all():
        return None
    vcols = np.asarray(merged.visual.vertex_colors, dtype=np.float32)[:, :3]
    tri_rgb = vcols[merged.faces[fidx]].mean(axis=1).astype(np.uint8)
    return pts.astype(np.float16), tri_rgb


def _extract_mp4_first_frame(mp4_path: Path, size: int = 224) -> Optional[Image.Image]:
    try:
        import cv2
        cap = cv2.VideoCapture(str(mp4_path))
        ok, frame = cap.read()
        cap.release()
        if ok and frame is not None:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb).resize((size, size), Image.Resampling.LANCZOS)
    except Exception:
        pass
    try:
        import imageio.v3 as iio
        frame = iio.imread(str(mp4_path), index=0)
        return Image.fromarray(frame).convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
    except Exception:
        return None


def prepare_rigged_characters_dataset(data_dir: Path, max_objects: int = 1500, max_glb_mb: float = 10.0) -> Tuple[np.ndarray, np.ndarray, List[Path]]:
    """
    Download matched (2D render frame <-> 4096-pt RGB 3D character) pairs from
    Linzhan/Objaverse-XL-Rigged-Animated + Linzhan/Objaverse-XL-Rigged-Animated-Renders!
    """
    from huggingface_hub import HfApi, hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    img_dir = data_dir / "render_frames"
    img_dir.mkdir(parents=True, exist_ok=True)
    cache_pts = data_dir / f"rigged_{max_objects}_pts.npy"
    cache_rgb = data_dir / f"rigged_{max_objects}_rgb.npy"
    cache_meta = data_dir / f"rigged_{max_objects}_imgs.json"

    if cache_pts.exists() and cache_rgb.exists() and cache_meta.exists():
        pts = np.load(cache_pts)
        rgb = np.load(cache_rgb)
        img_paths = [Path(p) for p in json.loads(cache_meta.read_text(encoding="utf-8"))]
        print(f"✅ 已加载缓存的真实穿衣角色『图生 3D』训练集：{len(img_paths):,} 对！")
        return pts, rgb, img_paths

    api = HfApi()
    print("🔎 正在索引 Linzhan/Objaverse-XL-Rigged-Animated (7,355 个真实穿衣带骨骼 3D 角色)...")
    glb_info = api.dataset_info("Linzhan/Objaverse-XL-Rigged-Animated", files_metadata=True)
    ren_info = api.dataset_info("Linzhan/Objaverse-XL-Rigged-Animated-Renders")

    # Prefer smaller-to-medium clean GLBs first so download is lightning fast!
    glb_map: Dict[str, Tuple[str, int]] = {}
    for f in glb_info.siblings:
        if f.rfilename.endswith(".glb") and (f.size or 0) <= max_glb_mb * 1e6:
            uid = Path(f.rfilename).stem
            glb_map[uid] = (f.rfilename, int(f.size or 0))

    ren_map: Dict[str, str] = {}
    for f in ren_info.siblings:
        if f.rfilename.endswith("v000.mp4"):
            parts = f.rfilename.split("/")
            if len(parts) >= 3:
                uid = parts[1].split("-")[0]
                if uid in glb_map and uid not in ren_map:
                    ren_map[uid] = f.rfilename

    matched = sorted(ren_map.keys(), key=lambda u: glb_map[u][1])[: int(max_objects * 1.15)]
    print(f"✅ 匹配到 {len(ren_map):,} 对『2D 渲染图 ↔ 3D 穿衣角色』，正在并发拉取前 {max_objects:,} 对 (16 线程加速)...")

    raw_dir = data_dir / "raw_hf"

    def _worker(uid: str):
        try:
            glb_f = hf_hub_download("Linzhan/Objaverse-XL-Rigged-Animated", glb_map[uid][0], repo_type="dataset", local_dir=str(raw_dir))
            mp4_f = hf_hub_download("Linzhan/Objaverse-XL-Rigged-Animated-Renders", ren_map[uid], repo_type="dataset", local_dir=str(raw_dir))
            im = _extract_mp4_first_frame(Path(mp4_f), size=224)
            if im is None:
                return None
            res = _sample_glb_xyz_rgb(Path(glb_f), n_pts=4096)
            if res is None:
                return None
            out_im = img_dir / f"{uid}.png"
            im.save(out_im)
            # Clean up raw glb/mp4 right after sampling so Colab disk stays super clean!
            try:
                Path(glb_f).unlink(missing_ok=True)
                Path(mp4_f).unlink(missing_ok=True)
            except Exception:
                pass
            return res[0], res[1], str(out_im)
        except Exception:
            return None

    pts_l, rgb_l, img_l = [], [], []
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_worker, matched):
            if res is None:
                continue
            pts_l.append(res[0])
            rgb_l.append(res[1])
            img_l.append(res[2])
            if len(img_l) % 150 == 0:
                print(f"   已完成 {len(img_l):,}/{max_objects:,} 个穿衣角色（耗时 {time.perf_counter()-t0:.1f}s）...")
            if len(img_l) >= max_objects:
                break

    if not pts_l:
        raise RuntimeError("未能下载到有效角色样本，请检查网络与依赖！")

    pts_arr = np.stack(pts_l, axis=0)  # float16 [N, 4096, 3]
    rgb_arr = np.stack(rgb_l, axis=0)  # uint8   [N, 4096, 3]
    np.save(cache_pts, pts_arr)
    np.save(cache_rgb, rgb_arr)
    cache_meta.write_text(json.dumps(img_l), encoding="utf-8")
    print(f"🎉 真实穿衣 3D 角色『图生 3D』数据集就绪：{len(img_l):,} 对（耗时 {time.perf_counter()-t0:.1f}s）！")
    return pts_arr, rgb_arr, [Path(p) for p in img_l]


# =============================================================================
# 6. MAIN TRAINING PIPELINE (STAGE 1: COLORED 64^3 VAE -> STAGE 2: IMAGE-DiT3D)
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="100% From-Scratch Colored Image-to-3D Diffusion Trainer on Real Rigged 3D Characters")
    p.add_argument("--preset", choices=list(IMG3D_PRESETS.keys()), default="mid_65m")
    p.add_argument("--data_dir", default="./dataset_rigged_img23d")
    p.add_argument("--save_dir", default="./runs/img_to_3d_rigged_65m")
    p.add_argument("--max_objects", type=int, default=1500)
    p.add_argument("--vae_steps", type=int, default=None)
    p.add_argument("--dit_steps", type=int, default=None)
    p.add_argument("--vae_bs", type=int, default=None)
    p.add_argument("--dit_bs", type=int, default=None)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=100)
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args()

    spec = IMG3D_PRESETS["tiny_smoke" if args.smoke_test else args.preset]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    vae_steps = args.vae_steps or spec["vae_steps"]
    dit_steps = args.dit_steps or spec["dit_steps"]
    vae_bs = args.vae_bs or spec["vae_bs"]
    dit_bs = args.dit_bs or spec["dit_bs"]
    log_every = 2 if args.smoke_test else args.log_every

    if args.smoke_test:
        rng = np.random.default_rng(42)
        N = 16
        pts_np = rng.uniform(-0.7, 0.7, size=(N, 1024, 3)).astype(np.float32)
        rgb_np = rng.integers(40, 230, size=(N, 1024, 3), dtype=np.uint8)
        img_dim = 64
        seq_cache = torch.randn((N, 16, img_dim), dtype=torch.float16)
        pool_cache = torch.randn((N, img_dim), dtype=torch.float16)
        vis_name = "smoke_dummy"
    else:
        pts_np, rgb_np, img_paths = prepare_rigged_characters_dataset(Path(args.data_dir), max_objects=args.max_objects)
        N = len(img_paths)
        vis_name = "facebook/dinov2-base"
        eye = FrozenDINOv2Eye(vis_name, device=device)
        img_dim = eye.dim
        print(f"⚡ 正在用 DINOv2 将 {N:,} 张角色渲染图一次性编码成 [257×768] 视觉特征...")
        sq_l, pl_l = [], []
        for s in range(0, N, 64):
            batch_ims = [Image.open(p).convert("RGB") for p in img_paths[s : s + 64]]
            sq, pl = eye.encode_images(batch_ims)
            sq_l.append(sq.half().cpu())
            pl_l.append(pl.half().cpu())
        seq_cache = torch.cat(sq_l, dim=0)    # [N, 257, 768] fp16
        pool_cache = torch.cat(pl_l, dim=0)   # [N, 768] fp16
        del eye
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"✅ DINOv2 图像特征预编码完成！seq={tuple(seq_cache.shape)}")

    pts_all = torch.from_numpy(pts_np)
    rgb_all = torch.from_numpy(rgb_np)

    raster = ColoredPointCloudToVolume64(res=64, sigma=1.05).to(device)
    vae = ColoredShape3DVAE(latent_ch=16).to(device)
    vae_p = save_dir / "colored_vae_final.pt"

    # ---------------- STAGE 1: COLORED 64^3 3D VAE ----------------
    if vae_p.exists() and not args.smoke_test:
        vae.load_state_dict(torch.load(vae_p, map_location=device, weights_only=False)["vae"])
        print(f"✅ 复用已训好的彩色 64^3 3D VAE: {vae_p}")
    else:
        print(f"\n🚀 [Stage 1/2 · 彩色 64^3 3D Shape+Color VAE] 参数={vae.num_parameters()/1e6:.2f}M | 步数={vae_steps} | Batch={vae_bs}")
        opt = torch.optim.AdamW(vae.parameters(), lr=spec["vae_lr"], weight_decay=1e-4)
        vae.train()
        t0 = time.perf_counter()
        for step in range(1, vae_steps + 1):
            idx = torch.randint(0, N, (vae_bs,))
            pb = pts_all[idx].to(device, non_blocking=True)
            cb = rgb_all[idx].to(device, non_blocking=True).float() / 255.0
            vol4 = raster(pb, cb, augment=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                out4, mu, logvar = vae(vol4)
                loss, dice_sim, rgb_l1 = colored_vae_loss(out4, vol4, mu, logvar, kl_w=1e-4)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()

            if step == 1 or step % log_every == 0 or step == vae_steps:
                dt = time.perf_counter() - t0
                eta = (vae_steps - step) * (dt / step) / 60.0
                print(f"[ColorVAE64 {step:4d}/{vae_steps}] loss={loss.item():.4f} | geom_dice={dice_sim:.3f} | rgb_L1={rgb_l1:.3f} | ETA≈{eta:.1f}min")

        torch.save({"vae": vae.state_dict(), "latent_ch": 16, "grid_res": 64}, vae_p)
        print(f"💾 Stage 1 完成！彩色 64^3 3D VAE 已保存: {vae_p}\n")

    # Pre-encode all N characters into compact [N, 512, 16] colored 3D latents!
    vae.eval()
    print(f"⚡ 正在将全部 {N:,} 个穿衣 3D 角色预编码成 [512×16] 彩色 3D 隐向量...")
    lat_l = []
    with torch.no_grad():
        for s in range(0, N, vae_bs):
            pb = pts_all[s : s + vae_bs].to(device)
            cb = rgb_all[s : s + vae_bs].to(device).float() / 255.0
            vol4 = raster(pb, cb, augment=False)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                mu, _ = vae.encode(vol4)
            lat_l.append(mu.float().flatten(2).transpose(1, 2).cpu())
    all_lat = torch.cat(lat_l, dim=0)
    latent_scale = float(all_lat.std().clamp(min=1e-4).item())
    all_lat = (all_lat / latent_scale).to(device)
    print(f"✅ 全部 {N:,} 个彩色 3D 隐向量就绪！shape={tuple(all_lat.shape)} | scale={latent_scale:.4f}")

    # ---------------- STAGE 2: IMAGE-TO-3D DiT FLOW MATCHING ----------------
    cfg = ImgDiT3DConfig(
        img_dim=img_dim,
        d_model=spec["d_model"],
        n_heads=spec["n_heads"],
        n_layers=spec["n_layers"],
        latent_scale=latent_scale,
        vision_encoder_name=vis_name,
    )
    dit = ImageDiT3DFlow(cfg).to(device)
    ema_dit = copy.deepcopy(dit).eval()
    opt = torch.optim.AdamW(dit.parameters(), lr=spec["dit_lr"], weight_decay=0.02, betas=(0.9, 0.95))

    dit_latest = save_dir / "img_dit_latest.pt"
    dit_final = save_dir / "img_dit_final.pt"
    start_step = 0
    if dit_latest.exists() and not args.smoke_test:
        blob = torch.load(dit_latest, map_location=device, weights_only=False)
        dit.load_state_dict(blob["dit"])
        ema_dit.load_state_dict(blob["ema_dit"])
        if "optimizer" in blob:
            opt.load_state_dict(blob["optimizer"])
        start_step = int(blob.get("step", 0))
        print(f"🔄 从断点续训 Image-to-3D DiT (step={start_step})")

    print(f"\n🚀 [Stage 2/2 · 100% 自研图生 3D DiT Cross-Attention] 参数={dit.num_parameters()/1e6:.2f}M | 512 彩色3D-Tokens | 步数={dit_steps} | Batch={dit_bs}\n")
    dit.train()
    t0 = time.perf_counter()
    ema_decay = 0.995

    for step in range(start_step + 1, dit_steps + 1):
        idx_cpu = torch.randint(0, N, (dit_bs,))
        z0 = all_lat[idx_cpu.to(device)]
        iseq = seq_cache[idx_cpu].to(device, non_blocking=True)
        ipool = pool_cache[idx_cpu].to(device, non_blocking=True)
        uncond = torch.rand((dit_bs,), device=device) < 0.12

        t = torch.sigmoid(torch.randn((dit_bs,), device=device) * 0.85).clamp(1e-4, 1.0 - 1e-4)
        eps = torch.randn_like(z0)
        t_b = t.view(dit_bs, 1, 1)
        z_t = (1.0 - t_b) * z0 + t_b * eps
        v_target = z0 - eps

        warmup = max(20, int(dit_steps * 0.04))
        cur_lr = spec["dit_lr"] * (step / warmup) if step <= warmup else spec["dit_lr"] * (0.1 + 0.45 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, dit_steps - warmup))))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            v_pred = dit(z_t, t, iseq, ipool, uncond_mask=uncond)
            loss = F.mse_loss(v_pred.float(), v_target.float())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0).item())
        opt.step()

        with torch.no_grad():
            for pe, pc in zip(ema_dit.parameters(), dit.parameters()):
                pe.mul_(ema_decay).add_(pc, alpha=1.0 - ema_decay)

        if step == start_step + 1 or step % log_every == 0 or step == dit_steps:
            dt = time.perf_counter() - t0
            eta = (dit_steps - step) * (dt / max(1, step - start_step)) / 60.0
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(f"[Img-DiT3D {step:4d}/{dit_steps}] flow_loss={loss.item():.4f} | lr={cur_lr:.2e} | gnorm={gnorm:.2f} | PeakVRAM={vram:.1f}GB | ETA≈{eta:.1f}min")

        if step % args.save_every == 0 and step < dit_steps:
            torch.save({"config": asdict(cfg), "dit": dit.state_dict(), "ema_dit": ema_dit.state_dict(), "optimizer": opt.state_dict(), "step": step}, dit_latest)
            print(f"💾 已保存图生 3D 断点 -> {dit_latest} (step={step})")

    torch.save({"config": asdict(cfg), "dit": dit.state_dict(), "ema_dit": ema_dit.state_dict(), "step": dit_steps}, dit_final)
    print(f"\n🎉 100% 纯自研彩色 64^3 图生 3D 扩散模型训练完成！权重保存在: {dit_final}")

    if args.smoke_test:
        ema_dit.eval()
        with torch.no_grad():
            z_g, _ = ema_dit.sample_ode_image(seq_cache[:1].float().to(device), pool_cache[:1].float().to(device), steps=4, cfg_scale=2.5, seed=7)
            zv = (z_g * cfg.latent_scale).transpose(1, 2).view(1, cfg.latent_ch, cfg.latent_res, cfg.latent_res, cfg.latent_res)
            vol4 = torch.sigmoid(vae.decode(zv))[0].cpu().numpy()
        verts, faces, fcols = colored_volume_to_mesh(vol4, level=0.45)
        from train_human_3d_diffusion import export_clothed_human_mesh
        glb_p, obj_p = export_clothed_human_mesh(verts, faces, fcols, save_dir / "smoke_i23d.glb", save_dir / "smoke_i23d.obj")
        print(f"✅ COLORED IMAGE-TO-3D SMOKE TEST PASSED! verts={len(verts)}, faces={len(faces)}, glb={glb_p}")


if __name__ == "__main__":
    main()
