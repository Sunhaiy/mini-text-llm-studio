"""
Free-Form Text-to-3D Native Latent Diffusion Trainer (`train_text_to_3d_diffusion.py`)
Upgrades our 3D Diffusion model with REAL Text Cross-Attention (exact Hunyuan3D / SD-DiT paradigm!):
  - 3D Geometry Brain (100% From Scratch!):
      * Stage 1: Shape3DVAE (48^3 3D surface field <-> 216 x 16 3D latent tokens)
      * Stage 2: DiT3DTextFlow (Bidirectional 3D Self-Attn + Text Cross-Attention + SwiGLU + AdaLN-Zero + Rectified Flow Matching + CFG + EMA)
  - Multilingual Text Bridge:
      * Frozen lightweight `intfloat/multilingual-e5-small` (118M) aligns Chinese & English into ONE semantic space,
        so training on Cap3D English descriptions lets you type FREE-FORM CHINESE OR ENGLISH prompts!
  - Real Paired Text <-> 3D Datasets (100% verified public Hugging Face, gated=False):
      * `tiange/Cap3D` (`Objaverse_files/cap3d_captions.json.gz` 56MB + `PointCloud_pt_zips/compressed_pcs_pt_08.zip` 6.8GB, ~15K+ real Objaverse 3D objects with rich sentences!)
      * `Msun/modelnet40` (435MB, 12,311 clean canonical 3D shapes with rich bilingual descriptions)
"""
from __future__ import annotations

import argparse
import copy
import gzip
import io
import json
import math
import random
import time
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_native_3d_colab import MODELNET40_ZH
from train_3d_diffusion import (
    PointCloudToVolume3D,
    Shape3DVAE,
    RMSNormNoWeight,
    SwiGLUMlp,
    sinusoidal_timestep_embedding,
    vae_surface_loss,
    volume_to_mesh,
    export_mesh_files,
    load_modelnet40_2048,
)


TEXT3D_PRESETS = {
    "tiny_smoke": dict(d_model=128, n_heads=4, n_layers=2, vae_steps=6, dit_steps=6, batch_size=8, vae_lr=1e-3, dit_lr=5e-4),
    "mid_75m":    dict(d_model=512, n_heads=8, n_layers=12, vae_steps=2000, dit_steps=8000, batch_size=64, vae_lr=5e-4, dit_lr=3e-4),
    "large_160m": dict(d_model=768, n_heads=12, n_layers=16, vae_steps=2500, dit_steps=12000, batch_size=64, vae_lr=4e-4, dit_lr=2.5e-4),
}


@dataclass
class TextDiT3DConfig:
    grid_res: int = 48
    latent_res: int = 6       # 6x6x6 = 216 3D latent tokens
    latent_ch: int = 16
    text_dim: int = 384       # intfloat/multilingual-e5-small hidden dim
    max_text_len: int = 32
    d_model: int = 512
    n_heads: int = 8
    n_layers: int = 12
    latent_scale: float = 1.0
    text_encoder_name: str = "intfloat/multilingual-e5-small"

    @property
    def num_tokens(self) -> int:
        return self.latent_res ** 3


# =============================================================================
# 1. TEXT CROSS-ATTENTION 3D DIFFUSION TRANSFORMER (DiT3DTextFlow)
# =============================================================================
class DiT3DTextBlock(nn.Module):
    """
    True Text-to-3D DiT Block:
      1. Bidirectional 3D Self-Attention (all 216 3D blocks coordinate global symmetry)
      2. Text Cross-Attention (Q = 216 3D blocks, K/V = sentence word vectors [L_text, D]!)
      3. SwiGLU FFN
    All modulated by AdaLN-Zero(timestep t + pooled sentence meaning).
    """

    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        # 1. 3D Self-Attention
        self.norm1 = RMSNormNoWeight(d_model)
        self.qkv = nn.Linear(d_model, d_model * 3, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

        # 2. Text Cross-Attention (3D queries attend to every word token in the prompt!)
        self.norm_cross = RMSNormNoWeight(d_model)
        self.cross_q = nn.Linear(d_model, d_model, bias=False)
        self.cross_kv = nn.Linear(d_model, d_model * 2, bias=False)
        self.cross_proj = nn.Linear(d_model, d_model, bias=False)

        # 3. SwiGLU FFN
        self.norm2 = RMSNormNoWeight(d_model)
        self.mlp = SwiGLUMlp(d_model)

        # AdaLN-Zero for Self-Attn, Cross-Attn gate, and MLP (7 modulations)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(d_model, 7 * d_model))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)

    def forward(self, x: torch.Tensor, cond: torch.Tensor, txt_seq: torch.Tensor, txt_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T, D = x.shape
        sh1, sc1, g1, g_cross, sh2, sc2, g2 = self.adaLN(cond).unsqueeze(1).chunk(7, dim=-1)

        # 1. Bidirectional 3D Self-Attention
        h = self.norm1(x) * (1.0 + sc1) + sh1
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        a = a.transpose(1, 2).contiguous().view(B, T, D)
        x = x + g1 * self.proj(a)

        # 2. Text Cross-Attention (Q from 3D tokens, K/V from sentence tokens)
        L = txt_seq.size(1)
        hc = self.norm_cross(x)
        cq = self.cross_q(hc).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        ck, cv = self.cross_kv(txt_seq).chunk(2, dim=-1)
        ck = ck.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        cv = cv.view(B, L, self.n_heads, self.d_head).transpose(1, 2)
        attn_mask = None
        if txt_mask is not None:
            # Boolean mask [B, 1, 1, L]: True = attend, False = ignore padding
            attn_mask = txt_mask.bool().unsqueeze(1).unsqueeze(2)
        ca = F.scaled_dot_product_attention(cq, ck, cv, attn_mask=attn_mask, is_causal=False)
        ca = ca.transpose(1, 2).contiguous().view(B, T, D)
        x = x + g_cross * self.cross_proj(ca)

        # 3. SwiGLU FFN
        h2 = self.norm2(x) * (1.0 + sc2) + sh2
        x = x + g2 * self.mlp(h2)
        return x


class DiT3DTextFlow(nn.Module):
    """Free-Form Text-to-3D Diffusion Transformer with Text Cross-Attention + Rectified Flow Matching + CFG."""

    def __init__(self, cfg: TextDiT3DConfig):
        super().__init__()
        self.cfg = cfg
        self.x_in = nn.Linear(cfg.latent_ch, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, cfg.num_tokens, cfg.d_model) * 0.02)

        self.t_mlp = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        # Project frozen text encoder embeddings -> DiT space
        self.txt_seq_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        self.txt_pool_proj = nn.Sequential(
            nn.Linear(cfg.text_dim, cfg.d_model),
            nn.SiLU(),
            nn.Linear(cfg.d_model, cfg.d_model),
        )
        # Learned unconditional null text embeddings for Classifier-Free Guidance (CFG)
        self.null_txt_seq = nn.Parameter(torch.randn(1, 1, cfg.d_model) * 0.02)
        self.null_txt_pool = nn.Parameter(torch.randn(1, cfg.d_model) * 0.02)

        self.blocks = nn.ModuleList([DiT3DTextBlock(cfg.d_model, cfg.n_heads) for _ in range(cfg.n_layers)])

        self.final_norm = RMSNormNoWeight(cfg.d_model)
        self.final_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(cfg.d_model, 2 * cfg.d_model))
        self.x_out = nn.Linear(cfg.d_model, cfg.latent_ch)

        nn.init.zeros_(self.final_adaLN[-1].weight)
        nn.init.zeros_(self.final_adaLN[-1].bias)
        nn.init.zeros_(self.x_out.weight)
        nn.init.zeros_(self.x_out.bias)

    def forward(
        self,
        z_t: torch.Tensor,
        t: torch.Tensor,
        txt_seq_raw: torch.Tensor,
        txt_pool_raw: torch.Tensor,
        txt_mask: Optional[torch.Tensor] = None,
        uncond_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        z_t         : [B, 216, 16]
        t           : [B] in [0, 1]
        txt_seq_raw : [B, L, text_dim]
        txt_pool_raw: [B, text_dim]
        txt_mask    : [B, L] (1=real token, 0=pad)
        uncond_mask : [B] bool (True -> replace with learned null text for CFG!)
        """
        B, L, _ = txt_seq_raw.shape
        txt_seq = self.txt_seq_proj(txt_seq_raw.type_as(z_t))
        txt_pool = self.txt_pool_proj(txt_pool_raw.type_as(z_t))

        if uncond_mask is not None and uncond_mask.any():
            um_p = uncond_mask.view(B, 1)
            um_s = uncond_mask.view(B, 1, 1)
            txt_pool = torch.where(um_p, self.null_txt_pool.expand(B, -1).type_as(txt_pool), txt_pool)
            txt_seq = torch.where(um_s, self.null_txt_seq.expand(B, L, -1).type_as(txt_seq), txt_seq)
            if txt_mask is not None:
                # Keep all positions valid on unconditional branch so SDPA never sees all-False rows!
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
    def sample_ode_text(
        self,
        txt_seq_raw: torch.Tensor,
        txt_pool_raw: torch.Tensor,
        txt_mask: torch.Tensor,
        steps: int = 36,
        cfg_scale: float = 5.5,
        seed: Optional[int] = None,
        return_trajectory_steps: Optional[List[int]] = None,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor]]:
        B = txt_seq_raw.size(0)
        device = txt_seq_raw.device
        gen = torch.Generator(device=device)
        if seed is not None:
            gen.manual_seed(int(seed))
        z = torch.randn((B, self.cfg.num_tokens, self.cfg.latent_ch), device=device, dtype=txt_seq_raw.dtype, generator=gen)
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


# =============================================================================
# 2. MULTILINGUAL TEXT ENCODER (CHINESE + ENGLISH -> SHARED SEMANTIC SPACE!)
# =============================================================================
class FrozenTextEncoder:
    """Lightweight multilingual encoder (intfloat/multilingual-e5-small, 118M) supporting free Chinese & English."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small", device: torch.device = torch.device("cpu"), max_len: int = 32):
        from transformers import AutoModel, AutoTokenizer

        self.model_name = model_name
        self.device = device
        self.max_len = max_len
        print(f"⬇️ 加载轻量中英双语文本编码器: {model_name} (仅作语义词典，3D扩散大脑 100% 从零训!) ...")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(device).eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.dim = int(self.model.config.hidden_size)

    @torch.no_grad()
    def encode_batch(self, texts: List[str]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # E5 models work best with "query: " prefix for short descriptions/prompts
        prefixed = [f"query: {t.strip()}" for t in texts]
        enc = self.tok(
            prefixed,
            padding="max_length",
            truncation=True,
            max_length=self.max_len,
            return_tensors="pt",
        ).to(self.device)
        out = self.model(**enc).last_hidden_state  # [B, L, D]
        mask = enc["attention_mask"]               # [B, L]
        # Masked mean pooling -> L2-normalized pooled semantic vector
        m_f = mask.unsqueeze(-1).float()
        pooled = (out.float() * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        pooled = F.normalize(pooled, p=2, dim=-1)
        seq_norm = F.normalize(out.float(), p=2, dim=-1)
        return seq_norm, pooled, mask


# =============================================================================
# 3. LOAD REAL TEXT <-> 3D DATASETS (Cap3D Objaverse + ModelNet40!)
# =============================================================================
def _extract_xyz_from_pt_obj(obj, n_pts: int = 2048) -> Optional[np.ndarray]:
    """Robustly extract [2048, 3] float32 xyz point cloud from Cap3D `.pt` tensor (handles [6,N], [N,6], [3,N], dict)."""
    t = obj
    if isinstance(obj, dict):
        for k in ("xyz", "points", "pc", "pos", "coords"):
            if k in obj:
                t = obj[k]
                break
    if isinstance(t, np.ndarray):
        arr = t.astype(np.float32)
    elif torch.is_tensor(t):
        arr = t.detach().cpu().float().numpy()
    else:
        return None
    if arr.ndim != 2:
        return None
    # Convert [6, 16384] or [3, 16384] -> [16384, 3]
    if arr.shape[0] in (3, 6) and arr.shape[1] >= 64:
        arr = arr[:3, :].T
    elif arr.shape[1] in (3, 6) and arr.shape[0] >= 64:
        arr = arr[:, :3]
    else:
        return None
    if not np.isfinite(arr).all():
        return None
    if len(arr) >= n_pts:
        idx = np.linspace(0, len(arr) - 1, n_pts, dtype=np.int64)
        arr = arr[idx]
    else:
        idx = np.random.choice(len(arr), n_pts, replace=True)
        arr = arr[idx]
    return arr.astype(np.float32)


def load_cap3d_objaverse_shard(data_dir: Path, shard_name: str = "compressed_pcs_pt_08.zip", max_items: int = 16000) -> Tuple[np.ndarray, List[str]]:
    """Download tiange/Cap3D full captions CSV (255MB, supports both 32-char Objaverse & 64-char Objaverse-XL!) + 1 point-cloud shard."""
    import csv
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    cache_pts = data_dir / f"cache_{Path(shard_name).stem}_pts.npy"
    cache_txt = data_dir / f"cache_{Path(shard_name).stem}_txt.json"
    if cache_pts.exists() and cache_txt.exists():
        pts = np.load(cache_pts)
        txts = json.loads(cache_txt.read_text(encoding="utf-8"))
        print(f"✅ 已加载缓存的 Cap3D Objaverse 图文 3D 库: {len(txts):,} 条真实长句描述 3D 模型！")
        return pts, txts

    print(f"⬇️ [Cap3D 1/2] 确保真实 Objaverse 3D 点云包 PointCloud_pt_zips/{shard_name} 就绪...")
    zip_p = hf_hub_download(
        repo_id="tiange/Cap3D",
        filename=f"PointCloud_pt_zips/{shard_name}",
        repo_type="dataset",
        local_dir=str(data_dir / "cap3d_raw"),
    )

    with zipfile.ZipFile(zip_p, "r") as zf:
        members = [m for m in zf.namelist() if m.endswith(".pt")]
    needed_uids = {Path(m).stem for m in members}
    print(f"   压缩包内共 {len(members):,} 个 3D 模型（示例 UID: {next(iter(needed_uids))[:16]}...）")

    print("⬇️ [Cap3D 2/2] 下载完整 Cap3D_automated_Objaverse_full.csv（同时覆盖 Objaverse + Objaverse-XL 全部 UID）...")
    csv_p = hf_hub_download(
        repo_id="tiange/Cap3D",
        filename="Cap3D_automated_Objaverse_full.csv",
        repo_type="dataset",
        local_dir=str(data_dir / "cap3d_raw"),
    )
    captions_map: Dict[str, str] = {}
    with open(csv_p, "r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0] in needed_uids:
                cap = row[1].strip()
                if len(cap) >= 5:
                    captions_map[row[0]] = cap
    print(f"   ✅ 精准匹配到 {len(captions_map):,} 条真实 3D 长句文字描述！")

    print("📦 正在直接从压缩包流式配对提取 2048 点真 3D + 详细英文描述（不占用额外磁盘）...")
    pts_list: List[np.ndarray] = []
    txt_list: List[str] = []
    t0 = time.perf_counter()
    first_err = None
    with zipfile.ZipFile(zip_p, "r") as zf:
        for m in members:
            if len(txt_list) >= max_items:
                break
            uid = Path(m).stem
            cap = captions_map.get(uid)
            if not cap:
                continue
            try:
                raw_bytes = zf.read(m)
                obj = torch.load(io.BytesIO(raw_bytes), map_location="cpu", weights_only=False)
                xyz = _extract_xyz_from_pt_obj(obj, n_pts=2048)
                if xyz is None:
                    if first_err is None:
                        first_err = f"unexpected tensor shape: {type(obj)} {getattr(obj, 'shape', None)}"
                    continue
                pts_list.append(xyz.astype(np.float16))
                txt_list.append(cap)
            except Exception as e:
                if first_err is None:
                    first_err = repr(e)
                continue
            if len(txt_list) % 2000 == 0 and len(txt_list) > 0:
                print(f"   已配对 {len(txt_list):,} 条 ({time.perf_counter()-t0:.1f}s) | 示例: {txt_list[-1][:75]}")

    if not pts_list:
        raise RuntimeError(f"Cap3D 点云压缩包解析失败！matched_caps={len(captions_map)}, first_err={first_err}")

    pts_arr = np.stack(pts_list, axis=0)  # float16 [N, 2048, 3] (~180 MB)
    np.save(cache_pts, pts_arr)
    cache_txt.write_text(json.dumps(txt_list, ensure_ascii=False), encoding="utf-8")
    print(f"🎉 Cap3D Objaverse 配对完成：{len(txt_list):,} 个带长句描述的真实 3D 模型（耗时 {time.perf_counter()-t0:.1f}s）！")
    return pts_arr, txt_list


def load_paired_text3d_dataset(source: str, data_dir: Path, max_cap3d: int = 16000) -> Tuple[np.ndarray, List[str], np.ndarray]:
    """
    Returns:
      pts_all : float16/float32 [N, 2048, 3]
      texts   : List[str] of length N
      is_y_up : bool [N] (True for ModelNet40 Y-up, False for Cap3D Objaverse Z-up!)
    """
    pts_chunks = []
    texts: List[str] = []
    yup_chunks = []

    if source in ("cap3d", "both"):
        c_pts, c_txts = load_cap3d_objaverse_shard(data_dir, max_items=max_cap3d)
        pts_chunks.append(c_pts.astype(np.float16))
        texts.extend(c_txts)
        yup_chunks.append(np.zeros(len(c_txts), dtype=np.bool_))

    if source in ("modelnet40", "both"):
        m_pts, m_lbl = load_modelnet40_2048(data_dir / "modelnet40")
        m_txts = []
        rng = random.Random(42)
        for l in m_lbl:
            en, zh = MODELNET40_ZH[int(l)]
            en_clean = en.replace("_", " ")
            tpl = rng.choice([
                f"a 3D model of a {en_clean}",
                f"a detailed 3D {en_clean}",
                f"3D {en_clean}, {zh}",
                f"一个精致的3D{zh}",
            ])
            m_txts.append(tpl)
        pts_chunks.append(m_pts.astype(np.float16))
        texts.extend(m_txts)
        yup_chunks.append(np.ones(len(m_txts), dtype=np.bool_))

    pts_all = np.concatenate(pts_chunks, axis=0)
    is_y_up = np.concatenate(yup_chunks, axis=0)
    print(f"📚 合并 Text-to-3D 训练集完毕：总计 {len(texts):,} 对真实『自由文字 ↔ 3D 模型』！")
    return pts_all, texts, is_y_up


class OrientedPointCloudToVolume3D(PointCloudToVolume3D):
    """Handles mixed Z-up (Cap3D Objaverse) and Y-up (ModelNet40) shapes cleanly in one batch!"""

    @torch.no_grad()
    def forward(self, pts: torch.Tensor, is_y_up: Optional[torch.Tensor] = None, augment: bool = False) -> torch.Tensor:
        B, N, _ = pts.shape
        R = self.res
        p = pts.float()

        pmin = p.amin(dim=1, keepdim=True)
        pmax = p.amax(dim=1, keepdim=True)
        ctr = (pmin + pmax) * 0.5
        span = (pmax - pmin).amax(dim=-1, keepdim=True).clamp(min=1e-4)
        p = (p - ctr) / (span * 0.5) * 0.82

        # Only rotate Y-up samples (ModelNet40) to Z-up; leave Cap3D Objaverse Z-up untouched!
        if is_y_up is not None and is_y_up.any():
            p_rot = torch.stack([p[..., 0], -p[..., 2], p[..., 1]], dim=-1)
            mask = is_y_up.view(B, 1, 1)
            p = torch.where(mask, p_rot, p)

        if augment:
            sc = torch.empty((B, 1, 1), device=p.device).uniform_(0.94, 1.04)
            p = p * sc
            ang = torch.empty((B, 1), device=p.device).uniform_(-0.20, 0.20)
            ca, sa = torch.cos(ang), torch.sin(ang)
            x_r = p[..., 0] * ca - p[..., 1] * sa
            y_r = p[..., 0] * sa + p[..., 1] * ca
            p = torch.stack([x_r, y_r, p[..., 2]], dim=-1)

        idx = ((p + 1.0) * 0.5 * (R - 1)).round().long().clamp(1, R - 2)
        flat = idx[..., 0] * (R * R) + idx[..., 1] * R + idx[..., 2]
        grid = torch.zeros((B, R * R * R), device=p.device, dtype=torch.float32)
        grid.scatter_(1, flat, 1.0)
        grid = grid.view(B, 1, R, R, R)
        smooth = F.conv3d(grid, self.kernel, padding=2)
        return torch.tanh(smooth * 1.45).clamp(0.0, 1.0)


# =============================================================================
# 4. TRAINING PIPELINE (STAGE 1: 3D VAE -> STAGE 2: TEXT CROSS-ATTENTION 3D-DiT)
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="Free-Form Text-to-3D Diffusion Trainer (3D VAE + Text Cross-Attention 3D-DiT)")
    p.add_argument("--preset", choices=list(TEXT3D_PRESETS.keys()), default="mid_75m")
    p.add_argument("--source", choices=["cap3d", "modelnet40", "both"], default="both")
    p.add_argument("--data_dir", default="./dataset_text3d")
    p.add_argument("--save_dir", default="./runs/text_to_3d_diffusion")
    p.add_argument("--init_vae", default=None, help="Optional path to an already trained vae_final.pt to reuse or fine-tune!")
    p.add_argument("--max_cap3d", type=int, default=16000)
    p.add_argument("--vae_steps", type=int, default=None)
    p.add_argument("--dit_steps", type=int, default=None)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--save_every", type=int, default=1000)
    p.add_argument("--log_every", type=int, default=50)
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args()

    spec = TEXT3D_PRESETS["tiny_smoke" if args.smoke_test else args.preset]
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    bs = args.batch_size or spec["batch_size"]
    vae_steps = args.vae_steps or spec["vae_steps"]
    dit_steps = args.dit_steps or spec["dit_steps"]
    log_every = 2 if args.smoke_test else args.log_every

    if args.smoke_test:
        rng = np.random.default_rng(42)
        N_s = 24
        pts_np = rng.uniform(-0.7, 0.7, size=(N_s, 512, 3)).astype(np.float32)
        texts = ["a red sports car" if i % 2 == 0 else "a wooden chair with four legs" for i in range(N_s)]
        yup_np = np.zeros(N_s, dtype=np.bool_)
        text_dim = 64
        max_tlen = 16
        seq_cache = torch.randn((N_s, max_tlen, text_dim), dtype=torch.float16)
        pool_cache = torch.randn((N_s, text_dim), dtype=torch.float16)
        mask_cache = torch.ones((N_s, max_tlen), dtype=torch.bool)
        txt_enc_name = "smoke_dummy"
    else:
        pts_np, texts, yup_np = load_paired_text3d_dataset(args.source, Path(args.data_dir), max_cap3d=args.max_cap3d)
        txt_enc_name = "intfloat/multilingual-e5-small"
        max_tlen = 32
        txt_enc = FrozenTextEncoder(txt_enc_name, device=device, max_len=max_tlen)
        text_dim = txt_enc.dim
        print(f"⚡ 正在将 {len(texts):,} 条文字描述一次性预编码成中英共享语义向量（约 15~30 秒）...")
        seq_list, pool_list, mask_list = [], [], []
        for s in range(0, len(texts), 256):
            sq, pl, mk = txt_enc.encode_batch(texts[s : s + 256])
            seq_list.append(sq.half().cpu())
            pool_list.append(pl.half().cpu())
            mask_list.append(mk.bool().cpu())
        seq_cache = torch.cat(seq_list, dim=0)    # [N, 32, 384] fp16 (~600 MB RAM)
        pool_cache = torch.cat(pool_list, dim=0)  # [N, 384] fp16
        mask_cache = torch.cat(mask_list, dim=0)  # [N, 32] bool
        del txt_enc
        if device.type == "cuda":
            torch.cuda.empty_cache()
        print(f"✅ 文本向量预编码完成！seq={tuple(seq_cache.shape)} | pool={tuple(pool_cache.shape)}")

    pts_all = torch.from_numpy(pts_np)
    yup_all = torch.from_numpy(yup_np)
    N = len(pts_all)

    raster = OrientedPointCloudToVolume3D(res=48, sigma=1.05).to(device)
    vae = Shape3DVAE(latent_ch=16).to(device)
    vae_ckpt_p = save_dir / "vae_final.pt"

    # ---------------- STAGE 1: 3D SHAPE VAE ----------------
    if vae_ckpt_p.exists():
        vae.load_state_dict(torch.load(vae_ckpt_p, map_location=device, weights_only=False)["vae"])
        print(f"✅ 复用已训好的 3D Shape VAE: {vae_ckpt_p}")
    else:
        if args.init_vae and Path(args.init_vae).exists():
            vae.load_state_dict(torch.load(args.init_vae, map_location=device, weights_only=False)["vae"])
            print(f"🔄 从已有 VAE 热启动精调（适应 Objaverse 丰富造型！）: {args.init_vae}")
            vae_steps = max(400, vae_steps // 2)
        print(f"\n🚀 [Stage 1/2 · 3D Shape VAE] 参数={vae.num_parameters()/1e6:.2f}M | 步数={vae_steps} | Batch={bs}")
        opt = torch.optim.AdamW(vae.parameters(), lr=spec["vae_lr"], weight_decay=1e-4)
        vae.train()
        t0 = time.perf_counter()
        for step in range(1, vae_steps + 1):
            idx = torch.randint(0, N, (bs,))
            pts_b = pts_all[idx].to(device, non_blocking=True)
            yup_b = yup_all[idx].to(device, non_blocking=True)
            vol_b = raster(pts_b, is_y_up=yup_b, augment=True)

            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits, mu, logvar = vae(vol_b)
                loss, bce_v, dice_sim = vae_surface_loss(logits, vol_b, mu, logvar, kl_w=1e-4)

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vae.parameters(), 1.0)
            opt.step()

            if step == 1 or step % log_every == 0 or step == vae_steps:
                dt = time.perf_counter() - t0
                eta = (vae_steps - step) * (dt / step) / 60.0
                print(f"[VAE {step:4d}/{vae_steps}] loss={loss.item():.4f} | bce={bce_v:.4f} | surface_dice={dice_sim:.3f} | ETA≈{eta:.1f}min")

        torch.save({"vae": vae.state_dict(), "latent_ch": 16, "grid_res": 48}, vae_ckpt_p)
        print(f"💾 Stage 1 完成！3D Shape VAE 已保存: {vae_ckpt_p}\n")

    # Pre-encode all 3D shapes into compact [N, 216, 16] latent tensors!
    vae.eval()
    print(f"⚡ 正在将全部 {N:,} 个 3D 模型编码成 [216×16] 隐向量...")
    lat_list = []
    with torch.no_grad():
        for start in range(0, N, bs):
            pts_b = pts_all[start : start + bs].to(device)
            yup_b = yup_all[start : start + bs].to(device)
            vol_b = raster(pts_b, is_y_up=yup_b, augment=False)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                mu, _ = vae.encode(vol_b)
            lat_list.append(mu.float().flatten(2).transpose(1, 2).cpu())
    all_latents = torch.cat(lat_list, dim=0)
    latent_scale = float(all_latents.std().clamp(min=1e-4).item())
    all_latents = (all_latents / latent_scale).to(device)
    print(f"✅ 全部 {N:,} 个 3D 隐向量就绪！形状={tuple(all_latents.shape)} | latent_scale={latent_scale:.4f}")

    # ---------------- STAGE 2: TEXT CROSS-ATTENTION 3D-DiT ----------------
    cfg = TextDiT3DConfig(
        text_dim=text_dim,
        max_text_len=max_tlen,
        d_model=spec["d_model"],
        n_heads=spec["n_heads"],
        n_layers=spec["n_layers"],
        latent_scale=latent_scale,
        text_encoder_name=txt_enc_name,
    )
    dit = DiT3DTextFlow(cfg).to(device)
    ema_dit = copy.deepcopy(dit).eval()
    dit_latest_p = save_dir / "text_dit_latest.pt"
    dit_final_p = save_dir / "text_dit_final.pt"

    opt = torch.optim.AdamW(dit.parameters(), lr=spec["dit_lr"], weight_decay=0.02, betas=(0.9, 0.95))
    start_step = 0
    if dit_latest_p.exists() and not args.smoke_test:
        blob = torch.load(dit_latest_p, map_location=device, weights_only=False)
        dit.load_state_dict(blob["dit"])
        ema_dit.load_state_dict(blob["ema_dit"])
        if "optimizer" in blob:
            opt.load_state_dict(blob["optimizer"])
        start_step = int(blob.get("step", 0))
        print(f"🔄 从断点续训 Text-to-3D DiT: {dit_latest_p} (step={start_step})")

    print(f"\n🚀 [Stage 2/2 · 自由文字 Text-to-3D DiT Cross-Attention] 参数={dit.num_parameters()/1e6:.2f}M | 步数={dit_steps} | Batch={bs}")
    dit.train()
    t0 = time.perf_counter()
    ema_decay = 0.995

    for step in range(start_step + 1, dit_steps + 1):
        idx_cpu = torch.randint(0, N, (bs,))
        idx_gpu = idx_cpu.to(device)
        z0 = all_latents[idx_gpu]
        t_seq = seq_cache[idx_cpu].to(device, non_blocking=True)
        t_pool = pool_cache[idx_cpu].to(device, non_blocking=True)
        t_mask = mask_cache[idx_cpu].to(device, non_blocking=True)

        # 12% unconditional text dropout for strong Text Classifier-Free Guidance (CFG!)
        uncond_mask = torch.rand((bs,), device=device) < 0.12

        # Logit-Normal Flow Matching
        t = torch.sigmoid(torch.randn((bs,), device=device) * 0.85).clamp(1e-4, 1.0 - 1e-4)
        eps = torch.randn_like(z0)
        t_b = t.view(bs, 1, 1)
        z_t = (1.0 - t_b) * z0 + t_b * eps
        v_target = z0 - eps

        warmup = max(20, int(dit_steps * 0.04))
        if step <= warmup:
            cur_lr = spec["dit_lr"] * (step / warmup)
        else:
            prog = (step - warmup) / max(1, dit_steps - warmup)
            cur_lr = spec["dit_lr"] * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            v_pred = dit(z_t, t, t_seq, t_pool, t_mask, uncond_mask=uncond_mask)
            loss = F.mse_loss(v_pred.float(), v_target.float())

        opt.zero_grad(set_to_none=True)
        loss.backward()
        gnorm = float(torch.nn.utils.clip_grad_norm_(dit.parameters(), 1.0).item())
        opt.step()

        with torch.no_grad():
            for p_ema, p_cur in zip(ema_dit.parameters(), dit.parameters()):
                p_ema.mul_(ema_decay).add_(p_cur, alpha=1.0 - ema_decay)

        if step == start_step + 1 or step % log_every == 0 or step == dit_steps:
            dt = time.perf_counter() - t0
            done_s = max(1, step - start_step)
            eta = (dit_steps - step) * (dt / done_s) / 60.0
            vram = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            print(f"[Text-DiT3D {step:4d}/{dit_steps}] flow_loss={loss.item():.4f} | lr={cur_lr:.2e} | gnorm={gnorm:.2f} | PeakVRAM={vram:.1f}GB | ETA≈{eta:.1f}min")

        if step % args.save_every == 0 and step < dit_steps:
            torch.save({"config": asdict(cfg), "dit": dit.state_dict(), "ema_dit": ema_dit.state_dict(), "optimizer": opt.state_dict(), "step": step}, dit_latest_p)
            print(f"💾 已保存 Text-to-3D 断点 -> {dit_latest_p} (step={step})")

    torch.save({"config": asdict(cfg), "dit": dit.state_dict(), "ema_dit": ema_dit.state_dict(), "step": dit_steps}, dit_final_p)
    print(f"\n🎉 自由文字 Text-to-3D 扩散模型训练完成！权重保存在: {dit_final_p}")

    if args.smoke_test:
        ema_dit.eval()
        with torch.no_grad():
            z_gen, snaps = ema_dit.sample_ode_text(
                seq_cache[:1].float().to(device),
                pool_cache[:1].float().to(device),
                mask_cache[:1].to(device),
                steps=4, cfg_scale=3.0, seed=7, return_trajectory_steps=[0, 2, 4],
            )
            z_vol = (z_gen * cfg.latent_scale).transpose(1, 2).view(1, cfg.latent_ch, cfg.latent_res, cfg.latent_res, cfg.latent_res)
            vol = torch.sigmoid(vae.decode(z_vol))[0, 0].cpu().numpy()
        verts, faces = volume_to_mesh(vol, level=0.45)
        glb_p, obj_p = export_mesh_files(verts, faces, save_dir / "smoke_txt3d.glb", save_dir / "smoke_txt3d.obj")
        print(f"✅ TEXT-TO-3D DIFFUSION SMOKE TEST PASSED! verts={len(verts)}, faces={len(faces)}, glb={glb_p}, obj={obj_p}")


if __name__ == "__main__":
    main()
