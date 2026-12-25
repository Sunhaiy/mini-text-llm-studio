"""
Native 3D Multimodal Transformer Trainer for Google Colab / RTX PRO 6000 / A6000!
Dataset (Auto-downloaded from Hugging Face, 435 MB, 12,311 REAL 3D models across 40 categories):
  - Msun/modelnet40 (modelnet40_ply_hdf5_2048.zip)

Architecture (Exact scaled-up version of the local whiteboard canvas!):
  1. Native 3D Input Encoder: 3D Point Cloud [N x 3] -> FPS 32 local 3D patches [32 x 6] -> MLP W_3d_in -> [32 x D]
  2. Shared Transformer Backbone: FastMiniGPT (loaded from your trained sft_final.pt!)
  3. Native 3D Output Decoder: 64 learnable 3D output slots [64 x D] -> MLP W_3d_out -> 512 3D surface points [512 x 3]
  4. Joint Training (2-4 min on 96GB Blackwell!):
     - Task A (3D Input -> Chinese/English Caption): Upload any .glb/.obj/.stl -> model tells you what 3D object it is!
     - Task B (3D Input -> 3D Reconstruction): Chamfer Distance Loss
     - Task C (One-Sentence Chinese/English Text -> Native 3D Output): Chamfer Distance Loss -> real .glb & .ply 3D file!
"""
from __future__ import annotations

import argparse
import io
import math
import random
import time
import zipfile
from dataclasses import asdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from train_a6000 import FastMiniGPT, LLMConfig, BOS_ID, EOS_ID, USER_ID, ASST_ID


# ModelNet40 official 40 categories with bilingual Chinese + English names
MODELNET40_ZH = [
    ("airplane", "飞机"), ("bathtub", "浴缸"), ("bed", "床"), ("bench", "长椅"),
    ("bookshelf", "书架"), ("bottle", "瓶子"), ("bowl", "碗"), ("car", "汽车"),
    ("chair", "椅子"), ("cone", "圆锥"), ("cup", "杯子"), ("curtain", "窗帘"),
    ("desk", "书桌"), ("door", "门"), ("dresser", "梳妆台"), ("flower_pot", "花盆"),
    ("glass_box", "玻璃盒"), ("guitar", "吉他"), ("keyboard", "键盘"), ("lamp", "台灯"),
    ("laptop", "笔记本电脑"), ("mantel", "壁炉架"), ("monitor", "显示器"), ("night_stand", "床头柜"),
    ("person", "人偶"), ("piano", "钢琴"), ("plant", "盆栽植物"), ("radio", "收音机"),
    ("range_hood", "油烟机"), ("sink", "洗手池"), ("sofa", "沙发"), ("stairs", "楼梯"),
    ("stool", "凳子"), ("table", "桌子"), ("tent", "帐篷"), ("toilet", "马桶"),
    ("tv_stand", "电视柜"), ("vase", "花瓶"), ("wardrobe", "衣柜"), ("xbox", "游戏机"),
]

PROMPT_TPL_GEN = [
    "生成一个{zh}",
    "帮我做一个3D{zh}",
    "生成{zh}的3D模型",
    "画一个{zh}",
    "{zh}",
    "generate a 3d {en}",
    "{en}",
]


# =============================================================================
# 1. NATIVE 3D MULTIMODAL WRAPPER AROUND YOUR TRAINED FastMiniGPT
# =============================================================================
class Native3DOMniGPT(nn.Module):
    def __init__(self, base_llm: FastMiniGPT, n_in_patches: int = 32, n_out_slots: int = 64, pts_per_slot: int = 8):
        super().__init__()
        self.llm = base_llm
        d = base_llm.cfg.d_model
        self.n_in_patches = n_in_patches
        self.n_out_slots = n_out_slots
        self.pts_per_slot = pts_per_slot  # 64 * 8 = 512 predicted 3D surface points!

        # Native 3D Input Encoder: [B, 32, 6] (cx,cy,cz,sx,sy,sz) -> [B, 32, D]
        self.enc_3d = nn.Sequential(
            nn.Linear(6, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        # Learnable 3D Output Query Slots: [64, D]
        self.slot_3d = nn.Parameter(torch.randn(n_out_slots, d) * 0.04)
        # Native 3D Output Decoder: [B, 64, D] -> [B, 64, pts_per_slot * 3] -> [B, 512, 3]
        self.dec_3d = nn.Sequential(
            nn.Linear(d, d),
            nn.SiLU(),
            nn.Linear(d, pts_per_slot * 3),
        )

    def forward_embeds(self, x: torch.Tensor):
        B, T, _ = x.shape
        cos, sin = self.llm._get_rope(0, T, x.device)
        for blk in self.llm.layers:
            x, _ = blk(x, cos, sin, past_kv=None)
        h = self.llm.final_norm(x)
        logits = self.llm.lm_head(h)
        return h, logits

    def encode_3d_patches(self, patches: torch.Tensor) -> torch.Tensor:
        return self.enc_3d(patches)

    def decode_3d_points(self, h_slots: torch.Tensor) -> torch.Tensor:
        B, S, _ = h_slots.shape
        raw = self.dec_3d(h_slots)  # [B, S, pts_per_slot*3]
        return torch.tanh(raw).view(B, S * self.pts_per_slot, 3)

    def text_to_3d(self, prompt_ids: torch.Tensor) -> torch.Tensor:
        """One-sentence text [B, T] -> Native 3D surface point cloud [B, 512, 3]!"""
        B = prompt_ids.size(0)
        x_txt = self.llm.tok_emb(prompt_ids)
        slots = self.slot_3d.unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([x_txt, slots], dim=1)
        h, _ = self.forward_embeds(x)
        return self.decode_3d_points(h[:, -self.n_out_slots :, :])

    def reconstruct_3d(self, patches: torch.Tensor) -> torch.Tensor:
        """Native 3D input patches [B, 32, 6] -> Reconstructed 3D points [B, 512, 3]!"""
        B = patches.size(0)
        x_in = self.encode_3d_patches(patches)
        slots = self.slot_3d.unsqueeze(0).expand(B, -1, -1)
        x = torch.cat([x_in, slots], dim=1)
        h, _ = self.forward_embeds(x)
        return self.decode_3d_points(h[:, -self.n_out_slots :, :])

    @torch.no_grad()
    def describe_3d(self, patches: torch.Tensor, tokenizer, max_new: int = 40) -> str:
        """Native 3D input [1, 32, 6] -> Chinese text description!"""
        self.eval()
        device = patches.device
        nl = tokenizer.encode("\n").ids
        ask_ids = [BOS_ID, USER_ID] + nl + tokenizer.encode("这个3D模型是什么？").ids + nl + [ASST_ID] + nl
        cur_ids = list(ask_ids)
        x_3d = self.encode_3d_patches(patches)  # [1, 32, D]
        out_ids: List[int] = []
        for _ in range(max_new):
            idx_t = torch.tensor([cur_ids], dtype=torch.long, device=device)
            x = torch.cat([x_3d, self.llm.tok_emb(idx_t)], dim=1)
            _, logits = self.forward_embeds(x)
            next_id = int(torch.argmax(logits[:, -1, :], dim=-1).item())
            if next_id == EOS_ID:
                break
            out_ids.append(next_id)
            cur_ids.append(next_id)
        return tokenizer.decode(out_ids, skip_special_tokens=True).strip()


def chamfer_distance(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Exact differentiable Bidirectional Chamfer Distance between [B, N, 3] and [B, M, 3]."""
    dist_mat = torch.cdist(pred.float(), target.float(), p=2)  # [B, N, M]
    min_p2t = dist_mat.min(dim=2).values.mean(dim=1)  # [B]
    min_t2p = dist_mat.min(dim=1).values.mean(dim=1)  # [B]
    return (min_p2t + min_t2p).mean()


# =============================================================================
# 2. FAST 3D POINT CLOUD -> 32 PATCHES & 3D FILE (.GLB/.OBJ/.PLY) CONVERSION
# =============================================================================
def points_to_patches_32(pts: np.ndarray, k: int = 32) -> np.ndarray:
    """Convert any [N, 3] point cloud into K=32 spatial 3D patches [32, 6] = [cx,cy,cz,sx,sy,sz]."""
    pts = np.asarray(pts, dtype=np.float32)
    # Normalize into [-0.9, 0.9]^3
    pmin, pmax = pts.min(axis=0), pts.max(axis=0)
    center = (pmin + pmax) / 2.0
    scale = float(np.max(pmax - pmin)) or 1.0
    pts = (pts - center) / (scale / 1.8)

    # Subsample 256 points for ultra-fast FPS anchor selection
    n = len(pts)
    sub = pts[np.linspace(0, n - 1, min(n, 256), dtype=int)]
    chosen = [0]
    dists = np.full(len(sub), np.inf, dtype=np.float32)
    for _ in range(1, min(k, len(sub))):
        d = np.sum((sub - sub[chosen[-1]]) ** 2, axis=1)
        dists = np.minimum(dists, d)
        chosen.append(int(np.argmax(dists)))
    centers = sub[chosen]

    # Assign all points to nearest center
    diff = pts[:, None, :] - centers[None, :, :]
    labels = np.argmin(np.sum(diff ** 2, axis=2), axis=1)

    patches = np.zeros((k, 6), dtype=np.float32)
    for ci in range(k):
        mask = labels == (ci % len(centers))
        grp = pts[mask] if np.any(mask) else pts[:1]
        bmin, bmax = grp.min(axis=0), grp.max(axis=0)
        patches[ci, :3] = (bmin + bmax) / 2.0
        patches[ci, 3:] = np.maximum(0.05, bmax - bmin)
    # Deterministic spatial sort (Y desc, X asc, Z asc)
    order = np.lexsort((patches[:, 2], patches[:, 0], -np.round(patches[:, 1], 1)))
    return patches[order]


def mesh_file_to_points_and_patches(file_path: str | Path, n_pts: int = 512) -> Tuple[np.ndarray, np.ndarray]:
    """Load ANY real .glb / .obj / .stl / .ply file -> normalized [512, 3] points + [32, 6] patches."""
    import trimesh

    loaded = trimesh.load(str(file_path))
    if isinstance(loaded, trimesh.Scene):
        geoms = [g for g in loaded.geometry.values() if isinstance(g, trimesh.Trimesh) and len(g.vertices) > 0]
        if not geoms:
            raise ValueError("该 3D 文件未包含有效网格")
        mesh = trimesh.util.concatenate(geoms)
    elif isinstance(loaded, trimesh.Trimesh):
        mesh = loaded
    elif isinstance(loaded, trimesh.PointCloud):
        pts = np.asarray(loaded.vertices, dtype=np.float32)
        idx = np.linspace(0, len(pts) - 1, n_pts, dtype=int)
        pts = pts[idx]
        pmin, pmax = pts.min(axis=0), pts.max(axis=0)
        pts = (pts - (pmin + pmax) / 2.0) / ((float(np.max(pmax - pmin)) or 1.0) / 1.8)
        return pts, points_to_patches_32(pts, 32)
    else:
        raise ValueError(f"不支持的 3D 对象类型: {type(loaded)}")

    if len(mesh.faces) > 0:
        pts, _ = trimesh.sample.sample_surface(mesh, n_pts)
    else:
        v = np.asarray(mesh.vertices, dtype=np.float32)
        pts = v[np.linspace(0, len(v) - 1, n_pts, dtype=int)]

    pts = np.asarray(pts, dtype=np.float32)
    pmin, pmax = pts.min(axis=0), pts.max(axis=0)
    pts = (pts - (pmin + pmax) / 2.0) / ((float(np.max(pmax - pmin)) or 1.0) / 1.8)
    return pts, points_to_patches_32(pts, 32)


def export_points_to_glb(pts: np.ndarray, out_glb: str | Path, radius: float = 0.042) -> str:
    """Convert predicted [512, 3] 3D surface points into a smooth colored .GLB 3D model (height-shaded!)."""
    import trimesh

    pts = np.asarray(pts, dtype=np.float32)
    # Build height-gradient cyan->blue->purple colors so 3D depth pops cleanly in any viewer
    y_norm = (pts[:, 1] - pts[:, 1].min()) / max(1e-5, float(pts[:, 1].max() - pts[:, 1].min()))
    base_sph = trimesh.creation.icosphere(subdivisions=1, radius=radius)
    bv = base_sph.vertices
    bf = base_sph.faces
    nv = len(bv)

    all_v = []
    all_f = []
    all_c = []
    for i, (px, py, pz) in enumerate(pts):
        all_v.append(bv + np.array([px, py, pz], dtype=np.float32))
        all_f.append(bf + i * nv)
        t = float(y_norm[i])
        r = int(45 + 140 * t)
        g = int(175 + 60 * (1.0 - abs(t - 0.5) * 2))
        b = int(245 - 35 * t)
        all_c.append(np.tile(np.array([r, g, b, 255], dtype=np.uint8), (nv, 1)))

    mesh = trimesh.Trimesh(
        vertices=np.vstack(all_v),
        faces=np.vstack(all_f),
        vertex_colors=np.vstack(all_c),
        process=False,
    )
    out_p = Path(out_glb)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    mesh.export(str(out_p))
    return str(out_p)


def export_points_to_ply(pts: np.ndarray, out_ply: str | Path) -> str:
    """Export raw predicted [512, 3] point cloud to standard .ply file."""
    out_p = Path(out_ply)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "ply", "format ascii 1.0", f"element vertex {len(pts)}",
        "property float x", "property float y", "property float z", "end_header",
    ]
    for x, y, z in pts:
        lines.append(f"{x:.5f} {y:.5f} {z:.5f}")
    out_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(out_p)


# =============================================================================
# 3. DOWNLOAD & LOAD REAL HUGGING FACE MODELNET40 (12,311 3D MODELS, 435 MB!)
# =============================================================================
def load_modelnet40_hf(data_dir: Path, max_samples: int = 12000) -> Tuple[np.ndarray, np.ndarray]:
    """Download Msun/modelnet40 (435 MB) from Hugging Face and return (points [N, 512, 3], labels [N])."""
    import h5py
    from huggingface_hub import hf_hub_download

    data_dir.mkdir(parents=True, exist_ok=True)
    zip_path = data_dir / "modelnet40_ply_hdf5_2048.zip"
    extract_dir = data_dir / "modelnet40_ply_hdf5_2048"

    if not extract_dir.exists():
        if not zip_path.exists():
            print("⬇️ 正在从 Hugging Face 下载真实 3D 数据集 Msun/modelnet40 (435 MB，含 12,311 个真 3D 模型)...")
            downloaded = hf_hub_download(
                repo_id="Msun/modelnet40",
                filename="modelnet40_ply_hdf5_2048.zip",
                repo_type="dataset",
                local_dir=str(data_dir),
            )
            zip_path = Path(downloaded)
        print("📦 正在解压 ModelNet40 3D 点云...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(data_dir)

    h5_files = sorted(extract_dir.glob("ply_data_train*.h5")) + sorted(extract_dir.glob("ply_data_test*.h5"))
    if not h5_files:
        h5_files = sorted(data_dir.rglob("*.h5"))
    if not h5_files:
        raise FileNotFoundError(f"在 {data_dir} 下未找到 ModelNet40 .h5 文件")

    all_pts, all_lbl = [], []
    for hf in h5_files:
        with h5py.File(hf, "r") as f:
            pts = f["data"][:, :512, :].astype(np.float32)  # take 512 uniformly shuffled surface points!
            lbl = f["label"][:].reshape(-1).astype(np.int64)
            all_pts.append(pts)
            all_lbl.append(lbl)

    pts_arr = np.concatenate(all_pts, axis=0)[:max_samples]
    lbl_arr = np.concatenate(all_lbl, axis=0)[:max_samples]
    print(f"✅ 已加载 ModelNet40 真实 3D 数据集：{len(pts_arr):,} 个 3D 模型（40 类常见物体，每模型 512 表面点）！")
    return pts_arr, lbl_arr


# =============================================================================
# 4. MAIN TRAINING LOOP ON 96GB BLACKWELL / A6000
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="Train Native 3D Input + Output Multimodal LLM on ModelNet40")
    p.add_argument("--save_dir", required=True, help="Directory with tokenizer.json & sft_final.pt")
    p.add_argument("--base_ckpt", default=None, help="Optional explicit base LLM checkpoint")
    p.add_argument("--data_dir", default="./dataset_3d")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.smoke_test:
        from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tok.decoder = decoders.ByteLevel()
        tr = trainers.BpeTrainer(vocab_size=512, special_tokens=["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
        tok.train_from_iterator([f"生成一个{zh} {en} 这个3D模型是什么？这是一个3D{zh}。" for en, zh in MODELNET40_ZH] * 10, trainer=tr)
        cfg = LLMConfig(vocab_size=tok.get_vocab_size(), d_model=128, n_heads=4, n_layers=2, max_seq_len=256)
        omni = Native3DOMniGPT(FastMiniGPT(cfg)).to(device)
        pts_arr = np.random.uniform(-0.6, 0.6, size=(32, 512, 3)).astype(np.float32)
        lbl_arr = np.arange(32) % 40
        args.steps = 3
        args.batch_size = 8
        args.save_every = 3
    else:
        from tokenizers import Tokenizer
        tok_path = save_dir / "tokenizer.json"
        if not tok_path.exists():
            raise FileNotFoundError(f"找不到分词器 {tok_path}，请先跑完文本预训练/SFT 或指定正确 --save_dir")
        tok = Tokenizer.from_file(str(tok_path))

        ckpt_p = Path(args.base_ckpt) if args.base_ckpt else (save_dir / "sft_final.pt")
        for fb in ("sft_latest.pt", "pretrain_final.pt", "pretrain_latest.pt"):
            if not ckpt_p.exists():
                ckpt_p = save_dir / fb
        if not ckpt_p.exists():
            raise FileNotFoundError(f"在 {save_dir} 找不到基础文字权重 .pt")

        blob = torch.load(ckpt_p, map_location=device, weights_only=False)
        cfg = LLMConfig(**blob["config"])
        base_llm = FastMiniGPT(cfg)
        base_llm.load_state_dict(blob["model"])
        omni = Native3DOMniGPT(base_llm).to(device)
        print(f"✅ 已加载你的文本基座权重: {ckpt_p.name} ({base_llm.num_parameters()/1e6:.1f}M) + 挂载原生 3D 编码/解码头！")

        pts_arr, lbl_arr = load_modelnet40_hf(Path(args.data_dir))

    # Precompute 32-patch inputs for fast GPU training
    print("⚙️ 正在将真实 3D 点云打包为 32 局部 3D 块（约 10~20 秒，只需一次）...")
    t_pre = time.perf_counter()
    cache_p = Path(args.data_dir) / f"patches32_{len(pts_arr)}.npy"
    if not args.smoke_test and cache_p.exists():
        patches_arr = np.load(cache_p)
    else:
        patches_arr = np.stack([points_to_patches_32(p, 32) for p in pts_arr], axis=0)
        if not args.smoke_test:
            cache_p.parent.mkdir(parents=True, exist_ok=True)
            np.save(cache_p, patches_arr)
    print(f"✅ 3D 块打包完成: {patches_arr.shape} ({time.perf_counter() - t_pre:.1f}s)")

    # Pre-encode prompt & caption token sequences for all 40 classes
    nl = tok.encode("\n").ids
    ask_prefix = [BOS_ID, USER_ID] + nl + tok.encode("这个3D模型是什么？").ids + nl + [ASST_ID] + nl
    class_prompts = []
    class_captions = []
    for en, zh in MODELNET40_ZH:
        p_variants = [
            [BOS_ID, USER_ID] + nl + tok.encode(t.format(zh=zh, en=en)).ids + nl + [ASST_ID] + nl
            for t in PROMPT_TPL_GEN
        ]
        class_prompts.append(p_variants)
        ans = tok.encode(f"这是一个3D{zh}（{en}）。").ids + [EOS_ID]
        class_captions.append((ask_prefix, ans))

    # Higher LR for new 3D encoder/decoder heads, gentle LR for pretrained LLM backbone
    head_params = list(omni.enc_3d.parameters()) + [omni.slot_3d] + list(omni.dec_3d.parameters())
    llm_params = list(omni.llm.parameters())
    optimizer = torch.optim.AdamW([
        {"params": head_params, "lr": args.lr * 3.0, "weight_decay": 0.01},
        {"params": llm_params, "lr": args.lr * 0.4, "weight_decay": 0.05},
    ], betas=(0.9, 0.95))

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    N = len(pts_arr)
    rng = random.Random(42)

    print(f"\n🚀 启动原生 3D 多模态联合训练 | 设备={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} | 步数={args.steps} | batch={args.batch_size}\n")
    t0 = time.perf_counter()

    for step in range(1, args.steps + 1):
        omni.train()
        idx_np = np.random.randint(0, N, size=args.batch_size)
        gt_pts = torch.from_numpy(pts_arr[idx_np]).to(device)         # [B, 512, 3]
        in_patches = torch.from_numpy(patches_arr[idx_np]).to(device) # [B, 32, 6]
        lbls = lbl_arr[idx_np]

        # Build padded batch of Text->3D prompts
        p_list = [rng.choice(class_prompts[int(c)]) for c in lbls]
        max_p = max(len(s) for s in p_list)
        p_t = torch.tensor([s + [0] * (max_p - len(s)) for s in p_list], dtype=torch.long, device=device)

        # Build padded batch of 3D->Text captions (mask user question with -100!)
        cap_in_list, cap_tgt_list = [], []
        for c in lbls:
            q_ids, a_ids = class_captions[int(c)]
            full = q_ids + a_ids
            cap_in_list.append(full[:-1])
            cap_tgt_list.append([-100] * (len(q_ids) - 1) + a_ids)
        max_c = max(len(s) for s in cap_in_list)
        c_in = torch.tensor([s + [0] * (max_c - len(s)) for s in cap_in_list], dtype=torch.long, device=device)
        c_tgt = torch.tensor([s + [-100] * (max_c - len(s)) for s in cap_tgt_list], dtype=torch.long, device=device)

        # Cosine LR schedule
        prog = step / max(1, args.steps)
        lr_mul = 0.1 + 0.45 * (1.0 + math.cos(math.pi * prog))
        optimizer.param_groups[0]["lr"] = args.lr * 3.0 * lr_mul
        optimizer.param_groups[1]["lr"] = args.lr * 0.4 * lr_mul

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            # Task 1: One-Sentence Text -> Native 3D Point Cloud Output (Chamfer Loss!)
            pred_t23d = omni.text_to_3d(p_t)
            loss_t23d = chamfer_distance(pred_t23d, gt_pts)

            # Task 2: Native 3D Input -> 3D Reconstruction (Chamfer Loss!)
            pred_recon = omni.reconstruct_3d(in_patches)
            loss_recon = chamfer_distance(pred_recon, gt_pts)

            # Task 3: Native 3D Input -> Chinese/English Caption (CE Loss!)
            x_3d = omni.encode_3d_patches(in_patches)
            x_cap = torch.cat([x_3d, omni.llm.tok_emb(c_in)], dim=1)
            _, logits_cap = omni.forward_embeds(x_cap)
            logits_txt = logits_cap[:, omni.n_in_patches :, :]
            loss_cap = F.cross_entropy(logits_txt.reshape(-1, logits_txt.size(-1)), c_tgt.reshape(-1), ignore_index=-100)

            loss = 1.5 * loss_t23d + 1.0 * loss_recon + 0.15 * loss_cap

        loss.backward()
        torch.nn.utils.clip_grad_norm_(omni.parameters(), 1.5)
        optimizer.step()

        if step == 1 or step % 50 == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            eta_s = (elapsed / step) * (args.steps - step)
            print(
                f"[3D-OMNI {step:4d}/{args.steps}] total={loss.item():.4f} | "
                f"文生3D={loss_t23d.item():.4f} | 3D重建={loss_recon.item():.4f} | "
                f"看3D说话={loss_cap.item():.4f} | ETA≈{eta_s/60:.1f}min"
            )

        if step % args.save_every == 0 or step == args.steps:
            out_ckpt = save_dir / ("omni_3d_final.pt" if step == args.steps else "omni_3d_latest.pt")
            torch.save({
                "llm_config": asdict(omni.llm.cfg),
                "n_in_patches": omni.n_in_patches,
                "n_out_slots": omni.n_out_slots,
                "pts_per_slot": omni.pts_per_slot,
                "state_dict": omni.state_dict(),
                "step": step,
            }, out_ckpt)
            print(f"💾 已保存原生 3D 多模态权重: {out_ckpt}")

    if args.smoke_test:
        # Verify GLB & PLY export too!
        pred_sample = omni.text_to_3d(p_t[:1])[0].detach().cpu().numpy()
        g = export_points_to_glb(pred_sample, save_dir / "smoke_out.glb")
        pl = export_points_to_ply(pred_sample, save_dir / "smoke_out.ply")
        print(f"✅ NATIVE 3D COLAB SMOKE TEST PASSED! glb={Path(g).stat().st_size}B ply={Path(pl).stat().st_size}B")


if __name__ == "__main__":
    main()
