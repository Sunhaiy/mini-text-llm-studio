"""
A6000 / Google Colab From-Scratch LLM Trainer (0.035B / 0.11B / 0.15B)
Uses the EXACT same Transformer architecture from Mini Text LLM Studio:
  Byte-Level BPE -> nn.Embedding -> RMSNorm -> RoPE + Causal FlashAttention -> SwiGLU -> Weight-Tied LM Head
Supports:
  1. Auto-download from Hugging Face: jingyaogong/minimind_dataset (pretrain_hq.jsonl + sft_mini_512.jsonl)
  2. Fast Rust Byte-Level BPE tokenizer training (16K / 32K vocab)
  3. Stage 1 Pretraining (streaming JSONL packing, BF16, FlashAttention, Cosine LR, auto-resume)
  4. Stage 2 SFT Chat Fine-Tuning (assistant-only loss masking so it learns clean multi-turn Chinese Q&A)
  5. Interactive streaming chat!

Example:
  python train_a6000.py --preset mid_110m --stage pretrain --save_dir ./runs/my_110m
  python train_a6000.py --preset mid_110m --stage sft      --save_dir ./runs/my_110m
  python train_a6000.py --preset mid_110m --stage chat     --save_dir ./runs/my_110m
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader


# =============================================================================
# 1. PRESETS (35M / 110M / 150M) — Exact Modern RoPE + RMSNorm + SwiGLU GPT
# =============================================================================
PRESETS = {
    "tiny_smoke": dict(d_model=128, n_heads=4, n_layers=2, max_seq_len=128, vocab_size=4096, batch_size=8, grad_accum=1, pretrain_lr=1e-3, sft_lr=3e-4),
    "small_35m": dict(d_model=512, n_heads=8, n_layers=8, max_seq_len=512, vocab_size=16384, batch_size=32, grad_accum=4, pretrain_lr=5e-4, sft_lr=1e-4),
    "mid_110m": dict(d_model=768, n_heads=12, n_layers=12, max_seq_len=512, vocab_size=16384, batch_size=32, grad_accum=4, pretrain_lr=3e-4, sft_lr=8e-5),
    "large_150m": dict(d_model=768, n_heads=12, n_layers=16, max_seq_len=512, vocab_size=32000, batch_size=24, grad_accum=6, pretrain_lr=2.5e-4, sft_lr=6e-5),
}

SPECIAL_TOKENS = ["<|pad|>", "<|bos|>", "<|eos|>", "<|user|>", "<|assistant|>"]
PAD_ID, BOS_ID, EOS_ID, USER_ID, ASST_ID = 0, 1, 2, 3, 4


@dataclass
class LLMConfig:
    vocab_size: int = 16384
    d_model: int = 768
    n_heads: int = 12
    n_layers: int = 12
    max_seq_len: int = 512
    dropout: float = 0.0

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_ff(self) -> int:
        raw = int(self.d_model * 8 / 3)
        return ((raw + 63) // 64) * 64


# =============================================================================
# 2. MODEL (Same Math as Canvas, Upgraded with Native FlashAttention SDPA!)
# =============================================================================
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x.float().pow(2).mean(dim=-1, keepdim=True)
        out = x.float() * torch.rsqrt(norm + self.eps)
        return (out * self.weight.float()).type_as(x)


def build_rope_cache(seq_len: int, d_head: int, device: torch.device, base: float = 10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, d_head, 2, device=device, dtype=torch.float32) / d_head))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, d_head]
    x_f = x.float()
    x1, x2 = x_f[..., 0::2], x_f[..., 1::2]
    c = cos.unsqueeze(0).unsqueeze(0)
    s = sin.unsqueeze(0).unsqueeze(0)
    out = torch.stack([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1).flatten(-2)
    return out.type_as(x)


class FlashCausalAttention(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.dropout = cfg.dropout
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ):
        B, T, D = x.shape
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        if past_kv is not None:
            k = torch.cat([past_kv[0], k], dim=2)
            v = torch.cat([past_kv[1], v], dim=2)
        present_kv = (k, v)

        # PyTorch 2.x native FlashAttention / Memory-Efficient SDPA
        is_causal = past_kv is None and T > 1
        y = F.scaled_dot_product_attention(
            q, k, v,
            attn_mask=None,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
        )
        y = y.transpose(1, 2).contiguous().view(B, T, D)
        return self.w_o(y), present_kv


class SwiGLU(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = FlashCausalAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(self, x, cos, sin, past_kv=None):
        a, pkv = self.attn(self.norm1(x), cos, sin, past_kv=past_kv)
        x = x + a
        x = x + self.ffn(self.norm2(x))
        return x, pkv


class FastMiniGPT(nn.Module):
    def __init__(self, cfg: LLMConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight  # Weight tying!

        self.apply(self._init_weights)
        # Scale residual output projections by 1/sqrt(2*L) for deep stability (GPT-2/Llama practice)
        for name, p in self.named_parameters():
            if name.endswith(("w_o.weight", "w_down.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)

    def _init_weights(self, m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def _get_rope(self, start: int, length: int, device: torch.device):
        needed = start + length
        if self.rope_cos is None or self.rope_cos.size(0) < needed or self.rope_cos.device != device:
            cap = max(self.cfg.max_seq_len, needed)
            self.rope_cos, self.rope_sin = build_rope_cache(cap, self.cfg.d_head, device)
        return self.rope_cos[start:needed], self.rope_sin[start:needed]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
    ):
        B, T = idx.shape
        past_len = past_kvs[0][0].size(2) if (past_kvs is not None and past_kvs[0] is not None) else 0
        cos, sin = self._get_rope(past_len, T, idx.device)

        x = self.tok_emb(idx)
        new_kvs = []
        for i, blk in enumerate(self.layers):
            pkv = past_kvs[i] if past_kvs is not None else None
            x, pkv_out = blk(x, cos, sin, past_kv=pkv)
            new_kvs.append(pkv_out)

        logits = self.lm_head(self.final_norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss, new_kvs

    @torch.no_grad()
    def generate_stream(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 256,
        temperature: float = 0.7,
        top_k: int = 40,
        top_p: float = 0.9,
        repetition_penalty: float = 1.1,
    ) -> Iterator[int]:
        self.eval()
        device = next(self.parameters()).device
        window = list(prompt_ids[-(self.cfg.max_seq_len - 1) :])
        idx = torch.tensor([window], dtype=torch.long, device=device)
        logits, _, past_kvs = self.forward(idx, past_kvs=None)
        cur_len = len(window)

        for _ in range(max_new_tokens):
            next_logits = logits[:, -1, :].float().clone()
            if repetition_penalty != 1.0:
                for tid in set(window[-64:]):
                    if next_logits[0, tid] > 0:
                        next_logits[0, tid] /= repetition_penalty
                    else:
                        next_logits[0, tid] *= repetition_penalty

            if temperature <= 1e-4:
                next_id = int(torch.argmax(next_logits, dim=-1).item())
            else:
                scaled = next_logits / temperature
                if top_k > 0:
                    k = min(top_k, scaled.size(-1))
                    v, _ = torch.topk(scaled, k)
                    scaled[scaled < v[:, [-1]]] = float("-inf")
                if 0.0 < top_p < 1.0:
                    sorted_logits, sorted_idx = torch.sort(scaled, descending=True)
                    cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                    remove = cum_probs > top_p
                    remove[..., 1:] = remove[..., :-1].clone()
                    remove[..., 0] = False
                    scaled.scatter_(1, sorted_idx, sorted_logits.masked_fill(remove, float("-inf")))
                probs = F.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            if next_id == EOS_ID:
                break
            yield next_id
            window.append(next_id)
            cur_len += 1
            if cur_len >= self.cfg.max_seq_len - 1:
                window = window[-(self.cfg.max_seq_len // 2) :]
                idx = torch.tensor([window], dtype=torch.long, device=device)
                logits, _, past_kvs = self.forward(idx, past_kvs=None)
                cur_len = len(window)
            else:
                step_idx = torch.tensor([[next_id]], dtype=torch.long, device=device)
                logits, _, past_kvs = self.forward(step_idx, past_kvs=past_kvs)


# =============================================================================
# 3. HUGGING FACE DATASET DOWNLOAD & FAST RUST BYTE-BPE TOKENIZER
# =============================================================================
def ensure_dataset_file(repo_id: str, filename: str, data_dir: Path) -> Path:
    data_dir.mkdir(parents=True, exist_ok=True)
    local_path = data_dir / filename
    if local_path.exists() and local_path.stat().st_size > 1024:
        print(f"✅ 数据集已存在: {local_path} ({local_path.stat().st_size / 1e6:.1f} MB)")
        return local_path
    from huggingface_hub import hf_hub_download
    print(f"⬇️ 正在从 Hugging Face 下载 {repo_id}/{filename} ...")
    downloaded = hf_hub_download(
        repo_id=repo_id,
        filename=filename,
        repo_type="dataset",
        local_dir=str(data_dir),
    )
    return Path(downloaded)


def extract_text_from_jsonl_obj(obj: dict) -> str:
    if "text" in obj and isinstance(obj["text"], str):
        return obj["text"]
    if "content" in obj and isinstance(obj["content"], str):
        return obj["content"]
    if "conversations" in obj and isinstance(obj["conversations"], list):
        return "\n".join(str(m.get("content", "")) for m in obj["conversations"])
    return ""


def load_or_train_tokenizer(tok_path: Path, pretrain_jsonl: Path, vocab_size: int, max_lines: int = 200_000):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        print(f"✅ 已加载分词器: {tok_path} (vocab={tok.get_vocab_size()})")
        return tok

    print(f"🔧 正在用 Rust Byte-Level BPE 训练 {vocab_size} 词表（采样前 {max_lines:,} 行）...")
    t0 = time.perf_counter()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=SPECIAL_TOKENS,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )

    def _line_iter():
        count = 0
        with open(pretrain_jsonl, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    txt = extract_text_from_jsonl_obj(json.loads(line))
                except Exception:
                    continue
                if txt:
                    yield txt
                    count += 1
                    if count >= max_lines:
                        break

    tok.train_from_iterator(_line_iter(), trainer=trainer)
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))
    print(f"✅ 分词器训练完成！词表={tok.get_vocab_size()}，耗时 {time.perf_counter() - t0:.1f}s -> {tok_path}")
    return tok


# =============================================================================
# 4. STREAMING PRETRAIN & SFT DATASETS (Zero RAM Blowup!)
# =============================================================================
class PretrainStreamDataset(IterableDataset):
    """Streams JSONL -> encodes -> packs tightly into [seq_len] blocks with <EOS> separators."""

    def __init__(self, jsonl_path: Path, tokenizer, seq_len: int, epochs: int = 1):
        self.jsonl_path = jsonl_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.epochs = epochs

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        w_id = worker_info.id if worker_info is not None else 0
        w_num = worker_info.num_workers if worker_info is not None else 1
        buf: List[int] = []
        need = self.seq_len + 1
        for _ in range(self.epochs):
            with open(self.jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
                for line_idx, line in enumerate(f):
                    if w_num > 1 and (line_idx % w_num) != w_id:
                        continue
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        txt = extract_text_from_jsonl_obj(json.loads(line))
                    except Exception:
                        continue
                    if not txt:
                        continue
                    ids = self.tokenizer.encode(txt).ids
                    buf.append(BOS_ID)
                    buf.extend(ids)
                    buf.append(EOS_ID)
                    while len(buf) >= need:
                        chunk = buf[:need]
                        del buf[: self.seq_len]
                        x = torch.tensor(chunk[:-1], dtype=torch.long)
                        y = torch.tensor(chunk[1:], dtype=torch.long)
                        yield x, y


class SFTStreamDataset(IterableDataset):
    """Streams MiniMind SFT conversations and masks user prompt tokens with -100 (assistant-only loss!)."""

    def __init__(self, jsonl_path: Path, tokenizer, seq_len: int, epochs: int = 2):
        self.jsonl_path = jsonl_path
        self.tokenizer = tokenizer
        self.seq_len = seq_len
        self.epochs = epochs

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        w_id = worker_info.id if worker_info is not None else 0
        w_num = worker_info.num_workers if worker_info is not None else 1
        nl_ids = self.tokenizer.encode("\n").ids
        for _ in range(self.epochs):
            with open(self.jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
                for line_idx, line in enumerate(f):
                    if w_num > 1 and (line_idx % w_num) != w_id:
                        continue
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        obj = json.loads(line)
                    except Exception:
                        continue
                    convs = obj.get("conversations") or obj.get("messages")
                    if not convs or not isinstance(convs, list):
                        continue

                    tokens: List[int] = [BOS_ID]
                    loss_mask: List[int] = [0]
                    for turn in convs:
                        role = str(turn.get("role") or turn.get("from") or "").lower()
                        content = str(turn.get("content") or turn.get("value") or "").strip()
                        if not content:
                            continue
                        c_ids = self.tokenizer.encode(content).ids
                        if role in ("user", "human"):
                            seg = [USER_ID] + nl_ids + c_ids + nl_ids
                            tokens.extend(seg)
                            loss_mask.extend([0] * len(seg))
                        elif role in ("assistant", "gpt", "bot"):
                            head = [ASST_ID] + nl_ids
                            body = c_ids + [EOS_ID] + nl_ids
                            tokens.extend(head + body)
                            loss_mask.extend([0] * len(head) + [1] * len(body))

                    if sum(loss_mask) < 2:
                        continue

                    tokens = tokens[: self.seq_len + 1]
                    loss_mask = loss_mask[: self.seq_len + 1]
                    # Pad to fixed seq_len for clean batching
                    pad_len = (self.seq_len + 1) - len(tokens)
                    if pad_len > 0:
                        tokens.extend([PAD_ID] * pad_len)
                        loss_mask.extend([0] * pad_len)

                    x = torch.tensor(tokens[:-1], dtype=torch.long)
                    y_raw = tokens[1:]
                    m_raw = loss_mask[1:]
                    y = torch.tensor([t if m == 1 else -100 for t, m in zip(y_raw, m_raw)], dtype=torch.long)
                    yield x, y


# =============================================================================
# 5. TRAINING LOOP (BF16 + Grad Accum + Cosine LR + Auto-Checkpoint + Live Demo)
# =============================================================================
def save_ckpt(path: Path, model: FastMiniGPT, optimizer, step: int, stage: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({
        "config": asdict(model.cfg),
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "stage": stage,
    }, tmp)
    tmp.replace(path)
    print(f"💾 已保存断点: {path} (step={step}, stage={stage})")


def sample_preview(model: FastMiniGPT, tokenizer, stage: str):
    if stage == "sft_3d":
        prompt_text = "生成一个蓝色火箭"
        nl = tokenizer.encode("\n").ids
        p_ids = [BOS_ID, USER_ID] + nl + tokenizer.encode(prompt_text).ids + nl + [ASST_ID] + nl
    elif stage == "sft":
        prompt_text = "你好，请介绍一下你自己。"
        nl = tokenizer.encode("\n").ids
        p_ids = [BOS_ID, USER_ID] + nl + tokenizer.encode(prompt_text).ids + nl + [ASST_ID] + nl
    else:
        prompt_text = "人工智能的发展"
        p_ids = [BOS_ID] + tokenizer.encode(prompt_text).ids

    out_ids = list(model.generate_stream(p_ids, max_new_tokens=160 if stage == "sft_3d" else 64, temperature=0.4 if stage == "sft_3d" else 0.7, top_k=30))
    ans = tokenizer.decode(out_ids, skip_special_tokens=True).replace("\n", " | ")
    print(f"   🗣️ 试写 [{prompt_text}] -> {ans}")


def run_train_stage(
    stage: str,
    model: FastMiniGPT,
    tokenizer,
    jsonl_path: Path,
    save_dir: Path,
    batch_size: int,
    grad_accum: int,
    lr: float,
    max_steps: int,
    epochs: int,
    save_every: int,
    log_every: int,
    resume_from: Optional[Path] = None,
    use_compile: bool = False,
    num_workers: int = 2,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raw_model = model.to(device)
    torch.set_float32_matmul_precision("high")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    use_bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda" and not use_bf16))

    # Weight decay only on 2D matrices (W_Q/K/V/O, SwiGLU, Emb), NOT on 1D RMSNorm weights
    decay_p = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_p = [p for n, p in raw_model.named_parameters() if p.requires_grad and p.ndim < 2]
    optimizer = torch.optim.AdamW(
        [{"params": decay_p, "weight_decay": 0.1}, {"params": nodecay_p, "weight_decay": 0.0}],
        lr=lr, betas=(0.9, 0.95), fused=(device.type == "cuda"),
    )

    start_step = 0
    if resume_from and resume_from.exists():
        blob = torch.load(resume_from, map_location=device, weights_only=False)
        raw_model.load_state_dict(blob["model"])
        if blob.get("stage") == stage and "optimizer" in blob:
            optimizer.load_state_dict(blob["optimizer"])
            start_step = int(blob.get("step", 0))
            print(f"🔄 从 {resume_from} 恢复 {stage} 训练 (step={start_step})")
        else:
            print(f"✅ 已加载预训练权重 {resume_from}，准备开启 {stage} 阶段！")

    train_model = raw_model
    if use_compile and device.type == "cuda" and hasattr(torch, "compile"):
        print("⚡ 正在启用 torch.compile 算子融合（第 1 步编译约需 20~40 秒，之后速度翻倍！）...")
        train_model = torch.compile(raw_model)

    ds = (
        PretrainStreamDataset(jsonl_path, tokenizer, raw_model.cfg.max_seq_len, epochs=epochs)
        if stage == "pretrain"
        else SFTStreamDataset(jsonl_path, tokenizer, raw_model.cfg.max_seq_len, epochs=epochs)
    )
    eff_workers = 0 if os.name == "nt" else max(0, num_workers)
    loader_kwargs = dict(batch_size=batch_size, num_workers=eff_workers, pin_memory=(device.type == "cuda"))
    if eff_workers > 0:
        loader_kwargs["prefetch_factor"] = 4
    loader = DataLoader(ds, **loader_kwargs)

    tokens_per_step = batch_size * grad_accum * raw_model.cfg.max_seq_len
    print(f"\n🚀 启动 [{stage.upper()}] | 设备={torch.cuda.get_device_name(0) if device.type=='cuda' else 'CPU'} | 精度={amp_dtype} | compile={use_compile} | workers={eff_workers}")
    print(f"   参数量={raw_model.num_parameters()/1e6:.2f}M | 每步={tokens_per_step:,} tokens | 目标步数={max_steps:,} | lr={lr}\n")

    ckpt_latest = save_dir / f"{stage}_latest.pt"
    step = start_step
    micro = 0
    accum_loss = 0.0
    t0 = time.perf_counter()
    tokens_since_log = 0

    train_model.train()
    optimizer.zero_grad(set_to_none=True)

    for xb, yb in loader:
        if step >= max_steps:
            break
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)

        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            _, loss, _ = train_model(xb, yb)
            loss_scaled = loss / grad_accum

        if scaler.is_enabled():
            scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()

        accum_loss += float(loss.item())
        tokens_since_log += int(xb.numel())
        micro += 1

        if micro % grad_accum != 0:
            continue

        step += 1
        # Cosine LR with 3% warmup
        warmup = max(20, int(max_steps * 0.03))
        if step <= warmup:
            cur_lr = lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, max_steps - warmup)
            cur_lr = lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        if scaler.is_enabled():
            scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
            scaler.step(optimizer)
            scaler.update()
        else:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0).item())
            optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        avg_loss = accum_loss / grad_accum
        accum_loss = 0.0

        if step == 1 or step % log_every == 0 or step == max_steps:
            dt = max(1e-4, time.perf_counter() - t0)
            tok_s = int(tokens_since_log / dt)
            vram = torch.cuda.memory_allocated() / 1e9 if device.type == "cuda" else 0.0
            eta_min = ((max_steps - step) * tokens_per_step / max(1, tok_s)) / 60.0
            print(
                f"[{stage.upper()} {step:5d}/{max_steps}] loss={avg_loss:.4f} | lr={cur_lr:.2e} | "
                f"gnorm={grad_norm:.2f} | {tok_s:,} tok/s | VRAM={vram:.1f}GB | ETA≈{eta_min:.1f}min"
            )
            t0 = time.perf_counter()
            tokens_since_log = 0

        if step % save_every == 0 or step == max_steps:
            save_ckpt(ckpt_latest, raw_model, optimizer, step, stage)
            sample_preview(raw_model, tokenizer, stage)
            train_model.train()

    save_ckpt(save_dir / f"{stage}_final.pt", raw_model, optimizer, step, stage)
    print(f"🎉 [{stage.upper()}] 完成！最终权重保存在: {save_dir / f'{stage}_final.pt'}")


# =============================================================================
# 6. INTERACTIVE CHAT
# =============================================================================
def run_chat(model: FastMiniGPT, tokenizer, ckpt_path: Path, temperature: float, top_k: int):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    model.load_state_dict(blob["model"])
    model.to(device).eval()
    nl = tokenizer.encode("\n").ids
    print(f"\n🤖 已加载 {ckpt_path} ({model.num_parameters()/1e6:.1f}M 参数)！输入 exit 退出。\n")
    history: List[int] = [BOS_ID]
    while True:
        user_msg = input("你: ").strip()
        if not user_msg or user_msg.lower() in ("exit", "quit"):
            break
        history.extend([USER_ID] + nl + tokenizer.encode(user_msg).ids + nl + [ASST_ID] + nl)
        print("模型: ", end="", flush=True)
        reply_ids: List[int] = []
        prev_txt = ""
        for tid in model.generate_stream(history, max_new_tokens=256, temperature=temperature, top_k=top_k):
            reply_ids.append(tid)
            cur_txt = tokenizer.decode(reply_ids, skip_special_tokens=True)
            print(cur_txt[len(prev_txt):], end="", flush=True)
            prev_txt = cur_txt
        print("\n")
        history.extend(reply_ids + [EOS_ID] + nl)
        if len(history) > model.cfg.max_seq_len:
            history = [BOS_ID] + history[-(model.cfg.max_seq_len // 2) :]


# =============================================================================
# 7. CLI ENTRY
# =============================================================================
def main():
    p = argparse.ArgumentParser(description="A6000 / Colab From-Scratch Chinese LLM Trainer")
    p.add_argument("--preset", choices=list(PRESETS.keys()), default="mid_110m")
    p.add_argument("--stage", choices=["pretrain", "sft", "sft_3d", "chat"], default="pretrain")
    p.add_argument("--repo_id", default="jingyaogong/minimind_dataset")
    p.add_argument("--pretrain_file", default="pretrain_t2t_mini.jsonl")
    p.add_argument("--sft_file", default="sft_t2t_mini.jsonl")
    p.add_argument("--data_dir", default="./dataset")
    p.add_argument("--save_dir", default="./runs/minimind_110m")
    p.add_argument("--max_steps", type=int, default=6000)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--resume", default=None)
    p.add_argument("--compile", action="store_true", help="Enable torch.compile kernel fusion for ~2x speedup on Ampere/Blackwell")
    p.add_argument("--num_workers", type=int, default=4, help="DataLoader background CPU prefetch workers")
    p.add_argument("--smoke_test", action="store_true", help="Run a 5-step local smoke test with synthetic JSONL")
    args = p.parse_args()

    spec = PRESETS["tiny_smoke" if args.smoke_test else args.preset]
    save_dir = Path(args.save_dir)
    data_dir = Path(args.data_dir)
    tok_path = save_dir / "tokenizer.json"

    if args.smoke_test:
        data_dir.mkdir(parents=True, exist_ok=True)
        pre_path = data_dir / "smoke_pretrain.jsonl"
        sft_path = data_dir / "smoke_sft.jsonl"
        sample_line = json.dumps({"text": "床前明月光，疑是地上霜。举头望明月，低头思故乡。人工智能让世界更精彩。"}, ensure_ascii=False)
        pre_path.write_text("\n".join([sample_line] * 80), encoding="utf-8")
        sft_line = json.dumps({"conversations": [{"role": "user", "content": "你好"}, {"role": "assistant", "content": "你好呀！我是从零训练的中文小模型。"}]}, ensure_ascii=False)
        sft_path.write_text("\n".join([sft_line] * 80), encoding="utf-8")
        tok = load_or_train_tokenizer(tok_path, pre_path, vocab_size=spec["vocab_size"], max_lines=100)
        cfg = LLMConfig(vocab_size=tok.get_vocab_size(), d_model=spec["d_model"], n_heads=spec["n_heads"], n_layers=spec["n_layers"], max_seq_len=spec["max_seq_len"])
        model = FastMiniGPT(cfg)
        run_train_stage("pretrain", model, tok, pre_path, save_dir, batch_size=4, grad_accum=1, lr=1e-3, max_steps=3, epochs=2, save_every=3, log_every=1)
        run_train_stage("sft", model, tok, sft_path, save_dir, batch_size=4, grad_accum=1, lr=3e-4, max_steps=3, epochs=2, save_every=3, log_every=1, resume_from=save_dir / "pretrain_final.pt")
        print("✅ SMOKE TEST PASSED!")
        return

    pre_path = ensure_dataset_file(args.repo_id, args.pretrain_file, data_dir)
    tok = load_or_train_tokenizer(tok_path, pre_path, vocab_size=spec["vocab_size"])

    cfg = LLMConfig(
        vocab_size=tok.get_vocab_size(),
        d_model=spec["d_model"],
        n_heads=spec["n_heads"],
        n_layers=spec["n_layers"],
        max_seq_len=spec["max_seq_len"],
    )
    model = FastMiniGPT(cfg)
    bs = args.batch_size or spec["batch_size"]
    ga = args.grad_accum or spec["grad_accum"]

    if args.stage == "pretrain":
        resume_p = Path(args.resume) if args.resume else (save_dir / "pretrain_latest.pt")
        run_train_stage(
            "pretrain", model, tok, pre_path, save_dir,
            batch_size=bs, grad_accum=ga, lr=args.lr or spec["pretrain_lr"],
            max_steps=args.max_steps, epochs=args.epochs,
            save_every=args.save_every, log_every=args.log_every,
            resume_from=resume_p if resume_p.exists() else None,
            use_compile=args.compile, num_workers=args.num_workers,
        )
    elif args.stage == "sft":
        sft_path = ensure_dataset_file(args.repo_id, args.sft_file, data_dir)
        default_init = save_dir / "sft_latest.pt" if (save_dir / "sft_latest.pt").exists() else (save_dir / "pretrain_final.pt")
        resume_p = Path(args.resume) if args.resume else default_init
        run_train_stage(
            "sft", model, tok, sft_path, save_dir,
            batch_size=bs, grad_accum=ga, lr=args.lr or spec["sft_lr"],
            max_steps=args.max_steps, epochs=args.epochs,
            save_every=args.save_every, log_every=args.log_every,
            resume_from=resume_p if resume_p.exists() else None,
            use_compile=args.compile, num_workers=args.num_workers,
        )
    elif args.stage == "sft_3d":
        from text3d_utils import build_mixed_3d_sft_jsonl
        sft_chat_path = data_dir / args.sft_file
        if not sft_chat_path.exists():
            try:
                sft_chat_path = ensure_dataset_file(args.repo_id, args.sft_file, data_dir)
            except Exception:
                sft_chat_path = None
        mix_path = data_dir / "sft_3d_mix.jsonl"
        build_mixed_3d_sft_jsonl(mix_path, num_3d_samples=45000, chat_sft_path=sft_chat_path, num_chat_samples=25000)
        default_init = save_dir / "sft_3d_latest.pt"
        if not default_init.exists():
            default_init = save_dir / "sft_final.pt"
        if not default_init.exists():
            default_init = save_dir / "pretrain_final.pt"
        resume_p = Path(args.resume) if args.resume else default_init
        run_train_stage(
            "sft_3d", model, tok, mix_path, save_dir,
            batch_size=bs, grad_accum=ga, lr=args.lr or 1.2e-4,
            max_steps=args.max_steps, epochs=args.epochs,
            save_every=args.save_every, log_every=args.log_every,
            resume_from=resume_p if resume_p.exists() else None,
            use_compile=args.compile, num_workers=args.num_workers,
        )
    elif args.stage == "chat":
        ckpt = Path(args.resume) if args.resume else (save_dir / "sft_final.pt")
        if not ckpt.exists():
            ckpt = save_dir / "pretrain_final.pt"
        run_chat(model, tok, ckpt, temperature=0.7, top_k=30)


if __name__ == "__main__":
    main()
