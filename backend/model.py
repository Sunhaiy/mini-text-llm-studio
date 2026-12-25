"""
Step 3 & 5: Pure-Text Mini-GPT (PyTorch)
Modern decoder-only Transformer: RMSNorm + RoPE + Causal Self-Attention (KV Cache) + SwiGLU FFN.
Every tensor shape is annotated so you can trace every matrix multiplication.
"""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict
from typing import Generator, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int = 512
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 4
    max_seq_len: int = 256
    dropout: float = 0.05

    @property
    def d_head(self) -> int:
        return self.d_model // self.n_heads

    @property
    def d_ff(self) -> int:
        # LLaMA/Qwen SwiGLU convention: round(8/3 * d_model) aligned to 64
        raw = int(self.d_model * 8 / 3)
        return max(64, ((raw + 63) // 64) * 64)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["d_head"] = self.d_head
        d["d_ff"] = self.d_ff
        return d


class RMSNorm(nn.Module):
    """RMSNorm: x / sqrt(mean(x^2) + eps) * weight"""

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * rms * self.weight


def build_rope_cache(max_seq_len: int, d_head: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute RoPE cos/sin tables: [max_seq_len, d_head // 2]."""
    half = d_head // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, half, device=device, dtype=torch.float32) / half))
    pos = torch.arange(max_seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(pos, inv_freq)  # [max_seq_len, d_head // 2]
    return freqs.cos(), freqs.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply Rotary Positional Embedding to Q or K: [B, H, T, d_head]."""
    x_even = x[..., 0::2]
    x_odd = x[..., 1::2]
    cos = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)  # [1, 1, T, d_head/2]
    sin = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    out_even = x_even * cos - x_odd * sin
    out_odd = x_even * sin + x_odd * cos
    return torch.stack((out_even, out_odd), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        assert cfg.d_model % cfg.n_heads == 0, "d_model 必须能被 n_heads 整除"
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.w_q = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_k = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_v = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.w_o = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.attn_drop = nn.Dropout(cfg.dropout)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_attn: bool = False,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor], Optional[torch.Tensor]]:
        B, T, D = x.shape

        # 1. X @ W_Q, X @ W_K, X @ W_V -> [B, H, T, d_head]
        q = self.w_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # 2. Apply RoPE to Q and K
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)

        # 3. Append to KV Cache during autoregressive generation
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v)

        total_len = k.size(2)
        # 4. Scaled Dot-Product Attention: (Q @ K^T) / sqrt(d_head)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B, H, T, total_len]

        # 5. Causal mask (only needed when T > 1)
        if T > 1:
            q_pos = torch.arange(total_len - T, total_len, device=x.device).unsqueeze(1)
            k_pos = torch.arange(total_len, device=x.device).unsqueeze(0)
            causal_mask = k_pos > q_pos
            scores = scores.masked_fill(causal_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        attn_weights = F.softmax(scores, dim=-1)
        attn_out = torch.matmul(self.attn_drop(attn_weights), v)  # [B, H, T, d_head]

        # 6. Merge heads and project via W_O
        out = attn_out.transpose(1, 2).contiguous().view(B, T, D)
        out = self.w_o(out)
        return out, present_kv, (attn_weights if return_attn else None)


class SwiGLU(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.w_gate = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_up = nn.Linear(cfg.d_model, cfg.d_ff, bias=False)
        self.w_down = nn.Linear(cfg.d_ff, cfg.d_model, bias=False)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop(self.w_down(F.silu(self.w_gate(x)) * self.w_up(x)))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = SwiGLU(cfg)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        past_kv: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        return_attn: bool = False,
    ):
        attn_delta, present_kv, attn_w = self.attn(self.norm1(x), cos, sin, past_kv, return_attn)
        x = x + attn_delta
        x = x + self.ffn(self.norm2(x))
        return x, present_kv, attn_w


class MiniTextGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        # Native 3D Modality Encoder / Learnable 3D Output Slots / 3D Geometry Decoder Head
        self.enc_3d = nn.Linear(6, cfg.d_model, bias=False)      # PatchFeat [6] -> [D]
        self.slot_3d = nn.Parameter(torch.randn(6, cfg.d_model) * 0.08)  # 6 learnable 3D output query tokens
        self.dec_3d = nn.Linear(cfg.d_model, 6, bias=False)      # H_3d [D] -> [cx,cy,cz,sx,sy,sz]

        self.layers = nn.ModuleList([TransformerBlock(cfg) for _ in range(cfg.n_layers)])
        self.final_norm = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        # Weight tying: W_lm = W_tok^T
        self.lm_head.weight = self.tok_emb.weight

        self.apply(self._init_weights)
        # Slightly larger init for 3D projector so initial matrices are visually expressive
        nn.init.normal_(self.enc_3d.weight, mean=0.0, std=0.25)
        nn.init.normal_(self.dec_3d.weight, mean=0.0, std=0.25)
        self.register_buffer("rope_cos", None, persistent=False)
        self.register_buffer("rope_sin", None, persistent=False)

    def _init_weights(self, module: nn.Module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _get_rope(self, start: int, length: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        needed = start + length
        if self.rope_cos is None or self.rope_cos.size(0) < needed or self.rope_cos.device != device:
            cap = max(self.cfg.max_seq_len, needed)
            cos, sin = build_rope_cache(cap, self.cfg.d_head, device)
            self.rope_cos = cos
            self.rope_sin = sin
        return self.rope_cos[start:needed], self.rope_sin[start:needed]

    def num_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def architecture_summary(self) -> List[dict]:
        c = self.cfg
        return [
            {"module": "词表嵌入 nn.Embedding", "formula": "W_tok[token_ids] (直接查表，无需 One-Hot)", "shape": f"[{c.vocab_size} × {c.d_model}]", "params": c.vocab_size * c.d_model},
            {"module": "🧊 原生 3D 输入编码器 W_3d_in", "formula": "PatchFeat[6×6] @ W_3d_in[6×D] → X_3d[6×D]", "shape": f"[6 × {c.d_model}]", "params": 6 * c.d_model},
            {"module": "🧊 原生 3D 输出槽位 + 解码头 W_3d_out", "formula": "H_3d[6×D] @ W_3d_out[D×6] → Pred3D[6×6]", "shape": f"[{c.d_model} × 6] + 6×[{c.d_model}]", "params": 12 * c.d_model},
            {"module": f"注意力 Q/K/V/O (×{c.n_layers}层)", "formula": "X_norm @ W_Q/K/V, Out @ W_O", "shape": f"4 × [{c.d_model} × {c.d_model}] (H={c.n_heads}, d_k={c.d_head})", "params": c.n_layers * 4 * c.d_model * c.d_model},
            {"module": f"SwiGLU FFN (×{c.n_layers}层)", "formula": "(SiLU(xW_g) ⊙ xW_u) @ W_d", "shape": f"[{c.d_model} → {c.d_ff} → {c.d_model}]", "params": c.n_layers * 3 * c.d_model * c.d_ff},
            {"module": "RMSNorm 缩放向量", "formula": "x / rms(x) ⊙ γ", "shape": f"{2 * c.n_layers + 1} × [{c.d_model}]", "params": (2 * c.n_layers + 1) * c.d_model},
            {"module": "LM Head 输出头", "formula": "Norm(H) @ W_tokᵀ (权重共享)", "shape": f"[{c.d_model} × {c.vocab_size}]", "params": 0},
        ]

    def forward_embeds(self, x: torch.Tensor, return_attn: bool = False):
        """Run the exact same Transformer trunk on ANY unified [B, T_total, D] multimodal embeddings (Text + 3D!)."""
        B, T, _ = x.shape
        cos, sin = self._get_rope(0, T, x.device)
        last_attn = None
        for i, block in enumerate(self.layers):
            x, _, attn_w = block(x, cos, sin, past_kv=None, return_attn=(return_attn and i == len(self.layers) - 1))
            if attn_w is not None:
                last_attn = attn_w
        h_raw = x
        h_norm = self.final_norm(h_raw)
        logits = self.lm_head(h_norm)
        return h_raw, h_norm, logits, last_attn

    def forward(
        self,
        idx: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        past_kvs: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        return_attn: bool = False,
    ):
        B, T = idx.shape
        past_len = past_kvs[0][0].size(2) if (past_kvs is not None and past_kvs[0] is not None) else 0
        cos, sin = self._get_rope(past_len, T, idx.device)

        x = self.tok_emb(idx)  # [B, T, D]
        present_kvs = []
        last_attn = None
        for i, block in enumerate(self.layers):
            pkv = past_kvs[i] if past_kvs is not None else None
            x, pkv_out, attn_w = block(x, cos, sin, past_kv=pkv, return_attn=(return_attn and i == len(self.layers) - 1))
            present_kvs.append(pkv_out)
            if attn_w is not None:
                last_attn = attn_w

        h = self.final_norm(x)
        logits = self.lm_head(h)  # [B, T, V]

        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-100)
        return logits, loss, present_kvs, last_attn

    @torch.no_grad()
    def generate_stream(
        self,
        prompt_ids: List[int],
        max_new_tokens: int = 80,
        temperature: float = 0.8,
        top_k: int = 20,
        eos_id: int = 2,
        stop_on_eos: bool = True,
    ) -> Generator[Tuple[int, List[Tuple[int, float]]], None, None]:
        """Autoregressive streaming generation with KV Cache.
        Set max_new_tokens <= 0 for continuous generation (runs until caller stops, using sliding window KV refresh).
        """
        self.eval()
        device = next(self.parameters()).device
        if not prompt_ids:
            prompt_ids = [1]  # <BOS>
        window_ids = list(prompt_ids[-(self.cfg.max_seq_len - 1) :])

        # 1. Prefill stage
        idx = torch.tensor([window_ids], dtype=torch.long, device=device)
        logits, _, past_kvs, _ = self.forward(idx, past_kvs=None)
        cur_len = len(window_ids)

        generated = 0
        while max_new_tokens <= 0 or generated < max_new_tokens:
            next_logits = logits[:, -1, :].clone()  # [1, V]
            if not stop_on_eos and 0 <= eos_id < next_logits.size(-1):
                # Suppress <EOS> so continuous novel writing never stops early until user clicks Stop
                next_logits[:, eos_id] = float("-inf")

            if temperature <= 1e-4:
                probs = F.softmax(next_logits, dim=-1)
                next_id = int(torch.argmax(probs, dim=-1).item())
            else:
                scaled = next_logits / temperature
                if top_k > 0:
                    k_val = min(top_k, scaled.size(-1))
                    v, _ = torch.topk(scaled, k_val)
                    scaled[scaled < v[:, [-1]]] = float("-inf")
                probs = F.softmax(scaled, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            # Collect top-5 probabilities for live UI visualization
            top_p, top_i = torch.topk(probs[0], min(5, probs.size(-1)))
            top5 = [(int(i.item()), float(p.item())) for i, p in zip(top_i, top_p)]
            yield next_id, top5
            generated += 1
            window_ids.append(next_id)

            if stop_on_eos and next_id == eos_id:
                break

            if cur_len >= self.cfg.max_seq_len - 1:
                if max_new_tokens > 0:
                    break
                # Sliding window KV refresh for continuous generation: keep recent half of context and continue seamlessly
                keep = max(8, self.cfg.max_seq_len // 2)
                window_ids = window_ids[-keep:]
                idx = torch.tensor([window_ids], dtype=torch.long, device=device)
                logits, _, past_kvs, _ = self.forward(idx, past_kvs=None)
                cur_len = len(window_ids)
                continue

            # 2. Decode single token using KV Cache
            step_idx = torch.tensor([[next_id]], dtype=torch.long, device=device)
            logits, _, past_kvs, _ = self.forward(step_idx, past_kvs=past_kvs)
            cur_len += 1
