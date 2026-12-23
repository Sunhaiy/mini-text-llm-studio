"""
Step 4: Real PyTorch CUDA (RTX 4060) Training Loop with live telemetry callbacks.
"""
from __future__ import annotations
import math
import threading
import time
from typing import Callable, List, Optional

import torch

from .model import MiniTextGPT
from .tokenizer import CharTokenizer


class TextBatchSampler:
    """Packs corpus lines with <BOS> ... <EOS> into a flat token stream for fast GPU batching."""

    def __init__(self, texts: List[str], tokenizer: CharTokenizer, seq_len: int):
        if hasattr(tokenizer, "encode_corpus"):
            tokens = tokenizer.encode_corpus(texts)
        else:
            tokens = []
            for doc in texts:
                for line in doc.splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    tokens.extend(tokenizer.encode(line, add_bos=True, add_eos=True))
        if len(tokens) < 4:
            raise ValueError("有效语料太短，请至少输入一句话再训练。")
        self.total_tokens = len(tokens)

        # Repeat tiny corpora so sliding window always has enough tokens
        min_needed = max(seq_len + 2, 128)
        while len(tokens) < min_needed:
            tokens = tokens + tokens

        split = max(seq_len + 2, int(len(tokens) * 0.9))
        if len(tokens) - split < seq_len + 2:
            self.train_data = torch.tensor(tokens, dtype=torch.long)
            self.val_data = self.train_data
        else:
            self.train_data = torch.tensor(tokens[:split], dtype=torch.long)
            self.val_data = torch.tensor(tokens[split:], dtype=torch.long)
        self.seq_len = min(seq_len, len(self.train_data) - 2)

    def sample_batch(self, batch_size: int, device: torch.device, split: str = "train"):
        data = self.train_data if split == "train" else self.val_data
        max_start = len(data) - self.seq_len - 1
        starts = torch.randint(0, max(1, max_start), (batch_size,))
        x = torch.stack([data[i : i + self.seq_len] for i in starts]).to(device)
        y = torch.stack([data[i + 1 : i + 1 + self.seq_len] for i in starts]).to(device)
        return x, y


class TrainerEngine:
    def __init__(self):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.global_step = 0
        self.history: List[dict] = []

    def stop(self):
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.is_running = False

    def start(
        self,
        model: MiniTextGPT,
        tokenizer: CharTokenizer,
        texts: List[str],
        steps: int = 300,
        batch_size: int = 16,
        seq_len: int = 64,
        lr: float = 3e-3,
        sample_prompt: str = "",
        on_event: Optional[Callable[[dict], None]] = None,
    ):
        if self.is_running:
            raise RuntimeError("训练正在运行中，请先停止后再启动。")

        self._stop_event.clear()
        self.is_running = True
        total_chars = sum(len(t) for t in texts)

        def _worker():
            try:
                if on_event:
                    on_event({"type": "status", "phase": "encoding", "message": f"⏳ 正在对 {total_chars:,} 字语料做 BPE 分词打包..."})
                sampler = TextBatchSampler(texts, tokenizer, min(seq_len, model.cfg.max_seq_len))
                if self._stop_event.is_set():
                    if on_event:
                        on_event({"type": "done", "global_step": self.global_step, "stopped": True})
                    return
                if on_event:
                    on_event({"type": "status", "phase": "training", "message": f"🔥 分词完成（共 {sampler.total_tokens:,} Tokens），RTX 4060 正式开训！"})
                model.to(self.device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
                use_amp = self.device.type == "cuda"
                amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
                scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

                t0 = time.perf_counter()
                tokens_seen = 0
                log_every = max(1, min(5, steps // 40 or 1))
                sample_every = max(20, steps // 6)

                for s in range(1, steps + 1):
                    if self._stop_event.is_set():
                        break

                    # Cosine LR decay with 5% warmup
                    warmup = max(5, int(steps * 0.05))
                    if s <= warmup:
                        cur_lr = lr * (s / warmup)
                    else:
                        prog = (s - warmup) / max(1, steps - warmup)
                        cur_lr = lr * (0.1 + 0.45 * (1 + math.cos(math.pi * prog)))
                    for pg in optimizer.param_groups:
                        pg["lr"] = cur_lr

                    model.train()
                    xb, yb = sampler.sample_batch(batch_size, self.device, "train")
                    optimizer.zero_grad(set_to_none=True)

                    with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                        _, loss, _, _ = model(xb, yb)

                    if scaler.is_enabled():
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                        optimizer.step()

                    self.global_step += 1
                    tokens_seen += int(xb.numel())

                    if s == 1 or s % log_every == 0 or s == steps:
                        elapsed = max(1e-4, time.perf_counter() - t0)
                        tok_sec = int(tokens_seen / elapsed)

                        # Quick val loss check
                        model.eval()
                        with torch.no_grad():
                            vx, vy = sampler.sample_batch(min(batch_size, 8), self.device, "val")
                            with torch.amp.autocast(device_type=self.device.type, dtype=amp_dtype, enabled=use_amp):
                                _, vloss, _, _ = model(vx, vy)
                            val_loss = float(vloss.item())

                        vram_mb = int(torch.cuda.memory_allocated() / (1024 * 1024)) if self.device.type == "cuda" else 0
                        sample_text = None
                        if s == 1 or s % sample_every == 0 or s == steps:
                            p_ids = tokenizer.encode(sample_prompt, add_bos=True) if sample_prompt else [tokenizer.bos_id]
                            gen_ids = list(p_ids)
                            for tid, _ in model.generate_stream(p_ids, max_new_tokens=36, temperature=0.8, top_k=15, eos_id=tokenizer.eos_id):
                                if tid == tokenizer.eos_id:
                                    break
                                gen_ids.append(tid)
                            sample_text = tokenizer.decode(gen_ids, skip_special=True)

                        metric = {
                            "type": "step",
                            "step": s,
                            "total_steps": steps,
                            "global_step": self.global_step,
                            "train_loss": round(float(loss.item()), 4),
                            "val_loss": round(val_loss, 4),
                            "lr": round(cur_lr, 6),
                            "grad_norm": round(grad_norm, 3),
                            "tok_per_sec": tok_sec,
                            "vram_mb": vram_mb,
                            "sample_text": sample_text,
                        }
                        self.history.append(metric)
                        if len(self.history) > 600:
                            self.history.pop(0)
                        if on_event:
                            on_event(metric)

                if on_event:
                    on_event({"type": "done", "global_step": self.global_step, "stopped": self._stop_event.is_set()})
            except Exception as exc:
                if on_event:
                    on_event({"type": "error", "message": str(exc)})
            finally:
                self.is_running = False

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()
