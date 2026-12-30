"""
High-Quality Multi-Part Blender (`bpy`) 3D Modeling LLM Fine-Tuner (BF16 LoRA on Qwen2.5-Coder-7B-Instruct)
Designed specifically for Google Colab A100-SXM4-40GB (~25-28 GB VRAM, ~15-18 mins, ZERO bitsandbytes bugs!):
  - Strictly filters OUT lazy 1-cube / <18-line tutorial scripts!
  - Keeps ONLY rich multi-part 3D Blender `bpy` scripts (furniture, cabins, vehicles, dioramas, props)
  - Supports BOTH Chinese & English prompts natively
  - Pure PyTorch BF16 + PEFT LoRA loop (version-proof across transformers/peft versions!)
"""
from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset, DataLoader
from huggingface_hub import hf_hub_download


SYSTEM_PROMPT = (
    "You are an expert Blender 4.0 Python (bpy) 3D modeling engineer. "
    "Given a user's Chinese or English description, write a complete, self-contained, executable "
    "Blender Python (`bpy`) script inside a single ```python ... ``` block that builds a detailed, "
    "well-proportioned multi-part 3D model with clean geometry and Principled BSDF materials. "
    "Always clear default objects first, never call render or file-save/export ops, and use Blender 4.0 compatible APIs."
)


def _clean_str(val) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    if len(s) >= 2 and s[0] == '"' and s[-1] == '"':
        try:
            decoded = json.loads(s)
            if isinstance(decoded, str):
                s = decoded.strip()
        except Exception:
            s = s[1:-1].strip()
    return s


def _strip_code_fence(code: str) -> str:
    code = code.strip()
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", code, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    return code


def _is_rich_multipart_bpy(code: str) -> bool:
    """Strict quality filter: reject lazy 1-cube/short scripts, keep rich multi-part 3D modeling scripts."""
    if not code or "bpy" not in code:
        return False
    lines = [ln for ln in code.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    if len(lines) < 18 or len(code) < 480 or len(code) > 7200:
        return False
    # Must contain real geometry creation (not just UI/camera/render boilerplate)
    geom_hits = len(re.findall(
        r"(primitive_\w+_add|bmesh\.|from_pydata|ops\.curve\.|modifiers\.new|ops\.mesh\.)",
        code,
    ))
    if geom_hits < 2:
        return False
    # Reject single-cube scripts that have no loops, no functions, no bmesh, and only 1 primitive call
    prim_calls = len(re.findall(r"primitive_\w+_add", code))
    has_loop_or_fn = bool(re.search(r"\b(for |def |bmesh|from_pydata)\b", code))
    if prim_calls <= 1 and not has_loop_or_fn:
        return False
    return True


def _clean_bpy_for_blender4(code: str) -> str:
    """Normalize common Blender 3.x Principled BSDF socket names to Blender 4.0 and strip render/save lines."""
    out_lines = []
    for ln in code.splitlines():
        low = ln.strip().lower()
        if any(bad in low for bad in ("render.render(", "wm.save_as_mainfile", "export_scene.", "quit_blender")):
            continue
        out_lines.append(ln)
    body = "\n".join(out_lines).strip()
    # Blender 4.0 Principled BSDF socket renames
    body = re.sub(r"inputs\[(['\"])Specular\1\]", r"inputs[\1Specular IOR Level\1]", body)
    body = re.sub(r"inputs\[(['\"])Transmission\1\]", r"inputs[\1Transmission Weight\1]", body)
    body = re.sub(r"inputs\[(['\"])Subsurface\1\]", r"inputs[\1Subsurface Weight\1]", body)
    body = re.sub(r"inputs\[(['\"])Emission\1\]", r"inputs[\1Emission Color\1]", body)
    return body


def prepare_hq_blender_sft(data_dir: Path, max_samples: int = 18000) -> Path:
    """Build 100% pure, multi-part filtered, bilingual Blender SFT dataset."""
    data_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = data_dir / "blender_hq_multipart_sft.jsonl"
    if out_jsonl.exists() and out_jsonl.stat().st_size > 200_000:
        n_lines = sum(1 for _ in open(out_jsonl, "r", encoding="utf-8", errors="ignore"))
        print(f"✅ 已检测到精品多部件 Blender 训练集: {out_jsonl} ({n_lines:,} 条, {out_jsonl.stat().st_size/1e6:.1f} MB)")
        return out_jsonl

    from datasets import load_dataset

    curated_high: List[dict] = []   # Ultra-clean curated multi-part objects/dioramas (upsampled 2x)
    general_bpy: List[dict] = []    # Filtered rich multi-part scripts from larger pools

    def _add(bucket: List[dict], prompt: str, code: str):
        clean = _clean_bpy_for_blender4(_strip_code_fence(code))
        if not prompt or not _is_rich_multipart_bpy(clean):
            return
        bucket.append({
            "user": prompt.strip(),
            "assistant": f"```python\n{clean}\n```",
        })

    # 1. MaxRondelli/BlenderRAG (curated indoor/outdoor multi-part 3D objects!)
    try:
        print("⬇️ [1/5] 加载 MaxRondelli/BlenderRAG (精选室内外多部件 3D 物体)...")
        c = 0
        for split_name in ("indoor", "outdoor"):
            ds = load_dataset("MaxRondelli/BlenderRAG", split=split_name)
            for row in ds:
                desc = _clean_str(row.get("description"))
                name = _clean_str(row.get("name"))
                code = _clean_str(row.get("code"))
                if not code:
                    continue
                en_p = f"Write a Blender Python (bpy) script to build a detailed 3D {name}: {desc}" if desc else f"Build a detailed 3D {name} in Blender."
                zh_p = f"用 Blender 建模一个精细的 3D {name}：{desc}" if desc else f"用 Blender 建一个精细的 3D {name}"
                before = len(curated_high)
                _add(curated_high, en_p, code)
                _add(curated_high, zh_p, code)
                if len(curated_high) > before:
                    c += 1
        print(f"   ✅ BlenderRAG 精选通过: {c:,} 个物体（生成 {c*2:,} 条中英双语）")
    except Exception as e:
        print(f"   ⚠️ BlenderRAG 跳过: {e}")

    # 2. ShiminZ/blender-lowpoly-dioramas (multi-part low-poly 3D scenes & buildings!)
    try:
        print("⬇️ [2/5] 加载 ShiminZ/blender-lowpoly-dioramas (多部件低模 3D 场景与建筑)...")
        ds = load_dataset("ShiminZ/blender-lowpoly-dioramas", split="train")
        c = 0
        for row in ds:
            inst = _clean_str(row.get("instruction"))
            script = _clean_str(row.get("script"))
            before = len(curated_high)
            _add(curated_high, inst, script)
            _add(curated_high, f"用 Blender 建模一个低模 3D 场景：{inst}", script)
            if len(curated_high) > before:
                c += 1
        print(f"   ✅ blender-lowpoly-dioramas 精选通过: {c:,} 个场景")
    except Exception as e:
        print(f"   ⚠️ blender-lowpoly-dioramas 跳过: {e}")

    # 3. naazimsnh02/blender-bpy-scripts
    try:
        print("⬇️ [3/5] 加载 naazimsnh02/blender-bpy-scripts (过滤单方块，只留多部件脚本)...")
        ds = load_dataset("naazimsnh02/blender-bpy-scripts", "freeform", split="train")
        c = 0
        for row in ds:
            msgs = row.get("messages") or []
            u_txt, a_txt = "", ""
            for m in msgs:
                r = str(m.get("role", "")).lower()
                if r == "user":
                    u_txt = _clean_str(m.get("content"))
                elif r == "assistant":
                    a_txt = _clean_str(m.get("content"))
            before = len(general_bpy)
            _add(general_bpy, u_txt, a_txt)
            if len(general_bpy) > before:
                c += 1
        print(f"   ✅ blender-bpy-scripts 多部件通过: {c:,} 条")
    except Exception as e:
        print(f"   ⚠️ blender-bpy-scripts 跳过: {e}")

    # 4. ShubhamRasal/halo-blender-bpy-sft
    try:
        print("⬇️ [4/5] 加载 ShubhamRasal/halo-blender-bpy-sft ...")
        ds = load_dataset("ShubhamRasal/halo-blender-bpy-sft", split="train")
        c = 0
        for row in ds:
            msgs = row.get("messages") or []
            u_txt, a_txt = "", ""
            for m in msgs:
                r = str(m.get("role", "")).lower()
                if r == "user":
                    u_txt = _clean_str(m.get("content"))
                elif r == "assistant":
                    a_txt = _clean_str(m.get("content"))
            before = len(general_bpy)
            _add(general_bpy, u_txt, a_txt)
            if len(general_bpy) > before:
                c += 1
        print(f"   ✅ halo-blender-bpy-sft 多部件通过: {c:,} 条")
    except Exception as e:
        print(f"   ⚠️ halo-blender-bpy-sft 跳过: {e}")

    # 5. Shrijanagain/3DCode-Pretrain-Bpy (strictly filtered for rich multi-part prompts!)
    try:
        print("⬇️ [5/5] 筛选 Shrijanagain/3DCode-Pretrain-Bpy (剔除简单方块，精选复杂多部件脚本)...")
        gz_path = hf_hub_download(
            repo_id="Shrijanagain/3DCode-Pretrain-Bpy",
            filename="3dcodeverse_bpy_merged.jsonl.gz",
            repo_type="dataset",
            local_dir=str(data_dir / "raw_3dcode"),
        )
        c = 0
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                if c >= 10000:
                    break
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                prompt = _clean_str(obj.get("prompt"))
                code = _clean_str(obj.get("code"))
                if len(prompt) < 12:
                    continue
                before = len(general_bpy)
                _add(general_bpy, prompt, code)
                if len(general_bpy) > before:
                    c += 1
        print(f"   ✅ 3DCode-Pretrain-Bpy 精选复杂脚本通过: {c:,} 条")
    except Exception as e:
        print(f"   ⚠️ 3DCode-Pretrain-Bpy 跳过: {e}")

    # Upsample ultra-clean curated multi-part datasets 2x so the model strongly prefers rich multi-part designs!
    all_records = curated_high * 2 + general_bpy
    if not all_records:
        raise RuntimeError("未能筛选出任何多部件 Blender 训练数据，请检查网络！")

    rng = random.Random(42)
    rng.shuffle(all_records)
    all_records = all_records[:max_samples]

    with open(out_jsonl, "w", encoding="utf-8") as f:
        for rec in all_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n🎉 100% 纯净多部件 Blender 精品 SFT 数据集构建完成！")
    print(f"   总条数: {len(all_records):,} 条 (已彻底剔除单方块偷懒脚本 & 非 Blender 代码) -> {out_jsonl}\n")
    return out_jsonl


class BlenderChatDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_len: int = 1536):
        self.samples: List[Tuple[List[int], List[int]]] = []
        skipped = 0
        with open(jsonl_path, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    obj = json.loads(line)
                    u_txt, a_txt = obj["user"], obj["assistant"]
                except Exception:
                    continue
                prompt_msgs = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": u_txt},
                ]
                full_msgs = prompt_msgs + [{"role": "assistant", "content": a_txt}]
                prompt_str = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
                full_str = tokenizer.apply_chat_template(full_msgs, tokenize=False, add_generation_prompt=False)
                prompt_ids = tokenizer.encode(prompt_str, add_special_tokens=False)
                full_ids = tokenizer.encode(full_str, add_special_tokens=False)
                if len(full_ids) > max_len or len(full_ids) <= len(prompt_ids) + 10:
                    skipped += 1
                    continue
                labels = [-100] * len(prompt_ids) + full_ids[len(prompt_ids):]
                self.samples.append((full_ids, labels))
        print(f"📦 已编码有效多部件样本: {len(self.samples):,} 条（超长跳过 {skipped:,} 条，max_len={max_len}）")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        return self.samples[idx]


def make_collate_fn(pad_id: int):
    def _collate(batch):
        max_l = max(len(x[0]) for x in batch)
        # Pad to multiple of 8 for Tensor Core efficiency
        max_l = ((max_l + 7) // 8) * 8
        input_ids, attn_mask, labels = [], [], []
        for ids, lbs in batch:
            pad_n = max_l - len(ids)
            input_ids.append(ids + [pad_id] * pad_n)
            attn_mask.append([1] * len(ids) + [0] * pad_n)
            labels.append(lbs + [-100] * pad_n)
        return (
            torch.tensor(input_ids, dtype=torch.long),
            torch.tensor(attn_mask, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long),
        )
    return _collate


def main():
    p = argparse.ArgumentParser(description="BF16 LoRA Fine-Tune Qwen2.5-Coder-7B-Instruct for Multi-Part Blender 3D Modeling")
    p.add_argument("--base_model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    p.add_argument("--data_dir", default="./dataset_blender")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--max_steps", type=int, default=550)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--grad_accum", type=int, default=4)
    p.add_argument("--max_len", type=int, default=1536)
    p.add_argument("--lr", type=float, default=1.5e-4)
    p.add_argument("--lora_r", type=int, default=32)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--log_every", type=int, default=10)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model

    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    sft_jsonl = prepare_hq_blender_sft(data_dir)

    print(f"⬇️ 加载底座分词器与模型 ({args.base_model}) [BF16 + SDPA]...")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    ds = BlenderChatDataset(sft_jsonl, tokenizer, max_len=args.max_len)
    if len(ds) == 0:
        raise RuntimeError("编码后没有可用样本，请增大 --max_len！")

    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=make_collate_fn(tokenizer.pad_token_id),
        num_workers=0 if os.name == "nt" else 2,
        pin_memory=True,
        drop_last=True,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora_cfg)
    model.print_trainable_parameters()

    # Save base_model meta so web_blender_7b.py auto-knows which base to load
    (save_dir / "lora_meta.json").write_text(
        json.dumps({"base_model": args.base_model, "lora_r": args.lora_r}, indent=2),
        encoding="utf-8",
    )

    trainable_params = [param for param in model.parameters() if param.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=0.01, betas=(0.9, 0.95), fused=True)

    total_possible_steps = (len(loader) * args.epochs) // args.grad_accum
    target_steps = min(args.max_steps, max(1, total_possible_steps))
    print(f"\n🚀 启动 7B BF16 LoRA 精品多部件 Blender 微调！")
    print(f"   设备={torch.cuda.get_device_name(0)} | Batch={args.batch_size}×{args.grad_accum}={args.batch_size*args.grad_accum} | 目标步数={target_steps} | lr={args.lr}\n")

    model.train()
    optimizer.zero_grad(set_to_none=True)
    step = 0
    micro = 0
    accum_loss = 0.0
    tokens_since_log = 0
    t0 = time.perf_counter()

    for ep in range(args.epochs):
        if step >= target_steps:
            break
        for input_ids, attn_mask, labels in loader:
            if step >= target_steps:
                break
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss
                loss_scaled = loss / args.grad_accum

            loss_scaled.backward()
            accum_loss += float(loss.item())
            tokens_since_log += int(attn_mask.sum().item())
            micro += 1

            if micro % args.grad_accum != 0:
                continue

            step += 1
            warmup = max(15, int(target_steps * 0.05))
            if step <= warmup:
                cur_lr = args.lr * (step / warmup)
            else:
                prog = (step - warmup) / max(1, target_steps - warmup)
                cur_lr = args.lr * (0.1 + 0.45 * (1.0 + math.cos(math.pi * prog)))
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable_params, 1.0).item())
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

            avg_loss = accum_loss / args.grad_accum
            accum_loss = 0.0

            if step == 1 or step % args.log_every == 0 or step == target_steps:
                dt = max(1e-6, time.perf_counter() - t0)
                tps = tokens_since_log / dt
                vram = torch.cuda.max_memory_allocated() / 1e9
                eta_min = ((target_steps - step) * (dt / max(1, args.log_every if step > 1 else 1))) / 60.0
                print(
                    f"[7B-LoRA {step:4d}/{target_steps}] loss={avg_loss:.4f} | lr={cur_lr:.2e} | "
                    f"gnorm={grad_norm:.2f} | {tps:,.0f} tok/s | PeakVRAM={vram:.1f}GB | ETA≈{eta_min:.1f}min"
                )
                t0 = time.perf_counter()
                tokens_since_log = 0

            if step % args.save_every == 0 and step < target_steps:
                ckpt_dir = save_dir / "lora_latest"
                model.save_pretrained(str(ckpt_dir))
                tokenizer.save_pretrained(str(ckpt_dir))
                print(f"💾 已保存 LoRA 断点 -> {ckpt_dir} (step={step})")

    final_dir = save_dir / "lora_final"
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))
    print(f"\n🎉 7B Blender 精品多部件 LoRA 微调全部完成！权重保存在: {final_dir}")


if __name__ == "__main__":
    main()
