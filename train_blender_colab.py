"""
From-Scratch Blender (`bpy`) 3D Modeling LLM Trainer using OUR OWN FastMiniGPT Architecture!
Verified Public Hugging Face Datasets (all gated=False, auto-downloaded):
  1. Shrijanagain/3DCode-Pretrain-Bpy      (~520 MB clean syntax-verified Blender bpy code + prompts)
  2. MaxRondelli/BlenderRAG                (indoor + outdoor natural language -> executable bpy scripts)
  3. naazimsnh02/blender-bpy-scripts       (chat-format headless bpy automation scripts)
  4. ShiminZ/blender-lowpoly-dioramas      (low-poly 3D diorama instructions -> bpy scripts)
  5. ShubhamRasal/halo-blender-bpy-sft     (Blender bpy SFT instruction pairs)
  6. flytech/python-codes-25k              (25K Python coding instructions for rock-solid Python syntax)

Model Presets (100% OUR OWN FastMiniGPT: RMSNorm + RoPE + FlashAttention + SwiGLU + Weight Tying):
  - blender_160m : d=768,  12 heads, 16 layers, seq=1536, vocab=24576 (~155M params, fast!)
  - blender_350m : d=1024, 16 heads, 24 layers, seq=1536, vocab=24576 (~350M params, recommended for 96GB Blackwell!)
"""
from __future__ import annotations

import argparse
import gzip
import json
import os
import random
import re
import time
from pathlib import Path
from typing import List, Optional, Tuple

import torch
from huggingface_hub import hf_hub_download

from train_a6000 import (
    FastMiniGPT,
    LLMConfig,
    SPECIAL_TOKENS,
    BOS_ID,
    EOS_ID,
    USER_ID,
    ASST_ID,
    run_train_stage,
)

BLENDER_PRESETS = {
    "tiny_smoke": dict(d_model=128, n_heads=4, n_layers=2, max_seq_len=256, vocab_size=2048, batch_size=4, grad_accum=1, pretrain_lr=1e-3, sft_lr=3e-4),
    # A100 40GB OOM-proof defaults (FlashAttention + BF16):
    "blender_160m": dict(d_model=768, n_heads=12, n_layers=16, max_seq_len=1536, vocab_size=24576, batch_size=12, grad_accum=4, pretrain_lr=4e-4, sft_lr=1e-4),
    "blender_350m": dict(d_model=1024, n_heads=16, n_layers=24, max_seq_len=1536, vocab_size=24576, batch_size=8, grad_accum=8, pretrain_lr=3e-4, sft_lr=8e-5),
}


def _clean_str(val) -> str:
    if val is None:
        return ""
    s = str(val).strip()
    # Some parquet fields (like BlenderRAG) store JSON-quoted strings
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


def _wrap_bpy_reply(code: str) -> str:
    clean = _strip_code_fence(code)
    return f"```python\n{clean}\n```"


def prepare_blender_datasets(data_dir: Path, max_pretrain_docs: int = 80000, max_sft_pairs: int = 60000) -> Tuple[Path, Path]:
    """Download and unify all verified Hugging Face Blender bpy + Python datasets into clean JSONLs."""
    data_dir.mkdir(parents=True, exist_ok=True)
    pre_out = data_dir / "blender_pretrain.jsonl"
    sft_out = data_dir / "blender_sft.jsonl"
    if pre_out.exists() and sft_out.exists() and pre_out.stat().st_size > 100_000 and sft_out.stat().st_size > 100_000:
        print(f"✅ 已检测到预处理好的 Blender 训练集：\n   Pretrain: {pre_out} ({pre_out.stat().st_size/1e6:.1f} MB)\n   SFT:      {sft_out} ({sft_out.stat().st_size/1e6:.1f} MB)")
        return pre_out, sft_out

    from datasets import load_dataset

    pre_texts: List[str] = []
    sft_records: List[dict] = []

    # 1. Shrijanagain/3DCode-Pretrain-Bpy (132 MB gzipped -> ~520 MB clean bpy code + prompt!)
    try:
        print("⬇️ [1/6] 下载 Shrijanagain/3DCode-Pretrain-Bpy (纯 Blender bpy 预训练核心库)...")
        gz_path = hf_hub_download(
            repo_id="Shrijanagain/3DCode-Pretrain-Bpy",
            filename="3dcodeverse_bpy_merged.jsonl.gz",
            repo_type="dataset",
            local_dir=str(data_dir / "raw_3dcode"),
        )
        c_pre, c_sft = 0, 0
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    obj = json.loads(line)
                except Exception:
                    continue
                code = _clean_str(obj.get("code"))
                prompt = _clean_str(obj.get("prompt"))
                if len(code) < 40 or "bpy" not in code:
                    continue
                if len(pre_texts) < max_pretrain_docs:
                    pre_texts.append(f"# Task: {prompt}\n{code}" if prompt else code)
                    c_pre += 1
                if prompt and len(code) <= 4500 and c_sft < 25000:
                    sft_records.append({
                        "conversations": [
                            {"role": "user", "content": prompt},
                            {"role": "assistant", "content": _wrap_bpy_reply(code)},
                        ]
                    })
                    c_sft += 1
                if c_pre >= max_pretrain_docs:
                    break
        print(f"   ✅ 3DCode-Pretrain-Bpy: 预训练 +{c_pre:,} 条, SFT +{c_sft:,} 条")
    except Exception as e:
        print(f"   ⚠️ 3DCode-Pretrain-Bpy 跳过: {e}")

    # 2. MaxRondelli/BlenderRAG (indoor + outdoor parquet)
    try:
        print("⬇️ [2/6] 下载 MaxRondelli/BlenderRAG (室内外 3D 物体描述 -> bpy 代码)...")
        c_rag = 0
        for split_name in ("indoor", "outdoor"):
            ds = load_dataset("MaxRondelli/BlenderRAG", split=split_name)
            for row in ds:
                desc = _clean_str(row.get("description"))
                name = _clean_str(row.get("name"))
                code = _clean_str(row.get("code"))
                if len(code) < 40 or "bpy" not in code:
                    continue
                prompt = f"Write a Blender Python (bpy) script to build a 3D {name}: {desc}" if desc else f"Model a 3D {name} in Blender bpy."
                pre_texts.append(f"# {name}: {desc}\n{code}")
                # Repeat high-quality BlenderRAG samples 2x in SFT so model masters clean modular bpy
                for p_text in (prompt, f"用Blender Python代码建模一个3D {name}：{desc}" if desc else f"用Blender建一个3D {name}"):
                    sft_records.append({
                        "conversations": [
                            {"role": "user", "content": p_text},
                            {"role": "assistant", "content": _wrap_bpy_reply(code)},
                        ]
                    })
                c_rag += 1
        print(f"   ✅ BlenderRAG: 加载 {c_rag:,} 个物体（生成 {c_rag*2:,} 条中英双语 SFT）")
    except Exception as e:
        print(f"   ⚠️ BlenderRAG 跳过: {e}")

    # 3. naazimsnh02/blender-bpy-scripts
    try:
        print("⬇️ [3/6] 下载 naazimsnh02/blender-bpy-scripts (无头可执行 bpy 对话脚本)...")
        ds = load_dataset("naazimsnh02/blender-bpy-scripts", "freeform", split="train")
        c_nb = 0
        for row in ds:
            msgs = row.get("messages") or []
            u_txt, a_txt = "", ""
            for m in msgs:
                r = str(m.get("role", "")).lower()
                if r == "user":
                    u_txt = _clean_str(m.get("content"))
                elif r == "assistant":
                    a_txt = _clean_str(m.get("content"))
            if u_txt and len(a_txt) >= 40 and "bpy" in a_txt:
                pre_texts.append(f"# {u_txt}\n{_strip_code_fence(a_txt)}")
                sft_records.append({
                    "conversations": [
                        {"role": "user", "content": u_txt},
                        {"role": "assistant", "content": _wrap_bpy_reply(a_txt)},
                    ]
                })
                c_nb += 1
        print(f"   ✅ blender-bpy-scripts: +{c_nb:,} 条")
    except Exception as e:
        print(f"   ⚠️ blender-bpy-scripts 跳过: {e}")

    # 4. ShiminZ/blender-lowpoly-dioramas
    try:
        print("⬇️ [4/6] 下载 ShiminZ/blender-lowpoly-dioramas (低模 3D 场景 bpy)...")
        ds = load_dataset("ShiminZ/blender-lowpoly-dioramas", split="train")
        c_lp = 0
        for row in ds:
            inst = _clean_str(row.get("instruction"))
            script = _clean_str(row.get("script"))
            if inst and len(script) >= 50 and "bpy" in script:
                pre_texts.append(f"# {inst}\n{script}")
                sft_records.append({
                    "conversations": [
                        {"role": "user", "content": inst},
                        {"role": "assistant", "content": _wrap_bpy_reply(script)},
                    ]
                })
                c_lp += 1
        print(f"   ✅ blender-lowpoly-dioramas: +{c_lp:,} 条")
    except Exception as e:
        print(f"   ⚠️ blender-lowpoly-dioramas 跳过: {e}")

    # 5. ShubhamRasal/halo-blender-bpy-sft
    try:
        print("⬇️ [5/6] 下载 ShubhamRasal/halo-blender-bpy-sft ...")
        ds = load_dataset("ShubhamRasal/halo-blender-bpy-sft", split="train")
        c_hl = 0
        for row in ds:
            msgs = row.get("messages") or []
            u_txt, a_txt = "", ""
            for m in msgs:
                r = str(m.get("role", "")).lower()
                if r == "user":
                    u_txt = _clean_str(m.get("content"))
                elif r == "assistant":
                    a_txt = _clean_str(m.get("content"))
            if u_txt and len(a_txt) >= 40 and "bpy" in a_txt:
                pre_texts.append(f"# {u_txt}\n{_strip_code_fence(a_txt)}")
                sft_records.append({
                    "conversations": [
                        {"role": "user", "content": u_txt},
                        {"role": "assistant", "content": _wrap_bpy_reply(a_txt)},
                    ]
                })
                c_hl += 1
        print(f"   ✅ halo-blender-bpy-sft: +{c_hl:,} 条")
    except Exception as e:
        print(f"   ⚠️ halo-blender-bpy-sft 跳过: {e}")

    # 6. flytech/python-codes-25k (solid Python syntax foundation)
    try:
        print("⬇️ [6/6] 下载 flytech/python-codes-25k (强化 Python 语法与缩进基本功)...")
        ds = load_dataset("flytech/python-codes-25k", split="train")
        c_py = 0
        for row in ds:
            inst = _clean_str(row.get("instruction"))
            out = _clean_str(row.get("output"))
            if inst and len(out) >= 30:
                pre_texts.append(f"# {inst}\n{_strip_code_fence(out)}")
                if c_py < 8000:
                    sft_records.append({
                        "conversations": [
                            {"role": "user", "content": inst},
                            {"role": "assistant", "content": _wrap_bpy_reply(out)},
                        ]
                    })
                c_py += 1
        print(f"   ✅ python-codes-25k: 预训练 +{c_py:,} 条, SFT +8,000 条")
    except Exception as e:
        print(f"   ⚠️ python-codes-25k 跳过: {e}")

    if not pre_texts or not sft_records:
        raise RuntimeError("未能下载到任何数据集，请检查网络连接！")

    rng = random.Random(42)
    rng.shuffle(pre_texts)
    rng.shuffle(sft_records)
    sft_records = sft_records[:max_sft_pairs]

    with open(pre_out, "w", encoding="utf-8") as f:
        for t in pre_texts:
            f.write(json.dumps({"text": t}, ensure_ascii=False) + "\n")
    with open(sft_out, "w", encoding="utf-8") as f:
        for rec in sft_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\n🎉 Blender 数据准备完毕！")
    print(f"   Pretrain: {len(pre_texts):,} 条 -> {pre_out} ({pre_out.stat().st_size/1e6:.1f} MB)")
    print(f"   SFT:      {len(sft_records):,} 条 -> {sft_out} ({sft_out.stat().st_size/1e6:.1f} MB)\n")
    return pre_out, sft_out


def load_or_train_code_tokenizer(tok_path: Path, pre_jsonl: Path, vocab_size: int):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

    if tok_path.exists():
        tok = Tokenizer.from_file(str(tok_path))
        print(f"✅ 已加载代码专用分词器: {tok_path} (vocab={tok.get_vocab_size()})")
        return tok

    print(f"🔧 正在用 Rust Byte-Level BPE 训练 {vocab_size} 词表（专为 Python/Blender bpy + 中英双语优化）...")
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

    def _iter():
        n = 0
        with open(pre_jsonl, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    t = json.loads(line).get("text", "")
                    if t:
                        yield t
                        n += 1
                        if n >= 60_000:
                            break
                except Exception:
                    continue

    tok.train_from_iterator(_iter(), trainer=trainer)
    tok_path.parent.mkdir(parents=True, exist_ok=True)
    tok.save(str(tok_path))
    print(f"✅ 代码分词器训练完成！词表={tok.get_vocab_size()}，耗时 {time.perf_counter()-t0:.1f}s")
    return tok


def main():
    p = argparse.ArgumentParser(description="Train OUR OWN FastMiniGPT to write Blender (bpy) 3D modeling code!")
    p.add_argument("--preset", choices=list(BLENDER_PRESETS.keys()), default="blender_350m")
    p.add_argument("--stage", choices=["prepare", "pretrain", "sft"], default="pretrain")
    p.add_argument("--data_dir", default="./dataset_blender")
    p.add_argument("--save_dir", default="./runs/my_blender_350m")
    p.add_argument("--max_steps", type=int, default=6000)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--grad_accum", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--save_every", type=int, default=500)
    p.add_argument("--log_every", type=int, default=20)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--smoke_test", action="store_true")
    args = p.parse_args()

    spec = BLENDER_PRESETS["tiny_smoke" if args.smoke_test else args.preset]
    data_dir = Path(args.data_dir)
    save_dir = Path(args.save_dir)
    tok_path = save_dir / "tokenizer.json"

    if args.smoke_test:
        data_dir.mkdir(parents=True, exist_ok=True)
        pre_p = data_dir / "blender_pretrain.jsonl"
        sft_p = data_dir / "blender_sft.jsonl"
        sample_code = "import bpy\nbpy.ops.object.select_all(action='SELECT')\nbpy.ops.object.delete()\nbpy.ops.mesh.primitive_cube_add(size=1.5, location=(0,0,0.75))\n"
        pre_p.write_text("\n".join([json.dumps({"text": "# Build a cube\n" + sample_code})] * 80), encoding="utf-8")
        sft_p.write_text("\n".join([json.dumps({"conversations": [{"role": "user", "content": "Build a 3D cube in Blender"}, {"role": "assistant", "content": _wrap_bpy_reply(sample_code)}]})] * 80), encoding="utf-8")
        tok = load_or_train_code_tokenizer(tok_path, pre_p, spec["vocab_size"])
        cfg = LLMConfig(vocab_size=tok.get_vocab_size(), d_model=spec["d_model"], n_heads=spec["n_heads"], n_layers=spec["n_layers"], max_seq_len=spec["max_seq_len"])
        model = FastMiniGPT(cfg)
        run_train_stage("pretrain", model, tok, pre_p, save_dir, batch_size=4, grad_accum=1, lr=1e-3, max_steps=3, epochs=2, save_every=3, log_every=1)
        run_train_stage("sft", model, tok, sft_p, save_dir, batch_size=4, grad_accum=1, lr=3e-4, max_steps=3, epochs=2, save_every=3, log_every=1, resume_from=save_dir / "pretrain_final.pt")
        print("✅ BLENDER LLM SMOKE TEST PASSED!")
        return

    pre_p, sft_p = prepare_blender_datasets(data_dir)
    tok = load_or_train_code_tokenizer(tok_path, pre_p, spec["vocab_size"])
    if args.stage == "prepare":
        return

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
        resume_p = save_dir / "pretrain_latest.pt"
        run_train_stage(
            "pretrain", model, tok, pre_p, save_dir,
            batch_size=bs, grad_accum=ga, lr=args.lr or spec["pretrain_lr"],
            max_steps=args.max_steps, epochs=args.epochs,
            save_every=args.save_every, log_every=args.log_every,
            resume_from=resume_p if resume_p.exists() else None,
            use_compile=args.compile, num_workers=args.num_workers,
        )
    elif args.stage == "sft":
        resume_p = save_dir / "sft_latest.pt" if (save_dir / "sft_latest.pt").exists() else (save_dir / "pretrain_final.pt")
        run_train_stage(
            "sft", model, tok, sft_p, save_dir,
            batch_size=bs, grad_accum=ga, lr=args.lr or spec["sft_lr"],
            max_steps=args.max_steps, epochs=args.epochs,
            save_every=args.save_every, log_every=args.log_every,
            resume_from=resume_p if resume_p.exists() else None,
            use_compile=args.compile, num_workers=args.num_workers,
        )


if __name__ == "__main__":
    main()
