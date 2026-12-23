"""
Public Shareable Chat Web UI (Gradio) for your from-scratch trained Mini LLM!
Works on Google Colab (--share generates a public https://xxxx.gradio.live link for friends!)
and also locally on your RTX 4060 PC.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
import gradio as gr
from tokenizers import Tokenizer

from train_a6000 import FastMiniGPT, LLMConfig, BOS_ID, EOS_ID, USER_ID, ASST_ID


def _extract_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and "text" in item:
                parts.append(str(item["text"]))
        return "".join(parts)
    return str(content or "")


def build_prompt_ids(tok: Tokenizer, history, user_message: str) -> List[int]:
    nl = tok.encode("\n").ids
    ids: List[int] = [BOS_ID]
    # Version-proof across Gradio 4.x (list of [u, a] tuples) and Gradio 5.x/6.x (list of role/content dicts)
    for turn in (history or []):
        if isinstance(turn, dict):
            role = str(turn.get("role", "")).lower()
            txt = _extract_text(turn.get("content", "")).strip()
            if not txt:
                continue
            if role == "user":
                ids.extend([USER_ID] + nl + tok.encode(txt).ids + nl)
            elif role == "assistant":
                ids.extend([ASST_ID] + nl + tok.encode(txt).ids + [EOS_ID] + nl)
        elif isinstance(turn, (list, tuple)) and len(turn) >= 2:
            u_txt = _extract_text(turn[0]).strip()
            a_txt = _extract_text(turn[1]).strip()
            if u_txt:
                ids.extend([USER_ID] + nl + tok.encode(u_txt).ids + nl)
            if a_txt:
                ids.extend([ASST_ID] + nl + tok.encode(a_txt).ids + [EOS_ID] + nl)

    ids.extend([USER_ID] + nl + tok.encode(user_message.strip()).ids + nl + [ASST_ID] + nl)
    return ids


def main():
    p = argparse.ArgumentParser(description="Shareable Chat Web UI for Mini LLM")
    p.add_argument("--save_dir", required=True, help="Directory containing tokenizer.json and sft_final.pt")
    p.add_argument("--ckpt", default=None, help="Optional explicit checkpoint path")
    p.add_argument("--share", action="store_true", help="Generate a public https://xxxx.gradio.live URL for friends")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    ckpt_path = Path(args.ckpt) if args.ckpt else (save_dir / "sft_final.pt")
    if not ckpt_path.exists():
        ckpt_path = save_dir / "sft_latest.pt"
    if not ckpt_path.exists():
        ckpt_path = save_dir / "pretrain_final.pt"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"在 {save_dir} 下找不到模型权重 (.pt)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(save_dir / "tokenizer.json"))
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FastMiniGPT(LLMConfig(**blob["config"])).to(device).eval()
    model.load_state_dict(blob["model"])
    n_params = model.num_parameters() / 1e6
    print(f"✅ 已加载模型: {ckpt_path} ({n_params:.1f}M 参数, 设备={device})")

    def respond(message, history, temperature, top_k, max_new_tokens):
        if not message or not message.strip():
            yield ""
            return
        prompt_ids = build_prompt_ids(tok, history, message)
        out_ids: List[int] = []
        for tid in model.generate_stream(
            prompt_ids,
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=0.9,
            repetition_penalty=1.12,
        ):
            out_ids.append(tid)
            yield tok.decode(out_ids, skip_special_tokens=True)

    demo = gr.ChatInterface(
        fn=respond,
        title=f"🤖 我的从零训练中文小模型 ({n_params:.1f}M)",
        description=(
            f"100% 从零自训 Transformer（RoPE + RMSNorm + SwiGLU + FlashAttention）· 权重：`{ckpt_path.name}`。"
            " 支持多轮对话与实时流式回复！"
        ),
        examples=[
            ["你好，请介绍一下你自己！"],
            ["给我讲一个关于小猫的简短童话故事。"],
            ["什么是人工智能？用通俗的话解释一下。"],
            ["写一首关于春天的五言绝句。"],
        ],
        additional_inputs=[
            gr.Slider(0.05, 1.5, value=0.7, step=0.05, label="温度 Temperature（越小越稳，越大越有创意）"),
            gr.Slider(1, 80, value=30, step=1, label="Top-K（每步候选词数）"),
            gr.Slider(32, 512, value=256, step=32, label="单次最大生成长度"),
        ],
    )
    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
