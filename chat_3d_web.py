"""
Shareable Chinese Chat + One-Sentence 3D Model Generator Web UI (Gradio)!
Left: Streaming multi-turn Chinese chat with your from-scratch trained model.
Right: Live 360° interactive colored 3D model viewer (gr.Model3D) + downloadable .GLB file!
"""
from __future__ import annotations

import argparse
import tempfile
import uuid
from pathlib import Path
from typing import List

import torch
import gradio as gr
from tokenizers import Tokenizer

from train_a6000 import FastMiniGPT, LLMConfig, BOS_ID, EOS_ID, USER_ID, ASST_ID
from text3d_utils import compile_3d_to_glb


def main():
    p = argparse.ArgumentParser(description="Chat + Text-to-3D Web UI")
    p.add_argument("--save_dir", required=True, help="Directory with tokenizer.json and checkpoint (.pt)")
    p.add_argument("--ckpt", default=None)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    ckpt_path = Path(args.ckpt) if args.ckpt else (save_dir / "sft_3d_final.pt")
    for fallback in ("sft_final.pt", "sft_latest.pt", "pretrain_final.pt"):
        if not ckpt_path.exists():
            ckpt_path = save_dir / fallback
    if not ckpt_path.exists():
        raise FileNotFoundError(f"在 {save_dir} 找不到权重文件 (.pt)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(save_dir / "tokenizer.json"))
    blob = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = FastMiniGPT(LLMConfig(**blob["config"])).to(device).eval()
    model.load_state_dict(blob["model"])
    n_params = model.num_parameters() / 1e6
    out_dir = Path(tempfile.gettempdir()) / "mini_llm_3d_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 已加载 3D+对话模型: {ckpt_path} ({n_params:.1f}M 参数, 设备={device})")

    nl = tok.encode("\n").ids

    def generate_reply(user_msg: str, history, temperature: float, top_k: int):
        user_msg = (user_msg or "").strip()
        if not user_msg:
            yield "", history, None, "请输入一句话，比如「生成一个红色火箭」"
            return

        # Build prompt (single-turn for crisp 3D generation, keeps recent context cleanly)
        prompt_ids: List[int] = [BOS_ID, USER_ID] + nl + tok.encode(user_msg).ids + nl + [ASST_ID] + nl

        history = list(history or [])
        history.append({"role": "user", "content": user_msg})
        history.append({"role": "assistant", "content": ""})

        out_ids: List[int] = []
        full_reply = ""
        for tid in model.generate_stream(
            prompt_ids,
            max_new_tokens=320,
            temperature=float(temperature),
            top_k=int(top_k),
            top_p=0.9,
            repetition_penalty=1.08,
        ):
            out_ids.append(tid)
            full_reply = tok.decode(out_ids, skip_special_tokens=True)
            history[-1] = {"role": "assistant", "content": full_reply}
            yield "", history, gr.update(), "⏳ 模型正在逐字吐出 3D 结构..."

        glb_file = out_dir / f"model_{uuid.uuid4().hex[:8]}.glb"
        glb_path, part_cnt = compile_3d_to_glb(full_reply, glb_file)
        if glb_path:
            status = f"✅ 成功编译 3D 模型（共 {part_cnt} 个彩色部件）！可拖动 360° 旋转或点右上角下载 .glb"
            yield "", history, glb_path, status
        else:
            yield "", history, gr.update(), "💬 普通文字对话（输入「生成一个蓝色火箭 / 粉色城堡 / 小猫」即可出 3D 模型！）"

    with gr.Blocks(title=f"🤖 我的 3D+对话小模型 ({n_params:.1f}M)") as demo:
        gr.Markdown(
            f"# 🤖 我的从零自训中文模型 · 对话 + 一句话生成 3D ({n_params:.1f}M)\n"
            f"100% 自己从零训练的 Transformer（`{ckpt_path.name}`）· 既能中文聊天，又能一句话吐出 3D 模型直接 360° 预览下载 `.glb`！"
        )
        with gr.Row():
            with gr.Column(scale=5):
                chatbot = gr.Chatbot(label="💬 对话 & 3D 蓝图实时输出", height=460)
                with gr.Row():
                    msg_box = gr.Textbox(
                        placeholder="输入一句话，例如：生成一个蓝色火箭 / 做一个红色屋顶的小房子 / 你好介绍一下自己...",
                        show_label=False,
                        scale=5,
                    )
                    send_btn = gr.Button("✨ 发送 / 生成 3D", variant="primary", scale=1)
                with gr.Row():
                    temp_sl = gr.Slider(0.05, 1.2, value=0.35, step=0.05, label="温度 Temp（生3D建议 0.2~0.5 更稳）")
                    topk_sl = gr.Slider(1, 50, value=20, step=1, label="Top-K")
                    clear_btn = gr.Button("🗑 清空")
                gr.Examples(
                    examples=[
                        ["生成一个红色火箭"],
                        ["帮我做一个粉色城堡"],
                        ["画一个3D的蓝色跑车"],
                        ["做一个戴黑色帽子的雪人"],
                        ["生成一个金色奖杯"],
                        ["生成一个橙色小猫"],
                        ["生成一把银色宝剑"],
                        ["你好，请介绍一下你自己！"],
                    ],
                    inputs=msg_box,
                    label="🎯 点下面任意一句直接试试（支持自由组合颜色和大小！）",
                )
            with gr.Column(scale=5):
                viewer_3d = gr.Model3D(label="🧊 实时 3D 模型预览（鼠标拖动 360° 旋转 · 滚轮缩放）", height=480)
                status_md = gr.Markdown("👈 在左侧输入一句描述（如「生成一个蓝色火箭」），3D 模型会自动出现在这里！")

        send_btn.click(generate_reply, [msg_box, chatbot, temp_sl, topk_sl], [msg_box, chatbot, viewer_3d, status_md])
        msg_box.submit(generate_reply, [msg_box, chatbot, temp_sl, topk_sl], [msg_box, chatbot, viewer_3d, status_md])
        clear_btn.click(lambda: ([], None, "已清空"), outputs=[chatbot, viewer_3d, status_md])

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
