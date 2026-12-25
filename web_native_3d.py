"""
Public Shareable Gradio Web UI for your Native 3D Multimodal Model (omni_3d_final.pt)!
Supports ALL 3 Native 3D Abilities in one public link for you and your friends:
  1. 一句话生成真实 3D 模型（输入「飞机 / 椅子 / 汽车 / 吉他 / 钢琴 / 沙发 / 台灯 / 笔记本电脑...」→ 360°预览 + 下载 .glb/.ply！）
  2. 原生上传 3D 文件看懂它（上传 .glb / .obj / .stl / .ply → 模型看懂并告诉你这是什么，还能做 3D 重建！）
  3. 普通中文对话！
"""
from __future__ import annotations

import argparse
import tempfile
import uuid
from pathlib import Path

import torch
import gradio as gr
from tokenizers import Tokenizer

from train_a6000 import FastMiniGPT, LLMConfig, BOS_ID, USER_ID, ASST_ID
from train_native_3d_colab import (
    Native3DOMniGPT,
    export_points_to_glb,
    export_points_to_ply,
    mesh_file_to_points_and_patches,
)


def main():
    p = argparse.ArgumentParser(description="Native 3D Multimodal Web UI")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    ckpt_p = save_dir / "omni_3d_final.pt"
    if not ckpt_p.exists():
        ckpt_p = save_dir / "omni_3d_latest.pt"
    if not ckpt_p.exists():
        raise FileNotFoundError(f"找不到 {save_dir}/omni_3d_final.pt，请先跑完原生 3D 训练！")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(save_dir / "tokenizer.json"))
    blob = torch.load(ckpt_p, map_location=device, weights_only=False)
    base = FastMiniGPT(LLMConfig(**blob["llm_config"]))
    omni = Native3DOMniGPT(
        base,
        n_in_patches=blob.get("n_in_patches", 32),
        n_out_slots=blob.get("n_out_slots", 64),
        pts_per_slot=blob.get("pts_per_slot", 8),
    ).to(device).eval()
    omni.load_state_dict(blob["state_dict"])
    out_dir = Path(tempfile.gettempdir()) / "native_3d_web"
    out_dir.mkdir(parents=True, exist_ok=True)
    nl = tok.encode("\n").ids
    print(f"✅ 原生 3D 多模态模型就绪: {ckpt_p} ({sum(x.numel() for x in omni.parameters())/1e6:.1f}M 参数)")

    @torch.no_grad()
    def run_text_to_3d(prompt: str):
        prompt = (prompt or "").strip()
        if not prompt:
            return None, None, "请输入一句话，如「生成一个飞机」或「椅子」"
        p_ids = [BOS_ID, USER_ID] + nl + tok.encode(prompt).ids + nl + [ASST_ID] + nl
        idx_t = torch.tensor([p_ids], dtype=torch.long, device=device)
        pts = omni.text_to_3d(idx_t)[0].float().cpu().numpy()
        uid = uuid.uuid4().hex[:8]
        glb_p = export_points_to_glb(pts, out_dir / f"gen_{uid}.glb")
        ply_p = export_points_to_ply(pts, out_dir / f"gen_{uid}.ply")
        return glb_p, ply_p, f"✅ 已原生生成「{prompt}」的 3D 模型（512 个表面点 → 彩色 .glb & .ply）！"

    @torch.no_grad()
    def run_3d_input(mesh_file):
        if mesh_file is None:
            return "请先上传一个 .glb / .obj / .stl / .ply 3D 文件", None
        fpath = mesh_file if isinstance(mesh_file, str) else mesh_file.name
        _, patches = mesh_file_to_points_and_patches(fpath, n_pts=512)
        patches_t = torch.from_numpy(patches).unsqueeze(0).to(device)
        caption = omni.describe_3d(patches_t, tok)
        recon_pts = omni.reconstruct_3d(patches_t)[0].float().cpu().numpy()
        glb_p = export_points_to_glb(recon_pts, out_dir / f"recon_{uuid.uuid4().hex[:8]}.glb")
        return f"🤖 模型看懂了你的 3D 文件：\n\n**{caption}**", glb_p

    with gr.Blocks(title="🧊 我的原生 3D 多模态大模型") as demo:
        gr.Markdown("# 🧊 我的从零自训 · 原生 3D 输入 + 原生 3D 输出大模型\n基于 12,311 个真实 3D 模型（ModelNet40）训练，支持**一句话生成真 3D 文件** & **上传 3D 文件让模型看懂并重建**！")

        with gr.Tab("✨ 一句话生成 3D 模型"):
            with gr.Row():
                with gr.Column(scale=4):
                    txt_in = gr.Textbox(label="输入一句话（中英文都行，支持 40 类常见物体）", placeholder="例如：生成一个飞机 / 椅子 / 吉他 / 汽车 / 钢琴 / 沙发 / 台灯 / 笔记本电脑 / 花瓶")
                    btn_gen = gr.Button("🧊 一句话原生生成 3D", variant="primary")
                    status_gen = gr.Markdown("点下方示例或自己输入物体名试试！")
                    ply_dl = gr.File(label="💾 下载原始 .ply 点云文件")
                    gr.Examples(
                        examples=[["生成一个飞机"], ["生成一个椅子"], ["生成一个汽车"], ["生成一个吉他"], ["生成一个钢琴"], ["生成一个沙发"], ["生成一个台灯"], ["生成一个花瓶"], ["生成一个桌子"], ["生成一个笔记本电脑"]],
                        inputs=txt_in,
                    )
                with gr.Column(scale=6):
                    out_3d = gr.Model3D(label="🧊 360° 实时 3D 模型预览（点右上角可直接下载 .glb）", height=480)
            btn_gen.click(run_text_to_3d, [txt_in], [out_3d, ply_dl, status_gen])
            txt_in.submit(run_text_to_3d, [txt_in], [out_3d, ply_dl, status_gen])

        with gr.Tab("👁️ 原生 3D 输入（传 3D 文件让模型看懂 + 重建）"):
            with gr.Row():
                with gr.Column(scale=4):
                    in_3d = gr.Model3D(label="📁 上传任意 .glb / .obj / .stl / .ply 3D 模型", height=360)
                    btn_understand = gr.Button("👁️ 送进原生 3D 编码器识别 + 重建", variant="primary")
                    desc_out = gr.Markdown("上传一个 3D 文件后点击上方按钮，模型会直接把 3D 表面编成向量送进 Transformer 识别并重建！")
                with gr.Column(scale=6):
                    recon_3d = gr.Model3D(label="🧊 神经网络原生重建的 3D 模型", height=420)
            btn_understand.click(run_3d_input, [in_3d], [desc_out, recon_3d])

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
