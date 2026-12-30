"""
Interactive Free-Form Text-to-3D Native Diffusion Studio (`web_text_to_3d_diffusion.py`)
Type ANY Chinese or English sentence (e.g., "一把带扶手的复古木椅", "a sleek red sports car with rear wing", "一把中世纪长剑")
-> Encoded into multilingual semantic tokens -> 3D-DiT Cross-Attention denoises pure Gaussian noise into a smooth 3D mesh!
-> Live 4-step sculpting timeline (Noise -> Outline -> Sculpted -> Final) + Zero-CDN 360° viewer + `.glb` / `.obj` download!
"""
from __future__ import annotations

import argparse
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch
import gradio as gr

from train_3d_diffusion import Shape3DVAE, volume_to_mesh, export_mesh_files
from train_text_to_3d_diffusion import TextDiT3DConfig, DiT3DTextFlow, FrozenTextEncoder
from web_3d_diffusion import _mesh_to_offline_360_html


def main():
    p = argparse.ArgumentParser(description="Gradio Web UI for Free-Form Text-to-3D Native Diffusion Model")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    vae_p = save_dir / "vae_final.pt"
    dit_p = save_dir / "text_dit_final.pt"
    if not dit_p.exists():
        dit_p = save_dir / "text_dit_latest.pt"
    if not vae_p.exists() or not dit_p.exists():
        raise FileNotFoundError(f"在 {save_dir} 下未找到 vae_final.pt 或 text_dit_final.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_blob = torch.load(vae_p, map_location=device, weights_only=False)
    dit_blob = torch.load(dit_p, map_location=device, weights_only=False)

    cfg = TextDiT3DConfig(**dit_blob["config"])
    vae = Shape3DVAE(latent_ch=cfg.latent_ch).to(device).eval()
    vae.load_state_dict(vae_blob["vae"])

    dit = DiT3DTextFlow(cfg).to(device).eval()
    dit.load_state_dict(dit_blob.get("ema_dit", dit_blob["dit"]))

    txt_enc = FrozenTextEncoder(cfg.text_encoder_name, device=device, max_len=cfg.max_text_len)
    total_m = (vae.num_parameters() + dit.num_parameters()) / 1e6
    out_dir = Path(tempfile.gettempdir()) / "text_to_3d_diff_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 自由文字 Text-to-3D 原生扩散模型就绪！自研 3D 参数={total_m:.1f}M")

    @torch.no_grad()
    def _decode(z_tok: torch.Tensor, iso_level: float):
        z_vol = (z_tok * cfg.latent_scale).transpose(1, 2).view(1, cfg.latent_ch, cfg.latent_res, cfg.latent_res, cfg.latent_res)
        vol = torch.sigmoid(vae.decode(z_vol))[0, 0].cpu().numpy()
        return volume_to_mesh(vol, level=iso_level)

    @torch.no_grad()
    def generate_from_text(prompt: str, steps: int, cfg_scale: float, seed: int, iso_level: float):
        prompt = (prompt or "").strip()
        if not prompt:
            empty = _mesh_to_offline_360_html(np.zeros((0, 3)), np.zeros((0, 3)))
            return empty, "", "", "", None, None, "请输入你想生成的 3D 物体文字描述（中英文都支持！）"

        t_seq, t_pool, t_mask = txt_enc.encode_batch([prompt])
        s1 = max(1, int(steps) // 3)
        s2 = max(2, (int(steps) * 2) // 3)
        z_final, snaps = dit.sample_ode_text(
            t_seq, t_pool, t_mask,
            steps=int(steps), cfg_scale=float(cfg_scale), seed=int(seed),
            return_trajectory_steps=[0, s1, s2, int(steps)],
        )

        verts, faces = _decode(z_final, float(iso_level))
        uid = uuid.uuid4().hex[:8]
        glb_p, obj_p = export_mesh_files(verts, faces, out_dir / f"txt3d_{uid}.glb", out_dir / f"txt3d_{uid}.obj")

        short_p = prompt[:24] + ("..." if len(prompt) > 24 else "")
        main_html = _mesh_to_offline_360_html(verts, faces, title=f"Step {int(steps)} 成品 · {short_p}", height=430)

        v0, f0 = _decode(snaps[0], float(iso_level))
        v1, f1 = _decode(snaps[s1], float(iso_level))
        v2, f2 = _decode(snaps[s2], float(iso_level))
        h0 = _mesh_to_offline_360_html(v0, f0, title="Step 0 · 纯随机高斯噪声", height=240)
        h1 = _mesh_to_offline_360_html(v1, f1, title=f"Step {s1} · 文字语义引导初现轮廓", height=240)
        h2 = _mesh_to_offline_360_html(v2, f2, title=f"Step {s2} · Cross-Attn 精细雕刻", height=240)

        info = (
            f"🎉 文字生 3D 完成！提示词：「{prompt}」| Seed={seed} | 步数={steps} | CFG={cfg_scale}\n"
            f"📐 Marching Cubes 光滑真 3D 网格：{len(verts):,} 顶点，{len(faces):,} 三角面！\n"
            f"💡 试试改形容词（如“圆背/方背”、“跑车/卡车”、“中世纪剑/木屋”）或换 Seed 探索不同款式！"
        )
        return main_html, h0, h1, h2, glb_p, obj_p, info

    with gr.Blocks(title=f"✨ 自研自由文字 Text-to-3D 扩散工坊 ({total_m:.1f}M)") as demo:
        gr.Markdown(
            f"# ✨ 自研自由文字 · Text-to-3D 原生扩散模型 ({total_m:.1f}M 3D 参数)\n"
            f"输入**任意中文或英文一句话描述** → 中英共享语义编码 → **Text Cross-Attention 3D-DiT Flow Matching** 从纯噪声一步步雕出光滑真 3D 网格！"
        )
        with gr.Row():
            with gr.Column(scale=4):
                prompt_box = gr.Textbox(
                    label="📝 用中文或英文自由描述你想生成的 3D 物体",
                    placeholder="例如：一架流线型双翼喷气式飞机 / a wooden chair with armrests and four legs",
                    lines=2,
                )
                btn_gen = gr.Button("✨ 一句话从噪声雕出 3D 模型！", variant="primary")
                with gr.Row():
                    sl_steps = gr.Slider(12, 64, value=36, step=4, label="去噪雕刻步数")
                    sl_cfg = gr.Slider(1.0, 10.0, value=5.5, step=0.5, label="文字遵循度 CFG")
                with gr.Row():
                    num_seed = gr.Number(value=42, precision=0, label="随机种子 Seed")
                    sl_iso = gr.Slider(0.25, 0.75, value=0.48, step=0.02, label="表面阈值 Iso")
                gr.Examples(
                    examples=[
                        ["一架带双翼和尾翼的流线型喷气式飞机"],
                        ["一把带四条腿和靠背的经典木椅子"],
                        ["一辆造型流畅的红色跑车"],
                        ["a rustic wooden house with a gable roof"],
                        ["a medieval sword with a detailed handle"],
                        ["a modern sofa with plush cushions"],
                        ["一把精致的民谣木吉他"],
                    ],
                    inputs=prompt_box,
                )
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载光滑 3D 模型 (.glb)")
                    obj_dl = gr.File(label="📐 下载通用 3D 网格 (.obj)")
                info_box = gr.Textbox(label="📋 生成状态", lines=4)
            with gr.Column(scale=6):
                main_3d = gr.HTML(value=_mesh_to_offline_360_html(np.zeros((0, 3)), np.zeros((0, 3))))
                gr.Markdown("### 🎬 亲眼看文字一步步把随机噪声雕成 3D 实体")
                with gr.Row():
                    snap0 = gr.HTML(value="")
                    snap1 = gr.HTML(value="")
                    snap2 = gr.HTML(value="")

        outs = [main_3d, snap0, snap1, snap2, glb_dl, obj_dl, info_box]
        btn_gen.click(generate_from_text, [prompt_box, sl_steps, sl_cfg, num_seed, sl_iso], outs)
        prompt_box.submit(generate_from_text, [prompt_box, sl_steps, sl_cfg, num_seed, sl_iso], outs)

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
