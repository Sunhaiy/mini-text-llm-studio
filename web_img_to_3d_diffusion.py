"""
Interactive 100% From-Scratch Colored Image-to-3D Diffusion Studio (`web_img_to_3d_diffusion.py`)
Upload ANY 2D character/human/object image ->
  DINOv2 Eye [257x768] -> YOUR From-Scratch ImageDiT3DFlow -> YOUR ColoredShape3DVAE (64^3 Geometry + RGB!)
  -> Live 4-step Sculpting Timeline + Full-Color 360° Interactive Viewer + `.glb` / `.obj` Download!
"""
from __future__ import annotations

import argparse
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch
import gradio as gr
from PIL import Image

from train_img_to_3d_diffusion import (
    ImgDiT3DConfig,
    ColoredShape3DVAE,
    ImageDiT3DFlow,
    FrozenDINOv2Eye,
    colored_volume_to_mesh,
)
from train_human_3d_diffusion import export_clothed_human_mesh
from web_human_3d_diffusion import _clothed_human_360_html


def _remove_bg_optional(pil_img: Image.Image) -> Image.Image:
    try:
        from rembg import remove
        rgba = remove(pil_img.convert("RGBA"))
        bg = Image.new("RGBA", rgba.size, (240, 244, 248, 255))
        return Image.alpha_composite(bg, rgba).convert("RGB")
    except Exception:
        return pil_img.convert("RGB")


def main():
    p = argparse.ArgumentParser(description="Gradio Web UI for 100% From-Scratch Colored Image-to-3D Diffusion")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    vae_p = save_dir / "colored_vae_final.pt"
    dit_p = save_dir / "img_dit_final.pt"
    if not dit_p.exists():
        dit_p = save_dir / "img_dit_latest.pt"
    if not vae_p.exists() or not dit_p.exists():
        raise FileNotFoundError(f"在 {save_dir} 下未找到 colored_vae_final.pt 或 img_dit_final.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_blob = torch.load(vae_p, map_location=device, weights_only=False)
    dit_blob = torch.load(dit_p, map_location=device, weights_only=False)

    cfg = ImgDiT3DConfig(**dit_blob["config"])
    vae = ColoredShape3DVAE(latent_ch=cfg.latent_ch).to(device).eval()
    vae.load_state_dict(vae_blob["vae"])

    dit = ImageDiT3DFlow(cfg).to(device).eval()
    dit.load_state_dict(dit_blob.get("ema_dit", dit_blob["dit"]))

    eye = FrozenDINOv2Eye(cfg.vision_encoder_name, device=device)
    total_m = (vae.num_parameters() + dit.num_parameters()) / 1e6
    out_dir = Path(tempfile.gettempdir()) / "img_to_3d_self_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 100% 自研彩色 64^3 图生 3D 模型就绪！自研 3D 参数={total_m:.1f}M")

    @torch.no_grad()
    def _decode(z_tok: torch.Tensor, iso_level: float):
        zv = (z_tok * cfg.latent_scale).transpose(1, 2).view(1, cfg.latent_ch, cfg.latent_res, cfg.latent_res, cfg.latent_res)
        vol4 = torch.sigmoid(vae.decode(zv))[0].cpu().numpy()
        return colored_volume_to_mesh(vol4, level=iso_level, smooth_iters=2)

    @torch.no_grad()
    def run_img_to_3d(pil_img: Image.Image, do_rembg: bool, steps: int, cfg_scale: float, seed: int, iso_level: float):
        if pil_img is None:
            empty = _clothed_human_360_html(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8))
            return empty, "", "", "", None, None, "请先上传一张人物/角色/物体图片！"

        img_clean = _remove_bg_optional(pil_img) if do_rembg else pil_img.convert("RGB")
        iseq, ipool = eye.encode_images([img_clean])

        s1 = max(1, int(steps) // 3)
        s2 = max(2, (int(steps) * 2) // 3)
        z_final, snaps = dit.sample_ode_image(
            iseq, ipool, steps=int(steps), cfg_scale=float(cfg_scale), seed=int(seed),
            return_trajectory_steps=[0, s1, s2, int(steps)],
        )

        verts, faces, fcols = _decode(z_final, float(iso_level))
        uid = uuid.uuid4().hex[:8]
        glb_p, obj_p = export_clothed_human_mesh(verts, faces, fcols, out_dir / f"i23d_{uid}.glb", out_dir / f"i23d_{uid}.obj")

        main_html = _clothed_human_360_html(verts, faces, fcols, title=f"Step {int(steps)} 彩色 64³ 成品", height=470, cull_body_faces=0)
        v0, f0, c0 = _decode(snaps[0], float(iso_level))
        v1, f1, c1 = _decode(snaps[s1], float(iso_level))
        v2, f2, c2 = _decode(snaps[s2], float(iso_level))
        h0 = _clothed_human_360_html(v0, f0, c0, title="Step 0 · 随机噪声", height=240, cull_body_faces=0)
        h1 = _clothed_human_360_html(v1, f1, c1, title=f"Step {s1} · DINOv2 轮廓初现", height=240, cull_body_faces=0)
        h2 = _clothed_human_360_html(v2, f2, c2, title=f"Step {s2} · 几何与颜色同步成形", height=240, cull_body_faces=0)

        info = (
            f"🎉 自研彩色图生 3D 完成！Seed={seed} | 步数={steps} | CFG={cfg_scale}\n"
            f"📐 64³ 彩色 Marching Cubes 网格：{len(verts):,} 顶点 · {len(faces):,} 彩色三角面！\n"
            f"💡 可直接下载下方彩色 .glb 拖进 Blender / Unity！"
        )
        return main_html, h0, h1, h2, glb_p, obj_p, info

    with gr.Blocks(title=f"🖼️ 100% 纯自研 · 彩色 64³ 图生 3D 扩散工坊 ({total_m:.1f}M)") as demo:
        gr.Markdown(
            f"# 🖼️ 100% 纯从零自研 · 彩色 64³ 图生 3D 扩散模型 ({total_m:.1f}M 自研 3D 参数)\n"
            f"在 **真实穿衣带骨骼 3D 角色库（`Objaverse-XL-Rigged`）** 上从零训练！上传任意 2D 角色图 → `DINOv2` 视觉块引导 → **同步扩散生成 3D 几何 + 真实 RGB 表面颜色**！"
        )
        with gr.Row():
            with gr.Column(scale=4):
                img_in = gr.Image(type="pil", label="🖼️ 上传一张 2D 角色/人物/物体图片", height=320)
                cb_rembg = gr.Checkbox(value=True, label="自动抠图去背景")
                btn_go = gr.Button("✨ 一键从图片雕出彩色 3D 模型！", variant="primary")
                with gr.Row():
                    sl_steps = gr.Slider(12, 64, value=36, step=4, label="去噪步数")
                    sl_cfg = gr.Slider(1.0, 9.0, value=5.0, step=0.5, label="图像贴合度 CFG")
                with gr.Row():
                    num_seed = gr.Number(value=42, precision=0, label="随机种子")
                    sl_iso = gr.Slider(0.25, 0.75, value=0.46, step=0.02, label="表面阈值 Iso")
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载彩色 3D 模型 (.glb)")
                    obj_dl = gr.File(label="📐 下载 3D 网格 (.obj)")
                info_box = gr.Textbox(label="📋 生成状态", lines=4)
            with gr.Column(scale=6):
                main_3d = gr.HTML(value=_clothed_human_360_html(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)))
                gr.Markdown("### 🎬 亲眼看图生 3D 扩散过程（纯噪声 → 轮廓 → 彩色成品）")
                with gr.Row():
                    snap0 = gr.HTML(value="")
                    snap1 = gr.HTML(value="")
                    snap2 = gr.HTML(value="")

        btn_go.click(
            run_img_to_3d,
            [img_in, cb_rembg, sl_steps, sl_cfg, num_seed, sl_iso],
            [main_3d, snap0, snap1, snap2, glb_dl, obj_dl, info_box],
        )

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
