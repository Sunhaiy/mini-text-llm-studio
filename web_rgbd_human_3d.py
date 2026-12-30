"""
Interactive 100% From-Scratch High-Res Clothed Image-to-3D Human Studio (`web_rgbd_human_3d.py`)
Upload ANY dressed human / anime girl / character photo ->
  1. Auto background removal + tight vertical centering (192x192)
  2. YOUR 100% From-Scratch `DualDepthHumanUNet` predicts crisp Front Depth + Back Depth + Matching Back RGB!
  3. Stitches crisp Front Photo Colors + Front Depth + Back RGB + Back Depth into a
     100% WATERTIGHT, FULL-COLOR, 30,000+ FACE 3D HUMAN (`.glb` + `.obj`) — ZERO MARSHMALLOW BLUR!
"""
from __future__ import annotations

import argparse
import tempfile
import uuid
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import gradio as gr
from PIL import Image, ImageDraw

from train_rgbd_human_3d import DualDepthConfig, DualDepthHumanUNet, dual_rgbd_to_watertight_mesh
from train_human_3d_diffusion import export_clothed_human_mesh
from web_human_3d_diffusion import _clothed_human_360_html


def _segment_and_center_human(pil_img: Image.Image, res: int = 192) -> Tuple[np.ndarray, np.ndarray]:
    """Remove background cleanly with rembg and tightly center the person into [res x res] matching training framing."""
    rgba = None
    try:
        from rembg import remove
        rgba = remove(pil_img.convert("RGBA"))
    except Exception:
        rgba = pil_img.convert("RGBA")

    arr = np.asarray(rgba, dtype=np.uint8)
    alpha = arr[:, :, 3]
    # If input had no real alpha (e.g. rembg unavailable), threshold near-white/uniform corner bg
    if alpha.min() > 245:
        bg_col = arr[0, 0, :3].astype(np.float32)
        dist = np.linalg.norm(arr[:, :, :3].astype(np.float32) - bg_col, axis=-1)
        mask_raw = dist > 22.0
    else:
        mask_raw = alpha > 120

    ys, xs = np.nonzero(mask_raw)
    if len(ys) < 50:
        im_r = pil_img.convert("RGB").resize((res, res), Image.Resampling.LANCZOS)
        return np.asarray(im_r, dtype=np.uint8), np.ones((res, res), dtype=np.uint8)

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop_rgba = Image.fromarray(arr[y0:y1, x0:x1])

    # Scale tightly so max(h, w) fills 88% of [res x res] (exact match to training rasterizer!)
    target_span = int(res * 0.88)
    cw, ch = crop_rgba.size
    scale = target_span / max(cw, ch, 1)
    nw, nh = max(1, int(round(cw * scale))), max(1, int(round(ch * scale)))
    crop_r = crop_rgba.resize((nw, nh), Image.Resampling.LANCZOS)

    canvas = Image.new("RGBA", (res, res), (240, 240, 240, 0))
    ox = (res - nw) // 2
    oy = (res - nh) // 2
    canvas.paste(crop_r, (ox, oy))
    c_arr = np.asarray(canvas, dtype=np.uint8)
    mask = (c_arr[:, :, 3] > 110).astype(np.uint8)
    rgb = np.where(mask[..., None] > 0, c_arr[:, :, :3], 240).astype(np.uint8)
    return rgb, mask


def _make_diagnostic_strip(front_rgb: np.ndarray, fd: np.ndarray, bd: np.ndarray, back_rgb: np.ndarray, mask: np.ndarray) -> Image.Image:
    """Create a 4-panel visual strip: Front RGB | Pred Front Depth | Pred Back Depth | Pred Back RGB."""
    R = front_rgb.shape[0]
    m = mask > 0

    def _depth_vis(d: np.ndarray, invert: bool = False) -> np.ndarray:
        out = np.full((R, R, 3), 235, dtype=np.uint8)
        if m.any():
            vals = -d[m] if invert else d[m]
            lo, hi = float(np.percentile(vals, 2)), float(np.percentile(vals, 98))
            norm = np.clip((vals - lo) / max(1e-4, hi - lo), 0.0, 1.0)
            # Clean blue-cyan-white relief colormap
            out[m, 0] = (35 + 210 * norm).astype(np.uint8)
            out[m, 1] = (75 + 170 * norm).astype(np.uint8)
            out[m, 2] = (140 + 110 * norm).astype(np.uint8)
        return out

    panels = [
        ("1. Front RGB", front_rgb),
        ("2. Pred Front Depth", _depth_vis(fd, invert=True)),
        ("3. Pred Back Depth", _depth_vis(bd, invert=False)),
        ("4. Pred Back RGB", np.where(m[..., None], back_rgb, 240).astype(np.uint8)),
    ]
    strip = Image.new("RGB", (R * 4, R + 24), (240, 244, 248))
    draw = ImageDraw.Draw(strip)
    for i, (title, arr) in enumerate(panels):
        strip.paste(Image.fromarray(arr), (i * R, 24))
        draw.text((i * R + 6, 5), title, fill=(30, 41, 59))
    return strip


def main():
    p = argparse.ArgumentParser(description="100% From-Scratch High-Res Clothed Image-to-3D Human Studio")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    ckpt_p = save_dir / "rgbd_human_final.pt"
    if not ckpt_p.exists():
        ckpt_p = save_dir / "rgbd_human_latest.pt"
    if not ckpt_p.exists():
        raise FileNotFoundError(f"在 {save_dir} 下未找到 rgbd_human_final.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(ckpt_p, map_location=device, weights_only=False)
    cfg = DualDepthConfig(**blob["config"])
    model = DualDepthHumanUNet(cfg).to(device).eval()
    model.load_state_dict(blob.get("ema_model", blob["model"]))

    n_params = model.num_parameters() / 1e6
    out_dir = Path(tempfile.gettempdir()) / "rgbd_human_3d_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 100% 从零自研『高清穿衣人类图生 3D』模型就绪！参数={n_params:.1f}M | 分辨率={cfg.res}×{cfg.res}")

    @torch.no_grad()
    def reconstruct_3d(pil_img: Image.Image, depth_scale: float):
        if pil_img is None:
            empty = _clothed_human_360_html(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8), cull_body_faces=0)
            return empty, None, None, None, "请上传一张正面全身穿衣人像 / 动漫角色图！"

        front_rgb, mask = _segment_and_center_human(pil_img, res=cfg.res)
        x_rgb = torch.from_numpy(front_rgb).to(device).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        m_t = torch.from_numpy(mask).to(device).unsqueeze(0).unsqueeze(0).float()
        x_in = torch.cat([(x_rgb * 2.0 - 1.0) * m_t, m_t], dim=1)

        fd_t, bd_t, brgb_t = model(x_in)
        fd = fd_t[0, 0].cpu().numpy()
        bd = bd_t[0, 0].cpu().numpy()
        back_rgb = (brgb_t[0].permute(1, 2, 0).cpu().numpy() * 255.0).clip(0, 255).astype(np.uint8)

        verts, faces, fcols = dual_rgbd_to_watertight_mesh(front_rgb, fd, back_rgb, bd, mask, depth_scale=float(depth_scale))
        uid = uuid.uuid4().hex[:8]
        glb_p, obj_p = export_clothed_human_mesh(verts, faces, fcols, out_dir / f"human_rgbd_{uid}.glb", out_dir / f"human_rgbd_{uid}.obj")

        html_360 = _clothed_human_360_html(verts, faces, fcols, title=f"100% 自研高清穿衣 3D 成品 ({cfg.res}×{cfg.res} RGB-D)", height=500, cull_body_faces=0)
        diag_img = _make_diagnostic_strip(front_rgb, fd, bd, back_rgb, mask)

        info = (
            f"🎉 高清穿衣彩色 3D 人类重建完成！（零体素模糊！）\n"
            f"📐 密闭彩色 3D 网格：{len(verts):,} 顶点 · {len(faces):,} 彩色三角面\n"
            f"💡 左键 360° 转到背面看看你的模型脑补的背面头发和衣服，下载彩色 .glb 可直接进 Blender！"
        )
        return html_360, diag_img, glb_p, obj_p, info

    with gr.Blocks(title=f"👗 100% 自研 · 高清穿衣人类图生 3D ({n_params:.1f}M)") as demo:
        gr.Markdown(
            f"# 👗 100% 纯从零自研 · 高清穿衣彩色图生 3D 人类 ({n_params:.1f}M 参数)\n"
            f"在 **VRoidHub 真实穿衣 3D 角色库** 上从零训练！采用 **双面高清 {cfg.res}×{cfg.res} RGB-D 像素对齐缝合架构**——彻底告别 `64³` 棉花糖，保留清晰五官、衣服纹理与颜色，同时由你的网络雕出 3D 立体厚度并脑补背面颜色！"
        )
        with gr.Row():
            with gr.Column(scale=4):
                img_in = gr.Image(type="pil", label="🖼️ 上传一张正面全身穿衣人像 / 动漫角色图片（试试刚才那张米白毛衣女生！）", height=360)
                sl_depth = gr.Slider(0.6, 1.8, value=1.1, step=0.1, label="3D 立体厚度倍率")
                btn_go = gr.Button("✨ 1 秒高清图生彩色 3D 人类！", variant="primary")
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载高清彩色 3D (.glb)")
                    obj_dl = gr.File(label="📐 下载 3D 网格 (.obj)")
                info_box = gr.Textbox(label="📋 重建状态", lines=4)
            with gr.Column(scale=6):
                html_out = gr.HTML(value=_clothed_human_360_html(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8), cull_body_faces=0))
                diag_out = gr.Image(label="🔍 网络内部透视：原图 | 预测正面深度 | 预测背面深度 | 脑补背面彩色图", height=220)

        btn_go.click(reconstruct_3d, [img_in, sl_depth], [html_out, diag_out, glb_dl, obj_dl, info_box])

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
