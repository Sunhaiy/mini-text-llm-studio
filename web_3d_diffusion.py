"""
Interactive Native 3D Diffusion Sculpting Studio (`web_3d_diffusion.py`)
100% Powered by OUR OWN From-Scratch 3D Shape VAE + 3D-DiT Flow Matching Model (Zero external LLMs!):
  - Generate smooth watertight 3D meshes from pure Gaussian noise for 40 Chinese/English categories
  - LIVE SCULPTING TIMELINE: watch Step 0 (pure noise) -> Step 10 -> Step 20 -> Step 32 sculpt into a smooth 3D mesh!
  - HYBRID 3D MORPHING: blend ANY two objects (e.g., 50% Airplane + 50% Car) in latent space to invent NEW 3D shapes!
  - Zero-CDN 360° draggable HTML5 Canvas 3D viewer (never blank!) + Real `.glb` & `.obj` downloads!
"""
from __future__ import annotations

import argparse
import html
import json
import tempfile
import uuid
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import gradio as gr

from train_native_3d_colab import MODELNET40_ZH
from train_3d_diffusion import (
    DiT3DConfig,
    DiT3DFlow,
    Shape3DVAE,
    volume_to_mesh,
    export_mesh_files,
)


CHOICES_BILINGUAL = [f"{i:02d} · {zh} ({en})" for i, (en, zh) in enumerate(MODELNET40_ZH)]


def _parse_class_idx(choice_or_text: str) -> int:
    s = (choice_or_text or "").strip().lower()
    if s[:2].isdigit():
        idx = int(s[:2])
        if 0 <= idx < len(MODELNET40_ZH):
            return idx
    for i, (en, zh) in enumerate(MODELNET40_ZH):
        if zh in s or en.replace("_", " ") in s or en in s:
            return i
    return 0  # default airplane


def _mesh_to_offline_360_html(verts: np.ndarray, faces: np.ndarray, title: str = "3D 成品", height: int = 430) -> str:
    """Zero-CDN 360° draggable HTML5 Canvas 3D mesh viewer — renders 100% WATERTIGHT solid mesh (NEVER drops faces!)."""
    if len(verts) == 0 or len(faces) == 0:
        return (
            f"<div style='height:{height}px;display:flex;align-items:center;justify-content:center;"
            "background:#e6edf5;color:#475569;border-radius:10px;font-family:sans-serif;'>"
            "点击生成，看 100% 自研 3D 扩散模型从随机噪声一步步雕出光滑真 3D 网格！</div>"
        )

    # Compact indexed vertex + face arrays (zero triangle dropping -> 100% solid watertight surface!)
    v_flat = np.round(verts, 3).reshape(-1).tolist()
    f_flat = faces.astype(np.int32).reshape(-1).tolist()
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())

    data_str = json.dumps({
        "v": v_flat,
        "f": f_flat,
        "zmin": round(zmin, 3),
        "zmax": round(zmax, 3),
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "title": title,
    }, separators=(",", ":"))

    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#e6edf5;font-family:system-ui,sans-serif;user-select:none;}}
canvas{{width:100%;height:100%;display:block;cursor:grab;}}
canvas:active{{cursor:grabbing;}}
.hud{{position:fixed;left:10px;bottom:8px;font-size:12px;color:#1e293b;background:rgba(255,255,255,0.86);padding:4px 10px;border-radius:6px;pointer-events:none;font-weight:600;}}
</style></head><body>
<canvas id="c"></canvas>
<div class="hud" id="hud"></div>
<script>
const DATA = {data_str};
const V = DATA.v, F = DATA.f;
const nV = V.length / 3, nF = F.length / 3;
const c = document.getElementById('c');
const ctx = c.getContext('2d');
let yaw = 0.72, pitch = 0.42, zoom = 1.15, dragging = false, lx = 0, ly = 0;

let mnx=1e9,mny=1e9,mnz=1e9,mxx=-1e9,mxy=-1e9,mxz=-1e9;
for (let i=0;i<V.length;i+=3) {{
  if(V[i]<mnx)mnx=V[i]; if(V[i]>mxx)mxx=V[i];
  if(V[i+1]<mny)mny=V[i+1]; if(V[i+1]>mxy)mxy=V[i+1];
  if(V[i+2]<mnz)mnz=V[i+2]; if(V[i+2]>mxz)mxz=V[i+2];
}}
const cx=(mnx+mxx)/2||0, cy=(mny+mxy)/2||0, cz=(mnz+mxz)/2||0;
const rad = Math.max(Math.hypot(mxx-mnx, mxy-mny, mxz-mnz)*0.5, 0.25);
const zspan = Math.max(1e-5, DATA.zmax - DATA.zmin);
document.getElementById('hud').textContent = `${{DATA.title}} | 左键360°旋转 · 滚轮缩放 | ${{DATA.n_verts}} 顶点 · ${{DATA.n_faces}} 三角面`;

// Pre-allocate projected buffers & face normals for 60fps solid rendering
const px = new Float32Array(nV), py = new Float32Array(nV), pz = new Float32Array(nV);
const fnx = new Float32Array(nF), fny = new Float32Array(nF), fnz = new Float32Array(nF);
const fr = new Uint8Array(nF), fg = new Uint8Array(nF), fb = new Uint8Array(nF);
for (let i=0;i<nF;i++) {{
  const i0=F[i*3]*3, i1=F[i*3+1]*3, i2=F[i*3+2]*3;
  const ux=V[i1]-V[i0], uy=V[i1+1]-V[i0+1], uz=V[i1+2]-V[i0+2];
  const vx=V[i2]-V[i0], vy=V[i2+1]-V[i0+1], vz=V[i2+2]-V[i0+2];
  let nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
  const nl=Math.hypot(nx,ny,nz)||1;
  fnx[i]=nx/nl; fny[i]=ny/nl; fnz[i]=nz/nl;
  const zn = (((V[i0+2]+V[i1+2]+V[i2+2])/3) - DATA.zmin) / zspan;
  fr[i] = Math.round(62 + 130 * zn);
  fg[i] = Math.round(145 + 65 * (1 - Math.abs(zn - 0.5) * 2));
  fb[i] = Math.round(235 - 35 * zn);
}}

function resize() {{
  const dpr = Math.min(window.devicePixelRatio||1, 2);
  c.width = Math.floor(c.clientWidth * dpr);
  c.height = Math.floor(c.clientHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}}
function proj1(x, y, z, w, h, cyaw, syaw, cp, sp, sc) {{
  const x0=x-cx, y0=y-cy, z0=z-cz;
  const x1=x0*cyaw - y0*syaw, y1=x0*syaw + y0*cyaw;
  const z2=z0*cp - y1*sp, y2=z0*sp + y1*cp;
  const persp = 3.8 / (3.8 + y2 / rad);
  return [w*0.5 + x1*sc*persp, h*0.5 - z2*sc*persp, y2];
}}
function draw() {{
  const w = c.clientWidth, h = c.clientHeight;
  ctx.fillStyle = '#e6edf5'; ctx.fillRect(0, 0, w, h);
  const cyaw=Math.cos(yaw), syaw=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const sc = (Math.min(w, h) * 0.37 / rad) * zoom;

  ctx.strokeStyle = 'rgba(100,116,139,0.20)'; ctx.lineWidth = 1;
  const gStep = rad * 0.5;
  for (let k=-3; k<=3; k++) {{
    const a1=proj1(cx-3*gStep,cy+k*gStep,mnz,w,h,cyaw,syaw,cp,sp,sc);
    const a2=proj1(cx+3*gStep,cy+k*gStep,mnz,w,h,cyaw,syaw,cp,sp,sc);
    ctx.beginPath(); ctx.moveTo(a1[0],a1[1]); ctx.lineTo(a2[0],a2[1]); ctx.stroke();
    const b1=proj1(cx+k*gStep,cy-3*gStep,mnz,w,h,cyaw,syaw,cp,sp,sc);
    const b2=proj1(cx+k*gStep,cy+3*gStep,mnz,w,h,cyaw,syaw,cp,sp,sc);
    ctx.beginPath(); ctx.moveTo(b1[0],b1[1]); ctx.lineTo(b2[0],b2[1]); ctx.stroke();
  }}

  for (let i=0;i<nV;i++) {{
    const x0=V[i*3]-cx, y0=V[i*3+1]-cy, z0=V[i*3+2]-cz;
    const x1=x0*cyaw - y0*syaw, y1=x0*syaw + y0*cyaw;
    const z2=z0*cp - y1*sp, y2=z0*sp + y1*cp;
    const persp = 3.8 / (3.8 + y2 / rad);
    px[i] = w*0.5 + x1*sc*persp;
    py[i] = h*0.5 - z2*sc*persp;
    pz[i] = y2;
  }}

  // Collect visible faces (skip tiny back-facing or degenerate triangles for speed while staying 100% solid!)
  const order = [];
  for (let i=0;i<nF;i++) {{
    const a=F[i*3], b=F[i*3+1], d=F[i*3+2];
    order.push([i, (pz[a]+pz[b]+pz[d])*0.3333]);
  }}
  order.sort((u,v) => v[1] - u[1]);

  // Camera-space light direction for crisp 3D clay studio shading
  const lx=0.38, ly=-0.52, lz=0.76;
  ctx.lineWidth = 0.6;
  for (let k=0;k<order.length;k++) {{
    const i = order[k][0];
    const a=F[i*3], b=F[i*3+1], d=F[i*3+2];
    // Rotate normal with model so lighting feels anchored in studio
    const nx1 = fnx[i]*cyaw - fny[i]*syaw;
    const ny1 = fnx[i]*syaw + fny[i]*cyaw;
    const nz2 = fnz[i]*cp - ny1*sp;
    const ny2 = fnz[i]*sp + ny1*cp;
    const ndl = Math.abs(nx1*lx + ny2*ly + nz2*lz);
    const lit = 0.28 + 0.72 * ndl;
    const r = Math.min(255, Math.round(fr[i]*lit));
    const g = Math.min(255, Math.round(fg[i]*lit));
    const bl = Math.min(255, Math.round(fb[i]*lit));
    const col = `rgb(${{r}},${{g}},${{bl}})`;
    ctx.fillStyle = col;
    ctx.strokeStyle = col; // Stroke same color to seal hairline sub-pixel seams!
    ctx.beginPath();
    ctx.moveTo(px[a], py[a]); ctx.lineTo(px[b], py[b]); ctx.lineTo(px[d], py[d]);
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
  }}
}}
c.addEventListener('pointerdown', e => {{ dragging=true; lx=e.clientX; ly=e.clientY; c.setPointerCapture(e.pointerId); }});
c.addEventListener('pointerup', () => {{ dragging=false; }});
c.addEventListener('pointermove', e => {{
  if (!dragging) return;
  yaw += (e.clientX-lx)*0.01;
  pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY-ly)*0.01));
  lx=e.clientX; ly=e.clientY; draw();
}});
c.addEventListener('wheel', e => {{
  e.preventDefault();
  zoom = Math.max(0.25, Math.min(8.0, zoom * (e.deltaY > 0 ? 0.88 : 1.14)));
  draw();
}}, {{ passive: false }});
window.addEventListener('resize', resize);
resize();
</script></body></html>"""
    return f'<iframe srcdoc="{html.escape(doc, quote=True)}" style="width:100%;height:{height}px;border:none;border-radius:10px;background:#e6edf5;"></iframe>'


def main():
    p = argparse.ArgumentParser(description="Gradio Web UI for 100% From-Scratch Native 3D Diffusion Model")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    vae_p = save_dir / "vae_final.pt"
    dit_p = save_dir / "dit_final.pt"
    if not dit_p.exists():
        dit_p = save_dir / "dit_latest.pt"
    if not vae_p.exists() or not dit_p.exists():
        raise FileNotFoundError(f"在 {save_dir} 下未找到 vae_final.pt 或 dit_final.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae_blob = torch.load(vae_p, map_location=device, weights_only=False)
    dit_blob = torch.load(dit_p, map_location=device, weights_only=False)

    cfg = DiT3DConfig(**dit_blob["config"])
    vae = Shape3DVAE(latent_ch=cfg.latent_ch).to(device).eval()
    vae.load_state_dict(vae_blob["vae"])

    dit = DiT3DFlow(cfg).to(device).eval()
    dit.load_state_dict(dit_blob.get("ema_dit", dit_blob["dit"]))

    total_m = (vae.num_parameters() + dit.num_parameters()) / 1e6
    out_dir = Path(tempfile.gettempdir()) / "native_3d_diff_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 100% 自研原生 3D 扩散模型就绪！总参数={total_m:.1f}M (3D VAE + 3D-DiT Flow Matching)")

    @torch.no_grad()
    def _decode_latent_to_mesh(z_tok: torch.Tensor, iso_level: float):
        z_vol = (z_tok * cfg.latent_scale).transpose(1, 2).view(1, cfg.latent_ch, cfg.latent_res, cfg.latent_res, cfg.latent_res)
        vol = torch.sigmoid(vae.decode(z_vol))[0, 0].cpu().numpy()
        return volume_to_mesh(vol, level=iso_level)

    @torch.no_grad()
    def generate_3d(cat_a: str, cat_b: str, mix_ratio: float, steps: int, cfg_scale: float, seed: int, iso_level: float):
        idx_a = _parse_class_idx(cat_a)
        idx_b = _parse_class_idx(cat_b)
        alpha = float(mix_ratio)

        ca = dit.c_emb(torch.tensor([idx_a], device=device))
        cb = dit.c_emb(torch.tensor([idx_b], device=device))
        c_vec = (1.0 - alpha) * ca + alpha * cb

        s_mid1 = max(1, int(steps) // 3)
        s_mid2 = max(2, (int(steps) * 2) // 3)
        snaps_req = [0, s_mid1, s_mid2, int(steps)]
        z_final, snaps = dit.sample_ode(
            c_vec, steps=int(steps), cfg_scale=float(cfg_scale), seed=int(seed), return_trajectory_steps=snaps_req
        )

        # Decode final smooth 3D mesh + export real .glb and .obj!
        verts, faces = _decode_latent_to_mesh(z_final, float(iso_level))
        uid = uuid.uuid4().hex[:8]
        glb_p, obj_p = export_mesh_files(verts, faces, out_dir / f"diff3d_{uid}.glb", out_dir / f"diff3d_{uid}.obj")

        name_a = MODELNET40_ZH[idx_a][1]
        name_b = MODELNET40_ZH[idx_b][1]
        label_str = name_a if alpha <= 0.01 else (name_b if alpha >= 0.99 else f"{int((1-alpha)*100)}%{name_a} + {int(alpha*100)}%{name_b}")
        main_html = _mesh_to_offline_360_html(verts, faces, title=f"Step {int(steps)} 成品 · {label_str}", height=430)

        # Decode denoising sculpting snapshots (Step 0 noise -> mid1 -> mid2)
        v0, f0 = _decode_latent_to_mesh(snaps[0], float(iso_level))
        v1, f1 = _decode_latent_to_mesh(snaps[s_mid1], float(iso_level))
        v2, f2 = _decode_latent_to_mesh(snaps[s_mid2], float(iso_level))
        h0 = _mesh_to_offline_360_html(v0, f0, title="Step 0 · 纯随机高斯噪声", height=250)
        h1 = _mesh_to_offline_360_html(v1, f1, title=f"Step {s_mid1} · 粗轮廓浮现", height=250)
        h2 = _mesh_to_offline_360_html(v2, f2, title=f"Step {s_mid2} · 曲面雕刻成形", height=250)

        info = (
            f"🎉 生成完成！目标：{label_str} | 随机种子={seed} | 去噪步数={steps} | CFG={cfg_scale}\n"
            f"📐 Marching Cubes 提取真 3D 光滑网格：{len(verts):,} 个顶点，{len(faces):,} 个三角面！\n"
            f"💡 试试换个随机种子（同一类别能长出不同款式的椅子/飞机/汽车），或拉动「杂交融合滑块」创造新物种！"
        )
        return main_html, h0, h1, h2, glb_p, obj_p, info

    with gr.Blocks(title=f"🧊 100% 纯自研 · 原生 3D 扩散雕塑工坊 ({total_m:.1f}M)") as demo:
        gr.Markdown(
            f"# 🧊 100% 纯从零自研 · 原生 3D 扩散生成模型 ({total_m:.1f}M 参数)\n"
            f"**0 外部大模型权重！** 全部参数由你亲手在真实 3D 数据集上从零训练（`3D Shape VAE` + `3D-DiT Flow Matching` + `Marching Cubes`）——直接从随机噪声一步步雕出光滑真 3D 网格！"
        )
        with gr.Row():
            with gr.Column(scale=4):
                dd_a = gr.Dropdown(CHOICES_BILINGUAL, value=CHOICES_BILINGUAL[0], label="🎯 主物体类别 A（40 类真实 3D 模型）")
                dd_b = gr.Dropdown(CHOICES_BILINGUAL, value=CHOICES_BILINGUAL[8], label="🧬 杂交融合类别 B（可选，拉下方滑块玩跨物种融合！）")
                sl_mix = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="🔀 A ↔ B 隐空间杂交比例（0 = 纯A，0.5 = 一半A一半B，1 = 纯B）")
                with gr.Row():
                    sl_steps = gr.Slider(8, 64, value=32, step=4, label="去噪雕刻步数")
                    sl_cfg = gr.Slider(1.0, 8.0, value=4.0, step=0.5, label="引导强度 CFG")
                with gr.Row():
                    num_seed = gr.Number(value=42, precision=0, label="随机种子 Seed（换数字换款式！）")
                    sl_iso = gr.Slider(0.25, 0.75, value=0.48, step=0.02, label="表面阈值 Iso")
                btn_gen = gr.Button("✨ 从随机噪声雕出光滑 3D 模型！", variant="primary")
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载光滑 3D 模型 (.glb)")
                    obj_dl = gr.File(label="📐 下载通用 3D 网格 (.obj)")
                info_box = gr.Textbox(label="📋 生成状态", lines=4)
            with gr.Column(scale=6):
                main_3d = gr.HTML(value=_mesh_to_offline_360_html(np.zeros((0, 3)), np.zeros((0, 3))))
                gr.Markdown("### 🎬 亲眼看扩散去噪雕刻过程（纯噪声 → 粗轮廓 → 精细曲面）")
                with gr.Row():
                    snap0 = gr.HTML(value="")
                    snap1 = gr.HTML(value="")
                    snap2 = gr.HTML(value="")

        btn_gen.click(
            generate_3d,
            [dd_a, dd_b, sl_mix, sl_steps, sl_cfg, num_seed, sl_iso],
            [main_3d, snap0, snap1, snap2, glb_dl, obj_dl, info_box],
        )

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
