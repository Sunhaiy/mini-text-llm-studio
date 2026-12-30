"""
Interactive High-Precision 3D Human Diffusion Sculpting Studio (`web_human_3d_diffusion.py`)
100% Powered by OUR OWN From-Scratch `HumanDiT3D` Flow-Matching Diffusion Model + Apache-2.0 `Anny` 13,718-Vertex Topology!
Features:
  - Type ANY Chinese or English description of a person (gender, age, height, muscle, weight, face, expression, skin tone, 3D pose!)
  - Outputs a RAZOR-SHARP 13,718-vertex, 27,420-face anatomically accurate colored 3D human (`.glb` & `.obj`)!
  - LIVE 4-STEP DIFFUSION SCULPTING TIMELINE: watch random noise morph step-by-step into a lifelike 3D human!
  - ZERO-CDN 360° draggable HTML5 Canvas 3D viewer (front-facing, studio skin lighting, smooth solid shading!)
  - Optional Dual-Person Genetic Morphing (blend two text descriptions in latent space!)
"""
from __future__ import annotations

import argparse
import html
import json
import tempfile
import uuid
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import gradio as gr
import anny

from train_text_to_3d_diffusion import FrozenTextEncoder
from train_human_3d_diffusion import (
    HumanDiTConfig,
    HumanDiT3D,
    genome_to_anny_mesh,
    export_human_mesh,
)


def _human_360_html(verts: np.ndarray, faces: np.ndarray, skin_rgb: Tuple[int, int, int], title: str = "3D 人类成品", height: int = 470, init_yaw: float = 0.28) -> str:
    """Zero-CDN 360° draggable studio 3D human viewer with warm skin shading & front-facing default camera."""
    if len(verts) == 0 or len(faces) == 0:
        return (
            f"<div style='height:{height}px;display:flex;align-items:center;justify-content:center;"
            "background:#e8eef5;color:#475569;border-radius:10px;font-family:sans-serif;'>"
            "输入任意中文/英文人物描述，看你的 100% 自研 3D 人类扩散模型雕出 13,718 顶点高精度 3D 人类！</div>"
        )

    v_flat = np.round(verts, 3).reshape(-1).tolist()
    f_flat = faces.astype(np.int32).reshape(-1).tolist()
    data_str = json.dumps({
        "v": v_flat,
        "f": f_flat,
        "rgb": list(skin_rgb),
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "title": title,
        "init_yaw": init_yaw,
    }, separators=(",", ":"))

    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:linear-gradient(180deg,#dce5f0 0%,#eef3f8 100%);font-family:system-ui,sans-serif;user-select:none;}}
canvas{{width:100%;height:100%;display:block;cursor:grab;}}
canvas:active{{cursor:grabbing;}}
.hud{{position:fixed;left:10px;bottom:8px;font-size:12px;color:#1e293b;background:rgba(255,255,255,0.88);padding:4px 10px;border-radius:6px;pointer-events:none;font-weight:600;box-shadow:0 1px 4px rgba(0,0,0,0.08);}}
</style></head><body>
<canvas id="c"></canvas>
<div class="hud" id="hud"></div>
<script>
const DATA = {data_str};
const V = DATA.v, F = DATA.f, RGB = DATA.rgb;
const nV = V.length / 3, nF = F.length / 3;
const c = document.getElementById('c');
const ctx = c.getContext('2d');
let yaw = DATA.init_yaw || 0.28, pitch = 0.08, zoom = 1.08, dragging = false, lx = 0, ly = 0;

let mnx=1e9,mny=1e9,mnz=1e9,mxx=-1e9,mxy=-1e9,mxz=-1e9;
for (let i=0;i<V.length;i+=3) {{
  if(V[i]<mnx)mnx=V[i]; if(V[i]>mxx)mxx=V[i];
  if(V[i+1]<mny)mny=V[i+1]; if(V[i+1]>mxy)mxy=V[i+1];
  if(V[i+2]<mnz)mnz=V[i+2]; if(V[i+2]>mxz)mxz=V[i+2];
}}
const cx=(mnx+mxx)/2||0, cy=(mny+mxy)/2||0, cz=(mnz+mxz)/2||0;
const rad = Math.max(Math.hypot(mxx-mnx, mxy-mny, mxz-mnz)*0.5, 0.25);
document.getElementById('hud').textContent = `${{DATA.title}} | 左键360°旋转 · 滚轮放大看五官 | ${{DATA.n_verts}} 顶点 · ${{DATA.n_faces}} 面`;

const px = new Float32Array(nV), py = new Float32Array(nV), pz = new Float32Array(nV);
const fnx = new Float32Array(nF), fny = new Float32Array(nF), fnz = new Float32Array(nF);
for (let i=0;i<nF;i++) {{
  const i0=F[i*3]*3, i1=F[i*3+1]*3, i2=F[i*3+2]*3;
  const ux=V[i1]-V[i0], uy=V[i1+1]-V[i0+1], uz=V[i1+2]-V[i0+2];
  const vx=V[i2]-V[i0], vy=V[i2+1]-V[i0+1], vz=V[i2+2]-V[i0+2];
  let nx=uy*vz-uz*vy, ny=uz*vx-ux*vz, nz=ux*vy-uy*vx;
  const nl=Math.hypot(nx,ny,nz)||1;
  fnx[i]=nx/nl; fny[i]=ny/nl; fnz[i]=nz/nl;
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
  const persp = 4.2 / (4.2 + y2 / rad);
  return [w*0.5 + x1*sc*persp, h*0.5 - z2*sc*persp, y2];
}}
function draw() {{
  const w = c.clientWidth, h = c.clientHeight;
  ctx.clearRect(0, 0, w, h);
  const cyaw=Math.cos(yaw), syaw=Math.sin(yaw), cp=Math.cos(pitch), sp=Math.sin(pitch);
  const sc = (Math.min(w, h) * 0.43 / rad) * zoom;

  // Floor grid at feet z = mnz
  ctx.strokeStyle = 'rgba(100,116,139,0.22)'; ctx.lineWidth = 1;
  const gStep = rad * 0.35;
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
    const persp = 4.2 / (4.2 + y2 / rad);
    px[i] = w*0.5 + x1*sc*persp;
    py[i] = h*0.5 - z2*sc*persp;
    pz[i] = y2;
  }}

  // Fast back-face culling + depth sort (anny outward normals have area2 <= 0 in Y-down canvas!)
  const order = [];
  for (let i=0;i<nF;i++) {{
    const a=F[i*3], b=F[i*3+1], d=F[i*3+2];
    const area2 = (px[b]-px[a])*(py[d]-py[a]) - (py[b]-py[a])*(px[d]-px[a]);
    if (area2 > 0) continue; // Keep ONLY front-facing outward skin triangles!
    order.push([i, (pz[a]+pz[b]+pz[d])*0.3333]);
  }}
  order.sort((u,v) => v[1] - u[1]);

  // Three-point studio key (front-top-right: -Y is toward camera!) + rim lighting
  const klx=0.35, kly=-0.78, klz=0.52;
  const rlx=-0.65, rly=0.50, rlz=0.56;
  ctx.lineWidth = 0.5;
  for (let k=0;k<order.length;k++) {{
    const i = order[k][0];
    const a=F[i*3], b=F[i*3+1], d=F[i*3+2];
    const nx1 = fnx[i]*cyaw - fny[i]*syaw;
    const ny1 = fnx[i]*syaw + fny[i]*cyaw;
    const nz2 = fnz[i]*cp - ny1*sp;
    const ny2 = fnz[i]*sp + ny1*cp;
    const key = Math.max(0, nx1*klx + ny2*kly + nz2*klz);
    const rim = Math.max(0, -(nx1*rlx + ny2*rly + nz2*rlz)) * 0.25;
    const lit = 0.26 + 0.68 * key + rim;
    const r = Math.min(255, Math.round(RGB[0]*lit));
    const g = Math.min(255, Math.round(RGB[1]*lit));
    const bl = Math.min(255, Math.round(RGB[2]*lit));
    const col = `rgb(${{r}},${{g}},${{bl}})`;
    ctx.fillStyle = col;
    ctx.strokeStyle = col;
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
  pitch = Math.max(-1.4, Math.min(1.4, pitch + (e.clientY-ly)*0.01));
  lx=e.clientX; ly=e.clientY; draw();
}});
c.addEventListener('wheel', e => {{
  e.preventDefault();
  zoom = Math.max(0.35, Math.min(6.5, zoom * (e.deltaY > 0 ? 0.88 : 1.14)));
  draw();
}}, {{ passive: false }});
window.addEventListener('resize', resize);
resize();
</script></body></html>"""
    return f'<iframe srcdoc="{html.escape(doc, quote=True)}" style="width:100%;height:{height}px;border:none;border-radius:10px;background:#dce5f0;"></iframe>'


def main():
    p = argparse.ArgumentParser(description="Interactive High-Precision 3D Human Diffusion Studio")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    ckpt_p = save_dir / "human_dit_final.pt"
    if not ckpt_p.exists():
        ckpt_p = save_dir / "human_dit_latest.pt"
    if not ckpt_p.exists():
        raise FileNotFoundError(f"在 {save_dir} 下未找到 human_dit_final.pt")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(ckpt_p, map_location=device, weights_only=False)
    cfg = HumanDiTConfig(**blob["config"])
    g_mean = np.array(cfg.genome_mean, dtype=np.float32)
    g_std = np.array(cfg.genome_std, dtype=np.float32)

    model = HumanDiT3D(cfg).to(device).eval()
    model.load_state_dict(blob.get("ema_model", blob["model"]))
    txt_enc = FrozenTextEncoder(cfg.text_encoder_name, device=device, max_len=cfg.max_text_len)
    anny_m = anny.Anny(local_changes="default", facial_actions="all")

    n_params = model.num_parameters() / 1e6
    out_dir = Path(tempfile.gettempdir()) / "human_3d_diff_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 100% 自研高精度 3D 人类扩散模型就绪！参数量={n_params:.1f}M | 输出=13,718 顶点 27,420 面人体")

    def _decode_z(z_tok: torch.Tensor):
        g64 = z_tok[0].reshape(64).detach().cpu().numpy() * g_std + g_mean
        return genome_to_anny_mesh(g64, anny_m)

    @torch.no_grad()
    def generate_human(prompt_a: str, prompt_b: str, mix: float, steps: int, cfg_scale: float, seed: int):
        prompt_a = (prompt_a or "").strip()
        if not prompt_a:
            return _human_360_html(np.zeros((0, 3)), np.zeros((0, 3)), (220, 185, 165)), "", "", "", None, None, "请输入你想生成的 3D 人类描述！"

        alpha = float(mix)
        if prompt_b and prompt_b.strip() and alpha > 0.01:
            sq, pl, mk = txt_enc.encode_batch([prompt_a, prompt_b.strip()])
            t_seq = (1.0 - alpha) * sq[0:1] + alpha * sq[1:2]
            t_pool = (1.0 - alpha) * pl[0:1] + alpha * pl[1:2]
            t_mask = mk[0:1] | mk[1:2]
            label = f"{int((1-alpha)*100)}%A + {int(alpha*100)}%B 基因融合"
        else:
            t_seq, t_pool, t_mask = txt_enc.encode_batch([prompt_a])
            label = prompt_a[:22] + ("..." if len(prompt_a) > 22 else "")

        s1 = max(1, int(steps) // 3)
        s2 = max(2, (int(steps) * 2) // 3)
        z_final, snaps = model.sample_ode(
            t_seq, t_pool, t_mask,
            steps=int(steps), cfg_scale=float(cfg_scale), seed=int(seed),
            return_trajectory_steps=[0, s1, s2, int(steps)],
        )

        verts, faces, skin = _decode_z(z_final)
        uid = uuid.uuid4().hex[:8]
        glb_p, obj_p = export_human_mesh(verts, faces, skin, out_dir / f"human_{uid}.glb", out_dir / f"human_{uid}.obj")

        main_html = _human_360_html(verts, faces, skin, title=f"Step {int(steps)} 高精成品 · {label}", height=470)
        v0, f0, sk0 = _decode_z(snaps[0])
        v1, f1, sk1 = _decode_z(snaps[s1])
        v2, f2, sk2 = _decode_z(snaps[s2])
        h0 = _human_360_html(v0, f0, sk0, title="Step 0 · 纯随机高斯噪声", height=250)
        h1 = _human_360_html(v1, f1, sk1, title=f"Step {s1} · 体型与姿势初显", height=250)
        h2 = _human_360_html(v2, f2, sk2, title=f"Step {s2} · 五官表情雕刻成形", height=250)

        g64 = z_final[0].reshape(64).detach().cpu().numpy() * g_std + g_mean
        info = (
            f"🎉 高精度 3D 人类生成完毕！13,718 顶点 · 27,420 三角面（完整五官、十指与身体解剖结构）！\n"
            f"🧬 扩散生成的体态特征：性别={g64[0]:.2f}(0男~1女) | 年龄={g64[1]:.2f} | 肌肉={g64[2]:.2f} | 体重={g64[3]:.2f} | 身高={g64[4]:.2f} | 肤色RGB={skin}\n"
            f"💡 滚轮可以放大贴近脸部看五官表情，换 Seed 可生成不同长相和自然微调姿势，下载 .glb 可直接进 Blender 穿衣打光！"
        )
        return main_html, h0, h1, h2, glb_p, obj_p, info

    with gr.Blocks(title=f"🧍 100% 自研高精度 3D 人类扩散工坊 ({n_params:.1f}M)") as demo:
        gr.Markdown(
            f"# 🧍 100% 从零自研 · 高精度 3D 人类扩散生成模型 ({n_params:.1f}M 参数)\n"
            f"**告别糊成一团的 48³ 橡皮泥！** 自研 `HumanDiT3D`（Text Cross-Attention Flow Matching）+ 13,718 顶点标准解剖拓扑，一句中文/英文直接从噪声雕出**带清晰五官、十指、肌肉线条、表情和自然 3D 动作的真实人类**！"
        )
        with gr.Row():
            with gr.Column(scale=4):
                p_a = gr.Textbox(
                    label="📝 自由描述你想生成的 3D 人类（性别 / 年龄 / 身高体型 / 肤色 / 表情 / 动作）",
                    placeholder="例如：一位高大强壮肌肉感十足的年轻男性，古铜小麦肤色，正在高举双臂欢呼庆祝，面带开心微笑",
                    lines=2,
                )
                p_b = gr.Textbox(
                    label="🧬 可选融合人物 B（填完并拉下面滑块，可玩双人基因杂交！）",
                    placeholder="留空则只按上面描述生成",
                    lines=1,
                )
                sl_mix = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="🔀 A ↔ B 人物融合比例")
                btn_go = gr.Button("✨ 从随机噪声雕出高精度 3D 人类！", variant="primary")
                with gr.Row():
                    sl_steps = gr.Slider(12, 64, value=32, step=4, label="去噪步数")
                    sl_cfg = gr.Slider(1.0, 9.0, value=4.5, step=0.5, label="文字遵循度 CFG")
                    num_seed = gr.Number(value=42, precision=0, label="随机种子 Seed")
                gr.Examples(
                    examples=[
                        ["一位高大强壮肌肉感十足的年轻男性，古铜小麦肤色，正在高举双臂欢呼庆祝，面带开心微笑"],
                        ["一位纤瘦苗条娇小的年轻女性，白皙肤色，正在举起右手热情挥手打招呼，温柔微笑"],
                        ["一个微胖慈祥的老爷爷，正在微微鞠躬礼貌致意，面带开心微笑"],
                        ["一个可爱的纤瘦小女孩，正在全力向前奔跑冲刺，开心张嘴大笑"],
                        ["一位宽肩强壮的年轻男士，双手叉腰自信站立，严肃皱眉"],
                        ["a tall slender young woman standing in a heroic power stance, smiling warmly"],
                    ],
                    inputs=p_a,
                )
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载高精度 3D 人类 (.glb)")
                    obj_dl = gr.File(label="📐 下载 3D 人类网格 (.obj)")
                info_box = gr.Textbox(label="📋 3D 人类参数与状态", lines=4)
            with gr.Column(scale=6):
                main_3d = gr.HTML(value=_human_360_html(np.zeros((0, 3)), np.zeros((0, 3)), (220, 185, 165)))
                gr.Markdown("### 🎬 亲眼看纯随机噪声一步步雕成高精度 3D 人类")
                with gr.Row():
                    snap0 = gr.HTML(value="")
                    snap1 = gr.HTML(value="")
                    snap2 = gr.HTML(value="")

        outs = [main_3d, snap0, snap1, snap2, glb_dl, obj_dl, info_box]
        btn_go.click(generate_human, [p_a, p_b, sl_mix, sl_steps, sl_cfg, num_seed], outs)
        p_a.submit(generate_human, [p_a, p_b, sl_mix, sl_steps, sl_cfg, num_seed], outs)

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
