"""
Interactive Clothed & Haired High-Precision 3D Human Diffusion Studio (`web_human_3d_diffusion.py`)
100% Powered by OUR OWN From-Scratch `HumanDiT3D` + Apache-2.0 `Anny` Anatomy + 3D Hair, Skirt/Dress/Pants, Top & Shoes!
"""
from __future__ import annotations

import argparse
import html
import json
import tempfile
import uuid
from pathlib import Path

import numpy as np
import torch
import gradio as gr
import anny

from train_text_to_3d_diffusion import FrozenTextEncoder
from train_human_3d_diffusion import (
    GENOME_DIM,
    HumanDiTConfig,
    HumanDiT3D,
    genome_to_clothed_human,
    export_clothed_human_mesh,
)


def _clothed_human_360_html(verts: np.ndarray, faces: np.ndarray, face_colors: np.ndarray, title: str = "3D 穿衣人类成品", height: int = 490, cull_body_faces: int = 27420) -> str:
    """Zero-CDN 360° draggable studio viewer supporting FULL PER-FACE RGB (skin + hair + top + skirt/pants + shoes!)."""
    if len(verts) == 0 or len(faces) == 0:
        return (
            f"<div style='height:{height}px;display:flex;align-items:center;justify-content:center;"
            "background:#e8eef5;color:#475569;border-radius:10px;font-family:sans-serif;'>"
            "输入任意中文/英文穿衣人物描述（如「给我一个穿红色长裙的女生」），看 100% 自研模型雕出穿衣+发型真 3D 人类！</div>"
        )

    # Compact quantized palette indexing so 38K face colors take tiny JSON!
    uniq_cols, fc_idx = np.unique(face_colors, axis=0, return_inverse=True)
    data_str = json.dumps({
        "v": np.round(verts, 3).reshape(-1).tolist(),
        "f": faces.astype(np.int32).reshape(-1).tolist(),
        "pal": uniq_cols.astype(np.int32).reshape(-1).tolist(),
        "fc": fc_idx.astype(np.int32).tolist(),
        "n_verts": int(len(verts)),
        "n_faces": int(len(faces)),
        "title": title,
        "cull_n": int(cull_body_faces),
    }, separators=(",", ":"))

    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:linear-gradient(180deg,#dce5f0 0%,#eef3f8 100%);font-family:system-ui,sans-serif;user-select:none;}}
canvas{{width:100%;height:100%;display:block;cursor:grab;}}
canvas:active{{cursor:grabbing;}}
.hud{{position:fixed;left:10px;bottom:8px;font-size:12px;color:#1e293b;background:rgba(255,255,255,0.90);padding:4px 10px;border-radius:6px;pointer-events:none;font-weight:600;box-shadow:0 1px 4px rgba(0,0,0,0.08);}}
</style></head><body>
<canvas id="c"></canvas>
<div class="hud" id="hud"></div>
<script>
const DATA = {data_str};
const V = DATA.v, F = DATA.f, PAL = DATA.pal, FC = DATA.fc;
const nV = V.length / 3, nF = F.length / 3;
const c = document.getElementById('c');
const ctx = c.getContext('2d');
let yaw = 0.25, pitch = 0.06, zoom = 1.12, dragging = false, lx = 0, ly = 0;

let mnx=1e9,mny=1e9,mnz=1e9,mxx=-1e9,mxy=-1e9,mxz=-1e9;
for (let i=0;i<V.length;i+=3) {{
  if(V[i]<mnx)mnx=V[i]; if(V[i]>mxx)mxx=V[i];
  if(V[i+1]<mny)mny=V[i+1]; if(V[i+1]>mxy)mxy=V[i+1];
  if(V[i+2]<mnz)mnz=V[i+2]; if(V[i+2]>mxz)mxz=V[i+2];
}}
const cx=(mnx+mxx)/2||0, cy=(mny+mxy)/2||0, cz=(mnz+mxz)/2||0;
const rad = Math.max(Math.hypot(mxx-mnx, mxy-mny, mxz-mnz)*0.5, 0.25);
document.getElementById('hud').textContent = `${{DATA.title}} | 左键360°旋转 · 滚轮放大看细节 | ${{DATA.n_verts}} 顶点 · ${{DATA.n_faces}} 面`;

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
  const sc = (Math.min(w, h) * 0.44 / rad) * zoom;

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

  const cullN = DATA.cull_n || 0;
  // Keep front faces (and double-sided for thin skirt/hair hems or Marching Cubes!)
  const order = [];
  for (let i=0;i<nF;i++) {{
    const a=F[i*3], b=F[i*3+1], d=F[i*3+2];
    const area2 = (px[b]-px[a])*(py[d]-py[a]) - (py[b]-py[a])*(px[d]-px[a]);
    if (i < cullN && area2 > 0) continue;
    order.push([i, (pz[a]+pz[b]+pz[d])*0.3333]);
  }}
  order.sort((u,v) => v[1] - u[1]);

  const klx=0.35, kly=-0.78, klz=0.52;
  const rlx=-0.65, rly=0.50, rlz=0.56;
  ctx.lineWidth = 0.55;
  for (let k=0;k<order.length;k++) {{
    const i = order[k][0];
    const a=F[i*3], b=F[i*3+1], d=F[i*3+2];
    const nx1 = fnx[i]*cyaw - fny[i]*syaw;
    const ny1 = fnx[i]*syaw + fny[i]*cyaw;
    const nz2 = fnz[i]*cp - ny1*sp;
    const ny2 = fnz[i]*sp + ny1*cp;
    const dotK = nx1*klx + ny2*kly + nz2*klz;
    const key = i < cullN ? Math.max(0, dotK) : Math.abs(dotK);
    const rim = Math.max(0, -(nx1*rlx + ny2*rly + nz2*rlz)) * 0.22;
    const lit = 0.30 + 0.66 * key + rim;
    const pi = FC[i] * 3;
    const r = Math.min(255, Math.round(PAL[pi]*lit));
    const g = Math.min(255, Math.round(PAL[pi+1]*lit));
    const bl = Math.min(255, Math.round(PAL[pi+2]*lit));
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
    p = argparse.ArgumentParser(description="Interactive Clothed & Haired 3D Human Diffusion Studio")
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
    out_dir = Path(tempfile.gettempdir()) / "clothed_human_3d_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 穿衣+发型高精度 3D 人类扩散模型就绪！参数={n_params:.1f}M")

    def _decode_z(z_tok: torch.Tensor):
        g88 = z_tok[0].reshape(GENOME_DIM).detach().cpu().numpy() * g_std + g_mean
        return genome_to_clothed_human(g88, anny_m)

    @torch.no_grad()
    def generate_human(prompt_a: str, prompt_b: str, mix: float, steps: int, cfg_scale: float, seed: int):
        prompt_a = (prompt_a or "").strip()
        if not prompt_a:
            empty = _clothed_human_360_html(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8))
            return empty, "", "", "", None, None, "请输入你想生成的穿衣 3D 人类描述！"

        alpha = float(mix)
        if prompt_b and prompt_b.strip() and alpha > 0.01:
            sq, pl, mk = txt_enc.encode_batch([prompt_a, prompt_b.strip()])
            t_seq = (1.0 - alpha) * sq[0:1] + alpha * sq[1:2]
            t_pool = (1.0 - alpha) * pl[0:1] + alpha * pl[1:2]
            t_mask = mk[0:1] | mk[1:2]
            label = f"{int((1-alpha)*100)}%A + {int(alpha*100)}%B 融合"
        else:
            t_seq, t_pool, t_mask = txt_enc.encode_batch([prompt_a])
            label = prompt_a[:24] + ("..." if len(prompt_a) > 24 else "")

        s1 = max(1, int(steps) // 3)
        s2 = max(2, (int(steps) * 2) // 3)
        z_final, snaps = model.sample_ode(
            t_seq, t_pool, t_mask,
            steps=int(steps), cfg_scale=float(cfg_scale), seed=int(seed),
            return_trajectory_steps=[0, s1, s2, int(steps)],
        )

        verts, faces, fcols, pal = _decode_z(z_final)
        uid = uuid.uuid4().hex[:8]
        glb_p, obj_p = export_clothed_human_mesh(verts, faces, fcols, out_dir / f"human_{uid}.glb", out_dir / f"human_{uid}.obj")

        main_html = _clothed_human_360_html(verts, faces, fcols, title=f"Step {int(steps)} 成品 · {label}", height=490)
        v0, f0, c0, _ = _decode_z(snaps[0])
        v1, f1, c1, _ = _decode_z(snaps[s1])
        v2, f2, c2, _ = _decode_z(snaps[s2])
        h0 = _clothed_human_360_html(v0, f0, c0, title="Step 0 · 随机噪声", height=250)
        h1 = _clothed_human_360_html(v1, f1, c1, title=f"Step {s1} · 体型与服装初显", height=250)
        h2 = _clothed_human_360_html(v2, f2, c2, title=f"Step {s2} · 发型裙摆雕刻成形", height=250)

        g88 = z_final[0].reshape(GENOME_DIM).detach().cpu().numpy() * g_std + g_mean
        cloth_type = ("连衣裙" if g88[70] >= 0.5 else "上衣+半身裙") if g88[67] >= 0.45 else "上衣+裤子"
        info = (
            f"🎉 全套穿衣+发型 3D 人类生成完毕！{len(verts):,} 顶点 · {len(faces):,} 面！\n"
            f"👗 扩散生成的造型：{cloth_type} | 发长={g88[64]:.2f} | 上衣RGB={pal['top']} | 下装/裙RGB={pal['bottom']} | 发色RGB={pal['hair']}\n"
            f"💡 可直接下载彩色 .glb 拖进 Blender / Unity 使用！"
        )
        return main_html, h0, h1, h2, glb_p, obj_p, info

    with gr.Blocks(title=f"👗 100% 自研 · 穿衣+发型高精度 3D 人类扩散工坊 ({n_params:.1f}M)") as demo:
        gr.Markdown(
            f"# 👗 100% 从零自研 · 穿衣+发型高精度 3D 人类扩散模型 ({n_params:.1f}M 参数)\n"
            f"自研 `HumanDiT3D`（88 维人体+发型+服装基因组）—— 一句中文/英文直接从噪声雕出**带真实 3D 头发、上衣、百褶裙/连衣裙/长裤、鞋子和丰富配色的彩色 3D 人类**！"
        )
        with gr.Row():
            with gr.Column(scale=4):
                p_a = gr.Textbox(
                    label="📝 自由描述人物（性别 / 体型 / 发型发色 / 裙子连衣裙或衣裤颜色 / 动作表情）",
                    placeholder="例如：给我一个穿红色长裙的女生，乌黑长发，面带微笑",
                    lines=2,
                )
                p_b = gr.Textbox(label="🧬 可选融合人物 B（填完并拉下面滑块玩风格融合）", placeholder="留空则按上面单独生成", lines=1)
                sl_mix = gr.Slider(0.0, 1.0, value=0.0, step=0.05, label="🔀 A ↔ B 造型融合比例")
                btn_go = gr.Button("✨ 从随机噪声雕出穿衣 3D 人类！", variant="primary")
                with gr.Row():
                    sl_steps = gr.Slider(12, 64, value=32, step=4, label="去噪步数")
                    sl_cfg = gr.Slider(1.0, 9.0, value=4.5, step=0.5, label="文字遵循度 CFG")
                    num_seed = gr.Number(value=42, precision=0, label="随机种子 Seed")
                gr.Examples(
                    examples=[
                        ["给我一个穿红色长裙的女生，乌黑长发，面带微笑"],
                        ["一个穿白色短袖T恤和蓝色百褶短裙的苗条女生，金色长发，举起右手热情挥手打招呼"],
                        ["一位穿粉色连衣裙的可爱小女孩，浅粉长发，开心大笑"],
                        ["一位穿黑色长袖上衣和灰色长裤的高大强壮男生，乌黑短发，双手叉腰自信站立"],
                        ["一位穿天蓝色T恤和卡其色短裤的年轻男性，正在大步向前走路，面带微笑"],
                        ["a slim young woman wearing a purple long dress with long brown hair, smiling warmly"],
                    ],
                    inputs=p_a,
                )
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载彩色穿衣 3D 人类 (.glb)")
                    obj_dl = gr.File(label="📐 下载 3D 网格 (.obj)")
                info_box = gr.Textbox(label="📋 服装与体态参数", lines=4)
            with gr.Column(scale=6):
                main_3d = gr.HTML(value=_clothed_human_360_html(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), dtype=np.uint8)))
                gr.Markdown("### 🎬 亲眼看纯随机噪声一步步雕出穿衣 3D 人类")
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
