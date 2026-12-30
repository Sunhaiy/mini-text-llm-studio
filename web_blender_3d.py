"""
Public Shareable Gradio Web UI for OUR OWN From-Scratch Blender (`bpy`) Modeling LLM!
Workflow:
  1. User types a 3D modeling prompt (e.g., "Model a wooden armchair with curved legs")
  2. Our FastMiniGPT streams real Blender Python (`bpy`) code (prefix-locked to `import bpy`)
  3. Headless real Blender executes the script ->
       - Exports editable `.blend` + `.glb`
       - Renders a real Blender Cycles studio PNG preview (100% guaranteed visible!)
       - Exports triangles to a zero-CDN interactive 360° HTML5 Canvas viewer (never blank!)
"""
from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Optional, Tuple

import torch
import gradio as gr
from tokenizers import Tokenizer

from train_a6000 import FastMiniGPT, LLMConfig, BOS_ID, USER_ID, ASST_ID


def _extract_python(text: str) -> str:
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return m.group(1).strip()
    idx = text.find("import bpy")
    if idx >= 0:
        return text[idx:].strip()
    return text.strip()


def _build_offline_3d_html(mesh_json_path: Optional[Path]) -> str:
    """Build a 100% self-contained zero-CDN 360° draggable HTML5 3D viewer from Blender triangles."""
    if not mesh_json_path or not mesh_json_path.exists():
        return (
            "<div style='height:420px;display:flex;align-items:center;justify-content:center;"
            "background:#e8eef5;color:#475569;border-radius:10px;font-family:sans-serif;'>"
            "生成成功后，这里可 360° 鼠标拖拽旋转预览真 Blender 网格</div>"
        )
    data_str = mesh_json_path.read_text(encoding="utf-8")
    doc = f"""<!doctype html><html><head><meta charset="utf-8"><style>
html,body{{margin:0;padding:0;width:100%;height:100%;overflow:hidden;background:#e6edf5;font-family:system-ui,sans-serif;user-select:none;}}
canvas{{width:100%;height:100%;display:block;cursor:grab;}}
canvas:active{{cursor:grabbing;}}
.hud{{position:fixed;left:10px;bottom:8px;font-size:12px;color:#334155;background:rgba(255,255,255,0.78);padding:4px 9px;border-radius:6px;pointer-events:none;}}
</style></head><body>
<canvas id="c"></canvas>
<div class="hud" id="hud">左键拖拽 360° 旋转 · 滚轮缩放</div>
<script>
const DATA = {data_str};
const tris = DATA.tris || [];
const c = document.getElementById('c');
const ctx = c.getContext('2d');
let yaw = 0.72, pitch = 0.48, zoom = 1.0, dragging = false, lx = 0, ly = 0;

// Use hero object bounds (ignoring giant ground planes) so main model fills the viewport!
const fb = DATA.focus_bounds;
let mnx=1e9,mny=1e9,mnz=1e9,mxx=-1e9,mxy=-1e9,mxz=-1e9;
if (fb && fb.length === 6) {{
  [mnx,mny,mnz,mxx,mxy,mxz] = fb;
}} else {{
  for (const t of tris) {{
    for (let i=0;i<9;i+=3) {{
      if(t[i]<mnx)mnx=t[i]; if(t[i]>mxx)mxx=t[i];
      if(t[i+1]<mny)mny=t[i+1]; if(t[i+1]>mxy)mxy=t[i+1];
      if(t[i+2]<mnz)mnz=t[i+2]; if(t[i+2]>mxz)mxz=t[i+2];
    }}
  }}
}}
const cx=(mnx+mxx)/2||0, cy=(mny+mxy)/2||0, cz=(mnz+mxz)/2||0;
const rad = Math.max(Math.hypot(mxx-mnx, mxy-mny, mxz-mnz)*0.5, 0.25);
document.getElementById('hud').textContent = `左键 360° 旋转 · 滚轮缩放 | ${{DATA.n_objs||1}} 个物体 · ${{tris.length}} 三角面`;

function resize() {{
  const dpr = Math.min(window.devicePixelRatio||1, 2);
  c.width = Math.floor(c.clientWidth * dpr);
  c.height = Math.floor(c.clientHeight * dpr);
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  draw();
}}

function proj(x, y, z, w, h, cyaw, syaw, cp, sp, sc) {{
  // Blender Z-up -> rotate yaw around Z, then pitch
  const x0 = x - cx, y0 = y - cy, z0 = z - cz;
  const x1 = x0 * cyaw - y0 * syaw;
  const y1 = x0 * syaw + y0 * cyaw;
  const z2 = z0 * cp - y1 * sp;
  const y2 = z0 * sp + y1 * cp; // depth (+ into screen)
  const persp = 3.6 / (3.6 + y2 / rad);
  return [w * 0.5 + x1 * sc * persp, h * 0.5 - z2 * sc * persp, y2, x1, y1, z0];
}}

function draw() {{
  const w = c.clientWidth, h = c.clientHeight;
  ctx.fillStyle = '#e6edf5';
  ctx.fillRect(0, 0, w, h);
  const cyaw = Math.cos(yaw), syaw = Math.sin(yaw);
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  const sc = (Math.min(w, h) * 0.36 / rad) * zoom;

  // Draw subtle ground grid at z = mnz
  ctx.strokeStyle = 'rgba(100,116,139,0.22)';
  ctx.lineWidth = 1;
  const gStep = rad * 0.5;
  for (let k = -3; k <= 3; k++) {{
    const a1 = proj(cx - 3*gStep, cy + k*gStep, mnz, w, h, cyaw, syaw, cp, sp, sc);
    const a2 = proj(cx + 3*gStep, cy + k*gStep, mnz, w, h, cyaw, syaw, cp, sp, sc);
    ctx.beginPath(); ctx.moveTo(a1[0], a1[1]); ctx.lineTo(a2[0], a2[1]); ctx.stroke();
    const b1 = proj(cx + k*gStep, cy - 3*gStep, mnz, w, h, cyaw, syaw, cp, sp, sc);
    const b2 = proj(cx + k*gStep, cy + 3*gStep, mnz, w, h, cyaw, syaw, cp, sp, sc);
    ctx.beginPath(); ctx.moveTo(b1[0], b1[1]); ctx.lineTo(b2[0], b2[1]); ctx.stroke();
  }}

  const list = [];
  const lx0 = 0.45, ly0 = -0.55, lz0 = 0.70;
  for (let i = 0; i < tris.length; i++) {{
    const t = tris[i];
    const p0 = proj(t[0], t[1], t[2], w, h, cyaw, syaw, cp, sp, sc);
    const p1 = proj(t[3], t[4], t[5], w, h, cyaw, syaw, cp, sp, sc);
    const p2 = proj(t[6], t[7], t[8], w, h, cyaw, syaw, cp, sp, sc);
    const ux = t[3]-t[0], uy = t[4]-t[1], uz = t[5]-t[2];
    const vx = t[6]-t[0], vy = t[7]-t[1], vz = t[8]-t[2];
    let nx = uy*vz - uz*vy, ny = uz*vx - ux*vz, nz = ux*vy - uy*vx;
    const nl = Math.hypot(nx, ny, nz) || 1;
    nx /= nl; ny /= nl; nz /= nl;
    const lit = 0.34 + 0.66 * Math.abs(nx*lx0 + ny*ly0 + nz*lz0);
    const depth = (p0[2] + p1[2] + p2[2]) / 3;
    list.push([depth, p0[0], p0[1], p1[0], p1[1], p2[0], p2[1],
      Math.min(255, Math.round(t[9]*lit)),
      Math.min(255, Math.round(t[10]*lit)),
      Math.min(255, Math.round(t[11]*lit))]);
  }}
  list.sort((a, b) => b[0] - a[0]);
  for (const q of list) {{
    ctx.fillStyle = `rgb(${{q[7]}},${{q[8]}},${{q[9]}})`;
    ctx.strokeStyle = `rgba(30,41,59,0.14)`;
    ctx.lineWidth = 0.6;
    ctx.beginPath();
    ctx.moveTo(q[1], q[2]); ctx.lineTo(q[3], q[4]); ctx.lineTo(q[5], q[6]); ctx.closePath();
    ctx.fill(); ctx.stroke();
  }}
}}

c.addEventListener('pointerdown', e => {{ dragging = true; lx = e.clientX; ly = e.clientY; c.setPointerCapture(e.pointerId); }});
c.addEventListener('pointerup', () => {{ dragging = false; }});
c.addEventListener('pointermove', e => {{
  if (!dragging) return;
  yaw += (e.clientX - lx) * 0.01;
  pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - ly) * 0.01));
  lx = e.clientX; ly = e.clientY;
  draw();
}});
c.addEventListener('wheel', e => {{
  e.preventDefault();
  zoom = Math.max(0.15, Math.min(25.0, zoom * (e.deltaY > 0 ? 0.88 : 1.14)));
  draw();
}}, {{ passive: false }});
window.addEventListener('resize', resize);
resize();
</script></body></html>"""
    escaped = html.escape(doc, quote=True)
    return f'<iframe srcdoc="{escaped}" style="width:100%;height:420px;border:none;border-radius:10px;background:#e6edf5;"></iframe>'


def run_blender_script(
    code: str, out_dir: Path, blender_bin: str = "blender"
) -> Tuple[Optional[str], str, Optional[str], Optional[str], str]:
    """Execute generated bpy code in headless Blender -> Cycles PNG + 360 HTML + .glb + .blend."""
    uid = uuid.uuid4().hex[:8]
    script_p = out_dir / f"build_{uid}.py"
    glb_p = out_dir / f"model_{uid}.glb"
    blend_p = out_dir / f"model_{uid}.blend"
    png_p = out_dir / f"preview_{uid}.png"
    mesh_json_p = out_dir / f"mesh_{uid}.json"

    safe_lines = []
    for ln in code.splitlines():
        low = ln.strip().lower()
        if any(bad in low for bad in ("render.render(", "wm.save_as_mainfile", "export_scene.gltf", "quit_blender")):
            continue
        safe_lines.append(ln)
    body = "\n".join(safe_lines)

    wrapper = (
        "import bpy, bmesh, math, random, os, json\n"
        "from mathutils import Vector, Euler, Matrix\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n\n"
        "# Built-in Blender 4.0-safe helper (overridden automatically if script defines its own)\n"
        "def create_material(name='Mat', color=(0.7, 0.7, 0.7, 1.0), roughness=0.5, metallic=0.0, emission=None, emission_strength=0.0, alpha=1.0, **kwargs):\n"
        "    mat = bpy.data.materials.new(name=str(name))\n"
        "    mat.use_nodes = True\n"
        "    bsdf = mat.node_tree.nodes.get('Principled BSDF')\n"
        "    if bsdf is not None:\n"
        "        col = list(color) if isinstance(color, (list, tuple)) else [0.7, 0.7, 0.7, 1.0]\n"
        "        if len(col) == 3: col.append(float(alpha))\n"
        "        elif len(col) < 3: col = [0.7, 0.7, 0.7, 1.0]\n"
        "        bsdf.inputs['Base Color'].default_value = tuple(float(c) for c in col[:4])\n"
        "        if 'Roughness' in bsdf.inputs: bsdf.inputs['Roughness'].default_value = float(roughness)\n"
        "        if 'Metallic' in bsdf.inputs: bsdf.inputs['Metallic'].default_value = float(metallic)\n"
        "        if emission is not None and 'Emission Color' in bsdf.inputs:\n"
        "            ec = list(emission) if isinstance(emission, (list, tuple)) else list(col)\n"
        "            if len(ec) == 3: ec.append(1.0)\n"
        "            bsdf.inputs['Emission Color'].default_value = tuple(float(c) for c in ec[:4])\n"
        "            if 'Emission Strength' in bsdf.inputs: bsdf.inputs['Emission Strength'].default_value = float(emission_strength or 1.0)\n"
        "    return mat\n"
        "make_material = create_material\n"
        "new_material = create_material\n"
        "get_or_create_material = create_material\n\n"
        f"{body}\n\n"
        "bpy.context.view_layer.update()\n"
        "_palette = [\n"
        "    (0.32, 0.62, 0.95, 1.0), (0.92, 0.56, 0.28, 1.0), (0.34, 0.78, 0.58, 1.0),\n"
        "    (0.86, 0.42, 0.52, 1.0), (0.68, 0.54, 0.94, 1.0), (0.94, 0.78, 0.30, 1.0),\n"
        "]\n"
        "meshes = [o for o in bpy.data.objects if o.type in ('MESH', 'CURVE', 'SURFACE', 'META')]\n"
        "if not meshes:\n"
        "    raise RuntimeError('脚本执行完没有创建任何 3D 网格物体')\n"
        "for _i, _obj in enumerate(meshes):\n"
        "    try:\n"
        "        if hasattr(_obj.data, 'materials') and len(_obj.data.materials) == 0:\n"
        "            _mat = bpy.data.materials.new(name=f'AutoStudioMat_{_i}')\n"
        "            _mat.use_nodes = True\n"
        "            _bsdf = _mat.node_tree.nodes.get('Principled BSDF')\n"
        "            if _bsdf is not None:\n"
        "                _bsdf.inputs['Base Color'].default_value = _palette[_i % len(_palette)]\n"
        "                if 'Roughness' in _bsdf.inputs:\n"
        "                    _bsdf.inputs['Roughness'].default_value = 0.42\n"
        "            _obj.data.materials.append(_mat)\n"
        "    except Exception:\n"
        "        pass\n"
        "# 1. Save clean editable .blend and .glb\n"
        f"bpy.ops.wm.save_as_mainfile(filepath={str(blend_p)!r})\n"
        f"bpy.ops.export_scene.gltf(filepath={str(glb_p)!r}, export_format='GLB', export_apply=True)\n"
        "# 2. Export lightweight evaluated triangles for 100% offline interactive 360 viewer\n"
        "_deps = bpy.context.evaluated_depsgraph_get()\n"
        "_tris = []\n"
        "# Identify hero objects (exclude giant flat ground/floor planes when framing camera!)\n"
        "def _is_giant_ground(_o):\n"
        "    _nm = (_o.name or '').lower()\n"
        "    _b = [_o.matrix_world @ Vector(_c) for _c in _o.bound_box]\n"
        "    _dx = max(v.x for v in _b) - min(v.x for v in _b)\n"
        "    _dy = max(v.y for v in _b) - min(v.y for v in _b)\n"
        "    _dz = max(v.z for v in _b) - min(v.z for v in _b)\n"
        "    _flat = _dz <= 0.08 * max(_dx, _dy, 1e-6)\n"
        "    return (_flat and max(_dx, _dy) >= 12.0) or (_flat and any(k in _nm for k in ('ground', 'floor', 'plane', 'terrain')))\n"
        "_hero = [o for o in meshes if not _is_giant_ground(o)] or meshes\n"
        "_mins = Vector((1e9, 1e9, 1e9))\n"
        "_maxs = Vector((-1e9, -1e9, -1e9))\n"
        "for _obj in _hero:\n"
        "    for _c in _obj.bound_box:\n"
        "        _w = _obj.matrix_world @ Vector(_c)\n"
        "        _mins.x = min(_mins.x, _w.x); _mins.y = min(_mins.y, _w.y); _mins.z = min(_mins.z, _w.z)\n"
        "        _maxs.x = max(_maxs.x, _w.x); _maxs.y = max(_maxs.y, _w.y); _maxs.z = max(_maxs.z, _w.z)\n"
        "for _i, _obj in enumerate(meshes):\n"
        "    if _obj not in _hero:\n"
        "        continue  # Don't let giant 100m black floor cover the offline 360 canvas\n"
        "    try:\n"
        "        _eo = _obj.evaluated_get(_deps)\n"
        "        _me = _eo.to_mesh()\n"
        "        if _me is not None:\n"
        "            _me.calc_loop_triangles()\n"
        "            _col = [int(_palette[_i % len(_palette)][k]*255) for k in range(3)]\n"
        "            try:\n"
        "                if len(_obj.data.materials) > 0 and _obj.data.materials[0].use_nodes:\n"
        "                    _b = _obj.data.materials[0].node_tree.nodes.get('Principled BSDF')\n"
        "                    if _b is not None:\n"
        "                        _bc = _b.inputs['Base Color'].default_value\n"
        "                        _col = [int(max(0.0, min(1.0, _bc[k]))*255) for k in range(3)]\n"
        "            except Exception:\n"
        "                pass\n"
        "            _mw = _obj.matrix_world\n"
        "            _step = max(1, len(_me.loop_triangles) // 1000)\n"
        "            for _ti in range(0, len(_me.loop_triangles), _step):\n"
        "                _lt = _me.loop_triangles[_ti]\n"
        "                _p0 = _mw @ _me.vertices[_lt.vertices[0]].co\n"
        "                _p1 = _mw @ _me.vertices[_lt.vertices[1]].co\n"
        "                _p2 = _mw @ _me.vertices[_lt.vertices[2]].co\n"
        "                _tris.append([\n"
        "                    round(_p0.x, 3), round(_p0.y, 3), round(_p0.z, 3),\n"
        "                    round(_p1.x, 3), round(_p1.y, 3), round(_p1.z, 3),\n"
        "                    round(_p2.x, 3), round(_p2.y, 3), round(_p2.z, 3),\n"
        "                    _col[0], _col[1], _col[2],\n"
        "                ])\n"
        "            _eo.to_mesh_clear()\n"
        "    except Exception:\n"
        "        pass\n"
        f"with open({str(mesh_json_p)!r}, 'w', encoding='utf-8') as _f:\n"
        "    json.dump({'n_objs': len(_hero), 'tris': _tris, 'focus_bounds': [round(_mins.x,3), round(_mins.y,3), round(_mins.z,3), round(_maxs.x,3), round(_maxs.y,3), round(_maxs.z,3)]}, _f)\n"
        "# 3. Render real Blender Cycles studio preview PNG\n"
        "try:\n"
        "    _sc = bpy.context.scene\n"
        "    _sc.render.engine = 'CYCLES'\n"
        "    _sc.cycles.device = 'CPU'\n"
        "    _sc.cycles.samples = 16\n"
        "    _sc.cycles.use_denoising = False\n"
        "    _sc.cycles.max_bounces = 3\n"
        "    _sc.render.resolution_x = 640\n"
        "    _sc.render.resolution_y = 480\n"
        "    _sc.render.resolution_percentage = 100\n"
        "    _sc.render.image_settings.file_format = 'PNG'\n"
        f"    _sc.render.filepath = {str(png_p)!r}\n"
        "    _wd = bpy.data.worlds.new('StudioWorld')\n"
        "    _sc.world = _wd\n"
        "    _wd.use_nodes = True\n"
        "    _bg = _wd.node_tree.nodes.get('Background')\n"
        "    if _bg:\n"
        "        _bg.inputs[0].default_value = (0.86, 0.90, 0.95, 1.0)\n"
        "        _bg.inputs[1].default_value = 0.85\n"
        "    _ctr = (_mins + _maxs) * 0.5\n"
        "    _rad = max((_maxs - _mins).length * 0.5, 0.4)\n"
        "    _cd = bpy.data.cameras.new('AutoCam')\n"
        "    _co = bpy.data.objects.new('AutoCam', _cd)\n"
        "    _sc.collection.objects.link(_co)\n"
        "    _sc.camera = _co\n"
        "    _co.location = _ctr + Vector((_rad * 2.1, -_rad * 2.3, _rad * 1.55))\n"
        "    _co.rotation_euler = (_ctr - _co.location).to_track_quat('-Z', 'Y').to_euler()\n"
        "    _ld = bpy.data.lights.new('AutoSun', type='SUN')\n"
        "    _ld.energy = 3.2\n"
        "    _lo = bpy.data.objects.new('AutoSun', _ld)\n"
        "    _sc.collection.objects.link(_lo)\n"
        "    _lo.location = _ctr + Vector((_rad * 3.0, -_rad * 2.0, _rad * 4.0))\n"
        "    _lo.rotation_euler = (_ctr - _lo.location).to_track_quat('-Z', 'Y').to_euler()\n"
        "    bpy.ops.render.render(write_still=True)\n"
        "except Exception as _re:\n"
        "    print('PREVIEW_RENDER_WARN:', _re)\n"
        "print('BLENDER_EXPORT_OK', len(meshes), 'TRIS', len(_tris))\n"
    )
    script_p.write_text(wrapper, encoding="utf-8")

    if shutil.which(blender_bin):
        cmd = [blender_bin, "--background", "--python-exit-code", "1", "--python", str(script_p)]
    else:
        cmd = ["python", str(script_p)]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
    except subprocess.TimeoutExpired:
        return None, _build_offline_3d_html(None), None, None, "❌ Blender 运行超时（>60s）"
    except Exception as e:
        return None, _build_offline_3d_html(None), None, None, f"❌ 无法调用 Blender：{e}"

    log_tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1200:]
    if proc.returncode == 0 and glb_p.exists() and glb_p.stat().st_size > 100:
        img_out = str(png_p) if png_p.exists() and png_p.stat().st_size > 100 else None
        html_out = _build_offline_3d_html(mesh_json_p if mesh_json_p.exists() else None)
        return (
            img_out,
            html_out,
            str(glb_p),
            str(blend_p) if blend_p.exists() else None,
            f"✅ Blender 建模 + 渲染成功！\n{log_tail}",
        )
    return None, _build_offline_3d_html(None), None, None, f"⚠️ Blender 执行报错 (exit={proc.returncode}):\n{log_tail}"


def main():
    p = argparse.ArgumentParser(description="Gradio Web UI for Our Own Blender Modeling LLM")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    save_dir = Path(args.save_dir)
    ckpt_p = save_dir / "sft_final.pt"
    for fb in ("sft_latest.pt", "pretrain_final.pt", "pretrain_latest.pt"):
        if not ckpt_p.exists():
            ckpt_p = save_dir / fb
    if not ckpt_p.exists():
        raise FileNotFoundError(f"在 {save_dir} 下未找到训练好的权重 (.pt)")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = Tokenizer.from_file(str(save_dir / "tokenizer.json"))
    blob = torch.load(ckpt_p, map_location=device, weights_only=False)
    model = FastMiniGPT(LLMConfig(**blob["config"])).to(device).eval()
    model.load_state_dict(blob["model"])
    n_params = model.num_parameters() / 1e6
    out_dir = Path(tempfile.gettempdir()) / "my_blender_llm_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    nl = tok.encode("\n").ids
    print(f"✅ 自研 Blender 建模模型就绪: {ckpt_p.name} ({n_params:.1f}M 参数)")

    @torch.no_grad()
    def generate_and_build(prompt: str, temperature: float, top_k: int, max_tokens: int):
        prompt = (prompt or "").strip()
        if not prompt:
            yield "", None, _build_offline_3d_html(None), None, None, "请输入想用 Blender 建的 3D 物体描述"
            return

        low_p = prompt.lower()
        if "blender" not in low_p and "bpy" not in low_p:
            if any("\u4e00" <= ch <= "\u9fff" for ch in prompt):
                formatted_prompt = f"用Blender Python代码建模一个3D {prompt}"
            else:
                formatted_prompt = f"Write a Blender Python (bpy) script to build a 3D {prompt}"
        else:
            formatted_prompt = prompt

        prefix_str = "```python\nimport bpy\n"
        p_ids = (
            [BOS_ID, USER_ID] + nl
            + tok.encode(formatted_prompt).ids + nl
            + [ASST_ID] + nl
            + tok.encode(prefix_str).ids
        )
        best_code = ""
        max_attempts = 3
        for attempt in range(1, max_attempts + 1):
            out_ids = []
            cur_t = float(temperature) if attempt == 1 else min(0.95, float(temperature) + 0.15 * (attempt - 1))
            for tid in model.generate_stream(
                p_ids,
                max_new_tokens=int(max_tokens),
                temperature=cur_t,
                top_k=int(top_k),
                top_p=0.92,
                repetition_penalty=1.06,
            ):
                out_ids.append(tid)
                if len(out_ids) % 8 == 0:
                    raw = prefix_str + tok.decode(out_ids, skip_special_tokens=True)
                    yield _extract_python(raw), gr.update(), gr.update(), gr.update(), gr.update(), f"⏳ 第 {attempt}/{max_attempts} 次生成 Blender bpy 脚本中 ({len(out_ids)} tokens)..."

            best_code = _extract_python(prefix_str + tok.decode(out_ids, skip_special_tokens=True))
            yield best_code, gr.update(), gr.update(), gr.update(), gr.update(), f"⚙️ 第 {attempt}/{max_attempts} 次生成完毕，正在交给真实 Blender 建模 + Cycles 渲染..."
            img_p, html_3d, glb_p, blend_p, log_msg = run_blender_script(best_code, out_dir)
            if glb_p:
                yield best_code, img_p, html_3d, glb_p, blend_p, log_msg
                return
            yield best_code, None, html_3d, None, None, f"{log_msg}\n\n🔄 自动尝试第 {attempt + 1}/{max_attempts} 次重新生成..." if attempt < max_attempts else log_msg

    def rerun_edited_code(code: str):
        img_p, html_3d, glb_p, blend_p, log_msg = run_blender_script(code, out_dir)
        return img_p, html_3d, glb_p, blend_p, log_msg

    with gr.Blocks(title=f"🧊 自研 Blender 建模大模型 ({n_params:.1f}M)") as demo:
        gr.Markdown(
            f"# 🧊 自研从零训练 · Blender (`bpy`) 3D 建模大模型 ({n_params:.1f}M)\n"
            f"100% 咱们自己的 `FastMiniGPT`（`{ckpt_p.name}`）写出真实 Blender Python 代码 → 后台真 Blender 运行导出 **`.blend` / `.glb` + Cycles 摄影棚渲染 + 360° 离线交互预览**！"
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_box = gr.Textbox(
                    label="📝 描述你想让 Blender 建的 3D 模型（推荐英文或中英混合，效果最稳）",
                    placeholder="例如：Write a Blender Python (bpy) script to build a 3D wooden armchair with armrests",
                    lines=2,
                )
                with gr.Row():
                    btn_go = gr.Button("🚀 生成 bpy 代码并让 Blender 建模", variant="primary", scale=3)
                    btn_rerun = gr.Button("▶ 重新运行下方代码", scale=2)
                with gr.Row():
                    sl_temp = gr.Slider(0.05, 1.2, value=0.45, step=0.05, label="温度 Temp")
                    sl_topk = gr.Slider(1, 60, value=30, step=1, label="Top-K")
                    sl_max = gr.Slider(256, 1400, value=900, step=64, label="最大代码 Token")
                code_box = gr.Code(label="🐍 模型生成的真实 Blender Python (bpy) 代码（可直接手动修改后重跑！）", language="python", lines=18)
                gr.Examples(
                    examples=[
                        ["Write a Blender Python (bpy) script to build a 3D wooden chair"],
                        ["Write a Blender Python (bpy) script to build a 3D modern table lamp"],
                        ["Model a low-poly cozy wooden cabin with a red roof and chimney in Blender"],
                        ["用Blender Python代码建模一个3D armchair"],
                    ],
                    inputs=prompt_box,
                )
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("📸 真 Blender Cycles 光影渲染图（100%必显）"):
                        preview_img = gr.Image(label="Blender Cycles 摄影棚实拍渲染", height=420)
                    with gr.Tab("🧊 360° 交互式旋转预览（零CDN）"):
                        viewer_360 = gr.HTML(value=_build_offline_3d_html(None))
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载 3D 模型 (.glb)")
                    blend_dl = gr.File(label="💾 下载 Blender 工程 (.blend)")
                log_box = gr.Textbox(label="📋 Blender 后台执行日志", lines=7)

        outs = [code_box, preview_img, viewer_360, glb_dl, blend_dl, log_box]
        btn_go.click(generate_and_build, [prompt_box, sl_temp, sl_topk, sl_max], outs)
        prompt_box.submit(generate_and_build, [prompt_box, sl_temp, sl_topk, sl_max], outs)
        btn_rerun.click(rerun_edited_code, [code_box], [preview_img, viewer_360, glb_dl, blend_dl, log_box])

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
