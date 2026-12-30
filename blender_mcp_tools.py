"""
Real Blender MCP Tool Engine & Standard JSON-RPC MCP Server (`blender_mcp_tools.py`)
Exposes 4 real MCP tools for Agentic 3D Modeling with Visual-Feedback Rebuild Loop:
  1. execute_blender_code  : Run Blender 4.0 Python (`bpy`) code in headless Blender
  2. get_scene_telemetry   : Inspect exact 3D bounding boxes + auto-detect buried/floating parts!
  3. render_multiview_sheet: Render 2x2 Quad-View (Perspective / Front / Side / Top) studio sheet
  4. export_3d_artifacts   : Export editable `.blend`, `.glb`, and offline 360° triangle mesh JSON

Can be imported directly by `web_blender_mcp_agent.py` (Colab A100) OR run standalone as a standard
stdio MCP server (`python blender_mcp_tools.py --mcp-stdio`) for MCP clients!
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import uuid
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from PIL import Image, ImageDraw

from train_blender_lora_7b import _clean_bpy_for_blender4
from web_blender_3d import _build_offline_3d_html


@dataclass
class MCPBuildResult:
    ok: bool
    quad_png: Optional[str]
    html_360: str
    glb_path: Optional[str]
    blend_path: Optional[str]
    telemetry_text: str
    warnings: List[str]
    log_tail: str


def _stitch_quad_sheet(view_paths: List[Tuple[str, Path]], out_png: Path) -> Optional[Path]:
    """Stitch 4 Blender rendered views into a clean labeled 784x588 (28-aligned for Qwen2.5-VL) quad sheet."""
    imgs = []
    for title, p in view_paths:
        if p.exists() and p.stat().st_size > 100:
            imgs.append((title, Image.open(p).convert("RGB")))
    if not imgs:
        return None

    cell_w, cell_h = 392, 294
    canvas = Image.new("RGB", (cell_w * 2, cell_h * 2), (230, 237, 245))
    draw = ImageDraw.Draw(canvas)
    slots = [(0, 0), (cell_w, 0), (0, cell_h), (cell_w, cell_h)]
    for idx, (title, im) in enumerate(imgs[:4]):
        x0, y0 = slots[idx]
        im_r = im.resize((cell_w, cell_h), Image.Resampling.LANCZOS)
        canvas.paste(im_r, (x0, y0))
        # Crisp corner label badge
        draw.rectangle([x0 + 6, y0 + 6, x0 + 6 + len(title) * 7 + 14, y0 + 26], fill=(20, 30, 48))
        draw.text((x0 + 13, y0 + 10), title, fill=(240, 248, 255))
    # Subtle divider crosshair
    draw.line([(cell_w, 0), (cell_w, cell_h * 2)], fill=(148, 163, 184), width=2)
    draw.line([(0, cell_h), (cell_w * 2, cell_h)], fill=(148, 163, 184), width=2)
    canvas.save(out_png)
    return out_png


def mcp_execute_and_inspect(
    code: str,
    out_dir: Path,
    blender_bin: str = "blender",
) -> MCPBuildResult:
    """
    Execute bpy code in real Blender 4.0, collect CAD bounding-box telemetry + spatial bug warnings,
    render 4 orthogonal/perspective studio views, and export .blend + .glb + 360° mesh JSON.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    uid = uuid.uuid4().hex[:8]
    script_p = out_dir / f"mcp_build_{uid}.py"
    glb_p = out_dir / f"model_{uid}.glb"
    blend_p = out_dir / f"model_{uid}.blend"
    mesh_json_p = out_dir / f"mesh_{uid}.json"
    telem_json_p = out_dir / f"telemetry_{uid}.json"
    v_persp = out_dir / f"v_persp_{uid}.png"
    v_front = out_dir / f"v_front_{uid}.png"
    v_side = out_dir / f"v_side_{uid}.png"
    v_top = out_dir / f"v_top_{uid}.png"
    quad_p = out_dir / f"quad_{uid}.png"

    body = _clean_bpy_for_blender4(code)

    wrapper = (
        "import bpy, bmesh, math, random, os, json\n"
        "from mathutils import Vector, Euler, Matrix\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n\n"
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
        "                if 'Roughness' in _bsdf.inputs: _bsdf.inputs['Roughness'].default_value = 0.42\n"
        "            _obj.data.materials.append(_mat)\n"
        "    except Exception:\n"
        "        pass\n"
        "# 1. Save clean editable .blend and .glb\n"
        f"bpy.ops.wm.save_as_mainfile(filepath={str(blend_p)!r})\n"
        f"bpy.ops.export_scene.gltf(filepath={str(glb_p)!r}, export_format='GLB', export_apply=True)\n"
        "# 2. Compute CAD telemetry & spatial anomaly detection (buried / floating parts!)\n"
        "def _bbox(_o):\n"
        "    _b = [_o.matrix_world @ Vector(_c) for _c in _o.bound_box]\n"
        "    return (\n"
        "        [min(v.x for v in _b), min(v.y for v in _b), min(v.z for v in _b)],\n"
        "        [max(v.x for v in _b), max(v.y for v in _b), max(v.z for v in _b)],\n"
        "    )\n"
        "def _is_giant_ground(_o):\n"
        "    _nm = (_o.name or '').lower()\n"
        "    _mn, _mx = _bbox(_o)\n"
        "    _dx, _dy, _dz = _mx[0]-_mn[0], _mx[1]-_mn[1], _mx[2]-_mn[2]\n"
        "    _flat = _dz <= 0.08 * max(_dx, _dy, 1e-6)\n"
        "    return (_flat and max(_dx, _dy) >= 12.0) or (_flat and any(k in _nm for k in ('ground', 'floor', 'plane', 'terrain')))\n"
        "_hero = [o for o in meshes if not _is_giant_ground(o)] or meshes\n"
        "_mins = Vector((1e9, 1e9, 1e9))\n"
        "_maxs = Vector((-1e9, -1e9, -1e9))\n"
        "_obj_info = []\n"
        "for _o in _hero:\n"
        "    _mn, _mx = _bbox(_o)\n"
        "    for _k in range(3):\n"
        "        _mins[_k] = min(_mins[_k], _mn[_k])\n"
        "        _maxs[_k] = max(_maxs[_k], _mx[_k])\n"
        "    _ctr = [round((_mn[k]+_mx[k])*0.5, 2) for k in range(3)]\n"
        "    _sz = [round(_mx[k]-_mn[k], 2) for k in range(3)]\n"
        "    _obj_info.append({\n"
        "        'name': _o.name, 'min': [round(v,2) for v in _mn], 'max': [round(v,2) for v in _mx],\n"
        "        'center': _ctr, 'size': _sz,\n"
        "        'mat': _o.data.materials[0].name if (hasattr(_o.data,'materials') and len(_o.data.materials)>0 and _o.data.materials[0]) else 'None',\n"
        "    })\n"
        "_hero_rad = max((_maxs - _mins).length * 0.5, 0.4)\n"
        "_warnings = []\n"
        "# Check buried/occluded parts (A completely inside B)\n"
        "for _a in _obj_info:\n"
        "    for _b in _obj_info:\n"
        "        if _a['name'] == _b['name']: continue\n"
        "        _eps = 0.02\n"
        "        if all(_a['min'][k] >= _b['min'][k] - _eps and _a['max'][k] <= _b['max'][k] + _eps for k in range(3)):\n"
        "            _vol_a = max(1e-6, _a['size'][0]*_a['size'][1]*_a['size'][2])\n"
        "            _vol_b = max(1e-6, _b['size'][0]*_b['size'][1]*_b['size'][2])\n"
        "            if _vol_a < _vol_b * 0.92:\n"
        "                _warnings.append(f\"BURIED_OBJECT: '{_a['name']}' (center={_a['center']}, size={_a['size']}) is completely buried inside '{_b['name']}' (min={_b['min']}, max={_b['max']}) and invisible from outside!\")\n"
        "# Check floating/detached parts\n"
        "if len(_obj_info) >= 2:\n"
        "    for _a in _obj_info:\n"
        "        _min_gap = 1e9\n"
        "        for _b in _obj_info:\n"
        "            if _a['name'] == _b['name']: continue\n"
        "            _g = [max(0.0, _a['min'][k] - _b['max'][k], _b['min'][k] - _a['max'][k]) for k in range(3)]\n"
        "            _dist = math.sqrt(_g[0]*_g[0] + _g[1]*_g[1] + _g[2]*_g[2])\n"
        "            _min_gap = min(_min_gap, _dist)\n"
        "        if _min_gap > max(0.25, _hero_rad * 0.18):\n"
        "            _warnings.append(f\"FLOATING_OBJECT: '{_a['name']}' (center={_a['center']}) is floating/detached by {_min_gap:.2f}m from all other parts!\")\n"
        "# 3. Export evaluated triangles for 360 offline viewer\n"
        "_deps = bpy.context.evaluated_depsgraph_get()\n"
        "_tris = []\n"
        "for _i, _obj in enumerate(_hero):\n"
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
        f"with open({str(telem_json_p)!r}, 'w', encoding='utf-8') as _f:\n"
        "    json.dump({'n_hero': len(_hero), 'n_total': len(meshes), 'n_tris': len(_tris), 'hero_min': [round(_mins.x,2), round(_mins.y,2), round(_mins.z,2)], 'hero_max': [round(_maxs.x,2), round(_maxs.y,2), round(_maxs.z,2)], 'objects': _obj_info[:25], 'warnings': _warnings}, _f, ensure_ascii=False)\n"
        "# 4. Hide giant dark ground planes during quad-view inspection render so hero object is crystal clear\n"
        "for _o in meshes:\n"
        "    if _o not in _hero:\n"
        "        _o.hide_render = True\n"
        "try:\n"
        "    _sc = bpy.context.scene\n"
        "    _sc.render.engine = 'CYCLES'\n"
        "    _sc.cycles.device = 'CPU'\n"
        "    _sc.cycles.samples = 12\n"
        "    _sc.cycles.use_denoising = False\n"
        "    _sc.cycles.max_bounces = 2\n"
        "    _sc.render.resolution_x = 392\n"
        "    _sc.render.resolution_y = 294\n"
        "    _sc.render.resolution_percentage = 100\n"
        "    _sc.render.image_settings.file_format = 'PNG'\n"
        "    _wd = bpy.data.worlds.new('StudioWorld')\n"
        "    _sc.world = _wd\n"
        "    _wd.use_nodes = True\n"
        "    _bg = _wd.node_tree.nodes.get('Background')\n"
        "    if _bg:\n"
        "        _bg.inputs[0].default_value = (0.88, 0.91, 0.96, 1.0)\n"
        "        _bg.inputs[1].default_value = 0.95\n"
        "    _ctr = (_mins + _maxs) * 0.5\n"
        "    _rad = _hero_rad\n"
        "    _cd = bpy.data.cameras.new('MCPCam')\n"
        "    _co = bpy.data.objects.new('MCPCam', _cd)\n"
        "    _sc.collection.objects.link(_co)\n"
        "    _sc.camera = _co\n"
        "    _ld = bpy.data.lights.new('MCPSun', type='SUN')\n"
        "    _ld.energy = 3.2\n"
        "    _lo = bpy.data.objects.new('MCPSun', _ld)\n"
        "    _sc.collection.objects.link(_lo)\n"
        "    _lo.location = _ctr + Vector((_rad * 3.0, -_rad * 2.5, _rad * 4.0))\n"
        "    _lo.rotation_euler = (_ctr - _lo.location).to_track_quat('-Z', 'Y').to_euler()\n"
        "    _views = [\n"
        f"        ({str(v_persp)!r}, _ctr + Vector((_rad * 2.0, -_rad * 2.2, _rad * 1.45))),\n"
        f"        ({str(v_front)!r}, _ctr + Vector((0.0, -_rad * 2.8, _rad * 0.15))),\n"
        f"        ({str(v_side)!r},  _ctr + Vector((_rad * 2.8, 0.0, _rad * 0.15))),\n"
        f"        ({str(v_top)!r},   _ctr + Vector((0.0, -_rad * 0.15, _rad * 2.9))),\n"
        "    ]\n"
        "    for _vp, _pos in _views:\n"
        "        _co.location = _pos\n"
        "        _co.rotation_euler = (_ctr - _pos).to_track_quat('-Z', 'Y').to_euler()\n"
        "        _sc.render.filepath = _vp\n"
        "        bpy.ops.render.render(write_still=True)\n"
        "except Exception as _re:\n"
        "    print('QUAD_RENDER_WARN:', _re)\n"
        "print('MCP_BLENDER_OK', len(_hero), 'TRIS', len(_tris), 'WARNS', len(_warnings))\n"
    )
    script_p.write_text(wrapper, encoding="utf-8")

    if shutil.which(blender_bin):
        cmd = [blender_bin, "--background", "--python-exit-code", "1", "--python", str(script_p)]
    else:
        cmd = ["python", str(script_p)]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=90)
    except subprocess.TimeoutExpired:
        return MCPBuildResult(False, None, _build_offline_3d_html(None), None, None, "", [], "❌ Blender 运行超时（>90s）")
    except Exception as e:
        return MCPBuildResult(False, None, _build_offline_3d_html(None), None, None, "", [], f"❌ 无法调用 Blender：{e}")

    log_tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1400:]
    if proc.returncode != 0 or not glb_p.exists() or glb_p.stat().st_size <= 100:
        return MCPBuildResult(
            False, None, _build_offline_3d_html(None), None, None, "", [],
            f"⚠️ Blender 执行报错 (exit={proc.returncode}):\n{log_tail}",
        )

    quad_out = _stitch_quad_sheet(
        [
            ("1. 3/4 Perspective", v_persp),
            ("2. Front (X-Z)", v_front),
            ("3. Side (Y-Z)", v_side),
            ("4. Top (X-Y)", v_top),
        ],
        quad_p,
    )

    telem_lines: List[str] = []
    warnings: List[str] = []
    if telem_json_p.exists():
        td = json.loads(telem_json_p.read_text(encoding="utf-8"))
        warnings = td.get("warnings", [])
        telem_lines.append(
            f"Scene Summary: {td.get('n_hero')} hero parts, {td.get('n_tris')} triangles, "
            f"overall bbox min={td.get('hero_min')} max={td.get('hero_max')}"
        )
        for o in td.get("objects", []):
            telem_lines.append(
                f"  - {o['name']}: center={o['center']}, size={o['size']}, min={o['min']}, max={o['max']}, mat={o['mat']}"
            )
        if warnings:
            telem_lines.append("AUTOMATIC GEOMETRY AUDIT WARNINGS:")
            for w in warnings:
                telem_lines.append(f"  * {w}")

    return MCPBuildResult(
        ok=True,
        quad_png=str(quad_out) if quad_out else None,
        html_360=_build_offline_3d_html(mesh_json_p if mesh_json_p.exists() else None),
        glb_path=str(glb_p),
        blend_path=str(blend_p) if blend_p.exists() else None,
        telemetry_text="\n".join(telem_lines),
        warnings=warnings,
        log_tail=f"✅ MCP Blender 执行 + 四视图渲染 + 几何体检成功！\n{log_tail}",
    )


def run_stdio_mcp_server():
    """Minimal zero-dependency JSON-RPC 2.0 stdio MCP server exposing Blender execution + 4-view inspection."""
    out_dir = Path(tempfile.gettempdir()) / "blender_mcp_stdio_out"
    tools = [
        {
            "name": "execute_blender_and_render",
            "description": "Execute Blender 4.0 Python (bpy) code, inspect all 3D bounding boxes / buried or floating geometry warnings, render a 4-view contact sheet PNG, and export .glb + .blend.",
            "inputSchema": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "Complete Blender Python (bpy) script."}},
                "required": ["code"],
            },
        }
    ]
    for raw_line in sys.stdin:
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        req = json.loads(raw_line)
        rid = req.get("id")
        method = req.get("method", "")
        if method == "initialize":
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "mini-blender-mcp", "version": "1.0.0"}}}
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}}
        elif method == "tools/call":
            code = req.get("params", {}).get("arguments", {}).get("code", "")
            res = mcp_execute_and_inspect(code, out_dir)
            resp = {"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps(asdict(res), ensure_ascii=False)}]}}
        else:
            if rid is None:
                continue
            resp = {"jsonrpc": "2.0", "id": rid, "result": {}}
        sys.stdout.write(json.dumps(resp, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    if "--mcp-stdio" in sys.argv:
        run_stdio_mcp_server()
