"""
Public Shareable Gradio Web UI for OUR OWN From-Scratch Blender (`bpy`) Modeling LLM!
Workflow:
  1. User types a 3D modeling prompt (e.g., "Model a wooden armchair with curved legs")
  2. Our FastMiniGPT streams real Blender Python (`bpy`) code
  3. Headless real Blender executes the script -> exports BOTH .glb (360° viewer) AND .blend (editable!)
  4. Auto-retry up to 2x if Blender raises a Python error, plus you can live-edit & re-run the bpy script!
"""
from __future__ import annotations

import argparse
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


def run_blender_script(code: str, out_dir: Path, blender_bin: str = "blender") -> Tuple[Optional[str], Optional[str], str]:
    """Execute generated bpy code in headless Blender and export real .glb + .blend files."""
    uid = uuid.uuid4().hex[:8]
    script_p = out_dir / f"build_{uid}.py"
    glb_p = out_dir / f"model_{uid}.glb"
    blend_p = out_dir / f"model_{uid}.blend"

    # Strip any hardcoded export/render/save lines that might fail on headless Colab paths
    safe_lines = []
    for ln in code.splitlines():
        low = ln.strip().lower()
        if any(bad in low for bad in ("render.render(", "wm.save_as_mainfile", "export_scene.gltf", "quit_blender")):
            continue
        safe_lines.append(ln)
    body = "\n".join(safe_lines)

    wrapper = (
        "import bpy, os\n"
        "# Reset scene cleanly before model script runs\n"
        "bpy.ops.wm.read_factory_settings(use_empty=True)\n\n"
        f"{body}\n\n"
        "bpy.context.view_layer.update()\n"
        "# Auto-assign bright studio clay materials to any untextured meshes so they pop in 3D viewer!\n"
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
        "# Export real editable .blend and 360-viewable .glb (apply modifiers!)\n"
        f"bpy.ops.wm.save_as_mainfile(filepath={str(blend_p)!r})\n"
        f"bpy.ops.export_scene.gltf(filepath={str(glb_p)!r}, export_format='GLB', export_apply=True)\n"
        "print('BLENDER_EXPORT_OK', len(meshes))\n"
    )
    script_p.write_text(wrapper, encoding="utf-8")

    # Prefer system `blender --background`, fallback to `python -m bpy` if `pip install bpy` was used
    if shutil.which(blender_bin):
        cmd = [blender_bin, "--background", "--python-exit-code", "1", "--python", str(script_p)]
    else:
        cmd = ["python", str(script_p)]

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=45)
    except subprocess.TimeoutExpired:
        return None, None, "❌ Blender 运行超时（>45s）"
    except Exception as e:
        return None, None, f"❌ 无法调用 Blender：{e}"

    log_tail = ((proc.stdout or "") + "\n" + (proc.stderr or "")).strip()[-1200:]
    if proc.returncode == 0 and glb_p.exists() and glb_p.stat().st_size > 100:
        return str(glb_p), str(blend_p) if blend_p.exists() else None, f"✅ Blender 建模成功！\n{log_tail}"
    return None, None, f"⚠️ Blender 执行报错 (exit={proc.returncode}):\n{log_tail}"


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
            yield "", None, None, None, "请输入想用 Blender 建的 3D 物体描述"
            return

        # Auto-wrap short/Chinese prompts into our SFT Blender phrasing so it never drifts into generic Python
        low_p = prompt.lower()
        if "blender" not in low_p and "bpy" not in low_p:
            if any("\u4e00" <= ch <= "\u9fff" for ch in prompt):
                formatted_prompt = f"用Blender Python代码建模一个3D {prompt}"
            else:
                formatted_prompt = f"Write a Blender Python (bpy) script to build a 3D {prompt}"
        else:
            formatted_prompt = prompt

        # Prefix-guided decoding: lock the assistant's opening to ```python\nimport bpy\n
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
                    yield _extract_python(raw), gr.update(), gr.update(), gr.update(), f"⏳ 第 {attempt}/{max_attempts} 次生成 Blender bpy 脚本中 ({len(out_ids)} tokens)..."

            best_code = _extract_python(prefix_str + tok.decode(out_ids, skip_special_tokens=True))
            yield best_code, gr.update(), gr.update(), gr.update(), f"⚙️ 第 {attempt}/{max_attempts} 次生成完毕，正在交给真实 Blender 后台建模..."
            glb_p, blend_p, log_msg = run_blender_script(best_code, out_dir)
            if glb_p:
                yield best_code, glb_p, glb_p, blend_p, log_msg
                return
            yield best_code, None, None, None, f"{log_msg}\n\n🔄 自动尝试第 {attempt + 1}/{max_attempts} 次重新生成..." if attempt < max_attempts else log_msg

    def rerun_edited_code(code: str):
        glb_p, blend_p, log_msg = run_blender_script(code, out_dir)
        return glb_p, glb_p, blend_p, log_msg

    with gr.Blocks(title=f"🧊 自研 Blender 建模大模型 ({n_params:.1f}M)") as demo:
        gr.Markdown(
            f"# 🧊 自研从零训练 · Blender (`bpy`) 3D 建模大模型 ({n_params:.1f}M)\n"
            f"100% 咱们自己的 `FastMiniGPT`（`{ckpt_p.name}`）写出真实 Blender Python 代码 → 后台真 Blender 运行导出可编辑 **`.blend`** 与 360° 预览 **`.glb`**！"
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
                viewer = gr.Model3D(
                    label="🧊 真实 Blender 建模成品（360° 左键旋转 · 滚轮缩放）",
                    height=440,
                    clear_color=[0.88, 0.91, 0.96, 1.0],
                )
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载 3D 模型 (.glb)")
                    blend_dl = gr.File(label="💾 下载 Blender 工程 (.blend)")
                log_box = gr.Textbox(label="📋 Blender 后台执行日志", lines=7)

        btn_go.click(generate_and_build, [prompt_box, sl_temp, sl_topk, sl_max], [code_box, viewer, glb_dl, blend_dl, log_box])
        prompt_box.submit(generate_and_build, [prompt_box, sl_temp, sl_topk, sl_max], [code_box, viewer, glb_dl, blend_dl, log_box])
        btn_rerun.click(rerun_edited_code, [code_box], [viewer, glb_dl, blend_dl, log_box])

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
