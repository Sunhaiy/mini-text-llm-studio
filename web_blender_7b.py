"""
Public Shareable Gradio Web UI for Our Fine-Tuned Qwen2.5-Coder-7B Blender (`bpy`) 3D Modeling LLM!
Features:
  1. Loads Qwen2.5-Coder-7B-Instruct (BF16) + our multi-part Blender LoRA adapter
  2. Bilingual Chinese & English prompt support
  3. Blender 4.0 automatic API compatibility shim (BSDF sockets, etc.)
  4. AUTOMATIC SELF-REPAIR LOOP: if Blender raises an error, feeds the exact traceback back to the 7B model to fix its own code!
  5. Real Blender Cycles studio render PNG (100% guaranteed visible) + Zero-CDN 360° interactive HTML5 Canvas viewer + .glb & .blend downloads!
"""
from __future__ import annotations

import argparse
import json
import re
import tempfile
from pathlib import Path

import torch
import gradio as gr

from train_blender_lora_7b import SYSTEM_PROMPT, _clean_bpy_for_blender4
from web_blender_3d import _extract_python, _build_offline_3d_html, run_blender_script


def _generate_once(model, tokenizer, messages, temperature: float, top_p: float, max_tokens: int) -> str:
    text_in = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text_in, return_tensors="pt").to(model.device)
    do_sample = temperature > 0.05
    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=int(max_tokens),
            do_sample=do_sample,
            temperature=max(0.05, float(temperature)) if do_sample else None,
            top_p=float(top_p) if do_sample else None,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    gen_ids = out_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(gen_ids, skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser(description="Gradio Web UI for 7B LoRA Blender Modeling LLM")
    p.add_argument("--save_dir", required=True)
    p.add_argument("--base_model", default=None)
    p.add_argument("--share", action="store_true")
    p.add_argument("--port", type=int, default=7860)
    args = p.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import PeftModel

    save_dir = Path(args.save_dir)
    meta_p = save_dir / "lora_meta.json"
    base_name = args.base_model or "Qwen/Qwen2.5-Coder-7B-Instruct"
    if args.base_model is None and meta_p.exists():
        try:
            base_name = json.loads(meta_p.read_text(encoding="utf-8")).get("base_model", base_name)
        except Exception:
            pass

    lora_dir = save_dir / "lora_final"
    if not lora_dir.exists():
        lora_dir = save_dir / "lora_latest"

    print(f"⬇️ 正在加载底座 {base_name} (BF16) ...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(str(lora_dir) if lora_dir.exists() else base_name, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        base_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        trust_remote_code=True,
    ).to(device)

    if lora_dir.exists():
        print(f"🧩 正在挂载咱们微调好的多部件 Blender LoRA 权重: {lora_dir} ...")
        model = PeftModel.from_pretrained(base_model, str(lora_dir))
        model = model.merge_and_unload()  # Merge LoRA into base weights for ZERO inference overhead!
        badge = f"Qwen2.5-Coder-7B + 专属 Blender LoRA ({lora_dir.name})"
    else:
        print("⚠️ 未找到 LoRA 目录，使用纯底座模式运行")
        model = base_model
        badge = f"{base_name} (纯底座)"

    model.eval()
    out_dir = Path(tempfile.gettempdir()) / "my_blender_7b_out"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"✅ 7B 精品多部件 Blender 建模模型就绪：{badge}")

    def generate_and_build(prompt: str, temperature: float, max_tokens: int):
        prompt = (prompt or "").strip()
        if not prompt:
            yield "", None, _build_offline_3d_html(None), None, None, "请输入你想建模的 3D 物体或场景（中英文都行！）"
            return

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ]

        code = ""
        max_rounds = 3
        for rnd in range(1, max_rounds + 1):
            status_prefix = "🧠 正在思考三维坐标与多部件 Blender 代码..." if rnd == 1 else f"🔧 检测到 Blender 报错，第 {rnd-1} 次自动把报错喂回 7B 模型自我修复代码..."
            yield code, gr.update(), gr.update(), gr.update(), gr.update(), status_prefix

            raw = _generate_once(model, tokenizer, messages, temperature=temperature if rnd == 1 else 0.2, top_p=0.9, max_tokens=max_tokens)
            code = _clean_bpy_for_blender4(_extract_python(raw))
            yield code, gr.update(), gr.update(), gr.update(), gr.update(), f"⚙️ 第 {rnd}/{max_rounds} 轮代码已生成（{len(code.splitlines())} 行），正在真 Blender 4.0 建模 + Cycles 渲染..."

            img_p, html_3d, glb_p, blend_p, log_msg = run_blender_script(code, out_dir)
            if glb_p:
                yield code, img_p, html_3d, glb_p, blend_p, f"🎉 第 {rnd} 轮一次/自修成功！\n{log_msg}"
                return

            # Feed exact Blender error traceback back to the 7B model for intelligent self-repair!
            messages.append({"role": "assistant", "content": f"```python\n{code}\n```"})
            messages.append({
                "role": "user",
                "content": (
                    f"The Blender 4.0 script failed with this exact error:\n{log_msg[-800:]}\n\n"
                    "Please fix the bug and output ONLY the complete, corrected, executable Blender 4.0 Python script inside ```python ... ```."
                ),
            })
            if rnd == max_rounds:
                yield code, None, html_3d, None, None, log_msg

    def rerun_edited_code(code: str):
        clean = _clean_bpy_for_blender4(code)
        img_p, html_3d, glb_p, blend_p, log_msg = run_blender_script(clean, out_dir)
        return img_p, html_3d, glb_p, blend_p, log_msg

    with gr.Blocks(title="🧊 7B 精品多部件 Blender 3D 建模大模型") as demo:
        gr.Markdown(
            f"# 🧊 7B 精品多部件 · Blender (`bpy`) 3D 建模大模型\n"
            f"当前模型：**`{badge}`** | 支持 **中英文描述 → 多部件真 Blender 建模 → 报错自动自修 → Cycles 光影渲染 + 360° 旋转预览 + `.blend/.glb` 下载**！"
        )
        with gr.Row():
            with gr.Column(scale=5):
                prompt_box = gr.Textbox(
                    label="📝 用中文或英文描述你想建的 3D 模型（越具体部件越精致！）",
                    placeholder="例如：用Blender建一个带红色尖屋顶、烟囱、木门和两扇窗户的童话小木屋",
                    lines=2,
                )
                with gr.Row():
                    btn_go = gr.Button("🚀 生成多部件 3D 模型（自带报错自修）", variant="primary", scale=3)
                    btn_rerun = gr.Button("▶ 重新运行下方代码", scale=2)
                with gr.Row():
                    sl_temp = gr.Slider(0.0, 1.0, value=0.35, step=0.05, label="创造力 Temp")
                    sl_max = gr.Slider(512, 2048, value=1400, step=128, label="最大代码 Token")
                code_box = gr.Code(label="🐍 7B 模型生成的真 Blender 4.0 Python 代码（可手动改完重跑）", language="python", lines=19)
                gr.Examples(
                    examples=[
                        ["用Blender建一个带红色尖屋顶、烟囱、木门和窗户的精致低模小木屋"],
                        ["用Blender建模一把精致的复古木质扶手椅，带四条腿、软垫和弯曲靠背"],
                        ["用Blender建模一辆带四个轮子、车灯、挡风玻璃和尾翼的红色跑车"],
                        ["用Blender建一个带发射尾翼、舷窗和锥形头部的科幻宇航火箭"],
                        ["Build a low-poly medieval castle tower with battlements, wooden gate, and flag in Blender"],
                    ],
                    inputs=prompt_box,
                )
            with gr.Column(scale=5):
                with gr.Tabs():
                    with gr.Tab("📸 真 Blender Cycles 光影渲染图"):
                        preview_img = gr.Image(label="Blender Cycles 摄影棚实拍渲染", height=420)
                    with gr.Tab("🧊 360° 交互式旋转预览（零CDN）"):
                        viewer_360 = gr.HTML(value=_build_offline_3d_html(None))
                with gr.Row():
                    glb_dl = gr.File(label="📦 下载 3D 模型 (.glb)")
                    blend_dl = gr.File(label="💾 下载 Blender 工程 (.blend)")
                log_box = gr.Textbox(label="📋 Blender 执行与自修日志", lines=7)

        outs = [code_box, preview_img, viewer_360, glb_dl, blend_dl, log_box]
        btn_go.click(generate_and_build, [prompt_box, sl_temp, sl_max], outs)
        prompt_box.submit(generate_and_build, [prompt_box, sl_temp, sl_max], outs)
        btn_rerun.click(rerun_edited_code, [code_box], [preview_img, viewer_360, glb_dl, blend_dl, log_box])

    demo.queue().launch(server_name="0.0.0.0", server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
