# Mini Text LLM Studio

一个纯本地可视化交互式小语言模型（Transformer / GPT）画布工作室，支持实时透视从文字到下一词预测的每一个真实 PyTorch GPU 矩阵，也支持上传小说/书籍在本地 GPU 上从零训练与持续流式续写。

## 核心架构
- **分词器（`backend/tokenizer.py`）**：Byte-Level BPE（中文汉字整字收录 + BPE 高频合并 + 256 UTF-8 字节无损兜底，零 `<UNK>`），整数 ID 直接查 `nn.Embedding`（无 One-Hot）。
- **Transformer 主干（`backend/model.py`）**：`RMSNorm` + `RoPE` 旋转位置编码 + 多头因果自注意力（`Q @ Kᵀ / √d_k → Mask(-∞) → Softmax① → @V → Concat → W_O`）+ 双路残差连接 + `SwiGLU FFN` + 词表权重共享 `LM Head` + `KV Cache` 持续流式生成。
- **训练引擎（`backend/trainer.py`）**：PyTorch CUDA 混合精度（`bfloat16/float16`）+ `AdamW` + 余弦学习率衰减 + WebSocket 实时 Loss 曲线与状态进度推送。
- **无限白板画布（`frontend/index.html`）**：
  - **训练模式**：最右侧丢语料/小说（`.txt/.md/.pdf/.docx`）并配置维度/头数/层数/步数，最左侧只读展示语料切片，中间完整透视每个矩阵数值与公式。
  - **生成模式**：最左侧唯一输入框 → 最右侧实时输出框持续续写（点击停止才停）。

## 快速启动（本地画布工作室）
```bash
pip install -r requirements.txt
python run.py
```
启动后浏览器打开 `http://127.0.0.1:8000` 即可使用。

## 🚀 A6000 / Google Colab 从零训练 0.11B ~ 0.15B 中文模型
直接在 Google Colab 打开训练笔记本：
- [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Sunhaiy/mini-text-llm-studio/blob/main/colab_train_a6000.ipynb)

或在 A6000 服务器上直接运行命令行：
```bash
pip install torch tokenizers huggingface_hub
python train_a6000.py --preset mid_110m --stage pretrain --save_dir ./runs/minimind_110m --max_steps 8000
python train_a6000.py --preset mid_110m --stage sft      --save_dir ./runs/minimind_110m --max_steps 3000
python train_a6000.py --preset mid_110m --stage chat     --save_dir ./runs/minimind_110m
```
