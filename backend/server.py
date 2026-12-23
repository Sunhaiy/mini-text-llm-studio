"""
FastAPI + WebSocket Server for Mini Text LLM Studio.
Run with: python -m backend.server  (or python backend/server.py)
"""
from __future__ import annotations
import asyncio
import json
from pathlib import Path
from typing import List, Optional, Set

import torch
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from pydantic import BaseModel

from backend.corpus import CorpusManager, STARTER_PRESETS
from backend.model import GPTConfig, MiniTextGPT
from backend.tokenizer import ByteBPETokenizer
from backend.trainer import TrainerEngine

ROOT_DIR = Path(__file__).resolve().parent.parent
FRONTEND_HTML = ROOT_DIR / "frontend" / "index.html"
CKPT_DIR = ROOT_DIR / "checkpoints"
CKPT_DIR.mkdir(parents=True, exist_ok=True)

app = FastAPI(title="Mini Text LLM Studio")


class AppState:
    def __init__(self):
        self.corpus = CorpusManager()
        self.tokenizer: Optional[ByteBPETokenizer] = None
        self.model: Optional[MiniTextGPT] = None
        self.trainer = TrainerEngine()
        self.ws_clients: Set[WebSocket] = set()
        self.loop: Optional[asyncio.AbstractEventLoop] = None

    def device_info(self) -> dict:
        if torch.cuda.is_available():
            return {
                "device": "cuda",
                "gpu_name": torch.cuda.get_device_name(0),
                "vram_total_gb": round(torch.cuda.get_device_properties(0).total_memory / (1024**3), 2),
            }
        return {"device": "cpu", "gpu_name": "CPU", "vram_total_gb": 0}

    def list_checkpoints(self) -> List[dict]:
        items = []
        for p in sorted(CKPT_DIR.glob("*.pt"), key=lambda x: x.stat().st_mtime, reverse=True):
            items.append({
                "name": p.stem,
                "size_kb": round(p.stat().st_size / 1024, 1),
            })
        return items

    def broadcast_threadsafe(self, payload: dict):
        if self.loop is None or not self.ws_clients:
            return

        async def _send_all():
            dead = []
            msg = json.dumps(payload, ensure_ascii=False)
            for ws in list(self.ws_clients):
                try:
                    await ws.send_text(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self.ws_clients.discard(ws)

        asyncio.run_coroutine_threadsafe(_send_all(), self.loop)


STATE = AppState()


@app.on_event("startup")
async def on_startup():
    STATE.loop = asyncio.get_running_loop()
    # Auto-bootstrap a minimal full-visibility Byte-BPE + Mini-GPT (d_model=8 -> 100% of every matrix visible!)
    if not STATE.corpus.docs:
        starter = "\n".join([
            "床前明月光，疑是地上霜。举头望明月，低头思故乡。",
            "春眠不觉晓，处处闻啼鸟。夜来风雨声，花落知多少。",
            "白日依山尽，黄河入海流。欲穷千里目，更上一层楼。",
        ])
        STATE.corpus.add_text("默认精简语料（可直接改写）", starter, source="paste")
        STATE.tokenizer = ByteBPETokenizer.train_from_texts(STATE.corpus.all_texts(), num_merges=80)
        cfg = GPTConfig(vocab_size=STATE.tokenizer.vocab_size, d_model=8, n_heads=2, n_layers=2, max_seq_len=128)
        STATE.model = MiniTextGPT(cfg).to(STATE.trainer.device)


# -------------------- Request Schemas --------------------
class PasteTextReq(BaseModel):
    name: str = "手动输入语料"
    text: str


class PresetReq(BaseModel):
    key: str


class BuildTokReq(BaseModel):
    num_merges: int = 180


class EncodeReq(BaseModel):
    text: str


class InitModelReq(BaseModel):
    d_model: int = 192
    n_heads: int = 4
    n_layers: int = 4
    max_seq_len: int = 128
    dropout: float = 0.05


class TrainStartReq(BaseModel):
    steps: int = 300
    batch_size: int = 16
    seq_len: int = 64
    lr: float = 0.003
    sample_prompt: str = ""


class InspectForwardReq(BaseModel):
    text: str


class ReplaceAndInitReq(BaseModel):
    text: str
    num_merges: int = 80
    d_model: int = 8
    n_heads: int = 2
    n_layers: int = 2
    max_seq_len: int = 128


class CkptReq(BaseModel):
    name: str = "mini_gpt_v1"


# -------------------- Routes --------------------
@app.get("/")
async def index():
    return FileResponse(FRONTEND_HTML)


@app.get("/tailwindcss.min.js")
async def tailwind_js():
    return FileResponse(ROOT_DIR / "frontend" / "tailwindcss.min.js", media_type="application/javascript")


@app.get("/api/status")
async def get_status():
    all_t = "\n".join(STATE.corpus.all_texts())
    sample_lines = []
    for line in all_t.splitlines():
        s = line.strip()
        if len(s) >= 2:
            sample_lines.append(s[:16])
            if len(sample_lines) >= 24:
                break
    return {
        "hardware": STATE.device_info(),
        "corpus": {
            **STATE.corpus.summary(),
            "combined_text": all_t[:8000],
            "combined_truncated": len(all_t) > 8000,
            "sample_lines": sample_lines,
        },
        "presets": [{"key": k, "name": v["name"], "chars": len(v["text"])} for k, v in STARTER_PRESETS.items()],
        "tokenizer": {
            "ready": STATE.tokenizer is not None,
            "type": "Byte-Level BPE",
            "vocab_size": STATE.tokenizer.vocab_size if STATE.tokenizer else 0,
            "num_merges": len(STATE.tokenizer.merges_list) if STATE.tokenizer else 0,
            "sample_merges": STATE.tokenizer.sample_merges(30) if STATE.tokenizer else [],
        },
        "model": {
            "ready": STATE.model is not None,
            "config": STATE.model.cfg.to_dict() if STATE.model else None,
            "num_params": STATE.model.num_parameters() if STATE.model else 0,
            "layers_summary": STATE.model.architecture_summary() if STATE.model else [],
        },
        "training": {
            "is_running": STATE.trainer.is_running,
            "global_step": STATE.trainer.global_step,
            "history": STATE.trainer.history[-200:],
        },
        "checkpoints": STATE.list_checkpoints(),
    }


@app.get("/api/code/{module_name}")
async def get_source_code(module_name: str):
    allowed = {"tokenizer": "tokenizer.py", "model": "model.py", "trainer": "trainer.py", "corpus": "corpus.py"}
    if module_name not in allowed:
        raise HTTPException(status_code=404, detail="Unknown module")
    path = ROOT_DIR / "backend" / allowed[module_name]
    return {"filename": f"backend/{allowed[module_name]}", "code": path.read_text(encoding="utf-8")}


# Step 1: Corpus
@app.post("/api/corpus/text")
async def add_corpus_text(req: PasteTextReq):
    try:
        doc = STATE.corpus.add_text(req.name, req.text, source="paste")
        return {"ok": True, "doc_id": doc.id, "corpus": STATE.corpus.summary()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/corpus/preset")
async def add_corpus_preset(req: PresetReq):
    try:
        doc = STATE.corpus.add_preset(req.key)
        return {"ok": True, "doc_id": doc.id, "corpus": STATE.corpus.summary()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/corpus/upload")
async def upload_corpus_file(file: UploadFile = File(...)):
    try:
        raw = await file.read()
        doc = STATE.corpus.add_file(file.filename or "upload.txt", raw)
        return {"ok": True, "doc_id": doc.id, "corpus": STATE.corpus.summary()}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.delete("/api/corpus/{doc_id}")
async def delete_corpus_doc(doc_id: str):
    STATE.corpus.remove(doc_id)
    return {"ok": True, "corpus": STATE.corpus.summary()}


@app.post("/api/corpus/clear")
async def clear_corpus():
    STATE.corpus.clear()
    return {"ok": True, "corpus": STATE.corpus.summary()}


@app.post("/api/corpus/replace_and_init")
async def replace_and_init(req: ReplaceAndInitReq):
    """One-click: replace corpus with user's typed text -> train Byte-BPE -> init GPU model."""
    if STATE.trainer.is_running:
        STATE.trainer.stop()
    cleaned = req.text.replace("\r\n", "\n").strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail="请先输入至少一句话")
    if req.d_model % req.n_heads != 0:
        raise HTTPException(status_code=400, detail="d_model 必须能被 n_heads 整除")
    STATE.corpus.clear()
    STATE.corpus.add_text("我的手打语料", cleaned, source="paste")
    STATE.tokenizer = ByteBPETokenizer.train_from_texts(STATE.corpus.all_texts(), num_merges=req.num_merges)
    cfg = GPTConfig(
        vocab_size=STATE.tokenizer.vocab_size,
        d_model=req.d_model,
        n_heads=req.n_heads,
        n_layers=req.n_layers,
        max_seq_len=req.max_seq_len,
    )
    STATE.model = MiniTextGPT(cfg).to(STATE.trainer.device)
    STATE.trainer.global_step = 0
    STATE.trainer.history.clear()
    first_line = cleaned.splitlines()[0].strip()
    return {"ok": True, "first_line": first_line, "vocab_size": STATE.tokenizer.vocab_size, "num_params": STATE.model.num_parameters()}


# Step 2: Tokenizer (Byte-Level BPE)
@app.post("/api/tokenizer/build")
async def build_tokenizer(req: BuildTokReq):
    texts = STATE.corpus.all_texts()
    if not texts:
        raise HTTPException(status_code=400, detail="请先添加至少一份文字语料！")
    STATE.tokenizer = ByteBPETokenizer.train_from_texts(texts, num_merges=req.num_merges)
    if STATE.model is not None and STATE.model.cfg.vocab_size != STATE.tokenizer.vocab_size:
        STATE.model = None
        STATE.trainer.global_step = 0
        STATE.trainer.history.clear()
    return {
        "ok": True,
        "vocab_size": STATE.tokenizer.vocab_size,
        "num_merges": len(STATE.tokenizer.merges_list),
        "sample_merges": STATE.tokenizer.sample_merges(30),
    }


@app.post("/api/tokenizer/encode")
async def inspect_encode(req: EncodeReq):
    if STATE.tokenizer is None:
        raise HTTPException(status_code=400, detail="请先构建词表")
    ids = STATE.tokenizer.encode(req.text)
    rows = [{"pos": i, "id": tid, "token": STATE.tokenizer.token_display(tid)} for i, tid in enumerate(ids)]
    return {"rows": rows, "ids": ids, "decoded": STATE.tokenizer.decode(ids)}


# Step 3: Model
@app.post("/api/model/init")
async def init_model(req: InitModelReq):
    if STATE.tokenizer is None:
        raise HTTPException(status_code=400, detail="请先在第 2 步构建词表")
    if req.d_model % req.n_heads != 0:
        raise HTTPException(status_code=400, detail="d_model 必须能被 n_heads 整除")
    if STATE.trainer.is_running:
        STATE.trainer.stop()

    cfg = GPTConfig(
        vocab_size=STATE.tokenizer.vocab_size,
        d_model=req.d_model,
        n_heads=req.n_heads,
        n_layers=req.n_layers,
        max_seq_len=req.max_seq_len,
        dropout=req.dropout,
    )
    STATE.model = MiniTextGPT(cfg).to(STATE.trainer.device)
    STATE.trainer.global_step = 0
    STATE.trainer.history.clear()
    return {
        "ok": True,
        "config": cfg.to_dict(),
        "num_params": STATE.model.num_parameters(),
        "layers_summary": STATE.model.architecture_summary(),
    }


@app.post("/api/model/inspect_forward")
async def inspect_forward(req: InspectForwardReq):
    """Run one real PyTorch forward pass and return real tensor slices (X, W_Q/K/V, Q/K/V, Attn, H_out, Top-6)."""
    if STATE.model is None or STATE.tokenizer is None:
        raise HTTPException(status_code=400, detail="请先初始化模型")
    text = req.text.strip()
    if not text:
        raise HTTPException(status_code=400, detail="请输入至少 1 个测试字符")

    ids = STATE.tokenizer.encode(text, add_bos=True)[: min(20, STATE.model.cfg.max_seq_len)]
    tokens = [STATE.tokenizer.token_display(i) for i in ids]
    device = next(STATE.model.parameters()).device

    STATE.model.eval()
    with torch.no_grad():
        idx = torch.tensor([ids], dtype=torch.long, device=device)  # [1, T]
        x_emb = STATE.model.tok_emb(idx)  # [1, T, D]
        blk0 = STATE.model.layers[0]

        # RMSNorm 1 (before Attention)
        rms1_vals = torch.sqrt(x_emb[0].pow(2).mean(dim=-1) + 1e-6).float().cpu().tolist()
        x_n1 = blk0.norm1(x_emb)
        q0 = blk0.attn.w_q(x_n1)[0]  # [T, D]
        k0 = blk0.attn.w_k(x_n1)[0]
        v0 = blk0.attn.w_v(x_n1)[0]

        cos, sin = STATE.model._get_rope(0, idx.size(1), device)
        attn_delta0, _, attn_w0 = blk0.attn(x_n1, cos, sin, return_attn=True)
        x_mid0 = (x_emb + attn_delta0)[0]

        # Explicit per-head split -> Q_h @ K_h^T / sqrt(d_k) -> Mask(-inf) -> Softmax -> Y_h -> Concat
        B_sz, T_cur, D_cur = x_n1.shape
        H_cur = blk0.attn.n_heads
        dh_cur = blk0.attn.d_head
        qh = q0.view(1, T_cur, H_cur, dh_cur).transpose(1, 2)
        kh = k0.view(1, T_cur, H_cur, dh_cur).transpose(1, 2)
        vh = v0.view(1, T_cur, H_cur, dh_cur).transpose(1, 2)
        from backend.model import apply_rope
        qh, kh = apply_rope(qh, cos, sin), apply_rope(kh, cos, sin)
        scores_h = torch.matmul(qh, kh.transpose(-2, -1)) / (dh_cur ** 0.5)  # [1, H, T, T]
        causal_m = torch.triu(torch.ones(T_cur, T_cur, device=device, dtype=torch.bool), diagonal=1)
        attn_h = torch.softmax(scores_h.masked_fill(causal_m.unsqueeze(0).unsqueeze(0), float("-inf")), dim=-1)
        y_heads = torch.matmul(attn_h, vh)  # [1, H, T, dh]
        concat_y0 = y_heads.transpose(1, 2).contiguous().view(T_cur, D_cur)  # [T, D]
        raw_sc = scores_h[0].mean(dim=0).float().cpu().tolist()

        # RMSNorm 2 (before SwiGLU FFN) + Gate / Up / Gate*Up / FFN_down
        rms2_vals = torch.sqrt(x_mid0.pow(2).mean(dim=-1) + 1e-6).float().cpu().tolist()
        x_n2_0 = blk0.norm2(x_emb + attn_delta0)
        ffn_gate0 = torch.nn.functional.silu(blk0.ffn.w_gate(x_n2_0))[0]
        ffn_up0 = blk0.ffn.w_up(x_n2_0)[0]
        ffn_mid0 = ffn_gate0 * ffn_up0
        ffn_down0 = blk0.ffn.w_down(ffn_mid0)

        logits, _, _, attn_w = STATE.model(idx, return_attn=True)
        h = x_emb
        for blk in STATE.model.layers:
            h, _, _ = blk(h, cos, sin)
        h_raw0 = h[0]
        rms3_vals = torch.sqrt(h_raw0.pow(2).mean(dim=-1) + 1e-6).float().cpu().tolist()
        h_out = STATE.model.final_norm(h)[0]  # [T, D]

        attn_avg = attn_w[0].mean(dim=0).float().cpu().tolist()
        attn_heads = [
            [[round(v, 3) for v in row] for row in attn_h[0, h_i].float().cpu().tolist()]
            for h_i in range(H_cur)
        ]
        head_details = []
        for h_i in range(H_cur):
            head_details.append({
                "head": h_i,
                "col_range": f"d{h_i*dh_cur}..d{(h_i+1)*dh_cur-1}",
                "scores": [[round(v, 2) for v in row] for row in scores_h[0, h_i].float().cpu().tolist()],
                "attn": [[round(v, 3) for v in row] for row in attn_h[0, h_i].float().cpu().tolist()],
                "y": [[round(v, 2) for v in row] for row in y_heads[0, h_i, :, :min(dh_cur, 8)].float().cpu().tolist()],
            })

        probs_all = torch.softmax(logits[0].float(), dim=-1)
        top_next_per_pos = []
        for t in range(probs_all.size(0)):
            tp, ti = torch.topk(probs_all[t], min(5, probs_all.size(1)))
            top_next_per_pos.append([
                {
                    "token": STATE.tokenizer.token_display(int(i.item())),
                    "id": int(i.item()),
                    "logit": round(float(logits[0, t, int(i.item())].item()), 2),
                    "prob": round(float(p.item()), 4),
                }
                for i, p in zip(ti, tp)
            ])

        # Build [T x 6] real Logits matrix, Softmax② Probs matrix, and [D x 6] W_tok^T slice over top-6 candidate vocab columns
        _, top6_cols_t = torch.topk(probs_all[-1], min(6, probs_all.size(1)))
        top6_col_ids = [int(i.item()) for i in top6_cols_t]
        logits_top_cols = [STATE.tokenizer.token_display(cid) for cid in top6_col_ids]
        logits_mat = [[round(float(logits[0, t, cid].item()), 2) for cid in top6_col_ids] for t in range(probs_all.size(0))]
        probs_mat = [[round(float(probs_all[t, cid].item()), 3) for cid in top6_col_ids] for t in range(probs_all.size(0))]

        cap_d = min(STATE.model.cfg.d_model, 32)
        wtok_top6_t = STATE.model.lm_head.weight[top6_col_ids, :cap_d].T  # [cap_d, 6]
        def to_list_2d(t: torch.Tensor, rmax: int, cmax: int):
            sub = t[:rmax, :cmax].float().cpu().tolist()
            return [[round(v, 2) for v in row] for row in sub]

        wq_t = blk0.attn.w_q.weight.T
        wk_t = blk0.attn.w_k.weight.T
        wv_t = blk0.attn.w_v.weight.T
        wo_t = blk0.attn.w_o.weight.T
        T_len = len(tokens)

    return {
        "tokens": tokens,
        "ids": ids,
        "d_model": STATE.model.cfg.d_model,
        "d_head": dh_cur,
        "shown_d": cap_d,
        "is_complete": STATE.model.cfg.d_model <= 32,
        "d_ff": STATE.model.cfg.d_ff,
        "n_heads": STATE.model.cfg.n_heads,
        "n_layers": STATE.model.cfg.n_layers,
        "vocab_size": STATE.model.cfg.vocab_size,
        "rms1_vals": [round(v, 3) for v in rms1_vals],
        "rms2_vals": [round(v, 3) for v in rms2_vals],
        "rms3_vals": [round(v, 3) for v in rms3_vals],
        "x_slice": to_list_2d(x_emb[0], T_len, cap_d),
        "x_n1_slice": to_list_2d(x_n1[0], T_len, cap_d),
        "wq_slice": to_list_2d(wq_t, cap_d, cap_d),
        "wk_slice": to_list_2d(wk_t, cap_d, cap_d),
        "wv_slice": to_list_2d(wv_t, cap_d, cap_d),
        "wo_slice": to_list_2d(wo_t, cap_d, cap_d),
        "q_slice": to_list_2d(q0, T_len, cap_d),
        "k_slice": to_list_2d(k0, T_len, cap_d),
        "v_slice": to_list_2d(v0, T_len, cap_d),
        "concat_y_slice": to_list_2d(concat_y0, T_len, cap_d),
        "attn_out_slice": to_list_2d(attn_delta0[0], T_len, cap_d),
        "x_mid_slice": to_list_2d(x_mid0, T_len, cap_d),
        "x_n2_slice": to_list_2d(x_n2_0[0], T_len, cap_d),
        "ffn_gate_slice": to_list_2d(ffn_gate0, T_len, min(STATE.model.cfg.d_ff, 6)),
        "ffn_up_slice": to_list_2d(ffn_up0, T_len, min(STATE.model.cfg.d_ff, 6)),
        "ffn_mid_slice": to_list_2d(ffn_mid0, T_len, min(STATE.model.cfg.d_ff, 6)),
        "ffn_down_slice": to_list_2d(ffn_down0, T_len, cap_d),
        "h_raw_slice": to_list_2d(h_raw0, T_len, cap_d),
        "h_slice": to_list_2d(h_out, T_len, cap_d),
        "scores_raw": [[round(v, 2) for v in row] for row in raw_sc],
        "attn_matrix": [[round(v, 3) for v in row] for row in attn_avg],
        "attn_heads": attn_heads,
        "head_details": head_details,
        "logits_top_cols": logits_top_cols,
        "top6_col_ids": top6_col_ids,
        "wtok_top6_t": to_list_2d(wtok_top6_t, cap_d, len(top6_col_ids)),
        "logits_mat": logits_mat,
        "probs_mat": probs_mat,
        "eos_id": STATE.tokenizer.eos_id,
        "top_next_per_pos": top_next_per_pos,
        "top_next": top_next_per_pos[-1],
    }


# Step 4: Training
@app.post("/api/train/start")
async def train_start(req: TrainStartReq):
    if STATE.model is None or STATE.tokenizer is None:
        raise HTTPException(status_code=400, detail="请先完成语料、词表和模型初始化")
    texts = STATE.corpus.all_texts()
    if not texts:
        raise HTTPException(status_code=400, detail="语料为空")
    try:
        STATE.trainer.start(
            model=STATE.model,
            tokenizer=STATE.tokenizer,
            texts=texts,
            steps=req.steps,
            batch_size=req.batch_size,
            seq_len=req.seq_len,
            lr=req.lr,
            sample_prompt=req.sample_prompt,
            on_event=STATE.broadcast_threadsafe,
        )
        return {"ok": True}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/api/train/stop")
async def train_stop():
    STATE.trainer.stop()
    return {"ok": True, "global_step": STATE.trainer.global_step}


@app.websocket("/ws/train")
async def ws_train(websocket: WebSocket):
    await websocket.accept()
    STATE.ws_clients.add(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        STATE.ws_clients.discard(websocket)


# Step 5: Streaming Generation (Continuous until user clicks Stop!) & Checkpoints
@app.websocket("/ws/generate")
async def ws_generate(websocket: WebSocket):
    await websocket.accept()
    stop_event = asyncio.Event()
    gen_task: Optional[asyncio.Task] = None

    async def _run_gen(req: dict):
        if STATE.model is None or STATE.tokenizer is None:
            await websocket.send_text(json.dumps({"type": "error", "message": "模型尚未初始化"}, ensure_ascii=False))
            return

        prompt = req.get("prompt", "")
        continuous = bool(req.get("continuous", True))
        max_new = 0 if continuous else int(req.get("max_new_tokens", 80))
        temp = float(req.get("temperature", 0.75))
        top_k = int(req.get("top_k", 20))
        prompt_ids = STATE.tokenizer.encode(prompt, add_bos=True)

        await websocket.send_text(json.dumps({"type": "start", "prompt_len": len(prompt_ids)}, ensure_ascii=False))
        byte_buf = bytearray()
        stopped = False
        try:
            for tid, top5 in STATE.model.generate_stream(
                prompt_ids,
                max_new_tokens=max_new,
                temperature=temp,
                top_k=top_k,
                eos_id=STATE.tokenizer.eos_id,
                stop_on_eos=(not continuous),
            ):
                if stop_event.is_set():
                    stopped = True
                    break
                is_eos = tid == STATE.tokenizer.eos_id
                emit_text = ""
                if not is_eos:
                    byte_buf.extend(STATE.tokenizer.id_to_bytes.get(tid, b""))
                    for cut in range(len(byte_buf), 0, -1):
                        try:
                            emit_text = bytes(byte_buf[:cut]).decode("utf-8")
                            del byte_buf[:cut]
                            break
                        except UnicodeDecodeError:
                            continue
                await websocket.send_text(json.dumps({
                    "type": "token",
                    "id": tid,
                    "token": emit_text,
                    "display_tok": STATE.tokenizer.token_display(tid),
                    "is_eos": is_eos,
                    "top5": [{"token": STATE.tokenizer.token_display(i), "prob": round(p, 4)} for i, p in top5],
                }, ensure_ascii=False))
                await asyncio.sleep(0.025)
                if stop_event.is_set():
                    stopped = True
                    break
        except asyncio.CancelledError:
            stopped = True
            return
        await websocket.send_text(json.dumps({"type": "done", "stopped": stopped}, ensure_ascii=False))

    try:
        while True:
            raw = await websocket.receive_text()
            req = json.loads(raw)
            msg_type = req.get("type", "start")
            if msg_type == "stop":
                stop_event.set()
                continue
            # Cancel any previous generation before starting a new one
            if gen_task is not None and not gen_task.done():
                stop_event.set()
                gen_task.cancel()
                try:
                    await gen_task
                except Exception:
                    pass
            stop_event.clear()
            gen_task = asyncio.create_task(_run_gen(req))
    except WebSocketDisconnect:
        stop_event.set()
        if gen_task is not None and not gen_task.done():
            gen_task.cancel()


@app.post("/api/checkpoint/save")
async def save_checkpoint(req: CkptReq):
    if STATE.model is None or STATE.tokenizer is None:
        raise HTTPException(status_code=400, detail="没有可保存的模型")
    safe = "".join(c for c in req.name if c.isalnum() or c in ("_", "-")) or "mini_gpt"
    path = CKPT_DIR / f"{safe}.pt"
    torch.save({
        "config": STATE.model.cfg.__dict__,
        "tokenizer": STATE.tokenizer.to_dict(),
        "state_dict": STATE.model.state_dict(),
        "global_step": STATE.trainer.global_step,
        "history": STATE.trainer.history[-200:],
    }, path)
    return {"ok": True, "name": safe, "checkpoints": STATE.list_checkpoints()}


@app.post("/api/checkpoint/load")
async def load_checkpoint(req: CkptReq):
    path = CKPT_DIR / f"{req.name}.pt"
    if not path.exists():
        raise HTTPException(status_code=404, detail="权重文件不存在")
    if STATE.trainer.is_running:
        STATE.trainer.stop()
    blob = torch.load(path, map_location=STATE.trainer.device, weights_only=False)
    STATE.tokenizer = ByteBPETokenizer.from_dict(blob["tokenizer"])
    cfg = GPTConfig(**blob["config"])
    STATE.model = MiniTextGPT(cfg).to(STATE.trainer.device)
    STATE.model.load_state_dict(blob["state_dict"])
    STATE.trainer.global_step = int(blob.get("global_step", 0))
    STATE.trainer.history = blob.get("history", [])
    return {"ok": True, "status": await get_status()}


if __name__ == "__main__":
    print("🚀 Mini Text LLM Studio 启动中: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)
