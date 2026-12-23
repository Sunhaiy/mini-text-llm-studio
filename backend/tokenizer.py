"""
Chinese-Friendly Subword BPE Tokenizer (SentencePiece / Qwen-style):
1. Keeps 256 raw UTF-8 bytes (0..255) as lossless fallback for unseen characters/emojis (ZERO <UNK>).
2. Special tokens: <PAD>=256, <BOS>=257, <EOS>=258.
3. Seeds every unique character present in the training corpus as its own clean single-char token (so known Chinese chars NEVER break into ugly 0xe5 0xba 0x8a bytes!).
4. Runs standard BPE merges on top to combine frequent adjacent chars/words into multi-character subwords (e.g., 明 + 月 -> 明月).
5. Feeds integer token_ids directly into nn.Embedding(vocab_size, d_model) (NO One-Hot).
"""
from __future__ import annotations
import re
from collections import Counter
from typing import Dict, List, Tuple

_CLAUSE_RE = re.compile(r"[^\s，。！？；：、“”‘’（）()《》\[\],.!?;:\n]+|\s+|.")


class ByteBPETokenizer:
    PAD_ID = 256
    BOS_ID = 257
    EOS_ID = 258
    BASE_VOCAB = 259

    def __init__(
        self,
        char_tokens: List[str] | None = None,
        merges: List[Tuple[int, int, int]] | None = None,
    ):
        self.char_tokens: List[str] = list(char_tokens or [])
        self.merges_list: List[Tuple[int, int, int]] = list(merges or [])

        # Build byte <-> id tables
        self.id_to_bytes: Dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.id_to_bytes[self.PAD_ID] = b""
        self.id_to_bytes[self.BOS_ID] = b""
        self.id_to_bytes[self.EOS_ID] = b""

        self.char_to_id: Dict[str, int] = {}
        for idx, ch in enumerate(self.char_tokens):
            tid = self.BASE_VOCAB + idx
            self.char_to_id[ch] = tid
            self.id_to_bytes[tid] = ch.encode("utf-8")

        self.merge_map: Dict[Tuple[int, int], int] = {(a, b): nid for a, b, nid in self.merges_list}
        self.merge_rank: Dict[Tuple[int, int], int] = {(a, b): rank for rank, (a, b, _) in enumerate(self.merges_list)}
        for a, b, nid in self.merges_list:
            self.id_to_bytes[nid] = self.id_to_bytes[a] + self.id_to_bytes[b]

    @property
    def vocab_size(self) -> int:
        return self.BASE_VOCAB + len(self.char_tokens) + len(self.merges_list)

    @property
    def pad_id(self) -> int:
        return self.PAD_ID

    @property
    def bos_id(self) -> int:
        return self.BOS_ID

    @property
    def eos_id(self) -> int:
        return self.EOS_ID

    def token_display(self, tid: int) -> str:
        if tid == self.PAD_ID:
            return "<PAD>"
        if tid == self.BOS_ID:
            return "<BOS>"
        if tid == self.EOS_ID:
            return "<EOS>"
        raw = self.id_to_bytes.get(tid, b"")
        try:
            s = raw.decode("utf-8")
            if s == "\n":
                return "\\n"
            if s == " ":
                return "␣"
            return s
        except UnicodeDecodeError:
            return "0x" + raw.hex()

    def _to_base_ids(self, text: str) -> List[int]:
        """Map known chars directly to clean char IDs; unknown chars fallback losslessly to UTF-8 bytes."""
        ids: List[int] = []
        for ch in text:
            tid = self.char_to_id.get(ch)
            if tid is not None:
                ids.append(tid)
            else:
                ids.extend(ch.encode("utf-8"))
        return ids

    @classmethod
    def train_from_texts(cls, texts: List[str], num_merges: int = 80, max_chars: int = 4000) -> "ByteBPETokenizer":
        # 1. Seed unique characters sorted by frequency
        char_freq: Counter = Counter()
        for doc in texts:
            for ch in doc:
                if ch not in ("\r",):
                    char_freq[ch] += 1
        char_tokens = [ch for ch, _ in char_freq.most_common(max_chars)]
        char_to_id = {ch: cls.BASE_VOCAB + i for i, ch in enumerate(char_tokens)}

        # 2. Convert corpus lines to initial char-ID sequences
        chunks: List[List[int]] = []
        total_len = 0
        for doc in texts:
            for line in doc.splitlines():
                line = line.strip()
                if not line:
                    continue
                seq = [char_to_id[ch] for ch in line if ch in char_to_id]
                if len(seq) >= 2:
                    chunks.append(seq)
                    total_len += len(seq)
                if total_len >= 24000:
                    break
            if total_len >= 24000:
                break

        # 3. Iteratively merge most frequent adjacent pairs (BPE)
        merges: List[Tuple[int, int, int]] = []
        next_id_start = cls.BASE_VOCAB + len(char_tokens)
        for step in range(num_merges):
            pair_counts: Counter = Counter()
            for seq in chunks:
                for i in range(len(seq) - 1):
                    pair_counts[(seq[i], seq[i + 1])] += 1
            if not pair_counts:
                break
            best_pair, best_freq = pair_counts.most_common(1)[0]
            if best_freq < 2:
                break

            new_id = next_id_start + step
            a, b = best_pair
            merges.append((a, b, new_id))

            new_chunks: List[List[int]] = []
            for seq in chunks:
                out: List[int] = []
                i = 0
                n = len(seq)
                while i < n:
                    if i < n - 1 and seq[i] == a and seq[i + 1] == b:
                        out.append(new_id)
                        i += 2
                    else:
                        out.append(seq[i])
                        i += 1
                new_chunks.append(out)
            chunks = new_chunks

        return cls(char_tokens=char_tokens, merges=merges)

    def encode(self, text: str, add_bos: bool = False, add_eos: bool = False) -> List[int]:
        ids = self._to_base_ids(text)
        while len(ids) >= 2:
            best_pair = None
            best_rank = 10**9
            for i in range(len(ids) - 1):
                pair = (ids[i], ids[i + 1])
                rank = self.merge_rank.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_id = self.merge_map[best_pair]
            merged: List[int] = []
            i = 0
            n = len(ids)
            while i < n:
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:
                    merged.append(new_id)
                    i += 2
                else:
                    merged.append(ids[i])
                    i += 1
            ids = merged

        if add_bos:
            ids = [self.BOS_ID] + ids
        if add_eos:
            ids = ids + [self.EOS_ID]
        return ids

    def encode_corpus(self, texts: List[str]) -> List[int]:
        """Fast memoized BPE encoding for large novels/books (100K-1M+ chars in <0.5s)."""
        memo: Dict[str, List[int]] = {}
        out: List[int] = []
        for doc in texts:
            for line in doc.splitlines():
                line = line.strip()
                if not line:
                    continue
                out.append(self.BOS_ID)
                for chunk in _CLAUSE_RE.findall(line):
                    cached = memo.get(chunk)
                    if cached is None:
                        cached = self.encode(chunk, add_bos=False, add_eos=False)
                        if len(memo) < 65536:
                            memo[chunk] = cached
                    out.extend(cached)
                out.append(self.EOS_ID)
        return out

    def decode(self, ids: List[int], skip_special: bool = True) -> str:
        buf = bytearray()
        for tid in ids:
            if tid in (self.PAD_ID, self.BOS_ID, self.EOS_ID):
                if not skip_special:
                    buf.extend(self.token_display(tid).encode("utf-8"))
                continue
            buf.extend(self.id_to_bytes.get(tid, b""))
        return buf.decode("utf-8", errors="replace")

    def sample_merges(self, limit: int = 36) -> List[dict]:
        """Return learned multi-character BPE merges (e.g., 明 + 月 -> 明月)."""
        items = []
        for a, b, nid in self.merges_list[:limit]:
            items.append({
                "id": nid,
                "token": self.token_display(nid),
                "from": f"{self.token_display(a)}+{self.token_display(b)}",
            })
        return items

    def to_dict(self) -> dict:
        return {"char_tokens": self.char_tokens, "merges": self.merges_list}

    @classmethod
    def from_dict(cls, data: dict) -> "ByteBPETokenizer":
        return cls(
            char_tokens=data.get("char_tokens", []),
            merges=[tuple(x) for x in data.get("merges", [])],
        )


CharTokenizer = ByteBPETokenizer
