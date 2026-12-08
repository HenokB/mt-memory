"""Stage 1b (GPU): Compute Qwen3-Embedding-0.6B dense vectors + BM25 + char-4gram
hybrid retrieval candidates (strictly leak-free via parent_segment_id != segment_id)
for all 10,068 evaluation items (eval_wiki_flores + eval_amh).
"""
from __future__ import annotations
import os
import collections
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
MEM_DIR = ROOT / "data" / "memory_exp"
HCM_DIR = ROOT / "data" / "hcm"
EMB_MODEL = Path(os.environ.get("MODELS_DIR", "/scratch/henok24/models")) / "Qwen3-Embedding-0.6B"

RETR_TASK = (
    "Instruct: Retrieve source sentences with similar meaning, domain, named entities, "
    "and reusable phrases for machine translation.\nQuery: "
)


def last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
    if left_padding:
        return last_hidden_states[:, -1]
    sequence_lengths = attention_mask.sum(dim=1) - 1
    batch_size = last_hidden_states.shape[0]
    return last_hidden_states[torch.arange(batch_size, device=last_hidden_states.device), sequence_lengths]


@torch.inference_mode()
def encode_texts(
    model,
    tokenizer,
    texts: list[str],
    batch_size: int = 128,
    max_length: int = 384,
) -> np.ndarray:
    device = next(model.parameters()).device
    # Sort by length for fast minimal-padding batching, then restore original order
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        batch_txt = [texts[i] for i in idxs]
        enc = tokenizer(
            batch_txt,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        outputs = model(**enc)
        emb = last_token_pool(outputs.last_hidden_state, enc["attention_mask"])
        emb = F.normalize(emb.float(), p=2, dim=-1).cpu().numpy()
        for pos, orig_i in enumerate(idxs):
            out[orig_i] = emb[pos]
    return out


def tok_bm25(text: str) -> list[str]:
    return [w.lower() for w in re.findall(r"[A-Za-z0-9][A-Za-z0-9'-]+", text)]


def char4_set(text: str) -> set[str]:
    s = re.sub(r"\s+", " ", text.lower().strip())
    if len(s) < 4:
        return {s} if s else set()
    return {s[i : i + 4] for i in range(len(s) - 3)}


class SimpleBM25:
    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens = [tok_bm25(d) for d in docs]
        self.doc_lens = np.array([len(t) for t in self.doc_tokens], dtype=np.float32)
        self.avgdl = float(max(self.doc_lens.mean(), 1.0)) if len(docs) else 1.0
        self.N = len(docs)
        df: dict[str, int] = collections.Counter()
        self.postings: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
        for doc_idx, toks in enumerate(self.doc_tokens):
            counts = collections.Counter(toks)
            for term, tf in counts.items():
                df[term] += 1
                self.postings[term].append((doc_idx, tf))
        self.idf = {
            term: math.log(1.0 + (self.N - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def score_query(self, query: str) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float32)
        q_toks = set(tok_bm25(query))
        for term in q_toks:
            idf = self.idf.get(term)
            if idf is None:
                continue
            for doc_idx, tf in self.postings[term]:
                dl = self.doc_lens[doc_idx]
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[doc_idx] += idf * (tf * (self.k1 + 1.0)) / denom
        return scores


def main() -> None:
    HCM_DIR.mkdir(parents=True, exist_ok=True)
    units = [json.loads(line) for line in open(HCM_DIR / "sentence_units.jsonl", encoding="utf-8")]
    eval_wf = [json.loads(line) for line in open(MEM_DIR / "eval_wiki_flores.jsonl", encoding="utf-8")]
    eval_am = [json.loads(line) for line in open(MEM_DIR / "eval_amh.jsonl", encoding="utf-8")]
    all_eval = eval_wf + eval_am
    print(f"[retr] Loaded {len(units)} memory sentence units and {len(all_eval)} eval items")

    print(f"[retr] Loading {EMB_MODEL} on GPU...")
    tokenizer = AutoTokenizer.from_pretrained(str(EMB_MODEL), padding_side="left")
    model = AutoModel.from_pretrained(
        str(EMB_MODEL),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    ).eval()

    unit_texts = [u["english"] for u in units]
    print("[retr] Encoding memory units...")
    unit_emb = encode_texts(model, tokenizer, unit_texts, batch_size=128, max_length=384)

    # Deduplicate unique query source strings so FLORES 1,012 English sentences are encoded ONCE instead of 6x!
    uniq_sources = sorted({r["source"] for r in all_eval})
    src_to_idx = {s: i for i, s in enumerate(uniq_sources)}
    print(f"[retr] Encoding {len(uniq_sources)} unique query sources (asymmetric + symmetric)...")
    q_retr_uniq = encode_texts(
        model, tokenizer, [RETR_TASK + s for s in uniq_sources], batch_size=128, max_length=384
    )
    q_plain_uniq = encode_texts(
        model, tokenizer, uniq_sources, batch_size=128, max_length=384
    )

    np.save(HCM_DIR / "unit_emb.npy", unit_emb.astype(np.float16))
    (HCM_DIR / "unit_meta.json").write_text(
        json.dumps(
            [
                {
                    "unit_id": u["unit_id"],
                    "parent_segment_id": u["parent_segment_id"],
                    "lang": u["lang"],
                    "granularity": u["granularity"],
                }
                for u in units
            ]
        ),
        encoding="utf-8",
    )
    np.save(HCM_DIR / "query_plain_emb.npy", q_plain_uniq.astype(np.float16))
    (HCM_DIR / "query_uniq_sources.json").write_text(json.dumps(uniq_sources, ensure_ascii=False), encoding="utf-8")

    # Group memory units by language for fast retrieval
    by_lang_idx: dict[str, list[int]] = collections.defaultdict(list)
    for idx, u in enumerate(units):
        by_lang_idx[u["lang"]].append(idx)

    lang_bm25: dict[str, SimpleBM25] = {}
    lang_uemb: dict[str, np.ndarray] = {}
    lang_c4: dict[str, list[set[str]]] = {}
    for lang, idxs in by_lang_idx.items():
        lang_bm25[lang] = SimpleBM25([units[i]["english"] for i in idxs])
        lang_uemb[lang] = unit_emb[idxs]
        lang_c4[lang] = [char4_set(units[i]["english"]) for i in idxs]

    out_path = HCM_DIR / "sentence_candidates.jsonl"
    stats = collections.defaultdict(list)
    with open(out_path, "w", encoding="utf-8") as fout:
        for item in all_eval:
            lang = item["lang"]
            idxs = by_lang_idx[lang]
            q_i = src_to_idx[item["source"]]
            qv_retr = q_retr_uniq[q_i]
            qv_plain = q_plain_uniq[q_i]

            dense_retr = lang_uemb[lang] @ qv_retr
            dense_plain = lang_uemb[lang] @ qv_plain
            bm25_raw = lang_bm25[lang].score_query(item["source"])
            # Smooth saturation normalization for BM25: x / (x + 8.0) in [0, 1)
            bm25_norm = bm25_raw / (bm25_raw + 8.0)

            ban_seg = str(item["segment_id"]) if item["dataset"] == "wiki" and item.get("segment_id") else None
            q_words = max(len(item["source"].split()), 1)

            # Pre-select top 40 by dense+bm25, then include char4 Jaccard & deduplicate by parent_segment_id
            prelim = 0.65 * dense_retr + 0.35 * bm25_norm
            top_local = np.argsort(-prelim)[:50]
            qc4 = char4_set(item["source"])

            seen_parents: set[str] = set()
            cands = []
            # Rank all local top candidates with full hybrid score (including length compatibility bonus!)
            scored_local = []
            for loc in top_local:
                u = units[idxs[int(loc)]]
                if ban_seg is not None and u["parent_segment_id"] == ban_seg:
                    continue
                uc4 = lang_c4[lang][int(loc)]
                c_jacc = len(qc4 & uc4) / max(len(qc4 | uc4), 1)
                # Prefer units without extreme length mismatch (e.g. subsentence for single-sentence FLORES/Wiki!)
                len_ratio = min(q_words, max(u["en_words"], 1)) / max(q_words, u["en_words"], 1)
                hyb = (
                    0.55 * float(dense_retr[int(loc)])
                    + 0.25 * float(bm25_norm[int(loc)])
                    + 0.12 * float(c_jacc)
                    + 0.08 * float(len_ratio)
                )
                scored_local.append((hyb, int(loc), c_jacc))

            scored_local.sort(key=lambda x: -x[0])
            for hyb, loc, c_jacc in scored_local:
                u = units[idxs[loc]]
                pid = u["parent_segment_id"]
                if pid in seen_parents:
                    continue
                seen_parents.add(pid)
                cands.append({
                    "unit_id": u["unit_id"],
                    "parent_segment_id": pid,
                    "granularity": u["granularity"],
                    "domain": u["domain"],
                    "en_words": u["en_words"],
                    "dense_retr": round(float(dense_retr[loc]), 4),
                    "dense_plain": round(float(dense_plain[loc]), 4),
                    "bm25_norm": round(float(bm25_norm[loc]), 4),
                    "char_jacc": round(float(c_jacc), 4),
                    "hybrid": round(hyb, 4),
                })
                if len(cands) >= 10:
                    break

            if cands:
                stats[item["dataset"]].append(cands[0]["hybrid"])
            fout.write(json.dumps({"key": item["key"], "candidates": cands}, ensure_ascii=False) + "\n")

    for ds, vals in sorted(stats.items()):
        arr = np.array(vals)
        print(
            f"[retr] {ds:16s} | n={len(arr):4d} | top1 hybrid mean={arr.mean():.3f} "
            f"p25={np.percentile(arr,25):.3f} p50={np.percentile(arr,50):.3f} p75={np.percentile(arr,75):.3f}"
        )
    print(f"[retr] Done! Saved candidates to {out_path}")


if __name__ == "__main__":
    main()
