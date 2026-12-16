"""Build FLORES-dev hybrid retrieval candidates for the fair 8-shot no-memory baseline.

Pool = FLORES-200 dev (excluding the static 5-shot exemplar EN sentences).
Retrieval uses the same hybrid recipe as post-edit sentence memory:
  Qwen3-Embedding-0.6B dense + BM25 + char-4gram + length ratio.
"""
from __future__ import annotations

import collections
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from hcm_retrieve import (
    EMB_MODEL,
    HCM_DIR,
    MEM_DIR,
    RETR_TASK,
    SimpleBM25,
    char4_set,
    encode_texts,
)


def main() -> None:
    units = [json.loads(line) for line in open(HCM_DIR / "flores_dev_units.jsonl", encoding="utf-8")]
    eval_wf = [json.loads(line) for line in open(MEM_DIR / "eval_wiki_flores.jsonl", encoding="utf-8")]
    eval_am = [json.loads(line) for line in open(MEM_DIR / "eval_amh.jsonl", encoding="utf-8")]
    all_eval = eval_wf + eval_am
    print(f"[flores-retr] units={len(units)} eval={len(all_eval)}")

    tokenizer = AutoTokenizer.from_pretrained(str(EMB_MODEL), padding_side="left")
    model = AutoModel.from_pretrained(
        str(EMB_MODEL),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
    ).eval()

    # English is shared across langs in FLORES-dev; encode unique EN once.
    uniq_en = sorted({u["english"] for u in units})
    en_to_idx = {s: i for i, s in enumerate(uniq_en)}
    print(f"[flores-retr] encoding {len(uniq_en)} unique FLORES-dev EN texts...")
    unit_en_emb = encode_texts(model, tokenizer, uniq_en, batch_size=128, max_length=384)

    uniq_sources = json.loads((HCM_DIR / "query_uniq_sources.json").read_text(encoding="utf-8"))
    src_to_idx = {s: i for i, s in enumerate(uniq_sources)}
    q_plain_uniq = np.load(HCM_DIR / "query_plain_emb.npy").astype(np.float32)
    q_retr_path = HCM_DIR / "query_retr_emb.npy"
    if q_retr_path.exists() and np.load(q_retr_path, mmap_mode="r").shape[0] == len(uniq_sources):
        q_retr_uniq = np.load(q_retr_path).astype(np.float32)
        print("[flores-retr] loaded cached query-retr embeddings")
    else:
        print(f"[flores-retr] encoding {len(uniq_sources)} query-retr embeddings...")
        q_retr_uniq = encode_texts(
            model, tokenizer, [RETR_TASK + s for s in uniq_sources], batch_size=128, max_length=384
        )
        np.save(q_retr_path, q_retr_uniq.astype(np.float16))

    # Attach per-unit emb via shared EN index
    unit_emb = np.stack([unit_en_emb[en_to_idx[u["english"]]] for u in units]).astype(np.float32)
    np.save(HCM_DIR / "flores_dev_unit_emb.npy", unit_emb.astype(np.float16))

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

    out_path = HCM_DIR / "flores_sentence_candidates.jsonl"
    stats = collections.defaultdict(list)
    missing_q = 0
    with open(out_path, "w", encoding="utf-8") as fout:
        for item in all_eval:
            lang = item["lang"]
            idxs = by_lang_idx[lang]
            if item["source"] not in src_to_idx:
                missing_q += 1
                fout.write(json.dumps({"key": item["key"], "candidates": []}) + "\n")
                continue
            q_i = src_to_idx[item["source"]]
            qv_retr = q_retr_uniq[q_i]
            qv_plain = q_plain_uniq[q_i]

            dense_retr = lang_uemb[lang] @ qv_retr
            dense_plain = lang_uemb[lang] @ qv_plain
            bm25_raw = lang_bm25[lang].score_query(item["source"])
            bm25_norm = bm25_raw / (bm25_raw + 8.0)
            q_words = max(len(item["source"].split()), 1)
            prelim = 0.65 * dense_retr + 0.35 * bm25_norm
            top_local = np.argsort(-prelim)[:50]
            qc4 = char4_set(item["source"])

            scored_local = []
            for loc in top_local:
                u = units[idxs[int(loc)]]
                uc4 = lang_c4[lang][int(loc)]
                c_jacc = len(qc4 & uc4) / max(len(qc4 | uc4), 1)
                len_ratio = min(q_words, max(u["en_words"], 1)) / max(q_words, u["en_words"], 1)
                hyb = (
                    0.55 * float(dense_retr[int(loc)])
                    + 0.25 * float(bm25_norm[int(loc)])
                    + 0.12 * float(c_jacc)
                    + 0.08 * float(len_ratio)
                )
                scored_local.append((hyb, int(loc), c_jacc))
            scored_local.sort(key=lambda x: -x[0])

            cands = []
            for hyb, loc, c_jacc in scored_local[:10]:
                u = units[idxs[loc]]
                cands.append(
                    {
                        "unit_id": u["unit_id"],
                        "parent_segment_id": u["parent_segment_id"],
                        "granularity": u["granularity"],
                        "domain": u["domain"],
                        "en_words": u["en_words"],
                        "dense_retr": round(float(dense_retr[loc]), 4),
                        "dense_plain": round(float(dense_plain[loc]), 4),
                        "bm25_norm": round(float(bm25_norm[loc]), 4),
                        "char_jacc": round(float(c_jacc), 4),
                        "hybrid": round(hyb, 4),
                    }
                )
            if cands:
                stats[item["dataset"]].append(cands[0]["hybrid"])
            fout.write(json.dumps({"key": item["key"], "candidates": cands}, ensure_ascii=False) + "\n")

    for ds, vals in sorted(stats.items()):
        arr = np.array(vals)
        print(
            f"[flores-retr] {ds:16s} | n={len(arr):4d} | top1 hybrid mean={arr.mean():.3f} "
            f"p50={np.percentile(arr,50):.3f}"
        )
    print(f"[flores-retr] missing_query_emb={missing_q} -> {out_path}")


if __name__ == "__main__":
    main()
