#!/usr/bin/env python3
"""Fast pure-CPU SacreBLEU merger & evaluator (no torch/transformers import)."""
from __future__ import annotations

import collections
import json
import sys
from pathlib import Path
import sacrebleu

ROOT = Path(__file__).resolve().parents[1]
FULL_DIR = ROOT / "outputs" / "hcm" / "full"

for out_dir in sorted(FULL_DIR.glob("*")):
    shards = sorted(out_dir.glob("preds.shard_*.jsonl"))
    if len(shards) < 3:
        continue
    by_key = {}
    for sf in shards:
        for line in sf.open(encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                by_key[r["key"]] = r
    if len(by_key) < 10068:
        continue
    rows = list(by_key.values())
    merged = out_dir / "preds.merged.jsonl"
    if not merged.exists() or merged.stat().st_size == 0:
        with merged.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    lex_p = out_dir / "metrics_lexical.json"
    if not lex_p.exists():
        by_cell = collections.defaultdict(list)
        for r in rows:
            by_cell[(r["dataset"], r["lang"])].append(r)
        cell_metrics = {}
        ds_chrf = collections.defaultdict(list)
        ds_bleu = collections.defaultdict(list)
        for (ds, lang), items in sorted(by_cell.items()):
            hyps = [x["prediction"] for x in items]
            refs = [[x["reference"] for x in items]]
            chrf = sacrebleu.corpus_chrf(hyps, refs, word_order=2).score
            bleu = sacrebleu.corpus_bleu(hyps, refs).score
            cell_metrics[f"{ds}::{lang}"] = {
                "n": len(items),
                "chrfpp": round(chrf, 2),
                "bleu": round(bleu, 2),
                "avg_sents": round(sum(x["n_sents"] for x in items) / len(items), 2),
                "avg_terms": round(sum(x["n_terms"] for x in items) / len(items), 2),
            }
            ds_chrf[ds].append(chrf)
            ds_bleu[ds].append(bleu)
        summary = {
            "n_total": len(rows),
            "macro_chrfpp_by_dataset": {ds: round(sum(v) / len(v), 2) for ds, v in sorted(ds_chrf.items())},
            "macro_bleu_by_dataset": {ds: round(sum(v) / len(v), 2) for ds, v in sorted(ds_bleu.items())},
            "cells": cell_metrics,
        }
        lex_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    else:
        summary = json.loads(lex_p.read_text(encoding="utf-8"))

    fl = {c.split("::")[1]: v["chrfpp"] for c, v in sorted(summary["cells"].items()) if c.startswith("flores::")}
    wk = {c.split("::")[1]: v["chrfpp"] for c, v in sorted(summary["cells"].items()) if c.startswith("wiki::")}
    print(f"[FULL 10,068] {out_dir.name:34s} -> macro={summary['macro_chrfpp_by_dataset']} | BLEU={summary['macro_bleu_by_dataset']}")
    print(f"   Wiki  : {wk}")
    print(f"   FLORES: {fl}")
