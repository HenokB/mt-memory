"""Unified 5-metric scorer on GPU (runs inside /scratch/henok24/.venv-metrics):
  - chrF++ (SacreBLEU word_order=2)
  - BLEU   (SacreBLEU effective_order=True)
  - SSA-COMET (/scratch/henok24/models/ssa-comet-mtl-final/checkpoints/model.ckpt)
  - GlotLID P(target_lang) & top-1 accuracy (/scratch/henok24/models/glotlid/model.bin)
  - Human Post-Edit Approved vs Draft Span Adoption Rates (Wikipedia gold_spans)
"""
from __future__ import annotations
import os
import argparse
import collections
import json
import unicodedata
from pathlib import Path

import fasttext
import sacrebleu
from comet import load_from_checkpoint

ROOT = Path(__file__).resolve().parents[1]
MEM_DIR = ROOT / "data" / "memory_exp"
OUT_ROOT = ROOT / "outputs" / "hcm"
COMET_CKPT = os.environ.get("COMET_CKPT", str(Path(os.environ.get("MODELS_DIR", "/scratch/henok24/models")) / "ssa-comet-mtl-final/checkpoints/model.ckpt"))
GLOTLID_BIN = os.environ.get("GLOTLID_BIN", str(Path(os.environ.get("MODELS_DIR", "/scratch/henok24/models")) / "glotlid/model.bin"))

GLOT_LABEL = {
    "hau": "__label__hau_Latn",
    "ibo": "__label__ibo_Latn",
    "swa": "__label__swh_Latn",
    "yor": "__label__yor_Latn",
    "zul": "__label__zul_Latn",
    "amh": "__label__amh_Ethi",
}


def fold(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFKD", text.casefold()) if not unicodedata.combining(ch)
    )


def contains_span(hyp: str, span: str) -> bool:
    return bool(span) and fold(span) in fold(hyp)


def load_gold_items() -> dict[str, dict]:
    items = {}
    for fn in ["eval_wiki_flores.jsonl", "eval_amh.jsonl"]:
        for line in open(MEM_DIR / fn, encoding="utf-8"):
            r = json.loads(line)
            items[r["key"]] = r
    return items


def merge_shards_if_needed(exp_dir: Path) -> list[dict]:
    shard_files = sorted(exp_dir.glob("preds.shard_*.jsonl"))
    by_key = {}
    if shard_files:
        for sf in shard_files:
            for line in open(sf, encoding="utf-8"):
                if line.strip():
                    r = json.loads(line)
                    by_key[r["key"]] = r
        rows = list(by_key.values())
        merged = exp_dir / "preds.merged.jsonl"
        with open(merged, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return rows
    merged = exp_dir / "preds.merged.jsonl"
    if merged.exists():
        return [json.loads(line) for line in open(merged, encoding="utf-8") if line.strip()]
    return []


def score_glotlid_batch(glot_model, hyps: list[str], target_label: str) -> tuple[float, float]:
    p_sum = 0.0
    acc_sum = 0
    for h in hyps:
        clean = " ".join(h.splitlines()).strip()
        if not clean:
            continue
        labels, probs = glot_model.predict(clean, k=100)
        if labels and labels[0] == target_label:
            acc_sum += 1
        prob_map = dict(zip(labels, probs))
        p_sum += float(prob_map.get(target_label, 0.0))
    n = max(len(hyps), 1)
    return p_sum / n, acc_sum / n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="pilot", choices=["pilot", "full"])
    ap.add_argument("--runs", nargs="*", help="Specific run directory names under outputs/hcm/<split>/")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    args = ap.parse_args()

    split_dir = OUT_ROOT / args.split
    if args.runs:
        exp_dirs = [split_dir / r for r in args.runs]
    else:
        exp_dirs = sorted(p for p in split_dir.iterdir() if p.is_dir())

    exp_dirs = [
        d for i, d in enumerate(exp_dirs)
        if i % args.num_shards == args.shard_idx and (args.force or not (d / "metrics_full.json").exists())
    ]
    if not exp_dirs:
        print("[score] Nothing to score!")
        return

    gold_items = load_gold_items()
    print(f"[score] Loading GlotLID from {GLOTLID_BIN}...", flush=True)
    glot_model = fasttext.load_model(GLOTLID_BIN)
    print(f"[score] Loading SSA-COMET from {COMET_CKPT}...", flush=True)
    comet_model = load_from_checkpoint(COMET_CKPT)

    chrf_metric = sacrebleu.metrics.CHRF(word_order=2)
    bleu_metric = sacrebleu.metrics.BLEU(effective_order=True)

    for exp_dir in exp_dirs:
        rows = merge_shards_if_needed(exp_dir)
        if not rows:
            continue
        print(f"[score] Scoring {exp_dir.name} ({len(rows)} predictions)...", flush=True)

        # Score all non-empty items in a single fast batched SSA-COMET call!
        valid_indices = [
            i for i, r in enumerate(rows)
            if r.get("prediction", "").strip() and r.get("reference", "").strip()
        ]
        comet_inputs = [
            {"src": rows[i]["source"], "mt": rows[i]["prediction"], "ref": rows[i]["reference"]}
            for i in valid_indices
        ]
        pred_out = comet_model.predict(
            comet_inputs,
            batch_size=args.batch_size,
            gpus=1,
            accelerator="cuda",
            progress_bar=False,
            num_workers=2,
        )
        item_ssa = {}
        for idx_pos, row_i in enumerate(valid_indices):
            item_ssa[rows[row_i]["key"]] = float(pred_out.scores[idx_pos])

        # Group by (dataset, lang)
        by_cell: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
        for r in rows:
            by_cell[(r["dataset"], r["lang"])].append(r)

        cells = {}
        macro = collections.defaultdict(lambda: collections.defaultdict(list))
        for (ds, lang), cell_rows in sorted(by_cell.items()):
            usable = [r for r in cell_rows if r.get("prediction", "").strip() and r.get("reference", "").strip()]
            if not usable:
                continue
            hyps = [r["prediction"] for r in usable]
            refs = [[r["reference"] for r in usable]]
            chrf_v = float(chrf_metric.corpus_score(hyps, refs).score)
            bleu_v = float(bleu_metric.corpus_score(hyps, refs).score)
            ssa_v = sum(item_ssa[r["key"]] for r in usable) / len(usable)
            glot_p, glot_acc = score_glotlid_batch(glot_model, hyps, GLOT_LABEL[lang])

            # Gold human post-edit span tracking on Wikipedia
            span_info = {}
            gold_span_rows = [r for r in usable if gold_items.get(r["key"], {}).get("gold_spans")]
            if gold_span_rows:
                sent_hit = sent_draft = span_hit = span_tot = 0
                for r in gold_span_rows:
                    gspans = gold_items[r["key"]]["gold_spans"]
                    hits = [contains_span(r["prediction"], gs["approved"]) for gs in gspans]
                    drafts = [
                        contains_span(r["prediction"], gs["draft"]) and not contains_span(r["prediction"], gs["approved"])
                        for gs in gspans
                    ]
                    span_tot += len(gspans)
                    span_hit += sum(hits)
                    sent_hit += int(any(hits))
                    sent_draft += int(any(drafts))
                span_info = {
                    "approved_sent_rate": round(sent_hit / len(gold_span_rows), 4),
                    "draft_only_sent_rate": round(sent_draft / len(gold_span_rows), 4),
                    "approved_span_rate": round(span_hit / max(span_tot, 1), 4),
                }

            rec = {
                "dataset": ds,
                "lang": lang,
                "n": len(usable),
                "empty": len(cell_rows) - len(usable),
                "chrfpp": round(chrf_v, 2),
                "bleu": round(bleu_v, 2),
                "ssa_comet": round(ssa_v, 4),
                "glotlid": round(glot_p, 4),
                "glotlid_acc": round(glot_acc, 4),
                "avg_sents": round(sum(r.get("n_sents", 0) for r in cell_rows) / len(cell_rows), 2),
                "avg_terms": round(sum(r.get("n_terms", 0) for r in cell_rows) / len(cell_rows), 2),
                **span_info,
            }
            cells[f"{ds}::{lang}"] = rec
            for m_key in ["chrfpp", "bleu", "ssa_comet", "glotlid", "glotlid_acc"]:
                macro[ds][m_key].append(rec[m_key])
            if "approved_sent_rate" in rec:
                macro[ds]["approved_sent_rate"].append(rec["approved_sent_rate"])
                macro[ds]["draft_only_sent_rate"].append(rec["draft_only_sent_rate"])

        macro_summary = {
            ds: {mk: round(sum(vals) / len(vals), 4 if mk not in {"chrfpp", "bleu"} else 2) for mk, vals in mdict.items()}
            for ds, mdict in sorted(macro.items())
        }
        full_out = {
            "run": exp_dir.name,
            "n_total": len(rows),
            "macro_by_dataset": macro_summary,
            "cells": cells,
        }
        (exp_dir / "metrics_full.json").write_text(json.dumps(full_out, indent=2), encoding="utf-8")
        (exp_dir / "item_ssa_comet.json").write_text(json.dumps(item_ssa), encoding="utf-8")
        print(f"[score] DONE {exp_dir.name} -> {json.dumps(macro_summary)}", flush=True)


if __name__ == "__main__":
    main()
