#!/usr/bin/env python3
"""Add corpus BLEU and GlotLID scores to the memory-experiment summary.

Reuses existing predictions. GlotLID follows bouquet-eval:
  glotlid_score = P(expected label) in top-100
  glotlid_acc   = fraction where top-1 label == expected
BLEU is sacrebleu corpus BLEU (default 13a tokenizer; Flores-200 for
Ethiopic/Amharic uses the same default; florespaces are already plain text).
"""

from __future__ import annotations

import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))

os.environ.setdefault("HF_HOME", "/home/h/henok24/links/scratch/huggingface")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import sacrebleu

from common import CONDITIONS, LANGS, LEGACY_ITEMS, LEGACY_PRED, OUT, offline, predictions_for, read_jsonl, read_jsonl_glob, write_jsonl
from data import load_eval
from score import systems

# Short project codes -> GlotLID / FLORES labels.
GLOT_LABEL = {
    "hau": "hau_Latn",
    "ibo": "ibo_Latn",
    "swa": "swh_Latn",
    "yor": "yor_Latn",
    "zul": "zul_Latn",
    "amh": "amh_Ethi",
}


def corpus_bleu(pairs: list[tuple[dict, str]]) -> float:
    metric = sacrebleu.metrics.BLEU(effective_order=True)
    return float(
        metric.corpus_score(
            [hyp for _, hyp in pairs],
            [[item["reference"] for item, _ in pairs]],
        ).score
    )


def corpus_chrf(pairs: list[tuple[dict, str]]) -> float:
    metric = sacrebleu.metrics.CHRF(word_order=2)
    return float(
        metric.corpus_score(
            [hyp for _, hyp in pairs],
            [[item["reference"] for item, _ in pairs]],
        ).score
    )


def main() -> None:
    offline()
    sys.path.insert(0, "/home/h/henok24/links/projects/aip-davlan/henok24/bouquet/src")
    from bouquet_eval.metrics.glotlid import get_glotlid_model, score_glotlid

    print("loading GlotLID...", flush=True)
    model = get_glotlid_model()
    print("GlotLID ready", flush=True)

    items = {item["key"]: item for item in load_eval()}
    for row in read_jsonl(LEGACY_ITEMS):
        items.setdefault(row["key"], row)

    prev_ssa = {
        (row["system"], row["dataset"], row["lang"]): row.get("ssa_comet")
        for row in read_jsonl_glob(OUT / "scores", "*.jsonl")
        if "ssa_comet" in row
    }
    # Also keep any already-written CSV SSA values.
    csv_path = OUT / "scores.csv"
    if csv_path.is_file():
        with csv_path.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                key = (row["system"], row["dataset"], row["lang"])
                if key not in prev_ssa and row.get("ssa_comet"):
                    try:
                        prev_ssa[key] = float(row["ssa_comet"])
                    except ValueError:
                        pass

    out_rows = []
    for name, spec, condition in systems():
        preds = predictions_for(spec, condition)
        grouped: dict[tuple[str, str], list[tuple[dict, str]]] = defaultdict(list)
        for key, hyp in preds.items():
            item = items.get(key)
            if item is not None:
                grouped[(item["dataset"], item["lang"])].append((item, hyp))
        for (dataset, lang), pairs in sorted(grouped.items()):
            usable = [(item, hyp) for item, hyp in pairs if hyp.strip() and item["reference"].strip()]
            if not usable:
                continue
            label = GLOT_LABEL.get(lang) or LANGS.get(lang, {}).get("flores") or lang
            hyps = [hyp for _, hyp in usable]
            scores, preds_lang = score_glotlid(model, hyps, [label] * len(hyps))
            acc = sum(int(pred == label) for pred in preds_lang) / len(preds_lang)
            mean_p = sum(scores) / len(scores)
            row = {
                "system": name,
                "dataset": dataset,
                "lang": lang,
                "n": len(usable),
                "empty": len(pairs) - len(usable),
                "chrf++": round(corpus_chrf(usable), 2),
                "bleu": round(corpus_bleu(usable), 2),
                "glotlid_score": round(mean_p, 4),
                "glotlid_acc": round(acc, 4),
                "ssa_comet": prev_ssa.get((name, dataset, lang)),
                "glot_label": label,
            }
            out_rows.append(row)
            print(
                f"{name:16} {dataset:16} {lang} "
                f"bleu={row['bleu']:6.2f} chrf={row['chrf++']:6.2f} "
                f"glot={row['glotlid_score']:.3f} acc={row['glotlid_acc']:.3f}",
                flush=True,
            )

    write_jsonl(OUT / "bleu_glotlid.jsonl", out_rows)

    header = "system,dataset,lang,n,empty,chrf++,bleu,glotlid_score,glotlid_acc,ssa_comet\n"
    body = "".join(
        f"{r['system']},{r['dataset']},{r['lang']},{r['n']},{r['empty']},"
        f"{r['chrf++']},{r['bleu']},{r['glotlid_score']},{r['glotlid_acc']},"
        f"{r['ssa_comet'] if r['ssa_comet'] is not None else ''}\n"
        for r in out_rows
    )
    csv_path.write_text(header + body, encoding="utf-8")

    # Merge into summary.json if present.
    summary_path = OUT / "summary.json"
    if summary_path.is_file():
        report = json.loads(summary_path.read_text(encoding="utf-8"))
        report["bleu_glotlid"] = out_rows
        # Keep chrf list but enrich matching rows.
        by_key = {(r["system"], r["dataset"], r["lang"]): r for r in out_rows}
        for row in report.get("chrf", []):
            extra = by_key.get((row["system"], row["dataset"], row["lang"]))
            if extra:
                row["bleu"] = extra["bleu"]
                row["glotlid_score"] = extra["glotlid_score"]
                row["glotlid_acc"] = extra["glotlid_acc"]
        summary_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"wrote {len(out_rows)} rows -> {csv_path}", flush=True)


if __name__ == "__main__":
    main()
