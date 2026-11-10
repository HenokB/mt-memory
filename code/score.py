from __future__ import annotations

import json
import sys
from collections import defaultdict

import sacrebleu

from common import (
    COMET_CKPT,
    CONDITIONS,
    ENCODER,
    LEGACY_ITEMS,
    LEGACY_PRED,
    OUT,
    SCRIPTS,
    WIKI_LANGS,
    fold,
    offline,
    predictions_for,
    read_jsonl,
    read_jsonl_glob,
    write_jsonl,
)
from data import load_eval, load_memories, load_retrieval
from models import gemma_spec


def contains_span(hypothesis: str, span: str) -> bool:
    return bool(span) and fold(span) in fold(hypothesis)


def systems() -> list[tuple[str, object, str | None]]:
    found = []
    for name in ("qwen4b-0", "qwen4b-5", "afq08-0", "afq08-5", "tpsy08", "tpsy4b", "nllb13"):
        path = LEGACY_PRED / f"{name}.jsonl"
        if path.is_file():
            found.append((name, path, None))
    for name in ("wiki_mt", "nllb-amh"):
        path = OUT / "preds" / "ref" / f"{name}.jsonl"
        if path.is_file():
            found.append((name, path, None))
    for model in ("qwen", "gemma"):
        directory = OUT / "preds" / model
        for condition in (*CONDITIONS, "Oracle"):
            from common import condition_paths

            if condition_paths(directory, condition):
                found.append((f"{model}-{condition}", directory, condition))
    return found


def corpus_chrf(pairs: list[tuple[dict, str]]) -> float:
    metric = sacrebleu.metrics.CHRF(word_order=2)
    return float(metric.corpus_score([hyp for _, hyp in pairs], [[item["reference"] for item, _ in pairs]]).score)


def run_score(shard: int, nshards: int) -> None:
    offline()
    sys.path.insert(0, str(SCRIPTS))
    from eval_flores_metrics_multigpu import load_comet_offline

    items = {item["key"]: item for item in load_eval()}
    for row in read_jsonl(LEGACY_ITEMS):
        items.setdefault(row["key"], row)
    mine = [system for index, system in enumerate(systems()) if index % nshards == shard]
    print(f"[score {shard}/{nshards}] {[name for name, _, _ in mine]}", flush=True)
    if not mine:
        return
    comet = load_comet_offline(COMET_CKPT, ENCODER).cuda().eval()
    rows = []
    for name, spec, condition in mine:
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
            data = [{"src": item["source"], "mt": hyp, "ref": item["reference"]} for item, hyp in usable]
            output = comet.predict(data, batch_size=32, gpus=1, num_workers=0, progress_bar=False)
            row = {
                "system": name,
                "dataset": dataset,
                "lang": lang,
                "n": len(usable),
                "empty": len(pairs) - len(usable),
                "ssa_comet": round(float(output.system_score), 4),
                "chrf++": round(corpus_chrf(usable), 2),
            }
            rows.append(row)
            print(f"{name:16} {dataset:16} {lang} n={row['n']:4} ssa={row['ssa_comet']:.4f} chrf={row['chrf++']:.2f}", flush=True)
    write_jsonl(OUT / "scores" / f"shard{shard:02d}.jsonl", rows)


def summarize() -> None:
    by_key = {item["key"]: item for item in load_eval()}
    chrf_rows, span_rows = [], []
    for name, spec, condition in systems():
        grouped: dict[tuple[str, str], list[tuple[dict, str]]] = defaultdict(list)
        for key, hyp in predictions_for(spec, condition).items():
            item = by_key.get(key)
            if item is not None:
                grouped[(item["dataset"], item["lang"])].append((item, hyp))
        for (dataset, lang), pairs in sorted(grouped.items()):
            usable = [(item, hyp) for item, hyp in pairs if hyp.strip() and item["reference"].strip()]
            if not usable:
                continue
            chrf_rows.append(
                {
                    "system": name,
                    "dataset": dataset,
                    "lang": lang,
                    "n": len(usable),
                    "empty": len(pairs) - len(usable),
                    "chrf++": round(corpus_chrf(usable), 2),
                }
            )
            gold = [(item, hyp) for item, hyp in usable if item.get("gold_spans")]
            if not gold:
                continue
            span_total = span_hit = sent_hit = sent_draft = 0
            for item, hyp in gold:
                hits = [contains_span(hyp, span["approved"]) for span in item["gold_spans"]]
                drafts = [contains_span(hyp, span["draft"]) and not contains_span(hyp, span["approved"]) for span in item["gold_spans"]]
                span_total += len(item["gold_spans"])
                span_hit += sum(hits)
                sent_hit += int(any(hits))
                sent_draft += int(any(drafts))
            span_rows.append(
                {
                    "system": name,
                    "dataset": dataset,
                    "lang": lang,
                    "sentences": len(gold),
                    "approved_sentence_rate": round(sent_hit / len(gold), 4),
                    "draft_only_sentence_rate": round(sent_draft / len(gold), 4),
                    "approved_span_rate": round(span_hit / span_total, 4) if span_total else None,
                    "spans": span_total,
                }
            )
    ssa = {(row["system"], row["dataset"], row["lang"]): row["ssa_comet"] for row in read_jsonl_glob(OUT / "scores", "*.jsonl") if "ssa_comet" in row}
    for row in chrf_rows:
        row["ssa_comet"] = ssa.get((row["system"], row["dataset"], row["lang"]))
    write_jsonl(OUT / "chrf.jsonl", chrf_rows)
    write_jsonl(OUT / "spans.jsonl", span_rows)

    labeled = [row for row in read_jsonl_glob(OUT / "judge", "*.jsonl") if row.get("labeled")]
    judged = [row for row in labeled if row.get("native") in {"HE", "MT"} and row.get("choice") in {"HE", "MT"}]
    correct = [row for row in judged if row["choice"] == row["native"]]
    by_lang = {}
    for lang in WIKI_LANGS:
        lang_rows = [row for row in judged if row["lang"] == lang]
        lang_correct = [row for row in lang_rows if row["choice"] == row["native"]]
        by_lang[lang] = {"n": len(lang_rows), "accuracy": round(len(lang_correct) / len(lang_rows), 4) if lang_rows else None}
    choices = load_judge_choices()
    memories = load_memories()
    hub = gemma_spec()[1]
    report = {
        "conditions": {
            "A": "5-shot FLORES, no memory",
            "B": "3 retrieved corrected sentence pairs",
            "C": "glossary from those pairs",
            "D": "context-scoped rules from those pairs",
            "Dj": "D using memories the judge preferred",
            "Oracle": "gold spans of the sentence being translated",
            "gemma": hub,
        },
        "judge": {
            "labeled_non_tie": len(judged),
            "accuracy": round(len(correct) / len(judged), 4) if judged else None,
            "by_lang": by_lang,
        },
        "chrf": chrf_rows,
        "spans": span_rows,
    }
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    header = "system,dataset,lang,n,empty,chrf++,ssa_comet\n"
    body = "".join(
        f"{row['system']},{row['dataset']},{row['lang']},{row['n']},{row['empty']},{row['chrf++']},{row['ssa_comet'] if row['ssa_comet'] is not None else ''}\n"
        for row in chrf_rows
    )
    (OUT / "scores.csv").write_text(header + body, encoding="utf-8")
    print(f"summarize: {len(chrf_rows)} rows, judge accuracy {report['judge']['accuracy']}", flush=True)


def nearest_table() -> None:
    items = [item for item in load_eval() if item.get("dataset") == "wiki"]
    memories = {row["segment_id"]: row for row in load_memories()}
    retrieval = load_retrieval()
    preds = {name: predictions_for(OUT / "preds" / "qwen", name) for name in ("A", "B", "C", "D")}
    order = ("hau", "ibo", "swa", "yor", "zul")
    print(f"{'lang':6} {'system':8} {'n':5} {'chrf++':7}")
    for lang in order:
        group = [item for item in items if item["lang"] == lang]
        columns = {
            "A": lambda item: preds["A"].get(item["key"], ""),
            "B": lambda item: preds["B"].get(item["key"], ""),
            "C": lambda item: preds["C"].get(item["key"], ""),
            "D": lambda item: preds["D"].get(item["key"], ""),
            "nearest": lambda item: (memories.get(((retrieval.get(item["key"]) or {}).get("hits") or [{}])[0].get("segment_id")) or {}).get("he", ""),
        }
        for name, getter in columns.items():
            pairs = []
            for item in group:
                hyp = (getter(item) or "").strip()
                if hyp and item["reference"].strip():
                    pairs.append((item, hyp))
            if pairs:
                print(f"{lang:6} {name:8} {len(pairs):5} {corpus_chrf(pairs):7.2f}")
