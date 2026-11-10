from __future__ import annotations

import csv
import difflib
from collections import defaultdict

from common import (
    AFRIDOC,
    DATA,
    LANGS,
    LEGACY_PRED,
    OUT,
    WIKI,
    WIKI_FILES,
    WIKI_LANGS,
    WIKI_MEM,
    fold,
    read_jsonl,
    read_jsonl_glob,
    read_lines,
    shard_rows,
    write_jsonl,
)
from models import generate_nllb


def lexical_spans(memory: dict) -> list[dict]:
    kept = []
    for span in memory.get("spans") or []:
        draft = (span.get("draft") or "").strip()
        approved = (span.get("approved") or "").strip()
        if span.get("kind") != "lexical" or len(draft) < 2 or len(approved) < 2:
            continue
        if fold(draft) == fold(approved):
            continue
        kept.append({"draft": draft, "approved": approved, "kind": "lexical"})
    return kept


def diff_spans(machine: str, human: str, limit: int = 4) -> list[dict]:
    matcher = difflib.SequenceMatcher(a=(machine or "").split(), b=(human or "").split(), autojunk=False)
    spans = []
    left = (machine or "").split()
    right = (human or "").split()
    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        draft = " ".join(left[i1:i2]).strip()
        approved = " ".join(right[j1:j2]).strip()
        if not draft or not approved or len(draft.split()) > 6 or len(approved.split()) > 6:
            continue
        if fold(draft) == fold(approved):
            continue
        spans.append({"draft": draft, "approved": approved, "kind": "lexical", "n_annotators": 1})
        if len(spans) >= limit:
            break
    return spans


def side_text(row: dict, kind: str) -> str:
    if row["target1ID"] == kind:
        return row["target1Text"]
    if row["target2ID"] == kind:
        return row["target2Text"]
    raise ValueError(kind)


def majority(rows: list[dict]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        counts[row["winner_type"]] += 1
    label, votes = max(counts.items(), key=lambda item: item[1])
    return label if votes * 2 > len(rows) else "tie"


def flores_pair(split: str, lang: str) -> tuple[list[str], list[str]]:
    spec = LANGS[lang]
    english = read_lines(FLORES_SPLIT(split, "eng_Latn"))
    target = read_lines(FLORES_SPLIT(split, spec["flores"]))
    if len(english) != len(target):
        raise SystemExit(f"FLORES length mismatch {lang} {split}")
    return english, target


def FLORES_SPLIT(split: str, code: str):
    from common import FLORES

    return FLORES / split / f"{code}.{split}"


def shots_for(lang: str, n: int = 5) -> list[tuple[str, str]]:
    english, target = flores_pair("dev", lang)
    return list(zip(english[:n], target[:n]))


def load_memories() -> list[dict]:
    return read_jsonl(DATA / "memories_wiki.jsonl") + read_jsonl(DATA / "memories_amh.jsonl")


def load_eval() -> list[dict]:
    return read_jsonl(DATA / "eval_wiki_flores.jsonl") + read_jsonl(DATA / "eval_amh.jsonl")


def load_judge_items() -> list[dict]:
    return read_jsonl(DATA / "judge_wiki.jsonl") + read_jsonl(DATA / "judge_amh.jsonl")


def load_rules() -> dict[str, str]:
    rules = {}
    for row in read_jsonl_glob(OUT / "rules", "*.jsonl"):
        text = (row.get("rule") or "").strip()
        if text:
            rules[row["segment_id"]] = text
    return rules


def load_judge_choices() -> dict[str, str]:
    choices = {}
    for row in read_jsonl_glob(OUT / "judge", "*.jsonl"):
        choices[row["segment_id"]] = row.get("choice") or "unclear"
    return choices


def load_retrieval() -> dict[str, dict]:
    return {row["key"]: row for row in read_jsonl(OUT / "retrieval.jsonl")}


def prepare() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    memories = []
    for lang in WIKI_LANGS:
        for row in read_jsonl(WIKI_MEM / f"{lang}.jsonl"):
            row["source_kind"] = "wiki_postedit"
            memories.append(row)
    write_jsonl(DATA / "memories_wiki.jsonl", memories)

    eval_items = []
    for memory in memories:
        lang = memory["lang"]
        eval_items.append(
            {
                "key": f"wiki:{lang}:{memory['segment_id']}",
                "dataset": "wiki",
                "lang": lang,
                "lang_name": LANGS[lang]["name"],
                "source": memory["english"],
                "reference": memory["he"],
                "segment_id": memory["segment_id"],
                "gold_spans": lexical_spans(memory),
            }
        )
    for lang in LANGS:
        english, target = flores_pair("devtest", lang)
        for index, (source, reference) in enumerate(zip(english, target), start=1):
            eval_items.append(
                {
                    "key": f"flores:{lang}:{index}",
                    "dataset": "flores",
                    "lang": lang,
                    "lang_name": LANGS[lang]["name"],
                    "source": source,
                    "reference": reference,
                    "segment_id": "",
                    "gold_spans": [],
                }
            )
    write_jsonl(DATA / "eval_wiki_flores.jsonl", eval_items)

    judge_items = []
    for lang, name in WIKI_FILES.items():
        grouped: dict[str, list[dict]] = defaultdict(list)
        with (WIKI / name).open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                grouped[row["segmentID"]].append(row)
        for segment_id, rows in grouped.items():
            first = rows[0]
            judge_items.append(
                {
                    "segment_id": segment_id,
                    "lang": lang,
                    "lang_name": LANGS[lang]["name"],
                    "english": first["english_source"],
                    "mt": side_text(first, "mt-text"),
                    "he": side_text(first, "he-text"),
                    "native": majority(rows),
                    "labeled": True,
                }
            )
    write_jsonl(DATA / "judge_wiki.jsonl", judge_items)

    pending = []
    for role, split in (("memory", "train"), ("eval", "dev")):
        for domain in ("Health", "Tech"):
            with (AFRIDOC / domain / f"{split}.csv").open(newline="", encoding="utf-8") as handle:
                for index, row in enumerate(csv.DictReader(handle)):
                    english = (row.get("en") or "").strip()
                    human = (row.get("am") or "").strip()
                    if not english or not human:
                        continue
                    pending.append(
                        {
                            "segment_id": f"afridoc:{domain}:{split}:{index}",
                            "domain": domain,
                            "split": split,
                            "role": role,
                            "english": english,
                            "he": human,
                        }
                    )
    write_jsonl(DATA / "afridoc_rows.jsonl", pending)

    legacy = {row["key"]: row["prediction"] for row in read_jsonl(LEGACY_PRED / "qwen4b-5.jsonl")}
    wanted = {item["key"] for item in eval_items}
    seeded = [{"key": key, "prediction": text} for key, text in legacy.items() if key in wanted and text.strip()]
    write_jsonl(OUT / "preds" / "qwen" / "A.seed.jsonl", seeded)
    write_jsonl(
        OUT / "preds" / "ref" / "wiki_mt.jsonl",
        [{"key": f"wiki:yor:{row['segment_id']}", "prediction": row.get("mt") or ""} for row in memories if row["lang"] == "yor"],
    )
    print(
        f"prepare: memories {len(memories)} eval {len(eval_items)} "
        f"judge {len(judge_items)} afridoc {len(pending)} seeded {len(seeded)}",
        flush=True,
    )


def nllb_done() -> dict[str, str]:
    found = {}
    for row in read_jsonl_glob(OUT / "afridoc_mt", "*.jsonl"):
        segment_id = row.get("segment_id")
        mt = row.get("mt") or ""
        if segment_id and mt and segment_id not in found:
            found[segment_id] = mt
    return found


def run_nllb(shard: int, nshards: int, limit: int) -> None:
    rows = read_jsonl(DATA / "afridoc_rows.jsonl")
    done = set(nllb_done())
    pending = [row for row in rows if row["segment_id"] not in done]
    mine = shard_rows(pending, shard, nshards, limit)
    print(f"[nllb {shard}/{nshards}] todo {len(mine)} of {len(pending)}", flush=True)
    generate_nllb(mine, OUT / "afridoc_mt" / f"shard{shard:02d}.jsonl", str(shard))


def build_amharic() -> None:
    rows = read_jsonl(DATA / "afridoc_rows.jsonl")
    by_mt = nllb_done()
    missing = [row for row in rows if row["segment_id"] not in by_mt]
    if missing:
        print(f"[amh] filling {len(missing)} missing NLLB rows", flush=True)
        generate_nllb(missing, OUT / "afridoc_mt" / "gap.jsonl", "gap")
        by_mt = nllb_done()
    missing_ids = [row["segment_id"] for row in rows if row["segment_id"] not in by_mt]
    if missing_ids:
        raise SystemExit(f"NLLB still missing {len(missing_ids)} rows, for example {missing_ids[0]}")
    memories, eval_items, judge_items = [], [], []
    for row in rows:
        machine = by_mt[row["segment_id"]]
        spans = diff_spans(machine, row["he"])
        if row["role"] == "memory" and spans:
            memories.append(
                {
                    "segment_id": row["segment_id"],
                    "lang": "amh",
                    "english": row["english"],
                    "mt": machine,
                    "he": row["he"],
                    "spans": spans,
                    "n_lexical_spans": len(spans),
                    "source_kind": "afridoc_nllb_diff",
                    "domain": row["domain"],
                }
            )
        if row["role"] == "memory":
            judge_items.append(
                {
                    "segment_id": row["segment_id"],
                    "lang": "amh",
                    "lang_name": "Amharic",
                    "english": row["english"],
                    "mt": machine,
                    "he": row["he"],
                    "native": "HE",
                    "labeled": False,
                }
            )
        if row["role"] == "eval":
            eval_items.append(
                {
                    "key": row["segment_id"],
                    "dataset": "afridoc-health" if row["domain"] == "Health" else "afridoc-tech",
                    "lang": "amh",
                    "lang_name": "Amharic",
                    "source": row["english"],
                    "reference": row["he"],
                    "segment_id": row["segment_id"],
                    "gold_spans": [{"draft": span["draft"], "approved": span["approved"], "kind": "lexical"} for span in spans],
                }
            )
    write_jsonl(DATA / "memories_amh.jsonl", memories)
    write_jsonl(DATA / "eval_amh.jsonl", eval_items)
    write_jsonl(DATA / "judge_amh.jsonl", judge_items)
    write_jsonl(
        OUT / "preds" / "ref" / "nllb-amh.jsonl",
        [{"key": row["segment_id"], "prediction": by_mt[row["segment_id"]]} for row in rows if row["role"] == "eval"],
    )
    print(f"amharic: memories {len(memories)} eval {len(eval_items)} judge {len(judge_items)}", flush=True)
