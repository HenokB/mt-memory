from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict

from common import WIKI, WIKI_FILES, WIKI_MEM, fold, write_jsonl


def side_text(row: dict, kind: str) -> str:
    if row["target1ID"] == kind:
        return row["target1Text"]
    if row["target2ID"] == kind:
        return row["target2Text"]
    raise ValueError(kind)


def span_pairs(row: dict) -> list[tuple[str, str]]:
    raw = (row.get("span_diff_texts") or "").strip()
    if "|vs|" not in raw:
        return []
    he_is_left = row["target1ID"] == "he-text"
    pairs = []
    for part in raw.split(";"):
        if "|vs|" not in part:
            continue
        left, right = (piece.strip() for piece in part.split("|vs|", 1))
        if not left and not right:
            continue
        human, machine = (left, right) if he_is_left else (right, left)
        pairs.append((machine, human))
    return pairs


def span_kind(machine: str, human: str) -> str:
    if machine and human and fold(machine) == fold(human):
        return "orthographic"
    if machine and not human:
        return "deletion"
    if human and not machine:
        return "insertion"
    return "lexical"


def majority_label(rows: list[dict]) -> tuple[str, int]:
    counts = Counter(row["winner_type"] for row in rows)
    label, votes = counts.most_common(1)[0]
    if votes * 2 > len(rows):
        return label, votes
    return "tie", votes


def build_language(lang: str, path) -> tuple[list[dict], dict]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            grouped[row["segmentID"]].append(row)
    memories = []
    winner_counts: Counter[str] = Counter()
    for segment_id, rows in grouped.items():
        label, votes = majority_label(rows)
        winner_counts[label] += 1
        if label != "HE":
            continue
        pair_voters: dict[tuple[str, str], set[str]] = defaultdict(set)
        for row in rows:
            for pair in span_pairs(row):
                pair_voters[pair].add(row["annotator"])
        spans = []
        for (machine, human), voters in pair_voters.items():
            if len(voters) < 2 and len(rows) >= 3:
                continue
            spans.append(
                {
                    "draft": machine,
                    "approved": human,
                    "kind": span_kind(machine, human),
                    "n_annotators": len(voters),
                }
            )
        spans.sort(key=lambda item: (-item["n_annotators"], item["draft"], item["approved"]))
        first = rows[0]
        memories.append(
            {
                "segment_id": segment_id,
                "lang": lang,
                "english": first["english_source"],
                "mt": side_text(first, "mt-text"),
                "he": side_text(first, "he-text"),
                "n_annotators": len(rows),
                "he_votes": votes,
                "spans": spans,
                "n_lexical_spans": sum(item["kind"] == "lexical" for item in spans),
            }
        )
    memories.sort(key=lambda item: item["segment_id"])
    summary = {
        "lang": lang,
        "file": path.name,
        "rows": sum(len(rows) for rows in grouped.values()),
        "segments": len(grouped),
        "majority": dict(winner_counts),
        "he_memories": len(memories),
        "he_with_lexical_span": sum(item["n_lexical_spans"] > 0 for item in memories),
    }
    return memories, summary


def build_wiki() -> None:
    WIKI_MEM.mkdir(parents=True, exist_ok=True)
    summaries = []
    for lang, name in WIKI_FILES.items():
        path = WIKI / name
        if not path.is_file():
            raise FileNotFoundError(path)
        memories, summary = build_language(lang, path)
        write_jsonl(WIKI_MEM / f"{lang}.jsonl", memories)
        summaries.append(summary)
        print(
            f"{lang}: segments {summary['segments']} "
            f"HE {summary['majority'].get('HE', 0)} "
            f"MT {summary['majority'].get('MT', 0)} "
            f"tie {summary['majority'].get('tie', 0)} "
            f"lexical {summary['he_with_lexical_span']}",
            flush=True,
        )
    report = {
        "source": "AfricaNLP 2026 Wiki pairwise post-edits",
        "languages": summaries,
    }
    (WIKI_MEM / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    yoruba = [json.loads(line) for line in (WIKI_MEM / "yor.jsonl").read_text(encoding="utf-8").splitlines()]
    example = next(item for item in yoruba if item["segment_id"] == "1643589/2")
    lexical = [span for span in example["spans"] if span["kind"] == "lexical"]
    if not any(span["approved"] == "idije" and "iṣẹlẹ" in span["draft"] for span in lexical):
        raise SystemExit("span direction check failed for 1643589/2")
    print(f"wrote {WIKI_MEM}", flush=True)
