from __future__ import annotations

import zlib
from collections import defaultdict

import torch

from common import CONDITIONS, OUT, append_jsonl, done_keys, predictions_for, shard_rows, write_jsonl
from data import load_eval, load_judge_choices, load_judge_items, load_memories, load_retrieval, load_rules, shots_for
from models import chat_prompt, clean_reply, clean_translation, embed_texts, generate_resilient, load_causal, load_embedder, resolve_model
from prompts import judge_user, memory_block, oracle_block, rule_user, translation_prompt


def parse_choice(text: str) -> str:
    token = ""
    body = clean_reply(text, 240)
    if body:
        token = body.split()[0].strip(".:)\"'`*").upper()
    if token.startswith("HUMAN"):
        return "HE"
    if token.startswith("MACHINE"):
        return "MT"
    return "unclear"


def run_judge(shard: int, nshards: int, limit: int) -> None:
    done = set(load_judge_choices())
    pending = [item for item in load_judge_items() if item["segment_id"] not in done]
    mine = shard_rows(pending, shard, nshards, limit)
    print(f"[judge {shard}/{nshards}] todo {len(mine)} of {len(pending)}", flush=True)
    if not mine:
        return
    model, tokenizer = load_causal(resolve_model("judge")[0])
    out = OUT / "judge" / f"shard{shard:02d}.jsonl"
    for start in range(0, len(mine), 8):
        batch = mine[start : start + 8]
        swapped = [bool(zlib.crc32(item["segment_id"].encode()) % 2) for item in batch]
        prompts = [chat_prompt(tokenizer, judge_user(item, flag)) for item, flag in zip(batch, swapped)]
        texts = generate_resilient(model, tokenizer, prompts, max_new=16)
        rows = []
        for item, flag, text in zip(batch, swapped, texts):
            rows.append(
                {
                    "segment_id": item["segment_id"],
                    "lang": item["lang"],
                    "native": item.get("native"),
                    "labeled": bool(item.get("labeled")),
                    "swapped": flag,
                    "choice": parse_choice(text),
                    "raw": clean_reply(text, 240),
                }
            )
        append_jsonl(out, rows)
        print(f"[judge {shard}] {min(start + 8, len(mine))}/{len(mine)} {rows[0]['choice']}", flush=True)


def run_rules(shard: int, nshards: int, limit: int) -> None:
    from data import lexical_spans

    done = set(load_rules())
    pending = [memory for memory in load_memories() if memory["segment_id"] not in done and lexical_spans(memory)]
    mine = shard_rows(pending, shard, nshards, limit)
    print(f"[rules {shard}/{nshards}] todo {len(mine)} of {len(pending)}", flush=True)
    if not mine:
        return
    model, tokenizer = load_causal(resolve_model("judge")[0])
    out = OUT / "rules" / f"shard{shard:02d}.jsonl"
    for start in range(0, len(mine), 4):
        batch = mine[start : start + 4]
        texts = generate_resilient(model, tokenizer, [chat_prompt(tokenizer, rule_user(memory)) for memory in batch], max_new=140)
        rows = [{"segment_id": memory["segment_id"], "lang": memory["lang"], "rule": clean_reply(text, 600)} for memory, text in zip(batch, texts)]
        append_jsonl(out, rows)
        print(f"[rules {shard}] {min(start + 4, len(mine))}/{len(mine)}", flush=True)


def top_hits(matrix: torch.Tensor, ids: list[str], query: torch.Tensor, ban: str, allow: set[str] | None, k: int = 16):
    if matrix.numel() == 0:
        return []
    scores = matrix @ query
    for index, segment_id in enumerate(ids):
        if segment_id == ban or (allow is not None and segment_id not in allow):
            scores[index] = -2.0
    take = min(k, int((scores > -1.5).sum().item()) or 0)
    if take == 0:
        return []
    values, indices = torch.topk(scores, k=take)
    hits = []
    for value, index in zip(values.tolist(), indices.tolist()):
        if value <= -1.5:
            continue
        hits.append({"segment_id": ids[index], "score": round(float(value), 4)})
    return hits


def run_retrieve() -> None:
    memories = load_memories()
    items = load_eval()
    choices = load_judge_choices()
    by_lang: dict[str, list[dict]] = defaultdict(list)
    for memory in memories:
        by_lang[memory["lang"]].append(memory)
    model, tokenizer = load_embedder()
    indexes = {}
    for lang, rows in by_lang.items():
        indexes[lang] = (embed_texts(model, tokenizer, [row["english"] for row in rows]), [row["segment_id"] for row in rows])
        print(f"[retrieve] indexed {lang} {len(rows)}", flush=True)
    judge_allow = {lang: {row["segment_id"] for row in rows if choices.get(row["segment_id"]) == "HE"} for lang, rows in by_lang.items()}
    queries: dict[str, list[dict]] = defaultdict(list)
    for item in items:
        queries[item["lang"]].append(item)
    out_rows = []
    for lang, lang_items in queries.items():
        matrix, ids = indexes.get(lang, (torch.empty(0, 0), []))
        vectors = embed_texts(model, tokenizer, [item["source"] for item in lang_items])
        allow = judge_allow.get(lang, set())
        for item, vector in zip(lang_items, vectors):
            ban = item.get("segment_id") or ""
            out_rows.append(
                {
                    "key": item["key"],
                    "lang": lang,
                    "hits": top_hits(matrix, ids, vector, ban, None),
                    "hits_judge": top_hits(matrix, ids, vector, ban, allow),
                }
            )
        print(f"[retrieve] queried {lang} {len(lang_items)}", flush=True)
    write_jsonl(OUT / "retrieval.jsonl", out_rows)
    print(f"[retrieve] wrote {len(out_rows)}", flush=True)


def prompt_for(item, condition, shots, block, tokenizer) -> str:
    prompt = translation_prompt(item, shots, block)
    if len(tokenizer(prompt, add_special_tokens=False).input_ids) > 1800:
        prompt = translation_prompt(item, shots[:1], block)
    return prompt


def run_generate(shard: int, nshards: int, model_name: str, limit: int) -> None:
    path, hub = resolve_model(model_name)
    items = load_eval()
    if limit:
        items = items[:limit]
    memories = {row["segment_id"]: row for row in load_memories()}
    retrieval = load_retrieval()
    rules = load_rules()
    shot_cache = {lang: shots_for(lang, 5) for lang in {item["lang"] for item in items}}
    done = {condition: done_keys(model_name, condition) for condition in CONDITIONS}
    todo = [(item, condition) for item in items for condition in CONDITIONS if item["key"] not in done[condition]]
    mine = [task for task in todo if zlib.crc32(f"{task[0]['key']}\t{task[1]}".encode()) % nshards == shard]
    print(f"[generate {model_name} {shard}/{nshards}] todo {len(mine)} model {hub}", flush=True)
    if not mine:
        return
    model, tokenizer = load_causal(path)
    for start in range(0, len(mine), 6):
        batch = mine[start : start + 6]
        prompts = []
        for item, condition in batch:
            record = retrieval.get(item["key"]) or {"hits": [], "hits_judge": []}
            hits = record["hits_judge"] if condition == "Dj" else record["hits"]
            block = memory_block(item, condition, hits, memories, rules)
            prompts.append(prompt_for(item, condition, shot_cache[item["lang"]], block, tokenizer))
        longest = max(len(item["source"].split()) for item, _ in batch)
        texts = generate_resilient(model, tokenizer, prompts, max_new=max(128, min(320, longest * 4)))
        by_condition: dict[str, list[dict]] = defaultdict(list)
        for (item, condition), text in zip(batch, texts):
            by_condition[condition].append({"key": item["key"], "prediction": clean_translation(text, item["lang_name"], item["source"])})
        for condition, rows in by_condition.items():
            append_jsonl(OUT / "preds" / model_name / f"{condition}.shard{shard:02d}.jsonl", rows)
        done_n = min(start + 6, len(mine))
        sample = by_condition[batch[0][1]][0]["prediction"][:80]
        if done_n <= 6 or done_n == len(mine) or done_n % 120 == 0:
            print(f"[generate {model_name} {shard}] {done_n}/{len(mine)} {sample}", flush=True)


def run_oracle(shard: int, nshards: int) -> None:
    items = [item for item in load_eval() if item.get("dataset") == "wiki"]
    done = done_keys("qwen", "Oracle")
    base = predictions_for(OUT / "preds" / "qwen", "A")
    shot_cache = {lang: shots_for(lang, 5) for lang in {item["lang"] for item in items}}
    todo, copied = [], []
    for item in items:
        if item["key"] in done or zlib.crc32(item["key"].encode()) % nshards != shard:
            continue
        if item.get("gold_spans"):
            todo.append(item)
        else:
            copied.append({"key": item["key"], "prediction": base.get(item["key"], "")})
    if copied:
        append_jsonl(OUT / "preds" / "qwen" / f"Oracle.shard{shard:02d}.jsonl", copied)
    print(f"[oracle {shard}/{nshards}] generate {len(todo)} copy {len(copied)}", flush=True)
    if not todo:
        return
    model, tokenizer = load_causal(resolve_model("qwen")[0])
    for start in range(0, len(todo), 6):
        batch = todo[start : start + 6]
        prompts = [prompt_for(item, "Oracle", shot_cache[item["lang"]], oracle_block(item), tokenizer) for item in batch]
        longest = max(len(item["source"].split()) for item in batch)
        texts = generate_resilient(model, tokenizer, prompts, max_new=max(128, min(320, longest * 4)))
        rows = [{"key": item["key"], "prediction": clean_translation(text, item["lang_name"], item["source"])} for item, text in zip(batch, texts)]
        append_jsonl(OUT / "preds" / "qwen" / f"Oracle.shard{shard:02d}.jsonl", rows)
        done_n = min(start + 6, len(todo))
        if done_n <= 6 or done_n == len(todo) or done_n % 60 == 0:
            print(f"[oracle {shard}] {done_n}/{len(todo)} {rows[0]['prediction'][:80]}", flush=True)
