from __future__ import annotations

import importlib.metadata as metadata
import json
import sys

from common import COMET_CKPT, ENCODER, FLORES, LEGACY_ITEMS, LEGACY_PRED, MODELS, ROOT, SCRIPTS, read_lines

LANGS = {
    "yor": {"name": "Yoruba", "flores": "yor_Latn", "nllb": "yor_Latn"},
    "amh": {"name": "Amharic", "flores": "amh_Ethi", "nllb": "amh_Ethi"},
}
GROUPS = {
    "qwen4b": {"path": MODELS / "Qwen3.5-4B-Base", "kind": "prompt", "systems": [("qwen4b-0", 0), ("qwen4b-5", 5)], "batch_size": 8},
    "afq08": {"path": MODELS / "AfriqueQwen3.5-0.8B-50Langs", "kind": "prompt", "systems": [("afq08-0", 0), ("afq08-5", 5)], "batch_size": 16},
    "tpsy4": {"path": MODELS / "TranslatePsy-AfriSLM-4B", "kind": "translatepsy", "systems": [("tpsy4b", 0)], "batch_size": 8},
    "tpsy08": {"path": MODELS / "TranslatePsy-AfriSLM-0.8B", "kind": "translatepsy", "systems": [("tpsy08", 0)], "batch_size": 16},
    "nllb": {"path": MODELS / "nllb-200-1.3B", "kind": "nllb", "systems": [("nllb13", 0)], "batch_size": 16},
}


def prepare() -> None:
    items = []
    for lang, spec in LANGS.items():
        sources = read_lines(FLORES / "devtest" / "eng_Latn.devtest")
        refs = read_lines(FLORES / "devtest" / f"{spec['flores']}.devtest")
        if len(sources) != len(refs):
            raise SystemExit(f"FLORES length mismatch for {lang}")
        for index, (source, reference) in enumerate(zip(sources, refs), start=1):
            items.append({"key": f"flores:{lang}:{index}", "dataset": "flores", "lang": lang, "lang_name": spec["name"], "source": source, "reference": reference})
    n_wiki = 0
    for line in (ROOT / "data" / "corrections" / "yor.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        source = (row.get("english") or "").strip()
        reference = (row.get("he") or "").strip()
        if not source or not reference:
            continue
        items.append({"key": f"wiki:yor:{row['segment_id']}", "dataset": "wiki", "lang": "yor", "lang_name": "Yoruba", "source": source, "reference": reference, "wiki_mt": row.get("mt") or ""})
        n_wiki += 1
    LEGACY_ITEMS.parent.mkdir(parents=True, exist_ok=True)
    with LEGACY_ITEMS.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(items)} items ({len(items) - n_wiki} flores, {n_wiki} wiki)", flush=True)


def load_items(limit: int) -> list[dict]:
    items = [json.loads(line) for line in LEGACY_ITEMS.read_text(encoding="utf-8").splitlines() if line.strip()]
    return items[:limit] if limit else items


def shots_for(lang: str, n: int) -> list[tuple[str, str]]:
    if n <= 0:
        return []
    spec = LANGS[lang]
    english = read_lines(FLORES / "dev" / "eng_Latn.dev")
    target = read_lines(FLORES / "dev" / f"{spec['flores']}.dev")
    return list(zip(english[:n], target[:n]))


def done_keys(path) -> set[str]:
    if not path.is_file():
        return set()
    keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            try:
                keys.add(json.loads(line)["key"])
            except json.JSONDecodeError:
                continue
    return keys


def append_preds(path, keys: list[str], hyps: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for key, hyp in zip(keys, hyps):
            handle.write(json.dumps({"key": key, "prediction": hyp}, ensure_ascii=False) + "\n")
        handle.flush()


def load_causal(path):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    try:
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, local_files_only=True)
    except Exception as exc:
        print(f"causal load failed ({type(exc).__name__}: {exc})", flush=True)
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, local_files_only=True)
    model.eval()
    return model, tokenizer


def translation_from_decode(text: str, lang_name: str, source: str) -> str:
    sys.path.insert(0, str(SCRIPTS))
    from eval_flores_5shot import postprocess_translation

    body = text
    for junk in ("<|endoftext|>", "<|im_end|>", "<|im_start|>"):
        body = body.replace(junk, "\n")
    if "</think>" in body:
        body = body.split("</think>", 1)[-1]
    elif "<think>" in body:
        before, after = body.split("<think>", 1)
        body = before if before.strip() else after
    cleaned = postprocess_translation(body, lang_name, source)
    if cleaned.strip():
        return cleaned
    return " ".join(body.split())[:500]


def generate_causal(model, tokenizer, prompts, sources, lang_name: str) -> list[str]:
    import torch

    encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
    encoded = {key: value.to(model.device) for key, value in encoded.items()}
    input_length = encoded["input_ids"].shape[1]
    max_new = max(128, min(320, max(len(source.split()) for source in sources) * 4))
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=max_new,
            do_sample=False,
            repetition_penalty=1.12,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    hyps = []
    for index, source in enumerate(sources):
        text = tokenizer.decode(generated[index, input_length:], skip_special_tokens=False)
        hyps.append(translation_from_decode(text, lang_name, source))
    return hyps


def run_prompt(group: dict, items: list[dict]) -> None:
    sys.path.insert(0, str(SCRIPTS))
    from eval_flores_5shot import build_prompt

    model, tokenizer = load_causal(group["path"])
    shot_cache = {lang: {0: [], 5: shots_for(lang, 5)} for lang in LANGS}
    for system, n_shots in group["systems"]:
        out = LEGACY_PRED / f"{system}.jsonl"
        todo = [item for item in items if item["key"] not in done_keys(out)]
        print(f"[{system}] todo {len(todo)}", flush=True)
        batch_size = group["batch_size"]
        for start in range(0, len(todo), batch_size):
            batch = todo[start : start + batch_size]
            prompts = [build_prompt(item["lang_name"], shot_cache[item["lang"]][n_shots], item["source"]) for item in batch]
            hyps, cursor = [], 0
            while cursor < len(batch):
                lang_name = batch[cursor]["lang_name"]
                end = cursor + 1
                while end < len(batch) and batch[end]["lang_name"] == lang_name:
                    end += 1
                hyps.extend(generate_causal(model, tokenizer, prompts[cursor:end], [item["source"] for item in batch[cursor:end]], lang_name))
                cursor = end
            append_preds(out, [item["key"] for item in batch], hyps)
            done = min(start + batch_size, len(todo))
            if done == batch_size or done == len(todo) or done % (batch_size * 20) == 0:
                print(f"[{system}] {done}/{len(todo)} {hyps[0][:120]}", flush=True)


def run_translatepsy(group: dict, items: list[dict]) -> None:
    import torch

    sys.path.insert(0, str(SCRIPTS))
    from eval_en_am_qwen_common import format_translatepsy_prompt, postprocess_translation_minimal

    model, tokenizer = load_causal(group["path"])
    system = group["systems"][0][0]
    out = LEGACY_PRED / f"{system}.jsonl"
    todo = [item for item in items if item["key"] not in done_keys(out)]
    print(f"[{system}] todo {len(todo)}", flush=True)
    batch_size = group["batch_size"]
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        prompts = [format_translatepsy_prompt(tokenizer, item["source"], source_lang="English", target_lang=item["lang_name"]) for item in batch]
        encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        input_length = encoded["input_ids"].shape[1]
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                max_new_tokens=384,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        hyps = []
        for index, item in enumerate(batch):
            text = tokenizer.decode(generated[index, input_length:], skip_special_tokens=True)
            hyps.append(postprocess_translation_minimal(text, target_lang=item["lang_name"]))
        append_preds(out, [item["key"] for item in batch], hyps)
        done = min(start + batch_size, len(todo))
        if done == batch_size or done == len(todo) or done % (batch_size * 20) == 0:
            print(f"[{system}] {done}/{len(todo)} {hyps[0][:120]}", flush=True)


def run_nllb(group: dict, items: list[dict]) -> None:
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(group["path"], local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(group["path"], dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    system = group["systems"][0][0]
    out = LEGACY_PRED / f"{system}.jsonl"
    todo = [item for item in items if item["key"] not in done_keys(out)]
    print(f"[{system}] todo {len(todo)}", flush=True)
    by_lang: dict[str, list[dict]] = {}
    for item in todo:
        by_lang.setdefault(item["lang"], []).append(item)
    batch_size = group["batch_size"]
    for lang, rows in by_lang.items():
        forced = tokenizer.convert_tokens_to_ids(LANGS[lang]["nllb"])
        tokenizer.src_lang = "eng_Latn"
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            encoded = tokenizer([item["source"] for item in batch], return_tensors="pt", padding=True, truncation=True, max_length=512)
            encoded = {key: value.to(model.device) for key, value in encoded.items()}
            with torch.inference_mode():
                generated = model.generate(**encoded, forced_bos_token_id=forced, max_new_tokens=384, num_beams=4)
            hyps = [text.strip() for text in tokenizer.batch_decode(generated, skip_special_tokens=True)]
            append_preds(out, [item["key"] for item in batch], hyps)
            print(f"[{system}] {lang} {min(start + batch_size, len(rows))}/{len(rows)}", flush=True)


def generate(group_name: str, limit: int) -> None:
    if not LEGACY_ITEMS.is_file():
        prepare()
    group = GROUPS[group_name]
    if not group["path"].is_dir():
        raise SystemExit(f"missing model: {group['path']}")
    items = load_items(limit)
    kind = group["kind"]
    if kind == "prompt":
        run_prompt(group, items)
    elif kind == "translatepsy":
        run_translatepsy(group, items)
    elif kind == "nllb":
        run_nllb(group, items)
    else:
        raise SystemExit(kind)


def score() -> None:
    import sacrebleu

    original = metadata.version

    def version(name: str) -> str:
        if name.replace("_", "-") == "huggingface-hub":
            return "1.9.0"
        return original(name)

    metadata.version = version
    sys.path.insert(0, str(SCRIPTS))
    from eval_flores_metrics_multigpu import load_comet_offline

    items = load_items(0)
    by_key = {item["key"]: item for item in items}
    comet = load_comet_offline(COMET_CKPT, ENCODER).cuda().eval()
    metric = sacrebleu.metrics.CHRF(word_order=2)
    rows = []

    def score_pairs(system: str, pairs: list[tuple[dict, str]]) -> None:
        grouped: dict[tuple[str, str], list] = {}
        for item, hyp in pairs:
            grouped.setdefault((item["dataset"], item["lang"]), []).append((item, hyp))
        for (dataset, lang), group_pairs in sorted(grouped.items()):
            usable = [(item, hyp) for item, hyp in group_pairs if hyp.strip() and item["reference"].strip()]
            data = [{"src": item["source"], "mt": hyp, "ref": item["reference"]} for item, hyp in usable]
            output = comet.predict(data, batch_size=32, gpus=1, num_workers=0, progress_bar=False)
            chrf = metric.corpus_score([hyp for _, hyp in usable], [[item["reference"] for item, _ in usable]]).score
            row = {"system": system, "dataset": dataset, "lang": lang, "n": len(usable), "empty": len(group_pairs) - len(usable), "ssa_comet": round(float(output.system_score), 4), "chrf++": round(float(chrf), 2)}
            rows.append(row)
            print(f"{system:10} {dataset:6} {lang:3} n={row['n']:4} ssa={row['ssa_comet']:.4f} chrf={row['chrf++']:.2f}", flush=True)

    for system in [name for group in GROUPS.values() for name, _ in group["systems"]]:
        path = LEGACY_PRED / f"{system}.jsonl"
        if not path.is_file():
            print(f"missing predictions: {path}", flush=True)
            continue
        preds = {}
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                preds[row["key"]] = row.get("prediction") or ""
        score_pairs(system, [(by_key[key], hyp) for key, hyp in preds.items() if key in by_key])
    score_pairs("wiki_mt", [(item, item.get("wiki_mt") or "") for item in items if item["dataset"] == "wiki"])
    out = ROOT / "outputs" / "prompt_vs_mt" / "summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)
