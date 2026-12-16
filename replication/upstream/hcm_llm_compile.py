"""Stage 1a (GPU, Sharded): Offline Human-Grounded LLM Memory Compiler.
Supports compiling clean Bilingual Concept & Correction Units (BCUs) strictly grounded
in human annotations using:
  - qwen4b_self : Frozen Qwen3.5-4B-Base itself (few-shot base-LM self-compilation!)
  - qwen27b     : Qwen3.5-27B (offline LLM compiler, thinking disabled)
  - gemma31b    : Gemma-4-31B-it (offline LLM compiler, thinking disabled)

Every extracted (en_phrase, he_phrase) pair is deterministically substring-verified against
the human segment's (english, he_clean) text and tagged with parent segment_id so:
  1. Zero synthetic/hallucinated target translations ever enter memory.
  2. Wikipedia leave-one-out strictly excludes segment_id (zero leakage).
"""
from __future__ import annotations
import os
import argparse
import collections
import json
import math
import re
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from hcm_prep import HCM_DIR, LANG_META, MEM_DIR, STOPWORDS_EN, STOPWORDS_TGT, strip_wiki_citations, tok_en

_MODELS = Path(os.environ.get("MODELS_DIR", "/scratch/henok24/models"))
COMPILER_PATHS = {
    "qwen4b_self": _MODELS / "Qwen3.5-4B-Base",
    "qwen27b": _MODELS / "Qwen3.5-27B",
    "gemma31b": _MODELS / "Gemma-4-31B-it",
}

SYSTEM_PROMPT = (
    "You compile clean bilingual translation memory entries from human-verified translations "
    "(and optional raw MT drafts). Extract ONLY exact English words/phrases from EN paired with "
    "their exact corresponding target-language words/phrases from HUMAN.\n"
    "Prioritize:\n"
    "1. Human post-edit fixes where HUMAN corrected an error or awkward wording in MT_DRAFT.\n"
    "2. Reusable domain concepts, technical/medical/scientific terms, titles, and content phrases.\n"
    "Ignore punctuation edits, numbers, function words (the, of, in, is), and obvious typos.\n"
    "Label SCOPE as 'universal' if the translation holds generally, or 'contextual' if the English "
    "word is polysemous and this target phrase only applies in this specific domain/sense (e.g. "
    "'event' -> 'idije' only in sports competitions).\n"
    "Output strictly using:\n"
    "[SEG <id>]\n"
    "<exact English phrase> | <exact HUMAN target phrase> | <universal or contextual>"
)

# 4-shot prompt for frozen Base LM (qwen4b_self) so the base model itself compiles clean BCUs!
BASE_FEWSHOT_HEADER = """Extract exact bilingual glossary & post-edit correction pairs from each human-translated segment.
Format each line as: English phrase | Target phrase | universal/contextual

[SEG ex1]
LANG: Yoruba
EN: At the championship, she won the 400 metres event and broke the national record in clinical athletics.
MT_DRAFT: Ní ìdíje náà, ó gba iṣẹlẹ awọn mítà 400 ó sì fọ́ àkọsílẹ̀ orílẹ̀-èdè.
HUMAN: Ní ìdíje náà, ó borí nínú idije mítà 400 ó sì fọ́ àkọsílẹ̀ orílẹ̀-èdè nínú eré ìdárayá.
PAIRS:
championship | ìdíje | universal
won | borí | universal
event | idije | contextual
national record | àkọsílẹ̀ orílẹ̀-èdè | universal
athletics | eré ìdárayá | universal

[SEG ex2]
LANG: Swahili
EN: Researchers reported that early diagnosis of tuberculosis and malaria reduced mortality in rural hospitals.
HUMAN: Watafiti waliripoti kuwa utambuzi wa mapema wa kifua kikuu na malaria ulipunguza vifo katika hospitali za vijijini.
PAIRS:
Researchers | Watafiti | universal
early diagnosis | utambuzi wa mapema | universal
tuberculosis | kifua kikuu | universal
mortality | vifo | universal
rural hospitals | hospitali za vijijini | universal

[SEG ex3]
LANG: Amharic
EN: Patients with chronic kidney disease require regular blood pressure monitoring and clean drinking water.
HUMAN: ሥር የሰደደ የኩላሊት ሕመም ያለባቸው ታካሚዎች መደበኛ የደም ግፊት ክትትል እና ንጹህ የመጠጥ ውሃ ያስፈልጋቸዋል።
PAIRS:
chronic kidney disease | ሥር የሰደደ የኩላሊት ሕመም | universal
Patients | ታካሚዎች | universal
blood pressure monitoring | የደም ግፊት ክትትል | universal
clean drinking water | ንጹህ የመጠጥ ውሃ | universal
"""


def select_segments_for_compilation(amh_budget: int = 1200) -> list[dict]:
    """Select 100% of all 2,049 Wiki human post-edits + diverse high-coverage Amharic human segments."""
    out_cache = HCM_DIR / "compile_inputs.jsonl"
    if out_cache.exists():
        return [json.loads(line) for line in open(out_cache, encoding="utf-8")]

    wiki_rows = [json.loads(line) for line in open(MEM_DIR / "memories_wiki.jsonl", encoding="utf-8")]
    amh_rows = [json.loads(line) for line in open(MEM_DIR / "memories_amh.jsonl", encoding="utf-8")]

    selected: list[dict] = []
    for r in wiki_rows:
        selected.append({
            "segment_id": str(r["segment_id"]),
            "lang": r["lang"],
            "lang_name": LANG_META[r["lang"]]["name"],
            "domain": r.get("domain", "wiki"),
            "english": r["english"].strip(),
            "mt": r.get("mt", "").strip(),
            "he_clean": strip_wiki_citations(r["he"].strip()),
        })

    # Greedy vocabulary-coverage selection over Amharic train memories (600 Health + 600 Tech)
    by_dom = collections.defaultdict(list)
    word_df = collections.Counter()
    for r in amh_rows:
        by_dom[r.get("domain", "health")].append(r)
        for w in set(w.lower() for w in tok_en(r["english"]) if w.lower() not in STOPWORDS_EN and len(w) >= 4):
            word_df[w] += 1

    for dom, rows in sorted(by_dom.items()):
        quota = amh_budget // max(len(by_dom), 1)
        covered: set[str] = set()
        # Precompute content token sets per candidate (prefer 8..45 word clean sentences)
        cand_toks = []
        valid_rows = []
        for r in rows:
            ew = len(r["english"].split())
            if 6 <= ew <= 55:
                toks = {
                    w.lower()
                    for w in tok_en(r["english"])
                    if w.lower() not in STOPWORDS_EN and len(w) >= 4 and word_df[w.lower()] >= 2
                }
                if toks:
                    valid_rows.append(r)
                    cand_toks.append(toks)

        used = [False] * len(valid_rows)
        for _ in range(min(quota, len(valid_rows))):
            best_i = -1
            best_gain = -1.0
            for i, toks in enumerate(cand_toks):
                if used[i]:
                    continue
                new_toks = toks - covered
                gain = sum(math.log1p(word_df[t]) for t in new_toks)
                if gain > best_gain:
                    best_gain = gain
                    best_i = i
            if best_i < 0 or best_gain <= 0:
                break
            used[best_i] = True
            covered |= cand_toks[best_i]
            r = valid_rows[best_i]
            selected.append({
                "segment_id": str(r["segment_id"]),
                "lang": "amh",
                "lang_name": "Amharic",
                "domain": dom,
                "english": r["english"].strip(),
                "mt": "",
                "he_clean": strip_wiki_citations(r["he"].strip()),
            })

    with open(out_cache, "w", encoding="utf-8") as f:
        for s in selected:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(f"[compile] Cached {len(selected)} human segments for LLM compilation -> {out_cache}")
    return selected


def verify_and_ground_pair(
    en_cand: str,
    he_cand: str,
    scope_cand: str,
    seg: dict,
) -> dict | None:
    """Strictly verify en_cand in seg['english'] and he_cand in seg['he_clean']."""
    en_cand = en_cand.strip().strip("\"'`*_ ")
    he_cand = he_cand.strip().strip("\"'`*_ .,;:!?")
    if not en_cand or not he_cand:
        return None
    if len(en_cand) < 3 or len(en_cand.split()) > 6:
        return None
    if re.fullmatch(r"[\d\W_]+", en_cand) or re.fullmatch(r"[\d\W_]+", he_cand):
        return None

    en_low = en_cand.lower()
    if en_low in STOPWORDS_EN:
        return None
    en_toks = [w.lower() for w in re.findall(r"[A-Za-z0-9'-]+", en_cand)]
    if not en_toks or all(t in STOPWORDS_EN for t in en_toks):
        return None

    # Token-bounded match in English source
    pat_en = re.compile(r"(?<![A-Za-z0-9])" + re.escape(en_cand) + r"(?![A-Za-z0-9])", flags=re.IGNORECASE)
    m_en = pat_en.search(seg["english"])
    if not m_en:
        return None
    exact_en = m_en.group(0)

    # Substring match in Human target (exact or case-insensitive for Latin scripts)
    lang = seg["lang"]
    he_text = seg["he_clean"]
    if he_cand in he_text:
        exact_he = he_cand
    elif lang != "amh":
        m_he = re.search(re.escape(he_cand), he_text, flags=re.IGNORECASE)
        if not m_he:
            return None
        exact_he = m_he.group(0)
    else:
        return None

    tgt_stops = STOPWORDS_TGT.get(lang, set())
    if exact_he.lower() in tgt_stops:
        return None
    if len(exact_he) < (2 if lang == "amh" else 3):
        return None

    # Plausible word-count ratio check
    ew_n = len(exact_en.split())
    hw_n = len(exact_he.split())
    if hw_n > ew_n * 3 + 2:
        return None

    # Reject untranslated lowercase English copies
    if exact_en.lower() == exact_he.lower() and not exact_en[0].isupper():
        return None

    is_fix = bool(seg["mt"]) and (exact_he.lower() not in seg["mt"].lower())
    scope_clean = "contextual" if "context" in scope_cand.lower() or "domain" in scope_cand.lower() else "universal"
    return {
        "lang": lang,
        "segment_id": seg["segment_id"],
        "domain": seg["domain"],
        "en_lower": exact_en.lower(),
        "en_phrase": exact_en,
        "he_phrase": exact_he,
        "is_fix": is_fix,
        "scope": scope_clean,
    }


def build_chat_prompt(batch_segs: list[dict], tokenizer) -> str:
    blocks = []
    for idx, s in enumerate(batch_segs):
        lines = [
            f"[SEG {idx}]",
            f"LANG: {s['lang_name']}",
            f"EN: {s['english']}",
        ]
        if s["mt"]:
            lines.append(f"MT_DRAFT: {s['mt']}")
        lines.append(f"HUMAN: {s['he_clean']}")
        blocks.append("\n".join(lines))
    user_msg = (
        "Extract 5 to 8 high-value exact bilingual pairs per segment below. "
        "Output ONLY `[SEG k]` headers and `en | target | universal/contextual` lines.\n\n"
        + "\n\n".join(blocks)
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_msg},
    ]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


def build_base_prompt(seg: dict) -> str:
    lines = [
        BASE_FEWSHOT_HEADER.strip(),
        "",
        "[SEG target]",
        f"LANG: {seg['lang_name']}",
        f"EN: {seg['english']}",
    ]
    if seg["mt"]:
        lines.append(f"MT_DRAFT: {seg['mt']}")
    lines.append(f"HUMAN: {seg['he_clean']}")
    lines.append("PAIRS:")
    return "\n".join(lines) + "\n"


def parse_multi_output(text: str, batch_segs: list[dict]) -> list[dict]:
    verified = []
    cur_idx = 0 if len(batch_segs) == 1 else -1
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_hdr = re.match(r"^\[SEG\s+(\d+|target)\]", line, flags=re.IGNORECASE)
        if m_hdr:
            tok = m_hdr.group(1)
            cur_idx = 0 if tok.lower() == "target" else int(tok)
            continue
        if line.startswith("[SEG "):
            break
        if cur_idx < 0 or cur_idx >= len(batch_segs):
            continue
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        if len(parts) < 2:
            continue
        en_c, he_c = parts[0], parts[1]
        en_c = re.sub(r"^[-*•\d.)\s]+", "", en_c)
        scope_c = parts[2] if len(parts) >= 3 else "universal"
        item = verify_and_ground_pair(en_c, he_c, scope_c, batch_segs[cur_idx])
        if item is not None:
            verified.append(item)
    return verified


def aggregate_compiled_bcus(compiler: str) -> None:
    """Merge all shard outputs for `compiler` into a unified consensus BCU bank `bcu_{compiler}.jsonl`."""
    shard_files = sorted(HCM_DIR.glob(f"raw_bcu_{compiler}.shard_*.jsonl"))
    raw_items = []
    for sf in shard_files:
        for line in open(sf, encoding="utf-8"):
            if line.strip():
                raw_items.append(json.loads(line))

    grouped: dict[tuple[str, str, str], dict] = {}
    en_totals: collections.Counter = collections.Counter()
    for r in raw_items:
        key = (r["lang"], r["en_lower"], r["he_phrase"].lower() if r["lang"] != "amh" else r["he_phrase"])
        en_totals[(r["lang"], r["en_lower"])] += 1
        entry = grouped.get(key)
        if entry is None:
            entry = {
                "lang": r["lang"],
                "en_lower": r["en_lower"],
                "en_surfaces": collections.Counter(),
                "he_surfaces": collections.Counter(),
                "segment_ids": set(),
                "fix_count": 0,
                "contextual_votes": 0,
                "total_votes": 0,
            }
            grouped[key] = entry
        entry["en_surfaces"][r["en_phrase"]] += 1
        entry["he_surfaces"][r["he_phrase"]] += 1
        entry["segment_ids"].add(str(r["segment_id"]))
        entry["fix_count"] += int(bool(r.get("is_fix")))
        entry["contextual_votes"] += int(r.get("scope") == "contextual")
        entry["total_votes"] += 1

    merged = []
    for (lang, en_low, _), e in grouped.items():
        seg_count = len(e["segment_ids"])
        tot_for_en = max(en_totals[(lang, en_low)], 1)
        dominance = e["total_votes"] / tot_for_en
        # Entry is universal if LLM predominantly marked universal AND no strong competing sense
        is_universal = (e["contextual_votes"] / max(e["total_votes"], 1) < 0.5) and (dominance >= 0.65)
        conf = (1.0 + 0.45 * (e["fix_count"] > 0)) * (0.6 + 0.4 * dominance) * math.log1p(seg_count)
        merged.append({
            "lang": lang,
            "en_lower": en_low,
            "en_phrase": e["en_surfaces"].most_common(1)[0][0],
            "he_phrase": e["he_surfaces"].most_common(1)[0][0],
            "is_fix": e["fix_count"] > 0,
            "scope": "universal" if is_universal else "contextual",
            "universal": is_universal,
            "dominance": round(dominance, 4),
            "confidence": round(conf, 4),
            "segment_ids": sorted(e["segment_ids"]),
            "compiler": compiler,
        })

    merged.sort(key=lambda x: (x["lang"], -x["confidence"]))
    out_path = HCM_DIR / f"bcu_{compiler}.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for m in merged:
            f.write(json.dumps(m, ensure_ascii=False) + "\n")

    by_l = collections.Counter(m["lang"] for m in merged)
    fixes = sum(1 for m in merged if m["is_fix"])
    print(f"[merge:{compiler}] Wrote {len(merged)} verified BCUs ({fixes} explicit post-edit fixes) -> {out_path} | per-lang={dict(by_l)}")


@torch.inference_mode()
def run_shard(compiler: str, shard_idx: int, num_shards: int, batch_size: int, reverse_order: bool = False) -> None:
    segs = select_segments_for_compilation()
    my_segs = segs[shard_idx::num_shards]
    suffix = ".rev" if reverse_order else ""
    out_file = HCM_DIR / f"raw_bcu_{compiler}.shard_{shard_idx:02d}_of_{num_shards:02d}{suffix}.jsonl"
    print(f"[{compiler} shard {shard_idx}/{num_shards}{suffix}] {len(my_segs)} segments -> {out_file}", flush=True)

    model_path = COMPILER_PATHS[compiler]
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), padding_side="left")
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        device_map="cuda:0",
    ).eval()

    is_base = (compiler == "qwen4b_self")
    pack_k = 1 if is_base else 3
    max_new = 140 if is_base else 320

    # Stop tokens
    eos_ids = [tokenizer.eos_token_id]
    for tok_s in ["<|im_end|>", "<turn|>", "<end_of_turn>"]:
        tid = tokenizer.convert_tokens_to_ids(tok_s)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in eos_ids:
            eos_ids.append(tid)

    # Group my_segs into packs of `pack_k` sorted by length for minimal padding
    my_segs_sorted = sorted(my_segs, key=lambda s: len(s["english"]), reverse=reverse_order)
    # Resume support: skip segments already present in ANY shard file for this compiler!
    done_seg_ids: set[str] = set()
    for sf in HCM_DIR.glob(f"raw_bcu_{compiler}.shard_*.jsonl"):
        if sf.stat().st_size > 0:
            for line in open(sf, encoding="utf-8"):
                if line.strip():
                    try:
                        done_seg_ids.add(str(json.loads(line)["segment_id"]))
                    except Exception:
                        pass
    if done_seg_ids:
        rem_segs = [s for s in my_segs_sorted if s["segment_id"] not in done_seg_ids]
        print(f"[{compiler}] Resuming: {len(done_seg_ids)} segments already extracted, {len(rem_segs)} remaining!", flush=True)
    else:
        rem_segs = my_segs_sorted
    if reverse_order:
        # Take at most the upper 55% of remaining segments so forward & reverse workers meet cleanly!
        rem_segs = rem_segs[: max(1, int(len(rem_segs) * 0.55))]
    packs = [rem_segs[i : i + pack_k] for i in range(0, len(rem_segs), pack_k)]

    total_verified = 0
    mode = "a" if out_file.exists() and out_file.stat().st_size > 0 else "w"
    with open(out_file, mode, encoding="utf-8") as fout:
        for b_start in range(0, len(packs), batch_size):
            batch_packs = packs[b_start : b_start + batch_size]
            if is_base:
                prompts = [build_base_prompt(p[0]) for p in batch_packs]
            else:
                prompts = [build_chat_prompt(p, tokenizer) for p in batch_packs]

            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=2200,
            ).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=eos_ids,
                pad_token_id=tokenizer.pad_token_id,
            )
            for row_i, pack in enumerate(batch_packs):
                txt = tokenizer.decode(gen[row_i, in_len:], skip_special_tokens=True)
                if is_base:
                    # Stop at blank line / next [SEG
                    txt = txt.split("\n\n")[0]
                items = parse_multi_output(txt, pack)
                for it in items:
                    fout.write(json.dumps(it, ensure_ascii=False) + "\n")
                total_verified += len(items)
            fout.flush()
            if ((b_start // batch_size) + 1) % 5 == 0 or (b_start + batch_size) >= len(packs):
                print(
                    f"[{compiler} shard {shard_idx}/{num_shards}] "
                    f"packs {min(b_start + batch_size, len(packs))}/{len(packs)} | verified_bcus={total_verified}",
                    flush=True,
                )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--compiler", choices=["qwen4b_self", "qwen27b", "gemma31b"], required=True)
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--reverse_order", action="store_true")
    ap.add_argument("--merge_only", action="store_true")
    args = ap.parse_args()

    HCM_DIR.mkdir(parents=True, exist_ok=True)
    if args.merge_only:
        aggregate_compiled_bcus(args.compiler)
    else:
        run_shard(args.compiler, args.shard_idx, args.num_shards, args.batch_size, reverse_order=args.reverse_order)
        if args.num_shards == 1 and not args.reverse_order:
            aggregate_compiled_bcus(args.compiler)


if __name__ == "__main__":
    main()
