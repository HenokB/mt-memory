"""Stage 2 & 3 (GPU, Sharded): Hierarchical Compiled Memory (HCM) Generator + Probe.

Supports frozen base and instruct translators:
  - qwen4b_base, afriqwen4b_base, qwen08b_base, gemma31b_base
  - qwen4b_it, afriqwen4b_it, afriqwen4b_it_v2, gemma12b_it
and clean modular conditions for full ablations and benchmark runs:
  - V1_A          : Legacy V1 decoding (with repetition_penalty=1.12, no_repeat_ngram_size=3)
  - A_clean       : Legacy 5-shot FLORES-dev baseline (kept for paper continuity)
  - A_flores8 / A_8shot : DEFAULT fair no-memory baseline = 5 static FLORES-dev shots
                          + top-3 hybrid-retrieved FLORES-dev neighbors (8-shot; not post-edits)
  - B_ungated     : 5-shot + top-3 hybrid sentences WITHOUT similarity gating (OOD failure ablation!)
  - B_gated       : 5-shot + Similarity-Gated Hybrid Sentence Memory (S-Mem)
  - C_terms_<cmp> : 5-shot + Sense-Gated BCU Terms ONLY (C-Mem)
  - HCM_<cmp>     : Full HCM (5-shot + Gated S-Mem + Sense-Gated C-Mem)
  - HCM_nogate_<cmp> : Full HCM WITHOUT sense/sentence gating
  - HCM_edit_<cmp>   : Two-pass frozen-model self-refinement on top of HCM_<cmp>

where <cmp> in {stat, qwen4b_self, qwen27b, gemma31b, ensemble}.

Default comparison protocol going forward: report vs A_flores8 (8-shot), not A_clean.
"""
from __future__ import annotations
import os
import argparse
import collections
import json
import math
import re
from pathlib import Path

import numpy as np
import sacrebleu
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList

from hcm_prep import HCM_DIR, LANG_META, MEM_DIR


class BatchNewlineStopper(StoppingCriteria):
    """Stop generation as soon as every sequence in the batch has emitted a token containing '\\n'."""

    def __init__(self, prompt_len: int, nl_token_ids: torch.Tensor):
        self.prompt_len = prompt_len
        self.nl_token_ids = nl_token_ids
        self.done: torch.Tensor | None = None

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> bool:
        if input_ids.shape[1] <= self.prompt_len:
            return False
        last_tok = input_ids[:, -1]
        hit = torch.isin(last_tok, self.nl_token_ids)
        if self.done is None:
            self.done = hit
        else:
            self.done = self.done | hit
        return bool(self.done.all())


class PromptSafeAntiStutterProcessor(LogitsProcessor):
    """Apply mild repetition control STRICTLY to newly generated tokens `input_ids[:, prompt_len:]`,
    NEVER penalizing or banning tokens/n-grams that appear in the prompt or retrieved memory!
    """

    def __init__(self, prompt_len: int, penalty: float = 1.06, gen_ngram_size: int = 5):
        self.prompt_len = prompt_len
        self.penalty = penalty
        self.gen_ngram_size = gen_ngram_size

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        gen_ids = input_ids[:, self.prompt_len :]
        gen_len = gen_ids.shape[1]
        if gen_len == 0:
            return scores

        # 1. Mild repetition penalty ONLY over already-generated tokens (never prompt/memory!)
        if self.penalty > 1.0:
            gathered = torch.gather(scores, 1, gen_ids)
            penalized = torch.where(gathered < 0, gathered * self.penalty, gathered / self.penalty)
            scores = scores.scatter(1, gen_ids, penalized)

        # 2. Block 3x immediate single-token stutter (e.g. "babban babban babban")
        if gen_len >= 2:
            same_prev2 = gen_ids[:, -1] == gen_ids[:, -2]
            if same_prev2.any():
                rows = torch.nonzero(same_prev2, as_tuple=False).squeeze(-1)
                scores[rows, gen_ids[rows, -1]] = -float("inf")

        # 3. Block 5-gram loops strictly inside generated output (never touching prompt/memory!)
        if self.gen_ngram_size > 0 and gen_len >= self.gen_ngram_size:
            n = self.gen_ngram_size
            prefix = gen_ids[:, gen_len + 1 - n :]
            windows = gen_ids.unfold(dimension=1, size=n, step=1)
            matches = (windows[..., :-1] == prefix.unsqueeze(1)).all(dim=-1)
            vocab_size = scores.shape[-1]
            banned = scores.new_zeros((scores.shape[0], vocab_size + 1), dtype=torch.bool)
            banned.scatter_(1, torch.where(matches, windows[..., -1], vocab_size), True)
            scores = scores.masked_fill(banned[:, :vocab_size], -float("inf"))

        return scores

MODELS_DIR = Path(os.environ.get("MODELS_DIR", "/scratch/henok24/models"))
TRANSLATOR_PATHS = {
    "qwen4b_base": MODELS_DIR / "Qwen3.5-4B-Base",
    "afriqwen4b_base": MODELS_DIR / "AfriqueQwen3.5-4B-50Langs",
    "qwen08b_base": MODELS_DIR / "Qwen3.5-0.8B-Base",
    "gemma31b_base": MODELS_DIR / "Gemma-4-31B",
    # Instruct / chat models (same HCM memory banks; prompt wrapped via chat template)
    "qwen4b_it": MODELS_DIR / "Qwen3.5-4B",
    "afriqwen4b_it": MODELS_DIR / "AfriqueQwen3.5-4B-50Langs-Instruct-v1",
    "afriqwen4b_it_v2": MODELS_DIR / "AfriqueQwen3.5-4B-Instruct-v2",
    "gemma12b_it": MODELS_DIR / "Gemma-4-12B-it",
}

# Instruct/chat translators: wrap the same few-shot + memory body with apply_chat_template.
INSTRUCT_TRANSLATORS = {"qwen4b_it", "afriqwen4b_it", "afriqwen4b_it_v2", "gemma12b_it"}

# Preferred no-memory baseline for new runs (fair 8-shot matched to sentence-memory length).
DEFAULT_NO_MEMORY = "A_flores8"
DEFAULT_IT_CONDITIONS = ("A_flores8", "C_terms_gemma31b", "HCM_ensemble")

OUT_ROOT = Path(__file__).resolve().parents[1] / "outputs" / "hcm"


class HCMMemoryIndex:
    """Fast in-memory index over Sentence Units, Precomputed Retrieval Candidates,
    Symmetric Context-Sense Embeddings, and Human-Verified BCUs.
    """

    def __init__(self, compiler: str | None = None):
        self.shots = json.load(open(HCM_DIR / "shots_5.json", encoding="utf-8"))

        # Load sentence units
        self.units_by_id: dict[str, dict] = {}
        self.seg_to_unit_idxs: dict[str, list[int]] = collections.defaultdict(list)
        raw_units = [json.loads(line) for line in open(HCM_DIR / "sentence_units.jsonl", encoding="utf-8")]
        for idx, u in enumerate(raw_units):
            self.units_by_id[u["unit_id"]] = u
            self.seg_to_unit_idxs[u["parent_segment_id"]].append(idx)

        # Load precomputed hybrid candidates per eval key
        self.cands_by_key: dict[str, list[dict]] = {}
        for line in open(HCM_DIR / "sentence_candidates.jsonl", encoding="utf-8"):
            row = json.loads(line)
            self.cands_by_key[row["key"]] = row["candidates"]

        # FLORES-dev retrieval pool (fair 8-shot no-memory baseline; not post-edits)
        self.flores_units_by_id: dict[str, dict] = {}
        flores_units_path = HCM_DIR / "flores_dev_units.jsonl"
        if flores_units_path.exists():
            for u in (json.loads(line) for line in open(flores_units_path, encoding="utf-8")):
                self.flores_units_by_id[u["unit_id"]] = u
        self.flores_cands_by_key: dict[str, list[dict]] = {}
        flores_cands_path = HCM_DIR / "flores_sentence_candidates.jsonl"
        if flores_cands_path.exists():
            for line in open(flores_cands_path, encoding="utf-8"):
                row = json.loads(line)
                self.flores_cands_by_key[row["key"]] = row["candidates"]

        # Load symmetric embeddings for O(1) context-sense gating
        self.unit_emb = np.load(HCM_DIR / "unit_emb.npy").astype(np.float32)
        uniq_srcs = json.loads((HCM_DIR / "query_uniq_sources.json").read_text(encoding="utf-8"))
        self.src_to_qidx = {s: i for i, s in enumerate(uniq_srcs)}
        self.query_plain_emb = np.load(HCM_DIR / "query_plain_emb.npy").astype(np.float32)

        # Load BCU phrase/correction index if requested
        self.compiler = compiler
        self.bcus_by_lang: dict[str, list[dict]] = collections.defaultdict(list)
        self.first_word_index: dict[tuple[str, str], list[int]] = collections.defaultdict(list)
        if compiler:
            entries = self._load_bcus(compiler)
            for e in entries:
                lang = e["lang"]
                idx = len(self.bcus_by_lang[lang])
                self.bcus_by_lang[lang].append(e)
                first_tok = re.findall(r"[a-z0-9]+", e["en_lower"])
                if first_tok:
                    self.first_word_index[(lang, first_tok[0])].append(idx)

    def _load_bcus(self, compiler: str) -> list[dict]:
        if compiler == "ensemble":
            # Merge available LLM compilers + high-consensus stat entries
            sources = []
            for name in ["gemma31b", "qwen27b", "qwen4b_self", "stat"]:
                p = HCM_DIR / f"bcu_{name}.jsonl"
                if p.exists():
                    weight = {"gemma31b": 1.25, "qwen27b": 1.20, "qwen4b_self": 1.0, "stat": 0.75}[name]
                    for line in open(p, encoding="utf-8"):
                        r = json.loads(line)
                        r["_w"] = weight
                        sources.append(r)
            merged: dict[tuple[str, str, str], dict] = {}
            en_tot: collections.Counter = collections.Counter()
            for r in sources:
                k = (r["lang"], r["en_lower"], r["he_phrase"].lower() if r["lang"] != "amh" else r["he_phrase"])
                en_tot[(r["lang"], r["en_lower"])] += r["_w"]
                m = merged.get(k)
                if m is None:
                    m = {
                        "lang": r["lang"],
                        "en_lower": r["en_lower"],
                        "en_phrase": r["en_phrase"],
                        "he_phrase": r["he_phrase"],
                        "is_fix": bool(r.get("is_fix")),
                        "universal_w": 0.0,
                        "total_w": 0.0,
                        "conf_sum": 0.0,
                        "segment_ids": set(),
                    }
                    merged[k] = m
                m["is_fix"] = m["is_fix"] or bool(r.get("is_fix"))
                m["universal_w"] += r["_w"] * (1.0 if r.get("universal", True) else 0.0)
                m["total_w"] += r["_w"]
                m["conf_sum"] += r["_w"] * float(r.get("confidence", 1.0))
                m["segment_ids"].update(str(s) for s in r.get("segment_ids", []))
            out = []
            for (lang, en_low, _), m in merged.items():
                dom = m["total_w"] / max(en_tot[(lang, en_low)], 1e-6)
                univ = (m["universal_w"] / max(m["total_w"], 1e-6) >= 0.5) and (dom >= 0.60)
                out.append({
                    "lang": lang,
                    "en_lower": en_low,
                    "en_phrase": m["en_phrase"],
                    "he_phrase": m["he_phrase"],
                    "is_fix": m["is_fix"],
                    "scope": "universal" if univ else "contextual",
                    "universal": univ,
                    "dominance": round(dom, 4),
                    "confidence": round(m["conf_sum"], 4),
                    "segment_ids": sorted(m["segment_ids"]),
                })
            return out

        p = HCM_DIR / f"bcu_{compiler}.jsonl"
        rows = [json.loads(line) for line in open(p, encoding="utf-8")]
        # Supplement LLM-compiled BCUs with ultra-high-precision multi-segment stat phrases (>=3 segs, conf>=1.2)
        if compiler != "stat":
            seen_en = {(r["lang"], r["en_lower"]) for r in rows}
            stat_p = HCM_DIR / "bcu_stat.jsonl"
            if stat_p.exists():
                for line in open(stat_p, encoding="utf-8"):
                    sr = json.loads(line)
                    if len(sr["segment_ids"]) >= 3 and sr["confidence"] >= 1.15:
                        if (sr["lang"], sr["en_lower"]) not in seen_en:
                            rows.append(sr)
        return rows

    def query_sense_sim(self, q_vec: np.ndarray | None, source_text: str, seg_ids: list[str]) -> float:
        if not seg_ids:
            return 0.45
        u_idxs: list[int] = []
        for s in seg_ids[:16]:
            u_idxs.extend(self.seg_to_unit_idxs.get(s, []))
        if not u_idxs:
            return 0.40
        if q_vec is not None:
            sims = self.unit_emb[u_idxs] @ q_vec
            return float(sims.max())
        # Fallback lexical context overlap for ad-hoc probe sentences not in precomputed eval set
        q_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", source_text)} - {"the", "and", "for", "with", "that", "from", "this"}
        if not q_words:
            return 0.40
        best_lex = 0.25
        for uid_dict in self.units_by_id.values():
            if uid_dict["parent_segment_id"] in set(seg_ids[:16]):
                u_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{3,}", uid_dict["english"])}
                ov = len(q_words & u_words)
                if ov >= 2:
                    best_lex = max(best_lex, min(0.80, 0.38 + 0.12 * ov))
        return best_lex

    def match_terms(
        self,
        lang: str,
        source_text: str,
        ban_seg: str | None = None,
        use_sense_gate: bool = True,
        tau_context: float = 0.52,
        tau_single: float = 0.41,
        tau_multi: float = 0.28,
        max_terms: int = 6,
        require_he_in_target: str | None = None,
    ) -> list[dict]:
        """Match and context-gate human-verified BCU terms inside `source_text`."""
        if not self.bcus_by_lang.get(lang):
            return []
        q_idx = self.src_to_qidx.get(source_text)
        q_vec = self.query_plain_emb[q_idx] if q_idx is not None else None

        src_low = source_text.lower()
        q_toks = set(re.findall(r"[a-z0-9]+", src_low))
        cand_indices: set[int] = set()
        for qt in q_toks:
            cand_indices.update(self.first_word_index.get((lang, qt), ()))

        lang_entries = self.bcus_by_lang[lang]
        scored_matches = []
        for idx in cand_indices:
            e = lang_entries[idx]
            en_low = e["en_lower"]
            if en_low not in src_low:
                continue
            valid_segs = [s for s in e["segment_ids"] if s != ban_seg] if ban_seg else e["segment_ids"]
            if not valid_segs:
                continue

            # Exact token-bounded match in source_text
            m = re.search(r"(?<![A-Za-z0-9])" + re.escape(en_low) + r"(?![A-Za-z0-9])", src_low)
            if not m:
                continue

            # When annotating a retrieved human shot, only keep terms whose he_phrase actually appears in that shot!
            if require_he_in_target is not None:
                if lang == "amh":
                    if e["he_phrase"] not in require_he_in_target:
                        continue
                else:
                    if e["he_phrase"].lower() not in require_he_in_target.lower():
                        continue

            n_words = len(en_low.split())
            n_segs = len(valid_segs)
            is_univ = bool(e.get("universal", True))
            dom = float(e.get("dominance", 1.0))

            sense_sim = (
                self.query_sense_sim(q_vec, source_text, valid_segs)
                if require_he_in_target is None
                else 1.0
            )
            if use_sense_gate and require_he_in_target is None:
                if not is_univ or dom < 0.65:
                    # Polysemous / contextual entry (e.g. "event" -> "idije"): require strong context match!
                    if sense_sim < tau_context:
                        continue
                elif n_words >= 2:
                    if sense_sim < tau_multi:
                        continue
                else:
                    eff_tau = 0.24 if n_segs >= 2 else tau_single
                    if sense_sim < eff_tau:
                        continue

            # Nearest-sense disambiguation: weight context similarity heavily so domain-matched
            # post-edit fixes (e.g. race "event -> idije") beat generic frequency ("event -> iṣẹlẹ")!
            rank_score = (
                (sense_sim ** 2.2)
                * (1.0 + 0.45 * bool(e.get("is_fix")))
                * (1.0 + 0.40 * (n_words - 1))
                * (0.75 + 0.25 * math.log1p(min(n_segs, 8)))
            )
            scored_matches.append({
                "span": (m.start(), m.end()),
                "en": source_text[m.start() : m.end()],
                "he": e["he_phrase"],
                "score": rank_score,
                "sense_sim": round(sense_sim, 3),
                "scope": e.get("scope", "universal"),
            })

        # Greedy non-overlapping selection favoring higher rank_score & multi-word spans
        scored_matches.sort(key=lambda x: (-x["score"], -(x["span"][1] - x["span"][0])))
        chosen = []
        occupied: list[tuple[int, int]] = []
        seen_en_low: set[str] = set()
        for cand in scored_matches:
            s0, s1 = cand["span"]
            if cand["en"].lower() in seen_en_low:
                continue
            if any(not (s1 <= o0 or s0 >= o1) for o0, o1 in occupied):
                continue
            occupied.append((s0, s1))
            seen_en_low.add(cand["en"].lower())
            chosen.append(cand)
            if len(chosen) >= max_terms:
                break

        # Sort chosen terms left-to-right by position in source sentence!
        chosen.sort(key=lambda x: x["span"][0])
        return chosen

    def select_sentences(
        self,
        item: dict,
        use_gate: bool = True,
        tau_sent: float = 0.415,
        dropoff: float = 0.065,
        max_shots: int = 3,
        max_unit_words: int = 120,
    ) -> list[dict]:
        cands = self.cands_by_key.get(item["key"], [])
        if not cands:
            return []
        top_hyb = cands[0]["hybrid"]
        picked = []
        for c in cands:
            if use_gate:
                # Adaptive hybrid gate: absolute floor tau_sent + relative dropoff from top-1 neighbor!
                if c["hybrid"] < tau_sent and c["dense_retr"] < 0.60:
                    continue
                if picked and c["hybrid"] < (top_hyb - dropoff):
                    continue
            u = self.units_by_id.get(c["unit_id"])
            if u is None or u["en_words"] > max_unit_words:
                continue
            picked.append({
                "en": u["english"],
                "he": u["he_clean"],
                "mt": u.get("mt", ""),
                "hybrid": c["hybrid"],
                "parent_segment_id": u["parent_segment_id"],
            })
            if len(picked) >= max_shots:
                break
        # Order ascending by similarity so the MOST similar human example sits immediately before the query!
        picked.sort(key=lambda x: x["hybrid"])
        return picked

    def select_flores_sentences(self, item: dict, max_shots: int = 3, max_unit_words: int = 120) -> list[dict]:
        """Top-k hybrid FLORES-dev neighbors (always take k; fair shot-count matched baseline)."""
        cands = self.flores_cands_by_key.get(item["key"], [])
        if not cands:
            return []
        picked = []
        for c in cands:
            u = self.flores_units_by_id.get(c["unit_id"])
            if u is None or u["en_words"] > max_unit_words:
                continue
            picked.append(
                {
                    "en": u["english"],
                    "he": u["he"],
                    "mt": "",
                    "hybrid": c["hybrid"],
                    "parent_segment_id": u["parent_segment_id"],
                }
            )
            if len(picked) >= max_shots:
                break
        picked.sort(key=lambda x: x["hybrid"])
        return picked


def format_terms_line(terms: list[dict]) -> str:
    if not terms:
        return ""
    pairs = [f"{t['en']} = {t['he']}" for t in terms]
    return "Terms: " + "; ".join(pairs)


def build_prompt(item: dict, condition: str, mem: HCMMemoryIndex, tau_sent: float, tau_context: float) -> tuple[str, dict]:
    lang = item["lang"]
    lang_name = LANG_META[lang]["name"]
    ban_seg = str(item["segment_id"]) if item["dataset"] == "wiki" and item.get("segment_id") else None

    use_terms = any(condition.startswith(p) for p in ["C_terms_", "HCM_"])
    use_sents = any(condition.startswith(p) for p in ["B_", "HCM_"])
    # A_flores8 / A_8shot: fair 8-shot no-memory baseline (5 static + 3 FLORES-dev neighbors)
    use_flores_sents = condition in {"A_flores8", "A_8shot"}
    sent_gated = not (condition == "B_ungated" or condition.startswith("HCM_nogate_"))
    sense_gated = not condition.startswith("HCM_nogate_")

    # Compute query terms FIRST so we only demonstrate `Terms:` on few-shot exemplars when the query actually has Terms!
    q_terms = []
    if use_terms:
        q_terms = mem.match_terms(
            lang,
            item["source"],
            ban_seg=ban_seg,
            use_sense_gate=sense_gated,
            tau_context=tau_context,
            max_terms=6,
        )
    show_shot_terms = bool(q_terms)

    lines = [f"Translate from English into {lang_name}.", ""]

    # 1. Static 5-shot FLORES-dev exemplars (demonstrating Terms iff query triggered Terms!)
    for sh in mem.shots[lang]:
        lines.append(f"English: {sh['en']}")
        if show_shot_terms and sh["terms"]:
            lines.append(format_terms_line(sh["terms"]))
        lines.append(f"{lang_name}: {sh['he']}")
        lines.append("")

    # 2. Optional retrieved neighbors (post-edit sentence memory OR FLORES-dev fair baseline)
    retr_sents = []
    if use_sents:
        retr_sents = mem.select_sentences(item, use_gate=sent_gated, tau_sent=tau_sent, dropoff=0.085, max_shots=3)
        for rs in retr_sents:
            lines.append(f"English: {rs['en']}")
            if show_shot_terms:
                rs_terms = mem.match_terms(
                    lang,
                    rs["en"],
                    ban_seg=ban_seg,
                    use_sense_gate=False,
                    max_terms=4,
                    require_he_in_target=rs["he"],
                )
                if rs_terms:
                    lines.append(format_terms_line(rs_terms))
            lines.append(f"{lang_name}: {rs['he']}")
            lines.append("")
    elif use_flores_sents:
        # Always take top-3 FLORES-dev neighbors so prompt length matches sentence-memory (5+3).
        retr_sents = mem.select_flores_sentences(item, max_shots=3)
        for rs in retr_sents:
            lines.append(f"English: {rs['en']}")
            lines.append(f"{lang_name}: {rs['he']}")
            lines.append("")

    # 3. Test Query
    lines.append(f"English: {item['source']}")
    if q_terms:
        lines.append(format_terms_line(q_terms))
    lines.append(f"{lang_name}:")

    meta = {
        "n_sents": len(retr_sents),
        "n_terms": len(q_terms),
        "terms": [f"{t['en']}={t['he']}" for t in q_terms],
        "flores_neighbors": bool(use_flores_sents),
    }
    return "\n".join(lines), meta


def wrap_prompt_for_translator(body: str, translator: str, tokenizer) -> str:
    """Base models get the raw few-shot continuation prompt; instruct models get a chat wrap."""
    if translator not in INSTRUCT_TRANSLATORS:
        return body
    messages = [{"role": "user", "content": body}]
    kwargs = {"tokenize": False, "add_generation_prompt": True}
    # Disable thinking/reasoning traces when the chat template supports it.
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        try:
            return tokenizer.apply_chat_template(messages, thinking=False, **kwargs)
        except TypeError:
            return tokenizer.apply_chat_template(messages, **kwargs)


def clean_base_prediction(raw_text: str, lang_name: str) -> str:
    txt = raw_text.replace("\r\n", "\n").strip()
    # Prefer content after a closed thinking / channel block when present.
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[1].strip()
    if "<channel|>" in txt:
        # Gemma-4 emits `<|channel>thought ... <channel|>` then the answer.
        txt = txt.rsplit("<channel|>", 1)[-1].strip()
    txt = txt.replace("<think>", "").strip()
    for tag in ["<|im_end|>", "<end_of_turn>", "<eos>", "<turn|>"]:
        if tag in txt:
            txt = txt.split(tag, 1)[0].strip()
    # Cut at first blank line or next prompt marker
    for marker in ["\n\n", "\nEnglish:", f"\n{lang_name}:", "\nTerms:", "\nTranslate from "]:
        if marker in txt:
            txt = txt.split(marker, 1)[0].strip()
    # Drop leading "Yoruba:" / "Translation:" echoes from chat models.
    low = txt.lower()
    for prefix in [f"{lang_name.lower()}:", "translation:", "output:"]:
        if low.startswith(prefix):
            txt = txt[len(prefix) :].strip()
            low = txt.lower()
            break
    txt = txt.splitlines()[0].strip() if txt else ""
    return re.sub(r"\s+", " ", txt).strip()


def build_second_pass_prompt(item: dict, draft_hyp: str, retr_sents: list[dict], q_terms: list[dict]) -> str | None:
    """Optional 2-pass frozen-base-model post-editing prompt when in-domain post-edit demonstrations exist."""
    lang_name = LANG_META[item["lang"]]["name"]
    demos = [rs for rs in retr_sents if rs.get("mt") and rs["mt"].strip() != rs["he"].strip()]
    if len(demos) < 2 and not q_terms:
        return None

    lines = [f"Refine the draft {lang_name} translation to be accurate and natural.", ""]
    for d in demos[:3]:
        lines.append(f"English: {d['en']}")
        lines.append(f"Draft {lang_name}: {d['mt']}")
        lines.append(f"Refined {lang_name}: {d['he']}")
        lines.append("")
    lines.append(f"English: {item['source']}")
    if q_terms:
        lines.append(format_terms_line(q_terms))
    lines.append(f"Draft {lang_name}: {draft_hyp}")
    lines.append(f"Refined {lang_name}:")
    return "\n".join(lines)


def parse_compiler_from_condition(condition: str) -> str | None:
    for prefix in ["C_terms_", "HCM_nogate_", "HCM_edit_", "HCM_"]:
        if condition.startswith(prefix):
            return condition[len(prefix) :]
    return None


@torch.inference_mode()
def run_multi_conditions(args, cond_list: list[str]) -> None:
    split_items = []
    if args.split == "pilot":
        split_items = [json.loads(line) for line in open(HCM_DIR / "pilot_eval.jsonl", encoding="utf-8")]
    elif args.split == "full":
        split_items = [json.loads(line) for line in open(MEM_DIR / "eval_wiki_flores.jsonl", encoding="utf-8")] + [
            json.loads(line) for line in open(MEM_DIR / "eval_amh.jsonl", encoding="utf-8")
        ]
    elif args.split == "probe":
        split_items = [
            {
                "key": "probe::race1",
                "dataset": "probe",
                "lang": "yor",
                "lang_name": "Yoruba",
                "source": "He finished fourth in the 200 metres event at the African Championships.",
                "reference": "",
                "segment_id": None,
            },
            {
                "key": "probe::race2",
                "dataset": "probe",
                "lang": "yor",
                "lang_name": "Yoruba",
                "source": "She won a gold medal in the women's 400 metres hurdles event.",
                "reference": "",
                "segment_id": None,
            },
            {
                "key": "probe::nonrace1",
                "dataset": "probe",
                "lang": "yor",
                "lang_name": "Yoruba",
                "source": "The tragic event shocked residents across the coastal town.",
                "reference": "",
                "segment_id": None,
            },
            {
                "key": "probe::nonrace2",
                "dataset": "probe",
                "lang": "yor",
                "lang_name": "Yoruba",
                "source": "In the event of heavy flooding, families should move to higher ground.",
                "reference": "",
                "segment_id": None,
            },
        ]

    if getattr(args, "datasets", None):
        keep = set(args.datasets)
        split_items = [it for it in split_items if it.get("dataset") in keep]
        print(f"[gen] dataset filter={sorted(keep)} -> {len(split_items)} items", flush=True)

    my_items = split_items[args.shard_idx :: args.num_shards]

    # Filter out already finished shard files if --skip_existing
    todo_conds = []
    for cond in cond_list:
        out_dir = OUT_ROOT / args.split / f"{args.translator}__{cond}"
        out_file = out_dir / f"preds.shard_{args.shard_idx:02d}_of_{args.num_shards:02d}.jsonl"
        if args.skip_existing and out_file.exists():
            done_n = sum(1 for l in open(out_file, encoding="utf-8") if l.strip())
            if done_n == len(my_items):
                print(f"[gen] Skipping completed {cond} ({done_n} items)", flush=True)
                continue
        todo_conds.append(cond)

    if not todo_conds:
        return

    model_path = TRANSLATOR_PATHS[args.translator]
    print(f"[gen] Loading translator {model_path} ONCE for conditions={todo_conds}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(str(model_path), padding_side="left", trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path),
        dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
        attn_implementation="sdpa",
    ).eval()
    eos_ids = [tokenizer.eos_token_id]
    for special in ["<|im_end|>", "<end_of_turn>"]:
        tid = tokenizer.convert_tokens_to_ids(special)
        if isinstance(tid, int) and tid >= 0 and tid not in eos_ids:
            # Only accept if round-trip token text matches the special (avoid unk fallback ids).
            if tokenizer.convert_ids_to_tokens(tid) == special:
                eos_ids.append(tid)
    eos_ids = [e for e in eos_ids if e is not None]
    print(f"[gen] translator={args.translator} instruct={args.translator in INSTRUCT_TRANSLATORS} eos_ids={eos_ids}", flush=True)

    # Precompute all BPE token IDs whose decoded piece contains a newline (takes ~80ms once!)
    vocab_n = len(tokenizer)
    nl_ids_list = [tid for tid in range(vocab_n) if "\n" in tokenizer.decode([tid])]
    if tokenizer.eos_token_id is not None and tokenizer.eos_token_id not in nl_ids_list:
        nl_ids_list.append(tokenizer.eos_token_id)
    nl_token_ids_gpu = torch.tensor(nl_ids_list, dtype=torch.long, device="cuda:0")
    print(f"[gen] Found {len(nl_ids_list)} newline/EOS stop tokens in vocab ({vocab_n})", flush=True)

    mem_cache: dict[str | None, HCMMemoryIndex] = {}

    for cond in todo_conds:
        compiler = parse_compiler_from_condition(cond)
        if compiler not in mem_cache:
            mem_cache[compiler] = HCMMemoryIndex(compiler=compiler)
        mem = mem_cache[compiler]

        out_dir = OUT_ROOT / args.split / f"{args.translator}__{cond}"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"preds.shard_{args.shard_idx:02d}_of_{args.num_shards:02d}.jsonl"

        prepared = []
        for idx, it in enumerate(my_items):
            body, meta = build_prompt(it, cond, mem, args.tau_sent, args.tau_context)
            prompt = wrap_prompt_for_translator(body, args.translator, tokenizer)
            prepared.append((idx, it, prompt, meta))
        prepared.sort(key=lambda x: (min(len(x[1]["source"].split()) // 12, 10), len(x[2])))

        results = [None] * len(my_items)
        gen_kwargs = {"do_sample": False, "pad_token_id": tokenizer.pad_token_id, "eos_token_id": eos_ids}
        if cond == "V1_A":
            gen_kwargs["repetition_penalty"] = 1.12
            gen_kwargs["no_repeat_ngram_size"] = 3

        # Instruct chat models: allow slightly longer context; keep prompt-safe anti-stutter.
        max_ctx = 3072 if args.translator in INSTRUCT_TRANSLATORS else 2560
        use_newline_stop = args.translator not in INSTRUCT_TRANSLATORS

        for b_start in range(0, len(prepared), args.batch_size):
            batch = prepared[b_start : b_start + args.batch_size]
            prompts = [x[2] for x in batch]
            max_src_w = max(len(x[1]["source"].split()) for x in batch)
            max_new = int(min(384, max(96, max_src_w * 4.2 + 36)))

            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_ctx,
            ).to("cuda:0")
            in_len = enc["input_ids"].shape[1]
            stop_crit = StoppingCriteriaList([BatchNewlineStopper(in_len, nl_token_ids_gpu)]) if use_newline_stop else None
            logits_proc = None
            if cond not in {"V1_A", "A_raw"}:
                logits_proc = LogitsProcessorList([PromptSafeAntiStutterProcessor(in_len, penalty=1.06, gen_ngram_size=5)])

            gen = model.generate(
                **enc,
                max_new_tokens=max_new,
                stopping_criteria=stop_crit,
                logits_processor=logits_proc,
                **gen_kwargs,
            )

            for row_i, (orig_idx, it, _, meta) in enumerate(batch):
                raw = tokenizer.decode(gen[row_i, in_len:], skip_special_tokens=False)
                hyp = clean_base_prediction(raw, LANG_META[it["lang"]]["name"])
                results[orig_idx] = {
                    "key": it["key"],
                    "dataset": it["dataset"],
                    "lang": it["lang"],
                    "source": it["source"],
                    "reference": it["reference"],
                    "prediction": hyp,
                    "n_sents": meta["n_sents"],
                    "n_terms": meta["n_terms"],
                    "terms": meta["terms"],
                }

            if ((b_start // args.batch_size) + 1) % 5 == 0 or (b_start + args.batch_size) >= len(prepared):
                print(
                    f"[gen:{cond} s{args.shard_idx}/{args.num_shards}] "
                    f"{min(b_start + args.batch_size, len(prepared))}/{len(prepared)} done",
                    flush=True,
                )

        if cond.startswith("HCM_edit_"):
            edit_tasks = []
            for orig_idx, it in enumerate(my_items):
                if it["dataset"] == "wiki":
                    retr_sents = mem.select_sentences(it, use_gate=True, tau_sent=args.tau_sent, max_shots=3)
                    ban_seg = str(it["segment_id"]) if it.get("segment_id") else None
                    q_terms = mem.match_terms(it["lang"], it["source"], ban_seg=ban_seg, use_sense_gate=True, tau_context=args.tau_context)
                    p2 = build_second_pass_prompt(it, results[orig_idx]["prediction"], retr_sents, q_terms)
                    if p2 is not None:
                        edit_tasks.append((orig_idx, it, p2))
            print(f"[gen:{cond}] Running 2nd-pass memory refinement on {len(edit_tasks)} items...", flush=True)
            for b_start in range(0, len(edit_tasks), args.batch_size):
                batch = edit_tasks[b_start : b_start + args.batch_size]
                enc = tokenizer([x[2] for x in batch], return_tensors="pt", padding=True, truncation=True, max_length=2560).to("cuda:0")
                in_len = enc["input_ids"].shape[1]
                max_src_w = max(len(x[1]["source"].split()) for x in batch)
                max_new = int(min(320, max(64, max_src_w * 2.8 + 28)))
                stop_crit2 = StoppingCriteriaList([BatchNewlineStopper(in_len, nl_token_ids_gpu)])
                logits_proc2 = LogitsProcessorList([PromptSafeAntiStutterProcessor(in_len, penalty=1.06, gen_ngram_size=5)])
                gen = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    stopping_criteria=stop_crit2,
                    logits_processor=logits_proc2,
                    **gen_kwargs,
                )
                for row_i, (orig_idx, it, _) in enumerate(batch):
                    raw = tokenizer.decode(gen[row_i, in_len:], skip_special_tokens=True)
                    hyp2 = clean_base_prediction(raw, f"Refined {LANG_META[it['lang']]['name']}")
                    if hyp2:
                        results[orig_idx]["prediction_pass1"] = results[orig_idx]["prediction"]
                        results[orig_idx]["prediction"] = hyp2

        with open(out_file, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        if args.num_shards == 1:
            quick_eval_chrf_bleu(out_dir)


def quick_eval_chrf_bleu(out_dir: Path) -> dict:
    """Compute exact SacreBLEU chrF++ (word_order=2) and BLEU across merged shards immediately!"""
    rows = []
    for sf in sorted(out_dir.glob("preds.shard_*.jsonl")):
        for line in open(sf, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    # Deduplicate by key keeping latest
    by_key = {r["key"]: r for r in rows}
    rows = list(by_key.values())

    merged_path = out_dir / "preds.merged.jsonl"
    with open(merged_path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    if rows and rows[0]["dataset"] == "probe":
        for r in rows:
            print(f"[PROBE] {r['key']} | terms={r['terms']} | SRC={r['source']} -> PRED={r['prediction']}")
        return {}

    by_cell: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_cell[(r["dataset"], r["lang"])].append(r)

    cell_metrics = {}
    ds_buckets: dict[str, list[float]] = collections.defaultdict(list)
    ds_bleu: dict[str, list[float]] = collections.defaultdict(list)
    for (ds, lang), items in sorted(by_cell.items()):
        hyps = [x["prediction"] for x in items]
        refs = [[x["reference"] for x in items]]
        chrf = sacrebleu.corpus_chrf(hyps, refs, word_order=2).score
        bleu = sacrebleu.corpus_bleu(hyps, refs).score
        avg_sents = sum(x["n_sents"] for x in items) / len(items)
        avg_terms = sum(x["n_terms"] for x in items) / len(items)
        cell_metrics[f"{ds}::{lang}"] = {
            "n": len(items),
            "chrfpp": round(chrf, 2),
            "bleu": round(bleu, 2),
            "avg_sents": round(avg_sents, 2),
            "avg_terms": round(avg_terms, 2),
        }
        ds_buckets[ds].append(chrf)
        ds_bleu[ds].append(bleu)

    summary = {
        "n_total": len(rows),
        "macro_chrfpp_by_dataset": {ds: round(sum(v) / len(v), 2) for ds, v in sorted(ds_buckets.items())},
        "macro_bleu_by_dataset": {ds: round(sum(v) / len(v), 2) for ds, v in sorted(ds_bleu.items())},
        "cells": cell_metrics,
    }
    (out_dir / "metrics_lexical.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[eval] {out_dir.name} -> macro chrF++: {summary['macro_chrfpp_by_dataset']} | macro BLEU: {summary['macro_bleu_by_dataset']}", flush=True)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--translator", default="qwen4b_base", choices=list(TRANSLATOR_PATHS.keys()))
    ap.add_argument("--condition", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--split", default="pilot", choices=["pilot", "full", "probe"])
    ap.add_argument("--shard_idx", type=int, default=0)
    ap.add_argument("--num_shards", type=int, default=1)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--tau_sent", type=float, default=0.415)
    ap.add_argument("--tau_context", type=float, default=0.52)
    ap.add_argument("--datasets", nargs="*", default=None, help="Optional dataset filter, e.g. wiki flores afridoc-health")
    ap.add_argument("--eval_only", action="store_true")
    ap.add_argument("--skip_existing", action="store_true")
    args = ap.parse_args()

    cond_list = args.conditions if args.conditions else ([args.condition] if args.condition else [])
    if not cond_list:
        raise SystemExit("Must pass --condition or --conditions")

    if args.eval_only:
        for cond in cond_list:
            quick_eval_chrf_bleu(OUT_ROOT / args.split / f"{args.translator}__{cond}")
        return

    run_multi_conditions(args, cond_list)


if __name__ == "__main__":
    main()
