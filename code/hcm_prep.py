"""Stage 0 (CPU): Prepare clean Hierarchical Compiled Memory (HCM) sentence units,
self-demonstrated 5-shot FLORES-dev exemplars, statistical baseline phrase memory,
and a stratified fast pilot split for rapid iteration on 8xH100.
"""
from __future__ import annotations
import os
import collections
import json
import math
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MEM_DIR = ROOT / "data" / "memory_exp"
HCM_DIR = ROOT / "data" / "hcm"
EXEMPLARS_5SHOT = Path(os.environ.get("EXEMPLARS_5SHOT", str(ROOT / "data" / "exemplars_5shot.json")))

LANG_META = {
    "hau": {"name": "Hausa", "flores": "hau_Latn"},
    "ibo": {"name": "Igbo", "flores": "ibo_Latn"},
    "swa": {"name": "Swahili", "flores": "swh_Latn"},
    "yor": {"name": "Yoruba", "flores": "yor_Latn"},
    "zul": {"name": "Zulu", "flores": "zul_Latn"},
    "amh": {"name": "Amharic", "flores": "amh_Ethi"},
}

STOPWORDS_EN = {
    "the", "a", "an", "of", "in", "on", "at", "to", "for", "and", "or", "is", "was",
    "are", "were", "be", "been", "being", "by", "with", "from", "as", "that", "this",
    "it", "its", "his", "her", "their", "he", "she", "they", "who", "which", "had",
    "has", "have", "not", "but", "also", "into", "after", "before", "over", "under",
    "between", "during", "through", "about", "such", "than", "then", "there", "when",
    "where", "while", "would", "could", "should", "may", "might", "can", "will", "one",
    "two", "first", "new", "more", "most", "other", "some", "many", "all", "both",
    "each", "only", "very", "just", "out", "up", "down", "so", "if", "no", "nor",
}

STOPWORDS_TGT = {
    "hau": {"da", "na", "ta", "ya", "a", "su", "ba", "ko", "mai", "yan", "aka", "kuma", "daga", "cikin", "wannan", "domin", "cewa", "wanda", "masu", "wani", "wata", "shi", "ita", "sun", "zai"},
    "ibo": {"na", "nke", "ya", "ka", "ma", "ndi", "ndị", "n'ime", "maka", "site", "dị", "di", "bụ", "bu", "otu", "a", "ọ", "o", "ha", "nwere", "ike"},
    "swa": {"ya", "wa", "na", "kwa", "katika", "za", "la", "vya", "cha", "au", "kama", "kuwa", "hiyo", "hii", "wake", "yake", "ambayo", "ambaye", "kutoka", "baada", "hadi", "juu"},
    "yor": {"ti", "tí", "ni", "ní", "si", "sí", "ati", "àti", "awon", "àwọn", "naa", "náà", "fun", "fún", "pelu", "pẹ̀lú", "bi", "bí", "ko", "kò", "won", "wọn", "lati", "láti", "inu", "ínú", "kan", "o", "ó"},
    "zul": {"kanye", "ukuthi", "lapho", "kodwa", "njenge", "ngaphansi", "kuze", "futhi", "wakhe", "yakhe", "zakhe"},
    "amh": {"እና", "ላይ", "ውስጥ", "ወደ", "ጋር", "ነው", "ነበር", "ወይም", "ግን", "እንደ", "ሁሉ", "ብቻ", "ይህ", "ያ", "አንድ"},
}

# Exact substring-verified bilingual hints on 4 of the 5 FLORES-dev exemplars
# (Shot index 3 intentionally has NO Terms line so the Base LM learns both with-Terms and without-Terms!)
VERIFIED_SHOT_TERMS = {
    "hau": {
        0: [("Monday", "Litinin"), ("scientists", "masana kimiyya"), ("diagnostic tool", "kayan aikin bincike"), ("cells", "kwayoyin hallita")],
        1: [("cancer", "ciwon daji"), ("tuberculosis", "tarin fuka"), ("malaria", "zazzaɓin cizon sauro"), ("patients", "marasa lafiya")],
        2: [("exploded", "ya fashe"), ("airport", "filin jirgin saman"), ("commercial flights", "jiragen kasuwanci")],
        3: [],
        4: [("Local media", "Kafofin watsa labarai na cikin gida"), ("fire vehicle", "motar kashe gobara")],
    },
    "ibo": {
        0: [("scientists", "ndi oka mmuta sayensi"), ("School of Medicine", "Ulo-akwukwo nke Ogwu"), ("cells", "mkpuru-ahu")],
        1: [("cancer", "ọrịa kansa"), ("tuberculosis", "ụkwara nta"), ("malaria", "ịba"), ("breast cancer", "kansa nke ara")],
        2: [("runway", "okporo ụzọ ụgbọelu"), ("exploded", "gbawaa"), ("airport", "odụ ụgbọelu")],
        3: [],
        4: [("Local media", "Ndị mgbasa ozi ebeụlọ"), ("airport", "ọdụ ụgbọ elu")],
    },
    "swa": {
        0: [("Monday", "Jumatatu"), ("scientists", "wanasayansi"), ("School of Medicine", "Shule ya Tiba"), ("cells", "seli")],
        1: [("cancer", "saratani"), ("tuberculosis", "kifua kikuu"), ("HIV", "ukimwi"), ("patients", "wagonjwa")],
        2: [("exploded", "kulipuka"), ("airport", "uwanja wa ndege"), ("commercial flights", "ndege za kibiashara")],
        3: [],
        4: [("Local media", "Vyombo vya habari vya ndani"), ("fire vehicle", "gari la zimamoto"), ("airport", "uwanja wa ndege")],
    },
    "yor": {
        0: [("scientists", "Àwọn onímọ̀ ìjìnlẹ̀ sáyẹ̀nsì"), ("Medicine", "ìsègun"), ("diagnostic tool", "irinṣẹ́ ìwádìí")],
        1: [("cancer", "jẹjẹrẹ"), ("malaria", "ibà"), ("patients", "àwọn aláàrẹ̀"), ("breast cancer", "jẹjẹrẹ ọyàn")],
        2: [("exploded", "jọ́nà"), ("commercial flights", "àwọn ọkọ̀ òfuruf;u")],
        3: [],
        4: [("Local media", "Ilé isé oníròyìn abẹ́lé́"), ("fire vehicle", "ọkọ̀ panápaná")],
    },
    "zul": {
        0: [("Monday", "NgoMsombuluko"), ("scientists", "usosayensi"), ("cells", "amagqamuzane")],
        1: [("cancer", "umhlavuza"), ("tuberculosis", "isifo sofuba"), ("malaria", "nomalaleveva")],
        2: [("exploded", "yaqhuma"), ("airport", "esikhumulweni sezindiza")],
        3: [],
        4: [("Local media", "Abezindaba bendawo"), ("fire vehicle", "imoto yomlilo"), ("airport", "yasesikhumulweni sezindiza")],
    },
    "amh": {
        0: [("Monday", "ሰኞ እለት"), ("School of Medicine", "የህክምና ትምህርት ቤት"), ("cells", "ህዋሶችን")],
        1: [("Lead researchers", "መሪ ተመራማሪዎች"), ("breast cancer", "ጡት ካንሰር"), ("malaria", "የወባ በሽታ")],
        2: [("runway", "በማኮብኮብያ ሜዳ"), ("exploded", "ፈነዳ"), ("airport", "የአየር ማረፊያ")],
        3: [],
        4: [("Local media", "የአካባቢው መገናኛ ብዙሐን"), ("airport", "የአየር ማረፊያ"), ("fire vehicle", "የእሳት አደጋ ተሽከርካሪ")],
    },
}


def strip_wiki_citations(text: str) -> str:
    """Remove Wikipedia footnote markers like [1], [ 12 ], [a], [citation needed] cleanly."""
    cleaned = re.sub(r"\s*\[\s*(?:\d+|[a-zA-Z]|citation needed)\s*\]", "", text)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip()
    return cleaned


ABBREV_RE = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|Lt|Col|Gen|Capt|Sgt|Rev|Hon|Pres|Gov|No|Vol|vs|etc|al|approx|est|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec|[A-Z])\.$"
)


def split_sentences(text: str) -> list[str]:
    """Conservative sentence splitter for English / Latin / Ethiopic segments."""
    text = text.strip()
    if not text:
        return []
    # Split on '.', '!', '?', or Ethiopic full stop '።' followed by whitespace
    parts = re.split(r"(?<=[.!?።])\s+", text)
    merged: list[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        if merged and ABBREV_RE.search(merged[-1]):
            merged[-1] = merged[-1] + " " + p
        else:
            merged.append(p)
    return merged


def prepare_shots() -> dict:
    raw = json.load(open(EXEMPLARS_5SHOT, encoding="utf-8"))["flores"]
    shots_out = {}
    for lang, meta in LANG_META.items():
        fcode = meta["flores"]
        lang_shots = []
        for idx, pair in enumerate(raw[fcode][:5]):
            en_txt = pair["en"].strip()
            xx_txt = pair["xx"].strip()
            terms = VERIFIED_SHOT_TERMS[lang].get(idx, [])
            verified = []
            for en_t, xx_t in terms:
                assert en_t.lower() in en_txt.lower(), f"Missing EN shot term {en_t} in {en_txt}"
                assert xx_t in xx_txt, f"Missing XX shot term {xx_t} in {xx_txt}"
                verified.append({"en": en_t, "he": xx_t})
            lang_shots.append({"en": en_txt, "he": xx_txt, "terms": verified})
        shots_out[lang] = lang_shots
    out_path = HCM_DIR / "shots_5.json"
    out_path.write_text(json.dumps(shots_out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[shots] Wrote verified self-demonstrated 5-shot exemplars to {out_path}")
    return shots_out


def prepare_sentence_units() -> list[dict]:
    """Build dual-granularity human sentence units (full + 1-to-1 sentence-aligned sub-units).
    Every sub-unit carries parent_segment_id = segment_id so leave-one-out strictly bans all cousins!
    """
    units: list[dict] = []
    wiki_rows = [json.loads(line) for line in open(MEM_DIR / "memories_wiki.jsonl", encoding="utf-8")]
    amh_rows = [json.loads(line) for line in open(MEM_DIR / "memories_amh.jsonl", encoding="utf-8")]

    sub_count = 0
    for r in wiki_rows:
        seg_id = str(r["segment_id"])
        en_full = r["english"].strip()
        he_full = r["he"].strip()
        he_clean = strip_wiki_citations(he_full)
        mt_full = r.get("mt", "").strip()
        lang = r["lang"]

        # Keep full segment unit (up to reasonable length, NEVER misaligned independent clipping!)
        en_words = len(en_full.split())
        units.append({
            "unit_id": f"{seg_id}::full",
            "parent_segment_id": seg_id,
            "lang": lang,
            "source_bank": "wikipedia",
            "domain": r.get("domain", "wiki"),
            "granularity": "full",
            "english": en_full,
            "he_raw": he_full,
            "he_clean": he_clean,
            "mt": mt_full,
            "en_words": en_words,
        })

        # Also decompose multi-sentence segments when EN and HE split 1-to-1 with plausible length ratios
        en_sents = split_sentences(en_full)
        he_sents_raw = split_sentences(he_full)
        if len(en_sents) >= 2 and len(en_sents) == len(he_sents_raw):
            valid_alignment = True
            pairs = []
            for es, hs in zip(en_sents, he_sents_raw):
                ew = len(es.split())
                hw = len(hs.split())
                if ew < 4 or hw < 3:
                    valid_alignment = False
                    break
                ratio = hw / max(ew, 1)
                if ratio < 0.35 or ratio > 2.8:
                    valid_alignment = False
                    break
                pairs.append((es, hs, strip_wiki_citations(hs)))
            if valid_alignment:
                for s_idx, (es, hs_raw, hs_clean) in enumerate(pairs):
                    units.append({
                        "unit_id": f"{seg_id}::s{s_idx}",
                        "parent_segment_id": seg_id,
                        "lang": lang,
                        "source_bank": "wikipedia",
                        "domain": r.get("domain", "wiki"),
                        "granularity": "subsentence",
                        "english": es,
                        "he_raw": hs_raw,
                        "he_clean": hs_clean,
                        "mt": "",
                        "en_words": len(es.split()),
                    })
                    sub_count += 1

    for r in amh_rows:
        seg_id = str(r["segment_id"])
        en_full = r["english"].strip()
        he_full = r["he"].strip()
        units.append({
            "unit_id": f"{seg_id}::full",
            "parent_segment_id": seg_id,
            "lang": "amh",
            "source_bank": "afridoc_train",
            "domain": r.get("domain", ""),
            "granularity": "full",
            "english": en_full,
            "he_raw": he_full,
            "he_clean": strip_wiki_citations(he_full),
            "mt": "",
            "en_words": len(en_full.split()),
        })

    out_path = HCM_DIR / "sentence_units.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for u in units:
            f.write(json.dumps(u, ensure_ascii=False) + "\n")
    print(f"[units] Wrote {len(units)} total sentence units ({len(wiki_rows)} wiki full + {sub_count} 1-to-1 wiki sub-sentences + {len(amh_rows)} amh) to {out_path}")
    return units


def tok_en(text: str) -> list[str]:
    return re.findall(r"[A-Za-z][A-Za-z0-9'-]{1,}", text)


def tok_tgt(text: str, lang: str) -> list[str]:
    if lang == "amh":
        return [w for w in re.findall(r"[\u1200-\u137F]{2,}", text)]
    return [w for w in re.findall(r"[^\W\d_][\w'’-]{1,}", text, flags=re.UNICODE)]


def build_statistical_human_lexicon(units: list[dict]) -> None:
    """Zero-LLM statistical + human-post-edit-span aligned bilingual lexicon baseline (HCM-Stat).
    Strictly stores supporting parent_segment_ids per pair so leave-one-out never leaks!
    """
    has_sub = {u["parent_segment_id"] for u in units if u["granularity"] == "subsentence"}
    by_lang: dict[str, list[dict]] = collections.defaultdict(list)
    for u in units:
        # Prefer sharper 1-to-1 subsentence alignments when available; otherwise use the full human segment!
        if u["granularity"] == "subsentence" or u["parent_segment_id"] not in has_sub:
            by_lang[u["lang"]].append(u)

    stat_entries = []
    for lang, rows in by_lang.items():
        # Deduplicate per (parent_segment_id, english) so full+sub don't double-count same segment
        en_df: dict[str, set[str]] = collections.defaultdict(set)
        tg_df: dict[str, set[str]] = collections.defaultdict(set)
        co_df: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
        en_surface: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        tg_surface: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

        tgt_stops = STOPWORDS_TGT.get(lang, set())
        all_segs = set()

        for u in rows:
            sid = u["parent_segment_id"]
            all_segs.add(sid)
            ewords = tok_en(u["english"])
            twords = tok_tgt(u["he_clean"], lang)

            # Unigrams + bigrams for English content words
            en_cands = set()
            for w in ewords:
                wl = w.lower()
                if wl not in STOPWORDS_EN and len(wl) >= 4:
                    en_cands.add(wl)
                    en_surface[wl][w] += 1
            for i in range(len(ewords) - 1):
                w1, w2 = ewords[i], ewords[i + 1]
                if w1.lower() not in STOPWORDS_EN and w2.lower() not in STOPWORDS_EN:
                    bg = f"{w1.lower()} {w2.lower()}"
                    en_cands.add(bg)
                    en_surface[bg][f"{w1} {w2}"] += 1

            tg_cands = set()
            for tw in twords:
                twl = tw.lower()
                if twl not in tgt_stops and len(tw) >= (2 if lang == "amh" else 3):
                    tg_cands.add(twl)
                    tg_surface[twl][tw] += 1
            for i in range(len(twords) - 1):
                tw1, tw2 = twords[i], twords[i + 1]
                if tw1.lower() not in tgt_stops and tw2.lower() not in tgt_stops:
                    tbg = f"{tw1.lower()} {tw2.lower()}"
                    tg_cands.add(tbg)
                    tg_surface[tbg][f"{tw1} {tw2}"] += 1

            for ec in en_cands:
                en_df[ec].add(sid)
            for tc in tg_cands:
                tg_df[tc].add(sid)
            # Only record co-occurrence for reasonably frequent items
            for ec in en_cands:
                for tc in tg_cands:
                    co_df[(ec, tc)].add(sid)

        min_co = 3 if lang == "amh" else 2
        kept_lang = 0
        best_for_en: dict[str, tuple[float, str, set[str]]] = {}
        for (ec, tc), segs in co_df.items():
            c_both = len(segs)
            if c_both < min_co:
                continue
            c_en = len(en_df[ec])
            c_tg = len(tg_df[tc])
            dice = (2.0 * c_both) / (c_en + c_tg)
            prec = c_both / c_en
            # Reject trivial ASCII identity copies on non-English common words unless capitalized proper noun
            surf_en = en_surface[ec].most_common(1)[0][0]
            surf_tg = tg_surface[tc].most_common(1)[0][0]
            if ec == tc and not surf_en[0].isupper():
                continue
            score = dice * math.log1p(c_both) * (0.5 + 0.5 * prec)
            if dice >= 0.42 and prec >= 0.40:
                prev = best_for_en.get(ec)
                if prev is None or score > prev[0]:
                    best_for_en[ec] = (score, tc, segs)

        for ec, (score, tc, segs) in sorted(best_for_en.items(), key=lambda x: -x[1][0]):
            surf_en = en_surface[ec].most_common(1)[0][0]
            surf_tg = tg_surface[tc].most_common(1)[0][0]
            stat_entries.append({
                "lang": lang,
                "en_lower": ec,
                "en_phrase": surf_en,
                "he_phrase": surf_tg,
                "mt_wrong": "",
                "scope": "general",
                "universal": True,
                "confidence": round(score, 4),
                "segment_ids": sorted(segs),
                "compiler": "stat_dice",
            })
            kept_lang += 1
        print(f"[stat_lex] {lang}: {kept_lang} high-precision human-aligned entries (from {len(all_segs)} segments)")

    out_path = HCM_DIR / "bcu_stat.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for e in stat_entries:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(f"[stat_lex] Total entries written: {len(stat_entries)} -> {out_path}")


def prepare_pilot_split() -> None:
    """Create a deterministic stratified ~720-item pilot benchmark covering:
      - Wikipedia in-domain (5 langs x 50 = 250)
      - FLORES-200 out-of-domain (6 langs x 60 = 360)
      - AfriDoc-MT Amharic Health & Tech (2 domains x 60 = 120)
    Total = 730 items -> runs in ~90 seconds across 8xH100 for ultra-fast iteration!
    """
    wf = [json.loads(line) for line in open(MEM_DIR / "eval_wiki_flores.jsonl", encoding="utf-8")]
    am = [json.loads(line) for line in open(MEM_DIR / "eval_amh.jsonl", encoding="utf-8")]

    by_group: dict[tuple[str, str], list[dict]] = collections.defaultdict(list)
    for r in wf:
        by_group[(r["dataset"], r["lang"])].append(r)
    for r in am:
        by_group[(r["dataset"], r["lang"])].append(r)

    pilot = []
    for (ds, lang), rows in sorted(by_group.items()):
        rows_sorted = sorted(rows, key=lambda x: str(x["key"]))
        quota = 50 if ds == "wiki" else 60
        step = max(1, len(rows_sorted) // quota)
        picked = rows_sorted[::step][:quota]
        pilot.extend(picked)
        print(f"[pilot] {ds:16s} | {lang} | picked {len(picked):3d} / {len(rows_sorted):4d}")

    out_path = HCM_DIR / "pilot_eval.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for r in pilot:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[pilot] Total pilot items: {len(pilot)} -> {out_path}")


if __name__ == "__main__":
    HCM_DIR.mkdir(parents=True, exist_ok=True)
    prepare_shots()
    units = prepare_sentence_units()
    build_statistical_human_lexicon(units)
    prepare_pilot_split()
