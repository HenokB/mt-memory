"""Ingest post-edit corpora into the HCM memory schema for new languages.

Supported sources (planned / partial):
  - wikimedia_cx : Wikimedia Content Translation dumps (source / mt / user)
                   https://dumps.wikimedia.org/other/contenttranslation/
  - qt21_ape     : WMT/QT21 APE triplets (EN-DE IT domain, EN-RU)
  - afridoc      : AfriDoc-MT train diffs (already used for Amharic)
  - eloirghi     : AfricaNLP Wikipedia preference post-edits (current 5 langs)

Output schema (one JSONL row per memory unit):
  {
    "lang": "deu",
    "source": "...",          # English (or src) text
    "mt": "...",              # draft MT (optional)
    "he": "...",              # human-approved / post-edited target
    "domain": "wiki-cx",
    "segment_id": "...",
    "parent_segment_id": "...",
    "meta": {...}
  }

Term-memory compilation reuses hcm_llm_compile.py once units exist.
"""
from __future__ import annotations

import argparse
import gzip
import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "data" / "postedits"

# Priority language packs for expansion (high-resource + additional African)
DEFAULT_LANG_PACKS = {
    # High-resource CX / APE candidates
    "deu": {"name": "German", "flores": "deu_Latn", "sources": ["wikimedia_cx", "qt21_ape"]},
    "fra": {"name": "French", "flores": "fra_Latn", "sources": ["wikimedia_cx"]},
    "spa": {"name": "Spanish", "flores": "spa_Latn", "sources": ["wikimedia_cx"]},
    "ita": {"name": "Italian", "flores": "ita_Latn", "sources": ["wikimedia_cx"]},
    "rus": {"name": "Russian", "flores": "rus_Cyrl", "sources": ["wikimedia_cx", "qt21_ape"]},
    "por": {"name": "Portuguese", "flores": "por_Latn", "sources": ["wikimedia_cx"]},
    "zho": {"name": "Chinese", "flores": "zho_Hans", "sources": ["wikimedia_cx"]},
    "ind": {"name": "Indonesian", "flores": "ind_Latn", "sources": ["wikimedia_cx"]},
    # Additional African / low-resource CX-friendly targets
    "som": {"name": "Somali", "flores": "som_Latn", "sources": ["wikimedia_cx"]},
    "kin": {"name": "Kinyarwanda", "flores": "kin_Latn", "sources": ["wikimedia_cx"]},
    "orm": {"name": "Oromo", "flores": "orm_Latn", "sources": ["wikimedia_cx"]},
}


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").replace("\xa0", " ")).strip()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def ingest_qt21_triplet_dir(src_dir: Path, lang: str, domain: str = "qt21-it") -> list[dict]:
    """Read WMT APE-style src / mt / pe files (one sentence per line)."""
    src = (src_dir / "src").read_text(encoding="utf-8").splitlines() if (src_dir / "src").exists() else []
    # common alternate names
    for name in ["source", "src.txt"]:
        if not src and (src_dir / name).exists():
            src = (src_dir / name).read_text(encoding="utf-8").splitlines()
    mt = []
    for name in ["mt", "pe.mt", "target", "tgt"]:
        if (src_dir / name).exists():
            mt = (src_dir / name).read_text(encoding="utf-8").splitlines()
            break
    pe = []
    for name in ["pe", "postedit", "ref", "reference"]:
        if (src_dir / name).exists():
            pe = (src_dir / name).read_text(encoding="utf-8").splitlines()
            break
    n = min(len(src), len(pe)) if pe else 0
    rows = []
    for i in range(n):
        he = _norm_ws(pe[i])
        en = _norm_ws(src[i])
        draft = _norm_ws(mt[i]) if i < len(mt) else ""
        if not en or not he or en == he:
            continue
        if draft and draft == he:
            # keep only real edits when MT is present
            continue
        rows.append(
            {
                "lang": lang,
                "source": en,
                "mt": draft,
                "he": he,
                "domain": domain,
                "segment_id": f"{domain}:{lang}:{i}",
                "parent_segment_id": f"{domain}:{lang}:{i}",
                "meta": {"source_corpus": "qt21_ape"},
            }
        )
    return rows


def ingest_cx_tmx(path: Path, src_lang: str, tgt_lang: str, max_units: int | None = None) -> list[dict]:
    """Best-effort TMX reader for Wikimedia CX dumps (source / mt / user when present).

    CX TMX variants differ; we keep units where source != user and both are non-empty.
    """
    open_fn = gzip.open if str(path).endswith(".gz") else open
    rows: list[dict] = []
    with open_fn(path, "rt", encoding="utf-8", errors="ignore") as f:
        # Stream parse to avoid loading huge dumps fully
        context = ET.iterparse(f, events=("end",))
        for _event, elem in context:
            if not elem.tag.endswith("tu"):
                continue
            texts: dict[str, str] = {}
            for tuv in elem:
                if not tuv.tag.endswith("tuv"):
                    continue
                lang = tuv.attrib.get("{http://www.w3.org/XML/1998/namespace}lang") or tuv.attrib.get("lang") or ""
                seg = ""
                for child in tuv:
                    if child.tag.endswith("seg"):
                        seg = _norm_ws("".join(child.itertext()))
                if lang and seg:
                    texts[lang.lower()] = seg
            # Prefer explicit props when present
            props = {}
            for child in elem:
                if child.tag.endswith("prop"):
                    props[(child.attrib.get("type") or "").lower()] = _norm_ws("".join(child.itertext()))

            en = texts.get(src_lang.lower()) or props.get("source") or ""
            he = texts.get(tgt_lang.lower()) or props.get("user") or props.get("target") or ""
            mt = props.get("mt") or ""
            if not en or not he:
                elem.clear()
                continue
            if _norm_ws(en) == _norm_ws(he):
                elem.clear()
                continue
            if mt and _norm_ws(mt) == _norm_ws(he):
                elem.clear()
                continue
            sid = props.get("translationid") or props.get("id") or f"cx:{tgt_lang}:{len(rows)}"
            rows.append(
                {
                    "lang": tgt_lang,
                    "source": en,
                    "mt": mt,
                    "he": he,
                    "domain": "wiki-cx",
                    "segment_id": str(sid),
                    "parent_segment_id": str(sid),
                    "meta": {"source_corpus": "wikimedia_cx", "path": str(path.name)},
                }
            )
            elem.clear()
            if max_units and len(rows) >= max_units:
                break
    return rows


def cmd_list_packs(_: argparse.Namespace) -> None:
    for code, meta in DEFAULT_LANG_PACKS.items():
        print(f"{code}\t{meta['name']}\tflores={meta['flores']}\tsources={','.join(meta['sources'])}")


def cmd_ingest_qt21(args: argparse.Namespace) -> None:
    rows = ingest_qt21_triplet_dir(Path(args.src_dir), lang=args.lang, domain=args.domain)
    out = OUT_DIR / args.lang / f"memories_{args.domain}.jsonl"
    write_jsonl(out, rows)
    print(f"[postedits] wrote {len(rows)} units -> {out}")


def cmd_ingest_cx(args: argparse.Namespace) -> None:
    rows = ingest_cx_tmx(Path(args.tmx), src_lang=args.src_lang, tgt_lang=args.lang, max_units=args.max_units)
    out = OUT_DIR / args.lang / "memories_wiki_cx.jsonl"
    write_jsonl(out, rows)
    print(f"[postedits] wrote {len(rows)} units -> {out}")


def cmd_summary(_: argparse.Namespace) -> None:
    if not OUT_DIR.exists():
        print("[postedits] no data yet under data/postedits/")
        return
    for lang_dir in sorted(OUT_DIR.iterdir()):
        if not lang_dir.is_dir():
            continue
        for path in sorted(lang_dir.glob("memories_*.jsonl")):
            n = sum(1 for _ in open(path, encoding="utf-8") if _.strip())
            print(f"{lang_dir.name}\t{path.name}\t{n}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("list-packs", help="List recommended expansion language packs")
    p.set_defaults(func=cmd_list_packs)

    p = sub.add_parser("ingest-qt21", help="Ingest a QT21/WMT APE triplet directory")
    p.add_argument("--src_dir", required=True)
    p.add_argument("--lang", required=True, help="Target lang code, e.g. deu / rus")
    p.add_argument("--domain", default="qt21-it")
    p.set_defaults(func=cmd_ingest_qt21)

    p = sub.add_parser("ingest-cx", help="Ingest a Wikimedia CX TMX (.tmx or .tmx.gz)")
    p.add_argument("--tmx", required=True)
    p.add_argument("--lang", required=True, help="Target lang code")
    p.add_argument("--src_lang", default="en")
    p.add_argument("--max_units", type=int, default=None)
    p.set_defaults(func=cmd_ingest_cx)

    p = sub.add_parser("summary", help="Summarize ingested post-edit banks")
    p.set_defaults(func=cmd_summary)

    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    args.func(args)


if __name__ == "__main__":
    main()
