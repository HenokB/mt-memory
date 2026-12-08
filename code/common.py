from __future__ import annotations

import json
import os
import unicodedata
import zlib
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "memory_exp"
OUT = ROOT / "outputs" / "memory_exp"
WIKI = ROOT / "data" / "Wiki-Data-main"
WIKI_MEM = ROOT / "data" / "corrections"
FLORES = Path(os.environ.get("FLORES_DIR", str(ROOT / "data" / "flores200")))
MODELS = Path(os.environ.get("MODELS_DIR", "/scratch/henok24/models"))
AFRIDOC = Path(os.environ.get("AFRIDOC_DIR", "/scratch/henok24/datasets/AfriDocMT/data/sentence"))
SCRIPTS = Path(os.environ.get("SCRIPTS_DIR", str(ROOT / "code")))
LEGACY_ITEMS = ROOT / "data" / "eval_items.jsonl"
LEGACY_PRED = ROOT / "outputs" / "prompt_vs_mt" / "preds"
COMET_CKPT = MODELS / "ssa-comet-mtl-final" / "checkpoints" / "model.ckpt"
ENCODER = Path(os.environ.get("AFRO_XLMR_DIR", "/scratch/henok24/.cache/huggingface/hub/models--Davlan--afro-xlmr-large-114L"))

CONDITIONS = ("A", "B", "C", "D", "Dj")
WIKI_LANGS = ("hau", "ibo", "swa", "yor", "zul")
LANGS = {
    "hau": {"name": "Hausa", "flores": "hau_Latn", "nllb": "hau_Latn"},
    "ibo": {"name": "Igbo", "flores": "ibo_Latn", "nllb": "ibo_Latn"},
    "swa": {"name": "Swahili", "flores": "swh_Latn", "nllb": "swh_Latn"},
    "yor": {"name": "Yoruba", "flores": "yor_Latn", "nllb": "yor_Latn"},
    "zul": {"name": "Zulu", "flores": "zul_Latn", "nllb": "zul_Latn"},
    "amh": {"name": "Amharic", "flores": "amh_Ethi", "nllb": "amh_Ethi"},
}
WIKI_FILES = {
    "hau": "WikiPairwiseHausaNEW_non_filtered_clean.csv",
    "ibo": "WikiPairwiseIgbo_non_filtered_clean.csv",
    "swa": "WikiPairwiseSwahili_non_filtered_clean.csv",
    "yor": "WikiPairwiseYoruba_non_filtered_clean.csv",
    "zul": "WikiPairwiseZulu_non_filtered_clean.csv",
}
QWEN_BASE = MODELS / "Qwen3.5-4B-Base"
JUDGE_MODEL = MODELS / "Qwen3.5-4B"
EMBED_MODEL = MODELS / "Qwen3-Embedding-0.6B"
NLLB_MODEL = MODELS / "nllb-200-1.3B"


def offline() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"


def read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def read_jsonl_glob(directory: Path, pattern: str) -> list[dict]:
    if not directory.is_dir():
        return []
    rows = []
    for path in sorted(directory.glob(pattern)):
        rows.extend(read_jsonl(path))
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def append_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()


def fold(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text or "")
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn").casefold()


def clip_words(text: str, limit: int) -> str:
    parts = (text or "").split()
    if len(parts) <= limit:
        return (text or "").strip()
    return " ".join(parts[:limit]) + " ..."


def read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def shard_rows(rows: list[dict], shard: int, nshards: int, limit: int, key: str = "segment_id") -> list[dict]:
    if limit:
        rows = rows[:limit]
    if nshards <= 1:
        return rows
    return [row for row in rows if zlib.crc32(str(row[key]).encode()) % nshards == shard]


def condition_paths(directory: Path, condition: str) -> list[Path]:
    if not directory.is_dir():
        return []
    return sorted(directory.glob(f"{condition}.shard*.jsonl")) + sorted(directory.glob(f"{condition}.seed.jsonl"))


def predictions_for(spec: Path, condition: str | None = None) -> dict[str, str]:
    if condition is not None:
        paths = condition_paths(spec, condition)
    elif spec.is_file():
        paths = [spec]
    else:
        paths = sorted(spec.glob("*.jsonl"))
    found = {}
    for path in paths:
        for row in read_jsonl(path):
            found[row["key"]] = row.get("prediction") or ""
    return found


def done_keys(model: str, condition: str) -> set[str]:
    keys = set()
    for path in condition_paths(OUT / "preds" / model, condition):
        for row in read_jsonl(path):
            if row.get("key"):
                keys.add(row["key"])
    return keys


def group_by(rows: list[dict], key: str) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped
