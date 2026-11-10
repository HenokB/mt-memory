from __future__ import annotations

import json

import sacrebleu
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from common import FLORES, MODELS, ROOT, WIKI_MEM, fold

TARGETS = {
    "qwen": MODELS / "Qwen3.5-4B-Base",
    "gemma": MODELS / "gemma-3-4b-pt",
}
EXAMPLE_ID = "1643589/2"
PROBES = [
    {"id": "same-sentence", "english": None, "want_approved": True},
    {"id": "transfer-race", "english": "She won the 1500 metres event in Nairobi.", "want_approved": True},
    {"id": "refuse-event", "english": "The explosion was a tragic event.", "want_approved": False},
    {"id": "unrelated", "english": "Local schools closed for the holiday on Friday.", "want_approved": False},
]
RULE = (
    'Use this correction only when the English word refers to a race or contest: '
    'render that span as "{approved}", not "{draft}".'
)


def load_example() -> dict:
    for line in (WIKI_MEM / "yor.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item["segment_id"] == EXAMPLE_ID:
            return item
    raise FileNotFoundError(EXAMPLE_ID)


def prompt(shots: list[tuple[str, str]], source: str, rule: str | None) -> str:
    lines = ["Translate each English line into Yoruba. For the final line, write only the Yoruba translation.", ""]
    for src, tgt in shots:
        lines.extend([f"English: {src}", f"Yoruba: {tgt}", ""])
    if rule:
        lines.extend([rule, ""])
    lines.extend([f"English: {source}", "Yoruba:"])
    return "\n".join(lines)


def generate(model, tokenizer, text: str) -> str:
    encoded = {key: value.to(model.device) for key, value in tokenizer(text, return_tensors="pt").items()}
    input_length = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            max_new_tokens=128,
            do_sample=False,
            repetition_penalty=1.12,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    body = tokenizer.decode(generated[0, input_length:], skip_special_tokens=True)
    for stop in ("\nEnglish:", "\nYoruba:", "\n\n"):
        if stop in body:
            body = body.split(stop, 1)[0]
    return body.strip().splitlines()[0].strip() if body.strip() else ""


def run_smoke(model_name: str) -> None:
    path = TARGETS[model_name]
    if not path.is_dir():
        raise SystemExit(f"missing model: {path}")
    example = load_example()
    span = next(item for item in example["spans"] if item["kind"] == "lexical" and item["approved"] == "idije")
    english = (FLORES / "dev" / "eng_Latn.dev").read_text(encoding="utf-8").splitlines()
    yoruba = (FLORES / "dev" / "yor_Latn.dev").read_text(encoding="utf-8").splitlines()
    shots = list(zip(english[:5], yoruba[:5]))
    rule = RULE.format(approved=span["approved"], draft=span["draft"])
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    if model_name == "gemma":
        from transformers import Gemma3ForConditionalGeneration

        model = Gemma3ForConditionalGeneration.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    else:
        try:
            model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, local_files_only=True)
        except Exception:
            from transformers import AutoModelForImageTextToText

            model = AutoModelForImageTextToText.from_pretrained(path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, local_files_only=True)
    model.eval()
    rows = []
    for probe in PROBES:
        source = example["english"] if probe["english"] is None else probe["english"]
        reference = example["he"] if probe["id"] == "same-sentence" else ""
        for condition, extra in (("A-base", None), ("D-rule", rule)):
            hypothesis = generate(model, tokenizer, prompt(shots, source, extra))
            chrf = round(sacrebleu.sentence_chrf(hypothesis, [reference], word_order=2).score, 2) if reference else None
            row = {
                "id": probe["id"],
                "condition": condition,
                "hypothesis": hypothesis,
                "contains_approved": fold(span["approved"]) in fold(hypothesis),
                "contains_draft": fold(span["draft"]) in fold(hypothesis),
                "chrf_vs_he": chrf,
            }
            rows.append(row)
            print(f"{row['id']:16} {condition:8} approved={row['contains_approved']} draft={row['contains_draft']} chrf={chrf}", flush=True)
            print(f"  {hypothesis}", flush=True)
    out = ROOT / "outputs" / f"smoke_{model_name}.json"
    out.write_text(json.dumps({"segment_id": EXAMPLE_ID, "span": span, "rule": rule, "rows": rows}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {out}", flush=True)
