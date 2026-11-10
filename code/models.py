from __future__ import annotations

import sys
from pathlib import Path

import torch

from common import (
    EMBED_MODEL,
    JUDGE_MODEL,
    MODELS,
    NLLB_MODEL,
    QWEN_BASE,
    SCRIPTS,
    append_jsonl,
    clip_words,
    offline,
)


def gemma_spec() -> tuple[Path, str]:
    pt = MODELS / "gemma-3-4b-pt"
    it = MODELS / "gemma-3-4b-it"
    weights = list(pt.glob("*.safetensors")) + list(pt.glob("*.safetensors.index.json"))
    if (pt / "config.json").is_file() and weights:
        return pt, "google/gemma-3-4b-pt"
    if (it / "config.json").is_file():
        return it, "google/gemma-3-4b-it"
    raise SystemExit(f"Gemma weights are not on disk: {pt}")


def resolve_model(name: str) -> tuple[Path, str]:
    if name == "qwen":
        return QWEN_BASE, "Qwen/Qwen3.5-4B-Base"
    if name == "gemma":
        return gemma_spec()
    if name == "judge":
        return JUDGE_MODEL, "Qwen/Qwen3.5-4B"
    raise SystemExit(name)


def load_causal(path: Path):
    offline()
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    errors = []
    model = None
    for loader in ("causal", "image", "gemma"):
        try:
            if loader == "causal":
                model = AutoModelForCausalLM.from_pretrained(
                    path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, local_files_only=True
                )
            elif loader == "image":
                from transformers import AutoModelForImageTextToText

                model = AutoModelForImageTextToText.from_pretrained(
                    path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True, local_files_only=True
                )
            else:
                from transformers import Gemma3ForConditionalGeneration

                model = Gemma3ForConditionalGeneration.from_pretrained(
                    path, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True
                )
            break
        except Exception as exc:
            errors.append(f"{loader}: {type(exc).__name__}: {exc}")
            model = None
    if model is None:
        raise SystemExit("could not load " + str(path) + "\n" + "\n".join(errors[-3:]))
    model.eval()
    return model, tokenizer


def clean_translation(text: str, lang_name: str, source: str) -> str:
    body = text or ""
    for junk in ("<|endoftext|>", "<|im_end|>", "<|im_start|>"):
        body = body.replace(junk, "\n")
    if "</think>" in body:
        body = body.split("</think>", 1)[-1]
    elif "<think>" in body:
        before, after = body.split("<think>", 1)
        body = before if before.strip() else after
    sys.path.insert(0, str(SCRIPTS))
    try:
        from eval_flores_5shot import postprocess_translation

        cleaned = postprocess_translation(body, lang_name, source)
        if cleaned.strip():
            return cleaned.strip()
    except Exception:
        pass
    for stop in ("\nEnglish:", f"\n{lang_name}:", "\n\n"):
        if stop in body:
            body = body.split(stop, 1)[0]
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    return lines[0] if lines else ""


def generate_texts(model, tokenizer, prompts: list[str], max_new: int) -> list[str]:
    encoded = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048)
    encoded = {key: value.to(model.device) for key, value in encoded.items() if key in {"input_ids", "attention_mask"}}
    input_length = encoded["input_ids"].shape[1]
    kwargs = {
        "max_new_tokens": max_new,
        "do_sample": False,
        "pad_token_id": tokenizer.pad_token_id or tokenizer.eos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    with torch.inference_mode():
        try:
            generated = model.generate(**encoded, repetition_penalty=1.12, no_repeat_ngram_size=3, **kwargs)
        except Exception:
            generated = model.generate(**encoded, **kwargs)
    return [tokenizer.decode(generated[index, input_length:], skip_special_tokens=False) for index in range(generated.shape[0])]


def generate_resilient(model, tokenizer, prompts: list[str], max_new: int) -> list[str]:
    try:
        return generate_texts(model, tokenizer, prompts, max_new)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        texts = []
        for prompt in prompts:
            texts.extend(generate_texts(model, tokenizer, [prompt], max_new))
        return texts


def chat_prompt(tokenizer, user_text: str) -> str:
    messages = [{"role": "user", "content": user_text}]
    try:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except Exception:
        return "<|im_start|>user\n" + user_text + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def clean_reply(text: str, limit: int) -> str:
    body = (text or "").split("</think>")[-1]
    for junk in ("<|im_end|>", "<|im_start|>", "<|endoftext|>"):
        body = body.replace(junk, " ")
    return " ".join(body.split())[:limit]


def generate_nllb(rows: list[dict], out: Path, tag: str) -> None:
    offline()
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    if not rows:
        return
    print(f"[nllb {tag}] generating {len(rows)}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(NLLB_MODEL, local_files_only=True)
    model = AutoModelForSeq2SeqLM.from_pretrained(NLLB_MODEL, dtype=torch.bfloat16, device_map="cuda:0", local_files_only=True)
    model.eval()
    forced = tokenizer.convert_tokens_to_ids("amh_Ethi")
    tokenizer.src_lang = "eng_Latn"
    for start in range(0, len(rows), 16):
        batch = rows[start : start + 16]
        encoded = tokenizer([row["english"] for row in batch], return_tensors="pt", padding=True, truncation=True, max_length=384)
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.inference_mode():
            generated = model.generate(**encoded, forced_bos_token_id=forced, max_new_tokens=192, num_beams=4)
        hyps = [text.strip() for text in tokenizer.batch_decode(generated, skip_special_tokens=True)]
        append_jsonl(out, [{"segment_id": row["segment_id"], "mt": hyp} for row, hyp in zip(batch, hyps)])
        done = min(start + 16, len(rows))
        if done == 16 or done == len(rows) or done % 160 == 0:
            print(f"[nllb {tag}] {done}/{len(rows)}", flush=True)


def load_embedder():
    offline()
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(EMBED_MODEL, local_files_only=True)
    tokenizer.padding_side = "right"
    model = AutoModel.from_pretrained(EMBED_MODEL, dtype=torch.bfloat16, local_files_only=True)
    model.to("cuda").eval()
    return model, tokenizer


def embed_texts(model, tokenizer, texts: list[str]) -> torch.Tensor:
    vectors = []
    for start in range(0, len(texts), 32):
        batch = [clip_words(text, 160) for text in texts[start : start + 32]]
        encoded = tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=256)
        encoded = {key: value.to(model.device) for key, value in encoded.items()}
        with torch.inference_mode():
            hidden = model(**encoded).last_hidden_state
        last = encoded["attention_mask"].sum(dim=1) - 1
        picked = hidden[torch.arange(hidden.shape[0], device=hidden.device), last]
        vectors.append(torch.nn.functional.normalize(picked.float(), dim=-1).cpu())
    if not vectors:
        return torch.empty(0, 0)
    return torch.cat(vectors, dim=0)
