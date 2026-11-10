from common import clip_words
from data import lexical_spans


def translation_prompt(item: dict, shots: list[tuple[str, str]], block: str) -> str:
    lang_name = item["lang_name"]
    lines = [
        f"Translate each English line into {lang_name}. For the final line, write only the {lang_name} translation.",
        "",
    ]
    for source, target in shots:
        lines.extend([f"English: {source}", f"{lang_name}: {target}", ""])
    if block:
        lines.extend([block, ""])
    lines.extend([f"English: {item['source']}", f"{lang_name}:"])
    return "\n".join(lines)


def memory_block(item: dict, condition: str, hits: list[dict], memories: dict[str, dict], rules: dict[str, str]) -> str:
    if condition == "A" or not hits:
        return ""
    lang_name = item["lang_name"]
    chosen = []
    for hit in hits:
        memory = memories.get(hit["segment_id"])
        if memory is None:
            continue
        spans = lexical_spans(memory)
        if condition in {"C", "D", "Dj"} and not spans:
            continue
        chosen.append((memory, spans))
        if len(chosen) == 3:
            break
    if not chosen:
        return ""
    if condition == "B":
        lines = [
            "Corrected sentence pairs from earlier human feedback. "
            "Use a pair only when the new English sentence is about the same fact.",
        ]
        for memory, _ in chosen:
            lines.append(f"English: {clip_words(memory['english'], 50)}")
            lines.append(f"{lang_name}: {clip_words(memory['he'], 50)}")
        return "\n".join(lines)
    if condition == "C":
        lines = [
            "Terminology glossary. Apply a replacement whenever the words match. There is no extra context restriction.",
        ]
        seen = set()
        for _, spans in chosen:
            for span in spans[:2]:
                pair = (span["draft"], span["approved"])
                if pair in seen:
                    continue
                seen.add(pair)
                lines.append(f'- write "{span["approved"]}" instead of "{span["draft"]}"')
        return "\n".join(lines) if len(lines) > 1 else ""
    lines = [
        "Context-scoped correction rules. Apply a rule only when the new sentence matches its context. "
        "If the meaning differs, ignore the rule.",
    ]
    for memory, spans in chosen:
        rule = rules.get(memory["segment_id"]) or (
            f'Only in a context like "{clip_words(memory["english"], 24)}": '
            f'write "{spans[0]["approved"]}" instead of "{spans[0]["draft"]}".'
        )
        change = "; ".join(f'"{span["draft"]}" -> "{span["approved"]}"' for span in spans[:2])
        lines.append(f"- {rule} Concrete change: {change}.")
    return "\n".join(lines)


def oracle_block(item: dict) -> str:
    lines = ["These changes are the human correction for this English sentence. Apply every change."]
    for span in item["gold_spans"][:4]:
        lines.append(f'- write "{span["approved"]}" instead of "{span["draft"]}"')
    return "\n".join(lines)


def judge_user(item: dict, swapped: bool) -> str:
    machine = f"Machine translation:\n{clip_words(item['mt'], 120)}"
    human = f"Human post-edit:\n{clip_words(item['he'], 120)}"
    blocks = f"{human}\n\n{machine}" if swapped else f"{machine}\n\n{human}"
    return (
        f"You are comparing two {item['lang_name']} translations of one English sentence.\n"
        f"English: {clip_words(item['english'], 120)}\n\n"
        f"{blocks}\n\n"
        "Which is the better translation? Reply with exactly HUMAN or MACHINE."
    )


def rule_user(memory: dict) -> str:
    lines = "\n".join(
        f'- machine used "{span["draft"]}"; human uses "{span["approved"]}"' for span in lexical_spans(memory)[:3]
    )
    return (
        f"English source: {clip_words(memory['english'], 80)}\n\n"
        "A human changed these target-language spans:\n"
        f"{lines}\n\n"
        "Write one translation rule in English. Say when the correction applies and one case "
        "where it must not be applied. At most two sentences. Do not translate the source."
    )
