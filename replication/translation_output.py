"""Gemma format adapter v2: extract text already generated, never rewrite it.

Experimental alternative to the pinned upstream cleaner. Keep results separate.
"""
import re


def extract_gemma_v2(raw, lang_name):
    text = raw.replace('\r\n', '\n').strip()
    if text.startswith('<think>') and '</think>' in text:
        text = text.split('</think>', 1)[1].lstrip()
    if text.startswith('<|channel>thought') and '<channel|>' in text:
        text = text.split('<channel|>', 1)[1].lstrip()
    # A later thought/channel marker belongs to another turn, not this answer.
    stops = ['<turn|>', '<end_of_turn>', '<eos>', '<|im_end|>']
    end = min([text.index(s) for s in stops if s in text] or [len(text)])
    text = text[:end]
    preamble = re.compile(r'^(Here (?:are|is)\b|Ось кілька\b|İşte (?:metin|çeviri)|Dưới đây\b)', re.I)
    heading = re.compile(r'^(?:Варіант\s*\d|Варінт\s*\d|Option\s*\d|Variant\s*\d|Alternatif|Alternative)', re.I)
    for line in text.splitlines():
        line = line.strip().strip('*_').strip()
        if not line or preamble.match(line) or heading.match(line):
            continue
        for prefix in [lang_name + ':', 'Translation:', 'Output:']:
            if line.lower().startswith(prefix.lower()):
                line = line[len(prefix):].strip()
                break
        return line.strip('*_\" ').strip()
    return ''
