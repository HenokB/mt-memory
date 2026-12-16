from __future__ import annotations

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path

CONDITIONS = ('none', 'sentence', 'terms', 'both')


def read(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding='utf-8-sig').splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f'{path}:{number}: invalid JSON') from exc
    return rows


def write(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')


def canonical(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def tokens(text):
    return re.findall(r'\w+', canonical(text))


def validate(rows, reference=True):
    ids = set()
    for row in rows:
        for field in ('id', 'lang', 'source', 'target') if reference else ('id', 'lang', 'source'):
            if not isinstance(row.get(field), str) or not row[field].strip():
                raise ValueError(f'Missing/non-text {field}: {row.get("id")}')
        key = (row['lang'], row['id'])
        if key in ids:
            raise ValueError(f'Duplicate language/id: {key}')
        ids.add(key)


def eligible(memory, query, exclude_documents=True):
    if memory['lang'] != query['lang'] or memory['id'] == query['id']:
        return False
    if canonical(memory['source']) == canonical(query['source']):
        return False
    return not (exclude_documents and query.get('document_id') and
                memory.get('document_id') == query['document_id'])


def phrase_present(phrase, text):
    return bool(re.search(r'(?<!\w)' + re.escape(canonical(phrase)) + r'(?!\w)', canonical(text)))


def validate_terms(memory, candidates):
    accepted = []
    for term in candidates:
        if not all(isinstance(term.get(k), str) and term[k].strip() for k in ('source', 'target')):
            continue
        if term.get('scope') not in ('universal', 'contextual'):
            continue
        if term['scope'] == 'contextual' and not term.get('context', '').strip():
            continue
        if phrase_present(term['source'], memory['source']) and phrase_present(term['target'], memory['target']):
            accepted.append({**term, 'memory_id': memory['id'], 'lang': memory['lang'],
                             'validation': 'substring-only-not-human-alignment'})
    return accepted


def bm25(query, documents):
    docs = [tokens(d) for d in documents]
    avg = sum(map(len, docs)) / max(len(docs), 1)
    frequencies = Counter(word for doc in docs for word in set(doc))
    output = []
    for doc in docs:
        count = Counter(doc)
        score = 0.0
        for word in set(tokens(query)):
            df = frequencies[word]
            idf = math.log(1 + (len(docs) - df + .5) / (df + .5))
            tf = count[word]
            score += idf * tf * 2.5 / (tf + 1.5 * (.25 + .75 * len(doc) / (avg or 1)))
        output.append(score)
    return output


def hybrid_rank(dense, lexical):
    # Reciprocal rank fusion avoids mixing incompatible cosine/BM25 scales.
    n = len(dense)
    result = [0.0] * n
    for scores in (dense, lexical):
        if not any(scores):
            continue
        for rank, index in enumerate(sorted(range(n), key=lambda i: (-scores[i], i)), 1):
            result[index] += 1 / (60 + rank)
    return sorted(range(n), key=lambda i: (-result[i], i))


def prompt(query, shots, memories, terms, condition):
    if condition not in CONDITIONS:
        raise ValueError(condition)
    lines = [f'Translate English into {query["lang_name"]}. Output only the translation.']
    for shot in shots:
        lines += [f'English: {shot["source"]}', f'Translation: {shot["target"]}']
    if condition in ('sentence', 'both') and memories:
        lines.append('Relevant earlier human-corrected examples. Do not copy unrelated facts:')
        for memory in memories:
            lines += [f'English: {memory["source"]}', f'Translation: {memory["target"]}']
    if condition in ('terms', 'both') and terms:
        lines.append('Candidate terminology. Use only if its meaning fits the current sentence:')
        for term in terms:
            lines.append(f'{term["source"]} => {term["target"]}; scope={term["scope"]}; context={term.get("context", "")}')
    return '\n'.join(lines + [f'English: {query["source"]}', 'Translation:'])


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
