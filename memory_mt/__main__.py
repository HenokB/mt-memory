from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .core import (CONDITIONS, bm25, canonical, eligible, fingerprint, hybrid_rank,
                   phrase_present, prompt, read, validate, validate_terms, write)


class Generator:
    def __init__(self, config):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config['model'])
        self.model = AutoModelForCausalLM.from_pretrained(
            config['model'], torch_dtype=torch.bfloat16, device_map='auto').eval()

    def render(self, text):
        if self.config.get('chat', True):
            return self.tokenizer.apply_chat_template([{'role': 'user', 'content': text}],
                tokenize=False, add_generation_prompt=True)
        return text

    def size(self, text):
        return len(self.tokenizer(self.render(text), add_special_tokens=False)['input_ids'])

    def generate(self, text):
        import torch
        encoded = self.tokenizer(self.render(text), return_tensors='pt', add_special_tokens=False)
        encoded = {k: v.to(self.model.device) for k, v in encoded.items()}
        with torch.inference_mode():
            output = self.model.generate(**encoded, do_sample=False,
                max_new_tokens=self.config.get('max_new_tokens', 256),
                pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(output[0, encoded['input_ids'].shape[1]:], skip_special_tokens=True).strip()


def execute(config, dry=False, shard=0, nshards=1):
    if not 0 <= shard < nshards:
        raise ValueError('Require 0 <= shard < nshards')
    memories, queries, shots = [read(config[k]) for k in ('memory', 'evaluation', 'shots')]
    for rows in (memories, queries, shots):
        validate(rows)
    terms = read(config['terms']) if config.get('terms') else []
    # Reject fabricated/untraceable terms even when supplied by an external file.
    bank = {(m['lang'], m['id']): m for m in memories}
    checked = []
    for term in terms:
        memory = bank.get((term.get('lang'), term.get('memory_id')))
        if memory:
            checked.extend(validate_terms(memory, [term]))
    terms = checked
    run_hash = fingerprint({'config': config, 'memories': memories, 'evaluation': queries,
                            'shots': shots, 'terms': terms, 'dry_run': dry})
    out = Path(config['output']) / ('dry-run' if dry else 'generation') / run_hash[:16]
    out.mkdir(parents=True, exist_ok=True)
    manifest = out / f'manifest-{shard}.json'
    manifest.write_text(json.dumps({'hash': run_hash, 'config': config, 'dry_run': dry,
        'shard': shard, 'nshards': nshards}, indent=2), encoding='utf-8')
    path = out / f'predictions-{shard}.jsonl'
    done = {(r['lang'], r['id'], r['condition']) for r in read(path)} if path.exists() else set()
    embedder = generator = None
    if not dry:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(config['embedding_model'])
        generator = Generator(config)
    dense_cache = {}
    for qi, query in enumerate(queries):
        if qi % nshards != shard:
            continue
        selected_shots = [s for s in shots if s['lang'] == query['lang']][:config.get('shots_count', 5)]
        if len(selected_shots) != config.get('shots_count', 5):
            raise ValueError(f'Insufficient exemplars for {query["lang"]}')
        if any(not eligible(s, query, True) for s in selected_shots):
            raise ValueError('Evaluation overlap with fixed exemplars')
        candidates = [m for m in memories if eligible(m, query, config.get('exclude_documents', True))]
        lexical = bm25(query['source'], [m['source'] for m in candidates])
        dense = [0.0] * len(candidates)
        if embedder and candidates:
            import numpy as np
            missing = [m for m in candidates if (m['lang'], m['id']) not in dense_cache]
            if missing:
                vectors = embedder.encode([m['source'] for m in missing], normalize_embeddings=True)
                dense_cache.update({(m['lang'], m['id']): v for m, v in zip(missing, vectors)})
            q = embedder.encode_query([query['source']], normalize_embeddings=True)[0]
            dense = [float(np.dot(dense_cache[(m['lang'], m['id'])], q)) for m in candidates]
        picked = [candidates[i] for i in hybrid_rank(dense, lexical)[:config.get('neighbors', 3)]]
        allowed_ids = {m['id'] for m in candidates}
        matched = [t for t in terms if t['lang'] == query['lang'] and t['memory_id'] in allowed_ids
                   and phrase_present(t['source'], query['source'])][:config.get('max_terms', 12)]
        # Remove memory content uniformly until every condition fits; never drop fixed shots.
        while True:
            prompts = {c: prompt(query, selected_shots, picked, matched, c) for c in CONDITIONS}
            if not generator or max(generator.size(p) for p in prompts.values()) <= config.get('max_input_tokens', 4096):
                break
            if picked:
                picked.pop()
            elif matched:
                matched.pop()
            else:
                raise ValueError(f'Fixed prompt exceeds context budget: {query["id"]}')
        for condition, text in prompts.items():
            key = (query['lang'], query['id'], condition)
            if key in done:
                continue
            row = {'id': query['id'], 'lang': query['lang'], 'condition': condition,
                'reference': query['target'], 'prediction': None if dry else generator.generate(text),
                'prompt': text, 'retrieved_ids': [m['id'] for m in picked], 'term_count': len(matched),
                'run_hash': run_hash, 'retrieval': 'bm25-only-dry-run' if dry else 'dense-bm25-rrf'}
            with path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(row, ensure_ascii=False) + '\n')
                f.flush()
                os.fsync(f.fileno())
            done.add(key)
    print(out)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest='command', required=True)
    run = sub.add_parser('run')
    run.add_argument('config')
    run.add_argument('--dry-run', action='store_true')
    run.add_argument('--shard', type=int, default=0)
    run.add_argument('--nshards', type=int, default=1)
    extract = sub.add_parser('extract-terms')
    extract.add_argument('memory')
    extract.add_argument('output')
    extract.add_argument('--model', required=True)
    score = sub.add_parser('score')
    score.add_argument('directory')
    args = parser.parse_args()
    if args.command == 'run':
        execute(json.loads(Path(args.config).read_text(encoding='utf-8')), args.dry_run, args.shard, args.nshards)
    elif args.command == 'extract-terms':
        generator = Generator({'model': args.model, 'chat': True, 'max_new_tokens': 768})
        output = Path(args.output)
        existing = read(output) if output.exists() else []
        done = {(r['lang'], r['id']) for r in existing}
        for memory in read(args.memory):
            if (memory['lang'], memory['id']) in done:
                continue
            text = ('Extract reusable bilingual terms from this source and corrected target. '
                'Prefer corrections relative to MT. Skip punctuation and function words. '
                'Copy exact phrases. Return ONLY a JSON array of objects with source, target, '
                'scope (universal or contextual), context (required for contextual terms).\n'
                + json.dumps(memory, ensure_ascii=False))
            raw = generator.generate(text)
            try:
                candidates = json.loads(raw)
                if not isinstance(candidates, list) or any(not isinstance(t, dict) for t in candidates):
                    raise ValueError('Expected JSON object array')
                accepted = validate_terms(memory, candidates)
            except (ValueError, TypeError):
                raise ValueError(f'Invalid term extraction for {memory["id"]}: {raw[:200]}')
            existing.append({'id': memory['id'], 'lang': memory['lang'], 'terms': accepted, 'raw': raw})
            write(output, existing)
        write(str(output) + '.terms.jsonl', [t for r in existing for t in r['terms']])
    else:
        from sacrebleu.metrics import BLEU, CHRF
        from collections import defaultdict
        groups = defaultdict(list)
        seen = set()
        for p in Path(args.directory).glob('predictions-*.jsonl'):
            for r in read(p):
                if r['prediction'] is None:
                    raise ValueError('Cannot score dry-run outputs')
                key = (r['lang'], r['id'], r['condition'])
                if key in seen:
                    raise ValueError(f'Duplicate prediction {key}')
                seen.add(key)
                groups[(r['lang'], r['condition'])].append(r)
        for lang in {k[0] for k in groups}:
            sets = [{r['id'] for r in groups[(lang, c)]} for c in CONDITIONS]
            if any(s != sets[0] for s in sets):
                raise ValueError(f'Incomplete paired conditions for {lang}')
        summary = []
        for (lang, condition), rows in sorted(groups.items()):
            hyp, ref = [r['prediction'] for r in rows], [[r['reference'] for r in rows]]
            summary.append({'lang': lang, 'condition': condition, 'n': len(rows),
                'empty': sum(not h.strip() for h in hyp), 'bleu': BLEU().corpus_score(hyp, ref).score,
                'chrf++': CHRF(word_order=2).corpus_score(hyp, ref).score})
        write(Path(args.directory) / 'scores.jsonl', summary)
        print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
