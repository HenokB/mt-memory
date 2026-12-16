"""Adapt input loading only; execute the upstream December 8 compiler unchanged."""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = Path(__file__).parent / 'upstream'


def prepare(output, limit):
    rows = []
    for lang, name in [('tur', 'Turkish'), ('ukr', 'Ukrainian'), ('vie', 'Vietnamese')]:
        path = ROOT / 'data/audited/medium' / lang / 'memory.jsonl'
        records = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]
        if limit:
            records = records[:limit]
        for r in records:
            rows.append({'segment_id': r['id'], 'lang': lang, 'lang_name': name,
                'domain': 'divemt', 'english': r['source'], 'mt': r['mt'], 'he_clean': r['target']})
    output.mkdir(parents=True, exist_ok=True)
    payload = ''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows)
    dest = output / 'compile_inputs.jsonl'
    if dest.exists() and dest.read_text(encoding='utf-8') != payload:
        raise ValueError('Input changed: choose a new output directory to avoid stale resume data')
    dest.write_text(payload, encoding='utf-8')
    manifest = {'upstream_commit': '2a00bc65', 'input_sha256': hashlib.sha256(payload.encode()).hexdigest(),
        'rows': len(rows), 'limit_per_language': limit,
        'prompt_and_generation': 'unchanged upstream gemma31b',
        'target_stopwords': 'No new target stopword lists: upstream defaults to empty for these languages.',
        'files': {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in UPSTREAM.glob('*.py')}}
    (output / 'replication-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--limit-per-language', type=int, default=0)
    p.add_argument('--prepare-only', action='store_true')
    p.add_argument('--compiler', choices=['gemma31b', 'qwen27b', 'qwen4b_self'], default='gemma31b')
    p.add_argument('--shard-idx', type=int, default=0)
    p.add_argument('--num-shards', type=int, default=1)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--merge-only', action='store_true')
    args = p.parse_args()
    if not 0 <= args.shard_idx < args.num_shards:
        p.error('Require 0 <= shard-idx < num-shards')
    args.output = args.output.resolve()
    if args.prepare_only:
        prepare(args.output, args.limit_per_language)
        return
    if not (args.output / 'compile_inputs.jsonl').exists():
        p.error('Run --prepare-only first')
    sys.path.insert(0, str(UPSTREAM))
    prep = importlib.import_module('hcm_prep')
    prep.HCM_DIR = args.output
    prep.LANG_META.update({k: {'name': n} for k, n in [('tur','Turkish'),('ukr','Ukrainian'),('vie','Vietnamese')]})
    compiler = importlib.import_module('hcm_llm_compile')
    compiler.HCM_DIR = args.output
    # Transformers 5 may auto-fetch optional Hub kernels after loading weights.
    # Use the built-in implementation for offline cluster execution instead.
    from types import SimpleNamespace
    original_loader = compiler.AutoModelForCausalLM.from_pretrained
    compiler.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=lambda *a, **kw: original_loader(*a, **dict(kw, use_kernels=False)))
    if args.merge_only:
        compiler.aggregate_compiled_bcus(args.compiler)
    else:
        compiler.run_shard(args.compiler, args.shard_idx, args.num_shards, args.batch_size)
        if args.num_shards == 1:
            compiler.aggregate_compiled_bcus(args.compiler)


if __name__ == '__main__':
    main()
