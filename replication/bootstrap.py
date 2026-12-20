"""Paired bootstrap over English documents for differences in mean COMET-22.

4B models come from the batch-size-1 rerun, Gemma models from their original runs.
Usage: python replication/bootstrap.py
"""
import collections
import json
import random
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CTRL = ROOT / 'outputs/controlled-repeat'
RUNS = {
    'qwen4b_base': CTRL, 'qwen4b_it': CTRL, 'afriqwen4b_base': CTRL, 'afriqwen4b_it': CTRL,
    'afriqwen9b_base': CTRL, 'afriqwen9b_it_v1': CTRL,
    'gemma12b_it': ROOT / 'outputs/diagnostics/gemma12b-parser-v2/full',
    'gemma31b_base': ROOT / 'outputs/replication-medium/full',
}
PAIRS = [('sent', 'B_gated', 'A_clean'), ('terms', 'C_terms_gemma31b', 'A_clean'),
         ('both', 'HCM_gemma31b', 'A_clean'), ('flores8', 'A_flores8', 'A_clean'),
         ('sent_vs_8', 'B_gated', 'A_flores8'), ('five_vs_zero', 'A_clean', 'A_zero'),
         ('sent_vs_zero', 'B_gated', 'A_zero')]


def scores(model, condition):
    path = RUNS[model] / f'{model}__{condition}' / 'metrics-comet22.json'
    return {x['key']: x for x in json.loads(path.read_text(encoding='utf-8'))['per_item']}


def interval(diff, keys, samples=10000, seed=13):
    documents = collections.defaultdict(list)
    for key in keys:
        # one cluster per English document; its three translations are not independent
        english = re.sub(r'^\w+::|-pe\d-\d+$', '', key)
        documents[re.sub(r'-(tur|ukr|vie)-', '-', english)].append(diff[key])
    units = [(sum(v), len(v)) for v in documents.values()]
    rng = random.Random(seed)
    means = []
    for _ in range(samples):
        draw = rng.choices(units, k=len(units))
        means.append(sum(a for a, _ in draw) / sum(b for _, b in draw))
    means.sort()
    mean = sum(diff[k] for k in keys) / len(keys)
    return [mean, means[int(.025 * samples)], means[int(.975 * samples) - 1], len(units)]


def main():
    results = {}
    for model in RUNS:
        data = {c: scores(model, c) for c in {c for _, x, y in PAIRS for c in (x, y)}}
        for lang in ['tur', 'ukr', 'vie', 'all']:
            keys = [k for k, r in data['A_clean'].items() if lang in ('all', r['lang'])]
            for name, x, y in PAIRS:
                diff = {k: data[x][k]['comet22'] - data[y][k]['comet22'] for k in keys}
                results[f'{model}|{lang}|{name}'] = interval(diff, keys)
    (CTRL / 'bootstrap.json').write_text(json.dumps(results, indent=1), encoding='utf-8', newline='\n')
    for key, (mean, low, high, _) in results.items():
        if '|all|' in key:
            print(f'{key:34} {mean:+.4f} [{low:+.4f}, {high:+.4f}]')


if __name__ == '__main__':
    main()
