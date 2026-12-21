"""Tables and article-clustered intervals for the African-language runs.

Reads metrics-africa.json written by score_africa.py. Intervals resample Wikipedia
articles (AfriDoc sentences are resampled singly) and use mean sentence-level chrF++,
so they differ slightly from the corpus-level scores in the tables.
Usage: python replication/africa_stats.py DIR OUT.json
"""
import collections
import json
import random
import sys
from pathlib import Path

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MODELS = ['qwen4b_base', 'qwen4b_it', 'afriqwen4b_base', 'afriqwen4b_it']
CONDS = ['A_zero', 'A_clean', 'A_flores8', 'B_gated', 'C_terms_gemma31b', 'HCM_gemma31b']
PAIRS = [('sent', 'B_gated', 'A_clean'), ('flores8', 'A_flores8', 'A_clean'), ('sent_vs_8', 'B_gated', 'A_flores8'),
         ('terms', 'C_terms_gemma31b', 'A_clean'), ('five_vs_zero', 'A_clean', 'A_zero'), ('sent_vs_zero', 'B_gated', 'A_zero')]
LANGS = ['hau', 'ibo', 'swa', 'yor', 'zul', 'amh']


def load(m, c):
    p = D / f'{m}__{c}' / 'metrics-africa.json'
    return json.loads(p.read_text(encoding='utf-8')) if p.exists() else None


def cluster(key):
    return key.split(':', 2)[2].split('/')[0] if key.startswith('wiki:') else key


def interval(diff, keys, n=5000, seed=13):
    groups = collections.defaultdict(list)
    for k in keys:
        groups[cluster(k)].append(diff[k])
    units = [(sum(v), len(v)) for v in groups.values()]
    rng, means = random.Random(seed), []
    for _ in range(n):
        draw = rng.choices(units, k=len(units))
        means.append(sum(a for a, _ in draw) / sum(b for _, b in draw))
    means.sort()
    return [sum(diff[k] for k in keys) / len(keys), means[int(.025 * n)], means[int(.975 * n) - 1], len(units)]


result = {'cells': {}, 'diffs': {}}
for m in MODELS:
    runs = {c: load(m, c) for c in CONDS}
    for c, r in runs.items():
        if r:
            for lang in LANGS:
                cells = [x for x in r['cells'] if x['lang'] == lang]
                n = sum(x['n'] for x in cells)
                result['cells'][f'{m}|{c}|{lang}'] = dict(
                    chrf=sum(x['chrf_plus_plus'] * x['n'] for x in cells) / n,
                    lid=sum(x['lid_accuracy'] * x['n'] for x in cells) / n,
                    empty=sum(x['empty'] for x in cells))
    items = {c: {i['key']: i for i in r['per_item']} for c, r in runs.items() if r}
    for name, x, y in PAIRS:
        if x not in items or y not in items:
            continue
        for lang in LANGS + ['wiki']:
            keys = [k for k, i in items[y].items() if (lang == 'wiki' and k.startswith('wiki:')) or i['lang'] == lang]
            result['diffs'][f'{m}|{lang}|{name}'] = interval({k: items[x][k]['chrf'] - items[y][k]['chrf'] for k in keys}, keys)
OUT.write_text(json.dumps(result, indent=1), encoding='utf-8')
for m in MODELS:
    for lang in LANGS:
        print(m, lang, ' '.join(f"{c[:6]} {result['cells'][f'{m}|{c}|{lang}']['chrf']:.1f}" for c in CONDS if f'{m}|{c}|{lang}' in result['cells']))
for key, v in result['diffs'].items():
    if '|wiki|' in key or '|amh|' in key:
        print(f'{key:38} {v[0]:+.1f} [{v[1]:+.1f},{v[2]:+.1f}]')
