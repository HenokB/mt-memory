"""SSA-COMET cell means and article-clustered differences for the African runs.
Usage: python replication/ssa_stats.py DIR OUT.json   (DIR holds RUN/metrics-ssa.json and RUN/metrics-africa.json)"""
import collections, json, random, sys
from pathlib import Path

D, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MODELS = ['qwen4b_base', 'qwen4b_it', 'afriqwen4b_base', 'afriqwen4b_it']
CONDS = ['A_zero', 'A_clean', 'A_flores8', 'B_gated']
LANGS = ['hau', 'ibo', 'swa', 'yor', 'zul', 'amh']
PAIRS = [('sent', 'B_gated', 'A_clean'), ('sent_vs_8', 'B_gated', 'A_flores8'), ('eight', 'A_flores8', 'A_clean')]


def interval(diff, keys, n=5000, seed=13):
    g = collections.defaultdict(list)
    for k in keys:
        g[k.split(':', 2)[2].split('/')[0] if k.startswith('wiki:') else k].append(diff[k])
    u = [(sum(v), len(v)) for v in g.values()]
    r, m = random.Random(seed), []
    for _ in range(n):
        d = r.choices(u, k=len(u))
        m.append(sum(a for a, _ in d) / sum(b for _, b in d))
    m.sort()
    return [sum(diff[k] for k in keys) / len(keys), m[int(.025 * n)], m[int(.975 * n) - 1]]


res = {'cells': {}, 'diffs': {}}
for m in MODELS:
    items = {}
    for c in CONDS:
        p = D / f'{m}__{c}' / 'metrics-ssa.json'
        if not p.exists():
            continue
        j = json.loads(p.read_text(encoding='utf-8'))
        items[c] = {i['key']: i['ssa'] for i in j['per_item']}
        if len(items[c]) != len(j['per_item']):
            raise ValueError(f"Duplicate SSA-COMET keys in {p}")
    ref = D / f'{m}__A_clean' / 'metrics-africa.json'
    lg = {i['key']: i['lang'] for i in json.loads(ref.read_text(encoding='utf-8'))['per_item']}
    for c, scores in items.items():
        if scores.keys() != lg.keys():
            raise ValueError(f"SSA-COMET keys differ from the reference for {m} {c}")
        # Pool all domains by item, using the same population as paired differences.
        groups = collections.defaultdict(list)
        for key, score in scores.items():
            groups[lg[key]].append(score)
        for lang, values in groups.items():
            res['cells'][f'{m}|{c}|{lang}'] = sum(values) / len(values)
    for name, x, y in PAIRS:
        if x in items and y in items:
            for l in LANGS + ['wiki']:
                keys = [k for k in items[y] if (l == 'wiki' and k.startswith('wiki:')) or lg[k] == l]
                res['diffs'][f'{m}|{l}|{name}'] = interval({k: items[x][k] - items[y][k] for k in keys}, keys)
OUT.write_text(json.dumps(res, indent=1), encoding='utf-8')
for m in MODELS:
    for l in LANGS:
        print(m, l, ' '.join(f"{c[:7]} {res['cells'][f'{m}|{c}|{l}']:.3f}" for c in CONDS if f'{m}|{c}|{l}' in res['cells']))
for k, v in res['diffs'].items():
    if '|wiki|' in k or '|amh|' in k:
        print(f'{k:36} {v[0]:+.3f} [{v[1]:+.3f},{v[2]:+.3f}]')
