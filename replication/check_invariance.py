"""Invariance check: when memory adds nothing (no matched terms / no gated sentences),
the prompt equals the five-shot prompt, so predictions must equal A_clean's.
Usage: python replication/check_invariance.py --root outputs/replication-medium/full
Exit status 1 if any model has differing rows (batching/budget effect not removed)."""
import argparse, json, sys
from pathlib import Path

def load(p):
    return {r['key']: r for r in map(json.loads, p.open(encoding='utf-8'))}

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--root', type=Path, required=True)
    root = ap.parse_args().root
    models = sorted({d.name.split('__')[0] for d in root.iterdir() if '__' in d.name})
    bad = 0
    for m in models:
        base = root / f'{m}__A_clean' / 'preds.merged.jsonl'
        if not base.exists(): continue
        b = load(base)
        for cond, field in (('C_terms_gemma31b', 'n_terms'), ('B_gated', 'n_sents')):
            p = root / f'{m}__{cond}' / 'preds.merged.jsonl'
            if not p.exists(): continue
            c = load(p)
            same_prompt = [k for k, r in c.items() if r.get(field) == 0 and k in b]
            diff = [k for k in same_prompt if c[k]['prediction'] != b[k]['prediction']]
            print(f'{m:20}{cond:18}identical-prompt rows={len(same_prompt):4} different predictions={len(diff)}')
            bad += len(diff)
    print('PASS: invariance holds' if not bad else f'FAIL: {bad} rows differ')
    sys.exit(1 if bad else 0)

main()
