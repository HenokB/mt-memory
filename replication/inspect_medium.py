"""Check paired outputs and score every row, including empty predictions."""
import json
from pathlib import Path
import argparse
from sacrebleu.metrics import CHRF

CONDITIONS = ['A_clean', 'B_gated', 'C_terms_gemma31b', 'HCM_gemma31b']


def read(p):
    return [json.loads(x) for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    ap.add_argument('--split', choices=['pilot', 'full'], default='pilot')
    ap.add_argument('--translator', default='qwen4b_base')
    ap.add_argument('--conditions', nargs='+', default=CONDITIONS)
    ap.add_argument('--output-root', type=Path)
    args = ap.parse_args()
    root = args.root
    data = root / 'data/replication/evaluation'
    expected = read(data / ('pilot_eval.jsonl' if args.split == 'pilot' else 'eval_wiki_flores.jsonl'))
    lookup = {r['key']: r for r in expected}
    scores = []
    for condition in args.conditions:
        output_root = args.output_root or root / 'outputs/replication-medium'
        path = output_root / args.split / (args.translator+'__'+condition) / 'preds.shard_00_of_01.jsonl'
        rows = read(path)
        assert len(rows) == len(lookup) and {r['key'] for r in rows} == set(lookup), condition
        assert len({r['key'] for r in rows}) == len(rows), 'Duplicate predictions'
        for r in rows:
            assert r['source'] == lookup[r['key']]['source'] and r['reference'] == lookup[r['key']]['reference']
            assert 0 <= r['n_sents'] <= 3 and 0 <= r['n_terms'] <= 6
            if condition in ['A_clean','A_zero']: assert r['n_sents'] == r['n_terms'] == 0
            if condition == 'A_flores8': assert r['n_sents'] == 3 and r['n_terms'] == 0
            if condition == 'B_gated': assert r['n_terms'] == 0
            if condition == 'C_terms_gemma31b': assert r['n_sents'] == 0
        for lang in ['tur', 'ukr', 'vie']:
            subset = [r for r in rows if r['lang'] == lang]
            metric = CHRF(word_order=2)
            score = metric.corpus_score([r['prediction'] for r in subset], [[r['reference'] for r in subset]])
            scores.append(dict(lang=lang, condition=condition, n=len(subset), empty=sum(not r['prediction'].strip() for r in subset),
                chrf_plus_plus=score.score, signature=str(metric.get_signature()),
                with_sentences=sum(r['n_sents'] > 0 for r in subset), with_terms=sum(r['n_terms'] > 0 for r in subset)))
    report = dict(split=args.split, translator=args.translator, output_root=str(args.output_root or root/'outputs/replication-medium'), expected_per_condition=len(expected), scores=scores,
                  limitations=['Pilot scores do not establish reliable gains.', 'SSA-COMET not computed.',
                    'No native-speaker review or target-language identification yet.'])
    suffix = '-'+args.output_root.name if args.output_root else ''
    dest = data / (args.split+'-inspection-'+args.translator+'-'+('-'.join(args.conditions))+suffix+'.json')
    dest.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
