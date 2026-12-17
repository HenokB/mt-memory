"""Validate checked-in inputs/results with standard-library checks and diagnostics."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ['A_zero', 'A_clean', 'A_flores8', 'B_gated', 'C_terms_gemma31b', 'HCM_gemma31b']


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def canonical(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def audit(root=ROOT, validate_summary=True, recompute_lexical=False):
    def require(ok, message):
        if not ok:
            raise ValueError(message)
    data = root/'data/replication/evaluation'
    expected = {r['key']: r for r in read(data/'eval_wiki_flores.jsonl')}
    require(len(expected) == 498, 'Evaluation must contain 498 distinct record IDs')
    split_counts, forbidden_by_lang = {}, {}
    for lang in ['tur', 'ukr', 'vie']:
        splits = {s: read(root/'data/audited/medium'/lang/(s+'.jsonl')) for s in ['memory', 'shots', 'evaluation']}
        split_counts[lang] = {s: len(v) for s, v in splits.items()}
        forbidden_by_lang[lang] = {canonical(r['source']) for rows in splits.values() for r in rows}
        require(list(split_counts[lang].values()) == [584, 5, 166], 'Unexpected split counts: '+lang)
        for left, right in [('memory', 'shots'), ('memory', 'evaluation'), ('shots', 'evaluation')]:
            for field in ['id', 'document_id', 'source']:
                a = {canonical(r[field]) for r in splits[left]}
                b = {canonical(r[field]) for r in splits[right]}
                require(not a & b, f'Split overlap: {lang}/{field}/{left}/{right}')
    memories = {r['segment_id']: r for r in read(root/'data/replication/full/compile_inputs.jsonl')}
    raw_terms = read(root/'data/replication/full/raw_bcu_gemma31b.shard_00_of_01.jsonl')
    terms = read(root/'data/replication/full/bcu_gemma31b.jsonl')
    for row in raw_terms:
        source = memories[row['segment_id']]
        require(row['en_phrase'].lower() in source['english'].lower() and
                row['he_phrase'].lower() in source['he_clean'].lower(), 'Ungrounded extracted term')
    require(len(raw_terms) == 7320 and len(terms) == 5961, 'Unexpected term counts')
    for row in read(data/'flores_dev_units.jsonl'):
        require(canonical(row['english']) not in forbidden_by_lang[row['lang']], 'FLORES pool source overlap')
    paths = list((root/'outputs/replication-medium/full').glob('*/metrics-comet22.json'))
    paths += list((root/'outputs/diagnostics/gemma12b-parser-v2/full').glob('*/metrics-comet22.json'))
    require(len(paths) == 36, 'Expected 36 complete scored runs')
    runs, cells = {}, {}
    for path in paths:
        report = json.loads(path.read_text(encoding='utf-8'))
        pred_path = path.parent/'preds.shard_00_of_01.jsonl'
        rows = read(pred_path)
        require(len(rows) == len(expected) and {r['key'] for r in rows} == set(expected), 'Unpaired run: '+str(path))
        require(all(r['source'] == expected[r['key']]['source'] and r['reference'] == expected[r['key']]['reference'] for r in rows), 'Source/reference mismatch')
        digest = hashlib.sha256(pred_path.read_text(encoding='utf-8').encode()).hexdigest()
        require(digest == report['predictions_sha256'], 'Stale metric hash: '+str(path))
        condition = path.parent.name.split('__', 1)[1]
        require(condition in CONDITIONS, 'Unknown condition')
        for row in rows:
            require(0 <= row['n_sents'] <= 3 and 0 <= row['n_terms'] <= 6, 'Invalid memory counts')
            if condition in ['A_zero', 'A_clean']:
                require(row['n_sents'] == row['n_terms'] == 0, 'Memory in baseline')
            if condition == 'A_flores8':
                require(row['n_sents'] == 3 and row['n_terms'] == 0, 'Eight-shot pool incomplete')
        variant = 'gemma-parser-v2' if 'diagnostics' in path.parts else 'original-upstream-cleaner'
        key = (path.parent.name, variant)
        require(key not in runs, 'Duplicate run')
        runs[key] = {r['key']: r for r in rows}
        require({c['lang'] for c in report['cells']} == {'tur', 'ukr', 'vie'}, 'Missing metric languages')
        for cell in report['cells']:
            require(cell['n'] == 166, 'Unexpected metric denominator')
            if recompute_lexical:
                from sacrebleu.metrics import CHRF, BLEU
                subset = [r for r in rows if r['lang'] == cell['lang']]
                hypotheses = [r['prediction'] for r in subset]
                references = [[r['reference'] for r in subset]]
                chrf = CHRF(word_order=2).corpus_score(hypotheses, references).score
                bleu = BLEU(effective_order=True).corpus_score(hypotheses, references).score
                require(abs(chrf-cell['chrf_plus_plus']) < 1e-8, 'Recomputed chrF++ differs: '+str(path))
                require(abs(bleu-cell['bleu']) < 1e-8, 'Recomputed BLEU differs: '+str(path))
            cells[key+(cell['lang'],)] = cell
    require(len(cells) == 108, 'Metric cell coverage mismatch')
    if validate_summary:
        with (data/'all-model-metrics.csv').open(encoding='utf-8-sig', newline='') as f:
            table = list(csv.DictReader(f))
        require(len(table) == len(cells), 'Metric CSV coverage mismatch')
        for row in table:
            cell = cells[(row['run'], row['variant'], row['lang'])]
            for metric in ['chrf_plus_plus', 'comet22', 'bleu', 'lid_accuracy', 'lid_mean_target_probability']:
                require(abs(float(row[metric])-cell[metric]) < 1e-10, 'Metric CSV value mismatch')
    invariance = []
    for model in ['qwen4b_base', 'qwen4b_it', 'afriqwen4b_base', 'afriqwen4b_it', 'gemma31b_base', 'gemma12b_it']:
        variant = 'gemma-parser-v2' if model == 'gemma12b_it' else 'original-upstream-cleaner'
        base = runs[(model+'__A_clean', variant)]
        term = runs[(model+'__C_terms_gemma31b', variant)]
        no_terms = [key for key in base if term[key]['n_terms'] == 0]
        invariance.append(dict(model=model, variant=variant, no_term_rows=len(no_terms),
            different_predictions=sum(base[k]['prediction'] != term[k]['prediction'] for k in no_terms)))
    return dict(structural_validation='passed', lexical_scores_recomputed=recompute_lexical,
                runs=36, predictions=17928, metric_cells=108,
                split_counts=split_counts, raw_term_occurrences=len(raw_terms), deduplicated_terms=len(terms),
                zero_shot_empty_counts={model: sum(not r['prediction'].strip() for r in rows.values())
                    for (model, variant), rows in runs.items() if model.endswith('__A_zero')},
                no_term_prompt_diagnostics=invariance,
                scope='Structural validation does not certify semantic correctness, causal gains, or protocol equivalence.')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, default=ROOT)
    ap.add_argument('--report', type=Path)
    ap.add_argument('--recompute-lexical', action='store_true', help='Requires sacrebleu; independently recompute chrF++ and BLEU')
    args = ap.parse_args()
    report = audit(args.root, recompute_lexical=args.recompute_lexical)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
