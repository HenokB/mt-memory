"""Rebuild or verify the three DivEMT splits without unrelated dataset downloads."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
LANGUAGES = {'tur': 'Turkish', 'ukr': 'Ukrainian', 'vie': 'Vietnamese'}


def canonical(text):
    return ' '.join(unicodedata.normalize('NFC', text).casefold().split())


def make_splits(raw, lang, name):
    selected = [r for r in raw if r['lang_id'] == lang and r['translation_type'] == 'pe']
    rows = [dict(id=r['unit_id'], lang=lang, lang_name=name, source=r['src_text'],
                 mt=r['mt_text'], target=r['tgt_text'], document_id='divemt-'+r['doc_id'],
                 provenance=dict(dataset='DivEMT', task_type=r['task_type'],
                                 subject_id=r['subject_id'], flores_id=r['flores_id'])) for r in selected]
    if len({r['id'] for r in rows}) != len(rows):
        raise ValueError('Duplicate record IDs: '+lang)
    if any(not all(r[k].strip() for k in ['source', 'mt', 'target']) for r in rows):
        raise ValueError('Empty translation triplet: '+lang)
    splits = {'memory': [], 'shots': [], 'evaluation': []}
    for row in rows:
        bucket = int(hashlib.sha256(row['document_id'].encode()).hexdigest(), 16) % 10
        splits['evaluation' if bucket >= 8 else 'shots' if bucket == 7 else 'memory'].append(row)
    unique = {}
    for row in splits['shots']:
        unique.setdefault(canonical(row['source']), row)
    splits['shots'] = list(unique.values())[:5]
    forbidden = {canonical(r['source']) for r in splits['evaluation']}
    for split in ['memory', 'shots']:
        splits[split] = [r for r in splits[split] if canonical(r['source']) not in forbidden]
    info = dict(pe_rows=len(rows), task_counts=dict(Counter(r['task_type'] for r in selected)),
                unique_sources=len({canonical(r['source']) for r in rows}),
                documents=len({r['document_id'] for r in rows}),
                pilot_split={k: len(v) for k, v in splits.items()})
    return splits, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, default=ROOT/'data/raw/divemt/main.tsv')
    ap.add_argument('--output', type=Path, default=ROOT/'data/audited/medium')
    args = ap.parse_args()
    if not args.input.exists():
        ap.error('DivEMT main.tsv is required to rebuild splits. To validate checked-in results, '
                 'run python replication/audit_release.py. Dataset source: https://github.com/gsarti/divemt')
    csv.field_size_limit(10000000)
    with args.input.open(encoding='utf-8', newline='') as f:
        raw = list(csv.DictReader(f, delimiter='\t'))
    report = {'divemt': {}, 'raw_sha256': {'divemt/main.tsv': hashlib.sha256(args.input.read_bytes()).hexdigest()}}
    for lang, name in LANGUAGES.items():
        splits, report['divemt'][lang] = make_splits(raw, lang, name)
        for split, records in splits.items():
            path = args.output/lang/(split+'.jsonl')
            if path.exists():
                existing = [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]
                if existing != records:
                    raise ValueError('Existing split differs; choose a new --output directory: '+str(path))
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in records), encoding='utf-8')
    if not (args.output/'audit.json').exists():
        (args.output/'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
