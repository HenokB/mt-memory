"""Audit aligned WMT text files without treating U+2028 as a record boundary."""
import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from .core import canonical, validate, write


def lines(path):
    # Iteration splits physical LF/CRLF lines, unlike str.splitlines().
    with path.open(encoding='utf-8-sig', newline=None) as f:
        return [line.rstrip('\n\r') for line in f]


def audit(folder, output):
    folder, output = Path(folder), Path(output)
    report = {'input': str(folder.resolve()), 'splits': {}, 'files': {},
              'limitations': ['Text alignment counts do not prove semantic alignment.',
                  'Human provenance follows archive identity; not independently established from text.',
                  'Document IDs are absent; document-disjoint splitting cannot be verified.']}
    data = {}
    for split in ('train', 'dev'):
        sides = {ext: lines(folder / f'{split}.{ext}') for ext in ('src', 'mt', 'pe')}
        counts = {k: len(v) for k, v in sides.items()}
        if len(set(counts.values())) != 1:
            raise ValueError(f'Physical-line counts differ: {counts}')
        rows = []
        for i, (source, mt, target) in enumerate(zip(sides['src'], sides['mt'], sides['pe']), 1):
            rows.append({'id': f'wmt22-mr-{split}-{i}', 'lang': 'mr', 'lang_name': 'Marathi',
                'source': source.replace('\u2028', ' '), 'mt': mt, 'target': target,
                'provenance': {'archive': 'TrainDev-APETask2022', 'split': split, 'physical_line': i}})
        validate(rows)
        data[split] = rows
        src = Counter(canonical(r['source']) for r in rows)
        triples = Counter((r['source'], r['mt'], r['target']) for r in rows)
        report['splits'][split] = {'rows': len(rows),
            'unchanged_mt_pe': sum(r['mt'] == r['target'] for r in rows),
            'duplicate_source_excess': sum(n-1 for n in src.values()),
            'duplicate_triplet_excess': sum(n-1 for n in triples.values()),
            'target_contains_devanagari': sum(any('\u0900' <= c <= '\u097f' for c in r['target']) for r in rows)}
        for ext in sides:
            p = folder / f'{split}.{ext}'
            raw = p.read_bytes()
            report['files'][p.name] = {'sha256': hashlib.sha256(raw).hexdigest(),
                'physical_lines': len(sides[ext]), 'unicode_line_separators': raw.decode('utf-8-sig').count('\u2028')}
    train_sources = {canonical(r['source']) for r in data['train']}
    overlap = [r['id'] for r in data['dev'] if canonical(r['source']) in train_sources]
    report['development_sources_seen_in_training'] = overlap
    write(output / 'memory.train.jsonl', data['train'])
    write(output / 'evaluation.dev.jsonl', data['dev'])
    write(output / 'evaluation.dev.no-source-overlap.jsonl',
          [r for r in data['dev'] if r['id'] not in set(overlap)])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'audit.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('folder')
    p.add_argument('output')
    args = p.parse_args()
    audit(args.folder, args.output)
