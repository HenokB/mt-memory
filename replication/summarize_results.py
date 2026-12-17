"""Rebuild the complete CSV from metric sidecars without changing any scores."""
import csv
import json
from pathlib import Path
from audit_release import audit

ROOT = Path(__file__).resolve().parents[1]


def main():
    paths = list((ROOT/'outputs/replication-medium/full').glob('*/metrics-comet22.json'))
    paths += list((ROOT/'outputs/diagnostics/gemma12b-parser-v2/full').glob('*/metrics-comet22.json'))
    rows = []
    for path in sorted(paths):
        report = json.loads(path.read_text(encoding='utf-8'))
        variant = 'gemma-parser-v2' if 'diagnostics' in path.parts else 'original-upstream-cleaner'
        for cell in report['cells']:
            flags = []
            if report['run'] == 'qwen4b_base__A_zero':
                flags.append('high-empty-rate; inspect generation/stopping/cleaning before capability claims')
            if variant == 'gemma-parser-v2':
                flags.append('separate output-parser adaptation')
            rows.append(dict(run=report['run'], variant=variant, **cell, protocol_notes='; '.join(flags)))
    if len(rows) != 108:
        raise ValueError('Expected 108 metric cells')
    path = ROOT/'data/replication/evaluation/all-model-metrics.csv'
    # Verify the original table and all source sidecars before replacing the table.
    audit(ROOT, validate_summary=False)
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('Rebuilt 108 metric rows with explicit protocol notes; numerical scores unchanged.')


if __name__ == '__main__':
    main()
