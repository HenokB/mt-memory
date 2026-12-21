"""chrF++, BLEU and GlotLID for the African-language runs.

Writes metrics-africa.json next to each complete run, with per-sentence chrF++ so
that differences can be bootstrapped. No learned metric is used here.
Usage: python replication/score_africa.py --output-root DIR
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

import fasttext
import sacrebleu

LABELS = {'hau': 'hau_Latn', 'ibo': 'ibo_Latn', 'swa': 'swh_Latn', 'yor': 'yor_Latn', 'zul': 'zul_Latn', 'amh': 'amh_Ethi'}
EXPECTED = 3996


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-root', type=Path, required=True)
    args = ap.parse_args()
    lid = fasttext.load_model(str(Path(os.environ['MODELS_DIR']) / 'glotlid/model.bin'))
    chrf, bleu = sacrebleu.metrics.CHRF(word_order=2), sacrebleu.metrics.BLEU(effective_order=True)
    for run in sorted((args.output_root / 'full').iterdir()):
        path = run / 'preds.merged.jsonl'
        dest = run / 'metrics-africa.json'
        if not path.exists() or dest.exists():
            continue
        rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
        if len(rows) != EXPECTED or len({r['key'] for r in rows}) != EXPECTED:
            print('INCOMPLETE', run.name, len(rows))
            continue
        per_item, groups = [], defaultdict(list)
        for r in rows:
            hyp = r['prediction']
            # the numpy 2 wrapper of fasttext fails in predict(), so call the underlying model
            found = lid.f.predict((hyp.replace('\n', ' ').strip() or ' ') + '\n', 200, 0.0, 'strict')
            labels, probs = [x[1] for x in found], [x[0] for x in found]
            target = '__label__' + LABELS[r['lang']]
            probability = float(probs[list(labels).index(target)]) if target in labels else 0.0
            item = dict(key=r['key'], dataset=r['dataset'], lang=r['lang'], empty=not hyp.strip(),
                        chrf=chrf.sentence_score(hyp, [r['reference']]).score,
                        lid_correct=labels[0] == target, lid_probability=probability,
                        n_sents=r.get('n_sents', 0))
            per_item.append(item)
            groups[(r['dataset'], r['lang'])].append((r, item))
        cells = []
        for (dataset, lang), items in sorted(groups.items()):
            hyps = [r['prediction'] for r, _ in items]
            refs = [[r['reference'] for r, _ in items]]
            cells.append(dict(dataset=dataset, lang=lang, n=len(items), empty=sum(i['empty'] for _, i in items),
                              chrf_plus_plus=chrf.corpus_score(hyps, refs).score, bleu=bleu.corpus_score(hyps, refs).score,
                              lid_accuracy=sum(i['lid_correct'] for _, i in items) / len(items),
                              lid_mean_probability=sum(i['lid_probability'] for _, i in items) / len(items)))
        dest.write_text(json.dumps(dict(run=run.name, cells=cells, per_item=per_item)), encoding='utf-8')
        print('SCORED', run.name, [(c['lang'], round(c['chrf_plus_plus'], 1)) for c in cells], flush=True)


if __name__ == '__main__':
    main()
