"""SSA-COMET for the African-language runs.

Scores every prediction in a complete run against its reference and writes
metrics-ssa.json (per-item scores and per-language means) next to the predictions.
Usage: python replication/score_ssa.py --output-root DIR
"""
import argparse
import json
import os
from collections import defaultdict
from pathlib import Path

EXPECTED = 3996


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output-root', type=Path, required=True)
    ap.add_argument('--batch-size', type=int, default=16)
    args = ap.parse_args()
    import yaml
    from comet.models import str2model
    modeldir = Path(os.environ['MODELS_DIR'])
    checkpoint = modeldir / 'ssa-comet-mtl/checkpoints/model.ckpt'
    hparams = yaml.safe_load((checkpoint.parents[1] / 'hparams.yaml').read_text())
    # the encoder is read from a local copy of its config and tokenizer, the weights come from the checkpoint
    model = str2model[hparams['class_identifier']].load_from_checkpoint(
        str(checkpoint), pretrained_model=str(modeldir / 'afro-xlmr-large-76L'), local_files_only=True,
        load_pretrained_weights=False, map_location='cpu', strict=False)
    for run in sorted((args.output_root / 'full').iterdir()):
        path, dest = run / 'preds.merged.jsonl', run / 'metrics-ssa.json'
        if not path.exists() or dest.exists():
            continue
        rows = [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
        if len(rows) != EXPECTED or len({r['key'] for r in rows}) != EXPECTED:
            print('INCOMPLETE', run.name, len(rows), flush=True)
            continue
        data = [dict(src=r['source'], mt=r['prediction'], ref=r['reference']) for r in rows]
        scores = model.predict(data, batch_size=args.batch_size, gpus=1, accelerator='cuda',
                               progress_bar=False, num_workers=0).scores
        groups = defaultdict(list)
        for r, s in zip(rows, scores):
            groups[(r['dataset'], r['lang'])].append(float(s))
        cells = [dict(dataset=d, lang=l, n=len(v), ssa_comet=sum(v) / len(v)) for (d, l), v in sorted(groups.items())]
        dest.write_text(json.dumps(dict(run=run.name, model='McGill-NLP/ssa-comet-mtl', cells=cells,
                                        per_item=[dict(key=r['key'], ssa=float(s)) for r, s in zip(rows, scores)])),
                        encoding='utf-8')
        print('SCORED', run.name, [(c['lang'], round(c['ssa_comet'], 3)) for c in cells], flush=True)


if __name__ == '__main__':
    main()
