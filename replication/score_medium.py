"""Reference-based COMET-22, chrF++, BLEU and GlotLID for saved predictions.

SSA-COMET is deliberately excluded. No prediction is edited or dropped.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]
LABELS = {'tur':'__label__tur_Latn','ukr':'__label__ukr_Cyrl','vie':'__label__vie_Latn'}


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--split',choices=['pilot','full'],default='full')
    ap.add_argument('--runs',nargs='*')
    ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--output-root',type=Path)
    args=ap.parse_args()
    from comet.models import str2model
    import yaml
    import fasttext
    import sacrebleu
    modeldir=Path(os.environ['MODELS_DIR'])
    checkpoint=modeldir/'wmt22-comet-da/checkpoints/model.ckpt'
    # Override the encoder's remote name with the pinned local snapshot.
    hparams=yaml.safe_load((checkpoint.parents[1]/'hparams.yaml').read_text())
    model=str2model[hparams['class_identifier']].load_from_checkpoint(str(checkpoint),
        pretrained_model=str(modeldir/'xlm-roberta-large'),local_files_only=True,
        load_pretrained_weights=False,map_location='cpu',strict=False)
    lid=fasttext.load_model(str(modeldir/'glotlid/model.bin'))
    for label in LABELS.values():
        assert label in lid.labels,label
    outputs=(args.output_root or ROOT/'outputs/replication-medium')/args.split
    for run in sorted(outputs.iterdir()):
        if args.runs and run.name not in args.runs:continue
        files=sorted(run.glob('preds.shard_*.jsonl'))
        if not files:continue
        rows=[json.loads(x) for p in files for x in p.read_text(encoding='utf-8').splitlines() if x.strip()]
        expected=18 if args.split=='pilot' else 498
        if len(rows)!=expected or len({r['key'] for r in rows})!=expected:
            raise ValueError('Incomplete or duplicate run: '+run.name)
        digest=hashlib.sha256(''.join(p.read_text(encoding='utf-8') for p in files).encode()).hexdigest()
        dest=run/'metrics-comet22.json'
        if dest.exists() and json.loads(dest.read_text()).get('predictions_sha256')==digest:
            print('SKIP',run.name,flush=True);continue
        data=[dict(src=r['source'],mt=r['prediction'],ref=r['reference']) for r in rows]
        scores=model.predict(data,batch_size=args.batch_size,gpus=1,accelerator='cuda',progress_bar=False,num_workers=0).scores
        groups=defaultdict(list)
        per_item=[]
        for r,score in zip(rows,scores):
            labels,probs=lid.predict(r['prediction'].replace('\n',' ').strip() or ' ',k=100)
            target=LABELS[r['lang']]
            item=dict(key=r['key'],lang=r['lang'],comet22=float(score),lid_top1=labels[0],
                      lid_correct=labels[0]==target,lid_target_probability=float(probs[list(labels).index(target)]) if target in labels else 0.0)
            per_item.append(item);groups[r['lang']].append((r,item))
        cells=[]
        for lang,items in sorted(groups.items()):
            hypotheses=[r['prediction'] for r,_ in items];references=[[r['reference'] for r,_ in items]]
            chrf=sacrebleu.metrics.CHRF(word_order=2);bleu=sacrebleu.metrics.BLEU(effective_order=True)
            cells.append(dict(lang=lang,n=len(items),empty=sum(not s.strip() for s in hypotheses),
                chrf_plus_plus=chrf.corpus_score(hypotheses,references).score,bleu=bleu.corpus_score(hypotheses,references).score,
                comet22=sum(s['comet22'] for _,s in items)/len(items),
                lid_accuracy=sum(s['lid_correct'] for _,s in items)/len(items),
                lid_mean_target_probability=sum(s['lid_target_probability'] for _,s in items)/len(items),
                chrf_signature=str(chrf.get_signature()),bleu_signature=str(bleu.get_signature())))
        report=dict(run=run.name,split=args.split,output_root=str(args.output_root or ROOT/'outputs/replication-medium'),predictions_sha256=digest,cells=cells,
            comet_model='Unbabel/wmt22-comet-da',comet_revision='2760a223ac957f30acfb18c8aa649b01cf1d75f2',
            glotlid_revision='4f3ae7047429cd39a273cd98a64e96b26a3402d7',
            policy='All predictions included; SSA-COMET excluded; no statistical significance claim.',per_item=per_item)
        dest.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print('SCORED',run.name,json.dumps(cells),flush=True)


if __name__=='__main__':main()
