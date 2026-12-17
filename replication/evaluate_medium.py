"""DivEMT data adapter for pinned upstream HCM retrieval and generation.

No new retrieval formula, term filter, prompt or decoding algorithm is introduced.
Five fixed audited DivEMT exemplars replace the original FLORES-dev exemplars.
"""
import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent / 'upstream'))
CONDITIONS = ['A_clean', 'B_gated', 'C_terms_gemma31b', 'HCM_gemma31b']
LANGS = {'tur': 'Turkish', 'ukr': 'Ukrainian', 'vie': 'Vietnamese'}


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines() if s.strip()]


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows), encoding='utf-8')


def prepare(out):
    if (out/'evaluation-manifest.json').exists():
        raise ValueError('Prepared snapshot already exists. Choose a new --data directory, or validate it with replication/audit_release.py.')
    out.mkdir(parents=True, exist_ok=True)
    bank, queries, shots, pilot = [], [], {}, []
    for lang in LANGS:
        p = ROOT / 'data/audited/medium' / lang
        memory, evaluation, exemplars = [read(p / (n + '.jsonl')) for n in ['memory', 'evaluation', 'shots']]
        assert len(exemplars) == 5
        for left, right in [(memory, evaluation), (memory, exemplars), (evaluation, exemplars)]:
            assert not ({r['id'] for r in left} & {r['id'] for r in right})
            assert not ({r['document_id'] for r in left} & {r['document_id'] for r in right})
            assert not ({r['source'].strip().lower() for r in left} & {r['source'].strip().lower() for r in right})
        bank.extend(dict(segment_id=r['id'], lang=lang, english=r['source'], he=r['target'], mt=r['mt'], domain='divemt') for r in memory)
        shots[lang] = [dict(en=r['source'], he=r['target'], terms=[]) for r in exemplars]
        seen = set()
        for r in evaluation:
            item = dict(key=lang+'::'+r['id'], dataset='divemt', lang=lang,
                        lang_name=LANGS[lang], source=r['source'], reference=r['target'], segment_id=r['id'])
            queries.append(item)
            if len(seen) < 6 and r['source'] not in seen:
                pilot.append(item)
                seen.add(r['source'])
    write(out / 'memories_wiki.jsonl', bank)
    write(out / 'memories_amh.jsonl', [])
    write(out / 'eval_wiki_flores.jsonl', queries)
    write(out / 'eval_amh.jsonl', [])
    write(out / 'pilot_eval.jsonl', pilot)
    (out / 'shots_5.json').write_text(json.dumps(shots, ensure_ascii=False), encoding='utf-8')
    shutil.copyfile(ROOT / 'data/replication/full/bcu_gemma31b.jsonl', out / 'bcu_gemma31b.jsonl')
    prep = importlib.import_module('hcm_prep')
    prep.HCM_DIR = prep.MEM_DIR = out
    prep.prepare_sentence_units()
    manifest = {'upstream_commit': '2a00bc65', 'conditions': CONDITIONS, 'translator': 'Qwen/Qwen3.5-4B-Base',
                'translator_revision': '1001bb4d826a52d1f399e183466143f4da7b741b',
                'embedding_revision': '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3',
                'memory_records': len(bank), 'evaluation_records': len(queries), 'pilot_records': len(pilot),
                'adaptations': ['Audited DivEMT document-disjoint splits replace original languages/data.',
                    'Fixed five DivEMT exemplar pairs replace FLORES-dev shots; no exemplar term annotations.',
                    'A_clean is the five-shot baseline specified by slide 8; not the newer eight-shot upstream baseline.',
                    'Standard PyTorch kernels; no extra statistical term bank.'],
                'files': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*') if p.is_file()}}
    (out / 'evaluation-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    print(json.dumps(manifest, indent=2))


def read_planned_models():
    path = Path(__file__).parent / 'planned-models.json'
    return json.loads(path.read_text(encoding='utf-8'))['models']


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['prepare', 'retrieve', 'generate', 'audit-prompts'])
    p.add_argument('--data', type=Path, default=ROOT / 'data/replication/evaluation')
    p.add_argument('--split', choices=['pilot', 'full'], default='pilot')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--translator', default='qwen4b_base')
    p.add_argument('--conditions', nargs='+', default=CONDITIONS)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--raw-trace', action='store_true')
    p.add_argument('--parser', choices=['original', 'gemma-v2'], default='original')
    p.add_argument('--resume', action='store_true', help='Resume only with an identical run-protocol.json')
    args = p.parse_args()
    args.data = args.data.resolve()
    if args.stage == 'prepare':
        prepare(args.data)
        return
    prep = importlib.import_module('hcm_prep')
    prep.HCM_DIR = prep.MEM_DIR = args.data
    prep.LANG_META.update({k: {'name': n} for k, n in LANGS.items()})
    if args.stage == 'retrieve':
        mod = importlib.import_module('hcm_retrieve')
        mod.HCM_DIR = mod.MEM_DIR = args.data
        original = mod.AutoModel.from_pretrained
        mod.AutoModel = SimpleNamespace(from_pretrained=lambda *a, **kw: original(*a, **dict(kw, use_kernels=False)))
        mod.main()
        return
    if args.stage == 'generate':
        from run_guard import protect_outputs
        from importlib.metadata import version
        input_hashes = {}
        for name in ['shots_5.json', 'sentence_units.jsonl', 'sentence_candidates.jsonl',
                     'query_uniq_sources.json', 'query_plain_emb.npy', 'unit_emb.npy',
                     'bcu_gemma31b.jsonl', 'flores_dev_units.jsonl', 'flores_sentence_candidates.jsonl',
                     'pilot_eval.jsonl', 'eval_wiki_flores.jsonl', 'eval_amh.jsonl',
                     'evaluation-manifest.json', 'model-extension.json', 'eightshot-manifest.json']:
            path = args.data/name
            if path.exists():
                content = path.read_bytes() if path.suffix == '.npy' else path.read_text(encoding='utf-8').encode()
                input_hashes[name] = hashlib.sha256(content).hexdigest()
        code_hashes = {str(path.relative_to(ROOT)): hashlib.sha256(path.read_text(encoding='utf-8').encode()).hexdigest()
                      for path in [Path(__file__), Path(__file__).parent/'translation_output.py',
                                   Path(__file__).parent/'upstream/hcm_run.py',
                                   Path(__file__).parent/'planned-models.json']}
        protocol = dict(translator=args.translator, split=args.split, parser=args.parser,
                        batch_size=args.batch_size, input_hashes=input_hashes, code_hashes=code_hashes,
                        models_dir=str(Path(os.environ.get('MODELS_DIR', '/scratch/henok24/models')).resolve()),
                        torch=version('torch'), transformers=version('transformers'),
                        tau_sent=.415, tau_context=.52, precision='bfloat16', do_sample=False,
                        provenance_scope='Prospective guard; does not reconstruct historical model or runtime verification.')
        protect_outputs((args.output_root or ROOT/'outputs/replication-medium').resolve(),
                        args.translator, args.split, args.conditions, protocol, args.resume)
    mod = importlib.import_module('hcm_run')
    # Additional checkpoints remain separate from the frozen upstream registry.
    planned = read_planned_models()
    for model in planned:
        mod.TRANSLATOR_PATHS[model['translator']] = mod.MODELS_DIR / model['local_name']
        if model['instruct']:
            mod.INSTRUCT_TRANSLATORS.add(model['translator'])
    mod.HCM_DIR = mod.MEM_DIR = args.data
    mod.LANG_META.update(prep.LANG_META)
    mod.OUT_ROOT = ROOT / 'outputs/replication-medium'
    if args.output_root:
        mod.OUT_ROOT = args.output_root.resolve()
    if args.parser == 'gemma-v2':
        if args.translator != 'gemma12b_it' or not args.output_root:
            p.error('gemma-v2 requires gemma12b_it and a separate --output-root')
        from translation_output import extract_gemma_v2
        mod.clean_base_prediction = extract_gemma_v2
    if args.raw_trace:
        trace = mod.OUT_ROOT / 'raw-traces' / (args.translator+'-'+args.split+'.jsonl')
        trace.parent.mkdir(parents=True, exist_ok=True)
        original_clean = mod.clean_base_prediction
        def clean_with_trace(raw, lang_name):
            cleaned = original_clean(raw, lang_name)
            with trace.open('a', encoding='utf-8') as f:
                f.write(json.dumps(dict(lang_name=lang_name, raw=raw, cleaned=cleaned), ensure_ascii=False)+'\n')
            return cleaned
        mod.clean_base_prediction = clean_with_trace
    original_prompt = mod.build_prompt
    def build_prompt(item, condition, mem, tau_sent, tau_context):
        if condition == 'A_zero':
            import copy
            mem = copy.copy(mem)
            mem.shots = {k: [] for k in LANGS}
        return original_prompt(item, condition, mem, tau_sent, tau_context)
    mod.build_prompt = build_prompt
    if args.stage == 'audit-prompts':
        items = read(args.data / ('pilot_eval.jsonl' if args.split == 'pilot' else 'eval_wiki_flores.jsonl'))
        rows = []
        for c in args.conditions:
            mem = mod.HCMMemoryIndex(mod.parse_compiler_from_condition(c))
            for it in items:
                body, meta = mod.build_prompt(it, c, mem, .415, .52)
                rows.append(dict(key=it['key'], lang=it['lang'], condition=c, prompt=body, **meta))
        write(args.data / (args.split+'-prompts-'+args.translator+'.jsonl'), rows)
        return
    original = mod.AutoModelForCausalLM.from_pretrained
    mod.AutoModelForCausalLM = SimpleNamespace(from_pretrained=lambda *a, **kw: original(*a, **dict(kw, use_kernels=False)))
    mod.run_multi_conditions(SimpleNamespace(split=args.split, datasets=None, shard_idx=0, num_shards=1,
        skip_existing=True, translator=args.translator, batch_size=args.batch_size, tau_sent=.415, tau_context=.52), args.conditions)


if __name__ == '__main__':
    main()
