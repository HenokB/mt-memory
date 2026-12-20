"""Run the Study 2 design on the six African languages.

Same retriever output, gates, prompts, decoding and conditions as the Turkish,
Ukrainian and Vietnamese runs, using the retrieval files in data/hcm (Wikipedia
post-edits for five languages, AfriDoc references for Amharic).

  python replication/evaluate_africa.py prepare
  python replication/evaluate_africa.py generate --data data/africa --split full \
      --batch-size 1 --translator qwen4b_base --output-root outputs/africa --conditions ...

Test sets are the Wikipedia segments and the AfriDoc development split.
"""
import json
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'upstream'))

import evaluate_medium  # noqa: E402

AFRICAN = {'hau': 'Hausa', 'ibo': 'Igbo', 'swa': 'Swahili', 'yor': 'Yoruba', 'zul': 'Zulu', 'amh': 'Amharic'}
FILES = ['shots_5.json', 'sentence_units.jsonl', 'sentence_candidates.jsonl', 'flores_dev_units.jsonl',
         'flores_sentence_candidates.jsonl', 'query_uniq_sources.json', 'query_plain_emb.npy', 'unit_emb.npy',
         'bcu_gemma31b.jsonl']


def prepare(out=ROOT / 'data/africa'):
    out.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        shutil.copyfile(ROOT / 'data/hcm' / name, out / name)
    source = ROOT / 'data/memory_exp'
    rows = [line for line in (source / 'eval_wiki_flores.jsonl').read_text(encoding='utf-8').splitlines()
            if line.strip() and json.loads(line)['dataset'] == 'wiki']
    (out / 'eval_wiki_flores.jsonl').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    shutil.copyfile(source / 'eval_amh.jsonl', out / 'eval_amh.jsonl')
    amharic = len((out / 'eval_amh.jsonl').read_text(encoding='utf-8').strip().splitlines())
    print(f'wikipedia {len(rows)} amharic {amharic}')


if __name__ == '__main__':
    if sys.argv[1:] == ['prepare']:
        prepare()
    else:
        if '--output-root' not in sys.argv:
            raise SystemExit('pass a separate --output-root')
        # zero-shot empties the exemplars of every language listed here
        evaluate_medium.LANGS.update(AFRICAN)
        evaluate_medium.main()
