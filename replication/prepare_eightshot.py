"""Build a reference-only FLORES-dev pool disjoint from every DivEMT split."""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
out = ROOT / 'data/replication/evaluation'
raw = ROOT / 'data/raw/flores200'
english = (raw / 'eng_Latn.dev').read_text(encoding='utf-8').splitlines()
rows, counts = [], {}
for lang, flores in [('tur','tur_Latn'),('ukr','ukr_Cyrl'),('vie','vie_Latn')]:
    banned = set()
    for split in ['memory','shots','evaluation']:
        for line in (ROOT/'data/audited/medium'/lang/(split+'.jsonl')).read_text(encoding='utf-8').splitlines():
            banned.add(json.loads(line)['source'].strip().casefold())
    targets = (raw/(flores+'.dev')).read_text(encoding='utf-8').splitlines()
    assert len(english) == len(targets)
    seen = set()
    for i,(en,tgt) in enumerate(zip(english,targets)):
        key = en.strip().casefold()
        if key in banned or key in seen: continue
        seen.add(key)
        rows.append(dict(unit_id=f'floresdev::{lang}::{i}',parent_segment_id=f'floresdev::{lang}::{i}',lang=lang,
                         english=en,he=tgt,he_clean=tgt,en_words=len(en.split()),domain='flores-dev',granularity='full'))
    counts[lang] = len(seen)
(out/'flores_dev_units.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
(out/'eightshot-manifest.json').write_text(json.dumps(dict(source='https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz',
    pool_counts=counts,description='Keep five fixed DivEMT shots; add three hybrid-retrieved reference-only FLORES-dev examples. Exclude exact normalized sources from all DivEMT splits. This pool has no post-edit feedback.'),indent=2),encoding='utf-8')
print(counts)
