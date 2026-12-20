"""Run sentence memory with the raw machine translation in place of the post-edit.

Retrieval is the same as in dedup_memory.py, so each input gets the same English
sentences; only the translation shown with them changes. A retrieved sentence that is
part of a longer record needs the matching sentence of the raw translation. Where the
two split differently the post-edit is kept and the input is listed in
unaligned-keys.json, so the comparison can leave it out.
Takes the same arguments as evaluate_medium.py; use a separate --output-root.
"""
import json
import sys
from pathlib import Path

import dedup_memory  # keeps one pair per English source
import evaluate_medium
import hcm_prep
import hcm_run

unaligned = set()
original_select = hcm_run.HCMMemoryIndex.select_sentences


def raw_translation(self, picked):
    for unit_index in self.seg_to_unit_idxs_full[picked['parent_segment_id']]:
        if unit_index['english'] == picked['en']:
            unit = unit_index
            break
    full = self.units_by_id[picked['parent_segment_id'] + '::full']
    if unit['granularity'] == 'full':
        return full['mt']
    parts = hcm_prep.split_sentences(full['mt'])
    if len(parts) != len(hcm_prep.split_sentences(full['english'])):
        return None
    return parts[int(unit['unit_id'].rsplit('::s', 1)[1])]


def select(self, item, *args, **kwargs):
    if not hasattr(self, 'seg_to_unit_idxs_full'):
        self.seg_to_unit_idxs_full = {}
        for unit in self.units_by_id.values():
            self.seg_to_unit_idxs_full.setdefault(unit['parent_segment_id'], []).append(unit)
    out = original_select(self, item, *args, **kwargs)
    for picked in out:
        raw = raw_translation(self, picked)
        if raw is None:
            unaligned.add(item['key'])
        else:
            picked['he'] = raw
    return out


hcm_run.HCMMemoryIndex.select_sentences = select

if __name__ == '__main__':
    if '--output-root' not in sys.argv:
        raise SystemExit('pass a separate --output-root')
    evaluate_medium.main()
    root = Path(sys.argv[sys.argv.index('--output-root') + 1])
    root.mkdir(parents=True, exist_ok=True)
    (root / 'unaligned-keys.json').write_text(json.dumps(sorted(unaligned), indent=1), encoding='utf-8')
