"""Run generation with at most one memory pair per English source.

The audited memory holds two post-edits of each source, and the upstream retriever
de-duplicates by record only, so the same sentence can fill two of the three slots.
This wrapper keeps the best-scoring candidate for each source and then runs
evaluate_medium.py unchanged. Takes the same arguments as evaluate_medium.py;
use a separate --output-root.
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / 'upstream'))

import hcm_run  # noqa: E402
import evaluate_medium  # noqa: E402


def one_per_source(candidates, units):
    seen, kept = set(), []
    for candidate in candidates:  # already ordered best first
        unit = units.get(candidate['unit_id'])
        source = unit['english'].strip().lower() if unit else candidate['unit_id']
        if source not in seen:
            seen.add(source)
            kept.append(candidate)
    return kept


original_init = hcm_run.HCMMemoryIndex.__init__


def init(self, *args, **kwargs):
    original_init(self, *args, **kwargs)
    for key, candidates in list(self.cands_by_key.items()):
        self.cands_by_key[key] = one_per_source(candidates, self.units_by_id)


hcm_run.HCMMemoryIndex.__init__ = init

if __name__ == '__main__':
    if '--output-root' not in sys.argv:
        raise SystemExit('pass a separate --output-root')
    evaluate_medium.main()
