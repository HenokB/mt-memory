"""Use original FLORES-dev hybrid retrieval with a prepared experiment directory."""
import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', type=Path, default=ROOT/'data/replication/evaluation')
    args = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).parent/'upstream'))
    import hcm_retrieve
    hcm_retrieve.HCM_DIR = hcm_retrieve.MEM_DIR = args.data.resolve()
    import hcm_flores_retrieve as mod
    original = mod.AutoModel.from_pretrained
    mod.AutoModel = SimpleNamespace(from_pretrained=lambda *a, **kw: original(*a, **dict(kw, use_kernels=False)))
    mod.main()


if __name__ == '__main__':
    main()
