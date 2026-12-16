"""Use original upstream FLORES-dev hybrid retrieval with the audited pool."""
import sys
from pathlib import Path
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(Path(__file__).parent/'upstream'))
import hcm_retrieve
hcm_retrieve.HCM_DIR=hcm_retrieve.MEM_DIR=ROOT/'data/replication/evaluation'
import hcm_flores_retrieve as mod
original=mod.AutoModel.from_pretrained
mod.AutoModel=SimpleNamespace(from_pretrained=lambda *a,**kw:original(*a,**dict(kw,use_kernels=False)))
mod.main()
