"""Download only the pinned 9B pair; run on a network-enabled CPU allocation."""
import json
import os
from pathlib import Path
from huggingface_hub import snapshot_download

root = Path(__file__).resolve().parents[1]
models = json.loads((root/'replication/planned-models.json').read_text())['models']
for model in models:
    if model['translator'] not in {'afriqwen9b_base', 'afriqwen9b_it_v1'}:
        continue
    dest = Path(os.environ['MODELS_DIR'])/model['local_name']
    snapshot_download(repo_id=model['repo_id'], revision=model['revision'],
                      local_dir=dest, max_workers=4)
    (dest/'mt-download-provenance.json').write_text(json.dumps(model, indent=2)+'\n')
    print('DOWNLOAD_COMPLETE', model['repo_id'], model['revision'], flush=True)
