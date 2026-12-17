"""Protect saved predictions from silent reuse under a different run protocol."""
import json


def protect_outputs(output_root, translator, split, conditions, protocol, resume=False):
    for condition in conditions:
        folder = output_root/split/(translator+'__'+condition)
        manifest = folder/'run-protocol.json'
        record = dict(protocol, condition=condition)
        predictions = list(folder.glob('preds.shard_*.jsonl'))
        if predictions and not resume:
            raise ValueError('Saved predictions exist: '+str(folder)+
                             '. Choose a fresh --output-root; --resume requires a matching protocol manifest.')
        if predictions and not manifest.exists():
            raise ValueError('Legacy results have no run protocol manifest. Preserve them and use a fresh --output-root.')
        if manifest.exists() and json.loads(manifest.read_text(encoding='utf-8')) != record:
            raise ValueError('Run protocol changed: '+str(folder)+'. Choose a fresh --output-root.')
        folder.mkdir(parents=True, exist_ok=True)
        if not manifest.exists():
            manifest.write_text(json.dumps(record, sort_keys=True, indent=2)+'\n', encoding='utf-8')
