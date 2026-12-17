# Legacy memory prototype

This prototype was not used for the reported DivEMT experiments. Use
`replication/README.md` and `replication/audit_release.py` for the completed runs.
The instructions below describe the earlier exploratory implementation.

The December presentation informed this prototype. The original
`code/` experiments remain available for reproducing the earlier rule-based setup.
This implementation is a new pipeline, not a reproduction of the deck's numbers.

Four conditions: `none`, `sentence`, `terms`, `both`. Dense Qwen embeddings and BM25
are combined using reciprocal rank fusion (RRF), an explicit implementation choice
because the slides do not specify the hybrid-score formula. Up to three corrected
sentence pairs are retrieved. Terms are matched independently against the source.
Contextual terms carry their applicability description into the prompt; applicability
is decided by the generator, not by an independently validated semantic gate.

## Input schema

UTF-8 JSONL memory/evaluation/exemplar files each contain:

```json
{"id":"unique-id","lang":"yor","lang_name":"Yoruba","source":"English text","target":"Human target text","document_id":"article-id","mt":"Original draft"}
```

`mt` is used for term extraction. `document_id` should be populated whenever available.
`target` is the human post-edit or explicitly declared reference proxy. Keep provenance
in additional fields. Split by document before building the bank. Do not put test
references in the memory bank; leave-one-out is supported defensively but is not a
replacement for a held-out evaluation. Fixed exemplars must be disjoint from evaluation.
For DivEMT use only translation_type=pe: src_text -> source, tgt_text -> target,
mt_text -> mt; preserve doc_id and assign unique translator-specific IDs.
For WMT files check matching line counts/alignment before converting src/mt/pe.

## Run

From the repository root, in a dedicated Python environment:

```bash
python -m pip install -r requirements-slide.txt
python -m unittest discover -s tests -v
python -m memory_mt extract-terms /path/memory.jsonl /path/extractions.jsonl --model /path/instruct-model
python -m memory_mt run /path/config.json --dry-run
python -m memory_mt run /path/config.json
python -m memory_mt score /path/output/generation/RUN_HASH
```

Example config (all paths relative to working directory or absolute):

```json
{
  "memory": "/path/memory.jsonl",
  "evaluation": "/path/test.jsonl",
  "shots": "/path/flores-dev-exemplars.jsonl",
  "terms": "/path/extractions.jsonl.terms.jsonl",
  "model": "/path/translator-checkpoint",
  "embedding_model": "/path/Qwen3-Embedding-0.6B",
  "chat": true,
  "shots_count": 5,
  "neighbors": 3,
  "exclude_documents": true,
  "max_input_tokens": 4096,
  "max_new_tokens": 256,
  "output": "/path/shared-results"
}
```

Set chat=false for a base model. Check checkpoint architecture compatibility before
full evaluation. Dependencies are lower bounds, not a cluster-tested lockfile.
Term extraction requires valid JSON and exact normalized phrase occurrences on both
sides. This is substring validation, not proof of bilingual alignment. Audit samples.
Extraction checkpoints every memory; rerun with the same extraction model/input only.

Dry runs use BM25 only and never pretend to generate translations. Generation uses
real dense embeddings. Fixed shots are never silently reduced. Memory is trimmed to
fit all four conditions. Choose an input budget below model context minus generation
allowance. Outputs retain exact prompts, retrieval IDs, term counts and content hashes.
Resuming requires identical data/config; keep shard count fixed within a run directory.
Each shard has its own output. No concurrent writers to the same shard.

Scoring includes empty outputs and requires equal example IDs across conditions.
BLEU/chrF++ are implemented; SSA-COMET, paired uncertainty estimates, native-speaker
review and dedicated MT baselines still need integration. Existing legacy scoring
must not be assumed directly compatible with these new outputs.

## Mila

Official references: https://docs.mila.quebec/getting_started/my_first_job/ and
https://docs.mila.quebec/technical_reference/clusters/mila/partitions/

Stage data/models and create the Python environment before submitting. Use a compute
allocation for model work, not a login node. The script uses offline local checkpoints.
It does not set a partition/account because these depend on your actual entitlement.

```bash
export MT_REPO=/absolute/shared/mt-memory
export MT_VENV=/absolute/shared/venv
export MT_CONFIG=/absolute/shared/config.json
sbatch --partition=YOUR_PARTITION cluster/slide-job.sh
# Optional four-way sharding; keep this count fixed on resume:
export MT_NSHARDS=4
sbatch --array=0-3 --partition=YOUR_PARTITION cluster/slide-job.sh
```

The 32 GB request is host RAM, not GPU VRAM. Start with one small checkpoint and a
small pilot; a 31B model requires a different allocation or quantization strategy.
Do not infer current queue availability from this template.
