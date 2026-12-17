# mt-memory, MRL comp 599

For the Turkish/Ukrainian/Vietnamese extension, start with [replication instructions](replication/README.md) and the [review findings](replication/REVIEW.md). The original-project setup below is retained for its African-language experiments.

Inference-time **memory-based MT adaptation** for low-resource (and expandable) languages.
Reuse human post-edits as **sentence memory** + verified **term memory** no CPT/SFT.

Languages in the shipped banks: Hausa, Igbo, Swahili, Yoruba, Zulu (Wikipedia) + Amharic (AfriDoc).

## Layout

```text
code/                 # HCM pipeline
data/memory_exp/      # eval sets + post-edit memories
data/hcm/             # retrieval index, 5/8-shot assets, term banks (BCU)
example_memory.json   # one Yoruba correction record
outputs/hcm/          # predictions + metrics (created at run time)
```

## Setup

```bash
# PyTorch + transformers env for generation
pip install torch transformers accelerate numpy sacrebleu

# Metrics env (SSA-COMET + GlotLID), or point env vars at your installs
export MODELS_DIR=/path/to/models          # translators + Qwen3-Embedding-0.6B
export COMET_CKPT=$MODELS_DIR/ssa-comet-mtl-final/checkpoints/model.ckpt
export GLOTLID_BIN=$MODELS_DIR/glotlid/model.bin
```

Translators expected under `MODELS_DIR`: `Qwen3.5-4B-Base`, `Qwen3.5-4B`, `AfriqueQwen3.5-4B-50Langs`, instruct variants, optional `Gemma-4-12B-it`.

## Run (default protocol = 8-shot no-memory)

Fair control is `A_flores8` (5 FLORES-dev shots + 3 retrieved FLORES neighbors).
Memory conditions: `C_terms_gemma31b`, `HCM_ensemble`.

```bash
cd /path/to/mt-memory

# Pilot smoke (fast)
python -u code/hcm_run.py \
  --translator qwen4b_base --split pilot \
  --conditions A_flores8 HCM_ensemble --batch_size 8

# Full wiki + FLORES
python -u code/hcm_run.py \
  --translator qwen4b_it --split full --datasets wiki flores \
  --shard_idx 0 --num_shards 1 --batch_size 8 \
  --conditions A_flores8 C_terms_gemma31b HCM_ensemble

# Score
python -u code/hcm_score_all.py --split full --force \
  --runs qwen4b_it__A_flores8 qwen4b_it__C_terms_gemma31b qwen4b_it__HCM_ensemble
```

Shard across GPUs with `--shard_idx` / `--num_shards` (e.g. 8-way).

## Conditions (short)

| Condition | Meaning |
|---|---|
| `A_flores8` | 8-shot no-memory baseline (preferred) |
| `A_clean` | Legacy 5-shot baseline |
| `B_gated` | Sentence memory only |
| `C_terms_*` | Term memory only |
| `HCM_*` | Sentence + term memory |

## Expand to new post-edit languages

With the new post edit datasets, we will expand and see it holds true for the other languages as well.

```bash
python code/postedits_ingest.py list-packs
python code/postedits_ingest.py ingest-cx --tmx /path/to/cx.tmx.gz --lang deu
python code/postedits_ingest.py summary
```

Then extend `LANG_META` / rebuild retrieval + BCU terms with `hcm_prep.py`, `hcm_retrieve.py`, `hcm_llm_compile.py`.


## Turkish, Ukrainian and Vietnamese experiment extension

Victor Akinode extended the presentation experiments to three medium-resource
languages using audited DivEMT human post-edits. Six model variants and six
conditions are complete, with 17,928 predictions and 108 language-level metric rows.

- [All model charts (18-page PDF)](deliverables/results-deck-style/all-model-results.pdf)
- [All metric scores (CSV)](data/replication/evaluation/all-model-metrics.csv)
- [Methods, results and limitations](deliverables/results-deck-style/RESULTS-NOTES.md)
- [Replication code and instructions](replication/README.md)
- [Data and upstream notices](THIRD_PARTY_NOTICES.md)

Conditions include zero-shot, five-shot, eight-shot, sentence memory, term memory
and both. The eight-shot control adds three retrieved FLORES-dev reference pairs
to the same five fixed DivEMT exemplars. Reported metrics are chrF++, COMET-22,
BLEU and GlotLID. SSA-COMET is excluded for these languages. Gemma-12B Instruct
is explicitly labelled parser-v2 because output formatting required a separate
extraction adapter; its original pilot is preserved. Scores include empty and
wrong-language predictions. No statistical significance is claimed.

Audited splits, accepted term occurrences, deduplicated term banks, exact
predictions, metric sidecars, raw Gemma-12B traces, manifests and charts are
checked in. Checkpoints, dependency environments, external raw archives and
transfer caches are excluded.

The earlier standalone memory_mt pipeline is retained as an implementation
reference; its instructions are in [memory_mt/README.md](memory_mt/README.md).
The reported extension uses the pinned upstream implementation via replication/.
