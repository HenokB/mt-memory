# Exact upstream term compiler adaptation

Upstream files are preserved from GitHub commit 2a00bc65. `compile_medium.py`
replaces only data selection with the three audited DivEMT memory splits.
SYSTEM_PROMPT, user prompt, token limits, greedy decoding, BF16, packing (3 segments),
default batch size 16, parser, validation and aggregation execute from upstream.
No target stopword lists are invented: upstream uses an empty set for new languages.
The input contains LANG Turkish/Ukrainian/Vietnamese rather than the original languages.

Prepare a six-record pilot, without loading a model:

```bash
python replication/compile_medium.py --output data/replication/pilot --limit-per-language 2 --prepare-only
```

After arranging cluster access, model access, an environment with the upstream
requirements and a local Gemma-4-31B-it checkpoint:

```bash
export MODELS_DIR=/absolute/models
python replication/compile_medium.py --output data/replication/pilot --compiler gemma31b
```

Use cluster/compile-medium.sh inside a suitable allocation. The script does not
choose an account, partition or GPU type. Ensure GPU VRAM comfortably exceeds 62 GB;
96 GB in the script is CPU RAM, not VRAM. Batch size 16 matches the code default,
not a verified historical launch command; pilot memory use must be checked.

For full extraction prepare a NEW directory with no limit. Never reuse pilot cache.
Only memory records are used, not evaluation or fixed exemplars.

Original compiler limitations retained for replication: it saves accepted pairs but
not complete raw generations; zero-pair segments are not recorded as completed;
resuming may retry them. Substring validation cannot prove correct translation
alignment. English/target deduplication retains supporting segment IDs.
The completed full extraction produced 7,320 accepted occurrences and 5,961 deduplicated pairs.


## Medium-language translation evaluation

`evaluate_medium.py` reuses pinned upstream HCM sentence-unit preparation,
Qwen embedding/BM25/character/length retrieval, prompt construction, term gating
and decoding. It does not use the earlier RRF implementation in memory_mt.

The main comparison is A_clean, B_gated, C_terms_gemma31b, HCM_gemma31b,
matching slide 8's five-shot/four-condition setup. The upstream newer eight-shot
baseline is not substituted. Data adaptation: five audited DivEMT exemplar pairs
per language replace FLORES-dev exemplars. Those exemplars have no term annotations.
This is a new-language replication of the method, not reproduction of the original
presentation scores. Qwen3.5-4B-Base and Qwen3-Embedding-0.6B revisions are pinned
in data/replication/evaluation/evaluation-manifest.json.

Preparation checks ID, document and normalized English-source disjointness across
memory, exemplars and evaluation. Full evaluation has 498 reference rows (166 per
language), including paired human edits of some sources; these are not 498 unique
English sentences. Pilot selects six distinct sources per language (18 items,
72 translations across four conditions). It checks operation, not statistical gains.

Run prepare, retrieve, audit-prompts, then generate --split pilot. Generation uses
batch size 8 for the translation pilot (term compilation used 16); upstream prompt
and decoding controls are preserved. Full evaluation must wait for pilot inspection.

Metrics: SSA-COMET is excluded for this language extension.
Use chrF++, COMET-22 (Unbabel/wmt22-comet-da), BLEU and GlotLID. The COMET-22
model card explicitly lists Turkish, Ukrainian and Vietnamese:
https://huggingface.co/Unbabel/wmt22-comet-da. Pinned checkpoint revision
2760a223ac957f30acfb18c8aa649b01cf1d75f2; GlotLID revision
4f3ae7047429cd39a273cd98a64e96b26a3402d7. score_medium.py includes all
predictions and does not change translations. It uses a separate metrics
environment to avoid changing the generation runtime. No MQM/gold-span adoption
scores are fabricated: this extension has no independently annotated error spans.

This DivEMT extension tests held-out documents within the dataset. It does not by itself establish the cross-source transfer claim in RQ2; no new out-of-domain evaluation is silently added.

Extended conditions are A_zero, A_clean, A_flores8, B_gated,
C_terms_gemma31b, HCM_gemma31b. Eight-shot means the same five fixed
DivEMT exemplars plus three retrieved reference-only FLORES-dev pairs.
The pool excludes normalized English-source overlap with all audited splits.
Zero-shot removes all exemplars while preserving the upstream translation
instruction and decoding. Additional models and revisions are in model-extension.json.
The completed first experiment remains unchanged. Per-model pilot checks precede
full evaluation. Model differences must not be mistaken for proven improvements.


## Completed results

Experiment extension by Victor Akinode. Six model variants, six conditions and
three languages are complete: 17,928 predictions and 108 metric cells.

- [Charts](../deliverables/results-deck-style/all-model-results.pdf)
- [Scores](../data/replication/evaluation/all-model-metrics.csv)
- [Methods and limitations](../deliverables/results-deck-style/RESULTS-NOTES.md)
- [Audited splits](../data/audited/medium/)
- [Term bank](../data/replication/full/bcu_gemma31b.jsonl)
- [Original-parser predictions](../outputs/replication-medium/full/)
- [Gemma-12B parser-v2 predictions and raw traces](../outputs/diagnostics/gemma12b-parser-v2/)

Gemma-12B uses a separately labelled output parser; the other models use the
pinned upstream cleaner. No prediction is rewritten or removed during scoring.
The older `memory_mt` pipeline is preserved for reference and is documented in
[memory_mt/README.md](../memory_mt/README.md); reported results use `replication/`.

Large external datasets, checkpoints, Python packages and transfer chunks are
excluded. The checked-in audited splits and source provenance are sufficient
to reproduce the reported experiment inputs. FLORES-dev retrieval pools and
prepared evaluation inputs are included under `data/replication/evaluation`.
