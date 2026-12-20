# Medium-resource MT experiment extension

Experiment extension by Victor Akinode, using the implementation in HenokB/mt-memory
commit `2a00bc65620d87158eddd715b2a444d940042e74`.

Start with [the review and limitations](REVIEW.md). The outputs are exploratory
results; the zero-shot output failures and identical-prompt control differences
require follow-up before strong causal or capability claims.

## Inspect the released results without downloading models

```bash
python replication/audit_release.py
python -m unittest discover -s tests -v
```

The auditor uses the Python standard library. To independently recompute chrF++
and BLEU, install SacreBLEU 2.6.0 and add `--recompute-lexical`.
It checks saved COMET-22/GlotLID sidecars and hashes, rather than rerunning those models.

- [All charts (18-page PDF)](../deliverables/results-deck-style/all-model-results.pdf)
- [All metrics (CSV)](../data/replication/evaluation/all-model-metrics.csv)
- [Audit evidence](../deliverables/results-deck-style/release-audit.json)
- [Methods and limitations](../deliverables/results-deck-style/RESULTS-NOTES.md)
- [Audited splits](../data/audited/medium/)
- [Deduplicated term bank](../data/replication/full/bcu_gemma31b.jsonl)
- [Original-cleaner predictions](../outputs/replication-medium/full/)
- [Gemma-12B parser-v2 predictions and raw traces](../outputs/diagnostics/gemma12b-parser-v2/)

## What was run

Languages: Turkish, Ukrainian and Vietnamese. Per language: 584 memory records,
five fixed exemplars and 166 evaluation rows, representing 83 distinct evaluation
sources with two human post-edit references. Splits are disjoint by document,
record ID and normalized source. The full extension has 17,928 predictions and
108 metric cells across six model variants and six conditions.

| Condition | Prompt additions |
|---|---|
| A_zero | No exemplars or retrieved memory; protocol diagnostic for Qwen Base |
| A_clean | Five fixed DivEMT exemplar pairs |
| A_flores8 | Same five plus three retrieved FLORES-dev reference pairs |
| B_gated | Five fixed pairs plus up to three gated sentence-memory pairs |
| C_terms_gemma31b | Five fixed pairs plus matched, gated extracted terms |
| HCM_gemma31b | Five fixed pairs plus sentence memory and extracted terms |

The prepared FLORES-dev pool excludes source overlap with all DivEMT splits.
The five fixed exemplars replace the original experiment's FLORES-dev exemplars.
This is a language/data extension of the method, not reproduction of the original scores.

`replication/upstream` preserves the original compiler, hybrid retrieval formula,
term gating, prompts and decoding. The earlier RRF implementation in `memory_mt`
was not used for these results. Gemma-4-31B-it compiled the terms using the original
prompt, BF16, greedy decoding, three segments per prompt and batch size 16.
The full bank contains 7,320 accepted occurrences and 5,961 deduplicated pairs.
Substring validation establishes occurrence, not semantic correctness.

Translation used batch size 8, BF16, greedy decoding and the upstream output
controls. Standard PyTorch kernels (`use_kernels=False`) avoided offline kernel
downloads. Model identities/revisions are in `data/replication/evaluation/model-extension.json`.
Gemma-12B Instruct uses a separately labelled parser-v2 output-format adapter.
Its original pilot is preserved; parser v2 never rewrites translations or fixes numbers.

Metrics: chrF++, COMET-22 (`Unbabel/wmt22-comet-da`), BLEU and GlotLID.
SSA-COMET is excluded for these languages. All predictions, including empty or
wrong-language outputs, remain in the scores. No independent error-span adoption
metric, significance test or causal resource-level comparison is claimed.

## Controlled rerun

The four 4B models were rerun at batch size 1, because identical prompts gave
different outputs at batch size 8. Results are in `outputs/controlled-repeat/`.

```bash
sbatch cluster/controlled-repeat.sh        # set the variables listed in the script
python replication/check_invariance.py --root outputs/controlled-repeat
python replication/bootstrap.py
python replication/plot_controlled.py    # charts in deliverables/controlled-charts/
```

## Environments

Use Python 3.12 and separate environments for generation and metrics:

```bash
python3.12 -m venv .venv-generation
.venv-generation/bin/python -m pip install -r replication/requirements-generation.txt
python3.12 -m venv .venv-metrics
.venv-metrics/bin/python -m pip install -r replication/requirements-metrics.txt
```

The files pin recorded generator versions and constrain metrics dependencies.
They are not a complete historical environment lock. Use a CUDA-enabled PyTorch
build compatible with the cluster. The recorded allocation was an 80-GB A100,
32 GB host RAM and four CPUs. Compute and login-node Python versions differed;
use a portable Python 3.12 executable with matching site-packages when needed.

Set `MODELS_DIR` to local checkpoint directories named as in the model manifest.
Download the specified revisions; weights are not committed. COMET-22 requires
`wmt22-comet-da/checkpoints/model.ckpt`, its `hparams.yaml`, local `xlm-roberta-large`
encoder files and `glotlid/model.bin`. The score script records their configured
revisions; the release audit does not independently verify checkpoint weights.

## Rerun in a fresh directory

Run model work inside a GPU allocation. Keep the checked-in output snapshots for
comparison. This example reuses the prepared data and rebuilds retrieval caches:

```bash
cp -R data/replication/evaluation data/replication/repeat-01
export MODELS_DIR=/path/to/models
.venv-generation/bin/python replication/evaluate_medium.py retrieve --data data/replication/repeat-01
.venv-generation/bin/python replication/retrieve_eightshot.py --data data/replication/repeat-01
.venv-generation/bin/python replication/evaluate_medium.py generate --data data/replication/repeat-01 --translator qwen4b_base --split pilot --output-root outputs/repeats/repeat-01 --conditions A_zero A_clean A_flores8 B_gated C_terms_gemma31b HCM_gemma31b
.venv-metrics/bin/python replication/score_medium.py --split pilot --output-root outputs/repeats/repeat-01
```

For Gemma-12B, use `--translator gemma12b_it --parser gemma-v2` and a separate
output root such as `outputs/diagnostics/repeat-gemma12-v2`. Inspect the pilot
before using `--split full`. New runs have per-condition protocol manifests;
`--resume` accepts only matching manifests. Historical outputs cannot be silently
resumed because that metadata was not captured at the time.

To rebuild splits from the original DivEMT TSV, run
`python scripts/audit_medium.py --input /path/to/main.tsv --output /fresh/split/directory`.
The checked-in audited inputs can also be validated directly without the raw TSV.
To prepare new evaluation files, use `evaluate_medium.py prepare --data /fresh/data/directory`.
To rebuild the score table from the saved sidecars, run `python replication/summarize_results.py`.
To render charts, install Matplotlib and run `python replication/plot_results.py --all`.

For fresh term extraction, prepare a new directory with `compile_medium.py
--output /fresh/terms --prepare-only` and then run it with `--compiler gemma31b`.
Use `--limit-per-language 2` only for an extraction pilot. The original compiler
saves accepted pairs, not complete raw generations, and does not log zero-pair
completion. Only the memory split is compiled.

## Repository scope

Audited inputs, provenance, term banks, predictions, metrics, raw Gemma-12B traces
and figures are included. Large source archives, model weights, packages, transfer
chunks and local operational status notes are excluded. Data licences and
original contributor attribution are preserved in `THIRD_PARTY_NOTICES.md`.


## Additional AfriqueQwen checkpoints (planned)

`planned-models.json` records exact Hugging Face revisions verified on 2026-12-17.
The adapter registers `afriqwen9b_base` and `afriqwen9b_it_v1` for the 9B
50Langs pretrained/Instruct-v1 pair. It also registers `afriqwen4b_20lang_base`
and `afriqwen4b_20lang_it_v1` for the separate non-50Langs 4B repositories.
Existing 4B results used the **50Langs** pair; none of these additions has been
downloaded or evaluated. The non-50Langs Instruct-v1 repository currently has a
model card headed v2; inspect the pinned metadata before interpreting its version.

Download the pinned revisions into the specified local names under `MODELS_DIR`
before running. Use fresh output directories, preserve raw traces, and address
the controlled-decoding requirements in `REVIEW.md` before claiming memory gains.
The checked-in 36-run audit and plots describe completed runs only; planned
checkpoints are not included in those results.
