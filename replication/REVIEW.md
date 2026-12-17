# Review of the medium-resource extension

The saved results are traceable exploratory experiment outputs. This review
distinguishes structural checks from the controls still needed for causal claims.

## Checks that passed

- 36 complete runs, 17,928 predictions and 108 model/condition/language metric cells.
- Matching evaluation keys, sources, references and metric-input hashes.
- Document, record-ID and normalized English-source separation across memory,
  fixed exemplars and evaluation for Turkish, Ukrainian and Vietnamese.
- FLORES-dev reference-pool exclusion against all three DivEMT splits.
- All 7,320 accepted term occurrences occur in their English/human-post-edit
  source rows. The deduplicated bank contains 5,961 pairs. This checks textual
  occurrence, not bilingual semantic correctness. The `is_fix` flag records a
  target phrase being absent from the MT draft; it is not an expert error judgement.
- The pinned files in `replication/upstream` match the original implementation.
- No credential-like strings were found in the staged extension during the push
  review. Downloaded packages, checkpoints and transfer caches were excluded.

Machine-readable evidence: `deliverables/results-deck-style/release-audit.json`.
The lexical audit was run and recomputed chrF++ and BLEU for every saved run; all values matched.
COMET-22 and GlotLID are checked against saved sidecars and prediction hashes;
the offline structural audit does not independently rerun those neural models.

## Research limitations requiring follow-up

### Zero-shot output failures

Qwen Base produced 378 empty outputs out of 498 zero-shot records. The inherited
generation protocol stops base-model batches using newline/EOS criteria, and the
cleaner keeps the first line. The saved run does not retain Qwen's raw outputs,
so this review cannot distinguish the contributions of generation, stopping and
cleaning. Treat this condition as a protocol diagnostic rather than evidence
that the model lacks the language capability. Empty outputs remain in every
score; no failed row has been removed. The plot legend and CSV now flag this.

### Identical-prompt controls do not always produce identical predictions

For 360 rows per model, the term condition matched no query terms. Under the
pinned prompt builder, these prompts have the same five examples and English
query as the five-shot baseline. Nevertheless, the predictions differ:

| Model | No-term rows | Different predictions |
|---|---:|---:|
| Qwen Base | 360 | 46 |
| Qwen Instruct | 360 | 45 |
| AfriqueQwen Base | 360 | 59 |
| AfriqueQwen Instruct | 360 | 76 |
| Gemma-31B Base | 360 | 36 |
| Gemma-12B Instruct, parser v2 | 360 | 34 |

The upstream generator sorts each condition by prompt length and computes output
budgets per batch. Conditions can therefore have different batch composition,
padding and output budgets; BF16 numerical effects are another possible factor.
The exact cause has not been isolated. Small score differences cannot be
attributed entirely to adding terms until a controlled repeat holds batching
and per-example decoding budgets fixed and verifies this invariance check.
No historical prediction, score or decoding setting was changed in this review.

### Parser and reference protocol differences

Gemma-12B uses a separately labelled parser-v2 adapter because the inherited
cleaner could select introductory text or a later turn. Raw outputs and the
original pilot are preserved. Other models retain the original cleaner. Direct
cross-model comparisons are therefore subject to this processing difference.

Evaluation has 83 distinct sources per language with two human post-edit
references represented as 166 scored records. These are not 166 independent
source sentences. Any future uncertainty analysis should group repeated source
records and account for document dependence.

The fixed five examples are DivEMT post-edits, whereas the original deck used
FLORES-dev examples. The eight-shot control adds three FLORES-dev reference
pairs. Memory is gated and can supply fewer than three retrieved examples.
These adaptations must accompany any comparison with the original results.

No statistical-significance or causal resource-level conclusion is established.
The extension evaluates held-out DivEMT documents; it does not by itself answer
the presentation's cross-source-transfer question. Human post-edits and extracted
terms have not received an independent bilingual accuracy review.

## Packaging and reproducibility corrections

- Fixed `scripts/audit_medium.py`: the documented invocation previously failed
  to import `memory_mt` and also required unrelated MLQE downloads. It now uses
  the standard library, has a proper CLI, reproduces the checked-in splits and
  refuses to replace a differing existing split.
- Added separate generator/metrics dependency constraints and rerun instructions.
  Recorded generator versions are pinned. A complete historical environment
  lock was not saved; the metrics file is an install constraint set, not such a lock.
- Added a read-only release auditor, a deterministic score-table builder and
  regression tests for observed parser failures and stale-run protection.
- Added prospective per-condition run manifests. New generation refuses silent
  reuse of saved predictions; `--resume` requires the same manifest. Historical
  runs lack these manifests and must be preserved in their existing directories.
  This guard does not retroactively certify model weights or old runtime state.
- Removed stale Slurm/download status notes from version control. These contained
  local paths and superseded states, not experiment inputs. Local copies remain.
- Clearly labelled `memory_mt` as an unused legacy prototype. Its four original
  unit tests were not tests of the reported HCM experiment; the new audit checks
  the actual released data and results.

The implementation and reporting cleanup does not resolve the outstanding
experimental controls above. Present these findings as exploratory results.
