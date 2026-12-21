# Can a frozen model learn from corrections?

Code, data and results for the COMP 599 (Multilingual Representation Learning) final project, a study of **memory prompting for machine translation**. Human post-edits are stored in an external memory, the entries relevant to each new sentence are retrieved, and they are added to the prompt of a frozen language model. No model is trained.

Authors: Henok Ademtew and Victor Akinode.

## What was done

The project has two parts, and the paper reports the second as the main design.

1. **Exploration (Henok).** Which form of memory works best on six African languages? It compares sentence pairs (B), a glossary of changed words (C), natural-language rules with exceptions (D), rules restricted to corrections an LLM judge preferred (Dj), and copying the nearest stored translation. Sentence pairs came out best. This part used a repetition penalty of 1.12 and no repeated 3-grams that also counted the prompt, so its absolute scores are lower than in the main design and cannot be compared with it.
2. **Main design (Victor).** One design on nine languages, six African (Hausa, Igbo, Swahili, Yoruba, Zulu, Amharic) and three mid-resource (Turkish, Ukrainian, Vietnamese). It compares sentence memory (SM) and term memory (TM) with zero-shot, five-shot and eight-shot prompting on four 4B models, Qwen3.5 and AfriqueQwen in base and instruct versions. Gemma-4 12B and 31B, and the 9B AfriqueQwen models, run on the three mid-resource languages only.

Everything translates **from English into the target language**, and every post-edit is in the target language.

## Main findings

- On African Wikipedia, sentence memory raises chrF++ over five-shot by 3.8 to 9.4 points and beats eight-shot for all four 4B models. SSA-COMET agrees only for the two Qwen3.5 models. For AfriqueQwen it is flat or slightly lower, and about a third to half of the Yoruba chrF++ gain comes from matching Wikipedia's diacritics.
- On Turkish, Ukrainian and Vietnamese, sentence memory improves COMET-22 over five-shot for five of eight models, but once each English source appears only once no model stays ahead of eight-shot.
- Replacing each retrieved post-edit with the raw machine translation it came from changes little for three of four models, so most of the gain comes from seeing related sentences rather than their corrections.
- Term memory helps almost nothing.

Details, intervals and caveats are in the paper and in [replication/REVIEW.md](replication/REVIEW.md).

## Data sources

| Data | Used for | Source |
|---|---|---|
| Wikipedia post-edit preferences (Hausa, Igbo, Swahili, Yoruba, Zulu) | African memory and test sets | El Oirghi, Gwadabe and Carpuat (2026), [AfricaNLP paper](https://aclanthology.org/2026.africanlp-main.15/). **Dataset link and access terms to be added by Henok.** |
| AfriDoc-MT | Amharic test set and substitute memory | Alabi et al. (2025), [GitHub](https://github.com/masakhane-io/afridoc-mt), [paper](https://aclanthology.org/2025.emnlp-main.1413) |
| DivEMT | Turkish, Ukrainian and Vietnamese memory and test sets | Sarti et al. (2022), [Hugging Face](https://huggingface.co/datasets/GroNLP/divemt), [GitHub](https://github.com/gsarti/divemt), GPL-3.0 |
| FLORES-200 | Five fixed exemplars and the eight-shot extra pairs | [facebookresearch/flores](https://github.com/facebookresearch/flores), CC-BY-SA-4.0 |

How each was turned into splits:

- **African Wikipedia.** A segment enters memory only if a strict majority of annotators preferred the post-edit, which leaves 2,049 segments (475 Hausa, 383 Igbo, 425 Swahili, 593 Yoruba, 173 Zulu). Each is also a test sentence, translated with itself removed from memory.
- **Amharic.** There are no post-edits, so the memory is substitute "corrections", the differences between NLLB-200 1.3B translations of AfriDoc training sentences and their human references (12,957 records). The test set is the 1,947-sentence development split.
- **DivEMT.** Per language, 584 memory records (292 English sources, each post-edited from two machine translation systems), five fixed exemplars from one document and 166 test rows (83 sources, 21 documents). No document, record ID or source appears in two splits. Splits are in [data/audited/medium](data/audited/medium). Term banks (5,961 pairs) were built with Gemma-4-31B-it.

Licences and notices are in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Method in brief

- **Retrieval.** Each candidate is scored as .55 dense (Qwen3-Embedding-0.6B) + .25 BM25 + .12 character 4-gram + .08 length. A memory unit qualifies if the score is at least .415 or the dense score is at least .60, later picks must be within .085 of the best, and at most three units of up to 120 words go in the prompt.
- **Conditions.** `A_zero`, `A_clean` (five-shot), `A_flores8` (eight-shot), `B_gated` (sentence memory), `C_terms_gemma31b` (term memory), `HCM_gemma31b` (both). Eight-shot adds three retrieved FLORES-dev pairs that involve no post-editing.
- **Decoding.** Greedy, repetition penalty 1.06, no repeated 5-grams on new tokens only. Instruct models get one chat turn with reasoning disabled, base models stop at the first newline. The 4B runs use batch size 1, which removes batch-dependent differences.
- **Metrics.** chrF++ and BLEU (SacreBLEU), COMET-22 for the three mid-resource languages, SSA-COMET for the African ones, and GlotLID language identification. Intervals are 95% bootstrap intervals that resample English documents (DivEMT) or Wikipedia articles (African).

## Repository layout

```text
code/             original pipeline by Henok (exploration, forms of memory)
replication/      main design: generation, scoring, statistics, checks
  upstream/         pinned copy of the original code the runs build on
cluster/          Slurm scripts for the Mila cluster
data/audited/     DivEMT splits for Turkish, Ukrainian, Vietnamese
data/hcm/, data/memory_exp/   African memory banks, retrieval files, eval sets
data/replication/ term banks, manifests and score tables
outputs/          predictions and metrics, one folder per experiment
deliverables/     charts and results notes
memory_mt/        earlier standalone pipeline, kept for reference
```

| Output folder | Contents |
|---|---|
| `outputs/replication-medium` | first runs on the three mid-resource languages |
| `outputs/controlled-repeat` | batch-size-1 reruns, 4B and 9B models, and `bootstrap.json` |
| `outputs/dedup-memory` | one memory pair per English source |
| `outputs/raw-mt-memory` | raw machine translation shown in place of the post-edit |
| `outputs/africa` | predictions for the six African languages (`predictions/`), `stats.json` (chrF++) and `ssa-stats.json` (SSA-COMET) |
| `outputs/diagnostics` | Gemma-12B parser-v2 traces |

## Reproducing

```bash
# generation environment, and a separate metrics environment
pip install -r replication/requirements-generation.txt
pip install -r replication/requirements-metrics.txt
export MODELS_DIR=/path/to/models   # Qwen3.5, AfriqueQwen, Gemma-4, Qwen3-Embedding-0.6B, wmt22-comet-da, glotlid
```

Check the released numbers without downloading any model:

```bash
python replication/audit_release.py
python -m unittest discover -s tests -v
```

**Mid-resource languages.**

```bash
python replication/evaluate_medium.py generate --translator qwen4b_base --split full --batch-size 1 \
    --output-root outputs/my-run
python replication/score_medium.py --output-root outputs/my-run        # COMET-22, chrF++, BLEU, GlotLID
python replication/bootstrap.py                                         # document-clustered intervals
```

`replication/dedup_memory.py` and `replication/swap_memory.py` take the same arguments and run the one-pair-per-source and raw-translation checks. `cluster/controlled-repeat.sh` and `cluster/afrique9b-pilot.sh` are the Slurm versions.

**African languages.**

```bash
python replication/evaluate_africa.py prepare
python replication/evaluate_africa.py generate --data data/africa --split full --batch-size 1 \
    --translator qwen4b_base --output-root outputs/africa --conditions A_clean B_gated A_flores8 A_zero
python replication/score_africa.py --output-root outputs/africa         # chrF++, BLEU, GlotLID, per sentence
python replication/score_ssa.py --output-root outputs/africa            # SSA-COMET
python replication/africa_stats.py DIR OUT.json                         # article-clustered intervals, chrF++
python replication/ssa_stats.py DIR OUT.json                            # same, SSA-COMET
```

SSA-COMET needs [McGill-NLP/ssa-comet-mtl](https://huggingface.co/McGill-NLP/ssa-comet-mtl) (about 2.3 GB) in `$MODELS_DIR/ssa-comet-mtl`, plus the config and tokenizer of its encoder, [Davlan/afro-xlmr-large-76L](https://huggingface.co/Davlan/afro-xlmr-large-76L), in `$MODELS_DIR/afro-xlmr-large-76L`. The weights themselves come from the checkpoint.

The exploration pipeline is documented in `code/` (`hcm_run.py`, `hcm_score_all.py`); its conditions are `A_flores8`, `B_gated`, `C_terms_*` and `HCM_*`.

## Status and limitations

- The African term-memory and combined runs did not finish and are not reported.
- Predictions and some evaluation scripts from the exploration are not yet in the repository.
- The mid-resource test set has only 21 English documents, and the 9B and Gemma models were not rerun with one pair per source.
- No speaker judged any output. Prompts that matched no memory are identical to the five-shot prompt, but batch size 8 runs still showed output differences, which is why the 4B models use batch size 1.
- Model weights and checkpoints are not included. Model identifiers and revisions are recorded in the run manifests.
