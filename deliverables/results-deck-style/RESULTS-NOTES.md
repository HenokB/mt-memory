Completed MT experiment extension

Six model variants, six conditions, three target languages (Turkish, Ukrainian, Vietnamese). Every condition has498 reference rows,166 per language,83 distinct sources per language with two human post-edit references. Total17928 predictions, including empty or wrong-language failures.108 language-condition-model score cells.

Conditions: zero-shot; fixed five-shot; eight-shot (same fixed five plus three retrieved FLORES-dev reference translations); sentence memory; term memory; both. Memory conditions use five fixed examples. Retrieval, prompts and generation execute pinned upstream2a00bc65; BF16 greedy batch8. Runtime uses standard PyTorch kernels with use_kernels=False.

Metrics: chrF++, COMET-22, BLEU, GlotLID target probability and top-one accuracy. SSA-COMET excluded per user instruction. No significance tests or causal claims about resource levels. Results are for held-out DivEMT documents and cannot establish cross-source transfer.

Gemma-4-12B Instruct is explicitly labelled parser v2: raw generation revealed an upstream cleaner selecting introductory text or a later turn. The separate adapter extracts existing first-turn translation text and removes limited format headings/markdown. It does not rewrite translations, correct numbers, alter prompts or change decoding. Original pilot and raw traces remain preserved; variant is separately identified in CSV and chart titles. Other five models retain the original cleaner.

Original deck unchanged. Chart footer notes were removed at user request; methods remain documented here and in replication/README.md, manifests and scripts. Charts compare four conditions against a labelled five-shot baseline, and show zero/five/eight-shot controls separately. No missing result is shown as zero. Negative score changes remain visible.

Main conclusion: memory gains are mixed across languages and models, and do not consistently exceed the eight-shot control. A strong no-memory Gemma-31B baseline often leaves limited benefit from retrieved memory. Do not interpret score differences as statistically significant.

Review update: see replication/REVIEW.md and release-audit.json. Qwen Base zero-shot has a high empty-output rate and is treated as a protocol diagnostic. Predictions can differ between identical-prompt no-term controls; condition-specific batching and decoding budgets have not been isolated. Small score changes are not clean causal term-effect estimates. Complete historical environment locks and full prompt/token traces were not captured for all models.
