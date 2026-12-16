# Data and upstream acknowledgements

The experiment extension and its new commits are by Victor Akinode. Existing upstream work and external datasets retain their original authorship and licences.

## DivEMT

Source: https://huggingface.co/datasets/GroNLP/divemt and https://github.com/gsarti/divemt.
Authors: Gabriele Sarti, Arianna Bisazza, Ana Guerberof Arenas and Antonio Toral.
Paper: DivEMT: Neural Machine Translation Post-Editing Effort Across Typologically Diverse Languages, EMNLP2022, https://aclanthology.org/2022.emnlp-main.532/.
The source dataset is distributed under GPL-3.0; its licence is preserved in licenses/DivEMT-GPL-3.0.txt.
The files in data/audited/medium contain selected post-edit rows, renamed fields and deterministic document splits, with source identifiers retained. Prepared inputs and bilingual term banks derive from those rows.

## FLORES-200

Source: https://github.com/facebookresearch/flores and https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz.
FLORES-200 is released under CC-BY-SA4.0; the source licence is preserved in licenses/FLORES-CC-BY-SA-4.0.txt.
The three-language development pool in data/replication/evaluation/flores_dev_units.jsonl is filtered to exclude normalized English-source overlap with all audited DivEMT splits. The original translations are retained.

## Pinned upstream implementation

replication/upstream preserves files from HenokB/mt-memory commit2a00bc65620d87158eddd715b2a444d940042e74. The original project history and contributor attribution are preserved. Model weights are not included; model identifiers and revisions are recorded in the experiment manifests.
