"""Draw the per-model result charts with the repository's own plotting script.

The 4B models are read from the batch-size-1 rerun in outputs/controlled-repeat, the Gemma
models from their original runs. Writes deliverables/controlled-charts/*.pdf.
Needs matplotlib; set PLOT_DEPS to a folder that has it if it is not installed.
"""
import importlib.util
import os
import shutil
import sys
import tempfile
from pathlib import Path

if os.environ.get('PLOT_DEPS'):
    sys.path.insert(0, os.environ['PLOT_DEPS'])
REPO = Path(__file__).resolve().parents[1]
OUT = REPO / 'deliverables/controlled-charts'
spec = importlib.util.spec_from_file_location('plot_results', REPO / 'replication/plot_results.py')
plot = importlib.util.module_from_spec(spec)
spec.loader.exec_module(plot)
# TrueType fonts keep the text in the PDFs selectable and searchable
plot.plt.rcParams.update({'pdf.fonttype': 42, 'ps.fonttype': 42})

CONTROLLED = ['qwen4b_base', 'qwen4b_it', 'afriqwen4b_base', 'afriqwen4b_it']
CONDS = ['A_zero', 'A_clean', 'A_flores8', 'B_gated', 'C_terms_gemma31b', 'HCM_gemma31b']
G12 = 'outputs/diagnostics/gemma12b-parser-v2/full'
GEM = 'outputs/replication-medium/full'


def stage(source, root, run):
    for c in CONDS:
        target = root / f'{run}__{c}'
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy(source / f'{run.split("/")[-1]}__{c}/metrics-comet22.json', target)


with tempfile.TemporaryDirectory() as tmp:
    tmp = Path(tmp)
    for m in CONTROLLED:
        stage(REPO / 'outputs/controlled-repeat', tmp / GEM, m)
    stage(REPO / GEM, tmp / GEM, 'gemma31b_base')
    stage(REPO / G12, tmp / G12, 'gemma12b_it')
    plot.ROOT = tmp
    OUT.mkdir(parents=True, exist_ok=True)
    for name in plot.MODEL_NAMES:
        plot.TRANSLATOR = name
        plot.main()
        source = tmp / 'deliverables/results-deck-style'
        if name != 'qwen4b_base':
            source = source / name
        key = name.replace('_parser_v2', '')
        for chart in ['four-conditions', 'memory-effect', 'shot-controls']:
            shutil.copy(source / f'{chart}.pdf', OUT / f'{key}-{chart}.pdf')
print('wrote', len(list(OUT.glob('*.pdf'))), 'charts to', OUT)
