"""Recreate the presentation's grouped-bar and baseline-vs-memory charts.

Reads verified local full-run results only. Never plots missing scores as zero.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.plot-deps'))
import json
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

OUT=ROOT/'deliverables/results-deck-style'
OUT.mkdir(parents=True,exist_ok=True)
TRANSLATOR='qwen4b_base'
MODEL_NAMES={'qwen4b_base':'Qwen3.5-4B-Base','qwen4b_it':'Qwen3.5-4B Instruct',
             'afriqwen4b_base':'AfriqueQwen3.5-4B Base','afriqwen4b_it':'AfriqueQwen3.5-4B Instruct',
             'gemma31b_base':'Gemma-4-31B Base',
             'gemma12b_it_parser_v2':'Gemma-4-12B Instruct (parser v2)'}
CONDITIONS=['A_clean','B_gated','C_terms_gemma31b','HCM_gemma31b']
LABELS=['No memory (5-shot)','Sentence only','Terms only','Both together']
COLORS=['#BDBDBD','#56B4E9','#E69F00','#0072B2']
LANGS=['tur','ukr','vie']
NAMES=['Turkish','Ukrainian','Vietnamese']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':18,'axes.titleweight':'bold','axes.spines.top':False,'axes.spines.right':False})


def main():
    global OUT
    OUT=ROOT/'deliverables/results-deck-style'
    if TRANSLATOR!='qwen4b_base':OUT=OUT/TRANSLATOR
    OUT.mkdir(parents=True,exist_ok=True)
    title=MODEL_NAMES[TRANSLATOR]+' on DivEMT (3 languages)'
    source_root=ROOT/'outputs/replication-medium/full'
    run_prefix=TRANSLATOR
    if TRANSLATOR=='gemma12b_it_parser_v2':
        source_root=ROOT/'outputs/diagnostics/gemma12b-parser-v2/full'
        run_prefix='gemma12b_it'
    scores=[]
    for c in CONDITIONS:
        p=source_root/(run_prefix+'__'+c)/'metrics-comet22.json'
        for cell in json.loads(p.read_text(encoding='utf-8'))['cells']:scores.append(dict(cell,condition=c))
    report={'scores':scores}
    lookup={(r['condition'],r['lang']):r for r in report['scores']}
    assert all(lookup[c,l]['n']==166 for c in CONDITIONS for l in LANGS)
    metrics=[('chrF++','chrf_plus_plus',lookup)]
    comet={}
    for c in CONDITIONS:
        p=source_root/(run_prefix+'__'+c)/'metrics-comet22.json'
        if p.exists():
            r=json.loads(p.read_text(encoding='utf-8'))
            for cell in r['cells']:comet[c,cell['lang']]=cell
    if all((c,l) in comet for c in CONDITIONS for l in LANGS):metrics.append(('COMET-22','comet22',comet))
    figures=[]
    for effect in [False,True]:
        fig,axes=plt.subplots(1,len(metrics),figsize=(16,8.5),squeeze=False)
        fig.suptitle(title,fontsize=25,fontweight='bold',y=.96)
        fig.text(.5,.885,'No memory vs both memories' if effect else 'Four-condition comparison',ha='center',fontsize=17)
        for ax,(name,key,data) in zip(axes[0],metrics):
            selected=[0,3] if effect else list(range(4))
            width=.24 if effect else .19
            x=np.arange(3)
            all_values=[]
            for j,index in enumerate(selected):
                c=CONDITIONS[index]
                values=[data[c,l][key] for l in LANGS];all_values+=values
                pos=x+(j-(len(selected)-1)/2)*width
                bars=ax.bar(pos,values,width=width*.96,color=COLORS[index],label=LABELS[index],zorder=3)
                if not effect:
                    if len(metrics)==1:
                        ax.bar_label(bars,labels=[f'{v:.2f}' for v in values],fontsize=11,padding=4)
                elif index==3:
                    for k,v in enumerate(values):
                        delta=v-data['A_clean',LANGS[k]][key]
                        ax.text(pos[k],max(v,data['A_clean',LANGS[k]][key])+max(all_values)*.035,
                                f'{delta:+.3f}' if name=='COMET-22' else f'{delta:+.2f}',
                                ha='center',fontsize=17,fontweight='bold',color='#00558B')
            ax.set_title(name,fontsize=23,pad=20)
            ax.set_ylabel(name,fontsize=20)
            ax.set_xticks(x,NAMES,fontsize=18)
            ax.set_ylim(0,1 if name=='COMET-22' else 70)
            ax.grid(axis='y',linestyle='--',alpha=.28,zorder=0)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='lower center',bbox_to_anchor=(.5,.095),ncol=2 if effect else 4,frameon=False,fontsize=15)
        fig.subplots_adjust(left=.085,right=.98,top=.79,bottom=.25,wspace=.25)
        stem='memory-effect' if effect else 'four-conditions'
        for ext in ['png','svg','pdf']:fig.savefig(OUT/(stem+'.'+ext),dpi=160,facecolor='white')
        figures.append(fig)
    controls={}
    for c in ['A_zero','A_clean','A_flores8']:
        p=source_root/(run_prefix+'__'+c)/'metrics-comet22.json'
        if p.exists():
            for cell in json.loads(p.read_text(encoding='utf-8'))['cells']:controls[c,cell['lang']]=cell
    if len(controls)==9:
        fig,axes=plt.subplots(1,2,figsize=(16,8.5))
        fig.suptitle(title,fontsize=25,fontweight='bold',y=.96)
        fig.text(.5,.885,'No-memory controls with zero, five and eight shots',ha='center',fontsize=17)
        for ax,(name,key) in zip(axes,[('chrF++','chrf_plus_plus'),('COMET-22','comet22')]):
            zero_label = 'Zero-shot (diagnostic)' if TRANSLATOR=='qwen4b_base' else 'Zero-shot'
            for j,(c,label,color) in enumerate(zip(['A_zero','A_clean','A_flores8'],[zero_label,'Five-shot','Eight-shot'],['#757575','#BDBDBD','#9467BD'])):
                values=[controls[c,l][key] for l in LANGS]
                bars=ax.bar(np.arange(3)+(j-1)*.25,values,width=.24,color=color,label=label,zorder=3)
                ax.bar_label(bars,labels=[f'{v:.3f}' if key=='comet22' else f'{v:.2f}' for v in values],fontsize=10,padding=4)
            ax.set_title(name,fontsize=23,pad=20);ax.set_ylabel(name,fontsize=20)
            ax.set_xticks(np.arange(3),NAMES,fontsize=17);ax.set_ylim(0,1 if name=='COMET-22' else 70)
            ax.grid(axis='y',linestyle='--',alpha=.28,zorder=0)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.5,.095),ncol=3,frameon=False,fontsize=15)
        fig.subplots_adjust(left=.075,right=.98,top=.79,bottom=.25,wspace=.25)
        for ext in ['png','svg','pdf']:fig.savefig(OUT/('shot-controls.'+ext),dpi=160,facecolor='white')
        figures.append(fig)
    with PdfPages(OUT/'results-charts.pdf') as pdf:
        for fig in figures:pdf.savefig(fig,facecolor='white')
    for fig in figures:plt.close(fig)
    rows=[dict(language=NAMES[LANGS.index(l)],condition=LABELS[CONDITIONS.index(c)],chrf_plus_plus=lookup[c,l]['chrf_plus_plus'],
               delta_vs_five_shot=lookup[c,l]['chrf_plus_plus']-lookup['A_clean',l]['chrf_plus_plus'],n=166) for l in LANGS for c in CONDITIONS]
    with (OUT/'chart-data.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    (OUT/'README.md').write_text('Charts reproduce the presentation result-figure structure and colours. Original deck is unchanged. Source: verified '+MODEL_NAMES[TRANSLATOR]+' DivEMT full evaluation. Only completed full-run metrics are plotted. SSA-COMET is excluded. Five-shot baseline is explicitly labelled; controls separately compare zero/five/eight shots. SVG is editable; CSV contains exact backing values. Rerun: python replication/plot_results.py --all.\n',encoding='utf-8')
    print(OUT)
    return figures


if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('--all',action='store_true');ap.add_argument('--translator',choices=list(MODEL_NAMES),default='qwen4b_base');args=ap.parse_args()
    if args.all:
        figures=[]
        for TRANSLATOR in MODEL_NAMES:
            if TRANSLATOR=='gemma12b_it_parser_v2' and not (ROOT/'outputs/diagnostics/gemma12b-parser-v2/full/gemma12b_it__HCM_gemma31b/metrics-comet22.json').exists():
                print('Pending: Gemma-12B parser-v2 full metrics');continue
            figures.extend(main())
        with PdfPages(ROOT/'deliverables/results-deck-style/all-model-results.pdf') as pdf:
            for fig in figures:pdf.savefig(fig,facecolor='white')
    else:
        TRANSLATOR=args.translator;main()
