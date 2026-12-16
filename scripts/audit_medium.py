import csv,json,hashlib,tarfile
from pathlib import Path
from collections import Counter
from memory_mt.core import write,canonical,validate
csv.field_size_limit(10000000)
root=Path('data');out=root/'audited'/'medium';out.mkdir(parents=True,exist_ok=True)
report={'divemt':{},'mlqe':{},'qt21':'Not downloaded: landing page accessible by HTTP, download endpoint/terms unresolved.'}
with (root/'raw/divemt/main.tsv').open(encoding='utf-8',newline='') as f:raw=list(csv.DictReader(f,delimiter='\t'))
for lang,name in [('tur','Turkish'),('ukr','Ukrainian'),('vie','Vietnamese')]:
 selected=[r for r in raw if r['lang_id']==lang and r['translation_type']=='pe']
 rows=[{'id':r['unit_id'],'lang':lang,'lang_name':name,'source':r['src_text'],'mt':r['mt_text'],'target':r['tgt_text'],'document_id':'divemt-'+r['doc_id'],'provenance':{'dataset':'DivEMT','task_type':r['task_type'],'subject_id':r['subject_id'],'flores_id':r['flores_id']}} for r in selected]
 validate(rows)
 docs=sorted({r['document_id'] for r in rows}); sets={'memory':[],'shots':[],'evaluation':[]}
 # Stable document assignment. Multiple editors/MT systems for a document stay together.
 for r in rows:
  bucket=int(hashlib.sha256(r['document_id'].encode()).hexdigest(),16)%10
  sets['evaluation' if bucket>=8 else 'shots' if bucket==7 else 'memory'].append(r)
 # Fixed shots: one version of each source, at most five.
 unique={}
 for r in sets['shots']:unique.setdefault(canonical(r['source']),r)
 sets['shots']=list(unique.values())[:5]
 # Exact source repeats across documents cannot leak from memory or shots into evaluation.
 forbidden={canonical(r['source']) for r in sets['evaluation']}
 for s in ['memory','shots']:sets[s]=[r for r in sets[s] if canonical(r['source']) not in forbidden]
 for s,records in sets.items():write(out/lang/(s+'.jsonl'),records)
 report['divemt'][lang]={'pe_rows':len(rows),'task_counts':dict(Counter(r['task_type'] for r in selected)),'unique_sources':len({canonical(r['source']) for r in rows}),'documents':len(docs),'empty_triplets':sum(not all(r[k].strip() for k in ['source','mt','target']) for r in rows),'unchanged':sum(r['mt']==r['target'] for r in rows),'pilot_split':{s:len(v) for s,v in sets.items()}}
 config={'memory':str(out/lang/'memory.jsonl'),'shots':str(out/lang/'shots.jsonl'),'evaluation':str(out/lang/'evaluation.jsonl'),'shots_count':len(sets['shots']),'exclude_documents':True,'output':str(out/lang/'pilot-output'),'model':'REPLACE_WITH_LOCAL_MODEL','embedding_model':'REPLACE_WITH_LOCAL_QWEN_EMBEDDING','chat':True}
 (out/lang/'pilot.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
for pair in ['et-en','ro-en']:
 entries=[]
 for split in ['train','dev','test']:
  archive=root/'raw/mlqe-pe/data/post-editing'/split/(pair+'-'+split+'.tar.gz')
  with tarfile.open(archive) as t:
   sides={}
   for ext in ['src','mt','pe']:
    member=next(m for m in t.getmembers() if m.isfile() and m.name.endswith('.'+ext))
    sides[ext]=t.extractfile(member).read().decode('utf-8-sig').split('\n')
    if sides[ext][-1]=='':sides[ext].pop()
   entries.append({'split':split,'counts':{k:len(v) for k,v in sides.items()},'pe_sample':sides['pe'][0]})
 report['mlqe'][pair]={'post_edit_language':'English','splits':entries}
report['czech']='Downloaded test21 and goldlabels archives inspected: no .pe file. Not converted to triplets.'
report['raw_sha256']={'divemt/main.tsv':hashlib.sha256((root/'raw/divemt/main.tsv').read_bytes()).hexdigest()}
(out/'audit.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=True,indent=2))
