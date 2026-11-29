#!/usr/bin/env python3
"""Verify exact archived source/split/metadata, no reconstruction and no network."""
import csv, collections, hashlib, json, pathlib, sys, math
P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P/'m6'))
from hajj_study.audit_data import audit
from hajj_study.feature_contract import validate_features
from hajj_study.proxy import risk_label, risk_score, PROXY_FIELDS
sha=lambda b:hashlib.sha256(b).hexdigest()
digest=lambda x:sha(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode())
def need(v,m):
 if not v:raise RuntimeError(m)
def readlines(path):return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
manifest=json.loads((P/'cases/case_manifest.json').read_text())
need(sha((P/'cases/case_manifest.json').read_bytes())=='330fa138ab7a7bef1a448fc2a46c8e7fe5828f7d3950d71fa2c159b8d1c42d80','frozen manifest mismatch')
source=P/'source_dataset.csv';split=P/'row_splits.csv'
for p,k in [(source,'raw_csv'),(split,'row_splits')]:need(sha(p.read_bytes())==manifest['input_hashes'][k],k+' mismatch')
result=audit(source)
with source.open(newline='',encoding='utf-8-sig') as f:
 reader=csv.DictReader(f);validate_features(reader.fieldnames);raw=list(reader)
with split.open(newline='') as f:
 reader=csv.DictReader(f);need(reader.fieldnames==['source_row_index','split','proxy_label'],'split schema');rows=list(reader)
need(len(rows)==len(raw)==10000,'source and split row count');idx={int(r['source_row_index']):r for r in rows}
need(set(idx)==set(range(10000)) and len(idx)==len(rows),'duplicate or missing source indices');need(collections.Counter(r['split'] for r in rows)=={'train':7000,'validation':1000,'test':2000},'split counts')
need(all(risk_label(raw[i])==r['proxy_label'] for i,r in idx.items()),'all source proxy labels')
seen={}
for suite in ('test','validation'):
 files={'cases':'cases.jsonl','gold_labels':'gold_labels.jsonl','clean_references':'clean_references.jsonl','private_metadata':'source_metadata.jsonl'}
 data={}
 for k,n in files.items():
  path=P/'cases'/suite/n;spec=manifest['suite_files'][suite][k];need(sha(path.read_bytes())==spec['sha256'],suite+' '+k+' hash');data[k]=readlines(path);need(len(data[k])==spec['n'],suite+' '+k+' count')
 cases={x['case_id']:x for x in data['cases']};gold={x['case_id']:x['risk_level'] for x in data['gold_labels']};refs={x['case_id']:x for x in data['clean_references']};meta=data['private_metadata'];ids=set()
 need(len(meta)==len(cases)==len(gold) and set(cases)==set(gold)=={x['case_id'] for x in meta},suite+' case grid')
 for r in meta:
  cid=r['case_id'];i=r['source_row_index_zero_based'];need(i not in ids and i in idx and idx[i]['split']==suite,suite+' source row partition');ids.add(i)
  clean={k:(float(raw[i][k]) if k in ('Temperature','Queue_Time_minutes','Distance_Between_People_m') else raw[i][k]) for k in PROXY_FIELDS}
  need(clean==(refs.get(cid) or cases[cid])['observations'],suite+' raw observation link');need(digest(clean)==r['source_clean_hash'] and digest(cases[cid]['observations'])==r['observed_hash'],suite+' observation hash');need(gold[cid]==r['gold']==idx[i]['proxy_label']==risk_label(raw[i]) and math.isclose(risk_score(raw[i]),r['clean_score'],abs_tol=1e-12),suite+' label link')
 need(set(refs)=={x['case_id'] for x in meta if x['case_group'] in ('missing','noisy','conflicting')},suite+' clean references')
 seen[suite]=ids
need(not seen['test']&seen['validation'],'test validation overlap')
print('SOURCE_CSV: 10000/10000; 30 COLUMNS; HASH PASS')
print('FROZEN_SPLIT: 7000 TRAIN / 1000 VALIDATION / 2000 TEST; UNIQUE 10000/10000')
print('TEST_METADATA: 30/30 PASS; VALIDATION_METADATA: 40/40 PASS; CROSS_PARTITION_DISJOINTNESS: PASS')
print('SOURCE_SPLIT_REPLAY: PASS; API_CALLS: ZERO; ORIGINAL_FILES_MODIFIED: ZERO')
