#!/usr/bin/env python3
"""Public saved-result replay. Python 3 standard library; no network, no API."""
import collections as co, csv, hashlib, itertools, json, math, pathlib, subprocess, sys, tempfile
from decimal import Decimal as D
P=pathlib.Path(__file__).resolve().parent
S=(11,42,77); R={'LOW':0,'MEDIUM':1,'HIGH':2}; RATES={'gemini-3.5-flash-lite':(D('.30'),D('2.50')),'gemini-3.1-flash-lite':(D('.25'),D('1.50'))}
def need(v,msg):
 if not v:raise RuntimeError(msg)
def load(n):return json.loads((P/n).read_text())
def lines(n):return [json.loads(x) for x in (P/n).read_text().splitlines() if x.strip()]
def csvrows(n):
 with (P/n).open(newline='') as f:return list(csv.DictReader(f))
def compare(a,b,path=''):
 if isinstance(a,dict):
  need(a.keys()==b.keys(),path+' keys');return sum(compare(v,b[k],path+'/'+k) for k,v in a.items())
 if isinstance(a,list):
  need(len(a)==len(b),path+' length');return sum(compare(x,y,path+'/'+str(i)) for i,(x,y) in enumerate(zip(a,b)))
 if isinstance(a,(int,float,D)) and not isinstance(a,bool):need(math.isclose(float(a),float(b),abs_tol=1e-8,rel_tol=1e-12),f'{path}: {a} vs {b}')
 else:need(a==b,f'{path}: {a} vs {b}')
 return 1
# Verify release file hashes first.
manifest=load('manifest.json')
for n,h in manifest.items():need(hashlib.sha256((P/n).read_bytes()).hexdigest()==h,'hash mismatch '+n)
print('PUBLIC_FILE_HASHES:',len(manifest),'PASS',flush=True)
subprocess.run([sys.executable,'-I','-B',str(P/'m6/recompute_m6.py')],check=True)
m6=load('m6/data.json')
for typ,k in [('cases','test'),('gold_labels','gold'),('clean_references','refs')]:compare(lines('cases/test/'+typ+'.jsonl'),m6[k],typ)
gold={x['case_id']:x['risk_level'] for x in lines('cases/validation/gold_labels.jsonl')};need(len(gold)==40,'validation gold')
need(len(lines('cases/validation/cases.jsonl'))==40,'validation cases')
rows=lines('m7_saved_decisions.jsonl');need(len(rows)==1920,'row count');arms=co.defaultdict(list)
def category(r):
 if r['status']=='ABSTAIN':need(r['risk_level'] is None,'abstain risk');return 'abstain'
 need(r['status']=='ISSUE','status');d=R[r['risk_level']]-R[gold[r['case_id']]];need(r['correct']==(d==0),'correct flag');return 'correct' if d==0 else 'over' if d>0 else 'under'
for r in rows:need(r['proxy_label']==gold[r['case_id']],'proxy link');arms[r['arm']].append(r)
need(len(arms)==16,'arm count')
for a,rs in arms.items():need(len(rs)==120 and {(x['case_id'],x['seed']) for x in rs}==set(itertools.product(gold,S)),a+' paired grid')
def aggregate(rs):
 c=co.Counter(category(r) for r in rs);n=len(rs);issue=n-c['abstain'];bad=c['over']+c['under'];return dict(n=n,**{k:c[k] for k in ('correct','over','under','abstain')},coverage=issue/n,selective_error=bad/issue if issue else None,verified=sum(r['verification_count'] for r in rs),wrong_verified=sum(category(r) in ('over','under') and r['verification_count']>0 for r in rs),wrong_unverified=sum(category(r) in ('over','under') and not r['verification_count'] for r in rs),abstain_verified=sum(category(r)=='abstain' and r['verification_count']>0 for r in rs),abstain_unverified=sum(category(r)=='abstain' and not r['verification_count'] for r in rs),blocked_removed=sum(r['blocked_removed'] for r in rs),high_under=sum(category(r)=='under' and r['proxy_label']=='HIGH' for r in rs),high_abstain=sum(category(r)=='abstain' and r['proxy_label']=='HIGH' for r in rs),logical_calls=sum(len(r['calls']) for r in rs))
def check_csv(name,keys,values):
 expect=csvrows(name);need(len(expect)==len(values),name+' length');seen=set()
 for x in expect:
  k=tuple(x[k] for k in keys);need(k in values and k not in seen,name+' key');seen.add(k)
  v=values[k];need(set(x)-set(keys)==set(v),name+' fields')
  for f,a in v.items():
   if a is None:need(x[f]=='',name+' N/A')
   else:compare(a,x[f],name+'/'+str(k)+'/'+f)
 print(name,len(expect),'PASS',flush=True)
check_csv('expected_m7_outcomes.csv',['arm'],{(a,):aggregate(rs) for a,rs in arms.items()})
check_csv('expected_m7_per_seed.csv',['arm','seed'],{(a,str(s)):aggregate([r for r in rs if r['seed']==s]) for a,rs in arms.items() for s in S})
check_csv('expected_m7_by_risk.csv',['arm','proxy'],{(a,g):aggregate([r for r in rs if r['proxy_label']==g]) for a,rs in arms.items() for g in R})
# Recompute usage from projected attempt fields, including recorded reuse.
fields=['logical_calls','saved_report_refs','flagged_report_refs','new_report_refs','recorded_attempt_refs','missing_usage_refs','input_tokens','candidate_tokens','thinking_tokens','recorded_service_ms','missing_service_refs','standalone_usd','marginal_recorded_usd']; seed=co.defaultdict(co.Counter);role=co.defaultdict(co.Counter)
for a,rs in arms.items():
 for r in rs:
  k=(a,str(r['seed']));b=seed[k];b['tasks']+=1;b[category(r)]+=1;b['verified']+=r['verification_count'];b['blocked_removed']+=r['blocked_removed']
  for c in r['calls']:
   q=role[k+(c['site'],c['model'])];rate=RATES[c['model']]
   for x in (b,q):
    x['logical_calls']+=1;x['saved_report_refs']+=1;x['flagged_report_refs']+=bool(c['flags']);x['new_report_refs']+=c['new']
   for at in c['attempts']:
    u=at['usage'] or {};i=u.get('prompt_tokens');o=u.get('candidates_tokens');t=u.get('thoughts_tokens');cost=(D(i or 0)*rate[0]+D((o or 0)+(t or 0))*rate[1])/D(1000000)
    for x in (b,q):
     x['recorded_attempt_refs']+=1;x['missing_usage_refs']+=i is None or o is None;x['input_tokens']+=i or 0;x['candidate_tokens']+=o or 0;x['thinking_tokens']+=t or 0;x['recorded_service_ms']+=D(str(at['elapsed_ms'] or 0));x['missing_service_refs']+=at['elapsed_ms'] is None;x['standalone_usd']+=cost
     if c['new']:x['marginal_recorded_usd']+=cost
check_csv('expected_m7_seed_usage.csv',['arm','seed'],{k:{f:b[f] for f in ['tasks','correct','over','under','abstain','verified','blocked_removed']+fields}|{'usd_per_task':D(b['standalone_usd'])/b['tasks'],'service_seconds_per_task':D(b['recorded_service_ms'])/1000/b['tasks']} for k,b in seed.items()})
check_csv('expected_m7_role_usage.csv',['arm','seed','site','model'],{k:{f:b[f] for f in fields} for k,b in role.items()})
probe=lines('seed_probe.jsonl');lookup={(r['model'],r['case_id'],r['seed'],r['repeat']):r for r in probe};need(len(probe)==len(lookup)==24,'seed grid');actual={}
for model in RATES:
 c=co.Counter()
 def pair(x,y,prefix):
  c[prefix+'_full_report']+=x['report_sha256']==y['report_sha256'];c[prefix+'_risk_flags']+=(x['risk'],x['flags_sha256'])==(y['risk'],y['flags_sha256']);c[prefix+'_risk']+=x['risk']==y['risk']
 for case in ('HJ-V001','HJ-V002'):
  for s in S:pair(lookup[model,case,s,1],lookup[model,case,s,2],'same_seed')
  for repeat in (1,2):
   for s,t in itertools.combinations(S,2):pair(lookup[model,case,s,repeat],lookup[model,case,t,repeat],'cross_seed')
 actual[model]=dict(c)
compare(actual,load('expected_seed_probe.json'),'seed');print('SEED_PROBE 24/24 PASS')
# Replay published reduced rerun records and original fixed-evidence median intervention.
sys.path.insert(0,str(P));import rerun_analysis, aggregation_replay_public
rerun=rerun_analysis.analyse(m6,load('rerun_reduced.json'));compare(rerun,load('rerun_summary.json'),'rerun');print('ORIGINAL_SETTINGS_RERUN 61/61 PASS')
addon={str(f.relative_to(P/'m6')):f.read_bytes() for f in (P/'m6').rglob('*') if f.is_file()}
agg=aggregation_replay_public.analyse(addon,(P/'m6/hajj_study/gate.py').read_bytes(),(P/'m6/hajj_study/verify.py').read_bytes());compare(agg,load('aggregation_saved_comparison.json'),'aggregation');print('M6_MEDIAN_GATE_REPLAY 90/90 PASS')
print('PUBLIC_REPLAY: PASS; M6=234; M7=1920; SEEDS=24; RERUN=61; API_CALLS=ZERO')
