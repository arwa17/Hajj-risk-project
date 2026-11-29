#!/usr/bin/env python3
"""Offline matched rerun analysis; no provider requests. All cost values are recorded-token equivalents."""
import collections as co, hashlib, io, json, math, zipfile
V4='CPCS683_FINAL_INSTRUCTOR_RECHECK_V4_PRIVATE.zip'
V4_SHA='c62d716cd4244aafba0f88cabf9d3126b54dad656182eb350a01bdd627d41424'
R={'LOW':0,'MEDIUM':1,'HIGH':2}
def need(x,msg):
 if not x:raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def members(blob):
 with zipfile.ZipFile(io.BytesIO(blob)) as z:
  need(len(z.namelist())==len(set(z.namelist())) and z.testzip() is None,'invalid zip');return {n:z.read(n) for n in z.namelist() if not n.endswith('/')}
def data4(blob):
 need(sha(blob)==V4_SHA,'V4 SHA mismatch');v=members(blob);v2=members(v['CPCS683_FINAL_INSTRUCTOR_RECHECK_V2_PRIVATE.zip']);return json.loads(members(v2['M6_FULL_SCORING_ADDON.zip'])['data.json'])
def measured(r,g):
 need(r['event']=='DONE' and r['final_status'] in ('ISSUE','ABSTAIN'),'noncompleted outcome')
 s=r['final_status'];risk=r['final_risk_level'];need((s=='ISSUE' and risk in R) or (s=='ABSTAIN' and risk is None),'invalid decision')
 c=r['call_log'];f=r['previous_failures'];need(len(c)==4+2*r['verification_count'],'role count')
 a=[a for x in c+f for a in x['attempts']];t={k:sum((a1.get('usage') or {}).get(k,0) or 0 for a1 in a) for k in ('prompt_tokens','candidates_tokens','thoughts_tokens','total_tokens')};missing=sum(not isinstance((a1.get('usage') or {}).get('prompt_tokens'),int) or not isinstance((a1.get('usage') or {}).get('candidates_tokens'),int) for a1 in a)
 outcome='abstain' if s=='ABSTAIN' else 'correct' if risk==g else 'over' if R[risk]>R[g] else 'under'
 return {'status':s,'risk':risk,'outcome':outcome,'verification':r['verification_count'],'logical':len(c)+len(f),'attempts':len(a),'missing_usage':missing,'input':t['prompt_tokens'],'output':t['candidates_tokens']+t['thoughts_tokens'],'total':t['total_tokens'],'wall_ms':r['wall_elapsed_ms'],'service_ms':sum(x['elapsed_ms'] for x in a if isinstance(x.get('elapsed_ms'),(int,float)) and math.isfinite(x['elapsed_ms']) and x['elapsed_ms']>=0),'usd':(t['prompt_tokens']*.30+(t['candidates_tokens']+t['thoughts_tokens'])*2.50)/1e6,'prior_failures':len(f)}
def stats(rows):
 n=len(rows);c=co.Counter(r['outcome'] for r in rows);issued=c['correct']+c['over']+c['under']; sums={k:sum(r[k] for r in rows) for k in ['logical','attempts','missing_usage','input','output','total','wall_ms','service_ms','usd','prior_failures','verification']}
 return {'n':n,'counts':{k:c[k] for k in ('correct','over','under','abstain','failed')},'coverage':issued/n,'selective_error':(c['over']+c['under'])/issued,'sum':sums,'mean_wall_s':sums['wall_ms']/n/1000,'mean_service_s':sums['service_ms']/n/1000,'mean_attempts':sums['attempts']/n,'mean_logical':sums['logical']/n,'mean_usd':sums['usd']/n}
def analyse(d, payload):
 gold={r['case_id']:r['risk_level'] for r in d['gold']};old={r['run_key']:r for r in d['multi']};new={r['run_key']:r for r in payload['rows']};need(len(new)==len(payload['rows'])==61,'new grid')
 ordered=[f'{stage}|{c["case_id"]}|{seed}' for seed in (11,42,77) for stage,cases in [('test',d['test']),('clean_reference',d['refs'])] for c in cases];need(len(ordered)==117 and set(ordered)==set(old),'original grid');targets=ordered[56:];need(set(new)==set(targets),'affected keys');need(payload['retry_limit']==2,'retry policy');pairs=[]
 for k in targets:
  x,y=old[k],new[k];g=gold[x['case_id']]
  for f in ('case_id','condition','stage','seed','input_observations','ml_prediction','frozen_manifest_sha256','model_version_frozen'):need(x[f]==y[f],f'{k} {f} mismatch')
  need(not y['previous_failures'] and y['failure'] is None and all(len(c['attempts'])==1 and c['attempts'][0]['status']=='STOP' and c['model_version']==y['model_version_frozen'] for c in y['call_log']),'new attempt mismatch')
  pairs.append({'key':k,'old':measured(x,g),'new':measured(y,g)})
 out={}
 for name,ps in [('test',[p for p in pairs if p['key'].startswith('test|')]),('reference',[p for p in pairs if p['key'].startswith('clean_reference|')]),('all',pairs),('project_only',pairs[:28]),('project_and_retry',pairs[28:])]:
  out[name]={k:stats([p[k] for p in ps]) for k in ('old','new')};out[name]['changed_decisions']=sum((p['old']['status'],p['old']['risk'])!=(p['new']['status'],p['new']['risk']) for p in ps);out[name]['transitions']=dict(co.Counter(p['old']['outcome']+'->'+p['new']['outcome'] for p in ps))
 return out

def table_rows(out):
 x=out['test'];a,b=x['old'],x['new'];rows=[]
 for label,key in [('Correct issued','correct'),('Over-escalation','over'),('Under-escalation','under'),('ABSTAIN','abstain'),('Terminal FAILED','failed')]:rows.append([label,a['counts'][key],b['counts'][key]])
 for label,key in [('Coverage (\\%)','coverage'),('Selective error (\\%)','selective_error')]:rows.append([label,f'{100*a[key]:.2f}',f'{100*b[key]:.2f}'])
 for label,key in [('Logical calls','logical'),('HTTP attempts','attempts')]:rows.append([label,a['sum'][key],b['sum'][key]])
 rows.extend([['Missing usage',f"{a['sum']['missing_usage']}/{a['sum']['attempts']}",f"{b['sum']['missing_usage']}/{b['sum']['attempts']}"],['Mean wall time (s)',f"{a['mean_wall_s']:.2f}",f"{b['mean_wall_s']:.2f}"],['Recorded USD equivalent',f"{a['sum']['usd']:.8f}",f"{b['sum']['usd']:.8f}"]]);return rows
