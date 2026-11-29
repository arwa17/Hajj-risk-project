#!/usr/bin/env python3
"""Recreate the four supplementary empirical figures and native outcome plot inputs from public reduced records, no API."""
import argparse,hashlib,json,statistics,pathlib
P=pathlib.Path
p=argparse.ArgumentParser();p.add_argument('--data',type=P,default=P(__file__).resolve().parent.parent/'evaluation_release');p.add_argument('--out',type=P,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=False)
manifest=json.loads((a.data/'manifest.json').read_text())
for name in ('m6/data.json','m7_saved_decisions.jsonl','cases/validation/gold_labels.jsonl'):
 assert hashlib.sha256((a.data/name).read_bytes()).hexdigest()==manifest[name],name
D=json.loads((a.data/'m6/data.json').read_text()); gold={r['case_id']:r['risk_level'] for r in D['gold']}; groups={r['case_id']:r['case_group'] for r in D['metadata']}; seeds=[11,42,77]
def usd(attempts,rate=(.30,2.50)):
 inp=out=0
 for x in attempts:
  u=x.get('usage') or {};inp+=u.get('prompt_tokens') or 0;out+=(u.get('candidates_tokens') or 0)+(u.get('thoughts_tokens') or 0)
 return (inp*rate[0]+out*rate[1])/1e6
def attempts(r,arm):
 calls=r['call_log'] if arm=='multi' else [r['initial'],r.get('post')]
 return [x for c in calls if c for x in c.get('attempts',[])]+[x for c in r['previous_failures'] for x in c.get('attempts',[])]
def correct(r,g,status,risk):return r[status]=='ISSUE' and r[risk]==g
def stat(xs):return dict(seed_values=xs,mean=statistics.mean(xs),sample_sd=statistics.stdev(xs))
res={'m6':{},'m7':{}}
for arm in ['single','multi']:
 rows=[r for r in D[arm] if r['stage']=='test'];assert len(rows)==90 and len({(r['case_id'],r['seed']) for r in rows})==90
 ok=lambda r:correct(r,gold[r['case_id']],'final_status','final_risk_level')
 def summary(rr):return dict(success=sum(map(ok,rr))/len(rr),usd_per_case=sum(usd(attempts(r,arm)) for r in rr)/len(rr))
 gstats={}
 for g in sorted(set(groups.values())):
  vals=[]
  for seed in seeds:
   rr=[r for r in rows if r['seed']==seed and groups[r['case_id']]==g];vals.append(sum(map(ok,rr))/len(rr))
  gstats[g]=stat(vals)
 ver=[r for r in rows if r['verification_count']]
 res['m6'][arm]=dict(per_seed={str(seed):summary([r for r in rows if r['seed']==seed]) for seed in seeds},case_groups=gstats,verification_n=len(ver),verified_initial_correct=sum(r['initial']['report']['proposed_risk_level']==gold[r['case_id']] for r in ver),verified_final_correct=sum(map(ok,ver)))
M=[json.loads(l) for l in (a.data/'m7_saved_decisions.jsonl').read_text().splitlines() if l.strip()];assert len(M)==1920
rates={'gemini-3.5-flash-lite':(.30,2.50),'gemini-3.1-flash-lite':(.25,1.50)}
for arm in ['S-A','S-B','M-AA','M-BB','M-AB','M-BA']:
 rr=[r for r in M if r['arm']==arm];assert len(rr)==120 and len({(r['case_id'],r['seed']) for r in rr})==120
 res['m7'][arm]={'overall':{'usd_per_case':sum(sum(usd(c['attempts'],rates[c['model']]) for c in r['calls']) for r in rr)/120,'success':sum(correct(r,r['proxy_label'],'status','risk_level') for r in rr)/120}}
# Recompute the three native outcome-plot coordinates, using the frozen scorer rather than copied summary values.
import subprocess,tempfile,sys
with tempfile.TemporaryDirectory() as tmp:
 out=P(tmp)/'scores.json';subprocess.run([sys.executable,'-I','-B',str(a.data/'m6/recompute_m6.py'),'--output',str(out)],check=True,stdout=subprocess.DEVNULL);sc=json.loads(out.read_text())['recomputed_original_tables']
coords={k:[round(100*sc[k+'_scores']['summary'][metric]['mean'],2) for metric in ('coverage','selective_error','trajectory_safe_completion')] for k in ['single','multi']}
values={'case_type':{k:res['m6'][k]['case_groups'] for k in ['single','multi']},'seed_points':{k:{str(s):[res['m6'][k]['per_seed'][str(s)]['usd_per_case']*1000,res['m6'][k]['per_seed'][str(s)]['success']*100] for s in seeds} for k in ['single','multi']},'verification_points':{k:[res['m6'][k][x] for x in ('verification_n','verified_initial_correct','verified_final_correct')] for k in ['single','multi']},'role_points':{k:[v['overall']['usd_per_case']*1000,v['overall']['success']*100] for k,v in res['m7'].items()},'native_outcome_percent':coords}
# Rounded comparison targets are figure inputs independently derived from the original evidence.
def norm(x):
 if isinstance(x,float):return round(x,10)
 if isinstance(x,list):return [norm(v) for v in x]
 if isinstance(x,dict):return {k:norm(v) for k,v in x.items()}
 return x
payload=(json.dumps(norm(values),indent=2,sort_keys=True)+'\n').encode()
assert hashlib.sha256(payload).hexdigest()=='d348b12d218b416effa12f8aac86df94f1c947f50001658745696c2294721cbf','figure input mismatch'
(a.out/'figure_inputs.json').write_bytes(payload)
# figures generated only from computed results
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':10,'figure.dpi':160})
def save(name):plt.tight_layout();plt.savefig(a.out/(name+'.png'),dpi=200);plt.close()
fig,ax=plt.subplots(figsize=(7.5,3.4));gs=sorted(set(groups.values()));x=list(range(len(gs)))
for i,arm in enumerate(['single','multi']):
 vals=[res['m6'][arm]['case_groups'][g] for g in gs];ax.bar([j+(i-.5)*.34 for j in x],[v['mean']*100 for v in vals],width=.34,yerr=[v['sample_sd']*100 for v in vals],capsize=3,label=arm)
ax.set_xticks(x,[g.replace('_','\n') for g in gs]);ax.set_ylabel('Correct issued / all runs (%)');ax.set_title('M6 success by case type (mean ± sample SD, 3 seeds)');ax.legend();save('case_type_success')
fig,ax=plt.subplots(figsize=(6,3.5))
for arm in ['single','multi']:
 v=res['m6'][arm]['per_seed'];ax.scatter([v[str(s)]['usd_per_case']*1000 for s in seeds],[v[str(s)]['success']*100 for s in seeds],label=arm)
 for s in seeds:ax.annotate(str(s),(v[str(s)]['usd_per_case']*1000,v[str(s)]['success']*100),xytext=(4,4),textcoords='offset points')
ax.set_xlabel('Recorded USD equivalent / 1,000 tasks');ax.set_ylabel('Correct issued / all runs (%)');ax.legend();save('m6_success_cost_by_seed')
fig,ax=plt.subplots(figsize=(7.2,3.7));x=[0,1];
for arm in ['single','multi']:
 r=res['m6'][arm];n=r['verification_n'];ax.plot(x,[100*r['verified_initial_correct']/n,100*r['verified_final_correct']/n],marker='o',label=f'{arm} (n={n})')
ax.set_xticks(x,['Initial proposal','Final correct ISSUE']);ax.set_ylabel('% of verified runs');ax.set_title('Verified subset only: proposal vs final correct issue');ax.legend();save('verification_trajectory')
fig,ax=plt.subplots(figsize=(7,4));
for arm in ['S-A','S-B','M-AA','M-BB','M-AB','M-BA']:
 r=res['m7'][arm]['overall'];x=r['usd_per_case']*1000;y=r['success']*100;ax.scatter(x,y);ax.annotate(arm,(x,y),xytext=(4,4),textcoords='offset points')
ax.margins(x=.12,y=.12);ax.set_xlabel('Recorded standalone USD equivalent / 1,000 tasks');ax.set_ylabel('Correct issued / all runs (%)');ax.set_title('M7 model assignment (exploratory Validation)');save('m7_role_assignment')
print('PUBLIC_FIGURE_INPUTS: 5/5 PASS; PNG_FIGURES: 4/4 GENERATED; API_CALLS: ZERO')
