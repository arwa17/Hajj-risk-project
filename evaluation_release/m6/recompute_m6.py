#!/usr/bin/env python3
"""Offline extracted original scoring functions; new explicitly specified bootstrap."""
import pathlib,sys,json,hashlib,math,statistics,random,collections,argparse
P=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(P))
from hajj_study import score_runs as sc,m6_results as m6

def need(c,m):
 if not c:raise ValueError(m)
def equal(a,b,path=''):
 if isinstance(a,dict) and isinstance(b,dict):
  need(a.keys()==b.keys(),f'keys mismatch {path}');return sum(equal(a[k],b[k],path+'/'+str(k)) for k in a)
 if isinstance(a,list) and isinstance(b,list):
  need(len(a)==len(b),f'length {path}');return sum(equal(x,y,path+'/'+str(i)) for i,(x,y) in enumerate(zip(a,b)))
 if isinstance(a,float) and isinstance(b,(float,int)):need(math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12),f'number {path}: {a} != {b}')
 else:need(a==b,f'value {path}')
 return 1

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',type=pathlib.Path);args=ap.parse_args()
 manifest=json.loads((P/'manifest.json').read_text());need(all(hashlib.sha256((P/n).read_bytes()).hexdigest()==h for n,h in manifest.items()),'manifest hash mismatch')
 d=json.loads((P/'data.json').read_text()); expected=json.loads((P/'expected_original_scores.json').read_text());gold={r['case_id']:r for r in d['gold']};meta={r['case_id']:r for r in d['metadata']};seeds=(11,42,77); scores={};idx={}
 for cond in ('single','multi'):
  rows=d[cond];idx[cond]={r['run_key']:r for r in rows};need(len(rows)==len(idx[cond])==117,'grid');sc._verify_frozen_inputs(rows,d['test'],d['refs'],seeds)
  scores[cond]=sc.score_condition(rows,d['gold'],d['metadata'],fingerprint=expected[cond+'_scores']['frozen_manifest_sha256'],expected_version=expected[cond+'_scores']['model_version'],condition=cond,seeds=seeds)
 scores['multi']=m6._recompute_multi_cost(scores['multi'],idx['multi'],seeds)
 result={'single_scores':scores['single'],'multi_scores':scores['multi']}
 summary={}
 for k,a in scores['single']['summary'].items():
  if k not in scores['multi']['summary']:continue
  b=scores['multi']['summary'][k]; diffs={str(s):b['seed_values'][str(s)]-a['seed_values'][str(s)] if b['seed_values'][str(s)] is not None and a['seed_values'][str(s)] is not None else None for s in seeds}; v=[x for x in diffs.values() if x is not None]
  summary[k]={'single_mean':a['mean'],'single_sd':a['sample_sd'],'multi_mean':b['mean'],'multi_sd':b['sample_sd'],'multi_minus_single_mean':statistics.mean(v) if v else None,'paired_diff_sample_sd':statistics.stdev(v) if len(v)>=2 else None,'paired_delta_per_seed':diffs}
 result['paired_comparison']=summary;result['common_issued_sensitivity']=m6._intersection(idx['single'],idx['multi'],gold,meta,seeds);result['operational_comparison']=m6._operational_comparison(scores['single'],scores['multi'],idx['single'],idx['multi'],gold,seeds);result['actual_failure_trace_examples_PRIVATE']=m6._actual_examples(idx['single'],idx['multi'],gold,meta,seeds)
 print('ORIGINAL_SCORER_MATCH_FIELDS:',equal(result,expected));print('ORIGINAL_M6_SCORE_TABLES: PASS')
 print('METRIC single_mean multi_mean delta')
 for k,v in summary.items():print(k,v['single_mean'],v['multi_mean'],v['multi_minus_single_mean'])
 rank=sc.RANK; domains=('crowd','health','environment');count=collections.Counter();examples={}; allmax=0; wrongmax=0; wrong=0
 for s in seeds:
  for cid in sorted(gold):
   r=idx['multi'][f'test|{cid}|{s}'];t=gold[cid]['risk_level'];sig=r['final_specialist_signals'];prop=(r['post'] or r['initial'])['report']['proposed_risk_level'];maxsig=max(rank[x] for x in sig.values());allmax+=rank[prop]==maxsig
   if r['final_status']!='ISSUE' or rank[r['final_risk_level']]<=rank[t]:continue
   wrong+=1;wrongmax+=rank[prop]==maxsig;over=[k for k in domains if rank[sig[k]]>rank[t]];count.update(over)
   for k in over:
    if len(over)==1 and k not in examples:examples[k]={'case_id':cid,'seed':s,'group':meta[cid]['case_group'],'proxy':t,'signals':sig,'decision':r['final_risk_level'],'single_status':idx['single'][r['run_key']]['final_status'],'single_risk':idx['single'][r['run_key']]['final_risk_level'],'verification_count':r['verification_count']}
 print('ERROR_ASSOCIATIONS:',dict(count),'wrong',wrong,'wrong_equals_max',wrongmax,'all_equals_max',allmax);need(wrong==39 and dict(count)=={'crowd':20,'health':29,'environment':16} and wrongmax==34 and allmax==84,'error pattern mismatch');need(set(examples)==set(domains),'missing isolated example');print('EXAMPLES:',json.dumps(examples,sort_keys=True));print('ERROR_ANALYSIS: PASS')
 # paired, stratified source-case resampling; explicit newly specified RNG (not original missing script)
 ids=sorted(gold); strata=[[c for c in ids if meta[c]['case_group'] in sc.CLEAN_GROUPS],[c for c in ids if meta[c]['case_group'] not in sc.CLEAN_GROUPS]];need(list(map(len,strata))==[21,9],'strata')
 vals={cond:{cid:tuple(sum(x) for x in zip(*[(r['final_status']=='ISSUE',r['final_status']=='ISSUE' and r['final_risk_level']!=gold[cid]['risk_level'],r['final_status']=='ISSUE' and r['final_risk_level']==gold[cid]['risk_level'],r['final_status']=='ABSTAIN') for r in [idx[cond][f'test|{cid}|{s}'] for s in seeds]])) for cid in ids} for cond in idx}
 def metrics(sample,cond):
  issue,err,correct,abstain=map(sum,zip(*(vals[cond][c] for c in sample)));n=3*len(sample);return (issue/n,err/issue if issue else None,(correct+abstain)/n,correct/n)
 def delta(sample):return [b-a if a is not None and b is not None else None for a,b in zip(metrics(sample,'single'),metrics(sample,'multi'))]
 rng=random.Random(20261128); draws=[[] for _ in range(4)]
 for _ in range(10000):
  sample=[rng.choice(g) for g in strata for _ in g]
  for a,v in zip(draws,delta(sample)):
   if v is not None:a.append(v)
 def q(xs,p):
  xs=sorted(xs);j=(len(xs)-1)*p;i=int(j);return xs[i]+(j-i)*(xs[min(i+1,len(xs)-1)]-xs[i])
 print('NEW_BOOTSTRAP: 10000 draws, RNG 20261128, stratified case clusters, exploratory; not original 2000-draw replay')
 for name,point,vs in zip(('coverage','selective_error','safe_completion','correct_rate'),delta(ids),draws):print(name, f'{100*point:+.2f} pp [{100*q(vs,.025):+.2f}, {100*q(vs,.975):+.2f}]',len(vs))
 if args.output:
  with args.output.open('x',encoding='utf-8') as f:json.dump({'recomputed_original_tables':result,'error_associations':dict(count),'examples':examples,'new_bootstrap':{'draws':10000,'seed':20261128,'metrics':{name:{'delta':point,'ci95':[q(vs,.025),q(vs,.975)]} for name,point,vs in zip(('coverage','selective_error','safe_completion','correct_rate'),delta(ids),draws)}}},f,indent=2,sort_keys=True)
  print('RECOMPUTED_TABLES_FILE:',args.output)
 print('M6_FULL_SCORING_RECHECK: PASS')
if __name__=='__main__':main()
