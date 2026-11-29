import os, argparse, collections as co, hashlib, io, json, math, pathlib, re, runpy, statistics as st, subprocess, sys, tempfile, zipfile
P=pathlib.Path
SEEDS=(11,42,77); R={'LOW':0,'MEDIUM':1,'HIGH':2}

def need(x,msg):
 if not x: raise ValueError(msg)
def table(s,label):
 a=s.index(r'\label{tab:'+label+'}'); b=s.index(r'\end{tabular}',a);return s[a:b]
def norm(s):return re.sub(r'\s+','',s).replace('$','')
def check_rows(tex,label,rows):
 block=norm(table(tex,label));
 for row in rows:
  need(norm(' & '.join(map(str,row))+r'\\') in block,'TABLE_MISMATCH '+label+': '+str(row))
 target=os.environ.get('CPCS683_GENERATED_TABLE_DIR')
 if target:
  out=P(target);need(out.is_dir(),'table output directory missing')
  # The scaffold fixes row order/format; every generated cell comes from expected rows.
  lines=[ln.strip() for ln in table(tex,label).splitlines() if '&' in ln and ln.rstrip().endswith(r'\\')]
  remaining=list(rows); generated=[]
  for line in lines:
   hits=[r for r in remaining if norm(' & '.join(map(str,r))+r'\\')==norm(line)]
   if hits:
    need(len(hits)==1,'ambiguous regenerated row '+label);r=hits[0];remaining.remove(r);generated.append(' & '.join(map(str,r))+r'\\')
  need(not remaining,'unmatched generated rows '+label)
  need(len(lines)==len(generated)+1,'unchecked data row '+label) # exactly one header
  (out/(label+'.tex')).write_text('\n'.join(generated)+'\n')
 print('TABLE_PASS:',label,len(rows),'rows')
def f(v,n=2):return f'{v:.{n}f}'
def pm(a,b,n=2):return f(a,n)+r' $\pm$ '+f(b,n)
def riskdiff(r,g,status='final_status',risk='final_risk_level'):
 return R[r[risk]]-R[g] if r[status]=='ISSUE' else None
def audit(tex,d,s,mrows,mg,supp,boot):
 gold={x['case_id']:x['risk_level'] for x in d['gold']};group={x['case_id']:x['case_group'] for x in d['metadata']}; rows={k:[x for x in d[k] if x['stage']=='test'] for k in ('single','multi')}; n=len(gold)
 check_rows(tex,'data',[[label,co.Counter(group.values())[key],ref] for label,key,ref in [('Typical clean','typical_clean','Clean proxy label'),('Missing observations','missing','Original clean proxy label'),('Noisy observations','noisy','Original clean proxy label'),('Conflicting observations','conflicting','Original clean proxy label'),('Borderline clean','borderline_clean','Clean proxy label')]]+[[r'\textbf{Total}',r'\textbf{30}',r'\textbf{10 per risk class}']]);need(co.Counter(gold.values())=={'LOW':10,'MEDIUM':10,'HIGH':10},'gold balance')
 per={k:s[k+'_scores']['per_seed'] for k in rows}; sums={k:s[k+'_scores']['summary'] for k in rows}
 metrics=[('Coverage (\\%)','Outcome','coverage',100),('Selective error (\\%)','Outcome','selective_error',100),('Unsupported escalation (\\%)','Outcome','unsupported_escalation',100),('Under-escalation (\\%)','Outcome','under_escalation',100),('Trajectory safe completion (\\%)','Trajectory','trajectory_safe_completion',100),('Logical agent calls / task','Trajectory','mean_logical_agent_calls_per_case',1),('HTTP attempts / task','Process','mean_api_attempts_per_case',1),('Wall-clock time (s) / task','Latency','mean_full_wall_ms_per_case',.001)]
 main=[[title,level,*[pm(sums[k][metric]['mean']*scale,sums[k][metric]['sample_sd']*scale) for k in rows]] for title,level,metric,scale in metrics]
 # Exact standard-price equivalents and recorded token fields, per seed.
 cost={}; counts={}; passk={}; errors={}
 for k in rows:
  ps=per[k].values(); v=[p['cost_latency'] for p in ps]; ref=[x['clean_reference_overhead'] for x in v];
  usd=lambda t:(t['prompt_tokens']*.30+(t['candidates_tokens']+t['thoughts_tokens'])*2.50)/1e6
  vals=lambda fn:[fn(x['known_tokens'])/30 for x in v]; q=lambda x:(st.mean(x),st.stdev(x))
  cost[k]={'input':q(vals(lambda t:t['prompt_tokens'])),'output':q(vals(lambda t:t['candidates_tokens']+t['thoughts_tokens'])),'total':q(vals(lambda t:t['total_tokens'])),'usd':q(vals(usd)),'primary':sum(usd(x['known_tokens']) for x in v),'ref':sum(usd(x['known_tokens']) for x in ref),'unknown':f"{sum(x['unknown_usage_attempts'] for x in v)}/{sum(x['total_api_attempts'] for x in v)}",'unknown_ref':f"{sum(x['unknown_usage_attempts'] for x in ref)}/{sum(x['api_attempts'] for x in ref)}"}
  counts[k]=co.Counter('abstain' if x['final_status']=='ABSTAIN' else 'failed' if x['final_status']!='ISSUE' else 'correct' if x['final_risk_level']==gold[x['case_id']] else 'wrong' for x in rows[k]);
  cs=[sum(x['final_status']=='ISSUE' and x['final_risk_level']==gold[c] for x in rows[k] if x['case_id']==c) for c in gold]; comb=lambda a,b:math.comb(a,b) if a>=b else 0;passk[k]=[100*st.mean(1-comb(3-c,j)/comb(3,j) for c in cs) for j in (1,2,3)]+[100*st.mean(comb(c,j)/comb(3,j) for c in cs) for j in (1,2,3)]
  wrong=[x for x in rows[k] if (riskdiff(x,gold[x['case_id']]) or 0)!=0];errors[k]=(co.Counter(group[x['case_id']] for x in wrong),co.Counter(x['verification_count'] for x in wrong),sum(riskdiff(x,gold[x['case_id']])<0 for x in wrong))
 main+=[['Recorded total tokens / task','Cost',*[f'{cost[k]["total"][0]:,.2f} $\\pm$ {cost[k]["total"][1]:.2f}' for k in rows]],['Estimated USD / task','Cost',*[pm(*cost[k]['usd'],8) for k in rows]]]
 main+=[[label,level,*[f'{counts[k][key]}/90' for k in rows]] for label,level,key in [('Correct ISSUED, pooled count','Outcome','correct'),('Incorrect ISSUED, pooled count','Outcome','wrong'),('ABSTAIN, pooled count','Outcome','abstain'),('Terminal FAILED, pooled count','Process','failed')]];check_rows(tex,'main',main)
 check_rows(tex,'passk',[[r'$\mathrm{pass@}'+str(j)+'$',*[f(passk[k][j-1]) for k in rows]] for j in (1,2,3)]+[[r'$\mathrm{pass}^{'+str(j)+'}$',*[f(passk[k][j+2]) for k in rows]] for j in (1,2,3)])
 crows=[[title,*[f'{cost[k][key][0]:,.2f} $\\pm$ {cost[k][key][1]:.2f}' for k in rows]] for title,key in [('Input tokens/task','input'),('Output + thinking/task','output'),('Total tokens/task','total')]]
 crows += [[title,*[f(cost[k][key],8) for k in rows]] for title,key in [('Primary USD, 90 runs','primary'),('Reference USD, 27 runs','ref')]]+[['All recorded USD',*[f(cost[k]['primary']+cost[k]['ref'],8) for k in rows]]]+[[label,*[cost[k][key] for k in rows]] for label,key in [('Missing usage (primary)','unknown'),('Missing usage (reference)','unknown_ref')]];check_rows(tex,'cost',crows)
 # Original 2000-draw bootstrap is separately replayed by V4; verify displayed rounding.
 def signed(v,n=6):return r'$-$'+f(-v,n) if v<0 else '+'+f(v,n)
 br=[]
 for name,key in [('Coverage','coverage'),('Selective error','selective_error'),('Trajectory safe completion','trajectory_safe_completion')]:
  x=boot['paired_differences_multi_minus_single'][key]; br.append([name,signed(x['observed_multi_minus_single']), '['+', '.join(signed(v) for v in x['ci95_percentile'])+']'])
 check_rows(tex,'bootstrap',br)
 # Compare all seven statistic cells; p/effect are checked with exact published formatting.
 strows=[]
 for x,label,scale,pfmt in zip(supp['stats'],['Majority correct (\\%)','Correct issue rate (\\%)','Coverage (\\%)','Safe completion (\\%)','Wall time (s)'],[100,100,100,100,1],[('.250 / .500','OR 0.00'),('.125 / .375','$d_z=-0.35$'),('.750 / .750','$d_z=0.11$'),('.03125 / .125','$d_z=-0.45$'),('$1.86\\times10^{-9}$ / $9.31\\times10^{-9}$','$d_z=3.21$')]):
  def ci(v):return signed(v*scale,2) if v else '0.00'
  p,e=pfmt
  expected=[(.25,.5,0),(.125,.375,-.35),(.75,.75,.11),(.03125,.125,-.45),(1.862645149230957e-9,9.313225746154785e-9,3.21)][len(strows)]
  need(math.isclose(x['p'],expected[0]) and math.isclose(x['holm_p'],expected[1]) and round(x['effect'],2)==expected[2],'stat p/effect')
  strows.append([label,f(x['single']*scale),f(x['multi']*scale),signed(x['delta']*scale,2),'['+', '.join(ci(v) for v in x['ci'])+']','McNemar' if x['metric']=='majority_correct' else 'Wilcoxon',p,e])
 check_rows(tex,'casetests',strows)
 post=[]
 for name,fn in [('Original',lambda x:R[x['final_risk_level']]),('Median',lambda x:st.median(R[v] for v in x['final_specialist_signals'].values())),('Maximum',lambda x:max(R[v] for v in x['final_specialist_signals'].values())),('Min(C,E)',lambda x:min(R[x['final_specialist_signals'][v]] for v in ('crowd','environment')))]:
  z=[fn(x)-R[gold[x['case_id']]] for x in rows['multi'] if x['final_status']=='ISSUE'];post.append([name,sum(v==0 for v in z),sum(v!=0 for v in z),sum(v>0 for v in z),sum(v<0 for v in z)])
 check_rows(tex,'posthoc_aggregation',post)

 def variant(xs,arm,labels,removal=False):
  rs=[x for x in xs if x['arm']==arm];need(len(rs)==120,'variant grid'); vals=[riskdiff(x,labels[x['case_id']], 'status','risk_level') for x in rs]; issued=[v for v in vals if v is not None]; sd=st.stdev(100*sum(v!=0 for v,x in zip(vals,rs) if v is not None and x['seed']==seed)/sum(v is not None and x['seed']==seed for v,x in zip(vals,rs)) for seed in SEEDS); hu=sum(v is not None and v<0 and labels[x['case_id']]=='HIGH' for v,x in zip(vals,rs)); z=[sum(v==0 for v in issued),sum(v>0 for v in issued),sum(v<0 for v in issued),120-len(issued),f(100*len(issued)/120),f(100*sum(v!=0 for v in issued)/len(issued)),f(sd),hu];
  return z+([sum(v is None and labels[x['case_id']]=='HIGH' for v,x in zip(vals,rs)),f(sum(x['logical_calls'] for x in rs)/120)] if removal else [f(1000*sum(x['standalone_estimated_usd'] for x in rs)/120,3)])
 check_rows(tex,'pilot_ablation',[[arm,*variant(mrows,arm,mg)] for arm in ('S-A','S-B','M-AA','M-BB','M-AB','M-BA','A1-A','A1-B','A2-A','A2-B')])
 for model,full,label in [('A','M-AA','removal'),('B','M-BB','removal_b')]:
  check_rows(tex,label,[[full if role=='full' else role.capitalize(),*variant(mrows,full if role=='full' else model+'-minus-'+role,mg,True)] for role in ('full','crowd','health','environment')])
 er=[['Incorrect issued risk (all over-escalations)',*[counts[k]['wrong'] for k in rows]]]+[[label,*[errors[k][0][key] for k in rows]] for label,key in [('Typical-clean cases','typical_clean'),('Borderline-clean cases','borderline_clean'),('Missing-observation cases','missing'),('Noisy-observation cases','noisy'),('Conflicting-observation cases','conflicting')]]+[[label,*[errors[k][1][i] for k in rows]] for label,i in [('Wrong without verification',0),('Wrong after verification',1)]]+[['Under-escalation (original runs)',*[errors[k][2] for k in rows]]];check_rows(tex,'errors',er)
 dr=[]
 for label,key in [('Persistent initial overestimate: initial proposal and final issued risk both above proxy','Initial overestimate persists'),('Later overestimate: initial proposal not above proxy; final issued risk above proxy','Overestimate emerges later'),('Post-verification abstention: no issue after one domain check','Abstention after verification'),('Clean-input flag: initial or last decision report flags an unaltered input','Flag on clean input'),('ML disagreement: last decision proposal differs from shared ML prediction','Last proposal disagrees with ML')]:dr.append([label,{'Initial overestimate persists':'Initial/final report','Overestimate emerges later':'Post-check report','Abstention after verification':'Gate','Flag on clean input':'Evidence flags','Last proposal disagrees with ML':'Report--ML'}[key],*[supp['diagnostics'][k]['counts'][key] for k in rows]])
 check_rows(tex,'diagnostics',dr)
 ex=[]
 for cid in ('T005','T009','T014','T007','T004'):
  x=next(x for x in rows['multi'] if x['seed']==11 and x['case_id']=='HJ-'+cid);sig=x['final_specialist_signals'];ex.append([cid,group[x['case_id']].replace('_',' ').capitalize(),gold[x['case_id']],*[sig[k].replace('MEDIUM','MED') for k in ('crowd','health','environment')]])
 check_rows(tex,'caseexamples',ex)
 
 check_rows(tex,'confusion',[[a.capitalize(),g,*[sum(x['final_status']=='ISSUE' and x['final_risk_level']==r for x in rows[a] if gold[x['case_id']]==g) for r in R],sum(x['final_status']=='ABSTAIN' for x in rows[a] if gold[x['case_id']]==g)] for a in rows for g in R])

