#!/usr/bin/env python3
"""Deterministic M6 same-case aggregation intervention; archived specialist reports only."""
import collections, hashlib, io, json, pathlib, sys, tempfile, zipfile
P=pathlib.Path
V5='CPCS683_FINAL_INSTRUCTOR_RECHECK_V5_PRIVATE.zip'
V5_SHA='79e77cb9f19ad6249b1d6f52fcbecf95e2574a8cec359c1ff7585bf6340ab624'
GATE_SHA='2d6c5f0759ea57c7af8283adb0e7fe8a9ccce877ee2881890b184e486c9fee18'
VERIFY_SHA='76ba5a0854d188f27521d2199f4ba07900faa34c65c3e33d29e49a9ada2a3d39'
LEVELS=('LOW','MEDIUM','HIGH'); DOMAINS=('crowd','health','environment')
def need(ok,msg):
 if not ok:raise RuntimeError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def members(b):
 with zipfile.ZipFile(io.BytesIO(b)) as z:
  ns=z.namelist();need(len(ns)==len(set(ns)) and z.testzip() is None,'ZIP integrity');return {n:z.read(n) for n in ns if not n.endswith('/')}
def find_addon(b):
 found=[]
 def walk(blob,depth=0):
  need(depth<=8,'nested archive depth')
  for n,d in members(blob).items():
   if n=='M6_FULL_SCORING_ADDON.zip':found.append(d)
   elif n.endswith('.zip'):walk(d,depth+1)
 walk(b);need(len(found)==1,'M6 add-on not unique');return members(found[0])
def category(status,risk,gold):
 if status=='ABSTAIN':return 'abstain'
 need(status=='ISSUE' and risk in LEVELS,'unexpected status')
 return 'correct' if risk==gold else 'over' if LEVELS.index(risk)>LEVELS.index(gold) else 'under'
def median_report(cid,reports):
 need(set(reports)==set(DOMAINS),'domain grid')
 # Explicit exploratory rule, fixed across all 90 runs: median ordinal risk,
 # union of domain flags, unchanged frozen gate and verification budget.
 return {'case_id':cid,'proposed_risk_level':sorted((reports[d]['domain_risk_signal'] for d in DOMAINS),key=LEVELS.index)[1], 'evidence_flags':[f for d in DOMAINS for f in reports[d]['evidence_flags']], 'supporting_evidence':['Deterministic median of three specialist risk signals.']}
def analyse(addon,gate_source,verify_source):
 need(sha(gate_source)==GATE_SHA and sha(verify_source)==VERIFY_SHA,'frozen gate/oracle hash')
 a=addon;d=json.loads(a['data.json']);need(d['source_archive_sha256']=='c39f1c9a12b518be3f461a883901963844d4f5f31761cc4d49c6a6c0292b815d','archive provenance')
 with tempfile.TemporaryDirectory() as tmp:
  t=P(tmp); (t/'hajj_study').mkdir()
  for n,b in a.items():
   if n.startswith('hajj_study/') and n.endswith('.py') and len(P(n).parts)==2:(t/n).write_bytes(b)
  (t/'hajj_study/gate.py').write_bytes(gate_source);(t/'hajj_study/verify.py').write_bytes(verify_source)
  sys.path.insert(0,tmp)
  try:
   from hajj_study.gate import SharedDecisionGate
   from hajj_study.verify import VerificationOracle
   from hajj_study.schemas import validate_specialist_report,validate_final_report
   gate=SharedDecisionGate(7);oracle=VerificationOracle({c['case_id']:c['observations'] for c in d['test']+d['refs']});gold={c['case_id']:c['risk_level'] for c in d['gold']};cases={c['case_id']:c for c in d['test']}
   rows=[x for x in d['multi'] if x['stage']=='test'];need(len(rows)==90 and {(r['case_id'],r['seed']) for r in rows}=={(cid,s) for cid in gold for s in (11,42,77)},'grid')
   out=[]
   for r in rows:
    cid=r['case_id']; calls=[x['report'] for x in r['call_log']];need(len(calls) in (4,6),'call count');need(r['input_observations']==cases[cid]['observations'],'input mismatch')
    reports={p['domain']:validate_specialist_report(p,cid,p['domain']) for p in calls[:3]};need(set(reports)==set(DOMAINS),'initial report grid')
    baseline=validate_final_report(calls[3],cid);b0=gate.initial(baseline,cid);need(baseline==r['initial']['report'],'initial report mismatch')
    first=median_report(cid,reports);b=gate.initial(first,cid);new=b;old=b0;verified=0
    if b0.status=='VERIFY':
     need(r['verification_count']==1 and r['verification_domain']==b0.verification_domain and len(calls)==6,'baseline verification mismatch')
     old=gate.post_verification(baseline,calls[5],cid,b0.verification_domain,verification_used=True)
    else:need(r['verification_count']==0 and len(calls)==4,'baseline direct mismatch')
    need((old.status,old.risk_level)==(r['final_status'],r['final_risk_level']),'baseline gate replay mismatch')
    if b.status=='VERIFY':
     need(b.verification_domain==r['verification_domain'] and len(calls)==6 and calls[4]['domain']==b.verification_domain,'required archived verification absent: '+r['run_key'])
     session=oracle.new_session(cid);session.verify_domain(cases[cid]['observations'],b.verification_domain,case_id=cid)
     updated=dict(reports);updated[b.verification_domain]=validate_specialist_report(calls[4],cid,b.verification_domain)
     new=gate.post_verification(first,median_report(cid,updated),cid,b.verification_domain,verification_used=session.used);verified=1
    out.append({'case_id':cid,'seed':r['seed'],'proxy':gold[cid],'old_status':old.status,'old_risk':old.risk_level,'new_status':new.status,'new_risk':new.risk_level,'old_verification':r['verification_count'],'new_verification':verified,'domain':b.verification_domain})
  finally:sys.path.remove(tmp)
 def stats(prefix):
  counts=collections.Counter(category(r[prefix+'_status'],r[prefix+'_risk'],r['proxy']) for r in out);issued=counts['correct']+counts['over']+counts['under'];return {'counts':{k:counts[k] for k in ('correct','over','under','abstain')},'coverage':issued/90,'selective_error':(counts['over']+counts['under'])/issued,'verification':sum(r[prefix+'_verification'] for r in out),'high_under':sum(r['proxy']=='HIGH' and category(r[prefix+'_status'],r[prefix+'_risk'],r['proxy'])=='under' for r in out)}
 return {'study':'post-hoc fixed median risk + union of specialist flags; full frozen gate replay; no fresh LLM inference','n':90,'old':stats('old'),'new':stats('new'),'transitions':dict(sorted(collections.Counter(category(r['old_status'],r['old_risk'],r['proxy'])+'->'+category(r['new_status'],r['new_risk'],r['proxy']) for r in out).items())),'rows':out}
