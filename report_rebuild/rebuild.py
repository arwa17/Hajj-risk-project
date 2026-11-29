#!/usr/bin/env python3
"""Rebuild all 16 empirical report tables from published saved records. No API."""
import argparse, pathlib,sys,subprocess,json,os,re,decimal,tempfile
P=pathlib.Path; here=P(__file__).resolve().parent;sys.path.insert(0,str(here))
import tables,case_stats,bootstrap
p=argparse.ArgumentParser();p.add_argument('--data',type=P,default=here.parent/'evaluation_release');p.add_argument('--out',type=P,required=True);a=p.parse_args();data=a.data.resolve();dest=a.out.resolve();dest.mkdir(parents=True,exist_ok=False)
load=lambda n:json.loads((data/n).read_text());lines=lambda n:[json.loads(l) for l in (data/n).read_text().splitlines() if l.strip()]
# Recompute original scorer from saved runs (do not use expected scores as computed output).
with tempfile.TemporaryDirectory() as tmp:
 result=P(tmp)/'m6.json';subprocess.run([sys.executable,'-I','-B',str(data/'m6/recompute_m6.py'),'--output',str(result)],check=True);s=json.loads(result.read_text())['recomputed_original_tables']
d=load('m6/data.json');mg={x['case_id']:x['risk_level'] for x in lines('cases/validation/gold_labels.jsonl')};mrows=lines('m7_saved_decisions.jsonl');D=decimal.Decimal;rates={'gemini-3.5-flash-lite':(D('.30'),D('2.50')),'gemini-3.1-flash-lite':(D('.25'),D('1.50'))}
for r in mrows:
 r['logical_calls']=len(r['calls']);total=D(0)
 for c in r['calls']:
  i,o=rates[c['model']]
  for at in c['attempts']:
   u=at['usage'] or {};total+=(D(u.get('prompt_tokens') or 0)*i+D((u.get('candidates_tokens') or 0)+(u.get('thoughts_tokens') or 0))*o)/D(1000000)
 r['standalone_estimated_usd']=float(total)
tex=(here/'reference_tables.tex').read_text();rows=dest/'rows';rows.mkdir();os.environ['CPCS683_GENERATED_TABLE_DIR']=str(rows)
tables.audit(tex,d,s,mrows,mg,case_stats.analyse(d),bootstrap.bootstrap(d))
sys.path.insert(0,str(data));import rerun_analysis,aggregation_replay_public
x=rerun_analysis.analyse(d,load('rerun_reduced.json'));tables.check_rows(tex,'original_rerun',rerun_analysis.table_rows(x))
addon={str(f.relative_to(data/'m6')):f.read_bytes() for f in (data/'m6').rglob('*') if f.is_file()};x=aggregation_replay_public.analyse(addon,(data/'m6/hajj_study/gate.py').read_bytes(),(data/'m6/hajj_study/verify.py').read_bytes());old,new=x['old'],x['new'];rs=[[label,old['counts'][key],new['counts'][key]] for label,key in [('Correct issued','correct'),('Over-escalation','over'),('Under-escalation','under'),('ABSTAIN','abstain')]]+[[label,f'{100*old[key]:.2f}',f'{100*new[key]:.2f}'] for label,key in [('Coverage (\\%)','coverage'),('Selective error (\\%)','selective_error')]]+[[label,old[key],new[key]] for label,key in [('Verification','verification'),('Proxy-HIGH under-escalation','high_under')]];tables.check_rows(tex,'full_aggregation',rs)
assert len(list(rows.glob('*.tex')))==16
n=0
for f in sorted(rows.glob('*.tex')):
 assert f.read_bytes()==(here/'expected_rows'/f.name).read_bytes(),f.name
 rr=f.read_text().splitlines();sc=(here/'scaffolds'/f.name).read_text();assert sorted(map(int,re.findall(r'@@ROW_(\d+)@@',sc)))==list(range(len(rr)));(dest/f.name).write_text(re.sub(r'@@ROW_(\d+)@@',lambda m:rr[int(m.group(1))],sc));n+=len(rr)
assert n==109
print('PUBLIC_REPORT_TABLE_REBUILD: 16/16 PASS; ROWS: 109/109; API_CALLS: ZERO')
