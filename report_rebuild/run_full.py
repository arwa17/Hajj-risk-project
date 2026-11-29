#!/usr/bin/env python3
"""Rebuild empirical tables, quantitative graphics and the native report figure sources."""
import argparse,json,pathlib,subprocess,sys
P=pathlib.Path; here=P(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--out',type=P,required=True);a=p.parse_args();out=a.out.resolve()
subprocess.run([sys.executable,'-I','-B',str(here/'run_all.py'),'--out',str(out)],check=True)
subprocess.run([sys.executable,'-I','-B',str(here/'figures.py'),'--out',str(out/'figures')],check=True)
f=out/'figures';v=json.loads((f/'figure_inputs.json').read_text())['native_outcome_percent'];s=(here/'outcome.tex').read_text()
for k,prefix in [('single','SA'),('multi','MA')]:
 for i,x in enumerate(v[k]):s=s.replace(f'@@{prefix}{i}@@',f'{x:.2f}')
assert '@@' not in s
(f/'outcome.tex').write_text(s);(f/'architecture.tex').write_bytes((here/'architecture.tex').read_bytes())
print('ALL_EMPIRICAL_TABLES_AND_FIGURES: PASS; native TikZ source regenerated; architecture is descriptive; API_CALLS: ZERO')
