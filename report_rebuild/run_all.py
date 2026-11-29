#!/usr/bin/env python3
"""One command for the public evaluation, source split and all empirical tables."""
from pathlib import Path
import argparse, subprocess, sys
here=Path(__file__).resolve().parent
p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);a=p.parse_args()
release=here.parent/'evaluation_release'
for script in ('reproduce.py','verify_source_split.py'):
 subprocess.run([sys.executable,'-I','-B',str(release/script)],check=True)
subprocess.run([sys.executable,'-I','-B',str(here/'rebuild.py'),'--out',str(a.out)],check=True)
print('ALL_PUBLIC_REPORT_CHECKS: PASS; API_CALLS: ZERO')
