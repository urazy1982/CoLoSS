"""Offline generation of the initial immutable benign task banks and file manifest."""
from pathlib import Path
from common import ROOT,atomic_json,digest
from tasks import banks
if (ROOT/'freeze.json').exists(): raise SystemExit('Freeze already exists')
primary,followup=banks()
for name,bank in [('primary.json',primary),('followup.json',followup)]:atomic_json(ROOT/name,bank)
files=['plan.json','primary.json','followup.json','tasks.py','common.py','run_benchmark.py','report.py','freeze_build.py']
atomic_json(ROOT/'freeze.json',{'files':{n:digest(ROOT/n) for n in files}})
print('FROZEN 100 + 20 benign tasks')
