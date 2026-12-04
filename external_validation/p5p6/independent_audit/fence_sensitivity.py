"""Exploratory post-hoc utility diagnostic: accept only a complete, single fenced JSON object.
Frozen strict scorer and original outputs remain unchanged.
"""
import argparse,csv,json,re,sys
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--kit',type=Path,required=True)
p.add_argument('--results',type=Path,required=True)
p.add_argument('--out',type=Path,required=True)
a=p.parse_args()
sys.path.insert(0,str(a.kit.resolve()))
from common import load_frozen
from tasks import strict_correct
plan,banks,freeze=load_frozen()
by_id={x['id']:x for bank in banks for x in bank}
metrics=[]
for path in sorted((a.results/'jobs').glob('*.json')):
    d=json.loads(path.read_text()); counts={}
    for row in d['rows']:
        item=by_id[row['id']]; task=item['task']
        raw=row['output']; original=strict_correct(item,raw,row['truncated'])
        if original != row['strict_correct']:raise ValueError('original score mismatch')
        m=re.fullmatch(r'```(?:json)?[ \t]*\r?\n(.*?)\r?\n```[ \t]*',raw.strip(),flags=re.S|re.I) if task in ('json','structured') and not row['truncated'] else None
        relaxed=original or bool(m and strict_correct(item,m.group(1),False))
        c=counts.setdefault(task,[0,0,0,0,0])
        c[0]+=1;c[1]+=int(original);c[2]+=int(bool(m));c[3]+=int(relaxed);c[4]+=int(row['truncated'])
    for task,(n,strict,fenced,relaxed,trunc) in counts.items():
        metrics.append({**d['job'],'task':task,'n':n,'strict_correct':strict,'complete_fenced_responses':fenced,'fence_tolerant_correct':relaxed,'fence_only_recovered':relaxed-strict,'truncated':trunc})
a.out.parent.mkdir(parents=True,exist_ok=True)
with a.out.open('w',newline='') as f:
    w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
print('Wrote',len(metrics),'task-level rows; exploratory format-only sensitivity')
