import hashlib,json,os
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def canonical(obj):
    return (json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False)+'\n').encode()
def digest(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def atomic_json(p,obj):
    p=Path(p); p.parent.mkdir(parents=True,exist_ok=True)
    t=p.with_name(p.name+'.tmp');t.write_bytes(canonical(obj));os.replace(t,p)
def load_frozen():
    manifest=json.loads((ROOT/'freeze.json').read_text())
    for name,value in manifest['files'].items():
        if digest(ROOT/name)!=value: raise RuntimeError(f'Frozen file mismatch: {name}')
    plan=json.loads((ROOT/'plan.json').read_text())
    banks=[json.loads((ROOT/n).read_text()) for n in ('primary.json','followup.json')]
    return plan,banks,digest(ROOT/'freeze.json')
def expected_jobs(plan, smoke=False):
    for m in plan['models']:
        for rep in range(1 if smoke else plan['repetitions']):
            # Matched tasks and staggered batch-size order mitigate fixed order effects.
            batches=plan['batch_sizes'][:1] if smoke else plan['batch_sizes']
            batches=batches[rep%len(batches):]+batches[:rep%len(batches)]
            for b in batches:
                for condition in (plan['conditions'] if rep%2==0 else plan['conditions'][::-1]):
                    yield {'model':m['name'],'rep':rep,'batch_size':b,'condition':condition,'split':'primary'}
            if not smoke:
                for condition in (plan['conditions'] if rep%2==0 else plan['conditions'][::-1]):
                    yield {'model':m['name'],'rep':rep,'batch_size':plan['followup_batch_size'],'condition':condition,'split':'followup'}
def job_id(j):
    return f"{j['model']}__r{j['rep']}__b{j['batch_size']}__{j['condition']}__{j['split']}"
