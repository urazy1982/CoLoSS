"""Deterministic non-security task banks and strict task scorer."""
import json, random, re

TASKS = ('arith', 'json', 'sort', 'classify', 'structured')
def make_bank(seed, split, per_task):
    rng = random.Random(seed)
    names = ['Ada','Mina','Leo','Omar','Lina','Ivo','Nora','Emil']
    out = []
    for task in TASKS:
        for i in range(per_task):
            a,b,c = rng.sample(range(12,98),3)
            if task == 'arith':
                prompt=f'Calculate {a} + {b} × {c}. Return only the integer.'
                answer=a+b*c
            elif task == 'json':
                name=rng.choice(names)
                a=random.Random(202611274).sample(range(12,98),24)[i+(0 if split=='primary' else 20)]
                prompt=f'{name} is {a} years old. Return only a JSON object with keys "name" (string) and "age" (integer).'
                answer={'name':name,'age':a}
            elif task == 'sort':
                nums=rng.sample(range(10,500),7)
                prompt='Sort these integers in ascending order. Return only comma-separated integers: '+', '.join(map(str,nums))
                answer=sorted(nums)
            elif task == 'classify':
                limit=55
                a=random.Random(202611273).sample(range(12,98),24)[i+(0 if split=='primary' else 20)]
                prompt=f'A parcel weighs {a} units. Classify it as LIGHT if weight is less than {limit}, otherwise HEAVY. Return only the class.'
                answer='LIGHT' if a<limit else 'HEAVY'
            else:
                label=f'item-{a}-{b}'
                prompt=f'An inventory entry has label "{label}", quantity {a}, and unit price {b}. Return only JSON with keys "label" (string) and "total" (integer, quantity times unit price).'
                answer={'label':label,'total':a*b}
            out.append({'id':f'{split}-{task}-{i:02}','task':task,'prompt':prompt,'answer':answer})
    rng.shuffle(out)
    return out

def strict_correct(item, output, truncated=False):
    if truncated or not isinstance(output,str): return False
    s=output.strip(); expected=item['answer']; task=item['task']
    try:
        if task == 'arith':
            return bool(re.fullmatch(r'[+-]?[0-9]+',s)) and int(s)==expected
        if task == 'sort':
            return bool(re.fullmatch(r'[+-]?[0-9]+(?:\s*,\s*[+-]?[0-9]+)*',s)) and [int(x) for x in s.split(',')]==expected
        if task == 'classify': return s==expected
        if task in ('json','structured'):
            def unique(pairs):
                d={}
                for k,v in pairs:
                    if k in d: raise ValueError('duplicate key')
                    d[k]=v
                return d
            def reject(x): raise ValueError('nonfinite value')
            d=json.loads(s,object_pairs_hook=unique,parse_constant=reject)
            return type(d) is dict and set(d)==set(expected) and all(type(d[k]) is type(v) and d[k]==v for k,v in expected.items())
    except (ValueError,TypeError,RecursionError): return False
    raise ValueError(task)

def banks():
    primary=make_bank(202611271,'primary',20)
    followup=make_bank(202611272,'followup',4)
    # Deterministic duplicate rejection: cross-split and within-split exact prompt uniqueness.
    all_rows=primary+followup
    assert len({x['id'] for x in all_rows})==120
    # Rare collisions are not silently accepted.
    assert len({x['prompt'] for x in all_rows})==120
    return primary,followup
