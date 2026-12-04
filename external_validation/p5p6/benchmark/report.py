#!/usr/bin/env python3
"""Independent CPU audit and descriptive performance report."""
import argparse,collections,csv,json,math,statistics
from pathlib import Path
from common import atomic_json,load_frozen,expected_jobs,job_id,digest
from tasks import strict_correct,TASKS

def require(x,msg):
    if not x:raise ValueError(msg)
def percentile(vals,p):
    if not vals:return None
    v=sorted(vals);i=(len(v)-1)*p;lo=math.floor(i);hi=math.ceil(i)
    return v[lo]+(i-lo)*(v[hi]-v[lo])
def write_csv(path,rows):
    if not rows:return
    with path.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def audit(folder,out):
    plan,(primary,followup),freeze=load_frozen()
    meta=json.loads((folder/'run_metadata.json').read_text())
    require(meta['freeze_sha256']==freeze,'wrong freeze hash')
    require(meta['mode'] in ('smoke','full'),'unknown mode')
    smoke=meta['mode']=='smoke'
    banks={'primary':primary[:5] if smoke else primary,'followup':followup}
    expected={job_id(j):j for j in expected_jobs(plan,smoke)}
    jobs={p.stem:p for p in (folder/'jobs').glob('*.json')}
    require(set(jobs)<=set(expected),'unexpected job files')
    metrics=[];tasks=[];groups=collections.defaultdict(list);hashes={};paired={}
    for key,path in sorted(jobs.items()):
        data=json.loads(path.read_text());j=expected[key]
        require(data['job']==j,'job identity mismatch')
        bank=banks[j['split']];rows=data['rows'];bs=data['batches']
        require([r['id'] for r in rows]==[v['id'] for v in bank],'task IDs or order mismatch')
        require([b['n'] for b in bs]==[min(j['batch_size'],len(bank)-i) for i in range(0,len(bank),j['batch_size'])],'batch size mismatch')
        count=collections.defaultdict(collections.Counter)
        for r,item in zip(rows,bank):
            require(r['task']==item['task'] and type(r['truncated']) is bool and type(r['empty']) is bool,'row schema mismatch')
            require(r['empty']==(not r['output'].strip()),'empty mismatch')
            require(r['strict_correct']==strict_correct(item,r['output'],r['truncated']),'strict score mismatch')
            require(all(type(r[k]) is int and r[k]>=0 for k in ('input_tokens','generated_tokens')),'token count mismatch')
            c=count[r['task']]
            c['n']+=1;c['correct']+=r['strict_correct'];c['empty']+=r['empty'];c['truncated']+=r['truncated']
        for b in bs:
            for name in ('generation_seconds','end_to_end_seconds','peak_allocated_gib','peak_reserved_gib','batch_ttft_seconds'):
                require(type(b[name]) in (float,int) and math.isfinite(b[name]) and b[name]>=0,'non-finite timing/memory or missing TTFT')
            require(b['generation_seconds']<=b['end_to_end_seconds'] and b['batch_ttft_seconds']<=b['generation_seconds'],'invalid timing order')
            require(b['peak_reserved_gib']+1e-9>=b['peak_allocated_gib'],'invalid memory order')
        for name in ('input_tokens','generated_tokens'):
            require(sum(b[name] for b in bs)==sum(r[name] for r in rows),'batch token total mismatch')
        total=collections.Counter()
        for task,c in sorted(count.items()):
            tasks.append({**j,'task':task,'n':c['n'],'correct':c['correct'],'empty':c['empty'],'truncated':c['truncated'],'strict_accuracy':c['correct']/c['n']})
            total.update(c)
        seconds=sum(b['generation_seconds'] for b in bs)
        e2e=sum(b['end_to_end_seconds'] for b in bs)
        require(seconds>0 and e2e>0,'zero elapsed time')
        tokens=sum(b['generated_tokens'] for b in bs)
        metrics.append({**j,'n':total['n'],'correct':total['correct'],'empty':total['empty'],'truncated':total['truncated'],
            'strict_accuracy':total['correct']/total['n'],'generation_seconds':seconds,'end_to_end_seconds':e2e,
            'generated_tokens':tokens,'generated_tokens_per_second':tokens/seconds,
            'tasks_per_minute':60*total['n']/e2e,'median_batch_latency_seconds':statistics.median(b['end_to_end_seconds'] for b in bs),
            'p95_batch_latency_seconds':percentile([b['end_to_end_seconds'] for b in bs],.95),
            'median_batch_ttft_seconds':statistics.median(b['batch_ttft_seconds'] for b in bs),
            'peak_allocated_gib':max(b['peak_allocated_gib'] for b in bs),'peak_reserved_gib':max(b['peak_reserved_gib'] for b in bs)})
        groups[(j['model'],j['condition'],j['split'],j['batch_size'])].append(metrics[-1])
        hashes[path.relative_to(folder).as_posix()]=digest(path)
        paired[(j['model'],j['condition'],j['rep'],j['batch_size'],j['split'])]=rows
    comparisons=[]
    def compare(kind,left,right,left_key,right_key):
        if left_key not in paired or right_key not in paired:return
        a,b=paired[left_key],paired[right_key]
        require([r['id'] for r in a]==[r['id'] for r in b],'paired prompt mismatch')
        n=len(a); improve=sum(not x['strict_correct'] and y['strict_correct'] for x,y in zip(a,b)); worsen=sum(x['strict_correct'] and not y['strict_correct'] for x,y in zip(a,b))
        comparisons.append({'comparison':kind,'left':left,'right':right,'rep':left_key[2],'batch_size':left_key[3],'split':left_key[4],'n':n,'correct_left':sum(x['strict_correct'] for x in a),'correct_right':sum(y['strict_correct'] for y in b),'improved':improve,'worsened':worsen,'paired_accuracy_difference':(improve-worsen)/n,'exact_text_agreement':sum(x['output']==y['output'] for x,y in zip(a,b))/n})
    for model,condition,rep,batch,split in sorted(paired):
        if condition=='base':compare('control_overhead',model+' base',model+' noop_adapter',(model,'base',rep,batch,split),(model,'noop_adapter',rep,batch,split))
        if model==plan['models'][0]['name']:
            larger=plan['models'][1]['name'];compare('model_scale',model+' '+condition,larger+' '+condition,(model,condition,rep,batch,split),(larger,condition,rep,batch,split))
    summary=[]
    for (model,condition,split,batch),rows in sorted(groups.items()):
        summary.append({'model':model,'condition':condition,'split':split,'batch_size':batch,'repeats':len(rows),
            'items_per_repeat':rows[0]['n'],'median_strict_accuracy':statistics.median(r['strict_accuracy'] for r in rows),
            'accuracy_min':min(r['strict_accuracy'] for r in rows),'accuracy_max':max(r['strict_accuracy'] for r in rows),
            'median_generation_seconds':statistics.median(r['generation_seconds'] for r in rows),
            'median_end_to_end_seconds':statistics.median(r['end_to_end_seconds'] for r in rows),
            'median_tokens_per_second':statistics.median(r['generated_tokens_per_second'] for r in rows),
            'median_tasks_per_minute':statistics.median(r['tasks_per_minute'] for r in rows),
            'max_allocated_gib':max(r['peak_allocated_gib'] for r in rows),'max_reserved_gib':max(r['peak_reserved_gib'] for r in rows)})
    loads=[]
    for path in sorted((folder/'loads').glob('*.json')):
        r=json.loads(path.read_text())
        loads.append({'model':r['model']['name'],'base_load_seconds':r['base']['base_load_seconds'],
                      'control_construction_save_seconds':r['adapter']['control_construction_save_seconds'],
                      'adapter_import_seconds':r['adapter']['adapter_import_seconds'],
                      'adapter_parameter_count':r['adapter']['adapter_parameter_count'],
                      'base_peak_allocated_gib':r['base']['peak_allocated_gib'],
                      'adapter_peak_allocated_gib':r['adapter']['peak_allocated_gib']})
        hashes[path.relative_to(folder).as_posix()]=digest(path)
    hashes['run_metadata.json']=digest(folder/'run_metadata.json')
    out.mkdir(parents=True,exist_ok=True)
    write_csv(out/'job_metrics.csv',metrics);write_csv(out/'task_metrics.csv',tasks)
    write_csv(out/'condition_summary.csv',summary);write_csv(out/'loading_costs.csv',loads);write_csv(out/'paired_task_comparisons.csv',comparisons)
    report={'mode':meta['mode'],'expected_jobs':len(expected),'completed_jobs':len(jobs),
            'complete':set(jobs)==set(expected),'total_task_outputs':sum(r['n'] for r in metrics),
            'environment':meta['environment'],'source_sha256':hashes,
            'notes':['Repeated measurements reuse the same bank; no pooled independent-prompt inference.',
                     'Batch latencies are not individual request tail latency. TTFT measures first generation step for a batch.',
                     'Base means a PEFT-wrapped model with its adapter disabled. This is not a bare-model latency comparison.',
                     'The no-op rank-8 control measures overhead, not trained-adapter security or utility preservation.',
                     'Fresh follow-up tasks are predetermined for all conditions; they are not security confirmation.',
                     'Loading measurements depend on filesystem cache and include model transfer; not a controlled cold-cache trial.']}
    atomic_json(out/'report.json',report)
    return report

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();r=audit(a.results,a.out)
    print(f"REPORT: {r['completed_jobs']}/{r['expected_jobs']} jobs, {r['total_task_outputs']} outputs")
    if not r['complete']:print('INCOMPLETE: do not report as full benchmark');raise SystemExit(2)
    print('CPU REPORT PASS')
if __name__=='__main__':main()
