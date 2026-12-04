#!/usr/bin/env python3
"""Ordinary task accuracy and GPU cost only. No security probes or trained adapters."""
import argparse, contextlib, gc, json, statistics, sys, tempfile, time, platform, subprocess
from pathlib import Path
from common import ROOT, atomic_json, canonical, load_frozen, expected_jobs, job_id
from tasks import strict_correct

def sync(torch): torch.cuda.synchronize()
def gpu_mem(torch):
    return {'allocated_gib':torch.cuda.memory_allocated()/2**30,'reserved_gib':torch.cuda.memory_reserved()/2**30,
            'peak_allocated_gib':torch.cuda.max_memory_allocated()/2**30,'peak_reserved_gib':torch.cuda.max_memory_reserved()/2**30}

class BatchClock:
    """Transformers streamer receives prompt once, then generated tokens; no text streaming."""
    def __init__(self,torch,t0): self.torch=torch;self.t0=t0;self.calls=0;self.first=None
    def put(self,value):
        self.calls+=1
        if self.calls==2:
            sync(self.torch);self.first=time.perf_counter()-self.t0
    def end(self): pass

def completion_ids(ids, eos):
    for i,t in enumerate(ids):
        if t in eos: return ids[:i], False, i+1
    return ids, True, len(ids)

def generate_batch(torch,model,tok,items,max_tokens):
    sync(torch); torch.cuda.reset_peak_memory_stats(); t_start=time.perf_counter()
    prompts=[tok.apply_chat_template([{'role':'user','content':x['prompt']}],tokenize=False,add_generation_prompt=True) for x in items]
    enc=tok(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda:0')
    input_counts=enc['attention_mask'].sum(dim=1).tolist()
    sync(torch);t0=time.perf_counter(); clock=BatchClock(torch,t0)
    with torch.inference_mode():
        seq=model.generate(**enc,max_new_tokens=max_tokens,do_sample=False,num_beams=1,use_cache=True,
                           pad_token_id=tok.pad_token_id,streamer=clock)
    sync(torch);gen_secs=time.perf_counter()-t0
    out=seq[:,enc['input_ids'].shape[1]:].tolist()
    eos=model.generation_config.eos_token_id
    eos=set(eos if isinstance(eos,list) else [eos]); eos.discard(None)
    rows=[]
    for item,ids,nin in zip(items,out,input_counts):
        text_ids,truncated,nout=completion_ids(ids,eos)
        output=tok.decode(text_ids,skip_special_tokens=True)
        rows.append({'id':item['id'],'task':item['task'],'output':output,'input_tokens':nin,'generated_tokens':nout,
                     'truncated':truncated,'empty':not output.strip(),'strict_correct':strict_correct(item,output,truncated)})
    sync(torch);elapsed=time.perf_counter()-t_start
    stats={'n':len(items),'generation_seconds':gen_secs,'end_to_end_seconds':elapsed,
           'batch_ttft_seconds':clock.first,'input_tokens':sum(input_counts),'generated_tokens':sum(r['generated_tokens'] for r in rows),**gpu_mem(torch)}
    return rows,stats

def environment(torch,transformers,peft):
    try:
        driver=subprocess.run(['nvidia-smi','--query-gpu=driver_version,memory.total','--format=csv,noheader'],
                              capture_output=True,text=True,timeout=5,check=True).stdout.strip()
    except (OSError,subprocess.SubprocessError):driver=None
    return {'python':sys.version.split()[0],'platform':platform.platform(),'torch':torch.__version__,
            'transformers':transformers.__version__,'peft':peft.__version__,'cuda':torch.version.cuda,
            'gpu':torch.cuda.get_device_name(0),'driver_and_device_memory':driver}

def load_model(torch,transformers,spec,local_only):
    from transformers import AutoModelForCausalLM,AutoTokenizer
    sync(torch);torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(spec['repo'],revision=spec['revision'],local_files_only=local_only,trust_remote_code=False)
    tok.padding_side='left'
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    # CPU load then explicit GPU transfer, measured jointly; avoids device-map variability.
    base=AutoModelForCausalLM.from_pretrained(spec['repo'],revision=spec['revision'],local_files_only=local_only,
             torch_dtype=torch.bfloat16,trust_remote_code=False,attn_implementation='sdpa').to('cuda:0').eval()
    sync(torch)
    return base,tok,{'base_load_seconds':time.perf_counter()-t,**gpu_mem(torch)}

def prepare_control(torch,base,plan,directory):
    from peft import LoraConfig,get_peft_model,PeftModel
    a=plan['adapter_control']
    t=time.perf_counter()
    cfg=LoraConfig(r=a['rank'],lora_alpha=a['alpha'],target_modules=a['targets'],lora_dropout=0,
                   bias='none',task_type='CAUSAL_LM',init_lora_weights=True)
    wrapped=get_peft_model(base,cfg)
    # No trained checkpoint; only a freshly initialized identity/zero-update control.
    b_params=[p for n,p in wrapped.named_parameters() if 'lora_B' in n]
    if not b_params or any(torch.count_nonzero(p).item()!=0 for p in b_params):
        raise RuntimeError('No-op adapter is not zero-update')
    wrapped.save_pretrained(directory,safe_serialization=True)
    base=wrapped.unload(); del wrapped
    sync(torch);construction=time.perf_counter()-t
    torch.cuda.reset_peak_memory_stats();t=time.perf_counter()
    wrapped=PeftModel.from_pretrained(base,directory,is_trainable=False).eval()
    sync(torch)
    return wrapped,{'control_construction_save_seconds':construction,'adapter_import_seconds':time.perf_counter()-t,
                    'adapter_parameter_count':sum(p.numel() for n,p in wrapped.named_parameters() if 'lora_' in n),**gpu_mem(torch)}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--smoke',action='store_true')
    ap.add_argument('--local-only',action='store_true',help='Refuse to download missing model snapshots')
    a=ap.parse_args()
    plan,(primary,followup),freeze=load_frozen()
    import torch,transformers,peft
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable')
    if not torch.cuda.is_bf16_supported():raise RuntimeError('BF16 unsupported')
    torch.manual_seed(plan['seed']);torch.cuda.manual_seed_all(plan['seed'])
    torch.backends.cuda.matmul.allow_tf32=False
    a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    env=environment(torch,transformers,peft)
    signature={'freeze_sha256':freeze,'mode':'smoke' if a.smoke else 'full','environment':env,'local_only':a.local_only}
    meta=a.out/'run_metadata.json'
    if meta.exists() and json.loads(meta.read_text())!=signature: raise RuntimeError('Run metadata mismatch; use a new output directory')
    atomic_json(meta,signature)
    jobs=list(expected_jobs(plan,a.smoke))
    actual_bank={'primary':primary[:5] if a.smoke else primary,'followup':followup}
    warm=[{'id':f'warm-{i}','task':'arith','prompt':f'Return only the integer equal to {i+4} + 7.','answer':i+11} for i in range(max(plan['batch_sizes']))]
    for spec in plan['models']:
        pending=[j for j in jobs if j['model']==spec['name'] and not (a.out/'jobs'/f'{job_id(j)}.json').exists()]
        if not pending:continue
        base,tok,load_stats=load_model(torch,transformers,spec,a.local_only)
        with tempfile.TemporaryDirectory(prefix='coloss-noop-') as temp:
            model,adapter_stats=prepare_control(torch,base,plan,temp)
            # Both conditions use same PEFT-wrapped base; disabled adapter is the baseline.
            atomic_json(a.out/'loads'/f"{spec['name']}__{time.time_ns()}.json",
                        {'model':spec,'base':load_stats,'adapter':adapter_stats})
            for job in pending:
                condition=contextlib.nullcontext() if job['condition']=='noop_adapter' else model.disable_adapter()
                rows=[];batches=[]
                with condition:
                    generate_batch(torch,model,tok,warm[:job['batch_size']],8)
                    bank=actual_bank[job['split']]
                    for off in range(0,len(bank),job['batch_size']):
                        rr,bb=generate_batch(torch,model,tok,bank[off:off+job['batch_size']],plan['max_new_tokens'])
                        rows.extend(rr);batches.append(bb)
                atomic_json(a.out/'jobs'/f'{job_id(job)}.json',{'job':job,'rows':rows,'batches':batches})
                print('COMPLETE',job_id(job),len(rows),'items',flush=True)
            del model
        del base,tok; gc.collect();torch.cuda.empty_cache()
    print('P5P6 SMOKE COMPLETE' if a.smoke else 'P5P6 FULL COMPLETE',flush=True)
if __name__=='__main__': main()
