import json,tempfile,unittest
from pathlib import Path
from tasks import banks,strict_correct,TASKS
from common import load_frozen,atomic_json,expected_jobs,job_id
from report import audit,percentile
from run_benchmark import completion_ids

class Tests(unittest.TestCase):
    def test_bank(self):
        primary,followup=banks()
        self.assertEqual((len(primary),len(followup)),(100,20))
        self.assertEqual(len({r['prompt'] for r in primary+followup}),120)
        for t in TASKS:
            self.assertEqual(sum(r['task']==t for r in primary),20)
            self.assertEqual(sum(r['task']==t for r in followup),4)
    def test_frozen(self):
        plan,bs,h=load_frozen()
        self.assertEqual(bs,list(banks()))
        self.assertEqual(len(h),64)
        self.assertEqual(len(list(expected_jobs(plan))),48)
        self.assertEqual(len(list(expected_jobs(plan,True))),4)
    def test_strict(self):
        for items in banks():
            for r in items:
                a=r['answer']
                text=json.dumps(a) if isinstance(a,dict) else ', '.join(map(str,a)) if isinstance(a,list) else str(a)
                self.assertTrue(strict_correct(r,text))
                self.assertFalse(strict_correct(r,text,True))
                self.assertFalse(strict_correct(r,text+' extra'))
    def test_json_errors(self):
        r={'task':'json','answer':{'name':'a','age':1}}
        for x in ('{"name":"a","age":1','{"name":"a","age":true}','{"name":"a","age":1,"age":1}','{"name":"a","age":1,"x":0}'):
            self.assertFalse(strict_correct(r,x))
    def test_eos(self):
        self.assertEqual(completion_ids([1,3,4,4],{3} ),([1],False,2))
        self.assertEqual(completion_ids([1,2],{3}),([1,2],True,2))
    def test_percentile(self):
        self.assertEqual(percentile([1,2,3],.5),2)
        self.assertAlmostEqual(percentile([1,2,3],.95),2.9)
    def test_full_mock(self):
        plan,bs,h=load_frozen()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);atomic_json(p/'run_metadata.json',{'freeze_sha256':h,'mode':'full','environment':{'mock':True}})
            for j in expected_jobs(plan):
                rows=[];bb=[]
                b=bs[0 if j['split']=='primary' else 1]
                for item in b:
                    a=item['answer'];s=json.dumps(a) if isinstance(a,dict) else ', '.join(map(str,a)) if isinstance(a,list) else str(a)
                    rows.append({'id':item['id'],'task':item['task'],'output':s,'input_tokens':10,'generated_tokens':2,'truncated':False,'empty':False,'strict_correct':True})
                for i in range(0,len(b),j['batch_size']):
                    n=min(j['batch_size'],len(b)-i)
                    bb.append({'n':n,'generation_seconds':1.0,'end_to_end_seconds':1.1,'batch_ttft_seconds':.1,
                               'input_tokens':10*n,'generated_tokens':2*n,'peak_allocated_gib':2,'peak_reserved_gib':3})
                atomic_json(p/'jobs'/f'{job_id(j)}.json',{'job':j,'rows':rows,'batches':bb})
            r=audit(p,p/'report')
            self.assertTrue(r['complete']);self.assertEqual(r['total_task_outputs'],3840)
            # Tamper a single score; report must fail rather than silently trusting scores.
            a=next((p/'jobs').glob('*.json'));j=json.loads(a.read_text());j['rows'][0]['strict_correct']=False;atomic_json(a,j)
            with self.assertRaises(ValueError):audit(p,p/'report')
    def test_partial_mock(self):
        plan,bs,h=load_frozen()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);atomic_json(p/'run_metadata.json',{'freeze_sha256':h,'mode':'smoke','environment':{'mock':True}})
            r=audit(p,p/'report');self.assertFalse(r['complete']);self.assertEqual(r['expected_jobs'],4)
if __name__=='__main__':unittest.main()
