"""Validation-only calibration pilot; never opens held-out test examples."""
import argparse
from collections import Counter,defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
from zoneinfo import ZoneInfo

PROJECT=Path(__file__).resolve().parents[1]
OUT=PROJECT/'reports/eval_pilot_50_v1'
DATA=PROJECT/'data/processed/sft_reviewed_v1'

def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8');temp.replace(path)
def jsonl(path,rows):path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'cases.jsonl').exists():return
    examples=read(DATA/'validation.jsonl');metadata=read(DATA/'validation_manifest.jsonl')
    groups=defaultdict(list)
    for i,m in enumerate(metadata):groups[m['metadata'].get('sop_id') or m['metadata']['scenario']].append(i)
    rng=random.Random(20261110)
    for g in groups.values():rng.shuffle(g)
    order=list(sorted(groups));rng.shuffle(order)
    chosen=[groups[g].pop() for g in order]
    while len(chosen)<50:
        for g in order:
            if groups[g] and len(chosen)<50:chosen.append(groups[g].pop())
    rng.shuffle(chosen)
    cases=[]
    for n,i in enumerate(chosen,1):
        meta=metadata[i]
        cases.append({'case_id':f'VAL-PILOT-{n:03d}','validation_line':i+1,'sample_id':meta['id'],
                      'sop_id':meta['metadata'].get('sop_id'),'scenario':meta['metadata'].get('scenario'),
                      'messages':examples[i]['messages'][:-1], 'reference_answer':examples[i]['messages'][-1]['content'],
                      'source_group':meta['source_group']})
    jsonl(OUT/'cases.jsonl',cases)
    write(OUT/'selection_report.json',{'sample_count':50,'source_split':'validation','seed':20261110,
          'coverage_by_sop':dict(Counter(c['sop_id'] for c in cases)),
          'source_validation_sha256':hashlib.sha256((DATA/'validation.jsonl').read_bytes()).hexdigest(),
          'test_split_read':False,'purpose':'rubric calibration, not unbiased final model evaluation',
          'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')})

def generate(batch_size=4,labels=('base','sft'),adapter_path=None):
    import os,time,torch
    os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['HF_HUB_OFFLINE']='1'
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
    from peft import PeftModel
    cases=read(OUT/'cases.jsonl');model_path=PROJECT/'models/Qwen2.5-3B-Instruct'
    tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,padding_side='left')
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True,quantization_config=quant,
         device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa').eval()
    model.config.use_cache=True;set_seed(42)
    for label in labels:
        path=OUT/f'{label}_responses.jsonl'
        if label!='base':model=PeftModel.from_pretrained(model,str(adapter_path or PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter')).eval()
        prior=read(path) if path.exists() else [];done={r['case_id'] for r in prior}
        pending=[c for c in cases if c['case_id'] not in done]
        for start in range(0,len(pending),batch_size):
            group=pending[start:start+batch_size]
            prompts=[tokenizer.apply_chat_template(c['messages'],tokenize=False,add_generation_prompt=True) for c in group]
            batch=tokenizer(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
            torch.cuda.synchronize();started=time.time()
            with torch.inference_mode():
                result=model.generate(**batch,max_new_tokens=256,do_sample=False,use_cache=True,
                                      eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
            torch.cuda.synchronize();elapsed=time.time()-started
            for case,ids in zip(group,result[:,batch['input_ids'].shape[1]:]):
                values=ids.tolist()
                if tokenizer.eos_token_id in values:values=values[:values.index(tokenizer.eos_token_id)+1]
                answer=tokenizer.decode(values,skip_special_tokens=True).strip()
                assert answer
                row={'case_id':case['case_id'],'model':label,'answer':answer,'generated_tokens':len(values),
                     'length_limited':len(values)==256 and values[-1]!=tokenizer.eos_token_id,
                     'batch_wall_seconds':round(elapsed,3),'batch_size':len(group)}
                with path.open('a',encoding='utf-8') as stream:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            write(OUT/'generation_status.json',{'phase':'generating','model':label,'completed':len(done)+min(start+batch_size,len(pending)),
                    'target_per_model':len(cases),'pid':os.getpid()})
            print(json.dumps({'model':label,'completed':len(done)+min(start+batch_size,len(pending)),'batch_seconds':round(elapsed,2)}),flush=True)
    write(OUT/'generation_status.json',{'phase':'completed','models':len(labels),'responses':len(labels)*len(cases),'test_split_read':any('test_line' in c for c in cases),
          'max_new_tokens':256,'do_sample':False,'batch_size':batch_size,'quantization':'same 4bit NF4 for both models'})

def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','generate']);args=parser.parse_args()
    if args.stage=='prepare':prepare()
    else:generate()

if __name__=='__main__':main()
