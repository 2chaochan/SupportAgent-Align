"""Generate three SFT-policy candidates for every frozen split, locally only.

Atomic batch shards make long runs resumable. References are never model inputs.
"""
import argparse
from collections import Counter
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import time
import traceback

PROJECT=Path(__file__).resolve().parents[1]
DATA=PROJECT/'data/processed/sft_reviewed_v1'
DEFAULT_OUT=PROJECT/'data/processed/dpo_candidates_local_v1'
SPLITS={'train':4800,'validation':600,'test':600}
POLICIES=[{'name':'greedy','do_sample':False},
          {'name':'sample_1','do_sample':True,'temperature':.8,'top_p':.95,'top_k':50},
          {'name':'sample_2','do_sample':True,'temperature':.8,'top_p':.95,'top_k':50}]

def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def now():return datetime.now().astimezone().isoformat(timespec='seconds')
def write(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(path)
def jsonl(path,rows):
    tmp=path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w',encoding='utf-8') as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+'\n')
    tmp.replace(path)

def prepare(out,batch_size):
    out.mkdir(parents=True,exist_ok=True);cases={};sources={};ids=set()
    for split,count in SPLITS.items():
        examples=read(DATA/f'{split}.jsonl');meta=read(DATA/f'{split}_manifest.jsonl');assert len(examples)==len(meta)==count
        cases[split]=[]
        for i,(e,m) in enumerate(zip(examples,meta),1):
            assert e['messages'][-1]['role']=='assistant'
            assert m['id'] not in ids;ids.add(m['id'])
            prompt=e['messages'][:-1];assert prompt[-1]['role']=='user'
            cases[split].append({'sample_id':m['id'],'split':split,'split_line':i,'prompt':prompt,
              'source_group':m['source_group'],'group_id':m['group_id'],
              'sop_id':m['metadata'].get('sop_id'),'scenario':m['metadata'].get('scenario'),
              'eligible_for_dpo_training':split=='train'})
        sources[split]={'records':count,'path':str(DATA/f'{split}.jsonl'),'sha256':digest(DATA/f'{split}.jsonl'),
            'metadata_sha256':digest(DATA/f'{split}_manifest.jsonl')}
    config={'model':str(PROJECT/'models/Qwen2.5-3B-Instruct'),
      'adapter':str(PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter'),
      'adapter_sha256':digest(PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter/adapter_model.safetensors'),
      'base_download_manifest_sha256':digest(PROJECT/'models/Qwen2.5-3B-Instruct/download_manifest.json'),
      'sources':sources,'candidates_per_question':3,'policies':POLICIES,
      'max_new_tokens':256,'configured_batch_size':batch_size,'seed':20261111,
      'quantization':'4bit NF4 double quant bf16','attention':'sdpa',
      'reference_answers_used':False,'external_api_used':False,
      'split_policy':'Only train candidates may enter DPO train; validation and test stay held out.',
      'automatic_ranking_or_preference_labels':False}
    path=out/'run_manifest.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))['config']==config,'Run config/source/model changed; use another output directory'
    else:write(path,{'created_at':now(),'config':config})
    for split,items in cases.items():
        path=out/f'{split}_prompts.jsonl'
        if path.exists():assert read(path)==items
        else:jsonl(path,items)
    return cases

def load_shards(out,split):
    rows=[]
    for path in sorted((out/'batches'/split).glob('*.json')):
        batch=json.loads(path.read_text(encoding='utf-8'));rows.extend(batch['candidates'])
    keys=[r['candidate_id'] for r in rows];assert len(keys)==len(set(keys)), 'Repeated candidate IDs'
    return rows

def export_split(out,split,cases):
    rows=load_shards(out,split);byid={c['sample_id']:[] for c in cases}
    for r in rows:assert r['sample_id'] in byid;byid[r['sample_id']].append(r)
    grouped=[];unique=Counter()
    for c in cases:
        candidates=sorted(byid[c['sample_id']],key=lambda r:r['candidate_index'])
        assert [r['candidate_index'] for r in candidates]==[0,1,2]
        n=len({''.join(r['answer'].split()) for r in candidates});unique[n]+=1
        grouped.append({**c,'candidates':candidates,'distinct_answer_count':n,
            'needs_duplicate_review':n<3,'needs_length_review':any(r['length_limited'] for r in candidates),
            'preference_status':'unranked_local_candidates'})
    jsonl(out/f'{split}_candidates.jsonl',grouped)
    jsonl(out/f'{split}_candidates_flat.jsonl',sorted(rows,key=lambda r:(r['split_line'],r['candidate_index'])))
    report={'split':split,'questions':len(cases),'responses':len(rows),
       'distinct_answers_per_question':dict(unique),'length_limited_count':sum(r['length_limited'] for r in rows),
       'empty_answer_count':sum(not r['answer'] for r in rows),
       'mean_generated_tokens':sum(r['generated_tokens'] for r in rows)/len(rows),
       'eligible_for_dpo_training':split=='train',
       'sha256':digest(out/f'{split}_candidates.jsonl')}
    write(out/f'{split}_report.json',report);return report

def finalize(out,cases):
    reports={s:export_split(out,s,cases[s]) for s in SPLITS}
    assert sum(r['responses'] for r in reports.values())==18000
    write(out/'generation_report.json',{'completed_at':now(),'questions':6000,'responses':18000,
        'splits':reports,'external_api_used':False,'preference_pairs_created':0})
    write(out/'generation_status.json',{'phase':'completed','completed_at':now(),'pid':os.getpid(),
        'questions':6000,'completed_responses':18000,'target_responses':18000,'splits':reports})
    (out/'README.md').write_text('''# 本地SFT模型多候选结果

6000题，每题3个候选，共18000条。模型为Qwen2.5-3B-Instruct加已训练的final_adapter，使用4-bit NF4；1个贪心回答、2个独立采样回答（temperature=0.8、top_p=0.95、top_k=50），输出上限256新token。提示词保持原数据中的system和用户消息，不提供原参考答案或额外SOP。

- train_candidates.jsonl：4800题/14400回答，可用于后续偏好构建。
- validation_candidates.jsonl：600题/1800回答，保留用于验证。
- test_candidates.jsonl：600题/1800回答，保留用于测试，不加入DPO训练。

每行保留prompt、来源和候选列表。*_candidates_flat.jsonl为逐候选展开格式，结合*_prompts.jsonl使用。*_report.json记录重复、空回答与截断；未强制重复回答变成不同文本。尚未进行DeepSeek修订、排序或chosen/rejected标注，不能直接当作DPO数据。

run_manifest.json记录输入、模型哈希与生成配置；batches下保留原始批次、随机种子和运行指标。支持同配置断点续跑。单批OOM会减半批量，不截断输入。
''',encoding='utf-8')
    return reports

def run(args):
    out=args.output_dir.resolve();cases=prepare(out,args.batch_size)
    if args.finalize_only:finalize(out,cases);return
    # Windows file lock is released by the OS even if the process is interrupted.
    import msvcrt
    lock=(out/'run.lock').open('a+b');lock.seek(0)
    if lock.read(1)==b'':lock.write(b'0');lock.flush()
    lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
    import torch
    os.environ['TOKENIZERS_PARALLELISM']='false';os.environ['HF_HUB_OFFLINE']='1'
    torch.set_num_threads(4)
    from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,set_seed
    from peft import PeftModel
    write(out/'generation_status.json',{'phase':'loading_model','pid':os.getpid(),'started_at':now(),'target_responses':18000})
    model_path=PROJECT/'models/Qwen2.5-3B-Instruct'
    tokenizer=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True,padding_side='left')
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    base=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True,quantization_config=quant,
        device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa')
    model=PeftModel.from_pretrained(base,str(PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter')).eval()
    model.config.use_cache=True
    write(out/'runtime.json',{'torch':torch.__version__,'gpu':torch.cuda.get_device_name(0),
        'transformers':__import__('transformers').__version__,'peft':__import__('peft').__version__,
        'started_at':now(),'pid':os.getpid()})
    total_done=sum(len(load_shards(out,s)) for s in SPLITS);started=time.monotonic();initial_done=total_done;batch_size=args.batch_size
    for split,items in cases.items():
        previous=load_shards(out,split);done={r['candidate_id'] for r in previous};split_done=len(done)
        for index,policy in enumerate(POLICIES):
            pending=[c for c in items if f"{c['sample_id']}-C{index}" not in done];offset=0
            while offset<len(pending):
                group=pending[offset:offset+batch_size]
                prompts=[tokenizer.apply_chat_template(c['prompt'],tokenize=False,add_generation_prompt=True) for c in group]
                batch=tokenizer(prompts,return_tensors='pt',padding=True,add_special_tokens=False).to('cuda')
                seed=20261111+int(hashlib.sha256(('|'.join(c['sample_id'] for c in group)+str(index)).encode()).hexdigest()[:7],16)
                set_seed(seed);torch.cuda.reset_peak_memory_stats();t0=time.monotonic()
                generation={k:v for k,v in policy.items() if k!='name'}
                try:
                    with torch.inference_mode():
                        result=model.generate(**batch,**generation,max_new_tokens=256,use_cache=True,
                            eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
                    torch.cuda.synchronize()
                except torch.cuda.OutOfMemoryError:
                    del batch
                    import gc;gc.collect();torch.cuda.empty_cache()
                    if batch_size==1:raise
                    batch_size=max(1,batch_size//2)
                    print(json.dumps({'event':'oom_batch_reduction','new_batch_size':batch_size}),flush=True);continue
                elapsed=time.monotonic()-t0;rows=[]
                for c,ids in zip(group,result[:,batch['input_ids'].shape[1]:]):
                    values=ids.tolist();eos=tokenizer.eos_token_id
                    if eos in values:values=values[:values.index(eos)+1]
                    answer=tokenizer.decode(values,skip_special_tokens=True).strip()
                    rows.append({'candidate_id':f"{c['sample_id']}-C{index}",'sample_id':c['sample_id'],
                        'split':split,'split_line':c['split_line'],'candidate_index':index,'policy':policy,
                        'answer':answer,'generated_tokens':len(values),'length_limited':len(values)==256 and values[-1]!=eos,
                        'empty_answer':not bool(answer),'batch_seed':seed,'actual_batch_size':len(group),
                        'eligible_for_dpo_training':split=='train'})
                shard=out/'batches'/split/f"C{index}_{group[0]['split_line']:05d}_{group[-1]['split_line']:05d}.json"
                assert not shard.exists()
                write(shard,{'created_at':now(),'batch_seconds':round(elapsed,3),
                    'input_tokens_max':int(batch['input_ids'].shape[1]),'peak_allocated_mib':round(torch.cuda.max_memory_allocated()/1048576,1),
                    'candidates':rows})
                offset+=len(group);total_done+=len(group);split_done+=len(group)
                rate=(total_done-initial_done)/max(.001,time.monotonic()-started)
                status={'phase':'generating','updated_at':now(),'pid':os.getpid(),'split':split,'policy':policy['name'],
                    'completed_responses':total_done,'target_responses':18000,'split_completed_responses':split_done,
                    'split_target_responses':len(items)*3,'effective_batch_size':batch_size,
                    'responses_per_second':round(rate,3),'eta_seconds':round((18000-total_done)/max(rate,.001)),
                    'last_batch_seconds':round(elapsed,3),'gpu_peak_allocated_mib':round(torch.cuda.max_memory_allocated()/1048576,1)}
                write(out/'generation_status.json',status);print(json.dumps(status),flush=True)
                del result,batch
        export_split(out,split,items)
    finalize(out,cases)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUT)
    parser.add_argument('--batch-size',type=int,default=96);parser.add_argument('--finalize-only',action='store_true');args=parser.parse_args()
    try:run(args)
    except BaseException as exc:
        write(args.output_dir/'failure.json',{'at':now(),'pid':os.getpid(),'error_type':type(exc).__name__,'traceback':traceback.format_exc()})
        raise

if __name__=='__main__':main()
