"""Formal TRL QLoRA training on the user-approved 4,800-row training split."""
import argparse
from datetime import datetime
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import statistics
import time
import traceback
from zoneinfo import ZoneInfo

os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['HF_HUB_OFFLINE']='1'
os.environ['HF_DATASETS_OFFLINE']='1'

import torch
from datasets import Dataset
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
from transformers import AutoTokenizer,AutoModelForCausalLM,BitsAndBytesConfig,TrainerCallback,set_seed
from trl import SFTConfig,SFTTrainer

PROJECT=Path(__file__).resolve().parents[1]
DATA=PROJECT/'data/processed/sft_reviewed_v1'

def json_write(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,ensure_ascii=False,indent=2,default=str),encoding='utf-8');temp.replace(path)

class Monitor(TrainerCallback):
    def __init__(self,out,status):self.out=out;self.status=status;self.started=time.time()
    def update(self,**values):
        self.status.update(values,pid=os.getpid(),updated_at=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'))
        if torch.cuda.is_available():
            self.status.update(gpu_allocated_mib=round(torch.cuda.memory_allocated()/2**20,1),
                               gpu_peak_allocated_mib=round(torch.cuda.max_memory_allocated()/2**20,1))
        json_write(self.out/'run_status.json',self.status)
    def on_train_begin(self,args,state,control,**kwargs):
        self.update(phase='training',global_step=state.global_step,max_steps=state.max_steps)
    def on_step_end(self,args,state,control,**kwargs):
        self.update(phase='training',global_step=state.global_step,max_steps=state.max_steps,
                    epoch=state.epoch,elapsed_seconds=round(time.time()-self.started,1))
    def on_log(self,args,state,control,logs=None,**kwargs):
        if logs:
            if 'loss' in logs and not math.isfinite(logs['loss']):raise RuntimeError('Non-finite training loss')
            with (self.out/'metrics.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps({'step':state.global_step,**logs},ensure_ascii=False)+'\n')
            self.update(last_metrics=logs)
            print(json.dumps({'step':state.global_step,**logs},ensure_ascii=False),flush=True)
    def on_save(self,args,state,control,**kwargs):
        self.update(last_checkpoint=str(self.out/f'checkpoint-{state.global_step}'))

def encode_split(tokenizer,name,max_length):
    path=DATA/f'{name}.jsonl';source=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    encoded=[];lengths=[];answer_lengths=[]
    for i,row in enumerate(source,1):
        full=tokenizer.apply_chat_template(row['messages'],tokenize=True,add_generation_prompt=False)
        prefix=tokenizer.apply_chat_template(row['messages'][:-1],tokenize=True,add_generation_prompt=True)
        ids=full['input_ids'] if isinstance(full,dict) or hasattr(full,'keys') else full
        head=prefix['input_ids'] if isinstance(prefix,dict) or hasattr(prefix,'keys') else prefix
        if ids[:len(head)]!=head:raise ValueError(f'{name}:{i}: assistant prefix differs')
        if len(ids)>max_length:raise ValueError(f'{name}:{i}: length {len(ids)} exceeds {max_length}; refusing silent truncation')
        mask=[0]*len(head)+[1]*(len(ids)-len(head))
        assert len(ids)==len(mask) and sum(mask)>0
        encoded.append({'input_ids':ids,'completion_mask':mask});lengths.append(len(ids));answer_lengths.append(sum(mask))
    return Dataset.from_list(encoded),{'records':len(encoded),'tokens_min':min(lengths),'tokens_median':statistics.median(lengths),
        'tokens_max':max(lengths),'assistant_tokens_total':sum(answer_lengths),'truncated_records':0,
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--model',type=Path,default=PROJECT/'models/Qwen2.5-3B-Instruct')
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'outputs/qwen25_3b_sft_v1')
    parser.add_argument('--epochs',type=float,default=2)
    parser.add_argument('--batch-size',type=int,default=2)
    parser.add_argument('--gradient-accumulation',type=int,default=8)
    parser.add_argument('--max-length',type=int,default=512)
    parser.add_argument('--resume-from-checkpoint',type=str)
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'run_status.json').exists() and not args.resume_from_checkpoint:raise ValueError('Run directory already exists; use a new output or explicit resume')
    monitor=Monitor(out,{'model_id':'Qwen/Qwen2.5-3B-Instruct','phase':'initializing','training_complete':False,
                         'test_used_for_training':False,'test_evaluated':False})
    try:
        monitor.update(phase='validating_inputs')
        split=json.loads((DATA/'split_report.json').read_text(encoding='utf-8'))
        assert split['human_review_completed'] and split['counts']['train']==4800 and split['counts']['validation']==600
        assert torch.cuda.is_available()
        if not (args.model/'download_manifest.json').exists():raise ValueError('Model download verification is incomplete')
        set_seed(42)
        tokenizer=AutoTokenizer.from_pretrained(str(args.model),local_files_only=True)
        train,train_stats=encode_split(tokenizer,'train',args.max_length)
        validation,val_stats=encode_split(tokenizer,'validation',args.max_length)
        # Deliberately do not tokenize, read, or evaluate the held-out test messages during training.
        json_write(out/'tokenization_report.json',{'train':train_stats,'validation':val_stats,'max_length':args.max_length,
                    'loss_mask':'system and user tokens masked; assistant answer and end marker supervised','test_loaded':False})
        monitor.update(phase='loading_model')
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,
                                 bnb_4bit_compute_dtype=torch.bfloat16)
        model=AutoModelForCausalLM.from_pretrained(str(args.model),local_files_only=True,quantization_config=quant,
                    device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa')
        assert model.is_loaded_in_4bit
        model.config.use_cache=False
        model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,
                                              gradient_checkpointing_kwargs={'use_reentrant':False})
        model=get_peft_model(model,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules='all-linear',
                                             bias='none',task_type='CAUSAL_LM'))
        trainable,total=model.get_nb_trainable_parameters();model.print_trainable_parameters()
        settings={'model_id':'Qwen/Qwen2.5-3B-Instruct','model_path':str(args.model.resolve()),
                  'gpu':torch.cuda.get_device_name(0),'gpu_total_mib':torch.cuda.get_device_properties(0).total_memory//2**20,
                  'epochs':args.epochs,'batch_size':args.batch_size,'gradient_accumulation':args.gradient_accumulation,
                  'effective_batch_size':args.batch_size*args.gradient_accumulation,'learning_rate':1e-4,'max_length':args.max_length,
                  'quantization':'bitsandbytes 4bit NF4 double quantization','lora_rank':16,'lora_alpha':32,
                  'trainable_parameters':trainable,'total_parameters':total,'seed':42,'test_loaded':False,
                  'split_report':split,'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','trl','peft','bitsandbytes']}}
        json_write(out/'training_config.json',settings)
        config=SFTConfig(output_dir=str(out),num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.gradient_accumulation,learning_rate=1e-4,warmup_ratio=.05,
            lr_scheduler_type='cosine',max_grad_norm=1.0,bf16=True,fp16=False,
            optim='adamw_torch',gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False},
            max_length=args.max_length,packing=False,padding_free=False,
            completion_only_loss=True,dataset_kwargs={'skip_prepare_dataset':True},
            eval_strategy='steps',eval_steps=50,save_strategy='steps',save_steps=50,save_total_limit=2,
            load_best_model_at_end=True,metric_for_best_model='eval_loss',greater_is_better=False,
            logging_steps=5,logging_first_step=True,disable_tqdm=True,
            dataloader_num_workers=0,dataloader_pin_memory=True,prediction_loss_only=True,
            report_to='none',seed=42,data_seed=42)
        trainer=SFTTrainer(model=model,args=config,train_dataset=train,eval_dataset=validation,
                           processing_class=tokenizer,callbacks=[monitor])
        # Check the actual trainer collator uses the intended loss mask before spending a training step.
        batch=trainer.data_collator([train[0],train[1]])
        for j,sample in enumerate([train[0],train[1]]):
            n=sum(1 for x in sample['completion_mask'] if not x)
            assert torch.all(batch['labels'][j,:n]==-100) and torch.any(batch['labels'][j,n:]!=-100)
        json_write(out/'loss_mask_check.json',{'passed':True,'samples':2,'prompt_labels_ignored':True,'assistant_labels_present':True})
        result=trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
        trainer.save_model(str(out/'final_adapter'));tokenizer.save_pretrained(str(out/'final_adapter'))
        trainer.save_state();trainer.save_metrics('train',result.metrics)
        metrics=trainer.evaluate();trainer.save_metrics('validation',metrics)
        monitor.update(phase='completed',training_complete=True,global_step=trainer.state.global_step,
            best_checkpoint=trainer.state.best_model_checkpoint,final_adapter=str(out/'final_adapter'),validation_metrics=metrics)
    except BaseException as exc:
        monitor.update(phase='failed',error_type=type(exc).__name__,error=str(exc),traceback=traceback.format_exc())
        raise

if __name__=='__main__':main()
