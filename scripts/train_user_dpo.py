"""Train the SFT adapter on the exact user-edited preference file (TRL 0.29)."""
import argparse
import hashlib
import importlib.metadata
import json
import statistics
import traceback
import unicodedata
from pathlib import Path

from train_reviewed_sft import Monitor, PROJECT, json_write, torch, Dataset, AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, prepare_model_for_kbit_training, set_seed
from peft import PeftModel
from trl import DPOConfig, DPOTrainer

BASE=PROJECT/'models/Qwen2.5-3B-Instruct'
SFT=PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter'
PRIOR=PROJECT/'data/processed/dpo_sop_pairs_v1/partial/train.jsonl'

def digest(data):return hashlib.sha256(data).hexdigest()
def load(data):return [json.loads(l) for l in data.decode('utf-8-sig').splitlines() if l.strip()]
def key(row):return json.dumps(row['prompt'],ensure_ascii=False,sort_keys=True)
def norm(s):return ''.join(c for c in unicodedata.normalize('NFKC',s).casefold() if c.isalnum())
def ids(t,m,gen=False):return t.apply_chat_template(m,tokenize=True,return_dict=True,add_generation_prompt=gen)['input_ids']

def adapter_hash(model,adapter):
    h=hashlib.sha256()
    for n,p in model.named_parameters():
        if f'.{adapter}.' in n:
            h.update(n.replace(f'.{adapter}.','.adapter.').encode());h.update(p.detach().float().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--data',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'outputs/qwen25_3b_dpo_user637_v1')
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'run_status.json').exists():raise ValueError('Run directory already in use; select a new directory')
    monitor=Monitor(out,{'phase':'initializing','training_complete':False,'test_loaded':False,'method':'DPO/QLoRA'})
    try:
        monitor.update(phase='validating_inputs')
        raw=args.data.read_bytes();rows=load(raw);previous={key(r):r for r in load(PRIOR.read_bytes())}
        assert len(rows)==len(previous)==637 and {key(r) for r in rows}==set(previous)
        tokenizer=AutoTokenizer.from_pretrained(str(SFT),local_files_only=True)
        lengths={'prompt':[],'chosen':[],'rejected':[]};changes={'chosen':0,'rejected':0}
        for i,r in enumerate(rows,1):
            assert set(r)=={'prompt','chosen','rejected'} and r['prompt'][-1]['role']=='user'
            head=ids(tokenizer,r['prompt'],True);lengths['prompt'].append(len(head))
            for k in ['chosen','rejected']:
                m=r[k];assert len(m)==1 and m[0]['role']=='assistant' and norm(m[0]['content'])
                assert not set(tokenizer.all_special_tokens).intersection([s for s in tokenizer.all_special_tokens if s in m[0]['content']]),f'Row {i}: answer contains a chat control token'
                full=ids(tokenizer,r['prompt']+m)
                assert full[:len(head)]==head and len(full)>len(head),f'Row {i}: invalid chat prefix'
                lengths[k].append(len(full));changes[k]+=m!=previous[key(r)][k]
            assert norm(r['chosen'][0]['content'])!=norm(r['rejected'][0]['content']),f'Row {i}: identical answers'
        max_length=max(256,((max(lengths['chosen']+lengths['rejected'])+31)//32)*32)
        assert max_length<=512
        (out/'train_input.jsonl').write_bytes(raw)
        json_write(out/'data_report.json',{'source':str(args.data.resolve()),'input_sha256':digest(raw),'rows':len(rows),
            'same_prompt_set_as_prior_train':True,'edits_vs_prior':changes,'truncated_pairs':0,'max_length':max_length,
            'tokens':{k:{'min':min(v),'median':statistics.median(v),'max':max(v)} for k,v in lengths.items()},
            'all_pairs_used_for_training':True,'heldout_messages_loaded':False})
        set_seed(42);assert torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        monitor.update(phase='loading_model')
        quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        base=AutoModelForCausalLM.from_pretrained(str(BASE),local_files_only=True,quantization_config=quant,device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa')
        base.config.use_cache=False
        base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
        model=PeftModel.from_pretrained(base,str(SFT),is_trainable=True)
        assert model.is_loaded_in_4bit
        for p in model.parameters():
            if p.requires_grad:p.data=p.data.to(torch.bfloat16)
        initial=adapter_hash(model,'default')
        config=DPOConfig(output_dir=str(out),num_train_epochs=1,per_device_train_batch_size=1,
            gradient_accumulation_steps=8,learning_rate=5e-6,warmup_ratio=.05,lr_scheduler_type='cosine',
            max_grad_norm=1.0,bf16=True,fp16=False,optim='adamw_torch',gradient_checkpointing=True,
            gradient_checkpointing_kwargs={'use_reentrant':False},max_length=max_length,beta=.1,
            loss_type='sigmoid',disable_dropout=True,precompute_ref_log_probs=True,precompute_ref_batch_size=2,
            eval_strategy='no',save_strategy='steps',save_steps=40,save_total_limit=2,logging_first_step=True,
            logging_steps=5,disable_tqdm=True,dataloader_num_workers=0,report_to='none',seed=42,data_seed=42)
        json_write(out/'training_config.json',{'sft_adapter':str(SFT),'sft_adapter_file_sha256':digest((SFT/'adapter_model.safetensors').read_bytes()),
            'base_model':str(BASE),'input_sha256':digest(raw),'quantization':'4-bit NF4 double quantization bf16',
            'reference':'frozen copy of initial SFT adapter, using TRL ref adapter and cached completion log-probs',
            'num_pairs':len(rows),'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','trl','peft','bitsandbytes']},
            'trainer':config.to_dict()})
        monitor.update(phase='precomputing_reference')
        # TRL 0.29 copies a loaded PEFT default adapter to ref before precomputation.
        trainer=DPOTrainer(model=model,ref_model=None,args=config,train_dataset=Dataset.from_list(rows),processing_class=tokenizer,callbacks=[monitor])
        ref=adapter_hash(model,'ref')
        assert 'ref' in model.peft_config and ref==initial==adapter_hash(model,'default')
        assert all(not p.requires_grad for n,p in model.named_parameters() if '.ref.' in n)
        assert all('.default.' in n for n,p in model.named_parameters() if p.requires_grad)
        for k in ['ref_chosen_logps','ref_rejected_logps']:
            vals=torch.tensor(list(trainer.train_dataset[k]));assert len(vals)==637 and torch.isfinite(vals).all()
        assert len(trainer.train_dataset)==len(rows)
        for i,r in enumerate(trainer.train_dataset):
            assert len(r['prompt_ids'])==lengths['prompt'][i]
            assert len(r['prompt_ids'])+len(r['chosen_ids'])==lengths['chosen'][i]
            assert len(r['prompt_ids'])+len(r['rejected_ids'])==lengths['rejected'][i]
        batch=trainer.data_collator([trainer.train_dataset[0]])
        n=lengths['prompt'][0]
        assert not batch['completion_mask'][:,:n].any() and batch['completion_mask'][:,n:].any(dim=1).all()
        json_write(out/'reference_check.json',{'passed':True,'initial_policy_sha256':initial,'reference_sha256':ref,
            'frozen_reference':True,'only_policy_adapter_trainable':True,'cached_pairs':637,
            'completion_mask_verified':True,'actual_trl_token_lengths_verified':True})
        result=trainer.train()
        end=adapter_hash(model,'default');assert end!=initial and adapter_hash(model,'ref')==ref
        model.save_pretrained(str(out/'final_adapter'),selected_adapters=['default'],safe_serialization=True)
        tokenizer.save_pretrained(str(out/'final_adapter'));trainer.save_state();trainer.save_metrics('train',result.metrics)
        final=out/'final_adapter/adapter_model.safetensors';assert final.stat().st_size>0
        json_write(out/'completion_check.json',{'passed':True,'steps':trainer.state.global_step,'epoch':trainer.state.epoch,
            'reference_unchanged':True,'policy_changed':True,'final_adapter_sha256':digest(final.read_bytes())})
        monitor.update(phase='completed',training_complete=True,global_step=trainer.state.global_step,
            epoch=trainer.state.epoch,final_adapter=str(final.parent),test_evaluated=False)
    except BaseException as e:
        monitor.update(phase='failed',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
