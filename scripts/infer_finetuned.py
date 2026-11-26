"""Offline single-turn inference with the packaged SFT or DPO adapter."""
import argparse
import json
import os
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'models/Qwen2.5-3B-Instruct'
ADAPTERS={'sft':ROOT/'outputs/qwen25_3b_sft_v1/final_adapter',
          'dpo':ROOT/'outputs/qwen25_3b_dpo_user637_v1/final_adapter'}
SYSTEM='你是中文电商客服助手。自然、清楚地回应用户的具体问题，并给出合适的下一步；信息不够时只追问必要内容，不编造业务事实或假装执行过后台操作。'

def load_chat_model(variant='dpo'):
    os.environ['HF_HUB_OFFLINE']='1'
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from peft import PeftModel
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('This entry point requires a CUDA GPU with bf16 support.')
    cfg=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',
                          bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    tokenizer=AutoTokenizer.from_pretrained(str(BASE),local_files_only=True)
    base=AutoModelForCausalLM.from_pretrained(str(BASE),local_files_only=True,quantization_config=cfg,
        device_map={'':0},dtype=torch.bfloat16,attn_implementation='sdpa')
    return PeftModel.from_pretrained(base,str(ADAPTERS[variant]),is_trainable=False).eval(),tokenizer

def answer(model,tokenizer,question,max_new_tokens=256):
    messages=[{'role':'system','content':SYSTEM},{'role':'user','content':question}]
    return generate_chat(model,tokenizer,messages,max_new_tokens)

def generate_chat(model,tokenizer,messages,max_new_tokens=256,*,max_input_tokens=None):
    import torch
    messages=list(messages)
    while max_input_tokens is not None:
        tokens=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=False,add_generation_prompt=True)
        if len(tokens)<=max_input_tokens:
            break
        if len(messages)<=2:
            raise ValueError('当前消息超出模型输入预算，请缩短后重试。')
        del messages[1:3]
    batch=tokenizer.apply_chat_template(messages,tokenize=True,return_dict=True,
        return_tensors='pt',add_generation_prompt=True).to(model.device)
    with torch.inference_mode():
        ids=model.generate(**batch,do_sample=False,max_new_tokens=max_new_tokens,
            eos_token_id=tokenizer.eos_token_id,pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(ids[0,batch['input_ids'].shape[1]:],skip_special_tokens=True).strip()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--variant',choices=ADAPTERS,default='dpo')
    p.add_argument('--query',required=True);p.add_argument('--max-new-tokens',type=int,default=256);a=p.parse_args()
    model,tokenizer=load_chat_model(a.variant)
    result=answer(model,tokenizer,a.query,a.max_new_tokens)
    if not result:raise RuntimeError('Empty model response')
    print(json.dumps({'variant':a.variant,'answer':result},ensure_ascii=False))
