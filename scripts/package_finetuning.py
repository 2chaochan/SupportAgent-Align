"""Create a portable, checksum-verified ZIP64 of the finished experiment."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import sys
import zipfile

ROOT=Path(__file__).resolve().parents[1]
CHUNK=8*1024*1024
TOKEN=re.compile(rb'\bsk-[a-zA-Z0-9_-]{16,}\b')

def json_bytes(obj):return (json.dumps(obj,ensure_ascii=False,indent=2)+'\n').encode('utf-8')

def selected():
    result={}
    def add(p):
        assert p.is_file() and p.resolve().is_relative_to(ROOT)
        assert '__pycache__' not in p.parts and not p.name.startswith('.')
        result[p.relative_to(ROOT).as_posix()]=p
    def tree(relative):
        for p in (ROOT/relative).rglob('*'):
            if p.is_file() and not any(x.startswith('.') or x=='__pycache__' for x in p.relative_to(ROOT).parts) and p.suffix not in {'.tmp','.pyc','.lock'}:add(p)
    for name in ['models/Qwen2.5-3B-Instruct','data/processed/sft_reviewed_v1',
        'data/synthetic/ecommerce_sop_v1/source_snapshot','data/processed/dpo_sop_pairs_v1/partial',
        'reports/eval_pilot_50_v1','reports/eval_test_600_v1','reports/eval_test_600_sft_vs_dpo_user637_v1']:
        tree(name)
    for name in ['qwen25_3b_sft_v1','qwen25_3b_dpo_user637_v1']:
        tree(f'outputs/{name}/final_adapter')
        for p in (ROOT/'outputs'/name).iterdir():
            if p.is_file() and p.name!='launch.json' and p.suffix in {'.json','.jsonl','.md'}:add(p)
    for name in ['sop_evidence.json','protocol.json','spot_check_exclusions.json']:
        add(ROOT/'data/processed/dpo_sop_pairs_v1'/name)
    for name in ['sft.jsonl','manifest.jsonl','human_review_approval.json']:
        add(ROOT/'data/processed/sft_merged_v1'/name)
    for p in (ROOT/'data/processed/dpo_candidates_local_v1').iterdir():
        if p.is_file() and p.suffix in {'.json','.jsonl','.md'} and p.name!='launch.json':add(p)
    for name in ['infer_finetuned.py','train_user_dpo.py','train_reviewed_sft.py','validate_reviewed_split.py',
        'generate_local_dpo_candidates.py','validate_local_dpo_candidates.py','build_sop_dpo_pairs.py',
        'generate_deepseek_sop.py','pilot_eval_50.py','pilot_eval_cards.py','calibrate_eval_rubric.py',
        'finalize_pilot_rubric.py','pilot_pairwise_eval.py','evaluate_test_600.py','evaluate_user_dpo.py',
        'package_finetuning.py']:
        add(ROOT/'scripts'/name)
    add(ROOT/'微调项目交接.md')
    result['README.md']=ROOT/'微调项目交接.md'
    return result

def digest_stream(src,target=None):
    h=hashlib.sha256();size=0
    for b in iter(lambda:src.read(CHUNK),b''):
        h.update(b);size+=len(b)
        if target:target.write(b)
    return h.hexdigest(),size

def build(dest):
    assert not dest.exists(),f'Archive already exists: {dest}'
    tmp=dest.with_suffix('.zip.building');assert not tmp.exists(),f'Unfinished archive exists: {tmp}'
    files=selected();total=sum(p.stat().st_size for p in files.values());assert shutil.disk_usage(dest.parent).free>total+256*1024**2
    forbidden={'deepseek-api.txt','.env','optimizer.pt','scheduler.pt'}
    model='models/Qwen2.5-3B-Instruct/'
    frozen={model+x['file']:x['sha256'] for x in json.loads(files[model+'download_manifest.json'].read_text(encoding='utf8'))['weights']}
    dpo='outputs/qwen25_3b_dpo_user637_v1/';sft='outputs/qwen25_3b_sft_v1/'
    training=json.loads(files[dpo+'training_config.json'].read_text(encoding='utf8'))
    validation=json.loads(files[dpo+'artifact_validation.json'].read_text(encoding='utf8'))
    frozen.update({sft+'final_adapter/adapter_model.safetensors':training['sft_adapter_file_sha256'],
        dpo+'final_adapter/adapter_model.safetensors':validation['final_adapter_sha256'],dpo+'train_input.jsonl':training['input_sha256']})
    manifest={};prefix='my_agent/'
    with zipfile.ZipFile(tmp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=1,allowZip64=True) as z:
        for rel,p in sorted(files.items()):
            assert p.name.casefold() not in forbidden and not any(s.startswith('checkpoint-') for s in Path(rel).parts)
            if p.suffix in {'.json','.jsonl','.md','.txt','.py','.jinja'}:
                if TOKEN.search(p.read_bytes()):raise ValueError(f'Potential API secret in {rel}')
            zi=zipfile.ZipInfo.from_file(p,prefix+rel);zi.compress_type=zipfile.ZIP_DEFLATED;zi._compresslevel=1
            with p.open('rb') as src,z.open(zi,'w',force_zip64=True) as dst:h,n=digest_stream(src,dst)
            if rel in frozen:assert h==frozen[rel],rel
            manifest[rel]={'sha256':h,'bytes':n}
            if n>=50*1024**2:print(f'Packed {rel} ({n:,} bytes)',flush=True)
        env=json_bytes({'python':sys.version.split()[0],'packages':{p:importlib.metadata.version(p) for p in ['torch','transformers','trl','peft','bitsandbytes','datasets','accelerate','requests','safetensors']}})
        z.writestr(prefix+'环境版本.json',env);manifest['环境版本.json']={'sha256':hashlib.sha256(env).hexdigest(),'bytes':len(env)}
        z.writestr(prefix+'archive_manifest.json',json_bytes({'entries':manifest,'source_weights_and_training_hashes_verified':True}))
    print('Verifying ZIP entries and SHA-256 ...',flush=True)
    with zipfile.ZipFile(tmp) as z:
        assert set(z.namelist())=={prefix+p for p in manifest}|{prefix+'archive_manifest.json'}
        assert len(z.infolist())==len(manifest)+1
        for name,expected in manifest.items():
            with z.open(prefix+name) as f:h,n=digest_stream(f)
            assert {'sha256':h,'bytes':n}==expected,name
    with tmp.open('rb') as f:h,n=digest_stream(f)
    tmp.replace(dest)
    dest.with_suffix('.zip.sha256').write_text(f'{h}  {dest.name}\n',encoding='utf-8')
    print(json.dumps({'archive':str(dest),'bytes':n,'sha256':h,'files':len(manifest)+1,'verified':True},ensure_ascii=False),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();build(a.output.resolve())
