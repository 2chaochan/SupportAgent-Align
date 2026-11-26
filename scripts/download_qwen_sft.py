"""Download the official Qwen 3B instruction checkpoint to the local workspace."""
import hashlib
import json
from pathlib import Path
import requests

# Use direct HTTPS rather than an inherited Windows system proxy.
original_init=requests.sessions.Session.__init__
def direct_init(self,*args,**kwargs):
    original_init(self,*args,**kwargs);self.trust_env=False
requests.sessions.Session.__init__=direct_init

from modelscope import snapshot_download

ROOT=Path(__file__).resolve().parents[1]
target=ROOT/'models/Qwen2.5-3B-Instruct'
path=snapshot_download('Qwen/Qwen2.5-3B-Instruct',local_dir=str(target),
    allow_patterns=['*.json','*.safetensors','*.model','*.txt','*.jinja','README.md','LICENSE'],max_workers=4)
files=[]
for p in sorted(target.glob('*.safetensors')):
    h=hashlib.sha256()
    with p.open('rb') as stream:
        for chunk in iter(lambda:stream.read(8*1024*1024),b''):h.update(chunk)
    files.append({'file':p.name,'bytes':p.stat().st_size,'sha256':h.hexdigest()})
assert files and (target/'config.json').exists() and (target/'tokenizer_config.json').exists()
report={'model_id':'Qwen/Qwen2.5-3B-Instruct','provider':'ModelScope official Qwen repository',
        'local_path':str(target),'weights':files,'total_weight_bytes':sum(x['bytes'] for x in files)}
(target/'download_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
print(json.dumps(report,ensure_ascii=False),flush=True)
