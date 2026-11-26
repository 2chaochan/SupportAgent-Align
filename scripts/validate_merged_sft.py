"""Independent validation of training format and one-to-one source provenance."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re

ROOT=Path(__file__).resolve().parents[1]/'data/processed/sft_merged_v1'

def read(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]

def main():
    train=read(ROOT/'sft.jsonl');manifest=read(ROOT/'manifest.jsonl');rich=read(ROOT/'sft_with_metadata.jsonl')
    assert len(train)==len(manifest)==len(rich)==6000
    sources={};ids=set();systems=set()
    for i,(row,meta,full) in enumerate(zip(train,manifest,rich),1):
        assert set(row)=={'messages'},i
        messages=row['messages']
        assert [m['role'] for m in messages]==['system','user','assistant'],i
        assert all(set(m)=={'role','content'} and isinstance(m['content'],str) and m['content'].strip() for m in messages),i
        assert meta['sft_line']==i and meta['id']==full['id'] and messages==full['messages'],i
        expected='SFT-'+hashlib.sha256(json.dumps(messages,ensure_ascii=False,sort_keys=True).encode()).hexdigest()[:20]
        assert meta['id']==expected and expected not in ids,i
        ids.add(expected);systems.add(messages[0]['content'])
        source=Path(meta['source_file'])
        if source not in sources:sources[source]=read(source)
        original=sources[source][meta['source_line']-1]
        assert original['metadata']['source_id']==meta['metadata']['source_id'],i
        if 'original_messages' in meta:assert meta['original_messages']==original['messages'],i
        else:assert original['messages'][1:]==messages[1:],i
        assert not re.search(r'sk-[A-Za-z0-9_-]{12,}|(?<!\d)1[3-9]\d{9}(?!\d)','\n'.join(m['content'] for m in messages)),i
    assert len(systems)==1
    approval_path=ROOT/'human_review_approval.json'
    approved=False
    if approval_path.exists():
        approval=json.loads(approval_path.read_text(encoding='utf-8'))
        approved=approval['approved_sft_sha256']==hashlib.sha256((ROOT/'sft.jsonl').read_bytes()).hexdigest()
        assert approved and all(m['human_review_completed'] and m['audit']['status']=='human_approved' for m in manifest)
    report={'status':'passed','records':6000,'unique_ids':len(ids),'system_prompts':len(systems),
            'source_line_linkage_verified':6000,'counts_by_source':dict(Counter(m['source_group'] for m in manifest)),
            'checks':['JSONL messages-only schema','role order and nonempty text','same system prompt','unique content-based IDs',
                      'rich/training/manifest alignment','source file and original line linkage','original messages trace','phone/key pattern scan'],
            'semantic_correctness_proven':False,'human_review_completed':approved}
    (ROOT/'independent_validation.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False))

if __name__=='__main__':main()
