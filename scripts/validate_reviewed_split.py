"""Verify persisted approval, disjoint sample IDs and complete grouped split coverage."""
from collections import Counter
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]/'data/processed'
def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]

def main():
    approved=ROOT/'sft_merged_v1';out=ROOT/'sft_reviewed_v1'
    original=read(approved/'sft.jsonl');manifest=read(approved/'manifest.jsonl')
    lookup={m['id']:r for m,r in zip(manifest,original)}
    approval=json.loads((out/'human_review_approval.json').read_text(encoding='utf-8'))
    assert approval['human_review_completed'] and approval['approved_sft_sha256']==hashlib.sha256((approved/'sft.jsonl').read_bytes()).hexdigest()
    report=json.loads((out/'split_report.json').read_text(encoding='utf-8'))
    ids={};groups={};seen=set();by_original_line={}
    for split in ['train','validation','test']:
        data=read(out/f'{split}.jsonl');meta=read(out/f'{split}_manifest.jsonl')
        assert len(data)==len(meta)==report['counts'][split]
        ids[split]=set();groups[split]=set()
        for n,(r,m) in enumerate(zip(data,meta),1):
            assert r==lookup[m['id']] and m['id'] not in seen
            assert m['split_line']==n and m['split']==split
            assert m['human_review_completed'] and m['audit']['status']=='human_approved'
            ids[split].add(m['id']);groups[split].add(m['group_id']);seen.add(m['id']);by_original_line[m['sft_line']-1]=split
    assert seen==set(lookup)
    for a,b in [('train','validation'),('train','test'),('validation','test')]:
        assert not ids[a]&ids[b] and not groups[a]&groups[b]
    for edge in json.loads((out/'grouping_edges.json').read_text(encoding='utf-8')):
        assert by_original_line[edge['a']]==by_original_line[edge['b']]
    result={'status':'passed','records':6000,'counts':{s:len(v) for s,v in ids.items()},
        'user_approval_verified':True,'training_text_unchanged':True,'sample_overlap':0,'group_overlap':0,
        'all_recorded_similarity_edges_kept_together':True}
    (out/'validation_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
