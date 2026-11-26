"""Independent integrity check of all exported local candidates and source splits."""
from collections import Counter
import hashlib
import json
from pathlib import Path

PROJECT=Path(__file__).resolve().parents[1]
OUT=PROJECT/'data/processed/dpo_candidates_local_v1'
DATA=PROJECT/'data/processed/sft_reviewed_v1'
def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    manifest=json.loads((OUT/'run_manifest.json').read_text(encoding='utf-8'));config=manifest['config'];allids=set();reports={}
    adapter=PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter/adapter_model.safetensors'
    assert sha(adapter)==config['adapter_sha256']
    for split,count in [('train',4800),('validation',600),('test',600)]:
        assert sha(DATA/f'{split}.jsonl')==config['sources'][split]['sha256']
        assert sha(DATA/f'{split}_manifest.jsonl')==config['sources'][split]['metadata_sha256']
        examples=read(DATA/f'{split}.jsonl');metadata=read(DATA/f'{split}_manifest.jsonl')
        rows=read(OUT/f'{split}_candidates.jsonl');flat=read(OUT/f'{split}_candidates_flat.jsonl')
        assert len(rows)==count and len(flat)==count*3
        flatlookup={r['candidate_id']:r for r in flat};assert len(flatlookup)==count*3
        duplicate=Counter();lengths=0;empty=0
        for i,(row,example,meta) in enumerate(zip(rows,examples,metadata),1):
            assert row['split_line']==i and row['split']==split and row['sample_id']==meta['id']
            assert row['sample_id'] not in allids;allids.add(row['sample_id'])
            assert row['prompt']==example['messages'][:-1] and row['prompt'][-1]['role']=='user'
            assert row['group_id']==meta['group_id'] and row['source_group']==meta['source_group']
            assert row['eligible_for_dpo_training']==(split=='train')
            assert row['preference_status']=='unranked_local_candidates'
            assert len(row['candidates'])==3
            n=len({''.join(r['answer'].split()) for r in row['candidates']});duplicate[n]+=1
            assert row['distinct_answer_count']==n and row['needs_duplicate_review']==(n<3)
            for index,candidate in enumerate(row['candidates']):
                assert candidate==flatlookup[candidate['candidate_id']]
                assert candidate['candidate_index']==index and candidate['sample_id']==row['sample_id']
                assert candidate['candidate_id']==f"{row['sample_id']}-C{index}"
                assert candidate['policy']==config['policies'][index]
                assert candidate['eligible_for_dpo_training']==(split=='train')
                assert 1<=candidate['generated_tokens']<=config['max_new_tokens']
                assert candidate['empty_answer']==(not bool(candidate['answer']))
                if candidate['length_limited']:assert candidate['generated_tokens']==config['max_new_tokens']
                lengths+=candidate['length_limited'];empty+=candidate['empty_answer']
            assert row['needs_length_review']==any(c['length_limited'] for c in row['candidates'])
        reports[split]={'questions':count,'candidates':count*3,'distinct_answers_per_question':dict(duplicate),
            'empty_answers':empty,'length_limited':lengths,'output_sha256':sha(OUT/f'{split}_candidates.jsonl')}
    assert len(allids)==6000
    result={'passed':True,'questions':6000,'candidates':18000,'source_alignment':True,'split_flags_checked':True,
        'policies_and_ids_checked':True,'model_and_source_hashes_checked':True,'reports':reports,
        'semantic_quality_verified':False,'preference_labels_created':False}
    (OUT/'integrity_validation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    preview=['# 本地模型多候选预览','', '候选尚未排序，不代表chosen/rejected。','']
    for split in ['train','validation','test']:
        preview +=[f'## {split}','']
        for row in read(OUT/f'{split}_candidates.jsonl')[:5]:
            preview +=[f'### {row["sample_id"]}', '',row['prompt'][-1]['content'],'']
            for candidate in row['candidates']:
                preview +=[f'**{candidate["policy"]["name"]}**', '',candidate['answer'],'']
    (OUT/'候选预览.md').write_text('\n'.join(preview),encoding='utf-8')
    print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
