"""Check exported preference schema, provenance, and held-out separation."""
import argparse
import json
from collections import Counter
from statistics import median

from build_sop_dpo_pairs import INPUT, OUT, SPLIT, SOURCE, norm, normalize_basis, read, sha, sig, write_json

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--partial',action='store_true');args=ap.parse_args()
    dest=OUT/'partial' if args.partial else OUT
    rows=read(dest/'train.jsonl');meta=read(dest/'manifest.jsonl')
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    report=json.loads((dest/'report.json').read_text(encoding='utf-8'))
    evidence=json.loads((OUT/'sop_evidence.json').read_text(encoding='utf-8'))
    assert protocol['label_model']==protocol['judge']=='deepseek-flash'
    pool={p['sample_id']:p for p in read(INPUT/'train_candidates.jsonl')}
    logged={}
    stage_names={'review':'reviews','reverse_review':'reverse_reviews','quality_gate':'quality_gate'}
    for stage in stage_names.values():
        logged[stage]=set()
        for f in (OUT/stage).glob('*.json'):
            saved=json.loads(f.read_text(encoding='utf-8'))
            if saved['api']['model']!='deepseek-flash':continue
            for item in saved['items']:
                sop=evidence[pool[item['id']]['sop_id']]
                logged[stage].add(sig({**item,'basis':normalize_basis(item.get('basis'),sop)}))
    audit_hashes=set()
    for f in (OUT/'claim_audit').glob('*.json'):
        saved=json.loads(f.read_text(encoding='utf-8'))
        if saved['api']['model']=='deepseek-flash':audit_hashes.update(sig(x) for x in saved['items'])
    assert sha(INPUT/'train_candidates.jsonl')==protocol['source_sha256'] and sha(SOURCE)==protocol['sop_sha256']
    assert len(rows)==len(meta)==report['rows'] and (0<len(rows)<1000 if args.partial else 1000<=len(rows)<=1200)
    assert sha(dest/'train.jsonl')==report['train_sha256']
    assert report['complete']==(not args.partial)
    held=[p for s in ['validation','test'] for p in read(SPLIT/f'{s}_manifest.jsonl')]
    held_ids={p['id'] for p in held};held_groups={p['group_id'] for p in held}
    held_prompts={norm(p['messages'][-2]['content']) for s in ['validation','test'] for p in read(SPLIT/f'{s}.jsonl')}
    assert not held_ids.intersection(p['id'] for p in meta)
    assert not held_groups.intersection(p['group_id'] for p in meta)
    assert not held_prompts.intersection(norm(p['prompt'][-1]['content']) for p in meta)
    assert len({p['id'] for p in meta})==len(rows)==len({norm(p['prompt'][-1]['content']) for p in meta})
    assert max(Counter(p['group_id'] for p in meta).values())<=2
    chosen_lengths=[];rejected_lengths=[];edits=0
    for row,p in zip(rows,meta):
        assert set(row)=={'prompt','chosen','rejected'} and row['prompt']==p['prompt']
        src=pool[p['id']];assert src['split']==p['split']=='train' and src['eligible_for_dpo_training']
        assert src['prompt']==p['prompt'] and src['group_id']==p['group_id'] and src['sop_id']==p['sop_id']
        assert row['prompt'][-1]['role']=='user' and all(x['role'] in ['system','user','assistant'] for x in row['prompt'])
        label=p['label'];chosen=p['chosen'];rejected=p['rejected']
        assert src['candidates'][label['rejected_index']]['answer']==rejected
        assert src['candidates'][label['rejected_index']]['candidate_id']==p['rejected_candidate_id']
        assert src['candidates'][label['chosen_index']]['candidate_id']==p['chosen_base_candidate_id']
        assert label['chosen_index']!=label['rejected_index'] and norm(chosen)!=norm(rejected)
        if label['action']=='select':assert src['candidates'][label['chosen_index']]['answer']==chosen
        else:
            assert label['action']=='revise' and label['revision'].strip()==chosen;edits+=1
        for k in ['chosen','rejected']:assert row[k]==[{'role':'assistant','content':p[k]}]
        assert label['quote'] in rejected and label['quote'].strip()
        assert label['basis'] and all(k in evidence[p['sop_id']]['rules'] for k in label['basis'])
        assert 'review' in p and 'quality_gate' in p
        assert p['claim_audit']['decision']=='keep' and sig(p['claim_audit']) in audit_hashes
        if label['action']=='revise' or int(sig(p['id'])[-8:],16)%4==0:assert 'reverse_review' in p
        for stage in stage_names:
            if stage not in p:continue
            r=p[stage];assert r['winner']==r['chosen_position'] and r['loser_quote'] in rejected and r['loser_quote'].strip()
            assert r['basis'] and all(k in evidence[p['sop_id']]['rules'] for k in r['basis'])
            assert sig({k:v for k,v in r.items() if k!='chosen_position'}) in logged[stage_names[stage]]
        if 'reverse_review' in p:assert p['review']['chosen_position']!=p['reverse_review']['chosen_position']
        chosen_lengths.append(len(chosen));rejected_lengths.append(len(rejected))
    assert edits==report['chosen_revised']
    result={'passed':True,'rows':len(rows),'train_prompt_alignment':True,'heldout_id_group_or_normalized_question_overlap':0,
        'all_rejected_original_local':True,'chosen_local':len(rows)-edits,'chosen_revised':edits,
        'all_basis_ids_and_quotes_verified':True,'required_blind_review_agreement_verified':True,'review_model_verified':'deepseek-flash',
        'chosen_median_chars':median(chosen_lengths),'rejected_median_chars':median(rejected_lengths),
        'chosen_longer_count':sum(a>b for a,b in zip(chosen_lengths,rejected_lengths)),
        'human_expert_validation':False,'train_sha256':sha(dest/'train.jsonl')}
    write_json(dest/'integrity_validation.json',result);print(json.dumps(result,ensure_ascii=False))

if __name__=='__main__':main()
