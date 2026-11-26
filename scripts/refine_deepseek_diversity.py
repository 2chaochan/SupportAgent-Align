"""Replace exact/near lexical duplicate questions with new model-authored situations."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse
import json
from collections import defaultdict

from generate_deepseek_sop import ROOT, SOURCE, PROJECT, WRITER_PROMPT, api_call, load_key, write_json, validate_batch
from profile_sop_diversity import normalize

def replacement(sid, indices, rows, sop, key, round_number):
    path=ROOT/'diversity_replacements'/f'{sid}_diversity_{round_number:02d}.json'
    if path.exists():
        saved=json.loads(path.read_text(encoding='utf-8'))
        if saved['target_indices']==indices: return saved
        raise ValueError('Existing replacements target a different version; inspect before rerun')
    prior=[r['messages'][1]['content'] for r in rows if r['metadata']['sop_id']==sid]
    knowledge={k:sop[k] for k in ['title','scope','official_claims','research_design']}
    instruction=('下面这些问题中出现了重复或高度相似情节。请为该SOP创作完全不同的具体经历，不要改写原句。'
        '已有的问题只用于排除重复，不照抄、不沿用其商品、经历和处理组合。'
        '优先改变用户目标、已经采取的操作、遇到的卡点和手里的证据。客服回复必须跟着新情节变化。'
        '不额外杜撰平台规则，不强制提平台，不用奇怪的测试性问题。')
    items=[]; infos=[]
    for start in range(0,len(indices),20):
        count=min(20,len(indices)-start)
        prompt=instruction+'\n'+json.dumps({'SOP':knowledge,'avoid_existing_queries':prior+[x['user_query'] for x in items], 'requested_count':count},ensure_ascii=False)
        parsed,info=api_call(key,'deepseek-flash',[{'role':'system','content':WRITER_PROMPT},{'role':'user','content':prompt}])
        generated=parsed.get('items',[])
        if len(generated)>count:generated=generated[:count]
        if len(generated)<count:
            extra,extra_info=api_call(key,'deepseek-flash',[{'role':'system','content':WRITER_PROMPT},{'role':'user','content':prompt+'\n补足'+str(count-len(generated))+'条新情节。已有本次结果：'+json.dumps(generated,ensure_ascii=False)}])
            generated+=extra.get('items',[])[:count-len(generated)];infos.append(extra_info)
        validate_batch(generated,count);items.extend(generated);infos.append(info)
    saved={'sop_id':sid,'target_indices':indices,'items':items,'api':infos[0], 'all_api_calls':infos}
    write_json(path,saved)
    return saved

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--round',type=int,default=0)
    parser.add_argument('--exact-only',action='store_true')
    parser.add_argument('--threshold',type=float,default=.85)
    args=parser.parse_args()
    target=ROOT/'synthetic_sft_review.jsonl'
    rows=[json.loads(x) for x in target.read_text(encoding='utf-8').splitlines()]
    report=json.loads((ROOT/'diversity_report.json').read_text(encoding='utf-8'))
    selected=set();seen_q={};seen_a={}
    flagged=set()
    for p in (ROOT/'model_review_batches').glob('*.json'):
        for review in json.loads(p.read_text(encoding='utf-8'))['reviews']:
            if review['status']=='needs_review':flagged.add((p.name,review['index']))
    for i,r in enumerate(rows):
        if (r['metadata']['generation_batch'],r['metadata']['generation_index']) in flagged:selected.add(i)
        for seen,text in [(seen_q,r['messages'][1]['content']),(seen_a,r['messages'][2]['content'])]:
            norm=normalize(text)
            if norm in seen:selected.add(i)
            else:seen[norm]=i
    for side in ([] if args.exact_only else ['questions','answers']):
        for pair in report[side]['high_similarity_pairs']:
            if pair['similarity']>=args.threshold:
                a,b=pair['left_line']-1,pair['right_line']-1
                if a not in selected and b not in selected:selected.add(b)
    groups=defaultdict(list)
    for i in sorted(selected):groups[rows[i]['metadata']['sop_id']].append(i)
    sops={s['sop_id']:s for s in [json.loads(x) for x in SOURCE.read_text(encoding='utf-8-sig').splitlines() if x.strip()]}
    key=load_key(PROJECT.parent/'deepseek-api.txt');saved_jobs=[]
    with ThreadPoolExecutor(max_workers=6) as pool:
        futures={pool.submit(replacement,sid,indices,rows,sops[sid],key,args.round):sid for sid,indices in groups.items()}
        for f in as_completed(futures):
            saved=f.result();saved_jobs.append(saved)
            print(json.dumps({'replacement_sop':saved['sop_id'],'count':len(saved['items'])}),flush=True)
    for saved in saved_jobs:
        batch=f"{saved['sop_id']}_diversity_{args.round:02d}.json"
        for j,(i,item) in enumerate(zip(saved['target_indices'],saved['items'])):
            row=rows[i];meta=row['metadata']
            row['messages'][1]['content']=item['user_query'].strip()
            row['messages'][2]['content']=item['agent_response'].strip()
            meta.update(original_generation_batch=meta['generation_batch'],original_generation_index=meta['generation_index'],
                        generation_batch=batch,generation_index=j,api_request_id=saved['api']['request_id'],
                        business_branch=item['business_branch'],distinctive_facts=item.get('distinctive_facts',[]),
                        emotion=item['emotion'],response_strategy=item['response_strategy'],diversity_replaced=True)
    target.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')
    write_json(ROOT/f'diversity_replacement_report_round_{args.round:02d}.json',{'replaced_records':len(selected),'counts_by_sop':{k:len(v) for k,v in groups.items()},
                'method':'New model-authored situations for normalized duplicate or high lexical similarity pairs; not product substitution.',
                'lexical_threshold':args.threshold,'full_semantic_uniqueness_proven':False})
    if args.round==0:
        write_json(ROOT/'diversity_replacement_report.json',json.loads((ROOT/f'diversity_replacement_report_round_{args.round:02d}.json').read_text(encoding='utf-8')))

if __name__=='__main__':main()
