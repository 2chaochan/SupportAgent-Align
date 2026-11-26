"""Judge all 50 answer pairs in both orders and report order stability."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
import random

from generate_deepseek_sop import PROJECT,api_call,load_key
from pilot_eval_50 import OUT,read,write,jsonl
from pilot_eval_cards import CARDS
from calibrate_eval_rubric import BASE_RULES

def pair_job(case,orientation,rules,key,answers):
    cid=case['case_id'];path=OUT/'pairwise_v2'/f'{cid}_{orientation}.json'
    if path.exists():return json.loads(path.read_text(encoding='utf-8'))
    # Randomize the initial orientation per case; then explicitly reverse it.
    forward=random.Random(cid).choice([True,False]);base_first=forward if orientation==0 else not forward
    labels=list(answers) if base_first else list(reversed(answers))
    data={'question':case['messages'][-1]['content'],'card':CARDS[cid],
          'answer_A':answers[labels[0]][cid]['answer'],'answer_B':answers[labels[1]][cid]['answer']}
    for attempt in range(3):
        parsed,info=api_call(key,'deepseek-flash',[{'role':'system','content':rules},
            {'role':'user','content':json.dumps(data,ensure_ascii=False)}],max_tokens=2500,temperature=.1)
        if parsed.get('winner') not in ['A','B','tie'] or not parsed.get('reason'):continue
        canonical='tie' if parsed['winner']=='tie' else labels[0 if parsed['winner']=='A' else 1]
        saved={'case_id':cid,'orientation':orientation,'label_mapping':{'A':labels[0],'B':labels[1]},
               'judgment':parsed,'canonical_winner':canonical,'api':info}
        write(path,saved);return saved
    raise ValueError('Invalid pairwise judgment')

def main():
    cases=read(OUT/'cases.jsonl');answers={label:{r['case_id']:r for r in read(OUT/f'{label}_responses.jsonl')} for label in ['base','sft']}
    common=BASE_RULES.split('输出 {"judgments"')[0]
    rules=common+'\n'+(OUT/'rubric_v2_addendum.txt').read_text(encoding='utf-8')+'''
现在只比较同一道题的两个匿名回答，忽略前文单条评分的输出要求。优先比较关键事实和风险、核心诉求是否完成，再看自然简洁礼貌。不要只因长度、列表或答案位置偏好某一方；实际质量相当可以tie。
输出JSON对象 {"winner":"A/B/tie","reason":"简要依据，引用实际差异"}，不输出模型身份推测或其他结构。'''
    key=load_key(PROJECT.parent/'deepseek-api.txt');results=[]
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures=[pool.submit(pair_job,c,o,rules,key,answers) for c in cases for o in [0,1]]
        for future in as_completed(futures):
            results.append(future.result())
            if len(results)%10==0:print(json.dumps({'paired_judgments':len(results),'target':100}),flush=True)
    bycase={c['case_id']:[] for c in cases}
    for r in results:bycase[r['case_id']].append(r)
    outcomes=[]
    for cid,judgments in sorted(bycase.items()):
        assert len(judgments)==2
        winners={r['canonical_winner'] for r in judgments}
        outcome=next(iter(winners)) if len(winners)==1 else 'order_unstable'
        outcomes.append({'case_id':cid,'outcome':outcome,'order_results':[{k:r[k] for k in ['orientation','canonical_winner','judgment']} for r in judgments]})
    counts=Counter(r['outcome'] for r in outcomes)
    stable=[r for r in outcomes if r['outcome']!='order_unstable']
    values=[1.0 if r['outcome']=='sft' else .5 if r['outcome']=='tie' else 0.0 for r in stable]
    rng=random.Random(42);boot=sorted(sum(rng.choices(values,k=len(values)))/len(values) for _ in range(5000)) if values else []
    summary={'questions':50,'judgments':100,'counts':dict(counts),'order_agreement_rate':len(stable)/50,
        'stable_pair_win_rate_ties_half':sum(values)/len(values) if values else None,
        'stable_pair_bootstrap_95_ci':[boot[125],boot[4874]] if boot else None,
        'all_case_win_rate_lower_bound':(counts['sft']+.5*counts['tie'])/50,
        'all_case_win_rate_upper_bound':(counts['sft']+.5*counts['tie']+counts['order_unstable'])/50,
        'unstable_cases_not_silently_counted_as_ties':True,'human_judge_present':False,
        'note':'Same-vendor model judge; validation calibration only; bootstrap CI does not cover judge systematic bias.'}
    jsonl(OUT/'pairwise_outcomes.jsonl',outcomes);write(OUT/'pairwise_summary.json',summary)
    print(json.dumps(summary,ensure_ascii=False),flush=True)

if __name__=='__main__':main()
