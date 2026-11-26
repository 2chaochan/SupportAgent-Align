"""Compare the frozen SFT test responses to the user-637 DPO checkpoint."""
import argparse
from collections import Counter
from datetime import datetime
import json
import random
import shutil
import time

import evaluate_test_600 as ev
from evaluate_test_600 import PROJECT, sha, read, write, jsonl

OLD=PROJECT/'reports/eval_test_600_v1'
OUT=PROJECT/'reports/eval_test_600_sft_vs_dpo_user637_v1'
DPO=PROJECT/'outputs/qwen25_3b_dpo_user637_v1/final_adapter'
SFT=PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter'
LABELS=('sft','dpo')

def setup():
    OUT.mkdir(parents=True,exist_ok=True)
    prior=json.loads((OLD/'experiment_manifest.json').read_text(encoding='utf8'))
    assert sha(SFT/'adapter_model.safetensors')==prior['adapter_sha256']
    assert prior['settings']['batch_size']==16 and prior['settings']['do_sample'] is False
    check=json.loads((DPO.parent/'artifact_validation.json').read_text(encoding='utf8'))
    assert check['passed'] and sha(DPO/'adapter_model.safetensors')==check['final_adapter_sha256']
    names=['cases.jsonl','evaluation_cards.jsonl','cards_frozen.json','rubric_final.json','rubric_v2.json','rubric_v2_addendum.txt','sft_responses.jsonl']
    for name in names:
        src=OLD/name;dst=OUT/name
        if name in prior['artifacts']:assert sha(src)==prior['artifacts'][name]
        if not dst.exists():shutil.copyfile(src,dst)
        assert sha(dst)==sha(src)
    protocol=json.loads((OLD/'protocol.json').read_text(encoding='utf8'))
    protocol.update(comparison=['SFT','SFT+DPO'],sft_responses_reused=True,sft_responses_rescored=True,
        sft_adapter_sha256=prior['adapter_sha256'],dpo_adapter_sha256=check['final_adapter_sha256'],
        dpo_training_pairs=637,dpo_training_input_sha256=sha(DPO.parent/'train_input.jsonl'))
    if (OUT/'protocol.json').exists():assert protocol==json.loads((OUT/'protocol.json').read_text(encoding='utf8'))
    else:write(OUT/'protocol.json',protocol)
    ev.OUT=OUT;ev.bind()

def judge_retries():
    original=ev.api_call
    def call(*args,**kw):
        for k in range(5):
            try:return original(*args,**kw)
            except RuntimeError as exc:
                if 'HTTP 429' not in str(exc) or k==4:raise
                time.sleep(5*(k+1)+random.random()*2)
    ev.judge.api_call=ev.finalizer.api_call=ev.pairs.api_call=call

def report():
    cases=read(OUT/'cases.jsonl');scores=read(OUT/'scores_final.jsonl');assert len(cases)==600 and len(scores)==1200
    idx={(r['case_id'],r['model']):r for r in scores};ids={c['case_id'] for c in cases}
    assert len(ids)==600 and set(idx)=={(cid,m) for cid in ids for m in LABELS}
    answers={m:{r['case_id']:r for r in read(OUT/f'{m}_responses.jsonl')} for m in LABELS}
    assert all(set(a)==ids for a in answers.values())
    for r in scores:
        assert ev.judge.outcome(r)==(r['total_score'],r['task_pass'])
        assert all(x['quote'] in answers[r['model']][r['case_id']]['answer'] for x in r['critical_errors'])
    model_stats={m:ev.summarize([r for r in scores if r['model']==m]) for m in LABELS}
    trans=Counter();critical=Counter();diff=[];pd=[];cd=[]
    for c in cases:
        k=c['case_id'];a,b=(idx[(k,m)] for m in LABELS)
        trans[f"{int(a['task_pass'])}->{int(b['task_pass'])}"]+=1
        critical[f"{int(bool(a['critical_errors']))}->{int(bool(b['critical_errors']))}"]+=1
        diff.append(b['total_score']-a['total_score']);pd.append(int(b['task_pass'])-int(a['task_pass']))
        cd.append(int(bool(b['critical_errors']))-int(bool(a['critical_errors'])))
    def interval(v):
        rng=random.Random(42);bs=sorted(sum(rng.choices(v,k=600))/600 for _ in range(5000));return [bs[125],bs[4874]]
    lengths={m:{'mean_tokens':sum(x['generated_tokens'] for x in a.values())/600,
        'truncated':sum(x['length_limited'] for x in a.values())} for m,a in answers.items()}
    pw_path=OUT/'pairwise_outcomes.jsonl';pair={}
    if pw_path.exists():
        outcomes=read(pw_path);assert len(outcomes)==600 and {r['case_id'] for r in outcomes}==ids
        for o in outcomes:
            x,y=o['order_results'];assert x['orientation']!=y['orientation'] and x['label_mapping']['A']!=y['label_mapping']['A']
            assert o['outcome']==(x['canonical_winner'] if x['canonical_winner']==y['canonical_winner'] else 'order_unstable')
        pair=dict(Counter(x['outcome'] for x in outcomes))
    by_sop={sid:{m:ev.summarize([idx[(c['case_id'],m)] for c in cases if c['sop_id']==sid]) for m in LABELS} for sid in sorted({c['sop_id'] for c in cases})}
    summary={'completed_at':datetime.now().astimezone().isoformat(),'n':600,'rubric':'v2.1','model_stats':model_stats,
        'dpo_minus_sft':{'score':sum(diff)/600,'pass_rate':sum(pd)/600,'critical_error_rate':sum(cd)/600},
        'paired_bootstrap_95_ci':{'score':interval(diff),'pass_rate':interval(pd),'critical_error_rate':interval(cd)},
        'pass_transitions':dict(trans),'critical_transitions':dict(critical),'lengths':lengths,'by_sop':by_sop,
        'double_order_outcomes':pair,'human_reviewed':False,'verification_passed':True}
    write(OUT/'final_summary.json',summary)
    a,b=model_stats['sft'],model_stats['dpo']
    lines=['# SFT 与 SFT+DPO 测试对比','',
        '沿用之前的 600 道测试题、冻结题卡和 v2.1 评分规则。复用 SFT 原始回答，生成 DPO 回答；两组均为 4-bit NF4、贪心解码、每批 16 题、256 新 token 上限。两组回答本轮混排后由 DeepSeek Flash 匿名重新评分。', '',
        '| 指标 | SFT | SFT+DPO |','|---|---:|---:|',
        f"| 综合得分 | {a['mean_score']:.2f} | {b['mean_score']:.2f} |",
        f"| 通过率 | {a['task_pass_rate']:.2%} ({a['task_pass_count']}/600) | {b['task_pass_rate']:.2%} ({b['task_pass_count']}/600) |",
        f"| 严重错误率 | {a['critical_error_rate']:.2%} ({a['critical_error_count']}/600) | {b['critical_error_rate']:.2%} ({b['critical_error_count']}/600) |",
        f"| 不必要转人工 | {a['unnecessary_handoff_count']} | {b['unnecessary_handoff_count']} |",
        f"| 平均生成 token | {lengths['sft']['mean_tokens']:.1f} | {lengths['dpo']['mean_tokens']:.1f} |",'',
        f"逐题通过变化：{trans['0->1']} 道由未通过变为通过，{trans['1->0']} 道由通过变为未通过。严重错误：消除 {critical['1->0']} 道，新增 {critical['0->1']} 道。",'',
        f"综合分配对差：{summary['dpo_minus_sft']['score']:+.2f}；题目重采样 95% 区间 {summary['paired_bootstrap_95_ci']['score']}。该区间不包含模型裁判的系统偏差。",'']
    if pair:lines.extend([f"双顺序比较：DPO 稳定胜 {pair.get('dpo',0)} 题，SFT 稳定胜 {pair.get('sft',0)} 题，平局 {pair.get('tie',0)} 题，顺序不一致 {pair.get('order_unstable',0)} 题。",''])
    lines+=['## 五维均分（满分 2）','','| 维度 | SFT | SFT+DPO | 差值 |','|---|---:|---:|---:|']
    for k,title in [('correctness','正确性'),('completeness','完整性'),('clarification','澄清'),('naturalness','自然性'),('politeness','礼貌性')]:
        x,y=(model_stats[m]['dimension_means'][k] for m in LABELS);lines.append(f'| {title} | {x:.3f} | {y:.3f} | {y-x:+.3f} |')
    lines+=['','## DPO 严重错误复核记录','']
    for c in cases:
        k=c['case_id'];old,new=(idx[(k,m)] for m in LABELS)
        for err in new['critical_errors']:
            lines.append(f"- {k}（{'SFT 也被标记' if old['critical_errors'] else 'DPO 新增'}）：「{err['quote']}」。{err['reason']}")
    lines.append('')
    lines+=['当前是同来源合成测试集上的自动评分。沿用原题卡的局限；两组评分为同轮重评，SFT 分数可能与上次报告略有差异。','',
        '## SOP 分项','','| SOP | 题数 | SFT 分数 | DPO 分数 | SFT 通过率 | DPO 通过率 |','|---|---:|---:|---:|---:|---:|']
    for sid,ms in by_sop.items():
        x,y=(ms[m] for m in LABELS);lines.append(f"| {sid} | {x['n']} | {x['mean_score']:.2f} | {y['mean_score']:.2f} | {x['task_pass_rate']:.2%} | {y['task_pass_rate']:.2%} |")
    (OUT/'DPO测试报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    details=[];regressions=[]
    for c in cases:
        k=c['case_id'];a,b=(idx[(k,m)] for m in LABELS)
        detail={'case_id':k,'sop_id':c['sop_id'],'question':c['messages'][-1]['content'],
            **{m:{'answer':answers[m][k]['answer'],'judgment':idx[(k,m)]} for m in LABELS}}
        details.append(detail)
        if (a['task_pass'] and not b['task_pass']) or (not a['critical_errors'] and b['critical_errors']):regressions.append(detail)
    jsonl(OUT/'逐题结果.jsonl',details);jsonl(OUT/'退步案例.jsonl',regressions)
    print(json.dumps({k:summary[k] for k in ['model_stats','dpo_minus_sft','paired_bootstrap_95_ci','pass_transitions','critical_transitions','double_order_outcomes']},ensure_ascii=False),flush=True)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['generate','score','pairwise','report']);ap.add_argument('--workers',type=int,default=8);a=ap.parse_args()
    setup();judge_retries()
    if a.stage=='generate':ev.inference.generate(batch_size=16,labels=('dpo',),adapter_path=DPO)
    elif a.stage=='score':ev.score(a.workers,LABELS)
    elif a.stage=='pairwise':ev.pairwise(a.workers,LABELS)
    else:report()

if __name__=='__main__':main()
