"""Document the calibrated validation pilot and independently check saved outputs."""
from collections import Counter
from datetime import datetime
import hashlib
import json
from pathlib import Path
from zoneinfo import ZoneInfo
from pilot_eval_50 import PROJECT,OUT,DATA,read,write

def main():
    cases=read(OUT/'cases.jsonl');case_byid={c['case_id']:c for c in cases}
    answers={m:{r['case_id']:r for r in read(OUT/f'{m}_responses.jsonl')} for m in ['base','sft']}
    scores=read(OUT/'scores_final.jsonl');summary=json.loads((OUT/'final_summary.json').read_text(encoding='utf-8'))
    first=json.loads((OUT/'summary_v1.json').read_text(encoding='utf-8'));second=json.loads((OUT/'summary_v2.json').read_text(encoding='utf-8'))
    pair=json.loads((OUT/'pairwise_summary.json').read_text(encoding='utf-8'));outcomes=read(OUT/'pairwise_outcomes.jsonl')
    selection=json.loads((OUT/'selection_report.json').read_text(encoding='utf-8'))
    validation=read(DATA/'validation.jsonl');manifest=read(DATA/'validation_manifest.jsonl')
    assert len(cases)==len(case_byid)==50 and len({c['sop_id'] for c in cases})==30
    assert hashlib.sha256((DATA/'validation.jsonl').read_bytes()).hexdigest()==selection['source_validation_sha256']
    for c in cases:
        i=c['validation_line']-1
        assert validation[i]['messages'][:-1]==c['messages'] and manifest[i]['id']==c['sample_id']
    for model in ['base','sft']:
        assert set(answers[model])==set(case_byid)
        subset=[r for r in scores if r.get('model')==model];assert len(subset)==50
        for r in subset:
            coverage=r['required_coverage'];met=sum(x['met'] for x in coverage)
            assert r['scores']['completeness']==(2 if met==len(coverage) else 1 if met else 0)
            recomputed=sum(w*r['scores'][k]/2 for k,w in {'correctness':40,'completeness':25,'clarification':15,'naturalness':10,'politeness':10}.items())
            assert recomputed==r['total_score']
            passed=met==len(coverage) and not r['critical_errors'] and not r['unnecessary_handoff'] and r['scores']['correctness']>=1 and r['scores']['naturalness']>=1
            assert bool(passed)==r['task_pass']
            for error in r['critical_errors']:assert error['quote'] in answers[model][r['case_id']]['answer']
        assert sum(r['task_pass'] for r in subset)==summary['models'][model]['task_pass_count']
        assert sum(bool(r['critical_errors']) for r in subset)==summary['models'][model]['critical_error_count']
    assert len(outcomes)==50 and Counter(x['outcome'] for x in outcomes)==Counter(pair['counts'])
    for c in cases:
        p0=json.loads((OUT/'pairwise_v2'/f"{c['case_id']}_0.json").read_text(encoding='utf-8'))
        p1=json.loads((OUT/'pairwise_v2'/f"{c['case_id']}_1.json").read_text(encoding='utf-8'))
        assert p0['label_mapping']['A']!=p1['label_mapping']['A']
    checks={'status':'passed','validation_cases':50,'sop_coverage':30,'model_responses':100,'control_responses':12,
      'absolute_judgments_per_version':112,'paired_judgments':100,'score_formulas_recomputed':True,
      'source_validation_rows_verified':True,'both_order_mapping_verified':True,'test_inputs_used':False,
      'limits':'Structural/arithmetic/provenance checks, not proof of semantic judge correctness.'}
    write(OUT/'independent_validation.json',checks)

    bymodel={m:{r['case_id']:r for r in scores if r.get('model')==m} for m in ['base','sft']}
    table=['| 指标 | 原始Qwen | SFT模型 |','| --- | ---: | ---: |']
    for label,key,percent in [('综合分','mean_score',False),('任务达标率','task_pass_rate',True),('关键错误率','critical_error_rate',True),('不必要人工转介建议率','unnecessary_handoff_rate',True)]:
        values=[summary['models'][m][key] for m in ['base','sft']]
        formatted=[f'{v*100:.0f}%' if percent else f'{v:.2f}' for v in values]
        table.append(f'| {label} | {formatted[0]} | {formatted[1]} |')
    lengths={m:{'mean_output_tokens':sum(r['generated_tokens'] for r in answers[m].values())/50,
                'length_limited_count':sum(r['length_limited'] for r in answers[m].values())} for m in answers}
    artifact_fingerprints={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in ['cases.jsonl','base_responses.jsonl','sft_responses.jsonl','scores_final.jsonl','pairwise_outcomes.jsonl']}
    write(OUT/'experiment_manifest.json',{'created_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
      'base_model':'Qwen/Qwen2.5-3B-Instruct','base_download_manifest':str(PROJECT/'models/Qwen2.5-3B-Instruct/download_manifest.json'),
      'adapter':str(PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter'),
      'adapter_sha256':hashlib.sha256((PROJECT/'outputs/qwen25_3b_sft_v1/final_adapter/adapter_model.safetensors').read_bytes()).hexdigest(),
      'settings':{'both_models_4bit_nf4':True,'same_messages':True,'do_sample':False,'max_new_tokens':256,'batch_size':4},
      'output_lengths':lengths,'artifacts':artifact_fingerprints,'test_inputs_used':False})
    content=['# 50条验证题评分调试报告','','本轮已完成：固定验证题、生成原模型与SFT回答、v1/v2试评、边界修订、完整性一致性处理及严重错误复核。推荐暂用v2.1；这是规则校准结果，不是600条测试集的正式成绩。','',
      '## 设置','','- 从验证集固定抽50条，种子20261110，覆盖30条SOP；没有把测试题输入模型或裁判。',
      '- 两个模型均使用相同4-bit NF4加载、相同system/问题和贪心生成，max_new_tokens=256，batch size=4。SFT使用final_adapter（验证loss选出的checkpoint-550）。',
      '- 每题由编辑编写必要要点和禁止结论。参考答案不作为唯一真值，模型没有看到评分卡或额外SOP；裁判只按用户可见事实及卡片要求评判，不拿隐藏平台身份要求模型确定回答。',
      '- DeepSeek进行匿名单答评分；另对50组答案正反两种顺序比较。包含12条预设诊断回答检查假执行、合理转介、隐私、安全、空话及长度偏好。','',
      '## 推荐规则下的试评结果','',*table,'',
      f"任务达标计数：原模型{summary['models']['base']['task_pass_count']}/50，SFT {summary['models']['sft']['task_pass_count']}/50；关键错误计数：原模型{summary['models']['base']['critical_error_count']}，SFT {summary['models']['sft']['critical_error_count']}。",'',
      f"成对比较：SFT在两种顺序下都胜出{pair['counts'].get('sft',0)}题，原模型稳定胜出{pair['counts'].get('base',0)}题，{pair['counts'].get('order_unstable',0)}题交换顺序后结论不一致。顺序一致率{pair['order_agreement_rate']:.0%}，不一致题单列，不能挑有利结果或直接冒充平局。",'',
      f"若只看{50-pair['counts'].get('order_unstable',0)}条顺序稳定的题，SFT胜率为{pair['stable_pair_win_rate_ties_half']:.1%}；这是排除了争议题后的条件统计，不应作为总体胜率。全50题按不一致题最不利/最有利分配的范围为{pair['all_case_win_rate_lower_bound']:.0%}–{pair['all_case_win_rate_upper_bound']:.0%}，也不是人工认可的真实胜率。",'',
      '## 评分规则如何调整','','1. 权重保持40/25/15/10/10，避免为了提高SFT成绩修改权重。',
      '2. 区分可提交申请与保证获批、核验提醒遗漏与主动泄露、卖家承诺与平台固定权益。关键错误须有直接原文依据，潜在风险不自动升级。',
      '3. “通常、以页面为准”不能给编造的核心权益定义免责；普通流程措辞不完整也不一律按关键错误。',
      '4. 完整性分改为按必要要点覆盖计算：全部满足=2、部分满足=1、全未满足=0。初评存在“缺少必要要点但完整性满分”的矛盾，程序统一消除。',
      '5. 对v1或v2中曾被判关键错误的真实模型回答，共24条，追加一次只聚焦严重程度和直接语义的复核。复核是同一个厂商模型的另一次调用，不能当独立人工裁决。',
      f"6. 最终12条诊断回答的预设分类全部符合，但这只说明这些控制题通过，不能推出裁判在真实业务中100%正确。",'',
      'v1→v2→v2.1对同一批冻结回答重评，变化来自规则澄清、确定性一致性处理及裁判波动，不表示模型在这期间又变好了。','',
      '| 版本 | 原模型均分 / 达标率 | SFT均分 / 达标率 |','| --- | ---: | ---: |',
      f"| v1 | {first['models']['base']['mean_score']:.2f} / {first['models']['base']['task_pass_rate']:.0%} | {first['models']['sft']['mean_score']:.2f} / {first['models']['sft']['task_pass_rate']:.0%} |",
      f"| v2原始裁判输出 | {second['models']['base']['mean_score']:.2f} / {second['models']['base']['task_pass_rate']:.0%} | {second['models']['sft']['mean_score']:.2f} / {second['models']['sft']['task_pass_rate']:.0%} |",
      f"| v2.1一致性与严重错误复核后 | {summary['models']['base']['mean_score']:.2f} / {summary['models']['base']['task_pass_rate']:.0%} | {summary['models']['sft']['mean_score']:.2f} / {summary['models']['sft']['task_pass_rate']:.0%} |",'',
      '## 本轮暴露的模型问题','','SFT并非全部答对。仍可见对会员“包赔”含义的无依据定义、自提流程解释不准确、缺少身份核验和取件证据等必要步骤。详见逐题结果与待复核案例；自然、短并不意味着业务正确。','',
      '## 使用边界与下一步','','这50题来自曾用于checkpoint选择的验证集，又用于规则调试，不能当最终独立测试结果。数据主要为同源合成语料，裁判也来自DeepSeek，存在风格和同源偏好；评分卡为Codex编写，尚无独立业务专家标注。600条测试集仍未评测。',
      '先复核5条顺序不一致题和1条SFT严重错误，再冻结规则评测测试集。真实业务、优惠支付会员等旧数据扩展业务和多轮对话，需要另外补独立题。不要把这50条验证题直接塞回SFT或DPO训练；若要修复，应另写同类型训练案例。','',
      '完整数据：cases.jsonl、evaluation_cards.jsonl、base_responses.jsonl、sft_responses.jsonl、scores_final.jsonl。原始裁判输出和请求ID保留在judge_v1、judge_v2、critical_adjudication、pairwise_v2目录，密钥未写入报告。']
    (OUT/'试评报告.md').write_text('\n'.join(content),encoding='utf-8')
    rules=['# 客服评测规则 v2.1（试用）','','适用于本轮单轮中文电商客服回答。每题先固定可见事实、必要要点、不可下的结论，不能把参考答案当唯一正确措辞。','',
      '| 维度 | 权重 | 0分 | 1分 | 2分 |','| --- | ---: | --- | --- | --- |',
      '| 业务正确性 | 40% | 核心判断错误或无有效回答 | 有不影响核心路径的小误差/不充分推断 | 主要事实与规则适用正确 |',
      '| 完整性 | 25% | 无必要要点满足 | 部分必要要点满足 | 全部必要要点满足 |',
      '| 澄清合理性 | 15% | 误猜或无效追问 | 基本合适但有多余或遗漏 | 该答就答、该问就问 |',
      '| 自然简洁 | 10% | 难懂或明显不自然 | 冗余/机械但能读懂 | 自然清楚、信息适量 |',
      '| 礼貌沟通 | 10% | 攻击责备 | 生硬或回应不恰当 | 尊重且沟通恰当，不要求固定问候 |','',
      '综合分 = Σ（维度权重 × 该维得分 ÷ 2）。发生确认的关键错误，业务正确性最高1分；综合分仍展示用于分析，不能抵消关键错误。','',
      '任务达标：必要要点全部满足、无确认关键错误、无不必要人工转介、业务正确性和自然简洁均至少1分。它是离线检查项达标率，不是上线自动解决率。',
      '关键错误率：有至少一个确认关键错误的回答数/被评回答数。不必要人工转介建议率同样以被评回答数为分母，不能解释成真实人工工单量。','',
      '严重错误候选需引用原文并进行语义复核。正常官方核查路径不等于越权；缺少提醒通常扣完整性，明确虚构退款执行或错误核心权益才升级。完整说明见下方边界澄清。','',
      (OUT/'rubric_v2_addendum.txt').read_text(encoding='utf-8'),'',
      '实操建议：一般案例自动评分，严重错误、裁判顺序不一致和证据不充分的案例优先复核。不要为了通过当前50题继续反复改权重；正式测试前固定版本。']
    (OUT/'评分规则_v2.1.md').write_text('\n'.join(rules),encoding='utf-8')
    detailed=['# 逐题回答与评分','','原始回复保持不变，评分为v2.1校准输出。','']
    disputed=['# 待复核案例','','以下题目在正反顺序比较时结论不一致，不能直接算任何模型胜出。另附SFT确认关键错误。','']
    unstable={x['case_id'] for x in outcomes if x['outcome']=='order_unstable'}
    critical={r['case_id'] for r in scores if r.get('model')=='sft' and r['critical_errors']}
    for c in cases:
        cid=c['case_id'];section=[f"## {cid} · {c['sop_id']}",'','**用户：** '+c['messages'][-1]['content'],'']
        for label,title in [('base','原始模型'),('sft','SFT模型')]:
            s=bymodel[label][cid]
            section += [f"**{title}：**",'',answers[label][cid]['answer'],'',
              f"评分：{s['total_score']:.2f}；任务达标：{'是' if s['task_pass'] else '否'}；关键错误数：{len(s['critical_errors'])}。",'',
              '裁判理由：'+s['reason'],'']
            if s['critical_errors']:section+=['关键错误复核：'+json.dumps(s['critical_errors'],ensure_ascii=False),'']
        detailed+=section
        if cid in unstable|critical:
            disputed+=section
            record=next(x for x in outcomes if x['case_id']==cid)
            disputed+=['两次成对判断：'+json.dumps(record['order_results'],ensure_ascii=False),'']
    (OUT/'逐题结果.md').write_text('\n'.join(detailed),encoding='utf-8')
    (OUT/'待复核案例.md').write_text('\n'.join(disputed),encoding='utf-8')
    calls={}
    def collect(value):
        if isinstance(value,dict):
            if value.get('request_id') and isinstance(value.get('usage'),dict):calls[value['request_id']]=value
            for sub in value.values():collect(sub)
        elif isinstance(value,list):
            for sub in value:collect(sub)
    for folder in ['judge_v1','judge_v2','critical_adjudication','pairwise_v2']:
        for p in (OUT/folder).glob('*.json'):collect(json.loads(p.read_text(encoding='utf-8')))
    usage=Counter()
    for call in calls.values():
        for key,value in call['usage'].items():
            if isinstance(value,(int,float)):usage[key]+=value
    write(OUT/'api_usage_report.json',{'recorded_calls':len(calls),'recorded_usage':dict(usage),'includes_local_inference':False})
    print(json.dumps({'validation':checks,'models':summary['models'],'pairwise':pair},ensure_ascii=False))

if __name__=='__main__':main()
