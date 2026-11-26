"""Validate and document the final initial candidate pool, never mark as selected SFT."""
from collections import Counter
from datetime import datetime
import hashlib
import json
import re
from zoneinfo import ZoneInfo

from generate_deepseek_sop import ROOT, SOURCE, write_json

def main():
    path=ROOT/'synthetic_sft_review.jsonl'
    rows=[json.loads(x) for x in path.read_text(encoding='utf-8').splitlines()]
    counts=Counter(r['metadata']['sop_id'] for r in rows)
    errors=[]
    if len(rows)!=3000 or len(counts)!=30 or set(counts.values())!={100}: errors.append('coverage')
    for i,row in enumerate(rows,1):
        if set(row)!={'messages','metadata','audit'}:errors.append(f'{i}:top-level fields')
        if [m['role'] for m in row['messages']]!=['system','user','assistant']:errors.append(f'{i}:roles')
        if not row['metadata']['synthetic_data'] or row['metadata']['real_customer_dialogue_extracted']: errors.append(f'{i}:provenance')
        if row['audit']['status']!='review' or 'model_second_pass' not in row['metadata']: errors.append(f'{i}:review metadata')
        for m in row['messages']:
            if not m['content'].strip():errors.append(f'{i}:empty')
            if re.search(r'(?<!\d)1[3-9]\d{9}(?!\d)|(?<!\d)\d{17}[\dXx](?!\d)|sk-[A-Za-z0-9_-]{12,}',m['content']): errors.append(f'{i}:identifier')
    if errors:raise ValueError(errors[:20])
    diversity=json.loads((ROOT/'diversity_report.json').read_text(encoding='utf-8'))
    affected=set();replacement_events=0;rounds=[]
    for p in sorted(ROOT.glob('diversity_replacement_report_round_*.json')):
        rounds.append(json.loads(p.read_text(encoding='utf-8')))
    for p in (ROOT/'diversity_replacements').glob('*.json'):
        saved=json.loads(p.read_text(encoding='utf-8'))
        affected.update(saved['target_indices']);replacement_events+=len(saved['target_indices'])
    write_json(ROOT/'diversity_replacement_report.json',{'unique_records_replaced':len(affected),
        'replacement_events':replacement_events,'rounds':rounds,'full_semantic_uniqueness_proven':False})
    old_path=ROOT.parent/'ecommerce_sop_v2/diversity_report.json'
    old=json.loads(old_path.read_text(encoding='utf-8'))
    calls={}
    def collect(value):
        if isinstance(value,dict):
            if value.get('request_id') and isinstance(value.get('usage'),dict): calls[value['request_id']]=value
            for sub in value.values():collect(sub)
        elif isinstance(value,list):
            for sub in value:collect(sub)
    for directory in ['api_batches','invalid_batches','model_review_batches','diversity_replacements']:
        for p in (ROOT/directory).glob('*.json'):collect(json.loads(p.read_text(encoding='utf-8')))
    usage=Counter()
    for call in calls.values():
        for k,v in call['usage'].items():
            if isinstance(v,(int,float)):usage[k]+=v
    write_json(ROOT/'final_validation_report.json',{'records':len(rows),'counts_by_sop':dict(counts),'errors':[],
        'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'unique_questions':diversity['questions']['exact_unique'],
        'unique_answers':diversity['answers']['exact_unique'],'semantic_human_review_completed':False,
        'second_pass_model_review':True,'second_pass_model_independent':False,
        'recorded_api_calls':len(calls),'recorded_usage':dict(usage),
        'usage_note':'Includes retained unsuccessful-count outputs, supplements, second-pass review and replacements. Transport/parse failures without returned usage cannot be counted.',
        'completed_at':datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')})
    preview=['# v3 多样化情节的合成客服对话预览','','每条SOP展示3条，共90条；候选数据，尚未做人类质量审核。','']
    for sid in sorted(counts):
        group=[r for r in rows if r['metadata']['sop_id']==sid]
        for index in [7,43,81]:
            r=group[index]
            preview+=['## '+sid+' · '+r['metadata']['business_branch'],'', '**用户：** '+r['messages'][1]['content'],'','**客服：** '+r['messages'][2]['content'],'']
    (ROOT/'对话预览.md').write_text('\n'.join(preview),encoding='utf-8')
    comparisons=[]
    for label,side in [('不同用户问题数','questions'),('不同客服回复数','answers')]:
        comparisons.append(f"| {label} | {old[side]['exact_unique']} | {diversity[side]['exact_unique']} |")
    for label,side in [('问题最近邻相似度中位数','questions'),('回复最近邻相似度中位数','answers')]:
        comparisons.append(f"| {label} | {old[side]['nearest_similarity_median']} | {diversity[side]['nearest_similarity_median']} |")
    (ROOT/'README.md').write_text('''# DeepSeek SOP 合成候选 v3

本批3,000条，30条SOP各100条，使用用户配置的DeepSeek官方API实际调用 `deepseek-flash` 生成；没有通过替换商品、问候或数字批量扩充。旧版与用户给的参考文件均保留。

## 文件

- `synthetic_sft_review.jsonl`：最新完整候选，使用 `messages + metadata + audit` 格式。
- `对话预览.md`：90条可读样例。
- `diversity_report.json`：完全重复、规范化重复及字面近似诊断，包含最相似的问题和回复供复查。
- `diversity_replacement_report.json`：重复或高相似样本重新生成不同情节的记录。
- `model_review_report.json`：另一次模型调用的复审和修订数量。
- `editorial_spot_check_report.json`：Codex阅读预览时发现并修订的问题，不代表人类审核。
- `final_validation_report.json`：最终文件哈希、结构检查、记录数量和保存到本地的API token用量。
- `api_batches/`、`diversity_replacements/`：原始生成结果；`model_review_batches/`：逐批模型复审；`invalid_batches/`：未通过数量或格式要求的原始响应，不作为最终数据。

## 与 v2 的区别

每条对话由模型结合不同用户诉求、业务阶段、已尝试操作、证据和生活限制进行创作，客服回复随情节改变。生成同一SOP的新批次时提供已有问题以减少重复，随后用近似检测寻找仍然重复的内容，重新创作不同情节。

| 指标 | v2 | v3 |
| --- | ---: | ---: |
'''+ '\n'.join(comparisons)+'''

相似度采用规范化后的中文三字片段TF-IDF余弦，移除数字和部分常见商品词的差异，再检索候选近邻。该指标是字面重复诊断，不能证明所有对话在语义上独立；不同措辞仍可能表达相同意图。没有通过改写无关内容追求“语义零重复”，正常客服意图本来就会重叠。

## 内容与来源

业务依据是用户提供的SOP ZIP，源文件快照保留在相邻 `ecommerce_sop_v1/source_snapshot/`。平台范围主要放在元数据，仅在影响回答时自然提及。表达参考用户指定的DeepSeek样例；没有把样例中的不可靠承诺当成规则照抄。

每条保留SOP和规则来源、模型名、生成批次及请求ID。模型复审后的修订也可追溯到原始回答。密钥仅运行时从本地文件读取，没有写入数据或报告。

所有记录仍为合成候选，`audit.status=review`。复审是同一模型的另一次调用，不等同于独立评测或人工认可。复审会修正明确的无依据状态、操作承诺和不合理结论，但不要求每句追加防御性免责声明；模型标记仍有疑问的样本留在候选中并单独标记，后续筛选时处理。

源规则沿用提供的研究快照，未重新核实其时效。尚未完成最终SFT选择、语义近似去重、训练评测划分或DPO偏好标注。不能把本批描述成真实客服对话筛选所得。

## 后续处理

优先查看预览和相似度最高的样本，再按SOP与业务分支抽样核对。正式SFT前结合人工或独立评审筛选，按场景和近似对话分组划分数据，防止相似情节跨训练和评测。偏好数据需要相同上下文的多个候选回复及可靠比较，不能直接将本批某条正常回复当作另一条的rejected。

## 代码

`scripts/generate_deepseek_sop.py` 支持批次断点续跑；`scripts/refine_deepseek_diversity.py` 对筛出的重复情节重新生成；`scripts/review_deepseek_sop.py` 复审并应用修订；`scripts/profile_sop_diversity.py` 统计字面多样性；`scripts/finalize_deepseek_sop.py` 验证和汇总。

这些脚本的API步骤会产生实际调用。不需要重新生成时只阅读本目录即可。生成器的assemble会重新汇总原始批次，不能在完成后随意重跑并覆盖已经应用的多样性替换与复审结果。
''',encoding='utf-8')
    print(json.dumps({'validated_records':len(rows),'errors':errors,'usage':dict(usage)},ensure_ascii=False))

if __name__=='__main__':main()
