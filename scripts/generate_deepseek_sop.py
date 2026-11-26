"""Generate diverse SOP-conditioned candidates using the user's DeepSeek key.

Secrets are read only at runtime; never stored in output or exception text.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re
import threading
import time
from zoneinfo import ZoneInfo

import requests

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT / 'data/synthetic/deepseek_sop_v3'
SOURCE = PROJECT / 'data/synthetic/ecommerce_sop_v1/source_snapshot/sop_entries.jsonl'
SYSTEM = '你是中文电商客服助手。自然、清楚地回应用户的具体问题，并给出合适的下一步；信息不够时只追问必要内容，不编造业务事实或假装执行过后台操作。'
LOCK = threading.Lock()
HTTP_LOCAL = threading.local()
WRITER_PROMPT = '''你是中文电商客服语料的专业编写者。输出JSON对象，不输出解释。
任务是依据提供的SOP知识，独立创作不同经历的用户提问及与其匹配的客服回复。
最重要的是内容多样性：不能把同一句话换商品名、数字、问候、句尾就算新样本。每条在用户诉求、订单阶段、尝试过的操作、症结、证据、信息充分度或处理路径上至少有两项实质区别。回复也必须针对这些差异变化。
用户像真人聊天：有短问、有完整经历、有急躁、有不熟悉操作、有简略遗漏，不要整批都用同一句式。不要机械套“想咨询某平台上的某商品”；不强行提平台，不为测试而问奇怪的越权问题。
客服先解决具体问题，适度体谅，通常两三句话。资料充足时直接解释，不要句句“需核实、以审核为准、不能保证”；不足时问一个关键问题。不同案例可以说明原因、给操作路径、解释状态、列举所需材料、纠正误解或处理争议，避免所有回复都成“截图联系售后”。不要无故分点和长免责声明，也不要每条都您好开头。
准确性要求：SOP是公开规则整理的研究快照，不能外推额外的赔付金额、固定时效、法律结论或优惠规则。可自然建议用户联系商家或申请人工，但不得说自己或平台已替用户查询、联系、催促、退款、补发、创建工单。用户没有提供的确定订单事实不能由客服凭空得知。不要把客服可使用的资料藏在metadata里；已知情况须出现在用户提问中。可用条件句说明后续路径。
平台细则只在确实影响答案时自然提到，不要以拒答和区分平台为主题。正常隐私安全话题正常答，禁止生成完整手机号、证件号、卡号或真实凭证。
给定的风格样例仅作表达参考，不得照抄其内容或沿用其中的无依据承诺。
返回 {"items":[{"user_query":"...","agent_response":"...","business_branch":"具体业务分支","distinctive_facts":["提问中明确出现、影响回复的差异条件"],"emotion":"...","response_strategy":"..."}]}。每项必须完整，字段不要增加。'''

BATCH_FOCUS = [
    '覆盖最常见但不同的操作阶段和诉求；既有没操作过的，也有已经试过但卡住的；避免重复范例。',
    '重点覆盖信息冲突、重复尝试、入口或凭证不清楚、用户误解状态、已有材料但不知怎么用。每条不同。',
    '重点覆盖真实生活限制，如代家人购买、赶行程、包装丢了、不方便电话、只收到部分物品；只选择与本SOP相关且不矛盾的限制，并改变回复路径。',
    '补足前面没有覆盖的原因、例外、争议和澄清；混合简短口语问题和有来龙去脉的描述，不重复已有业务情节。',
]

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)

def load_key(path):
    text = path.read_text(encoding='utf-8-sig').strip()
    match = re.search(r'sk-[A-Za-z0-9_-]+', text)
    if not match:
        raise ValueError('No supported key found in the configured key file')
    return match.group()

def api_call(key, model, messages, max_tokens=15000, temperature=1.05):
    if not hasattr(HTTP_LOCAL, 'session'):
        HTTP_LOCAL.session = requests.Session()
        HTTP_LOCAL.session.trust_env = False
    for attempt in range(3):
        try:
            response = HTTP_LOCAL.session.post('https://api.deepseek.com/chat/completions',
                headers={'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json'},
                json={'model': model, 'messages': messages, 'thinking': {'type': 'disabled'},
                      'temperature': temperature, 'max_tokens': max_tokens,
                      'response_format': {'type': 'json_object'}}, timeout=(30, 480))
            if response.status_code in (401, 402, 403):
                raise RuntimeError('API authentication/balance/access error HTTP ' + str(response.status_code))
            if response.status_code != 200:
                if attempt == 2: raise RuntimeError('API HTTP ' + str(response.status_code))
                time.sleep(2 ** attempt)
                continue
            data = response.json()
            choice = data['choices'][0]
            if choice['finish_reason'] != 'stop':
                raise ValueError('Incomplete generation: ' + str(choice['finish_reason']))
            parsed = json.loads(choice['message']['content'])
            return parsed, {'model': data.get('model', model), 'request_id': data.get('id'),
                            'usage': data.get('usage', {}), 'finish_reason': choice['finish_reason']}
        except (requests.RequestException, json.JSONDecodeError, KeyError, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError('Generation failed: ' + type(exc).__name__) from None
            time.sleep(2 ** attempt)

def validate_batch(items, count):
    if not isinstance(items, list) or len(items) != count:
        raise ValueError('Incorrect item count')
    seen = set()
    for item in items:
        for field in ['user_query', 'agent_response', 'business_branch', 'emotion', 'response_strategy']:
            if not isinstance(item.get(field), str) or not item[field].strip():
                raise ValueError('Missing field ' + field)
        text = item['user_query'] + item['agent_response']
        if re.search(r'(?<!\d)1[3-9]\d{9}(?!\d)|sk-[A-Za-z0-9_-]{10,}', text):
            raise ValueError('Potential sensitive identifier')
        pair = (item['user_query'].strip(), item['agent_response'].strip())
        if pair in seen: raise ValueError('Exact duplicate in batch')
        seen.add(pair)

def make_prompt(sop, batch_index, count, prior, style):
    knowledge = {k: sop[k] for k in ['sop_id', 'title', 'platform', 'scope', 'official_claims', 'applicability_conditions', 'research_design']}
    return (f'本批生成{count}条，SOP为：\n' + json.dumps(knowledge, ensure_ascii=False)
            + '\n创作侧重点：' + BATCH_FOCUS[batch_index % 4]
            + '\n只参考表达风格的用户提问（不照搬业务）：' + json.dumps(style, ensure_ascii=False)
            + '\n同一SOP已经生成的业务问题如下，本批不得换名词后重复：' + json.dumps(prior, ensure_ascii=False)
            + f'\n请输出完整JSON，items必须恰好{count}项。每条user_query大多15到100字，可有少量更短或更长；agent_response大多30到120字。')

def generate_sop(sop, args, key, style):
    sid = sop['sop_id']; prior = list(args.avoid_queries.get(sid, [])); finished = 0
    for batch in range(args.batches):
        path = ROOT / 'api_batches' / f'{sid}_{batch:02d}.json'
        if path.exists():
            saved = json.loads(path.read_text(encoding='utf-8'))
            validate_batch(saved['items'], args.batch_size)
        else:
            for trial in range(3):
                prompt = make_prompt(sop, batch, args.batch_size, prior, style)
                if trial: prompt += '\n上次批次未通过格式或数量检查，请严格返回指定数量和字段。'
                parsed, info = api_call(key, args.model, [{'role': 'system', 'content': WRITER_PROMPT}, {'role': 'user', 'content': prompt}])
                items = parsed.get('items')
                if isinstance(items, list) and len(items) >= args.batch_size:
                    parsed['items'] = items[:args.batch_size]
                elif isinstance(items, list) and 0 < len(items) < args.batch_size:
                    validate_batch(items, len(items))
                    missing = args.batch_size - len(items)
                    top_prompt = make_prompt(sop, batch, missing, prior + [x['user_query'] for x in items], style)
                    top, top_info = api_call(key, args.model, [{'role': 'system', 'content': WRITER_PROMPT}, {'role': 'user', 'content': top_prompt}])
                    additions = top.get('items', [])[:missing]
                    parsed['items'] = items + additions
                    info['supplemental_calls'] = [top_info]
                try:
                    validate_batch(parsed.get('items'), args.batch_size)
                except ValueError:
                    write_json(ROOT / 'invalid_batches' / f'{sid}_{batch:02d}_{trial}.json', {'response': parsed, 'api': info})
                    if trial == 2: raise
                    continue
                saved = {'sop_id': sid, 'batch': batch, 'items': parsed['items'], 'api': info,
                         'created_at': datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds'),
                         'prompt_sha256': hashlib.sha256(prompt.encode()).hexdigest()}
                write_json(path, saved)
                break
        prior.extend(item['user_query'] for item in saved['items'])
        finished += len(saved['items'])
        with LOCK:
            print(json.dumps({'sop': sid, 'batch': batch, 'sop_records': finished, 'status': 'saved'}, ensure_ascii=False), flush=True)
    return sid

def assemble(sops):
    records = []; models = Counter(); usage = Counter()
    for sop in sops:
        for path in sorted((ROOT / 'api_batches').glob(sop['sop_id'] + '_*.json')):
            saved = json.loads(path.read_text(encoding='utf-8'))
            models[saved['api']['model']] += len(saved['items'])
            for k, v in saved['api']['usage'].items():
                if isinstance(v, (int, float)): usage[k] += v
            for index, item in enumerate(saved['items']):
                line = len(records) + 1
                meta = {'source_id': hashlib.sha256((path.name + ':' + str(index)).encode()).hexdigest()[:16],
                        'scenario': sop['module'] + '_' + sop['title'], 'business_branch': item['business_branch'],
                        'distinctive_facts': item.get('distinctive_facts', []), 'emotion': item['emotion'],
                        'style': '自然中文电商客服对话', 'length_type': '自然长短混合',
                        'response_strategy': item['response_strategy'], 'source': 'sop_synthetic_api',
                        'generator_model': saved['api']['model'], 'synthetic_data': True,
                        'created_at': saved['created_at'], 'sop_id': sop['sop_id'],
                        'policy_source_ids': sop['source_ids'], 'policy_platform_context': sop['platform'],
                        'policy_scope_context': sop['scope'], 'policy_currency': 'provided_snapshot_not_reverified',
                        'real_customer_dialogue_extracted': False, 'generation_batch': path.name,
                        'generation_index': index, 'api_request_id': saved['api']['request_id']}
                records.append({'messages': [{'role': 'system', 'content': SYSTEM},
                                             {'role': 'user', 'content': item['user_query'].strip()},
                                             {'role': 'assistant', 'content': item['agent_response'].strip()}],
                                'metadata': meta, 'audit': {'status': 'review',
                                 'reasons': ['model_generated_candidate', 'semantic_review_pending'], 'source_line': line}})
    target = ROOT / 'synthetic_sft_review.jsonl'
    temp = target.with_suffix('.jsonl.tmp')
    temp.write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in records), encoding='utf-8')
    temp.replace(target)
    report = {'records': len(records), 'counts_by_sop': dict(Counter(r['metadata']['sop_id'] for r in records)),
              'models': dict(models), 'usage': dict(usage), 'sha256': hashlib.sha256(target.read_bytes()).hexdigest(),
              'unique_questions': len({r['messages'][1]['content'] for r in records}),
              'unique_answers': len({r['messages'][2]['content'] for r in records}),
              'human_review_completed': False, 'source_sop_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest()}
    write_json(ROOT / 'generation_report.json', report)
    print(json.dumps(report, ensure_ascii=False), flush=True)

def main():
    global ROOT
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--key-file', type=Path, default=PROJECT.parent / 'deepseek-api.txt')
    parser.add_argument('--model', default='deepseek-flash')
    parser.add_argument('--workers', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=25)
    parser.add_argument('--batches', type=int, default=4)
    parser.add_argument('--sop', nargs='*')
    parser.add_argument('--assemble-only', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    parser.add_argument('--avoid-file', type=Path, action='append', default=[])
    args = parser.parse_args()
    if args.output_dir: ROOT = args.output_dir.resolve()
    args.avoid_queries = {}
    for avoid_file in args.avoid_file:
        for line in avoid_file.read_text(encoding='utf-8-sig').splitlines():
            if not line.strip(): continue
            row=json.loads(line);sid=row.get('metadata',{}).get('sop_id')
            if sid: args.avoid_queries.setdefault(sid,[]).append(row['messages'][1]['content'])
    ROOT.mkdir(parents=True, exist_ok=True)
    sops = [json.loads(x) for x in SOURCE.read_text(encoding='utf-8-sig').splitlines() if x.strip()]
    if args.assemble_only:
        assemble(sops); return
    if args.sop: sops = [s for s in sops if s['sop_id'] in args.sop]
    ref = PROJECT / 'data/cleaned/deepseek_synthetic_v1/synthetic_sft_review.jsonl'
    examples = [json.loads(line)['messages'][1]['content'] for line in ref.read_text(encoding='utf-8').splitlines()[::150]][:4]
    key = load_key(args.key_file)
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        jobs = {pool.submit(generate_sop, sop, args, key, examples): sop['sop_id'] for sop in sops}
        for future in as_completed(jobs):
            try: future.result()
            except Exception as exc:
                failure = {'sop': jobs[future], 'error_type': type(exc).__name__}
                failures.append(failure)
                print(json.dumps(failure), flush=True)
    write_json(ROOT / 'generation_failures.json', failures)
    assemble([json.loads(x) for x in SOURCE.read_text(encoding='utf-8-sig').splitlines() if x.strip()])
    if failures: raise SystemExit(1)

if __name__ == '__main__': main()
