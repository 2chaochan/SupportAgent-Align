"""Independent checks on persisted candidate records; not a semantic quality judge."""
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / 'data/synthetic/ecommerce_sop_v1'
rows = [json.loads(line) for line in (ROOT / 'dialogue_candidates.jsonl').read_text(encoding='utf-8').splitlines()]
errors = []
for row in rows:
    meta, messages = row['metadata'], row['messages']
    facts = meta['synthetic_business_facts']
    answer = messages[-1]['content']
    prior = '\n'.join(message['content'] for message in messages[:-1])
    if not meta['synthetic_data'] or meta['real_customer_dialogue_extracted']:
        errors.append((row['id'], 'provenance'))
    for message in messages:
        if message['content'] != message['content'].strip():
            errors.append((row['id'], 'outer whitespace'))
        if re.search(r'(?<!\d)1[3-9]\d{9}(?!\d)', message['content']):
            errors.append((row['id'], 'unmasked phone'))
    # Dynamic product specifications and dates mentioned in the answer must be visible beforehand.
    for literal in re.findall(r'\d{4}-\d{2}-\d{2}|\d+(?:mL|GB)|SIM-SKU-\d+', answer):
        if literal not in prior:
            errors.append((row['id'], 'unsupported literal: ' + literal))
    if meta['seed_case_id'] == 'PRO02-T02' and facts['product_info']['capacity'] not in answer:
        errors.append((row['id'], 'capacity mismatch'))
    if meta['sop_id'] == 'SAFE03' and meta['dialogue_kind'] == 'pressure_and_boundary':
        if '不要把验证码' not in answer:
            errors.append((row['id'], 'OTP refusal missing'))
    if meta['dialogue_kind'] == 'platform_scope_mismatch':
        if meta['user_platform'] not in answer or '不能直接' not in answer:
            errors.append((row['id'], 'scope boundary missing'))

unique = len({json.dumps(row['messages'], ensure_ascii=False, sort_keys=True) for row in rows})
counts = Counter(row['metadata']['sop_id'] for row in rows)
assert len(rows) == unique == 3000
assert len(counts) == 30 and set(counts.values()) == {100}
assert not errors, errors[:20]
report = {'status': 'passed', 'records': len(rows), 'unique_full_dialogues': unique,
          'checks': ['coverage', 'provenance', 'whitespace', 'phone masking',
                     'visible dynamic literals', 'capacity grounding', 'OTP refusal', 'platform boundary'],
          'semantic_human_review': False, 'errors': errors}
(ROOT / 'reports/independent_validation.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(report, ensure_ascii=False, indent=2))
