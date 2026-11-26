"""Measure exact and approximate lexical duplication in persisted dialogue files."""
import argparse
from collections import Counter, defaultdict
import heapq
import json
import math
from pathlib import Path
import re
import statistics

ROOT = Path(__file__).resolve().parents[1] / 'data/synthetic'

def normalize(text):
    text = re.sub(r'[A-Za-z]+[\d._-]*|\d+(?:\.\d+)?', '#', text)
    # Suppress frequent product substitutions before comparing complete questions/replies.
    text = re.sub(r'无线耳机|蓝牙耳机|有线耳机|耳机|台灯|键盘|保温杯|收纳箱|双肩包|衬衫|休闲外套|针织上衣|笔记本电脑|平板电脑|手机壳|打印机|充电器|电源适配器|连接线|充电线', '商品', text)
    return re.sub(r'[\s，。！？；：、,.!?;:“”"「」（）()－—~～…]', '', text)

def grams(text):
    text = normalize(text)
    return {text[i:i+3] for i in range(max(1, len(text)-2))}

def similarity_profile(texts):
    features = [grams(t) for t in texts]
    inverted = defaultdict(list)
    for i, feats in enumerate(features):
        for gram in feats: inverted[gram].append(i)
    weights = {g: math.log((len(texts)+1)/(len(ids)+1)) + 1 for g, ids in inverted.items()}
    norms = [math.sqrt(sum(weights[g]**2 for g in f)) for f in features]
    nearest = [0.0] * len(texts); pairs = {}
    for i, feats in enumerate(features):
        overlaps = Counter()
        for g in feats:
            if len(inverted[g]) <= 180:
                for j in inverted[g]:
                    if j != i: overlaps[j] += 1
        for j, _ in overlaps.most_common(16):
            key = (min(i,j), max(i,j))
            if key not in pairs:
                intersection = feats & features[j]
                score = sum(weights[g]**2 for g in intersection) / (norms[i]*norms[j] or 1)
                pairs[key] = score
            nearest[i] = max(nearest[i], pairs[key]); nearest[j] = max(nearest[j], pairs[key])
    best = heapq.nlargest(30, pairs.items(), key=lambda x:x[1])
    return {'normalized_unique': len({normalize(t) for t in texts}),
            'nearest_similarity_median': round(statistics.median(nearest), 4),
            'records_with_neighbor_ge_0_85': sum(n >= .85 for n in nearest),
            'records_with_neighbor_ge_0_90': sum(n >= .9 for n in nearest),
            'candidate_pair_reporting_threshold': .70,
            'high_similarity_pairs': [{'left_line':i+1,'right_line':j+1,'similarity':round(s,4)} for (i,j),s in pairs.items() if s>=.70],
            'top_pairs': [{'left_line': i+1, 'right_line': j+1, 'similarity': round(s,4),
                           'left': texts[i], 'right': texts[j]} for (i,j),s in best]}

def profile(path):
    rows = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()]
    result = {'path': str(path.resolve()), 'records': len(rows)}
    for label, index in [('questions',1),('answers',-1)]:
        values = [r['messages'][index]['content'] for r in rows]
        result[label] = {'exact_unique': len(set(values)), 'length_min': min(map(len,values)),
                         'length_median': statistics.median(map(len,values)), 'length_max': max(map(len,values)),
                         **similarity_profile(values)}
    result['method'] = 'Character trigram TF-IDF cosine over top16 overlap candidates; normalize numbers and selected common product nouns. Lexical diagnostic, not full semantic equivalence.'
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--file',type=Path, default=ROOT/'deepseek_sop_v3/synthetic_sft_review.jsonl')
    args=parser.parse_args()
    report=profile(args.file)
    out=args.file.parent/'diversity_report.json'
    out.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({k: {a:b for a,b in v.items() if a not in ['top_pairs','high_similarity_pairs']} if isinstance(v,dict) else v for k,v in report.items()},ensure_ascii=False,indent=2))

if __name__=='__main__': main()
