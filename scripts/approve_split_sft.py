"""Record user approval and split complete similarity groups, keeping train text intact."""
from collections import Counter,defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import random
import re
from zoneinfo import ZoneInfo
from profile_sop_diversity import similarity_profile,normalize

PROJECT=Path(__file__).resolve().parents[1]
ROOT=PROJECT/'data/processed/sft_merged_v1'
OUT=PROJECT/'data/processed/sft_reviewed_v1'

def read(path):return [json.loads(x) for x in path.read_text(encoding='utf-8').splitlines() if x.strip()]
def write(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
def jsonl(path,rows):path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows),encoding='utf-8')

def main():
    train_path=ROOT/'sft.jsonl';rows=read(train_path);manifest=read(ROOT/'manifest.jsonl');rich=read(ROOT/'sft_with_metadata.jsonl')
    assert len(rows)==len(manifest)==len(rich)==6000
    digest=hashlib.sha256(train_path.read_bytes()).hexdigest()
    now=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(timespec='seconds')
    approval={'status':'human_approved','human_review_completed':True,'reviewer':'user',
              'basis':'User explicitly confirmed that review is complete and the dataset has no issues.',
              'approved_at':now,'approved_records':len(rows),'approved_sft_sha256':digest}
    existing=ROOT/'human_review_approval.json'
    if existing.exists():
        prior=json.loads(existing.read_text(encoding='utf-8'))
        if prior['approved_sft_sha256']!=digest:raise ValueError('Previously approved content changed')
        approval=prior
    for m,r in zip(manifest,rich):
        m['human_review_completed']=True
        m.setdefault('audit',{}).update(status='human_approved',human_review_completed=True,
                                       reviewer='user',reviewed_at=approval['approved_at'],review_basis='explicit_user_confirmation')
        r['metadata']=m
    jsonl(ROOT/'manifest.jsonl',manifest);jsonl(ROOT/'sft_with_metadata.jsonl',rich);write(existing,approval)
    for name in ['merge_report.json','independent_validation.json']:
        p=ROOT/name;report=json.loads(p.read_text(encoding='utf-8'))
        report.update(human_review_completed=True,review_status='human_approved',review_approval='human_review_approval.json')
        write(p,report)
    assert hashlib.sha256(train_path.read_bytes()).hexdigest()==digest

    parent=list(range(len(rows)))
    def find(x):
        while parent[x]!=x:parent[x]=parent[parent[x]];x=parent[x]
        return x
    def union(a,b):
        a,b=find(a),find(b)
        if a!=b:parent[b]=a
    domain=[];key_seen={}
    for i,m in enumerate(manifest):
        meta=m['metadata'];sid=meta.get('sop_id');scenario=meta.get('scenario','unknown')
        domain.append(sid or scenario)
        branch=meta.get('business_branch')
        # Keep original legacy scenario families together, and matching synthetic branches together.
        key=('legacy_family',scenario) if m['source_group']=='legacy' else ('sop_branch',sid,normalize(branch)) if branch else None
        if key:
            if key in key_seen:union(i,key_seen[key])
            else:key_seen[key]=i
        for field in ['case_family_id','seed_case_id']:
            value=meta.get(field)
            if value:
                key=(field,value)
                if key in key_seen:union(i,key_seen[key])
                else:key_seen[key]=i
    qprofile=similarity_profile([r['messages'][1]['content'] for r in rows])
    aprofile=similarity_profile([r['messages'][2]['content'] for r in rows])
    edges=[]
    for label,profile,threshold in [('question',qprofile,.70),('answer',aprofile,.85)]:
        for pair in profile['high_similarity_pairs']:
            if pair['similarity']>=threshold:
                a,b=pair['left_line']-1,pair['right_line']-1;union(a,b)
                edges.append({'a':a,'b':b,'type':label,'similarity':pair['similarity']})
    components=defaultdict(list)
    for i in range(len(rows)):components[find(i)].append(i)
    groups=list(components.values());random.Random(42).shuffle(groups);groups.sort(key=len,reverse=True)
    ratios={'train':.8,'validation':.1,'test':.1};totals=Counter(domain);targets={s:int(len(rows)*v) for s,v in ratios.items()}
    counts=Counter();per_domain={s:Counter() for s in ratios};assign={}
    for group in groups:
        dc=Counter(domain[i] for i in group);size=len(group)
        def cost(split):
            n=counts[split];target=targets[split]
            score=((n+size-target)**2-(n-target)**2)/target
            for d,k in dc.items():
                t=max(1,totals[d]*ratios[split]);c=per_domain[split][d]
                score+=.3*((c+k-t)**2-(c-t)**2)/t
            return score
        split=min(ratios,key=cost)
        counts[split]+=size;per_domain[split].update(dc)
        for i in group:assign[i]=split
    # Small groups can repair exact count differences without breaking any cluster.
    for _ in range(100):
        over=[s for s in ratios if counts[s]>targets[s]];under=[s for s in ratios if counts[s]<targets[s]]
        moved=False
        for a in over:
            for b in under:
                room=min(counts[a]-targets[a],targets[b]-counts[b])
                choices=[g for g in groups if assign[g[0]]==a and len(g)<=room]
                if choices:
                    g=min(choices,key=len)
                    for i in g:assign[i]=b
                    counts[a]-=len(g);counts[b]+=len(g);moved=True
        if not moved:break
    OUT.mkdir(parents=True,exist_ok=True)
    split_manifest=[]
    for split in ratios:
        indices=[i for i in range(len(rows)) if assign[i]==split];random.Random(42).shuffle(indices)
        jsonl(OUT/f'{split}.jsonl',[rows[i] for i in indices])
        subset=[]
        for line,i in enumerate(indices,1):
            m={**manifest[i],'split':split,'split_line':line,'group_id':f'GROUP-{find(i):05d}'}
            subset.append(m);split_manifest.append(m)
        jsonl(OUT/f'{split}_manifest.jsonl',subset)
    for group in groups:assert len({assign[i] for i in group})==1
    for edge in edges:assert assign[edge['a']]==assign[edge['b']]
    assert sum(counts.values())==6000
    write(OUT/'split_report.json',{'records':6000,'counts':dict(counts),'target_ratios':ratios,'seed':42,
        'human_review_completed':True,'approval':approval,'groups':len(groups),'largest_group':max(map(len,groups)),
        'question_similarity_threshold':.70,'answer_similarity_threshold':.85,'grouping_edges':len(edges),
        'cross_split_group_overlap':0,'cross_split_flagged_similarity_edges':0,
        'method':'Group by legacy scenario, equal SOP business branch, case families and lexical similarity edges; deterministic grouped stratification.',
        'limitations':'Lexical grouping is not proof against every semantic overlap; synthetic test is not independent real-world evaluation.',
        'files':{s:{'path':str(OUT/f'{s}.jsonl'),'sha256':hashlib.sha256((OUT/f'{s}.jsonl').read_bytes()).hexdigest()} for s in ratios}})
    write(OUT/'grouping_edges.json',edges)
    write(OUT/'human_review_approval.json',approval)
    (OUT/'README.md').write_text('# 已审核SFT划分\n\n用户确认审核通过，训练内容保持不变。\n\n'+
        '\n'.join(f'- {s}.jsonl：{counts[s]}条' for s in ratios)+
        '\n\n各文件仅含messages；对应manifest保留用户审核结论、来源、分组ID。历史自动复查和原始来源audit保留，不冒充当时已经人工审核。\n\n'+
        '训练仅使用train；validation用于选模型，test保留到训练与选择结束。相似组不跨集合，具体规则和限制见split_report.json。\n',encoding='utf-8')
    print(json.dumps({'approval':approval,'counts':dict(counts),'groups':len(groups),'largest_group':max(map(len,groups))},ensure_ascii=False))

if __name__=='__main__':main()
