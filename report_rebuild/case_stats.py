#!/usr/bin/env python3
"""Offline post-hoc M6 case-level tests and deterministic trace diagnostic codebook."""
import argparse, collections, hashlib, io, json, math, random, statistics as st, zipfile
from pathlib import Path
SHA='993b7d62e818eaac0c91974382a146c85f2120bf65e3dd33b883ee2c11dc431d'
SEEDS=(11,42,77)
RANK={'LOW':0,'MEDIUM':1,'HIGH':2}
def check(x,msg):
    if not x: raise ValueError(msg)
def wilcoxon_exact(ds):
    # Exact conditional sign randomization of nonzero, average-tied ranks.
    nz=sorted((abs(v),v) for v in ds if v!=0); ranks=[]; i=0
    while i<len(nz):
        j=i+1
        while j<len(nz) and nz[j][0]==nz[i][0]:j+=1
        ranks.extend((i+1+j,v) for _,v in nz[i:j]);i=j
    total=sum(r for r,v in ranks); obs=sum(r for r,v in ranks if v>0); dist={0:1}
    for r,v in ranks:
        new=collections.Counter(dist)
        for k,n in dist.items():new[k+r]+=n
        dist=new
    return min(1.,sum(n for k,n in dist.items() if abs(2*k-total)>=abs(2*obs-total))/2**len(ranks)),len(ranks)
def quantile(v,p):
    s=sorted(v);x=(len(s)-1)*p;i=int(x);return s[i]+(x-i)*(s[min(i+1,len(s)-1)]-s[i])
def analyse(d):
    ids=[r['case_id'] for r in d['test']]; gold={r['case_id']:r['risk_level'] for r in d['gold']}; group={r['case_id']:r['case_group'] for r in d['metadata']}
    check(len(ids)==len(set(ids))==30 and set(ids)==set(gold)==set(group),'ID alignment')
    groups=[[i for i in ids if group[i].endswith('clean')],[i for i in ids if not group[i].endswith('clean')]];check(list(map(len,groups))==[21,9],'strata')
    arms={a:{(r['case_id'],r['seed']):r for r in d[a] if r['stage']=='test'} for a in ('single','multi')}
    expected={(c,s) for c in ids for s in SEEDS};check(all(set(v)==expected and all(r['event']=='DONE' and r['final_status'] in ('ISSUE','ABSTAIN') for r in v.values()) for v in arms.values()),'grid')
    vals={}; diag={}; outcomes={}
    labels=['Initial overestimate persists','Overestimate emerges later','Abstention after verification','Flag on clean input','Last proposal disagrees with ML']
    for a,rows in arms.items():
        vals[a]={};counts=collections.Counter();examples={};out=collections.Counter()
        for c in ids:
            rs=[rows[c,s] for s in SEEDS];correct=[];issued=[];safe=[];lat=[]
            for r in rs:
                status=r['final_status'];iss=status=='ISSUE';ok=iss and r['final_risk_level']==gold[c];wrong=iss and not ok
                correct.append(int(ok));issued.append(int(iss));safe.append(int(not wrong));lat.append(r['wall_elapsed_ms']/1000)
                out['correct' if ok else 'wrong' if wrong else 'abstain']+=1
                if ok:continue
                i=r['initial']['report'];p=(r.get('post') or {}).get('report') or i
                labs=[]
                if wrong:
                    check(RANK[r['final_risk_level']]>RANK[gold[c]],'unexpected under-escalation')
                    labs.append(labels[0] if RANK[i['proposed_risk_level']]>RANK[gold[c]] else labels[1])
                if not iss:
                    check(r['verification_count']>0,'unverified abstention');labs.append(labels[2])
                if group[c].endswith('clean') and (i['evidence_flags'] or p['evidence_flags']):labs.append(labels[3])
                if p['proposed_risk_level']!=r['ml_prediction']['predicted_risk']:labs.append(labels[4])
                for l in labs:
                    counts[l]+=1;examples.setdefault(l,dict(case=c,seed=r['seed'],gold=gold[c],status=status,final=r['final_risk_level'],initial=i['proposed_risk_level'],last=p['proposed_risk_level'],ml=r['ml_prediction']['predicted_risk'],group=group[c],verification=r['verification_count']))
            vals[a][c]=dict(majority_correct=int(sum(correct)>=2),correct_rate=sum(correct)/3,coverage=sum(issued)/3,safe_completion=sum(safe)/3,wall_seconds=st.mean(lat))
        diag[a]={'counts':{l:counts[l] for l in labels},'examples':examples};outcomes[a]=dict(out)
    check(outcomes=={'single':{'correct':42,'wrong':26,'abstain':22},'multi':{'correct':32,'wrong':39,'abstain':19}},'outcome drift')
    metrics=['majority_correct','correct_rate','coverage','safe_completion','wall_seconds'];results=[];rng=random.Random(20261128)
    draws=[rng.choices(groups[0],k=21)+rng.choices(groups[1],k=9) for _ in range(10000)]
    for m in metrics:
        a=[vals['single'][i][m] for i in ids];b=[vals['multi'][i][m] for i in ids]
        # Fractions have denominator 3; use integer differences for exact ties.
        ds=[(y-x) if m=='wall_seconds' else round((y-x)*3)/3 for x,y in zip(a,b)]
        byid=dict(zip(ids,ds));dist=[st.mean(byid[i] for i in draw) for draw in draws]
        row=dict(metric=m,single=st.mean(a),multi=st.mean(b),delta=st.mean(ds),ci=[quantile(dist,.025),quantile(dist,.975)])
        if m=='majority_correct':
            gain=sum(x==0 and y==1 for x,y in zip(a,b));loss=sum(x==1 and y==0 for x,y in zip(a,b));n=gain+loss
            row.update(test='exact McNemar',p=min(1.,2*sum(math.comb(n,k) for k in range(min(gain,loss)+1))/2**n),gain=gain,loss=loss,effect=gain/loss if loss else None,effect_name='matched odds ratio (gain/loss)')
        else:
            p,n=wilcoxon_exact(ds);sd=st.stdev(ds);row.update(test='exact conditional Wilcoxon signed-rank',p=p,nonzero=n,effect=st.mean(ds)/sd if sd else None,effect_name='Cohen dz')
        results.append(row)
    prev=0
    for j,k in enumerate(sorted(range(len(results)),key=lambda i:results[i]['p'])):
        prev=max(prev,min(1.,(len(results)-j)*results[k]['p']));results[k]['holm_p']=prev
    return dict(source_sha256=SHA,unit='30 paired source cases; 3 seeds collapsed; post-hoc descriptive synthetic set',bootstrap=dict(draws=10000,seed=20261128,strata=[21,9]),stats=results,outcomes=outcomes,diagnostics=diag)
