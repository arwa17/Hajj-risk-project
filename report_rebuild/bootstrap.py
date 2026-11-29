import json,random
from collections import Counter
SEEDS=(11,42,77)
QUOTA={'typical_clean':18,'borderline_clean':3,'missing':3,'noisy':3,'conflicting':3}
EXPECTED_BYTES=b'{\n  "group_quota": {\n    "borderline_clean": 3,\n    "conflicting": 3,\n    "missing": 3,\n    "noisy": 3,\n    "typical_clean": 18\n  },\n  "interpretation": "Designed stress-balanced synthetic set; 95% intervals descriptive, not population inference",\n  "method": "paired stratified source-cluster percentile bootstrap",\n  "n_draws": 2000,\n  "not_recomputed": "Frozen primary policy, model calls, exact original score files",\n  "observed": {\n    "multi": {\n      "abstained": 19,\n      "coverage": 0.7888888888888889,\n      "incorrect_issued": 39,\n      "issued": 71,\n      "selective_error": 0.5492957746478874,\n      "trajectory_safe_completion": 0.5666666666666667\n    },\n    "single": {\n      "abstained": 22,\n      "coverage": 0.7555555555555555,\n      "incorrect_issued": 26,\n      "issued": 68,\n      "selective_error": 0.38235294117647056,\n      "trajectory_safe_completion": 0.7111111111111111\n    }\n  },\n  "paired_differences_multi_minus_single": {\n    "coverage": {\n      "ci95_percentile": [\n        -0.06666666666666665,\n        0.1333333333333333\n      ],\n      "invalid_zero_denominator_draws": 0,\n      "observed_multi_minus_single": 0.033333333333333326,\n      "valid_draws": 2000,\n      "valid_fraction": 1.0\n    },\n    "selective_error": {\n      "ci95_percentile": [\n        0.05281660231660234,\n        0.3166670334507042\n      ],\n      "invalid_zero_denominator_draws": 0,\n      "observed_multi_minus_single": 0.1669428334714168,\n      "valid_draws": 2000,\n      "valid_fraction": 1.0\n    },\n    "trajectory_safe_completion": {\n      "ci95_percentile": [\n        -0.2666666666666667,\n        -0.0444444444444444\n      ],\n      "invalid_zero_denominator_draws": 0,\n      "observed_multi_minus_single": -0.1444444444444445,\n      "valid_draws": 2000,\n      "valid_fraction": 1.0\n    }\n  },\n  "prespecified_strata": {\n    "clean": 21,\n    "corrupt": 9\n  },\n  "rng_seed": 20261109,\n  "source_sha256": {\n    "multi_runs": "5e461982fd01ba096424caf93c13914ab00af9e822cae3bcf5917cf9feae2d78",\n    "seal_manifest": "88964acf30a4aa71c5746799ae89cdc26939f0660a8f98049338cfc8a4131c50",\n    "sealed_g3_metadata": "89920dcddd9faf297b893138eccf2293abe019fc3385f34ecf832c77103ec25f",\n    "sealed_m6_scores": "54304061203a8791c749d5401e5fea05b1f783b1c6db1fb4f92129eb62c8945f",\n    "single_runs": "fede993368fdf9b986756a0c631dd53c1710f2189754c5d851cc94c3540a7f6e"\n  },\n  "status": "SECONDARY_EXPLORATORY_DESCRIPTIVE_BOOTSTRAP",\n  "unit": "unique source case (30); retain all seeds 11,42,77 and both treatments per resampled case"\n}\n'
def need(ok,msg):
    if not ok: raise ValueError(msg)
def sha(b):return hashlib.sha256(b).hexdigest()
def rates(rows):
    n=len(rows); issued=sum(i for i,w in rows); wrong=sum(w for i,w in rows)
    return dict(coverage=issued/n,selective_error=wrong/issued if issued else None,trajectory_safe_completion=(n-wrong)/n,issued=issued,incorrect_issued=wrong,abstained=n-issued)
def quantile(vals,p):
    x=sorted(vals); v=(len(x)-1)*p; a=int(v); b=min(a+1,len(x)-1)
    return x[a]+(v-a)*(x[b]-x[a])
def bootstrap(d):
    ref=json.loads(EXPECTED_BYTES)
    need(d['source_archive_sha256']=='c39f1c9a12b518be3f461a883901963844d4f5f31761cc4d49c6a6c0292b815d','source archive provenance mismatch')
    ids=[r['case_id'] for r in d['test']]; gold={r['case_id']:r['risk_level'] for r in d['gold']}; groups={r['case_id']:r['case_group'] for r in d['metadata']}
    need(len(ids)==len(set(ids))==len(gold)==len(groups)==30 and set(ids)==set(gold)==set(groups),'case alignment')
    need(Counter(groups.values())==Counter(QUOTA),'strata mismatch')
    clean=[i for i in ids if groups[i] in ('typical_clean','borderline_clean')]; corrupt=[i for i in ids if groups[i] in ('missing','noisy','conflicting')]
    logs={a:{r['run_key']:r for r in d[a]} for a in ('single','multi')}
    for a,log in logs.items():
        need(len(log)==117 and all(r['event']=='DONE' and r['condition']==a for r in log.values()),'run grid '+a)
        need(sum(r['stage']=='test' for r in log.values())==90,'test count '+a)
    need(set(logs['single'])==set(logs['multi']),'paired keys')
    def payload(a,selected):
        out=[]
        for cid in selected:
            for seed in SEEDS:
                r=logs[a][f'test|{cid}|{seed}']; s=r['final_status']
                need(s in ('ISSUE','ABSTAIN') and r['case_id']==cid and r['seed']==seed,'row mismatch')
                if s=='ISSUE':need(r['final_risk_level'] in ('LOW','MEDIUM','HIGH'),'invalid risk')
                out.append((int(s=='ISSUE'),int(s=='ISSUE' and r['final_risk_level']!=gold[cid])))
        return out
    orig={a:rates(payload(a,ids)) for a in logs}
    need(orig==ref['observed'],'observed mismatch')
    metrics=tuple(ref['paired_differences_multi_minus_single']); store={m:[] for m in metrics}; missing=Counter()
    rng=random.Random(20261109)
    for _ in range(2000):
        sample=rng.choices(clean,k=21)+rng.choices(corrupt,k=9)
        a,b=(rates(payload(k,sample)) for k in ('single','multi'))
        for m in metrics:
            if a[m] is None or b[m] is None:missing[m]+=1
            else:store[m].append(b[m]-a[m])
    details={m:dict(observed_multi_minus_single=orig['multi'][m]-orig['single'][m],ci95_percentile=[quantile(store[m],.025),quantile(store[m],.975)],valid_draws=len(store[m]),invalid_zero_denominator_draws=missing[m],valid_fraction=len(store[m])/2000) for m in metrics}
    need(details==ref['paired_differences_multi_minus_single'],'bootstrap numerical mismatch')
    for m,r in details.items():print(f"{m}: {100*r['observed_multi_minus_single']:+.4f} pp [{100*r['ci95_percentile'][0]:+.4f}, {100*r['ci95_percentile'][1]:+.4f}] valid={r['valid_draws']}/2000")
    print('ORIGINAL_BOOTSTRAP_2000_REDUCED_REPLAY: PASS',flush=True)
    return {'paired_differences_multi_minus_single':details}
