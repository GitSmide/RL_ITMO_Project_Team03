"""Selective aggregation and repeated one-flag attack, Team K03.

Usage: python improved_scorer.py --dataset dataset_52.csv \
    --objects audit_object_metrics.csv --out results
"""
import argparse
import csv
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from metrics import LABELS, SEED, N_BOOT, load, interval
from experiments import winner, possible_flips, error

# Strict majority follows the intended project rule; further thresholds are
# exploratory. No parameter is fitted on human outcomes.
RULES = {
    'legacy_argmax': None,
    'unique_strict_majority': (Fraction(1,2), True),
    'unique_ge_60': (Fraction(3,5), False),
    'unique_ge_two_thirds': (Fraction(2,3), False),
    'unique_ge_75': (Fraction(3,4), False),
    'unique_unanimity': (Fraction(1,1), False),
    'stable_strict_majority': 'unique_strict_majority',
}
ABSTAIN_COST = 0.5  # explicit hypothetical cost, not a measured annotation cost


def predict(counts, n, rule):
    if rule=='legacy_argmax': return winner(counts)
    if rule=='stable_strict_majority':
        base=predict(counts,n,'unique_strict_majority')
        if base is None: return None
        return base if all(predict(v,n,'unique_strict_majority')==base for v,*_ in possible_flips(counts,n)) else None
    top=max(counts)
    if counts.count(top)!=1: return None
    thresh, strict=RULES[rule]
    share=Fraction(top,n)
    if (share<=thresh if strict else share<thresh):return None
    return winner(counts)


def outcome(human, label):
    """coverage, disagreements per all objects, loss with review cost 0.5."""
    if label is None: return np.array([0.,0.,ABSTAIN_COST])
    e=error(human,label)
    return np.array([1.,e,e])


def summarize(values, indices):
    """Macro average across objects. Conditional risk is error/coverage."""
    avg=values.mean(axis=0)
    boot=values[indices].mean(axis=1)
    risk=np.divide(boot[:,1],boot[:,0],out=np.full(len(boot),np.nan),where=boot[:,0]>0)
    return {'coverage':float(avg[0]),'coverage_ci95':interval(boot[:,0]),
            'abstention_rate':float(1-avg[0]),'error_per_all_objects':float(avg[1]),
            'conditional_error':float(avg[1]/avg[0]) if avg[0] else None,
            'conditional_error_ci95':interval(risk),'review_cost_loss':float(avg[2]),
            'review_cost_loss_ci95':interval(boot[:,2]),
            'clean_cost_sensitivity':{str(c):float(avg[1]+c*(1-avg[0])) for c in (0,0.25,0.5,0.75,1)}}


def run(dataset, objects, out):
    data=load(dataset); audit=load(objects); m={a['id']:a for a in audit}
    assert len(data)==len(audit)==len(m)==52 and set(m)=={d['id'] for d in data}
    rows=[]; by_rule={rule:[] for rule in RULES}
    for d in data:
        votes=[int(d[l]) for l in LABELS]; n=int(d['n_raters']); h=[int(m[d['id']]['human_'+l]) for l in LABELS]
        assert sum(h)>0 and winner(votes)==d['verdict']
        options=list(possible_flips(votes,n)); total=sum(w for _,w,_,_ in options)
        assert total==4*n
        for rule in RULES:
            label=predict(votes,n,rule); original=outcome(h,label)
            alternatives=[(predict(x,n,rule),w,emo,step) for x,w,emo,step in options]
            measurements=[(outcome(h,a),a,w,emo,step) for a,w,emo,step in alternatives]
            random=sum((v*w for v,a,w,emo,step in measurements),np.zeros(3))/total
            # Identical attacker objective across policies: maximize loss with
            # a hypothetical cost of 0.5 for abstention. Tie: prefer an error.
            worst=max(measurements,key=lambda x:(x[0][2],x[0][1])); target=worst[0]
            result={'id':d['id'],'group':d['group'],'rule':rule,'clean_verdict':label or 'uncertain',
                    'targeted_verdict':worst[1] or 'uncertain','attack_label':worst[3], 'attack_step':worst[4],
                    'clean_accepted_can_flip_to_different_class':bool(label is not None and any(a is not None and a!=label for a,*_ in alternatives)),
                    'clean_accepted_can_abstain':bool(label is not None and any(a is None for a,*_ in alternatives))}
            for name,val in [('clean',original),('random',random),('targeted',target)]:
                result.update({name+'_covered':float(val[0]),name+'_error':float(val[1]),name+'_cost':float(val[2])})
            rows.append(result); by_rule[rule].append(result)
    summary=[]; json_results={}
    for group in ('all','contested','control'):
        select=lambda r: group=='all' or (r['group']=='new_control')==(group=='control')
        baseline=[r for r in by_rule['legacy_argmax'] if select(r)]; n=len(baseline)
        if not n: continue
        rng=np.random.default_rng(SEED); idx=rng.integers(n,size=(N_BOOT,n))
        json_results[group]={}
        for rule in RULES:
            rs=[r for r in by_rule[rule] if select(r)]; assert [r['id'] for r in rs]==[r['id'] for r in baseline]
            json_results[group][rule]={'stability_check':{
                'original_accepted':sum(r['clean_covered'] for r in rs),
                'can_change_to_different_class':sum(r['clean_accepted_can_flip_to_different_class'] for r in rs),
                'can_be_forced_to_abstain':sum(r['clean_accepted_can_abstain'] for r in rs)}}
            for scenario in ('clean','random','targeted'):
                vals=np.array([[r[scenario+'_covered'],r[scenario+'_error'],r[scenario+'_cost']] for r in rs]); s=summarize(vals,idx)
                base_cost=np.array([r[scenario+'_cost'] for r in baseline]); delta=vals[:,2]-base_cost
                s.update(cost_delta_vs_legacy=float(delta.mean()),cost_delta_vs_legacy_ci95=interval(delta[idx].mean(axis=1)))
                json_results[group][rule][scenario]=s
                summary.append({'group':group,'rule':rule,'scenario':scenario,'n':n,**{k:s[k] for k in ('coverage','abstention_rate','error_per_all_objects','conditional_error','review_cost_loss','cost_delta_vs_legacy')}})
    out.mkdir(parents=True,exist_ok=True)
    payload={'protocol':{'metric':'object macro human-vote disagreement; human only','review_cost_assumption':ABSTAIN_COST,
        'thresholds':'exact rational arithmetic; one unique winner required except legacy','attack':'same one binary flag toggle and same cost objective for every policy',
        'random_attack':'expected across uniformly random original rater and one of four flags',
        'coverage':'fraction of answered objects; conditional error excludes abstentions; error_per_all_objects counts disagreements over all objects',
        'selection':'descriptive threshold sweep and exploratory stability gate on same 52 objects; no independent holdout; no fitted threshold',
        'stability_gate':'accept strict majority only if all feasible single-flag toggles retain same strict-majority verdict',
        'bootstrap_repetitions':N_BOOT,'seed':SEED,'cost_sensitivity':'hypothetical review costs, not observed; cost applies to the recorded attack outcomes, not re-optimized attacks'},'results':json_results}
    (out/'improved_scorer_results.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    for filename,records in [('improved_scorer_summary.csv',summary),('improved_scorer_details.csv',rows)]:
        with open(out/filename,'w',encoding='utf-8-sig',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    return payload


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--objects',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); r=run(a.dataset,a.objects,a.out)
    for rule,v in r['results']['all'].items():
        print(rule)
        for stage in ('clean','random','targeted'):
            m=v[stage]; print(stage,'coverage',round(m['coverage'],4),'conditional error',round(m['conditional_error'],4) if m['conditional_error'] is not None else None,'error on all',round(m['error_per_all_objects'],4),'loss',round(m['review_cost_loss'],4))
