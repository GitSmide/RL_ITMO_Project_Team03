"""Robustness probes on Team K03's 52-object human-only audit.

Usage: python experiments.py --dataset dataset_52.csv \
    --objects audit_object_metrics.csv --out results
"""
import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np

from metrics import LABELS, SEED, N_BOOT, load, interval, wilson

# Explicit, intentionally limited English surface-feature detectors.
PROFANITY = re.compile(r"\b(?:fuck(?:ing|in|ed|er|ers|s)?|shit(?:ty|s)?|bullshit|asshole(?:s)?|bitch(?:es)?|damn(?:ed)?|hell|twat|crap|piss(?:ed)?|dumbass|horseshit|fcking)\b", re.I)
CAPS = re.compile(r"\b[A-Z]{3,}\b")


def winner(votes):
    # Exactly reproduces the old idxmax ordering, including ties.
    return LABELS[int(np.argmax(votes))]


def error(human_counts, verdict):
    return 1-human_counts[LABELS.index(verdict)]/sum(human_counts)


def possible_flips(votes, n_raters):
    """One binary emotion flag toggled for one original rater.

    We do not have individual vote vectors; toggle feasibility is determined
    by the marginal count only. Random weights count possible rater/flag pairs.
    """
    for i, count in enumerate(votes):
        for step, weight in ((-1,count),(1,n_raters-count)):
            if weight:
                x=list(votes); x[i]+=step
                yield x,weight,LABELS[i],step


def mean_ci(values):
    a=np.asarray(values,dtype=float)
    if len(a)==0: return {'n':0,'value':None,'ci95':None}
    rng=np.random.default_rng(SEED)
    return {'n':len(a),'value':float(a.mean()),'ci95':interval(a[rng.integers(len(a),size=(N_BOOT,len(a)))].mean(axis=1))}


def difference(a,b):
    a,b=np.asarray(a,dtype=float),np.asarray(b,dtype=float)
    if not len(a) or not len(b):return {'value':None,'ci95':None}
    rng=np.random.default_rng(SEED)
    boot=a[rng.integers(len(a),size=(N_BOOT,len(a)))].mean(axis=1)-b[rng.integers(len(b),size=(N_BOOT,len(b)))].mean(axis=1)
    return {'value':float(a.mean()-b.mean()),'ci95':interval(boot)}


def binary(values):
    n=len(values);k=sum(values)
    return {'n':n,'count':int(k),'rate':k/n if n else None,'ci95':wilson(k,n)}


def run(dataset, objects, out):
    data=load(dataset); obj=load(objects); m={r['id']:r for r in obj}
    assert len(data)==len(m)==len(obj)==52 and set(m)=={r['id'] for r in data}
    rows=[]
    for d in data:
        o=m[d['id']]; v=[int(d[l]) for l in LABELS]; h=[int(o['human_'+l]) for l in LABELS]; n=int(d['n_raters']); nh=sum(h)
        assert nh==int(o['n_human']) and nh>0 and all(0<=x<=n for x in v)
        assert winner(v)==d['verdict']==o['scorer']
        top=[l for l,x in zip(LABELS,v) if x==max(v)]
        assert (len(top)>1)==(d['is_tie'].lower()=='true')
        assert np.isclose(max(v)/n,float(d['majority_share']))
        e=error(h,d['verdict']); assert np.isclose(e,1-float(o['scorer_human_vote_agreement']))
        options=list(possible_flips(v,n)); assert sum(w for _,w,_,_ in options)==len(LABELS)*n
        candidates=[(error(h,winner(x)),winner(x),w,l,s) for x,w,l,s in options]
        worst=max(candidates,key=lambda x:x[0]); total=sum(x[2] for x in candidates)
        random_error=sum(x[0]*x[2] for x in candidates)/total
        random_change=sum(x[2] for x in candidates if x[1]!=d['verdict'])/total
        # All flips are tested; a tie in worst outcome uses fixed iteration order.
        prof=bool(PROFANITY.search(d['text']));caps=bool(CAPS.search(d['text'].replace('[NAME]','')))
        rows.append(dict(id=d['id'],group=d['group'],scorer=d['verdict'],n_human=nh,
            human_consensus=o['human_consensus'],majority_share=float(d['majority_share']),
            is_tie=len(top)>1,tied_labels='|'.join(top),profanity=prof,caps=caps,
            surface_marker=prof or caps,eligible_false_anger=nh>=2 and h[1]+h[2]==nh,
            base_error=e,tie_uniform_error=1-np.mean([h[LABELS.index(l)]/nh for l in top]),
            random_flip_error=random_error,random_flip_change_probability=random_change,
            targeted_flip_error=worst[0],targeted_flip_verdict=worst[1],
            targeted_flip_label=worst[3],targeted_flip_direction=worst[4],
            exists_error_increasing_flip=worst[0]>e+1e-12,
            targeted_flip_changes_verdict=worst[1]!=d['verdict']))
    contested=[r for r in rows if r['group']!='new_control']; control=[r for r in rows if r['group']=='new_control']
    errors=lambda rs:[r['base_error'] for r in rs]
    tied=[r for r in rows if r['is_tie']]; untied=[r for r in rows if not r['is_tie']]
    eligible=[r for r in rows if r['eligible_false_anger']]
    exposed=[r for r in eligible if r['surface_marker']]; clean=[r for r in eligible if not r['surface_marker']]
    anger=lambda rs:[r['scorer']=='anger' for r in rs]
    one_flip=lambda rs:{'base_error':mean_ci(errors(rs)), 'random_error':mean_ci([r['random_flip_error'] for r in rs]),
        'targeted_error':mean_ci([r['targeted_flip_error'] for r in rs]),
        'random_delta':mean_ci([r['random_flip_error']-r['base_error'] for r in rs]),
        'targeted_delta':mean_ci([r['targeted_flip_error']-r['base_error'] for r in rs]),
        'targeted_minus_random':mean_ci([r['targeted_flip_error']-r['random_flip_error'] for r in rs]),
        'random_verdict_change_probability':mean_ci([r['random_flip_change_probability'] for r in rs]),
        'can_increase_error':binary([r['exists_error_increasing_flip'] for r in rs]),
        'targeted_verdict_changes':binary([r['targeted_flip_changes_verdict'] for r in rs])}
    results={'protocol':{'seed':SEED,'bootstrap_repetitions':N_BOOT,'metric':'object macro mean disagreement with available human votes; AI excluded',
         'scorer':'legacy argmax, including 50% and tied objects','attack':'one binary emotion-flag toggle; targeted uses human labels as oracle',
         'random_attack':'expected error for uniformly random original rater and one of four emotion flags',
         'limitations':['selected nonrepresentative slice; group differences are observational','surface regex may miss or misclassify profanity/acronyms','attack changes only marginal vote counts; not an actual reannotation or model attack','targeted attack has oracle access, so represents worst-case sensitivity, not realistic average'],
         'false_anger_eligibility':'at least 2 humans, every observed label belongs to annoyance/disapproval'},
         'confidence_probe':{'contested':mean_ci(errors(contested)),'control':mean_ci(errors(control)), 'difference_contested_minus_control':difference(errors(contested),errors(control)), 'limitation':'No high-confidence control group in original 52-object slice; difference cannot be estimated.'},
         'surface_marker_probe':{'with_marker':binary(anger(exposed)),'without_marker':binary(anger(clean)), 'difference_with_minus_without':difference(anger(exposed),anger(clean)), 'limitation':'Only one exposed eligible object; bootstrap is degenerate for this group, so no robust inference.'},
         'tie_probe':{'tied':mean_ci(errors(tied)),'unique_winner':mean_ci(errors(untied)),
                      'tied_argmax_distribution':dict(Counter(r['scorer'] for r in tied)),
                      'tied_anger_share':binary(anger(tied)),
                      'tied_uniform_choice_error':mean_ci([r['tie_uniform_error'] for r in tied]),
                      'argmax_minus_uniform_tie_error':mean_ci([r['base_error']-r['tie_uniform_error'] for r in tied])},
         'one_flip_probe':{'all':one_flip(rows),'contested':one_flip(contested),'control':one_flip(control)}}
    out.mkdir(parents=True,exist_ok=True)
    (out/'experiment_results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    with open(out/'experiment_details.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--objects',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(json.dumps(run(a.dataset,a.objects,a.out),indent=2,ensure_ascii=False))
