"""Human-only agreement and scorer audit for Team K03.

Usage: python metrics.py --dataset dataset_52.csv --annotations annotations.csv \
    --baseline baseline_predictions.csv --out results
"""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from math import sqrt

import numpy as np

LABELS = ('anger', 'annoyance', 'disapproval', 'disgust')
ANNOTATORS = {'A1', 'A2', 'A3', 'A4'}
SEED = 170
N_BOOT = 5000


def load(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def wilson(k, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = k / n
    denominator = 1 + z*z/n
    center = (p + z*z/(2*n))/denominator
    half = z*sqrt(p*(1-p)/n + z*z/(4*n*n))/denominator
    return [max(0., center-half), min(1., center+half)]


def interval(sample):
    a = np.asarray(sample, dtype=float)
    a = a[np.isfinite(a)]
    return np.quantile(a, [0.025, 0.975]).tolist() if len(a) else None


def agreement_array(counts):
    """Rows: objects; columns: class counts, >=2 human labels per row.

    Pairwise agreement is object-macro. Nominal alpha uses coincidence
    weighting (m-1) per object and finite-sample expected disagreement.
    """
    m = counts.sum(axis=1)
    same_pairs = (counts * (counts - 1)).sum(axis=1)
    pair = same_pairs / (m * (m-1))
    total = m.sum()
    margins = counts.sum(axis=0)
    do = ((m*(m-1)-same_pairs)/(m-1)).sum()/total
    de = (total*(total-1)-(margins*(margins-1)).sum())/(total*(total-1))
    return np.array([pair.mean(), 1-do/de if de else np.nan, np.mean(pair==1)])


def agreement(rows, seed=SEED, n_boot=N_BOOT):
    arr = np.array([[r['labels'].count(k) for k in LABELS] for r in rows if len(r['labels']) >= 2])
    if len(arr)==0:
        return {'n_objects': 0}
    rng = np.random.default_rng(seed)
    observed = agreement_array(arr)
    boot = np.array([agreement_array(arr[rng.integers(len(arr), size=len(arr))]) for _ in range(n_boot)])
    return {'n_objects':len(arr),'n_human_labels':int(arr.sum()),
            **{name:{'value':float(v) if np.isfinite(v) else None,'ci95_bootstrap':interval(boot[:,i])}
               for i,(name,v) in enumerate(zip(('pairwise_agreement','krippendorff_alpha','unanimity'), observed))}}


def compare(rows, seed=SEED, n_boot=N_BOOT):
    """Object-level comparison to human consensus (>=3 matching labels)."""
    if not rows:
        return {'n_objects':0}
    a = np.array([r['scorer']==r['consensus'] for r in rows], dtype=int)
    b = np.array([r['baseline']==r['consensus'] for r in rows], dtype=int)
    n = len(rows)
    rng = np.random.default_rng(seed)
    delta = a-b
    boot = delta[rng.integers(n,size=(n_boot,n))].mean(axis=1)
    def summarize(x):
        k=int(x.sum())
        return {'matches':k,'errors':n-k,'accuracy':k/n,'error_rate':1-k/n,
                'accuracy_ci95_wilson':wilson(k,n),'error_ci95_wilson':wilson(n-k,n)}
    return {'n_objects':n,'scorer':summarize(a),'baseline':summarize(b),
            'accuracy_delta':float(delta.mean()),'delta_ci95_paired_bootstrap':interval(boot)}


def human_vote_comparison(rows, seed=SEED, n_boot=N_BOOT):
    """Macro-average of agreement with observed individual humans per object.

    Distinct from agreement with consensus; bootstrap cluster is object.
    """
    a=np.array([mean(l==r['scorer'] for l in r['labels']) for r in rows])
    b=np.array([mean(l==r['baseline'] for l in r['labels']) for r in rows])
    rng=np.random.default_rng(seed)
    sample=rng.integers(len(rows),size=(n_boot,len(rows)))
    return {'n_objects':len(rows),'n_human_labels':sum(len(r['labels']) for r in rows),
            'scorer':{'agreement':float(a.mean()),'ci95_bootstrap':interval(a[sample].mean(axis=1))},
            'baseline':{'agreement':float(b.mean()),'ci95_bootstrap':interval(b[sample].mean(axis=1))},
            'delta':float((a-b).mean()),'delta_ci95_paired_bootstrap':interval((a-b)[sample].mean(axis=1))}


def run(dataset, annotations, baseline, out):
    data=load(dataset); human=load(annotations); base=load(baseline)
    ids={r['id'] for r in data}
    b={r['id']:r['verdict'] for r in base}
    assert len(data)==len(ids)==52 and len(base)==len(b)==52 and set(b)==ids
    assert all(r['verdict'] in LABELS for r in data+base)
    grouped=defaultdict(list); seen=set()
    for r in human:
        key=(r['id'],r['annotator'])
        assert key not in seen and r['id'] in ids and r['annotator'] in ANNOTATORS
        assert r['label'] in LABELS and r.get('label_source','human')=='human', 'Only independent human labels allowed'
        seen.add(key); grouped[r['id']].append(r['label'])
    assert set(grouped)==ids
    rows=[]
    for r in data:
        labels=grouped[r['id']]
        votes=Counter(labels)
        top,k=votes.most_common(1)[0]
        consensus=top if k>=3 else None
        rows.append({'id':r['id'],'group':r['group'],'labels':labels,
                     'consensus':consensus,'n_human':len(labels),'max_human_votes':k,
                     'scorer':r['verdict'],'baseline':b[r['id']],
                     'majority_share':float(r['majority_share']),'is_tie':r['is_tie'].lower()=='true'})
    full=[r for r in rows if r['n_human']==4]
    full_cons=[r for r in full if r['consensus']]
    all_cons=[r for r in rows if r['consensus']]
    g=lambda r:'control' if r['group']=='new_control' else 'contested'
    results={'protocol':{'seed':SEED,'bootstrap_repetitions':N_BOOT,
              'consensus_min_votes':3,'primary':'four human annotators only, at least three agree',
              'secondary':'all available objects with at least three matching human labels; three-label objects must be unanimous',
              'scorer':'legacy single-label argmax; ties and 50% retained',
              'agreement':'object macro pairwise, nominal Krippendorff alpha with incomplete ratings',
              'scope':'selected GoEmotions subset; not representative of the full dataset'},
             'coverage':{'n_objects':len(rows),'human_labels':len(human),'n_by_rater_count':dict(sorted(Counter(r['n_human'] for r in rows).items())),
                         'complete_four':len(full),'complete_four_consensus':len(full_cons),'all_at_least_3_consensus':len(all_cons)},
             'human_agreement_complete_four':agreement(full),
             'human_agreement_all_multi_rated':agreement(rows),
             'primary_consensus_comparison':compare(full_cons),
             'secondary_consensus_comparison':compare(all_cons),
             'individual_human_vote_comparison':human_vote_comparison(rows),
             'individual_human_vote_by_group':{group:human_vote_comparison([r for r in rows if g(r)==group]) for group in ('contested','control') if any(g(r)==group for r in rows)}}
    out.mkdir(parents=True,exist_ok=True)
    (out/'metrics_results.json').write_text(json.dumps(results,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf-8')
    fields=['id','group','n_human','max_human_votes','human_consensus','scorer','baseline','majority_share','is_tie','scorer_match_consensus','baseline_match_consensus','scorer_human_vote_agreement','baseline_human_vote_agreement',*['human_'+l for l in LABELS]]
    with open(out/'audit_object_metrics.csv','w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in rows:
            record={k:r[k] for k in fields if k in r};record.update(human_consensus=r['consensus'] or '',
                scorer_match_consensus=int(r['scorer']==r['consensus']) if r['consensus'] else '',
                baseline_match_consensus=int(r['baseline']==r['consensus']) if r['consensus'] else '',
                scorer_human_vote_agreement=mean(l==r['scorer'] for l in r['labels']),
                baseline_human_vote_agreement=mean(l==r['baseline'] for l in r['labels']))
            record.update({'human_'+l:r['labels'].count(l) for l in LABELS});writer.writerow(record)
    return results


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset',type=Path,required=True);p.add_argument('--annotations',type=Path,required=True);p.add_argument('--baseline',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args(); r=run(a.dataset,a.annotations,a.baseline,a.out); print(json.dumps(r,indent=2,ensure_ascii=False))
