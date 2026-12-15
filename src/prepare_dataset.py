"""Join the original 52-object slice with saved original votes by ID."""
import argparse
import csv
import json
from pathlib import Path

LABELS=['anger','annoyance','disapproval','disgust']


def prepare(audit, output):
    slices=[json.loads(line) for line in (audit/'slice.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    scorer={r['id']:r['verdict'] for r in map(json.loads,(audit/'scorer.jsonl').read_text(encoding='utf-8').splitlines())}
    with open(audit/'scorer_votes.csv',encoding='utf-8-sig',newline='') as f: votes={r['id']:r for r in csv.DictReader(f)}
    assert len(slices)==len(scorer)==len(votes)==52
    fields=['id','group','text','n_raters',*LABELS,'verdict','majority_share','is_tie']
    with open(output,'w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader()
        for r in slices:
            v=votes[r['id']];assert v['verdict']==scorer[r['id']]
            c=[int(v[l]) for l in LABELS];n=int(v['n_raters']);assert all(0<=x<=n for x in c)
            assert LABELS[c.index(max(c))]==v['verdict'] and abs(max(c)/n-float(v['majority_share']))<1e-12
            assert (c.count(max(c))>1)==(v['is_tie'].lower()=='true')
            writer.writerow({**r,**{k:v[k] for k in fields[3:]}})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--audit',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();prepare(a.audit,a.output)
