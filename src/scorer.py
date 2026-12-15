"""Reproduce the original single-label scorer from saved aggregate votes."""
import argparse
import csv
import json
from pathlib import Path

LABELS = ('anger', 'annoyance', 'disapproval', 'disgust')


def score(votes):
    # Python max returns the first item on ties, as pandas idxmax did.
    return max(LABELS, key=lambda label: votes[label])


def export(dataset, out):
    with open(dataset, encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len({r['id'] for r in rows}) == 150
    out.mkdir(parents=True, exist_ok=True)
    with open(out/'scorer_150.jsonl', 'w', encoding='utf-8') as scorer, open(out/'slice_150.jsonl', 'w', encoding='utf-8') as slice_file:
        for r in rows:
            votes = {l:int(r[l]) for l in LABELS}
            assert all(0 <= v <= int(r['n_raters']) for v in votes.values())
            verdict = score(votes)
            assert verdict == r['verdict'], r['id']
            scorer.write(json.dumps({'id':r['id'],'verdict':verdict},ensure_ascii=False)+'\n')
            slice_file.write(json.dumps({k:r[k] for k in ('id','group','text')},ensure_ascii=False)+'\n')


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();export(a.dataset,a.out)
