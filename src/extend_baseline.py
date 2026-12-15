"""Extend the existing baseline without replacing its original predictions."""
import argparse
import csv
from pathlib import Path

import numpy as np

EMOTIONS = ['anger', 'annoyance', 'disapproval', 'disgust']
# Rounded probabilities recorded in OСП_Команда03 (1).ipynb.
# Normalize because the unrounded source values were not exported.
WEIGHTS = np.array([0.210, 0.354, 0.297, 0.138], dtype=float)
SEED = 1703


def read_csv(path):
    with open(path, encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def extend_baseline(dataset, original, output):
    data = read_csv(dataset)
    original_rows = read_csv(original)
    old = {r['id']: r['verdict'] for r in original_rows}
    ids = [r['id'] for r in data]
    assert len(ids) == len(set(ids)) == 150
    assert len(old) == len(original_rows) == 52
    assert set(old).issubset(ids)
    assert set(old.values()).issubset(EMOTIONS)
    new_ids = sorted(set(ids) - set(old))
    assert len(new_ids) == 98
    rng = np.random.default_rng(SEED)
    predictions = rng.choice(EMOTIONS, size=len(new_ids), p=WEIGHTS / WEIGHTS.sum())
    new = dict(zip(new_ids, predictions))
    combined = {**old, **new}
    assert all(combined[k] == v for k, v in old.items())
    with open(output, 'w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=['id', 'verdict'])
        writer.writeheader()
        writer.writerows({'id': i, 'verdict': combined[i]} for i in ids)
    print(f'Baseline: {len(old)} original + {len(new)} new = {len(combined)}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--original', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    extend_baseline(args.dataset, args.original, args.output)
