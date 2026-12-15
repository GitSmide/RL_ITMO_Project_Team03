import csv
import json
import math
import sys
import unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
import metrics
import experiments
import improved_scorer
import scorer

class AuditTests(unittest.TestCase):
    def test_scorer_tie(self):
        self.assertEqual(scorer.score(dict(zip(scorer.LABELS,[2,2,1,0]))),'anger')
        self.assertIsNone(improved_scorer.predict([2,2,1,0],3,'unique_strict_majority'))
    def test_threshold(self):
        self.assertIsNone(improved_scorer.predict([1,0,0,0],2,'unique_strict_majority'))
        self.assertEqual(improved_scorer.predict([2,1,0,0],3,'unique_ge_two_thirds'),'anger')
        self.assertIsNone(improved_scorer.predict([2,0,0,0],2,'stable_strict_majority'))
        self.assertEqual(improved_scorer.predict([3,0,0,0],3,'stable_strict_majority'),'anger')
    def test_agreement(self):
        np.testing.assert_allclose(metrics.agreement_array(np.array([[2,0,0,0],[0,2,0,0]])),[1,1,1])
        np.testing.assert_allclose(metrics.agreement_array(np.array([[1,1,0,0],[1,1,0,0]])),[0,-.5,0])
    def test_flips(self):
        v=[2,2,0,0];n=3;flips=list(experiments.possible_flips(v,n))
        self.assertEqual(sum(w for _,w,*_ in flips),4*n)
        self.assertTrue(all(sum(abs(a-b) for a,b in zip(v,x))==1 for x,*_ in flips))
    def test_snapshot(self):
        audit=ROOT/'audit';data=metrics.load(audit/'dataset_150.csv'); human=metrics.load(audit/'annotations_human.csv');old=metrics.load(audit/'annotations.csv');baseline=metrics.load(audit/'baseline_predictions_150.csv')
        self.assertEqual(len(data),150);self.assertEqual(len(human),362);self.assertEqual(len({(r['id'],r['annotator']) for r in human}),362)
        self.assertEqual({r['id'] for r in human},{r['id'] for r in data});self.assertEqual({r['id'] for r in baseline},{r['id'] for r in data})
        h={(r['id'],r['annotator']):r['label'] for r in human};self.assertTrue(all(h[(r['id'],r['annotator'])]==r['label'] for r in old))
    def test_results(self):
        r=json.loads((ROOT/'results/metrics_results.json').read_text());e=json.loads((ROOT/'results/experiment_results.json').read_text());s=json.loads((ROOT/'results/improved_scorer_results.json').read_text());
        self.assertEqual(r['primary_consensus_comparison']['n_objects'],14); self.assertEqual(r['primary_consensus_comparison']['scorer']['matches'],6)
        self.assertTrue(math.isclose(e['one_flip_probe']['all']['targeted_error']['value'],s['results']['all']['legacy_argmax']['targeted']['conditional_error']))
        self.assertEqual(s['results']['all']['unique_strict_majority']['stability_check']['can_change_to_different_class'],0)

if __name__=='__main__':unittest.main()
