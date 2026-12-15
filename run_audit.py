"""Run the complete audit offline from the committed snapshot."""
from pathlib import Path
import argparse
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=ROOT/'results')
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    src=ROOT/'src';audit=ROOT/'audit';dataset=audit/'dataset_150.csv'
    def run(script,*params):
        print(f'Running {script}',flush=True)
        subprocess.run([sys.executable,str(src/script),*map(str,params)],check=True)
    run('scorer.py','--dataset',dataset,'--out',out)
    run('extend_baseline.py','--dataset',dataset,'--original',audit/'baseline_predictions.csv','--output',out/'baseline_predictions_150.csv')
    run('metrics.py','--dataset',dataset,'--annotations',audit/'annotations_human.csv','--baseline',out/'baseline_predictions_150.csv','--out',out)
    run('experiments.py','--dataset',dataset,'--objects',out/'audit_object_metrics.csv','--out',out)
    run('improved_scorer.py','--dataset',dataset,'--objects',out/'audit_object_metrics.csv','--out',out)
    print(f'Completed: {out}')

if __name__=='__main__':main()
