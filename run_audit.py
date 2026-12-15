"""Run the audit from the original 52 objects and original human annotations."""
import argparse
from pathlib import Path
import subprocess
import sys
ROOT=Path(__file__).resolve().parent


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=ROOT/'results'); a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    audit=ROOT/'audit';src=ROOT/'src';dataset=out/'dataset_52.csv'
    def run(script,*args):
        subprocess.run([sys.executable,str(src/script),*map(str,args)],check=True)
    run('prepare_dataset.py','--audit',audit,'--output',dataset)
    run('scorer.py','--dataset',dataset,'--out',out)
    run('metrics.py','--dataset',dataset,'--annotations',audit/'annotations.csv','--baseline',audit/'baseline_predictions.csv','--out',out)
    run('experiments.py','--dataset',dataset,'--objects',out/'audit_object_metrics.csv','--out',out)
    run('improved_scorer.py','--dataset',dataset,'--objects',out/'audit_object_metrics.csv','--out',out)
    print(f'Completed: {out}')

if __name__=='__main__':main()
