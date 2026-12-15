"""Optional reconstruction from the three local GoEmotions raw CSVs.

The saved dataset is canonical for the audit. No network is needed for normal runs.
This code reconstructs the sampling recipe; the original raw CSVs are not bundled.
"""
import argparse
import json
from pathlib import Path
import pandas as pd

LABELS=['anger','annoyance','disapproval','disgust']
ALL=['admiration','amusement','anger','annoyance','approval','caring','confusion','curiosity','desire','disappointment','disapproval','disgust','embarrassment','excitement','fear','gratitude','grief','joy','love','nervousness','optimism','pride','realization','relief','remorse','sadness','surprise','neutral']
SEED=170


def prepare(raw_csvs, old_slice, old_scorer, output):
    df=pd.concat([pd.read_csv(x) for x in raw_csvs],ignore_index=True)
    df=df.loc[df['example_very_unclear']==False].copy()
    summary=df.groupby('id')[ALL].sum()
    summary['text']=df.groupby('id')['text'].first()
    summary['n_raters']=df.groupby('id')['rater_id'].nunique()
    other=[c for c in ALL if c not in LABELS]
    only=(summary[other].sum(axis=1)==0)&(summary[LABELS].sum(axis=1)>0)
    v=summary[LABELS]; mx=v.max(axis=1); share=mx/summary['n_raters']; unique=v.eq(mx,axis=0).sum(axis=1)==1
    summary['verdict']=v.idxmax(axis=1)
    contested=only & (v.gt(0).sum(axis=1)>=2)&share.between(.50,.67)&(summary['n_raters']>=2)
    control=only & share.ge(.75)&(summary['n_raters']>=2)&unique
    old=pd.DataFrame([json.loads(x) for x in old_slice.read_text(encoding='utf-8').splitlines() if x.strip()])
    oldv={x['id']:x['verdict'] for x in map(json.loads,old_scorer.read_text(encoding='utf-8').splitlines())}
    existing=summary.loc[old.id].reset_index(); existing['group']=old.group.to_numpy()
    assert existing.text.tolist()==old.text.tolist() and all(existing.verdict==existing.id.map(oldv))
    assert contested.loc[old.id].all()
    new=summary.loc[contested & ~summary.index.isin(old.id)].sample(n=49,random_state=SEED).reset_index();new['group']='new_contested'
    excluded=set(old.id)|set(new.id)
    ref=summary.loc[control & ~summary.index.isin(excluded)].sample(n=49,random_state=SEED).reset_index();ref['group']='new_control'
    merged=pd.concat([existing,new,ref],ignore_index=True)
    merged['majority_share']=merged[LABELS].max(axis=1)/merged['n_raters']
    merged['is_tie']=merged[LABELS].eq(merged[LABELS].max(axis=1),axis=0).sum(axis=1)>1
    assert len(merged)==150 and merged.id.is_unique
    merged[['id','group','text','n_raters',*LABELS,'verdict','majority_share','is_tie']].to_csv(output,index=False,encoding='utf-8-sig')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--raw-csv',nargs=3,type=Path,required=True);p.add_argument('--old-slice',type=Path,required=True);p.add_argument('--old-scorer',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();prepare(a.raw_csv,a.old_slice,a.old_scorer,a.output)
