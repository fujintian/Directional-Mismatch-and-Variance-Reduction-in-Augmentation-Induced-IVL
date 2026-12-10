"""User-run data figures only. Reads experiment CSV; never trains a model."""
from pathlib import Path
import argparse
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=repo / "artifacts/paper_revision_v2/controls/projected")
    parser.add_argument("--out", type=Path, default=repo / "artifacts/replots/matched_controls")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d=pd.read_csv(a.results/'raw.csv');required={'seed','law','coupling','M','ncer'}
    if not required.issubset(d):raise ValueError('Not a matched-control raw.csv')
    if d.duplicated(['seed','law','coupling','M']).any():raise ValueError('Duplicate records')
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
    f,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for ax,law in zip(axs,['beta','lognormal']):
        for mode,col,mark in [('MC','#187e89','o'),('AMC','#b54b61','s')]:
            s=d[(d.law==law)&(d.coupling==mode)].groupby('M').ncer.agg(['mean','sem','count'])
            ax.errorbar(s.index,s['mean'],yerr=1.96*s['sem'],fmt=mark+'-',color=col,label=mode,capsize=3)
        ax.set(title=law+' marginal',xlabel='Fitted members M',ylabel='Normalized classification excess risk');ax.legend(frameon=False);ax.grid(alpha=.15)
    for ext in ['png','pdf','svg']:f.savefig(a.out/f'matched_controls.{ext}',dpi=300)
    plt.close(f)
    # Paired plot: one point per seed, preserving actual pairing.
    m=int(d.M.max());f,axs=plt.subplots(1,2,figsize=(9,3.8),layout='constrained')
    for ax,law in zip(axs,['beta','lognormal']):
        wide=d[(d.law==law)&(d.M==m)].pivot(index='seed',columns='coupling',values='ncer').dropna()
        for _,r in wide.iterrows():ax.plot([0,1],[r.MC,r.AMC],'-o',color='#74879a',alpha=.65,lw=.8,ms=4)
        ax.set(xticks=[0,1],xticklabels=['MC','AMC'],title=f'{law}, M={m}, n={len(wide)}',ylabel='Normalized error')
    for ext in ['png','pdf','svg']:f.savefig(a.out/f'paired_seeds.{ext}',dpi=300)
    plt.close(f)
    print('Saved to',a.out)
if __name__=='__main__':main()
