"""User-run nested-variance figures; no model fitting."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    repo = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=repo / "artifacts/paper_revision_v2/nested/raw.csv")
    parser.add_argument("--out", type=Path, default=repo / "artifacts/replots/nested")
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    d=pd.read_csv(a.input)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    f,axs=plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    for col,style,color,label in [('MC2_mse','o-','#187e89','MC2'),('AMC2_mse','s-','#b54b61','AMC2')]:
        g=d[d.method=='IVL'].groupby('theta')[col].agg(['mean','sem']);axs[0].errorbar(g.index,g['mean'],yerr=1.96*g['sem'],fmt=style,color=color,capsize=3,label=label)
    axs[0].set(xlabel=r'Direction angle $\theta$',ylabel='Coefficient squared error',title='Stability does not remove bias');axs[0].legend(frameon=False)
    for method,color in [('IVL','#187e89'),('DA-ERM','#c28a31')]:
        g=d[d.method==method];axs[1].scatter((g.V_odd-g.V_even)/2,g.MC2_variance-g.AMC2_variance,s=15,alpha=.5,label=method,color=color)
    lo,hi=axs[1].get_xlim();axs[1].plot([lo,hi],[lo,hi],'--',color='#999',lw=1)
    axs[1].set(xlabel=r'Predicted gain $(V_o-V_e)/2$',ylabel='Estimated MC2 variance - AMC2 variance',title='Conditional variance prediction');axs[1].legend(frameon=False)
    for ext in ['png','pdf','svg']:f.savefig(a.out/f'nested_variance.{ext}',dpi=300)
    plt.close(f);print(a.out)
if __name__=='__main__':main()
