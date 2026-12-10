"""Fixed data x augmentation replicates; outputs CSV only, never plots."""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd

def fit(x,y,g,alpha=.1):
    px=g@np.linalg.lstsq(g,x,rcond=None)[0];py=g@np.linalg.lstsq(g,y,rcond=None)[0]
    a=alpha**.5;b=(1+alpha)**.5-a
    return np.linalg.lstsq(a*x+b*px,a*y+b*py,rcond=None)[0]
def main():
    p=argparse.ArgumentParser();p.add_argument('--datasets',type=int,default=30);p.add_argument('--draws',type=int,default=100);p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[4]/'paper_revision/nested_linear');a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for s in range(a.datasets):
        rng=np.random.default_rng(8000+s);d=8;n=256;beta=np.zeros(d);beta[0]=1
        c=rng.normal(size=n);direction=np.ones(d)/np.sqrt(d);x=rng.normal(size=(n,d))+.8*c[:,None]*direction;y=x@beta+2*c+rng.normal(0,.3,n)
        for theta in [0,np.pi/8,np.pi/4,np.pi/2]:
            B=np.eye(d)[1:];B[0]=np.cos(theta)*B[0]+np.sin(theta)*beta
            plus=[];minus=[];erm_plus=[];erm_minus=[]
            for r in range(a.draws):
                g=np.random.default_rng(np.random.SeedSequence([s,r,20261103])).normal(size=(n,d-1));z=x+g@B;zm=x-g@B
                plus.append(fit(z,y,g));minus.append(fit(zm,y,-g));erm_plus.append(np.linalg.lstsq(z,y,rcond=None)[0]);erm_minus.append(np.linalg.lstsq(zm,y,rcond=None)[0])
            for method,h,hminus in [('IVL',np.array(plus),np.array(minus)),('DA-ERM',np.array(erm_plus),np.array(erm_minus))]:
                e=(h+hminus)/2;o=(h-hminus)/2;ve=np.var(e,axis=0,ddof=1).sum();vo=np.mean(np.sum(o**2,axis=1))
                # Independent pairs use disjoint +G draws; AMC uses the matching -G.
                mc=(h[::2]+h[1::2])/2 if a.draws%2==0 else (h[:-1:2]+h[1::2])/2
                rows.append(dict(dataset=s,theta=theta,method=method,V_even=ve,V_odd=vo,AMC2_variance=ve,MC2_variance=np.var(mc,axis=0,ddof=1).sum(),MC2_mse=np.mean(np.sum((mc-beta)**2,axis=1)),AMC2_mse=np.mean(np.sum((e-beta)**2,axis=1)),conditional_mean_error=np.sum((e.mean(0)-beta)**2)))
        pd.DataFrame(rows).to_csv(a.out/'raw.csv',index=False)
    pd.DataFrame(rows).groupby(['theta','method']).mean(numeric_only=True).to_csv(a.out/'summary.csv')
    (a.out/'manifest.json').write_text(json.dumps({'datasets':a.datasets,'draws':a.draws,'n':256,'d':8,'alpha':.1,'protocol':'new controlled SEM; not the original 32-dimensional benchmark','V_odd':'second moment, exact mean zero by symmetric law; finite-draw estimate'},indent=2))
    print('COMPLETE',a.out)
if __name__=='__main__':main()
