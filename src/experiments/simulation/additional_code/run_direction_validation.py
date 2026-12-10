"""Oracle, noisy-oracle, split-estimated and random augmentation directions.
Train/calibration folds are disjoint. True beta is used only by explicit oracle
arms and final evaluation. Confounded OLS is a proxy, not an identification claim.
"""
from pathlib import Path
import argparse,json
import numpy as np
import pandas as pd
from run_nested_linear import fit
def main():
    p=argparse.ArgumentParser();p.add_argument('--seeds',type=int,default=50);p.add_argument('--n',type=int,default=2048);p.add_argument('--d',type=int,default=32);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.d<2 or a.n<4:raise ValueError('d >= 2 and n >= 4 required')
    config={**vars(a),'out':str(a.out),'M':2,'alpha':.1,'seed_start':9000,'protocol':'disjoint calibration and estimation halves; coefficients normalized for direction only'}
    manifest=a.out/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())!=config:raise ValueError('Configuration mismatch')
    manifest.write_text(json.dumps(config,indent=2))
    rows=[]
    for s in range(a.seeds):
        rng=np.random.default_rng(9000+s);beta=rng.normal(size=a.d);beta/=np.linalg.norm(beta);c=rng.normal(size=a.n);v=rng.normal(size=a.d);v/=np.linalg.norm(v)
        x=rng.normal(size=(a.n,a.d))+.8*c[:,None]*v;y=x@beta+2*c+rng.normal(0,.3,a.n)
        cut=a.n//2;xcal,ycal=x[:cut],y[:cut];x,y=x[cut:],y[cut:]
        estimate=np.linalg.lstsq(xcal,ycal,rcond=None)[0]
        perturb=rng.normal(size=a.d);perturb-=beta*(perturb@beta);perturb/=np.linalg.norm(perturb)
        dirs={'oracle':beta,'noisy_oracle':np.cos(np.pi/8)*beta+np.sin(np.pi/8)*perturb,'split_OLS_proxy':estimate,'random':rng.normal(size=a.d)}
        # Identical augmentation coordinates across direction arms.
        g=rng.normal(size=(len(x),a.d-1));g2=rng.normal(size=g.shape)
        for name,b in dirs.items():
            b=b/np.linalg.norm(b);B=np.linalg.svd(b.reshape(1,-1),full_matrices=True)[2][1:]
            hp=fit(x+g@B,y,g);hm=fit(x-g@B,y,-g);hi=fit(x+g2@B,y,g2)
            estimates={'Single-IVL':hp,'MC2':(hp+hi)/2,'AMC2':(hp+hm)/2,'DA-ERM':np.linalg.lstsq(x+g@B,y,rcond=None)[0],'ERM':np.linalg.lstsq(x,y,rcond=None)[0]}
            for method,h in estimates.items():
                mse=float(np.sum((h-beta)**2));rows.append(dict(seed=s,direction=name,method=method,cos_abs=abs(float(b@beta)),leakage=float(np.sum((B@beta)**2)),coefficient_mse=mse,ncer=mse/(mse+1)))
        pd.DataFrame(rows).to_csv(a.out/'raw.csv',index=False)
    pd.DataFrame(rows).groupby(['direction','method']).agg(ncer_mean=('ncer','mean'),ncer_sem=('ncer','sem'),leakage=('leakage','mean'),n=('seed','size')).to_csv(a.out/'summary.csv')
    print('COMPLETE',a.out)
if __name__=='__main__':main()
