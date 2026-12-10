"""Matched-law, equal-budget controls with explicit objective ablations."""
from pathlib import Path
import argparse, os, sys, json, time, hashlib
import numpy as np
import pandas as pd
import torch
from scipy.stats import wilcoxon

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--repo',type=Path,default=Path(__file__).resolve().parents[4])
    p.add_argument('--loss',choices=['projected','legacy','erm'],default='projected')
    p.add_argument('--out',type=Path,default=Path(__file__).resolve().parents[4]/'paper_revision/results')
    p.add_argument('--seeds',type=int,default=10);p.add_argument('--n',type=int,default=5000)
    p.add_argument('--epochs',type=int,default=40);p.add_argument('--budgets',type=int,nargs='+',default=[1,2,5,10])
    a=p.parse_args();a.repo=a.repo.resolve();a.out=a.out.resolve();a.out.mkdir(parents=True,exist_ok=True)
    if min(a.budgets)<1 or a.seeds<1 or a.n<1 or a.epochs<1:raise ValueError('positive budgets/seeds/n/epochs required')
    sys.path.insert(0,str(a.repo));os.chdir(a.repo)
    from src.sem.real.cmnist import ColoredDigitsSEM
    from src.data_augmentors.real.cmnist import Jitter
    from src.regressors.ivl import GeneralizedMomentMethodIVlike
    from src.regressors.erm import GradientDescentERM
    from src.regressors.utils import device
    from loguru import logger
    logger.remove();torch.set_num_threads(4)
    dev=device();jitter=Jitter(.5,.5,.5,.5)
    def seed(s):np.random.seed(s);torch.manual_seed(s)
    seed(42);xt,yt,ft,ct=ColoredDigitsSEM(train=False)(N=-1)
    xt_tensor=torch.tensor(xt.reshape(len(xt),-1),dtype=torch.float32,device=dev)
    manifest={**vars(a),'repo':str(a.repo),'out':str(a.out),'alpha':.1,'lr':.001,'batch':128,'torch':torch.__version__,'device':str(dev),'test_seed':42,'seed_start':42,'pairing':'Beta: p -> 2-p for b,c,s; h -> -h. Lognormal: log(p) -> -log(p).','code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    for rel in ['src/regressors/ivl.py','src/data_augmentors/real/cmnist.py','src/sem/real/cmnist.py']:
        manifest[rel]=hashlib.sha256((a.repo/rel).read_bytes()).hexdigest()
    manifest_path=a.out/'manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())!=manifest:raise ValueError('Output belongs to another configuration; use a new --out')
    manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf8')
    rows=[];diagnostics=[]
    for s in range(42,42+a.seeds):
        seed(s);x,y,_,_=ColoredDigitsSEM(train=True)(N=a.n)
        for law in ['beta','lognormal']:
            cache=a.out/f'predictions_{s}_{law}.npz'
            if cache.exists():
                old=np.load(cache);preds={k:old[k] for k in old.files if not k.startswith('seconds_')};times={k[8:]:float(old[k]) for k in old.files if k.startswith('seconds_')}
            else:preds={};times={}
            def params(k,role):
                rng=np.random.default_rng(np.random.SeedSequence([s,10000,k,role]))
                if law=='beta':return np.column_stack([.5+rng.beta(2,2,(a.n,3)),rng.beta(2,2,a.n)-.5])
                return np.column_stack([np.exp(rng.normal(0,.2,(a.n,3))),rng.uniform(-.5,.5,a.n)])
            mc=[];amc=[]
            for k in range((max(a.budgets)+1)//2):
                plus=params(k,0);minus=plus.copy()
                minus[:,:3]=2-plus[:,:3] if law=='beta' else 1/plus[:,:3];minus[:,3]=-plus[:,3]
                for role,par in [('plus',plus),('independent',params(k,1)),('minus',minus)]:
                    key=f'{k}_{role}'
                    if key not in preds:
                        start=time.perf_counter();gx=[];g=[]
                        for im,ps in zip(x,par):
                            out,codes=jitter._forward_with_params(torch.tensor(im),*map(float,ps));gx.append(out.numpy());g.append(codes)
                        seed(s)
                        if a.loss=='erm':
                            model=GradientDescentERM(model='cmnist')
                            model.fit(X=np.stack(gx),y=y,epochs=a.epochs,batch=128,lr=.001)
                        else:
                            model=GeneralizedMomentMethodIVlike(model='cmnist',alpha=.1,loss_mode=a.loss)
                            model.fit(X=x,y=y,G=np.asarray(g),GX=np.stack(gx),epochs=a.epochs,batch=128,lr=.001)
                        model.f.eval()
                        with torch.no_grad():preds[key]=model.f(xt_tensor).cpu().numpy()
                        times[key]=time.perf_counter()-start
                        temp=cache.with_suffix('.tmp.npz')
                        np.savez_compressed(temp,**preds,**{'seconds_'+k:np.asarray(v) for k,v in times.items()})
                        temp.replace(cache)
                        print(f'seed={s} law={law} member={key} seconds={times[key]:.1f}',flush=True)
                mc.extend([f'{k}_plus',f'{k}_independent']);amc.extend([f'{k}_plus',f'{k}_minus'])
            for mode,keys in [('MC',mc),('AMC',amc)]:
                for m in a.budgets:
                    q=np.mean([preds[k] for k in keys[:m]],axis=0);pred=(q>.5).astype(int);risk=float(np.mean((pred-yt)**2))
                    rows.append(dict(seed=s,law=law,objective=a.loss,coupling=mode,M=m,ncer=(risk-.25)/risk if risk>0 else np.nan,int_accuracy=float(np.mean(pred==ft)),brier_causal=float(np.mean((q-ft)**2)),fit_seconds=sum(times[k] for k in keys[:m])))
            pd.DataFrame(rows).to_csv(a.out/'raw.csv',index=False)
    d=pd.DataFrame(rows);d.groupby(['law','coupling','M']).agg(ncer_mean=('ncer','mean'),ncer_sem=('ncer','sem'),accuracy_mean=('int_accuracy','mean'),n=('seed','size')).to_csv(a.out/'summary.csv')
    tests=[]
    for (law,m),g in d[d.M>1].groupby(['law','M']):
        wide=g.pivot(index='seed',columns='coupling',values='ncer');delta=wide.AMC-wide.MC;rng=np.random.default_rng(123)
        bs=delta.to_numpy()[rng.integers(0,len(delta),(10000,len(delta)))].mean(1)
        tests.append(dict(law=law,M=int(m),n=len(delta),delta=delta.mean(),lo=np.quantile(bs,.025),hi=np.quantile(bs,.975),p=1. if np.all(delta==0) else wilcoxon(delta).pvalue))
    t=pd.DataFrame(tests)
    if len(t):
        idx=t.sort_values('p').index;t.loc[idx,'p_holm']=np.minimum(1,np.maximum.accumulate(t.loc[idx,'p'].to_numpy()*np.arange(len(t),0,-1)));t.to_csv(a.out/'paired_tests.csv',index=False)
    print('COMPLETE',a.out,flush=True)
if __name__=='__main__':main()

