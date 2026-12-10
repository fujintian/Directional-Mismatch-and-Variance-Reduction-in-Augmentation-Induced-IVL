"""Single entry point. Default: corrected controls + objective ablation + diagnostics.
Does not generate figures. Resume by rerunning the same command.
"""
from pathlib import Path
import argparse,subprocess,sys,os
ROOT=Path(__file__).resolve().parent
REAL=ROOT/'src/experiments/real/additional_code'
SIMULATION=ROOT/'src/experiments/simulation/additional_code'
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=['all','controls','nested','directions','verify'],default='all')
    p.add_argument('--smoke',action='store_true',help='Tiny pipeline check, not paper evidence')
    p.add_argument('--out',type=Path)
    p.add_argument('--seeds',type=int,default=10)
    p.add_argument('--budgets',type=int,nargs='+',default=[1,2,5,10])
    p.add_argument('--objectives',nargs='+',choices=['projected','legacy','erm'],default=['projected','legacy','erm'])
    a=p.parse_args();os.chdir(ROOT)
    out=(a.out or ROOT/'artifacts'/('paper_revision_smoke' if a.smoke else 'paper_revision_v2')).resolve();out.mkdir(parents=True,exist_ok=True)
    def run(name,*args):
        subprocess.run([sys.executable,str(name),*map(str,args)],cwd=ROOT,check=True)
    run(REAL/'verify_revision.py')
    if a.stage=='verify':return
    if a.stage in ['all','controls']:
        for objective in a.objectives:
            run(REAL/'run_controls_v2.py','--repo',ROOT,'--out',out/'controls'/objective,'--loss',objective,'--seeds',1 if a.smoke else a.seeds,'--n',64 if a.smoke else 5000,'--epochs',1 if a.smoke else 40,'--budgets',*([1,2] if a.smoke else a.budgets))
        import pandas as pd
        frames=[pd.read_csv(out/'controls'/o/'raw.csv') for o in a.objectives]
        combined=pd.concat(frames,ignore_index=True);combined.to_csv(out/'controls_all.csv',index=False)
        combined.groupby(['objective','law','coupling','M']).agg(ncer_mean=('ncer','mean'),ncer_sem=('ncer','sem'),accuracy_mean=('int_accuracy','mean'),fit_seconds=('fit_seconds','mean'),n=('seed','size')).to_csv(out/'controls_summary.csv')
    if a.stage in ['all','nested']:
        run(SIMULATION/'run_nested_linear.py','--datasets',2 if a.smoke else 30,'--draws',4 if a.smoke else 100,'--out',out/'nested')
    if a.stage in ['all','directions']:
        run(SIMULATION/'run_direction_validation.py','--seeds',2 if a.smoke else 50,'--n',64 if a.smoke else 2048,'--d',4 if a.smoke else 32,'--out',out/'directions')
    print('FINISHED:',out,'\nNo figures generated; run python -m src.figure_plot.plot_data separately.')
if __name__=='__main__':main()
