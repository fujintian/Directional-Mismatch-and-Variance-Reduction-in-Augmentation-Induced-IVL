"""Publication plots from completed results only; no training or raw-data edits.

Default: four task-specific direction/budget figures plus complete baselines.
Optional --mode legacy retains the previous plotting entry point.
"""
from pathlib import Path
import argparse, hashlib, json, re, subprocess, sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

if __package__:
    from .audit_panel_alignment import require_matplotlib_panel_alignment
else:
    from audit_panel_alignment import require_matplotlib_panel_alignment

TASKS={
 'linear':('Linear SEM','linear_simulation/final/baseline/raw.csv','linear_simulation/final/direction/raw.csv',['run_seed','experiment']),
 'optical':('Optical Device','optical_device/final/augmentation/raw.csv','optical_device/final/direction/raw.csv',['dataset']),
 'cmnist_legacy':('Colored-MNIST (historical)','colored_mnist/final/main/raw.csv','colored_mnist/final/direction/raw.csv',['seed']),
 'ihdp':('IHDP-derived','ihdp/formal/main_raw.csv','ihdp/formal/direction_raw.csv',['replication']),
}
COLORS={'ERM':'#929AA2','DA+ERM':'#7C8B9A','DA+MC-ERM':'#A5ACB3','IVL-Fixed':'#404A54','IVL-CV':'#9374AA','IVL-LCV':'#AE925D','IVL-CC':'#6B8C61','MC':'#087E8B','AMC':'#C5526B','DA+IV':'#B89A70'}
def label(m):
    return {'DA+AR-CV':'Anchor-CV','DA+Anchor-CV':'Anchor-CV','DA+DRIG-CV':'DRIG-CV','DA+SpecDec-CV':'SpecDec-CV'}.get(m,m.replace('DA+IVL-','IVL-').replace('IVL-MC','MC').replace('IVL-AMC','AMC').replace('-Fixed','') if 'MC' in m else m.replace('DA+IVL-','IVL-'))
def color(m):
    t=label(m)
    return COLORS.get('AMC' if t.startswith('AMC') else 'MC' if t.startswith('MC') else t,'#9BA5AE')
def summarize(df,keys):
    return df.groupby(keys,sort=False).ncer.agg(['mean','sem','count']).reset_index()
def save(fig,out,name,source):
    fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(out/f'{name}.alignment.json'),tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(out / f'{name}.pdf', facecolor='white')
    fig.savefig(out / f'{name}.svg', facecolor='white')
    fig.savefig(out / f'{name}.png', dpi=600, facecolor='white')
    source.to_csv(out/f'{name}.source.csv',index=False,encoding='utf-8-sig')
    plt.close(fig)
def axes_style(ax,title,ylabel='nCER'):
    ax.set_title(title,loc='left',fontweight='bold',pad=9)
    ax.set_ylabel(ylabel)
    ax.grid(axis='y',color='#E6E9EC',lw=.45,zorder=0)
    ax.tick_params(length=3,width=.6)
def series(ax,x,mean,sem,label_,c,ls='-',marker='o'):
    ax.errorbar(x,mean,yerr=sem,color=c,label=label_,linestyle=ls,marker=marker,
                linewidth=1.15,markersize=3.5,elinewidth=.65,capsize=1.8,zorder=3)
def task_figure(task,main,direction,out):
    title,_,_,unit=TASKS[task]
    # Average technical repeats inside each optical dataset first.
    units=direction.groupby(unit+['method','theta'],as_index=False).ncer.mean()
    ds=summarize(units,['method','theta'])
    ds['x']=ds.theta*180/np.pi if task in ['linear','ihdp'] else np.sin(ds.theta)**2
    fig,axs=plt.subplots(1,2,figsize=(6.667,3.6))
    fig.subplots_adjust(left=.085,right=.98,bottom=.34,top=.85,wspace=.32)
    selected=['ERM','DA+ERM','DA+IVL-Fixed','DA+IVL-MC5-Fixed','DA+IVL-AMC5-Fixed','DA+IVL-MC5','DA+IVL-AMC5']
    for m in selected:
        g=ds[ds.method==m].sort_values('x')
        if len(g):series(axs[0],g.x,g['mean'],g['sem'],label(m),color(m),'--' if m in ['ERM','DA+ERM'] else '-', 's' if 'AMC' in m else 'o')
    axes_style(axs[0],'a  Direction mismatch')
    axs[0].set_xlabel('Rotation angle (degrees)' if task in ['linear','ihdp'] else 'Unsafe mixture weight')
    axs[0].set_xticks([0,30,60,90] if task in ['linear','ihdp'] else [0,.25,.5,.75,1])
    axs[0].legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,fontsize=6.5,handlelength=1.6,columnspacing=.8)
    ms=summarize(main,['method'])
    for family in ['MC','AMC']:
        g=ms[ms.method.str.match(r'DA\+IVL-'+family+r'\d+(?:-Fixed)?$')].copy()
        g['M']=g.method.str.extract(f'{family}(\\d+)')[0].astype(int)
        g=g.sort_values('M');series(axs[1],g.M,g['mean'],g['sem'],family+'-IVL',COLORS[family],marker='s' if family=='AMC' else 'o')
    for m in ['DA+IVL-Fixed','DA+IVL-CV','DA+IVL-LCV','DA+IVL-CC']:
        g=ms[ms.method==m]
        if len(g):
            # Reference lines are single-member measurements, not additional fits.
            y=float(g['mean'].iloc[0]);e=float(g['sem'].iloc[0])
            axs[1].axhline(y,color=color(m),ls='--',lw=.85,label=label(m))
            axs[1].errorbar([9.7],[y],yerr=[e],fmt='none',color=color(m),elinewidth=.65,capsize=1.8)
    axes_style(axs[1],'b  Finite augmentation budget')
    axs[1].set_xlabel('Fitted members M');axs[1].set_xticks([2,5,10]);axs[1].set_xlim(1.4,10.6)
    axs[1].legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,fontsize=6.5,handlelength=1.6,columnspacing=.8)
    fig.suptitle(title,fontsize=10,fontweight='bold',y=.98)
    export=pd.concat([ds.assign(panel='direction'),ms.assign(panel='budget')],ignore_index=True)
    save(fig,out,f'{task}_results',export)
    return ds
def all_baselines(frames,out):
    fig,axs=plt.subplots(2,2,figsize=(6.667,6.8))
    fig.subplots_adjust(left=.18,right=.98,bottom=.07,top=.94,hspace=.3,wspace=.66)
    exports=[]
    for i,(task,df) in enumerate(frames.items()):
        ax=axs.flat[i];g=summarize(df,['method']).sort_values('mean')
        y=np.arange(len(g));
        for k,(_,r) in enumerate(g.iterrows()):ax.errorbar(r['mean'],k,xerr=r['sem'],fmt='s' if 'AMC' in r.method else 'o',color=color(r.method),markersize=3.4,capsize=1.5,elinewidth=.65)
        ax.set_yticks(y,[label(m) for m in g.method],fontsize=6.8);ax.invert_yaxis()
        ax.set_xlabel('nCER (mean +/- SEM)');ax.grid(axis='x',color='#E6E9EC',lw=.45)
        ax.set_title(chr(97+i)+'  '+TASKS[task][0],loc='left',fontsize=8,fontweight='bold',pad=7)
        exports.append(g.assign(task=task))
    save(fig,out,'all_baselines',pd.concat(exports,ignore_index=True))
def paired_gain(task,direction):
    unit=TASKS[task][3]
    d=direction.groupby(unit+['theta','method']).ncer.mean().unstack('method')
    records=[]
    for m in d.columns:
        if m=='DA+ERM':continue
        delta=(d[m]-d['DA+ERM']).rename('ncer').reset_index()
        delta['method']=m;records.append(delta)
    return summarize(pd.concat(records),['method','theta'])
def gains(directions,out):
    fig,axs=plt.subplots(2,2,figsize=(6.667,6.1));fig.subplots_adjust(left=.14,right=.98,bottom=.19,top=.94,hspace=.85,wspace=.55)
    exports=[]
    for i,(task,d) in enumerate(directions.items()):
        ax=axs.flat[i];g=paired_gain(task,d);g['x']=g.theta*180/np.pi if task in ['linear','ihdp'] else np.sin(g.theta)**2
        for m in ['DA+IVL-Fixed','DA+IVL-MC5-Fixed','DA+IVL-AMC5-Fixed','DA+IVL-MC5','DA+IVL-AMC5']:
            t=g[g.method==m].sort_values('x')
            if len(t):series(ax,t.x,t['mean'],t['sem'],label(m),color(m),marker='s' if 'AMC' in m else 'o')
        ax.axhline(0,color='#999999',ls=':',lw=.7)
        axes_style(ax,chr(97+i)+'  '+TASKS[task][0],'nCER difference vs DA+ERM')
        ax.set_xlabel('Rotation angle (degrees)' if task in ['linear','ihdp'] else 'Unsafe mixture weight')
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=3,fontsize=6.5,handlelength=1.4)
        exports.append(g.assign(task=task))
    save(fig,out,'direction_paired_gains',pd.concat(exports,ignore_index=True))
def objective_curves(controls,out):
    fig,axs=plt.subplots(1,2,figsize=(6.667,3.7));fig.subplots_adjust(left=.085,right=.98,bottom=.38,top=.9,wspace=.3)
    records=[]
    for objective in ['projected','legacy','erm']:
        d=pd.read_csv(controls/objective/'raw.csv');d['objective']=objective;records.append(d)
    data=pd.concat(records,ignore_index=True)
    # Accept current raw schema only; never silently choose a metric.
    dist='distribution' if 'distribution' in data else 'law'
    budget='M' if 'M' in data else 'm'
    coupling='coupling'
    g=data.groupby([dist,'objective',coupling,budget]).ncer.agg(['mean','sem','count']).reset_index()
    for i,law in enumerate(['beta','lognormal']):
        ax=axs[i]
        for obj,c in [('projected','#087E8B'),('legacy','#B08569'),('erm','#778491')]:
            for couple in ['mc','amc']:
                t=g[(g[dist].str.lower()==law)&(g.objective==obj)&(g[coupling].str.lower()==couple)].sort_values(budget)
                if len(t):series(ax,t[budget],t['mean'],t['sem'],{'projected':'Projected','legacy':'Legacy','erm':'DA-ERM'}[obj]+' / '+couple.upper(),c,'-' if couple=='mc' else '--','o' if couple=='mc' else 's')
        axes_style(ax,chr(97+i)+'  '+law.capitalize());ax.set_xlabel('Fitted members M');ax.set_xticks([1,2,5,10])
        ax.legend(loc='upper center',bbox_to_anchor=(.5,-.27),ncol=2,fontsize=6.2,handlelength=1.4)
    save(fig,out,'objective_budget',g)
def main():
    here = Path(__file__).resolve().parent
    repo = here.parents[1]
    packaged_data = repo / 'evidence/four_experiments'
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--artifacts',type=Path,default=repo/'artifacts')
    p.add_argument('--paper-data',type=Path,default=packaged_data if packaged_data.is_dir() else None)
    p.add_argument('--results', type=Path, help='Matched-control and nested results; defaults to ARTIFACTS/paper_revision_v2.')
    p.add_argument('--results-root', type=Path, help='Curated CSV directory for paper mode.')
    p.add_argument('--out',type=Path)
    p.add_argument('--mode',choices=['paper','legacy'],default='paper')
    a=p.parse_args();out = (a.out or a.artifacts / 'replots' / a.mode).resolve()
    results = a.results or a.artifacts / 'paper_revision_v2'
    if a.mode=='legacy':
        scripts = [here / 'plot_data.py', here / 'plot_nested.py']
        for s in scripts:
            if not s.exists():p.error(f'Legacy plotting helper unavailable: {s}. Use --mode paper for new figures.')
        for f in [results/'controls'/obj/'raw.csv' for obj in ['projected','legacy','erm']]+[results/'nested/raw.csv']:
            if not f.is_file():p.error(f'Missing input: {f}')
        for obj in ['projected','legacy','erm']:subprocess.run([sys.executable,str(scripts[0]),'--results',str(results/'controls'/obj),'--out',str(out/obj)],check=True)
        subprocess.run([sys.executable,str(scripts[1]),'--input',str(results/'nested/raw.csv'),'--out',str(out/'nested')],check=True)
        return
    paths={}
    for task,(_,raw,direction,_) in TASKS.items():
        paths[(task,'main')]=(a.paper_data/f'{task}_raw.csv') if a.paper_data else a.artifacts/raw
        paths[(task,'direction')]=(a.paper_data/f'{task}_direction_raw.csv') if a.paper_data else a.artifacts/direction
    controls=(a.paper_data.parent/'controls') if a.paper_data else results/'controls'
    if a.results_root:
        directories = {
            'linear': 'simulation/linear', 'optical': 'real/optical_device',
            'cmnist_legacy': 'real/colored_mnist', 'ihdp': 'real/ihdp',
        }
        paths = {
            (task, kind): a.results_root / directory / kind / 'raw.csv'
            for task, directory in directories.items()
            for kind in ('main', 'direction')
        }
        controls = a.results_root / 'real/colored_mnist/matched_controls'
    control_paths=[controls/obj/'raw.csv' for obj in ['projected','legacy','erm']]
    for f in list(paths.values())+control_paths:
        if not f.is_file():p.error(f'Missing input: {f}')
    out.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':8,'axes.titlesize':8.5,'axes.labelsize':8,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'legend.frameon':False,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.6,'pdf.fonttype':42,'svg.fonttype':'none'})
    frames={};directions={};manifest=[];summaries=[]
    for task in TASKS:
        frames[task]=pd.read_csv(paths[(task,'main')]);directions[task]=pd.read_csv(paths[(task,'direction')])
        for kind in ['main','direction']:
            f=paths[(task,kind)];d=frames[task] if kind=='main' else directions[task]
            assert d.ncer.notna().all() and np.isfinite(d.ncer).all()
            manifest.append({'task':task,'kind':kind,'path':str(f.resolve()),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'rows':len(d),'methods':sorted(d.method.unique())})
        summaries.append(task_figure(task,frames[task],directions[task],out).assign(task=task))
    all_baselines(frames,out);gains(directions,out)
    objective_curves(controls,out)
    pd.concat(summaries,ignore_index=True).to_csv(out/'direction_summary.csv',index=False)
    for f in control_paths:
        manifest.append({'task':'cmnist_matched','kind':f.parent.name,'path':str(f.resolve()),'sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'rows':len(pd.read_csv(f))})
    (out/'source_manifest.json').write_text(json.dumps({'sources':manifest,'uncertainty':'mean +/- SEM; optical technical repeats averaged within dataset','line_policy':'Lines join measured theta or M only; single-member baselines are horizontal references. Categorical methods use dots.','main_direction_subset':'ERM, DA+ERM, Fixed, MC5 and AMC5 where available; all direction methods retained in CSV summaries','baseline_coverage':'All 68 method rows shown in all_baselines; no excluded main records.'},ensure_ascii=False,indent=2),encoding='utf8')
    print('Figures and source data:',out)
if __name__=='__main__':main()
