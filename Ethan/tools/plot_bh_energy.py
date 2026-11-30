"""Short-run endpoint energy change and runtime versus theta from benchmark CSV.
Reads existing results only. Requires numpy and matplotlib.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('results/solver_scaling/timings.csv'))
    p.add_argument('--out',type=Path,default=Path('results/solver_scaling/bh_energy_runtime.png'))
    p.add_argument('--n',type=int,default=10000);p.add_argument('--light',action='store_true')
    args=p.parse_args()
    if args.out.suffix.lower()!='.png':p.error('Output must be PNG')
    config=json.loads((args.input.parent/'config.json').read_text(encoding='utf-8'))
    duration=float(config['steps'])*float(config['dt'])
    with args.input.open(newline='',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if int(r['n'])==args.n]
    direct={int(r['seed']):r for r in rows if r['method']=='direct'}
    trees={}
    for r in rows:
        if r['method'].startswith('bh_theta_'):
            key=(float(r['theta']),int(r['seed']))
            if key in trees:raise ValueError('Duplicate theta/seed record')
            trees[key]=r
    thetas=sorted({t for t,s in trees})
    if len(thetas)<2 or not direct:raise ValueError('Need direct and multiple theta values at the selected N')
    seeds=set(direct)
    if any({s for t,s in trees if t==theta}!=seeds for theta in thetas):
        raise ValueError('Seed sets are incomplete or unmatched. Complete the selected N before plotting.')
    def values(row):
        e=abs(float(row['relative_energy_change']))*100
        runtime=float(row['simulation_seconds'])
        if not np.isfinite(e) or not np.isfinite(runtime) or runtime<=0:raise ValueError('Invalid energy or runtime')
        return e,runtime
    dark=not args.light;bg='#08090e' if dark else 'white';fg='#eeeef6' if dark else '#20202a';muted='#bdbdcc' if dark else '#555563'
    cyan='#62d5e8' if dark else '#17899f';pink='#f465b5' if dark else '#c84c93';orange='#ffb968' if dark else '#cf7b22'
    plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':bg,'savefig.facecolor':bg,'text.color':fg,
        'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':muted,
        'font.family':'DejaVu Sans','font.size':11})
    fig,axs=plt.subplots(1,2,figsize=(12,5.8));summary={};reference=np.array([values(direct[s]) for s in sorted(seeds)])
    for col,(ax,color,title,ylabel) in enumerate(zip(axs,[cyan,pink],['Endpoint energy change','Computation time'],
            [r'$|E(T)-E(0)|/|E(0)|\times100$ (%)','Integration computation time (s)'])):
        means=[];low=[];high=[]
        for theta in thetas:
            a=np.array([values(trees[theta,s])[col] for s in sorted(seeds)])
            means.append(float(a.mean()));low.append(float(a.min()));high.append(float(a.max()))
            ax.scatter([theta]*len(a),a,c=color,alpha=.35,s=24,zorder=3)
        means=np.array(means)
        ax.errorbar(thetas,means,yerr=[means-np.array(low),np.array(high)-means],fmt='o-',color=color,capsize=4,linewidth=1.8,label='Barnes–Hut',zorder=4)
        baseline=reference[:,col]
        ax.axhspan(baseline.min(),baseline.max(),color=orange,alpha=.10)
        ax.axhline(baseline.mean(),ls='--',color=orange,linewidth=1.6,label='Direct baseline')
        ax.set(xlabel=r'Opening angle $\theta$',ylabel=ylabel,title=title)
        ax.set_xticks(thetas);ax.set_ylim(bottom=0);ax.grid(alpha=.13);ax.spines[['top','right']].set_visible(False)
        ax.ticklabel_format(axis='y',style='sci',scilimits=(-3,3),useMathText=True)
        ax.legend(facecolor=bg,edgecolor=muted,labelcolor=fg,fontsize=9)
        summary['energy_percent' if col==0 else 'runtime_seconds']=dict(mean=means.tolist(),min=low,max=high,
            direct_mean=float(baseline.mean()),direct_min=float(baseline.min()),direct_max=float(baseline.max()))
    fig.suptitle('Opening angle, energy change and runtime',fontsize=17,fontweight='bold',y=.99)
    fig.text(.5,.89,f'N = {args.n:,} · {len(seeds)} matched particle realizations · {config["steps"]} steps · T = {duration:g} code units',ha='center',color=muted,fontsize=10)
    fig.text(.09,.07,'Markers: means · whiskers: seed min–max · orange band: direct seed range',color=muted,fontsize=9)
    fig.text(.09,.035,'Energy measured only at the initial and final states; this is not maximum drift or a long-term conservation test.',color=muted,fontsize=8.5)
    fig.tight_layout(rect=[0,.12,1,.88]);args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out,dpi=200);plt.close(fig)
    paired=[dict(theta=t,seed=s,tree_over_direct_runtime=values(r)[1]/values(direct[s])[1],
        signed_tree_energy_change=float(r['relative_energy_change']),signed_direct_energy_change=float(direct[s]['relative_energy_change']))
        for (t,s),r in sorted(trees.items())]
    args.out.with_suffix('.data.json').write_text(json.dumps(dict(n=args.n,thetas=thetas,seeds=sorted(seeds),duration=duration,
        dt=config['dt'],eps=config['eps'],steps=config['steps'],summary=summary,paired_results=paired,
        energy='Exact pairwise Plummer potential plus kinetic energy at endpoints, evaluated outside performance timing.',
        caveat='Absolute endpoint energy change can hide intermediate excursions. No maximum/time history or long-term stability claim. Direct also has integration error; changing theta does not isolate all numerical errors.',
        runtime='Same fixed integration workload; includes force construction, packing, traversal and integration updates; excludes compilation, diagnostics and writing.'),indent=2),encoding='utf-8')
    print('Saved:',args.out.resolve());print('Short-run duration:',duration,'code units')


if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError) as error:raise SystemExit(str(error))
