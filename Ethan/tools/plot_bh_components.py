"""Plot measured fast Barnes-Hut phase timings from the saved benchmark CSV.
Requires numpy and matplotlib. Does not run simulations.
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
    p.add_argument('--out',type=Path,default=Path('results/solver_scaling/bh_component_scaling.png'))
    p.add_argument('--theta',type=float,default=.7)
    p.add_argument('--light',action='store_true')
    args=p.parse_args()
    if args.out.suffix.lower()!='.png':p.error('Output must end in .png')
    if not 0<args.theta<=1:p.error('Theta must be between 0 and 1')
    with args.input.open(newline='',encoding='utf-8-sig') as f:
        rows=[]
        for r in csv.DictReader(f):
            if r.get('method','').startswith('bh_theta_') and np.isclose(float(r['theta']),args.theta,atol=1e-12,rtol=0):rows.append(r)
    if not rows:raise ValueError(f'No native fast Barnes-Hut measurements at theta={args.theta:g} in {args.input}')
    stages=['build','packing','traversal','total_force']
    labels=['Tree construction','Packing arrays','Compiled traversal','Total force evaluation']
    cases={}
    for r in rows:
        n,seed,calls=int(r['n']),int(r['seed']),int(r['force_calls'])
        if n<=0 or calls<=0:raise ValueError('Invalid count or force-call count')
        if (n,seed) in cases:raise ValueError(f'Duplicate N/seed: {n}/{seed}')
        values={s:float(r[s+'_seconds'])/calls for s in stages+['cleanup']}
        if any(not np.isfinite(v) or v<0 for v in values.values()):raise ValueError('Invalid timing value')
        if any(values[s]<=0 for s in stages):raise ValueError('A plotted timing is zero; cannot put it on a logarithmic axis')
        if values['total_force']+1e-9 < sum(values[s] for s in ['build','packing','traversal','cleanup']):
            raise ValueError('Phase timings exceed inclusive total; check input definitions.')
        cases[n,seed]=values
    ns=sorted({n for n,seed in cases})
    if len(ns)<2:raise ValueError('Need at least two measured particle counts for scaling curves')
    seed_counts=[sum(count==n for count,seed in cases) for n in ns]
    dark=not args.light
    bg='#08090e' if dark else 'white';fg='#eeeef6' if dark else '#20202a';muted='#bdbdcc' if dark else '#555563'
    colors=['#62d5e8','#ffb968','#f465b5','#eeeef6'] if dark else ['#158aa3','#ce7b23','#c84c93','#33333f']
    plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':bg,'savefig.facecolor':bg,'text.color':fg,
        'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':muted,
        'font.family':'DejaVu Sans','font.size':11})
    fig,ax=plt.subplots(figsize=(9.5,6.2));record={}
    for stage,label,color in zip(stages,labels,colors):
        mean=[];low=[];high=[]
        for n in ns:
            values=[row[stage] for (count,seed),row in cases.items() if count==n]
            mean.append(float(np.mean(values)));low.append(min(values));high.append(max(values))
            ax.scatter([n]*len(values),values,s=22,color=color,alpha=.30,zorder=3)
        mean=np.array(mean)
        ax.errorbar(ns,mean,yerr=[mean-np.array(low),np.array(high)-mean],
            fmt='o--' if stage=='total_force' else 'o-',color=color,
            markersize=5.5,linewidth=1.7,capsize=4,label=label,zorder=4)
        record[stage]=dict(mean_seconds=mean.tolist(),min_seconds=low,max_seconds=high)
    ax.set(xscale='log',yscale='log',xlabel='Particles in one galaxy, N',ylabel='Seconds per force evaluation')
    ax.set_title('Where Barnes–Hut spends its time',loc='left',fontsize=17,pad=29,fontweight='bold')
    seeds=f'{seed_counts[0]} particle realizations per N' if len(set(seed_counts))==1 else 'completed particle realizations; counts vary by N'
    ax.text(0,1.025,f'Fast implementation · θ = {args.theta:g} · mean across {seeds}',
        transform=ax.transAxes,color=muted,fontsize=10)
    ax.grid(which='major',alpha=.16);ax.grid(which='minor',alpha=.055)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper left',facecolor=bg,edgecolor=muted,labelcolor=fg,fontsize=10)
    fig.text(.11,.065,'Faint points: individual seeds · whiskers: min–max · lines connect measured means',color=muted,fontsize=9)
    fig.text(.11,.035,'Total includes packed-array cleanup and timer overhead; no compilation, integration updates or file I/O.',color=muted,fontsize=8.5)
    fig.tight_layout(rect=[0,.105,1,.96]);args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out,dpi=200);plt.close(fig)
    audit=dict(input=str(args.input.resolve()),output=str(args.out.resolve()),theta=args.theta,
        metric='Phase seconds summed over timed force calls, divided by force_calls within each run; then arithmetic mean over seeds.',
        n=ns,seed_counts=seed_counts,stages=record,
        cleanup_mean_seconds=[float(np.mean([v['cleanup'] for (count,seed),v in cases.items() if count==n])) for n in ns],
        definitions=dict(build='Native Python octree assembly, including masses and centers of mass.',
            packing='Native flattening into arrays plus temporary Python tree/object cleanup, excluding nested build.',
            traversal='Native compiled Barnes-Hut monopole traversal and acceleration calculation.',
            total_force='Inclusive native force call with instrumenting wrapper, packed-array cleanup and timer overhead; not total integration time.'),
        note='No fitted curves or inferred asymptotic slopes. The total is inclusive, not a separate additive phase.')
    args.out.with_suffix('.data.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('Saved:',args.out.resolve());print('N:',ns,'Realizations per N:',seed_counts)


if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError) as error:raise SystemExit(str(error))
