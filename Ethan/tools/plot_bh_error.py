"""Empirical native Barnes-Hut acceleration error versus theta from saved CSV.
Requires numpy and matplotlib; no simulations are run.
"""
import argparse,csv,json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator,FuncFormatter,NullFormatter


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=Path('results/solver_scaling/timings.csv'))
    p.add_argument('--out',type=Path,default=Path('results/solver_scaling/bh_force_error.png'))
    p.add_argument('--n',type=int,default=10000)
    p.add_argument('--light',action='store_true')
    args=p.parse_args()
    if args.out.suffix.lower()!='.png':p.error('Output must end in .png')
    with args.input.open(newline='',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r.get('method','').startswith('bh_theta_') and int(r['n'])==args.n]
    if not rows:raise ValueError(f'No Barnes-Hut records for N={args.n}. Use --n with a completed count.')
    fields=['initial_force_median_relative_error','initial_force_p95_relative_error']
    cases={}
    for r in rows:
        theta=float(r['theta']);seed=int(r['seed']);values=[float(r[k]) for k in fields]
        if theta<=0 or not np.isfinite(theta) or any(v<=0 or not np.isfinite(v) for v in values):
            raise ValueError('Need positive finite theta and measured errors for logarithmic axes.')
        if values[0]>values[1]+1e-12:raise ValueError('Median exceeds p95; check input.')
        if (theta,seed) in cases:raise ValueError('Duplicate theta/seed record.')
        cases[theta,seed]=values
    thetas=sorted({t for t,s in cases});seed_sets=[{s for t,s in cases if t==theta} for theta in thetas]
    if len(thetas)<2:raise ValueError('Need at least two measured opening angles.')
    if any(seeds!=seed_sets[0] for seeds in seed_sets):
        raise ValueError('Opening angles have different completed seeds. Complete the matched subset before plotting.')
    dark=not args.light;bg='#08090e' if dark else '#ffffff';fg='#eeeef6' if dark else '#20202a';muted='#bdbdcc' if dark else '#555563'
    colors=['#62d5e8','#f465b5'] if dark else ['#1689a3','#c84c93']
    plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':bg,'savefig.facecolor':bg,'text.color':fg,
        'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,'axes.edgecolor':muted,
        'font.family':'DejaVu Sans','font.size':11})
    fig,ax=plt.subplots(figsize=(9.5,6.2));summary={}
    for j,(field,label,color,marker) in enumerate(zip(fields,['Median particle error','95th-percentile particle error'],colors,['o','^'])):
        means=[];low=[];high=[]
        for theta in thetas:
            values=[v[j] for (t,s),v in cases.items() if t==theta]
            means.append(float(np.mean(values)));low.append(min(values));high.append(max(values))
            ax.scatter([theta]*len(values),values,color=color,s=25,alpha=.35,marker=marker,zorder=3)
        means=np.array(means)
        ax.errorbar(thetas,means,yerr=[means-np.array(low),np.array(high)-means],fmt=marker+'-',
            color=color,markersize=6,linewidth=1.8,capsize=4,label=label,zorder=4)
        summary[field]=dict(mean_across_seeds=means.tolist(),min_across_seeds=low,max_across_seeds=high)
    ax.set(xscale='log',yscale='log',xlabel=r'Opening angle $\theta$',ylabel='Relative acceleration error versus direct')
    ax.xaxis.set_major_locator(FixedLocator(thetas));ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:g}'))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_title('Barnes–Hut force accuracy',loc='left',fontsize=17,fontweight='bold',pad=29)
    ax.text(0,1.025,f'Initial isolated galaxy · N = {args.n:,} · {len(seed_sets[0])} matched particle realizations',transform=ax.transAxes,color=muted,fontsize=10)
    ax.spines[['top','right']].set_visible(False);ax.grid(which='major',alpha=.16);ax.grid(which='minor',alpha=.055)
    ax.legend(loc='upper left',facecolor=bg,edgecolor=muted,labelcolor=fg,fontsize=10)
    fig.text(.11,.065,'Markers: mean of each seed’s particle statistic · whiskers: min–max across seeds',color=muted,fontsize=9)
    fig.text(.11,.035,'Same particle arrays and Plummer softening for direct and tree forces; measured points, no fitted law.',color=muted,fontsize=8.5)
    fig.tight_layout(rect=[0,.105,1,.96]);args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out,dpi=200);plt.close(fig)
    audit=dict(input=str(args.input.resolve()),output=str(args.out.resolve()),n=args.n,thetas=thetas,seeds=sorted(seed_sets[0]),statistics=summary,
        per_particle_error='norm(a_tree - a_direct) / max(norm(a_direct), 1e-12)',
        aggregation='First median and p95 across particles within each seed; then arithmetic mean of those statistics across seeds. Whiskers are seed min-max, not confidence intervals or the particle percentile interval.',
        scope='Initial-state native Barnes-Hut force approximation with matched Plummer softening. Not evolved trajectories, integration error, unsoftened-force error, equilibrium or observational validation.',
        unavailable_statistics='Mean, p99 and maximum particle errors were not saved by this benchmark and are not inferred.',
        note='Lines connect measured values. No theoretical slope or error bound is inferred from four opening angles.')
    args.out.with_suffix('.data.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print('Saved:',args.out.resolve());print('Opening angles:',thetas,'Seeds:',sorted(seed_sets[0]))


if __name__=='__main__':
    try:main()
    except (OSError,KeyError,ValueError) as error:raise SystemExit(str(error))
