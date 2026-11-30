"""Plot direct-summation scaling from benchmark_solver_batch.py timings.csv.
Reads saved timings only. Requires numpy and matplotlib.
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
    p.add_argument('--out',type=Path,default=Path('results/solver_scaling/direct_scaling.png'))
    p.add_argument('--light',action='store_true',help='White background like the original reference')
    args=p.parse_args()
    if args.out.suffix.lower()!='.png':p.error('Output must be a .png file')
    with args.input.open(newline='',encoding='utf-8-sig') as f:
        rows=[r for r in csv.DictReader(f) if r.get('method')=='direct']
    if not rows:raise ValueError('No direct-summation records in this CSV.')
    cases={};points=[]
    for r in rows:
        key=(int(r['n']),int(r['seed']))
        if key in cases:raise ValueError(f'Duplicate count/seed record: {key}')
        calls=int(r['force_calls']);seconds=float(r['direct_seconds'])
        if calls<=0 or not np.isfinite(seconds) or seconds<=0:raise ValueError('Invalid force timing')
        # This measures the kernel itself, not integration, diagnostics, or saving.
        value=seconds/calls;cases[key]=value;points.append((key[0],key[1],value))
    ns=np.array(sorted({n for n,seed in cases}),dtype=float)
    if len(ns)<2:raise ValueError('Need at least two distinct particle counts to fit scaling.')
    means=[];low=[];high=[];counts=[]
    for n in ns:
        a=np.array([v for (count,seed),v in cases.items() if count==n])
        means.append(a.mean());low.append(a.min());high.append(a.max());counts.append(len(a))
    means=np.array(means);low=np.array(low);high=np.array(high)
    # Equal weight per particle count; fit log(mean time), not every seed as a
    # separate size. Do not invent a confidence interval from three size samples.
    exponent,logA=np.polyfit(np.log(ns),np.log(means),1)
    A=float(np.exp(logA))
    # Best normalization of a fixed N^2 line in log space, using the same data.
    B=float(np.exp(np.mean(np.log(means)-2*np.log(ns))))
    xx=np.geomspace(ns.min(),ns.max(),200)
    bg='#ffffff' if args.light else '#08090e'
    fg='#20202a' if args.light else '#eeeef6'
    muted='#555563' if args.light else '#bdbdcc'
    measured='#1679b5' if args.light else '#62d5e8'
    fitted='#d95086' if args.light else '#f465b5'
    reference='#777783' if args.light else '#a0a0b3'
    plt.rcParams.update({'figure.facecolor':bg,'axes.facecolor':bg,'savefig.facecolor':bg,
        'text.color':fg,'axes.labelcolor':muted,'xtick.color':muted,'ytick.color':muted,
        'axes.edgecolor':muted,'font.family':'DejaVu Sans','font.size':11})
    fig,ax=plt.subplots(figsize=(9.5,6.2))
    for n,seed,value in points:
        ax.scatter(n,value,s=23,c=measured,alpha=.35,zorder=3)
    ax.errorbar(ns,means,yerr=[means-low,high-means],fmt='o-',color=measured,
        markersize=6,capsize=4,linewidth=1.8,label='Measured direct · mean across seeds',zorder=4)
    ax.plot(xx,B*xx**2,'--',color=reference,linewidth=1.8,label=r'$N^2$ reference')
    ax.plot(xx,A*xx**exponent,':',color=fitted,linewidth=2.4,
        label=rf'Power fit: $N^{{{exponent:.2f}}}$')
    ax.set(xscale='log',yscale='log',xlabel='Number of particles N',
        ylabel='Time per force evaluation (s)',title='Direct-summation scaling')
    ax.grid(which='major',alpha=.17);ax.grid(which='minor',alpha=.06)
    ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper left',facecolor=bg,edgecolor=muted,labelcolor=fg,fontsize=10)
    fig.text(.11,.045,'Faint points: individual seeds · whiskers: min–max · curves restricted to measured N',
        color=muted,fontsize=9)
    fig.tight_layout(rect=[0,.08,1,1]);args.out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.out,dpi=200);plt.close(fig)
    record=dict(input=str(args.input.resolve()),output=str(args.out.resolve()),
        metric='direct_seconds / force_calls; inclusive native parallel-direct kernel calls, excluding integration updates and diagnostics',
        aggregation='Arithmetic mean across seeds at each N; min-max whiskers; equal weight per N in log fit',
        n=ns.astype(int).tolist(),seed_counts=counts,mean_seconds=means.tolist(),min_seconds=low.tolist(),max_seconds=high.tolist(),
        fit=dict(A=A,exponent=float(exponent),formula='time = A * N ** exponent'),
        quadratic_reference=dict(B=B,formula='time = B * N ** 2',normalization='Fixed exponent; least-squares normalization in log space'),
        caveat='Short-run implementation timings. Few particle counts do not establish asymptotic complexity or a confidence interval. JIT excluded by benchmark.')
    args.out.with_suffix('.fit.json').write_text(json.dumps(record,indent=2),encoding='utf-8')
    print(f'Saved: {args.out.resolve()}\nMeasured fit: time = {A:.6g} * N^{exponent:.4f}')
    print('Counts:',ns.astype(int).tolist(),'Seeds per count:',counts)


if __name__=='__main__':
    try:main()
    except (OSError,ValueError,KeyError) as error:raise SystemExit(str(error))
