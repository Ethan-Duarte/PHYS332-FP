"""Resumable isolated-galaxy native solver benchmark. No long production runs."""
import argparse, csv, hashlib, json, os, platform, sys, time
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
for parent in (HERE.parent, HERE.parent.parent, Path.cwd()):
    if (parent/'nbody/gravity/fast_barnes_hut.py').exists():
        sys.path.insert(0,str(parent)); break
try:
    import numba
    from numba import njit, prange
    from nbody.gravity import parallel_direct as direct
    from nbody.gravity import fast_barnes_hut as bh
    from nbody.gravity import barnes_hut as raw_bh
except ImportError as error:
    raise SystemExit('Run from Ethan with the native nbody folder present. Install numpy numba matplotlib. '+str(error))


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def atomic_json(path,data):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(data,indent=2),encoding='utf-8'); os.replace(tmp,path)


@njit(cache=True,parallel=True)
def potential_energy(x,m,eps):
    terms=np.zeros(len(m))
    for i in prange(len(m)):
        s=0.
        for j in range(len(m)):
            if j!=i:
                d=x[j]-x[i];s-=m[j]/np.sqrt(np.dot(d,d)+eps*eps)
        terms[i]=.5*m[i]*s
    return np.sum(terms)


def energy(x,v,m,eps):
    return float(.5*np.sum(m[:,None]*v*v)+potential_energy(x,m,eps))


def sample(source,n,seed):
    # Stratified sampling WITHOUT replacement. Preserve each component mass.
    with np.load(source,allow_pickle=False) as d:
        x=d['x'];v=d['v'];m=d['m'];c=d['component']
        if x.ndim==3:x=x[0];v=v[0]
    rng=np.random.default_rng(seed);ids=np.unique(c)
    counts=np.array([np.sum(c==k) for k in ids]);want=n*counts/counts.sum()
    number=np.floor(want).astype(int)
    for j in np.argsort(-(want-number))[:n-number.sum()]:number[j]+=1
    if np.any(number<1) or np.any(number>counts):
        raise ValueError('Requested component counts exceed source sample or are empty.')
    xx=[];vv=[];mm=[];cc=[];chosen=[]
    for k,q in zip(ids,number):
        pool=np.flatnonzero(c==k);idx=rng.choice(pool,size=int(q),replace=False)
        xx.append(x[idx]);vv.append(v[idx]);mm.append(np.full(q,m[pool].sum()/q));cc.append(np.full(q,k));chosen.append(idx)
    x=np.ascontiguousarray(np.concatenate(xx),dtype=np.float64)
    v=np.ascontiguousarray(np.concatenate(vv),dtype=np.float64);m=np.concatenate(mm);c=np.concatenate(cc)
    x-=np.average(x,axis=0,weights=m);v-=np.average(v,axis=0,weights=m)
    return x,v,m,c,np.concatenate(chosen)


class TimedForce:
    def __init__(self,theta,eps):
        self.theta=theta;self.eps=eps;self.calls=[]
    def __call__(self,x,m):
        wall=time.perf_counter();row=dict(build=0.,packing=0.,traversal=0.,cleanup=0.,direct=0.)
        if self.theta is None:
            t=time.perf_counter();a=direct.acceleration(x,m,self.eps,1.);row['direct']=time.perf_counter()-t
        else:
            # Run the original packing function, instrumenting its build_tree call.
            # This preserves native build/packing/traversal algorithms exactly.
            original=bh.build_tree; build_seconds=0.
            def measured_build(xx,mm):
                nonlocal build_seconds
                t=time.perf_counter();node=original(xx,mm);build_seconds+=time.perf_counter()-t
                return node
            bh.build_tree=measured_build
            try:
                t=time.perf_counter();packed=bh.packed_tree(x,m);inclusive=time.perf_counter()-t
            finally:bh.build_tree=original
            row['build']=build_seconds;row['packing']=max(0.,inclusive-build_seconds)
            t=time.perf_counter();a=bh._traverse(x,m,*packed,self.eps,self.theta,1.);row['traversal']=time.perf_counter()-t
            t=time.perf_counter();del packed;row['cleanup']=time.perf_counter()-t
        row['total_force']=time.perf_counter()-wall;self.calls.append(row)
        return a


def evolve(x0,v0,m,theta,args):
    x=x0.copy();v=v0.copy();force=TimedForce(theta,args.eps)
    start=time.perf_counter();a=force(x,m);a0=a.copy()
    for step in range(args.steps):
        v+=.5*args.dt*a;x+=args.dt*v;a=force(x,m);v+=.5*args.dt*a
    elapsed=time.perf_counter()-start
    return x,v,a0,elapsed,force.calls


def summaries(out):
    rows=[json.loads(p.read_text()) for p in sorted((out/'runs').glob('*.json'))]
    if not rows:return
    scalar=[k for k,v in rows[0].items() if not isinstance(v,(dict,list))]
    with (out/'timings.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=scalar);w.writeheader()
        for r in rows:w.writerow({k:r.get(k) for k in scalar})


def plots(out):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rows=[json.loads(p.read_text()) for p in (out/'runs').glob('*.json')]
    if not rows:raise ValueError('No completed runs to plot.')
    plt.rcParams.update({'figure.facecolor':'#08090e','axes.facecolor':'#08090e','savefig.facecolor':'#08090e',
        'text.color':'#eeeef6','axes.labelcolor':'#bdbdcc','xtick.color':'#aaaabb','ytick.color':'#aaaabb','axes.edgecolor':'#454553'})
    methods=['direct']+sorted({r['method'] for r in rows if r['method']!='direct'})
    palette=['#ffb968','#62d5e8','#7e9fff','#c68df6','#f465b5'];curves={};fits={}
    fig,ax=plt.subplots(figsize=(10,6))
    for method,color in zip(methods,palette):
        data=[r for r in rows if r['method']==method];ns=sorted({r['n'] for r in data})
        means=[];lo=[];hi=[]
        for n in ns:
            values=[r['simulation_seconds'] for r in data if r['n']==n]
            means.append(np.mean(values));lo.append(min(values));hi.append(max(values))
            ax.scatter([n]*len(values),values,color=color,s=15,alpha=.35)
        means=np.array(means);curves[method]=dict(zip(ns,means))
        ax.errorbar(ns,means,yerr=[means-np.array(lo),np.array(hi)-means],fmt='o-',color=color,capsize=3,label=method)
        if len(ns)>=3:
            p,b=np.polyfit(np.log(ns),np.log(means),1);xx=np.geomspace(min(ns),max(ns),100)
            ax.plot(xx,np.exp(b)*xx**p,ls='--',color=color,alpha=.65)
            fits[method]=dict(A=float(np.exp(b)),p=float(p),interpretation='Exploratory power fit within measured range; three counts do not establish asymptotic complexity.')
    ax.set(xscale='log',yscale='log',xlabel='Particles in one galaxy',ylabel='Integration computation time (s)',title='Direct and Barnes–Hut · measured means across seeds')
    ax.grid(alpha=.12);ax.legend(facecolor='#15151f',labelcolor='white',fontsize=9)
    fig.text(.1,.02,'Faint points: individual seeds · whiskers: min–max · dashed: power fits · fixed steps and dt',color='#bdbdcc',fontsize=9)
    fig.tight_layout(rect=[0,.04,1,1]);fig.savefig(out/'solver_scaling.png',dpi=180);plt.close(fig)
    crossings={}
    for method,values in curves.items():
        if method=='direct':continue
        ns=sorted(set(values)&set(curves.get('direct',{})));ratios=[values[n]/curves['direct'][n] for n in ns];brackets=[]
        for i in range(len(ns)-1):
            a,b=np.log(ratios[i:i+2])
            if a*b<0:
                estimate=np.exp(np.log(ns[i])-a*(np.log(ns[i+1])-np.log(ns[i]))/(b-a))
                brackets.append(dict(bracket=ns[i:i+2],log_interpolated_n=float(estimate)))
        crossings[method]=dict(measured_n=ns,mean_tree_over_direct=ratios,crossings=brackets,
            note='No crossover established unless a measured bracket is present. No outside-range crossing claimed.')
    atomic_json(out/'scaling_fits.json',dict(fits=fits,crossovers=crossings))
    fig,axs=plt.subplots(2,2,figsize=(11,8));stages=['build','packing','traversal','cleanup']
    for ax,method in zip(axs.flat,[m for m in methods if m!='direct']):
        data=[r for r in rows if r['method']==method];ns=sorted({r['n'] for r in data})
        for stage,color in zip(stages,palette):
            values=[np.mean([r[stage+'_seconds']/r['force_calls'] for r in data if r['n']==n]) for n in ns]
            ax.plot(ns,values,'o-',color=color,label=stage)
        ax.set(xscale='log',yscale='log',title=method,xlabel='N',ylabel='Seconds per force evaluation');ax.grid(alpha=.12)
    axs[0,0].legend(facecolor='#15151f',labelcolor='white',fontsize=9)
    fig.tight_layout();fig.savefig(out/'bh_components.png',dpi=180);plt.close(fig)
    print('Updated timings.csv, solver_scaling.png, bh_components.png and scaling_fits.json',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--counts',nargs='+',type=int,default=[1000,4000,10000]);p.add_argument('--seeds',nargs='+',type=int,default=[42,43,44])
    p.add_argument('--thetas',nargs='+',type=float,default=[.3,.5,.7,1.])
    p.add_argument('--steps',type=int,default=8);p.add_argument('--dt',type=float,default=1/512);p.add_argument('--eps',type=float,default=.009375)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--source',type=Path,default=HERE/'benchmark_inputs/selected_progenitor.npz')
    p.add_argument('--out',type=Path,default=Path('results/solver_scaling'));p.add_argument('--plot-only',action='store_true')
    args=p.parse_args();out=args.out.resolve()
    if args.plot_only:plots(out);return
    if min(args.counts)<3 or args.steps<1 or min(args.dt,args.eps)<=0 or any(not 0<t<=1 for t in args.thetas):p.error('Invalid counts, steps, dt, eps or theta.')
    numba.set_num_threads(args.threads);out.mkdir(parents=True,exist_ok=True)
    for name in ['runs','initials','finals']:(out/name).mkdir(exist_ok=True)
    hashes={Path(mod.__file__).name:sha(mod.__file__) for mod in (direct,bh,raw_bh)}
    config=dict(schema=1,steps=args.steps,dt=args.dt,eps=args.eps,threads=args.threads,source_sha256=sha(args.source),native_source_sha256=hashes,
        harness_sha256=sha(__file__),python=sys.version,numpy=np.__version__,numba=numba.__version__,machine=platform.node(),platform=platform.platform(),
        seed_interpretation='Three stratified without-replacement subsamples of one stored progenitor, not independently generated equilibrium galaxies.',
        timing='Same KDK integration loop. Includes initial force and one force per step; excludes JIT, input/output, generation and diagnostics.',
        breakdown='Packing time excludes nested tree build; includes flattening and temporary Python-tree cleanup. Traversal is native compiled monopole kernel. Cleanup is packed-array release.',
        concurrency='Parallel direct uses recorded Numba threads; native BH traversal is serial. Implementation comparison, not equal-parallelism asymptotic proof.')
    config_path=out/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=config:
        raise ValueError('Settings, source, native code or machine changed. Use a new output folder.')
    atomic_json(config_path,config)
    print('Warming compiled functions; compilation is NOT timed.',flush=True)
    x,v,m,c,idx=sample(args.source,min(128,min(args.counts)),args.seeds[0])
    direct.acceleration(x,m,args.eps,1.);bh.acceleration(x,m,args.eps,args.thetas[0],1.);potential_energy(x,m,args.eps)
    jobs=len(args.counts)*len(args.seeds)*(1+len(args.thetas));done=0
    for n in args.counts:
        for seed in args.seeds:
            x0,v0,m,c,idx=sample(args.source,n,seed)
            init_path=out/'initials'/f'N{n}_seed{seed}.npz'
            if not init_path.exists():np.savez_compressed(init_path,x=x0,v=v0,m=m,component=c,parent_indices=idx)
            # Diagnostics are outside all timed intervals.
            E0=energy(x0,v0,m,args.eps);reference_a=direct.acceleration(x0,m,args.eps,1.)
            methods=[('direct',None)]+[(f'bh_theta_{theta:g}',theta) for theta in args.thetas]
            np.random.default_rng(seed+n).shuffle(methods)
            for method,theta in methods:
                path=out/'runs'/f'N{n}_seed{seed}_{method}.json';done+=1
                if path.exists():print(f'[{done}/{jobs}] already saved: N={n}, seed={seed}, {method}',flush=True);continue
                print(f'[{done}/{jobs}] N={n}, seed={seed}, {method}: {args.steps} steps...',flush=True)
                x,v,a0,elapsed,calls=evolve(x0,v0,m,theta,args)
                if not np.isfinite(x).all() or not np.isfinite(v).all():raise ValueError('Non-finite state')
                rel=np.linalg.norm(a0-reference_a,axis=1)/np.maximum(np.linalg.norm(reference_a,axis=1),1e-12)
                E1=energy(x,v,m,args.eps)
                row=dict(n=n,seed=seed,method=method,theta=theta,simulation_seconds=elapsed,force_calls=len(calls),
                    relative_energy_change=(E1-E0)/abs(E0),initial_force_median_relative_error=float(np.median(rel)),initial_force_p95_relative_error=float(np.quantile(rel,.95)),
                    initial_sha256=sha(init_path),per_force_calls=calls)
                for stage in ('build','packing','traversal','cleanup','direct','total_force'):
                    row[stage+'_seconds']=sum(q[stage] for q in calls)
                row['integration_and_timer_overhead_seconds']=elapsed-row['total_force_seconds']
                np.savez_compressed(out/'finals'/path.with_suffix('.npz').name,x=x,v=v)
                atomic_json(path,row);summaries(out)
                print(f'  saved: total={elapsed:.3f}s; build={row["build_seconds"]:.3f}s; packing={row["packing_seconds"]:.3f}s; traversal={row["traversal_seconds"]:.3f}s',flush=True)
    # Paired final differences calculated after all methods are available.
    for path in (out/'runs').glob('*.json'):
        row=json.loads(path.read_text());prefix=f'N{row["n"]}_seed{row["seed"]}_'
        ref=out/'finals'/(prefix+'direct.npz');own=out/'finals'/path.with_suffix('.npz').name
        if ref.exists() and own.exists():
            with np.load(ref) as a,np.load(own) as b:
                row['rms_final_position_difference']=float(np.sqrt(np.mean(np.sum((a['x']-b['x'])**2,axis=1))))
                row['rms_final_velocity_difference']=float(np.sqrt(np.mean(np.sum((a['v']-b['v'])**2,axis=1))))
            atomic_json(path,row)
    summaries(out);plots(out)
    print('Complete. Rerun the same command to resume; add --counts 16000 32000 for the extension.',flush=True)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('\nStopped. Completed run JSONs are saved; rerun to resume.',flush=True)
