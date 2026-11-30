"""Produce matched native direct/Barnes–Hut histories for a presentation GIF.

This is an optional animation-production run, not another validation campaign.
Render an existing matched pair instead if it is already available.
"""
import argparse,json,sys,time,hashlib
from pathlib import Path
from functools import partial
import numpy as np


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--repo-root',type=Path,default=Path(__file__).resolve().parents[1])
    p.add_argument('--counts',type=int,nargs=3,default=[1536,512,4096],metavar=('DISK','BULGE','HALO'))
    p.add_argument('--full-resolution',action='store_true')
    p.add_argument('--theta',type=float,default=.7);p.add_argument('--duration',type=float,default=.5)
    p.add_argument('--dt',type=float,default=1/512);p.add_argument('--save-every',type=int,default=4)
    p.add_argument('--threads',type=int,default=4);p.add_argument('--seed',type=int,default=20261120)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args()
    if min(a.counts)<1 or a.duration<=0 or a.dt<=0 or a.threads<1 or a.save_every<1 or not 0<a.theta<=1:p.error('Invalid counts, time or opening angle')
    steps=round(a.duration/a.dt)
    if not np.isclose(steps*a.dt,a.duration,rtol=0,atol=1e-12):p.error('Duration must be an integer multiple of dt')
    repo=a.repo_root.resolve()
    if not (repo/'nbody').is_dir():p.error('Place this file in Ethan/tools or supply --repo-root PATH_TO_ETHAN')
    sys.path.insert(0,str(repo))
    from nbody.particles import Particles
    from nbody.integrate import evolve
    from nbody.io import save_trajectory
    with np.load(a.source,allow_pickle=False) as d:
        x=d['x'];v=d['v'];m=d['m'].astype(float);c=d['component'];g=d['galaxy']
        if x.ndim==3:
            if 't' not in d or not np.isclose(d['t'][0],0):p.error('Use the actual initial frame at t=0')
            x=x[0];v=v[0]
        meta=json.loads(d['metadata'].item())
    if len(np.unique(g))!=1:p.error('Source must be one isolated galaxy')
    eps=meta.get('eps',meta.get('epsilon'))
    if eps is None or eps<=0:p.error('Source must declare positive softening; refusing to guess')
    if not all(np.isfinite(q).all() for q in [x,v,m]) or np.any(m<=0):p.error('Invalid initial state')
    rng=np.random.default_rng(a.seed);chosen=[];weights=[]
    for k,n in enumerate(a.counts):
        ids=np.flatnonzero(c==k)
        if not len(ids):p.error('Missing component '+str(k))
        if not np.allclose(m[ids],m[ids][0],rtol=1e-12,atol=0):p.error('This sampler expects equal masses within each component')
        if a.full_resolution:pick=ids
        else:
            if n>len(ids):p.error(f'Component {k} requests {n} particles but source contains {len(ids)}')
            pick=np.sort(rng.choice(ids,n,replace=False))
        chosen.extend(pick.tolist());weights.extend(np.full(len(pick),m[ids].sum()/len(pick)).tolist())
    chosen=np.array(chosen);mm=np.array(weights);xx=x[chosen].astype(float);vv=v[chosen].astype(float)
    xx-=np.average(xx,axis=0,weights=mm);vv-=np.average(vv,axis=0,weights=mm)
    initial=Particles(xx,vv,mm,c[chosen].copy(),np.zeros(len(chosen),dtype=int))
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    record=dict(source=str(a.source.resolve()),source_sha256=hashlib.sha256(a.source.read_bytes()).hexdigest(),
        source_metadata=meta,eps=float(eps),evolution_kernel='plummer',G=1.,dt=a.dt,duration=a.duration,
        save_every=a.save_every,theta=a.theta,seed=a.seed,threads=a.threads,
        component_counts=[int(np.sum(initial.component==k)) for k in range(3)],
        source_particle_ids=chosen.tolist(),purpose='Matched solver animation production',
        resolution_note='Full source sampling' if a.full_resolution else 'Reduced-resolution demonstration from the selected parent; not the validated high-resolution run.')
    (out/'config.json').write_text(json.dumps(record,indent=2))
    save_trajectory(out/'initial_state.npz',[(0.,initial)],record)
    print(f'Prepared {len(mm):,} identical particles for both solvers. epsilon={eps}, dt={a.dt}, theta={a.theta}.',flush=True)
    if a.prepare_only:
        print('Preparation only: no force evaluations or evolution.');return
    import numba
    numba.set_num_threads(a.threads)
    from nbody.gravity.parallel_direct import acceleration as direct
    from nbody.gravity.fast_barnes_hut import acceleration as tree
    forces=[('parallel_direct',partial(direct,eps=eps)),('fast_barnes_hut',partial(tree,eps=eps,theta=a.theta))]
    # Compile using a tiny system, then forecast using this actual initial state.
    forecasts={}
    for label,force in forces:
        force(xx[:8],mm[:8]);start=time.perf_counter();force(xx,mm);elapsed=time.perf_counter()-start
        forecasts[label]=dict(initial_force_seconds=elapsed,force_only_estimated_minutes=elapsed*(steps+1)/60)
        print(f'{label}: initial force {elapsed:.3f}s; force-only run estimate {elapsed*(steps+1)/60:.1f} min (not a benchmark claim).',flush=True)
    (out/'forecast.json').write_text(json.dumps(forecasts,indent=2))
    for label,force in forces:
        saved=[];start=time.perf_counter();target=out/('direct_trajectory.npz' if label=='parallel_direct' else 'tree_trajectory.npz')
        runmeta=dict(record,solver=label,force_module=force.func.__module__)
        try:
            for t,state in evolve(initial,force,a.dt,steps,a.save_every):
                saved.append((t,state))
                if len(saved)%16==0 or t==0 or np.isclose(t,a.duration):
                    print(f'{label}: t={t:.4f}/{a.duration:.4f}',flush=True)
                    save_trajectory(target,saved,dict(runmeta,completed_time=float(t)))
        except KeyboardInterrupt:
            if saved:save_trajectory(target,saved,dict(runmeta,interrupted=True,completed_time=float(saved[-1][0])))
            raise
        save_trajectory(target,saved,dict(runmeta,completed_time=float(saved[-1][0]),elapsed_seconds=time.perf_counter()-start))
        print('Saved:',target,flush=True)
    print('Both histories complete. Render with presentation_movies.py compare.',flush=True)


if __name__=='__main__':main()
