"""Controlled low-resolution Mice bulk-velocity screen; no geometry fitting."""
import argparse, csv, hashlib, json, sys, time
from pathlib import Path
import numpy as np
from numba import njit, prange, set_num_threads
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Allow placement either in Ethan/ or Ethan/tools/.
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent if HERE.name == 'tools' else HERE))
from nbody.gravity.parallel_direct import acceleration

@njit(cache=True, parallel=True)
def potential_energy(x, m, eps):
    values = np.zeros(len(m))
    for i in prange(len(m)):
        s = 0.0
        for j in range(i):
            d = x[j] - x[i]
            s -= m[i]*m[j]/np.sqrt(np.dot(d,d) + eps*eps)
        values[i] = s
    return values.sum()

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--input', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--particles', type=int, default=4096)
    ap.add_argument('--duration', type=float, default=3.)
    ap.add_argument('--dt', type=float, default=1/512)
    ap.add_argument('--save-every', type=int, default=8)
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--seed', type=int, default=2026)
    a = ap.parse_args()
    if a.particles < 128 or a.particles % 32 or min(a.duration,a.dt,a.threads,a.save_every) <= 0:
        ap.error('Use >=128 particles, divisible by 32; positive duration/dt/threads/save-every.')
    steps = round(a.duration/a.dt)
    if not np.isclose(steps*a.dt,a.duration,rtol=0,atol=1e-10):
        ap.error('duration must be an integer multiple of dt')
    set_num_threads(a.threads)
    with np.load(a.input, allow_pickle=False) as f:
        if float(f['t'][0]) != 0:
            ap.error('Input must include the original t=0 encounter.')
        sx, sv = f['x'][0].astype(float), f['v'][0].astype(float)
        sm, sc, sg = f['m'].astype(float), f['component'], f['galaxy']
        source = json.loads(str(f['metadata'].item()))
    eps = float(source.get('eps',source.get('epsilon',0)))
    if eps <= 0 or not np.array_equal(np.unique(sg), [0,1]) or not np.array_equal(np.unique(sc),[0,1,2]):
        ap.error('Need two galaxies labelled 0/1; components 0=disk,1=bulge,2=halo; explicit eps.')
    if not all(np.isfinite(z).all() for z in (sx,sv,sm)) or np.any(sm <= 0):
        ap.error('Invalid source particles')
    # Preserve original full-host COM states, not a newly generated parabolic orbit.
    centers = np.array([np.average(sx[sg==g],axis=0,weights=sm[sg==g]) for g in (0,1)])
    bulk = np.array([np.average(sv[sg==g],axis=0,weights=sm[sg==g]) for g in (0,1)])
    masses = np.array([sm[sg==g].sum() for g in (0,1)])
    systemic = np.average(bulk,axis=0,weights=masses)
    rng = np.random.default_rng(a.seed)
    ids, newmass = [], []
    # Per host: 3/8 disk, 1/8 bulge, 1/2 halo, matching this candidate.
    for g in (0,1):
        for c, n in enumerate([3*a.particles//16,a.particles//16,a.particles//4]):
            pool = np.flatnonzero((sg==g)&(sc==c))
            if len(pool) < n or not np.allclose(sm[pool],sm[pool[0]],rtol=1e-6,atol=0):
                ap.error('Need enough equal-mass source particles within each component.')
            chosen = rng.choice(pool,n,replace=False)
            ids.extend(chosen); newmass.extend([sm[pool].sum()/n]*n)
    ids = np.array(ids); m = np.array(newmass); c = sc[ids]; g = sg[ids]
    x0 = sx[ids].copy(); internal = sv[ids].copy()
    for host in (0,1):
        k = g==host
        x0[k] += centers[host] - np.average(x0[k],axis=0,weights=m[k])
        internal[k] -= np.average(internal[k],axis=0,weights=m[k])
    factors = [.5,.75,1.,1.25,1.5]
    plan = dict(source=str(a.input.resolve()),source_sha256=hashlib.sha256(a.input.read_bytes()).hexdigest(),
                source_metadata=source,particles=a.particles,seed=a.seed,eps=eps,dt=a.dt,
                duration=a.duration,save_every=a.save_every,threads=a.threads,factors=factors,
                solver='native parallel direct; Plummer G=1; kick-drift-kick',
                host_centers=centers.tolist(),host_bulk_velocities=bulk.tolist(),
                note='Bulk relative velocity scaled; angular momentum/pericenter change too. Low-N orbit screen, not equilibrium or observational validation.')
    a.out.mkdir(parents=True,exist_ok=False)
    (a.out/'plan.json').write_text(json.dumps(plan,indent=2))
    np.save(a.out/'selected_source_indices.npy',ids)
    print('Warming up direct gravity and energy...',flush=True)
    acceleration(x0[:8],m[:8],eps); potential_energy(x0[:8],m[:8],eps)
    summaries=[]; curves=[]
    for factor in factors:
        out = a.out/f'speed_{factor:.2f}'.replace('.','p'); out.mkdir()
        x=x0.copy(); v=internal+systemic+factor*(bulk[g]-systemic)
        acc=acceleration(x,m,eps); frames=[]; velocities=[]; times=[]; rows=[]
        e0=None; start=time.perf_counter()
        for step in range(steps+1):
            if step:
                v += .5*a.dt*acc; x += a.dt*v
                acc=acceleration(x,m,eps); v += .5*a.dt*acc
            if step % a.save_every and step != steps:
                continue
            if not np.isfinite(x).all() or not np.isfinite(v).all():
                raise RuntimeError(f'Nonfinite state: speed={factor}, step={step}')
            t=step*a.dt
            pos=np.array([np.median(x[(g==h)&(c==1)],axis=0) for h in (0,1)])
            vel=np.array([np.median(v[(g==h)&(c==1)],axis=0) for h in (0,1)])
            r=pos[1]-pos[0]; u=vel[1]-vel[0]; dist=np.linalg.norm(r)
            # Energy evaluated at every fourth saved frame and at both endpoints.
            energy=np.nan
            if len(times)%4==0 or step==steps:
                energy=float(.5*np.sum(m[:,None]*v*v)+potential_energy(x,m,eps))
                if e0 is None: e0=energy
            rows.append([t,dist,float(r@u/max(dist,1e-30)),energy,
                         (energy-e0)/abs(e0)])
            times.append(t); frames.append(x.astype(np.float32)); velocities.append(v.astype(np.float32))
            if len(times)%16==0 or step==steps:
                print(f'{factor:.2f}x: t={t:.3f}/{a.duration:g}; separation={dist:.3f}; {(time.perf_counter()-start)/60:.1f} min',flush=True)
        meta=dict(plan,velocity_factor=factor,center_definition='coordinate median of original labelled bulge particles; not bound-core selection')
        np.savez_compressed(out/'run_trajectory.npz',t=times,x=frames,v=velocities,m=m,component=c,galaxy=g,metadata=json.dumps(meta))
        rows=np.array(rows)
        # Separation derivative avoids interpreting apparent camera motion as return.
        drdt=np.gradient(rows[:,1],rows[:,0])
        with (out/'orbit.csv').open('w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['t','core_separation_3d','core_velocity_radial','total_energy','relative_energy_error','separation_derivative'])
            writer.writerows(np.column_stack([rows,drdt]))
        extrema=[]
        for i in range(3,len(rows)-3):
            window=rows[i-3:i+4,1]
            if np.argmin(window)==3 or np.argmax(window)==3:
                extrema.append(dict(kind='minimum' if np.argmin(window)==3 else 'maximum',time=float(rows[i,0]),separation=float(rows[i,1])))
        summary=dict(factor=factor,elapsed_minutes=(time.perf_counter()-start)/60,
                     sampled_max_abs_relative_energy_error=float(np.nanmax(abs(rows[:,4]))),
                     final_separation=float(rows[-1,1]),final_separation_derivative=float(drdt[-1]),
                     candidate_extrema=extrema,note='Extrema are candidates; inspect curves for noisy centers or merger. No maximum before t=3 does not prove escape.')
        (out/'summary.json').write_text(json.dumps(summary,indent=2));summaries.append(summary)
        (a.out/'summary.json').write_text(json.dumps(summaries,indent=2))
        curves.append((factor,rows,drdt))
        plt.style.use('dark_background')
        fig,axes=plt.subplots(2,1,figsize=(9,7),sharex=True)
        for fac,rr,dd in curves:
            axes[0].plot(rr[:,0],rr[:,1],label=f'{fac:g}x incoming velocity')
            axes[1].plot(rr[:,0],dd)
        axes[0].set_ylabel('3D core separation [code units]');axes[0].legend(fontsize=9)
        axes[1].axhline(0,color='white',lw=.7);axes[1].set_ylabel('Separation derivative');axes[1].set_xlabel('Elapsed time [code units]')
        fig.suptitle('Incoming-velocity screen — same low-N realization, direct gravity')
        fig.tight_layout();fig.savefig(a.out/'orbit_comparison.png',dpi=180);plt.close(fig)
    print(f'Done: {a.out.resolve()}',flush=True)

if __name__=='__main__':
    main()
