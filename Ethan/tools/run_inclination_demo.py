"""Low-resolution direct-gravity inclination experiment with saved diagnostics.
--pilot runs prograde + matched isolated control; omit it to complete five angles.
Requires numpy and numba and the project's native parallel_direct solver.
"""
import argparse,csv,hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import numba
from numba import njit,prange
HERE=Path(__file__).resolve().parent
for parent in (HERE.parent,HERE.parent.parent,Path.cwd()):
    if (parent/'nbody/gravity/parallel_direct.py').exists():sys.path.insert(0,str(parent));break
try:from nbody.gravity.parallel_direct import acceleration
except ImportError as e:raise SystemExit('Run from Ethan with nbody present. '+str(e))


def sha(path):
    with Path(path).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write_json(path,data):
    temp=path.with_suffix('.json.tmp');temp.write_text(json.dumps(data,indent=2),encoding='utf-8');os.replace(temp,path)


def write_npz(path,**data):
    temp=path.with_suffix('.npz.tmp')
    with temp.open('wb') as f:np.savez_compressed(f,**data)
    os.replace(temp,path)


def unit(v):
    norm=np.linalg.norm(v)
    if not np.isfinite(norm) or norm<1e-14:raise ValueError('Undefined spin or direction')
    return v/norm


def spin(x,v,m,c):
    sel=c==0;xx=x[sel]-np.average(x[sel],axis=0,weights=m[sel]);vv=v[sel]-np.average(v[sel],axis=0,weights=m[sel])
    return unit(np.sum(m[sel,None]*np.cross(xx,vv),axis=0))


def sample(source,n,seed):
    with np.load(source,allow_pickle=False) as d:
        x=d['x'];v=d['v'];m=d['m'];c=d['component'];meta=json.loads(d['metadata'].item())
        if x.ndim==3:x=x[0];v=v[0]
    if not np.isclose(meta.get('eps',-1),.009375,atol=1e-14,rtol=0):raise ValueError('Use bundled selected progenitor with eps=0.009375')
    counts=np.array([sum(c==j) for j in range(3)]);target=n*counts/counts.sum();number=np.floor(target).astype(int)
    for j in np.argsort(-(target-number))[:n-number.sum()]:number[j]+=1
    if np.any(number<4) or np.any(number>counts):raise ValueError('Too few or too many component particles')
    rng=np.random.default_rng(seed);ix=[];mm=[]
    for j,q in enumerate(number):
        pool=np.flatnonzero(c==j);ix.extend(rng.choice(pool,int(q),replace=False));mm.extend([m[pool].sum()/q]*q)
    ix=np.array(ix);x=np.array(x[ix],dtype=float,order='C');v=np.array(v[ix],dtype=float,order='C');m=np.array(mm);c=c[ix].astype(int)
    x-=np.average(x,axis=0,weights=m);v-=np.average(v,axis=0,weights=m)
    normal=spin(x,v,m,c);e=np.array([1.,0,0])
    if abs(e@normal)>.9:e=np.array([0.,1.,0.])
    e=unit(e-normal*(e@normal));basis=np.stack([e,np.cross(normal,e),normal])
    x=x@basis.T;v=v@basis.T
    if not np.allclose(spin(x,v,m,c),[0,0,1],atol=1e-12):raise ValueError('Canonical spin check failed')
    return x,v,m,c,ix


def rotated(x,v,degrees):
    a=np.deg2rad(degrees);r=np.array([[1.,0,0],[0,np.cos(a),-np.sin(a)],[0,np.sin(a),np.cos(a)]])
    return np.ascontiguousarray(x@r.T),np.ascontiguousarray(v@r.T)


def prepare(a,b,inc,args,isolated=False):
    xa,va,ma,ca,ia=a;xb,vb,mb,cb,ib=b
    xa,va=rotated(xa,va,inc)
    if isolated:return xa,va,ma.copy(),ca.copy(),np.zeros(len(ma),int),ia.copy(),None
    M1,M2=ma.sum(),mb.sum();s=args.separation;rp=args.pericenter
    r=np.array([s,0.,0.]);v=np.array([-np.sqrt(2*(M1+M2)*(s-rp)/s**2),np.sqrt(2*(M1+M2)*rp)/s,0.])
    x=np.concatenate([xa-r*M2/(M1+M2),xb+r*M1/(M1+M2)])
    vv=np.concatenate([va-v*M2/(M1+M2),vb+v*M1/(M1+M2)])
    m=np.r_[ma,mb];c=np.r_[ca,cb];g=np.r_[np.zeros(len(ma),int),np.ones(len(mb),int)]
    normals=[spin(x[g==j],vv[g==j],m[g==j],c[g==j]) for j in (0,1)]
    measured=[float(np.degrees(np.arccos(np.clip(q@unit(np.cross(r,v)),-1,1)))) for q in normals]
    if not np.allclose(measured,[inc,0.],atol=1e-6):raise ValueError('Actual spin-orbit angles do not match inputs')
    return np.ascontiguousarray(x),np.ascontiguousarray(vv),m,c,g,np.r_[ia,ib],measured


@njit(cache=True,parallel=True)
def potentials(x,m,g,eps):
    # Per-particle all-system and original-host potentials; no self terms.
    all_phi=np.zeros(len(m));own_phi=np.zeros(len(m))
    for i in prange(len(m)):
        allsum=0.;ownsum=0.
        for j in range(len(m)):
            if i!=j:
                dx=x[j,0]-x[i,0];dy=x[j,1]-x[i,1];dz=x[j,2]-x[i,2]
                q=-m[j]/np.sqrt(dx*dx+dy*dy+dz*dz+eps*eps)
                allsum+=q
                if g[j]==g[i]:ownsum+=q
        all_phi[i]=allsum;own_phi[i]=ownsum
    return all_phi,own_phi


def core_ids(x,m,c,g):
    masks=[]
    for j in np.unique(g):
        bulge=np.flatnonzero((c==1)&(g==j));center=np.average(x[bulge],axis=0,weights=m[bulge])
        order=np.argsort(np.linalg.norm(x[bulge]-center,axis=1))
        masks.append(bulge[order[:max(4,len(bulge)//2)]])
    return masks


def measure(x,v,m,c,g,cores,eps):
    phi,host=potentials(x,m,g,eps);disk=np.flatnonzero(c==0);groups=np.unique(g)
    cx=np.array([np.average(x[ids],axis=0,weights=m[ids]) for ids in cores])
    cv=np.array([np.average(v[ids],axis=0,weights=m[ids]) for ids in cores])
    # Galaxy IDs are contiguous zero-based and remain original membership tags.
    specific=.5*np.sum((v[disk]-cv[g[disk]])**2,axis=1)+host[disk]
    radius=np.linalg.norm(x[disk]-cx[g[disk]],axis=1)
    kinetic=float(.5*np.sum(m[:,None]*v*v));potential=float(.5*np.sum(m*phi))
    separation=0.;orbital=0.;interaction=0.
    if len(groups)==2:
        masses=np.array([m[g==j].sum() for j in groups]);mu=np.prod(masses)/masses.sum()
        separation=float(np.linalg.norm(cx[1]-cx[0]))
        orbital=float(.5*mu*np.sum((cv[1]-cv[0])**2)-np.prod(masses)/np.sqrt(separation**2+eps*eps))
        bulk=np.array([np.average(v[g==j],axis=0,weights=m[g==j]) for j in groups])
        cross=potential-float(.5*np.sum(m*host))
        interaction=float(.5*mu*np.sum((bulk[1]-bulk[0])**2)+cross)
    heights=[]
    for j in groups:
        ids=(c==0)&(g==j);xx=x[ids]-np.average(x[ids],axis=0,weights=m[ids]);w=m[ids]
        cov=(xx*w[:,None]).T@xx/w.sum();heights.append(float(np.sqrt(max(0,np.linalg.eigvalsh(cov)[0]))))
    return dict(core_x=cx,core_v=cv,specific_energy=specific,disk_radius=radius,
        kinetic=np.array(kinetic),potential=np.array(potential),total_energy=np.array(kinetic+potential),
        separation=np.array(separation),orbital_energy_proxy=np.array(orbital),
        original_membership_interaction_energy=np.array(interaction),fitted_disk_height=np.array(heights))


def first_pass(t,separation):
    # Require a substantial approach and sustained rebound of sampled core separation.
    for j in range(2,len(t)-3):
        if separation[j]<.8*separation[0] and separation[j]<=separation[j-1] and np.all(separation[j+1:j+4]>separation[j]):return j
    return None


def finish(folder,initial,meta,args):
    files=sorted((folder/'frames').glob('frame_*.npz'));arrays=[]
    for path in files:
        with np.load(path) as f:arrays.append({k:f[k].copy() for k in f.files})
    t=np.array([float(d['t']) for d in arrays]);x=np.stack([d['x'] for d in arrays]);v=np.stack([d['v'] for d in arrays])
    m,c,g,idx=initial['m'],initial['component'],initial['galaxy'],initial['parent_indices']
    write_npz(folder/'run_trajectory.npz',t=t,x=x,v=v,m=m,component=c,galaxy=g,particle_id=np.arange(len(m)),metadata=json.dumps(meta))
    diag={k:np.stack([d[k] for d in arrays]) for k in arrays[0] if k not in ['x','v','step','t']}
    disk=np.flatnonzero(c==0);diag.update(t=t,disk_indices=disk,disk_galaxy=g[disk],disk_mass=m[disk])
    write_npz(folder/'diagnostics.npz',**diag)
    primary=g[disk]==0;radius=diag['disk_radius'][:,primary];es=diag['specific_energy'][:,primary];w=m[disk][primary]
    outer=3.5*args.rd;alternate=2*np.percentile(radius[0],95)
    E=diag['total_energy'];frac=(E-E[0])/abs(E[0]);outside=np.mean(radius>outer,axis=1)*100
    rows=[]
    for k,time_value in enumerate(t):
        rows.append(dict(time=float(time_value),core_separation=float(diag['separation'][k]),total_energy=float(E[k]),
            relative_total_energy_change=float(frac[k]),orbital_energy_proxy=float(diag['orbital_energy_proxy'][k]),
            delta_orbital_energy_proxy=float(diag['orbital_energy_proxy'][k]-diag['orbital_energy_proxy'][0]),
            original_membership_interaction_energy=float(diag['original_membership_interaction_energy'][k]),
            outside_3p5Rd_percent=float(outside[k]),outside_2r95_percent=float(np.mean(radius[k]>alternate)*100),
            positive_host_energy_percent=float(np.mean(es[k]>0)*100),mass_weighted_mean_specific_energy_change=float(np.average(es[k]-es[0],weights=w)),
            fitted_disk_height=float(diag['fitted_disk_height'][k,0])))
    with (folder/'diagnostics.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    ip=None if meta['isolated'] else first_pass(t,diag['separation'])
    report=dict(case=folder.name,complete=True,particles=len(m),frames=len(t),end_time=float(t[-1]),
        measured_initial_inclinations=meta['measured_initial_inclinations'],
        first_saved_pass_time=None if ip is None else float(t[ip]),postpass_time_available=None if ip is None else float(t[-1]-t[ip]),
        max_sampled_abs_relative_total_energy_change=float(np.max(abs(frac))),
        primary_initial_outside_3p5Rd_percent=float(outside[0]),primary_final=rows[-1],
        radius_threshold_3p5Rd=outer,radius_threshold_2r95=float(alternate),
        qualification='Low-N exploratory encounter. Passage finder and original-membership energies are diagnostics, not scientific pass/fail certification.')
    write_json(folder/'summary.json',report)
    return report


def run_case(folder,state,meta,args):
    folder.mkdir(exist_ok=True);(folder/'frames').mkdir(exist_ok=True)
    x0,v0,m,c,g,idx,measured=state;cores=core_ids(x0,m,c,g)
    meta=dict(meta,isolated=len(np.unique(g))==1,measured_initial_inclinations=measured,
        core_definition='Fixed innermost initial half of each bulge, mass-weighted positions and velocities.',
        disk_specific_energy='0.5*|v-v_core|^2 + original-host Plummer potential, self excluded; not permanent escape energy.',
        sampling='Without-replacement component subsamples of stored progenitor; component masses preserved; low-N equilibrium not assumed.')
    config_path=folder/'config.json'
    if config_path.exists() and json.loads(config_path.read_text())!=meta:raise ValueError('Run metadata changed: '+str(folder))
    write_json(config_path,meta)
    initial=dict(x=x0,v=v0,m=m,component=c,galaxy=g,parent_indices=idx)
    if not (folder/'initial.npz').exists():write_npz(folder/'initial.npz',**initial)
    if (folder/'summary.json').exists():
        print('Already completed:',folder.name,flush=True);return json.loads((folder/'summary.json').read_text())
    frames=sorted((folder/'frames').glob('frame_*.npz'))
    if frames:
        with np.load(frames[-1]) as f:x=f['x'].copy();v=f['v'].copy();start=int(f['step'])
        print(f'Resuming {folder.name} at step {start}',flush=True)
    else:
        x=x0.copy();v=v0.copy();start=0
        d=measure(x,v,m,c,g,cores,args.eps)
        write_npz(folder/'frames/frame_000000.npz',step=np.array(0),t=np.array(0.),x=x,v=v,**d)
    force=acceleration(x,m,args.eps,1.);clock=time.perf_counter()
    for step in range(start+1,args.steps+1):
        v+=.5*args.dt*force;x+=args.dt*v;force=acceleration(x,m,args.eps,1.);v+=.5*args.dt*force
        if step%args.save_every==0 or step==args.steps:
            if not np.isfinite(x).all() or not np.isfinite(v).all():raise ValueError('Non-finite dynamics')
            d=measure(x,v,m,c,g,cores,args.eps)
            write_npz(folder/'frames'/f'frame_{step:06d}.npz',step=np.array(step),t=np.array(step*args.dt),x=x,v=v,**d)
            print(f'{folder.name}: t={step*args.dt:.5f}/{args.steps*args.dt:g}, sep={float(d["separation"]):.4f}, elapsed={time.perf_counter()-clock:.1f}s',flush=True)
    return finish(folder,initial,meta,args)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('results/inclination_demo'))
    p.add_argument('--source',type=Path,default=HERE/'benchmark_inputs/selected_progenitor.npz')
    p.add_argument('--n-per-galaxy',type=int,default=2048);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--duration',type=float,default=1.25);p.add_argument('--dt',type=float,default=1/512)
    p.add_argument('--save-every',type=int,default=8);p.add_argument('--eps',type=float,default=.009375)
    p.add_argument('--separation',type=float,default=1.);p.add_argument('--pericenter',type=float,default=.25)
    p.add_argument('--rd',type=float,default=1.25/12.,help='Scale length of bundled size-scaled model, not the old unscaled preset')
    p.add_argument('--pilot',action='store_true');p.add_argument('--prepare-only',action='store_true')
    args=p.parse_args();steps=args.duration/args.dt
    if args.n_per_galaxy<48 or args.threads<1 or min(args.duration,args.dt,args.eps,args.rd)<=0 or args.save_every<1 or not 0<args.pericenter<=args.separation:p.error('Invalid physical/numerical parameters')
    if not np.isclose(steps,round(steps),atol=1e-10,rtol=0):p.error('Duration must be an integer multiple of dt')
    if not np.isclose(args.eps,.009375,rtol=0,atol=1e-14):p.error('Use source-matched epsilon=0.009375')
    args.steps=round(steps);numba.set_num_threads(args.threads);out=args.out.resolve();out.mkdir(parents=True,exist_ok=True)
    native_path=Path(sys.modules[acceleration.__module__].__file__)
    meta=dict(schema=1,purpose='Exploratory low-N inclination demonstration, not Mice production.',source_sha256=sha(args.source),
        runner_sha256=sha(__file__),native_direct_sha256=sha(native_path),solver='parallel_direct',G=1.,eps=args.eps,dt=args.dt,
        duration=args.duration,steps=args.steps,save_every=args.save_every,n_per_galaxy=args.n_per_galaxy,threads=args.threads,
        seed_a=42,seed_b=43,q=1.,node_angles_deg=[0.,0.],nominal_separation=args.separation,nominal_pericenter=args.pericenter,
        reference_orbit='Point-mass parabolic; extended live core passage is measured.',rd=args.rd,
        rd_note='Bundled progenitor was uniformly size-scaled by 1.25 from Rd=1/12; this diagnostic uses Rd=1.25/12.',
        numpy=np.__version__,numba=numba.__version__)
    conf=out/'config.json'
    if conf.exists() and json.loads(conf.read_text())!=meta:raise ValueError('Configuration changed; use a new output folder.')
    write_json(conf,meta)
    a=sample(args.source,args.n_per_galaxy,42);b=sample(args.source,args.n_per_galaxy,43)
    print('Warming direct gravity and potential diagnostics; no force approximations or long production run.',flush=True)
    xx,vv,mm,cc,ix=sample(args.source,48,42);acceleration(xx,mm,args.eps,1.);potentials(xx,mm,np.zeros(len(mm),int),args.eps)
    cases=[('i000',0,False),('isolated',0,True)]
    if not args.pilot:cases.extend((f'i{inc:03d}',inc,False) for inc in [45,90,135,180])
    reports=[];stop_remaining=False
    for name,inc,isolated in cases:
        if stop_remaining and name not in ('i000','isolated'):continue
        state=prepare(a,b,inc,args,isolated);case_meta=dict(meta,inclination_requested_deg=inc)
        if args.prepare_only:
            folder=out/name;folder.mkdir(exist_ok=True);x,v,m,c,g,idx,measured=state
            write_npz(folder/'prepared_initial.npz',x=x,v=v,m=m,component=c,galaxy=g,parent_indices=idx)
            print(name,'actual inclinations:',measured,'N=',len(m),flush=True);continue
        report=run_case(out/name,state,case_meta,args);reports.append(report)
        if name=='i000':
            print('PROGRADE PILOT:',json.dumps(report),flush=True)
            if report['postpass_time_available'] is None or report['postpass_time_available']<.25:
                print('Skipping remaining inclinations: pilot does not provide 0.25 code units after a sustained first passage. The isolated control will still run. Inspect summary and separation before extending.');stop_remaining=True
    if reports:
        write_json(out/'batch_summary.json',dict(runs=reports,mode='pilot' if args.pilot else 'five_inclinations_plus_control',
            note='Inspect prograde passage and isolated drift before interpreting inclination differences. Plotting/rendering use saved trajectories; no rerun needed.'))
    print('Saved under:',out,flush=True)
    if args.pilot:print('Pilot complete. Inspect i000/summary.json and isolated/summary.json; omit --pilot to resume remaining inclinations without repeating completed cases.',flush=True)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('\nStopped. Complete saved frames are retained; repeat command to resume.',flush=True)
    except (OSError,ValueError,KeyError) as error:raise SystemExit(str(error))
