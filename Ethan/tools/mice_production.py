"""One collisionless Mice-inspired production encounter from the selected galaxy.

Standalone NumPy runner. Uses the existing WSL/Linux Zeno installation.
No parameter sweep, velocity rescaling or regenerated distribution function.
"""
import argparse,hashlib,json,os,struct,subprocess,time
from pathlib import Path
import numpy as np


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def linux_path(path):
    p=str(Path(path).resolve())
    return subprocess.check_output(['wsl','-d','Ubuntu','--','wslpath','-a',p],text=True).strip() if os.name=='nt' else p


def command(args,**kw):
    return subprocess.run((['wsl','-d','Ubuntu','--'] if os.name=='nt' else [])+list(args),check=True,**kw)


def unit(x):
    n=np.linalg.norm(x)
    if n<1e-14 or not np.isfinite(n):raise ValueError('Undefined direction')
    return x/n


def rotation(i,node):
    i,node=np.deg2rad([i,node]);c,s=np.cos(node),np.sin(node)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])@np.array([[1,0,0],[0,np.cos(i),-np.sin(i)],[0,np.sin(i),np.cos(i)]])


def spin(x,v,m,disk):
    xx=x[disk]-np.average(x[disk],axis=0,weights=m[disk])
    vv=v[disk]-np.average(v[disk],axis=0,weights=m[disk])
    return unit(np.sum(m[disk,None]*np.cross(xx,vv),axis=0))


def prepare(source,out,args):
    with np.load(source,allow_pickle=False) as d:
        x=d['x'].astype(float);v=d['v'].astype(float);m=d['m'].astype(float);c=d['component'].copy();g=d['galaxy']
        if x.ndim==3:
            if not np.isclose(d['t'][0],0):raise ValueError('Need the initial state at t=0')
            x=x[0];v=v[0]
        source_meta=json.loads(d['metadata'].item())
    if len(np.unique(g))!=1 or [int(np.sum(c==k)) for k in range(3)]!=[12288,4096,32768]:raise ValueError('Use the selected full 49,152-particle isolated model')
    if not all(np.isfinite(q).all() for q in [x,v,m]) or np.any(m<=0):raise ValueError('Invalid particle state')
    eps=float(source_meta.get('eps',source_meta.get('epsilon',-1)))
    if not np.isclose(eps,.009375,rtol=0,atol=1e-14):raise ValueError('Selected source must declare epsilon=0.009375')
    origin=np.average(x,axis=0,weights=m);bulk=np.average(v,axis=0,weights=m)
    xx=x-origin;vv=v-bulk;normal=spin(xx,vv,m,c==0)
    e1=np.array([1.,0.,0.])
    if abs(e1@normal)>.9:e1=np.array([0.,1.,0.])
    e1=unit(e1-normal*(e1@normal));basis=np.stack([e1,np.cross(normal,e1),normal])
    # A proper common rotation of all components aligns the measured native
    # spin to +z, avoiding assumptions about the generator's handedness.
    canonical_x=xx@basis.T;canonical_v=vv@basis.T
    if not np.allclose(basis@basis.T,np.eye(3),atol=1e-12) or not np.isclose(np.linalg.det(basis),1,atol=1e-12):raise ValueError('Invalid canonical frame')
    total=float(m.sum());mu=2*total;sep=args.separation;rp=args.pericenter
    rel_r=np.array([sep,0.,0.]);rel_v=np.array([-np.sqrt(2*mu*(sep-rp)/sep**2),np.sqrt(2*mu*rp)/sep,0.])
    phi=float(np.degrees(np.arctan2(2*np.sqrt(rp*(sep-rp))/sep,2*rp/sep-1)))
    nodes=[phi+offset for offset in args.node_offsets]
    xs=[];vs=[];checks=[]
    orbit_normal=unit(np.cross(rel_r,rel_v))
    for j,(inc,node) in enumerate(zip(args.inclinations,nodes)):
        r=rotation(inc,node);dx=(-.5 if j==0 else .5)*rel_r;dv=(-.5 if j==0 else .5)*rel_v
        gx=canonical_x@r.T+dx;gv=canonical_v@r.T+dv
        s=spin(gx,gv,m,c==0);measured=float(np.degrees(np.arccos(np.clip(s@orbit_normal,-1,1))))
        if abs(measured-inc)>1e-8:raise ValueError('Measured disk spin does not match intended inclination')
        kinetic_change=float(np.sum(m[:,None]*(gv-dv)**2)/np.sum(m[:,None]*vv**2)-1)
        if abs(kinetic_change)>1e-11:raise ValueError('Rigid placement changed internal kinetic energy')
        checks.append(dict(galaxy=j,measured_inclination_deg=measured,spin_unit_vector=s.tolist(),node_angle_deg=node,relative_internal_kinetic_change=kinetic_change))
        xs.append(gx);vs.append(gv)
    x=np.concatenate(xs);v=np.concatenate(vs);mm=np.tile(m,2);cc=np.tile(c,2);gg=np.repeat([0,1],len(m))
    meta=dict(setup='Mice production encounter',purpose='Presentation production, not a new validation campaign',
        source=str(source.resolve()),source_sha256=sha(source),source_metadata=source_meta,
        eps=eps,dt=args.dt,theta=args.theta,usequad=True,G=1.,duration=args.duration,save_every=args.save_every,
        nominal_separation=sep,nominal_pericenter=rp,nominal_eccentricity=1.,mass_ratio=1.,
        orientations=[[i,n] for i,n in zip(args.inclinations,nodes)],reference_pericenter_angle_deg=phi,
        node_offsets_from_reference_pericenter_deg=args.node_offsets,geometry_checks=checks,
        canonical_rotation=basis.tolist(),canonicalization='Rigid rotation of all components using measured disk angular momentum; internal distances/velocities retained.',
        centering='Whole-galaxy mass center and bulk velocity removed before barycentric placement.',
        sampling='Same selected finite-N realization placed twice; not two independent seed realizations.',
        geometry_convention='Rz(node) Rx(inclination) applied to a measured +z spin. node=point-mass reference periapsis azimuth + recorded offset. These offsets are not silently equated to published omega.',
        caveat='Collisionless reference-style progenitors with residual isolated evolution. Mice-inspired geometry, not an exact published or observationally validated fit.',
        references=['https://arxiv.org/abs/astro-ph/0402248','https://arxiv.org/abs/0811.3039'])
    out.mkdir(parents=True,exist_ok=False)
    np.savez_compressed(out/'initial_particles.npz',x=x,v=v,m=mm,component=cc,galaxy=gg,metadata=json.dumps(meta))
    np.savez_compressed(out/'prepared_trajectory.npz',t=np.array([0.]),x=x[None],v=v[None],m=mm,component=cc,galaxy=gg,metadata=json.dumps(meta))
    (out/'config.json').write_text(json.dumps(meta,indent=2))
    with (out/'initial.txt').open('w') as f:
        f.write(str(len(mm))+'\n');np.savetxt(f,np.column_stack([mm,x,v]),fmt='%.17g')
    print('Measured geometry:',json.dumps(checks,indent=2),flush=True)
    return x,v,mm,cc,gg,meta


def convert(binary,out,initial,meta):
    x0,v0,m,c,g=initial;ts=[];xx=[];vv=[]
    with Path(binary).open('rb') as f:
        while header:=f.read(12):
            if len(header)!=12:raise ValueError('Incomplete snapshot header')
            n,t=struct.unpack('<id',header);rows=np.fromfile(f,dtype='<f8',count=n*7)
            if n!=len(m) or rows.size!=n*7:raise ValueError('Incomplete or mismatched frame')
            rows=rows.reshape(n,7)
            if not np.isfinite(rows).all() or not np.allclose(rows[:,0],m,rtol=1e-12,atol=0):raise ValueError('Snapshot particle data invalid')
            ts.append(t);xx.append(rows[:,1:4].astype(np.float32));vv.append(rows[:,4:7].astype(np.float32))
    if len(ts)<1 or not np.isclose(ts[0],0) or np.any(np.diff(ts)<=0):raise ValueError('Missing initial or invalid output times')
    if not np.allclose(xx[0],x0,rtol=2e-6,atol=2e-6) or not np.allclose(vv[0],v0,rtol=2e-6,atol=2e-6):raise ValueError('Initial snapshot roundtrip failed')
    np.savez_compressed(out,t=np.array(ts),x=np.stack(xx),v=np.stack(vv),m=m,component=c,galaxy=g,metadata=json.dumps(meta))
    return ts


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,default=Path(__file__).with_name('selected_progenitor.npz'))
    p.add_argument('--out',type=Path,required=True);p.add_argument('--zeno-root',default='/home/whisky/nbody-tools/zeno-reference')
    p.add_argument('--duration',type=float,default=1.25);p.add_argument('--dt',type=float,default=1/512);p.add_argument('--save-every',type=int,default=8)
    p.add_argument('--theta',type=float,default=.7);p.add_argument('--separation',type=float,default=1.);p.add_argument('--pericenter',type=float,default=.2)
    p.add_argument('--inclinations',type=float,nargs=2,default=[25.,40.]);p.add_argument('--node-offsets',type=float,nargs=2,default=[-30.,60.])
    p.add_argument('--prepare-only',action='store_true');p.add_argument('--export-only',action='store_true')
    args=p.parse_args();out=args.out.resolve()
    if args.prepare_only and args.export_only:p.error('Choose preparation or export, not both')
    if not 0<args.pericenter<=args.separation or not 0<args.theta<=1 or min(args.duration,args.dt)<=0 or args.save_every<1:p.error('Invalid orbit or numerical parameters')
    if not all(0<=i<=180 for i in args.inclinations):p.error('Inclinations must be 0..180 degrees')
    if not np.isclose(args.duration/args.dt,round(args.duration/args.dt),atol=1e-10,rtol=0):p.error('Duration must be an integer multiple of dt')
    if args.export_only:
        with np.load(out/'initial_particles.npz',allow_pickle=False) as d:initial=tuple(d[k].copy() for k in ['x','v','m','component','galaxy'])
        meta=json.loads((out/'config.json').read_text())
    else:
        x,v,m,c,g,meta=prepare(args.source.resolve(),out,args);initial=(x,v,m,c,g)
    if args.prepare_only:
        print('Prepared:',out/'prepared_trajectory.npz','\nNo evolution launched.');return
    root=args.zeno_root.rstrip('/');work=linux_path(out);bridge=work+'/snapshot_bridge'
    if not args.export_only:
        command(['gcc','-std=gnu99','-DLINUX','-DDOUBLEPREC','-include','unistd.h','-Wno-error=implicit-function-declaration',
            '-I'+root+'/inc','-o',bridge,linux_path(Path(__file__).with_name('zeno_snapshot_bridge.c')),'-L'+root+'/lib','-lNBody','-lClib','-lgsl','-lgslcblas','-lm'])
        command([bridge,'mode=import','in='+work+'/initial.txt','out='+work+'/initial.snap'])
        cmd=[root+'/bin/treecode_dp','in='+work+'/initial.snap','out='+work+'/encounter.snap','save='+work+'/state_%d','log='+work+'/tree.log',
            'eps='+str(meta['eps']),'theta='+str(meta['theta']),'usequad=true','dtime='+str(meta['dt']),
            'tstop='+str(meta['duration']),'dtout='+str(meta['dt']*meta['save_every']),'outputs=Mass,Position,Velocity']
        meta['tree_command']=cmd
        meta['solver_sha256']=command(['sha256sum',root+'/bin/treecode_dp'],capture_output=True,text=True).stdout.split()[0]
        (out/'config.json').write_text(json.dumps(meta,indent=2));print('Running 98,304-particle production encounter.',flush=True)
        prefix=['wsl','-d','Ubuntu','--'] if os.name=='nt' else []
        process=subprocess.Popen(prefix+cmd,stdout=(out/'solver_stdout.log').open('w'),stderr=subprocess.STDOUT)
        previous=''
        try:
            while process.poll() is None:
                log=out/'tree.log'
                if log.exists():
                    candidates=[]
                    for line in log.read_text(errors='replace').splitlines():
                        words=line.split()
                        if len(words)==8:
                            try:[float(w) for w in words]
                            except ValueError:continue
                            candidates.append(line.strip())
                    if candidates and candidates[-1]!=previous:
                        previous=candidates[-1];words=previous.split();print('Zeno t='+words[0]+' / '+str(meta['duration'])+'; CPU minutes='+words[-1],flush=True)
                time.sleep(5)
        except KeyboardInterrupt:
            process.terminate();process.wait();print('Interrupted; existing snapshots remain. Use --export-only to recover saved output.');return
        if process.returncode:raise RuntimeError('Zeno failed; inspect solver_stdout.log and tree.log')
    # Zeno refuses an existing export filename. Keep previous exports intact.
    export_name='frames.bin'
    if (out/export_name).exists():
        export_name='frames_'+str(time.time_ns())+'.bin'
    command([bridge,'mode=export','in='+work+'/encounter.snap','out='+work+'/'+export_name])
    times=convert(out/export_name,out/'run_trajectory.npz',initial,meta)
    print(f'Saved {len(times)} frames through t={times[-1]:g}: {out / "run_trajectory.npz"}',flush=True)
    if not np.isclose(times[-1],meta['duration'],rtol=0,atol=meta['dt']/8):print('Partial trajectory only; do not label as a completed production run.')


if __name__=='__main__':main()
