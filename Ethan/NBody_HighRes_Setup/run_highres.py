"""Launch a 65,536-particle Mice encounter from Ethan on Windows or Linux."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
COUNTS=[12288,4096,16384]

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def pole(x,v,m):
    h=np.sum(m[:,None]*np.cross(x-np.average(x,axis=0,weights=m),v-np.average(v,axis=0,weights=m)),axis=0)
    return h/np.linalg.norm(h)

def orient(a,b):
    u=np.cross(a,b)
    x,y,z=u
    k=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    if a@b <= -1+1e-10:
        raise ValueError('Antipodal orientation requires an explicit rotation axis')
    return np.eye(3)+k+k@k/(1+a@b)

def assemble(data,control):
    mass=data[:,0].copy()
    comp=np.repeat([0,1,2],COUNTS)
    for c,total in enumerate([.1875,.0625,1.]):
        mass[comp==c]*=total/mass[comp==c].sum()
    x=data[:,1:4].copy();v=data[:,4:7].copy()
    x-=np.average(x,weights=mass,axis=0);v-=np.average(v,weights=mass,axis=0)
    disk=comp==0; source=pole(x[disk],v[disk],mass[disk])
    xx=[];vv=[]
    with np.load(control) as z:
        for h in [0,1]:
            host=z['galaxy']==h;d=host&(z['component']==0)
            target=pole(z['x'][d],z['v'][d],z['m'][d])
            rot=orient(source,target)
            np.testing.assert_allclose(rot@rot.T,np.eye(3),atol=1e-12)
            center=np.average(z['x'][host],weights=z['m'][host],axis=0)
            bulk=np.average(z['v'][host],weights=z['m'][host],axis=0)
            xx.append(x@rot.T+center);vv.append(v@rot.T+bulk)
    return dict(x=np.concatenate(xx),v=np.concatenate(vv),m=np.tile(mass,2),component=np.tile(comp,2),galaxy=np.repeat([0,1],len(mass)),t=0.)

def record(root,name,content):
    (root/name).write_text(json.dumps(content,indent=2))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--zeno-root')
    p.add_argument('--out',type=Path,default=Path('results')/('mice_highres_'+time.strftime('%Y%m%d_%H%M%S')))
    p.add_argument('--check-only',action='store_true')
    p.add_argument('--smoke',action='store_true',help='Generate full initial state but evolve only eight steps')
    a=p.parse_args()
    if os.name=='nt':
        def linux(path):
            return subprocess.check_output(['wsl','--','wslpath','-a',str(Path(path).resolve())],text=True).strip()
        cmd=['wsl','--','python3',linux(__file__),'--out',linux(a.out)]
        if a.zeno_root:cmd+=['--zeno-root',str(a.zeno_root)]
        if a.check_only:cmd+=['--check-only']
        if a.smoke:cmd+=['--smoke']
        subprocess.run(cmd,check=True)
        return
    root=Path(a.zeno_root or os.environ.get('ZENO_REFERENCE',Path.home()/'nbody-tools/zeno-reference'))
    root=root.expanduser().resolve()
    tools=['treecode_dp','gsprealize','halogsp','tablegsp','expdgsp','gspadd','gspsmooth']
    missing=[str(root/'bin'/k) for k in tools if not (root/'bin'/k).is_file()]
    if missing:
        raise FileNotFoundError('Configured Zeno installation required. Use --zeno-root with its Linux directory. Missing: '+', '.join(missing))
    subprocess.run(['gcc','--version'],stdout=subprocess.DEVNULL,check=True)
    print('Zeno installation:',root,flush=True)
    if a.check_only:
        print('Preflight passed. NumPy, gcc and required Zeno executables found. No evolution launched.')
        return
    out=a.out.resolve();out.mkdir(parents=True,exist_ok=False)
    # gspadd interprets spaces itself. Generate components on the Linux filesystem.
    import tempfile
    work=Path(tempfile.mkdtemp(prefix='mice-highres-'))
    record(out,'work_location.json',{'linux_work_directory':str(work)})
    generator=work/'components'
    subprocess.run([sys.executable,str(HERE/'generate_components.py'),'--root',str(root),
                    '--disk','12288','--bulge','4096','--halo','16384','--seed','42','--out',str(generator)],check=True)
    bridge=work/'bridge'
    subprocess.run(['gcc','-std=gnu99','-DLINUX','-DDOUBLEPREC','-include','unistd.h','-I'+str(root/'inc'),
                    '-L'+str(root/'lib'),'-o',str(bridge),str(HERE/'snapshot_bridge.c'),'-lNBody','-lClib','-lgsl','-lgslcblas','-lm'],check=True)
    parts=[]
    for name,count in zip(['disk','bulge','halo'],COUNTS):
        target=work/(name+'.bin')
        subprocess.run([str(bridge),'mode=export','in='+str(generator/(name+'.snap')),'out='+str(target)],check=True)
        with target.open('rb') as f:
            n,t=struct.unpack('<id',f.read(12))
            assert n==count and t==0
            arr=np.fromfile(f,dtype='<f8',count=n*7).reshape(n,7)
            assert not f.read(1) and np.isfinite(arr).all() and (arr[:,0]>0).all()
        parts.append(arr)
    init=assemble(np.concatenate(parts),HERE/'control_initial.npz')
    np.savez_compressed(out/'initial_particles.npz',**init)
    for h in [0,1]:
        for c,count in enumerate(COUNTS):
            assert np.sum((init['galaxy']==h)&(init['component']==c))==count
    with (work/'initial.txt').open('w') as f:
        f.write('65536\n')
        # Revert the physical reflection during numerical evolution, as in the low-N run.
        np.savetxt(f,np.c_[init['m'],init['x']*[1,1,-1],init['v']*[1,1,-1]],fmt='%.17g')
    subprocess.run([str(bridge),'mode=import','in='+str(work/'initial.txt'),'out='+str(work/'initial.snap')],check=True)
    duration=1/64 if a.smoke else 3.25
    tree=root/'bin/treecode_dp'
    command=[str(tree),'in='+str(work/'initial.snap'),'out='+str(out/'encounter.snap'),
             'dtime=.001953125',f'tstop={duration}','dtout=.015625','eps=.0075','theta=.5','usequad=true',
             'options=bh86','outputs=Mass,Position,Velocity']
    record(out,'config.json',dict(particles=65536,counts_per_host=COUNTS,
        initial_sha256=sha(out/'initial_particles.npz'),control_sha256=sha(HERE/'control_initial.npz'),
        tree_sha256=sha(tree),command=command,camera=json.loads((HERE/'control_diagnostics.json').read_text())['preferred_i20'],
        construction='Fresh Zeno samples with original approximate isothermal-sheet vertical velocities. Same realization reused in both galaxies.',
        note='New particle realization; match to the low-N morphology must be checked. Progenitor equilibrium remains unvalidated.'))
    print('Prepared 65,536 particles. Starting tree evolution. Live log:',out/'tree.log',flush=True)
    start=time.monotonic()
    with (out/'tree.log').open('w') as log:subprocess.run(command,stdout=log,stderr=log,check=True)
    subprocess.run([str(bridge),'mode=export','in='+str(out/'encounter.snap'),'out='+str(work/'trajectory.bin')],check=True)
    xs=[];vs=[];ts=[];centers=[]
    with (work/'trajectory.bin').open('rb') as f:
        while head:=f.read(12):
            n,t=struct.unpack('<id',head);assert n==65536
            arr=np.fromfile(f,dtype='<f8',count=n*7).reshape(n,7)
            assert np.isfinite(arr).all()
            np.testing.assert_array_equal(arr[:,0],init['m'])
            x=arr[:,1:4]*[1,1,-1];v=arr[:,4:7]*[1,1,-1]
            if not ts:
                np.testing.assert_array_equal(x,init['x']);np.testing.assert_array_equal(v,init['v'])
            stars=init['component']!=2
            ts.append(t);xs.append(x[stars].astype('float32'));vs.append(v[stars].astype('float32'))
            centers.append([np.median(x[(init['galaxy']==h)&(init['component']==1)],axis=0) for h in [1,0]])
    np.testing.assert_array_equal(ts,np.arange(round(duration*64)+1)/64)
    np.savez_compressed(out/'stellar_trajectory.npz',t=ts,x=xs,v=vs,centers=centers,
        **{k:init[k][stars] for k in ['m','component','galaxy']})
    record(out,'completion.json',dict(frames=len(ts),end_t=ts[-1],seconds=time.monotonic()-start,initial_exact=True,masses_checked_all_frames=True))
    subprocess.run([sys.executable,str(HERE/'preview.py'),str(out)],check=True)
    import zipfile
    with zipfile.ZipFile(out/'return_to_chat.zip','w',zipfile.ZIP_DEFLATED) as z:
        for name in ['config.json','completion.json','matched.json','overlay.jpg','matched_stellar_frames.npz']:
            if (out/name).exists():z.write(out/name,name)
    print('Complete. Send:',out/'return_to_chat.zip',flush=True)

if __name__=='__main__':main()
