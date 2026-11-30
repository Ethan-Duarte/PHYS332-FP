"""Reuse an overnight batch's generated progenitor for a smaller direct Mice run.
Save in Ethan/tools beside run_overnight_batch.py. Existing results are preserved.
"""
import argparse, importlib.util, json, os, sys
from pathlib import Path
import numpy as np


def imported(path,name):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);sys.modules[name]=module
    spec.loader.exec_module(module);return module


def prepare(batch,out,total,runner,bench,geometry):
    parent=batch/'initial_conditions'/'progenitor.npz'
    initial=out/'initial_pair.npz'
    expected=dict(parent_sha256=runner.digest(parent),total_n=total,seed=42,
                  geometry='Privon Table 2; original scale',recipe_sha256=runner.digest(__file__))
    config=out/'preparation.json'
    out.mkdir(parents=True,exist_ok=True)
    if config.exists():
        if json.loads(config.read_text())!=expected:raise ValueError('Existing preparation differs; use a different --out')
        if initial.exists():return initial
    elif initial.exists():raise ValueError('Initial file exists without preparation record; use a new --out')
    x,v,m,c,chosen=bench.sample(parent,total//2,42)
    # Recenter and measure the sampled spin, then apply the same two target spins.
    # Component masses are preserved by the stratified sampler.
    centers,bulk=geometry.reference_orbit([float(m.sum())]*2)
    spin=geometry.disk_spin(x,v,m,c);positions=[];velocities=[]
    for host,(inc,omega) in enumerate([(15.,325.),(25.,200.)]):
        rot=geometry.spin_rotation(spin,geometry.identikit_physical_spin(inc,omega))
        positions.append(x@rot.T+centers[host]);velocities.append(v@rot.T+bulk[host])
    px=np.concatenate(positions);pv=np.concatenate(velocities);pm=np.tile(m,2)
    pc=np.tile(c,2);pg=np.repeat([0,1],len(m))
    audit=geometry.geometry_audit(px,pv,pm,pc,pg)
    source=runner.load_initial(parent)[-1]
    meta=dict(source,setup='Reduced particle sampling of overnight original-scale progenitor; Privon Table-2 geometry',
              eps=.0075,dt=1/1024,geometry_audit=audit,total_n=total,
              sampled_parent_indices=chosen.tolist(),parent_sha256=expected['parent_sha256'],
              resolution_note='Stratified subsample, preserving component masses. Not independent equilibrium generation or a continuation of the high-N trajectory.')
    runner.atomic_json(config,expected);runner.atomic_json(out/'geometry_audit.json',audit)
    temporary=out/'initial_pair.tmp'
    with temporary.open('wb') as f:np.savez_compressed(f,t=[0.],x=[px],v=[pv],m=pm,component=pc,galaxy=pg,metadata=json.dumps(meta))
    os.replace(temporary,initial)
    print('Prepared:',total,'total particles; component counts per galaxy:',[int(np.sum(c==k)) for k in [0,1,2]],flush=True)
    return initial


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batch',type=Path);p.add_argument('--out',type=Path)
    p.add_argument('--total-n',type=int,default=32768);p.add_argument('--threads',type=int,default=4)
    p.add_argument('--prepare-only',action='store_true')
    a=p.parse_args();repo=Path(__file__).resolve().parent.parent
    if not (repo/'nbody').is_dir():p.error('Save in Ethan/tools')
    sys.path.insert(0,str(repo))
    batch=a.batch or Path(Path('last_overnight_batch.txt').read_text(encoding='utf-8-sig').strip())
    batch=batch.resolve()
    if a.total_n<32 or a.total_n%32 or a.total_n>131072:p.error('Total N must be a multiple of 32, from 32 to 131072')
    out=a.out.resolve() if a.out else batch/f'mice_{a.total_n}_direct'
    for needed in [repo/'tools/run_overnight_batch.py',batch/'initial_conditions/progenitor.npz',batch/'harness/benchmark_solver_batch.py',batch/'harness/prepare_reference.py']:
        if not needed.is_file():raise FileNotFoundError(needed)
    runner=imported(repo/'tools/run_overnight_batch.py','smaller_mice_runner')
    bench=imported(batch/'harness/benchmark_solver_batch.py','smaller_mice_benchmark')
    geometry=imported(batch/'harness/prepare_reference.py','smaller_mice_geometry')
    import numba
    if not 1<=a.threads<=numba.config.NUMBA_NUM_THREADS:p.error('Invalid thread count')
    numba.set_num_threads(a.threads)
    initial=prepare(batch,out,a.total_n,runner,bench,geometry)
    if a.prepare_only:return
    if os.name=='nt':
        import ctypes
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)
    try:
        runner.evolve_disk(initial,out/'encounter',2.5,1/1024,4,'parallel_direct',.5,.0075,bench.energy,a.threads)
    finally:
        if os.name=='nt':ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:
        print('\nStopped. Repeat the same command to resume the smaller run.',flush=True)
        sys.exit(130)
