"""Prepare and evolve regenerated wider Zeno disks. Experimental moment correction, not a validated DF."""
import argparse, csv, hashlib, json, os, struct, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre, ellipk, ellipe
from scipy.interpolate import RegularGridInterpolator
from scipy.integrate import cumulative_trapezoid
from numba import njit, prange, set_num_threads
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent if HERE.name=='tools' else HERE))
from nbody.gravity.parallel_direct import acceleration
from nbody.encounters import rotation

def vertical_jeans_variance(z, restoring_force, height):
    """Solve rho*sigma_z^2 = integral_z^infinity rho*g_z dz.

    Assumes an axisymmetric stationary target with zero R-z stress. Matching
    this moment is necessary under that assumption, not a full DF solution.
    The supplied grid must reach negligible target density at its upper edge.
    """
    z = np.asarray(z, float)
    force = np.asarray(restoring_force, float)
    if (height <= 0 or z.ndim != 1 or len(z) < 3 or z[0] != 0
            or np.any(np.diff(z) <= 0) or force.shape[-1] != len(z)
            or not np.isfinite(force).all() or np.any(force < -1e-10)):
        raise ValueError('Invalid vertical Jeans grid or restoring force')
    rho = 1 / np.cosh(z / height)**2
    if rho[-1] > 1e-10:
        raise ValueError('Vertical grid must extend into negligible target density')
    integrand = rho * np.maximum(force, 0)
    pressure = -cumulative_trapezoid(integrand[..., ::-1], z[::-1], axis=-1,
                                     initial=0)[..., ::-1]
    return pressure / rho

EPS = .0075
ZD = .0075
RD = 1/12


def quad_disk(order=8, vertical=64):
    alpha, cutoff = 9.6, 1.25
    t,w=roots_legendre(order)
    edges=np.linspace(0,cutoff,65)
    half=(edges[1:]-edges[:-1])/2
    radius=((edges[:-1,None]+edges[1:,None])/2+half[:,None]*t).ravel()
    rw=(half[:,None]*w).ravel()
    u,uw=roots_legendre(vertical)
    mass=(.1875*alpha**2*radius*np.exp(-alpha*radius)*rw)[:,None]*(uw/2)[None,:]
    mass/=1-(1+alpha*cutoff)*np.exp(-alpha*cutoff)
    return radius[:,None],(ZD*np.arctanh(u))[None,:],mass


def disk_field(points, quadrature, acceleration=False):
    rp, zp, mass = quadrature
    values = []
    for start in range(0, len(points), 12):
        q = points[start:start+12]
        R = q[:,0,None,None]
        dz = q[:,1,None,None]-zp
        ap = (R+rp)**2+dz*dz+EPS*EPS
        am = (R-rp)**2+dz*dz+EPS*EPS
        m = 4*R*rp/ap
        K = ellipk(m)
        if acceleration:
            E = ellipe(m)
            az = -2/np.pi*np.sum(mass*dz*E/(am*np.sqrt(ap)),axis=(1,2))
            ar = -np.sum(mass*(K-(rp*rp-R*R+dz*dz+EPS*EPS)*E/am)/
                         (np.pi*R*np.sqrt(ap)),axis=(1,2))
            values.append(np.column_stack([ar,az]))
        else:
            values.append(-2/np.pi*np.sum(mass*K/np.sqrt(ap),axis=(1,2)))
    return np.concatenate(values)


def sphere_quadrature():
    # Composite logarithmic quadrature with explicit taper breakpoints.
    edges = np.unique(np.r_[0, np.geomspace(1e-7, 80, 301), .98015, 4.])
    t,w = roots_legendre(8)
    s = ((edges[:-1,None]+edges[1:,None])/2+
         (edges[1:,None]-edges[:-1,None])*t/2).ravel()
    sw = ((edges[1:,None]-edges[:-1,None])*w/2).ravel()
    a,b = .02,4.
    rb = a/(2*np.pi*b*(a+b)**3)
    norm = .0625/(b*b/(b+a)**2+2*np.pi*b**3*rb)
    bulge = np.where(s<=b, norm*a/(2*np.pi*s*(s+a)**3),
                     norm*rb*(b/s)**2*np.exp(-2*(s-b)/b))
    a,b = .25,.98015
    mu = .16/(np.log(2)-.5)
    rb = mu/(4*np.pi*b*(a+b)**2)
    gamma = b/a-(a+3*b)/(a+b)
    halo = np.where(s<=b, mu/(4*np.pi*s*(a+s)**2),
                    rb*(s/b)**gamma*np.exp(-(s-b)/a))
    return s, 4*np.pi*s*s*(bulge+halo)*sw


def sphere_field(radii, quadrature, acceleration=False):
    s, mass = quadrature
    result=[]
    for start in range(0,len(radii),128):
        r=np.asarray(radii[start:start+128])[:,None]
        hp=np.sqrt((r+s)**2+EPS*EPS)
        hm=np.sqrt((r-s)**2+EPS*EPS)
        # Rationalized shell potential avoids cancellation near r=0.
        potential=-2/(hp+hm)
        if acceleration:
            derivative=-2*((r+s)/hp+(r-s)/hm)/(hp+hm)**2
            result.append(np.sum(mass*derivative,axis=1))
        else:
            result.append(np.sum(mass*potential,axis=1))
    return np.concatenate(result)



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


BRIDGE_SOURCE='/* Original format adapter using the Zeno snapshot API.\n * Zeno: Joshua E. Barnes, https://github.com/joshuabarnes/zeno\n * Compile with -DDOUBLEPREC and link libNBody/libClib.\n */\n#include "stdinc.h"\n#include "getparam.h"\n#include "filestruct.h"\n#include "vectmath.h"\n#include "phatbody.h"\n#include "strset.h"\n#include <stdint.h>\n\nstring defv[] = {";NPZ-runner snapshot adapter", "mode=import", "in=???", "out=???", "VERSION=1.0", NULL};\nint main(int argc, string argv[]) {\n    string tags[] = {MassTag, PosTag, VelTag, NULL}, got[MaxBodyFields];\n    bodyptr bodies = NULL, p;\n    int n, i, k;\n    real t = 0;\n    double row[7];\n    stream input, output;\n    initparam(argv, defv);\n    layout_body(tags, Precision, NDIM);\n    input = stropen(getparam("in"), "r");\n    output = stropen(getparam("out"), "w");\n    if (streq(getparam("mode"), "import")) {\n        if (fscanf(input, "%d", &n) != 1 || n < 1) error("Invalid particle count\\n");\n        bodies = allocate(n * SizeofBody);\n        for (i=0; i<n; i++) {\n            p = NthBody(bodies, i);\n            for (k=0; k<7; k++) if (fscanf(input, "%lf", row+k) != 1) error("Incomplete input\\n");\n            Mass(p)=row[0];\n            for(k=0;k<3;k++) { Pos(p)[k]=row[k+1]; Vel(p)[k]=row[k+4]; }\n        }\n        put_history(output);\n        put_snap(output, &bodies, &n, &t, tags);\n    } else if (streq(getparam("mode"), "export")) {\n        get_history(input);\n        while (get_snap(input, &bodies, &n, &t, got, FALSE, NULL)) {\n            int32_t count = n; double time = t;\n            if(!set_member(got,MassTag) || !set_member(got,PosTag) || !set_member(got,VelTag)) error("Missing frame fields\\n");\n            if(fwrite(&count,4,1,output)!=1 || fwrite(&time,8,1,output)!=1) error("Write failed\\n");\n            for(i=0;i<n;i++) {\n                p=NthBody(bodies,i); row[0]=Mass(p);\n                for(k=0;k<3;k++) {row[k+1]=Pos(p)[k];row[k+4]=Vel(p)[k];}\n                if(fwrite(row,8,7,output)!=7) error("Write failed\\n");\n            }\n            skip_history(input);\n        }\n    } else error("Unknown mode\\n");\n    fclose(input); fclose(output); return 0;\n}\n'

def linux_path(path):
    path=str(Path(path).resolve())
    return subprocess.check_output(['wsl','-d','Ubuntu','--','wslpath','-a',path],text=True).strip() if os.name=='nt' else path

def linux_run(args):
    subprocess.run((['wsl','-d','Ubuntu','--'] if os.name=='nt' else [])+args,check=True)

def evolve(out,x,v,m,c,g,meta,duration,dt,save_every):
    out.mkdir()
    x=x.copy();v=v.copy();frames=[];vels=[];times=[];rows=[];e0=None
    acc=acceleration(x,m,meta['eps']);start=time.perf_counter()
    for step in range(round(duration/dt)+1):
        if step:
            v+=.5*dt*acc;x+=dt*v;acc=acceleration(x,m,meta['eps']);v+=.5*dt*acc
        if step%save_every and step!=round(duration/dt): continue
        if not np.isfinite(x).all() or not np.isfinite(v).all():raise RuntimeError('Nonfinite evolution')
        e=float(.5*np.sum(m[:,None]*v*v)+potential_energy(x,m,meta['eps']))
        if e0 is None:e0=e
        k=(c==0)&(g==0);dx=x[k]-np.average(x[k],axis=0,weights=m[k])
        eig,axes=np.linalg.eigh((dx*m[k,None]).T@dx/m[k].sum())
        height=float(np.sqrt(max(eig[0],0)))
        sep=float(np.linalg.norm(np.median(x[(c==1)&(g==1)],axis=0)-np.median(x[(c==1)&(g==0)],axis=0))) if np.any(g==1) else np.nan
        rows.append([step*dt,sep,height,(e-e0)/abs(e0)])
        times.append(step*dt);frames.append(x.astype('float32'));vels.append(v.astype('float32'))
        if len(times)%16==0 or step==round(duration/dt):print(f'{out.name}: t={step*dt:.3f}/{duration:g}; energy error={(e-e0)/abs(e0):.3g}; {(time.perf_counter()-start)/60:.1f} min',flush=True)
    np.savez_compressed(out/'run_trajectory.npz',t=times,x=frames,v=vels,m=m,component=c,galaxy=g,metadata=json.dumps(dict(meta,duration=duration)))
    with (out/'diagnostics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['time','core_separation','disk_fitted_plane_rms_height','relative_energy_error']);w.writerows(rows)
    result=dict(max_sampled_abs_relative_energy_error=float(np.max(np.abs(np.array(rows)[:,3]))),initial_height=rows[0][2],final_height=rows[-1][2],note='Low-N realization; energy conservation does not establish equilibrium; heights measured in a fitted instantaneous disk plane.')
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    return result

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--components',required=True,help='Linux path to generated wider-disk directory')
    ap.add_argument('--baseline',required=True,type=Path,help='Existing speed_0p75/run_trajectory.npz')
    ap.add_argument('--out',required=True,type=Path)
    ap.add_argument('--zeno-root',default='/home/whisky/nbody-tools/zeno-reference')
    ap.add_argument('--duration',type=float,default=1.5)
    ap.add_argument('--dt',type=float,default=1/512)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--isolation-duration',type=float,default=.25)
    ap.add_argument('--nr',type=int,default=160)
    ap.add_argument('--nz',type=int,default=180)
    ap.add_argument('--prepare-only',action='store_true')
    a=ap.parse_args()
    if min(a.duration,a.dt,a.threads,a.isolation_duration)<=0 or a.nr<32 or a.nz<64:ap.error('Positive run parameters and nr>=32,nz>=64 required.')
    for dur in (a.duration,a.isolation_duration):
        if not np.isclose(dur/a.dt,round(dur/a.dt)):ap.error('Durations must be multiples of dt.')
    with np.load(a.baseline,allow_pickle=False) as f:
        if f['t'][0]!=0:ap.error('Baseline must include t=0')
        bx=f['x'][0].astype(float);bv=f['v'][0].astype(float);bm=f['m'];bc=f['component'];bg=f['galaxy'];oldmeta=json.loads(f['metadata'].item())
    if len(bm)!=4096 or not np.array_equal(np.unique(bg),[0,1]):ap.error('Use the 4096-particle speed_0p75 baseline.')
    if not np.isclose(float(oldmeta.get('velocity_factor',0)),.75):ap.error('Baseline metadata must identify velocity_factor=0.75.')
    geometry=oldmeta
    while 'orientations' not in geometry and 'source_metadata' in geometry: geometry=geometry['source_metadata']
    if 'orientations' not in geometry:ap.error('Missing original rotation-input geometry.')
    recipe_command=(['wsl','-d','Ubuntu','--'] if os.name=='nt' else [])+['cat',a.components.rstrip('/')+'/disk_change.json']
    recipe=json.loads(subprocess.check_output(recipe_command,text=True))
    if not (np.isclose(recipe.get('disk_inverse_scale',0),9.6) and np.isclose(recipe.get('disk_cutoff',0),1.25)):
        ap.error('Component recipe must identify alpha=9.6 and radial cutoff=1.25.')
    a.out.mkdir(parents=True,exist_ok=False)
    # Compile adapter in a fresh output directory; component files remain untouched.
    bridge_src=a.out/'snapshot_bridge.c';bridge_src.write_text(BRIDGE_SOURCE)
    work=linux_path(a.out);root=a.zeno_root.rstrip('/');bridge=work+'/snapshot_bridge'
    linux_run(['gcc','-std=gnu99','-DLINUX','-DDOUBLEPREC','-include','unistd.h','-Wno-error=implicit-function-declaration','-I'+root+'/inc','-o',bridge,linux_path(bridge_src),'-L'+root+'/lib','-lNBody','-lClib','-lgsl','-lgslcblas','-lm'])
    data=[];counts=[768,256,1024]
    for name,n in zip(['disk','bulge','halo'],counts):
        dest=a.out/(name+'.bin')
        linux_run([bridge,'mode=export','in='+a.components.rstrip('/')+'/'+name+'.snap','out='+work+'/'+name+'.bin'])
        with dest.open('rb') as stream:
            count,t=struct.unpack('<id',stream.read(12));arr=np.fromfile(stream,dtype='<f8',count=count*7).reshape(count,7)
            if count!=n or t!=0 or stream.read(1):raise ValueError('Unexpected component frame/count')
        data.append(arr)
    data=np.concatenate(data)
    if not np.isfinite(data).all() or np.any(data[:,0]<=0):raise ValueError('Invalid components')
    print('Computing vertical support in the wider disk + unchanged spheroid density model...',flush=True)
    # Exact softened quadrature, not the old narrow-disk correction table.
    R=np.r_[1e-6,np.geomspace(1e-5,1.26,a.nr-1)]
    z=ZD*np.sinh(np.linspace(0,np.arcsinh(15),a.nz))
    rr,zz=np.meshgrid(R,z,indexing='ij');pts=np.column_stack([rr.ravel(),zz.ravel()])
    dq=quad_disk();sq=sphere_quadrature();ad=disk_field(pts,dq,True)
    radii=np.linalg.norm(pts,axis=1);asp=sphere_field(radii,sq,True)
    gz=-(ad[:,1]+asp*pts[:,1]/radii)
    variance=vertical_jeans_variance(z,gz.reshape(rr.shape),ZD)
    # Independent higher-order disk quadrature check at off-grid points.
    probes=np.column_stack([np.geomspace(.002,1.24,28),np.linspace(.1,5,28)*ZD])
    low=disk_field(probes,dq,True);high=disk_field(probes,quad_disk(16,128),True)
    error=float(np.max(np.linalg.norm(low-high,axis=1)/np.maximum(np.linalg.norm(high,axis=1),1e-12)))
    (a.out/'field_checks.json').write_text(json.dumps(dict(disk_quadrature_max_relative_error=error,provisional_gate=.002,note='Numerical quadrature gate, not equilibrium validation.'),indent=2))
    if error>.002:raise RuntimeError('Quadrature check failed; no evolution launched.')
    r=np.hypot(data[:768,1],data[:768,2]);height=np.abs(data[:768,3])
    if np.any(height>z[-1]) or np.any(r>R[-1]):raise ValueError('Disk samples outside Jeans grid')
    target=RegularGridInterpolator((R,z),variance)(np.column_stack([np.maximum(r,R[0]),height]))
    previous=np.pi*ZD*.1875*9.6**2/(2*np.pi)*np.exp(-9.6*r)
    factors=np.sqrt(target/previous)
    if not np.isfinite(factors).all() or np.any(factors<=0):raise ValueError('Invalid vertical correction')
    data[:768,6]*=factors
    # Apply the SAME whole-galaxy scaling as the old best candidate.
    scale=1.25;mass=data[:,0];x=data[:,1:4]*scale;v=data[:,4:7]/np.sqrt(scale)
    x-=np.average(x,axis=0,weights=mass);v-=np.average(v,axis=0,weights=mass)
    comp=np.repeat([0,1,2],counts)
    pairx=[];pairv=[]
    for host in (0,1):
        k=bg==host;center=np.average(bx[k],axis=0,weights=bm[k]);bulk=np.average(bv[k],axis=0,weights=bm[k])
        rot=rotation(*geometry['orientations'][host])
        xx=x@rot.T+center;vv=v@rot.T+bulk
        # Detect an unintended prograde/retrograde reversal; do not silently flip.
        disk=(comp==0);old=(bg==host)&(bc==0)
        dx=bx[old]-np.average(bx[old],axis=0,weights=bm[old]);dv=bv[old]-np.average(bv[old],axis=0,weights=bm[old])
        oldL=np.sum(bm[old,None]*np.cross(dx,dv),axis=0)
        newL=np.sum(mass[disk,None]*np.cross(xx[disk]-center,vv[disk]-bulk),axis=0)
        if oldL@newL<=0:raise RuntimeError('Regenerated spin reverses baseline; no evolution launched.')
        pairx.append(xx);pairv.append(vv)
    meta=dict(setup='Regenerated 25% wider disk trial',backend='native parallel direct',eps=EPS*scale,dt=a.dt,source_components=a.components,
              baseline=str(a.baseline.resolve()),baseline_sha256=hashlib.sha256(a.baseline.read_bytes()).hexdigest(),
              disk_radial_factor_relative_to_baseline=1.25,whole_galaxy_scale=scale,orientations=geometry['orientations'],
              inherited_velocity_factor=.75,component_recipe=recipe,exported_components_sha256=hashlib.sha256(data.tobytes()).hexdigest(),vertical_factor_range=[float(factors.min()),float(factors.max())],
              field_quadrature_error=error,save_every=8,
              caveat='Experimental vertical Jeans moment correction with zero R-z stress; generator uses approximate radial/spheroid treatments. New low-N realization differs from the old sampled realization. Not certified equilibrium or an isolated disk-size causal comparison.')
    np.savez_compressed(a.out/'initial_pair.npz',t=[0.],x=[np.concatenate(pairx)],v=[np.concatenate(pairv)],m=np.tile(mass,2),component=np.tile(comp,2),galaxy=np.repeat([0,1],len(mass)),metadata=json.dumps(meta))
    (a.out/'config.json').write_text(json.dumps(meta,indent=2));print('Prepared pair; input bulk velocities retained without multiplying by 0.75 again.',flush=True)
    if a.prepare_only:return
    set_num_threads(a.threads);acceleration(x[:8],mass[:8],meta['eps']);potential_energy(x[:8],mass[:8],meta['eps'])
    isolated=evolve(a.out/'isolated',x,v,mass,comp,np.zeros(len(mass),dtype=int),meta,a.isolation_duration,a.dt,8)
    print('Short isolated diagnostic:',json.dumps(isolated),flush=True)
    evolve(a.out/'encounter',np.concatenate(pairx),np.concatenate(pairv),np.tile(mass,2),np.tile(comp,2),np.repeat([0,1],len(mass)),meta,a.duration,a.dt,8)
    print('Finished:',a.out.resolve()/'encounter'/'run_trajectory.npz',flush=True)

if __name__=='__main__':main()
