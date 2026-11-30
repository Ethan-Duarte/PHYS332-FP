"""Privon Table-2 orbit and measured spins; reduced-resolution Identikit-style live progenitors. Numerical/DF approximations documented."""
import argparse, csv, hashlib, json, os, struct, subprocess, sys, time
from pathlib import Path
import numpy as np
from scipy.special import roots_legendre, ellipk, ellipe
from scipy.interpolate import RegularGridInterpolator
from scipy.integrate import cumulative_trapezoid
from scipy.optimize import brentq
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
    alpha, cutoff = 12., 1.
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
        # Atomic rolling checkpoint every 0.5 time units, for power interruptions.
        checkpoint_steps=max(save_every,round(.5/dt/save_every)*save_every)
        if step%checkpoint_steps==0:
            temporary=out/'checkpoint.tmp'
            with temporary.open('wb') as stream:
                np.savez_compressed(stream,t=times,x=frames,v=vels,m=m,component=c,galaxy=g,metadata=json.dumps(dict(meta,duration=duration,checkpoint=True)))
            os.replace(temporary,out/'checkpoint.npz')
        if len(times)%16==0 or step==round(duration/dt):print(f'{out.name}: t={step*dt:.3f}/{duration:g}; energy error={(e-e0)/abs(e0):.3g}; {(time.perf_counter()-start)/60:.1f} min',flush=True)
    np.savez_compressed(out/'run_trajectory.npz',t=times,x=frames,v=vels,m=m,component=c,galaxy=g,metadata=json.dumps(dict(meta,duration=duration)))
    with (out/'diagnostics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['time','core_separation','disk_fitted_plane_rms_height','relative_energy_error']);w.writerows(rows)
    result=dict(max_sampled_abs_relative_energy_error=float(np.max(np.abs(np.array(rows)[:,3]))),initial_height=rows[0][2],final_height=rows[-1][2],note='Low-N realization; energy conservation does not establish equilibrium; heights measured in a fitted instantaneous disk plane.')
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    return result


GENERATOR_SOURCE='\n# Allow both `python tools/name.py` and `python -m tools.name` from Ethan.\nif __package__ in (None, ""):\n    import sys as _sys\n    from pathlib import Path as _Path\n    _sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))\n\nimport math\nimport argparse\nimport hashlib\nimport json\nimport os\nimport subprocess\nfrom datetime import datetime\nfrom pathlib import Path\n\nparser = argparse.ArgumentParser(description=\'Reference-style Zeno candidate; approximate sheet velocities, not certified equilibrium\')\nparser.add_argument(\'--root\',type=Path,default=Path(os.environ.get(\'ZENO_REFERENCE\',str(Path.home()/\'nbody-tools/zeno-reference\'))))\nparser.add_argument(\'--disk\',type=int,default=24576)\nparser.add_argument(\'--bulge\',type=int,default=8192)\nparser.add_argument(\'--halo\',type=int,default=32768)\nparser.add_argument(\'--seed\',type=int,default=42)\nparser.add_argument(\'--out\',type=Path)\nargs=parser.parse_args()\nif min(args.disk,args.bulge,args.halo)<1:parser.error(\'All component counts must be positive\')\nroot = args.root.resolve()\nout = args.out or root / (\'privon-build-\' + datetime.now().strftime(\'%Y%m%d-%H%M%S-%f\'))\nout.mkdir(parents=True,exist_ok=False)\n\nenv = dict(os.environ, ZENOPATH=str(root))\nlog = out / "generation.log"\n\n# Correct the radial derivative term in a separate source copy.\n# Appendix B13 requires a squared denominator.\nsource = root / "src/nbody/gspmodels/gspdisk.c"\ntext = source.read_text()\nold = "r_mu/(r+r_mu)*(r+r_mu)"\n\nif text.count(old) != 2:\n    raise RuntimeError(\n        "Unexpected disk source layout. Stop and send this output."\n    )\n\npatched = out / "gspdisk_b13.c"\npatched.write_text(\n    text.replace(old, "r_mu/((r+r_mu)*(r+r_mu))")\n)\n\nsubprocess.run(\n    [\n        "gcc", "-std=gnu99", "-DLINUX",\n        "-include", "unistd.h",\n        "-Wno-error=implicit-function-declaration",\n        "-I" + str(root / "inc"),\n        "-I" + str(root / "src/nbody/gspmodels"),\n        "-L" + str(root / "lib"),\n        "-o", str(out / "gspdisk_b13"),\n        str(patched),\n        str(root / "lib/libGSP.a"),\n        "-lNBody", "-lClib", "-lgsl", "-lgslcblas", "-lm",\n    ],\n    check=True,\n)\n\n\ndef run(name, *arguments):\n    executable = (\n        out / "gspdisk_b13"\n        if name == "gspdisk"\n        else root / "bin" / name\n    )\n    command = [str(executable), *map(str, arguments)]\n    print("Running:", name, flush=True)\n\n    with log.open("a") as stream:\n        stream.write("\\n" + " ".join(command) + "\\n")\n        stream.flush()\n        subprocess.run(\n            command,\n            env=env,\n            stdout=stream,\n            stderr=stream,\n            check=True,\n        )\n\n\n# Tapered Hernquist bulge: normalize including its outer taper.\na, b, target_mass = 0.02, 4.0, 0.0625\nrho_b = a / (2 * math.pi * b * (a + b) ** 3)\ninner_mass = b * b / (a + b) ** 2\nnormalization = target_mass / (\n    inner_mass + 2 * math.pi * b**3 * rho_b\n)\n\ntable = out / "bulge.txt"\nwith table.open("w") as stream:\n    stream.write("# tapered Hernquist bulge\\n")\n    stream.write("# radius density mass density_copy\\n")\n\n    for i in range(2049):\n        r = 1e-5 * math.exp(math.log(1e6) * i / 2048)\n\n        if r <= b:\n            rho = normalization * a / (\n                2 * math.pi * r * (a + r) ** 3\n            )\n            mass = normalization * r*r / (a + r) ** 2\n        else:\n            e = math.exp(-2 * (r - b) / b)\n            rho = normalization * rho_b * (b/r)**2 * e\n            mass = normalization * (\n                inner_mass\n                + 2 * math.pi * b**3 * rho_b * (1-e)\n            )\n\n        stream.write(\n            f"{r:.16e} {rho:.16e} {mass:.16e} {rho:.16e}\\n"\n        )\n\nrun(\n    "tablegsp",\n    f"in={table}", f"out={out}/bulge.gsp",\n    "smooth=false", "mtot=.0625",\n)\n\nrun(\n    "halogsp",\n    f"out={out}/halo.gsp",\n    "m_a=.16", "a=.25", "b=.98015",\n    "taper=sw", "npoint=2049", "rrange=0.00001:10",\n)\n\nrun(\n    "expdgsp",\n    f"out={out}/disk_spherical.gsp",\n    "mtot=.1875", "alpha=12", "zdisk=0",\n    "npoint=2049", "rrange=0.00001:10",\n    "smartrange=true",\n)\n\nrun(\n    "gspadd",\n    f"in={out}/bulge.gsp,{out}/halo.gsp",\n    f"out={out}/spheroid.gsp",\n)\n\nrun(\n    "gspadd",\n    f"in={out}/spheroid.gsp,{out}/disk_spherical.gsp",\n    f"out={out}/total.gsp",\n)\n\nrun(\n    "gspsmooth",\n    f"in={out}/total.gsp",\n    f"out={out}/total_smooth.gsp",\n    "eps=.0115", "kappa=1.975",\n)\n\nrun(\n    "gspsmooth",\n    f"in={out}/spheroid.gsp",\n    f"out={out}/spheroid_smooth.gsp",\n    "eps=.0115", "kappa=2.025",\n)\n\n# Counts are explicit; the former 16,384-particle pilot remains reproducible\n# with --disk 6144 --bulge 2048 --halo 8192.\nfor component, count, seed in [\n    ("bulge", args.bulge, args.seed),\n    ("halo", args.halo, args.seed+1),\n]:\n    run(\n        "gsprealize",\n        f"gsp={out}/{component}.gsp",\n        f"grav={out}/total_smooth.gsp",\n        f"out={out}/{component}.snap",\n        f"nbody={count}", f"seed={seed}",\n    )\n\nrun(\n    "gspdisk",\n    f"grav={out}/spheroid_smooth.gsp",\n    f"out={out}/disk.snap",\n    "mdisk=.1875", "alpha=12", "zdisk=.0075",\n    "epsilon=.010606601717798213",\n    "mu=2", "r_mu=.075", "eta=.25",\n    "rcut=1", f"ndisk={args.disk}", f"seed={args.seed+2}",\n)\n\nrevision = subprocess.run([\'git\',\'-C\',str(root),\'rev-parse\',\'HEAD\'],capture_output=True,text=True)\nmanifest = dict(\n    backend=\'Zeno reference-style generator\',source_commit=revision.stdout.strip() if revision.returncode==0 else None,\n    source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),\n    patched_disk_source_sha256=hashlib.sha256(patched.read_bytes()).hexdigest(),\n    particles=dict(disk=args.disk,bulge=args.bulge,halo=args.halo),\n    seeds=dict(disk=args.seed+2,bulge=args.seed,halo=args.seed+1),\n    evolution_force_model=dict(kernel=\'plummer\',epsilon=.0075,G=1.),\n    construction=dict(spheroid_smoothed_profile_epsilon=.0115,\n        disk_radial_effective_epsilon=.010606601717798213,\n        vertical_velocity_model=\'approximate isothermal sheet; not matched to the full softened vertical field\'),\n    equilibrium_status=\'unvalidated\',\n    notes=\'Reference reconstruction with documented patch; source papers do not certify this realization.\')\n(out/\'model_manifest.json\').write_text(json.dumps(manifest,indent=2))\n\nprint("\\nGenerated components:", out)\nprint("Generation log:", log)\n\nfor line in log.read_text().splitlines():\n    if line.startswith("0.2500"):\n        print("At R=3Rd; columns begin radius, circular speed:")\n        print(line)\n    if "WARNING" in line:\n        print(line)\n\nprint("Generation finished. No evolution launched.")\n'

def unit(x):
    length=np.linalg.norm(x)
    if not np.isfinite(length) or length<1e-15:raise ValueError('Undefined direction')
    return x/length

def disk_spin(x,v,m,c):
    k=c==0
    dx=x[k]-np.average(x[k],axis=0,weights=m[k])
    dv=v[k]-np.average(v[k],axis=0,weights=m[k])
    return unit(np.sum(m[k,None]*np.cross(dx,dv),axis=0))

def spin_rotation(source,target):
    source=unit(source);target=unit(target);cosine=np.clip(source@target,-1,1)
    cross=np.cross(source,target)
    if cosine>1-1e-14:return np.eye(3)
    if cosine<-1+1e-14:
        basis=np.eye(3)[np.argmin(abs(source))];axis=unit(np.cross(source,basis))
        return 2*np.outer(axis,axis)-np.eye(3)
    x,y,z=cross;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    return np.eye(3)+K+K@K/(1+cosine)

def reference_orbit(masses,p=.375,lead=2.):
    # Analytic Barker solution, independently compared with backward leapfrog
    # from Zeno kepsnap's periapse: A on +X, B on -X; physical L along -Z.
    mu=float(sum(masses));tau=np.sqrt(2*p**3/mu)
    D=-brentq(lambda d:d+d**3/3-lead/tau,0,100)
    rel=np.array([p*(1-D*D),-2*p*D,0.]) # A minus B
    vel=np.sqrt(mu/(2*p))/(1+D*D)*np.array([-2*D,-2.,0.])
    positions=np.array([rel*masses[1]/mu,-rel*masses[0]/mu])
    velocities=np.array([vel*masses[1]/mu,-vel*masses[0]/mu])
    return positions,velocities

def identikit_physical_spin(i,omega):
    # Privong/identikit2 idkit.c getpars lines 1604-1611:
    # displayed Zeno j=(sin(i)sin(omega),sin(i)cos(omega),cos(i)).
    # Zeno buildmap.c defines j=v cross r, so physical r cross v is -j.
    i,omega=np.deg2rad([i,omega])
    return -np.array([np.sin(i)*np.sin(omega),np.sin(i)*np.cos(omega),np.cos(i)])

def geometry_audit(x,v,m,c,g,p=.375):
    masses=np.array([m[g==h].sum() for h in (0,1)])
    centers=np.array([np.average(x[g==h],axis=0,weights=m[g==h]) for h in (0,1)])
    bulk=np.array([np.average(v[g==h],axis=0,weights=m[g==h]) for h in (0,1)])
    r=centers[1]-centers[0];u=bulk[1]-bulk[0];h=np.cross(r,u);normal=unit(h);mu=masses.sum()
    ev=np.cross(u,h)/mu-unit(r);ecc=float(np.linalg.norm(ev));rp=float(h@h/mu/(1+ecc))
    angles=[]
    for host in (0,1):
        k=g==host;spin=disk_spin(x[k],v[k],m[k],c[k]);j=-spin
        angles.append(dict(inclination=float(np.degrees(np.arccos(np.clip(spin@normal,-1,1)))),omega=float(np.degrees(np.arctan2(j[0],j[1]))%360),physical_spin=spin.tolist()))
    report=dict(spins=angles,mass_ratio=float(masses[1]/masses[0]),initial_separation=float(np.linalg.norm(r)),
                relative_speed=float(np.linalg.norm(u)),point_mass_eccentricity=ecc,point_mass_pericenter=rp,
                point_mass_pericenter_direction=unit(ev).tolist(),physical_orbit_normal=normal.tolist(),
                specific_kepler_energy=float(.5*(u@u)-mu/np.linalg.norm(r)),
                note='Keplerian reference, not actual live pericenter. Omega follows inspected Identikit code, with j=v cross r.')
    targets=[(15.,325.),(25.,200.)]
    for got,(inc,omega) in zip(angles,targets):
        assert abs(got['inclination']-inc)<1e-6,'Spin inclination gate failed'
        assert abs((got['omega']-omega+180)%360-180)<1e-6,'Omega gate failed'
    assert abs(report['mass_ratio']-1)<1e-10 and abs(ecc-1)<1e-10 and abs(rp-p)<1e-10,'Orbit gate failed'
    assert np.allclose(normal,[0,0,-1],atol=1e-10) and np.allclose(unit(ev),[-1,0,0],atol=1e-10),'Orbit axis gate failed'
    report['passed']=True
    return report

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--out',type=Path,required=True)
    ap.add_argument('--zeno-root',default='/home/whisky/nbody-tools/zeno-reference')
    ap.add_argument('--components',help='Optional previously generated ORIGINAL alpha=12 component directory (Linux path)')
    ap.add_argument('--duration',type=float,default=3.5)
    ap.add_argument('--dt',type=float,default=1/512)
    ap.add_argument('--threads',type=int,default=4)
    ap.add_argument('--isolation-duration',type=float,default=.25)
    ap.add_argument('--nr',type=int,default=160)
    ap.add_argument('--nz',type=int,default=180)
    ap.add_argument('--prepare-only',action='store_true')
    a=ap.parse_args()
    if min(a.duration,a.dt,a.threads,a.isolation_duration)<=0 or a.nr<32 or a.nz<64:ap.error('Invalid numerical parameters')
    for dur in (a.duration,a.isolation_duration):
        if not np.isclose(dur/a.dt,round(dur/a.dt)):ap.error('Durations must be multiples of dt')
    a.out.mkdir(parents=True,exist_ok=False);work=linux_path(a.out);root=a.zeno_root.rstrip('/')
    components=a.components
    if components is None:
        builder=a.out/'build_reference.py';builder.write_text(GENERATOR_SOURCE)
        components=root+'/privon-components-'+__import__('uuid').uuid4().hex[:12]
        print('Generating original alpha=12 progenitor; no widening or global rescaling...',flush=True)
        linux_run(['python3',linux_path(builder),'--root',root,'--disk','768','--bulge','256','--halo','1024','--seed','42','--out',components])
    manifest_command=(['wsl','-d','Ubuntu','--'] if os.name=='nt' else [])+['cat',components.rstrip('/')+'/model_manifest.json']
    component_manifest=json.loads(subprocess.check_output(manifest_command,text=True))
    if component_manifest.get('particles')!={'disk':768,'bulge':256,'halo':1024}:raise ValueError('Unexpected component counts')
    log_command=(['wsl','-d','Ubuntu','--'] if os.name=='nt' else [])+['cat',components.rstrip('/')+'/generation.log']
    generation_log=subprocess.check_output(log_command,text=True)
    disk_commands=[line.split() for line in generation_log.splitlines() if 'gspdisk_b13' in line and 'alpha=' in line]
    if len(disk_commands)!=1 or not all(token in disk_commands[0] for token in ['alpha=12','rcut=1','zdisk=.0075','mdisk=.1875']):
        raise ValueError('Original disk-profile gate failed: require alpha=12, rcut=1, zdisk=.0075, mdisk=.1875')
    bridge_src=a.out/'snapshot_bridge.c';bridge_src.write_text(BRIDGE_SOURCE);bridge=work+'/snapshot_bridge'
    linux_run(['gcc','-std=gnu99','-DLINUX','-DDOUBLEPREC','-include','unistd.h','-Wno-error=implicit-function-declaration','-I'+root+'/inc','-o',bridge,linux_path(bridge_src),'-L'+root+'/lib','-lNBody','-lClib','-lgsl','-lgslcblas','-lm'])
    data=[];counts=[768,256,1024]
    for name,n in zip(['disk','bulge','halo'],counts):
        dest=a.out/(name+'.bin')
        linux_run([bridge,'mode=export','in='+components.rstrip('/')+'/'+name+'.snap','out='+work+'/'+name+'.bin'])
        with dest.open('rb') as stream:
            count,t=struct.unpack('<id',stream.read(12));arr=np.fromfile(stream,dtype='<f8',count=count*7).reshape(count,7)
            if count!=n or t!=0 or stream.read(1):raise ValueError('Unexpected component frame/count')
        data.append(arr)
    data=np.concatenate(data)
    if not np.isfinite(data).all() or np.any(data[:,0]<=0):raise ValueError('Invalid components')
    print('Applying documented vertical Jeans moment correction for original disk...',flush=True)
    # Exact softened quadrature, not the old narrow-disk correction table.
    R=np.r_[1e-6,np.geomspace(1e-5,1.01,a.nr-1)]
    z=ZD*np.sinh(np.linspace(0,np.arcsinh(15),a.nz))
    rr,zz=np.meshgrid(R,z,indexing='ij');pts=np.column_stack([rr.ravel(),zz.ravel()])
    dq=quad_disk();sq=sphere_quadrature();ad=disk_field(pts,dq,True)
    radii=np.linalg.norm(pts,axis=1);asp=sphere_field(radii,sq,True)
    gz=-(ad[:,1]+asp*pts[:,1]/radii)
    variance=vertical_jeans_variance(z,gz.reshape(rr.shape),ZD)
    # Independent higher-order disk quadrature check at off-grid points.
    probes=np.column_stack([np.geomspace(.002,.99,28),np.linspace(.1,5,28)*ZD])
    low=disk_field(probes,dq,True);high=disk_field(probes,quad_disk(16,128),True)
    error=float(np.max(np.linalg.norm(low-high,axis=1)/np.maximum(np.linalg.norm(high,axis=1),1e-12)))
    (a.out/'field_checks.json').write_text(json.dumps(dict(disk_quadrature_max_relative_error=error,provisional_gate=.002,note='Numerical quadrature gate, not equilibrium validation.'),indent=2))
    if error>.002:raise RuntimeError('Quadrature check failed; no evolution launched.')
    r=np.hypot(data[:768,1],data[:768,2]);height=np.abs(data[:768,3])
    if np.any(height>z[-1]) or np.any(r>R[-1]):raise ValueError('Disk samples outside Jeans grid')
    target=RegularGridInterpolator((R,z),variance)(np.column_stack([np.maximum(r,R[0]),height]))
    previous=np.pi*ZD*.1875*12.**2/(2*np.pi)*np.exp(-12.*r)
    factors=np.sqrt(target/previous)
    if not np.isfinite(factors).all() or np.any(factors<=0):raise ValueError('Invalid vertical correction')
    data[:768,6]*=factors
    mass=data[:,0];comp=np.repeat([0,1,2],counts)
    # Restore exact prescribed component masses (halo quadrature is approximate).
    for component,target in enumerate([.1875,.0625,1.]):
        k=comp==component;mass[k]*=target/mass[k].sum()
    x=data[:,1:4].copy();v=data[:,4:7].copy()
    x-=np.average(x,axis=0,weights=mass);v-=np.average(v,axis=0,weights=mass)
    centers,bulk=reference_orbit([mass.sum(),mass.sum()]);source_spin=disk_spin(x,v,mass,comp)
    pairx=[];pairv=[];targets=[(15.,325.),(25.,200.)]
    for host,(inc,omega) in enumerate(targets):
        rot=spin_rotation(source_spin,identikit_physical_spin(inc,omega))
        if not np.allclose(rot.T@rot,np.eye(3),atol=1e-10) or not np.isclose(np.linalg.det(rot),1):raise RuntimeError('Invalid rigid rotation')
        pairx.append(x@rot.T+centers[host]);pairv.append(v@rot.T+bulk[host])
    px=np.concatenate(pairx);pv=np.concatenate(pairv);pm=np.tile(mass,2);pc=np.tile(comp,2);pg=np.repeat([0,1],len(mass))
    audit=geometry_audit(px,pv,pm,pc,pg)
    (a.out/'geometry_audit.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2),flush=True)
    meta=dict(setup='Privon 2013 Table-2 geometry with reduced-resolution Identikit-style live progenitors',backend='native parallel direct',eps=EPS,dt=a.dt,
              nominal_pericenter=.375,nominal_eccentricity=1.,nominal_first_passage_time=2.,
              disk_orientations_identikit=targets,geometry_audit=audit,component_manifest=component_manifest,
              component_exports_sha256=hashlib.sha256(data.tobytes()).hexdigest(),whole_galaxy_scale=1.,disk_radial_scale=1.,incoming_velocity_factor=1.,save_every=8,
              correction=dict(method='vertical Jeans second moment; zero R-z stress',factor_range=[float(factors.min()),float(factors.max())]),
              references=['https://arxiv.org/abs/1305.5865','https://arxiv.org/abs/0811.3039','https://github.com/privong/identikit2/blob/main/idkit.c','https://github.com/privong/IdentikitModels/blob/main/Idk12X'],
              limitations=['4096 particles; not published resolution','Generator and moment support are approximate, not a certified DF','Same progenitor realization reused for both galaxies','No observational kinematic fit performed','Nominal Kepler pericenter differs from actual live first passage'])
    np.savez_compressed(a.out/'initial_pair.npz',t=[0.],x=[px],v=[pv],m=pm,component=pc,galaxy=pg,metadata=json.dumps(meta))
    (a.out/'config.json').write_text(json.dumps(meta,indent=2))
    if a.prepare_only:return
    set_num_threads(a.threads);acceleration(x[:8],mass[:8],EPS);potential_energy(x[:8],mass[:8],EPS)
    evolve(a.out/'isolated',x,v,mass,comp,np.zeros(len(mass),dtype=int),meta,a.isolation_duration,a.dt,8)
    evolve(a.out/'encounter',px,pv,pm,pc,pg,meta,a.duration,a.dt,8)
    print('Finished:',a.out.resolve()/'encounter'/'run_trajectory.npz',flush=True)

if __name__=='__main__':main()
