"""Measure the accepted tree trajectory alone, or add a direct trajectory at the same clock times."""
import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load_stars(path):
    with np.load(path, allow_pickle=False) as z:
        t, g, c, m, x = (z[k] for k in ("t","galaxy","component","m","x"))
    if x.shape != (209,len(m),3) or not np.array_equal(t,np.arange(209)/64):
        raise ValueError(f"{path}: expected 209 position frames from 0 to 3.25")
    stars = c<2
    # Support the stellar export as well as an all-particle direct trajectory.
    if not stars.all():
        x, g, c, m = x[:,stars],g[stars],c[stars],m[stars]
    if len(m)!=32768 or not np.isfinite(x).all() or not np.all(np.isfinite(m)&(m>0)):
        raise ValueError("Invalid stellar data")
    for host in (0,1):
        if [( (g==host)&(c==j)).sum() for j in (0,1)]!=[12288,4096]:
            raise ValueError("Unexpected per-galaxy stellar component counts")
    return t,g,c,m,x

def profiles(data):
    t,g,c,m,x=data
    y=np.empty((len(t),5))
    centers=[]
    for host in (0,1):
        disk=(g==host)&(c==0)
        bulge=(g==host)&(c==1)
        core=np.median(x[:,bulge],axis=1).astype(float)
        centers.append(core)
        w=m[disk].astype(float)
        if not np.allclose(w,w[0],atol=0,rtol=1e-7):
            raise ValueError("Quantile definition assumes equal-mass particles within each disk")
        r0=np.linalg.norm(x[0,disk].astype(float)-core[0],axis=1)
        r50,r99=np.quantile(r0,[.50,.99])
        inner=r0<=r50
        for j in range(len(t)):
            p=x[j,disk].astype(float)-core[j]
            y[j,1+host]=100*np.average(np.linalg.norm(p,axis=1)>r99,weights=w)
            u=p[inner]-np.average(p[inner],weights=w[inner],axis=0)
            cov=(u.T*w[inner])@u/w[inner].sum()
            y[j,3+host]=np.sqrt(max(0,np.linalg.eigvalsh(cov)[0]))
    y[:,0]=np.linalg.norm(centers[0]-centers[1],axis=1)
    return y

def draw(out, rows, t, delta=False):
    fig,axs=plt.subplots(3,1,figsize=(9,8),sharex=True,layout="constrained",facecolor="#10151c")
    for ax in axs:
        ax.set_facecolor("#10151c")
        ax.tick_params(colors="#dae2eb")
        for spine in ax.spines.values(): spine.set_color("#637180")
        ax.grid(alpha=.22)
        ax.axvline(2.765625,color="#82909e",ls=":",lw=.9)
    for mode,y in rows.items():
        style="--" if mode=="Direct" else "-"
        axs[0].plot(t,y[:,0],style,color="#f1d285",label=mode)
        for host,col,name in [(0,"#ff6bb0","A"),(1,"#52dce2","B")]:
            axs[1].plot(t,y[:,1+host],style,color=col,label=f"{mode} {name}")
            axs[2].plot(t,y[:,3+host],style,color=col)
    labels=["Core separation (code length)","Outer disk mass (%)","Inner thickness (code length)"]
    if delta: labels[1]="Outer disk mass difference (pp)"
    for ax,label in zip(axs,labels):
        ax.set_ylabel(label,color="white")
        if delta: ax.axhline(0,color="#c8cdd1",lw=.7)
    for ax in axs[:2]: ax.legend(fontsize=8,ncol=2,facecolor="#10151c",labelcolor="white")
    axs[-1].set_xlabel("Simulation time",color="white")
    fig.suptitle("Direct minus Barnes–Hut" if delta else "Structure through the Mice encounter",color="white",fontsize=15)
    fig.savefig(out,dpi=180,facecolor=fig.get_facecolor())
    plt.close(fig)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--tree",type=Path,required=True)
    ap.add_argument("--direct",type=Path)
    ap.add_argument("--out",type=Path,required=True)
    a=ap.parse_args(); a.out.mkdir(parents=True,exist_ok=True)
    tree=load_stars(a.tree)
    t=tree[0]; rows={"Barnes–Hut":profiles(tree)}
    if a.direct:
        direct=load_stars(a.direct)
        for j in (0,1,2): np.testing.assert_array_equal(tree[j],direct[j])
        # Check the archived precision in each file. Every stellar row must correspond.
        for ref,test in [(tree[3],direct[3]),(tree[4][0],direct[4][0])]:
            common=np.float32 if min(ref.dtype.itemsize,test.dtype.itemsize)<=4 else np.float64
            np.testing.assert_array_equal(ref.astype(common),test.astype(common))
        rows["Direct"]=profiles(direct)
        diff=rows["Direct"]-rows["Barnes–Hut"]
        draw(a.out/"structure_difference.png",{"Direct minus BH":diff},t,True)
    draw(a.out/"structure.png",rows,t)
    with (a.out/"structure.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.writer(f);w.writerow(["solver","frame","time","core_separation","A_outer_pct","B_outer_pct","A_inner_height","B_inner_height"])
        for tag,y in rows.items():
            for k,tt in enumerate(t): w.writerow([tag,k,tt,*y[k]])
            indices=np.flatnonzero(t<=2.4);k=indices[np.argmin(y[indices,0])]
            print(tag,"sampled first-passage candidate: frame",k,"t",t[k],"separation",y[k,0])
    print("Wrote",a.out.resolve())

if __name__=="__main__":
    main()
