r"""Make one N-Baddies paper figure locally. Run from Ethan, using --help to list choices.

Default: show the figure in a window. Add --save to write a PDF instead.
From Ethan, for example:
  python make_paper_figure.py runtime --timings results/solver_scaling/timings.csv
  python make_paper_figure.py isolation --save

Solver slide plots: runtime, direct-scaling, tree-cost, force-error, endpoint-energy.
Galaxy and encounter plots use the extracted NBody_Paper_Isolation data package.
For the archived solver slide batch, pass --timings NBody_Paper_Isolation/data/timings.csv.
Ranges on the benchmark figures are min to max across the three measured cases.
The output directory for --save is results/apj_figures; rerunning the same choice replaces that PDF.

Sizes are final print sizes in inches. Use width=\columnwidth for the narrow
figures and a figure* with width=\textwidth for the wide ones. AASTeX guide:
https://journals.aas.org/aastexguide/#figures

The script reads existing results. It never imports a solver or calls an integrator.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import NullLocator
from matplotlib.patches import Rectangle

COLUMN, SPREAD = 3.35, 7.10
INK, CYAN, PINK, GOLD = "#26282c", "#007a89", "#a92f68", "#9b5700"
SEEDS = (42, 43, 44)
STYLE = {
    "font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 9,
    "axes.labelsize": 9, "axes.titlesize": 9, "axes.linewidth": .65,
    "axes.edgecolor": INK, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "legend.fontsize": 8, "legend.frameon": False, "legend.handlelength": 1.8,
    "lines.linewidth": 1.2, "lines.markersize": 4, "pdf.fonttype": 42,
    "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
    "legend.facecolor": "white", "savefig.transparent": False, "axes.grid": False,
}


def source(path):
    print("Reading", path.resolve())
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def rows(path):
    with source(path).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def numbers(records, key):
    return np.array([float(r[key]) for r in records])


def settings(path):
    return json.loads(source(path).read_text(encoding="utf-8-sig"))


def panels(count=1, *, height=2.45, stacked=False, sharex=False, sharey=False):
    width = COLUMN if stacked or count == 1 else SPREAD
    shape = (count, 1) if stacked else (1, count)
    fig, axes = plt.subplots(*shape, figsize=(width, height), layout="constrained",
                             squeeze=False, sharex=sharex, sharey=sharey)
    return fig, axes.flatten()


def title(axis, label):
    axis.set_title(label, loc="left", pad=5)


def time_plot(axis, ylabel):
    axis.set(xlabel="Time (code units)", ylabel=ylabel)
    axis.axhline(0, color="#aaa", lw=.55, zorder=0)


def benchmark(args):
    path = args.timings or Path("results/solver_scaling/timings.csv")
    records = rows(path)
    indexed = {}
    for r in records:
        key = int(r["n"]), int(r["seed"]), r["method"]
        if key in indexed:
            raise ValueError(f"Duplicate timing record {key}. Supply a single batch CSV.")
        indexed[key] = r

    def method_rows(n, method):
        keys = [(n, seed, method) for seed in SEEDS]
        absent = [key for key in keys if key not in indexed]
        if absent:
            raise ValueError(f"Missing measured cases {absent} in {path}")
        sample = [indexed[key] for key in keys]
        for row in sample:
            ref = indexed[n, int(row["seed"]), "direct"]
            if (not ref["initial_sha256"] or row["initial_sha256"] != ref["initial_sha256"]
                    or int(row["force_calls"]) != 9 or int(ref["force_calls"]) != 9):
                raise ValueError(f"Unmatched IC or force-call count at N={n}, seed={row['seed']}")
        return sample

    counts = sorted({key[0] for key in indexed})
    if not counts:
        raise ValueError(f"No timing records in {path}")
    print("Particle counts in this timing batch:", counts)
    angles = sorted({float(r["theta"]) for r in records if r["method"].startswith("bh_theta_")})
    methods = ["direct"] + [f"bh_theta_{theta:g}" for theta in angles]
    if args.figure == "direct-scaling":
        required = ["direct"]
    elif args.figure == "tree-cost":
        required = ["direct", "bh_theta_0.5"]
    else:
        required = methods
    complete = []
    for n in counts:
        missing = [(seed, method) for seed in SEEDS for method in required
                   if (n, seed, method) not in indexed]
        if missing:
            print(f"Omitting incomplete N={n:,}; missing {missing}")
        else:
            complete.append(n)
    counts = complete
    if not counts or (args.n is not None and args.n not in counts):
        raise ValueError("No complete cases for the requested particle count(s) in this CSV")
    colors = [INK, CYAN, PINK, GOLD, "#63518e", "#59864c"]
    markers = ["o", "s", "^", "D", "v", "+"]
    lines = ["-", "--", "-.", ":", "-", "--"]

    def curve(ax, x, groups, field, *, label, color, marker, line, factor=1, absolute=False):
        # Each group contains the same three cases. Whiskers show their full range.
        values = np.array([numbers(group, field) for group in groups]) * factor
        if absolute:
            values = np.abs(values)
        if not np.isfinite(values).all() or (values < 0).any():
            raise ValueError(f"Invalid {field} for {label}")
        means = values.mean(axis=1)
        for at, group in zip(x, values):
            ax.scatter(np.repeat(at, len(group)), group, color=color, s=5, alpha=.4)
        ax.errorbar(x, means, yerr=[means-values.min(1), values.max(1)-means],
                    color=color, marker=marker, linestyle=line, capsize=2, label=label)
        print(label, field, "means:", dict(zip(x, means.tolist())))
        return means

    if args.figure in ("runtime", "direct-scaling", "tree-cost"):
        fig, (ax,) = panels(height=2.85)
        labels = [f"{n//1000}k" if n % 1000 == 0 else f"{n:,}" for n in counts]
        ax.set(xscale="log", yscale="log", xlabel=r"Particle count $N$")
        ax.set_xticks(counts, labels=labels)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.margins(x=.09)
        if args.figure == "tree-cost":
            ax.set_ylabel("Wall time per force evaluation (s)")
            phases = [("build_seconds", "Tree build"), ("packing_seconds", "Packing"),
                      ("traversal_seconds", "Traversal"), ("direct_seconds", "Direct")]
            for i, (field, label) in enumerate(phases):
                method = "direct" if field == "direct_seconds" else "bh_theta_0.5"
                curve(ax, counts, [method_rows(n, method) for n in counts], field,
                      label=label, color=colors[i], marker=markers[i], line=lines[i], factor=1/9)
            print("BH stages use theta=0.5. Array cleanup is omitted, as on the slide.")
        else:
            ax.set_ylabel("Wall time for eight steps (s)")
            for i, method in enumerate(methods if args.figure == "runtime" else ["direct"]):
                label = "Direct" if method == "direct" else rf"BH, $\theta={angles[i-1]:g}$"
                means = curve(ax, counts, [method_rows(n, method) for n in counts],
                              "simulation_seconds", label=label, color=colors[i % len(colors)],
                              marker=markers[i % len(markers)], line=lines[i % len(lines)])
                if args.figure == "direct-scaling" and len(counts) >= 3 and np.all(means > 0):
                    slope, intercept = np.polyfit(np.log(counts), np.log(means), 1)
                    x = np.geomspace(counts[0], counts[-1], 100)
                    ax.plot(x, np.exp(intercept) * x**slope, "--", color=CYAN,
                            label=rf"Fit: $N^{{{slope:.2f}}}$")
        ax.legend(ncol=2, loc="lower left", bbox_to_anchor=(0, 1), columnspacing=1.1)
        return fig

    if not angles:
        raise ValueError("No Barnes–Hut opening angles in this timing batch")
    selected = [args.n] if args.n is not None else counts
    cols = min(3, len(selected))
    nr = (len(selected) + cols - 1) // cols
    fig, grid = plt.subplots(nr, cols, squeeze=False, sharey=True, layout="constrained",
                             figsize=(COLUMN if cols == 1 else SPREAD, 2.55*nr))
    for ax, n in zip(grid.flat, selected):
        groups = [method_rows(n, f"bh_theta_{a:g}") for a in angles]
        if args.figure == "force-error":
            for key, label, color, marker, line in [
                ("initial_force_median_relative_error", "Median", CYAN, "o", "-"),
                ("initial_force_p95_relative_error", "95th percentile", PINK, "^", "--"),
            ]:
                curve(ax, angles, groups, key, label=label, color=color, marker=marker,
                      line=line, factor=100)
            ax.set_yscale("log")
            ylabel = "Relative acceleration error (%)"
        else:
            curve(ax, angles, groups, "relative_energy_change", label="Barnes–Hut", color=PINK,
                  marker="o", line="-", factor=100, absolute=True)
            baseline = 100 * np.abs(numbers(method_rows(n, "direct"), "relative_energy_change"))
            ax.axhspan(baseline.min(), baseline.max(), color=INK, alpha=.12)
            ax.axhline(baseline.mean(), color=INK, ls="--", label="Direct")
            ax.set_ylim(bottom=0)
            ylabel = r"Endpoint $|E_T-E_0|/|E_0|$ (%)"
        ax.set(xticks=angles, xlabel=r"Opening angle $\theta$")
        title(ax, f"N = {n:,}")
    for ax in grid[:, 0]:
        ax.set_ylabel(ylabel)
    for ax in list(grid.flat)[len(selected):]:
        ax.remove()
    grid.flat[0].legend()
    return fig


def energy(args):
    data = rows(args.paper/"data/structure.csv")
    fig, (ax,) = panels()
    for tag, label, color, line in [
        ("direct", "Direct", INK, "-"), ("bh_theta05", r"Tree, $\theta=0.5$", PINK, "--"),
        ("bh_theta025", r"Tree, $\theta=0.25$", GOLD, "-."), ("direct_half_dt", r"Direct, $\Delta t/2$", CYAN, ":"),
    ]:
        series = sorted((r for r in data if r["run"] == tag), key=lambda r: float(r["time"]))
        t, e = numbers(series, "time"), numbers(series, "energy")
        if len(e) != 33 or t[0] != 0 or np.any(np.diff(t) <= 0):
            raise ValueError(f"Expected 33 ordered epochs from time zero for {tag}")
        ax.plot(t, (e-e[0])/abs(e[0])*1e5, line, color=color, label=label)
    time_plot(ax, r"$10^5\,(E-E_0)/|E_0|$")
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(.5, 1.26), columnspacing=.9)
    return fig


def isolation(args):
    directory = args.paper/"data/isolation"
    fig, axes = panels(3, height=2.45)
    for count, col, ls in [(8192, INK, "-"), (16384, GOLD, ":"), (36864, CYAN, "--"), (49152, PINK, "-.")]:
        data = rows(directory/f"tree_{count}.csv")
        t = numbers(data, "time")
        print(f"N={count:,}: {len(t)} epochs to t={t[-1]:g}")
        for ax, key in zip(axes[:2], ("z_rms", "r50")):
            y = numbers(data, key)
            ax.plot(t, 100*(y/y[0]-1), ls, color=col, label=f"{count:,}")
    for ax, name in zip(axes, ["(a) Disk thickness", "(b) Half-mass radius", "(c) Solvers at N = 8,192"]):
        title(ax, name)
        time_plot(ax, "Change from initial (%)")
    axes[0].legend()
    paired = rows(directory/"paired_metrics.csv")
    for metric, label, col, ls in [("height", "Thickness", PINK, "-"), ("r50", "Half-mass radius", CYAN, "--")]:
        data = [r for r in paired if r["metric"] == metric and r["aperture"] == "all_disk"]
        axes[2].plot(numbers(data,"time"), 100*(numbers(data,"a")/numbers(data,"b")-1), ls, color=col, label=label)
    axes[2].set_ylabel("(Tree/direct − 1) (%)")
    axes[2].legend(loc="upper left")
    return fig


def matched(args):
    folder = args.paper/"data"
    fig, axes = panels(3, height=2.4)
    with np.load(source(folder/"matched_direct.npz")) as direct, np.load(source(folder/"matched_tree.npz")) as tree:
        for key in ("m","component","galaxy","t"):
            np.testing.assert_array_equal(direct[key], tree[key])
        for key in ("x","v"):
            np.testing.assert_array_equal(direct[key][0],tree[key][0])
        disk = direct["component"] == 0
        for ax, run, name in zip(axes, (direct, tree), ("(a) Direct", r"(b) Tree, $\theta=0.5$")):
            xy = run["x"][-1, disk]
            ax.scatter(xy[:,0], xy[:,1], s=2.3, lw=0, color=CYAN, alpha=.68, rasterized=True)
            ax.set(aspect="equal", xlim=(-.45,.45), ylim=(-.45,.45), xlabel="x (code length)",
                   xticks=[-.4,0,.4], yticks=[-.4,0,.4])
            title(ax, name)
        print(f"Matched epoch {direct['t'][-1]:g}; showing {disk.sum()} disk particles before the common crop.")
    axes[0].set_ylabel("y (code length)")
    hist = rows(folder/"paired_differences.csv")
    for tag, name, color, ls in [
        ("bh_theta05", r"Tree, $\theta=0.5$", PINK, "-"), ("bh_theta025", r"Tree, $\theta=0.25$", GOLD, "--"),
        ("direct_half_dt", r"Direct, $\Delta t/2$", CYAN, ":"),
    ]:
        keep = [r for r in hist if r["run"] == tag and float(r["time"]) > 0]
        axes[2].plot(numbers(keep,"time"), numbers(keep,"disk_position_rms"), ls, color=color,label=name)
    axes[2].set(yscale="log", xlabel="Time (code units)", ylabel="RMS displacement (code length)")
    title(axes[2], "(c) Relative to direct")
    axes[2].legend(loc="lower right")
    return fig


def progenitor(args):
    # Use the same mass-weighted disk frame and bin definitions as the archived analysis.
    src = source(args.paper/"code/disk_frame.py")
    sys.path.insert(0, str(src.parent.resolve()))
    from disk_frame import local_frame, binned_moments
    with np.load(source(args.paper/"data/historical_snapshot.npz")) as z:
        host = z["galaxy"] == 0
        x, v, m, c = (z[key][host] for key in ("x","v","m","component"))
    x, v, _ = local_frame(x, v, m, c)
    if args.figure == "components":
        fig, axes = panels(2, height=2.55)
        for ax, index, name, axis_label in zip(axes, (1, 2), ("(a) Face-on", "(b) Edge-on"), ("y", "z")):
            for k, label, col, alpha, mark in [
                (2, "Halo", "#79678c", .35, "."), (0, "Disk", CYAN, .68, "."), (1, "Bulge", PINK, .65, "+")
            ]:
                pos = x[c == k]
                ax.scatter(pos[:, 0], pos[:, index], s=3, marker=mark, linewidths=.35, color=col,
                           alpha=alpha, label=label, rasterized=True)
            ax.set(xlim=(-.4, .4), ylim=(-.4, .4), aspect="equal",
                   xlabel="x (code length)", ylabel=axis_label+" (code length)")
            title(ax, name)
        axes[1].legend(loc="upper right", markerscale=2)
        return fig
    moments = binned_moments(x,v,m,c,np.linspace(0,.5,11))
    fig, axes = panels(2, height=3.45, stacked=True, sharex=True)
    for ax, prefix, lab in zip(axes, ("mean_v","sigma_"), ("Mean velocity","Dispersion")):
        for suffix, name, col, fmt in [("phi",r"$\phi$",PINK,"o-"),("R",r"$R$",GOLD,"s--"),("z",r"$z$",CYAN,"^:")]:
            ax.plot(numbers(moments,"radius"), numbers(moments,prefix+suffix), fmt, color=col,label=name)
        ax.set_ylabel(lab+" (code speed)")
    axes[0].legend(ncol=3,loc="center right",columnspacing=.8)
    axes[1].set_xlabel("Cylindrical radius (code length)")
    return fig


def controls(args):
    fig, (ax,) = panels()
    folder = args.paper/"data"
    if args.figure == "fields":
        for file, label, col, ls in [("live","Fully live",PINK,"-"),("rigid","Fixed spheroids",GOLD,"--"),("smooth","Smooth field",CYAN,":")]:
            data = settings(folder/f"{file}.json")
            h = numbers(data, "height")
            ax.plot(numbers(data,"time"),h/h[0],ls,color=col,label=label)
        ax.set(xlabel="Time (code units)",ylabel=r"$h_{\rm rms}(t)/h_{\rm rms}(0)$")
    else:
        data = sorted(settings(folder/"inclination.json"),key=lambda x:x["inclination_deg"])
        i = numbers(data,"inclination_deg")
        for field,label,col,fmt in [("encounter","Encounter",PINK,"o-"),("isolated","Isolation",INK,"s--")]:
            ax.plot(i,numbers(data,field+"_outside_percent"),fmt,color=col,label=label)
        ax.set(xticks=i,xlabel="Initial disk inclination (deg)",ylabel=r"Disk outside $3.5 R_{\rm d}$ (%)")
    ax.legend()
    return fig


def sky_plots(args):
    run = args.paper/"accepted"
    if args.figure == "mice":
        from PIL import Image
        # Same stored pixels, stretch, camera, and crop as the accepted comparison.
        # Credit: NASA, ESA, H. Ford, G. Illingworth, M. Clampin, G. Hartig and the ACS Science Team.
        with Image.open(source(args.paper/"data/hst.jpg")) as img:
            sky = (np.asarray(img.convert("RGB"))/255.)**.76
        with np.load(source(run/"sky.npz")) as z:
            xy, host = z["xy"], z["host"]
        if len(xy)!=24576 or xy.shape!=(len(host),2) or set(np.unique(host))!={0,1}:
            raise ValueError("Expected the accepted 65,536-particle encounter's projected disk catalog")
        fig, axes = panels(2, height=2.44)
        for ax, label in zip(axes, ("(a) HST / ACS", "(b) HST + simulated disks")):
            ax.imshow(sky,origin="upper")
            ax.set(xlim=(0,899),ylim=(685,150),aspect="equal")
            ax.set_axis_off()
            title(ax,label)
        for k,col in [(0,"#ff69ad"),(1,"#42e3ef")]:
            pts=xy[host==k]
            axes[1].scatter(*pts.T,s=.10,color=col,lw=0,alpha=.55,rasterized=True)
        return fig
    if args.figure == "ridges":
        strips=rows(run/"ridge.csv")
        fig, axes = panels(2, height=3.65, stacked=True, sharey=True)
        for ax, tail, col, label in zip(axes, ("A","B"),(PINK,CYAN),("(a) A · straight tail","(b) B · curved tail")):
            for view,name,line,color in [("original","Inherited","x--","#666666"),("selected","Selected","o-",col)]:
                s=sorted((r for r in strips if r["tail"]==tail and r["view"]==view and r["is_check"]=="True"),
                         key=lambda r:float(r["x"]))
                y=[float(r["dy_px"]) if r["dy_px"] else np.nan for r in s]
                ax.plot(numbers(s,"x"),y,line,color=color,label=name)
            ax.axhline(0,c="#aaa",lw=.6)
            ax.set_ylabel(r"$y_{\rm sim}-y_{\rm obs}$ (px)")
            title(ax,label)
        axes[0].legend(ncol=2,loc="best",columnspacing=.85)
        axes[1].set_xlabel("Image column (px)")
        return fig
    data=rows(run/"epochs.csv")
    fit=settings(run/"fit.json")
    time=(numbers(data,"t")-float(fit["epoch"]))*234.08  # adopted scale in Myr / code time
    fig, axes = panels(2,height=3.6,stacked=True,sharex=True)
    for key,lab,col,fmt in [("A_offset","A",PINK,"o-"),("B_offset","B",CYAN,"s--")]:
        axes[0].plot(time,numbers(data,key),fmt,color=col,label=lab)
    axes[0].set_ylabel("Median |offset| (px)")
    for key,ref,lab,col,fmt in [("v_nuc",160,"Nuclei A − B",INK,"s--"),("v_tail",130,"A tail − nucleus",PINK,"o-")]:
        axes[1].plot(time,numbers(data,key)-ref,fmt,color=col,label=lab)
    axes[1].axhspan(-20,20,color="#e5e6e9",zorder=0)
    axes[1].set(ylabel=r"$v_{\rm sim}-v_{\rm obs}$ (km s$^{-1}$)",xlabel="Time from adopted epoch (Myr)")
    for ax in axes:
        ax.axvline(0,c="#888",ls=":",lw=.8)
        ax.legend(ncol=2,loc="best",columnspacing=.8)
    return fig


def gravity(args):
    # Geometric illustration; coordinates are schematic and carry no simulation units.
    fig, axes = panels(3, height=2.0)
    p, j, k = np.array([.2,.2]), np.array([.87,.41]), np.array([.46,.88])
    a=.42*(j-p)/np.linalg.norm(j-p)
    b=.29*(k-p)/np.linalg.norm(k-p)
    ax=axes[0]
    for point, label in [(p,"i"),(j,"j"),(k,"k")]:
        ax.plot(*point,"o",c=INK)
        ax.annotate(label,point,xytext=(-7,3),textcoords="offset points")
    for v,col,ls in [(a,CYAN,"-"),(b,PINK,"--"),(a+b,INK,"-")]:
        ax.annotate("",xy=p+v,xytext=p,arrowprops=dict(arrowstyle="-|>",color=col,lw=1.3,linestyle=ls))
    title(ax,"(a) Pairwise accelerations")
    ax=axes[1]
    pts=np.array([[.10,.64],[.16,.84],[.31,.76]])
    center=pts.mean(axis=0)
    target=(.87,.15)
    ax.add_patch(Rectangle((0,.5),.5,.5,facecolor="#e6f3f4",edgecolor=CYAN))
    ax.scatter(*pts.T,color=INK,s=10)
    ax.plot(*target,"o",color=INK)
    ax.plot(*center,"x",color=PINK)
    ax.plot([center[0],target[0]],[center[1],target[1]],"--",c=PINK,lw=.9)
    ax.text(.53,.53,r"$d$")
    ax.annotate("",xy=(0,1.06),xytext=(.5,1.06),arrowprops=dict(arrowstyle="|-|",lw=.7))
    ax.text(.25,1.10,r"$\ell$",ha="center")
    title(ax,"(b) Distant cell and target")
    for ax in axes[:2]:
        ax.set(xlim=(-.03,1.03),ylim=(.02,1.20),aspect="equal")
        ax.axis("off")
    slot = axes[2].get_subplotspec()
    axes[2].remove()
    octree = fig.add_subplot(slot, projection="3d")
    for direction in range(3):
        u, v = [k for k in range(3) if k != direction]
        for a0 in (0, .5, 1):
            for b0 in (0, .5, 1):
                edge = np.zeros((2, 3))
                edge[:, direction] = [0, 1]
                edge[:, u], edge[:, v] = a0, b0
                octree.plot(*edge.T, lw=.7, color=CYAN if .5 in (a0, b0) else INK)
    octree.set_box_aspect((1, 1, 1))
    octree.view_init(23, -52)
    octree.set_axis_off()
    title(octree, "(c) Eight child cells")
    return fig


PLOTS = {"runtime":benchmark, "direct-scaling":benchmark, "tree-cost":benchmark, "endpoint-energy":benchmark, "force-error":benchmark, "energy":energy, "isolation":isolation,
         "matched-disk":matched, "velocities":progenitor, "components":progenitor,
         "fields":controls, "inclination":controls, "mice":sky_plots, "ridges":sky_plots,
         "epochs":sky_plots, "gravity":gravity}


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("figure",choices=PLOTS)
    parser.add_argument("--paper",type=Path,default=Path("NBody_Paper_Isolation"),
                        help="Extracted package containing data/, accepted/, and code/disk_frame.py")
    parser.add_argument("--timings",type=Path,help="One timings.csv for the solver benchmark figures (default: results/solver_scaling/timings.csv)")
    parser.add_argument("--n",type=int,help="Particle count for force-error or endpoint-energy; default: all measured counts")
    parser.add_argument("--save",action="store_true",help="Write a PDF instead of interactive preview")
    parser.add_argument("--out",type=Path,default=Path("results/apj_figures"),help="Directory for --save")
    args=parser.parse_args()
    if args.save:
        plt.switch_backend("Agg")
    with plt.rc_context(STYLE):
        try:
            figure=PLOTS[args.figure](args)
        except (FileNotFoundError, KeyError, ValueError, AssertionError) as err:
            parser.exit(2, f"Figure stopped: {err}\n")
        if args.save:
            args.out.mkdir(parents=True,exist_ok=True)
            dest=args.out/(args.figure+".pdf")
            figure.savefig(dest, dpi=450)
            print("Saved",dest.resolve())
        else:
            plt.show()
        plt.close(figure)
