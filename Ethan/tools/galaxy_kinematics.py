"""Galaxy rotation and velocity-dispersion profiles. No simulations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, FG, MUTED = "#08090e", "#eeeef6", "#bdbdcc"
CYAN, PINK, ORANGE = "#62d5e8", "#f465b5", "#ffb968"


def unit(vector):
    length = np.linalg.norm(vector)
    if length < 1e-14 or not np.isfinite(length):
        raise ValueError("Undefined disk spin.")
    return vector / length


def weighted_quantiles(values, weights, probabilities):
    order = np.argsort(values)
    values, weights = values[order], weights[order]
    cumulative = (
        np.cumsum(weights) - .5 * weights
    ) / weights.sum()
    return np.interp(probabilities, cumulative, values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/presentation/galaxy_kinematics.png"),
    )
    parser.add_argument("--galaxy", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--bins", type=int, default=12)
    parser.add_argument("--fraction", type=float, default=.95)
    parser.add_argument("--min-count", type=int, default=30)
    args = parser.parse_args()

    if args.out.suffix.lower() != ".png":
        parser.error("Output must be PNG.")
    if (
        args.bins < 2 or not 0 < args.fraction <= 1
        or args.min_count < 3
    ):
        parser.error("Invalid bin or particle-selection settings.")

    with np.load(args.input, allow_pickle=False) as data:
        x = data["x"].astype(float)
        v = data["v"].astype(float)
        m = data["m"].astype(float)
        component = data["component"]
        galaxy = data["galaxy"]

        if x.ndim == 3:
            x, v = x[args.frame], v[args.frame]
            time = float(data["t"][args.frame])
        else:
            if args.frame != 0:
                raise ValueError("Input contains one state only.")
            time = 0.

    if (
        not all(np.isfinite(a).all() for a in (x, v, m))
        or np.any(m <= 0)
    ):
        raise ValueError("Invalid particle data.")

    host = galaxy == args.galaxy
    disk = host & (component == 0)
    core = host & (component == 1)

    if disk.sum() < 3 or not core.any():
        raise ValueError("Selected galaxy needs disk and bulge particles.")

    # Position and velocity origin: mass-weighted bulge center.
    center = np.average(x[core], axis=0, weights=m[core])
    bulk_velocity = np.average(v[core], axis=0, weights=m[core])
    weights = m[disk]

    # Determine the disk's actual internal angular-momentum direction.
    dx = x[disk] - np.average(
        x[disk], axis=0, weights=weights
    )
    dv = v[disk] - np.average(
        v[disk], axis=0, weights=weights
    )
    normal = unit(np.sum(
        weights[:, None] * np.cross(dx, dv), axis=0
    ))

    e1 = np.array([1., 0, 0])
    if abs(e1 @ normal) > .9:
        e1 = np.array([0., 1., 0])
    e1 = unit(e1 - normal * (e1 @ normal))
    basis = np.stack([e1, np.cross(normal, e1), normal])

    position = (x[disk] - center) @ basis.T
    velocity = (v[disk] - bulk_velocity) @ basis.T
    radius = np.hypot(position[:, 0], position[:, 1])

    good = radius > 1e-12
    radius = radius[good]
    position = position[good]
    velocity = velocity[good]
    weights = weights[good]

    # Cylindrical velocity components.
    vR = (
        position[:, 0] * velocity[:, 0]
        + position[:, 1] * velocity[:, 1]
    ) / radius

    vphi = (
        position[:, 0] * velocity[:, 1]
        - position[:, 1] * velocity[:, 0]
    ) / radius

    vz = velocity[:, 2]

    # Equal-mass radial bins over the requested inner disk fraction.
    edges = np.unique(weighted_quantiles(
        radius, weights,
        np.linspace(0, args.fraction, args.bins + 1),
    ))

    rows = []
    for index, (low, high) in enumerate(
        zip(edges[:-1], edges[1:])
    ):
        upper = (
            radius <= high if index == len(edges) - 2
            else radius < high
        )
        selected = (radius >= low) & upper

        if selected.sum() < args.min_count:
            continue

        w = weights[selected]
        row = {
            "R": float(np.average(radius[selected], weights=w)),
            "R_low": float(low),
            "R_high": float(high),
            "count": int(selected.sum()),
            "mass": float(w.sum()),
        }

        for name, values in [
            ("R", vR), ("phi", vphi), ("z", vz)
        ]:
            mean = float(np.average(values[selected], weights=w))
            dispersion = float(np.sqrt(np.average(
                (values[selected] - mean)**2, weights=w
            )))
            row["mean_v" + name] = mean
            row["sigma_" + name] = dispersion

        rows.append(row)

    if len(rows) < 2:
        raise ValueError(
            "Too few populated bins. Reduce --bins or --min-count."
        )

    def values(key):
        return np.array([row[key] for row in rows])

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": FG,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.edgecolor": "#454553",
        "font.family": "DejaVu Sans",
        "font.size": 11,
    })

    fig, axes = plt.subplots(
        2, 1, figsize=(9.5, 7), sharex=True
    )
    fig.suptitle(
        "Galaxy kinematics", fontsize=19,
        fontweight="bold", y=.98,
    )
    fig.text(
        .5, .915,
        f"Galaxy {args.galaxy} · t = {time:g} · "
        f"{int(disk.sum()):,} disk particles",
        ha="center", color=MUTED, fontsize=11,
    )

    shown = radius <= edges[-1]
    axes[0].scatter(
        radius[shown], vphi[shown],
        s=3, color=CYAN, alpha=.07, linewidths=0,
    )
    axes[0].plot(
        values("R"), values("mean_vphi"), "o-",
        color=CYAN, lw=2, ms=5,
        label=r"$\langle v_\phi\rangle$",
    )
    axes[0].axhline(
        0, color=MUTED, ls=":", lw=1, alpha=.5
    )
    axes[0].set_ylabel(
        "Mean azimuthal velocity\n(code units)"
    )
    axes[0].legend(
        facecolor=BG, edgecolor="#454553", labelcolor=FG
    )

    for key, label, color in [
        ("R", r"$\sigma_R$", CYAN),
        ("phi", r"$\sigma_\phi$", PINK),
        ("z", r"$\sigma_z$", ORANGE),
    ]:
        axes[1].plot(
            values("R"), values("sigma_" + key), "o-",
            color=color, lw=1.8, ms=4, label=label,
        )

    axes[1].set(
        xlabel="Cylindrical radius R (code units)",
        ylabel="Velocity dispersion\n(code units)",
        ylim=(0, None),
        xlim=(0, edges[-1]),
    )
    axes[1].legend(
        facecolor=BG, edgecolor="#454553",
        labelcolor=FG, ncol=3,
    )

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.13)

    fig.text(
        .12, .06,
        "Velocities relative to bulge bulk motion; "
        "cylindrical axes follow the measured disk spin.",
        color=MUTED, fontsize=9,
    )
    fig.text(
        .12, .03,
        f"Inner {args.fraction*100:g}% of disk mass · "
        "equal-mass radial bins · "
        "dispersions about each bin’s mean",
        color=MUTED, fontsize=9,
    )

    fig.tight_layout(rect=[0, .1, 1, .89])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    plt.close(fig)

    with args.out.with_suffix(".csv").open(
        "w", newline=""
    ) as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    args.out.with_suffix(".json").write_text(
        json.dumps({
            "source": str(args.input.resolve()),
            "galaxy": args.galaxy,
            "frame": args.frame,
            "time": time,
            "center": center.tolist(),
            "bulk_velocity": bulk_velocity.tolist(),
            "disk_normal": normal.tolist(),
            "basis": basis.tolist(),
            "fraction": args.fraction,
            "definitions": (
                "Mass-weighted mean streaming velocity and "
                "central velocity dispersions in cylindrical bins. "
                "Positive phi follows measured disk spin."
            ),
            "qualification": (
                "Mean streaming velocity is not a circular-speed "
                "prediction. Profiles alone do not establish equilibrium."
            ),
        }, indent=2),
        encoding="utf-8",
    )

    print("Saved:", args.out.resolve())
    print(
        "Disk particles:", int(disk.sum()),
        "Populated bins:", len(rows),
    )


if __name__ == "__main__":
    main()