"""Initial encounter geometry from saved particles. PNG output only."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

BG = "#08090e"
FG = "#eeeef6"
MUTED = "#bdbdcc"
COLORS = ["#62d5e8", "#f465b5"]


def unit(vector):
    length = np.linalg.norm(vector)
    if not np.isfinite(length) or length < 1e-14:
        raise ValueError("Undefined direction or angular momentum.")
    return vector / length


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/presentation/mice_geometry.png"),
    )
    parser.add_argument("--azimuth", type=float, default=35)
    parser.add_argument("--elevation", type=float, default=23)
    parser.add_argument("--disk-radius", type=float, default=.3125)
    args = parser.parse_args()

    if args.out.suffix.lower() != ".png":
        parser.error("Output must be PNG.")
    if args.disk_radius <= 0:
        parser.error("Disk glyph radius must be positive.")

    with np.load(args.input, allow_pickle=False) as data:
        x = data["x"].astype(float)
        v = data["v"].astype(float)
        m = data["m"].astype(float)
        component = data["component"]
        galaxy = data["galaxy"]
        metadata = json.loads(data["metadata"].item())

        if "t" in data and not np.isclose(
            data["t"][0], 0, atol=1e-12
        ):
            raise ValueError("Input must contain the initial state.")

        if x.ndim == 3:
            x, v = x[0], v[0]

    ids = np.unique(galaxy)
    if len(ids) != 2:
        raise ValueError("Use the two-galaxy encounter trajectory.")
    if x.shape != v.shape or x.shape != (len(m), 3):
        raise ValueError("Unexpected particle array shapes.")
    if (
        not all(np.isfinite(a).all() for a in (x, v, m))
        or np.any(m <= 0)
    ):
        raise ValueError("Invalid particle data.")

    centers, velocities, masses, spins = [], [], [], []

    for gid in ids:
        host = galaxy == gid
        disk = host & (component == 0)
        if disk.sum() < 3:
            raise ValueError("Both galaxies need disk particles.")

        centers.append(np.average(x[host], axis=0, weights=m[host]))
        velocities.append(np.average(v[host], axis=0, weights=m[host]))
        masses.append(float(m[host].sum()))

        dx = x[disk] - np.average(
            x[disk], axis=0, weights=m[disk]
        )
        dv = v[disk] - np.average(
            v[disk], axis=0, weights=m[disk]
        )
        angular_momentum = np.sum(
            m[disk, None] * np.cross(dx, dv), axis=0
        )
        spins.append(unit(angular_momentum))

    centers = np.array(centers)
    velocities = np.array(velocities)
    masses = np.array(masses)

    centers -= np.average(centers, axis=0, weights=masses)
    velocities -= np.average(velocities, axis=0, weights=masses)

    relative_position = centers[1] - centers[0]
    relative_velocity = velocities[1] - velocities[0]
    orbital_normal = unit(
        np.cross(relative_position, relative_velocity)
    )
    inclinations = [
        float(np.degrees(np.arccos(
            np.clip(spin @ orbital_normal, -1, 1)
        )))
        for spin in spins
    ]

    # Nominal parabolic reference paths through the initial COM positions.
    # These are not the integrated trajectories of the extended galaxies.
    rp = float(metadata["nominal_pericenter"])
    separation = float(np.linalg.norm(relative_position))
    if not 0 < rp <= separation:
        raise ValueError("Invalid nominal pericenter.")

    radial = unit(relative_position)
    tangential = unit(np.cross(orbital_normal, radial))
    initial_anomaly = -np.arccos(2 * rp / separation - 1)

    peri_axis = (
        np.cos(initial_anomaly) * radial
        - np.sin(initial_anomaly) * tangential
    )
    transverse = (
        np.sin(initial_anomaly) * radial
        + np.cos(initial_anomaly) * tangential
    )

    anomaly = np.linspace(initial_anomaly, -initial_anomaly, 400)
    radius = 2 * rp / (1 + np.cos(anomaly))
    relative_path = radius[:, None] * (
        np.cos(anomaly)[:, None] * peri_axis
        + np.sin(anomaly)[:, None] * transverse
    )
    paths = [
        -masses[1] / masses.sum() * relative_path,
        masses[0] / masses.sum() * relative_path,
    ]

    plt.rcParams.update({
        "figure.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": FG,
        "font.family": "DejaVu Sans",
    })

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_axes([0, .06, 1, .94], projection="3d")
    ax.set_facecolor(BG)
    ax.set_proj_type("ortho")

    theta = np.linspace(0, 2 * np.pi, 150)

    for k, (origin, normal, color) in enumerate(
        zip(centers, spins, COLORS)
    ):
        e1 = np.array([1., 0, 0])
        if abs(e1 @ normal) > .9:
            e1 = np.array([0., 1., 0])
        e1 = unit(e1 - normal * (e1 @ normal))
        e2 = np.cross(normal, e1)

        circle = (
            np.cos(theta)[:, None] * e1
            + np.sin(theta)[:, None] * e2
        )
        rim = origin + args.disk_radius * circle

        ax.add_collection3d(Poly3DCollection(
            [rim], facecolors=color, edgecolors=color,
            linewidths=1, alpha=.16,
        ))

        for scale in (.33, .66, 1):
            ring = origin + scale * args.disk_radius * circle
            ax.plot(*ring.T, color=color, lw=1, alpha=.8)

        ax.scatter(
            *origin, color="#ffb968", s=55, depthshade=False
        )
        ax.plot(
            *paths[k].T, color=color,
            ls="--", lw=1.5, alpha=.65,
        )
        ax.quiver(
            *origin, *(normal * .42), color=color,
            linewidth=2, arrow_length_ratio=.18,
        )
        ax.text(
            *(origin + normal * .48),
            f"Spin {'AB'[k]}", color=color, fontsize=13,
        )

        direction = unit(velocities[k]) * .23
        ax.quiver(
            *origin, *direction, color=FG,
            linewidth=1.4, arrow_length_ratio=.25,
        )

    ax.quiver(
        0, 0, 0, *(orbital_normal * .72),
        color=MUTED, linewidth=1.4, arrow_length_ratio=.10,
    )
    ax.text(
        *(orbital_normal * .80),
        "Orbital L", color=MUTED, fontsize=13,
    )

    bound = max(
        .9, np.max(np.abs(centers)) + args.disk_radius + .15
    )
    ax.set(
        xlim=(-bound, bound),
        ylim=(-bound, bound),
        zlim=(-bound, bound),
    )
    ax.set_box_aspect((1, 1, 1), zoom=1.9)
    ax.view_init(elev=args.elevation, azim=args.azimuth)
    ax.set_axis_off()

    fig.text(
        .5, .025,
        "Initial disk orientation and spin. "
        "Dashed paths: nominal point-mass reference.",
        ha="center", fontsize=11, color=MUTED,
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    plt.close(fig)

    with args.input.open("rb") as file:
        source_hash = hashlib.file_digest(file, "sha256").hexdigest()

    args.out.with_suffix(".json").write_text(
        json.dumps({
            "source": str(args.input.resolve()),
            "source_sha256": source_hash,
            "measured_inclinations_deg": inclinations,
            "orbital_unit_vector": orbital_normal.tolist(),
            "spin_unit_vectors": [s.tolist() for s in spins],
            "nominal_pericenter": rp,
            "measured_initial_COM_separation": separation,
            "q": float(masses[1] / masses[0]),
            "glyph_radius": args.disk_radius,
            "glyph_note": "Schematic disk radius, not a measured cutoff.",
            "paths": "Nominal parabolic references, not live trajectories.",
            "white_arrows": "Initial bulk velocity directions.",
        }, indent=2),
        encoding="utf-8",
    )

    print("Saved:", args.out.resolve())
    print("Measured spin–orbit inclinations:", inclinations)


if __name__ == "__main__":
    main()