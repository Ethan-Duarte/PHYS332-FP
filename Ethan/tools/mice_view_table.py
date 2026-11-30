"""Viewing tables from a saved Mice encounter. No simulations."""
import argparse
import hashlib
import json
import textwrap
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, FG, MUTED = "#08090e", "#eeeef6", "#bdbdcc"
COLORS = ["#62d5e8", "#f465b5"]


def camera(azimuth, elevation):
    a, e = np.deg2rad([azimuth, elevation])
    return np.array([
        [-np.sin(a), np.cos(a), 0.],
        [
            -np.sin(e) * np.cos(a),
            -np.sin(e) * np.sin(a),
            np.cos(e),
        ],
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/presentation/mice_views"),
    )
    parser.add_argument(
        "--azimuths", type=float, nargs="+",
        default=list(range(0, 360, 30)),
    )
    parser.add_argument(
        "--elevations", type=float, nargs="+",
        default=[-90, -60, -30, 0, 30, 60, 90],
    )
    parser.add_argument(
        "--after", type=float, nargs="+",
        default=[.125, .25, .5, .75],
    )
    parser.add_argument("--passage-time", type=float)
    parser.add_argument("--limit", type=float, default=1.2)
    parser.add_argument("--marker-size", type=float, default=.5)
    parser.add_argument(
        "--core-angle", type=float, default=-176.23,
        help="Desired image-plane direction of the core pair",
    )
    parser.add_argument("--no-align", action="store_true")
    parser.add_argument("--dpi", type=int, default=150)
    args = parser.parse_args()

    if (
        args.limit <= 0 or args.marker_size <= 0
        or args.dpi < 50 or min(args.after) < 0
    ):
        parser.error("Invalid limits, marker size, DPI or times.")

    with np.load(args.input, allow_pickle=False) as data:
        time = data["t"].astype(float)
        x = data["x"]
        mass = data["m"]
        component = data["component"]
        galaxy = data["galaxy"]

    if (
        x.shape != (len(time), len(mass), 3)
        or len(time) < 6
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Need a time-ordered encounter trajectory.")
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite positions.")

    ids = np.unique(galaxy)
    if len(ids) != 2:
        raise ValueError("Use the two-galaxy encounter.")

    # Same core definition used for the earlier candidate inspection.
    cores = []
    for gid in ids:
        mask = (galaxy == gid) & (component == 1)
        if not mask.any():
            raise ValueError("Both galaxies need bulge labels.")
        cores.append(np.median(x[:, mask], axis=1))

    cores = np.stack(cores, axis=1)
    separation = np.linalg.norm(
        cores[:, 1] - cores[:, 0], axis=1
    )

    if args.passage_time is not None:
        passage_index = int(np.argmin(
            abs(time - args.passage_time)
        ))
    else:
        minima = [
            i for i in range(2, len(time) - 3)
            if separation[i] < .8 * separation[0]
            and separation[i] <= separation[i - 1]
            and np.all(
                separation[i + 1:i + 4] > separation[i]
            )
        ]
        if not minima:
            raise ValueError(
                "No sustained first passage found. "
                "Inspect separation and supply --passage-time."
            )
        passage_index = minima[0]

    passage = float(time[passage_index])
    origin = np.average(x[0], axis=0, weights=mass)

    # Check all requested times before rendering.
    requested = passage + np.array(args.after)
    if requested.max() > time[-1] or requested.min() < time[0]:
        raise ValueError("Requested times exceed saved history.")

    args.out.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update({
        "figure.facecolor": BG,
        "axes.facecolor": BG,
        "savefig.facecolor": BG,
        "text.color": FG,
        "font.family": "DejaVu Sans",
    })

    records = []

    for page, after in enumerate(args.after, 1):
        frame = int(np.argmin(
            abs(time - (passage + after))
        ))

        fig, axes = plt.subplots(
            len(args.elevations), len(args.azimuths),
            figsize=(
                2.15 * len(args.azimuths) + .4,
                2.15 * len(args.elevations) + .8,
            ),
            squeeze=False,
        )

        for row, elevation in enumerate(args.elevations):
            for column, azimuth in enumerate(args.azimuths):
                ax = axes[row, column]
                basis = camera(azimuth, elevation)

                projected = (x[frame] - origin) @ basis.T
                projected_cores = (
                    cores[frame] - origin
                ) @ basis.T

                delta = (
                    projected_cores[1] - projected_cores[0]
                )
                roll = 0.

                # One rigid rotation of the ENTIRE projected pair.
                # No independent galaxy shifts or rescaling.
                if (
                    not args.no_align
                    and np.linalg.norm(delta) > 1e-10
                ):
                    roll = (
                        np.deg2rad(args.core_angle)
                        - np.arctan2(delta[1], delta[0])
                    )
                    rotation = np.array([
                        [np.cos(roll), -np.sin(roll)],
                        [np.sin(roll), np.cos(roll)],
                    ])
                    projected = projected @ rotation.T
                    projected_cores = (
                        projected_cores @ rotation.T
                    )

                for gid, color in zip(ids, COLORS):
                    disk = (
                        (galaxy == gid) & (component == 0)
                    )
                    bulge = (
                        (galaxy == gid) & (component == 1)
                    )
                    ax.scatter(
                        projected[disk, 0],
                        projected[disk, 1],
                        s=args.marker_size,
                        color=color, alpha=.65,
                        linewidths=0, rasterized=True,
                    )
                    ax.scatter(
                        projected[bulge, 0],
                        projected[bulge, 1],
                        s=args.marker_size * .6,
                        color="#ffb968", alpha=.22,
                        linewidths=0, rasterized=True,
                    )

                ax.scatter(
                    projected_cores[:, 0],
                    projected_cores[:, 1],
                    s=7, color=FG, marker="+",
                    linewidths=.45,
                )
                ax.set(
                    xlim=(-args.limit, args.limit),
                    ylim=(-args.limit, args.limit),
                    aspect="equal",
                )
                ax.axis("off")
                ax.set_title(
                    f"R{row+1} C{column+1}   "
                    f"az {azimuth:g}° / el {elevation:g}°",
                    fontsize=8, pad=3, color=MUTED,
                )

                records.append({
                    "page": page,
                    "row": row + 1,
                    "column": column + 1,
                    "frame": frame,
                    "time": float(time[frame]),
                    "after_passage": float(
                        time[frame] - passage
                    ),
                    "azimuth": azimuth,
                    "elevation": elevation,
                    "global_image_rotation_deg": float(
                        np.rad2deg(roll)
                    ),
                    "projected_core_separation": float(
                        np.linalg.norm(delta)
                    ),
                    "three_d_core_separation": float(
                        separation[frame]
                    ),
                })

        fig.suptitle(
            f"Mice candidate: viewing table {page}",
            fontsize=17, y=.99,
        )
        fig.text(
            .5, .947,
            f"t = {time[frame]:.5f}  ·  "
            f"{time[frame]-passage:.5f} after first passage",
            ha="center", color=MUTED, fontsize=11,
        )

        description = (
            "One global image rotation aligns the core-line "
            "direction; no per-view rescaling."
            if not args.no_align else
            "Raw camera projections without core-line alignment."
        )
        footer = (
            description
            + f" Fixed limits ±{args.limit:g} code units. "
            "Cyan/pink: disks; orange: bulges. Halos omitted."
        )
        fig.text(
            .5, .012,
            textwrap.fill(
                footer,
                width=max(45, int(fig.get_figwidth() * 10)),
            ),
            ha="center", va="bottom",
            color=MUTED, fontsize=9,
        )
        fig.subplots_adjust(
            left=.015, right=.995,
            top=.90, bottom=.09,
            wspace=.025, hspace=.12,
        )

        destination = (
            args.out / f"view_table_{page:02d}.png"
        )
        fig.savefig(destination, dpi=args.dpi)
        plt.close(fig)
        print("Saved:", destination.resolve(), flush=True)

    with args.input.open("rb") as file:
        source_hash = hashlib.file_digest(
            file, "sha256"
        ).hexdigest()

    audit = {
        "source": str(args.input.resolve()),
        "source_sha256": source_hash,
        "first_saved_passage_time": passage,
        "first_saved_passage_separation": float(
            separation[passage_index]
        ),
        "fixed_limit": args.limit,
        "core_definition": (
            "Median positions of original bulge particles."
        ),
        "display": (
            "Whole-pair orthographic projection and optional "
            "proper image-plane rotation. No independent galaxy "
            "shifts, stretching, reflection or spatial rescaling."
        ),
        "note": (
            "Aligned views at elevations +90/-90 repeat across "
            "azimuths. This is a visual morphology search, "
            "not an observational fit."
        ),
        "cells": records,
    }
    (args.out / "view_table_index.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )

    print("First saved passage:", passage)


if __name__ == "__main__":
    main()