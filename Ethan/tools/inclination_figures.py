"""PNG plots and GIF comparison from saved inclination runs. No simulations."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter

BG, FG, MUTED = "#08090e", "#eeeef6", "#bdbdcc"
CYAN, PINK, ORANGE = "#62d5e8", "#f465b5", "#ffb968"

plt.rcParams.update({
    "figure.facecolor": BG, "axes.facecolor": BG,
    "savefig.facecolor": BG, "text.color": FG,
    "axes.labelcolor": MUTED, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.edgecolor": "#454553",
    "font.family": "DejaVu Sans", "font.size": 10,
})


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    data = {
        key: np.array([float(row[key]) for row in rows])
        for key in rows[0]
    }
    if np.any(np.diff(data["time"]) <= 0):
        raise ValueError(f"Invalid saved times: {path}")
    return data


def at(data, key, time):
    if not data["time"][0] <= time <= data["time"][-1]:
        raise ValueError("Requested epoch exceeds saved data; reduce --after.")
    return float(np.interp(time, data["time"], data[key]))


def clean(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(alpha=.13)


def plots(args, folders):
    control = read_csv(args.input / "isolated" / "diagnostics.csv")
    records = []

    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text())
        if summary["first_saved_pass_time"] is None:
            raise ValueError(f"No measured first passage: {folder.name}")

        data = read_csv(folder / "diagnostics.csv")
        time = summary["first_saved_pass_time"] + args.after

        row = {
            "inclination": int(folder.name[1:]),
            "time": time,
            "after_passage": args.after,
            "orbital_proxy_change": at(
                data, "delta_orbital_energy_proxy", time
            ),
        }

        for label, key in [
            ("outside", "outside_3p5Rd_percent"),
            ("positive", "positive_host_energy_percent"),
            ("specific", "mass_weighted_mean_specific_energy_change"),
        ]:
            row[label] = at(data, key, time)
            row[label + "_isolated"] = at(control, key, time)

        row["outside_excess_pp"] = (
            row["outside"] - data["outside_3p5Rd_percent"][0]
            - row["outside_isolated"]
            + control["outside_3p5Rd_percent"][0]
        )
        records.append(row)

    angles = [row["inclination"] for row in records]

    def values(key):
        return [row[key] for row in records]

    specifications = [
        (
            "inclination_orbit_spatial.png",
            "Inclination and encounter response",
            [
                ("orbital_proxy_change",
                 "Approximate orbital-energy change",
                 "Δ orbital-energy proxy (code units)", CYAN, False),
                ("outside",
                 "Disk outside the radius threshold",
                 "Original disk at r > 3.5 Rd (%)", PINK, True),
            ],
        ),
        (
            "inclination_specific_energy.png",
            "Disk specific energy across inclinations",
            [
                ("positive",
                 "Positive host-relative energy",
                 "Original disk with ε > 0 (%)", PINK, True),
                ("specific",
                 "Mean specific-energy change",
                 "Mean Δε (code units)", CYAN, True),
            ],
        ),
    ]

    for filename, title, panels in specifications:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5.8))
        fig.suptitle(title, fontsize=17, fontweight="bold", y=.99)
        fig.text(
            .5, .89,
            f"Equal masses · one realization per angle · "
            f"{args.after:g} code units after each passage",
            ha="center", color=MUTED,
        )

        for ax, (key, heading, ylabel, color, has_control) in zip(
            axes, panels
        ):
            ax.plot(
                angles, values(key), "o-",
                color=color, label="Encounter",
            )
            if has_control:
                ax.plot(
                    angles, values(key + "_isolated"), "s--",
                    color=ORANGE,
                    label="Isolated: matched elapsed time",
                )
                ax.legend(
                    facecolor=BG, edgecolor="#454553",
                    labelcolor=FG, fontsize=9,
                )

            if key in ("outside", "positive"):
                ax.set_ylim(bottom=0)
            else:
                ax.axhline(0, color=MUTED, ls=":", lw=1)

            ax.set(
                title=heading,
                xlabel="Initial spin–orbit inclination (degrees)",
                ylabel=ylabel,
            )
            ax.set_xticks([0, 45, 90, 135, 180])
            clean(ax)

        fig.text(
            .08, .065,
            "Spatial thresholds and positive host-relative energy "
            "do not establish permanent escape.",
            color=MUTED, fontsize=9,
        )
        fig.text(
            .08, .035,
            "Low-N exploratory results; isolated evolution remains. "
            "Markers are measured cases; no seed error bars.",
            color=MUTED, fontsize=9,
        )
        fig.tight_layout(rect=[0, .12, 1, .88])
        fig.savefig(args.out / filename, dpi=200)
        plt.close(fig)
        print("Saved:", args.out / filename, flush=True)

    with (args.out / "inclination_values.csv").open(
        "w", newline=""
    ) as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def animate(args, folders):
    chosen = folders + [args.input / "isolated"]
    if args.case:
        chosen = [folder for folder in chosen if folder.name in args.case]
    if not chosen:
        raise ValueError("No matching cases.")

    destination = args.out / args.gif_name
    if destination.suffix.lower() != ".gif":
        raise ValueError("--gif-name must end in .gif")
    if destination.exists():
        raise ValueError("GIF exists; choose a new --gif-name.")

    azimuth, elevation = np.deg2rad(
        [args.azimuth, args.elevation]
    )
    camera = np.array([
        [-np.sin(azimuth), np.cos(azimuth), 0],
        [
            -np.sin(elevation) * np.cos(azimuth),
            -np.sin(elevation) * np.sin(azimuth),
            np.cos(elevation),
        ],
    ])

    histories = []
    for folder in chosen:
        with np.load(
            folder / "run_trajectory.npz", allow_pickle=False
        ) as data:
            times = data["t"]
            positions = data["x"]
            masses = data["m"]
            components = data["component"]
            galaxies = data["galaxy"]

            if (
                not np.isclose(times[0], 0)
                or np.any(np.diff(times) <= 0)
            ):
                raise ValueError(
                    "Need increasing histories beginning at t=0."
                )

            center = np.average(
                positions[0], axis=0, weights=masses
            )
            stars = components != 2
            projected = (positions[:, stars] - center) @ camera.T

            if not np.isfinite(projected).all():
                raise ValueError("Nonfinite particle positions.")

            histories.append({
                "name": folder.name,
                "t": times,
                "p": projected,
                "c": components[stars],
                "g": galaxies[stars],
            })

    end_time = min(data["t"][-1] for data in histories)
    movie_times = np.linspace(0, end_time, args.frames)

    limit = args.limit or (
        1.1 * max(
            float(np.max(abs(data["p"])))
            for data in histories
        )
    )

    columns = min(3, len(histories))
    rows = (len(histories) + columns - 1) // columns

    fig, grid = plt.subplots(
        rows, columns,
        figsize=(4 * columns, 3.5 * rows),
        squeeze=False,
    )
    series = []

    for ax, data in zip(grid.flat, histories):
        title = (
            "Isolated control"
            if data["name"] == "isolated"
            else f'Inclination {int(data["name"][1:])}°'
        )
        ax.set_title(title, loc="left", fontsize=12)
        ax.set(
            xlim=(-limit, limit), ylim=(-limit, limit),
            aspect="equal",
        )
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_visible(False)

        artists = []
        for galaxy_id in np.unique(data["g"]):
            for component in (0, 1):
                mask = (
                    (data["g"] == galaxy_id)
                    & (data["c"] == component)
                )
                if not mask.any():
                    continue

                color = (
                    ORANGE if component == 1
                    else CYAN if galaxy_id == 0
                    else PINK
                )
                artist = ax.scatter(
                    [], [], s=args.marker_size,
                    color=color,
                    alpha=.78 if component == 1 else .68,
                    linewidths=0,
                )
                artists.append((artist, mask))

        series.append((data, artists))

    for ax in list(grid.flat)[len(histories):]:
        ax.set_visible(False)

    fig.suptitle(
        "Inclination changes the encounter", fontsize=17, y=.98
    )
    status = fig.text(
        .5, .065, "", ha="center", color=MUTED, fontsize=10
    )
    fig.text(
        .5, .025,
        "Same elapsed time and fixed camera/scale · "
        "cyan/pink: original disks · orange: bulges · halos omitted",
        ha="center", color=MUTED, fontsize=8,
    )
    fig.subplots_adjust(
        left=.02, right=.98, top=.91, bottom=.12,
        hspace=.16, wspace=.04,
    )

    def update(frame_index):
        time = movie_times[frame_index]

        for data, artists in series:
            index = int(np.clip(
                np.searchsorted(
                    data["t"], time, side="right"
                ) - 1,
                0, len(data["t"]) - 2,
            ))
            fraction = (
                (time - data["t"][index])
                / (data["t"][index + 1] - data["t"][index])
            )
            positions = (
                (1 - fraction) * data["p"][index]
                + fraction * data["p"][index + 1]
            )
            for artist, mask in artists:
                artist.set_offsets(positions[mask])

        status.set_text(
            f"t = {time:.3f} code units · direct gravity · "
            "low-resolution demonstration"
        )
        return []

    update(0)
    fig.savefig(
        destination.with_name(destination.stem + "_initial.png"),
        dpi=150,
    )
    update(len(movie_times) - 1)
    fig.savefig(
        destination.with_name(destination.stem + "_final.png"),
        dpi=150,
    )

    movie = FuncAnimation(
        fig, update, frames=args.frames,
        interval=1000 / args.fps, blit=False,
    )

    def progress(index, total):
        if index % 20 == 0 or index == total - 1:
            print(f"GIF frame {index + 1}/{total}", flush=True)

    movie.save(
        destination,
        writer=PillowWriter(fps=args.fps),
        dpi=85,
        progress_callback=progress,
    )
    plt.close(fig)

    destination.with_suffix(".json").write_text(
        json.dumps({
            "cases": [data["name"] for data in histories],
            "camera_azimuth": args.azimuth,
            "camera_elevation": args.elevation,
            "fixed_limit": limit,
            "end_time": float(end_time),
            "frames": args.frames,
            "fps": args.fps,
            "timing": "Common absolute elapsed time, not passage-aligned.",
            "interpolation": (
                "Linear position interpolation for display only; "
                "no integration."
            ),
            "display": (
                "Original disk/bulge particles. Fixed initial "
                "whole-system center per panel. Halos omitted."
            ),
        }, indent=2),
        encoding="utf-8",
    )
    print("Saved:", destination, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=Path("results/inclination_demo"),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path("results/presentation/inclination"),
    )
    parser.add_argument(
        "--mode", choices=["plots", "animate", "all"],
        default="all",
    )
    parser.add_argument("--after", type=float, default=.75)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--fps", type=int, default=12)
    parser.add_argument("--azimuth", type=float, default=-60)
    parser.add_argument("--elevation", type=float, default=35)
    parser.add_argument("--limit", type=float)
    parser.add_argument("--marker-size", type=float, default=3.)
    parser.add_argument(
        "--case", nargs="+",
        choices=["i000", "i045", "i090", "i135", "i180", "isolated"],
    )
    parser.add_argument(
        "--gif-name", default="inclination_comparison.gif"
    )
    args = parser.parse_args()

    if (
        args.frames < 2 or args.fps < 1 or args.after < 0
        or args.marker_size <= 0
        or (args.limit is not None and args.limit <= 0)
    ):
        parser.error("Invalid frames, fps, time, marker size or limit.")

    folders = [
        folder for folder in sorted(
            args.input.glob("i[0-9][0-9][0-9]")
        )
        if (folder / "summary.json").exists()
    ]
    if not folders:
        raise ValueError("No completed inclination folders found.")

    print(
        "Available inclination cases:",
        ", ".join(folder.name for folder in folders),
        flush=True,
    )
    args.out.mkdir(parents=True, exist_ok=True)

    if args.mode in ("plots", "all"):
        plots(args, folders)
    if args.mode in ("animate", "all"):
        animate(args, folders)


if __name__ == "__main__":
    main()