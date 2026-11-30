"""Disk thickness and total-energy error from an isolated-control CSV."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, FG, MUTED = "#08090e", "#eeeef6", "#bdbdcc"
CYAN, PINK = "#62d5e8", "#f465b5"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", type=Path,
        default=Path(
            "results/inclination_demo/isolated/diagnostics.csv"
        ),
    )
    parser.add_argument(
        "--out", type=Path,
        default=Path(
            "results/presentation/isolated_thickness_energy.png"
        ),
    )
    args = parser.parse_args()

    if args.out.suffix.lower() != ".png":
        parser.error("Output must be PNG.")

    with args.input.open(
        newline="", encoding="utf-8-sig"
    ) as file:
        rows = list(csv.DictReader(file))

    if len(rows) < 2:
        raise ValueError("Need at least two saved states.")

    def values(name):
        return np.array([float(row[name]) for row in rows])

    time = values("time")
    height = values("fitted_disk_height")
    energy = values("total_energy")

    if not all(
        np.isfinite(array).all()
        for array in (time, height, energy)
    ):
        raise ValueError("Nonfinite data.")
    if (
        not np.isclose(time[0], 0, atol=1e-12)
        or np.any(np.diff(time) <= 0)
    ):
        raise ValueError("Need increasing times starting at zero.")
    if np.any(height <= 0) or abs(energy[0]) < 1e-14:
        raise ValueError("Invalid thickness or initial energy.")

    if "core_separation" in rows[0]:
        if np.any(abs(values("core_separation")) > 1e-12):
            raise ValueError(
                "This appears to be an encounter. "
                "Use the isolated-control CSV."
            )

    relative_error = (energy - energy[0]) / abs(energy[0])

    if "relative_total_energy_change" in rows[0]:
        if not np.allclose(
            relative_error,
            values("relative_total_energy_change"),
            rtol=1e-7, atol=1e-12,
        ):
            raise ValueError(
                "Recorded energy errors disagree with total energies."
            )

    absolute_percent = 100 * abs(relative_error)
    thickness_change = 100 * (height[-1] / height[0] - 1)

    particles = None
    summary_path = args.input.parent / "summary.json"
    if summary_path.exists():
        particles = json.loads(
            summary_path.read_text()
        ).get("particles")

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
        "Isolated-galaxy evolution",
        fontsize=19, fontweight="bold", y=.98,
    )

    subtitle = "No companion; native direct-gravity control"
    if particles is not None:
        subtitle = f"{particles:,} particles · " + subtitle

    fig.text(
        .5, .915, subtitle,
        ha="center", fontsize=11, color=MUTED,
    )

    axes[0].plot(time, height, color=PINK, lw=2)
    axes[0].axhline(
        height[0], color=MUTED, ls="--",
        lw=1, alpha=.7, label="Initial thickness",
    )
    axes[0].set_ylabel(
        "Fitted-plane RMS height\n(code units)"
    )
    axes[0].set_ylim(bottom=0)
    axes[0].text(
        .025, .90,
        f"Final thickness change: {thickness_change:+.1f}%",
        transform=axes[0].transAxes,
        color=PINK, fontsize=11,
        bbox={
            "facecolor": BG, "edgecolor": "none",
            "alpha": .8, "pad": 3,
        },
    )
    axes[0].legend(
        facecolor=BG, edgecolor="#454553",
        labelcolor=FG, loc="lower right", fontsize=9,
    )

    axes[1].plot(
        time, absolute_percent, color=CYAN, lw=1.8
    )
    axes[1].set(
        xlabel="Elapsed time (code units)",
        ylabel="Absolute relative total-energy error (%)",
        ylim=(0, None),
        xlim=(time[0], time[-1]),
    )
    axes[1].text(
        .025, .90,
        f"Maximum sampled error: {absolute_percent.max():.4g}%",
        transform=axes[1].transAxes,
        color=CYAN, fontsize=11,
        bbox={
            "facecolor": BG, "edgecolor": "none",
            "alpha": .8, "pad": 3,
        },
    )
    axes[1].ticklabel_format(
        axis="y", style="sci",
        scilimits=(-3, 3), useMathText=True,
    )

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=.13)

    fig.text(
        .12, .06,
        "Thickness: mass-weighted RMS about the best-fitting "
        "disk plane, recalculated at each saved time.",
        fontsize=9, color=MUTED,
    )
    fig.text(
        .12, .03,
        r"Energy error: $100\,|E(t)-E(0)|/|E(0)|$. "
        "Structural evolution and energy error are separate diagnostics.",
        fontsize=9, color=MUTED,
    )

    fig.tight_layout(rect=[0, .1, 1, .89])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=200)
    plt.close(fig)

    report = {
        "source": str(args.input.resolve()),
        "particles": particles,
        "initial_height": float(height[0]),
        "final_height": float(height[-1]),
        "thickness_change_percent": float(thickness_change),
        "max_sampled_energy_error_percent": float(
            absolute_percent.max()
        ),
        "end_time": float(time[-1]),
        "qualification": (
            "Whole-disk fitted-plane RMS includes warps and "
            "radial redistribution as well as random vertical thickening. "
            "Small energy error alone does not establish equilibrium."
        ),
    }
    args.out.with_suffix(".json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print("Saved:", args.out.resolve())
    print(
        f"Thickness change: {thickness_change:+.2f}%\n"
        f"Maximum sampled energy error: "
        f"{absolute_percent.max():.6g}%"
    )


if __name__ == "__main__":
    main()