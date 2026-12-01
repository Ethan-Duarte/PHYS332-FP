"""
analysis script for the PHYS332 final project.
"""

import copy
import csv
import json
from functools import partial
from pathlib import Path
from time import perf_counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from nbody.galaxies.generate import galaxy
from nbody.encounters import parabolic_pair
from nbody.integrate import evolve
from nbody.diagnostics import total_energy
from nbody.analysis import core_separation
from nbody.gravity.fast_barnes_hut import acceleration as fast_tree


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent
PRESET_PATH = ROOT / "Ethan" / "presets" / "mice.json"
OUT = ROOT / "Ethan" / "results" / "my_analysis_revised"
OUT.mkdir(parents=True, exist_ok=True)

EPS = 0.0125
G = 1.0
THETA = 0.6

DT = 0.006
STEPS = 200                  # User-requested integration length.
SAVE_EVERY = 10              # Save every 10 steps: 21 snapshots incl. t=0.
MAX_WORKERS = 4

# Initial performance-test resolution. This is NOT a guaranteed BH crossover.
# It is particles in the primary galaxy; companion count scales approximately q.
N_PRIMARY = 2048

# Coarser grid for a quick 200-step development run.
INCLINATIONS = [0, 30, 60, 90, 120, 150, 180]
MASS_RATIOS = [0.25, 0.5, 1.0]

# Exponential disk scale length from the supplied mice.json preset.
# The preset's disk["scale"] is read at runtime below; this is only fallback.
FALLBACK_RD = 1.0 / 12.0


# ---------------------------------------------------------------------
# Galaxy generation and particle-count control
# ---------------------------------------------------------------------

def load_preset():
    return json.loads(PRESET_PATH.read_text())


def component_particle_counts(total, preset_particles):
    """Allocate total particles in the preset's disk:bulge:halo proportions."""
    names = ("disk", "bulge", "halo")
    weights = np.array([preset_particles[k] for k in names], dtype=float)
    raw = total * weights / weights.sum()
    counts = np.floor(raw).astype(int)

    # Guarantee at least one particle per component.
    counts = np.maximum(counts, 1)
    while counts.sum() > total:
        candidates = np.where(counts > 1)[0]
        if len(candidates) == 0:
            raise ValueError("Total N too small for three components.")
        j = candidates[np.argmax(counts[candidates] - raw[candidates])]
        counts[j] -= 1
    while counts.sum() < total:
        j = int(np.argmax(raw - counts))
        counts[j] += 1
        raw[j] = counts[j]  # prevent repeatedly selecting same component

    return dict(zip(names, counts.tolist()))


def make_galaxy(mass_scale=1.0, seed=42, n_particles=None, backend="preview"):
    cfg = load_preset()
    cfg["seed"] = int(seed)

    for comp in ("disk", "bulge", "halo"):
        cfg[comp]["mass"] *= mass_scale

    if n_particles is not None:
        cfg["particles"].update(n_particles)

    p = galaxy(cfg, backend)
    return p, cfg


def make_initial_pair(q, inclination, n_primary=N_PRIMARY):
    """
    Companion count approximately q*N_primary. Matching component allocations
    approximately preserves per-particle mass between corresponding components.
    """
    preset = load_preset()
    counts_a = component_particle_counts(n_primary, preset["particles"])
    n_companion = max(3, int(round(q * n_primary)))
    counts_b = component_particle_counts(n_companion, preset["particles"])

    g1, cfg = make_galaxy(
        mass_scale=1.0, seed=42, n_particles=counts_a
    )
    g2, _ = make_galaxy(
        mass_scale=q, seed=43, n_particles=counts_b
    )

    initial = parabolic_pair(
        g1, g2,
        separation=1.0,
        pericenter=0.25,
        orientations=((inclination, 0), (0, 0))
    )
    return initial, cfg, counts_a, counts_b


def disk_scale_length(cfg):
    return float(cfg["disk"].get("scale", FALLBACK_RD))


# ---------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------

def specific_binding_energy(p, galaxy_id=0, eps=EPS, G=G, chunk_size=512):
    """Approximate disk specific energy in the galaxy-only potential."""
    galaxy_mask = p.galaxy == galaxy_id
    core_mask = galaxy_mask & (p.component == 1)
    disk_mask = galaxy_mask & (p.component == 0)

    if not np.any(core_mask) or not np.any(disk_mask):
        raise ValueError("Galaxy needs bulge-core and disk particles.")

    core_velocity = np.average(
        p.v[core_mask], axis=0, weights=p.m[core_mask]
    )
    relative_velocity = p.v[disk_mask] - core_velocity
    kinetic = 0.5 * np.sum(relative_velocity**2, axis=1)

    galaxy_positions = p.x[galaxy_mask]
    galaxy_masses = p.m[galaxy_mask]
    disk_positions = p.x[disk_mask]
    galaxy_indices = np.flatnonzero(galaxy_mask)
    disk_indices = np.flatnonzero(disk_mask)

    potential = np.zeros(len(disk_positions))
    for start in range(0, len(disk_positions), chunk_size):
        end = min(start + chunk_size, len(disk_positions))
        dx = disk_positions[start:end, None, :] - galaxy_positions[None, :, :]
        r2 = np.sum(dx * dx, axis=2) + eps**2
        rows = np.arange(end - start)
        cols = np.searchsorted(galaxy_indices, disk_indices[start:end])
        r2[rows, cols] = np.inf
        potential[start:end] = -G * np.sum(
            galaxy_masses / np.sqrt(r2), axis=1
        )

    return kinetic + potential


def run_encounter(initial, force, dt, steps, save_every):
    """Run fixed-length integration and retain first/final states + separation."""
    p0 = None
    pf = None
    separation_curve = []

    for t, p in evolve(initial, force, dt, steps, save_every):
        if p0 is None:
            p0 = copy.deepcopy(p)
        pf = copy.deepcopy(p)
        separation_curve.append((float(t), float(core_separation(p))))

    return p0, pf, separation_curve

def measure_displaced_disk_particles(p0, pf, multiplier=1.5, radius_percentile=95.0):
    """
    Identifies Galaxy A disk particles displaced beyond `multiplier` times
    the initial disk's characteristic/outer radius relative to Galaxy A's core.

    Returns:
        displaced_percent (float): Percentage of Galaxy A disk particles displaced.
        displaced_mask (np.ndarray): Boolean mask (length = N_disk_a) of displaced disk stars.
        r_threshold (float): Radial cutoff used for displacement.
        r0 (np.ndarray): Initial radii of Galaxy A disk particles from initial core.
        rf (np.ndarray): Final radii of those same disk particles from final core.
    """
    disk0 = (p0.galaxy == 0) & (p0.component == 0)
    core0 = (p0.galaxy == 0) & (p0.component == 1)
    coref = (pf.galaxy == 0) & (pf.component == 1)

    center0 = np.average(p0.x[core0], axis=0, weights=p0.m[core0])
    centerf = np.average(pf.x[coref], axis=0, weights=pf.m[coref])

    # Initial radii of Galaxy A's disk particles from its initial core
    r0 = np.linalg.norm(p0.x[disk0] - center0, axis=1)

    # Use e.g. 95th percentile (or np.max(r0)) as the initial disk extent,
    # then flag particles pushed past `multiplier` * initial disk radius.
    initial_disk_extent = float(np.percentile(r0, radius_percentile))
    r_threshold = float(multiplier) * initial_disk_extent

    # Final 3D radii of the same disk particles from Galaxy A's final core
    rf = np.linalg.norm(pf.x[disk0] - centerf, axis=1)

    displaced_mask = rf > r_threshold
    displaced_percent = float(np.mean(displaced_mask) * 100.0)
    return displaced_percent, displaced_mask, r_threshold, r0, rf

def measure_encounter_physics(p0, pf, rd, eps=EPS, displace_mult=2.0, radius_percentile=95.0):
    """Return orbital-energy change and clearly labelled disk diagnostics."""

    def orbital_energy(p):
        positions, velocities, masses = [], [], []
        for gid in (0, 1):
            core = (p.galaxy == gid) & (p.component == 1)
            all_g = p.galaxy == gid
            positions.append(np.average(p.x[core], axis=0, weights=p.m[core]))
            velocities.append(np.average(p.v[core], axis=0, weights=p.m[core]))
            masses.append(np.sum(p.m[all_g]))
        mu = masses[0] * masses[1] / sum(masses)
        vrel = np.linalg.norm(velocities[1] - velocities[0])
        rsep = np.sqrt(np.sum((positions[1] - positions[0])**2) + eps**2)
        return 0.5 * mu * vrel**2 - G * masses[0] * masses[1] / rsep

    delta_e_orb = orbital_energy(pf) - orbital_energy(p0)

    disk0 = (p0.galaxy == 0) & (p0.component == 0)
    core0 = (p0.galaxy == 0) & (p0.component == 1)
    coref = (pf.galaxy == 0) & (pf.component == 1)

    center0 = np.average(p0.x[core0], axis=0, weights=p0.m[core0])
    centerf = np.average(pf.x[coref], axis=0, weights=pf.m[coref])

    # Initial radii of Galaxy A's disk particles relative to initial core center
    r0 = np.linalg.norm(p0.x[disk0] - center0, axis=1)
    r_disk_95 = float(np.percentile(r0, radius_percentile))
    r_threshold = float(displace_mult) * r_disk_95

    # Final 3D displacement from final core center (not cylindrical disk-plane radius)
    r_final_3d = np.linalg.norm(pf.x[disk0] - centerf, axis=1)
    displaced_mask = r_final_3d > r_threshold
    displaced_fraction = float(np.mean(displaced_mask) * 100.0)

    # Indices of displaced particles in the full snapshot arrays (useful if you want to inspect them)
    disk0_indices = np.flatnonzero(disk0)
    displaced_particle_indices = disk0_indices[displaced_mask]

    e0 = specific_binding_energy(p0, galaxy_id=0, eps=eps)
    ef = specific_binding_energy(pf, galaxy_id=0, eps=eps)
    mean_delta_eps = float(np.mean(ef - e0))
    eps90 = float(np.percentile(ef, 90))
    positive_energy_fraction = float(np.mean(ef > 0) * 100.0)

    return (
        float(delta_e_orb), displaced_fraction, mean_delta_eps,
        eps90, positive_energy_fraction
    )


# ---------------------------------------------------------------------
# One worker per encounter
# ---------------------------------------------------------------------

def run_single_encounter(args):
    q, inc, eps, theta, dt, steps, save_every, n_primary = args
    initial, cfg, counts_a, counts_b = make_initial_pair(q, inc, n_primary)
    rd = disk_scale_length(cfg)

    force = partial(fast_tree, eps=eps, theta=theta)
    p0, pf, separation_curve = run_encounter(
        initial, force, dt, steps, save_every
    )

    diagnostics = measure_encounter_physics(p0, pf, rd, eps=eps)
    return q, inc, *diagnostics, separation_curve, len(initial.m), rd


# ---------------------------------------------------------------------
# Study 1: energy conservation vs theta
# ---------------------------------------------------------------------

def study_energy_vs_theta(eps=EPS, dt=DT, steps=STEPS, save_every=SAVE_EVERY,
                          n_primary=N_PRIMARY):
    print("Study 1: Barnes-Hut energy conservation vs opening angle")
    initial, _, _, _ = make_initial_pair(1.0, 0, n_primary)

    # Warm up JIT compilation before timing; the force remains Barnes-Hut.
    fast_tree(initial.x[:8], initial.m[:8], eps=eps, theta=0.5)

    thetas = [0.2, 0.4, 0.6, 0.8, 1.0]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    max_drifts, runtimes = [], []

    for theta in thetas:
        force = partial(fast_tree, eps=eps, theta=theta)
        t0 = perf_counter()
        snapshots = list(evolve(
            copy.deepcopy(initial), force, dt, steps, save_every
        ))
        elapsed = perf_counter() - t0

        times = np.array([t for t, _ in snapshots])
        energies = np.array([total_energy(p, eps) for _, p in snapshots])
        drift = np.abs(energies - energies[0]) / max(abs(energies[0]), 1e-30)

        ax1.plot(times, np.maximum(drift * 100, 1e-12),
                 lw=1.7, label=f"BH $\\theta$={theta:.1f}")
        max_drifts.append(float(np.max(drift) * 100))
        runtimes.append(elapsed)
        print(
            f"theta={theta:.1f}: max |dE/E0|={max_drifts[-1]:.5g}% "
            f"| runtime={elapsed:.3f}s"
        )

    ax1.set_yscale("log")
    ax1.set_xlabel("Time (code units)")
    ax1.set_ylabel("Absolute Fractional Energy Drift (%)")
    ax1.set_title("Energy Conservation Over Time")
    ax1.grid(alpha=0.25)
    ax1.legend(fontsize=8)

    ax2.plot(thetas, max_drifts, "o-", label="Maximum Energy Drift (%)")
    ax2.set_xlabel("Barnes-Hut Opening Angle $\\theta$")
    ax2.set_ylabel("Maximum Energy Drift (%)")
    ax2.grid(alpha=0.25)
    ax2r = ax2.twinx()
    ax2r.plot(thetas, runtimes, "s--", color="tab:red", label="Runtime")
    ax2r.set_ylabel("Runtime (s)")
    ax2.set_title("Accuracy/Runtime Trade-Off")
    ax2r.legend()
    ax2.legend()

    fig.tight_layout()
    fig.savefig(OUT / "energy_vs_theta.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------
# Study 2: inclination vs mass ratio
# ---------------------------------------------------------------------

def study_encounter_grid(eps=EPS, theta=THETA, dt=DT, steps=STEPS,
                         save_every=SAVE_EVERY, max_workers=MAX_WORKERS,
                         n_primary=N_PRIMARY):
    print(
        f"Study 2: inclination/mass-ratio sweep | "
        f"{steps} steps | primary N={n_primary}"
    )

    dE = np.zeros((len(MASS_RATIOS), len(INCLINATIONS)))
    outside = np.zeros_like(dE)
    deps = np.zeros_like(dE)
    eps90 = np.zeros_like(dE)
    positive = np.zeros_like(dE)
    sep_curves = {}

    jobs = [
        (q, inc, eps, theta, dt, steps, save_every, n_primary)
        for q in MASS_RATIOS for inc in INCLINATIONS
    ]
    qi = {q: i for i, q in enumerate(MASS_RATIOS)}
    ii = {inc: i for i, inc in enumerate(INCLINATIONS)}

    with ProcessPoolExecutor(
        max_workers=max_workers,
        mp_context=mp.get_context("spawn")
    ) as executor:
        futures = [executor.submit(run_single_encounter, job) for job in jobs]

        for k, future in enumerate(as_completed(futures), start=1):
            (q, inc, de, outfrac, md, e90, posfrac,
             curve, n_total, rd) = future.result()

            r, c = qi[q], ii[inc]
            dE[r, c] = de
            outside[r, c] = outfrac
            deps[r, c] = md
            eps90[r, c] = e90
            positive[r, c] = posfrac

            if q == 1.0 and inc in (0, 90, 180):
                sep_curves[f"i={inc} deg"] = curve

            print(
                f"[{k}/{len(jobs)}] q={q:.2f}, i={inc:3d} deg, "
                f"N={n_total}, Rd={rd:.5f}, "
                f"deltaEorb={de:+.4g}, outside(3.5Rd)={outfrac:.1f}%"
            )

    # Save raw arrays in CSV for reproducibility.
    csv_path = OUT / "encounter_grid.csv"
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "q", "inclination_deg", "delta_E_orb",
            "outside_3p5Rd_percent", "mean_delta_disk_specific_energy",
            "final_disk_eps90", "positive_disk_energy_percent"
        ])
        for r, q in enumerate(MASS_RATIOS):
            for c, inc in enumerate(INCLINATIONS):
                writer.writerow([
                    q, inc, dE[r, c], outside[r, c], deps[r, c],
                    eps90[r, c], positive[r, c]
                ])

    fig, axs = plt.subplots(3, 2, figsize=(12, 9))
    axs = axs.ravel()

    def plot_by_q(ax, grid, title, ylabel):
        for r, q in enumerate(MASS_RATIOS):
            ax.plot(INCLINATIONS, grid[r], marker="o", lw=1.7,
                    label=f"q={q:.2f}")
        ax.set_xlabel("Inclination $i$ (degrees)")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)

    plot_by_q(axs[0], dE, "Change in Approximate Orbital Energy",
              "$\\Delta E_{\mathrm{orb}}$ (code units)")
    plot_by_q(axs[1], outside, "Disk Particles Outside $r_{\\mathrm{thres}}$",
              "Particles Outside $r_{\\mathrm{thres}}$ (%)")

    for label, curve in sep_curves.items():
        times = [x[0] for x in curve]
        seps = [x[1] for x in curve]
        axs[2].plot(times, seps, label=label)
    axs[2].set_xlabel("Time (code units)")
    axs[2].set_ylabel("Bulge-Core Separation (code units)")
    axs[2].set_title("Equal-Mass Core Separation")
    axs[2].grid(alpha=0.25)
    axs[2].legend(fontsize=8)

    plot_by_q(axs[3], deps, "Mean Disk Specific-Energy Change",
              "Mean $\\Delta \\epsilon$")
    plot_by_q(axs[4], positive, "Positive Disk Specific-Energy Fraction",
              "Positive $\\epsilon$ (%)")
    axs[5].axis("off")

    fig.tight_layout()
    fig.savefig(OUT / "encounter_2d_sweep.png", dpi=150)
    plt.close(fig)

    print(f"Saved plots and data in {OUT}")


# ---------------------------------------------------------------------
# Simple Barnes-Hut scaling benchmark (BH only)
# ---------------------------------------------------------------------

def benchmark_barnes_hut_scaling():
    """
    Times the project's Barnes-Hut force call for increasing N.
    This measures this implementation's scaling, NOT the crossover against
    direct summation. Run locally on the target machine.
    """
    rng = np.random.default_rng(1234)
    sizes = [256, 512, 1024, 2048, 4096, 8192]
    rows = []

    # Compile/warm up before collecting timings.
    x0 = rng.normal(size=(32, 3))
    m0 = np.full(32, 1.0 / 32)
    fast_tree(x0, m0, eps=EPS, theta=THETA)

    for n in sizes:
        x = rng.normal(size=(n, 3))
        m = np.full(n, 1.0 / n)

        # One warmup call, then three measured calls.
        fast_tree(x, m, eps=EPS, theta=THETA)
        samples = []
        for _ in range(3):
            t0 = perf_counter()
            fast_tree(x, m, eps=EPS, theta=THETA)
            samples.append(perf_counter() - t0)

        median = float(np.median(samples))
        rows.append((n, median))
        print(f"Barnes-Hut N={n:5d}: median force-call time={median:.5f}s")

    with (OUT / "barnes_hut_scaling.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["N", "median_force_call_seconds"])
        writer.writerows(rows)

    ns, ts = zip(*rows)
    plt.figure(figsize=(6.5, 4.2))
    plt.plot(ns, ts, "o-")
    plt.xlabel("Particle count N")
    plt.ylabel("Median Barnes-Hut force-call time (s)")
    plt.title("Barnes-Hut runtime scaling on this machine")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(OUT / "barnes_hut_scaling.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    print(f"Preset: {PRESET_PATH}")
    print(f"dt={DT}, steps={STEPS}, simulated duration={DT * STEPS:.3f}")
    print(f"Primary particle target N={N_PRIMARY}; q={MASS_RATIOS}")
    print(f"Barnes-Hut theta={THETA}; workers={MAX_WORKERS}")
    benchmark_barnes_hut_scaling()
    study_energy_vs_theta()
    study_encounter_grid()
