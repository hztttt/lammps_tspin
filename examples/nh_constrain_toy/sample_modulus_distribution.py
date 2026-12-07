#!/opt/anaconda3/bin/python
"""Long NVT sampling check for signed q and |S| under fix nh/constrain.

This is intentionally separate from validate_nh_constrain.py.  The validation
script checks deterministic trajectories.  This script checks whether long
thermostatted trajectories sample the constrained one-dimensional Boltzmann
distribution of the signed spin amplitude.  It also plots the folded |S|=|q|
distribution.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DT = 1.0e-3
TEMP_GRID = (0.5, 1.0, 2.0, 3.0)
SPIN_MASS = 1.0
RAND_SEED = 913579
Q_INITIAL = 1.35


def full_vector_params(temp: float) -> dict[str, float]:
    return {
        "k_vec": 2.00 + 0.45 * temp + 0.08 * temp * temp,
        "k_mod": 0.80 + 0.35 * temp,
        "q_mod": 1.18 - 0.05 * math.tanh(0.80 * (temp - 1.0)),
        "s0x": 0.42 + 0.08 * temp,
        "s0y": -0.28 + 0.06 * math.sin(1.30 * temp),
        "s0z": 1.12 - 0.04 * temp + 0.02 * math.cos(1.70 * temp),
    }


def effective_harmonic_params(temp: float) -> tuple[float, float]:
    params = full_vector_params(temp)
    return params["k_vec"], params["s0z"]


def target_spin_set_command(temp: float) -> str:
    params = full_vector_params(temp)
    sx, sy, sz = params["s0x"], params["s0y"], params["s0z"]
    smag = math.sqrt(sx * sx + sy * sy + sz * sz)
    return f"set group all spin {smag:.17g} {sx:.17g} {sy:.17g} {sz:.17g}"


def signed_normal_samples(temp: float, nsample: int, seed: int) -> np.ndarray:
    k_eff, q_eq = effective_harmonic_params(temp)
    sigma = math.sqrt(temp / k_eff)
    rng = np.random.default_rng(seed)
    return rng.normal(q_eq, sigma, size=nsample)


def initial_spin_commands(temp: float, natoms: int, mode: str) -> str:
    if mode == "same":
        return f"set group all spin {Q_INITIAL:.17g} 0.0 0.0 1.0"
    if mode != "analytic":
        raise ValueError(f"unknown init mode {mode}")

    q_values = signed_normal_samples(temp, natoms, RAND_SEED + 17 + int(round(1000.0 * temp)))
    return "\n".join(
        f"set atom {i + 1} spin {q:.17g} 0.0 0.0 1.0"
        for i, q in enumerate(q_values)
    )


def make_sampling_input(
    temp: float,
    dump_name: str,
    natoms: int,
    burn_steps: int,
    sample_steps: int,
    sample_every: int,
    tdamp: float,
    tchain: int,
    tloop: int,
    init_mode: str,
) -> str:
    ncell = int(round(natoms ** (1.0 / 3.0)))
    if ncell ** 3 != natoms:
        raise ValueError("natoms must be a perfect cube for this simple lattice input")
    params = full_vector_params(temp)
    seed = RAND_SEED + int(round(1000.0 * temp))

    return f"""
clear
units lj
atom_style spin
boundary p p p

lattice sc 1.0
region box block 0 {ncell} 0 {ncell} 0 {ncell}
create_box 1 box
create_atoms 1 box
mass 1 1.0

{target_spin_set_command(temp)}
fix orient all spring/spin {params["k_vec"]:.17g}
{initial_spin_commands(temp, natoms, init_mode)}

fix int all nh/constrain temp {temp:.17g} {temp:.17g} {tdamp:.17g} mass {SPIN_MASS:.17g} rand {seed} lattice 0 spin 1 tchain {tchain} tloop {tloop}

thermo {max(sample_every, 1000)}
thermo_style custom step f_int temp
timestep {DT:.17g}
run {burn_steps}

reset_timestep 0
compute prop all property/atom spx spy spz sp vsx vsy vsz fmx fmy fmz
dump d all custom {sample_every} {dump_name} id type x y z c_prop[1] c_prop[2] c_prop[3] c_prop[4] c_prop[5] c_prop[6] c_prop[7] c_prop[8] c_prop[9] c_prop[10]
dump_modify d sort id format line "%d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g"
run {sample_steps}
"""


def run_lammps(lmp: Path, workdir: Path, temp: float, args: argparse.Namespace) -> Path:
    safe_temp = f"{temp:g}".replace(".", "p")
    dump_name = f"dump.modulus_distribution_T{safe_temp}"
    input_name = f"in.modulus_distribution_T{safe_temp}"
    input_path = workdir / input_name
    input_path.write_text(
        make_sampling_input(
            temp,
            dump_name,
            args.natoms,
            args.burn_steps,
            args.sample_steps,
            args.sample_every,
            args.tdamp,
            args.tchain,
            args.tloop,
            args.init,
        )
    )
    result = subprocess.run(
        [str(lmp), "-in", str(input_path)],
        cwd=workdir,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (workdir / f"log.modulus_distribution_T{safe_temp}.stdout").write_text(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(
            f"LAMMPS failed at T={temp:g}; see {workdir / ('log.modulus_distribution_T' + safe_temp + '.stdout')}"
        )
    return workdir / dump_name


def parse_sampling_dump(path: Path) -> tuple[np.ndarray, float, float]:
    q_values: list[float] = []
    max_direction_error = 0.0
    max_transverse_velocity = 0.0

    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        if lines[i] != "ITEM: TIMESTEP":
            raise RuntimeError(f"Unexpected dump format near line {i + 1}: {lines[i]}")
        if lines[i + 2] != "ITEM: NUMBER OF ATOMS":
            raise RuntimeError(f"Unexpected dump format near line {i + 3}")
        natoms = int(lines[i + 3])
        i += 9
        for _ in range(natoms):
            cols = lines[i].split()
            if len(cols) != 15:
                raise RuntimeError(f"Expected 15 atom columns, got {len(cols)} in {path}")
            spx, spy, spz = map(float, cols[5:8])
            q = float(cols[8])
            vsx, vsy = map(float, cols[9:11])
            max_direction_error = max(max_direction_error, math.sqrt(spx * spx + spy * spy + (spz - 1.0) ** 2))
            max_transverse_velocity = max(max_transverse_velocity, math.sqrt(vsx * vsx + vsy * vsy))
            q_values.append(q)
            i += 1

    return np.asarray(q_values, dtype=float), max_direction_error, max_transverse_velocity


def folded_harmonic_abs_pdf(q_abs: np.ndarray, temp: float) -> np.ndarray:
    k_eff, q_eq = effective_harmonic_params(temp)
    sigma = math.sqrt(temp / k_eff)
    norm = sigma * math.sqrt(2.0 * math.pi)
    pdf_pos = np.exp(-0.5 * ((q_abs - q_eq) / sigma) ** 2) / norm
    pdf_neg = np.exp(-0.5 * ((-q_abs - q_eq) / sigma) ** 2) / norm
    return np.where(q_abs >= 0.0, pdf_pos + pdf_neg, 0.0)


def signed_harmonic_pdf(q: np.ndarray, temp: float) -> np.ndarray:
    k_eff, q_eq = effective_harmonic_params(temp)
    sigma = math.sqrt(temp / k_eff)
    norm = sigma * math.sqrt(2.0 * math.pi)
    return np.exp(-0.5 * ((q - q_eq) / sigma) ** 2) / norm


def folded_harmonic_abs_moments(temp: float) -> tuple[float, float]:
    k_eff, q_eq = effective_harmonic_params(temp)
    sigma = math.sqrt(temp / k_eff)
    mean = sigma * math.sqrt(2.0 / math.pi) * math.exp(-0.5 * (q_eq / sigma) ** 2)
    mean += q_eq * math.erf(q_eq / (math.sqrt(2.0) * sigma))
    var = q_eq * q_eq + sigma * sigma - mean * mean
    return mean, math.sqrt(max(var, 0.0))


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze_distribution(temp: float, q_values: np.ndarray, direction_error: float, transverse_velocity: float, results_dir: Path) -> dict[str, float]:
    k_eff, q_eq = effective_harmonic_params(temp)
    sigma = math.sqrt(temp / k_eff)

    qmin = min(float(np.min(q_values)), q_eq - 5.0 * sigma)
    qmax_signed = max(float(np.max(q_values)), q_eq + 5.0 * sigma)
    signed_bins = np.linspace(qmin, qmax_signed, 141)
    signed_hist, signed_edges = np.histogram(q_values, bins=signed_bins, density=True)
    signed_centers = 0.5 * (signed_edges[:-1] + signed_edges[1:])
    signed_widths = signed_edges[1:] - signed_edges[:-1]
    signed_pdf = signed_harmonic_pdf(signed_centers, temp)
    signed_l1 = float(np.sum(np.abs(signed_hist - signed_pdf) * signed_widths))
    max_signed_density_error = float(np.max(np.abs(signed_hist - signed_pdf)))
    sim_signed_mean = float(np.mean(q_values))
    sim_signed_std = float(np.std(q_values))

    q_abs = np.abs(q_values)
    qmax = max(float(np.max(q_abs)), abs(q_eq) + 5.0 * math.sqrt(temp / k_eff), 3.0)
    bins = np.linspace(0.0, qmax, 121)
    hist, edges = np.histogram(q_abs, bins=bins, density=True)
    centers = 0.5 * (edges[:-1] + edges[1:])
    widths = edges[1:] - edges[:-1]
    pdf = folded_harmonic_abs_pdf(centers, temp)
    l1 = float(np.sum(np.abs(hist - pdf) * widths))
    max_abs_density_error = float(np.max(np.abs(hist - pdf)))
    analytic_mean, analytic_std = folded_harmonic_abs_moments(temp)
    sim_mean = float(np.mean(q_abs))
    sim_std = float(np.std(q_abs))

    safe_temp = f"{temp:g}".replace(".", "p")
    signed_rows = [
        {
            "temperature": temp,
            "bin_center": float(center),
            "hist_density": float(h),
            "analytic_density": float(p),
            "density_error": float(h - p),
        }
        for center, h, p in zip(signed_centers, signed_hist, signed_pdf)
    ]
    write_csv(results_dir / f"signed_amplitude_distribution_T{safe_temp}.csv", signed_rows)

    rows = [
        {
            "temperature": temp,
            "bin_center": float(center),
            "hist_density": float(h),
            "analytic_density": float(p),
            "density_error": float(h - p),
        }
        for center, h, p in zip(centers, hist, pdf)
    ]
    write_csv(results_dir / f"modulus_distribution_T{safe_temp}.csv", rows)

    return {
        "temperature": temp,
        "nsamples": float(len(q_values)),
        "signed_q_eq": q_eq,
        "k_eff": k_eff,
        "sim_signed_mean": sim_signed_mean,
        "analytic_signed_mean": q_eq,
        "signed_mean_error": sim_signed_mean - q_eq,
        "sim_signed_std": sim_signed_std,
        "analytic_signed_std": sigma,
        "signed_std_error": sim_signed_std - sigma,
        "signed_hist_l1": signed_l1,
        "max_signed_density_error": max_signed_density_error,
        "sim_abs_mean": sim_mean,
        "analytic_abs_mean": analytic_mean,
        "mean_error": sim_mean - analytic_mean,
        "sim_abs_std": sim_std,
        "analytic_abs_std": analytic_std,
        "std_error": sim_std - analytic_std,
        "hist_l1": l1,
        "max_abs_density_error": max_abs_density_error,
        "max_direction_error": direction_error,
        "max_transverse_velocity": transverse_velocity,
        "signed_sample_min": float(np.min(q_values)),
        "signed_sample_max": float(np.max(q_values)),
        "abs_sample_min": float(np.min(q_abs)),
        "abs_sample_max": float(np.max(q_abs)),
        "negative_fraction": float(np.mean(q_values < 0.0)),
    }


def plot_distribution_family(results_dir: Path, plot_dir: Path, stem: str, xlabel: str, output_name: str) -> Path:
    plot_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)
    axes = axes.flat
    for ax, temp in zip(axes, TEMP_GRID):
        safe_temp = f"{temp:g}".replace(".", "p")
        data = np.genfromtxt(results_dir / f"{stem}_T{safe_temp}.csv", delimiter=",", names=True)
        ax.plot(data["bin_center"], data["analytic_density"], "k-", linewidth=2.0, label="analytic")
        ax.bar(
            data["bin_center"],
            data["hist_density"],
            width=data["bin_center"][1] - data["bin_center"][0],
            alpha=0.45,
            label="simulation",
        )
        ax.set_title(f"T={temp:g}")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("probability density")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=9)

    path = plot_dir / output_name
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path


def plot_distributions(results_dir: Path, plot_dir: Path) -> tuple[Path, Path]:
    signed_path = plot_distribution_family(
        results_dir,
        plot_dir,
        "signed_amplitude_distribution",
        "signed q",
        "signed_amplitude_distribution_vs_analytic.png",
    )
    modulus_path = plot_distribution_family(
        results_dir,
        plot_dir,
        "modulus_distribution",
        "|S| = |q|",
        "modulus_distribution_vs_analytic.png",
    )
    return signed_path, modulus_path


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lmp", default="../../src/lmp_serial", help="LAMMPS executable")
    parser.add_argument("--natoms", type=int, default=216, help="Number of independent spins; must be a perfect cube")
    parser.add_argument("--burn-steps", type=int, default=50000, help="NVT burn-in steps before sampling")
    parser.add_argument("--sample-steps", type=int, default=500000, help="NVT sampling steps")
    parser.add_argument("--sample-every", type=int, default=500, help="Dump/sample interval")
    parser.add_argument("--tdamp", type=float, default=0.2, help="Nose-Hoover damping time for sampling")
    parser.add_argument("--tchain", type=int, default=10, help="Nose-Hoover chain length for spin thermostat")
    parser.add_argument("--tloop", type=int, default=10, help="Sub-cycles for Nose-Hoover chain integration")
    parser.add_argument("--init", choices=("analytic", "same"), default="analytic", help="Initial signed amplitude distribution")
    parser.add_argument("--results-dir", default="distribution_results", help="Output directory for histogram CSV files")
    parser.add_argument("--plot-dir", default="plots", help="Output directory for plots")
    parser.add_argument("--dump-dir", default="distribution_dumps", help="Output directory for copied LAMMPS dumps")
    parser.add_argument("--keep-work", action="store_true", help="Keep temporary run directory")
    args = parser.parse_args()

    lmp = Path(args.lmp).expanduser()
    if not lmp.is_absolute():
        lmp = (Path.cwd() / lmp).resolve()
    if not lmp.exists():
        raise FileNotFoundError(lmp)

    results_dir = Path(args.results_dir).expanduser()
    plot_dir = Path(args.plot_dir).expanduser()
    dump_dir = Path(args.dump_dir).expanduser()
    if not results_dir.is_absolute():
        results_dir = (Path.cwd() / results_dir).resolve()
    if not plot_dir.is_absolute():
        plot_dir = (Path.cwd() / plot_dir).resolve()
    if not dump_dir.is_absolute():
        dump_dir = (Path.cwd() / dump_dir).resolve()

    for path in (results_dir, dump_dir):
        if path.exists():
            shutil.rmtree(path)
        path.mkdir(parents=True)

    tmp = Path(tempfile.mkdtemp(prefix="nh_constrain_distribution_", dir=Path.cwd()))
    summary_rows = []
    try:
        for temp in TEMP_GRID:
            dump_path = run_lammps(lmp, tmp, temp, args)
            safe_temp = f"{temp:g}".replace(".", "p")
            shutil.copy2(dump_path, dump_dir / dump_path.name)
            shutil.copy2(tmp / f"in.modulus_distribution_T{safe_temp}", dump_dir / f"in.modulus_distribution_T{safe_temp}")

            q_values, direction_error, transverse_velocity = parse_sampling_dump(dump_path)
            summary = analyze_distribution(temp, q_values, direction_error, transverse_velocity, results_dir)
            summary_rows.append(summary)
            print(
                "T={T:g}: nsamples={N:.0f}, q mean sim/analytic={QSM:.6f}/{QAM:.6f}, "
                "q std sim/analytic={QSS:.6f}/{QAS:.6f}, |S| mean sim/analytic={SM:.6f}/{AM:.6f}, "
                "neg={NEG:.3f}, q_L1={QL1:.4f}, |S|_L1={L1:.4f}, dir={DIR:.3e}, vperp={VP:.3e}".format(
                    T=temp,
                    N=summary["nsamples"],
                    QSM=summary["sim_signed_mean"],
                    QAM=summary["analytic_signed_mean"],
                    QSS=summary["sim_signed_std"],
                    QAS=summary["analytic_signed_std"],
                    SM=summary["sim_abs_mean"],
                    AM=summary["analytic_abs_mean"],
                    NEG=summary["negative_fraction"],
                    QL1=summary["signed_hist_l1"],
                    L1=summary["hist_l1"],
                    DIR=summary["max_direction_error"],
                    VP=summary["max_transverse_velocity"],
                )
            )

        write_csv(results_dir / "modulus_distribution_summary.csv", summary_rows)
        signed_plot_path, modulus_plot_path = plot_distributions(results_dir, plot_dir)
        print(f"Wrote histogram CSV files to {results_dir}")
        print(f"Copied LAMMPS dumps and inputs to {dump_dir}")
        print(f"Wrote signed-amplitude plot {signed_plot_path}")
        print(f"Wrote modulus plot {modulus_plot_path}")
    finally:
        if args.keep_work:
            print(f"Temporary work directory kept: {tmp}")
        else:
            shutil.rmtree(tmp)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
