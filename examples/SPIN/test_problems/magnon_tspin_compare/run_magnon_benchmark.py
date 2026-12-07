#!/usr/bin/env python3
"""Controlled magnon-spectrum benchmark for LL/LLB/TSPIN dynamics.

The benchmark uses a frozen simple-cubic ferromagnetic spin model with a
nearest-neighbour spin/exchange potential and a small Zeeman gap.  It compares
LAMMPS spectra against the LSWT dispersion computed with the same coefficient
convention used by pair_spin_exchange.cpp.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import numpy as np


SCRIPT = Path(__file__).resolve()
REPO = SCRIPT.parents[4]
DEFAULT_WORK = Path("/private/tmp/tspin_magnon_benchmark")

HPLANCK_EV_PS = 4.135667403e-3
HBAR_EV_PS = HPLANCK_EV_PS / (2.0 * math.pi)
MU_B_EV_T = 5.78901e-5
GYRO_PER_PS_PER_T = 2.0 * MU_B_EV_T / HBAR_EV_PS
KB_EV_K = 8.617333262e-5


@dataclass(frozen=True)
class Preset:
    size: int
    steps: int
    dump_every: int
    timestep: float
    masses: tuple[float, ...]
    taus: tuple[float, ...]
    methods: tuple[str, ...]


PRESETS: dict[str, Preset] = {
    "quick": Preset(
        size=4,
        steps=512,
        dump_every=2,
        timestep=2.0e-4,
        masses=(1.0e-2,),
        taus=(1.0e-1,),
        methods=("llg_sib", "llg_pc", "llb_sib", "llb_pc"),
    ),
    "smoke": Preset(
        size=16,
        steps=8192,
        dump_every=8,
        timestep=2.0e-4,
        masses=(1.0e-2,),
        taus=(1.0e-1,),
        methods=("llg_sib", "llg_pc", "llb_sib", "llb_pc"),
    ),
    "production": Preset(
        size=32,
        steps=65536,
        dump_every=10,
        timestep=2.0e-4,
        masses=(1.0e-4, 1.0e-3, 1.0e-2, 1.0e-1),
        taus=(1.0e-2, 1.0e-1, 1.0),
        methods=("llg_sib", "llg_pc", "llb_sib", "llb_pc"),
    ),
}


@dataclass(frozen=True)
class BenchmarkConfig:
    preset: str
    model: str
    size: int
    steps: int
    dump_every: int
    timestep: float
    lattice_a: float
    exchange_j1_ev: float
    exchange_j2: float
    exchange_j3: float
    exchange_cutoff: float
    zeeman_tesla: float
    perturb: float
    spin_temp_k: float
    spring_kappa: float
    spring_s0: float
    p1_pin_kappa: float
    balance_parallel_field: bool
    llb_lambda_parallel: float
    llb_m_eq: float
    masses: tuple[float, ...]
    taus: tuple[float, ...]
    methods: tuple[str, ...]
    seed: int
    small_q_count: int
    top_peaks: int


@dataclass(frozen=True)
class Job:
    name: str
    method: str
    model: str
    mass: float | None
    tau: float | None
    seed: int
    workdir: Path


def parse_csv_floats(text: str) -> tuple[float, ...]:
    if not text:
        return ()
    return tuple(float(x) for x in text.split(",") if x.strip())


def resolve_lammps(path: str | None) -> Path:
    if path:
        return Path(path).expanduser().resolve()
    for candidate in (REPO / "src/lmp_serial", REPO / "src/lmp_mpi", REPO / "src/lmp"):
        if candidate.exists():
            return candidate
    raise SystemExit("No LAMMPS binary found. Pass --lmp /path/to/lmp.")


def effective_exchange_frequency(config: BenchmarkConfig) -> float:
    """Return the nearest-neighbour precession coupling in 1/ps.

    This mirrors PairSpinExchange::compute_exchange at nearest-neighbour
    distance r = lattice_a.
    """

    ra = (config.lattice_a / config.exchange_j3) ** 2
    return (
        4.0
        * (config.exchange_j1_ev / HBAR_EV_PS)
        * ra
        * (1.0 - config.exchange_j2 * ra)
        * math.exp(-ra)
    )


def zeeman_frequency(config: BenchmarkConfig) -> float:
    return GYRO_PER_PS_PER_T * config.zeeman_tesla


def uniform_parallel_field(config: BenchmarkConfig) -> float:
    """Uniform z-directed LL field for a perfectly aligned spin."""

    return zeeman_frequency(config) + 6.0 * effective_exchange_frequency(config)


def balanced_spring_target(config: BenchmarkConfig, kappa: float) -> float:
    """Return a spring target that makes |S|=spring_s0 stationary in TSPIN."""

    if not config.balance_parallel_field:
        return config.spring_s0
    target = config.spring_s0 - uniform_parallel_field(config) / kappa
    if target <= 0.0:
        raise SystemExit(
            "Balanced spring target is non-positive. Increase --p1-pin-kappa "
            "or --spring-kappa, reduce --exchange-j1-ev, or pass "
            "--no-balance-parallel-field."
        )
    return target


def gamma_x_q(config: BenchmarkConfig) -> np.ndarray:
    nmax = config.size // 2
    return 2.0 * math.pi * np.arange(nmax + 1, dtype=float) / (
        config.size * config.lattice_a
    )


def lswt_dispersion(config: BenchmarkConfig) -> tuple[np.ndarray, np.ndarray]:
    q = gamma_x_q(config)
    jnn = effective_exchange_frequency(config)
    gap = zeeman_frequency(config)
    omega = gap + 2.0 * jnn * (1.0 - np.cos(q * config.lattice_a))
    return q, omega


def format_float_tag(value: float) -> str:
    return f"{value:.0e}".replace("+", "").replace("-", "m").replace(".", "p")


def build_config(args: argparse.Namespace) -> BenchmarkConfig:
    preset = PRESETS[args.preset]
    masses = parse_csv_floats(args.masses) if args.masses else preset.masses
    taus = parse_csv_floats(args.taus) if args.taus else preset.taus
    methods = tuple(args.methods.split(",")) if args.methods else preset.methods
    return BenchmarkConfig(
        preset=args.preset,
        model=args.model,
        size=args.size or preset.size,
        steps=args.steps or preset.steps,
        dump_every=args.dump_every or preset.dump_every,
        timestep=args.timestep or preset.timestep,
        lattice_a=args.lattice_a,
        exchange_j1_ev=args.exchange_j1_ev,
        exchange_j2=args.exchange_j2,
        exchange_j3=args.exchange_j3,
        exchange_cutoff=args.exchange_cutoff,
        zeeman_tesla=args.zeeman_tesla,
        perturb=args.perturb,
        spin_temp_k=args.spin_temp_k,
        spring_kappa=args.spring_kappa,
        spring_s0=args.spring_s0,
        p1_pin_kappa=args.p1_pin_kappa,
        balance_parallel_field=not args.no_balance_parallel_field,
        llb_lambda_parallel=args.llb_lambda_parallel,
        llb_m_eq=args.llb_m_eq,
        masses=masses,
        taus=taus,
        methods=methods,
        seed=args.seed,
        small_q_count=args.small_q_count,
        top_peaks=args.top_peaks,
    )


def iter_models(model_arg: str) -> tuple[str, ...]:
    if model_arg == "both":
        return ("p1", "p2")
    return (model_arg,)


def build_jobs(config: BenchmarkConfig, root: Path) -> list[Job]:
    jobs: list[Job] = []
    serial = 0
    for model in iter_models(config.model):
        for method in config.methods:
            if method in {"llg", "llg_sib", "llg_pc", "llb", "llb_sib", "llb_pc"}:
                name = f"{model}_{method}"
                jobs.append(Job(name, method, model, None, None, config.seed + serial, root / name))
                serial += 1
            elif method == "tspin_nve":
                for mass in config.masses:
                    name = f"{model}_{method}_m{format_float_tag(mass)}"
                    jobs.append(Job(name, method, model, mass, None, config.seed + serial, root / name))
                    serial += 1
            elif method in {"tspin_nh", "tspin_langevin"}:
                for mass in config.masses:
                    for tau in config.taus:
                        name = (
                            f"{model}_{method}_m{format_float_tag(mass)}"
                            f"_tau{format_float_tag(tau)}"
                        )
                        jobs.append(Job(name, method, model, mass, tau, config.seed + serial, root / name))
                        serial += 1
            else:
                raise SystemExit(f"Unknown method: {method}")
    return jobs


def evolution_and_scheme(method: str) -> tuple[str, str]:
    if method in {"llg", "llg_sib"}:
        return "llg", "sib"
    if method == "llg_pc":
        return "llg", "pc"
    if method in {"llb", "llb_sib"}:
        return "llb", "sib"
    if method == "llb_pc":
        return "llb", "pc"
    raise ValueError(method)


def spin_initialization_lines(config: BenchmarkConfig, seed: int) -> str:
    rng = np.random.default_rng(seed)
    lines = []
    natoms = config.size ** 3
    for atom_id in range(1, natoms + 1):
        sx, sy = config.perturb * rng.normal(size=2)
        r2 = sx * sx + sy * sy
        if r2 >= 0.25:
            scale = 0.49 / math.sqrt(r2)
            sx *= scale
            sy *= scale
            r2 = sx * sx + sy * sy
        sz = math.sqrt(max(1.0 - r2, 0.0))
        lines.append(f"set atom {atom_id} spin 1.0 {sx:.17g} {sy:.17g} {sz:.17g}")
    return "\n".join(lines)


def fix_block(job: Job, config: BenchmarkConfig) -> str:
    lines = [
        f"fix gap all precession/spin zeeman {config.zeeman_tesla:.17g} 0.0 0.0 1.0",
        "fix_modify gap energy yes",
    ]
    if job.model == "p1" and config.p1_pin_kappa > 0.0:
        p1_target = balanced_spring_target(config, config.p1_pin_kappa)
        lines.append(
            f"fix modulus_pin all spring/spin/mod {config.p1_pin_kappa:.17g} {p1_target:.17g}"
        )
    elif job.model == "p2":
        p2_target = balanced_spring_target(config, config.spring_kappa)
        lines.append(
            f"fix landau all spring/spin/mod {config.spring_kappa:.17g} {p2_target:.17g}"
        )

    if job.method.startswith("llg"):
        _evolution, scheme = evolution_and_scheme(job.method)
        lines.append(
            f"fix dyn all llg/spin {scheme} alpha 0.0 noise no lattice frozen maxiter 8 tol 1.0e-13"
        )
    elif job.method.startswith("llb"):
        _evolution, scheme = evolution_and_scheme(job.method)
        lambda_parallel = config.llb_lambda_parallel if job.model == "p2" else 0.0
        lines.append(
            f"fix dyn all llb/spin {scheme} "
            "alpha_perp 0.0 "
            f"lambda_parallel {lambda_parallel:.17g} "
            "noise none lattice frozen maxiter 8 tol 1.0e-13"
        )
    elif job.method == "tspin_nve":
        lines.append("fix dyn all nve/spin lattice_flag 0 spin_flag 1")
    elif job.method == "tspin_nh":
        assert job.mass is not None and job.tau is not None
        lines.append(
            "fix dyn all nvt "
            f"temp {config.spin_temp_k:.17g} {config.spin_temp_k:.17g} {job.tau:.17g} "
            f"mass {job.mass:.17g} rand {job.seed + 100000} lattice 0 spin 1"
        )
    elif job.method == "tspin_langevin":
        assert job.tau is not None
        lines.append("fix dyn all nve/spin lattice_flag 0 spin_flag 1")
        lines.append(
            "fix bath all langevin/spin "
            f"{config.spin_temp_k:.17g} {config.spin_temp_k:.17g} {job.tau:.17g} "
            f"{job.seed + 200000} zero no"
        )
    else:
        raise ValueError(job.method)
    return "\n".join(lines)


def velocity_block(job: Job, config: BenchmarkConfig) -> str:
    # Normal velocities are harmless because all benchmark methods freeze the
    # lattice.  For TSPIN they also initialize s_mass and v_s.
    if job.method in {"tspin_nve", "tspin_langevin"}:
        assert job.mass is not None
        return (
            "velocity all create "
            f"{config.spin_temp_k:.17g} {job.seed + 300000} "
            f"mom no dist gaussian spin yes spmass {job.mass:.17g} spfactor 1.0"
        )
    if job.method == "tspin_nh":
        # Fix nvt initializes s_mass itself, but this keeps atom velocities and
        # s_real in a defined state before setup().
        return (
            "velocity all create "
            f"{config.spin_temp_k:.17g} {job.seed + 300000} "
            "mom no dist gaussian"
        )
    return (
        "velocity all create "
        f"{config.spin_temp_k:.17g} {job.seed + 300000} "
        "mom no dist gaussian"
    )


def input_text(job: Job, config: BenchmarkConfig) -> str:
    thermo_every = max(config.dump_every, config.steps // 20)
    return f"""# Generated by run_magnon_benchmark.py for {job.name}
clear
units metal
dimension 3
boundary p p p
atom_modify map array
atom_style spin

lattice sc {config.lattice_a:.17g}
region box block 0 {config.size} 0 {config.size} 0 {config.size} units lattice
create_box 1 box
create_atoms 1 box
mass 1 1.0

{spin_initialization_lines(config, job.seed)}

{velocity_block(job, config)}
timestep {config.timestep:.17g}

pair_style spin/exchange {config.exchange_cutoff:.17g}
pair_coeff * * exchange {config.exchange_cutoff:.17g} {config.exchange_j1_ev:.17g} {config.exchange_j2:.17g} {config.exchange_j3:.17g} offset yes
neighbor 0.3 bin
neigh_modify every 1 check no delay 0

compute outsp all property/atom spx spy spz sp vsx vsy vsz
compute outmag all spin

{fix_block(job, config)}

thermo {thermo_every}
thermo_style custom step time c_outmag[1] c_outmag[2] c_outmag[3] c_outmag[4] c_outmag[5]

dump traj all custom {config.dump_every} dump.spin id type x y z c_outsp[1] c_outsp[2] c_outsp[3] c_outsp[4] c_outsp[5] c_outsp[6] c_outsp[7]
dump_modify traj sort id

run {config.steps}
"""


def write_job(job: Job, config: BenchmarkConfig, force: bool = False) -> None:
    if force and job.workdir.exists():
        shutil.rmtree(job.workdir)
    job.workdir.mkdir(parents=True, exist_ok=True)
    (job.workdir / "in.magnon").write_text(input_text(job, config), encoding="utf-8")
    meta = asdict(job)
    meta["workdir"] = str(job.workdir)
    meta["config"] = asdict(config)
    meta["effective_exchange_frequency_per_ps"] = effective_exchange_frequency(config)
    meta["zeeman_frequency_per_ps"] = zeeman_frequency(config)
    (job.workdir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def run_job(job: Job, lmp: Path, rerun: bool = False) -> None:
    dump_path = job.workdir / "dump.spin"
    if dump_path.exists() and not rerun:
        return
    subprocess.run(
        [str(lmp), "-in", "in.magnon", "-log", "log.lammps", "-screen", "none"],
        cwd=job.workdir,
        check=True,
    )


def read_custom_dump(path: Path) -> Iterable[tuple[int, list[str], np.ndarray]]:
    with path.open("r", encoding="utf-8", errors="replace") as handle:
        while True:
            line = handle.readline()
            if not line:
                return
            if not line.startswith("ITEM: TIMESTEP"):
                raise ValueError(f"Malformed dump near: {line!r}")
            timestep = int(handle.readline().strip())
            if not handle.readline().startswith("ITEM: NUMBER OF ATOMS"):
                raise ValueError("Expected NUMBER OF ATOMS")
            natoms = int(handle.readline().strip())
            box_header = handle.readline()
            if not box_header.startswith("ITEM: BOX BOUNDS"):
                raise ValueError("Expected BOX BOUNDS")
            for _ in range(3):
                handle.readline()
            atom_header = handle.readline().strip()
            if not atom_header.startswith("ITEM: ATOMS"):
                raise ValueError("Expected ATOMS")
            columns = atom_header.split()[2:]
            rows = [handle.readline() for _ in range(natoms)]
            data = np.loadtxt(rows)
            if data.ndim == 1:
                data = data.reshape(1, -1)
            yield timestep, columns, data


def column_index(columns: list[str], *names: str) -> int:
    for name in names:
        if name in columns:
            return columns.index(name)
    raise KeyError(f"None of {names!r} found in columns {columns!r}")


def fold_fft_power(signal: np.ndarray, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """Return absolute-angular-frequency power for complex time signals.

    signal shape is (nt, nq).  Output power shape is (nfreq_abs, nq).
    """

    signal = signal - signal.mean(axis=0, keepdims=True)
    if signal.shape[0] > 1:
        window = np.hanning(signal.shape[0])[:, None]
        signal = signal * window
    fft = np.fft.fft(signal, axis=0)
    raw_power = np.abs(fft) ** 2
    freq = np.fft.fftfreq(signal.shape[0], d=dt)
    freq_abs = np.fft.rfftfreq(signal.shape[0], d=dt)
    folded = np.zeros((len(freq_abs), signal.shape[1]), dtype=float)
    for i, f in enumerate(freq):
        idx = int(round(abs(f) * signal.shape[0] * dt))
        if idx < len(freq_abs):
            folded[idx] += raw_power[i]
    return 2.0 * math.pi * freq_abs, folded


def top_peak_indices(power: np.ndarray, count: int) -> list[int]:
    if power.size <= 2:
        return []
    candidates: list[int] = []
    for i in range(1, power.size - 1):
        if power[i] >= power[i - 1] and power[i] >= power[i + 1]:
            candidates.append(i)
    if not candidates:
        candidates = list(range(1, power.size))
    candidates.sort(key=lambda idx: power[idx], reverse=True)
    return candidates[:count]


def primary_peak_index(power: np.ndarray, omega: np.ndarray, expected: float) -> int | None:
    """Pick the physical branch near LSWT when it is visible.

    The highest peak is still written to peaks.csv, but the small-q exponent
    fit should track the LSWT branch for LLG/LLB and report a TSPIN branch only
    when no peak is visible near the expected frequency.
    """

    peaks = top_peak_indices(power, max(20, min(80, power.size)))
    if not peaks:
        return None
    if omega.size > 1:
        resolution = float(np.median(np.diff(omega)))
    else:
        resolution = 0.0
    window = max(0.25 * max(expected, resolution), 3.0 * resolution)
    near = [idx for idx in peaks if abs(omega[idx] - expected) <= window]
    if near:
        near.sort(key=lambda idx: power[idx], reverse=True)
        return near[0]
    return peaks[0]


def analyze_job(job: Job, config: BenchmarkConfig) -> dict[str, float | str | None]:
    dump_path = job.workdir / "dump.spin"
    if not dump_path.exists():
        raise FileNotFoundError(dump_path)

    q, omega_lswt = lswt_dispersion(config)
    nq = len(q)
    phases = None
    transverse: list[np.ndarray] = []
    longitudinal: list[np.ndarray] = []
    mz_means: list[float] = []
    moment_norm_means: list[float] = []
    moment_norm_vars: list[float] = []
    frame_count = 0
    invalid_reason: str | None = None

    for step, columns, data in read_custom_dump(dump_path):
        id_col = column_index(columns, "id")
        x_col = column_index(columns, "x")
        spx_col = column_index(columns, "c_outsp[1]", "spx")
        spy_col = column_index(columns, "c_outsp[2]", "spy")
        spz_col = column_index(columns, "c_outsp[3]", "spz")
        sp_col = column_index(columns, "c_outsp[4]", "sp")

        order = np.argsort(data[:, id_col].astype(int))
        data = data[order]
        spin_values = data[:, [spx_col, spy_col, spz_col, sp_col]]
        if not np.all(np.isfinite(spin_values)):
            invalid_reason = f"non-finite spin data at timestep {step}"
            break
        x = data[:, x_col]
        sp = data[:, sp_col]
        mx = sp * data[:, spx_col]
        my = sp * data[:, spy_col]
        mz = sp * data[:, spz_col]

        if phases is None:
            phases = np.exp(-1j * np.outer(q, x))

        transverse.append(phases @ (mx + 1j * my))
        longitudinal.append(phases @ (mz - np.mean(mz)))
        mvec = np.array([mx.mean(), my.mean(), mz.mean()])
        mz_means.append(float(mz.mean()))
        moment_norm_means.append(float(np.linalg.norm(mvec)))
        moment_norm_vars.append(float(np.var(sp)))
        frame_count += 1

    if invalid_reason is not None:
        analysis_dir = job.workdir / "analysis"
        analysis_dir.mkdir(exist_ok=True)
        for stale in (
            analysis_dir / "spectrum_transverse.npz",
            analysis_dir / "spectrum_longitudinal.npz",
        ):
            if stale.exists():
                stale.unlink()
        write_csv(analysis_dir / "peaks.csv", [])
        static = {
            "job": job.name,
            "method": job.method,
            "model": job.model,
            "mass": job.mass,
            "tau": job.tau,
            "status": "invalid",
            "invalid_reason": invalid_reason,
            "frames": frame_count,
            "mean_mz": float(np.mean(mz_means)) if mz_means else None,
            "mean_moment_norm": float(np.mean(moment_norm_means)) if moment_norm_means else None,
            "mean_spin_modulus_var": float(np.mean(moment_norm_vars)) if moment_norm_vars else None,
            "fit_exponent_p": None,
            "fit_r2": None,
            "fit_points": 0,
        }
        (analysis_dir / "static_and_fit.json").write_text(
            json.dumps(static, indent=2), encoding="utf-8"
        )
        return static

    if frame_count < 4:
        raise ValueError(f"Too few frames in {dump_path}: {frame_count}")

    transverse_signal = np.vstack(transverse)
    longitudinal_signal = np.vstack(longitudinal)
    sample_dt = config.timestep * config.dump_every
    omega, transverse_power = fold_fft_power(transverse_signal, sample_dt)
    _omega_long, longitudinal_power = fold_fft_power(longitudinal_signal, sample_dt)

    analysis_dir = job.workdir / "analysis"
    analysis_dir.mkdir(exist_ok=True)
    np.savez_compressed(
        analysis_dir / "spectrum_transverse.npz",
        q=q,
        omega=omega,
        power=transverse_power,
        omega_lswt=omega_lswt,
    )
    np.savez_compressed(
        analysis_dir / "spectrum_longitudinal.npz",
        q=q,
        omega=omega,
        power=longitudinal_power,
        omega_lswt=omega_lswt,
    )

    peak_rows = []
    primary = np.full(nq, np.nan)
    for iq, q_value in enumerate(q):
        peak_ids = top_peak_indices(transverse_power[:, iq], config.top_peaks)
        primary_id = primary_peak_index(transverse_power[:, iq], omega, omega_lswt[iq])
        if primary_id is not None:
            primary[iq] = omega[primary_id]
        for rank, idx in enumerate(peak_ids, start=1):
            peak_rows.append(
                {
                    "job": job.name,
                    "method": job.method,
                    "model": job.model,
                    "mass": job.mass,
                    "tau": job.tau,
                    "q_index": iq,
                    "q": q_value,
                    "rank": rank,
                    "omega_peak": omega[idx],
                    "power": transverse_power[idx, iq],
                    "omega_lswt": omega_lswt[iq],
                    "omega_error": omega[idx] - omega_lswt[iq],
                }
            )
    write_csv(analysis_dir / "peaks.csv", peak_rows)

    fit = fit_small_q(q, primary, zeeman_frequency(config), config.small_q_count)
    static = {
        "job": job.name,
        "method": job.method,
        "model": job.model,
        "mass": job.mass,
        "tau": job.tau,
        "status": "valid",
        "invalid_reason": None,
        "frames": frame_count,
        "mean_mz": float(np.mean(mz_means)),
        "mean_moment_norm": float(np.mean(moment_norm_means)),
        "mean_spin_modulus_var": float(np.mean(moment_norm_vars)),
        "fit_exponent_p": fit.get("p"),
        "fit_r2": fit.get("r2"),
        "fit_points": fit.get("points"),
    }
    (analysis_dir / "static_and_fit.json").write_text(json.dumps(static, indent=2), encoding="utf-8")
    return static


def fit_small_q(
    q: np.ndarray,
    omega_peak: np.ndarray,
    gap: float,
    small_q_count: int,
) -> dict[str, float | int | None]:
    max_i = min(len(q), small_q_count + 1)
    x = q[1:max_i]
    y = omega_peak[1:max_i] - gap
    mask = np.isfinite(x) & np.isfinite(y) & (x > 0.0) & (y > 0.0)
    if np.count_nonzero(mask) < 2:
        return {"p": None, "prefactor": None, "r2": None, "points": int(np.count_nonzero(mask))}
    lx = np.log(x[mask])
    ly = np.log(y[mask])
    p, log_c = np.polyfit(lx, ly, 1)
    pred = p * lx + log_c
    ss_res = float(np.sum((ly - pred) ** 2))
    ss_tot = float(np.sum((ly - np.mean(ly)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 1.0
    return {
        "p": float(p),
        "prefactor": float(math.exp(log_c)),
        "r2": r2,
        "points": int(np.count_nonzero(mask)),
    }


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_outputs(jobs: list[Job], config: BenchmarkConfig, root: Path) -> None:
    summary_dir = root / "summary"
    summary_dir.mkdir(exist_ok=True)
    q, omega_lswt = lswt_dispersion(config)
    lswt_rows = [
        {
            "q_index": i,
            "q": qv,
            "omega_lswt": ov,
            "frequency_THz_cycles": ov / (2.0 * math.pi),
            "energy_meV": HBAR_EV_PS * ov * 1000.0,
        }
        for i, (qv, ov) in enumerate(zip(q, omega_lswt))
    ]
    write_csv(summary_dir / "lswt_dispersion.csv", lswt_rows)

    peak_rows: list[dict[str, object]] = []
    static_rows: list[dict[str, object]] = []
    for job in jobs:
        peak_file = job.workdir / "analysis/peaks.csv"
        static_file = job.workdir / "analysis/static_and_fit.json"
        if peak_file.exists() and peak_file.stat().st_size:
            with peak_file.open("r", encoding="utf-8") as handle:
                peak_rows.extend(csv.DictReader(handle))
        if static_file.exists():
            static_rows.append(json.loads(static_file.read_text(encoding="utf-8")))
    write_csv(summary_dir / "peak_overlay.csv", peak_rows)
    write_csv(summary_dir / "static_and_fit_summary.csv", static_rows)
    write_decision_notes(summary_dir / "decision_metrics.md", static_rows, config)
    try:
        write_plots(jobs, config, summary_dir)
    except Exception as exc:  # pragma: no cover - optional plotting path
        (summary_dir / "plot_error.txt").write_text(str(exc), encoding="utf-8")


def write_decision_notes(path: Path, static_rows: list[dict[str, object]], config: BenchmarkConfig) -> None:
    lines = [
        "# Decision metrics",
        "",
        f"- LSWT nearest-neighbour coupling: {effective_exchange_frequency(config):.8g} 1/ps",
        f"- Zeeman gap: {zeeman_frequency(config):.8g} 1/ps",
        f"- Uniform parallel LL field: {uniform_parallel_field(config):.8g} 1/ps",
        "- Expected small-q exponent for the P1 ferromagnet: p = 2.",
        "- Treat LLG as the numerical ground truth and LLB as a comparator.",
        "- TSPIN evidence for dynamics pollution: p near 1, peak drift with mass/tau, or extra branches absent from LSWT/LLG.",
        "",
        "| job | status | method | model | mass | tau | p | R2 | mean Mz | Var(|S|) | note |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in static_rows:
        lines.append(
            "| {job} | {status} | {method} | {model} | {mass} | {tau} | {p} | {r2} | {mz} | {var} | {note} |".format(
                job=row.get("job"),
                status=row.get("status", "unknown"),
                method=row.get("method"),
                model=row.get("model"),
                mass=row.get("mass"),
                tau=row.get("tau"),
                p=format_optional(row.get("fit_exponent_p")),
                r2=format_optional(row.get("fit_r2")),
                mz=format_optional(row.get("mean_mz")),
                var=format_optional(row.get("mean_spin_modulus_var")),
                note=row.get("invalid_reason") or "",
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def format_optional(value: object) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.4g}"
    except (TypeError, ValueError):
        return str(value)


def write_plots(jobs: list[Job], config: BenchmarkConfig, summary_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    q, omega_lswt = lswt_dispersion(config)
    fig, ax = plt.subplots(figsize=(7.0, 4.6))
    omega_plot_max = float(max(omega_lswt) * 1.35)
    ax.plot(q, omega_lswt, "k-", lw=2.0, label="LSWT")
    for job in jobs:
        spec = job.workdir / "analysis/spectrum_transverse.npz"
        if not spec.exists():
            continue
        data = np.load(spec)
        omega = data["omega"]
        power = data["power"]
        peaks = []
        for iq in range(len(q)):
            idx = primary_peak_index(power[:, iq], omega, omega_lswt[iq])
            peaks.append(omega[idx] if idx is not None else np.nan)
        ax.plot(q, peaks, marker="o", ms=3.0, lw=1.0, label=job.name)
    ax.set_xlabel("q along Gamma-X (1/Angstrom)")
    ax.set_ylabel("angular frequency omega (1/ps)")
    ax.set_title("Primary transverse magnon peak")
    ax.set_ylim(0.0, omega_plot_max)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(summary_dir / "omega_overlay.png", dpi=180)
    plt.close(fig)

    for job in jobs[: min(8, len(jobs))]:
        spec = job.workdir / "analysis/spectrum_transverse.npz"
        if not spec.exists():
            continue
        data = np.load(spec)
        power = data["power"]
        pnorm = np.log10(power + max(float(power.max()), 1.0) * 1.0e-12)
        fig, ax = plt.subplots(figsize=(6.2, 4.4))
        mesh = ax.pcolormesh(data["q"], data["omega"], pnorm, shading="auto")
        ax.plot(q, omega_lswt, "w--", lw=1.2)
        ax.set_xlabel("q along Gamma-X (1/Angstrom)")
        ax.set_ylabel("angular frequency omega (1/ps)")
        ax.set_title(job.name)
        ax.set_ylim(0.0, omega_plot_max)
        fig.colorbar(mesh, ax=ax, label="log10 folded power")
        fig.tight_layout()
        fig.savefig(summary_dir / f"heatmap_{job.name}.png", dpi=180)
        plt.close(fig)


def generate(args: argparse.Namespace) -> tuple[BenchmarkConfig, Path, list[Job]]:
    config = build_config(args)
    root = Path(args.workdir).expanduser().resolve()
    jobs = build_jobs(config, root)
    root.mkdir(parents=True, exist_ok=True)
    (root / "benchmark_config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    for job in jobs:
        write_job(job, config, force=args.force)
    q, omega = lswt_dispersion(config)
    write_csv(
        root / "lswt_dispersion.csv",
        [{"q_index": i, "q": qv, "omega_lswt": ov} for i, (qv, ov) in enumerate(zip(q, omega))],
    )
    return config, root, jobs


def command_generate(args: argparse.Namespace) -> None:
    config, root, jobs = generate(args)
    print(f"Generated {len(jobs)} jobs in {root}")
    print(f"Model={config.model} preset={config.preset} size={config.size} steps={config.steps}")


def command_run(args: argparse.Namespace) -> None:
    config, root, jobs = generate(args)
    lmp = resolve_lammps(args.lmp)
    for i, job in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] running {job.name}")
        run_job(job, lmp, rerun=args.rerun)
    if args.analyze:
        for i, job in enumerate(jobs, start=1):
            print(f"[{i}/{len(jobs)}] analyzing {job.name}")
            analyze_job(job, config)
        collect_outputs(jobs, config, root)
        print(f"Wrote summary to {root / 'summary'}")


def command_analyze(args: argparse.Namespace) -> None:
    config = build_config(args)
    root = Path(args.workdir).expanduser().resolve()
    jobs = build_jobs(config, root)
    for i, job in enumerate(jobs, start=1):
        print(f"[{i}/{len(jobs)}] analyzing {job.name}")
        analyze_job(job, config)
    collect_outputs(jobs, config, root)
    print(f"Wrote summary to {root / 'summary'}")


def add_common_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--workdir", default=str(DEFAULT_WORK), help="Benchmark work directory")
    parser.add_argument("--preset", choices=sorted(PRESETS), default="smoke")
    parser.add_argument("--model", choices=("p1", "p2", "both"), default="p1")
    parser.add_argument("--methods", default=None, help="Comma-separated method list")
    parser.add_argument("--masses", default=None, help="Comma-separated TSPIN masses")
    parser.add_argument("--taus", default=None, help="Comma-separated thermostat periods in ps")
    parser.add_argument("--size", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--dump-every", type=int, default=None)
    parser.add_argument("--timestep", type=float, default=None)
    parser.add_argument("--lattice-a", type=float, default=1.0)
    parser.add_argument("--exchange-j1-ev", type=float, default=1.0e-2)
    parser.add_argument("--exchange-j2", type=float, default=0.0)
    parser.add_argument("--exchange-j3", type=float, default=1.0)
    parser.add_argument("--exchange-cutoff", type=float, default=1.05)
    parser.add_argument("--zeeman-tesla", type=float, default=0.5)
    parser.add_argument("--perturb", type=float, default=2.0e-2)
    parser.add_argument("--spin-temp-k", type=float, default=1.0e-6)
    parser.add_argument("--spring-kappa", type=float, default=1000.0)
    parser.add_argument("--spring-s0", type=float, default=1.0)
    parser.add_argument(
        "--p1-pin-kappa",
        type=float,
        default=1000.0,
        help="Stiff modulus pin for the fixed-length P1 model; set 0 to disable",
    )
    parser.add_argument(
        "--no-balance-parallel-field",
        action="store_true",
        help="Do not shift spring targets to cancel the uniform LL parallel field in TSPIN",
    )
    parser.add_argument("--llb-lambda-parallel", type=float, default=0.05)
    parser.add_argument("--llb-m-eq", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=24681357)
    parser.add_argument("--small-q-count", type=int, default=6)
    parser.add_argument("--top-peaks", type=int, default=3)
    parser.add_argument("--force", action="store_true", help="Regenerate job directories")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_generate = sub.add_parser("generate", help="Generate LAMMPS inputs")
    add_common_args(p_generate)
    p_generate.set_defaults(func=command_generate)

    p_run = sub.add_parser("run", help="Generate and run LAMMPS jobs")
    add_common_args(p_run)
    p_run.add_argument("--lmp", default=None, help="LAMMPS executable")
    p_run.add_argument("--rerun", action="store_true", help="Run even if dump.spin exists")
    p_run.add_argument("--analyze", action="store_true", help="Analyze after running")
    p_run.set_defaults(func=command_run)

    p_analyze = sub.add_parser("analyze", help="Analyze existing dump.spin files")
    add_common_args(p_analyze)
    p_analyze.set_defaults(func=command_analyze)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
