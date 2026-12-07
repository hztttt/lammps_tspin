#!/usr/bin/env python3
"""Deterministic toy validation for fix nh/constrain.

The script creates temporary LAMMPS inputs, runs them, parses custom dumps, and
checks the constrained spin trajectory against scalar reference dynamics.
"""

from __future__ import annotations

import argparse
import csv
import math
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path


DT = 1.0e-3
NSTEPS = 200
TEMP_DEFAULT = 1.0
TEMP_GRID = (0.5, 1.0, 2.0, 3.0)
TDAMP = 1000.0
SPIN_MASS = 1.0
RAND_SEED = 24681357
Q_INITIAL = 1.35
Q_EQ = 1.10
K_HARM = 3.0

POLY_SMIN = 0.75
POLY_SMAX = 2.15
POLY_EXP = 2.0
POLY_SEPS = 1.0e-12
LJ_SMIN = 0.75
LJ_NEXP = 8.0
LJ_SMAX = 2.10
LJ_MEXP = 8.0
LJ_SEPS = 1.0e-12

FULL_TEMP_GRID = (0.5, 1.0, 2.0, 3.0)


@dataclass
class Frame:
    step: int
    atom_id: int
    atom_type: int
    x: float
    y: float
    z: float
    spx: float
    spy: float
    spz: float
    sp: float
    vsx: float
    vsy: float
    vsz: float
    fmx: float
    fmy: float
    fmz: float

    @property
    def q(self) -> float:
        return self.sp

    @property
    def qdot(self) -> float:
        return self.vsz


def temp_potential_params(temp: float) -> dict[str, float]:
    """Temperature-dependent coefficients for the composite harmonic potential."""
    return {
        "k_harm": 1.20 + 0.80 * temp + 0.10 * temp * temp,
        "q0": 1.45 - 0.12 * math.tanh(0.60 * (temp - 1.0)),
        "eps_poly": 0.05 * (1.0 + 0.30 * temp),
        "eps_low": 0.08 * (1.0 + 0.20 * temp),
        "eps_high": 0.06 * (1.0 + 0.15 * temp * temp),
    }


def complex_force_fix(temp: float) -> str:
    params = temp_potential_params(temp)
    return "\n".join(
        [
            f"fix harm all spring/spin/mod {params['k_harm']:.17g} {params['q0']:.17g}",
            (
                "fix poly all spin/poly/core "
                f"{params['eps_poly']:.17g} {POLY_SMIN:.17g} {POLY_SMAX:.17g} "
                f"{POLY_EXP:.17g} {POLY_SEPS:.17g}"
            ),
            (
                "fix lj all spin/lj/core "
                f"{params['eps_low']:.17g} {LJ_SMIN:.17g} {LJ_NEXP:.17g} "
                f"{params['eps_high']:.17g} {LJ_SMAX:.17g} {LJ_MEXP:.17g} {LJ_SEPS:.17g}"
            ),
        ]
    )


def full_vector_params(temp: float) -> dict[str, float]:
    """Temperature-dependent full-vector spin potential parameters."""
    return {
        "k_vec": 2.00 + 0.45 * temp + 0.08 * temp * temp,
        "k_mod": 0.80 + 0.35 * temp,
        "q_mod": 1.18 - 0.05 * math.tanh(0.80 * (temp - 1.0)),
        "s0x": 0.42 + 0.08 * temp,
        "s0y": -0.28 + 0.06 * math.sin(1.30 * temp),
        "s0z": 1.12 - 0.04 * temp + 0.02 * math.cos(1.70 * temp),
        "eps_poly": 0.04 * (1.0 + 0.25 * temp),
        "eps_low": 0.07 * (1.0 + 0.20 * temp),
        "eps_high": 0.05 * (1.0 + 0.12 * temp * temp),
    }


def spin_set_command_from_vector(temp: float) -> str:
    params = full_vector_params(temp)
    sx, sy, sz = params["s0x"], params["s0y"], params["s0z"]
    smag = math.sqrt(sx * sx + sy * sy + sz * sz)
    return f"set atom 1 spin {smag:.17g} {sx:.17g} {sy:.17g} {sz:.17g}"


def full_vector_force_fix(temp: float) -> str:
    params = full_vector_params(temp)
    return "\n".join(
        [
            spin_set_command_from_vector(temp),
            f"fix orient all spring/spin {params['k_vec']:.17g}",
            f"set atom 1 spin {Q_INITIAL:.17g} 0.0 0.0 1.0",
            f"fix mod all spring/spin/mod {params['k_mod']:.17g} {params['q_mod']:.17g}",
            (
                "fix poly all spin/poly/core "
                f"{params['eps_poly']:.17g} {POLY_SMIN:.17g} {POLY_SMAX:.17g} "
                f"{POLY_EXP:.17g} {POLY_SEPS:.17g}"
            ),
            (
                "fix lj all spin/lj/core "
                f"{params['eps_low']:.17g} {LJ_SMIN:.17g} {LJ_NEXP:.17g} "
                f"{params['eps_high']:.17g} {LJ_SMAX:.17g} {LJ_MEXP:.17g} {LJ_SEPS:.17g}"
            ),
        ]
    )


def full_vector_harmonic_force_fix(temp: float) -> str:
    params = full_vector_params(temp)
    return "\n".join(
        [
            spin_set_command_from_vector(temp),
            f"fix orient all spring/spin {params['k_vec']:.17g}",
            f"set atom 1 spin {Q_INITIAL:.17g} 0.0 0.0 1.0",
            f"fix mod all spring/spin/mod {params['k_mod']:.17g} {params['q_mod']:.17g}",
        ]
    )


def make_input(case: str, dump_name: str, temp: float = TEMP_DEFAULT) -> str:
    force_fix = ""
    if case == "free":
        force_fix = "fix sf all setforce/spin 0.0 0.0 0.0"
    elif case == "transverse":
        force_fix = "fix sf all setforce/spin 1.0 0.0 0.0"
    elif case == "harmonic":
        force_fix = f"fix harm all spring/spin/mod {K_HARM:.17g} {Q_EQ:.17g}"
    elif case == "complex":
        force_fix = complex_force_fix(temp)
    elif case == "full_vector_constrained":
        force_fix = full_vector_force_fix(temp)
    elif case == "full_vector_harmonic":
        force_fix = full_vector_harmonic_force_fix(temp)
    else:
        raise ValueError(case)

    integrator = "nh/constrain"

    return f"""
clear
units lj
atom_style spin
boundary p p p

lattice sc 1.0
region box block 0 1 0 1 0 1
create_box 1 box
create_atoms 1 single 0.5 0.5 0.5
mass 1 1.0

set atom 1 spin {Q_INITIAL:.17g} 0.0 0.0 1.0
velocity all set 0.0 0.0 0.0

{force_fix}
fix int all {integrator} temp {temp:.17g} {temp:.17g} {TDAMP:.17g} mass {SPIN_MASS:.17g} rand {RAND_SEED} lattice 0 spin 1 tchain 1 tloop 0

compute prop all property/atom spx spy spz sp vsx vsy vsz fmx fmy fmz
dump d all custom 1 {dump_name} id type x y z c_prop[1] c_prop[2] c_prop[3] c_prop[4] c_prop[5] c_prop[6] c_prop[7] c_prop[8] c_prop[9] c_prop[10]
dump_modify d sort id format line "%d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g"

thermo 0
timestep {DT:.17g}
run {NSTEPS}
"""


def parse_dump(path: Path) -> list[Frame]:
    frames: list[Frame] = []
    lines = path.read_text().splitlines()
    i = 0
    while i < len(lines):
        if lines[i] != "ITEM: TIMESTEP":
            raise RuntimeError(f"Unexpected dump format near line {i + 1}: {lines[i]}")
        step = int(lines[i + 1])
        if lines[i + 2] != "ITEM: NUMBER OF ATOMS":
            raise RuntimeError(f"Unexpected dump format near line {i + 3}")
        natoms = int(lines[i + 3])
        if natoms != 1:
            raise RuntimeError(f"Expected one atom, got {natoms}")
        i += 9
        cols = lines[i].split()
        if len(cols) != 15:
            raise RuntimeError(f"Expected 15 atom columns, got {len(cols)}")
        atom_id = int(cols[0])
        if atom_id != 1:
            raise RuntimeError(f"Expected atom id 1, got {atom_id}")
        atom_type = int(cols[1])
        vals = [float(x) for x in cols[2:]]
        frames.append(Frame(step, atom_id, atom_type, *vals))
        i += 1
    return frames


def run_lammps(
    lmp: Path,
    workdir: Path,
    case: str,
    temp: float = TEMP_DEFAULT,
    dump_dir: Path | None = None,
) -> list[Frame]:
    temp_label = (
        f"_T{temp:g}".replace(".", "p")
        if case in {"complex", "full_vector_constrained", "full_vector_harmonic"}
        else ""
    )
    run_name = f"{case}{temp_label}"
    dump_name = f"dump.{run_name}"
    input_path = workdir / f"in.{run_name}"
    input_path.write_text(make_input(case, dump_name, temp))
    result = subprocess.run(
        [str(lmp), "-in", str(input_path)],
        cwd=workdir,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        check=False,
    )
    (workdir / f"log.{run_name}.stdout").write_text(result.stdout)
    if result.returncode != 0:
        raise RuntimeError(
            f"LAMMPS failed for case '{run_name}' with code {result.returncode}.\n"
            f"See {workdir / ('log.' + run_name + '.stdout')}"
        )
    dump_path = workdir / dump_name
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(dump_path, dump_dir / dump_name)
        shutil.copy2(input_path, dump_dir / f"in.{run_name}")
    return parse_dump(dump_path)


def assert_close(name: str, value: float, tolerance: float) -> None:
    if value > tolerance:
        raise AssertionError(f"{name}: {value:.6e} exceeds tolerance {tolerance:.6e}")


def max_direction_error(frames: list[Frame]) -> float:
    return max(math.sqrt(f.spx * f.spx + f.spy * f.spy + (f.spz - 1.0) ** 2) for f in frames)


def max_transverse_velocity(frames: list[Frame]) -> float:
    return max(math.sqrt(f.vsx * f.vsx + f.vsy * f.vsy) for f in frames)


def check_free_like(case: str, frames: list[Frame]) -> dict[str, float]:
    q0 = frames[0].q
    qdot0 = frames[0].qdot
    max_q_error = 0.0
    max_qdot_error = 0.0
    for frame in frames:
        t = frame.step * DT
        q_ref = q0 + qdot0 * t
        max_q_error = max(max_q_error, abs(frame.q - q_ref))
        max_qdot_error = max(max_qdot_error, abs(frame.qdot - qdot0))

    errors = {
        "direction": max_direction_error(frames),
        "v_transverse": max_transverse_velocity(frames),
        "q_linear": max_q_error,
        "qdot_constant": max_qdot_error,
    }
    assert_close(f"{case} direction error", errors["direction"], 1.0e-14)
    assert_close(f"{case} transverse velocity", errors["v_transverse"], 1.0e-14)
    assert_close(f"{case} q linear error", errors["q_linear"], 5.0e-13)
    assert_close(f"{case} qdot constant error", errors["qdot_constant"], 5.0e-13)
    return errors


def harmonic_reference(q0: float, qdot0: float, nsteps: int) -> list[tuple[float, float]]:
    return vv_reference(q0, qdot0, nsteps, lambda q: -K_HARM * (q - Q_EQ) / SPIN_MASS)


def vv_reference(q0: float, qdot0: float, nsteps: int, acceleration) -> list[tuple[float, float]]:
    q = q0
    qdot = qdot0
    out = [(q, qdot)]
    for _ in range(nsteps):
        accel = acceleration(q)
        qdot_half = qdot + 0.5 * DT * accel
        q_next = q + DT * qdot_half
        accel_next = acceleration(q_next)
        qdot_next = qdot_half + 0.5 * DT * accel_next
        q, qdot = q_next, qdot_next
        out.append((q, qdot))
    return out


def check_harmonic(frames: list[Frame]) -> dict[str, float]:
    refs = harmonic_reference(frames[0].q, frames[0].qdot, frames[-1].step)
    max_q_error = 0.0
    max_qdot_error = 0.0
    max_energy_drift = 0.0

    def energy(q: float, qdot: float) -> float:
        return 0.5 * SPIN_MASS * qdot * qdot + 0.5 * K_HARM * (q - Q_EQ) ** 2

    e0 = energy(frames[0].q, frames[0].qdot)
    for frame in frames:
        q_ref, qdot_ref = refs[frame.step]
        max_q_error = max(max_q_error, abs(frame.q - q_ref))
        max_qdot_error = max(max_qdot_error, abs(frame.qdot - qdot_ref))
        max_energy_drift = max(max_energy_drift, abs(energy(frame.q, frame.qdot) - e0))

    errors = {
        "direction": max_direction_error(frames),
        "v_transverse": max_transverse_velocity(frames),
        "q_vv": max_q_error,
        "qdot_vv": max_qdot_error,
        "energy_drift": max_energy_drift,
    }
    assert_close("harmonic direction error", errors["direction"], 1.0e-14)
    assert_close("harmonic transverse velocity", errors["v_transverse"], 1.0e-14)
    assert_close("harmonic q VV error", errors["q_vv"], 5.0e-12)
    assert_close("harmonic qdot VV error", errors["qdot_vv"], 5.0e-12)
    assert_close("harmonic energy drift", errors["energy_drift"], 5.0e-7)
    return errors


def complex_force(q: float, temp: float) -> float:
    params = temp_potential_params(temp)
    qreg = math.sqrt(q * q + LJ_SEPS * LJ_SEPS)

    force = -params["k_harm"] * (q - params["q0"])

    qreg_poly = math.sqrt(q * q + POLY_SEPS * POLY_SEPS)
    poly_mid = 0.5 * (POLY_SMIN + POLY_SMAX)
    poly_radius = 0.5 * (POLY_SMAX - POLY_SMIN)
    x = (qreg_poly - poly_mid) / poly_radius
    two_p = 2.0 * POLY_EXP
    duds_poly = params["eps_poly"] * two_p * (x ** (two_p - 1.0)) / poly_radius
    force += -duds_poly * q / qreg_poly

    low = LJ_NEXP * params["eps_low"] * (LJ_SMIN ** LJ_NEXP) / (qreg ** (LJ_NEXP + 2.0))
    high = LJ_MEXP * params["eps_high"] * (qreg ** (LJ_MEXP - 2.0)) / (LJ_SMAX ** LJ_MEXP)
    force += (low - high) * q
    return force


def modulus_core_force(q: float, temp: float, params: dict[str, float]) -> float:
    qreg_poly = math.sqrt(q * q + POLY_SEPS * POLY_SEPS)
    poly_mid = 0.5 * (POLY_SMIN + POLY_SMAX)
    poly_radius = 0.5 * (POLY_SMAX - POLY_SMIN)
    x = (qreg_poly - poly_mid) / poly_radius
    two_p = 2.0 * POLY_EXP
    duds_poly = params["eps_poly"] * two_p * (x ** (two_p - 1.0)) / poly_radius
    force = -duds_poly * q / qreg_poly

    qreg = math.sqrt(q * q + LJ_SEPS * LJ_SEPS)
    low = LJ_NEXP * params["eps_low"] * (LJ_SMIN ** LJ_NEXP) / (qreg ** (LJ_NEXP + 2.0))
    high = LJ_MEXP * params["eps_high"] * (qreg ** (LJ_MEXP - 2.0)) / (LJ_SMAX ** LJ_MEXP)
    force += (low - high) * q
    return force


def modulus_core_energy(q: float, params: dict[str, float]) -> float:
    qreg_poly = math.sqrt(q * q + POLY_SEPS * POLY_SEPS)
    poly_mid = 0.5 * (POLY_SMIN + POLY_SMAX)
    poly_radius = 0.5 * (POLY_SMAX - POLY_SMIN)
    x = (qreg_poly - poly_mid) / poly_radius
    u_poly = params["eps_poly"] * (x ** (2.0 * POLY_EXP))

    qreg = math.sqrt(q * q + LJ_SEPS * LJ_SEPS)
    u_low = params["eps_low"] * (LJ_SMIN ** LJ_NEXP) / (qreg ** LJ_NEXP)
    u_high = params["eps_high"] * (qreg ** LJ_MEXP) / (LJ_SMAX ** LJ_MEXP)
    return u_poly + u_low + u_high


def full_vector_force_components_on_constraint(q: float, temp: float) -> tuple[float, float, float]:
    """Full unconstrained force at S=(0,0,q), before nh/constrain projection."""
    params = full_vector_params(temp)
    fx = params["k_vec"] * params["s0x"]
    fy = params["k_vec"] * params["s0y"]
    fz = -params["k_vec"] * (q - params["s0z"])
    fz += -params["k_mod"] * (q - params["q_mod"])
    fz += modulus_core_force(q, temp, params)
    return fx, fy, fz


def full_vector_harmonic_force_components_on_constraint(q: float, temp: float) -> tuple[float, float, float]:
    params = full_vector_params(temp)
    fx = params["k_vec"] * params["s0x"]
    fy = params["k_vec"] * params["s0y"]
    fz = -params["k_vec"] * (q - params["s0z"])
    fz += -params["k_mod"] * (q - params["q_mod"])
    return fx, fy, fz


def full_vector_energy_on_constraint(q: float, qdot: float, temp: float) -> float:
    params = full_vector_params(temp)
    dx = -params["s0x"]
    dy = -params["s0y"]
    dz = q - params["s0z"]
    u_vec = 0.5 * params["k_vec"] * (dx * dx + dy * dy + dz * dz)
    u_mod = 0.5 * params["k_mod"] * (q - params["q_mod"]) ** 2
    return 0.5 * SPIN_MASS * qdot * qdot + u_vec + u_mod + modulus_core_energy(q, params)


def full_vector_harmonic_energy_on_constraint(q: float, qdot: float, temp: float) -> float:
    params = full_vector_params(temp)
    dx = -params["s0x"]
    dy = -params["s0y"]
    dz = q - params["s0z"]
    u_vec = 0.5 * params["k_vec"] * (dx * dx + dy * dy + dz * dz)
    u_mod = 0.5 * params["k_mod"] * (q - params["q_mod"]) ** 2
    return 0.5 * SPIN_MASS * qdot * qdot + u_vec + u_mod


def full_vector_harmonic_closed_form(q0: float, qdot0: float, temp: float, nsteps: int) -> list[tuple[float, float]]:
    params = full_vector_params(temp)
    k_eff = params["k_vec"] + params["k_mod"]
    q_eq = (params["k_vec"] * params["s0z"] + params["k_mod"] * params["q_mod"]) / k_eff
    omega = math.sqrt(k_eff / SPIN_MASS)
    amplitude = q0 - q_eq
    rows = []
    for step in range(nsteps + 1):
        t = step * DT
        coswt = math.cos(omega * t)
        sinwt = math.sin(omega * t)
        q = q_eq + amplitude * coswt + (qdot0 / omega) * sinwt
        qdot = -amplitude * omega * sinwt + qdot0 * coswt
        rows.append((q, qdot))
    return rows


def complex_energy(q: float, qdot: float, temp: float) -> float:
    params = temp_potential_params(temp)
    qreg = math.sqrt(q * q + LJ_SEPS * LJ_SEPS)
    qreg_poly = math.sqrt(q * q + POLY_SEPS * POLY_SEPS)

    u_harm = 0.5 * params["k_harm"] * (q - params["q0"]) ** 2

    poly_mid = 0.5 * (POLY_SMIN + POLY_SMAX)
    poly_radius = 0.5 * (POLY_SMAX - POLY_SMIN)
    x = (qreg_poly - poly_mid) / poly_radius
    u_poly = params["eps_poly"] * (x ** (2.0 * POLY_EXP))

    u_low = params["eps_low"] * (LJ_SMIN ** LJ_NEXP) / (qreg ** LJ_NEXP)
    u_high = params["eps_high"] * (qreg ** LJ_MEXP) / (LJ_SMAX ** LJ_MEXP)
    return 0.5 * SPIN_MASS * qdot * qdot + u_harm + u_poly + u_low + u_high


def check_complex_temperature(temp: float, frames: list[Frame]) -> dict[str, float]:
    refs = vv_reference(
        frames[0].q,
        frames[0].qdot,
        frames[-1].step,
        lambda q: complex_force(q, temp) / SPIN_MASS,
    )
    max_q_error = 0.0
    max_qdot_error = 0.0
    max_energy_drift = 0.0
    e0 = complex_energy(frames[0].q, frames[0].qdot, temp)

    for frame in frames:
        q_ref, qdot_ref = refs[frame.step]
        max_q_error = max(max_q_error, abs(frame.q - q_ref))
        max_qdot_error = max(max_qdot_error, abs(frame.qdot - qdot_ref))
        max_energy_drift = max(max_energy_drift, abs(complex_energy(frame.q, frame.qdot, temp) - e0))

    errors = {
        "direction": max_direction_error(frames),
        "v_transverse": max_transverse_velocity(frames),
        "q_vv": max_q_error,
        "qdot_vv": max_qdot_error,
        "energy_drift": max_energy_drift,
    }
    assert_close(f"complex T={temp:g} direction error", errors["direction"], 1.0e-14)
    assert_close(f"complex T={temp:g} transverse velocity", errors["v_transverse"], 1.0e-14)
    assert_close(f"complex T={temp:g} q VV error", errors["q_vv"], 5.0e-12)
    assert_close(f"complex T={temp:g} qdot VV error", errors["qdot_vv"], 5.0e-12)
    assert_close(f"complex T={temp:g} energy drift", errors["energy_drift"], 2.0e-6)
    return errors


def check_full_vector_harmonic_temperature(temp: float, frames: list[Frame], results_dir: Path | None) -> dict[str, float]:
    refs = full_vector_harmonic_closed_form(frames[0].q, frames[0].qdot, temp, frames[-1].step)
    max_q_error = 0.0
    max_qdot_error = 0.0
    max_energy_drift = 0.0
    max_force_perp = 0.0
    e0 = full_vector_harmonic_energy_on_constraint(frames[0].q, frames[0].qdot, temp)
    rows = []

    for frame in frames:
        q_ref, qdot_ref = refs[frame.step]
        fx, fy, fz = full_vector_harmonic_force_components_on_constraint(frame.q, temp)
        fperp = math.sqrt(fx * fx + fy * fy)
        max_force_perp = max(max_force_perp, fperp)
        q_error = frame.q - q_ref
        qdot_error = frame.qdot - qdot_ref
        max_q_error = max(max_q_error, abs(q_error))
        max_qdot_error = max(max_qdot_error, abs(qdot_error))
        max_energy_drift = max(
            max_energy_drift,
            abs(full_vector_harmonic_energy_on_constraint(frame.q, frame.qdot, temp) - e0),
        )
        rows.append(
            {
                "step": frame.step,
                "time": frame.step * DT,
                "id": frame.atom_id,
                "type": frame.atom_type,
                "x": frame.x,
                "y": frame.y,
                "z": frame.z,
                "q_sim": frame.q,
                "q_ref": q_ref,
                "q_error": q_error,
                "qdot_sim": frame.qdot,
                "qdot_ref": qdot_ref,
                "qdot_error": qdot_error,
                "spx": frame.spx,
                "spy": frame.spy,
                "spz": frame.spz,
                "vsx": frame.vsx,
                "vsy": frame.vsy,
                "vsz": frame.vsz,
                "full_fx": fx,
                "full_fy": fy,
                "full_fz": fz,
                "full_fperp": fperp,
            }
        )

    errors = {
        "direction": max_direction_error(frames),
        "v_transverse": max_transverse_velocity(frames),
        "q_analytic": max_q_error,
        "qdot_analytic": max_qdot_error,
        "energy_drift": max_energy_drift,
        "unprojected_fperp": max_force_perp,
    }
    assert_close(f"full-vector harmonic T={temp:g} direction error", errors["direction"], 1.0e-14)
    assert_close(f"full-vector harmonic T={temp:g} transverse velocity", errors["v_transverse"], 1.0e-14)
    assert_close(f"full-vector harmonic T={temp:g} q analytic error", errors["q_analytic"], 2.0e-6)
    assert_close(f"full-vector harmonic T={temp:g} qdot analytic error", errors["qdot_analytic"], 2.0e-5)
    assert_close(f"full-vector harmonic T={temp:g} energy drift", errors["energy_drift"], 2.0e-6)
    if errors["unprojected_fperp"] < 0.50:
        raise AssertionError(
            f"full-vector harmonic T={temp:g}: transverse force is too small to test direction projection"
        )

    if results_dir is not None:
        safe_temp = f"{temp:g}".replace(".", "p")
        csv_path = results_dir / f"full_vector_harmonic_T{safe_temp}.csv"
        write_csv(csv_path, rows)
    return errors


def check_full_vector_temperature(temp: float, frames: list[Frame], results_dir: Path | None) -> dict[str, float]:
    refs = vv_reference(
        frames[0].q,
        frames[0].qdot,
        frames[-1].step,
        lambda q: full_vector_force_components_on_constraint(q, temp)[2] / SPIN_MASS,
    )

    max_q_error = 0.0
    max_qdot_error = 0.0
    max_energy_drift = 0.0
    max_force_perp = 0.0
    e0 = full_vector_energy_on_constraint(frames[0].q, frames[0].qdot, temp)
    rows = []

    for frame in frames:
        q_ref, qdot_ref = refs[frame.step]
        fx, fy, fz = full_vector_force_components_on_constraint(frame.q, temp)
        fperp = math.sqrt(fx * fx + fy * fy)
        max_force_perp = max(max_force_perp, fperp)
        q_error = frame.q - q_ref
        qdot_error = frame.qdot - qdot_ref
        max_q_error = max(max_q_error, abs(q_error))
        max_qdot_error = max(max_qdot_error, abs(qdot_error))
        max_energy_drift = max(max_energy_drift, abs(full_vector_energy_on_constraint(frame.q, frame.qdot, temp) - e0))
        rows.append(
            {
                "step": frame.step,
                "time": frame.step * DT,
                "id": frame.atom_id,
                "type": frame.atom_type,
                "x": frame.x,
                "y": frame.y,
                "z": frame.z,
                "q_sim": frame.q,
                "q_ref": q_ref,
                "q_error": q_error,
                "qdot_sim": frame.qdot,
                "qdot_ref": qdot_ref,
                "qdot_error": qdot_error,
                "spx": frame.spx,
                "spy": frame.spy,
                "spz": frame.spz,
                "vsx": frame.vsx,
                "vsy": frame.vsy,
                "vsz": frame.vsz,
                "full_fx": fx,
                "full_fy": fy,
                "full_fz": fz,
                "full_fperp": fperp,
            }
        )

    errors = {
        "direction": max_direction_error(frames),
        "v_transverse": max_transverse_velocity(frames),
        "q_vv": max_q_error,
        "qdot_vv": max_qdot_error,
        "energy_drift": max_energy_drift,
        "unprojected_fperp": max_force_perp,
    }
    assert_close(f"full-vector T={temp:g} direction error", errors["direction"], 1.0e-14)
    assert_close(f"full-vector T={temp:g} transverse velocity", errors["v_transverse"], 1.0e-14)
    assert_close(f"full-vector T={temp:g} q VV error", errors["q_vv"], 5.0e-12)
    assert_close(f"full-vector T={temp:g} qdot VV error", errors["qdot_vv"], 5.0e-12)
    assert_close(f"full-vector T={temp:g} energy drift", errors["energy_drift"], 2.0e-6)
    if errors["unprojected_fperp"] < 0.50:
        raise AssertionError(
            f"full-vector T={temp:g}: transverse force is too small to test direction projection"
        )

    if results_dir is not None:
        safe_temp = f"{temp:g}".replace(".", "p")
        csv_path = results_dir / f"full_vector_T{safe_temp}.csv"
        write_csv(csv_path, rows)
    return errors


def write_csv(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with path.open("w", newline="") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def load_csv(path: Path) -> list[dict[str, float]]:
    with path.open() as fp:
        return [{key: float(value) for key, value in row.items()} for row in csv.DictReader(fp)]


def write_sample_comparison(results_dir: Path, prefix: str, output_name: str) -> Path:
    sample_steps = {0, 1, 10, 50, 100, 150, 200}
    rows = []
    for temp in FULL_TEMP_GRID:
        safe_temp = f"{temp:g}".replace(".", "p")
        for row in load_csv(results_dir / f"{prefix}_T{safe_temp}.csv"):
            if int(row["step"]) in sample_steps:
                rows.append(
                    {
                        "temperature": temp,
                        "step": int(row["step"]),
                        "time": row["time"],
                        "q_sim": row["q_sim"],
                        "q_ref": row["q_ref"],
                        "q_error": row["q_error"],
                        "qdot_sim": row["qdot_sim"],
                        "qdot_ref": row["qdot_ref"],
                        "qdot_error": row["qdot_error"],
                        "spx": row["spx"],
                        "spy": row["spy"],
                        "spz": row["spz"],
                        "vsx": row["vsx"],
                        "vsy": row["vsy"],
                        "vsz": row["vsz"],
                        "unprojected_fperp": row["full_fperp"],
                    }
                )
    output = results_dir / output_name
    write_csv(output, rows)
    return output


def plot_full_vector_results(results_dir: Path, plot_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    plot_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []

    def read_family(prefix: str) -> dict[float, list[dict[str, float]]]:
        data = {}
        for temp in FULL_TEMP_GRID:
            safe_temp = f"{temp:g}".replace(".", "p")
            data[temp] = load_csv(results_dir / f"{prefix}_T{safe_temp}.csv")
        return data

    def make_summary(data: dict[float, list[dict[str, float]]], filename: str, title: str) -> Path:
        fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)
        ax_q, ax_qerr, ax_dir, ax_force = axes.flat

        for temp, rows in data.items():
            t = [row["time"] for row in rows]
            q = [row["q_sim"] for row in rows]
            q_ref = [row["q_ref"] for row in rows]
            qerr = [abs(row["q_error"]) for row in rows]
            derr = [math.sqrt(row["spx"] ** 2 + row["spy"] ** 2 + (row["spz"] - 1.0) ** 2) for row in rows]
            fperp = [row["full_fperp"] for row in rows]

            sim_line = ax_q.plot(t, q, linewidth=1.8, label=f"sim T={temp:g}")[0]
            ax_q.plot(t, q_ref, "--", linewidth=1.2, color=sim_line.get_color(), label=f"ref T={temp:g}")
            ax_qerr.semilogy(t, [max(v, 1.0e-18) for v in qerr], linewidth=1.6, label=f"T={temp:g}")
            ax_dir.semilogy(t, [max(v, 1.0e-18) for v in derr], linewidth=1.6, label=f"T={temp:g}")
            ax_force.plot(t, fperp, linewidth=1.6, label=f"T={temp:g}")

        ax_q.set_title("Constrained modulus: simulation vs reference")
        ax_q.set_xlabel("time")
        ax_q.set_ylabel("q")
        ax_q.legend(fontsize=8)

        ax_qerr.set_title("|q_sim - q_ref|")
        ax_qerr.set_xlabel("time")
        ax_qerr.set_ylabel("absolute error")
        ax_qerr.legend(fontsize=8)

        ax_dir.set_title("Direction constraint error")
        ax_dir.set_xlabel("time")
        ax_dir.set_ylabel("sqrt(spx^2 + spy^2 + (spz-1)^2)")
        ax_dir.legend(fontsize=8)

        ax_force.set_title("Unprojected transverse force in full 3D potential")
        ax_force.set_xlabel("time")
        ax_force.set_ylabel("sqrt(Fx^2 + Fy^2)")
        ax_force.legend(fontsize=8)

        for ax in axes.flat:
            ax.grid(True, alpha=0.25)

        fig.suptitle(title)
        path = plot_dir / filename
        fig.savefig(path, dpi=180)
        plt.close(fig)
        return path

    harmonic_data = read_family("full_vector_harmonic")
    constrained_data = read_family("full_vector")
    paths.append(make_summary(harmonic_data, "full_vector_harmonic_analytic_summary.png",
                              "Full-vector harmonic potential: LAMMPS vs closed-form analytic solution"))
    paths.append(make_summary(constrained_data, "full_vector_constrained_summary.png",
                              "Full-vector composite potential: LAMMPS vs analytic-force VV reference"))

    fig, axes = plt.subplots(len(FULL_TEMP_GRID), 1, figsize=(11.0, 2.4 * len(FULL_TEMP_GRID)), sharex=True, constrained_layout=True)
    if len(FULL_TEMP_GRID) == 1:
        axes = [axes]
    for ax, temp in zip(axes, FULL_TEMP_GRID):
        rows = constrained_data[temp]
        t = [row["time"] for row in rows]
        ax.plot(t, [row["spx"] for row in rows], label="spx", linewidth=1.4)
        ax.plot(t, [row["spy"] for row in rows], label="spy", linewidth=1.4)
        ax.plot(t, [row["spz"] for row in rows], label="spz", linewidth=1.4)
        ax.set_ylabel(f"T={temp:g}")
        ax.grid(True, alpha=0.25)
        ax.legend(fontsize=8, loc="center right")
    axes[-1].set_xlabel("time")
    fig.suptitle("Spin direction components under full-vector off-axis potential")
    direction = plot_dir / "full_vector_direction_components.png"
    fig.savefig(direction, dpi=180)
    plt.close(fig)
    paths.append(direction)

    return paths


def print_errors(case: str, errors: dict[str, float]) -> None:
    joined = ", ".join(f"{key}={value:.3e}" for key, value in errors.items())
    print(f"PASS {case}: {joined}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lmp", default="../../src/lmp_serial", help="LAMMPS executable")
    parser.add_argument("--keep", action="store_true", help="Keep temporary run directory")
    parser.add_argument("--results-dir", default="results", help="Directory for CSV summaries")
    parser.add_argument("--plot-dir", default="plots", help="Directory for PNG plots")
    parser.add_argument("--dump-dir", default="dumps", help="Directory for copied LAMMPS inputs and dumps")
    parser.add_argument("--no-plots", action="store_true", help="Do not generate PNG plots")
    parser.add_argument("--no-copy-dumps", action="store_true", help="Do not save generated LAMMPS dumps")
    args = parser.parse_args()

    lmp = Path(args.lmp).expanduser()
    if not lmp.is_absolute():
        lmp = (Path.cwd() / lmp).resolve()
    if not lmp.exists():
        print(f"LAMMPS executable not found: {lmp}", file=sys.stderr)
        return 2

    results_dir = Path(args.results_dir).expanduser()
    plot_dir = Path(args.plot_dir).expanduser()
    if not results_dir.is_absolute():
        results_dir = (Path.cwd() / results_dir).resolve()
    if not plot_dir.is_absolute():
        plot_dir = (Path.cwd() / plot_dir).resolve()
    dump_dir = Path(args.dump_dir).expanduser()
    if not dump_dir.is_absolute():
        dump_dir = (Path.cwd() / dump_dir).resolve()
    if args.no_copy_dumps:
        dump_dir = None
    results_dir.mkdir(parents=True, exist_ok=True)
    if dump_dir is not None:
        if dump_dir.exists():
            shutil.rmtree(dump_dir)
        dump_dir.mkdir(parents=True, exist_ok=True)

    tmp = Path(tempfile.mkdtemp(prefix="nh_constrain_toy_", dir=Path.cwd()))
    try:
        free = run_lammps(lmp, tmp, "free", dump_dir=dump_dir)
        print_errors("free", check_free_like("free", free))

        transverse = run_lammps(lmp, tmp, "transverse", dump_dir=dump_dir)
        print_errors("transverse_projection", check_free_like("transverse", transverse))

        harmonic = run_lammps(lmp, tmp, "harmonic", dump_dir=dump_dir)
        print_errors("harmonic_scalar_vv", check_harmonic(harmonic))

        for temp in TEMP_GRID:
            complex_frames = run_lammps(lmp, tmp, "complex", temp, dump_dir=dump_dir)
            print_errors(f"complex_harmonic_T={temp:g}", check_complex_temperature(temp, complex_frames))

        harmonic_summary_rows = []
        for temp in FULL_TEMP_GRID:
            frames = run_lammps(lmp, tmp, "full_vector_harmonic", temp, dump_dir=dump_dir)
            errors = check_full_vector_harmonic_temperature(temp, frames, results_dir)
            print_errors(f"full_vector_harmonic_analytic_T={temp:g}", errors)
            harmonic_summary_rows.append({"temperature": temp, **errors})

        full_summary_rows = []
        for temp in FULL_TEMP_GRID:
            frames = run_lammps(lmp, tmp, "full_vector_constrained", temp, dump_dir=dump_dir)
            errors = check_full_vector_temperature(temp, frames, results_dir)
            print_errors(f"full_vector_constrained_T={temp:g}", errors)
            full_summary_rows.append({"temperature": temp, **errors})

        write_csv(results_dir / "full_vector_harmonic_summary.csv", harmonic_summary_rows)
        write_csv(results_dir / "full_vector_summary.csv", full_summary_rows)
        harmonic_samples = write_sample_comparison(
            results_dir, "full_vector_harmonic", "full_vector_harmonic_sim_vs_analytic_samples.csv"
        )
        full_samples = write_sample_comparison(
            results_dir, "full_vector", "full_vector_composite_sim_vs_reference_samples.csv"
        )
        print(f"Wrote CSV results to {results_dir}")
        print(f"Wrote sampled sim/reference comparison {harmonic_samples}")
        print(f"Wrote sampled sim/reference comparison {full_samples}")
        if dump_dir is not None:
            print(f"Copied LAMMPS inputs and dumps to {dump_dir}")
        if not args.no_plots:
            plot_paths = plot_full_vector_results(results_dir, plot_dir)
            for path in plot_paths:
                print(f"Wrote plot {path}")

        if args.keep:
            print(f"Temporary outputs: {tmp}")
        else:
            shutil.rmtree(tmp)
            print("Temporary outputs removed; rerun with --keep to inspect generated inputs and dumps.")
        return 0
    except Exception as exc:
        print(f"FAIL: {exc}", file=sys.stderr)
        print(f"Temporary outputs kept for debugging: {tmp}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
