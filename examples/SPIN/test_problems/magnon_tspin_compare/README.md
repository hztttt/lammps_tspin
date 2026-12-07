# TSPIN magnon spectrum benchmark

This directory contains a controlled benchmark for checking whether TSPIN
dynamics gives physical magnon spectra.

The benchmark intentionally starts with a toy Hamiltonian instead of a real
material potential:

```text
P1: frozen simple-cubic ferromagnet
    H = -J sum_<ij> n_i . n_j - B0 sum_i n_i^z

P2: P1 plus a spin-modulus spring
    U_L = 1/2 kappa (|S| - S0)^2
```

The ground truth is not LLB.  The reference is:

1. LSWT at low temperature and small amplitude, using the same `spin/exchange`
   coefficient convention as `pair_spin_exchange.cpp`.
2. Deterministic atomistic `fix llg/spin` for the same Hamiltonian.

LLB, TSPIN-NVE, TSPIN-NH, and TSPIN-Langevin are compared against those
references.

Implementation note: P1 is a fixed-length spin model, while the local TSPIN
implementation evolves the full `S` vector and its velocity.  The generated P1
inputs therefore add a default modulus pin
`fix spring/spin/mod --p1-pin-kappa 1000`.  Because `spin/exchange` provides an
LL effective field, its uniform parallel component is harmless for LLG but acts
as a radial force in TSPIN.  By default the script shifts the spring target to
cancel that uniform parallel field at `|S| = --spring-s0`.  This keeps the P1
test focused on transverse magnon dynamics.  Set `--p1-pin-kappa 0` to disable
the pin or `--no-balance-parallel-field` to disable the target shift.

## Quick start

Generate tiny inputs only:

```bash
./run_magnon_benchmark.py generate --preset quick --workdir /private/tmp/tspin_magnon_quick --force
```

Run the tiny sanity case and analyze it:

```bash
./run_magnon_benchmark.py run \
  --preset quick \
  --workdir /private/tmp/tspin_magnon_quick \
  --lmp ../../../../src/lmp_serial \
  --analyze \
  --force
```

Run the scientific smoke case from the plan:

```bash
./run_magnon_benchmark.py run \
  --preset smoke \
  --workdir /private/tmp/tspin_magnon_smoke \
  --lmp ../../../../src/lmp_serial \
  --analyze \
  --force
```

Generate the full production matrix:

```bash
./run_magnon_benchmark.py generate \
  --preset production \
  --model both \
  --workdir /private/tmp/tspin_magnon_production \
  --force
```

Then run those job directories on the target machine and analyze afterwards:

```bash
./run_magnon_benchmark.py analyze \
  --preset production \
  --model both \
  --workdir /private/tmp/tspin_magnon_production
```

## Presets

- `quick`: `4^3`, short trajectory, intended only to validate input generation
  and post-processing.
- `smoke`: `16^3`, one TSPIN mass and one thermostat period, intended as the
  first meaningful check.
- `production`: `32^3`, `m_s = 1e-4,1e-3,1e-2,1e-1` and
  `tau = 0.01,0.1,1.0 ps`.

All presets use a Gamma-X q path.  The first six nonzero q points are used for
the small-q exponent fit by default.

The default spin thermostat temperature is `1e-6 K`; the deterministic initial
transverse canting is the intended excitation source.  Increase `--spin-temp-k`
only when deliberately testing thermal linewidths.

## Methods

The generated matrix uses these method names:

- `llg`: first-order deterministic `fix llg/spin`; numerical ground truth.
- `llb`: deterministic `fix llb/spin`; comparator, not ground truth.
- `tspin_nve`: inertia-only TSPIN diagnostic.
- `tspin_nh`: TSPIN with Nose-Hoover spin thermostat.
- `tspin_langevin`: TSPIN with Langevin spin thermostat.

You can restrict a run:

```bash
./run_magnon_benchmark.py run --preset smoke --methods llg,tspin_nve --masses 1e-2
```

## Outputs

Each job directory contains:

- `in.magnon`: generated LAMMPS input.
- `dump.spin`: custom dump with `id type x y z spx spy spz sp vsx vsy vsz`.
- `analysis/spectrum_transverse.npz`: folded `S^{+-}(q, omega)` power.
- `analysis/spectrum_longitudinal.npz`: folded longitudinal power.
- `analysis/peaks.csv`: top transverse peak candidates for every q.
- `analysis/static_and_fit.json`: static gate metrics and small-q exponent.
  If a job produces non-finite spin data, this file is still written with
  `"status": "invalid"` and the job is excluded from peak fitting.

The workdir `summary/` contains:

- `lswt_dispersion.csv`: analytic reference.
- `peak_overlay.csv`: all job peaks combined.
- `static_and_fit_summary.csv`: all static gates and exponent fits.
- `decision_metrics.md`: compact decision table.
- `omega_overlay.png`: LSWT plus primary peak positions.
- `heatmap_*.png`: transverse spectral heatmaps for the first jobs.

## Decision criteria

For P1, the physical ferromagnetic low-q branch must satisfy:

```text
omega(q) - omega(0) ~ q^2
```

Evidence for TSPIN dynamic pollution:

- non-finite spin data or rapid modulus blow-up under settings where LLG is
  stable;
- fitted exponent drifts toward `p = 1`;
- peak positions drift systematically with `m_s`;
- NH or Langevin peak positions/linewidths drift with `tau`;
- extra branches appear in TSPIN and are absent from LSWT/LLG.

P2 is used to inspect longitudinal spectra.  A branch that moves like
`sqrt(kappa / m_s)` is a TSPIN inertia mode, not a physical magnon branch.
