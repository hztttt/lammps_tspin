# Toy validation for `fix nh/constrain`

This directory contains a deterministic validation harness for the constrained
spin dynamics implemented by `fix nh/constrain`.

The tests use one spin with fixed direction

```text
S = q n
```

and check only the scalar amplitude `q` and scalar velocity `qdot = v_s . n`.
The Nose-Hoover chain update is disabled with `tloop 0` so the test isolates the
constrained spin Velocity-Verlet part of the fix.

Run from this directory with the Anaconda Python environment:

```bash
/opt/anaconda3/bin/python validate_nh_constrain.py --lmp ../../src/lmp_serial
```

For long-time modulus distribution sampling:

```bash
/opt/anaconda3/bin/python sample_modulus_distribution.py --lmp ../../src/lmp_serial
```

The harness performs six checks:

1. **Free spin**: no spin force. `qdot` must stay constant, `q` must drift
   linearly, and all transverse components of direction and spin velocity must
   remain zero.
2. **Transverse force projection**: a constant force perpendicular to `n` is
   applied with `fix setforce/spin`. The constrained integrator must project it
   out, so the result should be identical to free spin motion.
3. **Longitudinal harmonic oscillator**: `fix spring/spin/mod` applies
   `U(q) = 1/2 k (q - q0)^2`. The dumped trajectory is compared against the
   scalar Velocity-Verlet recurrence with the same initial `q` and `qdot`.
4. **Temperature-dependent composite harmonic potential**: the harmonic spring
   is combined with polynomial and LJ-like spin-modulus cores. The potential is
   explicitly temperature dependent and is tested at `T = 0.5, 1.0, 2.0, 3.0`.
5. **Full-vector harmonic spin potential**: a three-dimensional harmonic target
   spin `S0(T)` is intentionally placed away from the constrained `z` direction.
   The constrained scalar dynamics has a closed-form analytic solution, which is
   compared directly against LAMMPS.
6. **Full-vector composite spin potential**: the same off-axis harmonic target is
   combined with a harmonic modulus term plus polynomial and LJ-like modulus
   cores. This keeps a strong transverse force while also making the longitudinal
   modulus potential nonlinear.

The composite test uses

```text
U(q;T) =
  1/2 k(T) [q - q0(T)]^2
  + eps_poly(T) [(sqrt(q^2 + eps^2) - qmid) / R]^4
  + eps_low(T) [qmin / sqrt(q^2 + eps^2)]^8
  + eps_high(T) [sqrt(q^2 + eps^2) / qmax]^8
```

with

```text
k(T)        = 1.20 + 0.80 T + 0.10 T^2
q0(T)       = 1.45 - 0.12 tanh[0.60 (T - 1)]
eps_poly(T) = 0.05 (1 + 0.30 T)
eps_low(T)  = 0.08 (1 + 0.20 T)
eps_high(T) = 0.06 (1 + 0.15 T^2)
```

In LAMMPS this is implemented as additive fixes:

```text
fix harm all spring/spin/mod ...
fix poly all spin/poly/core ...
fix lj   all spin/lj/core ...
```

The Python reference integrates the same scalar force with Velocity-Verlet and
compares every dumped step against LAMMPS.

The full-vector harmonic test uses

```text
U(S;T) =
  1/2 k_vec(T) |S - S0(T)|^2
  + 1/2 k_mod(T) [|S| - q_mod(T)]^2
```

where `S0(T)` has nonzero `x` and `y` components. Under the constraint
`S = q zhat`, the unprojected transverse force is

```text
F_perp(T) = k_vec(T) (S0x, S0y, 0)
```

which is deliberately nonzero. The constrained analytic scalar equation is

```text
m qddot = -[k_vec(T) + k_mod(T)] [q - q_eq(T)]
q_eq(T) = [k_vec(T) S0z(T) + k_mod(T) q_mod(T)] / [k_vec(T) + k_mod(T)]
```

so `q(t)` is compared against the closed-form harmonic solution, while
`spx`, `spy`, and transverse spin velocity must remain zero.

The script writes:

```text
dump/dump.*
dump/in.*
results/full_vector_harmonic_summary.csv
results/full_vector_summary.csv
results/full_vector_harmonic_sim_vs_analytic_samples.csv
results/full_vector_composite_sim_vs_reference_samples.csv
results/full_vector_harmonic_T*.csv
results/full_vector_T*.csv
plots/full_vector_harmonic_analytic_summary.png
plots/full_vector_constrained_summary.png
plots/full_vector_direction_components.png
```

The copied LAMMPS dump files include atom position, spin direction, spin
magnitude, spin velocity, and spin force:

```text
id type x y z spx spy spz sp vsx vsy vsz fmx fmy fmz
```

For the full-vector tests, the analytic unprojected `full_fx`, `full_fy`, and
`full_fperp` columns in the CSV files are intentionally nonzero. The dump force
columns can show the projected force after the integrator has applied the
constraint. The direct constraint check is that `spx`, `spy`, `vsx`, and `vsy`
remain zero while `spz` remains one.

Passing these tests does not prove the full thermodynamic ensemble is correct.
It validates the most local and error-prone parts of the implementation:
direction locking, force projection, scalar amplitude integration, and use of
one spin degree of freedom in the constrained dynamics path.

## Long-time `|S|` Distribution

`sample_modulus_distribution.py` runs 216 independent constrained spins at each
temperature.  The default run uses 50,000 burn-in steps plus 500,000 sampling
steps, sampled every 500 steps, with `tchain 10` and `tloop 10`.  The signed
amplitudes `q` are drawn from the analytic constrained Boltzmann distribution,
and the plotted observable is `|S| = |q|`.  This checks whether the
thermostatted constrained dynamics preserves the signed spin-axis distribution
over long runs.

For the full-vector harmonic potential under `S = q zhat`,

```text
U(q;T) = constant + 1/2 k_eff(T) [q - q_eq(T)]^2, -infinity < q < infinity
```

so the analytic constrained signed-amplitude distribution is Gaussian

```text
P(q;T) proportional to exp[-k_eff(T) (q - q_eq(T))^2 / (2 T)].
```

The signed-amplitude plot is drawn directly from the dumped `sp` column and
therefore crosses zero. The plotted modulus distribution is folded to the
positive half-axis:

```text
P(|q| = r;T) = N(r; q_eq, sqrt(T / k_eff)) + N(-r; q_eq, sqrt(T / k_eff)),
r >= 0.
```

The script writes:

```text
distribution_results/modulus_distribution_summary.csv
distribution_results/signed_amplitude_distribution_T*.csv
distribution_results/modulus_distribution_T*.csv
distribution_dumps/dump.modulus_distribution_T*
distribution_dumps/in.modulus_distribution_T*
plots/signed_amplitude_distribution_vs_analytic.png
plots/modulus_distribution_vs_analytic.png
```

The dump columns are the same full spin diagnostics:

```text
id type x y z spx spy spz sp vsx vsy vsz fmx fmy fmz
```
