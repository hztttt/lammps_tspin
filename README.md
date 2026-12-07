# LAMMPS 23Jun2022 Langevin/SPIN Working Copy

This repository contains a local working copy of LAMMPS based on the
23 Jun 2022 release (`LAMMPS_UPDATE "Update 1"`).  The tree includes the
standard LAMMPS source distribution plus local work around Langevin and spin
dynamics, including constrained spin validation utilities.

The original upstream README is kept as [`README`](README).  LAMMPS is the
Large-scale Atomic/Molecular Massively Parallel Simulator from Sandia National
Laboratories and is distributed under the GNU General Public License version 2.

## Repository Contents

- `src/`: LAMMPS source tree, including SPIN and Langevin-related styles.
- `examples/`: upstream examples plus local constrained-spin validation cases.
- `examples/nh_constrain_toy/`: deterministic validation harness for
  `fix nh/constrain`.
- `cmake/` and `src/MAKE/`: CMake and classic make build infrastructure.
- `python/`: Python package and examples for the LAMMPS library interface.
- `doc/`: LAMMPS documentation sources.
- `potentials/`: interatomic potential files distributed with LAMMPS.

## Local Focus

This working copy is intended for development and validation of spin and
thermostat behavior.  Files of interest include:

- `src/fix_langevin_spin.cpp` and `src/fix_langevin_spin.h`
- `src/fix_nh_constrain.cpp` and `src/fix_nh_constrain.h`
- `src/fix_spin_spring_modulus.cpp` and `src/fix_spin_spring_modulus.h`
- `src/fix_spin_poly_core.cpp` and `src/fix_spin_poly_core.h`
- `src/fix_spin_lj_core.cpp` and `src/fix_spin_lj_core.h`
- `examples/nh_constrain_toy/validate_nh_constrain.py`
- `examples/nh_constrain_toy/sample_modulus_distribution.py`

## Build

See [`BUILD.md`](BUILD.md) for concise build commands.  The upstream build
manual remains the authoritative reference:

- https://docs.lammps.org/Build.html
- https://docs.lammps.org/Manual.html

## Validation

The constrained-spin toy validation can be run after building a LAMMPS binary:

```bash
cd examples/nh_constrain_toy
python validate_nh_constrain.py --lmp ../../src/lmp_serial
```

Long-time modulus distribution sampling is available with:

```bash
cd examples/nh_constrain_toy
python sample_modulus_distribution.py --lmp ../../src/lmp_serial
```

Generated dumps, plots, logs, object files, and binaries are intentionally
ignored by Git.

## License

LAMMPS is distributed under GPL-2.0.  See [`LICENSE`](LICENSE) and the original
[`README`](README) for upstream license and attribution details.
