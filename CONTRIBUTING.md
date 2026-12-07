# Contributing Notes

This repository is a local research/development working copy of LAMMPS.  Keep
changes focused and preserve upstream LAMMPS style unless a local modification
requires otherwise.

## Recommended Workflow

1. Build with the SPIN package enabled.
2. Run the smallest relevant LAMMPS example or unit test.
3. For constrained spin dynamics changes, run:

```bash
cd examples/nh_constrain_toy
python validate_nh_constrain.py --lmp ../../src/lmp_serial
```

4. Do not commit generated logs, dumps, plots, object files, libraries, or
   executables.

## Code Style

- Follow the surrounding LAMMPS C++ style in each file.
- Keep new validation data reproducible from scripts when practical.
- Document new commands or fixes in the corresponding `doc/src/*.rst` file.

## License

Contributions to this tree must be compatible with the GPL-2.0 license used by
LAMMPS.
