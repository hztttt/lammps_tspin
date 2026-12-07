# Build Notes

This tree supports the standard LAMMPS build systems.  Prefer an out-of-tree
CMake build for routine development.

## CMake Build

```bash
cmake -S cmake -B build -D CMAKE_BUILD_TYPE=Release -D BUILD_MPI=on -D PKG_SPIN=on
cmake --build build -j
```

The resulting executable is usually written below `build/`.

For a serial build:

```bash
cmake -S cmake -B build-serial -D CMAKE_BUILD_TYPE=Release -D BUILD_MPI=off -D PKG_SPIN=on
cmake --build build-serial -j
```

## Classic Make Build

From the source directory:

```bash
cd src
make yes-spin
make serial
```

For MPI builds, use the machine file that matches the local compiler and MPI
installation, for example:

```bash
cd src
make yes-spin
make mpi
```

## Cleaning Generated Files

The repository ignores local binaries, archives, object directories, logs, and
validation outputs.  To clean classic make outputs:

```bash
cd src
make clean-all
```

For CMake builds, remove the out-of-tree build directory:

```bash
rm -rf build build-serial
```
