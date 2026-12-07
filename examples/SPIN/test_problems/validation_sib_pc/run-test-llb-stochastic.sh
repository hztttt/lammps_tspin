#!/bin/bash

set -euo pipefail

cxx="${CXX:-c++}"
root="$(cd "$(dirname "$0")/../../../.." && pwd)"

"$cxx" -std=c++11 -O2 -I"$root/src" \
  "$root/examples/SPIN/test_problems/validation_sib_pc/toy_llb_stochastic_validation.cpp" \
  "$root/src/spin_llb_integrator.cpp" \
  "$root/src/spin_llg_integrator.cpp" \
  -o "$root/examples/SPIN/test_problems/validation_sib_pc/toy_llb_stochastic_validation"

"$root/examples/SPIN/test_problems/validation_sib_pc/toy_llb_stochastic_validation"
