/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Landau longitudinal spin-fluctuation well, for the dpti_spin
   constrained-Hamiltonian decomposition validation.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(spin/lsf,FixSpinLsf);
// clang-format on
#else

#ifndef LMP_FIX_SPIN_LSF_H
#define LMP_FIX_SPIN_LSF_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixSpinLsf : public Fix, public SpinFieldFix {
 public:
  FixSpinLsf(class LAMMPS *, int, char **);
  ~FixSpinLsf() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void compute_single_spin_field(int, double *) override;
  void post_force_respa(int, int, int) override;
  void min_post_force(int) override;
  double compute_scalar() override;
  double memory_usage() override;

 public:
  // read by fix spin/mc, which needs U(|S|) for a single spin rather than the
  // whole-system force accumulation post_force() does
  double a, s0;

 private:
  double elsf;
  int ilevel_respa;
};

}    // namespace LAMMPS_NS

#endif
#endif
