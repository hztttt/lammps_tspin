/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Spin modulus LJ-like core potential.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(spin/lj/core,FixSpinLJCore);
// clang-format on
#else

#ifndef LMP_FIX_SPIN_LJ_CORE_H
#define LMP_FIX_SPIN_LJ_CORE_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixSpinLJCore : public Fix, public SpinFieldFix {
 public:
  FixSpinLJCore(class LAMMPS *, int, char **);
  ~FixSpinLJCore() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void compute_single_spin_field(int, double *) override;
  void post_force_respa(int, int, int) override;
  void min_post_force(int) override;
  double compute_scalar() override;

 private:
  double eps_low, s_min, n_exp;
  double eps_high, s_max, m_exp;
  double s_eps, ecore;
  int ilevel_respa;
};

}    // namespace LAMMPS_NS

#endif
#endif
