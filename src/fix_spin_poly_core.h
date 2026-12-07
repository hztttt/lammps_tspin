/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Spin modulus polynomial confinement potential.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(spin/poly/core,FixSpinPolyCore);
// clang-format on
#else

#ifndef LMP_FIX_SPIN_POLY_CORE_H
#define LMP_FIX_SPIN_POLY_CORE_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixSpinPolyCore : public Fix, public SpinFieldFix {
 public:
  FixSpinPolyCore(class LAMMPS *, int, char **);
  ~FixSpinPolyCore() override;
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
  double eps, s_min, s_max, p_exp, s_eps, ecore;
  double s_mid, s_radius;
  int ilevel_respa;
};

}    // namespace LAMMPS_NS

#endif
#endif
