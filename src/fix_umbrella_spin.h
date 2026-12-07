/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(umbrella/spin,FixUmbrellaSpin);
// clang-format on
#else

#ifndef LMP_FIX_UMBRELLA_SPIN_H
#define LMP_FIX_UMBRELLA_SPIN_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixUmbrellaSpin : public Fix, public SpinFieldFix {
 public:
  FixUmbrellaSpin(class LAMMPS *, int, char **);
  ~FixUmbrellaSpin() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void compute_single_spin_field(int, double *) override;
  void refresh_spin_field() override;
  void post_force_respa(int, int, int) override;
  void min_post_force(int) override;
  double compute_scalar() override;
  double compute_vector(int) override;
  double memory_usage() override;

 private:
  double mz0, kappa;
  double axis[3];
  double mz_current, bias_energy, mnorm_current, fbias_raw[3];
  double mmin;
  int ilevel_respa;

  int spin_active(int) const;
};

}    // namespace LAMMPS_NS

#endif
#endif
