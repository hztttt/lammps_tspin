// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
------------------------------------------------------------------------- */

#ifdef FIX_CLASS

FixStyle(spin/meanfield/ferro,FixSpinMeanfieldFerro);

#else

#ifndef LMP_FIX_SPIN_MEANFIELD_FERRO_H
#define LMP_FIX_SPIN_MEANFIELD_FERRO_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixSpinMeanfieldFerro : public Fix, public SpinFieldFix {
 public:
  FixSpinMeanfieldFerro(class LAMMPS *, int, char **);
  ~FixSpinMeanfieldFerro() override;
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
  double jferro;
  double energy_current;
  double mnorm_current;
  double fmean[3];
  int ilevel_respa;

  int spin_active(int) const;
};

}

#endif
#endif
