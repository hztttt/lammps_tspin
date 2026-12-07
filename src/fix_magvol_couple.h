/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Magnetovolume on-site coupling, for the dpti_spin constrained-Hamiltonian
   decomposition validation.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(magvol/couple,FixMagvolCouple);
// clang-format on
#else

#ifndef LMP_FIX_MAGVOL_COUPLE_H
#define LMP_FIX_MAGVOL_COUPLE_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixMagvolCouple : public Fix, public SpinFieldFix {
 public:
  FixMagvolCouple(class LAMMPS *, int, char **);
  ~FixMagvolCouple() override;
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

  void grow_arrays(int) override;
  void copy_arrays(int, int, int) override;
  int pack_exchange(int, double *) override;
  int unpack_exchange(int, double *) override;
  int pack_restart(int, double *) override;
  void unpack_restart(int, int) override;
  int maxsize_restart() override;
  int size_restart(int) override;

 protected:
  double c;            // coupling constant, any sign: E = c |dr|^2 |S|^2
  double ecouple;
  double **xoriginal;  // reference (unwrapped) positions
  int ilevel_respa;
};

}    // namespace LAMMPS_NS

#endif
#endif
