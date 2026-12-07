// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   On-site lattice-spin coupling fix for spin-lattice free-energy toy model.
   Contributing author: dpti_spin toy-model validation.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(couple/spin/lattice,FixCoupleSpinLattice);
// clang-format on
#else

#ifndef LMP_FIX_COUPLE_SPIN_LATTICE_H
#define LMP_FIX_COUPLE_SPIN_LATTICE_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixCoupleSpinLattice : public Fix, public SpinFieldFix {
 public:
  FixCoupleSpinLattice(class LAMMPS *, int, char **);
  ~FixCoupleSpinLattice() override;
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
  double c;            // coupling constant (any sign): E = c * (dr . ds)
  double ecouple;      // accumulated coupling energy (this proc)
  double **xoriginal;  // reference (unwrapped) positions
  double **soriginal;  // reference spin vectors (scaled by magnitude)
  int ilevel_respa;
};

}    // namespace LAMMPS_NS

#endif
#endif
