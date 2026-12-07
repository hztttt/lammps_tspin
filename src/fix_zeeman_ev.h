// clang-format off
/* ----------------------------------------------------------------------
   Uniform Zeeman field on spins, in eV / mu_B units (consistent with the
   spring/spin and couple/spin/lattice effective-field convention used here),
   NOT the spin-package precession/spin zeeman (which expects rad.THz).
       E = -B * sum_i (s_i . n_hat),   s_i = sp[i][0..2]*sp[i][3]
       fm_i += B * n_hat
   B is the field in eV/mu_B; n_hat is the (normalized) field direction.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(zeeman/ev,FixZeemanEv);
// clang-format on
#else

#ifndef LMP_FIX_ZEEMAN_EV_H
#define LMP_FIX_ZEEMAN_EV_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixZeemanEv : public Fix, public SpinFieldFix {
 public:
  FixZeemanEv(class LAMMPS *, int, char **);
  int setmask() override;
  void init() override;
  void setup(int) override;
  void post_force(int) override;
  void compute_single_spin_field(int, double *) override;
  double compute_scalar() override;

 protected:
  double Bfield;          // field magnitude in eV/mu_B
  double nx, ny, nz;      // normalized field direction
  double ezeeman;         // accumulated Zeeman energy (this proc)
};

}    // namespace LAMMPS_NS

#endif
#endif
