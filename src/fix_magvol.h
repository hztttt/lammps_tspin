// clang-format off
/* ----------------------------------------------------------------------
   Magneto-volume coupling for the toy pressure path (units metal).
   Couples the box volume to the total spin magnitude squared:

       U = lambda * (V - V0)/V0 * sum_i ( |s_i|^2 - s0^2 )

   - internal pressure (spins expand/contract the box, spontaneous
     volume magnetostriction):   P_int = -dU/dV = -lambda/V0 * sum_i(|s_i|^2 - s0^2)
   - magnetic force on each spin (pressure modulates the moment):
        fm_i -= dU/ds_i = -2 lambda (V-V0)/V0 * s_i        (s_i = sp_unit_i * |s_i|)

   |s_i|^2 = sp[i][3]^2 .  lambda in energy units (eV in metal).

   fix ID group magvol lambda V0 s0
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(magvol,FixMagVol);
// clang-format on
#else

#ifndef LMP_FIX_MAGVOL_H
#define LMP_FIX_MAGVOL_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixMagVol : public Fix, public SpinFieldFix {
 public:
  FixMagVol(class LAMMPS *, int, char **);
  ~FixMagVol() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void compute_single_spin_field(int, double *) override;
  void refresh_spin_field() override;
  void min_post_force(int) override;
  double compute_scalar() override;

 private:
  double lambda, V0, s0sq;
  double magvol_pref;    // 2*lambda*xv, refreshed per field evaluation
  double escalar;
};

}    // namespace LAMMPS_NS
#endif
#endif
