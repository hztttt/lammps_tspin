// clang-format off
/* ----------------------------------------------------------------------
   Einstein reference springs (lattice + spin) tethered to an EXTERNAL
   reference configuration read from a file, instead of the read_data config.
   Lets the (to-be-removed) HTI reference be centered at the field-equilibrated
   configuration while the target springs/coupling stay at the original conf.
       E = 1/2 Klat sum_i (r_i - r_i^ref)^2 + 1/2 Kspin sum_i (s_i - s_i^ref)^2
   fix ID group spring/ein/ref Klat Kspin reffile
   reffile lines: "id x y z sx sy sz"   (s = spin vector = sp_unit*|s|)
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(spring/ein/ref,FixSpringEinRef);
// clang-format on
#else

#ifndef LMP_FIX_SPRING_EIN_REF_H
#define LMP_FIX_SPRING_EIN_REF_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixSpringEinRef : public Fix, public SpinFieldFix {
 public:
  FixSpringEinRef(class LAMMPS *, int, char **);
  ~FixSpringEinRef() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void post_force(int) override;
  void compute_single_spin_field(int, double *) override;
  double compute_scalar() override;

 protected:
  double klat, kspin;       // spring constants (already lambda-scaled by caller)
  double espring;
  double *xrx, *xry, *xrz;  // reference positions indexed by global atom id
  double *srx, *sry, *srz;  // reference spin vectors indexed by global atom id
  int maxid;
};

}    // namespace LAMMPS_NS

#endif
#endif
