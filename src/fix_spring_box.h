// clang-format off
/* ----------------------------------------------------------------------
   Einstein lattice springs tethered to BOX-SCALED reference sites
   (fixed fractional coordinates), so the reference lattice expands/
   contracts affinely with the simulation box.  Combined with a barostat
   (which remaps atoms affinely) the springs stay relaxed under volume
   changes -- vibrational frequencies are volume-independent and the
   springs do NOT fight the EOS.  Required for a clean toy pressure path.

       E = 1/2 K sum_i |r_i - site_i(box)|^2 ,   site_i = box * lamda0_i

   fix ID group spring/box K
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(spring/box,FixSpringBox);
// clang-format on
#else

#ifndef LMP_FIX_SPRING_BOX_H
#define LMP_FIX_SPRING_BOX_H

#include "fix.h"

namespace LAMMPS_NS {

class FixSpringBox : public Fix {
 public:
  FixSpringBox(class LAMMPS *, int, char **);
  ~FixSpringBox() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void min_post_force(int) override;
  double compute_scalar() override;

 private:
  double k;
  int maxid, recorded;
  double **lamda0;     // fixed fractional reference coords, indexed by atom tag
  double espring;
  void record_sites();
};

}    // namespace LAMMPS_NS
#endif
#endif
