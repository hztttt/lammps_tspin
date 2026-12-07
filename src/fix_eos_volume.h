// clang-format off
/* ----------------------------------------------------------------------
   Harmonic volume EOS for a toy pressure path (units metal).
   Adds an internal, volume-dependent energy and an isotropic internal
   pressure so an otherwise pair_style-zero system has a defined
   equilibrium volume V0 and bulk modulus B0 under a barostat:

       U(V)     = 1/2 (B0/V0) (V - V0)^2          [energy]
       P_int(V) = -dU/dV = -(B0/V0)(V - V0)        [pressure, balances P_ext]
       =>  V(P) = V0 (1 - P/B0)

   The pressure enters the global virial (diagonal = P_int * V), so a
   standard `fix npt`/`compute pressure` feels it and equilibrates V.
   No force on atoms (volume-only DOF).

   fix ID group eos/volume B0 V0
     B0 : bulk modulus (pressure units, e.g. bar in metal)
     V0 : reference (zero-pressure) volume (Angstrom^3); if <=0 use box at setup
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(eos/volume,FixEOSVolume);
// clang-format on
#else

#ifndef LMP_FIX_EOS_VOLUME_H
#define LMP_FIX_EOS_VOLUME_H

#include "fix.h"

namespace LAMMPS_NS {

class FixEOSVolume : public Fix {
 public:
  FixEOSVolume(class LAMMPS *, int, char **);
  ~FixEOSVolume() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void min_post_force(int) override;
  double compute_scalar() override;

 private:
  double B0, V0;
  double coefE;        // B0/(nktv2p*V0)  -> U = 0.5*coefE*(V-V0)^2 in energy units
  double escalar;
};

}    // namespace LAMMPS_NS
#endif
#endif
