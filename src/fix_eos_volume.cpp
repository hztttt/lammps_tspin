// clang-format off
/* ----------------------------------------------------------------------
   Harmonic volume EOS for a toy pressure path (see fix_eos_volume.h)
------------------------------------------------------------------------- */

#include "fix_eos_volume.h"

#include "domain.h"
#include "error.h"
#include "force.h"
#include "update.h"

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixEOSVolume::FixEOSVolume(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg != 5) error->all(FLERR,"Illegal fix eos/volume command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  virial_global_flag = 1;
  thermo_energy = thermo_virial = 1;

  B0 = utils::numeric(FLERR,arg[3],false,lmp);
  V0 = utils::numeric(FLERR,arg[4],false,lmp);
  escalar = 0.0;
}

/* ---------------------------------------------------------------------- */

FixEOSVolume::~FixEOSVolume() {}

/* ---------------------------------------------------------------------- */

int FixEOSVolume::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixEOSVolume::init()
{
  if (V0 <= 0.0) V0 = domain->xprd * domain->yprd * domain->zprd;
  // U = 0.5 (B0/V0)(V-V0)^2 ; B0 in pressure units -> divide by nktv2p for energy
  coefE = B0 / (force->nktv2p * V0);
}

void FixEOSVolume::setup(int vflag) { post_force(vflag); }
void FixEOSVolume::min_setup(int vflag) { post_force(vflag); }

/* ---------------------------------------------------------------------- */

void FixEOSVolume::post_force(int vflag)
{
  v_init(vflag);

  double V = domain->xprd * domain->yprd * domain->zprd;
  double dV = V - V0;

  escalar = 0.5 * coefE * dV * dV;            // energy (eV)

  // internal pressure P_int = -dU/dV = -coefE*dV  (energy/volume);
  // virial diagonal = P_int * V  so that compute_pressure gets P_int back.
  if (vflag) {
    double vir = -coefE * dV * V;
    virial[0] = vir;
    virial[1] = vir;
    virial[2] = vir;
    virial[3] = virial[4] = virial[5] = 0.0;
  }
}

/* ---------------------------------------------------------------------- */

void FixEOSVolume::min_post_force(int vflag) { post_force(vflag); }

/* ---------------------------------------------------------------------- */

double FixEOSVolume::compute_scalar()
{
  return escalar;
}
