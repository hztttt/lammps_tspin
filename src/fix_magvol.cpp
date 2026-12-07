// clang-format off
/* ----------------------------------------------------------------------
   Magneto-volume coupling (see fix_magvol.h)
------------------------------------------------------------------------- */

#include "fix_magvol.h"

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "update.h"

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixMagVol::FixMagVol(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg != 6) error->all(FLERR,"Illegal fix magvol command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  virial_global_flag = 1;
  thermo_energy = thermo_virial = 1;

  lambda = utils::numeric(FLERR,arg[3],false,lmp);
  V0     = utils::numeric(FLERR,arg[4],false,lmp);
  double s0 = utils::numeric(FLERR,arg[5],false,lmp);
  s0sq = s0 * s0;
  escalar = 0.0;
}

/* ---------------------------------------------------------------------- */

FixMagVol::~FixMagVol() {}

/* ---------------------------------------------------------------------- */

int FixMagVol::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixMagVol::init()
{
  if (V0 <= 0.0) V0 = domain->xprd * domain->yprd * domain->zprd;
}

void FixMagVol::setup(int vflag) { post_force(vflag); }
void FixMagVol::min_setup(int vflag) { post_force(vflag); }

/* ---------------------------------------------------------------------- */

void FixMagVol::post_force(int vflag)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  v_init(vflag);

  double V = domain->xprd * domain->yprd * domain->zprd;
  double xv = (V - V0) / V0;

  // sum_i (|s_i|^2 - s0^2) over group (|s_i|^2 = sp[i][3]^2)
  double loc = 0.0;
  for (int i = 0; i < nlocal; i++)
    if (mask[i] & groupbit) loc += sp[i][3]*sp[i][3] - s0sq;
  double sumds;
  MPI_Allreduce(&loc, &sumds, 1, MPI_DOUBLE, MPI_SUM, world);

  escalar = lambda * xv * sumds;

  // internal pressure  P_int = -dU/dV = -lambda/V0 * sumds  (energy/volume)
  if (vflag) {
    double vir = -(lambda / V0) * sumds * V;
    virial[0] = vir; virial[1] = vir; virial[2] = vir;
    virial[3] = virial[4] = virial[5] = 0.0;
  }

  // magnetic force on spins:  fm_i -= 2 lambda xv * s_i   (s_i = sp_unit*|s|)
  magvol_pref = 2.0 * lambda * xv;
  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      double fmi[3] = {0.0, 0.0, 0.0};
      compute_single_spin_field(i,fmi);
      fm[i][0] += fmi[0];
      fm[i][1] += fmi[1];
      fm[i][2] += fmi[2];
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixMagVol::min_post_force(int vflag) { post_force(vflag); }

/* ---------------------------------------------------------------------- */

void FixMagVol::refresh_spin_field()
{
  // the prefactor depends on the box volume and on sum_i(|s_i|^2 - s0^2), both
  // of which need a fresh reduction whenever the spins have moved
  double V = domain->xprd * domain->yprd * domain->zprd;
  double xv = (V - V0) / V0;

  double **sp = atom->sp;
  int *mask = atom->mask;
  double loc = 0.0;
  for (int i = 0; i < atom->nlocal; i++)
    if (mask[i] & groupbit) loc += sp[i][3]*sp[i][3] - s0sq;
  double sumds;
  MPI_Allreduce(&loc, &sumds, 1, MPI_DOUBLE, MPI_SUM, world);
  (void) sumds;    // the field itself only needs xv; the sum enters the energy

  magvol_pref = 2.0 * lambda * xv;
}

/* ---------------------------------------------------------------------- */

void FixMagVol::compute_single_spin_field(int i, double *fmi)
{
  if (!(atom->mask[i] & groupbit)) return;
  double **sp = atom->sp;
  const double smag = sp[i][3];
  fmi[0] -= magvol_pref * sp[i][0] * smag;
  fmi[1] -= magvol_pref * sp[i][1] * smag;
  fmi[2] -= magvol_pref * sp[i][2] * smag;
}

/* ---------------------------------------------------------------------- */

double FixMagVol::compute_scalar()
{
  return escalar;
}
