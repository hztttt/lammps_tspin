// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Harmonic umbrella restraint on the direction of the total spin moment.
------------------------------------------------------------------------- */

#include "fix_umbrella_spin.h"

#include "atom.h"
#include "error.h"
#include "respa.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixUmbrellaSpin::FixUmbrellaSpin(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  // fix ID group-ID umbrella/spin mz mz0 kappa [axis ax ay az]
  if ((narg != 6) && (narg != 10))
    error->all(FLERR,"Illegal fix umbrella/spin command");
  if (!atom->sp_flag)
    error->all(FLERR,"Fix umbrella/spin requires atom style with spin attributes");
  if (strcmp(arg[3],"mz") != 0)
    error->all(FLERR,"Illegal fix umbrella/spin command");

  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 6;
  global_freq = 1;
  extscalar = 1;
  extvector = 0;
  energy_global_flag = 1;
  respa_level_support = 1;
  dynamic_group_allow = 1;

  mz0 = utils::numeric(FLERR,arg[4],false,lmp);
  if ((mz0 < -1.0) || (mz0 > 1.0))
    error->all(FLERR,"Illegal fix umbrella/spin command");

  kappa = utils::numeric(FLERR,arg[5],false,lmp);
  if (kappa <= 0.0) error->all(FLERR,"Illegal fix umbrella/spin command");

  axis[0] = 0.0;
  axis[1] = 0.0;
  axis[2] = 1.0;
  if (narg == 10) {
    if (strcmp(arg[6],"axis") != 0)
      error->all(FLERR,"Illegal fix umbrella/spin command");
    axis[0] = utils::numeric(FLERR,arg[7],false,lmp);
    axis[1] = utils::numeric(FLERR,arg[8],false,lmp);
    axis[2] = utils::numeric(FLERR,arg[9],false,lmp);
  }

  const double anorm = sqrt(axis[0]*axis[0] + axis[1]*axis[1] + axis[2]*axis[2]);
  if (anorm == 0.0) error->all(FLERR,"Illegal fix umbrella/spin command");
  axis[0] /= anorm;
  axis[1] /= anorm;
  axis[2] /= anorm;

  mz_current = bias_energy = mnorm_current = 0.0;
  fbias_raw[0] = fbias_raw[1] = fbias_raw[2] = 0.0;
  mmin = 1.0e-12;
}

/* ---------------------------------------------------------------------- */

FixUmbrellaSpin::~FixUmbrellaSpin()
{
}

/* ---------------------------------------------------------------------- */

int FixUmbrellaSpin::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixUmbrellaSpin::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>(update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixUmbrellaSpin::setup(int vflag)
{
  if (utils::strmatch(update->integrate_style,"^verlet"))
    post_force(vflag);
  else {
    (dynamic_cast<Respa *>(update->integrate))->copy_flevel_f(ilevel_respa);
    post_force_respa(vflag,ilevel_respa,0);
    (dynamic_cast<Respa *>(update->integrate))->copy_f_flevel(ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixUmbrellaSpin::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixUmbrellaSpin::post_force(int /*vflag*/)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  mz_current = bias_energy = mnorm_current = 0.0;
  fbias_raw[0] = fbias_raw[1] = fbias_raw[2] = 0.0;

  if (!sp || !fm) return;

  double mlocal[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & groupbit) && spin_active(i)) {
      mlocal[0] += sp[i][0] * sp[i][3];
      mlocal[1] += sp[i][1] * sp[i][3];
      mlocal[2] += sp[i][2] * sp[i][3];
    }
  }

  double mglobal[3];
  MPI_Allreduce(mlocal,mglobal,3,MPI_DOUBLE,MPI_SUM,world);

  mnorm_current = sqrt(mglobal[0]*mglobal[0] + mglobal[1]*mglobal[1] +
                       mglobal[2]*mglobal[2]);
  if (mnorm_current < mmin) return;

  const double mhat[3] = {mglobal[0]/mnorm_current, mglobal[1]/mnorm_current,
                          mglobal[2]/mnorm_current};
  mz_current = mhat[0]*axis[0] + mhat[1]*axis[1] + mhat[2]*axis[2];

  const double diff = mz_current - mz0;
  bias_energy = 0.5 * kappa * diff * diff;

  const double pref = -kappa * diff / mnorm_current;
  fbias_raw[0] = pref * (axis[0] - mz_current*mhat[0]);
  fbias_raw[1] = pref * (axis[1] - mz_current*mhat[1]);
  fbias_raw[2] = pref * (axis[2] - mz_current*mhat[2]);

  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & groupbit) && spin_active(i)) {
      double fmi[3] = {0.0, 0.0, 0.0};
      compute_single_spin_field(i,fmi);
      fm[i][0] += fmi[0];
      fm[i][1] += fmi[1];
      fm[i][2] += fmi[2];
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixUmbrellaSpin::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixUmbrellaSpin::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixUmbrellaSpin::refresh_spin_field()
{
  // the bias field depends on the collective magnetisation direction, so it has
  // to be rebuilt every time the spins change inside an integrator's inner loop
  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  fbias_raw[0] = fbias_raw[1] = fbias_raw[2] = 0.0;
  if (!sp) return;

  double mlocal[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & groupbit) && spin_active(i)) {
      mlocal[0] += sp[i][0] * sp[i][3];
      mlocal[1] += sp[i][1] * sp[i][3];
      mlocal[2] += sp[i][2] * sp[i][3];
    }
  }

  double mglobal[3];
  MPI_Allreduce(mlocal,mglobal,3,MPI_DOUBLE,MPI_SUM,world);

  const double mnorm = sqrt(mglobal[0]*mglobal[0] + mglobal[1]*mglobal[1] +
                            mglobal[2]*mglobal[2]);
  if (mnorm < mmin) return;

  const double mhat[3] = {mglobal[0]/mnorm, mglobal[1]/mnorm, mglobal[2]/mnorm};
  const double mz = mhat[0]*axis[0] + mhat[1]*axis[1] + mhat[2]*axis[2];
  const double pref = -kappa * (mz - mz0) / mnorm;

  fbias_raw[0] = pref * (axis[0] - mz*mhat[0]);
  fbias_raw[1] = pref * (axis[1] - mz*mhat[1]);
  fbias_raw[2] = pref * (axis[2] - mz*mhat[2]);
}

/* ---------------------------------------------------------------------- */

void FixUmbrellaSpin::compute_single_spin_field(int i, double *fmi)
{
  if (!(atom->mask[i] & groupbit) || !spin_active(i)) return;
  fmi[0] += fbias_raw[0];
  fmi[1] += fbias_raw[1];
  fmi[2] += fbias_raw[2];
}

/* ---------------------------------------------------------------------- */

double FixUmbrellaSpin::compute_scalar()
{
  return bias_energy;
}

/* ---------------------------------------------------------------------- */

double FixUmbrellaSpin::compute_vector(int n)
{
  if (n == 0) return mz_current;
  if (n == 1) return bias_energy;
  if (n == 2) return mnorm_current;
  if (n >= 3 && n < 6) return fbias_raw[n-3];
  return 0.0;
}

/* ---------------------------------------------------------------------- */

double FixUmbrellaSpin::memory_usage()
{
  return 0.0;
}

/* ---------------------------------------------------------------------- */

int FixUmbrellaSpin::spin_active(int i) const
{
  double *is_spin = atom->is_spin;
  double **sp = atom->sp;
  if (is_spin) return (is_spin[i] > 0.5) || (sp[i][3] > 0.0);
  return sp[i][3] > 0.0;
}
