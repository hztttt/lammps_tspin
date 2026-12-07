// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Rotationally invariant all-to-all ferromagnetic alignment for spin tests.

   U = -J |sum_i S_i|^2 / (2 N)
   f_i = -dU/dS_i = J (sum_i S_i) / N
------------------------------------------------------------------------- */

#include "fix_spin_meanfield_ferro.h"

#include "atom.h"
#include "error.h"
#include "respa.h"
#include "update.h"

#include <cmath>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixSpinMeanfieldFerro::FixSpinMeanfieldFerro(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  // fix ID group-ID spin/meanfield/ferro J
  if (narg != 4) error->all(FLERR,"Illegal fix spin/meanfield/ferro command");
  if (!atom->sp_flag)
    error->all(FLERR,"Fix spin/meanfield/ferro requires atom style with spin attributes");

  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 4;
  global_freq = 1;
  extscalar = 1;
  extvector = 0;
  energy_global_flag = 1;
  respa_level_support = 1;
  dynamic_group_allow = 1;

  jferro = utils::numeric(FLERR,arg[3],false,lmp);
  if (jferro <= 0.0) error->all(FLERR,"Illegal fix spin/meanfield/ferro command");

  energy_current = mnorm_current = 0.0;
  fmean[0] = fmean[1] = fmean[2] = 0.0;
}

/* ---------------------------------------------------------------------- */

FixSpinMeanfieldFerro::~FixSpinMeanfieldFerro()
{
}

/* ---------------------------------------------------------------------- */

int FixSpinMeanfieldFerro::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSpinMeanfieldFerro::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>(update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinMeanfieldFerro::setup(int vflag)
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

void FixSpinMeanfieldFerro::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinMeanfieldFerro::post_force(int /*vflag*/)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  energy_current = mnorm_current = 0.0;
  fmean[0] = fmean[1] = fmean[2] = 0.0;

  if (!sp || !fm) return;

  double mlocal[3] = {0.0, 0.0, 0.0};
  double nlocal_active = 0.0;
  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & groupbit) && spin_active(i)) {
      mlocal[0] += sp[i][0] * sp[i][3];
      mlocal[1] += sp[i][1] * sp[i][3];
      mlocal[2] += sp[i][2] * sp[i][3];
      nlocal_active += 1.0;
    }
  }

  double mglobal[3];
  double nglobal = 0.0;
  MPI_Allreduce(mlocal,mglobal,3,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(&nlocal_active,&nglobal,1,MPI_DOUBLE,MPI_SUM,world);
  if (nglobal <= 0.0) return;

  mnorm_current = sqrt(mglobal[0]*mglobal[0] + mglobal[1]*mglobal[1] +
                       mglobal[2]*mglobal[2]);
  energy_current = -0.5 * jferro * mnorm_current * mnorm_current / nglobal;

  fmean[0] = jferro * mglobal[0] / nglobal;
  fmean[1] = jferro * mglobal[1] / nglobal;
  fmean[2] = jferro * mglobal[2] / nglobal;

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

void FixSpinMeanfieldFerro::refresh_spin_field()
{
  // the mean field is a collective over the whole group, so it has to be
  // rebuilt every time the spins change inside an integrator's inner loop
  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  fmean[0] = fmean[1] = fmean[2] = 0.0;
  if (!sp) return;

  double mlocal[3] = {0.0, 0.0, 0.0};
  double nlocal_active = 0.0;
  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & groupbit) && spin_active(i)) {
      mlocal[0] += sp[i][0] * sp[i][3];
      mlocal[1] += sp[i][1] * sp[i][3];
      mlocal[2] += sp[i][2] * sp[i][3];
      nlocal_active += 1.0;
    }
  }

  double mglobal[3];
  double nglobal = 0.0;
  MPI_Allreduce(mlocal,mglobal,3,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(&nlocal_active,&nglobal,1,MPI_DOUBLE,MPI_SUM,world);
  if (nglobal <= 0.0) return;

  fmean[0] = jferro * mglobal[0] / nglobal;
  fmean[1] = jferro * mglobal[1] / nglobal;
  fmean[2] = jferro * mglobal[2] / nglobal;
}

/* ---------------------------------------------------------------------- */

void FixSpinMeanfieldFerro::compute_single_spin_field(int i, double *fmi)
{
  if (!(atom->mask[i] & groupbit) || !spin_active(i)) return;
  fmi[0] += fmean[0];
  fmi[1] += fmean[1];
  fmi[2] += fmean[2];
}

/* ---------------------------------------------------------------------- */

void FixSpinMeanfieldFerro::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinMeanfieldFerro::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

double FixSpinMeanfieldFerro::compute_scalar()
{
  return energy_current;
}

/* ---------------------------------------------------------------------- */

double FixSpinMeanfieldFerro::compute_vector(int n)
{
  if (n == 0) return mnorm_current;
  if (n >= 1 && n < 4) return fmean[n-1];
  return 0.0;
}

/* ---------------------------------------------------------------------- */

double FixSpinMeanfieldFerro::memory_usage()
{
  return 0.0;
}

/* ---------------------------------------------------------------------- */

int FixSpinMeanfieldFerro::spin_active(int i) const
{
  double *is_spin = atom->is_spin;
  double **sp = atom->sp;
  if (is_spin) return (is_spin[i] > 0.5) || (sp[i][3] > 0.0);
  return sp[i][3] > 0.0;
}
