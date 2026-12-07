// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Spin modulus polynomial confinement potential.

   S0 = 0.5 * (Smin + Smax)
   R  = 0.5 * (Smax - Smin)
   x  = (S - S0) / R

   U(S) = eps * x^(2p)
   fm   = -dU/dSvec
        = -eps * (2p) * x^(2p-1) / R * Svec / S

   S is regularized as sqrt(Svec.Svec + s_eps^2) for numerical stability.
------------------------------------------------------------------------- */

#include "fix_spin_poly_core.h"

#include "atom.h"
#include "error.h"
#include "respa.h"
#include "update.h"

#include <cmath>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixSpinPolyCore::FixSpinPolyCore(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  // fix ID group-ID spin/poly/core eps Smin Smax p [S_eps]
  if (narg != 7 && narg != 8)
    error->all(FLERR,"Illegal fix spin/poly/core command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  respa_level_support = 1;

  eps = utils::numeric(FLERR,arg[3],false,lmp);
  s_min = utils::numeric(FLERR,arg[4],false,lmp);
  s_max = utils::numeric(FLERR,arg[5],false,lmp);
  p_exp = utils::numeric(FLERR,arg[6],false,lmp);
  s_eps = (narg == 8) ? utils::numeric(FLERR,arg[7],false,lmp) : 0.0;

  if (eps < 0.0 || s_min <= 0.0 || s_max <= 0.0 ||
      s_min >= s_max || p_exp <= 0.0 || s_eps < 0.0)
    error->all(FLERR,"Illegal fix spin/poly/core command");

  s_mid = 0.5 * (s_min + s_max);
  s_radius = 0.5 * (s_max - s_min);
  ecore = 0.0;
}

/* ---------------------------------------------------------------------- */

FixSpinPolyCore::~FixSpinPolyCore()
{
}

/* ---------------------------------------------------------------------- */

int FixSpinPolyCore::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSpinPolyCore::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>(update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinPolyCore::setup(int vflag)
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

void FixSpinPolyCore::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinPolyCore::post_force(int /*vflag*/)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  ecore = 0.0;
  if (!sp || !fm) return;

  const double two_p = 2.0 * p_exp;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;

    const double sx = sp[i][0] * sp[i][3];
    const double sy = sp[i][1] * sp[i][3];
    const double sz = sp[i][2] * sp[i][3];
    const double s2 = sx*sx + sy*sy + sz*sz;
    const double smag = sqrt(s2 + s_eps*s_eps);
    if (smag <= 0.0) continue;

    const double x = (smag - s_mid) / s_radius;
    const double u = eps * pow(x,two_p);
    ecore += u;

    const double duds = eps * two_p * pow(x,two_p-1.0) / s_radius;
    const double pref = -duds / smag;

    if (!std::isfinite(ecore) || !std::isfinite(pref))
      error->one(FLERR,"Non-finite spin/poly/core energy or force");

    double fmi[3] = {0.0, 0.0, 0.0};
    compute_single_spin_field(i,fmi);
    fm[i][0] += fmi[0];
    fm[i][1] += fmi[1];
    fm[i][2] += fmi[2];
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinPolyCore::compute_single_spin_field(int i, double *fmi)
{
  double **sp = atom->sp;
  if (!(atom->mask[i] & groupbit)) return;

  const double sx = sp[i][0] * sp[i][3];
  const double sy = sp[i][1] * sp[i][3];
  const double sz = sp[i][2] * sp[i][3];
  const double smag = sqrt(sx*sx + sy*sy + sz*sz + s_eps*s_eps);
  if (smag <= 0.0) return;

  const double two_p = 2.0 * p_exp;
  const double x = (smag - s_mid) / s_radius;
  const double duds = eps * two_p * pow(x,two_p-1.0) / s_radius;
  const double pref = -duds / smag;

  if (!std::isfinite(pref)) error->one(FLERR,"Non-finite spin/poly/core force");

  fmi[0] += pref * sx;
  fmi[1] += pref * sy;
  fmi[2] += pref * sz;
}

/* ---------------------------------------------------------------------- */

void FixSpinPolyCore::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinPolyCore::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   energy of spin modulus core
------------------------------------------------------------------------- */

double FixSpinPolyCore::compute_scalar()
{
  double all;
  MPI_Allreduce(&ecore,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}
