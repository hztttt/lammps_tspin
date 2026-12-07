// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Spin modulus LJ-like core potential.

   U(S) = eps_low  * (Smin/S)^n + eps_high * (S/Smax)^m
   fm   = -dU/dSvec
        = [ n eps_low Smin^n / S^(n+2)
            - m eps_high S^(m-2) / Smax^m ] Svec

   Smin and Smax are explicit global bounds for the spin modulus.
   S is regularized as sqrt(Svec.Svec + s_eps^2) for numerical stability.
------------------------------------------------------------------------- */

#include "fix_spin_lj_core.h"

#include "atom.h"
#include "error.h"
#include "respa.h"
#include "update.h"

#include <cmath>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixSpinLJCore::FixSpinLJCore(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  // fix ID group-ID spin/lj/core eps_low Smin n eps_high Smax m [S_eps]
  if (narg != 9 && narg != 10)
    error->all(FLERR,"Illegal fix spin/lj/core command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  respa_level_support = 1;

  eps_low = utils::numeric(FLERR,arg[3],false,lmp);
  s_min = utils::numeric(FLERR,arg[4],false,lmp);
  n_exp = utils::numeric(FLERR,arg[5],false,lmp);
  eps_high = utils::numeric(FLERR,arg[6],false,lmp);
  s_max = utils::numeric(FLERR,arg[7],false,lmp);
  m_exp = utils::numeric(FLERR,arg[8],false,lmp);
  s_eps = (narg == 10) ? utils::numeric(FLERR,arg[9],false,lmp) : 1.0e-12;

  if (eps_low < 0.0 || eps_high < 0.0 || s_min <= 0.0 ||
      s_max <= 0.0 || s_min >= s_max || n_exp <= 0.0 ||
      m_exp <= 0.0 || s_eps < 0.0)
    error->all(FLERR,"Illegal fix spin/lj/core command");

  ecore = 0.0;
}

/* ---------------------------------------------------------------------- */

FixSpinLJCore::~FixSpinLJCore()
{
}

/* ---------------------------------------------------------------------- */

int FixSpinLJCore::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSpinLJCore::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>(update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinLJCore::setup(int vflag)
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

void FixSpinLJCore::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinLJCore::post_force(int /*vflag*/)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  ecore = 0.0;
  if (!sp || !fm) return;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;

    const double sx = sp[i][0] * sp[i][3];
    const double sy = sp[i][1] * sp[i][3];
    const double sz = sp[i][2] * sp[i][3];
    const double s2 = sx*sx + sy*sy + sz*sz;
    const double smag = sqrt(s2 + s_eps*s_eps);
    const double smin_n = pow(s_min,n_exp);
    const double smax_m = pow(s_max,m_exp);

    const double u_low = eps_low * smin_n / pow(smag,n_exp);
    const double u_high = eps_high * pow(smag,m_exp) / smax_m;
    ecore += u_low + u_high;

    const double term_low = n_exp * eps_low * smin_n / pow(smag,n_exp+2.0);
    const double term_high = m_exp * eps_high * pow(smag,m_exp-2.0) / smax_m;
    const double pref = term_low - term_high;

    if (!std::isfinite(ecore) || !std::isfinite(pref))
      error->one(FLERR,"Non-finite spin/lj/core energy or force");

    double fmi[3] = {0.0, 0.0, 0.0};
    compute_single_spin_field(i,fmi);
    fm[i][0] += fmi[0];
    fm[i][1] += fmi[1];
    fm[i][2] += fmi[2];
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinLJCore::compute_single_spin_field(int i, double *fmi)
{
  double **sp = atom->sp;
  if (!(atom->mask[i] & groupbit)) return;

  const double sx = sp[i][0] * sp[i][3];
  const double sy = sp[i][1] * sp[i][3];
  const double sz = sp[i][2] * sp[i][3];
  const double smag = sqrt(sx*sx + sy*sy + sz*sz + s_eps*s_eps);

  const double term_low = n_exp * eps_low * pow(s_min,n_exp) / pow(smag,n_exp+2.0);
  const double term_high = m_exp * eps_high * pow(smag,m_exp-2.0) / pow(s_max,m_exp);
  const double pref = term_low - term_high;

  if (!std::isfinite(pref)) error->one(FLERR,"Non-finite spin/lj/core force");

  fmi[0] += pref * sx;
  fmi[1] += pref * sy;
  fmi[2] += pref * sz;
}

/* ---------------------------------------------------------------------- */

void FixSpinLJCore::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinLJCore::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   energy of spin modulus core
------------------------------------------------------------------------- */

double FixSpinLJCore::compute_scalar()
{
  double all;
  MPI_Allreduce(&ecore,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}
