// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Landau longitudinal spin-fluctuation well

       U(S) = (A/4) (|S|^2 - S0^2)^2

   dU/dS_alpha = A (|S|^2 - S0^2) S_alpha

   Spin convention follows fix spring/spin and fix spring/spin/mod:
   the physical moment is S_alpha = sp[i][alpha] * sp[i][3], and fm
   accumulates -dU/dS.

   fix ID group-ID spin/lsf A S0
------------------------------------------------------------------------- */

#include "fix_spin_lsf.h"

#include "atom.h"
#include "error.h"
#include "respa.h"
#include "update.h"

#include <cmath>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixSpinLsf::FixSpinLsf(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg != 5) error->all(FLERR,"Illegal fix spin/lsf command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  respa_level_support = 1;

  a = utils::numeric(FLERR,arg[3],false,lmp);
  if (a < 0.0) error->all(FLERR,"Illegal fix spin/lsf command");
  s0 = utils::numeric(FLERR,arg[4],false,lmp);
  if (s0 < 0.0) error->all(FLERR,"Illegal fix spin/lsf command");

  elsf = 0.0;
}

/* ---------------------------------------------------------------------- */

FixSpinLsf::~FixSpinLsf()
{
}

/* ---------------------------------------------------------------------- */

int FixSpinLsf::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSpinLsf::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>(update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinLsf::setup(int vflag)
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

void FixSpinLsf::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinLsf::post_force(int /*vflag*/)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  const double s0sq = s0 * s0;

  elsf = 0.0;
  if (!sp || !fm) return;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;

    const double sx = sp[i][0] * sp[i][3];
    const double sy = sp[i][1] * sp[i][3];
    const double sz = sp[i][2] * sp[i][3];
    const double s2 = sx*sx + sy*sy + sz*sz;
    const double d = s2 - s0sq;

    // U = (A/4) (|S|^2 - S0^2)^2
    elsf += 0.25 * a * d * d;

    // fm = -dU/dS = -A (|S|^2 - S0^2) S
    double fmi[3] = {0.0, 0.0, 0.0};
    compute_single_spin_field(i,fmi);
    fm[i][0] += fmi[0];
    fm[i][1] += fmi[1];
    fm[i][2] += fmi[2];
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinLsf::compute_single_spin_field(int i, double *fmi)
{
  double **sp = atom->sp;
  if (!(atom->mask[i] & groupbit)) return;

  const double sx = sp[i][0] * sp[i][3];
  const double sy = sp[i][1] * sp[i][3];
  const double sz = sp[i][2] * sp[i][3];
  const double d = sx*sx + sy*sy + sz*sz - s0*s0;

  // fm = -dU/dS = -A (|S|^2 - S0^2) S
  const double pref = -a * d;
  fmi[0] += pref * sx;
  fmi[1] += pref * sy;
  fmi[2] += pref * sz;
}

/* ---------------------------------------------------------------------- */

void FixSpinLsf::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinLsf::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

double FixSpinLsf::compute_scalar()
{
  double all;
  MPI_Allreduce(&elsf,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}

/* ---------------------------------------------------------------------- */

double FixSpinLsf::memory_usage()
{
  return 0.0;
}
