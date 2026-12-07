// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Contributing author: spin modulus spring fix
   U_mod(S) = 1/2 k (|S| - S0)^2
------------------------------------------------------------------------- */

#include "fix_spin_spring_modulus.h"

#include "atom.h"
#include "error.h"
#include "respa.h"
#include "update.h"

#include <cmath>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixSpinSpringModulus::FixSpinSpringModulus(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  // fix ID group-ID spring/spin/mod k S0
  if (narg != 5)
    error->all(FLERR,"Illegal fix spring/spin/mod command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  respa_level_support = 1;

  k = utils::numeric(FLERR,arg[3],false,lmp);
  if (k <= 0.0) error->all(FLERR,"Illegal fix spring/spin/mod command");
  s0 = utils::numeric(FLERR,arg[4],false,lmp);
  if (s0 < 0.0) error->all(FLERR,"Illegal fix spring/spin/mod command");

  espring = 0.0;
}

/* ---------------------------------------------------------------------- */

FixSpinSpringModulus::~FixSpinSpringModulus()
{
}

/* ---------------------------------------------------------------------- */

int FixSpinSpringModulus::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringModulus::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>(update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringModulus::setup(int vflag)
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

void FixSpinSpringModulus::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringModulus::post_force(int /*vflag*/)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  espring = 0.0;
  if (!sp || !fm) return;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;

    const double sx = sp[i][0] * sp[i][3];
    const double sy = sp[i][1] * sp[i][3];
    const double sz = sp[i][2] * sp[i][3];
    const double smag = sqrt(sx*sx + sy*sy + sz*sz);
    const double dmod = smag - s0;

    // U = 1/2 k (|S|-S0)^2
    espring += 0.5 * k * dmod * dmod;

    // Fm = -dU/dS = -k (|S|-S0) * S/|S|
    double fmi[3] = {0.0, 0.0, 0.0};
    compute_single_spin_field(i,fmi);
    fm[i][0] += fmi[0];
    fm[i][1] += fmi[1];
    fm[i][2] += fmi[2];
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringModulus::compute_single_spin_field(int i, double *fmi)
{
  double **sp = atom->sp;
  if (!(atom->mask[i] & groupbit)) return;

  const double sx = sp[i][0] * sp[i][3];
  const double sy = sp[i][1] * sp[i][3];
  const double sz = sp[i][2] * sp[i][3];
  const double smag = sqrt(sx*sx + sy*sy + sz*sz);
  if (smag <= 0.0) return;

  // Fm = -dU/dS = -k (|S|-S0) * S/|S|
  const double pref = -k * (smag - s0) / smag;
  fmi[0] += pref * sx;
  fmi[1] += pref * sy;
  fmi[2] += pref * sz;
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringModulus::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringModulus::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   energy of spin modulus spring
------------------------------------------------------------------------- */

double FixSpinSpringModulus::compute_scalar()
{
  double all;
  MPI_Allreduce(&espring,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}

/* ----------------------------------------------------------------------
   memory usage of local atom-based array
------------------------------------------------------------------------- */

double FixSpinSpringModulus::memory_usage()
{
  return 0.0;
}
