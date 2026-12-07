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

#include "fix_recenter_spin.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "group.h"
#include "modify.h"
#include "respa.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixRecenterSpin::FixRecenterSpin(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg < 6) error->all(FLERR,"Illegal fix recenter/spin command");
  if (!atom->sp_flag)
    error->all(FLERR,"Fix recenter/spin requires atom style with spin attributes");

  xcom = ycom = zcom = 0.0;
  xflag = yflag = zflag = 1;
  xinitflag = yinitflag = zinitflag = 0;
  shift[0] = shift[1] = shift[2] = 0.0;
  distance = 0.0;
  scalar_flag = 1;
  vector_flag = 1;
  size_vector = 3;
  extscalar = 1;
  extvector = 1;
  global_freq = 1;
  dynamic_group_allow = 1;

  if (strcmp(arg[3],"NULL") == 0) xflag = 0;
  else if (strcmp(arg[3],"INIT") == 0) xinitflag = 1;
  else xcom = utils::numeric(FLERR,arg[3],false,lmp);
  if (strcmp(arg[4],"NULL") == 0) yflag = 0;
  else if (strcmp(arg[4],"INIT") == 0) yinitflag = 1;
  else ycom = utils::numeric(FLERR,arg[4],false,lmp);
  if (strcmp(arg[5],"NULL") == 0) zflag = 0;
  else if (strcmp(arg[5],"INIT") == 0) zinitflag = 1;
  else zcom = utils::numeric(FLERR,arg[5],false,lmp);

  group2bit = groupbit;
  int iarg = 6;
  while (iarg < narg) {
    if (strcmp(arg[iarg],"shift") == 0) {
      int igroup2 = group->find(arg[iarg+1]);
      if (igroup2 < 0) error->all(FLERR,"Could not find fix recenter/spin group ID");
      group2bit = group->bitmask[igroup2];
      iarg += 2;
    } else error->all(FLERR,"Illegal fix recenter/spin command");
  }

  double xcm[3];
  spin_xcm(groupbit,masstotal,xcm);
  if (masstotal == 0.0)
    error->all(FLERR,"Fix recenter/spin group has no active spins");
}

/* ---------------------------------------------------------------------- */

int FixRecenterSpin::setmask()
{
  int mask = 0;
  mask |= INITIAL_INTEGRATE;
  mask |= INITIAL_INTEGRATE_RESPA;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixRecenterSpin::init()
{
  int after = 0;
  int flag = 0;
  for (int i = 0; i < modify->nfix; i++) {
    if (strcmp(id,modify->fix[i]->id) == 0) after = 1;
    else if ((modify->fmask[i] & INITIAL_INTEGRATE) && after) flag = 1;
  }
  if (flag && comm->me == 0)
    error->warning(FLERR,"Fix recenter/spin should come after all other integration fixes");

  if (xinitflag || yinitflag || zinitflag) {
    double xcm[3];
    spin_xcm(groupbit,masstotal,xcm);
    xinit = xcm[0];
    yinit = xcm[1];
    zinit = xcm[2];
  }

  if (utils::strmatch(update->integrate_style,"^respa"))
    nlevels_respa = (dynamic_cast<Respa *>( update->integrate))->nlevels;
}

/* ---------------------------------------------------------------------- */

void FixRecenterSpin::initial_integrate(int /*vflag*/)
{
  const double xtarget = xinitflag ? xinit : xcom;
  const double ytarget = yinitflag ? yinit : ycom;
  const double ztarget = zinitflag ? zinit : zcom;

  double xcm[3];
  spin_xcm(groupbit,masstotal,xcm);
  if (masstotal == 0.0) return;

  double **sp = atom->sp;
  double **s = atom->s_real;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  shift[0] = xflag ? (xtarget - xcm[0]) : 0.0;
  shift[1] = yflag ? (ytarget - xcm[1]) : 0.0;
  shift[2] = zflag ? (ztarget - xcm[2]) : 0.0;
  distance = sqrt(shift[0]*shift[0] + shift[1]*shift[1] + shift[2]*shift[2]);

  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & group2bit) && spin_active(i)) {
      s[i][0] += shift[0];
      s[i][1] += shift[1];
      s[i][2] += shift[2];

      const double smag = sqrt(s[i][0]*s[i][0] + s[i][1]*s[i][1] + s[i][2]*s[i][2]);
      if (smag > 0.0) {
        sp[i][0] = s[i][0] / smag;
        sp[i][1] = s[i][1] / smag;
        sp[i][2] = s[i][2] / smag;
        sp[i][3] = smag;
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixRecenterSpin::initial_integrate_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == nlevels_respa-1) initial_integrate(vflag);
}

/* ---------------------------------------------------------------------- */

double FixRecenterSpin::compute_scalar()
{
  return distance;
}

/* ---------------------------------------------------------------------- */

double FixRecenterSpin::compute_vector(int n)
{
  return shift[n];
}

/* ---------------------------------------------------------------------- */

int FixRecenterSpin::spin_active(int i) const
{
  double *is_spin = atom->is_spin;
  double **sp = atom->sp;
  if (is_spin) return is_spin[i] > 0.5;
  return sp[i][3] > 0.0;
}

/* ---------------------------------------------------------------------- */

void FixRecenterSpin::spin_xcm(int bit, double &mtot, double xcm[3]) const
{
  double **s = atom->s_real;
  double *s_mass = atom->s_mass;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  double local[4] = {0.0, 0.0, 0.0, 0.0};
  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & bit) && spin_active(i) && s_mass[i] > 0.0) {
      local[0] += s_mass[i] * s[i][0];
      local[1] += s_mass[i] * s[i][1];
      local[2] += s_mass[i] * s[i][2];
      local[3] += s_mass[i];
    }
  }

  double global[4];
  MPI_Allreduce(local,global,4,MPI_DOUBLE,MPI_SUM,world);
  mtot = global[3];
  if (mtot > 0.0) {
    xcm[0] = global[0] / mtot;
    xcm[1] = global[1] / mtot;
    xcm[2] = global[2] / mtot;
  } else {
    xcm[0] = xcm[1] = xcm[2] = 0.0;
  }
}
