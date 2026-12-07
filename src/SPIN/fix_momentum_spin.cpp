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

#include "fix_momentum_spin.h"

#include "atom.h"
#include "error.h"
#include "group.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixMomentumSpin::FixMomentumSpin(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg < 4) error->all(FLERR,"Illegal fix momentum/spin command");
  if (!atom->sp_flag)
    error->all(FLERR,"Fix momentum/spin requires atom style with spin attributes");

  nevery = utils::inumeric(FLERR,arg[3],false,lmp);
  if (nevery <= 0) error->all(FLERR,"Illegal fix momentum/spin command");

  dynamic = linear = angular = rescale = 0;

  int iarg = 4;
  while (iarg < narg) {
    if (strcmp(arg[iarg],"linear") == 0) {
      if (iarg+4 > narg) error->all(FLERR,"Illegal fix momentum/spin command");
      linear = 1;
      xflag = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      yflag = utils::inumeric(FLERR,arg[iarg+2],false,lmp);
      zflag = utils::inumeric(FLERR,arg[iarg+3],false,lmp);
      iarg += 4;
    } else if (strcmp(arg[iarg],"angular") == 0) {
      angular = 1;
      iarg += 1;
    } else if (strcmp(arg[iarg],"rescale") == 0) {
      rescale = 1;
      iarg += 1;
    } else error->all(FLERR,"Illegal fix momentum/spin command");
  }

  if (linear == 0 && angular == 0)
    error->all(FLERR,"Illegal fix momentum/spin command");

  if (linear)
    if (xflag < 0 || xflag > 1 || yflag < 0 || yflag > 1 || zflag < 0 || zflag > 1)
      error->all(FLERR,"Illegal fix momentum/spin command");

  dynamic_group_allow = 1;
}

/* ---------------------------------------------------------------------- */

int FixMomentumSpin::setmask()
{
  int mask = 0;
  mask |= END_OF_STEP;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixMomentumSpin::init()
{
  if (group->dynamic[igroup]) dynamic = 1;
  spin_xcm(groupbit,masstotal,nullptr);
  if (!dynamic && masstotal == 0.0)
    error->all(FLERR,"Fix momentum/spin group has no active spins");
}

/* ---------------------------------------------------------------------- */

void FixMomentumSpin::end_of_step()
{
  double **s = atom->s_real;
  double **s_dot = atom->v_s;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  if (dynamic) spin_xcm(groupbit,masstotal,nullptr);

  if (masstotal == 0.0) return;

  double ekin_old = 0.0;
  if (rescale) ekin_old = spin_ke(groupbit);

  if (linear) {
    double vcm[3];
    spin_vcm(groupbit,masstotal,vcm);
    for (int i = 0; i < nlocal; i++) {
      if ((mask[i] & groupbit) && spin_active(i)) {
        if (xflag) s_dot[i][0] -= vcm[0];
        if (yflag) s_dot[i][1] -= vcm[1];
        if (zflag) s_dot[i][2] -= vcm[2];
      }
    }
  }

  if (angular) {
    double xcm[3], angmom[3], inertia[3][3], omega[3];
    spin_xcm(groupbit,masstotal,xcm);
    spin_angmom_inertia(groupbit,xcm,angmom,inertia);
    group->omega(angmom,inertia,omega);

    for (int i = 0; i < nlocal; i++) {
      if ((mask[i] & groupbit) && spin_active(i)) {
        const double dx = s[i][0] - xcm[0];
        const double dy = s[i][1] - xcm[1];
        const double dz = s[i][2] - xcm[2];
        s_dot[i][0] -= omega[1]*dz - omega[2]*dy;
        s_dot[i][1] -= omega[2]*dx - omega[0]*dz;
        s_dot[i][2] -= omega[0]*dy - omega[1]*dx;
      }
    }
  }

  if (rescale) {
    double factor = 1.0;
    const double ekin_new = spin_ke(groupbit);
    if (ekin_new != 0.0) factor = sqrt(ekin_old / ekin_new);
    for (int i = 0; i < nlocal; i++) {
      if ((mask[i] & groupbit) && spin_active(i)) {
        s_dot[i][0] *= factor;
        s_dot[i][1] *= factor;
        s_dot[i][2] *= factor;
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

int FixMomentumSpin::spin_active(int i) const
{
  double *is_spin = atom->is_spin;
  double **sp = atom->sp;
  if (is_spin) return is_spin[i] > 0.5;
  return sp[i][3] > 0.0;
}

/* ---------------------------------------------------------------------- */

void FixMomentumSpin::spin_xcm(int bit, double &mtot, double xcm[3]) const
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
  if (xcm) {
    if (mtot > 0.0) {
      xcm[0] = global[0] / mtot;
      xcm[1] = global[1] / mtot;
      xcm[2] = global[2] / mtot;
    } else {
      xcm[0] = xcm[1] = xcm[2] = 0.0;
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixMomentumSpin::spin_vcm(int bit, double mtot, double vcm[3]) const
{
  double **s_dot = atom->v_s;
  double *s_mass = atom->s_mass;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  double local[3] = {0.0, 0.0, 0.0};
  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & bit) && spin_active(i) && s_mass[i] > 0.0) {
      local[0] += s_mass[i] * s_dot[i][0];
      local[1] += s_mass[i] * s_dot[i][1];
      local[2] += s_mass[i] * s_dot[i][2];
    }
  }

  double global[3];
  MPI_Allreduce(local,global,3,MPI_DOUBLE,MPI_SUM,world);
  if (mtot > 0.0) {
    vcm[0] = global[0] / mtot;
    vcm[1] = global[1] / mtot;
    vcm[2] = global[2] / mtot;
  } else {
    vcm[0] = vcm[1] = vcm[2] = 0.0;
  }
}

/* ---------------------------------------------------------------------- */

void FixMomentumSpin::spin_angmom_inertia(int bit, const double xcm[3], double angmom[3],
                                          double inertia[3][3]) const
{
  double **s = atom->s_real;
  double **s_dot = atom->v_s;
  double *s_mass = atom->s_mass;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  double l_local[3] = {0.0, 0.0, 0.0};
  double i_local[3][3];
  for (int m = 0; m < 3; m++)
    for (int n = 0; n < 3; n++)
      i_local[m][n] = 0.0;

  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & bit) && spin_active(i) && s_mass[i] > 0.0) {
      const double massone = s_mass[i];
      const double dx = s[i][0] - xcm[0];
      const double dy = s[i][1] - xcm[1];
      const double dz = s[i][2] - xcm[2];

      l_local[0] += massone * (dy*s_dot[i][2] - dz*s_dot[i][1]);
      l_local[1] += massone * (dz*s_dot[i][0] - dx*s_dot[i][2]);
      l_local[2] += massone * (dx*s_dot[i][1] - dy*s_dot[i][0]);

      i_local[0][0] += massone * (dy*dy + dz*dz);
      i_local[1][1] += massone * (dx*dx + dz*dz);
      i_local[2][2] += massone * (dx*dx + dy*dy);
      i_local[0][1] -= massone * dx * dy;
      i_local[1][2] -= massone * dy * dz;
      i_local[0][2] -= massone * dx * dz;
    }
  }
  i_local[1][0] = i_local[0][1];
  i_local[2][1] = i_local[1][2];
  i_local[2][0] = i_local[0][2];

  MPI_Allreduce(l_local,angmom,3,MPI_DOUBLE,MPI_SUM,world);
  MPI_Allreduce(&i_local[0][0],&inertia[0][0],9,MPI_DOUBLE,MPI_SUM,world);
}

/* ---------------------------------------------------------------------- */

double FixMomentumSpin::spin_ke(int bit) const
{
  double **s_dot = atom->v_s;
  double *s_mass = atom->s_mass;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  double ke_local = 0.0;
  for (int i = 0; i < nlocal; i++) {
    if ((mask[i] & bit) && spin_active(i) && s_mass[i] > 0.0)
      ke_local += s_mass[i] * (s_dot[i][0]*s_dot[i][0] +
                               s_dot[i][1]*s_dot[i][1] +
                               s_dot[i][2]*s_dot[i][2]);
  }

  double ke_global = 0.0;
  MPI_Allreduce(&ke_local,&ke_global,1,MPI_DOUBLE,MPI_SUM,world);
  return ke_global;
}
