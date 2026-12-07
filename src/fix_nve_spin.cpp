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

#include "fix_nve_spin.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "respa.h"
#include "update.h"

#include <cmath>
#include <iostream>
using namespace LAMMPS_NS;
using namespace FixConst;
using namespace std;
/* ---------------------------------------------------------------------- */

FixNVESpin::FixNVESpin(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg < 3)
    error->all(FLERR,"Illegal fix nve/spin command");

  if (!atom->sp_flag)
    error->all(FLERR,"Fix nve/spin requires atom style with spin attributes");

  dynamic_group_allow = 1;
  time_integrate = 1;
  lattice_flag = 1;
  spin_flag = 1;

  int iarg = 3;
  while (iarg < narg) {
    if (strcmp(arg[iarg],"lattice_flag") == 0) {
      lattice_flag = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg],"spin_flag") == 0) {
      spin_flag = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else {
      error->all(FLERR,"Illegal fix nve/spin command");
    }
  }
}

/* ---------------------------------------------------------------------- */

int FixNVESpin::setmask()
{
  int mask = 0;
  mask |= INITIAL_INTEGRATE;
  mask |= FINAL_INTEGRATE;
  mask |= INITIAL_INTEGRATE_RESPA;
  mask |= FINAL_INTEGRATE_RESPA;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixNVESpin::init()
{
  dtv = update->dt;
  dtf = 0.5 * update->dt * force->ftm2v;

  if (utils::strmatch(update->integrate_style,"^respa"))
    step_respa = (dynamic_cast<Respa *>( update->integrate))->step;
}

/* ----------------------------------------------------------------------
   allow for both per-type and per-atom mass
------------------------------------------------------------------------- */

void FixNVESpin::initial_integrate(int /*vflag*/)
{
  double dtfm;

  // update v and x of atoms in group

  double **x = atom->x;
  double **v = atom->v;
  double **f = atom->f;
  double **sp = atom->sp;
  double *rmass = atom->rmass;
  double *mass = atom->mass;
  int *type = atom->type;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  if (lattice_flag) {
    if (rmass) {
      for (int i = 0; i < nlocal; i++)
        if (mask[i] & groupbit) {
          dtfm = dtf / rmass[i];
          v[i][0] += dtfm * f[i][0];
          v[i][1] += dtfm * f[i][1];
          v[i][2] += dtfm * f[i][2];

          x[i][0] += dtv * v[i][0];
          x[i][1] += dtv * v[i][1];
          x[i][2] += dtv * v[i][2];
        }

    } else {
      for (int i = 0; i < nlocal; i++)
        if (mask[i] & groupbit) {
          dtfm = dtf / mass[type[i]];
          v[i][0] += dtfm * f[i][0];
          v[i][1] += dtfm * f[i][1];
          v[i][2] += dtfm * f[i][2];

          x[i][0] += dtv * v[i][0];
          x[i][1] += dtv * v[i][1];
          x[i][2] += dtv * v[i][2];
        }
    }
  }

  double **s = atom->s_real;
  double **s_dot = atom->v_s;
  double **fm = atom->fm;
  double *s_mass = atom->s_mass;
  double *is_spin = atom->is_spin;

  if (spin_flag) {
    for (int i = 0; i < nlocal; i++) {
      if (mask[i] & groupbit) {
        const int spin_active = is_spin ? (is_spin[i] > 0.5) : (sp[i][3] > 0.0);
        if (spin_active && s_mass[i] > 0.0) {
          const double dtfsm = dtf / s_mass[i];
          s_dot[i][0] += dtfsm * fm[i][0];
          s_dot[i][1] += dtfsm * fm[i][1];
          s_dot[i][2] += dtfsm * fm[i][2];

          s[i][0] += dtv * s_dot[i][0];
          s[i][1] += dtv * s_dot[i][1];
          s[i][2] += dtv * s_dot[i][2];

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
  }
}

/* ---------------------------------------------------------------------- */

void FixNVESpin::final_integrate()
{
  double dtfm;

  // update v of atoms in group

  double **v = atom->v;
  double **f = atom->f;
  double *rmass = atom->rmass;
  double *mass = atom->mass;
  int *type = atom->type;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  if (lattice_flag) {
    if (rmass) {
      for (int i = 0; i < nlocal; i++)
        if (mask[i] & groupbit) {
          dtfm = dtf / rmass[i];
          v[i][0] += dtfm * f[i][0];
          v[i][1] += dtfm * f[i][1];
          v[i][2] += dtfm * f[i][2];

        }

    } else {
      for (int i = 0; i < nlocal; i++)
        if (mask[i] & groupbit) {
          dtfm = dtf / mass[type[i]];
          v[i][0] += dtfm * f[i][0];
          v[i][1] += dtfm * f[i][1];
          v[i][2] += dtfm * f[i][2];

        }
    }
  }

  double **sp = atom->sp;
  double **s_dot = atom->v_s;
  double **fm = atom->fm;
  double *s_mass = atom->s_mass;
  double *is_spin = atom->is_spin;

  if (spin_flag) {
    for (int i = 0; i < nlocal; i++) {
      if (mask[i] & groupbit) {
        const int spin_active = is_spin ? (is_spin[i] > 0.5) : (sp[i][3] > 0.0);
        if (spin_active && s_mass[i] > 0.0) {
          const double dtfsm = dtf / s_mass[i];
          s_dot[i][0] += dtfsm * fm[i][0];
          s_dot[i][1] += dtfsm * fm[i][1];
          s_dot[i][2] += dtfsm * fm[i][2];
        }
      }
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixNVESpin::initial_integrate_respa(int vflag, int ilevel, int /*iloop*/)
{
  dtv = step_respa[ilevel];
  dtf = 0.5 * step_respa[ilevel] * force->ftm2v;


  // innermost level - NVE update of v and x
  // all other levels - NVE update of v

  if (ilevel == 0) initial_integrate(vflag);
  else final_integrate();
}

/* ---------------------------------------------------------------------- */

void FixNVESpin::final_integrate_respa(int ilevel, int /*iloop*/)
{
  dtf = 0.5 * step_respa[ilevel] * force->ftm2v;
  final_integrate();
}

/* ---------------------------------------------------------------------- */

void FixNVESpin::reset_dt()
{
  dtv = update->dt;
  dtf = 0.5 * update->dt * force->ftm2v;
}
