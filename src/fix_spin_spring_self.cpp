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
   Contributing author: Magnetic spin spring fix
------------------------------------------------------------------------- */

#include "fix_spin_spring_self.h"

#include "atom.h"
#include "error.h"
#include "memory.h"
#include "respa.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixSpinSpringSelf::FixSpinSpringSelf(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg),
  soriginal(nullptr)
{
  if ((narg < 4) || (narg > 4))
    error->all(FLERR,"Illegal fix spring/spin command");

  restart_peratom = 1;
  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  respa_level_support = 1;

  k = utils::numeric(FLERR,arg[3],false,lmp);
  if (k <= 0.0) error->all(FLERR,"Illegal fix spring/spin command");

  // perform initial allocation of atom-based array
  // register with Atom class

  soriginal = nullptr;
  FixSpinSpringSelf::grow_arrays(atom->nmax);
  atom->add_callback(Atom::GROW);
  atom->add_callback(Atom::RESTART);

  // soriginal = initial spin vectors of atoms

  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  if (sp) {
    for (int i = 0; i < nlocal; i++) {
      if (mask[i] & groupbit) {
        soriginal[i][0] = sp[i][0] * sp[i][3]; // store original spin vector scaled by spin magnitude
        soriginal[i][1] = sp[i][1] * sp[i][3];
        soriginal[i][2] = sp[i][2] * sp[i][3];
      } else {
        soriginal[i][0] = soriginal[i][1] = soriginal[i][2] = 0.0;
      }
    }
  }

  espring = 0.0;
}

/* ---------------------------------------------------------------------- */

FixSpinSpringSelf::~FixSpinSpringSelf()
{
  // unregister callbacks to this fix from Atom class
  atom->delete_callback(id,Atom::GROW);
  atom->delete_callback(id,Atom::RESTART);
  // delete locally stored array
  memory->destroy(soriginal);
}

/* ---------------------------------------------------------------------- */

int FixSpinSpringSelf::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringSelf::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>( update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringSelf::setup(int vflag)
{
  if (utils::strmatch(update->integrate_style,"^verlet"))
    post_force(vflag);
  else {
    (dynamic_cast<Respa *>( update->integrate))->copy_flevel_f(ilevel_respa);
    post_force_respa(vflag,ilevel_respa,0);
    (dynamic_cast<Respa *>( update->integrate))->copy_f_flevel(ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringSelf::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringSelf::post_force(int /*vflag*/)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  double dx, dy, dz;
  double torque[3];

  espring = 0.0;

  if (!sp || !fm) return;

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      // displacement of spin from original orientation
      dx = sp[i][0] * sp[i][3] - soriginal[i][0];
      dy = sp[i][1] * sp[i][3] - soriginal[i][1];
      dz = sp[i][2] * sp[i][3] - soriginal[i][2];
      // apply spring restoring torque (similar to Hookian spring on spin)
      // torque proportional to displacement: tau = -k * delta_s
      torque[0] = -k * dx;
      torque[1] = -k * dy;
      torque[2] = -k * dz;
      // add to magnetic force
      double fmi[3] = {0.0, 0.0, 0.0};
      compute_single_spin_field(i,fmi);
      fm[i][0] += fmi[0];
      fm[i][1] += fmi[1];
      fm[i][2] += fmi[2];
      // spring energy: E = 0.5 * k * (dx^2 + dy^2 + dz^2)
      espring += k * (dx*dx + dy*dy + dz*dz);
    }
  }
  espring *= 0.5;
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringSelf::compute_single_spin_field(int i, double *fmi)
{
  double **sp = atom->sp;
  if (!(atom->mask[i] & groupbit)) return;

  const double dx = sp[i][0] * sp[i][3] - soriginal[i][0];
  const double dy = sp[i][1] * sp[i][3] - soriginal[i][1];
  const double dz = sp[i][2] * sp[i][3] - soriginal[i][2];

  fmi[0] += -k * dx;
  fmi[1] += -k * dy;
  fmi[2] += -k * dz;
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringSelf::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpinSpringSelf::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ----------------------------------------------------------------------
   energy of spin spring
------------------------------------------------------------------------- */

double FixSpinSpringSelf::compute_scalar()
{
  double all;
  MPI_Allreduce(&espring,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}

/* ----------------------------------------------------------------------
   memory usage of local atom-based array
------------------------------------------------------------------------- */

double FixSpinSpringSelf::memory_usage()
{
  double bytes = (double)atom->nmax*3 * sizeof(double);
  return bytes;
}

/* ----------------------------------------------------------------------
   allocate atom-based array
------------------------------------------------------------------------- */

void FixSpinSpringSelf::grow_arrays(int nmax)
{
  memory->grow(soriginal,nmax,3,"fix_spring/spin:soriginal");
}

/* ----------------------------------------------------------------------
   copy values within local atom-based array
------------------------------------------------------------------------- */

void FixSpinSpringSelf::copy_arrays(int i, int j, int /*delflag*/)
{
  soriginal[j][0] = soriginal[i][0];
  soriginal[j][1] = soriginal[i][1];
  soriginal[j][2] = soriginal[i][2];
}

/* ----------------------------------------------------------------------
   pack values in local atom-based array for exchange with another proc
------------------------------------------------------------------------- */

int FixSpinSpringSelf::pack_exchange(int i, double *buf)
{
  buf[0] = soriginal[i][0];
  buf[1] = soriginal[i][1];
  buf[2] = soriginal[i][2];
  return 3;
}

/* ----------------------------------------------------------------------
   unpack values in local atom-based array from exchange with another proc
------------------------------------------------------------------------- */

int FixSpinSpringSelf::unpack_exchange(int nlocal, double *buf)
{
  soriginal[nlocal][0] = buf[0];
  soriginal[nlocal][1] = buf[1];
  soriginal[nlocal][2] = buf[2];
  return 3;
}

/* ----------------------------------------------------------------------
   pack values in local atom-based arrays for restart file
------------------------------------------------------------------------- */

int FixSpinSpringSelf::pack_restart(int i, double *buf)
{
  // pack buf[0] this way because other fixes unpack it
  buf[0] = 4;
  buf[1] = soriginal[i][0];
  buf[2] = soriginal[i][1];
  buf[3] = soriginal[i][2];
  return 4;
}

/* ----------------------------------------------------------------------
   unpack values from atom->extra array to restart the fix
------------------------------------------------------------------------- */

void FixSpinSpringSelf::unpack_restart(int nlocal, int nth)
{
  double **extra = atom->extra;
  // skip to Nth set of extra values
  // unpack the Nth first values this way because other fixes pack them
  int m = 0;
  for (int i = 0; i < nth; i++) m += static_cast<int> (extra[nlocal][m]);
  m++;
  soriginal[nlocal][0] = extra[nlocal][m++];
  soriginal[nlocal][1] = extra[nlocal][m++];
  soriginal[nlocal][2] = extra[nlocal][m++];
}

/* ----------------------------------------------------------------------
   maxsize of any atom's restart data
------------------------------------------------------------------------- */

int FixSpinSpringSelf::maxsize_restart()
{
  return 4;
}

/* ----------------------------------------------------------------------
   size of atom nlocal's restart data
------------------------------------------------------------------------- */

int FixSpinSpringSelf::size_restart(int /*nlocal*/)
{
  return 4;
}
