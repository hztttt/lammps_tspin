// clang-format off
/* ----------------------------------------------------------------------
   Uniform Zeeman field on spins in eV/mu_B units (see header).
------------------------------------------------------------------------- */

#include "fix_zeeman_ev.h"

#include "atom.h"
#include "error.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixZeemanEv::FixZeemanEv(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg)
{
  if (narg != 7)
    error->all(FLERR,"Illegal fix zeeman/ev command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;

  Bfield = utils::numeric(FLERR,arg[3],false,lmp);
  nx = utils::numeric(FLERR,arg[4],false,lmp);
  ny = utils::numeric(FLERR,arg[5],false,lmp);
  nz = utils::numeric(FLERR,arg[6],false,lmp);
  double n = sqrt(nx*nx + ny*ny + nz*nz);
  if (n > 0.0) { nx /= n; ny /= n; nz /= n; }

  ezeeman = 0.0;
}

/* ---------------------------------------------------------------------- */

int FixZeemanEv::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixZeemanEv::init() {}

/* ---------------------------------------------------------------------- */

void FixZeemanEv::setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixZeemanEv::post_force(int /*vflag*/)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  ezeeman = 0.0;
  if (!sp || !fm) return;

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      double sx = sp[i][0]*sp[i][3];
      double sy = sp[i][1]*sp[i][3];
      double sz = sp[i][2]*sp[i][3];
      ezeeman += -Bfield * (sx*nx + sy*ny + sz*nz);
      // fm = -dE/ds = +B n_hat
      double fmi[3] = {0.0, 0.0, 0.0};
      compute_single_spin_field(i,fmi);
      fm[i][0] += fmi[0];
      fm[i][1] += fmi[1];
      fm[i][2] += fmi[2];
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixZeemanEv::compute_single_spin_field(int i, double *fmi)
{
  if (!(atom->mask[i] & groupbit)) return;

  // fm = -dE/ds = +B n_hat  (independent of |S|)
  fmi[0] += Bfield*nx;
  fmi[1] += Bfield*ny;
  fmi[2] += Bfield*nz;
}

/* ---------------------------------------------------------------------- */

double FixZeemanEv::compute_scalar()
{
  double all;
  MPI_Allreduce(&ezeeman,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}
