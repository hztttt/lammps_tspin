// clang-format off
/* ----------------------------------------------------------------------
   Einstein springs tethered to box-scaled reference sites (see .h)
------------------------------------------------------------------------- */

#include "fix_spring_box.h"

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "memory.h"

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixSpringBox::FixSpringBox(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg), lamda0(nullptr)
{
  if (narg != 4) error->all(FLERR,"Illegal fix spring/box command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  virial_global_flag = 1;
  thermo_energy = thermo_virial = 1;

  k = utils::numeric(FLERR,arg[3],false,lmp);

  maxid = static_cast<int>(atom->natoms);
  memory->create(lamda0, maxid + 1, 3, "spring/box:lamda0");
  recorded = 0;
  espring = 0.0;
}

/* ---------------------------------------------------------------------- */

FixSpringBox::~FixSpringBox()
{
  memory->destroy(lamda0);
}

/* ---------------------------------------------------------------------- */

int FixSpringBox::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSpringBox::init() {}

void FixSpringBox::record_sites()
{
  // store fixed fractional coords of group atoms (current box), indexed by tag
  double **x = atom->x;
  tagint *tag = atom->tag;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  double lamda[3];
  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      int id = static_cast<int>(tag[i]);
      domain->x2lamda(x[i], lamda);
      lamda0[id][0] = lamda[0];
      lamda0[id][1] = lamda[1];
      lamda0[id][2] = lamda[2];
    }
  }
  recorded = 1;
}

void FixSpringBox::setup(int vflag)
{
  if (!recorded) record_sites();
  post_force(vflag);
}

void FixSpringBox::min_setup(int vflag)
{
  if (!recorded) record_sites();
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixSpringBox::post_force(int vflag)
{
  double **x = atom->x;
  double **f = atom->f;
  tagint *tag = atom->tag;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  v_init(vflag);
  double site[3], d[3];
  espring = 0.0;

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      int id = static_cast<int>(tag[i]);
      domain->lamda2x(lamda0[id], site);     // current box-scaled site
      d[0] = x[i][0] - site[0];
      d[1] = x[i][1] - site[1];
      d[2] = x[i][2] - site[2];
      domain->minimum_image(d);
      double fx = -k * d[0], fy = -k * d[1], fz = -k * d[2];
      f[i][0] += fx;
      f[i][1] += fy;
      f[i][2] += fz;
      espring += k * (d[0]*d[0] + d[1]*d[1] + d[2]*d[2]);
      // internal virial of the spring (translationally invariant: d (x) f)
      if (vflag) {
        virial[0] += d[0]*fx;
        virial[1] += d[1]*fy;
        virial[2] += d[2]*fz;
        virial[3] += d[0]*fy;
        virial[4] += d[0]*fz;
        virial[5] += d[1]*fz;
      }
    }
  }
  espring *= 0.5;
}

/* ---------------------------------------------------------------------- */

void FixSpringBox::min_post_force(int vflag) { post_force(vflag); }

/* ---------------------------------------------------------------------- */

double FixSpringBox::compute_scalar()
{
  double all;
  MPI_Allreduce(&espring, &all, 1, MPI_DOUBLE, MPI_SUM, world);
  return all;
}
