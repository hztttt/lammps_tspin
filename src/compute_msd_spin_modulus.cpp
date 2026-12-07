/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Mean squared displacement of spin modulus.
------------------------------------------------------------------------- */

#include "compute_msd_spin_modulus.h"

#include "atom.h"
#include "error.h"
#include "fix_store.h"
#include "group.h"
#include "modify.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

ComputeMSDSpinModulus::ComputeMSDSpinModulus(LAMMPS *lmp, int narg, char **arg) :
  Compute(lmp, narg, arg), id_fix(nullptr)
{
  if (narg < 3) error->all(FLERR, "Illegal compute msd/spin/mod command");

  scalar_flag = 1;
  extscalar = 0;
  create_attribute = 1;
  dynamic_group_allow = 0;

  avflag = 0;
  naverage = 0;

  int iarg = 3;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "average") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal compute msd/spin/mod command");
      avflag = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else
      error->all(FLERR, "Illegal compute msd/spin/mod command");
  }

  if (group->dynamic[igroup])
    error->all(FLERR, "Compute {} is not compatible with dynamic groups", style);

  if (!atom->sp_flag)
    error->all(FLERR, "Compute msd/spin/mod requires atom style spin");

  id_fix = utils::strdup(id + std::string("_COMPUTE_STORE_SPIN_MOD"));
  fix = dynamic_cast<FixStore *>(
      modify->add_fix(fmt::format("{} {} STORE peratom 1 1", id_fix, group->names[igroup])));

  if (fix->restart_reset)
    fix->restart_reset = 0;
  else {
    double *s_original = fix->vstore;
    double **sp = atom->sp;
    int *mask = atom->mask;
    int nlocal = atom->nlocal;

    for (int i = 0; i < nlocal; i++)
      if (mask[i] & groupbit) {
        s_original[i] = sp[i][3];
      } else {
        s_original[i] = 0.0;
      }
  }
}

/* ---------------------------------------------------------------------- */

ComputeMSDSpinModulus::~ComputeMSDSpinModulus()
{
  if (modify->nfix) modify->delete_fix(id_fix);

  delete[] id_fix;
}

/* ---------------------------------------------------------------------- */

void ComputeMSDSpinModulus::init()
{
  fix = dynamic_cast<FixStore *>(modify->get_fix_by_id(id_fix));
  if (!fix) error->all(FLERR, "Could not find compute msd/spin/mod fix with ID {}", id_fix);

  if (!atom->sp_flag)
    error->all(FLERR, "Compute msd/spin/mod requires atom style spin");

  nmsd = group->count(igroup);
}

/* ---------------------------------------------------------------------- */

double ComputeMSDSpinModulus::compute_scalar()
{
  invoked_scalar = update->ntimestep;

  double *s_original = fix->vstore;
  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  double msd = 0.0;
  double navfac = 0.0;
  if (avflag) {
    naverage++;
    navfac = 1.0 / (naverage + 1);
  }

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      const double smag = sp[i][3];

      if (avflag) s_original[i] = (s_original[i] * naverage + smag) * navfac;

      const double ds = smag - s_original[i];
      msd += ds * ds;
    }
  }

  MPI_Allreduce(&msd, &scalar, 1, MPI_DOUBLE, MPI_SUM, world);

  if (nmsd) scalar /= nmsd;
  return scalar;
}

/* ----------------------------------------------------------------------
   initialize one atom's storage value, called when atom is created
------------------------------------------------------------------------- */

void ComputeMSDSpinModulus::set_arrays(int i)
{
  double *s_original = fix->vstore;
  double **sp = atom->sp;
  s_original[i] = sp[i][3];
}
