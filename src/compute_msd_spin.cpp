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

#include "compute_msd_spin.h"

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "fix_store.h"
#include "group.h"
#include "modify.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

ComputeMSDSpin::ComputeMSDSpin(LAMMPS *lmp, int narg, char **arg) 
  : Compute(lmp, narg, arg), id_fix(nullptr)
{
  if (narg < 3) error->all(FLERR, "Illegal compute msd/spin command");

  vector_flag = 1;
  size_vector = 4;
  extvector = 0;
  create_attribute = 1;
  dynamic_group_allow = 0;

  // optional args
  avflag = 0;

  int iarg = 3;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "average") == 0) {
      if (iarg + 2 > narg) error->all(FLERR, "Illegal compute msd/spin command");
      avflag = utils::logical(FLERR, arg[iarg + 1], false, lmp);
      iarg += 2;
    } else
      error->all(FLERR, "Illegal compute msd/spin command");
  }

  if (group->dynamic[igroup])
    error->all(FLERR, "Compute {} is not compatible with dynamic groups", style);

  // Check that atom style supports spins
  if (!atom->sp_flag)
    error->all(FLERR, "Compute msd/spin requires atom style spin");

  // create a new fix STORE style for reference spin vectors
  // id = compute-ID + COMPUTE_STORE_SPIN, fix group = compute group
  // storage: 3 components per atom for spin vector (sx, sy, sz)

  id_fix = utils::strdup(id + std::string("_COMPUTE_STORE_SPIN"));
  fix = dynamic_cast<FixStore *>(
      modify->add_fix(fmt::format("{} {} STORE peratom 1 3", id_fix, group->names[igroup])));

  // calculate initial spin vectors for fix store array
  // skip if reset from restart file

  if (fix->restart_reset)
    fix->restart_reset = 0;
  else {
    double **sp_original = fix->astore;

    double **sp = atom->sp;
    int *mask = atom->mask;
    int nlocal = atom->nlocal;

    for (int i = 0; i < nlocal; i++)
      if (mask[i] & groupbit) {
        sp_original[i][0] = sp[i][0] * sp[i][3]; // store original spin vector scaled by spin magnitude
        sp_original[i][1] = sp[i][1] * sp[i][3];
        sp_original[i][2] = sp[i][2] * sp[i][3];
      } else {
        sp_original[i][0] = sp_original[i][1] = sp_original[i][2] = 0.0;
      }

    // initialize counter for average spins if requested
    naverage = 0;
  }

  // displacement vector: [msd_x, msd_y, msd_z, total_msd]
  vector = new double[size_vector];
}

/* ---------------------------------------------------------------------- */

ComputeMSDSpin::~ComputeMSDSpin()
{
  // check nfix in case all fixes have already been deleted

  if (modify->nfix) modify->delete_fix(id_fix);

  delete[] id_fix;
  delete[] vector;
}

/* ---------------------------------------------------------------------- */

void ComputeMSDSpin::init()
{
  // set fix which stores reference spin coords

  fix = dynamic_cast<FixStore *>(modify->get_fix_by_id(id_fix));
  if (!fix) error->all(FLERR, "Could not find compute msd/spin fix with ID {}", id_fix);

  // Check atom style again
  if (!atom->sp_flag)
    error->all(FLERR, "Compute msd/spin requires atom style spin");

  // nmsd = # of atoms in group

  nmsd = group->count(igroup);
}

/* ---------------------------------------------------------------------- */

void ComputeMSDSpin::compute_vector()
{
  invoked_vector = update->ntimestep;

  // reference spin vectors are stored by fix
  double **sp_original = fix->astore;

  // current spin vectors
  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  double dsx, dsy, dsz;
  double msd[4];
  msd[0] = msd[1] = msd[2] = msd[3] = 0.0;

  // update number of averages if requested
  double navfac;
  if (avflag) {
    naverage++;
    navfac = 1.0 / (naverage + 1);
  }

  // Calculate spin MSD
  // MSD for spin is defined as the squared change in spin vector components
  // MSD_spin = < (s_i(t) - s_i(0))^2 >
  // where s_i is the spin vector for atom i
  //
  // This accounts for spin precession and rotation:
  // - If spin rotates but maintains magnitude, components change
  // - MSD captures the magnitude of directional change

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      
      // use running average spin for reference if requested
      if (avflag) {
        sp_original[i][0] = (sp_original[i][0] * naverage + sp[i][0] * sp[i][3]) * navfac;
        sp_original[i][1] = (sp_original[i][1] * naverage + sp[i][1] * sp[i][3]) * navfac;
        sp_original[i][2] = (sp_original[i][2] * naverage + sp[i][2] * sp[i][3]) * navfac;
      }

      // spin displacement: difference between current and reference spin
      dsx = sp[i][0] * sp[i][3] - sp_original[i][0];
      dsy = sp[i][1] * sp[i][3] - sp_original[i][1];
      dsz = sp[i][2] * sp[i][3] - sp_original[i][2];

      // accumulate component-wise MSD
      msd[0] += dsx * dsx;
      msd[1] += dsy * dsy;
      msd[2] += dsz * dsz;
      msd[3] += dsx * dsx + dsy * dsy + dsz * dsz;
    }
  }

  // MPI reduction: gather results from all processors
  MPI_Allreduce(msd, vector, 4, MPI_DOUBLE, MPI_SUM, world);

  // Normalize by number of spins in group
  if (nmsd) {
    vector[0] /= nmsd;
    vector[1] /= nmsd;
    vector[2] /= nmsd;
    vector[3] /= nmsd;
  }
}

/* ----------------------------------------------------------------------
   initialize one atom's storage values, called when atom is created
------------------------------------------------------------------------- */

void ComputeMSDSpin::set_arrays(int i)
{
  double **sp_original = fix->astore;
  double **sp = atom->sp;
  sp_original[i][0] = sp[i][0] * sp[i][3]; // store original spin vector scaled by spin magnitude
  sp_original[i][1] = sp[i][1] * sp[i][3];
  sp_original[i][2] = sp[i][2] * sp[i][3];
}
