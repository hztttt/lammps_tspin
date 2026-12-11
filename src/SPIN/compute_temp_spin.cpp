// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */
// clang-format on

/* ------------------------------------------------------------------------
   Contributing author: Zhengtao Huang (The University of Hong Kong)
                        hzt990224@gmail.com

   Configurational spin temperatures from the magnetic forces alone.  For
   any field X on the spin configurations that is independent of the
   energy E, the Boltzmann distribution gives <div X> = <X . grad E>/kT.
   - transverse (directions s_i on the unit sphere): X_i = P_i m_i, with
     P_i the projection perpendicular to s_i and m_i the sum of the
     directions of the neighbours of atom i, which does not depend on s_i:
       kT = < sum_i hbar fm_i . P_i m_i > / < 2 sum_i s_i . m_i >
     Only the components of fm perpendicular to the spins enter, which
     every SPIN style defines in the same way.  The estimator is exact for
     any energy, also one that is not linear in each spin, where the
     reading of compute spin is not.
   - longitudinal (spin vectors S_i of fix nve/spin/glsd, which samples
     exp(-E/kT) d^3S): X_i = S_i, with div X_i = 3:
       kT = < sum_i S_i . dE/dS_i > / < 3 N > = -< sum_i hbar s_i . fm_i > / < 3 N >
     with the force of the spin magnitudes as fix nve/spin/glsd uses it.
   - total: the sum of the two fields, which is again such a field: the
     ratio of the summed numerators and denominators, the temperature of
     all degrees of freedom of the spins (the transverse one without fix
     nve/spin/glsd).
   Numerators and denominators are output separately: the temperature of
   a run is the ratio of their time averages.
------------------------------------------------------------------------- */

#include "compute_temp_spin.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "fix_nve_spin_base.h"
#include "force.h"
#include "math_const.h"
#include "modify.h"
#include "neigh_list.h"
#include "neigh_request.h"
#include "neighbor.h"
#include "pair.h"
#include "spin_force.h"
#include "update.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using MathConst::MY_2PI;

/* ---------------------------------------------------------------------- */

ComputeTempSpin::ComputeTempSpin(LAMMPS *lmp, int narg, char **arg) :
    Compute(lmp, narg, arg), cutoff(0.0), cutoff_user(0), list(nullptr), glsd(nullptr)
{
  if (!atom->sp_flag) error->all(FLERR, "Compute temp/spin requires atom attribute spin");

  int iarg = 3;
  while (iarg < narg) {
    if (strcmp(arg[iarg], "cutoff") == 0) {
      if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "compute temp/spin cutoff", error);
      cutoff = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (cutoff <= 0.0) error->all(FLERR, iarg + 1, "Compute temp/spin cutoff must be > 0");
      cutoff_user = 1;
      iarg += 2;
    } else {
      error->all(FLERR, iarg, "Unknown compute temp/spin keyword: {}", arg[iarg]);
    }
  }

  vector_flag = 1;
  size_vector = 9;
  extvector = -1;
  extlist = new int[size_vector];
  for (int k = 0; k < size_vector; k++) extlist[k] = (k % 3 == 0) ? 0 : 1;
  vector = new double[size_vector];
  for (int k = 0; k < size_vector; k++) vector[k] = 0.0;
}

/* ---------------------------------------------------------------------- */

ComputeTempSpin::~ComputeTempSpin()
{
  delete[] vector;
  delete[] extlist;
}

/* ---------------------------------------------------------------------- */

void ComputeTempSpin::init()
{
  if (!cutoff_user) {
    if (!force->pair)
      error->all(FLERR, Error::NOLASTLINE,
                 "Compute temp/spin requires a pair style or the cutoff keyword");
    cutoff = force->pair->cutforce;
  }

  // the longitudinal temperature needs the force of the spin magnitudes as
  // fix nve/spin/glsd defines it

  glsd = nullptr;
  const auto fixes = modify->get_fix_by_style("^nve/spin/glsd$");
  if (!fixes.empty()) glsd = dynamic_cast<FixNVESpinBase *>(fixes.front());

  // an occasional full neighbour list; with a cutoff of the user, it must
  // contain all atoms within that distance until the next reneighbouring

  auto *req = neighbor->add_request(this, NeighConst::REQ_FULL | NeighConst::REQ_OCCASIONAL);
  if (cutoff_user) {
    if (neighbor->style == Neighbor::MULTI)
      error->all(FLERR, Error::NOLASTLINE,
                 "Compute temp/spin with the cutoff keyword requires neighbor style bin or nsq");
    req->set_cutoff_fixed(cutoff + neighbor->skin);
  }
}

/* ---------------------------------------------------------------------- */

void ComputeTempSpin::init_list(int /*id*/, NeighList *ptr)
{
  list = ptr;
}

/* ---------------------------------------------------------------------- */

void ComputeTempSpin::compute_vector()
{
  invoked_vector = update->ntimestep;

  neighbor->build_one(list);

  double **x = atom->x;
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const double hbar = force->hplanck / MY_2PI;
  const double cutsq = cutoff * cutoff;

  SpinForce *spinforce = glsd ? glsd->spin_force() : nullptr;

  // sums: transverse numerator and denominator, longitudinal numerator and denominator

  double local[4] = {0.0, 0.0, 0.0, 0.0};

  const int inum = list->inum;
  const int *ilist = list->ilist;
  const int *numneigh = list->numneigh;
  int **firstneigh = list->firstneigh;

  for (int ii = 0; ii < inum; ii++) {
    const int i = ilist[ii];
    if (!(mask[i] & groupbit) || (sp[i][3] <= 0.0)) continue;
    const double *s = sp[i];

    // sum of the neighbour directions

    double m[3] = {0.0, 0.0, 0.0};
    const int *jlist = firstneigh[i];
    for (int jj = 0; jj < numneigh[i]; jj++) {
      const int j = jlist[jj] & NEIGHMASK;
      if (sp[j][3] <= 0.0) continue;
      const double dx = x[i][0] - x[j][0];
      const double dy = x[i][1] - x[j][1];
      const double dz = x[i][2] - x[j][2];
      if (dx * dx + dy * dy + dz * dz >= cutsq) continue;
      m[0] += sp[j][0];
      m[1] += sp[j][1];
      m[2] += sp[j][2];
    }

    // fm . P m = fm . m - (s . fm)(s . m)

    const double sm = s[0] * m[0] + s[1] * m[1] + s[2] * m[2];
    const double sf = s[0] * fm[i][0] + s[1] * fm[i][1] + s[2] * fm[i][2];
    const double fmm = fm[i][0] * m[0] + fm[i][1] * m[1] + fm[i][2] * m[2];
    local[0] += hbar * (fmm - sf * sm);
    local[1] += 2.0 * sm;

    if (spinforce) {
      double ffull[3];
      spinforce->force_field(i, ffull, SpinForce::FULL);
      local[2] -= hbar * (s[0] * ffull[0] + s[1] * ffull[1] + s[2] * ffull[2]);
      local[3] += 3.0;
    }
  }

  double all[4];
  MPI_Allreduce(local, all, 4, MPI_DOUBLE, MPI_SUM, world);

  const double kb = force->boltz;
  vector[0] = (all[1] != 0.0) ? all[0] / (kb * all[1]) : 0.0;
  vector[1] = all[0] / kb;
  vector[2] = all[1];
  vector[3] = (all[3] != 0.0) ? all[2] / (kb * all[3]) : 0.0;
  vector[4] = all[2] / kb;
  vector[5] = all[3];

  // the sum of the two fields gives the temperature of all degrees of freedom

  const double num = all[0] + all[2];
  const double den = all[1] + all[3];
  vector[6] = (den != 0.0) ? num / (kb * den) : 0.0;
  vector[7] = num / kb;
  vector[8] = den;
}
