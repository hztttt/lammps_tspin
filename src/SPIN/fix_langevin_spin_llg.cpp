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

#include "fix_langevin_spin_llg.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "modify.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

FixLangevinSpinLLG::FixLangevinSpinLLG(LAMMPS *lmp, int narg, char **arg) :
    FixLangevinSpinLLG(lmp, narg, arg, true)
{
}

FixLangevinSpinLLG::FixLangevinSpinLLG(LAMMPS *lmp, int narg, char **arg, bool parse) :
    FixLangevinSpinBase(lmp, narg, arg), alpha(0.0), transverse_sigma(0.0)
{
  // Keep the synchronous stream separate from the original ST bath stream.
  seed_offset = 571;
  if (!parse) return;

  if (narg < 6) utils::missing_cmd_args(FLERR, "fix langevin/spin/llg", error);
  if (narg > 6) error->all(FLERR, 6, "Unexpected argument to fix langevin/spin/llg");

  temp = utils::numeric(FLERR, arg[3], false, lmp);
  alpha = utils::numeric(FLERR, arg[4], false, lmp);
  seed = utils::inumeric(FLERR, arg[5], false, lmp);
  if (temp < 0.0) error->all(FLERR, 3, "Fix langevin/spin/llg temperature must be >= 0");
  if (alpha < 0.0) error->all(FLERR, 4, "Fix langevin/spin/llg damping must be >= 0");
  if (seed <= 0) error->all(FLERR, 5, "Fix langevin/spin/llg seed must be > 0");
}

void FixLangevinSpinLLG::init()
{
  if (modify->get_fix_by_style("^nve/spin/llg$").empty())
    error->all(FLERR, Error::NOLASTLINE,
               "Fix langevin/spin/llg requires fix nve/spin/llg, which applies it");
}

void *FixLangevinSpinLLG::extract(const char *str, int &dim)
{
  dim = 0;
  if (strcmp(str, "temp") == 0) return &temp;
  if (strcmp(str, "alpha") == 0) return &alpha;
  if (strcmp(str, "seed") == 0) return &seed;
  return nullptr;
}

void FixLangevinSpinLLG::reset_transverse_noise(double hbar, double dt)
{
  transverse_sigma = (alpha > 0.0 && temp > 0.0) ?
      sqrt(2.0 * alpha * force->boltz * temp / (hbar * dt)) : 0.0;
}

double FixLangevinSpinLLG::transverse_noise(int integration_groupbit, double dt, double dtv,
                                         std::vector<double> &fm_rand)
{
  const double sigma = transverse_sigma * sqrt(dtv / dt);
  const int nlocal = atom->nlocal;
  const int *mask = atom->mask;
  fm_rand.assign(3 * static_cast<size_t>(nlocal), 0.0);
  if (sigma <= 0.0) return sigma;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & integration_groupbit) || !(mask[i] & groupbit)) continue;
    for (int d = 0; d < 3; d++) fm_rand[3 * static_cast<size_t>(i) + d] = sigma * gaussian();
  }
  return sigma;
}
