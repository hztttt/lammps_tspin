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

/* ------------------------------------------------------------------------
   Contributing author: Zhengtao Huang (The University of Hong Kong)
                        hzt990224@gmail.com

   Spin bath of the generalized Langevin spin dynamics (GLSD) integrator
   fix nve/spin/glsd: the temperature, the mobility lambda of the spin
   vectors, and the random number seed.  The fix holds parameters only;
   fix nve/spin/glsd applies the dissipation and draws the noise.

   With S the spin vector in Bohr magnetons and H = -dE/dS, the bath adds
   lambda H dt + sqrt(2 lambda kB T dt) xi to dS, the same in all three
   directions (Ma and Dudarev, Phys. Rev. B 86, 054416 (2012)), and the
   spins sample exp(-E/kT) d^3S.
------------------------------------------------------------------------- */

#include "fix_langevin_spin_glsd.h"

#include "error.h"
#include "modify.h"

#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

FixLangevinSpinGLSD::FixLangevinSpinGLSD(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), temp(-1.0), lambda(-1.0), seed(0), noise(1)
{
  if (narg < 7) utils::missing_cmd_args(FLERR, "fix langevin/spin/glsd", error);

  int iarg = 3;
  while (iarg < narg) {
    if (iarg + 2 > narg)
      utils::missing_cmd_args(FLERR, std::string("fix langevin/spin/glsd ") + arg[iarg], error);
    if (strcmp(arg[iarg], "temp") == 0) {
      temp = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (temp < 0.0) error->all(FLERR, iarg + 1, "Fix langevin/spin/glsd temp must be >= 0");
    } else if (strcmp(arg[iarg], "lambda") == 0) {
      lambda = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (lambda < 0.0) error->all(FLERR, iarg + 1, "Fix langevin/spin/glsd lambda must be >= 0");
    } else if (strcmp(arg[iarg], "seed") == 0) {
      seed = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (seed <= 0) error->all(FLERR, iarg + 1, "Fix langevin/spin/glsd seed must be > 0");
    } else if (strcmp(arg[iarg], "noise") == 0) {
      noise = utils::logical(FLERR, arg[iarg + 1], false, lmp);
    } else {
      error->all(FLERR, iarg, "Unknown fix langevin/spin/glsd keyword: {}", arg[iarg]);
    }
    iarg += 2;
  }

  if ((temp < 0.0) || (lambda < 0.0))
    error->all(FLERR, "Fix langevin/spin/glsd requires the temp and lambda keywords");
  if ((temp > 0.0) && noise && (seed <= 0))
    error->all(FLERR, "Fix langevin/spin/glsd requires the seed keyword for thermal noise");
}

/* ---------------------------------------------------------------------- */

int FixLangevinSpinGLSD::setmask()
{
  return 0;
}

/* ---------------------------------------------------------------------- */

void FixLangevinSpinGLSD::init()
{
  if (modify->get_fix_by_style("^nve/spin/glsd$").empty())
    error->all(FLERR, Error::NOLASTLINE,
               "Fix langevin/spin/glsd requires fix nve/spin/glsd, which applies it");
}

/* ----------------------------------------------------------------------
   parameters of the bath, for fix nve/spin/glsd
------------------------------------------------------------------------- */

void *FixLangevinSpinGLSD::extract(const char *str, int &dim)
{
  dim = 0;
  if (strcmp(str, "temp") == 0) return &temp;
  if (strcmp(str, "lambda") == 0) return &lambda;
  if (strcmp(str, "seed") == 0) return &seed;
  if (strcmp(str, "noise") == 0) return &noise;
  return nullptr;
}
