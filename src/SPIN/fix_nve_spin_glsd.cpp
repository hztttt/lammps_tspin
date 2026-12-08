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

   Generalized Langevin spin dynamics (GLSD) of Ma and Dudarev, Phys. Rev.
   B 86, 054416 (2012): the spin vector S (in Bohr magnetons) of each atom
   moves as a whole, with H = -dE/dS (energy per Bohr magneton),

       dS = [ Gamma H x S + lambda H ] dt + sqrt(2 lambda kT) dW ,

   a precession at the rate Gamma, a dissipation with the mobility lambda,
   the same along and across the spin, and an additive noise.  The spins
   sample exp(-E/kT) d^3S for any Gamma.  With precession larmor (the
   default), Gamma = g/hbar, the precession of a moment of g Bohr magnetons
   per hbar of angular momentum, independent of |S|; with precession lammps,
   Gamma = |S|/hbar, the precession of the fixed-length integrators of the
   SPIN package, whose precession rate of the direction is the field
   fm = |S|/hbar (-dE/dS) itself.  Keyword pscale multiplies Gamma.

   H is assembled by SpinHamiltonian::gradient(): the components of H
   perpendicular to the spin from the precession field fm,
   H_perp = hbar fm_perp / |S|, and the component along the spin from the
   longitudinal drive L = (1/hbar)(-dE/d|S|), H_par = hbar L.

   Each timestep is split as in fix nve/spin/llb: with thermal noise and
   thermal split (the default), half a step of the deterministic equation,
   the noise of a full step, which is exact since it is additive, and half
   a deterministic step.  The deterministic steps are the cartesian steps
   of SpinIntegrator: with scheme pc the predictor-corrector (Heun) method,
   with scheme sib the implicit midpoint rule, solved by iteration, which
   keeps |S| exactly for the precession alone.  Atoms of zero spin magnitude
   at the start of a step, such as non-magnetic atoms, are not moved.
------------------------------------------------------------------------- */

#include "fix_nve_spin_glsd.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "modify.h"
#include "random_mars.h"
#include "spin_hamiltonian.h"
#include "spin_integrator.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

static constexpr double BIG = 1.0e300;

/* ---------------------------------------------------------------------- */

FixNVESpinGLSD::FixNVESpinGLSD(LAMMPS *lmp, int narg, char **arg) :
    FixNVESpinBase(lmp, narg, arg), pscale(1.0), lambda(0.0), kt(0.0), lambda_user(0.0),
    user_lambda(0), rmin_run(0.0)
{
  if (narg < 4) utils::missing_cmd_args(FLERR, std::string("fix ") + style, error);
  scheme = parse_scheme(arg[3], 3);

  larmor = 1;
  check_parallel = 1;
  size_vector = 7;

  parse_args(4, narg, arg);
}

/* ---------------------------------------------------------------------- */

int FixNVESpinGLSD::parse_extra(int iarg, int narg, char **arg)
{
  const int nused = parse_precession(iarg, narg, arg);
  if (nused > 0) return nused;

  if (strcmp(arg[iarg], "pscale") == 0) {
    if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix nve/spin/glsd pscale", error);
    pscale = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (pscale < 0.0) error->all(FLERR, iarg + 1, "Fix nve/spin/glsd pscale must be >= 0");
    return 2;
  } else if (strcmp(arg[iarg], "lambda") == 0) {
    if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix nve/spin/glsd lambda", error);
    lambda_user = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (lambda_user < 0.0) error->all(FLERR, iarg + 1, "Fix nve/spin/glsd lambda must be >= 0");
    user_lambda = 1;
    return 2;
  }
  return 0;
}

/* ---------------------------------------------------------------------- */

void FixNVESpinGLSD::init()
{
  FixNVESpinBase::init();

  // fix setforce/spin overwrites the field, which has no meaning for the
  // spin magnitudes

  if (ham->setforce_fix)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot be used with fix setforce/spin", style);

  ham->init_longitudinal();
  rmin_run = BIG;
}

/* ----------------------------------------------------------------------
   temperature, mobility, and random numbers of fix langevin/spin/glsd, or
   the mobility given on this fix for dynamics without a bath
------------------------------------------------------------------------- */

void FixNVESpinGLSD::init_bath()
{
  lambda = kt = 0.0;

  for (const auto &ifix : modify->get_fix_list())
    if (utils::strmatch(ifix->style, "^langevin/spin") && strcmp(ifix->style, "langevin/spin/glsd"))
      error->all(FLERR, Error::NOLASTLINE,
                 "Fix nve/spin/glsd cannot be used with fix {}; use fix langevin/spin/glsd",
                 ifix->style);

  const auto baths = modify->get_fix_by_style("^langevin/spin/glsd$");
  if (baths.size() > 1)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix nve/spin/glsd supports only one fix langevin/spin/glsd");

  if (baths.empty()) {
    lambda = lambda_user;
    return;
  }

  Fix *bath = baths.front();
  if (user_lambda)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix nve/spin/glsd takes lambda from fix {} when it is defined", bath->style);
  if (bath->igroup != igroup)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix nve/spin/glsd and fix langevin/spin/glsd must use the same group");

  int dim = 0;
  auto *plambda = (double *) bath->extract("lambda", dim);
  auto *ptemp = (double *) bath->extract("temp", dim);
  auto *pseed = (int *) bath->extract("seed", dim);
  auto *pnoise = (int *) bath->extract("noise", dim);
  if (!plambda || !ptemp || !pseed || !pnoise)
    error->all(FLERR, Error::NOLASTLINE, "Fix nve/spin/glsd cannot access the parameters of fix {}",
               bath->style);

  lambda = *plambda;
  const double k = force->boltz * (*ptemp);
  if (*pnoise && (k > 0.0) && (lambda > 0.0)) {
    kt = k;
    create_random(*pseed);
  }
}

/* ----------------------------------------------------------------------
   one timestep of the spin vectors
------------------------------------------------------------------------- */

void FixNVESpinGLSD::advance_spins()
{
  if (noise_split && (kt > 0.0)) {
    glsd_step(0.5 * dtv, 0);
    glsd_noise(dtv);
    glsd_step(0.5 * dtv, 0);
  } else {
    glsd_step(dtv, 1);
  }

  // smallest spin magnitude after this step, for the output

  const auto &active = integrator->active_atoms();
  double local = BIG, global = BIG;
  const int n = (int) active.size();
  for (int i = 0; i < n; i++)
    if (active[i]) local = std::min(local, atom->sp[i][3]);
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MIN, world);
  rmin_run = std::min(rmin_run, global);
}

/* ----------------------------------------------------------------------
   spin vectors over time h with the scheme of the fix; with with_noise,
   the noise of a step h, sqrt(2 lambda kT h) per component
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_step(double h, int with_noise)
{
  const double sig = (with_noise && random && (kt > 0.0)) ? sqrt(2.0 * lambda * kt * h) : 0.0;
  SpinIntegrator::Noise noise_of;
  if (sig > 0.0) noise_of = [this, sig]() { return sig * random->gaussian(); };
  auto rate = [this](int i, const double *s, double *k) {
    double hvec[3];
    ham->gradient(i, hvec);
    glsd_rate(s, atom->sp[i][3], hvec, k);
  };
  auto refresh = [this]() { ham->refresh(); };

  if (scheme == SIB)
    integrator->cartesian_sib(igroup, groupbit, h, rate, noise_of, refresh);
  else
    integrator->cartesian_pc(igroup, groupbit, h, rate, noise_of, refresh);
}

/* ----------------------------------------------------------------------
   thermal noise alone over time h, which is additive and integrated
   exactly: S += sqrt(2 lambda kT h) xi
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_noise(double h)
{
  const double sig = (random && (kt > 0.0)) ? sqrt(2.0 * lambda * kt * h) : 0.0;
  SpinIntegrator::Noise noise_of;
  if (sig > 0.0) noise_of = [this, sig]() { return sig * random->gaussian(); };
  integrator->cartesian_noise(igroup, groupbit, noise_of);
}

/* ----------------------------------------------------------------------
   dS/dt = Gamma H x S + lambda H of a spin vector s in the field hvec.
   With precession lammps, Gamma = |S|/hbar uses smag, the magnitude of the
   configuration the field was evaluated at: |s| in the stages of pc, the
   magnitude of the midpoint (S(t) + S(t+h))/2 in the iterations of sib.
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_rate(const double *s, double smag, const double *hvec, double *rate)
{
  const double gamma = pscale * (larmor ? gfactor : smag) / hbar;
  rate[0] = gamma * (hvec[1] * s[2] - hvec[2] * s[1]) + lambda * hvec[0];
  rate[1] = gamma * (hvec[2] * s[0] - hvec[0] * s[2]) + lambda * hvec[1];
  rate[2] = gamma * (hvec[0] * s[1] - hvec[1] * s[0]) + lambda * hvec[2];
}

/* ----------------------------------------------------------------------
   1-6 as fix nve/spin/llb, 7 = smallest spin magnitude after a step in
   this run (0 before the first step)
------------------------------------------------------------------------- */

double FixNVESpinGLSD::compute_vector(int n)
{
  if (n == 6) return (rmin_run < BIG) ? rmin_run : 0.0;
  return FixNVESpinBase::compute_vector(n);
}
