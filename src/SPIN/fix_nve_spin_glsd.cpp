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

   H = hbar fm / |S| is recovered from the magnetic force
   fm = |S|/hbar (-dE/dS), the convention of fix nve/tspin, which SpinForce
   evaluates as the full gradient: the contributions whose energy depends
   on the spin directions only have no component along the spin.

   With thermal noise, each timestep is split into half a step of the
   deterministic equation, the noise of a full step, which is exact since
   it is additive, and half a deterministic step, as the random rotation of
   fix nve/spin/llg.  The deterministic steps are the cartesian steps of
   SpinIntegrator: with integrator sib (the default) the implicit
   midpoint rule, solved by iteration, which keeps |S| exactly for the
   precession alone, with integrator pc the predictor-corrector (Heun)
   method.  Atoms of zero spin magnitude
   at the start of a step, such as non-magnetic atoms, are not moved.
------------------------------------------------------------------------- */

#include "fix_nve_spin_glsd.h"

#include "atom.h"
#include "error.h"
#include "fix_langevin_spin_glsd.h"
#include "modify.h"
#include "spin_force.h"
#include "spin_integrator.h"

#include <algorithm>
#include <cstring>

using namespace LAMMPS_NS;

static constexpr double BIG = 1.0e300;

/* ---------------------------------------------------------------------- */

FixNVESpinGLSD::FixNVESpinGLSD(LAMMPS *lmp, int narg, char **arg) :
    FixNVESpinBase(lmp, narg, arg), scale(1.0), lambda(0.0), glsd_bath(nullptr), lambda_user(0.0),
    user_lambda(0), rmin_run(0.0)
{
  larmor = 1;
  check_parallel = 1;
  size_vector = 7;

  parse_args(3, narg, arg);
}

/* ---------------------------------------------------------------------- */

int FixNVESpinGLSD::parse_extra(int iarg, int narg, char **arg)
{
  const int nused = parse_precession(iarg, narg, arg);
  if (nused > 0) return nused;

  if (strcmp(arg[iarg], "pscale") == 0) {
    if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix nve/spin/glsd pscale", error);
    scale = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (scale < 0.0) error->all(FLERR, iarg + 1, "Fix nve/spin/glsd pscale must be >= 0");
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

  if (spinforce->setforce_fix)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot be used with fix setforce/spin", style);

  // which contributions of the pair styles are full gradients

  spinforce->classify();
  rmin_run = BIG;
}

/* ----------------------------------------------------------------------
   moving spin magnitudes need an energy that depends on them; checked once
   the evaluation of the pair field is settled
------------------------------------------------------------------------- */

void FixNVESpinGLSD::check_magnitude_energy()
{
  if ((lambda > 0.0) && !spinforce->magnitude_energy())
    error->all(FLERR, Error::NOLASTLINE,
               "Fix {} with lambda > 0 needs an energy that depends on the spin magnitudes, "
               "such as fix landau/spin",
               style);
}

/* ----------------------------------------------------------------------
   temperature, mobility, and random numbers of fix langevin/spin/glsd, or
   the mobility given on this fix for dynamics without a bath
------------------------------------------------------------------------- */

void FixNVESpinGLSD::init_bath()
{
  lambda = 0.0;
  glsd_bath = nullptr;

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
    bind_bath(nullptr, false);
    return;
  }

  Fix *bath = baths.front();
  if (user_lambda)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix nve/spin/glsd takes lambda from fix {} when it is defined", bath->style);
  if (bath->igroup != igroup)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix nve/spin/glsd and fix langevin/spin/glsd must use the same group");

  glsd_bath = dynamic_cast<FixLangevinSpinGLSD *>(bath);
  if (!glsd_bath)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot use spin bath {}", style, bath->id);
  lambda = glsd_bath->mobility();
  bind_bath(glsd_bath, glsd_bath->has_noise());
}

/* ----------------------------------------------------------------------
   one timestep of the spin vectors
------------------------------------------------------------------------- */

void FixNVESpinGLSD::advance_spins()
{
  if (glsd_bath && glsd_bath->has_noise()) {
    advance_cartesian(0.5 * dtv);
    langevin_cartesian(dtv);
    advance_cartesian(0.5 * dtv);
  } else {
    advance_cartesian(dtv);
  }

  // smallest spin magnitude after a step on this processor, for the output;
  // the atoms moved by the last step are those of a finite magnitude

  const auto &active = integrator->active_atoms();
  const int n = (int) active.size();
  for (int i = 0; i < n; i++)
    if (active[i]) rmin_run = std::min(rmin_run, atom->sp[i][3]);
}

/* ----------------------------------------------------------------------
   spin vectors over time dt without the noise, with the scheme of the fix
------------------------------------------------------------------------- */

void FixNVESpinGLSD::advance_cartesian(double dt)
{
  auto rate_of = [this](int i, const double *moment, double smag, double *rate) {
    double fm[3];
    spinforce->magnetic_force(i, fm, SpinForce::FULL);
    // recover the field from fm using the nonzero magnitude at the field evaluation
    const double pref = hbar / atom->sp[i][3];
    const double field[3] = {pref * fm[0], pref * fm[1], pref * fm[2]};
    glsd_rate(moment, smag, field, rate);
  };
  auto refresh = [this]() { spinforce->refresh(); };

  if (scheme == SIB)
    integrator->cartesian_sib(igroup, groupbit, dt, rate_of, refresh);
  else
    integrator->cartesian_pc(igroup, groupbit, dt, rate_of, refresh);
}

/* ----------------------------------------------------------------------
   Stochastic contribution of the Langevin spin bath over time dt.
   The additive noise in S is integrated exactly: S += sqrt(2 lambda kT dt) xi
------------------------------------------------------------------------- */

void FixNVESpinGLSD::langevin_cartesian(double dt)
{
  integrator->cartesian_noise(igroup, groupbit, glsd_bath->cartesian_noise(dt));
}

/* ----------------------------------------------------------------------
   dS/dt = Gamma H x S + lambda H, with moment S and field H = -dE/dS.
   With precession lammps, Gamma = |S|/hbar uses smag, the spin magnitude
   of the stage: |S| in the stages of pc, the mean of the magnitudes at the
   two ends of the step in the iterations of sib.  The magnitude of the
   midpoint (S(t) + S(t+dt))/2 would be shorter by cos(theta/2) for a
   rotation by theta; with the mean, the converged sib step with
   lambda = 0 moves the directions as the spherical midpoint rule of fix
   nve/spin/llg.
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_rate(const double *moment, double smag, const double *field, double *rate)
{
  const double gamma = scale * (larmor ? gfactor : smag) / hbar;
  rate[0] = gamma * (field[1] * moment[2] - field[2] * moment[1]) + lambda * field[0];
  rate[1] = gamma * (field[2] * moment[0] - field[0] * moment[2]) + lambda * field[1];
  rate[2] = gamma * (field[0] * moment[1] - field[1] * moment[0]) + lambda * field[2];
}

/* ----------------------------------------------------------------------
   1-6 as in FixNVESpinBase, 7 = smallest spin magnitude after a step in
   this run (0 before the first step)
------------------------------------------------------------------------- */

double FixNVESpinGLSD::compute_vector(int n)
{
  if (n == 6) {
    double rmin = BIG;
    MPI_Allreduce(&rmin_run, &rmin, 1, MPI_DOUBLE, MPI_MIN, world);
    return (rmin < BIG) ? rmin : 0.0;
  }
  return FixNVESpinBase::compute_vector(n);
}
