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
   sample exp(-E/kT) d^3S for any Gamma.  Gamma = 2/hbar, the Larmor
   precession of a moment of g = 2 Bohr magnetons per hbar of angular
   momentum, independent of |S|, as in the GLSD integrator of GPUMD.
   The mobility lambda, the temperature, and the noise are those of fix
   langevin/spin/glsd, as fix langevin/spin/llg supplies the damping of
   fix nve/spin/llg; without it, lambda = 0.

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
   method.  Atoms of zero spin magnitude at the start of a step, such as
   non-magnetic atoms, are not moved.
------------------------------------------------------------------------- */

#include "fix_nve_spin_glsd.h"


#include "atom.h"
#include "error.h"
#include "fix_langevin_spin_glsd.h"
#include "modify.h"
#include "spin_force.h"
#include "spin_integrator.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

static constexpr double BIG = 1.0e300;
static constexpr double GFACTOR = 2.0;    // g of the Larmor precession, Gamma = g/hbar

/* ---------------------------------------------------------------------- */

FixNVESpinGLSD::FixNVESpinGLSD(LAMMPS *lmp, int narg, char **arg) :
    FixNVESpinBase(lmp, narg, arg), lambda(0.0), glsd_bath(nullptr),
    rmin_run(0.0)
{
  check_parallel = 1;
  size_vector = 7;

  parse_args(3, narg, arg);
}

/* ---------------------------------------------------------------------- */

void FixNVESpinGLSD::init()
{
  FixNVESpinBase::init();

  // fix setforce/spin overwrites the field, which has no meaning for the
  // spin magnitudes

  if (spinforce->setforce_fix)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot be used with fix setforce/spin", style);

  // the force of fix spring/tspin on the spin magnitudes is not known at the
  // intermediate configurations of a step

  if (!modify->get_fix_by_style("^spring/tspin$").empty())
    error->all(FLERR, Error::NOLASTLINE,
               "Fix {} does not support fix spring/tspin; use fix landau/spin for an energy of "
               "the spin magnitudes",
               style);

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
   temperature, mobility, and random numbers of fix langevin/spin/glsd;
   without it, precession alone (lambda = 0)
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
    bind_bath(nullptr, false);
    return;
  }

  Fix *bath = baths.front();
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
  auto rate_of = [this](int i, double *omega, double *drift) {
    double fm[3];
    spinforce->magnetic_force(i, fm, SpinForce::FULL);
    // recover the field from fm using the nonzero magnitude at the field evaluation
    const double pref = hbar / atom->sp[i][3];
    const double field[3] = {pref * fm[0], pref * fm[1], pref * fm[2]};
    glsd_terms(field, omega, drift);
  };
  auto refresh = [this]() { return refresh_field(); };

  if (scheme == SIB)
    integrator->cartesian_sib(igroup, groupbit, dt, rate_of, refresh);
  else
    integrator->cartesian_pc(igroup, groupbit, dt, rate_of, refresh);
}

/* ----------------------------------------------------------------------
   Stochastic contribution of the Langevin spin bath over time dt.  The
   noise is additive, so its step is exact: S += sqrt(2 lambda kT dt) xi,
   with the increments drawn by fix langevin/spin/glsd.  The new vector is
   stored as direction and magnitude, as the SPIN package keeps spins.
   Atoms without a spin (|S| = 0) receive no noise and stay as they are.
------------------------------------------------------------------------- */

void FixNVESpinGLSD::langevin_cartesian(double dt)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  glsd_bath->cartesian_noise(groupbit, dt, noise_inc);

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || (sp[i][3] <= 0.0)) continue;
    const double *inc = &noise_inc[3 * static_cast<size_t>(i)];
    double s[3];
    for (int d = 0; d < 3; d++) {
      const double s0 = sp[i][d] * sp[i][3];    // separate statement: no fused multiply-add
      s[d] = s0 + inc[d];
    }
    const double smag = sqrt(s[0] * s[0] + s[1] * s[1] + s[2] * s[2]);
    sp[i][3] = smag;
    if (smag > 0.0) {
      sp[i][0] = s[0] / smag;
      sp[i][1] = s[1] / smag;
      sp[i][2] = s[2] / smag;
    }
  }
}

/* ----------------------------------------------------------------------
   dS/dt = omega x S + drift = Gamma H x S + lambda H, with the field
   H = -dE/dS: the precession vector omega = Gamma H, Gamma = 2/hbar,
   and the drift lambda H.
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_terms(const double *field, double *omega, double *drift) const
{
  const double gamma = GFACTOR / hbar;
  for (int d = 0; d < 3; d++) {
    omega[d] = gamma * field[d];
    drift[d] = lambda * field[d];
  }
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
