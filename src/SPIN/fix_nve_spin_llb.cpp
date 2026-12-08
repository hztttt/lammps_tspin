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

   Stochastic Landau-Lifshitz-Bloch (LLB) dynamics of atomic spins whose
   magnitude is a dynamical variable, S_i = R_i s_i with |s_i| = 1, for the
   energy E({S_i}) that the pair styles and spin fixes define.  At
   temperature T the spins sample

       P({S_i}) prod_i d^3S_i  ~  exp(-E / kT) prod_i R_i^2 dR_i dOmega_i .

   No parameter depends on the temperature; the temperature dependence of
   the magnetization and of the longitudinal susceptibility follows from the
   sampling.

   Transverse channel: the Landau-Lifshitz-Gilbert equation of the spin
   direction on the sphere of the current radius, as integrated by fix
   nve/spin/llg (FixNVESpinLLG, from which this class derives), with
   damping alpha_perp and thermal field variance
   2 alpha_perp kT / (hbar dt).

   Longitudinal channel: Langevin dynamics of u = ln R,

       du = alpha_par [ R L + 3 kT/hbar ] dt + sqrt(2 alpha_par kT dt/hbar) xi,

   with the longitudinal drive L = (1/hbar)(-dE/dR) at fixed direction.
   R L = s.fm is the component along the spin of the magnetic force
   fm = |S|/hbar (-dE/dS) (see SpinForce).  Its stationary density
   exp(3u - E/kT) du equals R^2 exp(-E/kT) dR, the 3 kT/hbar term being the
   measure of d^3S.  R = exp(u) stays positive, and the noise is additive,
   so there is no ambiguity of interpretation.  The measure term belongs to
   the noise and is omitted without it.  With alpha_par = 0 the magnitudes
   are fixed and the fix integrates the same equation as fix nve/spin/llg.

   Each timestep is split symmetrically.  Without thermal noise, or with
   keyword thermal field, it consists of half a longitudinal step, a full
   transverse step, and half a longitudinal step, with the thermal noise of
   each step held fixed within it.  With thermal noise and keyword thermal
   split (the default), the deterministic parts and the noise are split:
   half a longitudinal and half a transverse step without noise, the
   random rotation of the directions (see fix_nve_spin_llg.cpp) and the
   exact additive noise of u over a full timestep, then half a transverse
   and half a longitudinal step without noise.  The noise of both channels
   then enters exactly, without the reduction by the implicit steps, which
   removes the errors of first order in the timestep of the sampled
   distributions.  With integrator sib (the default) both channels use the
   implicit midpoint rule, solved by iteration; with integrator pc both use
   the predictor-corrector (Heun) method (see spin_integrator.cpp).
------------------------------------------------------------------------- */

#include "fix_nve_spin_llb.h"

#include "atom.h"
#include "error.h"
#include "force.h"
#include "modify.h"
#include "random_mars.h"
#include "spin_force.h"
#include "spin_integrator.h"

#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

FixNVESpinLLB::FixNVESpinLLB(LAMMPS *lmp, int narg, char **arg) :
    FixNVESpinLLG(lmp, narg, arg, 0), alpha_par(0.0), kt_long(0.0), user_alpha_perp(0),
    user_alpha_par(0), alpha_perp_user(0.0), alpha_par_user(0.0)
{
  // the random numbers of the bath are drawn here only, so no offset is needed

  seed_offset = 0;
  check_parallel = 1;

  parse_args(3, narg, arg);
}

/* ---------------------------------------------------------------------- */

int FixNVESpinLLB::parse_extra(int iarg, int narg, char **arg)
{
  const int nused = parse_precession(iarg, narg, arg);
  if (nused > 0) return nused;

  if (strcmp(arg[iarg], "alpha_perp") == 0) {
    if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix nve/spin/llb alpha_perp", error);
    alpha_perp_user = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (alpha_perp_user < 0.0)
      error->all(FLERR, iarg + 1, "Fix nve/spin/llb alpha_perp must be >= 0");
    user_alpha_perp = 1;
    return 2;
  } else if (strcmp(arg[iarg], "alpha_par") == 0) {
    if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, "fix nve/spin/llb alpha_par", error);
    alpha_par_user = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (alpha_par_user < 0.0)
      error->all(FLERR, iarg + 1, "Fix nve/spin/llb alpha_par must be >= 0");
    user_alpha_par = 1;
    return 2;
  }
  return 0;
}

/* ---------------------------------------------------------------------- */

void FixNVESpinLLB::init()
{
  FixNVESpinLLG::init();

  // fix setforce/spin overwrites the field, which has no meaning for the
  // spin magnitudes

  if (spinforce->setforce_fix)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot be used with fix setforce/spin", style);

  // the Larmor precession scales the precession by the field alone; a thermal
  // field held within the step would be scaled with it and change the
  // sampled temperature

  if (larmor && !noise_split && (sigma > 0.0))
    error->all(FLERR, Error::NOLASTLINE,
               "Fix {} precession larmor requires thermal split with thermal noise", style);

  // moving spin magnitudes need an energy that depends on them

  spinforce->classify();
  if ((alpha_par > 0.0) && !spinforce->magnitude_energy())
    error->all(FLERR, Error::NOLASTLINE,
               "Fix {} with alpha_par > 0 needs an energy that depends on the spin magnitudes, "
               "such as fix landau/spin",
               style);
}

/* ----------------------------------------------------------------------
   damping, temperature, and random numbers of fix langevin/spin/llb, or
   the damping constants given on this fix for dynamics without a bath
------------------------------------------------------------------------- */

void FixNVESpinLLB::init_bath()
{
  bathbit = 0;
  alpha = alpha_par = temp = sigma = kt_long = 0.0;

  for (const auto &ifix : modify->get_fix_list())
    if (utils::strmatch(ifix->style, "^langevin/spin") && strcmp(ifix->style, "langevin/spin/llb"))
      error->all(FLERR, Error::NOLASTLINE,
                 "Fix nve/spin/llb cannot be used with fix {}; use fix langevin/spin/llb",
                 ifix->style);

  const auto baths = modify->get_fix_by_style("^langevin/spin/llb$");
  if (baths.size() > 1)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix nve/spin/llb supports only one fix langevin/spin/llb");

  if (baths.empty()) {
    alpha = alpha_perp_user;
    alpha_par = alpha_par_user;
    bathbit = groupbit;
    return;
  }

  Fix *bath = baths.front();
  if (user_alpha_perp || user_alpha_par)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix nve/spin/llb takes alpha_perp and alpha_par from fix {} when it is defined",
               bath->style);
  if (bath->igroup != igroup)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix nve/spin/llb and fix langevin/spin/llb must use the same group");

  int dim = 0;
  auto *palpha_perp = (double *) bath->extract("alpha_perp", dim);
  auto *palpha_par = (double *) bath->extract("alpha_par", dim);
  auto *ptemp = (double *) bath->extract("temp", dim);
  auto *pseed = (int *) bath->extract("seed", dim);
  auto *ptnoise = (int *) bath->extract("tnoise", dim);
  auto *plnoise = (int *) bath->extract("lnoise", dim);
  if (!palpha_perp || !palpha_par || !ptemp || !pseed || !ptnoise || !plnoise)
    error->all(FLERR, Error::NOLASTLINE, "Fix nve/spin/llb cannot access the parameters of fix {}",
               bath->style);

  bathbit = groupbit;
  alpha = *palpha_perp;
  alpha_par = *palpha_par;
  temp = *ptemp;

  const double kt = force->boltz * temp;
  const bool use_tnoise = *ptnoise && (kt > 0.0) && (alpha > 0.0);
  const bool use_lnoise = *plnoise && (kt > 0.0) && (alpha_par > 0.0);
  if (use_tnoise) sigma = sqrt(2.0 * alpha * kt / (hbar * dtv));
  if (use_lnoise) kt_long = kt;
  if (use_tnoise || use_lnoise) create_random(*pseed);
}

/* ----------------------------------------------------------------------
   one timestep of the spins: half a longitudinal step, a full transverse
   step, half a longitudinal step
------------------------------------------------------------------------- */

void FixNVESpinLLB::advance_spins()
{
  const int tnoise = (sigma > 0.0) ? 1 : 0;
  const int lnoise_on = ((kt_long > 0.0) && (alpha_par > 0.0)) ? 1 : 0;

  if (noise_split && (tnoise || lnoise_on)) {
    longitudinal(0.5 * dtv, 0);
    transverse(0.5 * dtv, 0);
    if (tnoise) thermal_rotation(dtv);
    if (lnoise_on) longitudinal_noise(dtv);
    transverse(0.5 * dtv, 0);
    longitudinal(0.5 * dtv, 0);
  } else {
    longitudinal(0.5 * dtv, 1);
    transverse(dtv, 1);
    longitudinal(0.5 * dtv, 1);
  }
}

/* ----------------------------------------------------------------------
   du/dt of local atom i, u = ln |S|, without the noise, with R L = s.fm
------------------------------------------------------------------------- */

double FixNVESpinLLB::longitudinal_rate(int i)
{
  double fmi[3];
  spinforce->magnetic_force(i, fmi, SpinForce::LONGITUDINAL);
  const double *s = atom->sp[i];
  const double rl = fmi[0] * s[0] + fmi[1] * s[1] + fmi[2] * s[2];
  return alpha_par * (rl + 3.0 * kt_long / hbar);
}

/* ----------------------------------------------------------------------
   u = ln |S| over time h with the scheme of the fix; with with_noise, the
   noise of a step h, sqrt(2 alpha_par kT h / hbar) per spin
------------------------------------------------------------------------- */

void FixNVESpinLLB::longitudinal(double h, int with_noise)
{
  if (alpha_par <= 0.0) return;

  const double sigma_long = sqrt(2.0 * alpha_par * kt_long * h / hbar);
  SpinIntegrator::Noise noise_of;
  if (with_noise && random && (sigma_long > 0.0))
    noise_of = [this, sigma_long]() { return sigma_long * random->gaussian(); };
  auto rate = [this](int i) { return longitudinal_rate(i); };
  auto refresh = [this]() { spinforce->refresh(SpinForce::LONGITUDINAL); };

  if (scheme == SIB)
    integrator->magnitude_sib(igroup, groupbit, h, rate, noise_of, refresh);
  else
    integrator->magnitude_pc(igroup, groupbit, h, rate, noise_of, refresh);
}

/* ----------------------------------------------------------------------
   thermal noise of u = ln |S| alone over time h, which is additive and
   integrated exactly: u += sqrt(2 alpha_par kT h / hbar) xi
------------------------------------------------------------------------- */

void FixNVESpinLLB::longitudinal_noise(double h)
{
  const double sigma_long = sqrt(2.0 * alpha_par * kt_long * h / hbar);
  SpinIntegrator::Noise noise_of;
  if (random && (sigma_long > 0.0))
    noise_of = [this, sigma_long]() { return sigma_long * random->gaussian(); };
  integrator->magnitude_noise(igroup, groupbit, noise_of);
}

/* ----------------------------------------------------------------------
   scale of the precession term of local atom i: 1 for the convention of the
   SPIN package, in which the precession rate of the direction is the field
   fm = |S|/hbar (-dE/dS) itself, and g/|S| for the Larmor precession at
   g/hbar (-dE/dS), independent of the spin magnitude
------------------------------------------------------------------------- */

double FixNVESpinLLB::precession_scale(int i) const
{
  if (!larmor) return 1.0;
  const double smag = atom->sp[i][3];
  return (smag > 0.0) ? gfactor / smag : 0.0;
}
