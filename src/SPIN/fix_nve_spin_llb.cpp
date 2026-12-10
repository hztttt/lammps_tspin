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
   damping alpha_perp and its random rotation of the directions.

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

   Each timestep is split symmetrically.  Without thermal noise it
   consists of half a longitudinal step, a full transverse step, and half a
   longitudinal step.  With thermal noise the deterministic parts and the
   noise are split: half a longitudinal and half a transverse step without
   noise, the random rotation of the directions (see fix_nve_spin_llg.cpp)
   and the exact additive noise of u over a full timestep, then half a
   transverse and half a longitudinal step without noise.  The noise of
   both channels then enters exactly, without the reduction by the implicit
   steps, which would give errors of first order in the timestep of the
   sampled distributions.  With integrator sib (the default) both channels use the
   implicit midpoint rule, solved by iteration; with integrator pc both use
   the predictor-corrector (Heun) method (see spin_integrator.cpp).
------------------------------------------------------------------------- */

#include "fix_nve_spin_llb.h"

#include "atom.h"
#include "error.h"
#include "fix_langevin_spin_llb.h"
#include "modify.h"
#include "spin_force.h"
#include "spin_integrator.h"

#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

FixNVESpinLLB::FixNVESpinLLB(LAMMPS *lmp, int narg, char **arg) :
    FixNVESpinLLG(lmp, narg, arg, 0), alpha_par(0.0), llb_bath(nullptr), kt_long(0.0), user_alpha_perp(0),
    user_alpha_par(0), alpha_perp_user(0.0), alpha_par_user(0.0)
{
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

  // which contributions of the pair styles are full gradients

  spinforce->classify();
}

/* ----------------------------------------------------------------------
   moving spin magnitudes need an energy that depends on them; checked once
   the evaluation of the pair field is settled
------------------------------------------------------------------------- */

void FixNVESpinLLB::check_magnitude_energy()
{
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
  alpha = alpha_par = kt_long = 0.0;
  transverse_bath = llb_bath = nullptr;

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
    bind_bath(nullptr, false);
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

  llb_bath = dynamic_cast<FixLangevinSpinLLB *>(bath);
  if (!llb_bath)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot use spin bath {}", style, bath->id);
  transverse_bath = llb_bath;
  bathbit = groupbit;
  alpha = llb_bath->transverse_damping();
  alpha_par = llb_bath->longitudinal_damping();
  llb_bath->reset_transverse_noise(hbar, dtv);
  kt_long = llb_bath->longitudinal_thermal_energy();
  bind_bath(llb_bath, llb_bath->has_transverse_noise() || (kt_long > 0.0));
}

/* ----------------------------------------------------------------------
   one timestep of the spins: with noise, the deterministic half steps of
   both channels around the exact noise of both, otherwise half a
   longitudinal step, a full transverse step, half a longitudinal step
------------------------------------------------------------------------- */

void FixNVESpinLLB::advance_spins()
{
  const bool tnoise = transverse_bath && transverse_bath->has_transverse_noise();
  const int lnoise_on = ((kt_long > 0.0) && (alpha_par > 0.0)) ? 1 : 0;

  if (tnoise || lnoise_on) {
    advance_longitudinal(0.5 * dtv);
    advance_transverse(0.5 * dtv);
    if (tnoise) langevin_transverse(dtv);
    if (lnoise_on) langevin_longitudinal(dtv);
    advance_transverse(0.5 * dtv);
    advance_longitudinal(0.5 * dtv);
  } else {
    advance_longitudinal(0.5 * dtv);
    advance_transverse(dtv);
    advance_longitudinal(0.5 * dtv);
  }
}

/* ----------------------------------------------------------------------
   du/dt of local atom i, u = ln |S|, without the noise, with R L = sp . fm
------------------------------------------------------------------------- */

double FixNVESpinLLB::longitudinal_rate(int i)
{
  double fm[3];
  spinforce->magnetic_force(i, fm, SpinForce::LONGITUDINAL);
  const double *sp = atom->sp[i];
  const double rl = fm[0] * sp[0] + fm[1] * sp[1] + fm[2] * sp[2];
  return alpha_par * (rl + 3.0 * kt_long / hbar);
}

/* ----------------------------------------------------------------------
   u = ln |S| over time dt without the noise, with the scheme of the fix
------------------------------------------------------------------------- */

void FixNVESpinLLB::advance_longitudinal(double dt)
{
  if (alpha_par <= 0.0) return;

  auto rate = [this](int i) { return longitudinal_rate(i); };
  auto refresh = [this]() { spinforce->refresh(SpinForce::LONGITUDINAL); };

  if (scheme == SIB)
    integrator->magnitude_sib(igroup, groupbit, dt, rate, refresh);
  else
    integrator->magnitude_pc(igroup, groupbit, dt, rate, refresh);
}

/* ----------------------------------------------------------------------
   Stochastic contribution of the Langevin spin bath over time dt.
   The additive noise in u = ln |S| is integrated exactly:
   u += sqrt(2 alpha_par kT dt / hbar) xi
------------------------------------------------------------------------- */

void FixNVESpinLLB::langevin_longitudinal(double dt)
{
  integrator->magnitude_noise(igroup, groupbit, llb_bath->longitudinal_noise(hbar, dt));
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
