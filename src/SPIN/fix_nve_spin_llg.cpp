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

   Landau-Lifshitz-Gilbert (LLG) dynamics of the spin directions, advanced
   synchronously for all spins of the group (fix nve/spin/llg):

       ds/dt = omega x s,   omega = [H - alpha (H x s)] / (1 + alpha^2),

   with H in rad/time. The Langevin bath supplies the Gilbert damping and
   the random magnetic force. SpinIntegrator provides the deterministic
   spherical steps (keyword integrator):
     sib  spherical midpoint rule (McLachlan et al., Phys. Rev. E 89,
          061301 (2014)), solved by iterated Cayley rotations about the
          precession vector of the normalized midpoint, which keep every
          spin length; the first iteration is the predictor of Mentink et
          al., J. Phys.: Condens. Matter 22, 176001 (2010)
     pc   predictor-corrector (Heun), two field evaluations per step

   The thermal part of the equation alone is rotational diffusion of every
   spin direction, independent of the others and of the energy, with the
   diffusion constant D = alpha kB T / ((1 + alpha^2) hbar).  With a spin
   bath, a timestep is therefore split into half a timestep of the damped
   precession without thermal field, a random rotation of each spin that
   reproduces rotational diffusion over a full timestep, and another half
   timestep of the damped precession.  The random rotation is a rotation
   about an axis perpendicular to the spin by a Gaussian random angle, whose
   variance 2 D dt (1 - D dt / 3) per direction matches rotational diffusion
   to second order in D dt.  A thermal field held fixed within an implicit
   step instead would be under-rotated by the scheme, which lowers the
   sampled temperature by an error of first order in the timestep.

   Fix nve/spin/llb derives from this class: its transverse channel is this
   equation with its own damping and an optional Larmor precession scale.
------------------------------------------------------------------------- */

#include "fix_nve_spin_llg.h"

#include "atom.h"
#include "error.h"
#include "fix_langevin_spin_llg.h"
#include "fix_setforce_spin.h"
#include "modify.h"
#include "spin_force.h"
#include "spin_integrator.h"

#include <algorithm>
#include <cmath>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

FixNVESpinLLG::FixNVESpinLLG(LAMMPS *lmp, int narg, char **arg) : FixNVESpinLLG(lmp, narg, arg, 1)
{
}

/* ----------------------------------------------------------------------
   with parse = 0 the arguments are left to the constructor of a derived
   class, whose parse_extra() is not called from this constructor
------------------------------------------------------------------------- */

FixNVESpinLLG::FixNVESpinLLG(LAMMPS *lmp, int narg, char **arg, int parse) :
    FixNVESpinBase(lmp, narg, arg), bathbit(0), alpha(0.0), transverse_bath(nullptr)
{
  if (parse) parse_args(3, narg, arg);
}

/* ---------------------------------------------------------------------- */

void FixNVESpinLLG::reset_dt()
{
  FixNVESpinBase::reset_dt();
  auto *bath = dynamic_cast<FixLangevinSpinLLG *>(current_bath());
  if (bath && bath->has_transverse_noise()) bath->reset_transverse_noise(hbar, dtv);
}

/* ----------------------------------------------------------------------
   transverse damping, temperature, and random numbers of fix langevin/spin
------------------------------------------------------------------------- */

void FixNVESpinLLG::init_bath()
{
  bathbit = 0;
  alpha = 0.0;
  transverse_bath = nullptr;

  for (auto *fix : modify->get_fix_by_style("^langevin/spin")) {
    const std::string bath_style = fix->style;
    if (bath_style != "langevin/spin" && bath_style != "langevin/spin/llg")
      error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot be combined with fix {}", style,
                 fix->style);
    if (transverse_bath)
      error->all(FLERR, Error::NOLASTLINE,
                 "Fix {} supports only one fix langevin/spin or langevin/spin/llg", style);
    transverse_bath = dynamic_cast<FixLangevinSpinLLG *>(fix);
    if (!transverse_bath)
      error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot use spin bath {}", style, fix->id);
  }

  if (transverse_bath) {
    bathbit = transverse_bath->groupbit;
    alpha = transverse_bath->transverse_damping();
    transverse_bath->reset_transverse_noise(hbar, dtv);
  }
  bind_bath(transverse_bath, transverse_bath && transverse_bath->has_transverse_noise());
}

/* ----------------------------------------------------------------------
   one timestep of the spin directions: with a thermal field, two half
   steps of the damped precession around a random rotation, otherwise one
   step of the damped precession
------------------------------------------------------------------------- */

void FixNVESpinLLG::advance_spins()
{
  if (transverse_bath && transverse_bath->has_transverse_noise()) {
    advance_transverse(0.5 * dtv);
    langevin_transverse(dtv);
    advance_transverse(0.5 * dtv);
  } else {
    advance_transverse(dtv);
  }
}

/* ----------------------------------------------------------------------
   damped precession of the spin directions over time dt, without thermal
   field, with the scheme of the fix
------------------------------------------------------------------------- */

void FixNVESpinLLG::advance_transverse(double dt)
{
  auto omega_of = [this](int i, const double *sp, double *omega) {
    double fm[3];
    spinforce->magnetic_force(i, fm, SpinForce::RAW);
    transverse_omega(i, sp, fm, omega);
  };
  auto refresh = [this]() { spinforce->refresh(SpinForce::RAW); };

  if (scheme == SIB)
    integrator->spherical_sib(igroup, groupbit, dt, omega_of, refresh);
  else
    integrator->spherical_pc(igroup, groupbit, dt, omega_of, refresh);
}

/* ----------------------------------------------------------------------
   Stochastic contribution of the Langevin spin bath over time dt.
   Each spin in the bath is rotated about an axis perpendicular to it
   by the tangent vector
   v = dt (omega x s) of the precession vector omega that the thermal field
   eta of a step dt alone would give.  Each component of v perpendicular to
   s is Gaussian with variance 2 D dt, D = alpha kB T / ((1 + alpha^2) hbar),
   and the rotation by the angle |v| (a geodesic step on the sphere) is
   rotational diffusion with the diffusion constant D (1 + D dt / 3) to
   second order; v is therefore scaled by sqrt(1 - D dt / 3).

   Components of the precession vector set by fix setforce/spin receive no
   thermal contribution: the difference of the vectors that fix
   setforce/spin returns for omega and for zero is the thermal precession
   vector with these components removed.
------------------------------------------------------------------------- */

void FixNVESpinLLG::langevin_transverse(double dt)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  const double sigma = transverse_bath->transverse_noise(groupbit, dt, dtv, fm_rand);

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !(mask[i] & bathbit)) continue;
    const double alpha_i = damping(i);
    double omega[3];
    llg_omega(sp[i], &fm_rand[3 * i], alpha_i, 1.0, omega);
    if (spinforce->setforce_fix) {
      double zero[3] = {0.0, 0.0, 0.0};
      spinforce->setforce_fix->single_setforce_spin(i, omega);
      spinforce->setforce_fix->single_setforce_spin(i, zero);
      for (int d = 0; d < 3; d++) omega[d] -= zero[d];
    }

    // D dt of this spin, from the variance of the tangent vector

    const double diffusion_dt = 0.5 * sigma * sigma * dt * dt / (1.0 + alpha_i * alpha_i);
    const double rotation_scale = dt * sqrt(std::max(0.0, 1.0 - diffusion_dt / 3.0));
    const double v[3] = {rotation_scale * (omega[1] * sp[i][2] - omega[2] * sp[i][1]),
                         rotation_scale * (omega[2] * sp[i][0] - omega[0] * sp[i][2]),
                         rotation_scale * (omega[0] * sp[i][1] - omega[1] * sp[i][0])};
    const double theta = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (theta <= 0.0) continue;
    const double c = cos(theta);
    const double sn = sin(theta) / theta;
    double next[3] = {c * sp[i][0] + sn * v[0], c * sp[i][1] + sn * v[1],
                      c * sp[i][2] + sn * v[2]};
    SpinIntegrator::normalize(next);
    sp[i][0] = next[0];
    sp[i][1] = next[1];
    sp[i][2] = next[2];
  }
}

/* ---------------------------------------------------------------------- */

double FixNVESpinLLG::damping(int i) const
{
  return (atom->mask[i] & bathbit) ? alpha : 0.0;
}

/* ----------------------------------------------------------------------
   Landau-Lifshitz-Gilbert angular velocity for the unit spin direction sp
   and a magnetic force fm in rad/time:
     d(sp)/dt = omega x sp
     omega = [scale fm - alpha (fm x sp)] / (1 + alpha^2)
------------------------------------------------------------------------- */

void FixNVESpinLLG::llg_omega(const double *sp, const double *fm, double alpha, double scale,
                              double *omega)
{
  const double fmxsp[3] = {fm[1] * sp[2] - fm[2] * sp[1], fm[2] * sp[0] - fm[0] * sp[2],
                           fm[0] * sp[1] - fm[1] * sp[0]};
  const double pref = 1.0 / (1.0 + alpha * alpha);
  omega[0] = (scale * fm[0] - alpha * fmxsp[0]) * pref;
  omega[1] = (scale * fm[1] - alpha * fmxsp[1]) * pref;
  omega[2] = (scale * fm[2] - alpha * fmxsp[2]) * pref;
}

/* ----------------------------------------------------------------------
   precession vector of local atom i with spin direction sp and magnetic
   force fm.  Apply fix setforce/spin after adding bath damping, as fix
   nve/spin does, so setting the vector to zero freezes the spin direction.
   The precession term alone is scaled by precession_scale(i), which is
   1 except for the Larmor precession of fix nve/spin/llb.
------------------------------------------------------------------------- */

void FixNVESpinLLG::transverse_omega(int i, const double *sp, const double *fm, double *omega)
{
  llg_omega(sp, fm, damping(i), precession_scale(i), omega);
  if (spinforce->setforce_fix) spinforce->setforce_fix->single_setforce_spin(i, omega);
}
