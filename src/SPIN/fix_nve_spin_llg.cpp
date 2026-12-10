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

   with H the precession field held in fm (rad/time) plus, at finite
   temperature, a thermal field.  The damping alpha and the temperature are
   those of fix langevin/spin, which only holds these parameters here.  The
   numerical schemes (keyword integrator) are the spherical steps of
   SpinIntegrator:
     sib  spherical midpoint rule (McLachlan et al., Phys. Rev. E 89,
          061301 (2014)), solved by iterated Cayley rotations about the
          precession vector of the normalized midpoint, which keep every
          spin length; the first iteration is the predictor of Mentink et
          al., J. Phys.: Condens. Matter 22, 176001 (2010)
     pc   predictor-corrector (Heun), two field evaluations per step

   The thermal part of the equation alone is rotational diffusion of every
   spin direction, independent of the others and of the energy, with the
   diffusion constant D = alpha kB T / ((1 + alpha^2) hbar).  With a spin
   bath, a timestep is therefore split (keyword thermal split, the default)
   into half a timestep of the damped precession without thermal field, a
   random rotation of each spin that reproduces rotational diffusion over a
   full timestep, and another half timestep of the damped precession.  The
   random rotation is a rotation about an axis perpendicular to the spin by
   a Gaussian random angle, whose variance 2 D dt (1 - D dt / 3) per
   direction matches rotational diffusion to second order in D dt.  This
   removes the error of first order in the timestep of the sampled
   temperature of the alternative (thermal field): a thermal field of
   variance 2 alpha kB T / (hbar dt) per component added to the precession
   field and held fixed within the timestep, the Stratonovich
   discretization, whose implicit rotations under-rotate the random kicks.

   Fix nve/spin/llb derives from this class: its transverse channel is this
   equation with its own damping and an optional Larmor precession scale.
------------------------------------------------------------------------- */

#include "fix_nve_spin_llg.h"

#include "atom.h"
#include "error.h"
#include "fix_setforce_spin.h"
#include "force.h"
#include "modify.h"
#include "random_mars.h"
#include "spin_force.h"
#include "spin_integrator.h"

#include <algorithm>
#include <cmath>

using namespace LAMMPS_NS;

// offset added to the seed of fix langevin/spin, so that the thermal field of
// the integrator does not repeat the random numbers of the bath itself
static constexpr int SEED_OFFSET = 571;

/* ---------------------------------------------------------------------- */

FixNVESpinLLG::FixNVESpinLLG(LAMMPS *lmp, int narg, char **arg) : FixNVESpinLLG(lmp, narg, arg, 1)
{
}

/* ----------------------------------------------------------------------
   with parse = 0 the arguments are left to the constructor of a derived
   class, whose parse_extra() is not called from this constructor
------------------------------------------------------------------------- */

FixNVESpinLLG::FixNVESpinLLG(LAMMPS *lmp, int narg, char **arg, int parse) :
    FixNVESpinBase(lmp, narg, arg), bathbit(0), alpha(0.0), temp(0.0), sigma(0.0)
{
  seed_offset = SEED_OFFSET;
  if (parse) parse_args(3, narg, arg);
}

/* ---------------------------------------------------------------------- */

void FixNVESpinLLG::reset_dt()
{
  FixNVESpinBase::reset_dt();
  if (sigma > 0.0) sigma = sqrt(2.0 * alpha * force->boltz * temp / (hbar * dtv));
}

/* ----------------------------------------------------------------------
   transverse damping, temperature, and random numbers of fix langevin/spin
------------------------------------------------------------------------- */

void FixNVESpinLLG::init_bath()
{
  bathbit = 0;
  alpha = temp = sigma = 0.0;

  for (const auto &ifix : modify->get_fix_by_style("^langevin/spin/"))
    error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot be combined with fix {}", style,
               ifix->style);

  const auto baths = modify->get_fix_by_style("^langevin/spin$");
  if (baths.size() > 1)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} supports only one fix langevin/spin", style);
  if (baths.empty()) return;

  Fix *bath = baths.front();
  int dim = 0;
  auto *palpha = (double *) bath->extract("alpha", dim);
  auto *ptemp = (double *) bath->extract("temp", dim);
  auto *pseed = (int *) bath->extract("seed", dim);
  if (!palpha || !ptemp || !pseed)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot access the parameters of fix {}", style,
               bath->style);

  bathbit = bath->groupbit;
  alpha = *palpha;
  temp = *ptemp;
  if ((alpha > 0.0) && (temp > 0.0)) {
    sigma = sqrt(2.0 * alpha * force->boltz * temp / (hbar * dtv));
    create_random(*pseed);
  }
}

/* ----------------------------------------------------------------------
   one timestep of the spin directions: with a thermal field and thermal
   split, two half steps of the damped precession around a random rotation,
   otherwise one step with the thermal field (if any) held fixed
------------------------------------------------------------------------- */

void FixNVESpinLLG::advance_spins()
{
  if (noise_split && (sigma > 0.0)) {
    transverse(0.5 * dtv, 0);
    thermal_rotation(dtv);
    transverse(0.5 * dtv, 0);
  } else {
    transverse(dtv, 1);
  }
}

/* ----------------------------------------------------------------------
   spin directions over time h with the scheme of the fix; with with_noise,
   the thermal field of a step h is added to the field and held fixed
------------------------------------------------------------------------- */

void FixNVESpinLLG::transverse(double h, int with_noise)
{
  draw_noise(noise, 3, with_noise ? sigma * sqrt(dtv / h) : 0.0);

  auto omega = [this](int i, const double *s, double *w) {
    double fmi[3];
    spinforce->magnetic_force(i, fmi, SpinForce::RAW);
    fmi[0] += noise[3 * i];
    fmi[1] += noise[3 * i + 1];
    fmi[2] += noise[3 * i + 2];
    transverse_omega(i, s, fmi, w);
  };
  auto refresh = [this]() { spinforce->refresh(SpinForce::RAW); };

  if (scheme == SIB)
    integrator->spherical_sib(igroup, groupbit, h, omega, refresh);
  else
    integrator->spherical_pc(igroup, groupbit, h, omega, refresh);
}

/* ----------------------------------------------------------------------
   thermal part of the equation of motion over time h: every spin of the
   bath is rotated about an axis perpendicular to it, by the tangent vector
   v = h (omega x s) of the precession vector omega that the thermal field
   eta of a step h alone would give.  Each component of v perpendicular to
   s is Gaussian with variance 2 D h, D = alpha kB T / ((1 + alpha^2) hbar),
   and the rotation by the angle |v| (a geodesic step on the sphere) is
   rotational diffusion with the diffusion constant D (1 + D h / 3) to
   second order; v is therefore scaled by sqrt(1 - D h / 3).

   Components of the precession vector set by fix setforce/spin receive no
   thermal contribution: the difference of the vectors that fix
   setforce/spin returns for omega and for zero is the thermal precession
   vector with these components removed.
------------------------------------------------------------------------- */

void FixNVESpinLLG::thermal_rotation(double h)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  const double sig = sigma * sqrt(dtv / h);
  draw_noise(noise, 3, sig);

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !(mask[i] & bathbit)) continue;
    const double a = damping(i);
    double omega[3];
    llg_omega(sp[i], &noise[3 * i], a, 1.0, omega);
    if (spinforce->setforce_fix) {
      double zero[3] = {0.0, 0.0, 0.0};
      spinforce->setforce_fix->single_setforce_spin(i, omega);
      spinforce->setforce_fix->single_setforce_spin(i, zero);
      for (int d = 0; d < 3; d++) omega[d] -= zero[d];
    }

    // D h of this spin, from the variance of the tangent vector

    const double dh = 0.5 * sig * sig * h * h / (1.0 + a * a);
    const double scale = h * sqrt(std::max(0.0, 1.0 - dh / 3.0));
    const double v[3] = {scale * (omega[1] * sp[i][2] - omega[2] * sp[i][1]),
                         scale * (omega[2] * sp[i][0] - omega[0] * sp[i][2]),
                         scale * (omega[0] * sp[i][1] - omega[1] * sp[i][0])};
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

/* ----------------------------------------------------------------------
   ncomp random numbers of standard deviation sig for each local atom of
   the group in the bath
------------------------------------------------------------------------- */

void FixNVESpinLLG::draw_noise(std::vector<double> &out, int ncomp, double sig)
{
  int *mask = atom->mask;
  const int nlocal = atom->nlocal;

  out.assign((size_t) ncomp * nlocal, 0.0);
  if (!random || (sig <= 0.0)) return;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !(mask[i] & bathbit)) continue;
    for (int k = 0; k < ncomp; k++) out[(size_t) ncomp * i + k] = sig * random->gaussian();
  }
}

/* ---------------------------------------------------------------------- */

double FixNVESpinLLG::damping(int i) const
{
  return (atom->mask[i] & bathbit) ? alpha : 0.0;
}

/* ----------------------------------------------------------------------
   Landau-Lifshitz-Gilbert precession vector of spin s in field h, with the
   precession term scaled by c
     omega = [c h - a (h x s)] / (1 + a^2)
------------------------------------------------------------------------- */

void FixNVESpinLLG::llg_omega(const double *s, const double *h, double a, double c,
                              double *omega)
{
  const double hxs[3] = {h[1] * s[2] - h[2] * s[1], h[2] * s[0] - h[0] * s[2],
                         h[0] * s[1] - h[1] * s[0]};
  const double pref = 1.0 / (1.0 + a * a);
  omega[0] = (c * h[0] - a * hxs[0]) * pref;
  omega[1] = (c * h[1] - a * hxs[1]) * pref;
  omega[2] = (c * h[2] - a * hxs[2]) * pref;
}

/* ----------------------------------------------------------------------
   precession vector of local atom i with spin s in field h, including the
   damping of the bath; fix setforce/spin is applied to it last, after the
   thermal field and the damping, as fix nve/spin does, so that a spin whose
   precession vector is set to zero does not move at all.  The precession
   term alone is scaled by precession_scale(i), 1 except for the Larmor
   precession of fix nve/spin/llb.
------------------------------------------------------------------------- */

void FixNVESpinLLG::transverse_omega(int i, const double *s, const double *h, double *omega)
{
  llg_omega(s, h, damping(i), precession_scale(i), omega);
  if (spinforce->setforce_fix) spinforce->setforce_fix->single_setforce_spin(i, omega);
}
