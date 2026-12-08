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

   The field is assembled from the interfaces of fix nve/spin/llb: the
   components of H perpendicular to the spin from the precession field fm,
   H_perp = hbar fm_perp / |S|, and the component along the spin from the
   longitudinal drive L = (1/hbar)(-dE/d|S|), H_par = hbar L.

   Each timestep is split as in fix nve/spin/llb: with thermal noise and
   thermal split (the default), half a step of the deterministic equation,
   the noise of a full step, which is exact since it is additive, and half
   a deterministic step.  With scheme pc the deterministic steps use the
   predictor-corrector (Heun) method, with scheme sib the implicit midpoint
   rule, solved by iteration, which keeps |S| exactly for the precession
   alone.  Atoms of zero spin magnitude at the start of a step, such as
   non-magnetic atoms, are not moved.
------------------------------------------------------------------------- */

#include "fix_nve_spin_glsd.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "modify.h"
#include "random_mars.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

static constexpr double BIG = 1.0e300;

/* ---------------------------------------------------------------------- */

FixNVESpinGLSD::FixNVESpinGLSD(LAMMPS *lmp, int narg, char **arg) :
    FixNVESpinLLB(lmp, narg, arg, 0), pscale(1.0), lambda(0.0), kt(0.0), lambda_user(0.0),
    user_lambda(0), rmin_run(0.0)
{
  larmor = 1;
  size_vector = 7;
  parse_args(4, narg, arg);
}

/* ---------------------------------------------------------------------- */

int FixNVESpinGLSD::parse_extra(int iarg, int narg, char **arg)
{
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
  } else if ((strcmp(arg[iarg], "precession") == 0) || (strcmp(arg[iarg], "g") == 0) ||
             (strcmp(arg[iarg], "maxiter") == 0) || (strcmp(arg[iarg], "tol") == 0)) {
    return FixNVESpinLLB::parse_extra(iarg, narg, arg);
  }
  return 0;
}

/* ---------------------------------------------------------------------- */

void FixNVESpinGLSD::init()
{
  FixNVESpinLLB::init();
  rmin_run = BIG;
}

/* ----------------------------------------------------------------------
   temperature, mobility, and random numbers of fix langevin/spin/glsd, or
   the mobility given on this fix for dynamics without a bath
------------------------------------------------------------------------- */

void FixNVESpinGLSD::init_bath()
{
  bathbit = 0;
  alpha = alpha_par = temp = sigma = kt_long = 0.0;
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

  bathbit = groupbit;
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
  temp = *ptemp;
  const double k = force->boltz * temp;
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
  const int use_sib = (scheme == SIB) ? 1 : 0;
  auto step = [this, use_sib](double h, int with_noise) {
    if (use_sib)
      glsd_sib(h, with_noise);
    else
      glsd_pc(h, with_noise);
  };

  if (noise_split && (kt > 0.0)) {
    step(0.5 * dtv, 0);
    glsd_noise(dtv);
    step(0.5 * dtv, 0);
  } else {
    step(dtv, 1);
  }

  // smallest spin magnitude after this step, for the output

  double local = BIG, global = BIG;
  const int n = (int) active.size();
  for (int i = 0; i < n; i++)
    if (active[i]) local = std::min(local, atom->sp[i][3]);
  MPI_Allreduce(&local, &global, 1, MPI_DOUBLE, MPI_MIN, world);
  rmin_run = std::min(rmin_run, global);
}

/* ----------------------------------------------------------------------
   start a step of length h: the active spins (in the group, with a finite
   magnitude), their spin vectors, and, with with_noise, the noise of the
   step, sqrt(2 lambda kT h) per component
------------------------------------------------------------------------- */

void FixNVESpinGLSD::start_step(double h, int with_noise)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  const size_t n3 = 3 * (size_t) nlocal;
  active.assign(nlocal, 0);
  s0.assign(n3, 0.0);
  s1.assign(n3, 0.0);
  smid.assign(n3, 0.0);
  kslope.assign(n3, 0.0);
  zeta.assign(n3, 0.0);

  const double sig = (with_noise && random && (kt > 0.0)) ? sqrt(2.0 * lambda * kt * h) : 0.0;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || (sp[i][3] <= 0.0)) continue;
    active[i] = 1;
    for (int d = 0; d < 3; d++) s0[3 * i + d] = s1[3 * i + d] = sp[i][d] * sp[i][3];
    if (sig > 0.0)
      for (int d = 0; d < 3; d++) zeta[3 * i + d] = sig * random->gaussian();
  }
}

/* ----------------------------------------------------------------------
   store the spin vectors s of the active atoms as direction and magnitude;
   with comm, communicate them to the ghost atoms
------------------------------------------------------------------------- */

void FixNVESpinGLSD::set_spins(const std::vector<double> &s, int comm_flag)
{
  double **sp = atom->sp;
  const int n = (int) active.size();
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    const double *v = &s[3 * i];
    const double smag = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    sp[i][3] = smag;
    if (smag > 0.0) {
      sp[i][0] = v[0] / smag;
      sp[i][1] = v[1] / smag;
      sp[i][2] = v[2] / smag;
    }
  }
  if (comm_flag) comm->forward_comm();
}

/* ----------------------------------------------------------------------
   H = -dE/dS of local atom i at the current spins, which must have been
   refreshed: the precession field without its radial part, scaled by
   hbar/|S|, and the longitudinal drive, scaled by hbar
------------------------------------------------------------------------- */

void FixNVESpinGLSD::effective_field(int i, double *hvec)
{
  double **sp = atom->sp;
  const double smag = sp[i][3];
  const double *s = sp[i];

  double fmi[3];
  spin_field(i, fmi);
  const double fs = fmi[0] * s[0] + fmi[1] * s[1] + fmi[2] * s[2];
  const double perp = hbar / smag;
  const double par = hbar * longitudinal_drive(i);
  for (int d = 0; d < 3; d++) hvec[d] = perp * (fmi[d] - fs * s[d]) + par * s[d];
}

/* ----------------------------------------------------------------------
   dS/dt = Gamma H x S + lambda H of local atom i with spin vector s in the
   field hvec; Gamma uses the current magnitude of atom i, which is |s|
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_rate(int i, const double *s, const double *hvec, double *rate)
{
  const double gamma = pscale * (larmor ? gfactor : atom->sp[i][3]) / hbar;
  rate[0] = gamma * (hvec[1] * s[2] - hvec[2] * s[1]) + lambda * hvec[0];
  rate[1] = gamma * (hvec[2] * s[0] - hvec[0] * s[2]) + lambda * hvec[1];
  rate[2] = gamma * (hvec[0] * s[1] - hvec[1] * s[0]) + lambda * hvec[2];
}

/* ----------------------------------------------------------------------
   predictor-corrector (Heun) step over time h, with the noise of a step h
   added to both stages with with_noise
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_pc(double h, int with_noise)
{
  start_step(h, with_noise);
  const int n = (int) active.size();

  // predictor, with every slope computed before any spin is moved

  refresh_field();
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    double hvec[3];
    effective_field(i, hvec);
    glsd_rate(i, &s0[3 * i], hvec, &kslope[3 * i]);
    for (int d = 0; d < 3; d++)
      s1[3 * i + d] = s0[3 * i + d] + h * kslope[3 * i + d] + zeta[3 * i + d];
  }
  set_spins(s1, 0);

  // corrector

  refresh_field();
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    double hvec[3], k2[3];
    effective_field(i, hvec);
    glsd_rate(i, &s1[3 * i], hvec, k2);
    for (int d = 0; d < 3; d++) smid[3 * i + d] = k2[d];
  }
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    for (int d = 0; d < 3; d++)
      s1[3 * i + d] = s0[3 * i + d] + 0.5 * h * (kslope[3 * i + d] + smid[3 * i + d]) +
          zeta[3 * i + d];
  }
  set_spins(s1, 1);
}

/* ----------------------------------------------------------------------
   implicit midpoint step over time h,
     S(t+h) = S(t) + h dS/dt( [S(t) + S(t+h)]/2 ) + noise,
   solved by iteration, one evaluation of the field of all spins per
   iteration
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_sib(double h, int with_noise)
{
  start_step(h, with_noise);
  const int n = (int) active.size();

  double residual = 0.0;
  for (int iter = 0; iter < maxiter; iter++) {
    for (int i = 0; i < n; i++)
      if (active[i])
        for (int d = 0; d < 3; d++) smid[3 * i + d] = 0.5 * (s0[3 * i + d] + s1[3 * i + d]);
    set_spins(smid, 0);
    refresh_field();

    double local = 0.0;
    for (int i = 0; i < n; i++) {
      if (!active[i]) continue;
      double hvec[3], rate[3];
      effective_field(i, hvec);
      glsd_rate(i, &smid[3 * i], hvec, rate);
      for (int d = 0; d < 3; d++) {
        const double next = s0[3 * i + d] + h * rate[d] + zeta[3 * i + d];
        local = std::max(local, fabs(next - s1[3 * i + d]));
        s1[3 * i + d] = next;
      }
    }

    MPI_Allreduce(&local, &residual, 1, MPI_DOUBLE, MPI_MAX, world);
    if (residual <= tolerance) break;
  }

  set_spins(s1, 1);

  nsolve++;
  if (residual > tolerance) nfail++;
  residual_max = std::max(residual_max, residual);
}

/* ----------------------------------------------------------------------
   thermal noise alone over time h, which is additive and integrated
   exactly: S += sqrt(2 lambda kT h) xi
------------------------------------------------------------------------- */

void FixNVESpinGLSD::glsd_noise(double h)
{
  start_step(h, 1);
  const int n = (int) active.size();
  for (int i = 0; i < n; i++)
    if (active[i])
      for (int d = 0; d < 3; d++) s1[3 * i + d] = s0[3 * i + d] + zeta[3 * i + d];
  set_spins(s1, 0);
}

/* ----------------------------------------------------------------------
   1-6 as fix nve/spin/llb, 7 = smallest spin magnitude after a step in
   this run (0 before the first step)
------------------------------------------------------------------------- */

double FixNVESpinGLSD::compute_vector(int n)
{
  if (n == 6) return (rmin_run < BIG) ? rmin_run : 0.0;
  return FixNVESpinLLB::compute_vector(n);
}
