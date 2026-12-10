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

   Numerical schemes shared by the synchronous spin integrators.  Every
   step advances all spins of the group together, each spin seeing the
   field of the same configuration, so the result does not depend on the
   order of the atoms or on the domain decomposition.  The field is
   evaluated after the whole configuration of a stage has been stored in
   the atom arrays and communicated (Refresh), then the equation of motion
   is evaluated atom by atom (Omega, ScalarRate, VectorRate).

   Scheme sib: the implicit midpoint rule, the field taken at the midpoint
   of the step and the implicit equation solved by fixed-point iteration,
   one field evaluation per iteration, until the largest change of a spin
   falls below the tolerance or after maxiter iterations.
     spherical:  s(t+h) - s(t) = h omega(s_mid) x s_mid,
                 s_mid = (s(t) + s(t+h)) / |s(t) + s(t+h)|,
                 the spherical midpoint rule of McLachlan et al., Phys.
                 Rev. E 89, 061301 (2014), which is symplectic; each
                 iteration is a Cayley rotation, which keeps every spin
                 length exactly, and the first one is the predictor of the
                 semi-implicit scheme of Mentink et al., J. Phys.: Condens.
                 Matter 22, 176001 (2010)
     magnitude:  u(t+h) = u(t) + h du/dt( exp[(u(t) + u(t+h))/2] ) + noise,
                 u = ln |S|, with secant steps (see magnitude_sib())
     cartesian:  S(t+h) = S(t) + h dS/dt( [S(t) + S(t+h)]/2 ) + noise

   Scheme pc: the predictor-corrector (Heun) method, two field evaluations,
   every slope computed before any spin is moved:
     k1 = dy/dt(y(t)),  y_p = y(t) + h k1 (+ noise),
     k2 = dy/dt(y_p),   y(t+h) = y(t) + h (k1 + k2)/2 (+ noise),
   with the spin directions normalized after each stage.

   The noise of a step enters the magnitude and cartesian steps additively,
   the same random numbers in both stages of pc and in every iteration of
   sib; the thermal field of the spherical steps is part of Omega.
------------------------------------------------------------------------- */

#include "spin_integrator.h"

#include "atom.h"
#include "comm.h"

#include <algorithm>
#include <cmath>

using namespace LAMMPS_NS;

// secant steps of the magnitude sib step: smallest change of u from which
// the slope is estimated, and largest slope used (a slope near or above one
// would make the step large and is not expected for a stable well)

static constexpr double SECANT_MIN = 1.0e-13;
static constexpr double SECANT_MAX = 0.5;

/* ---------------------------------------------------------------------- */

SpinIntegrator::SpinIntegrator(LAMMPS *lmp) :
    Pointers(lmp), maxiter(10), tolerance(1.0e-12), nevals(0), nsolve(0), nfail(0),
    residual_max(0.0)
{
}

/* ---------------------------------------------------------------------- */

void SpinIntegrator::reset_stats()
{
  nevals = nsolve = nfail = 0;
  residual_max = 0.0;
}

/* ----------------------------------------------------------------------
   number of local atoms to loop over for the group igroup
------------------------------------------------------------------------- */

int SpinIntegrator::nlocal_group(int igroup) const
{
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;
  return nlocal;
}

/* ---------------------------------------------------------------------- */

void SpinIntegrator::refresh(const Refresh &update)
{
  update();
  nevals++;
}

/* ---------------------------------------------------------------------- */

void SpinIntegrator::record_solve(double residual)
{
  nsolve++;
  if (residual > tolerance) nfail++;
  residual_max = std::max(residual_max, residual);
}

/* ----------------------------------------------------------------------
   spin directions of the group over time h with scheme sib
------------------------------------------------------------------------- */

void SpinIntegrator::spherical_sib(int igroup, int groupbit, double h, const Omega &omega_of,
                                   const Refresh &update)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  const int nlocal = nlocal_group(igroup);

  sold.resize(3 * (size_t) nlocal);
  swork.resize(3 * (size_t) nlocal);

  for (int i = 0; i < nlocal; i++)
    for (int d = 0; d < 3; d++) sold[3 * i + d] = swork[3 * i + d] = sp[i][d];

  double residual = 0.0;
  for (int iter = 0; iter < maxiter; iter++) {

    // all spins of the group move to the current midpoint estimate before
    // any field is evaluated, so every spin sees the same configuration

    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit)) continue;
      double mid[3] = {sold[3 * i] + swork[3 * i], sold[3 * i + 1] + swork[3 * i + 1],
                       sold[3 * i + 2] + swork[3 * i + 2]};
      normalize(mid);
      sp[i][0] = mid[0];
      sp[i][1] = mid[1];
      sp[i][2] = mid[2];
    }
    refresh(update);

    // the Cayley rotation over h' is s(t+h) - s(t) = h' omega x sbar, with
    // the chord midpoint sbar = (s(t) + s(t+h))/2 of length cos(theta/2) for
    // a rotation by theta; h' = h / |sbar| of the current estimate makes the
    // converged step the spherical midpoint rule h omega(s_mid) x s_mid.
    // The spin of an atom without a magnetic moment is a zero vector, which
    // stays zero for any step: it keeps h, as normalize() leaves it alone.

    double local = 0.0;
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit)) continue;
      const double *s0 = &sold[3 * i];
      const double *s1 = &swork[3 * i];
      const double sbar[3] = {0.5 * (s0[0] + s1[0]), 0.5 * (s0[1] + s1[1]),
                              0.5 * (s0[2] + s1[2])};
      const double sbar_len = sqrt(sbar[0] * sbar[0] + sbar[1] * sbar[1] + sbar[2] * sbar[2]);
      const double hstep = (sbar_len > 1.0e-15) ? h / sbar_len : h;
      double omega[3], next[3];
      omega_of(i, sp[i], omega);
      cayley(s0, omega, hstep, next);
      normalize(next);
      for (int d = 0; d < 3; d++) {
        local = std::max(local, fabs(next[d] - swork[3 * i + d]));
        swork[3 * i + d] = next[d];
      }
    }

    MPI_Allreduce(&local, &residual, 1, MPI_DOUBLE, MPI_MAX, world);
    if (residual <= tolerance) break;
  }

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    sp[i][0] = swork[3 * i];
    sp[i][1] = swork[3 * i + 1];
    sp[i][2] = swork[3 * i + 2];
  }
  comm->forward_comm();

  record_solve(residual);
}

/* ----------------------------------------------------------------------
   spin directions of the group over time h with scheme pc
------------------------------------------------------------------------- */

void SpinIntegrator::spherical_pc(int igroup, int groupbit, double h, const Omega &omega_of,
                                  const Refresh &update)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  const int nlocal = nlocal_group(igroup);

  sold.resize(3 * (size_t) nlocal);
  swork.resize(3 * (size_t) nlocal);
  snew.resize(3 * (size_t) nlocal);

  for (int i = 0; i < nlocal; i++)
    for (int d = 0; d < 3; d++) sold[3 * i + d] = sp[i][d];

  // predictor: slope k1 = omega x s in swork, predicted spin in snew

  refresh(update);
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    const double *s = &sold[3 * i];
    double omega[3];
    omega_of(i, s, omega);
    double *k = &swork[3 * i];
    k[0] = omega[1] * s[2] - omega[2] * s[1];
    k[1] = omega[2] * s[0] - omega[0] * s[2];
    k[2] = omega[0] * s[1] - omega[1] * s[0];
    for (int d = 0; d < 3; d++) snew[3 * i + d] = sold[3 * i + d] + h * swork[3 * i + d];
    normalize(&snew[3 * i]);
  }

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    sp[i][0] = snew[3 * i];
    sp[i][1] = snew[3 * i + 1];
    sp[i][2] = snew[3 * i + 2];
  }

  // corrector: average of the two slopes, applied to s(t)

  refresh(update);
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    const double *s = &snew[3 * i];
    double omega[3], k2[3];
    omega_of(i, s, omega);
    k2[0] = omega[1] * s[2] - omega[2] * s[1];
    k2[1] = omega[2] * s[0] - omega[0] * s[2];
    k2[2] = omega[0] * s[1] - omega[1] * s[0];
    for (int d = 0; d < 3; d++)
      swork[3 * i + d] = sold[3 * i + d] + 0.5 * h * (swork[3 * i + d] + k2[d]);
    normalize(&swork[3 * i]);
  }

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    sp[i][0] = swork[3 * i];
    sp[i][1] = swork[3 * i + 1];
    sp[i][2] = swork[3 * i + 2];
  }
  comm->forward_comm();
}

/* ----------------------------------------------------------------------
   start a magnitude step: the active spins (in the group, with a finite
   magnitude), their u = ln |S|, and with noise, one random number of the
   noise of the step for each of them
------------------------------------------------------------------------- */

void SpinIntegrator::start_magnitude(int igroup, int groupbit, const Noise &noise)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  const int nlocal = nlocal_group(igroup);

  active.assign(nlocal, 0);
  u0.assign(nlocal, 0.0);
  u1.assign(nlocal, 0.0);
  k1.assign(nlocal, 0.0);
  lnoise.assign(nlocal, 0.0);

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || (sp[i][3] <= 0.0)) continue;
    active[i] = 1;
    u0[i] = u1[i] = log(sp[i][3]);
    if (noise) lnoise[i] = noise();
  }
}

/* ----------------------------------------------------------------------
   u = ln |S| of the group over time h with scheme sib.  The plain
   iteration u <- g(u) diverges for a spin whose drive changes quickly with
   its magnitude, h |dg/du| > 1, as for large magnitudes in a steep Landau
   energy, so from the second iteration on each spin takes a secant step
   with the slope of g estimated from its last two iterates, which needs no
   additional evaluation and converges to the same solution.
------------------------------------------------------------------------- */

void SpinIntegrator::magnitude_sib(int igroup, int groupbit, double h, const ScalarRate &rate,
                                   const Noise &noise, const Refresh &update)
{
  double **sp = atom->sp;
  start_magnitude(igroup, groupbit, noise);
  const int n = (int) active.size();

  uprev.assign(n, 0.0);
  gprev.assign(n, 0.0);

  double residual = 0.0;
  for (int iter = 0; iter < maxiter; iter++) {
    for (int i = 0; i < n; i++)
      if (active[i]) sp[i][3] = exp(0.5 * (u0[i] + u1[i]));
    refresh(update);

    double local = 0.0;
    for (int i = 0; i < n; i++) {
      if (!active[i]) continue;
      const double g = u0[i] + h * rate(i) + lnoise[i];
      double unew = g;
      if (iter > 0) {
        const double du = u1[i] - uprev[i];
        if (fabs(du) > SECANT_MIN) {
          const double slope = std::min((g - gprev[i]) / du, SECANT_MAX);
          unew = u1[i] + (g - u1[i]) / (1.0 - slope);
        }
      }
      local = std::max(local, fabs(unew - u1[i]));
      uprev[i] = u1[i];
      gprev[i] = g;
      u1[i] = unew;
    }

    MPI_Allreduce(&local, &residual, 1, MPI_DOUBLE, MPI_MAX, world);
    if (residual <= tolerance) break;
  }

  for (int i = 0; i < n; i++)
    if (active[i]) sp[i][3] = exp(u1[i]);
  comm->forward_comm();

  record_solve(residual);
}

/* ----------------------------------------------------------------------
   u = ln |S| of the group over time h with scheme pc
------------------------------------------------------------------------- */

void SpinIntegrator::magnitude_pc(int igroup, int groupbit, double h, const ScalarRate &rate,
                                  const Noise &noise, const Refresh &update)
{
  double **sp = atom->sp;
  start_magnitude(igroup, groupbit, noise);
  const int n = (int) active.size();

  // predictor, with every rate computed before any magnitude is changed

  refresh(update);
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    k1[i] = rate(i);
    u1[i] = u0[i] + h * k1[i] + lnoise[i];
  }
  for (int i = 0; i < n; i++)
    if (active[i]) sp[i][3] = exp(u1[i]);

  // corrector

  refresh(update);
  for (int i = 0; i < n; i++)
    if (active[i]) u1[i] = u0[i] + 0.5 * h * (k1[i] + rate(i)) + lnoise[i];
  for (int i = 0; i < n; i++)
    if (active[i]) sp[i][3] = exp(u1[i]);
  comm->forward_comm();
}

/* ----------------------------------------------------------------------
   additive noise of u = ln |S| alone, which is integrated exactly:
   u += one random number of noise per spin
------------------------------------------------------------------------- */

void SpinIntegrator::magnitude_noise(int igroup, int groupbit, const Noise &noise)
{
  double **sp = atom->sp;
  start_magnitude(igroup, groupbit, noise);
  const int n = (int) active.size();
  for (int i = 0; i < n; i++)
    if (active[i]) sp[i][3] = exp(u0[i] + lnoise[i]);
}

/* ----------------------------------------------------------------------
   start a cartesian step: the active spins (in the group, with a finite
   magnitude), their spin vectors, and with noise, three random numbers of
   the noise of the step for each of them
------------------------------------------------------------------------- */

void SpinIntegrator::start_cartesian(int igroup, int groupbit, const Noise &noise)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  const int nlocal = nlocal_group(igroup);

  const size_t n3 = 3 * (size_t) nlocal;
  active.assign(nlocal, 0);
  s0.assign(n3, 0.0);
  s1.assign(n3, 0.0);
  smid.assign(n3, 0.0);
  kslope.assign(n3, 0.0);
  zeta.assign(n3, 0.0);

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || (sp[i][3] <= 0.0)) continue;
    active[i] = 1;
    for (int d = 0; d < 3; d++) s0[3 * i + d] = s1[3 * i + d] = sp[i][d] * sp[i][3];
    if (noise)
      for (int d = 0; d < 3; d++) zeta[3 * i + d] = noise();
  }
}

/* ----------------------------------------------------------------------
   store the spin vectors s of the active atoms as direction and magnitude;
   with comm_flag, communicate them to the ghost atoms
------------------------------------------------------------------------- */

void SpinIntegrator::set_vectors(const std::vector<double> &s, int comm_flag)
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
   spin vectors of the group over time h with scheme sib
------------------------------------------------------------------------- */

void SpinIntegrator::cartesian_sib(int igroup, int groupbit, double h, const VectorRate &rate,
                                   const Noise &noise, const Refresh &update)
{
  start_cartesian(igroup, groupbit, noise);
  const int n = (int) active.size();

  double residual = 0.0;
  for (int iter = 0; iter < maxiter; iter++) {
    for (int i = 0; i < n; i++)
      if (active[i])
        for (int d = 0; d < 3; d++) smid[3 * i + d] = 0.5 * (s0[3 * i + d] + s1[3 * i + d]);
    set_vectors(smid, 0);
    refresh(update);

    double local = 0.0;
    for (int i = 0; i < n; i++) {
      if (!active[i]) continue;
      const double *a = &s0[3 * i];
      const double *b = &s1[3 * i];
      const double amag = sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2]);
      const double bmag = sqrt(b[0] * b[0] + b[1] * b[1] + b[2] * b[2]);
      const double smag = 0.5 * (amag + bmag);
      double k[3];
      rate(i, &smid[3 * i], smag, k);
      for (int d = 0; d < 3; d++) {
        const double next = s0[3 * i + d] + h * k[d] + zeta[3 * i + d];
        local = std::max(local, fabs(next - s1[3 * i + d]));
        s1[3 * i + d] = next;
      }
    }

    MPI_Allreduce(&local, &residual, 1, MPI_DOUBLE, MPI_MAX, world);
    if (residual <= tolerance) break;
  }

  set_vectors(s1, 1);

  record_solve(residual);
}

/* ----------------------------------------------------------------------
   spin vectors of the group over time h with scheme pc
------------------------------------------------------------------------- */

void SpinIntegrator::cartesian_pc(int igroup, int groupbit, double h, const VectorRate &rate,
                                  const Noise &noise, const Refresh &update)
{
  double **sp = atom->sp;
  start_cartesian(igroup, groupbit, noise);
  const int n = (int) active.size();

  // predictor, with every slope computed before any spin is moved

  refresh(update);
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    rate(i, &s0[3 * i], sp[i][3], &kslope[3 * i]);
    for (int d = 0; d < 3; d++)
      s1[3 * i + d] = s0[3 * i + d] + h * kslope[3 * i + d] + zeta[3 * i + d];
  }
  set_vectors(s1, 0);

  // corrector

  refresh(update);
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    double k2[3];
    rate(i, &s1[3 * i], sp[i][3], k2);
    for (int d = 0; d < 3; d++) smid[3 * i + d] = k2[d];
  }
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    for (int d = 0; d < 3; d++)
      s1[3 * i + d] = s0[3 * i + d] + 0.5 * h * (kslope[3 * i + d] + smid[3 * i + d]) +
          zeta[3 * i + d];
  }
  set_vectors(s1, 1);
}

/* ----------------------------------------------------------------------
   additive noise of the spin vectors alone, which is integrated exactly:
   S += three random numbers of noise per spin
------------------------------------------------------------------------- */

void SpinIntegrator::cartesian_noise(int igroup, int groupbit, const Noise &noise)
{
  start_cartesian(igroup, groupbit, noise);
  const int n = (int) active.size();
  for (int i = 0; i < n; i++)
    if (active[i])
      for (int d = 0; d < 3; d++) s1[3 * i + d] = s0[3 * i + d] + zeta[3 * i + d];
  set_vectors(s1, 0);
}

/* ----------------------------------------------------------------------
   rotate s about omega by the Cayley transform over time dt: the implicit
   midpoint step of ds/dt = omega x s for a fixed omega, which keeps |s|
------------------------------------------------------------------------- */

void SpinIntegrator::cayley(const double *s, const double *omega, double dt, double *out)
{
  const double a[3] = {0.5 * dt * omega[0], 0.5 * dt * omega[1], 0.5 * dt * omega[2]};
  const double a2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  const double axs[3] = {a[1] * s[2] - a[2] * s[1], a[2] * s[0] - a[0] * s[2],
                         a[0] * s[1] - a[1] * s[0]};
  const double ads = a[0] * s[0] + a[1] * s[1] + a[2] * s[2];
  const double inv = 1.0 / (1.0 + a2);
  out[0] = ((1.0 - a2) * s[0] + 2.0 * axs[0] + 2.0 * ads * a[0]) * inv;
  out[1] = ((1.0 - a2) * s[1] + 2.0 * axs[1] + 2.0 * ads * a[1]) * inv;
  out[2] = ((1.0 - a2) * s[2] + 2.0 * axs[2] + 2.0 * ads * a[2]) * inv;
}

/* ----------------------------------------------------------------------
   scale v to unit length; a zero vector, as for a non-magnetic atom, is
   left unchanged
------------------------------------------------------------------------- */

void SpinIntegrator::normalize(double *v)
{
  const double n2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2];
  if (n2 <= 1.0e-30) return;
  const double inv = 1.0 / sqrt(n2);
  v[0] *= inv;
  v[1] *= inv;
  v[2] *= inv;
}
