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
   is evaluated atom by atom (Omega, VectorRate).

   Scheme sib: the implicit midpoint rule, the field taken at the midpoint
   of the step and the implicit equation solved by fixed-point iteration,
   one field evaluation per iteration, until the largest change of a spin
   falls below the tolerance, stops decreasing (the rounding level of the
   field), or after maxiter iterations.
     spherical:  s(t+h) - s(t) = h omega(s_mid) x s_mid,
                 s_mid = (s(t) + s(t+h)) / |s(t) + s(t+h)|,
                 the spherical midpoint rule of McLachlan et al., Phys.
                 Rev. E 89, 061301 (2014), which is symplectic; each
                 iteration is a Cayley rotation, which keeps every spin
                 length exactly, and the first one is the predictor of the
                 semi-implicit scheme of Mentink et al., J. Phys.: Condens.
                 Matter 22, 176001 (2010)
     cartesian:  S(t+h) = S(t) + h dS/dt( [S(t) + S(t+h)]/2 ),
                 dS/dt = omega x S + drift; each iteration solves the part
                 linear in S(t+h) exactly (a Cayley transform of the
                 precession), as in the GLSD integrator of GPUMD
   Both iterations solve the same linear equation for the new spin with
   omega and drift frozen (cayley_solve()); the spherical one has no drift.

   Scheme pc: the predictor-corrector (Heun) method, two field evaluations,
   every slope computed before any spin is moved:
     k1 = dy/dt(y(t)),  y_p = y(t) + h k1,
     k2 = dy/dt(y_p),   y(t+h) = y(t) + h (k1 + k2)/2,
   with the spin directions normalized after each stage.

   A spin that is not a finite number stops the run.

   These steps integrate the deterministic equation only.  The thermal
   noise enters between two half steps: as the random rotation of the
   directions in fix nve/spin/llg, and as the exact additive increments of
   the spin vectors in fix nve/spin/glsd.
------------------------------------------------------------------------- */

#include "spin_integrator.h"

#include "atom.h"
#include "comm.h"
#include "error.h"

#include <algorithm>
#include <cmath>
#include <limits>

using namespace LAMMPS_NS;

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

/* ----------------------------------------------------------------------
   make the field of the current configuration available; counts the
   evaluations of the field, not the fields taken from the force computation
------------------------------------------------------------------------- */

void SpinIntegrator::refresh(const Refresh &update)
{
  if (update()) nevals++;
}

/* ---------------------------------------------------------------------- */

void SpinIntegrator::record_solve(double residual)
{
  nsolve++;
  if (residual > tolerance) nfail++;
  residual_max = std::max(residual_max, residual);
}

/* ----------------------------------------------------------------------
   stop the run if a step produced a spin that is not a finite number;
   bad is nonzero on the processors that found one
------------------------------------------------------------------------- */

void SpinIntegrator::check_finite(int bad)
{
  int any = 0;
  MPI_Allreduce(&bad, &any, 1, MPI_INT, MPI_MAX, world);
  if (any) stop_nonfinite();
}

/* ----------------------------------------------------------------------
   the error of check_finite(), called on all processors
------------------------------------------------------------------------- */

void SpinIntegrator::stop_nonfinite()
{
  error->all(FLERR, Error::NOLASTLINE,
             "Spin integration produced a spin that is not a finite number; reduce the "
             "timestep or check the magnetic interactions");
}

/* ----------------------------------------------------------------------
   true when the change of an iteration of sib has not fallen below the
   smallest change so far for two iterations in a row.  The changes of a
   converging iteration shrink until they reach the rounding level of the
   field, which for a model evaluated in single precision lies far above
   the default tolerance; further iterations cannot go below it.
------------------------------------------------------------------------- */

bool SpinIntegrator::stalled(double residual, double &best, int &nstall) const
{
  if (residual < best) {
    best = residual;
    nstall = 0;
    return false;
  }
  return ++nstall >= 2;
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
  double best = std::numeric_limits<double>::max();
  int nstall = 0;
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

    double local[2] = {0.0, 0.0};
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
      const double a[3] = {0.5 * hstep * omega[0], 0.5 * hstep * omega[1],
                           0.5 * hstep * omega[2]};
      const double b[3] = {s0[0] + (a[1] * s0[2] - a[2] * s0[1]),
                           s0[1] + (a[2] * s0[0] - a[0] * s0[2]),
                           s0[2] + (a[0] * s0[1] - a[1] * s0[0])};
      cayley_solve(a, b, next);
      normalize(next);
      for (int d = 0; d < 3; d++) {
        if (!std::isfinite(next[d])) local[1] = 1.0;
        local[0] = std::max(local[0], fabs(next[d] - swork[3 * i + d]));
        swork[3 * i + d] = next[d];
      }
    }

    double all[2];
    MPI_Allreduce(local, all, 2, MPI_DOUBLE, MPI_MAX, world);
    if (all[1] > 0.0) stop_nonfinite();    // all[1] is already the global flag
    residual = all[0];
    if ((residual <= tolerance) || stalled(residual, best, nstall)) break;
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

  int bad = 0;
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    sp[i][0] = swork[3 * i];
    sp[i][1] = swork[3 * i + 1];
    sp[i][2] = swork[3 * i + 2];
    for (int d = 0; d < 3; d++)
      if (!std::isfinite(swork[3 * i + d])) bad = 1;
  }
  check_finite(bad);
  comm->forward_comm();
}

/* ----------------------------------------------------------------------
   start a cartesian step: the active spins (in the group, with a finite
   magnitude) and their spin vectors
------------------------------------------------------------------------- */

void SpinIntegrator::start_cartesian(int igroup, int groupbit)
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

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || (sp[i][3] <= 0.0)) continue;
    active[i] = 1;
    for (int d = 0; d < 3; d++) s0[3 * i + d] = s1[3 * i + d] = sp[i][d] * sp[i][3];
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
   spin vectors of the group over time h with scheme sib: the implicit
   midpoint rule S(t+h) = S(t) + h [omega x Sbar + drift], with omega and
   drift evaluated at the midpoint Sbar = (S(t) + S(t+h))/2.  With omega and
   drift frozen at the current estimate, the equation is linear in S(t+h)
   and is solved exactly: with a = h omega / 2,
     (1 - A) S(t+h) = b,   A v = a x v,   b = S(t) + a x S(t) + h drift,
     S(t+h) = [b + a x b + (a.b) a] / (1 + a^2),
   the Cayley transform of the precession, so the iteration only has to
   follow the change of omega and drift with the spins.  Without drift,
   every iteration keeps |S| exactly.  The component of omega along
   the current midpoint is removed first: at convergence it adds nothing,
   since omega x Sbar is all that enters, but a large one, such as that of
   a field along the spins from an energy of the spin magnitudes, would
   slow the iteration down, since the field of the estimate is frozen
   while the spin is not.
------------------------------------------------------------------------- */

void SpinIntegrator::cartesian_sib(int igroup, int groupbit, double h, const VectorRate &rate,
                                   const Refresh &update)
{
  start_cartesian(igroup, groupbit);
  const int n = (int) active.size();

  double residual = 0.0;
  double best = std::numeric_limits<double>::max();
  int nstall = 0;
  for (int iter = 0; iter < maxiter; iter++) {
    for (int i = 0; i < n; i++)
      if (active[i])
        for (int d = 0; d < 3; d++) smid[3 * i + d] = 0.5 * (s0[3 * i + d] + s1[3 * i + d]);
    set_vectors(smid, 0);
    refresh(update);

    double local[2] = {0.0, 0.0};
    for (int i = 0; i < n; i++) {
      if (!active[i]) continue;
      const double *x0 = &s0[3 * i];
      double omega[3], drift[3];
      rate(i, omega, drift);
      const double *m = &smid[3 * i];
      const double m2 = m[0] * m[0] + m[1] * m[1] + m[2] * m[2];
      if (m2 > 0.0) {
        const double om = (omega[0] * m[0] + omega[1] * m[1] + omega[2] * m[2]) / m2;
        for (int d = 0; d < 3; d++) omega[d] -= om * m[d];
      }

      const double a[3] = {0.5 * h * omega[0], 0.5 * h * omega[1], 0.5 * h * omega[2]};
      const double b[3] = {x0[0] + (a[1] * x0[2] - a[2] * x0[1]) + h * drift[0],
                           x0[1] + (a[2] * x0[0] - a[0] * x0[2]) + h * drift[1],
                           x0[2] + (a[0] * x0[1] - a[1] * x0[0]) + h * drift[2]};
      double next[3];
      cayley_solve(a, b, next);
      for (int d = 0; d < 3; d++) {
        if (!std::isfinite(next[d])) local[1] = 1.0;
        local[0] = std::max(local[0], fabs(next[d] - s1[3 * i + d]));
        s1[3 * i + d] = next[d];
      }
    }

    double all[2];
    MPI_Allreduce(local, all, 2, MPI_DOUBLE, MPI_MAX, world);
    if (all[1] > 0.0) stop_nonfinite();    // all[1] is already the global flag
    residual = all[0];
    if ((residual <= tolerance) || stalled(residual, best, nstall)) break;
  }

  set_vectors(s1, 1);

  record_solve(residual);
}

/* ----------------------------------------------------------------------
   spin vectors of the group over time h with scheme pc
------------------------------------------------------------------------- */

void SpinIntegrator::cartesian_pc(int igroup, int groupbit, double h, const VectorRate &rate,
                                  const Refresh &update)
{
  start_cartesian(igroup, groupbit);
  const int n = (int) active.size();

  auto slope = [&rate](int i, const double *x, double *k) {
    double omega[3], drift[3];
    rate(i, omega, drift);
    k[0] = omega[1] * x[2] - omega[2] * x[1] + drift[0];
    k[1] = omega[2] * x[0] - omega[0] * x[2] + drift[1];
    k[2] = omega[0] * x[1] - omega[1] * x[0] + drift[2];
  };

  // predictor, with every slope computed before any spin is moved

  refresh(update);
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    slope(i, &s0[3 * i], &kslope[3 * i]);
    for (int d = 0; d < 3; d++)
      s1[3 * i + d] = s0[3 * i + d] + h * kslope[3 * i + d];
  }
  set_vectors(s1, 0);

  // corrector

  refresh(update);
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    slope(i, &s1[3 * i], &smid[3 * i]);
  }
  int bad = 0;
  for (int i = 0; i < n; i++) {
    if (!active[i]) continue;
    for (int d = 0; d < 3; d++) {
      s1[3 * i + d] = s0[3 * i + d] + 0.5 * h * (kslope[3 * i + d] + smid[3 * i + d]);
      if (!std::isfinite(s1[3 * i + d])) bad = 1;
    }
  }
  check_finite(bad);
  set_vectors(s1, 1);
}

/* ----------------------------------------------------------------------
   solve x - a x x = b for x: x = (b + a x b + (a.b) a) / (1 + a^2).  With
   a = h omega / 2 and b = s + a x s + h drift, x is the implicit midpoint
   step x - s = h [omega x (s + x)/2 + drift] of ds/dt = omega x s + drift
   for a fixed omega and drift.  Without drift, x is s rotated about omega
   by the angle 2 atan(h |omega| / 2), the Cayley transform, and |x| = |s|.
------------------------------------------------------------------------- */

void SpinIntegrator::cayley_solve(const double *a, const double *b, double *x)
{
  const double a2 = a[0] * a[0] + a[1] * a[1] + a[2] * a[2];
  const double ab = a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  const double axb[3] = {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
                         a[0] * b[1] - a[1] * b[0]};
  const double inv = 1.0 / (1.0 + a2);
  for (int d = 0; d < 3; d++) x[d] = (b[d] + axb[d] + ab * a[d]) * inv;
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
