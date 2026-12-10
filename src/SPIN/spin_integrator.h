/* -*- c++ -*- ----------------------------------------------------------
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
------------------------------------------------------------------------- */

#ifndef LMP_SPIN_INTEGRATOR_H
#define LMP_SPIN_INTEGRATOR_H

#include "pointers.h"

#include <functional>
#include <vector>

namespace LAMMPS_NS {

/* ----------------------------------------------------------------------
   the numerical schemes of the synchronous spin integrators: one step of
   the deterministic equation of motion with scheme sib (implicit midpoint
   rule, solved by iteration) or pc (predictor-corrector), for the spin
   directions (spherical), the logarithm of the spin magnitudes
   (magnitude), or the spin vectors (cartesian), and the exact steps of an
   additive noise.  The equation of motion is passed in by the fix that
   calls them.
------------------------------------------------------------------------- */

class SpinIntegrator : protected Pointers {
 public:
  // make the current configuration known to the ghost atoms, re-running
  // the pair style where the field needs it
  using Refresh = std::function<void()>;
  // precession vector of local atom i with spin direction s, from the field
  // of the current configuration:  ds/dt = omega x s
  using Omega = std::function<void(int, const double *, double *)>;
  // du/dt of local atom i, u = ln |S|, at the current configuration
  using ScalarRate = std::function<double(int)>;
  // dS/dt of local atom i with spin vector S, at the current configuration,
  // with the spin magnitude of the stage: that of the configuration in the
  // stages of pc, the mean of the magnitudes at the two ends of the step,
  // (|S(t)| + |S(t+h)|)/2 of the current estimate, in the iterations of sib
  using VectorRate = std::function<void(int, const double *, double, double *)>;
  // one random number of the noise of a step, with its standard deviation
  using Noise = std::function<double()>;

  SpinIntegrator(class LAMMPS *);

  int maxiter;           // largest number of field evaluations of one sib solve
  double tolerance;      // convergence criterion of a sib solve
  bigint nevals;         // field evaluations in this run
  bigint nsolve, nfail;  // sib solves in this run, and those without convergence
  double residual_max;   // largest final change of a sib solve in this run

  void reset_stats();

  void spherical_sib(int, int, double, const Omega &, const Refresh &);
  void spherical_pc(int, int, double, const Omega &, const Refresh &);

  void magnitude_sib(int, int, double, const ScalarRate &, const Noise &, const Refresh &);
  void magnitude_pc(int, int, double, const ScalarRate &, const Noise &, const Refresh &);
  void magnitude_noise(int, int, const Noise &);

  void cartesian_sib(int, int, double, const VectorRate &, const Noise &, const Refresh &);
  void cartesian_pc(int, int, double, const VectorRate &, const Noise &, const Refresh &);
  void cartesian_noise(int, int, const Noise &);

  // atoms moved by the last magnitude or cartesian step
  const std::vector<int> &active_atoms() const { return active; }

  static void cayley(const double *, const double *, double, double *);
  static void normalize(double *);

 private:
  std::vector<double> sold, swork, snew;    // spherical: directions
  std::vector<int> active;                  // magnitude, cartesian: atoms moved
  std::vector<double> u0, u1, k1, lnoise, uprev, gprev;    // magnitude: u = ln |S|
  std::vector<double> s0, s1, smid, kslope, zeta;          // cartesian: S = |S| s

  int nlocal_group(int) const;
  void refresh(const Refresh &);
  void record_solve(double);
  void start_magnitude(int, int, const Noise &);
  void start_cartesian(int, int, const Noise &);
  void set_vectors(const std::vector<double> &, int);
};

}    // namespace LAMMPS_NS

#endif
