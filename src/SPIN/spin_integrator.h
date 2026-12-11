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
   directions (spherical) or the spin vectors (cartesian), and the exact
   steps of an additive noise.  The equation of motion is passed in by the fix that
   calls them.
------------------------------------------------------------------------- */

class SpinIntegrator : protected Pointers {
 public:
  // make the field of the current configuration available: communicate it
  // to the ghost atoms and re-run the pair style where the field needs it;
  // false if the field of the last force computation stood for it instead
  using Refresh = std::function<bool()>;
  // precession vector of local atom i with spin direction s, from the field
  // of the current configuration:  ds/dt = omega x s
  using Omega = std::function<void(int, const double *, double *)>;
  // right-hand side dS/dt = omega x S + drift of local atom i at the
  // current configuration, given as the precession vector omega and the drift
  using VectorRate = std::function<void(int, double *, double *)>;

  SpinIntegrator(class LAMMPS *);

  int maxiter;           // largest number of field evaluations of one sib solve
  double tolerance;      // convergence criterion of a sib solve
  bigint nevals;         // field evaluations in this run
  bigint nsolve, nfail;  // sib solves in this run, and those without convergence
  double residual_max;   // largest final change of a sib solve in this run

  void reset_stats();

  void spherical_sib(int, int, double, const Omega &, const Refresh &);
  void spherical_pc(int, int, double, const Omega &, const Refresh &);

  void cartesian_sib(int, int, double, const VectorRate &, const Refresh &);
  void cartesian_pc(int, int, double, const VectorRate &, const Refresh &);

  // atoms moved by the last cartesian step
  const std::vector<int> &active_atoms() const { return active; }

  static void normalize(double *);

 private:
  std::vector<double> sold, swork, snew;    // spherical: directions
  std::vector<int> active;                  // cartesian: atoms moved
  std::vector<double> s0, s1, smid, kslope;          // cartesian: S = |S| s

  int nlocal_group(int) const;
  void refresh(const Refresh &);
  void record_solve(double);
  void check_finite(int);
  void stop_nonfinite();
  bool stalled(double, double &, int &) const;
  static void cayley_solve(const double *, const double *, double *);
  void start_cartesian(int, int);
  void set_vectors(const std::vector<double> &, int);
};

}    // namespace LAMMPS_NS

#endif
