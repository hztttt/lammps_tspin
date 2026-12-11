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

#ifndef LMP_SPIN_FORCE_H
#define LMP_SPIN_FORCE_H

#include "pointers.h"

#include <vector>

namespace LAMMPS_NS {

/* ----------------------------------------------------------------------
   magnetic force fm = |S|/hbar (-dE/dS) on the spins at the configuration
   stored in the atom arrays, for the synchronous spin integrators (fix
   nve/spin/llg, nve/spin/glsd), which need it at the intermediate
   configurations of a timestep
------------------------------------------------------------------------- */

class SpinForce : protected Pointers {
 public:
  enum { RAW, FULL };    // the parts of the force returned by magnetic_force()

  SpinForce(class LAMMPS *, class Fix *);

  void find_contributions();
  void init_field();
  void classify();
  int magnitude_energy() const;

  void refresh();
  int can_take_force_field() const;
  void take_force_field();
  void magnetic_force(int, double *, int, const double *pair = nullptr);
  void force_field(int, double *, int);
  void check(int, int, double *);

  class FixSetForceSpin *setforce_fix;

 private:
  class Fix *owner;       // fix that uses the force, for its style in messages
  int field_global;       // 1 if the pair field is evaluated by re-running the pair style
  int field_tol_loose;    // 1 if the pair style may not reproduce its field exactly
  int classified;         // 1 once classify() has been called
  int global_full;        // 1 if the field of the re-run pair style is a full gradient

  std::vector<class PairSpin *> spin_pairs;    // spin pair styles, incl. sub-styles of hybrid
  std::vector<int> pair_full;                  // 1 if a spin pair style gives the full gradient
  std::vector<class FixPrecessionSpin *> precession_fixes;
  std::vector<class FixLandauSpin *> modulus_fixes;    // fixes with an energy of the spin magnitudes
  std::vector<double> fsave;                          // atom forces kept across a pair re-run

  void evaluate_pair();
  double fix_field(int, double *);
};

}    // namespace LAMMPS_NS

#endif
