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

#ifndef LMP_SPIN_HAMILTONIAN_H
#define LMP_SPIN_HAMILTONIAN_H

#include "pointers.h"

#include <vector>

namespace LAMMPS_NS {

/* ----------------------------------------------------------------------
   the magnetic interactions as the spin integrators (fix nve/spin/sib,
   nve/spin/pc, nve/spin/llb, nve/spin/glsd) and fix mc/spin see them: the
   spin pair styles, fix precession/spin, the fixes acting on the spin
   magnitudes (SpinFieldFix), and fix setforce/spin, with their precession
   field, longitudinal drive, and single-site energy at the current
   configuration of the atoms
------------------------------------------------------------------------- */

class SpinHamiltonian : protected Pointers {
 public:
  enum { FIELD_AUTO, FIELD_PERSPIN, FIELD_GLOBAL };

  SpinHamiltonian(class LAMMPS *, class Fix *);

  void find_contributions();
  void init_field(int);
  void init_longitudinal();

  void refresh();
  void refresh_longitudinal();
  void evaluate_pair();

  void precession_field(int, double *);
  double longitudinal_drive(int);
  void gradient(int, double *);
  void rebuild_field(int, double *, int);
  void check_field(int, int, int, double *);
  double single_site_energy(int, const double *);

  std::vector<class PairSpin *> spin_pairs;    // spin pair styles, incl. sub-styles of hybrid
  std::vector<class FixPrecessionSpin *> precession_fixes;
  std::vector<class SpinFieldFix *> modulus_fixes;    // fixes with an energy of the spin magnitudes
  class FixSetForceSpin *setforce_fix;

  int field_global;       // 1 if the pair field is evaluated by re-running the pair style
  int field_tol_loose;    // 1 if the pair style may not reproduce its field exactly

 private:
  enum { PAIR_NONE, PAIR_PERSPIN, PAIR_GLOBAL };

  class Fix *owner;    // fix that uses these interactions, for its style in messages
  double hbar;         // reduced Planck constant (energy*time/rad)
  int pair_long;       // how the pair styles contribute to the longitudinal drive
  std::vector<class PairSpin *> full_pairs;    // spin pair styles with a longitudinal force
  std::vector<double> fsave;                   // atom forces kept across a pair re-run
};

}    // namespace LAMMPS_NS

#endif
