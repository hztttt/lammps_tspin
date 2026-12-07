/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   Steve Plimpton, sjplimp@sandia.gov

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(spring/spin/mod,FixSpinSpringModulus);
// clang-format on
#else

#ifndef LMP_FIX_SPIN_SPRING_MODULUS_H
#define LMP_FIX_SPIN_SPRING_MODULUS_H

#include "fix.h"
#include "spin_field_fix.h"

namespace LAMMPS_NS {

class FixSpinSpringModulus : public Fix, public SpinFieldFix {
 public:
  FixSpinSpringModulus(class LAMMPS *, int, char **);
  ~FixSpinSpringModulus() override;
  int setmask() override;
  void init() override;
  void setup(int) override;
  void min_setup(int) override;
  void post_force(int) override;
  void compute_single_spin_field(int, double *) override;
  void post_force_respa(int, int, int) override;
  void min_post_force(int) override;
  double compute_scalar() override;
  double memory_usage() override;

 private:
  double k, s0, espring;
  int ilevel_respa;
};

}    // namespace LAMMPS_NS

#endif
#endif
