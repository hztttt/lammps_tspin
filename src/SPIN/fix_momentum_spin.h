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
FixStyle(momentum/spin,FixMomentumSpin);
// clang-format on
#else

#ifndef LMP_FIX_MOMENTUM_SPIN_H
#define LMP_FIX_MOMENTUM_SPIN_H

#include "fix.h"

namespace LAMMPS_NS {

class FixMomentumSpin : public Fix {
 public:
  FixMomentumSpin(class LAMMPS *, int, char **);
  int setmask() override;
  void init() override;
  void end_of_step() override;

 protected:
  int linear, angular, rescale;
  int xflag, yflag, zflag;
  int dynamic;
  double masstotal;

 private:
  int spin_active(int) const;
  void spin_xcm(int, double &, double[3]) const;
  void spin_vcm(int, double, double[3]) const;
  void spin_angmom_inertia(int, const double[3], double[3], double[3][3]) const;
  double spin_ke(int) const;
};

}    // namespace LAMMPS_NS

#endif
#endif
