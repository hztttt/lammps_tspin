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
FixStyle(recenter/spin,FixRecenterSpin);
// clang-format on
#else

#ifndef LMP_FIX_RECENTER_SPIN_H
#define LMP_FIX_RECENTER_SPIN_H

#include "fix.h"

namespace LAMMPS_NS {

class FixRecenterSpin : public Fix {
 public:
  FixRecenterSpin(class LAMMPS *, int, char **);
  int setmask() override;
  void init() override;
  void initial_integrate(int) override;
  void initial_integrate_respa(int, int, int) override;
  double compute_scalar() override;
  double compute_vector(int) override;

 private:
  int group2bit;
  int xflag, yflag, zflag;
  int xinitflag, yinitflag, zinitflag;
  int nlevels_respa;
  double xcom, ycom, zcom, xinit, yinit, zinit, masstotal, distance, shift[3];

  int spin_active(int) const;
  void spin_xcm(int, double &, double[3]) const;
};

}    // namespace LAMMPS_NS

#endif
#endif
