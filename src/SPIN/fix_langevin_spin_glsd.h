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

#ifdef FIX_CLASS
// clang-format off
FixStyle(langevin/spin/glsd,FixLangevinSpinGLSD);
// clang-format on
#else

#ifndef LMP_FIX_LANGEVIN_SPIN_GLSD_H
#define LMP_FIX_LANGEVIN_SPIN_GLSD_H

#include "fix_langevin_spin_base.h"

#include <vector>

namespace LAMMPS_NS {

class FixLangevinSpinGLSD : public FixLangevinSpinBase {
 public:
  FixLangevinSpinGLSD(class LAMMPS *, int, char **);

  void init() override;
  void *extract(const char *, int &) override;

  double mobility() const { return lambda; }
  bool has_noise() const;
  double cartesian_noise(int integration_groupbit, double dt, std::vector<double> &increments);

 protected:
  double lambda;    // mobility of the spin vectors, muB^2/(energy*time)
};

}    // namespace LAMMPS_NS

#endif
#endif
