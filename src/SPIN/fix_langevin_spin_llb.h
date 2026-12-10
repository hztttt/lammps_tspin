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
FixStyle(langevin/spin/llb,FixLangevinSpinLLB);
// clang-format on
#else

#ifndef LMP_FIX_LANGEVIN_SPIN_LLB_H
#define LMP_FIX_LANGEVIN_SPIN_LLB_H

#include "fix_langevin_spin_llg.h"

#include <functional>

namespace LAMMPS_NS {

class FixLangevinSpinLLB : public FixLangevinSpinLLG {
 public:
  FixLangevinSpinLLB(class LAMMPS *, int, char **);

  void init() override;
  void *extract(const char *, int &) override;

  double longitudinal_damping() const { return alpha_par; }
  double longitudinal_thermal_energy() const;
  void reset_transverse_noise(double hbar, double dt) override;
  // increment of u = ln |S| by the thermal noise over time dt
  std::function<double()> longitudinal_noise(double hbar, double dt);

 protected:
  double alpha_par;     // longitudinal damping
  int tnoise, lnoise;    // 1 if the transverse / longitudinal thermal noise is applied
};

}    // namespace LAMMPS_NS

#endif
#endif
