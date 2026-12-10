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

#ifdef FIX_CLASS
// clang-format off
FixStyle(langevin/spin/llg,FixLangevinSpinLLG);
// clang-format on
#else

#ifndef LMP_FIX_LANGEVIN_SPIN_LLG_H
#define LMP_FIX_LANGEVIN_SPIN_LLG_H

#include "fix_langevin_spin_base.h"

namespace LAMMPS_NS {

class FixLangevinSpinLLG : public FixLangevinSpinBase {
 public:
  FixLangevinSpinLLG(class LAMMPS *, int, char **);

  void init() override;
  void *extract(const char *, int &) override;
  double transverse_damping() const { return alpha; }
  bool has_transverse_noise() const { return transverse_sigma > 0.0; }
  virtual void reset_transverse_noise(double hbar, double dt);
  double transverse_noise(int integration_groupbit, double dt, double dtv, std::vector<double> &);

 protected:
  FixLangevinSpinLLG(class LAMMPS *, int, char **, bool parse);
  double alpha;
  double transverse_sigma;
};

}    // namespace LAMMPS_NS

#endif
#endif
