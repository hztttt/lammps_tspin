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
FixStyle(nve/spin/llg,FixNVESpinLLG);
// clang-format on
#else

#ifndef LMP_FIX_NVE_SPIN_LLG_H
#define LMP_FIX_NVE_SPIN_LLG_H

#include "fix_nve_spin_base.h"

#include <vector>

namespace LAMMPS_NS {

class FixNVESpinLLG : public FixNVESpinBase {
 public:
  FixNVESpinLLG(class LAMMPS *, int, char **);
  void reset_dt() override;

 protected:
  FixNVESpinLLG(class LAMMPS *, int, char **, int);

  // spin bath: transverse damping and thermal field

  int bathbit;     // group bit of the bath, 0 if there is none
  double alpha;    // transverse (Gilbert) damping
  class FixLangevinSpinLLG *transverse_bath;
  std::vector<double> fm_rand;    // random magnetic force for the transverse step

  void init_bath() override;
  void advance_spins() override;

  void advance_transverse(double dt);
  void langevin_transverse(double dt);
  double damping(int) const;
  virtual double precession_scale(int) const { return 1.0; }
  void transverse_omega(int i, const double *sp, const double *fm, double *omega);

  static void llg_omega(const double *sp, const double *fm, double alpha, double scale,
                        double *omega);
};

}    // namespace LAMMPS_NS

#endif
#endif
