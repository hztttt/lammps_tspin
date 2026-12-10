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
FixStyle(nve/spin/llb,FixNVESpinLLB);
// clang-format on
#else

#ifndef LMP_FIX_NVE_SPIN_LLB_H
#define LMP_FIX_NVE_SPIN_LLB_H

#include "fix_nve_spin_llg.h"

namespace LAMMPS_NS {

class FixNVESpinLLB : public FixNVESpinLLG {
 public:
  FixNVESpinLLB(class LAMMPS *, int, char **);

  void init() override;

 protected:
  double alpha_par;       // longitudinal damping
  class FixLangevinSpinLLB *llb_bath;
  double kt_long;         // kB T of the longitudinal noise, 0 without it
  int user_alpha_perp;    // 1 if alpha_perp was given on this fix
  int user_alpha_par;     // 1 if alpha_par was given on this fix
  double alpha_perp_user, alpha_par_user;

  int parse_extra(int, int, char **) override;
  void init_bath() override;
  void check_magnitude_energy() override;
  void advance_spins() override;
  double precession_scale(int) const override;

  double longitudinal_rate(int i);
  void advance_longitudinal(double dt);
  void langevin_longitudinal(double dt);
};

}    // namespace LAMMPS_NS

#endif
#endif
