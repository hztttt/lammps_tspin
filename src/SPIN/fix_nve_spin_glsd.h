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
FixStyle(nve/spin/glsd,FixNVESpinGLSD);
// clang-format on
#else

#ifndef LMP_FIX_NVE_SPIN_GLSD_H
#define LMP_FIX_NVE_SPIN_GLSD_H

#include "fix_nve_spin_llb.h"

#include <vector>

namespace LAMMPS_NS {

class FixNVESpinGLSD : public FixNVESpinLLB {
 public:
  FixNVESpinGLSD(class LAMMPS *, int, char **);

  void init() override;
  double compute_vector(int) override;

 protected:
  double pscale;         // factor of the precession term
  double lambda;         // mobility of the spin vectors, muB^2/(energy*time)
  double kt;             // kB T of the thermal noise, 0 without it
  double lambda_user;    // mobility given on this fix, for dynamics without a bath
  int user_lambda;       // 1 if lambda was given on this fix
  double rmin_run;       // smallest spin magnitude after a step in this run

  std::vector<double> s0, s1, smid, kslope, zeta;

  int parse_extra(int, int, char **) override;
  void init_bath() override;
  void advance_spins() override;

  void start_step(double, int);
  void set_spins(const std::vector<double> &, int);
  void effective_field(int, double *);
  void glsd_rate(int, const double *, const double *, double *);
  void glsd_pc(double, int);
  void glsd_sib(double, int);
  void glsd_noise(double);
};

}    // namespace LAMMPS_NS

#endif
#endif
