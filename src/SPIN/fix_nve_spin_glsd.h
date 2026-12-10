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

#include "fix_nve_spin_base.h"

namespace LAMMPS_NS {

class FixNVESpinGLSD : public FixNVESpinBase {
 public:
  FixNVESpinGLSD(class LAMMPS *, int, char **);

  void init() override;
  double compute_vector(int) override;

 protected:
  double scale;          // factor of the precession term
  double lambda;         // mobility of the spin vectors, muB^2/(energy*time)
  class FixLangevinSpinGLSD *glsd_bath;
  double lambda_user;    // mobility given on this fix, for dynamics without a bath
  int user_lambda;       // 1 if lambda was given on this fix
  double rmin_run;       // smallest spin magnitude after a step in this run, this processor

  int parse_extra(int, int, char **) override;
  void init_bath() override;
  void check_magnitude_energy() override;
  void advance_spins() override;

  void advance_cartesian(double dt);
  void langevin_cartesian(double dt);
  void glsd_rate(const double *moment, double smag, const double *field, double *rate);
};

}    // namespace LAMMPS_NS

#endif
#endif
