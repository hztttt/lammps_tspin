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

#include <vector>

namespace LAMMPS_NS {

class FixNVESpinGLSD : public FixNVESpinBase {
 public:
  FixNVESpinGLSD(class LAMMPS *, int, char **);

  void init() override;
  double compute_vector(int) override;

 protected:
  double gfactor;        // g of the Larmor precession, Gamma = g/hbar
  double lambda;         // mobility from fix langevin/spin/glsd, muB^2/(energy*time); 0 without
  class FixLangevinSpinGLSD *glsd_bath;
  double rmin_run;       // smallest spin magnitude after a step in this run, this processor
  std::vector<double> noise_inc;    // random increments of the spin vectors for a step

  int parse_extra(int, int, char **) override;
  void init_bath() override;
  void check_magnitude_energy() override;
  void advance_spins() override;

  void advance_cartesian(double dt);
  void langevin_cartesian(double dt);
  void glsd_terms(const double *field, double *omega, double *drift) const;
};

}    // namespace LAMMPS_NS

#endif
#endif
