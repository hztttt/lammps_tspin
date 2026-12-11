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

#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(temp/spin,ComputeTempSpin);
// clang-format on
#else

#ifndef LMP_COMPUTE_TEMP_SPIN_H
#define LMP_COMPUTE_TEMP_SPIN_H

#include "compute.h"

namespace LAMMPS_NS {

class ComputeTempSpin : public Compute {
 public:
  ComputeTempSpin(class LAMMPS *, int, char **);
  ~ComputeTempSpin() override;
  void init() override;
  void init_list(int, class NeighList *) override;
  void compute_vector() override;

 private:
  double cutoff;                 // range of the neighbour directions of the probe
  int cutoff_user;               // 1 if cutoff was given by the user
  class NeighList *list;
  class FixNVESpinBase *glsd;    // fix nve/spin/glsd, for the longitudinal temperature
};

}    // namespace LAMMPS_NS

#endif
#endif
