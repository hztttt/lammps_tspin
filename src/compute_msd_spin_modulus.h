/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   Mean squared displacement of spin modulus.
------------------------------------------------------------------------- */

#ifdef COMPUTE_CLASS
// clang-format off
ComputeStyle(msd/spin/mod,ComputeMSDSpinModulus);
// clang-format on
#else

#ifndef LMP_COMPUTE_MSD_SPIN_MODULUS_H
#define LMP_COMPUTE_MSD_SPIN_MODULUS_H

#include "compute.h"

namespace LAMMPS_NS {

class ComputeMSDSpinModulus : public Compute {
 public:
  ComputeMSDSpinModulus(class LAMMPS *, int, char **);
  ~ComputeMSDSpinModulus() override;
  void init() override;
  double compute_scalar() override;
  void set_arrays(int) override;

 protected:
  int avflag;
  int naverage;
  bigint nmsd;
  char *id_fix;
  class FixStore *fix;
};

}    // namespace LAMMPS_NS

#endif
#endif
