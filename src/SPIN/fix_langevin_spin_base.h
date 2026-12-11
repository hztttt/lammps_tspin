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

#ifndef LMP_FIX_LANGEVIN_SPIN_BASE_H
#define LMP_FIX_LANGEVIN_SPIN_BASE_H

#include "fix.h"

#include <memory>
#include <vector>

namespace LAMMPS_NS {

struct LangevinSpinRandomState;

class FixLangevinSpinBase : public Fix {
 public:
  int setmask() override;

  void create_random(std::shared_ptr<LangevinSpinRandomState> &, std::vector<double> &);
  static void write_random_state(FILE *, class LAMMPS *,
                                 const std::shared_ptr<LangevinSpinRandomState> &);
  static std::vector<double> read_random_state(char *);

 protected:
  FixLangevinSpinBase(class LAMMPS *, int, char **);
  double thermal_energy() const;
  double gaussian();

  double temp;
  int seed;
  int seed_offset;

 private:
  std::shared_ptr<LangevinSpinRandomState> random;
};

}    // namespace LAMMPS_NS

#endif
