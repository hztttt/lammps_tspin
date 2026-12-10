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

#ifndef LMP_FIX_NVE_SPIN_BASE_H
#define LMP_FIX_NVE_SPIN_BASE_H

#include "fix.h"

#include <memory>
#include <vector>

namespace LAMMPS_NS {

struct LangevinSpinRandomState;

/* ----------------------------------------------------------------------
   common base of the synchronous spin integrators fix nve/spin/llg,
   nve/spin/llb, and nve/spin/glsd: the integration of the atom positions
   around the spin step, the common keywords (incl. the numerical scheme,
   keyword integrator), bath restart routing, and the
   diagnostics.  The derived classes define the equation of motion of the
   spins and their bath.
------------------------------------------------------------------------- */

class FixNVESpinBase : public Fix {
 public:
  FixNVESpinBase(class LAMMPS *, int, char **);
  ~FixNVESpinBase() override;
  int setmask() override;
  void init() override;
  void initial_integrate(int) override;
  void final_integrate() override;
  void reset_dt() override;
  void write_restart(FILE *) override;
  void restart(char *) override;
  double compute_vector(int) override;
  void *extract(const char *, int &) override;

 protected:
  enum { SIB, PC };

  int scheme;               // numerical scheme of the spin steps, SIB or PC
  int lattice_flag;         // 1 if atom positions are integrated
  int check_parallel;       // 1 if the field check includes the components along the spins
                            // and the radial fields, for integrators of the spin magnitudes
  int field_checked;        // 1 once the field of the first step has been verified
  double field_check[3];    // largest deviation, field scale, re-run spread of the check
  double dtv, dtf;          // timesteps for positions and velocities
  double hbar;              // reduced Planck constant (energy*time/rad)

  // precession convention of the integrators of the spin magnitudes

  int larmor;          // 1: precession at g/hbar times the field, independent of |S|
  double gfactor;      // g of the Larmor precession

  bigint nsteps;    // timesteps in this run

  class SpinForce *spinforce;           // magnetic force at the configurations of a step
  class SpinIntegrator *integrator;     // numerical schemes and their diagnostics

  void parse_args(int, int, char **);
  virtual int parse_extra(int, int, char **) { return 0; }
  int parse_scheme(const char *, int);
  int parse_precession(int, int, char **);
  virtual void init_bath() = 0;
  // checks that need the final evaluation of the pair field, at the first step of a run
  virtual void check_magnitude_energy() {}
  void bind_bath(class FixLangevinSpinBase *, bool noise_enabled);
  class FixLangevinSpinBase *current_bath() const;

  // advance the spins of the group by one timestep

  virtual void advance_spins() = 0;

  // half a timestep of the velocities and of the positions of the atoms

  void nve_v();
  void nve_x();

 private:
  std::string bath_id;
  // Keep the stream available if the bath fix is replaced between runs.
  std::shared_ptr<LangevinSpinRandomState> bath_stream;
  std::vector<double> restart_state;    // cached until the bath is bound at run initialization
};

}    // namespace LAMMPS_NS

#endif
