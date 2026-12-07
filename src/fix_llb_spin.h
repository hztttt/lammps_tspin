/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atom/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(llb/spin,FixLLBSpin);
// clang-format on
#else

#ifndef LMP_FIX_LLB_SPIN_H
#define LMP_FIX_LLB_SPIN_H

#include "fix.h"
#include "spin_field_fix.h"
#include "spin_llb_integrator.h"

namespace LAMMPS_NS {

class FixLLBSpin : public Fix {
 public:
  FixLLBSpin(class LAMMPS *, int, char **);
  ~FixLLBSpin() override;

  int setmask() override;
  void init() override;
  void final_integrate() override;
  void reset_dt() override;

  int lattice_flag;

 protected:
  double dt;
  SpinLLB::Params params;
  SpinLLB::ThermalParams thermal;
  double temperature;
	  int seed;
	  class RanMars *random;
	  int max_iter;
	  double tolerance;
	  SpinLLG::Scheme scheme;
	  int npairspin;
	  int pair_spin_flag;
	  class PairSpin **spin_pairs;
	  int nprecspin;
	  int precession_spin_flag;
	  class FixPrecessionSpin **lockprecessionspin;
	  int npostspin;
	  int post_spin_flag;
	  SpinFieldFix **postspinfixes;
	  int field_checked;

	  int spin_active(int) const;
	  double gaussian();
	  void store_moment(int, const double[3]);
	  void sync_spin_vector(int);
	  void setup_spin_interactions();
	  void recompute_effective_fields();
	  void verify_field_reconstruction();
	  void final_integrate_sib_self_consistent();
	  void final_integrate_sib_self_consistent_stochastic();
	  void final_integrate_pc_field_update();
	  void final_integrate_pc_field_update_stochastic();
	};

}    // namespace LAMMPS_NS

#endif
#endif
