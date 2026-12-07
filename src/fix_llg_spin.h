/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#ifdef FIX_CLASS
// clang-format off
FixStyle(llg/spin,FixLLGSpin);
// clang-format on
#else

#ifndef LMP_FIX_LLG_SPIN_H
#define LMP_FIX_LLG_SPIN_H

#include "fix.h"
#include "spin_field_fix.h"
#include "spin_llg_integrator.h"

namespace LAMMPS_NS {

class FixLLGSpin : public Fix {
 public:
  FixLLGSpin(class LAMMPS *, int, char **);
  ~FixLLGSpin() override;

  int setmask() override;
  void init() override;
  void final_integrate() override;
  void reset_dt() override;

	  int lattice_flag;

	 protected:
	  double dt;
	  double alpha;
  double temperature;
  int seed;
  int noise_flag;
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
	  SpinFieldFix **postspinfixes;
	  int field_checked;

	  int spin_active(int) const;
	  double gaussian();
	  void sync_spin_vector(int);
	  void setup_spin_interactions();
	  void recompute_effective_fields();
	  void verify_field_reconstruction();
	  void final_integrate_sib_self_consistent();
	  void final_integrate_pc_field_update();
	};

}    // namespace LAMMPS_NS

#endif
#endif
