/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#ifndef LMP_SPIN_FIELD_FIX_H
#define LMP_SPIN_FIELD_FIX_H

namespace LAMMPS_NS {

/* ----------------------------------------------------------------------
   Interface for fixes that contribute a magnetic field to atom->fm.

   The spin integrators (llg/spin, llb/spin, nve/spin/{st,sib,pc}) re-evaluate
   the effective field several times per timestep, at spin configurations that
   post_force() never saw -- a SIB midpoint, a PC predictor, a sector sweep.
   They cannot just re-run post_force(): several of these fixes also accumulate
   atom forces and the virial, which must be applied exactly once per step.

   A fix implements this interface to expose the fm-only half of its
   post_force(), so an integrator can evaluate it as often as it needs.

   Contract: compute_single_spin_field() accumulates into the caller's fmi[3]
   and touches neither atom->fm, nor atom->f, nor the virial.  Whatever state it
   needs beyond sp[i] must be refreshed in refresh_spin_field().
------------------------------------------------------------------------- */

class SpinFieldFix {
 public:
  virtual ~SpinFieldFix() {}

  // called once per field re-evaluation, before the sweep over atoms; override
  // when the field needs a collective (global magnetisation, box volume, ...)
  virtual void refresh_spin_field() {}

  // accumulate this fix's field on local atom i into fmi[3]
  virtual void compute_single_spin_field(int i, double *fmi) = 0;
};

/* ----------------------------------------------------------------------
   Fix styles in this tree that write atom->fm from post_force() and are
   therefore part of the effective field a spin integrator must reproduce.

   Every entry must either implement SpinFieldFix, or be handled explicitly by
   the integrator (precession/spin, langevin/spin*, setforce/spin are gathered
   through their own single-spin entry points).  The integrators check a live
   fix list against this table at setup and ERROR on anything unaccounted for:
   silently dropping a field term does not make a run noisy, it makes it sample
   a different Hamiltonian.

   ADD A NEW fm-WRITING FIX HERE when you write one.
------------------------------------------------------------------------- */

namespace SpinField {

// handled by the integrators through dedicated entry points, not this interface
static const char *const handled_directly[] = {
  "precession/spin", "langevin/spin", "langevin/spin/llg", "langevin/spin/llb",
  "setforce/spin", nullptr
};

// spin integrators themselves -- they consume fm, they do not contribute to it
static const char *const integrators[] = {
  "nve/spin", "nve/spin/st", "nve/spin/sib", "nve/spin/pc",
  "llg/spin", "llb/spin", "neb/spin", "spin/mc", nullptr
};

}    // namespace SpinField

}    // namespace LAMMPS_NS

#endif
