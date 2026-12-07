/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#ifndef LMP_SPIN_LLB_INTEGRATOR_H
#define LMP_SPIN_LLB_INTEGRATOR_H

#include "spin_llg_integrator.h"

namespace LAMMPS_NS {
namespace SpinLLB {

struct Params {
  double alpha_perp;
  double longitudinal_rate;
  double equilibrium_moment;
};

struct ThermalParams {
  double kT;
  double transverse_energy_scale;
  double longitudinal_stiffness;
  int transverse_noise;
  int longitudinal_noise;
};

double norm3(const double in[3]);
void decompose_moment(const double moment[3], double direction[3], double *magnitude);
void rhs(const double moment[3], const double field[3], const Params &params, double out[3]);
// Frozen per-step Langevin noise terms and the noisy RHS, exposed so a fix can
// run a self-consistent (implicit-midpoint) stochastic SIB with a field that is
// recomputed at the midpoint while the noise is held fixed over the step.
void noise_terms(const double moment[3], double dt, const Params &params,
                 const ThermalParams &thermal, const double gaussian[6],
                 double transverse_field_noise[3], double longitudinal_rhs_noise[3]);
void rhs_with_noise(const double moment[3], const double field[3], const Params &params,
                    const double transverse_field_noise[3],
                    const double longitudinal_rhs_noise[3], double out[3]);
void step_sib(const double moment[3], const double field[3], double dt, const Params &params,
              int max_iter, double tolerance, double out[3]);
void step_predictor_corrector(const double moment[3], const double field[3], double dt,
                              const Params &params, double out[3]);
void step_stochastic_sib(const double moment[3], const double field[3], double dt,
                         const Params &params, const ThermalParams &thermal,
                         const double gaussian[6], int max_iter, double tolerance,
                         double out[3]);
void step_stochastic_predictor_corrector(const double moment[3], const double field[3],
                                         double dt, const Params &params,
                                         const ThermalParams &thermal,
                                         const double gaussian[6], double out[3]);

}    // namespace SpinLLB
}    // namespace LAMMPS_NS

#endif
