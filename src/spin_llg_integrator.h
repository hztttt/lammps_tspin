/* -*- c++ -*- ----------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#ifndef LMP_SPIN_LLG_INTEGRATOR_H
#define LMP_SPIN_LLG_INTEGRATOR_H

namespace LAMMPS_NS {
namespace SpinLLG {

enum Scheme { SIB, PREDICTOR_CORRECTOR };

struct ThermalParams {
  double kT;
  double energy_scale;
  int noise;
};

void normalize3(const double in[3], double out[3]);
void rhs(const double spin[3], const double field[3], double alpha, double out[3]);
void cayley_update(const double spin[3], const double omega[3], double dt, double out[3]);
void step_sib(const double spin[3], const double field[3], double dt, double alpha,
              int max_iter, double tolerance, double out[3]);
void step_predictor_corrector(const double spin[3], const double field[3], double dt,
                              double alpha, double out[3]);
void step_stochastic_sib(const double spin[3], const double field[3], double dt,
                         double alpha, const ThermalParams &thermal,
                         const double gaussian[3], int max_iter, double tolerance,
                         double out[3]);
void step_stochastic_predictor_corrector(const double spin[3], const double field[3],
                                         double dt, double alpha,
                                         const ThermalParams &thermal,
                                         const double gaussian[3], double out[3]);

}    // namespace SpinLLG
}    // namespace LAMMPS_NS

#endif
