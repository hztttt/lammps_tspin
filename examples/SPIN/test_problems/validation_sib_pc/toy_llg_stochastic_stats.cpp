#include "spin_llg_integrator.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <vector>

using namespace LAMMPS_NS;

static void step_one(SpinLLG::Scheme scheme, double s[3], const double h[3],
                     double dt, double alpha, const SpinLLG::ThermalParams &thermal,
                     const double gauss[3])
{
  double next[3];
  if (scheme == SpinLLG::SIB)
    SpinLLG::step_stochastic_sib(s,h,dt,alpha,thermal,gauss,4,1.0e-14,next);
  else
    SpinLLG::step_stochastic_predictor_corrector(s,h,dt,alpha,thermal,gauss,next);
  s[0] = next[0];
  s[1] = next[1];
  s[2] = next[2];
}

static double langevin_function(double x)
{
  if (std::fabs(x) < 1.0e-8) return x / 3.0;
  return 1.0/std::tanh(x) - 1.0/x;
}

static void zero_stats(const std::vector<double> &spins, double *mean_z, double *z2)
{
  const int n = static_cast<int>(spins.size()/3);
  *mean_z = 0.0;
  *z2 = 0.0;
  for (int i = 0; i < n; i++) {
    *mean_z += spins[3*i+2];
    *z2 += spins[3*i+2]*spins[3*i+2];
  }
  *mean_z /= n;
  *z2 /= n;
}

static double field_mean_z(const std::vector<double> &spins)
{
  const int n = static_cast<int>(spins.size()/3);
  double mean = 0.0;
  for (int i = 0; i < n; i++) mean += spins[3*i+2];
  return mean / n;
}

int main()
{
  const int nspins = 8000;
  const int nsteps = 1500;
  const int output_stride = 10;
  const double dt = 0.01;
  const double alpha = 0.5;
  const double zero_field[3] = {0.0,0.0,0.0};
  const double field[3] = {0.0,0.0,1.0};

  SpinLLG::ThermalParams thermal;
  thermal.kT = 0.5;
  thermal.energy_scale = 1.0;
  thermal.noise = 1;

  std::vector<double> zero_sib(3*nspins), zero_pc(3*nspins);
  std::vector<double> field_sib(3*nspins), field_pc(3*nspins);
  for (int i = 0; i < nspins; i++) {
    zero_sib[3*i+0] = zero_pc[3*i+0] = 0.0;
    zero_sib[3*i+1] = zero_pc[3*i+1] = 0.0;
    zero_sib[3*i+2] = zero_pc[3*i+2] = 1.0;
    field_sib[3*i+0] = field_pc[3*i+0] = 1.0;
    field_sib[3*i+1] = field_pc[3*i+1] = 0.0;
    field_sib[3*i+2] = field_pc[3*i+2] = 0.0;
  }

  std::mt19937 rng(14872123);
  std::normal_distribution<double> normal(0.0,1.0);
  const double target_mean_z = langevin_function(thermal.energy_scale*field[2]/thermal.kT);

  std::cout << std::setprecision(16);
  std::cout << "step,t,sib_zero_mean_z,sib_zero_z2,pc_zero_mean_z,pc_zero_z2,"
            << "sib_field_mean_z,pc_field_mean_z,target_field_mean_z\n";

  for (int step = 0; step <= nsteps; step++) {
    if (step % output_stride == 0 || step == nsteps) {
      double sib_z, sib_z2, pc_z, pc_z2;
      zero_stats(zero_sib,&sib_z,&sib_z2);
      zero_stats(zero_pc,&pc_z,&pc_z2);
      std::cout << step << "," << step*dt << ","
                << sib_z << "," << sib_z2 << ","
                << pc_z << "," << pc_z2 << ","
                << field_mean_z(field_sib) << "," << field_mean_z(field_pc) << ","
                << target_mean_z << "\n";
    }

    if (step == nsteps) break;

    for (int i = 0; i < nspins; i++) {
      double gauss[3] = {normal(rng),normal(rng),normal(rng)};
      step_one(SpinLLG::SIB,&zero_sib[3*i],zero_field,dt,alpha,thermal,gauss);
      gauss[0] = normal(rng);
      gauss[1] = normal(rng);
      gauss[2] = normal(rng);
      step_one(SpinLLG::PREDICTOR_CORRECTOR,&zero_pc[3*i],zero_field,dt,alpha,
               thermal,gauss);
      gauss[0] = normal(rng);
      gauss[1] = normal(rng);
      gauss[2] = normal(rng);
      step_one(SpinLLG::SIB,&field_sib[3*i],field,dt,alpha,thermal,gauss);
      gauss[0] = normal(rng);
      gauss[1] = normal(rng);
      gauss[2] = normal(rng);
      step_one(SpinLLG::PREDICTOR_CORRECTOR,&field_pc[3*i],field,dt,alpha,
               thermal,gauss);
    }
  }

  return 0;
}
