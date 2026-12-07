#include "spin_llg_integrator.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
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

struct UniformStats {
  double mean_x;
  double mean_y;
  double mean_z;
  double z2;
};

static UniformStats run_zero_field(SpinLLG::Scheme scheme)
{
  const int nspins = 12000;
  const int nsteps = 2500;
  const double dt = 0.01;
  const double alpha = 0.5;
  const double h[3] = {0.0,0.0,0.0};

  SpinLLG::ThermalParams thermal;
  thermal.kT = 0.5;
  thermal.energy_scale = 1.0;
  thermal.noise = 1;

  std::vector<double> spins(3*nspins);
  for (int i = 0; i < nspins; i++) {
    spins[3*i+0] = 0.0;
    spins[3*i+1] = 0.0;
    spins[3*i+2] = 1.0;
  }

  std::mt19937 rng(67867967 + static_cast<int>(scheme));
  std::normal_distribution<double> normal(0.0,1.0);

  for (int step = 0; step < nsteps; step++) {
    for (int i = 0; i < nspins; i++) {
      const double gauss[3] = {normal(rng),normal(rng),normal(rng)};
      step_one(scheme,&spins[3*i],h,dt,alpha,thermal,gauss);
    }
  }

  UniformStats stats = {0.0,0.0,0.0,0.0};
  for (int i = 0; i < nspins; i++) {
    stats.mean_x += spins[3*i+0];
    stats.mean_y += spins[3*i+1];
    stats.mean_z += spins[3*i+2];
    stats.z2 += spins[3*i+2] * spins[3*i+2];
  }
  stats.mean_x /= nspins;
  stats.mean_y /= nspins;
  stats.mean_z /= nspins;
  stats.z2 /= nspins;
  return stats;
}

struct BoltzmannStats {
  double mean_z;
  double target_mean_z;
};

static BoltzmannStats run_finite_field(SpinLLG::Scheme scheme)
{
  const int nspins = 25000;
  const int nsteps = 2500;
  const double dt = 0.005;
  const double alpha = 0.5;
  const double h[3] = {0.0,0.0,1.0};

  SpinLLG::ThermalParams thermal;
  thermal.kT = 0.5;
  thermal.energy_scale = 1.0;
  thermal.noise = 1;

  std::vector<double> spins(3*nspins);
  for (int i = 0; i < nspins; i++) {
    spins[3*i+0] = 1.0;
    spins[3*i+1] = 0.0;
    spins[3*i+2] = 0.0;
  }

  std::mt19937 rng(86028121 + static_cast<int>(scheme));
  std::normal_distribution<double> normal(0.0,1.0);

  for (int step = 0; step < nsteps; step++) {
    for (int i = 0; i < nspins; i++) {
      const double gauss[3] = {normal(rng),normal(rng),normal(rng)};
      step_one(scheme,&spins[3*i],h,dt,alpha,thermal,gauss);
    }
  }

  BoltzmannStats stats;
  stats.mean_z = 0.0;
  for (int i = 0; i < nspins; i++)
    stats.mean_z += spins[3*i+2];
  stats.mean_z /= nspins;
  stats.target_mean_z = langevin_function(thermal.energy_scale*h[2]/thermal.kT);
  return stats;
}

static void check_uniform(const char *name, const UniformStats &stats)
{
  if (std::fabs(stats.mean_x) > 2.5e-2 || std::fabs(stats.mean_y) > 2.5e-2 ||
      std::fabs(stats.mean_z) > 2.5e-2 || std::fabs(stats.z2 - 1.0/3.0) > 2.5e-2)
    throw std::runtime_error(std::string(name) + " sLLG zero-field isotropy failed");
}

static void check_boltzmann(const char *name, const BoltzmannStats &stats)
{
  if (std::fabs(stats.mean_z - stats.target_mean_z) > 3.5e-2)
    throw std::runtime_error(std::string(name) + " sLLG finite-field Boltzmann mean failed");
}

int main()
{
  std::cout << std::setprecision(10);

  const UniformStats sib_uniform = run_zero_field(SpinLLG::SIB);
  const UniformStats pc_uniform = run_zero_field(SpinLLG::PREDICTOR_CORRECTOR);
  const BoltzmannStats sib_boltzmann = run_finite_field(SpinLLG::SIB);
  const BoltzmannStats pc_boltzmann = run_finite_field(SpinLLG::PREDICTOR_CORRECTOR);

  std::cout << "SIB zero-field <sx,sy,sz,sz2>: " << sib_uniform.mean_x << " "
            << sib_uniform.mean_y << " " << sib_uniform.mean_z << " "
            << sib_uniform.z2 << "\n";
  std::cout << "PC  zero-field <sx,sy,sz,sz2>: " << pc_uniform.mean_x << " "
            << pc_uniform.mean_y << " " << pc_uniform.mean_z << " "
            << pc_uniform.z2 << "\n";
  std::cout << "SIB finite-field <sz>/target: " << sib_boltzmann.mean_z << " "
            << sib_boltzmann.target_mean_z << "\n";
  std::cout << "PC  finite-field <sz>/target: " << pc_boltzmann.mean_z << " "
            << pc_boltzmann.target_mean_z << "\n";

  check_uniform("SIB",sib_uniform);
  check_uniform("PC",pc_uniform);
  check_boltzmann("SIB",sib_boltzmann);
  check_boltzmann("PC",pc_boltzmann);

  std::cout << "toy stochastic llg validation passed\n";
  return 0;
}
