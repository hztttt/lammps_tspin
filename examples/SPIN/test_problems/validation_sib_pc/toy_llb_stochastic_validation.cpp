#include "spin_llb_integrator.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace LAMMPS_NS;

static double dot3(const double a[3], const double b[3])
{
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static double norm3(const double a[3])
{
  return std::sqrt(dot3(a,a));
}

static void step_one(SpinLLG::Scheme scheme, double m[3], const double h[3],
                     double dt, const SpinLLB::Params &params,
                     const SpinLLB::ThermalParams &thermal, const double gauss[4])
{
  double next[3];
  if (scheme == SpinLLG::SIB)
    SpinLLB::step_stochastic_sib(m,h,dt,params,thermal,gauss,4,1.0e-14,next);
  else
    SpinLLB::step_stochastic_predictor_corrector(m,h,dt,params,thermal,gauss,next);
  m[0] = next[0];
  m[1] = next[1];
  m[2] = next[2];
}

struct LongitudinalStats {
  double mean;
  double variance;
  double target_variance;
};

static LongitudinalStats run_longitudinal_ou(SpinLLG::Scheme scheme)
{
  const int nspins = 30000;
  const int nsteps = 500;
  const double dt = 0.02;
  const double h[3] = {0.0,0.0,0.0};

  SpinLLB::Params params;
  params.alpha_perp = 0.0;
  params.longitudinal_rate = 1.3;
  params.equilibrium_moment = 1.25;

  SpinLLB::ThermalParams thermal;
  thermal.kT = 0.02;
  thermal.transverse_energy_scale = 6.582119569e-4;
  thermal.longitudinal_stiffness = 5.0;
  thermal.transverse_noise = 0;
  thermal.longitudinal_noise = 1;

  std::vector<double> moments(3*nspins);
  for (int i = 0; i < nspins; i++) {
    moments[3*i+0] = params.equilibrium_moment;
    moments[3*i+1] = 0.0;
    moments[3*i+2] = 0.0;
  }

  std::mt19937 rng(982451653 + static_cast<int>(scheme));
  std::normal_distribution<double> normal(0.0,1.0);

  for (int step = 0; step < nsteps; step++) {
    for (int i = 0; i < nspins; i++) {
      const double gauss[4] = {normal(rng),normal(rng),normal(rng),normal(rng)};
      step_one(scheme,&moments[3*i],h,dt,params,thermal,gauss);
    }
  }

  double mean = 0.0;
  for (int i = 0; i < nspins; i++)
    mean += norm3(&moments[3*i]);
  mean /= nspins;

  double variance = 0.0;
  for (int i = 0; i < nspins; i++) {
    const double d = norm3(&moments[3*i]) - mean;
    variance += d*d;
  }
  variance /= nspins - 1;

  LongitudinalStats stats;
  stats.mean = mean;
  stats.variance = variance;
  stats.target_variance = thermal.kT / thermal.longitudinal_stiffness;
  return stats;
}

struct TransverseStats {
  double mean_x;
  double mean_y;
  double mean_z;
  double z2;
};

static TransverseStats run_transverse_uniform(SpinLLG::Scheme scheme)
{
  const int nspins = 20000;
  const int nsteps = 500;
  const double dt = 0.01;
  const double h[3] = {0.0,0.0,0.0};

  SpinLLB::Params params;
  params.alpha_perp = 0.5;
  params.longitudinal_rate = 0.0;
  params.equilibrium_moment = 1.0;

  SpinLLB::ThermalParams thermal;
  thermal.kT = 0.01;
  thermal.transverse_energy_scale = 6.582119569e-4;
  thermal.longitudinal_stiffness = 1.0;
  thermal.transverse_noise = 1;
  thermal.longitudinal_noise = 0;

  std::vector<double> moments(3*nspins);
  for (int i = 0; i < nspins; i++) {
    moments[3*i+0] = 0.0;
    moments[3*i+1] = 0.0;
    moments[3*i+2] = 1.0;
  }

  std::mt19937 rng(32452843 + static_cast<int>(scheme));
  std::normal_distribution<double> normal(0.0,1.0);

  for (int step = 0; step < nsteps; step++) {
    for (int i = 0; i < nspins; i++) {
      const double gauss[4] = {normal(rng),normal(rng),normal(rng),normal(rng)};
      step_one(scheme,&moments[3*i],h,dt,params,thermal,gauss);
    }
  }

  TransverseStats stats = {0.0,0.0,0.0,0.0};
  for (int i = 0; i < nspins; i++) {
    double s[3], mag;
    SpinLLB::decompose_moment(&moments[3*i],s,&mag);
    stats.mean_x += s[0];
    stats.mean_y += s[1];
    stats.mean_z += s[2];
    stats.z2 += s[2]*s[2];
  }
  stats.mean_x /= nspins;
  stats.mean_y /= nspins;
  stats.mean_z /= nspins;
  stats.z2 /= nspins;
  return stats;
}

static void check_longitudinal(const char *name, const LongitudinalStats &stats)
{
  const double mean_error = std::fabs(stats.mean - 1.25);
  const double variance_error = std::fabs(stats.variance - stats.target_variance);
  if (mean_error > 3.0e-3 || variance_error > 4.0e-4)
    throw std::runtime_error(std::string(name) + " longitudinal FDT statistics failed");
}

static void check_transverse(const char *name, const TransverseStats &stats)
{
  if (std::fabs(stats.mean_x) > 2.5e-2 || std::fabs(stats.mean_y) > 2.5e-2 ||
      std::fabs(stats.mean_z) > 2.5e-2 || std::fabs(stats.z2 - 1.0/3.0) > 2.5e-2)
    throw std::runtime_error(std::string(name) + " transverse isotropy statistics failed");
}

int main()
{
  std::cout << std::setprecision(10);

  const LongitudinalStats sib_long = run_longitudinal_ou(SpinLLG::SIB);
  const LongitudinalStats pc_long =
    run_longitudinal_ou(SpinLLG::PREDICTOR_CORRECTOR);
  const TransverseStats sib_trans = run_transverse_uniform(SpinLLG::SIB);
  const TransverseStats pc_trans =
    run_transverse_uniform(SpinLLG::PREDICTOR_CORRECTOR);

  check_longitudinal("SIB",sib_long);
  check_longitudinal("PC",pc_long);
  check_transverse("SIB",sib_trans);
  check_transverse("PC",pc_trans);

  std::cout << "SIB longitudinal mean/var/target: " << sib_long.mean << " "
            << sib_long.variance << " " << sib_long.target_variance << "\n";
  std::cout << "PC  longitudinal mean/var/target: " << pc_long.mean << " "
            << pc_long.variance << " " << pc_long.target_variance << "\n";
  std::cout << "SIB transverse <sx,sy,sz,sz2>: " << sib_trans.mean_x << " "
            << sib_trans.mean_y << " " << sib_trans.mean_z << " "
            << sib_trans.z2 << "\n";
  std::cout << "PC  transverse <sx,sy,sz,sz2>: " << pc_trans.mean_x << " "
            << pc_trans.mean_y << " " << pc_trans.mean_z << " "
            << pc_trans.z2 << "\n";
  std::cout << "toy stochastic llb validation passed\n";
  return 0;
}
