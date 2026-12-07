#include "spin_llb_integrator.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <random>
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

int main()
{
  const int n_long = 20000;
  const int n_trans = 12000;
  const int nsteps = 500;
  const int output_stride = 5;
  const double dt = 0.02;
  const double zero_field[3] = {0.0,0.0,0.0};

  SpinLLB::Params long_params;
  long_params.alpha_perp = 0.0;
  long_params.longitudinal_rate = 1.3;
  long_params.equilibrium_moment = 1.25;

  SpinLLB::ThermalParams long_thermal;
  long_thermal.kT = 0.02;
  long_thermal.transverse_energy_scale = 6.582119569e-4;
  long_thermal.longitudinal_stiffness = 5.0;
  long_thermal.transverse_noise = 0;
  long_thermal.longitudinal_noise = 1;

  SpinLLB::Params trans_params;
  trans_params.alpha_perp = 0.5;
  trans_params.longitudinal_rate = 0.0;
  trans_params.equilibrium_moment = 1.0;

  SpinLLB::ThermalParams trans_thermal;
  trans_thermal.kT = 0.01;
  trans_thermal.transverse_energy_scale = 6.582119569e-4;
  trans_thermal.longitudinal_stiffness = 1.0;
  trans_thermal.transverse_noise = 1;
  trans_thermal.longitudinal_noise = 0;

  std::vector<double> long_m(3*n_long);
  std::vector<double> trans_sib(3*n_trans), trans_pc(3*n_trans);
  for (int i = 0; i < n_long; i++) {
    long_m[3*i+0] = long_params.equilibrium_moment;
    long_m[3*i+1] = 0.0;
    long_m[3*i+2] = 0.0;
  }
  for (int i = 0; i < n_trans; i++) {
    trans_sib[3*i+0] = trans_pc[3*i+0] = 0.0;
    trans_sib[3*i+1] = trans_pc[3*i+1] = 0.0;
    trans_sib[3*i+2] = trans_pc[3*i+2] = 1.0;
  }

  std::mt19937 rng(49979687);
  std::normal_distribution<double> normal(0.0,1.0);

  std::cout << std::setprecision(16);
  std::cout << "step,t,long_mean,long_var,long_var_exact,sib_mean_z,sib_z2,pc_mean_z,pc_z2\n";

  for (int step = 0; step <= nsteps; step++) {
    if (step % output_stride == 0 || step == nsteps) {
      double mean = 0.0;
      for (int i = 0; i < n_long; i++) mean += norm3(&long_m[3*i]);
      mean /= n_long;
      double var = 0.0;
      for (int i = 0; i < n_long; i++) {
        const double d = norm3(&long_m[3*i]) - mean;
        var += d*d;
      }
      var /= n_long - 1;

      double sib_mean_z = 0.0, sib_z2 = 0.0, pc_mean_z = 0.0, pc_z2 = 0.0;
      for (int i = 0; i < n_trans; i++) {
        double s[3], mag;
        SpinLLB::decompose_moment(&trans_sib[3*i],s,&mag);
        sib_mean_z += s[2];
        sib_z2 += s[2]*s[2];
        SpinLLB::decompose_moment(&trans_pc[3*i],s,&mag);
        pc_mean_z += s[2];
        pc_z2 += s[2]*s[2];
      }
      sib_mean_z /= n_trans;
      sib_z2 /= n_trans;
      pc_mean_z /= n_trans;
      pc_z2 /= n_trans;

      const double t = step*dt;
      const double target_var = long_thermal.kT / long_thermal.longitudinal_stiffness;
      const double exact_var = target_var *
        (1.0 - std::exp(-2.0*long_params.longitudinal_rate*t));
      std::cout << step << "," << t << "," << mean << "," << var << ","
                << exact_var << "," << sib_mean_z << "," << sib_z2 << ","
                << pc_mean_z << "," << pc_z2 << "\n";
    }

    if (step == nsteps) break;

    for (int i = 0; i < n_long; i++) {
      const double gauss[4] = {normal(rng),normal(rng),normal(rng),normal(rng)};
      step_one(SpinLLG::SIB,&long_m[3*i],zero_field,dt,long_params,long_thermal,gauss);
    }
    for (int i = 0; i < n_trans; i++) {
      double gauss[4] = {normal(rng),normal(rng),normal(rng),normal(rng)};
      step_one(SpinLLG::SIB,&trans_sib[3*i],zero_field,dt,trans_params,
               trans_thermal,gauss);
      gauss[0] = normal(rng);
      gauss[1] = normal(rng);
      gauss[2] = normal(rng);
      gauss[3] = normal(rng);
      step_one(SpinLLG::PREDICTOR_CORRECTOR,&trans_pc[3*i],zero_field,dt,
               trans_params,trans_thermal,gauss);
    }
  }

  return 0;
}
