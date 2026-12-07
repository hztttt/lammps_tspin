#include "spin_llb_integrator.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace LAMMPS_NS;

static double dot3(const double a[3], const double b[3])
{
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static double norm3(const double a[3])
{
  return std::sqrt(dot3(a,a));
}

static double distance3(const double a[3], const double b[3])
{
  const double d[3] = {a[0]-b[0], a[1]-b[1], a[2]-b[2]};
  return norm3(d);
}

static void analytic_direction(double t_ps, double omega_rad_per_ps, double alpha,
                               const double s0[3], double out[3])
{
  const double phi0 = std::atan2(s0[1],s0[0]);
  const double z0 = std::max(-0.999999999999,std::min(0.999999999999,s0[2]));
  const double pref = omega_rad_per_ps / (1.0 + alpha*alpha);
  const double z = std::tanh(std::atanh(z0) + alpha*pref*t_ps);
  const double rho = std::sqrt(std::max(0.0,1.0-z*z));
  const double phi = phi0 + pref*t_ps;
  out[0] = rho*std::cos(phi);
  out[1] = rho*std::sin(phi);
  out[2] = z;
}

static double analytic_magnitude(double t_ps, double m0, const SpinLLB::Params &params)
{
  return params.equilibrium_moment +
    (m0 - params.equilibrium_moment) * std::exp(-params.longitudinal_rate*t_ps);
}

static void analytic_moment(double t_ps, double omega_rad_per_ps,
                            const SpinLLB::Params &params, const double m0[3],
                            double out[3])
{
  double s0[3], mag0;
  SpinLLB::decompose_moment(m0,s0,&mag0);
  double s[3];
  analytic_direction(t_ps,omega_rad_per_ps,params.alpha_perp,s0,s);
  const double mag = analytic_magnitude(t_ps,mag0,params);
  out[0] = mag*s[0];
  out[1] = mag*s[1];
  out[2] = mag*s[2];
}

static void step_one(SpinLLG::Scheme scheme, double m[3], const double h[3],
                     double dt, const SpinLLB::Params &params)
{
  double next[3];
  if (scheme == SpinLLG::SIB)
    SpinLLB::step_sib(m,h,dt,params,4,1.0e-14,next);
  else
    SpinLLB::step_predictor_corrector(m,h,dt,params,next);
  m[0] = next[0];
  m[1] = next[1];
  m[2] = next[2];
}

static double run_combined_constant_field(SpinLLG::Scheme scheme, double dt,
                                          double tmax, const SpinLLB::Params &params)
{
  const double field_T = 1.0;
  const double muB_eV_per_T = 5.78901e-5;
  const double hbar_eV_ps = 6.582119569e-4;
  const double omega = 2.0 * muB_eV_per_T * field_T / hbar_eV_ps;
  const double h[3] = {0.0,0.0,omega};
  const double z0 = 0.2;
  const double mag0 = 0.72;
  const double m0[3] = {mag0*std::sqrt(1.0-z0*z0),0.0,mag0*z0};
  double m[3] = {m0[0],m0[1],m0[2]};
  const int nsteps = static_cast<int>(std::lround(tmax/dt));

  double max_error = 0.0;
  for (int i = 0; i < nsteps; i++) {
    step_one(scheme,m,h,dt,params);
    double exact[3];
    analytic_moment((i+1)*dt,omega,params,m0,exact);
    max_error = std::max(max_error,distance3(m,exact));
  }
  return max_error;
}

static double run_pure_longitudinal(SpinLLG::Scheme scheme)
{
  const double dt = 0.02;
  const double tmax = 100.0;
  const double h[3] = {0.0,0.0,0.0};
  SpinLLB::Params params;
  params.alpha_perp = 0.0;
  params.longitudinal_rate = 0.03;
  params.equilibrium_moment = 1.35;

  const double m0[3] = {0.55,0.20,0.35};
  double m[3] = {m0[0],m0[1],m0[2]};
  const int nsteps = static_cast<int>(std::lround(tmax/dt));

  for (int i = 0; i < nsteps; i++)
    step_one(scheme,m,h,dt,params);

  double direction0[3], direction[3], mag0, mag;
  SpinLLB::decompose_moment(m0,direction0,&mag0);
  SpinLLB::decompose_moment(m,direction,&mag);
  const double exact_mag = analytic_magnitude(tmax,mag0,params);
  return std::max(std::fabs(mag-exact_mag),distance3(direction,direction0));
}

int main()
{
  std::cout << std::setprecision(10);

  SpinLLB::Params params;
  params.alpha_perp = 0.1;
  params.longitudinal_rate = 0.03;
  params.equilibrium_moment = 1.25;

  const double sib_error = run_combined_constant_field(SpinLLG::SIB,0.02,200.0,params);
  const double pc_error = run_combined_constant_field(SpinLLG::PREDICTOR_CORRECTOR,
                                                      0.02,200.0,params);
  const double sib_long = run_pure_longitudinal(SpinLLG::SIB);
  const double pc_long = run_pure_longitudinal(SpinLLG::PREDICTOR_CORRECTOR);

  if (sib_error > 2.0e-5)
    throw std::runtime_error("SIB deterministic LLB constant-field error exceeded tolerance");
  if (pc_error > 2.0e-5)
    throw std::runtime_error("PC deterministic LLB constant-field error exceeded tolerance");
  if (sib_long > 1.0e-12 || pc_long > 1.0e-12)
    throw std::runtime_error("pure longitudinal deterministic LLB error exceeded tolerance");

  std::cout << "SIB deterministic LLB max vector error: " << sib_error << "\n";
  std::cout << "PC  deterministic LLB max vector error: " << pc_error << "\n";
  std::cout << "SIB pure longitudinal error:           " << sib_long << "\n";
  std::cout << "PC  pure longitudinal error:           " << pc_long << "\n";
  std::cout << "toy deterministic llb validation passed\n";
  return 0;
}
