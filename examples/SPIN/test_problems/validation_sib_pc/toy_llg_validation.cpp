#include "spin_llg_integrator.h"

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

static void analytic_constant_field(double t, double alpha, const double s0[3],
                                    double out[3])
{
  const double phi0 = std::atan2(s0[1],s0[0]);
  const double z0 = std::max(-0.999999999999,std::min(0.999999999999,s0[2]));
  const double pref = 1.0 / (1.0 + alpha*alpha);
  const double z = std::tanh(std::atanh(z0) + alpha*pref*t);
  const double rho = std::sqrt(std::max(0.0,1.0-z*z));
  const double phi = phi0 + pref*t;
  out[0] = rho*std::cos(phi);
  out[1] = rho*std::sin(phi);
  out[2] = z;
}

static void step_one(SpinLLG::Scheme scheme, double s[3], const double h[3],
                     double dt, double alpha)
{
  double next[3];
  if (scheme == SpinLLG::SIB)
    SpinLLG::step_sib(s,h,dt,alpha,4,1.0e-14,next);
  else
    SpinLLG::step_predictor_corrector(s,h,dt,alpha,next);
  s[0] = next[0];
  s[1] = next[1];
  s[2] = next[2];
}

static void global_sib_exchange_step(double s1[3], double s2[3], double dt, double jex)
{
  double work1[3] = {s1[0],s1[1],s1[2]};
  double work2[3] = {s2[0],s2[1],s2[2]};

  for (int iter = 0; iter < 8; iter++) {
    const double h1[3] = {jex*work2[0],jex*work2[1],jex*work2[2]};
    const double h2[3] = {jex*work1[0],jex*work1[1],jex*work1[2]};
    double next1[3], next2[3];
    SpinLLG::step_sib(s1,h1,dt,0.0,1,0.0,next1);
    SpinLLG::step_sib(s2,h2,dt,0.0,1,0.0,next2);

    const double diff = std::max(distance3(next1,work1),distance3(next2,work2));
    work1[0] = next1[0];
    work1[1] = next1[1];
    work1[2] = next1[2];
    work2[0] = next2[0];
    work2[1] = next2[1];
    work2[2] = next2[2];
    if (diff < 1.0e-14) break;
  }

  s1[0] = work1[0];
  s1[1] = work1[1];
  s1[2] = work1[2];
  s2[0] = work2[0];
  s2[1] = work2[1];
  s2[2] = work2[2];
}

static void global_pc_exchange_step(double s1[3], double s2[3], double dt, double jex)
{
  const double h1[3] = {jex*s2[0],jex*s2[1],jex*s2[2]};
  const double h2[3] = {jex*s1[0],jex*s1[1],jex*s1[2]};
  double k11[3], k12[3], p1[3], p2[3], trial[3];
  SpinLLG::rhs(s1,h1,0.0,k11);
  SpinLLG::rhs(s2,h2,0.0,k12);

  trial[0] = s1[0] + dt*k11[0];
  trial[1] = s1[1] + dt*k11[1];
  trial[2] = s1[2] + dt*k11[2];
  SpinLLG::normalize3(trial,p1);
  trial[0] = s2[0] + dt*k12[0];
  trial[1] = s2[1] + dt*k12[1];
  trial[2] = s2[2] + dt*k12[2];
  SpinLLG::normalize3(trial,p2);

  const double hp1[3] = {jex*p2[0],jex*p2[1],jex*p2[2]};
  const double hp2[3] = {jex*p1[0],jex*p1[1],jex*p1[2]};
  double k21[3], k22[3];
  SpinLLG::rhs(p1,hp1,0.0,k21);
  SpinLLG::rhs(p2,hp2,0.0,k22);

  trial[0] = s1[0] + 0.5*dt*(k11[0] + k21[0]);
  trial[1] = s1[1] + 0.5*dt*(k11[1] + k21[1]);
  trial[2] = s1[2] + 0.5*dt*(k11[2] + k21[2]);
  SpinLLG::normalize3(trial,s1);
  trial[0] = s2[0] + 0.5*dt*(k12[0] + k22[0]);
  trial[1] = s2[1] + 0.5*dt*(k12[1] + k22[1]);
  trial[2] = s2[2] + 0.5*dt*(k12[2] + k22[2]);
  SpinLLG::normalize3(trial,s2);
}

static double run_single_spin(SpinLLG::Scheme scheme, double dt, double alpha)
{
  const double h[3] = {0.0,0.0,1.0};
  const double s0[3] = {std::sqrt(1.0-0.2*0.2),0.0,0.2};
  double s[3] = {s0[0],s0[1],s0[2]};
  const int nsteps = static_cast<int>(std::lround(10.0/dt));

  double max_norm_error = 0.0;
  for (int i = 0; i < nsteps; i++) {
    step_one(scheme,s,h,dt,alpha);
    max_norm_error = std::max(max_norm_error,std::fabs(norm3(s)-1.0));
  }

  double exact[3];
  analytic_constant_field(nsteps*dt,alpha,s0,exact);
  const double error = distance3(s,exact);
  if (max_norm_error > 2.0e-12)
    throw std::runtime_error("spin norm drift exceeded tolerance");
  return error;
}

static double run_exchange_energy_drift(SpinLLG::Scheme scheme)
{
  const double dt = 0.001;
  const double jex = 0.75;
  double s1[3] = {1.0,0.0,0.0};
  double s2[3] = {0.0,1.0,0.0};
  const double e0 = -jex*dot3(s1,s2);
  double max_drift = 0.0;

  for (int step = 0; step < 5000; step++) {
    if (scheme == SpinLLG::SIB)
      global_sib_exchange_step(s1,s2,dt,jex);
    else
      global_pc_exchange_step(s1,s2,dt,jex);
    const double e = -jex*dot3(s1,s2);
    max_drift = std::max(max_drift,std::fabs(e-e0));
  }

  if (scheme == SpinLLG::SIB && max_drift > 2.5e-3)
    throw std::runtime_error("SIB exchange toy-model energy drift exceeded tolerance");
  if (scheme == SpinLLG::PREDICTOR_CORRECTOR && max_drift > 1.0e-8)
    throw std::runtime_error("PC exchange toy-model energy drift exceeded tolerance");
  return max_drift;
}

struct ConvergenceCheck {
  double coarse_error;
  double fine_error;
  double ratio;
};

static ConvergenceCheck run_damped_convergence(SpinLLG::Scheme scheme)
{
  ConvergenceCheck check;
  check.coarse_error = run_single_spin(scheme,0.004,0.1);
  check.fine_error = run_single_spin(scheme,0.002,0.1);
  check.ratio = check.coarse_error / check.fine_error;
  return check;
}

int main()
{
  std::cout << std::setprecision(10);

  const double sib_precession = run_single_spin(SpinLLG::SIB,0.01,0.0);
  const double pc_precession = run_single_spin(SpinLLG::PREDICTOR_CORRECTOR,0.01,0.0);
  const double sib_damped = run_single_spin(SpinLLG::SIB,0.001,0.1);
  const double pc_damped = run_single_spin(SpinLLG::PREDICTOR_CORRECTOR,0.005,0.1);
  const double sib_exchange = run_exchange_energy_drift(SpinLLG::SIB);
  const double pc_exchange = run_exchange_energy_drift(SpinLLG::PREDICTOR_CORRECTOR);
  const ConvergenceCheck sib_damped_order = run_damped_convergence(SpinLLG::SIB);
  const ConvergenceCheck pc_damped_order = run_damped_convergence(SpinLLG::PREDICTOR_CORRECTOR);

  if (sib_precession > 1.0e-4 || pc_precession > 1.0e-4)
    throw std::runtime_error("constant-field precession error exceeded tolerance");
  if (sib_damped > 1.0e-6 || pc_damped > 2.0e-4)
    throw std::runtime_error("damped constant-field error exceeded tolerance");
  if (sib_damped_order.ratio < 3.8 || sib_damped_order.ratio > 4.2)
    throw std::runtime_error("SIB damped convergence ratio is not second order");
  if (pc_damped_order.ratio < 3.7 || pc_damped_order.ratio > 4.2)
    throw std::runtime_error("PC damped convergence ratio is not second order");

  std::cout << "SIB precession final error: " << sib_precession << "\n";
  std::cout << "PC  precession final error: " << pc_precession << "\n";
  std::cout << "SIB damped final error:     " << sib_damped << "\n";
  std::cout << "PC  damped final error:     " << pc_damped << "\n";
  std::cout << "SIB damped analytic errors: dt=0.004 " << sib_damped_order.coarse_error
            << ", dt=0.002 " << sib_damped_order.fine_error
            << ", ratio " << sib_damped_order.ratio << "\n";
  std::cout << "PC  damped analytic errors: dt=0.004 " << pc_damped_order.coarse_error
            << ", dt=0.002 " << pc_damped_order.fine_error
            << ", ratio " << pc_damped_order.ratio << "\n";
  std::cout << "SIB exchange energy drift:  " << sib_exchange << "\n";
  std::cout << "PC  exchange energy drift:  " << pc_exchange << "\n";
  std::cout << "toy llg validation passed\n";
  return 0;
}
