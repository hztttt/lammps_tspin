/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#include "spin_llg_integrator.h"

#include <algorithm>
#include <cmath>

namespace LAMMPS_NS {
namespace SpinLLG {

static constexpr double EPS = 1.0e-30;

static inline double dot3(const double a[3], const double b[3])
{
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static inline void cross3(const double a[3], const double b[3], double out[3])
{
  out[0] = a[1]*b[2] - a[2]*b[1];
  out[1] = a[2]*b[0] - a[0]*b[2];
  out[2] = a[0]*b[1] - a[1]*b[0];
}

void normalize3(const double in[3], double out[3])
{
  const double n2 = dot3(in,in);
  if (n2 <= EPS) {
    out[0] = in[0];
    out[1] = in[1];
    out[2] = in[2];
    return;
  }

  const double invn = 1.0 / std::sqrt(n2);
  out[0] = in[0] * invn;
  out[1] = in[1] * invn;
  out[2] = in[2] * invn;
}

static void effective_omega(const double spin[3], const double field[3], double alpha,
                            double omega[3])
{
  double hxs[3];
  cross3(field,spin,hxs);
  const double prefactor = 1.0 / (1.0 + alpha*alpha);

  omega[0] = (field[0] - alpha*hxs[0]) * prefactor;
  omega[1] = (field[1] - alpha*hxs[1]) * prefactor;
  omega[2] = (field[2] - alpha*hxs[2]) * prefactor;
}

static void stochastic_field(const double field[3], double dt, double alpha,
                             const ThermalParams &thermal, const double gaussian[3],
                             double out[3])
{
  out[0] = field[0];
  out[1] = field[1];
  out[2] = field[2];

  if (!thermal.noise || thermal.kT <= 0.0 || alpha <= 0.0 ||
      thermal.energy_scale <= 0.0 || dt <= 0.0)
    return;

  const double sigma = std::sqrt(2.0 * alpha * thermal.kT /
                                 (thermal.energy_scale * dt));
  out[0] += sigma * gaussian[0];
  out[1] += sigma * gaussian[1];
  out[2] += sigma * gaussian[2];
}

void rhs(const double spin[3], const double field[3], double alpha, double out[3])
{
  double omega[3];
  effective_omega(spin,field,alpha,omega);
  cross3(omega,spin,out);
}

void cayley_update(const double spin[3], const double omega[3], double dt, double out[3])
{
  const double a[3] = {0.5*dt*omega[0], 0.5*dt*omega[1], 0.5*dt*omega[2]};
  const double a2 = dot3(a,a);
  double axs[3];
  cross3(a,spin,axs);
  const double ads = dot3(a,spin);
  const double denom = 1.0 + a2;

  out[0] = ((1.0-a2)*spin[0] + 2.0*axs[0] + 2.0*ads*a[0]) / denom;
  out[1] = ((1.0-a2)*spin[1] + 2.0*axs[1] + 2.0*ads*a[1]) / denom;
  out[2] = ((1.0-a2)*spin[2] + 2.0*axs[2] + 2.0*ads*a[2]) / denom;
}

void step_sib(const double spin[3], const double field[3], double dt, double alpha,
              int max_iter, double tolerance, double out[3])
{
  double work[3], mid[3], next[3], omega[3];
  normalize3(spin,work);

  const int niter = std::max(max_iter,1);
  for (int iter = 0; iter < niter; iter++) {
    mid[0] = spin[0] + work[0];
    mid[1] = spin[1] + work[1];
    mid[2] = spin[2] + work[2];
    normalize3(mid,mid);

    effective_omega(mid,field,alpha,omega);
    cayley_update(spin,omega,dt,next);

    const double diff = std::max(std::fabs(next[0]-work[0]),
                        std::max(std::fabs(next[1]-work[1]), std::fabs(next[2]-work[2])));
    work[0] = next[0];
    work[1] = next[1];
    work[2] = next[2];
    if (diff <= tolerance) break;
  }

  normalize3(work,out);
}

void step_predictor_corrector(const double spin[3], const double field[3], double dt,
                              double alpha, double out[3])
{
  double s0[3], sp[3], k1[3], k2[3], trial[3];
  normalize3(spin,s0);
  rhs(s0,field,alpha,k1);

  trial[0] = s0[0] + dt*k1[0];
  trial[1] = s0[1] + dt*k1[1];
  trial[2] = s0[2] + dt*k1[2];
  normalize3(trial,sp);

  rhs(sp,field,alpha,k2);
  trial[0] = s0[0] + 0.5*dt*(k1[0] + k2[0]);
  trial[1] = s0[1] + 0.5*dt*(k1[1] + k2[1]);
  trial[2] = s0[2] + 0.5*dt*(k1[2] + k2[2]);
  normalize3(trial,out);
}

void step_stochastic_sib(const double spin[3], const double field[3], double dt,
                         double alpha, const ThermalParams &thermal,
                         const double gaussian[3], int max_iter, double tolerance,
                         double out[3])
{
  double noisy_field[3];
  stochastic_field(field,dt,alpha,thermal,gaussian,noisy_field);
  step_sib(spin,noisy_field,dt,alpha,max_iter,tolerance,out);
}

void step_stochastic_predictor_corrector(const double spin[3], const double field[3],
                                         double dt, double alpha,
                                         const ThermalParams &thermal,
                                         const double gaussian[3], double out[3])
{
  double noisy_field[3];
  stochastic_field(field,dt,alpha,thermal,gaussian,noisy_field);
  step_predictor_corrector(spin,noisy_field,dt,alpha,out);
}

}    // namespace SpinLLG
}    // namespace LAMMPS_NS
