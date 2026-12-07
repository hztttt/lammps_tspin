/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atom/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#include "spin_llb_integrator.h"

#include <algorithm>
#include <cmath>

namespace LAMMPS_NS {
namespace SpinLLB {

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

double norm3(const double in[3])
{
  return std::sqrt(dot3(in,in));
}

void decompose_moment(const double moment[3], double direction[3], double *magnitude)
{
  const double mag = norm3(moment);
  if (magnitude) *magnitude = mag;

  if (mag <= EPS) {
    direction[0] = 0.0;
    direction[1] = 0.0;
    direction[2] = 1.0;
    return;
  }

  const double inv = 1.0 / mag;
  direction[0] = moment[0] * inv;
  direction[1] = moment[1] * inv;
  direction[2] = moment[2] * inv;
}

static void zero3(double out[3])
{
  out[0] = 0.0;
  out[1] = 0.0;
  out[2] = 0.0;
}

void noise_terms(const double moment[3], double dt, const Params &params,
                 const ThermalParams &thermal, const double gaussian[6],
                 double transverse_field_noise[3],
                 double longitudinal_rhs_noise[3])
{
  zero3(transverse_field_noise);
  zero3(longitudinal_rhs_noise);

  if (thermal.kT <= 0.0 || thermal.transverse_energy_scale <= 0.0 || dt <= 0.0)
    return;

  const double magnitude = std::max(norm3(moment),EPS);

  if (thermal.transverse_noise) {
    const double lambda_perp = params.alpha_perp;
    const double lambda_parallel = params.longitudinal_rate;
    if (lambda_perp > 0.0 && lambda_perp > lambda_parallel) {
      const double variance = 2.0 * thermal.kT * (lambda_perp - lambda_parallel) /
        (thermal.transverse_energy_scale * lambda_perp * lambda_perp *
         magnitude * dt);
      const double sigma = std::sqrt(std::max(0.0,variance));
      transverse_field_noise[0] = sigma * gaussian[0];
      transverse_field_noise[1] = sigma * gaussian[1];
      transverse_field_noise[2] = sigma * gaussian[2];
    }
  }

  if (thermal.longitudinal_noise && params.longitudinal_rate > 0.0) {
    const double variance = 2.0 * thermal.kT * params.longitudinal_rate /
      (thermal.transverse_energy_scale * magnitude * dt);
    const double sigma = std::sqrt(std::max(0.0,variance));
    longitudinal_rhs_noise[0] = sigma * gaussian[3];
    longitudinal_rhs_noise[1] = sigma * gaussian[4];
    longitudinal_rhs_noise[2] = sigma * gaussian[5];
  }
}

void rhs_with_noise(const double moment[3], const double field[3],
                           const Params &params,
                           const double transverse_field_noise[3],
                           const double longitudinal_rhs_noise[3],
                           double out[3])
{
  const double m2 = dot3(moment,moment);
  if (m2 <= EPS) {
    out[0] = longitudinal_rhs_noise[0];
    out[1] = longitudinal_rhs_noise[1];
    out[2] = longitudinal_rhs_noise[2];
    return;
  }

  double precession[3];
  cross3(field,moment,precession);

  double transverse_field[3] = {
    field[0] + transverse_field_noise[0],
    field[1] + transverse_field_noise[1],
    field[2] + transverse_field_noise[2]
  };
  double mxh[3], mxmxh[3];
  cross3(moment,transverse_field,mxh);
  cross3(moment,mxh,mxmxh);

  const double inv_m2 = 1.0 / m2;
  const double mdoth = dot3(moment,field);
  const double longitudinal = params.longitudinal_rate * mdoth * inv_m2;

  out[0] = precession[0] - params.alpha_perp * mxmxh[0] * inv_m2 +
    longitudinal * moment[0] + longitudinal_rhs_noise[0];
  out[1] = precession[1] - params.alpha_perp * mxmxh[1] * inv_m2 +
    longitudinal * moment[1] + longitudinal_rhs_noise[1];
  out[2] = precession[2] - params.alpha_perp * mxmxh[2] * inv_m2 +
    longitudinal * moment[2] + longitudinal_rhs_noise[2];
}

void rhs(const double moment[3], const double field[3], const Params &params, double out[3])
{
  const double zero[3] = {0.0, 0.0, 0.0};
  rhs_with_noise(moment,field,params,zero,zero,out);
}

void step_sib(const double moment[3], const double field[3], double dt, const Params &params,
              int max_iter, double tolerance, double out[3])
{
  double work[3] = {moment[0], moment[1], moment[2]};
  const int niter = std::max(max_iter,1);
  const double zero[3] = {0.0, 0.0, 0.0};

  for (int iter = 0; iter < niter; iter++) {
    double mid[3] = {
      0.5 * (moment[0] + work[0]),
      0.5 * (moment[1] + work[1]),
      0.5 * (moment[2] + work[2])
    };
    double slope[3], next[3];
    rhs_with_noise(mid,field,params,zero,zero,slope);
    next[0] = moment[0] + dt*slope[0];
    next[1] = moment[1] + dt*slope[1];
    next[2] = moment[2] + dt*slope[2];

    const double diff = std::max(std::fabs(next[0]-work[0]),
                        std::max(std::fabs(next[1]-work[1]),
                                 std::fabs(next[2]-work[2])));
    work[0] = next[0];
    work[1] = next[1];
    work[2] = next[2];
    if (diff <= tolerance) break;
  }

  out[0] = work[0];
  out[1] = work[1];
  out[2] = work[2];
}

void step_predictor_corrector(const double moment[3], const double field[3], double dt,
                              const Params &params, double out[3])
{
  double k1[3], k2[3], trial[3];
  rhs(moment,field,params,k1);

  trial[0] = moment[0] + dt*k1[0];
  trial[1] = moment[1] + dt*k1[1];
  trial[2] = moment[2] + dt*k1[2];

  rhs(trial,field,params,k2);

  out[0] = moment[0] + 0.5*dt*(k1[0] + k2[0]);
  out[1] = moment[1] + 0.5*dt*(k1[1] + k2[1]);
  out[2] = moment[2] + 0.5*dt*(k1[2] + k2[2]);
}

void step_stochastic_sib(const double moment[3], const double field[3], double dt,
                         const Params &params, const ThermalParams &thermal,
                         const double gaussian[6], int max_iter, double tolerance,
                         double out[3])
{
  double transverse_noise[3], longitudinal_noise[3];
  noise_terms(moment,dt,params,thermal,gaussian,transverse_noise,longitudinal_noise);

  double work[3] = {moment[0], moment[1], moment[2]};
  const int niter = std::max(max_iter,1);
  for (int iter = 0; iter < niter; iter++) {
    double mid[3] = {
      0.5 * (moment[0] + work[0]),
      0.5 * (moment[1] + work[1]),
      0.5 * (moment[2] + work[2])
    };
    double slope[3], next[3];
    rhs_with_noise(mid,field,params,transverse_noise,longitudinal_noise,slope);
    next[0] = moment[0] + dt*slope[0];
    next[1] = moment[1] + dt*slope[1];
    next[2] = moment[2] + dt*slope[2];

    const double diff = std::max(std::fabs(next[0]-work[0]),
                        std::max(std::fabs(next[1]-work[1]),
                                 std::fabs(next[2]-work[2])));
    work[0] = next[0];
    work[1] = next[1];
    work[2] = next[2];
    if (diff <= tolerance) break;
  }

  out[0] = work[0];
  out[1] = work[1];
  out[2] = work[2];
}

void step_stochastic_predictor_corrector(const double moment[3], const double field[3],
                                         double dt, const Params &params,
                                         const ThermalParams &thermal,
                                         const double gaussian[6], double out[3])
{
  double transverse_noise[3], longitudinal_noise[3];
  noise_terms(moment,dt,params,thermal,gaussian,transverse_noise,longitudinal_noise);

  double k1[3], k2[3], trial[3];
  rhs_with_noise(moment,field,params,transverse_noise,longitudinal_noise,k1);

  trial[0] = moment[0] + dt*k1[0];
  trial[1] = moment[1] + dt*k1[1];
  trial[2] = moment[2] + dt*k1[2];

  rhs_with_noise(trial,field,params,transverse_noise,longitudinal_noise,k2);

  out[0] = moment[0] + 0.5*dt*(k1[0] + k2[0]);
  out[1] = moment[1] + 0.5*dt*(k1[1] + k2[1]);
  out[2] = moment[2] + 0.5*dt*(k1[2] + k2[2]);
}

}    // namespace SpinLLB
}    // namespace LAMMPS_NS
