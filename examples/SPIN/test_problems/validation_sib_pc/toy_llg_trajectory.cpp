#include "spin_llg_integrator.h"

#include <cmath>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace LAMMPS_NS;

static double dot3(const double a[3], const double b[3])
{
  return a[0]*b[0] + a[1]*b[1] + a[2]*b[2];
}

static double distance3(const double a[3], const double b[3])
{
  const double dx = a[0] - b[0];
  const double dy = a[1] - b[1];
  const double dz = a[2] - b[2];
  return std::sqrt(dx*dx + dy*dy + dz*dz);
}

static void analytic_constant_field(double t_ps, double omega_rad_per_ps, double alpha,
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

int main()
{
  const double dt_ps = 0.02;        // metal units: 0.02 ps = 20 fs
  const double tmax_ps = 1000.0;
  const double field_T = 1.0;
  const double muB_eV_per_T = 5.78901e-5;
  const double hbar_eV_ps = 6.582119569e-4;
  const double gyro_rad_per_ps_T = 2.0 * muB_eV_per_T / hbar_eV_ps;
  const double omega_rad_per_ps = gyro_rad_per_ps_T * field_T;
  const double alpha = 0.1;
  const double h[3] = {0.0,0.0,omega_rad_per_ps};
  const int natoms = 1000;
  const int nsteps = static_cast<int>(std::lround(tmax_ps/dt_ps));
  const int first_steps = 100;
  const int output_stride = 50;

  std::vector<double> s0(3*natoms), sib(3*natoms), pc(3*natoms);
  for (int i = 0; i < natoms; i++) {
    const double z0 = -0.6 + 1.2*(i + 0.5)/natoms;
    const double phi0 = 0.35*std::sin(0.017*i);
    const double rho0 = std::sqrt(std::max(0.0,1.0-z0*z0));
    s0[3*i+0] = rho0*std::cos(phi0);
    s0[3*i+1] = rho0*std::sin(phi0);
    s0[3*i+2] = z0;
    sib[3*i+0] = pc[3*i+0] = s0[3*i+0];
    sib[3*i+1] = pc[3*i+1] = s0[3*i+1];
    sib[3*i+2] = pc[3*i+2] = s0[3*i+2];
  }

  std::cout << std::setprecision(16);
  std::cout << "step,t,t_fs,tau,field_T,gamma_rad_per_ps_T,exact_x,exact_y,exact_z,"
            << "sib_x,sib_y,sib_z,pc_x,pc_y,pc_z,sib_err,pc_err,natoms\n";
  for (int step = 0; step <= nsteps; step++) {
    const double t_ps = step * dt_ps;
    const double tau = omega_rad_per_ps * t_ps;
    if (step <= first_steps || step % output_stride == 0 || step == nsteps) {
      double exact_avg[3] = {0.0,0.0,0.0};
      double sib_avg[3] = {0.0,0.0,0.0};
      double pc_avg[3] = {0.0,0.0,0.0};
      double sib_err2 = 0.0;
      double pc_err2 = 0.0;

      for (int i = 0; i < natoms; i++) {
        double exact[3];
        analytic_constant_field(t_ps,omega_rad_per_ps,alpha,&s0[3*i],exact);
        for (int d = 0; d < 3; d++) {
          exact_avg[d] += exact[d];
          sib_avg[d] += sib[3*i+d];
          pc_avg[d] += pc[3*i+d];
        }
        sib_err2 += distance3(&sib[3*i],exact) * distance3(&sib[3*i],exact);
        pc_err2 += distance3(&pc[3*i],exact) * distance3(&pc[3*i],exact);
      }

      for (int d = 0; d < 3; d++) {
        exact_avg[d] /= natoms;
        sib_avg[d] /= natoms;
        pc_avg[d] /= natoms;
      }

      std::cout << step << "," << t_ps << "," << 1000.0*t_ps << "," << tau << ","
                << field_T << "," << gyro_rad_per_ps_T << ","
                << exact_avg[0] << "," << exact_avg[1] << "," << exact_avg[2] << ","
                << sib_avg[0] << "," << sib_avg[1] << "," << sib_avg[2] << ","
                << pc_avg[0] << "," << pc_avg[1] << "," << pc_avg[2] << ","
                << std::sqrt(sib_err2/natoms) << "," << std::sqrt(pc_err2/natoms) << ","
                << natoms << "\n";
    }

    if (step == nsteps) break;

    double next[3];
    for (int i = 0; i < natoms; i++) {
      SpinLLG::step_sib(&sib[3*i],h,dt_ps,alpha,4,1.0e-14,next);
      sib[3*i+0] = next[0];
      sib[3*i+1] = next[1];
      sib[3*i+2] = next[2];

      SpinLLG::step_predictor_corrector(&pc[3*i],h,dt_ps,alpha,next);
      pc[3*i+0] = next[0];
      pc[3*i+1] = next[1];
      pc[3*i+2] = next[2];
    }
  }

  (void) dot3;
  return 0;
}
