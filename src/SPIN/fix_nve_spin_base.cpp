// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories
   LAMMPS development team: developers@lammps.org

   Copyright (2003) Sandia Corporation.  Under the terms of Contract
   DE-AC04-94AL85000 with Sandia Corporation, the U.S. Government retains
   certain rights in this software.  This software is distributed under
   the GNU General Public License.

   See the README file in the top-level LAMMPS directory.
------------------------------------------------------------------------- */
// clang-format on

/* ------------------------------------------------------------------------
   Contributing author: Zhengtao Huang (The University of Hong Kong)
                        hzt990224@gmail.com

   Common base of the synchronous spin integrators, which advance all spins
   of the group together, every spin seeing the effective field of the same
   configuration (a synchronous update), as opposed to the sequential sweep
   of fix nve/spin.  A synchronous update does not depend on the order of
   the atoms or on the domain decomposition, and needs a fixed number of
   field evaluations per step instead of four per spin, which matters when
   the field comes from a pair style that has to be re-run as a whole.

   The derived classes define the equation of motion of the spins, its bath,
   and the splitting of a spin step (advance_spins()):
     fix nve/spin/llg   Landau-Lifshitz-Gilbert (FixNVESpinLLG)
     fix nve/spin/glsd  generalized Langevin spin dynamics (FixNVESpinGLSD)
   Keyword integrator selects the numerical scheme of the spin steps, sib
   (the default) or pc, both provided by SpinIntegrator; SpinForce
   evaluates the magnetic force at the configurations these schemes visit.

   The atom positions are integrated with velocity Verlet, the spin update
   being placed in the middle of the position update: a half-step velocity
   update, half a position update, the spin update, the second half of the
   position update, and the second half-step velocity update with the
   forces of the new configuration.  This splitting is symmetric in time,
   so the coupled spin-lattice step is second order in the timestep.

   At the first step of each run the field is rebuilt at the current
   configuration and compared with the one of the force computation, so
   that a contribution the integrator cannot re-evaluate stops the run
   instead of being dropped silently.

   With fixed atoms (lattice frozen), a spin step starts from the
   configuration of the last force computation, whose field fm still holds.
   When the pair style has to be re-run as a whole for every field
   evaluation, the first evaluation of the step takes that field instead,
   unless a fix or a command has changed a position or a spin in between.
------------------------------------------------------------------------- */

#include "fix_nve_spin_base.h"

#include "atom.h"
#include "comm.h"
#include "domain.h"
#include "error.h"
#include "fix_langevin_spin_base.h"
#include "fix_setforce_spin.h"
#include "force.h"
#include "math_const.h"
#include "modify.h"
#include "spin_force.h"
#include "spin_integrator.h"
#include "update.h"

#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;
using MathConst::MY_2PI;

/* ---------------------------------------------------------------------- */

FixNVESpinBase::FixNVESpinBase(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), scheme(SIB), lattice_flag(1),
    check_parallel(0), field_checked(0), field_check{0.0, 0.0, 0.0}, dtv(0.0),
    dtf(0.0), hbar(0.0), nsteps(0),
    spinforce(nullptr), integrator(nullptr), start_field(0), config_saved(0)
{
  if (!atom->sp_flag) error->all(FLERR, "Fix {} requires atom style spin", style);

  time_integrate = 1;
  restart_global = 1;
  vector_flag = 1;
  size_vector = 6;
  global_freq = 1;
  extvector = 0;

  spinforce = new SpinForce(lmp, this);
  integrator = new SpinIntegrator(lmp);
}

/* ---------------------------------------------------------------------- */

FixNVESpinBase::~FixNVESpinBase()
{
  delete spinforce;
  delete integrator;
}

/* ----------------------------------------------------------------------
   parse the keywords of the synchronous spin integrators, which are the
   same for all of them, starting at argument iarg; called by the
   constructor of the style
------------------------------------------------------------------------- */

void FixNVESpinBase::parse_args(int iarg, int narg, char **arg)
{
  while (iarg < narg) {
    if (strcmp(arg[iarg], "integrator") == 0) {
      if (iarg + 2 > narg)
        utils::missing_cmd_args(FLERR, std::string("fix ") + style + " integrator", error);
      scheme = parse_scheme(arg[iarg + 1], iarg + 1);
      iarg += 2;
    } else if (strcmp(arg[iarg], "lattice") == 0) {
      if (iarg + 2 > narg)
        utils::missing_cmd_args(FLERR, std::string("fix ") + style + " lattice", error);
      const std::string value = arg[iarg + 1];
      if (value == "moving")
        lattice_flag = 1;
      else if (value == "frozen")
        lattice_flag = 0;
      else
        lattice_flag = utils::logical(FLERR, value, false, lmp);
      iarg += 2;
    } else if (strcmp(arg[iarg], "maxiter") == 0) {
      if (iarg + 2 > narg)
        utils::missing_cmd_args(FLERR, std::string("fix ") + style + " maxiter", error);
      integrator->maxiter = utils::inumeric(FLERR, arg[iarg + 1], false, lmp);
      if (integrator->maxiter < 1)
        error->all(FLERR, iarg + 1, "Fix {} maxiter must be > 0", style);
      iarg += 2;
    } else if (strcmp(arg[iarg], "tol") == 0) {
      if (iarg + 2 > narg)
        utils::missing_cmd_args(FLERR, std::string("fix ") + style + " tol", error);
      integrator->tolerance = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
      if (integrator->tolerance < 0.0)
        error->all(FLERR, iarg + 1, "Fix {} tol must be >= 0", style);
      iarg += 2;
    } else {
      error->all(FLERR, iarg, "Unknown fix {} keyword: {}", style, arg[iarg]);
    }
  }
}

/* ----------------------------------------------------------------------
   numerical scheme of keyword integrator, given by argument iarg
------------------------------------------------------------------------- */

int FixNVESpinBase::parse_scheme(const char *value, int iarg)
{
  if (strcmp(value, "sib") == 0) return SIB;
  if (strcmp(value, "pc") == 0) return PC;
  error->all(FLERR, iarg, "Unknown fix {} integrator: {}", style, value);
  return SIB;
}

/* ---------------------------------------------------------------------- */

int FixNVESpinBase::setmask()
{
  int mask = 0;
  mask |= INITIAL_INTEGRATE;
  mask |= FINAL_INTEGRATE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixNVESpinBase::init()
{
  dtv = update->dt;
  dtf = 0.5 * update->dt * force->ftm2v;
  hbar = force->hplanck / MY_2PI;

  if (utils::strmatch(update->integrate_style, "^respa"))
    error->all(FLERR, Error::NOLASTLINE, "Fix {} is not compatible with run_style respa", style);

  // the spins can be advanced by only one integrator, and the inertial spin
  // dynamics styles integrate a different equation of motion

  for (const auto &ifix : modify->get_fix_list()) {
    if (ifix == this) continue;
    const std::string other = ifix->style;
    if (utils::strmatch(other, "^nve/spin") || (other == "nve/tspin") || (other == "nvt/tspin") ||
        (other == "npt/tspin") || (other == "nph/tspin") || (other == "langevin/tspin"))
      error->all(FLERR, Error::NOLASTLINE, "Fix {} cannot be combined with fix {}", style, other);
  }

  spinforce->find_contributions();
  init_bath();
  spinforce->init_field();

  field_checked = 0;
  start_field = config_saved = 0;
  nsteps = 0;
  integrator->reset_stats();
}

/* ----------------------------------------------------------------------
   connect the bath and pass it any random state saved on the integrator
------------------------------------------------------------------------- */

void FixNVESpinBase::bind_bath(FixLangevinSpinBase *bath, bool noise_enabled)
{
  bath_id = bath ? bath->id : "";
  if (noise_enabled) {
    bath->create_random(bath_stream, restart_state);
    restart_state.clear();
  }
}

FixLangevinSpinBase *FixNVESpinBase::current_bath() const
{
  if (bath_id.empty()) return nullptr;
  return dynamic_cast<FixLangevinSpinBase *>(modify->get_fix_by_id(bath_id));
}

/* ---------------------------------------------------------------------- */

void FixNVESpinBase::reset_dt()
{
  dtv = update->dt;
  dtf = 0.5 * update->dt * force->ftm2v;
}

/* ---------------------------------------------------------------------- */

void FixNVESpinBase::initial_integrate(int /*vflag*/)
{
  // per-timestep preparation of fix setforce/spin, before any spin is set

  if (spinforce->setforce_fix) spinforce->setforce_fix->setup_single_setforce_spin();

  // fm still holds the field of the force computation at the configuration
  // this step starts from: verify once per run that it can be rebuilt, which
  // also settles how the pair field is evaluated

  if (!field_checked) {
    spinforce->check(groupbit, check_parallel, field_check);
    check_magnitude_energy();
    field_checked = 1;
  }

  // the field in fm belongs to the configuration this spin step starts from
  // if nothing has changed since the force computation of the last step;
  // the first field evaluation of the step then takes it (refresh_field())

  start_field = config_saved ? same_force_config() : 0;
  config_saved = 0;

  // half a velocity update and half a position update, the spin step at the
  // positions of the middle of the timestep, and the second half of the
  // position update: a splitting that is symmetric in time

  if (lattice_flag) {
    nve_v();
    nve_x();
  }

  advance_spins();
  nsteps++;

  if (lattice_flag) nve_x();
}

/* ---------------------------------------------------------------------- */

void FixNVESpinBase::final_integrate()
{
  if (lattice_flag) nve_v();

  // with fixed atoms, the next spin step starts from the configuration of
  // this force computation: keep it, to verify that it is unchanged then

  if (!lattice_flag && spinforce->can_take_force_field()) save_force_config();
}

/* ----------------------------------------------------------------------
   make the field of the current configuration available to SpinForce; at
   the first field evaluation of a spin step, the field of the force
   computation is taken instead when initial_integrate() allowed it
------------------------------------------------------------------------- */

bool FixNVESpinBase::refresh_field()
{
  if (start_field) {
    start_field = 0;
    spinforce->take_force_field();
    return false;
  }
  spinforce->refresh();
  return true;
}

/* ----------------------------------------------------------------------
   keep the box and the positions and spins of the local atoms at the force
   computation of this step
------------------------------------------------------------------------- */

void FixNVESpinBase::save_force_config()
{
  double **x = atom->x;
  double **sp = atom->sp;
  const int nlocal = atom->nlocal;

  force_config.resize(9 + 7 * (size_t) nlocal);
  double *c = force_config.data();
  for (int d = 0; d < 3; d++) {
    c[d] = domain->boxlo[d];
    c[3 + d] = domain->boxhi[d];
  }
  c[6] = domain->xy;
  c[7] = domain->xz;
  c[8] = domain->yz;
  for (int i = 0; i < nlocal; i++) {
    c = &force_config[9 + 7 * (size_t) i];
    for (int d = 0; d < 3; d++) c[d] = x[i][d];
    for (int d = 0; d < 4; d++) c[3 + d] = sp[i][d];
  }
  config_saved = 1;
}

/* ----------------------------------------------------------------------
   1 on all processors if the box and the positions and spins of all atoms
   are those kept by save_force_config(), bit for bit
------------------------------------------------------------------------- */

int FixNVESpinBase::same_force_config()
{
  double **x = atom->x;
  double **sp = atom->sp;
  const int nlocal = atom->nlocal;

  int same = (force_config.size() == 9 + 7 * (size_t) nlocal) ? 1 : 0;
  if (same) {
    double now[9];
    for (int d = 0; d < 3; d++) {
      now[d] = domain->boxlo[d];
      now[3 + d] = domain->boxhi[d];
    }
    now[6] = domain->xy;
    now[7] = domain->xz;
    now[8] = domain->yz;
    if (memcmp(now, force_config.data(), sizeof(now)) != 0) same = 0;
  }
  for (int i = 0; same && (i < nlocal); i++) {
    const double *c = &force_config[9 + 7 * (size_t) i];
    if ((memcmp(c, x[i], 3 * sizeof(double)) != 0) ||
        (memcmp(c + 3, sp[i], 4 * sizeof(double)) != 0))
      same = 0;
  }

  int all = 0;
  MPI_Allreduce(&same, &all, 1, MPI_INT, MPI_MIN, world);
  return all;
}

/* ----------------------------------------------------------------------
   half a timestep of the velocities of the atoms of the group, with the
   current forces
------------------------------------------------------------------------- */

void FixNVESpinBase::nve_v()
{
  double **v = atom->v;
  double **f = atom->f;
  double *rmass = atom->rmass;
  double *mass = atom->mass;
  int *type = atom->type;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  for (int i = 0; i < nlocal; i++)
    if (mask[i] & groupbit) {
      const double dtfm = dtf / (rmass ? rmass[i] : mass[type[i]]);
      v[i][0] += dtfm * f[i][0];
      v[i][1] += dtfm * f[i][1];
      v[i][2] += dtfm * f[i][2];
    }
}

/* ----------------------------------------------------------------------
   half a timestep of the positions of the atoms of the group, with the
   current velocities; the spin steps communicate the new positions to the
   ghost atoms together with the spins
------------------------------------------------------------------------- */

void FixNVESpinBase::nve_x()
{
  double **x = atom->x;
  double **v = atom->v;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  for (int i = 0; i < nlocal; i++)
    if (mask[i] & groupbit) {
      x[i][0] += 0.5 * dtv * v[i][0];
      x[i][1] += 0.5 * dtv * v[i][1];
      x[i][2] += 0.5 * dtv * v[i][2];
    }
}

/* ----------------------------------------------------------------------
   keep the existing restart record on the integrator for compatibility
------------------------------------------------------------------------- */

void FixNVESpinBase::write_restart(FILE *fp)
{
  if (!restart_state.empty()) {
    if (comm->me == 0) {
      int size = restart_state.size() * sizeof(double);
      fwrite(&size, sizeof(int), 1, fp);
      fwrite(restart_state.data(), sizeof(double), restart_state.size(), fp);
    }
  } else {
    FixLangevinSpinBase::write_random_state(fp, lmp, bath_stream);
  }
}

void FixNVESpinBase::restart(char *buf)
{
  restart_state = FixLangevinSpinBase::read_random_state(buf);
}

/* ----------------------------------------------------------------------
   1-3 = field check at the start of the run: largest deviation, field
         scale, spread of two re-runs of the pair style
   4 = average number of field evaluations per timestep in this run
   5 = fraction of the sib solves of this run without convergence
   6 = largest final change of a sib solve in this run
------------------------------------------------------------------------- */

double FixNVESpinBase::compute_vector(int n)
{
  if (n < 3) return field_check[n];
  if (n == 3) return nsteps ? (double) integrator->nevals / (double) nsteps : 0.0;
  if (n == 4)
    return integrator->nsolve ? (double) integrator->nfail / (double) integrator->nsolve : 0.0;
  return integrator->residual_max;
}

/* ---------------------------------------------------------------------- */

void *FixNVESpinBase::extract(const char *str, int &dim)
{
  dim = 0;
  if (strcmp(str, "lattice_flag") == 0) return &lattice_flag;
  return nullptr;
}
