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
     fix nve/spin/llb   Landau-Lifshitz-Bloch (FixNVESpinLLB)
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
------------------------------------------------------------------------- */

#include "fix_nve_spin_base.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "force.h"
#include "math_const.h"
#include "modify.h"
#include "random_mars.h"
#include "spin_force.h"
#include "spin_integrator.h"
#include "update.h"

#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;
using MathConst::MY_2PI;

// largest seed accepted by the RanMars random number generator
static constexpr int MAXSEED = 900000000;

/* ---------------------------------------------------------------------- */

FixNVESpinBase::FixNVESpinBase(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), scheme(SIB), lattice_flag(1), field_mode(SpinForce::FIELD_AUTO),
    noise_split(1), check_parallel(0), field_checked(0), field_check{0.0, 0.0, 0.0}, dtv(0.0),
    dtf(0.0), hbar(0.0), larmor(0), gfactor(2.0), seed_offset(0), random_seed(0),
    random(nullptr), nsteps(0), spinforce(nullptr), integrator(nullptr)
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
  delete random;
  delete spinforce;
  delete integrator;
}

/* ----------------------------------------------------------------------
   parse the keywords common to all synchronous spin integrators, starting
   at argument iarg, and pass the others to the derived class; called by
   the constructor of the style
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
    } else if (strcmp(arg[iarg], "field") == 0) {
      if (iarg + 2 > narg)
        utils::missing_cmd_args(FLERR, std::string("fix ") + style + " field", error);
      const std::string value = arg[iarg + 1];
      if (value == "auto")
        field_mode = SpinForce::FIELD_AUTO;
      else if (value == "perspin")
        field_mode = SpinForce::FIELD_PERSPIN;
      else if (value == "global")
        field_mode = SpinForce::FIELD_GLOBAL;
      else
        error->all(FLERR, iarg + 1, "Unknown fix {} field option: {}", style, value);
      iarg += 2;
    } else if (strcmp(arg[iarg], "thermal") == 0) {
      if (iarg + 2 > narg)
        utils::missing_cmd_args(FLERR, std::string("fix ") + style + " thermal", error);
      const std::string value = arg[iarg + 1];
      if (value == "split")
        noise_split = 1;
      else if (value == "field")
        noise_split = 0;
      else
        error->all(FLERR, iarg + 1, "Unknown fix {} thermal option: {}", style, value);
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
      const int nused = parse_extra(iarg, narg, arg);
      if (nused <= 0) error->all(FLERR, iarg, "Unknown fix {} keyword: {}", style, arg[iarg]);
      iarg += nused;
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

/* ----------------------------------------------------------------------
   keywords precession and g of the integrators of the spin magnitudes;
   returns the number of arguments used, 0 for another keyword
------------------------------------------------------------------------- */

int FixNVESpinBase::parse_precession(int iarg, int narg, char **arg)
{
  if (strcmp(arg[iarg], "precession") == 0) {
    if (iarg + 2 > narg)
      utils::missing_cmd_args(FLERR, std::string("fix ") + style + " precession", error);
    if (strcmp(arg[iarg + 1], "larmor") == 0)
      larmor = 1;
    else if (strcmp(arg[iarg + 1], "lammps") == 0)
      larmor = 0;
    else
      error->all(FLERR, iarg + 1, "Unknown fix {} precession option: {}", style, arg[iarg + 1]);
    return 2;
  } else if (strcmp(arg[iarg], "g") == 0) {
    if (iarg + 2 > narg) utils::missing_cmd_args(FLERR, std::string("fix ") + style + " g", error);
    gfactor = utils::numeric(FLERR, arg[iarg + 1], false, lmp);
    if (gfactor <= 0.0) error->all(FLERR, iarg + 1, "Fix {} g must be > 0", style);
    return 2;
  }
  return 0;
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
  spinforce->init_field(field_mode);

  field_checked = 0;
  nsteps = 0;
  integrator->reset_stats();
}

/* ----------------------------------------------------------------------
   create the random number generator for a seed, unless it exists already,
   so that consecutive runs continue the same sequence; apply the state of
   a restart file the first time
------------------------------------------------------------------------- */

void FixNVESpinBase::create_random(int seed)
{
  if (random && (random_seed == seed)) return;

  if ((seed <= 0) || (seed > MAXSEED - seed_offset - comm->nprocs))
    error->all(FLERR, Error::NOLASTLINE, "Fix {} needs a random number seed between 1 and {}",
               style, MAXSEED - seed_offset - comm->nprocs);

  delete random;
  random = new RanMars(lmp, seed + seed_offset + comm->me);
  random_seed = seed;

  if (!restart_state.empty()) {
    if (((int) restart_state[0] == comm->nprocs) && ((int) restart_state[1] == seed)) {
      const int stride = RanMars::state_size(&restart_state[2]);
      random->set_state(&restart_state[2 + (size_t) comm->me * stride]);
    } else if (comm->me == 0) {
      error->warning(FLERR,
                     "Fix {} cannot restore the random number state from the restart file: "
                     "the number of processors or the seed differs",
                     style);
    }
    restart_state.clear();
  }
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
  // fm still holds the field of the force computation at the configuration
  // this step starts from: verify once per run that it can be rebuilt

  if (!field_checked) {
    spinforce->check(groupbit, check_parallel, field_check);
    field_checked = 1;
  }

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

  const double dth = 0.5 * dtv;
  for (int i = 0; i < nlocal; i++)
    if (mask[i] & groupbit) {
      x[i][0] += dth * v[i][0];
      x[i][1] += dth * v[i][1];
      x[i][2] += dth * v[i][2];
    }
}

/* ----------------------------------------------------------------------
   write the states of the random number generators of all processors
   layout: [0] = number of stored states (0 without random numbers),
           [1] = seed, then one state per processor
------------------------------------------------------------------------- */

void FixNVESpinBase::write_restart(FILE *fp)
{
  const int nstates = random ? comm->nprocs : 0;
  const int nsize = 2 + RanMars::STATE_SIZE * nstates;

  std::vector<double> list;
  if (comm->me == 0) {
    list.resize(nsize);
    list[0] = nstates;
    list[1] = random_seed;
  }

  if (random) {
    double state[RanMars::STATE_SIZE];
    random->get_state(state);
    MPI_Gather(state, RanMars::STATE_SIZE, MPI_DOUBLE, (comm->me == 0) ? &list[2] : nullptr,
               RanMars::STATE_SIZE, MPI_DOUBLE, 0, world);
  }

  if (comm->me == 0) {
    int size = nsize * sizeof(double);
    fwrite(&size, sizeof(int), 1, fp);
    fwrite(list.data(), sizeof(double), nsize, fp);
  }
}

/* ----------------------------------------------------------------------
   keep the random number states of a restart file until the generator is
   created in init()
------------------------------------------------------------------------- */

void FixNVESpinBase::restart(char *buf)
{
  auto *list = (double *) buf;
  const int nstates = (int) list[0];

  restart_state.clear();
  if (nstates > 0) {
    const int stride = RanMars::state_size(list + 2);
    restart_state.assign(list, list + 2 + (size_t) nstates * stride);
  }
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
