// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atom/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#include "fix_llb_spin.h"

#include "atom.h"
#include "comm.h"
#include "error.h"
#include "fix_precession_spin.h"
#include "fmt/format.h"
#include "force.h"
#include "math_const.h"
#include "modify.h"
#include "pair_spin.h"
#include "random_mars.h"
#include "update.h"
#include "utils.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

using namespace LAMMPS_NS;
using namespace FixConst;
using namespace MathConst;

FixLLBSpin::FixLLBSpin(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg),
  dt(0.0), temperature(0.0), seed(0), random(nullptr),
  max_iter(2), tolerance(1.0e-12), scheme(SpinLLG::SIB),
  npairspin(0), pair_spin_flag(0), spin_pairs(nullptr),
  nprecspin(0), precession_spin_flag(0), lockprecessionspin(nullptr),
  npostspin(0), post_spin_flag(0), postspinfixes(nullptr), field_checked(0)
{
  if (narg < 4) error->all(FLERR,"Illegal fix llb/spin command");
  if (!atom->sp_flag)
    error->all(FLERR,"Fix llb/spin requires atom style with spin attributes");

  if (strcmp(arg[3],"sib") == 0) scheme = SpinLLG::SIB;
  else if (strcmp(arg[3],"pc") == 0 || strcmp(arg[3],"predictor-corrector") == 0)
    scheme = SpinLLG::PREDICTOR_CORRECTOR;
  else error->all(FLERR,"Illegal fix llb/spin command");

  params.alpha_perp = 0.0;
  params.longitudinal_rate = 0.0;
  params.equilibrium_moment = 1.0;
  thermal.kT = 0.0;
  thermal.transverse_energy_scale = 0.0;
  thermal.longitudinal_stiffness = 0.0;
  thermal.transverse_noise = 0;
  thermal.longitudinal_noise = 0;
  lattice_flag = 0;
  dynamic_group_allow = 1;
  time_integrate = 1;

  int iarg = 4;
  while (iarg < narg) {
    if (strcmp(arg[iarg],"alpha_perp") == 0 || strcmp(arg[iarg],"alpha") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      params.alpha_perp = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (params.alpha_perp < 0.0) error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"lambda_parallel") == 0 ||
               strcmp(arg[iarg],"lambda") == 0 ||
               strcmp(arg[iarg],"longitudinal_rate") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      params.longitudinal_rate = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (params.longitudinal_rate < 0.0)
        error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"m_eq") == 0 || strcmp(arg[iarg],"meq") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      params.equilibrium_moment = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (params.equilibrium_moment < 0.0)
        error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"temp") == 0 || strcmp(arg[iarg],"temperature") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      temperature = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (temperature < 0.0) error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"seed") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      seed = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      if (seed <= 0) error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"kappa_parallel") == 0 ||
               strcmp(arg[iarg],"kappa") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      thermal.longitudinal_stiffness = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (thermal.longitudinal_stiffness < 0.0)
        error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"noise") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      if (strcmp(arg[iarg+1],"none") == 0) {
        thermal.transverse_noise = 0;
        thermal.longitudinal_noise = 0;
      } else if (strcmp(arg[iarg+1],"transverse") == 0) {
        thermal.transverse_noise = 1;
        thermal.longitudinal_noise = 0;
      } else if (strcmp(arg[iarg+1],"longitudinal") == 0) {
        thermal.transverse_noise = 0;
        thermal.longitudinal_noise = 1;
      } else if (strcmp(arg[iarg+1],"both") == 0) {
        thermal.transverse_noise = 1;
        thermal.longitudinal_noise = 1;
      } else error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"maxiter") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      max_iter = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      if (max_iter <= 0) error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"tol") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      tolerance = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (tolerance < 0.0) error->all(FLERR,"Illegal fix llb/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"lattice") == 0 || strcmp(arg[iarg],"lattice_flag") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llb/spin command");
      if (strcmp(arg[iarg+1],"moving") == 0 || strcmp(arg[iarg+1],"yes") == 0)
        lattice_flag = 1;
      else if (strcmp(arg[iarg+1],"frozen") == 0 || strcmp(arg[iarg+1],"no") == 0)
        lattice_flag = 0;
      else
        lattice_flag = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else error->all(FLERR,"Illegal fix llb/spin command");
  }
}

/* ---------------------------------------------------------------------- */

FixLLBSpin::~FixLLBSpin()
{
  delete random;
  delete [] spin_pairs;
  delete [] lockprecessionspin;
  delete [] postspinfixes;
}

/* ---------------------------------------------------------------------- */

int FixLLBSpin::setmask()
{
  int mask = 0;
  mask |= FINAL_INTEGRATE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::init()
{
  dt = update->dt;
  thermal.kT = force->boltz * temperature;
  thermal.transverse_energy_scale = force->hplanck / MY_2PI;
  setup_spin_interactions();

  // fix llb/spin carries its own bath; an external spin thermostat would add a
  // field this fix cannot reproduce at a midpoint, and two baths would set the
  // spin temperature twice
  for (int ifix = 0; ifix < modify->nfix; ifix++) {
    if (utils::strmatch(modify->fix[ifix]->style,"^langevin/spin"))
      error->all(FLERR,"Fix llb/spin cannot be used with a langevin/spin thermostat; "
                 "use its own noise keyword instead");
    if (utils::strmatch(modify->fix[ifix]->style,"^setforce/spin"))
      error->all(FLERR,"Fix llb/spin does not support fix setforce/spin");
  }

  if (thermal.transverse_noise || thermal.longitudinal_noise) {
    if (seed <= 0) error->all(FLERR,"Fix llb/spin stochastic noise requires a seed");
    if (thermal.transverse_noise && params.alpha_perp <= 0.0)
      error->all(FLERR,"Fix llb/spin transverse noise requires alpha_perp > 0");
    if (thermal.transverse_noise && params.alpha_perp < params.longitudinal_rate)
      error->all(FLERR,"Fix llb/spin transverse noise requires alpha_perp >= lambda_parallel");
    if (thermal.longitudinal_noise && params.longitudinal_rate <= 0.0)
      error->all(FLERR,"Fix llb/spin longitudinal noise requires lambda_parallel > 0");
    if (!random) random = new RanMars(lmp,seed + comm->me);
  }
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::setup_spin_interactions()
{
  delete [] spin_pairs;
  delete [] lockprecessionspin;
  delete [] postspinfixes;
  spin_pairs = nullptr;
  lockprecessionspin = nullptr;
  postspinfixes = nullptr;
  npairspin = nprecspin = npostspin = 0;
  pair_spin_flag = precession_spin_flag = post_spin_flag = 0;

  if (force->pair_match("^spin",0,0)) {
    npairspin = 1;
  } else if (force->pair_match("^spin",0,1)) {
    int npairs = 0;
    while (force->pair_match("^spin",0,npairs)) npairs++;
    for (int i = 0; i < npairs; i++)
      if (force->pair_match("^spin",0,i)) npairspin++;
  }

  if (npairspin > 0) {
    spin_pairs = new PairSpin*[npairspin];
    pair_spin_flag = 1;
    int count = 0;
    if (npairspin == 1) {
      spin_pairs[count++] = dynamic_cast<PairSpin *>(force->pair_match("^spin",0,0));
    } else {
      int npairs = 0;
      while (force->pair_match("^spin",0,npairs)) npairs++;
      for (int i = 0; i < npairs; i++)
        if (force->pair_match("^spin",0,i))
          spin_pairs[count++] = dynamic_cast<PairSpin *>(force->pair_match("^spin",0,i));
    }
    if (count != npairspin) error->all(FLERR,"Incorrect number of spin pair styles");
  }

  for (int ifix = 0; ifix < modify->nfix; ifix++)
    if (utils::strmatch(modify->fix[ifix]->style,"^precession/spin")) nprecspin++;

  if (nprecspin > 0) {
    lockprecessionspin = new FixPrecessionSpin*[nprecspin];
    precession_spin_flag = 1;
    int count = 0;
    for (int ifix = 0; ifix < modify->nfix; ifix++)
      if (utils::strmatch(modify->fix[ifix]->style,"^precession/spin"))
        lockprecessionspin[count++] = dynamic_cast<FixPrecessionSpin *>(modify->fix[ifix]);
    if (count != nprecspin) error->all(FLERR,"Incorrect number of precession/spin fixes");
  }

  // every fix that contributes a field to fm and implements SpinFieldFix.  A
  // style-name whitelist was the old mechanism and it silently dropped every
  // field term nobody had remembered to add to it; verify_field_reconstruction()
  // now catches anything this loop misses.

  for (int ifix = 0; ifix < modify->nfix; ifix++)
    if (dynamic_cast<SpinFieldFix *>(modify->fix[ifix])) npostspin++;

  if (npostspin > 0) {
    postspinfixes = new SpinFieldFix*[npostspin];
    post_spin_flag = 1;
    int count = 0;
    for (int ifix = 0; ifix < modify->nfix; ifix++) {
      SpinFieldFix *sf = dynamic_cast<SpinFieldFix *>(modify->fix[ifix]);
      if (sf) postspinfixes[count++] = sf;
    }
    if (count != npostspin) error->all(FLERR,"Incorrect number of spin field fixes");
  }
}

/* ---------------------------------------------------------------------- */

int FixLLBSpin::spin_active(int i) const
{
  if (atom->is_spin && atom->is_spin[i] > 0.5) return 1;
  return atom->sp[i][3] > 0.0;
}

/* ---------------------------------------------------------------------- */

double FixLLBSpin::gaussian()
{
  const double u1 = std::max(random->uniform(),1.0e-12);
  const double u2 = random->uniform();
  return std::sqrt(-2.0*std::log(u1)) * std::cos(MY_2PI*u2);
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::store_moment(int i, const double moment[3])
{
  double **sp = atom->sp;
  const double mag = SpinLLB::norm3(moment);

  sp[i][3] = mag;
  if (mag > 1.0e-30) {
    const double inv = 1.0 / mag;
    sp[i][0] = moment[0] * inv;
    sp[i][1] = moment[1] * inv;
    sp[i][2] = moment[2] * inv;
  } else {
    double direction[3] = {sp[i][0],sp[i][1],sp[i][2]};
    SpinLLG::normalize3(direction,direction);
    sp[i][0] = direction[0];
    sp[i][1] = direction[1];
    sp[i][2] = direction[2];
  }

  sync_spin_vector(i);
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::sync_spin_vector(int i)
{
  if (!atom->s_real) return;

  double **sp = atom->sp;
  double **s = atom->s_real;
  const double smag = sp[i][3];
  s[i][0] = smag * sp[i][0];
  s[i][1] = smag * sp[i][1];
  s[i][2] = smag * sp[i][2];
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::recompute_effective_fields()
{
  comm->forward_comm();

  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nalllocal = atom->nlocal;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  for (int i = 0; i < nalllocal; i++) {
    fm[i][0] = 0.0;
    fm[i][1] = 0.0;
    fm[i][2] = 0.0;
  }

  // collective field contributions (a global magnetisation, the box volume)
  // are rebuilt once per evaluation, before the sweep over atoms

  for (int k = 0; k < npostspin; k++) postspinfixes[k]->refresh_spin_field();

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;

    double fmi[3] = {0.0, 0.0, 0.0};
    if (pair_spin_flag)
      for (int k = 0; k < npairspin; k++) spin_pairs[k]->compute_single_pair(i,fmi);

    if (precession_spin_flag) {
      double spi[3] = {sp[i][0], sp[i][1], sp[i][2]};
      for (int k = 0; k < nprecspin; k++)
        lockprecessionspin[k]->compute_single_precession(i,spi,fmi);
    }

    for (int k = 0; k < npostspin; k++)
      postspinfixes[k]->compute_single_spin_field(i,fmi);

    fm[i][0] = fmi[0];
    fm[i][1] = fmi[1];
    fm[i][2] = fmi[2];
  }
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::verify_field_reconstruction()
{
  // Compare the field this fix rebuilds internally against the one the normal
  // post_force chain has just produced, at the same spin configuration.  A
  // mismatch means some fix writes atom->fm without implementing SpinFieldFix:
  // its term would then be dropped entirely by the SIB path and applied at half
  // weight by the PC path, silently, for the whole run.

  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nall = atom->nlocal;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  std::vector<double> reference(3*nall,0.0);
  for (int i = 0; i < nall; i++)
    for (int d = 0; d < 3; d++) reference[3*i+d] = fm[i][d];

  recompute_effective_fields();

  double loc[2] = {0.0, 0.0};
  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;
    for (int d = 0; d < 3; d++) {
      loc[0] = std::max(loc[0],std::fabs(fm[i][d] - reference[3*i+d]));
      loc[1] = std::max(loc[1],std::fabs(reference[3*i+d]));
    }
  }

  double all[2] = {0.0, 0.0};
  MPI_Allreduce(loc,all,2,MPI_DOUBLE,MPI_MAX,world);

  const double scale = std::max(all[1],1.0e-30);
  if (all[0] > 1.0e-8 * scale)
    error->all(FLERR,
               fmt::format("fix llb/spin cannot reproduce the effective field: "
                           "max |rebuilt - post_force| = {:.6g} against a field "
                           "scale of {:.6g}.  Some fix contributes to atom->fm "
                           "without implementing SpinFieldFix, so its term would "
                           "be silently dropped inside the integrator.",
                           all[0], all[1]));

  if (comm->me == 0)
    utils::logmesg(lmp,
                   "fix llb/spin: effective field reconstruction verified "
                   "(max deviation {:.3g}, field scale {:.3g})\n",
                   all[0], all[1]);
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::final_integrate_sib_self_consistent()
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nall = atom->nlocal;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  std::vector<double> old_moment(3*nall,0.0);
  std::vector<double> work_moment(3*nall,0.0);

  for (int i = 0; i < nlocal; i++) {
    double direction[3] = {sp[i][0], sp[i][1], sp[i][2]};
    SpinLLG::normalize3(direction,direction);
    const double moment[3] = {
      sp[i][3] * direction[0],
      sp[i][3] * direction[1],
      sp[i][3] * direction[2]
    };
    for (int d = 0; d < 3; d++) {
      old_moment[3*i+d] = moment[d];
      work_moment[3*i+d] = moment[d];
    }
    store_moment(i,moment);
  }

  const int niter = std::max(max_iter,1);
  for (int iter = 0; iter < niter; iter++) {
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit) || !spin_active(i)) continue;

      const double mid_moment[3] = {
        0.5 * (old_moment[3*i] + work_moment[3*i]),
        0.5 * (old_moment[3*i+1] + work_moment[3*i+1]),
        0.5 * (old_moment[3*i+2] + work_moment[3*i+2])
      };
      store_moment(i,mid_moment);
    }

    recompute_effective_fields();

    double diff = 0.0;
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit) || !spin_active(i)) continue;

      double next[3];
      SpinLLB::step_sib(&old_moment[3*i],fm[i],dt,params,max_iter,tolerance,next);

      diff = std::max(diff,std::fabs(next[0]-work_moment[3*i]));
      diff = std::max(diff,std::fabs(next[1]-work_moment[3*i+1]));
      diff = std::max(diff,std::fabs(next[2]-work_moment[3*i+2]));

      for (int d = 0; d < 3; d++) work_moment[3*i+d] = next[d];
    }

    double diff_all = 0.0;
    MPI_Allreduce(&diff,&diff_all,1,MPI_DOUBLE,MPI_MAX,world);
    if (diff_all <= tolerance) break;
  }

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;
    store_moment(i,&work_moment[3*i]);
  }

  comm->forward_comm();
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::final_integrate_sib_self_consistent_stochastic()
{
  // Self-consistent (implicit-midpoint) stochastic SIB: the effective field is
  // recomputed at the midpoint (old+work)/2 each iteration, while the per-step
  // Langevin noise is drawn once and held fixed.  This removes the explicit
  // Euler-Maruyama variance bias O(lambda*kappa*dt) that the frozen-field
  // step_stochastic_sib incurs, and makes the equilibrium dt-independent.
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nall = atom->nlocal;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  std::vector<double> old_moment(3*nall,0.0);
  std::vector<double> work_moment(3*nall,0.0);
  std::vector<double> tnoise(3*nall,0.0);   // frozen transverse field noise
  std::vector<double> lnoise(3*nall,0.0);   // frozen longitudinal rhs noise

  for (int i = 0; i < nlocal; i++) {
    double direction[3] = {sp[i][0], sp[i][1], sp[i][2]};
    SpinLLG::normalize3(direction,direction);
    const double moment[3] = {
      sp[i][3]*direction[0], sp[i][3]*direction[1], sp[i][3]*direction[2]
    };
    for (int d = 0; d < 3; d++) {
      old_moment[3*i+d] = moment[d];
      work_moment[3*i+d] = moment[d];
    }
    if ((mask[i] & groupbit) && spin_active(i)) {
      const double gauss[6] = {gaussian(),gaussian(),gaussian(),
                               gaussian(),gaussian(),gaussian()};
      SpinLLB::noise_terms(moment,dt,params,thermal,gauss,&tnoise[3*i],&lnoise[3*i]);
    }
    store_moment(i,moment);
  }

  const int niter = std::max(max_iter,1);
  for (int iter = 0; iter < niter; iter++) {
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit) || !spin_active(i)) continue;
      const double mid_moment[3] = {
        0.5 * (old_moment[3*i]   + work_moment[3*i]),
        0.5 * (old_moment[3*i+1] + work_moment[3*i+1]),
        0.5 * (old_moment[3*i+2] + work_moment[3*i+2])
      };
      store_moment(i,mid_moment);
    }

    recompute_effective_fields();

    double diff = 0.0;
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit) || !spin_active(i)) continue;
      const double mid_moment[3] = {
        0.5 * (old_moment[3*i]   + work_moment[3*i]),
        0.5 * (old_moment[3*i+1] + work_moment[3*i+1]),
        0.5 * (old_moment[3*i+2] + work_moment[3*i+2])
      };
      double slope[3];
      SpinLLB::rhs_with_noise(mid_moment,fm[i],params,&tnoise[3*i],&lnoise[3*i],slope);
      double next[3] = {
        old_moment[3*i]   + dt*slope[0],
        old_moment[3*i+1] + dt*slope[1],
        old_moment[3*i+2] + dt*slope[2]
      };
      diff = std::max(diff,std::fabs(next[0]-work_moment[3*i]));
      diff = std::max(diff,std::fabs(next[1]-work_moment[3*i+1]));
      diff = std::max(diff,std::fabs(next[2]-work_moment[3*i+2]));
      for (int d = 0; d < 3; d++) work_moment[3*i+d] = next[d];
    }

    double diff_all = 0.0;
    MPI_Allreduce(&diff,&diff_all,1,MPI_DOUBLE,MPI_MAX,world);
    if (diff_all <= tolerance) break;
  }

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;
    store_moment(i,&work_moment[3*i]);
  }

  comm->forward_comm();
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::final_integrate_pc_field_update()
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nall = atom->nlocal;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  std::vector<double> old_moment(3*nall,0.0);
  std::vector<double> predictor(3*nall,0.0);
  std::vector<double> k1(3*nall,0.0);

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;

    double direction[3] = {sp[i][0], sp[i][1], sp[i][2]};
    SpinLLG::normalize3(direction,direction);
    const double moment[3] = {
      sp[i][3] * direction[0],
      sp[i][3] * direction[1],
      sp[i][3] * direction[2]
    };
    double slope[3];
    SpinLLB::rhs(moment,fm[i],params,slope);
    double trial_moment[3] = {
      moment[0] + dt*slope[0],
      moment[1] + dt*slope[1],
      moment[2] + dt*slope[2]
    };

    for (int d = 0; d < 3; d++) {
      old_moment[3*i+d] = moment[d];
      k1[3*i+d] = slope[d];
      predictor[3*i+d] = trial_moment[d];
    }

    store_moment(i,trial_moment);
  }

  recompute_effective_fields();

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;

    double k2[3];
    SpinLLB::rhs(&predictor[3*i],fm[i],params,k2);

    double next_moment[3] = {
      old_moment[3*i] + 0.5*dt*(k1[3*i] + k2[0]),
      old_moment[3*i+1] + 0.5*dt*(k1[3*i+1] + k2[1]),
      old_moment[3*i+2] + 0.5*dt*(k1[3*i+2] + k2[2])
    };
    store_moment(i,next_moment);
  }

  comm->forward_comm();
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::final_integrate_pc_field_update_stochastic()
{
  // Stochastic predictor-corrector with the effective field recomputed at the
  // predictor (as the deterministic PC path does) and the per-step Langevin
  // noise frozen.  A frozen-field Heun collapses to explicit Euler for the
  // longitudinal channel and carries the same O(lambda*kappa*dt) variance bias;
  // recomputing the field at the predictor restores the proper second-order
  // (trapezoidal) behaviour.
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nall = atom->nlocal;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  std::vector<double> old_moment(3*nall,0.0);
  std::vector<double> predictor(3*nall,0.0);
  std::vector<double> k1(3*nall,0.0);
  std::vector<double> tnoise(3*nall,0.0);   // frozen transverse field noise
  std::vector<double> lnoise(3*nall,0.0);   // frozen longitudinal rhs noise

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;

    double direction[3] = {sp[i][0], sp[i][1], sp[i][2]};
    SpinLLG::normalize3(direction,direction);
    const double moment[3] = {
      sp[i][3]*direction[0], sp[i][3]*direction[1], sp[i][3]*direction[2]
    };
    const double gauss[6] = {gaussian(),gaussian(),gaussian(),
                             gaussian(),gaussian(),gaussian()};
    SpinLLB::noise_terms(moment,dt,params,thermal,gauss,&tnoise[3*i],&lnoise[3*i]);

    double slope[3];
    SpinLLB::rhs_with_noise(moment,fm[i],params,&tnoise[3*i],&lnoise[3*i],slope);
    double trial_moment[3] = {
      moment[0] + dt*slope[0], moment[1] + dt*slope[1], moment[2] + dt*slope[2]
    };
    for (int d = 0; d < 3; d++) {
      old_moment[3*i+d] = moment[d];
      k1[3*i+d] = slope[d];
      predictor[3*i+d] = trial_moment[d];
    }
    store_moment(i,trial_moment);
  }

  recompute_effective_fields();

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;

    double k2[3];
    SpinLLB::rhs_with_noise(&predictor[3*i],fm[i],params,&tnoise[3*i],&lnoise[3*i],k2);
    double next_moment[3] = {
      old_moment[3*i]   + 0.5*dt*(k1[3*i]   + k2[0]),
      old_moment[3*i+1] + 0.5*dt*(k1[3*i+1] + k2[1]),
      old_moment[3*i+2] + 0.5*dt*(k1[3*i+2] + k2[2])
    };
    store_moment(i,next_moment);
  }

  comm->forward_comm();
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::final_integrate()
{
  if (!field_checked) {
    field_checked = 1;
    if (pair_spin_flag || precession_spin_flag || post_spin_flag)
      verify_field_reconstruction();
  }

  if (scheme == SpinLLG::SIB && !(thermal.transverse_noise || thermal.longitudinal_noise) &&
      (pair_spin_flag || precession_spin_flag || post_spin_flag)) {
    final_integrate_sib_self_consistent();
    return;
  }
  if (scheme == SpinLLG::SIB && (thermal.transverse_noise || thermal.longitudinal_noise) &&
      (pair_spin_flag || precession_spin_flag || post_spin_flag)) {
    final_integrate_sib_self_consistent_stochastic();
    return;
  }
  if (scheme == SpinLLG::PREDICTOR_CORRECTOR &&
      !(thermal.transverse_noise || thermal.longitudinal_noise) &&
      (pair_spin_flag || precession_spin_flag || post_spin_flag)) {
    final_integrate_pc_field_update();
    return;
  }
  if (scheme == SpinLLG::PREDICTOR_CORRECTOR &&
      (thermal.transverse_noise || thermal.longitudinal_noise) &&
      (pair_spin_flag || precession_spin_flag || post_spin_flag)) {
    final_integrate_pc_field_update_stochastic();
    return;
  }

  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    if (!spin_active(i)) continue;

    double direction[3] = {sp[i][0], sp[i][1], sp[i][2]};
    SpinLLG::normalize3(direction,direction);
    const double moment[3] = {
      sp[i][3] * direction[0],
      sp[i][3] * direction[1],
      sp[i][3] * direction[2]
    };
    double next[3];

    if (thermal.transverse_noise || thermal.longitudinal_noise) {
      const double gauss[6] = {
        gaussian(),gaussian(),gaussian(),gaussian(),gaussian(),gaussian()
      };
      if (scheme == SpinLLG::SIB)
        SpinLLB::step_stochastic_sib(moment,fm[i],dt,params,thermal,gauss,
                                     max_iter,tolerance,next);
      else
        SpinLLB::step_stochastic_predictor_corrector(moment,fm[i],dt,params,
                                                     thermal,gauss,next);
    } else {
      if (scheme == SpinLLG::SIB)
        SpinLLB::step_sib(moment,fm[i],dt,params,max_iter,tolerance,next);
      else
        SpinLLB::step_predictor_corrector(moment,fm[i],dt,params,next);
    }

    store_moment(i,next);
  }
}

/* ---------------------------------------------------------------------- */

void FixLLBSpin::reset_dt()
{
  dt = update->dt;
}
