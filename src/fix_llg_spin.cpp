// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
------------------------------------------------------------------------- */

#include "fix_llg_spin.h"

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

/* ---------------------------------------------------------------------- */

FixLLGSpin::FixLLGSpin(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg),
  dt(0.0), alpha(0.0), temperature(0.0), seed(0), noise_flag(0), random(nullptr),
  max_iter(2), tolerance(1.0e-12),
  scheme(SpinLLG::SIB),
  npairspin(0), pair_spin_flag(0), spin_pairs(nullptr),
  nprecspin(0), precession_spin_flag(0), lockprecessionspin(nullptr),
  npostspin(0), postspinfixes(nullptr), field_checked(0)
{
  if (narg < 4) error->all(FLERR,"Illegal fix llg/spin command");
  if (!atom->sp_flag)
    error->all(FLERR,"Fix llg/spin requires atom style with spin attributes");

  if (strcmp(arg[3],"sib") == 0) scheme = SpinLLG::SIB;
  else if (strcmp(arg[3],"pc") == 0 || strcmp(arg[3],"predictor-corrector") == 0)
    scheme = SpinLLG::PREDICTOR_CORRECTOR;
  else error->all(FLERR,"Illegal fix llg/spin command");

  lattice_flag = 0;
  dynamic_group_allow = 1;
  time_integrate = 1;

  int iarg = 4;
  while (iarg < narg) {
    if (strcmp(arg[iarg],"alpha") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llg/spin command");
      alpha = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (alpha < 0.0) error->all(FLERR,"Illegal fix llg/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"noise") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llg/spin command");
      if (strcmp(arg[iarg+1],"yes") == 0 || strcmp(arg[iarg+1],"on") == 0)
        noise_flag = 1;
      else if (strcmp(arg[iarg+1],"no") == 0 || strcmp(arg[iarg+1],"off") == 0)
        noise_flag = 0;
      else
        error->all(FLERR,"Illegal fix llg/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"temp") == 0 || strcmp(arg[iarg],"temperature") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llg/spin command");
      temperature = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (temperature < 0.0) error->all(FLERR,"Illegal fix llg/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"seed") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llg/spin command");
      seed = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      if (seed <= 0) error->all(FLERR,"Illegal fix llg/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"maxiter") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llg/spin command");
      max_iter = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      if (max_iter <= 0) error->all(FLERR,"Illegal fix llg/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"tol") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llg/spin command");
      tolerance = utils::numeric(FLERR,arg[iarg+1],false,lmp);
      if (tolerance < 0.0) error->all(FLERR,"Illegal fix llg/spin command");
      iarg += 2;
    } else if (strcmp(arg[iarg],"lattice") == 0 || strcmp(arg[iarg],"lattice_flag") == 0) {
      if (iarg+2 > narg) error->all(FLERR,"Illegal fix llg/spin command");
      if (strcmp(arg[iarg+1],"moving") == 0 || strcmp(arg[iarg+1],"yes") == 0)
        lattice_flag = 1;
      else if (strcmp(arg[iarg+1],"frozen") == 0 || strcmp(arg[iarg+1],"no") == 0)
        lattice_flag = 0;
      else
        lattice_flag = utils::inumeric(FLERR,arg[iarg+1],false,lmp);
      iarg += 2;
    } else error->all(FLERR,"Illegal fix llg/spin command");
  }
}

/* ---------------------------------------------------------------------- */

FixLLGSpin::~FixLLGSpin()
{
  delete random;
  delete [] spin_pairs;
  delete [] lockprecessionspin;
  delete [] postspinfixes;
}

/* ---------------------------------------------------------------------- */

int FixLLGSpin::setmask()
{
  int mask = 0;
  mask |= FINAL_INTEGRATE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixLLGSpin::init()
{
  dt = update->dt;
  setup_spin_interactions();

  if (noise_flag) {
    if (seed <= 0) error->all(FLERR,"Fix llg/spin stochastic noise requires a seed");
    if (!random) random = new RanMars(lmp,seed + comm->me);
  }
}

/* ---------------------------------------------------------------------- */

void FixLLGSpin::setup_spin_interactions()
{
  delete [] spin_pairs;
  delete [] lockprecessionspin;
  spin_pairs = nullptr;
  lockprecessionspin = nullptr;
  npairspin = nprecspin = 0;
  pair_spin_flag = precession_spin_flag = 0;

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

  // every fix that contributes a field to fm and implements SpinFieldFix.  This
  // fix used to rebuild fm from pair + precession alone, silently discarding
  // every other field term inside its inner iterations.

  delete [] postspinfixes;
  postspinfixes = nullptr;
  npostspin = 0;
  for (int ifix = 0; ifix < modify->nfix; ifix++)
    if (dynamic_cast<SpinFieldFix *>(modify->fix[ifix])) npostspin++;

  if (npostspin > 0) {
    postspinfixes = new SpinFieldFix*[npostspin];
    int count = 0;
    for (int ifix = 0; ifix < modify->nfix; ifix++) {
      SpinFieldFix *sf = dynamic_cast<SpinFieldFix *>(modify->fix[ifix]);
      if (sf) postspinfixes[count++] = sf;
    }
    if (count != npostspin) error->all(FLERR,"Incorrect number of spin field fixes");
  }
}

/* ---------------------------------------------------------------------- */

int FixLLGSpin::spin_active(int i) const
{
  if (atom->is_spin && atom->is_spin[i] > 0.5) return 1;
  return atom->sp[i][3] > 0.0;
}

/* ---------------------------------------------------------------------- */

double FixLLGSpin::gaussian()
{
  const double u1 = std::max(random->uniform(),1.0e-12);
  const double u2 = random->uniform();
  return std::sqrt(-2.0*std::log(u1)) * std::cos(MY_2PI*u2);
}

/* ---------------------------------------------------------------------- */

void FixLLGSpin::sync_spin_vector(int i)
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

void FixLLGSpin::recompute_effective_fields()
{
  comm->forward_comm();

  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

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

void FixLLGSpin::verify_field_reconstruction()
{
  // see FixLLBSpin::verify_field_reconstruction() -- a field term that reaches
  // fm through post_force() but not through SpinFieldFix would be dropped by
  // every inner iteration of this fix, silently, for the whole run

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
               fmt::format("fix llg/spin cannot reproduce the effective field: "
                           "max |rebuilt - post_force| = {:.6g} against a field "
                           "scale of {:.6g}.  Some fix contributes to atom->fm "
                           "without implementing SpinFieldFix, so its term would "
                           "be silently dropped inside the integrator.",
                           all[0], all[1]));

  if (comm->me == 0)
    utils::logmesg(lmp,
                   "fix llg/spin: effective field reconstruction verified "
                   "(max deviation {:.3g}, field scale {:.3g})\n",
                   all[0], all[1]);
}

/* ---------------------------------------------------------------------- */

void FixLLGSpin::final_integrate_sib_self_consistent()
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nall = atom->nlocal;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  std::vector<double> old_spin(3*nall,0.0);
  std::vector<double> work_spin(3*nall,0.0);

  for (int i = 0; i < nlocal; i++) {
    double spin[3] = {sp[i][0], sp[i][1], sp[i][2]};
    SpinLLG::normalize3(spin,spin);
    for (int d = 0; d < 3; d++) {
      old_spin[3*i+d] = spin[d];
      work_spin[3*i+d] = spin[d];
      sp[i][d] = spin[d];
    }
    sync_spin_vector(i);
  }

  const int niter = std::max(max_iter,1);
  for (int iter = 0; iter < niter; iter++) {
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit) || !spin_active(i)) continue;

      double mid[3] = {
        old_spin[3*i] + work_spin[3*i],
        old_spin[3*i+1] + work_spin[3*i+1],
        old_spin[3*i+2] + work_spin[3*i+2]
      };
      SpinLLG::normalize3(mid,mid);
      for (int d = 0; d < 3; d++) sp[i][d] = mid[d];
      sync_spin_vector(i);
    }

    recompute_effective_fields();

    double diff = 0.0;
    for (int i = 0; i < nlocal; i++) {
      if (!(mask[i] & groupbit) || !spin_active(i)) continue;

      // Single-layer self-consistency: the field fm[i] was just recomputed at the
      // shared midpoint mid = normalize(old+work), which still lives in sp[i].  Do
      // ONE Cayley rotation of old about the precession vector omega(mid,fm); the
      // outer loop owns the fixed-point iteration so the field model and the
      // rotation share the same midpoint (no nested frozen-field iteration).
      // omega = (H - alpha*(H x mid)) / (1+alpha^2).
      const double *H = fm[i];
      const double mid[3] = {sp[i][0], sp[i][1], sp[i][2]};
      const double hxs[3] = {H[1]*mid[2]-H[2]*mid[1],
                             H[2]*mid[0]-H[0]*mid[2],
                             H[0]*mid[1]-H[1]*mid[0]};
      const double pref = 1.0/(1.0+alpha*alpha);
      const double omega[3] = {(H[0]-alpha*hxs[0])*pref,
                               (H[1]-alpha*hxs[1])*pref,
                               (H[2]-alpha*hxs[2])*pref};
      double next[3];
      SpinLLG::cayley_update(&old_spin[3*i],omega,dt,next);
      SpinLLG::normalize3(next,next);

      diff = std::max(diff,std::fabs(next[0]-work_spin[3*i]));
      diff = std::max(diff,std::fabs(next[1]-work_spin[3*i+1]));
      diff = std::max(diff,std::fabs(next[2]-work_spin[3*i+2]));

      for (int d = 0; d < 3; d++) {
        work_spin[3*i+d] = next[d];
      }
    }

    double diff_all = 0.0;
    MPI_Allreduce(&diff,&diff_all,1,MPI_DOUBLE,MPI_MAX,world);
    if (diff_all <= tolerance) break;
  }

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;
    for (int d = 0; d < 3; d++) sp[i][d] = work_spin[3*i+d];
    sync_spin_vector(i);
  }

  comm->forward_comm();
}

/* ---------------------------------------------------------------------- */

void FixLLGSpin::final_integrate_pc_field_update()
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nall = atom->nlocal;
  int nlocal = atom->nlocal;
  if (igroup == atom->firstgroup) nlocal = atom->nfirst;

  std::vector<double> old_spin(3*nall,0.0);
  std::vector<double> predictor(3*nall,0.0);
  std::vector<double> k1(3*nall,0.0);

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;

    double spin[3] = {sp[i][0], sp[i][1], sp[i][2]};
    SpinLLG::normalize3(spin,spin);
    for (int d = 0; d < 3; d++) old_spin[3*i+d] = spin[d];

    double slope[3];
    SpinLLG::rhs(spin,fm[i],alpha,slope);
    double trial[3] = {
      spin[0] + dt*slope[0],
      spin[1] + dt*slope[1],
      spin[2] + dt*slope[2]
    };
    SpinLLG::normalize3(trial,trial);

    for (int d = 0; d < 3; d++) {
      k1[3*i+d] = slope[d];
      predictor[3*i+d] = trial[d];
      sp[i][d] = trial[d];
    }
    sync_spin_vector(i);
  }

  recompute_effective_fields();

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit) || !spin_active(i)) continue;

    double k2[3];
    SpinLLG::rhs(&predictor[3*i],fm[i],alpha,k2);

    double next[3] = {
      old_spin[3*i] + 0.5*dt*(k1[3*i] + k2[0]),
      old_spin[3*i+1] + 0.5*dt*(k1[3*i+1] + k2[1]),
      old_spin[3*i+2] + 0.5*dt*(k1[3*i+2] + k2[2])
    };
    SpinLLG::normalize3(next,next);

    for (int d = 0; d < 3; d++) sp[i][d] = next[d];
    sync_spin_vector(i);
  }

  comm->forward_comm();
}

/* ---------------------------------------------------------------------- */

void FixLLGSpin::final_integrate()
{
  if (!field_checked) {
    field_checked = 1;
    if (pair_spin_flag || precession_spin_flag || npostspin)
      verify_field_reconstruction();
  }

  if (scheme == SpinLLG::SIB && !noise_flag &&
      (pair_spin_flag || precession_spin_flag)) {
    final_integrate_sib_self_consistent();
    return;
  }
  if (scheme == SpinLLG::PREDICTOR_CORRECTOR && !noise_flag &&
      (pair_spin_flag || precession_spin_flag)) {
    final_integrate_pc_field_update();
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

    double spin[3] = {sp[i][0], sp[i][1], sp[i][2]};
    double next[3];
    SpinLLG::normalize3(spin,spin);

    if (noise_flag) {
      SpinLLG::ThermalParams thermal;
      thermal.kT = force->boltz * temperature;
      // Match the SPIN-package langevin/spin framework: the deterministic
      // precession field fm = J/hbar * s uses unit spins (no moment), so the
      // FDT noise must use energy_scale = hbar (NOT hbar*mu).  Including the
      // moment sp[i][3] here breaks the fluctuation-dissipation balance and
      // yields an effective temperature T_eff = temp/mu.  See
      // reference_Fe_comparison/thermostat_diagnosis/DIAGNOSIS.md.
      thermal.energy_scale = (force->hplanck / MY_2PI);
      thermal.noise = 1;
      const double gauss[3] = {gaussian(),gaussian(),gaussian()};

      if (scheme == SpinLLG::SIB)
        SpinLLG::step_stochastic_sib(spin,fm[i],dt,alpha,thermal,gauss,
                                     max_iter,tolerance,next);
      else
        SpinLLG::step_stochastic_predictor_corrector(spin,fm[i],dt,alpha,
                                                     thermal,gauss,next);
    } else {
      if (scheme == SpinLLG::SIB)
        SpinLLG::step_sib(spin,fm[i],dt,alpha,max_iter,tolerance,next);
      else
        SpinLLG::step_predictor_corrector(spin,fm[i],dt,alpha,next);
    }

    sp[i][0] = next[0];
    sp[i][1] = next[1];
    sp[i][2] = next[2];
    sync_spin_vector(i);
  }
}

/* ---------------------------------------------------------------------- */

void FixLLGSpin::reset_dt()
{
  dt = update->dt;
}
