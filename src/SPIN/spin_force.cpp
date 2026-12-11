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

   The magnetic force on the spins at the configuration currently stored in
   the atom arrays, which the synchronous spin integrators need at the
   intermediate configurations of a timestep.  The force computation itself
   cannot be repeated there, since it would also apply the other fixes
   again.

   The magnetic force follows the convention of the inertial spin dynamics
   styles (fix nve/tspin),

       fm_i = |S_i|/hbar (-dE/dS_i) ,

   from which an equation of motion recovers the gradient as
   -dE/dS_i = hbar fm_i / |S_i|.  Its contributions are

     - the spin pair styles, spin by spin from
       PairSpin::compute_single_pair(), or, for pair styles without a
       per-spin entry point such as machine-learning potentials, by
       re-running the whole pair style (chosen automatically, see init_field()),
     - fix precession/spin, term by term,
     - the fixes with an energy of the spin magnitudes (SpinFieldFix, such
       as fix landau/spin), fm_i = |S_i| L_i s_i with the longitudinal drive
       L_i = (1/hbar)(-dE_i/d|S_i|), as their post_force() adds it.

   The energies of most spin pair styles and the anisotropy energies of fix
   precession/spin depend on the spin directions s only.  These styles give
   fm = (1/hbar)(-dE/ds) with s treated as a free vector, which has a
   component along s.  Since ds/dS = (1 - s s)/|S|, the full gradient of
   such an energy is this fm without its component along s; it is removed
   where the full gradient is needed.  Pair styles that provide the full
   gradient (PairSpin::has_full_spin_gradient()), the Zeeman term of fix
   precession/spin, and the fixes of the spin magnitudes are taken as they
   are.  A re-run pair style gives a single field for all its sub-styles: it
   is taken as a full gradient unless spin pair styles without the full
   gradient contribute to it, in which case check() verifies that nothing
   else does.

   magnetic_force() returns for a local atom:
     RAW           the sum of the pair styles and fix precession/spin as the
                   force computation builds it, in the same order, without
                   the fixes of the spin magnitudes.  Its component across
                   the spin is that of the full gradient, which is all that
                   the integrators of the spin directions use; a component
                   along the spin would only slow down the iterations of
                   integrator sib.  check() compares it, with the fixes of
                   the spin magnitudes added, with the force computation at
                   the first step of each run.
     FULL          the full gradient, for the integrators of the spin vectors
------------------------------------------------------------------------- */

#include "spin_force.h"

#include "atom.h"
#include "atom_vec.h"
#include "comm.h"
#include "error.h"
#include "fix.h"
#include "fix_precession_spin.h"
#include "fix_setforce_spin.h"
#include "force.h"
#include "modify.h"
#include "pair.h"
#include "pair_spin.h"
#include "spin_field_fix.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;

/* ---------------------------------------------------------------------- */

SpinForce::SpinForce(LAMMPS *lmp, Fix *fix) :
    Pointers(lmp), setforce_fix(nullptr), owner(fix), field_global(0), field_tol_loose(0),
    classified(0), global_full(0)
{
}

/* ----------------------------------------------------------------------
   find the spin pair styles and the fixes contributing to the magnetic
   force or acting on it
------------------------------------------------------------------------- */

void SpinForce::find_contributions()
{
  // every SPIN pair style, including all sub-styles of a hybrid pair style

  spin_pairs.clear();
  for (int k = 1; force->pair; k++) {
    auto *ipair = dynamic_cast<PairSpin *>(force->pair_match("^spin", 0, k));
    if (!ipair) break;
    if (std::find(spin_pairs.begin(), spin_pairs.end(), ipair) != spin_pairs.end()) break;
    spin_pairs.push_back(ipair);
  }

  precession_fixes.clear();
  for (const auto &ifix : modify->get_fix_by_style("^precession/spin$"))
    if (auto *pfix = dynamic_cast<FixPrecessionSpin *>(ifix)) precession_fixes.push_back(pfix);

  setforce_fix = nullptr;
  const auto setforce = modify->get_fix_by_style("^setforce/spin$");
  if (setforce.size() > 1)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} supports only one fix setforce/spin",
               owner->style);
  if (!setforce.empty()) setforce_fix = dynamic_cast<FixSetForceSpin *>(setforce.front());

  modulus_fixes.clear();
  for (const auto &ifix : modify->get_fix_list())
    if (auto *mfix = dynamic_cast<SpinFieldFix *>(ifix)) modulus_fixes.push_back(mfix);
}

/* ----------------------------------------------------------------------
   how the pair field is evaluated at intermediate configurations, chosen
   at the start of each run: spin by spin from the spin pair styles, or, if
   there are none but another pair style, such as a machine-learning model,
   by re-running the pair style as a whole.  check() revises the choice at
   the first step of the run (see there).
------------------------------------------------------------------------- */

void SpinForce::init_field()
{
  field_global = (force->pair && spin_pairs.empty()) ? 1 : 0;

  // a pair style without per-spin field, such as a machine-learning model
  // that may run on a GPU, need not reproduce its field to the last digit

  field_tol_loose = field_global;

  classified = global_full = 0;
  pair_full.clear();
}

/* ----------------------------------------------------------------------
   which contributions of the pair styles are full gradients, for the
   integrators that need FULL; after init_field()
------------------------------------------------------------------------- */

void SpinForce::classify()
{
  pair_full.clear();
  int nfull = 0;
  for (auto &ipair : spin_pairs) {
    pair_full.push_back(ipair->has_full_spin_gradient() ? 1 : 0);
    nfull += pair_full.back();
  }

  // the field of a re-run pair style is a full gradient if no spin pair
  // style without the full gradient contributes to it, and one of the spin
  // directions only if all spin pair styles contribute such fields

  global_full = 0;
  if (field_global) {
    if (nfull == (int) spin_pairs.size())
      global_full = 1;
    else if (nfull > 0)
      error->all(FLERR, Error::NOLASTLINE,
                 "Fix {} cannot separate the longitudinal force of spin pair styles with and "
                 "without the full spin gradient when the pair style is re-run as a whole",
                 owner->style);
  }
  classified = 1;
}

/* ----------------------------------------------------------------------
   1 if a contribution other than the Zeeman energy depends on the spin
   magnitudes, as needed to keep them finite; after classify().  A re-run
   pair style whose field is a full gradient, such as a machine-learning
   model, is taken to depend on them.
------------------------------------------------------------------------- */

int SpinForce::magnitude_energy() const
{
  if (!modulus_fixes.empty()) return 1;
  if (field_global) return global_full;
  for (const auto &full : pair_full)
    if (full) return 1;
  return 0;
}

/* ----------------------------------------------------------------------
   make the current spins (and positions) known to the ghost atoms, and
   re-run the pair style if its field is evaluated as a whole
------------------------------------------------------------------------- */

void SpinForce::refresh()
{
  comm->forward_comm();
  if (field_global) evaluate_pair();
}

/* ----------------------------------------------------------------------
   1 if the field of the last force computation can stand for a re-run of
   the pair style at the same configuration: the pair style is re-run as a
   whole, which is the costly case, and no fix overwrites the field
------------------------------------------------------------------------- */

int SpinForce::can_take_force_field() const
{
  return (field_global && !setforce_fix) ? 1 : 0;
}

/* ----------------------------------------------------------------------
   instead of re-running the pair style at the configuration of the last
   force computation, take its field from fm: fix precession/spin and the
   fixes of the spin magnitudes added their fields to that of the pair
   style in post_force(), and these are subtracted again, as check()
   rebuilds them.  Afterwards fm holds the field of the pair style alone, as
   after evaluate_pair(), up to rounding.  The caller makes sure that no
   atom has moved and no spin has changed since that force computation.
------------------------------------------------------------------------- */

void SpinForce::take_force_field()
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  const int nlocal = atom->nlocal;

  for (int i = 0; i < nlocal; i++) {
    double ffix[3];
    const double pref = fix_field(i, ffix);
    for (int d = 0; d < 3; d++) fm[i][d] -= ffix[d] + pref * sp[i][d];
  }
}

/* ----------------------------------------------------------------------
   field that fix precession/spin (ffix) and the fixes of the spin
   magnitudes (the returned prefactor of the spin direction) added to fm
   of local atom i in post_force()
------------------------------------------------------------------------- */

double SpinForce::fix_field(int i, double *ffix)
{
  double **sp = atom->sp;
  double spi[3] = {sp[i][0], sp[i][1], sp[i][2]};
  ffix[0] = ffix[1] = ffix[2] = 0.0;
  for (auto &ifix : precession_fixes) ifix->compute_single_precession(i, spi, ffix);
  double drive = 0.0;
  for (auto &ifix : modulus_fixes) drive += ifix->longitudinal_drive(i);
  return sp[i][3] * drive;
}

/* ----------------------------------------------------------------------
   part mode of the magnetic force on local atom i at the configuration of
   the last force computation, from fm as post_force() left it, without
   changing fm: for computes that run between timesteps
------------------------------------------------------------------------- */

void SpinForce::force_field(int i, double *fmi, int mode)
{
  if (!field_global) {
    magnetic_force(i, fmi, mode);
    return;
  }
  double **sp = atom->sp;
  double **fm = atom->fm;
  double ffix[3], pair[3];
  const double pref = fix_field(i, ffix);
  for (int d = 0; d < 3; d++) pair[d] = fm[i][d] - (ffix[d] + pref * sp[i][d]);
  magnetic_force(i, fmi, mode, pair);
}

/* ----------------------------------------------------------------------
   re-run the pair style at the current configuration, which must have been
   communicated to the ghost atoms; afterwards fm holds the field of the pair
   style alone.  The atom forces are restored, since other fixes may still
   use them during this step.
------------------------------------------------------------------------- */

void SpinForce::evaluate_pair()
{
  const int nlocal = atom->nlocal;
  const int nall = nlocal + atom->nghost;
  double **f = atom->f;

  fsave.resize(3 * (size_t) nlocal);
  for (int i = 0; i < nlocal; i++) {
    fsave[3 * i] = f[i][0];
    fsave[3 * i + 1] = f[i][1];
    fsave[3 * i + 2] = f[i][2];
  }

  const size_t nbytes = sizeof(double) * nall;
  if (nbytes) {
    memset(&f[0][0], 0, 3 * nbytes);
    if (atom->avec->forceclearflag) atom->avec->force_clear(0, nbytes);
  }

  force->pair->compute(0, 0);
  if (force->newton_pair) comm->reverse_comm();

  for (int i = 0; i < nlocal; i++) {
    f[i][0] = fsave[3 * i];
    f[i][1] = fsave[3 * i + 1];
    f[i][2] = fsave[3 * i + 2];
  }
}

/* ----------------------------------------------------------------------
   part mode of the magnetic force fm on local atom i at the current
   configuration, which must have been refreshed; FULL after classify().
   A re-run pair style contributes pair, or fm if pair is null.
------------------------------------------------------------------------- */

void SpinForce::magnetic_force(int i, double *fmi, int mode, const double *pair)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  double spi[3] = {sp[i][0], sp[i][1], sp[i][2]};
  const double smag = sp[i][3];

  if (mode == RAW) {
    fmi[0] = fmi[1] = fmi[2] = 0.0;
    if (field_global) {
      const double *fpair = pair ? pair : atom->fm[i];
      fmi[0] = fpair[0];
      fmi[1] = fpair[1];
      fmi[2] = fpair[2];
    } else {
      for (auto &ipair : spin_pairs) ipair->compute_single_pair(i, fmi);
    }
    for (auto &ifix : precession_fixes) ifix->compute_single_precession(i, spi, fmi);
    return;
  }

  // fdir collects the contributions whose energy depends on the spin
  // directions only, ffull the full gradients

  double fdir[3] = {0.0, 0.0, 0.0};
  double ffull[3] = {0.0, 0.0, 0.0};

  if (field_global) {
    double *target = global_full ? ffull : fdir;
    const double *fpair = pair ? pair : atom->fm[i];
    target[0] += fpair[0];
    target[1] += fpair[1];
    target[2] += fpair[2];
  } else {
    for (std::size_t k = 0; k < spin_pairs.size(); k++)
      spin_pairs[k]->compute_single_pair(i, pair_full[k] ? ffull : fdir);
  }

  for (auto &ifix : precession_fixes) {
    if (!(mask[i] & ifix->groupbit)) continue;
    if (ifix->zeeman_flag) ifix->compute_zeeman(i, ffull);
    if (ifix->stt_flag) ifix->compute_stt(spi, fdir);
    if (ifix->aniso_flag) ifix->compute_anisotropy(spi, fdir);
    if (ifix->cubic_flag) ifix->compute_cubic(spi, fdir);
    if (ifix->hexaniso_flag) ifix->compute_hexaniso(spi, fdir);
  }

  for (auto &ifix : modulus_fixes) {
    const double pref = smag * ifix->longitudinal_drive(i);
    ffull[0] += pref * spi[0];
    ffull[1] += pref * spi[1];
    ffull[2] += pref * spi[2];
  }

  const double fs = fdir[0] * spi[0] + fdir[1] * spi[1] + fdir[2] * spi[2];
  fmi[0] = fdir[0] - fs * spi[0] + ffull[0];
  fmi[1] = fdir[1] - fs * spi[1] + ffull[1];
  fmi[2] = fdir[2] - fs * spi[2] + ffull[2];
}

/* ----------------------------------------------------------------------
   rebuild the field of the atoms in groupbit at the configuration of the
   force computation (RAW, overwritten by fix setforce/spin where it
   applies) and compare it with atom->fm.  Unless parallel is set, only the
   components perpendicular to the spins are compared, the only ones that
   act on the spin directions; with parallel, the radial fields of the
   fixes of the spin magnitudes are added and all components compared.
   result holds the largest deviation, the field scale, and the spread of
   two re-runs of the pair style; a deviation above the tolerance stops the
   run.  A re-run pair style whose field classify() took as one of the spin
   directions only must contain nothing but the spin pair styles: their
   field, evaluated spin by spin, must be all of it.  The evaluation of the
   pair field chosen by init_field() may change here: a pair style without
   spin pair styles that adds no field is not re-run, and the pair style is
   re-run as a whole if its spin pair styles alone do not reproduce the
   field, as for a hybrid of a machine-learning model and spin pair styles.
------------------------------------------------------------------------- */

void SpinForce::check(int groupbit, int parallel, double *result)
{
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  const int nlocal = atom->nlocal;

  std::vector<double> fmpost(3 * (size_t) nlocal);
  for (int i = 0; i < nlocal; i++)
    for (int d = 0; d < 3; d++) fmpost[3 * i + d] = fm[i][d];

  // a pair style evaluated on a GPU may not reproduce its own field exactly:
  // run it twice and take the difference as the floor of the comparison

  // deviation, field scale, re-run spread, field outside the spin pair
  // styles, the scale of the re-run field, and its largest value anywhere

  double local[6] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
  if (field_global) {
    evaluate_pair();
    std::vector<double> fmfirst(3 * (size_t) nlocal);
    for (int i = 0; i < nlocal; i++)
      for (int d = 0; d < 3; d++) {
        fmfirst[3 * i + d] = fm[i][d];
        local[5] = std::max(local[5], fabs(fm[i][d]));
      }
    evaluate_pair();
    for (int i = 0; i < nlocal; i++)
      for (int d = 0; d < 3; d++)
        local[2] = std::max(local[2], fabs(fm[i][d] - fmfirst[3 * i + d]));

    if (classified && !global_full) {
      for (int i = 0; i < nlocal; i++) {
        if (!(mask[i] & groupbit)) continue;
        double fpair[3] = {0.0, 0.0, 0.0};
        for (auto &ipair : spin_pairs) ipair->compute_single_pair(i, fpair);
        for (int d = 0; d < 3; d++) {
          local[3] = std::max(local[3], fabs(fm[i][d] - fpair[d]));
          local[4] = std::max(local[4], fabs(fm[i][d]));
        }
      }
    }
  }

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    double fmi[3], diff[3], post[3];
    magnetic_force(i, fmi, RAW);
    if (setforce_fix) setforce_fix->single_setforce_spin(i, fmi);
    if (parallel) {
      double drive = 0.0;
      for (auto &ifix : modulus_fixes) drive += ifix->longitudinal_drive(i);
      const double pref = sp[i][3] * drive;
      for (int d = 0; d < 3; d++) fmi[d] += pref * sp[i][d];
    }
    for (int d = 0; d < 3; d++) {
      post[d] = fmpost[3 * i + d];
      diff[d] = fmi[d] - post[d];
    }
    if (!parallel) {
      const double ddot = diff[0] * sp[i][0] + diff[1] * sp[i][1] + diff[2] * sp[i][2];
      const double pdot = post[0] * sp[i][0] + post[1] * sp[i][1] + post[2] * sp[i][2];
      for (int d = 0; d < 3; d++) {
        diff[d] -= ddot * sp[i][d];
        post[d] -= pdot * sp[i][d];
      }
    }
    for (int d = 0; d < 3; d++) {
      local[0] = std::max(local[0], fabs(diff[d]));
      local[1] = std::max(local[1], fabs(post[d]));
    }
  }

  for (int i = 0; i < nlocal; i++)
    for (int d = 0; d < 3; d++) fm[i][d] = fmpost[3 * i + d];

  double all[6];
  MPI_Allreduce(local, all, 6, MPI_DOUBLE, MPI_MAX, world);
  result[0] = all[0];
  result[1] = all[1];
  result[2] = all[2];

  // a pair style without spin pair styles that adds nothing to the magnetic
  // force, such as a potential of the lattice alone, need not be re-run

  if (field_global && spin_pairs.empty() && (all[5] == 0.0)) {
    field_global = field_tol_loose = 0;
    if (classified) classify();
  }

  double tol = std::max(1.0e-8 * result[1], 10.0 * result[2]);
  if (field_tol_loose) tol = std::max(tol, 1.0e-4 * result[1]);

  // a pair style besides the spin pair styles may contribute to the field:
  // re-run the pair style as a whole from now on and check again

  if ((result[0] > tol) && !field_global && !spin_pairs.empty()) {
    field_global = 1;
    if (classified) classify();
    if (comm->me == 0)
      utils::logmesg(lmp,
                     "Fix {}: the field of the spin pair styles alone differs from the force "
                     "computation; the pair style is re-run as a whole for the field\n",
                     owner->style);
    check(groupbit, parallel, result);
    return;
  }

  if (result[0] > tol)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix {} cannot rebuild the magnetic field of the force computation: largest "
               "deviation {:.6g} for a field scale of {:.6g} (tolerance {:.3g}).  A pair style, "
               "fix, or long-range solver contributes to the magnetic force in a way this "
               "integrator cannot re-evaluate",
               owner->style, result[0], result[1], tol);

  const double tol_pair = std::max(1.0e-8 * all[4], 10.0 * result[2]);
  if (all[3] > tol_pair)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix {}: a pair style other than the spin pair styles adds to the "
               "magnetic force (largest difference {:.6g} for a field scale of {:.6g}), which "
               "cannot be combined with spin pair styles whose energies depend on the spin "
               "directions only",
               owner->style, all[3], all[4]);
}
