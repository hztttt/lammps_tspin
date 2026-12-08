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

   The magnetic interactions seen by the spin integrators and by fix
   mc/spin, at the configuration currently stored in the atom arrays.

   Precession field: the magnetic force fm = |S|/hbar (-dE/dS) of the spin
   pair styles and of fix precession/spin.  It is obtained either spin by
   spin, from PairSpin::compute_single_pair() and the single-spin functions
   of fix precession/spin, or by re-running the whole pair style, for pair
   styles that have no per-spin entry point such as machine-learning
   potentials (keyword field global of the integrators).  Fix setforce/spin
   acts on the precession vector, which the integrators handle themselves.

   Longitudinal drive: L = (1/hbar)(-dE/d|S|) at fixed spin direction, for
   integrators that move the spin magnitudes.  It is collected from the
   contributions whose energy depends on the magnitudes: spin pair styles
   that provide the derivative with respect to the full spin vector
   (fm.s/|S| of their field), a pair style re-run as a whole (whose fm is
   that full derivative), the Zeeman term of fix precession/spin, and the
   fixes implementing SpinFieldFix such as fix landau/spin.  The energies of
   the other spin pair styles depend on the directions only.

   At the first step of each run an integrator rebuilds the field the same
   way at the current configuration and compares it with the one of the
   force computation (check_field()), so that a contribution it cannot
   re-evaluate stops the run instead of being dropped silently.
------------------------------------------------------------------------- */

#include "spin_hamiltonian.h"

#include "atom.h"
#include "atom_vec.h"
#include "comm.h"
#include "error.h"
#include "fix.h"
#include "fix_precession_spin.h"
#include "fix_setforce_spin.h"
#include "force.h"
#include "math_const.h"
#include "modify.h"
#include "pair.h"
#include "pair_spin.h"
#include "spin_field_fix.h"

#include <algorithm>
#include <cmath>
#include <cstring>

using namespace LAMMPS_NS;
using MathConst::MY_2PI;

/* ---------------------------------------------------------------------- */

SpinHamiltonian::SpinHamiltonian(LAMMPS *lmp, Fix *fix) :
    Pointers(lmp), setforce_fix(nullptr), field_global(0), field_tol_loose(0), owner(fix),
    hbar(0.0), pair_long(PAIR_NONE)
{
}

/* ----------------------------------------------------------------------
   find the spin pair styles and the fixes contributing to the magnetic
   energy or acting on the spins
------------------------------------------------------------------------- */

void SpinHamiltonian::find_contributions()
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
   how the pair field is evaluated at intermediate configurations, for the
   choice field_mode of keyword field
------------------------------------------------------------------------- */

void SpinHamiltonian::init_field(int field_mode)
{
  hbar = force->hplanck / MY_2PI;

  if ((field_mode == FIELD_GLOBAL) && !force->pair)
    error->all(FLERR, Error::NOLASTLINE, "Fix {} field global requires a pair style",
               owner->style);
  field_global = (field_mode == FIELD_GLOBAL) ? 1 : 0;

  // a pair style without per-spin field, such as a machine-learning model
  // that may run on a GPU, need not reproduce its field to the last digit

  field_tol_loose = (field_global && spin_pairs.empty()) ? 1 : 0;

  pair_long = PAIR_NONE;
  full_pairs.clear();
}

/* ----------------------------------------------------------------------
   how the pair styles contribute to the longitudinal drive, for the
   integrators that move the spin magnitudes; after init_field()
------------------------------------------------------------------------- */

void SpinHamiltonian::init_longitudinal()
{
  // the longitudinal drive of the pair styles: spin pair styles whose
  // energy depends on the directions only contribute nothing

  full_pairs.clear();
  for (auto &ipair : spin_pairs)
    if (ipair->has_full_spin_gradient()) full_pairs.push_back(ipair);

  if (field_global) {
    if (spin_pairs.empty() || (full_pairs.size() == spin_pairs.size()))
      pair_long = PAIR_GLOBAL;
    else if (full_pairs.empty())
      pair_long = PAIR_NONE;
    else
      error->all(FLERR, Error::NOLASTLINE,
                 "Fix {} field global cannot separate the longitudinal force of spin pair "
                 "styles with and without the full spin gradient; use field perspin",
                 owner->style);
  } else {
    pair_long = full_pairs.empty() ? PAIR_NONE : PAIR_PERSPIN;
  }
}

/* ----------------------------------------------------------------------
   make the current spins (and positions) known to the ghost atoms, and
   re-run the pair style if its field is evaluated as a whole
------------------------------------------------------------------------- */

void SpinHamiltonian::refresh()
{
  comm->forward_comm();
  if (field_global) evaluate_pair();
}

/* ----------------------------------------------------------------------
   make the current spin magnitudes known to the ghost atoms, and re-run the
   pair style if its longitudinal drive is needed
------------------------------------------------------------------------- */

void SpinHamiltonian::refresh_longitudinal()
{
  comm->forward_comm();
  if (pair_long == PAIR_GLOBAL) evaluate_pair();
}

/* ----------------------------------------------------------------------
   re-run the pair style at the current configuration, which must have been
   communicated to the ghost atoms; afterwards fm holds the field of the pair
   style alone.  The atom forces are restored, since other fixes may still
   use them during this step.
------------------------------------------------------------------------- */

void SpinHamiltonian::evaluate_pair()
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
   precession field on local atom i at the current spins: the field of the
   pair styles and fix precession/spin.  Fix setforce/spin acts on the
   precession vector instead.  Fixes acting on the spin magnitudes only add
   radial fields, which do not move the spin directions and are not
   included.
------------------------------------------------------------------------- */

void SpinHamiltonian::precession_field(int i, double *fmi)
{
  double **sp = atom->sp;

  fmi[0] = fmi[1] = fmi[2] = 0.0;

  if (field_global) {
    double **fm = atom->fm;
    fmi[0] = fm[i][0];
    fmi[1] = fm[i][1];
    fmi[2] = fm[i][2];
  } else {
    for (auto &ipair : spin_pairs) ipair->compute_single_pair(i, fmi);
  }

  double spi[3] = {sp[i][0], sp[i][1], sp[i][2]};
  for (auto &ifix : precession_fixes) ifix->compute_single_precession(i, spi, fmi);
}

/* ----------------------------------------------------------------------
   longitudinal drive L = (1/hbar)(-dE/d|S|) of local atom i at the
   current spins
------------------------------------------------------------------------- */

double SpinHamiltonian::longitudinal_drive(int i)
{
  double **sp = atom->sp;
  int *mask = atom->mask;
  const double smag = sp[i][3];
  if (smag <= 0.0) return 0.0;

  double drive = 0.0;

  // pair styles: the radial component of a field that is the full gradient,
  // fm = |S|/hbar (-dE/dS), is |S| L

  if (pair_long == PAIR_GLOBAL) {
    double **fm = atom->fm;
    drive += (fm[i][0] * sp[i][0] + fm[i][1] * sp[i][1] + fm[i][2] * sp[i][2]) / smag;
  } else if (pair_long == PAIR_PERSPIN) {
    for (auto &ipair : full_pairs) {
      double fmi[3] = {0.0, 0.0, 0.0};
      ipair->compute_single_pair(i, fmi);
      drive += (fmi[0] * sp[i][0] + fmi[1] * sp[i][1] + fmi[2] * sp[i][2]) / smag;
    }
  }

  // Zeeman energy of fix precession/spin, -hbar |S| (h.s); its anisotropy
  // energies depend on the spin direction only

  for (auto &ifix : precession_fixes) {
    if (!ifix->zeeman_flag || !(mask[i] & ifix->groupbit)) continue;
    double zee[3] = {0.0, 0.0, 0.0};
    ifix->compute_zeeman(i, zee);
    drive += (zee[0] * sp[i][0] + zee[1] * sp[i][1] + zee[2] * sp[i][2]) / smag;
  }

  for (auto &ifix : modulus_fixes) drive += ifix->longitudinal_drive(i);

  return drive;
}

/* ----------------------------------------------------------------------
   H = -dE/dS of local atom i at the current spins, which must have been
   refreshed: the precession field without its radial part, scaled by
   hbar/|S|, and the longitudinal drive, scaled by hbar
------------------------------------------------------------------------- */

void SpinHamiltonian::gradient(int i, double *hvec)
{
  double **sp = atom->sp;
  const double smag = sp[i][3];
  const double *s = sp[i];

  double fmi[3];
  precession_field(i, fmi);
  const double fs = fmi[0] * s[0] + fmi[1] * s[1] + fmi[2] * s[2];
  const double perp = hbar / smag;
  const double par = hbar * longitudinal_drive(i);
  for (int d = 0; d < 3; d++) hvec[d] = perp * (fmi[d] - fs * s[d]) + par * s[d];
}

/* ----------------------------------------------------------------------
   field of local atom i as the force computation builds it, for the check:
   the precession field, overwritten by fix setforce/spin where it applies,
   and with radial, the radial fields of the fixes acting on the spin
   magnitudes, fm = |S| L s
------------------------------------------------------------------------- */

void SpinHamiltonian::rebuild_field(int i, double *fmi, int radial)
{
  precession_field(i, fmi);
  if (setforce_fix) setforce_fix->single_setforce_spin(i, fmi);

  if (radial) {
    double **sp = atom->sp;
    double drive = 0.0;
    for (auto &ifix : modulus_fixes) drive += ifix->longitudinal_drive(i);
    const double pref = sp[i][3] * drive;
    fmi[0] += pref * sp[i][0];
    fmi[1] += pref * sp[i][1];
    fmi[2] += pref * sp[i][2];
  }
}

/* ----------------------------------------------------------------------
   rebuild the field of the atoms in groupbit at the configuration of the
   force computation and compare it with atom->fm.  Unless parallel is set,
   only the components perpendicular to the spins are compared, the only
   ones that act on the spin directions; radial adds the radial fields of
   the fixes acting on the spin magnitudes.  check holds the largest
   deviation, the field scale, and the spread of two re-runs of the pair
   style; a deviation above the tolerance stops the run.
------------------------------------------------------------------------- */

void SpinHamiltonian::check_field(int groupbit, int parallel, int radial, double *check)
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

  double local[3] = {0.0, 0.0, 0.0};    // deviation, field scale, re-run spread
  if (field_global) {
    evaluate_pair();
    std::vector<double> fmfirst(3 * (size_t) nlocal);
    for (int i = 0; i < nlocal; i++)
      for (int d = 0; d < 3; d++) fmfirst[3 * i + d] = fm[i][d];
    evaluate_pair();
    for (int i = 0; i < nlocal; i++)
      for (int d = 0; d < 3; d++)
        local[2] = std::max(local[2], fabs(fm[i][d] - fmfirst[3 * i + d]));
  }

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;
    double fmi[3], diff[3], post[3];
    rebuild_field(i, fmi, radial);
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

  MPI_Allreduce(local, check, 3, MPI_DOUBLE, MPI_MAX, world);

  double tol = std::max(1.0e-8 * check[1], 10.0 * check[2]);
  if (field_tol_loose) tol = std::max(tol, 1.0e-4 * check[1]);

  if (check[0] > tol)
    error->all(FLERR, Error::NOLASTLINE,
               "Fix {} cannot rebuild the magnetic field of the force computation: largest "
               "deviation {:.6g} for a field scale of {:.6g} (tolerance {:.3g}).  A pair style, "
               "fix, or long-range solver contributes to the magnetic force in a way this "
               "integrator cannot re-evaluate{}",
               owner->style, check[0], check[1], tol,
               field_global ? "" : "; for a pair style without a per-spin field use field global");
}

/* ----------------------------------------------------------------------
   energy of spin i alone for the spin s (direction and magnitude): fix
   precession/spin and the fixes acting on the spin magnitude
------------------------------------------------------------------------- */

double SpinHamiltonian::single_site_energy(int i, const double *s)
{
  double spit[4] = {s[0], s[1], s[2], s[3]};
  double energy = 0.0;
  int *mask = atom->mask;

  for (auto &ifix : precession_fixes) {
    if (!(mask[i] & ifix->groupbit)) continue;
    if (ifix->zeeman_flag) energy -= ifix->compute_zeeman_energy(spit);
    if (ifix->aniso_flag) energy -= ifix->compute_anisotropy_energy(spit);
    if (ifix->cubic_flag) energy -= ifix->compute_cubic_energy(spit);
    if (ifix->hexaniso_flag) energy -= ifix->compute_hexaniso_energy(spit);
  }
  for (auto &ifix : modulus_fixes) energy += ifix->modulus_energy(i, spit[3]);

  return energy;
}
