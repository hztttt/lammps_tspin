// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   On-site lattice-spin coupling fix:
       E = c * sum_i (r_i - r0_i) . (s_i - s0_i)
   force on position : f_i  -= c * (s_i - s0_i)
   force on spin     : fm_i -= c * (r_i - r0_i)
   c may be any sign (no positivity requirement).
   Modeled on fix_spring_self (position ref) + fix_spin_spring_self (spin ref).
------------------------------------------------------------------------- */

#include "fix_couple_spin_lattice.h"

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "memory.h"
#include "respa.h"
#include "update.h"

#include <cstring>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixCoupleSpinLattice::FixCoupleSpinLattice(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg),
  xoriginal(nullptr), soriginal(nullptr)
{
  if (narg != 4)
    error->all(FLERR,"Illegal fix couple/spin/lattice command");

  restart_peratom = 1;
  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  virial_global_flag = 1;
  thermo_virial = 1;        // on by default, as fix magvol / eos/volume do here   // E = c dr . ds depends on positions
  respa_level_support = 1;

  c = utils::numeric(FLERR,arg[3],false,lmp);   // any sign allowed

  // allocate per-atom reference arrays, register with Atom
  xoriginal = nullptr;
  soriginal = nullptr;
  FixCoupleSpinLattice::grow_arrays(atom->nmax);
  atom->add_callback(Atom::GROW);
  atom->add_callback(Atom::RESTART);

  double **x = atom->x;
  double **sp = atom->sp;
  int *mask = atom->mask;
  imageint *image = atom->image;
  int nlocal = atom->nlocal;

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      domain->unmap(x[i],image[i],xoriginal[i]);
      if (sp) {
        soriginal[i][0] = sp[i][0] * sp[i][3];
        soriginal[i][1] = sp[i][1] * sp[i][3];
        soriginal[i][2] = sp[i][2] * sp[i][3];
      } else {
        soriginal[i][0] = soriginal[i][1] = soriginal[i][2] = 0.0;
      }
    } else {
      xoriginal[i][0] = xoriginal[i][1] = xoriginal[i][2] = 0.0;
      soriginal[i][0] = soriginal[i][1] = soriginal[i][2] = 0.0;
    }
  }

  ecouple = 0.0;
}

/* ---------------------------------------------------------------------- */

FixCoupleSpinLattice::~FixCoupleSpinLattice()
{
  atom->delete_callback(id,Atom::GROW);
  atom->delete_callback(id,Atom::RESTART);
  memory->destroy(xoriginal);
  memory->destroy(soriginal);
}

/* ---------------------------------------------------------------------- */

int FixCoupleSpinLattice::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>( update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::setup(int vflag)
{
  if (utils::strmatch(update->integrate_style,"^verlet"))
    post_force(vflag);
  else {
    (dynamic_cast<Respa *>( update->integrate))->copy_flevel_f(ilevel_respa);
    post_force_respa(vflag,ilevel_respa,0);
    (dynamic_cast<Respa *>( update->integrate))->copy_f_flevel(ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::post_force(int vflag)
{
  double **x = atom->x;
  double **f = atom->f;
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  imageint *image = atom->image;
  int nlocal = atom->nlocal;

  double unwrap[3];
  double dxp[3], ds[3];

  v_init(vflag);
  ecouple = 0.0;

  if (!sp || !fm) return;

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      domain->unmap(x[i],image[i],unwrap);
      dxp[0] = unwrap[0] - xoriginal[i][0];
      dxp[1] = unwrap[1] - xoriginal[i][1];
      dxp[2] = unwrap[2] - xoriginal[i][2];
      ds[0] = sp[i][0]*sp[i][3] - soriginal[i][0];
      ds[1] = sp[i][1]*sp[i][3] - soriginal[i][1];
      ds[2] = sp[i][2]*sp[i][3] - soriginal[i][2];

      // E = c * (dxp . ds)
      ecouple += c * (dxp[0]*ds[0] + dxp[1]*ds[1] + dxp[2]*ds[2]);

      // force on position: f -= dE/dr = c * ds
      const double fx = -c*ds[0], fy = -c*ds[1], fz = -c*ds[2];
      f[i][0] += fx;
      f[i][1] += fy;
      f[i][2] += fz;
      // internal virial, same convention as fix spring/self
      if (vflag) {
        virial[0] += dxp[0]*fx;
        virial[1] += dxp[1]*fy;
        virial[2] += dxp[2]*fz;
        virial[3] += dxp[0]*fy;
        virial[4] += dxp[0]*fz;
        virial[5] += dxp[1]*fz;
      }

      // force on spin: fm -= dE/ds = c * dxp
      double fmi[3] = {0.0, 0.0, 0.0};
      compute_single_spin_field(i,fmi);
      fm[i][0] += fmi[0];
      fm[i][1] += fmi[1];
      fm[i][2] += fmi[2];
    }
  }
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::compute_single_spin_field(int i, double *fmi)
{
  // fm only -- the position force and the virial belong to post_force()
  if (!(atom->mask[i] & groupbit)) return;

  double unwrap[3];
  domain->unmap(atom->x[i],atom->image[i],unwrap);
  fmi[0] -= c * (unwrap[0] - xoriginal[i][0]);
  fmi[1] -= c * (unwrap[1] - xoriginal[i][1]);
  fmi[2] -= c * (unwrap[2] - xoriginal[i][2]);
}

/* ---------------------------------------------------------------------- */

double FixCoupleSpinLattice::compute_scalar()
{
  double all;
  MPI_Allreduce(&ecouple,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}

/* ---------------------------------------------------------------------- */

double FixCoupleSpinLattice::memory_usage()
{
  double bytes = (double)atom->nmax*6 * sizeof(double);
  return bytes;
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::grow_arrays(int nmax)
{
  memory->grow(xoriginal,nmax,3,"couple/spin/lattice:xoriginal");
  memory->grow(soriginal,nmax,3,"couple/spin/lattice:soriginal");
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::copy_arrays(int i, int j, int /*delflag*/)
{
  xoriginal[j][0] = xoriginal[i][0];
  xoriginal[j][1] = xoriginal[i][1];
  xoriginal[j][2] = xoriginal[i][2];
  soriginal[j][0] = soriginal[i][0];
  soriginal[j][1] = soriginal[i][1];
  soriginal[j][2] = soriginal[i][2];
}

/* ---------------------------------------------------------------------- */

int FixCoupleSpinLattice::pack_exchange(int i, double *buf)
{
  buf[0] = xoriginal[i][0];
  buf[1] = xoriginal[i][1];
  buf[2] = xoriginal[i][2];
  buf[3] = soriginal[i][0];
  buf[4] = soriginal[i][1];
  buf[5] = soriginal[i][2];
  return 6;
}

/* ---------------------------------------------------------------------- */

int FixCoupleSpinLattice::unpack_exchange(int nlocal, double *buf)
{
  xoriginal[nlocal][0] = buf[0];
  xoriginal[nlocal][1] = buf[1];
  xoriginal[nlocal][2] = buf[2];
  soriginal[nlocal][0] = buf[3];
  soriginal[nlocal][1] = buf[4];
  soriginal[nlocal][2] = buf[5];
  return 6;
}

/* ---------------------------------------------------------------------- */

int FixCoupleSpinLattice::pack_restart(int i, double *buf)
{
  // buf[0] = count (this way because other fixes unpack it)
  buf[0] = 7;
  buf[1] = xoriginal[i][0];
  buf[2] = xoriginal[i][1];
  buf[3] = xoriginal[i][2];
  buf[4] = soriginal[i][0];
  buf[5] = soriginal[i][1];
  buf[6] = soriginal[i][2];
  return 7;
}

/* ---------------------------------------------------------------------- */

void FixCoupleSpinLattice::unpack_restart(int nlocal, int nth)
{
  double **extra = atom->extra;
  int m = 0;
  for (int i = 0; i < nth; i++) m += static_cast<int> (extra[nlocal][m]);
  m++;
  xoriginal[nlocal][0] = extra[nlocal][m++];
  xoriginal[nlocal][1] = extra[nlocal][m++];
  xoriginal[nlocal][2] = extra[nlocal][m++];
  soriginal[nlocal][0] = extra[nlocal][m++];
  soriginal[nlocal][1] = extra[nlocal][m++];
  soriginal[nlocal][2] = extra[nlocal][m++];
}

/* ---------------------------------------------------------------------- */

int FixCoupleSpinLattice::maxsize_restart()
{
  return 7;
}

/* ---------------------------------------------------------------------- */

int FixCoupleSpinLattice::size_restart(int /*nlocal*/)
{
  return 7;
}
