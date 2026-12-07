// clang-format off
/* ----------------------------------------------------------------------
   LAMMPS - Large-scale Atomic/Molecular Massively Parallel Simulator
   https://www.lammps.org/, Sandia National Laboratories

   This software is distributed under the GNU General Public License.
------------------------------------------------------------------------- */

/* ----------------------------------------------------------------------
   Magnetovolume on-site coupling:

       E = c * sum_i |r_i - r0_i|^2 * |S_i|^2

   i.e. the local vibrational stiffness depends on the moment magnitude
   (spin-dependent force constants).  This form is chosen so that
   (r = r0, |S| = S0) is a stationary point of the full target, i.e. the
   decomposition corner coincides with equi_conf -- the configuration dpti
   freezes in the constrained (lattice_only / spin_only) modes.

   force on position : f_i  -= 2 c |S_i|^2 (r_i - r0_i)
   force on spin     : fm_i -= 2 c |r_i - r0_i|^2 S_i
   c may be any sign.  Modeled on fix_couple_spin_lattice.

   fix ID group-ID magvol/couple c
------------------------------------------------------------------------- */

#include "fix_magvol_couple.h"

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

FixMagvolCouple::FixMagvolCouple(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg),
  xoriginal(nullptr)
{
  if (narg != 4)
    error->all(FLERR,"Illegal fix magvol/couple command");

  restart_peratom = 1;
  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;
  virial_global_flag = 1;
  thermo_virial = 1;        // on by default, as fix magvol / eos/volume do here   // E = c|dr|^2|S|^2 depends on positions
  respa_level_support = 1;

  c = utils::numeric(FLERR,arg[3],false,lmp);   // any sign allowed

  xoriginal = nullptr;
  FixMagvolCouple::grow_arrays(atom->nmax);
  atom->add_callback(Atom::GROW);
  atom->add_callback(Atom::RESTART);

  double **x = atom->x;
  int *mask = atom->mask;
  imageint *image = atom->image;
  int nlocal = atom->nlocal;

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) domain->unmap(x[i],image[i],xoriginal[i]);
    else xoriginal[i][0] = xoriginal[i][1] = xoriginal[i][2] = 0.0;
  }

  ecouple = 0.0;
}

/* ---------------------------------------------------------------------- */

FixMagvolCouple::~FixMagvolCouple()
{
  atom->delete_callback(id,Atom::GROW);
  atom->delete_callback(id,Atom::RESTART);
  memory->destroy(xoriginal);
}

/* ---------------------------------------------------------------------- */

int FixMagvolCouple::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  mask |= POST_FORCE_RESPA;
  mask |= MIN_POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::init()
{
  if (utils::strmatch(update->integrate_style,"^respa")) {
    ilevel_respa = (dynamic_cast<Respa *>( update->integrate))->nlevels-1;
    if (respa_level >= 0) ilevel_respa = MIN(respa_level,ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::setup(int vflag)
{
  if (utils::strmatch(update->integrate_style,"^verlet"))
    post_force(vflag);
  else {
    (dynamic_cast<Respa *>(update->integrate))->copy_flevel_f(ilevel_respa);
    post_force_respa(vflag,ilevel_respa,0);
    (dynamic_cast<Respa *>(update->integrate))->copy_f_flevel(ilevel_respa);
  }
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::min_setup(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::post_force(int vflag)
{
  double **x = atom->x;
  double **f = atom->f;
  double **sp = atom->sp;
  double **fm = atom->fm;
  int *mask = atom->mask;
  imageint *image = atom->image;
  int nlocal = atom->nlocal;

  double unwrap[3];

  v_init(vflag);
  ecouple = 0.0;
  if (!sp || !fm) return;

  for (int i = 0; i < nlocal; i++) {
    if (!(mask[i] & groupbit)) continue;

    domain->unmap(x[i],image[i],unwrap);
    const double dx = unwrap[0] - xoriginal[i][0];
    const double dy = unwrap[1] - xoriginal[i][1];
    const double dz = unwrap[2] - xoriginal[i][2];
    const double dr2 = dx*dx + dy*dy + dz*dz;

    const double sx = sp[i][0] * sp[i][3];
    const double sy = sp[i][1] * sp[i][3];
    const double sz = sp[i][2] * sp[i][3];
    const double s2 = sx*sx + sy*sy + sz*sz;

    // E = c |dr|^2 |S|^2
    ecouple += c * dr2 * s2;

    // force on position: f -= dE/dr = 2 c |S|^2 dr
    const double pf = -2.0 * c * s2;
    const double fx = pf * dx, fy = pf * dy, fz = pf * dz;
    f[i][0] += fx;
    f[i][1] += fy;
    f[i][2] += fz;
    // internal virial, same convention as fix spring/self
    if (vflag) {
      virial[0] += dx*fx;
      virial[1] += dy*fy;
      virial[2] += dz*fz;
      virial[3] += dx*fy;
      virial[4] += dx*fz;
      virial[5] += dy*fz;
    }

    // force on spin: fm -= dE/dS = 2 c |dr|^2 S
    double fmi[3] = {0.0, 0.0, 0.0};
    compute_single_spin_field(i,fmi);
    fm[i][0] += fmi[0];
    fm[i][1] += fmi[1];
    fm[i][2] += fmi[2];
  }
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::post_force_respa(int vflag, int ilevel, int /*iloop*/)
{
  if (ilevel == ilevel_respa) post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::min_post_force(int vflag)
{
  post_force(vflag);
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::compute_single_spin_field(int i, double *fmi)
{
  // fm only -- the position force and the virial belong to post_force(), which
  // must run exactly once per step
  if (!(atom->mask[i] & groupbit)) return;

  double unwrap[3];
  domain->unmap(atom->x[i],atom->image[i],unwrap);
  const double dx = unwrap[0] - xoriginal[i][0];
  const double dy = unwrap[1] - xoriginal[i][1];
  const double dz = unwrap[2] - xoriginal[i][2];
  const double dr2 = dx*dx + dy*dy + dz*dz;

  double **sp = atom->sp;
  const double pref = -2.0 * c * dr2;
  fmi[0] += pref * sp[i][0] * sp[i][3];
  fmi[1] += pref * sp[i][1] * sp[i][3];
  fmi[2] += pref * sp[i][2] * sp[i][3];
}

/* ---------------------------------------------------------------------- */

double FixMagvolCouple::compute_scalar()
{
  double all;
  MPI_Allreduce(&ecouple,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}

/* ---------------------------------------------------------------------- */

double FixMagvolCouple::memory_usage()
{
  return (double)atom->nmax*3 * sizeof(double);
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::grow_arrays(int nmax)
{
  memory->grow(xoriginal,nmax,3,"magvol/couple:xoriginal");
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::copy_arrays(int i, int j, int /*delflag*/)
{
  xoriginal[j][0] = xoriginal[i][0];
  xoriginal[j][1] = xoriginal[i][1];
  xoriginal[j][2] = xoriginal[i][2];
}

/* ---------------------------------------------------------------------- */

int FixMagvolCouple::pack_exchange(int i, double *buf)
{
  buf[0] = xoriginal[i][0];
  buf[1] = xoriginal[i][1];
  buf[2] = xoriginal[i][2];
  return 3;
}

/* ---------------------------------------------------------------------- */

int FixMagvolCouple::unpack_exchange(int nlocal, double *buf)
{
  xoriginal[nlocal][0] = buf[0];
  xoriginal[nlocal][1] = buf[1];
  xoriginal[nlocal][2] = buf[2];
  return 3;
}

/* ---------------------------------------------------------------------- */

int FixMagvolCouple::pack_restart(int i, double *buf)
{
  buf[0] = 4;
  buf[1] = xoriginal[i][0];
  buf[2] = xoriginal[i][1];
  buf[3] = xoriginal[i][2];
  return 4;
}

/* ---------------------------------------------------------------------- */

void FixMagvolCouple::unpack_restart(int nlocal, int nth)
{
  double **extra = atom->extra;
  int m = 0;
  for (int i = 0; i < nth; i++) m += static_cast<int> (extra[nlocal][m]);
  m++;
  xoriginal[nlocal][0] = extra[nlocal][m++];
  xoriginal[nlocal][1] = extra[nlocal][m++];
  xoriginal[nlocal][2] = extra[nlocal][m++];
}

/* ---------------------------------------------------------------------- */

int FixMagvolCouple::maxsize_restart()
{
  return 4;
}

/* ---------------------------------------------------------------------- */

int FixMagvolCouple::size_restart(int /*nlocal*/)
{
  return 4;
}
