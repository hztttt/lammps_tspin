// clang-format off
/* ----------------------------------------------------------------------
   Einstein reference springs tethered to an external reference config (see .h)
------------------------------------------------------------------------- */

#include "fix_spring_ein_ref.h"

#include "atom.h"
#include "domain.h"
#include "error.h"
#include "memory.h"
#include "update.h"

#include <cstring>
#include <cstdio>

using namespace LAMMPS_NS;
using namespace FixConst;

/* ---------------------------------------------------------------------- */

FixSpringEinRef::FixSpringEinRef(LAMMPS *lmp, int narg, char **arg) :
  Fix(lmp, narg, arg),
  xrx(nullptr), xry(nullptr), xrz(nullptr), srx(nullptr), sry(nullptr), srz(nullptr)
{
  if (narg != 6)
    error->all(FLERR,"Illegal fix spring/ein/ref command");

  scalar_flag = 1;
  global_freq = 1;
  extscalar = 1;
  energy_global_flag = 1;

  klat  = utils::numeric(FLERR,arg[3],false,lmp);
  kspin = utils::numeric(FLERR,arg[4],false,lmp);

  maxid = static_cast<int>(atom->natoms);
  int n = maxid + 1;
  memory->create(xrx,n,"spring/ein/ref:xrx");
  memory->create(xry,n,"spring/ein/ref:xry");
  memory->create(xrz,n,"spring/ein/ref:xrz");
  memory->create(srx,n,"spring/ein/ref:srx");
  memory->create(sry,n,"spring/ein/ref:sry");
  memory->create(srz,n,"spring/ein/ref:srz");
  for (int i = 0; i < n; i++) {
    xrx[i]=xry[i]=xrz[i]=srx[i]=sry[i]=srz[i]=0.0;
  }

  FILE *fp = fopen(arg[5],"r");
  if (!fp) error->all(FLERR,"fix spring/ein/ref: cannot open reffile");
  char line[1024];
  while (fgets(line,1024,fp)) {
    if (line[0]=='#') continue;
    int id; double x,y,z,sx,sy,sz;
    if (sscanf(line,"%d %lg %lg %lg %lg %lg %lg",&id,&x,&y,&z,&sx,&sy,&sz)==7) {
      if (id>=1 && id<=maxid) {
        xrx[id]=x; xry[id]=y; xrz[id]=z; srx[id]=sx; sry[id]=sy; srz[id]=sz;
      }
    }
  }
  fclose(fp);
  espring = 0.0;
}

/* ---------------------------------------------------------------------- */

FixSpringEinRef::~FixSpringEinRef()
{
  memory->destroy(xrx); memory->destroy(xry); memory->destroy(xrz);
  memory->destroy(srx); memory->destroy(sry); memory->destroy(srz);
}

/* ---------------------------------------------------------------------- */

int FixSpringEinRef::setmask()
{
  int mask = 0;
  mask |= POST_FORCE;
  return mask;
}

/* ---------------------------------------------------------------------- */

void FixSpringEinRef::init() {}

void FixSpringEinRef::setup(int vflag) { post_force(vflag); }

/* ---------------------------------------------------------------------- */

void FixSpringEinRef::post_force(int /*vflag*/)
{
  double **x = atom->x;
  double **f = atom->f;
  double **sp = atom->sp;
  double **fm = atom->fm;
  tagint *tag = atom->tag;
  imageint *image = atom->image;
  int *mask = atom->mask;
  int nlocal = atom->nlocal;

  double unwrap[3];
  espring = 0.0;

  for (int i = 0; i < nlocal; i++) {
    if (mask[i] & groupbit) {
      int id = static_cast<int>(tag[i]);
      // lattice spring
      domain->unmap(x[i],image[i],unwrap);
      double dx = unwrap[0]-xrx[id], dy = unwrap[1]-xry[id], dz = unwrap[2]-xrz[id];
      f[i][0] -= klat*dx; f[i][1] -= klat*dy; f[i][2] -= klat*dz;
      espring += klat*(dx*dx+dy*dy+dz*dz);
      // spin spring
      if (sp && fm) {
        double sdx = sp[i][0]*sp[i][3]-srx[id];
        double sdy = sp[i][1]*sp[i][3]-sry[id];
        double sdz = sp[i][2]*sp[i][3]-srz[id];
        double fmi[3] = {0.0, 0.0, 0.0};
        compute_single_spin_field(i,fmi);
        fm[i][0] += fmi[0]; fm[i][1] += fmi[1]; fm[i][2] += fmi[2];
        espring += kspin*(sdx*sdx+sdy*sdy+sdz*sdz);
      }
    }
  }
  espring *= 0.5;
}

/* ---------------------------------------------------------------------- */

void FixSpringEinRef::compute_single_spin_field(int i, double *fmi)
{
  // fm only -- the lattice spring force belongs to post_force()
  if (!(atom->mask[i] & groupbit)) return;
  double **sp = atom->sp;
  if (!sp) return;
  const int id = static_cast<int>(atom->tag[i]);
  fmi[0] -= kspin * (sp[i][0]*sp[i][3] - srx[id]);
  fmi[1] -= kspin * (sp[i][1]*sp[i][3] - sry[id]);
  fmi[2] -= kspin * (sp[i][2]*sp[i][3] - srz[id]);
}

/* ---------------------------------------------------------------------- */

double FixSpringEinRef::compute_scalar()
{
  double all;
  MPI_Allreduce(&espring,&all,1,MPI_DOUBLE,MPI_SUM,world);
  return all;
}
