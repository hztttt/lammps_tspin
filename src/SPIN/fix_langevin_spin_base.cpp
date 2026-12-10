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

#include "fix_langevin_spin_base.h"

#include "comm.h"
#include "error.h"
#include "force.h"
#include "lammps.h"
#include "random_mars.h"

using namespace LAMMPS_NS;

static constexpr int MAXSEED = 900000000;

struct LAMMPS_NS::LangevinSpinRandomState {
  LangevinSpinRandomState(LAMMPS *lmp, int seed, int rank_seed) :
      seed(seed), generator(lmp, rank_seed)
  {
  }
  int seed;
  RanMars generator;
};

FixLangevinSpinBase::FixLangevinSpinBase(LAMMPS *lmp, int narg, char **arg) :
    Fix(lmp, narg, arg), temp(-1.0), seed(0), seed_offset(0)
{
}

int FixLangevinSpinBase::setmask()
{
  return 0;
}

double FixLangevinSpinBase::thermal_energy() const
{
  return force->boltz * temp;
}

double FixLangevinSpinBase::gaussian()
{
  return random->generator.gaussian();
}

void FixLangevinSpinBase::create_random(std::shared_ptr<LangevinSpinRandomState> &stream,
                                        std::vector<double> &restart_state)
{
  if (stream && stream->seed == seed) {
    random = stream;
    return;
  }

  if ((seed <= 0) || (seed > MAXSEED - seed_offset - comm->nprocs))
    error->all(FLERR, Error::NOLASTLINE, "Fix {} needs a random number seed between 1 and {}",
               style, MAXSEED - seed_offset - comm->nprocs);

  random = std::make_shared<LangevinSpinRandomState>(lmp, seed, seed + seed_offset + comm->me);
  stream = random;

  if (!restart_state.empty()) {
    if ((static_cast<int>(restart_state[0]) == comm->nprocs) &&
        (static_cast<int>(restart_state[1]) == seed)) {
      const int stride = RanMars::state_size(&restart_state[2]);
      random->generator.set_state(&restart_state[2 + static_cast<size_t>(comm->me) * stride]);
    } else if (comm->me == 0) {
      error->warning(FLERR,
                     "Fix {} cannot restore the random number state from the restart file: "
                     "the number of processors or the seed differs",
                     style);
    }
  }
}

void FixLangevinSpinBase::write_random_state(
    FILE *fp, LAMMPS *lmp, const std::shared_ptr<LangevinSpinRandomState> &stream)
{
  const int me = lmp->comm->me;
  const int nstates = stream ? lmp->comm->nprocs : 0;
  const int nsize = 2 + RanMars::STATE_SIZE * nstates;

  std::vector<double> list;
  if (me == 0) {
    list.resize(nsize);
    list[0] = nstates;
    list[1] = stream ? stream->seed : 0;
  }

  if (stream) {
    double state[RanMars::STATE_SIZE];
    stream->generator.get_state(state);
    MPI_Gather(state, RanMars::STATE_SIZE, MPI_DOUBLE, (me == 0) ? &list[2] : nullptr,
               RanMars::STATE_SIZE, MPI_DOUBLE, 0, lmp->world);
  }

  if (me == 0) {
    int size = nsize * sizeof(double);
    fwrite(&size, sizeof(int), 1, fp);
    fwrite(list.data(), sizeof(double), nsize, fp);
  }
}

std::vector<double> FixLangevinSpinBase::read_random_state(char *buf)
{
  auto *list = reinterpret_cast<double *>(buf);
  const int nstates = static_cast<int>(list[0]);
  if (nstates <= 0) return {};
  const int stride = RanMars::state_size(list + 2);
  return {list, list + 2 + static_cast<size_t>(nstates) * stride};
}
