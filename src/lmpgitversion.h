#ifndef LMP_GIT_VERSION_H
#define LMP_GIT_VERSION_H
bool LAMMPS_NS::LAMMPS::has_git_info() { return true; }
const char *LAMMPS_NS::LAMMPS::git_commit() { return "11fae7e83d6f2c7b8494f72685d09715b951d5ab"; }
const char *LAMMPS_NS::LAMMPS::git_branch() { return "feat/spin-sib-pc-integrators"; }
const char *LAMMPS_NS::LAMMPS::git_descriptor() { return ""; }
#endif
