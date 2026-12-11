.. index:: fix nve/spin/glsd

fix nve/spin/glsd command
=========================

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID nve/spin/glsd keyword values ...

* ID, group-ID are documented in :doc:`fix <fix>` command
* nve/spin/glsd = style name of this fix command
* zero or more keyword/value pairs may be appended
* keyword = *integrator* or *lattice* or *maxiter* or *tol*

  .. parsed-literal::

       *integrator* value = *sib* or *pc*
         sib = implicit midpoint method, solved by iteration
         pc = predictor-corrector method
       *lattice* value = *moving* or *frozen*
         moving = integrate the spins and the atomic positions
         frozen = integrate the spins only
       *maxiter* value = N
         N = largest number of field evaluations of one implicit step (*integrator sib*)
       *tol* value = delta
         delta = convergence criterion of an implicit step, in Bohr magnetons (*integrator sib*)

Examples
""""""""

.. code-block:: LAMMPS

   fix well all landau/spin -0.110 0.0094 c 0.00079
   fix bath all langevin/spin/glsd temp 300.0 lambda 728.0 seed 48279
   fix move all nve/spin/glsd lattice frozen integrator pc

   fix bath all langevin/spin/glsd temp 0.0 lambda 728.0
   fix move all nve/spin/glsd tol 1.0e-6

Description
"""""""""""

.. versionadded:: TBD

This fix integrates the generalized Langevin spin dynamics (GLSD) of
:ref:`(Ma and Dudarev) <MaDudarev2012glsd>` for atomic spins whose
magnitude is a dynamical variable, together with the motion of the
atoms.  The spin vector :math:`\vec{S}_i` of each atom, in Bohr
magnetons, moves as a whole:

.. math::

   d\vec{S}_i = \left[ \Gamma_i\, \vec{H}_i \times \vec{S}_i
   + \lambda \vec{H}_i \right] dt + \sqrt{2 \lambda k_B T}\, d\vec{W}_i,
   \qquad \vec{H}_i = -\frac{\partial E}{\partial \vec{S}_i},

with a precession at the rate :math:`\Gamma_i`, a dissipation with the
mobility :math:`\lambda`, which is the same along and across the spin,
and a thermal noise with three independent Wiener processes
:math:`\vec{W}_i`.  At temperature *T*, the spins sample the distribution
:math:`\exp(-E/k_B T)\,d^3\vec{S}_1 \cdots d^3\vec{S}_N`, for any
precession rate.

The precession rate is the Larmor rate :math:`\Gamma_i = g/\hbar` with
:math:`g = 2`, the precession of a magnetic moment with 2 Bohr magnetons
per :math:`\hbar` of angular momentum, independent of the spin
magnitude, as in Ma and Dudarev and in the GLSD integrator of GPUMD.

The field is obtained from the magnetic force in the convention of
:doc:`fix nve/tspin <fix_nve_tspin>`,

.. math::

   \vec{H}_i = \frac{\hbar\,\vec{fm}_i}{|\vec{S}_i|}, \qquad
   \vec{fm}_i = \frac{|\vec{S}_i|}{\hbar}
   \left(-\frac{\partial E}{\partial\vec{S}_i}\right).

Its component along the spin comes from the terms whose energy depends
on the spin magnitudes:

* :doc:`fix landau/spin <fix_landau_spin>`,
* the Zeeman term of :doc:`fix precession/spin <fix_precession_spin>`,
* spin pair styles that provide the derivative of the energy with
  respect to the full spin vector, such as :doc:`pair_style
  spin/dipole/cut <pair_spin_dipole>`,
* a pair style that is not part of the SPIN package,
  such as *pair_style deepspin* of DeePMD-kit.  Its magnetic force must
  follow the convention of fix nve/tspin, i.e. include the derivative
  with respect to the spin magnitude.

The energies of the other spin pair styles and of the anisotropy terms
of fix precession/spin depend on the spin directions only.  Their
magnetic force is computed with the spin direction treated as a free
vector and has a component along the spin, which is not a force on the
magnitude; the fix removes it.  With :math:`\lambda > 0`, the fix stops
with an error unless a term other than the Zeeman term depends on the
spin magnitudes.  The energy must also keep the magnitudes finite,
which usually requires fix landau/spin; otherwise they grow without
limit at finite temperature.

With thermal noise, each timestep consists of half a step of the deterministic equation, the noise of a
full timestep, which is additive and therefore exact, and another half
step of the deterministic equation.  With *integrator pc*, the deterministic steps use the
predictor-corrector (Heun) method, with two field evaluations per half
step.  With *integrator sib* (the default), they use the implicit midpoint method, solved
by repeated iteration until no component of a spin vector changes by
more than *delta*, the changes stop decreasing (as for a model whose
field is reproduced only to single precision), or *N* field evaluations
have been done.  Each iteration solves the part of the step that is
linear in the new spin vector exactly (a Cayley transform of the
precession), so the implicit midpoint method keeps the spin magnitudes
exactly for the precession alone, also before it has converged.  When the atoms move, their
positions are integrated with velocity
Verlet as in :doc:`fix nve/spin/llg <fix_nve_spin_llg>`.  The magnetic
field is evaluated as for fix nve/spin/llg.

With a spin bath, both integrators sampled the equilibrium distribution
equally well: for 432 spins of a Landau-Heisenberg model of bcc iron
near its Curie temperature, the averages agreed with Monte Carlo to the
same accuracy at timesteps of 0.1 to 1 fs, with 4 field evaluations per
timestep for *integrator pc* and about 20 for *integrator sib*.  The
iteration of *integrator sib* to convergence matters for dynamics
without dissipation (:math:`\lambda = 0`), for which the converged step
is symmetric in time and keeps the spin magnitudes.

Atoms of zero spin magnitude at the start of a timestep, such as
non-magnetic atoms, are not moved.  Start magnetic atoms from a finite
magnitude.

The mobility and the temperature are taken from :doc:`fix
langevin/spin/glsd <fix_langevin_spin_glsd>`, which must use the same
group as this fix, as :doc:`fix langevin/spin/llg <fix_langevin_spin_llg>`
supplies the damping of fix nve/spin/llg.  For damped dynamics without
thermal noise, give it a temperature of zero.  Without it, the spins
precess without dissipation (:math:`\lambda = 0`).

At the first timestep of each run, the magnetic field is rebuilt and
compared with the field of the force computation, as for fix
nve/spin/llg; the comparison includes the components along the spins.

----------

Restart, fix_modify, output, run start/stop, minimize info
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

This fix writes the state of the random number generators to
:doc:`binary restart files <restart>`, as :doc:`fix nve/spin/llg
<fix_nve_spin_llg>` does.  None of the :doc:`fix_modify <fix_modify>`
options are relevant to this fix.

This fix computes a global vector of 7 values, which can be accessed by
various :doc:`output commands <Howto_output>`.  The vector values are
"intensive":

  #. largest deviation of the rebuilt field at the start of the run (rad/ps)
  #. largest field component at that time (rad/ps)
  #. difference between two evaluations of the pair style run as a whole (rad/ps)
  #. average number of field evaluations per timestep in this run, not counting fields taken from the force computation
  #. fraction of the implicit steps of this run that ended without convergence
  #. largest final change of a spin vector component in an implicit step of this run
  #. smallest spin magnitude after a timestep in this run (Bohr magnetons)

This fix is not invoked during :doc:`energy minimization <minimize>`.

Restrictions
""""""""""""

This fix is part of the SPIN package.  It is only enabled if LAMMPS was
built with that package.  See the :doc:`Build package <Build_package>`
page for more info.

This fix requires :doc:`atom_style spin <atom_style>`.  It cannot be used
with :doc:`run_style respa <run_style>`, with another spin integrator,
with the inertial spin dynamics commands, with :doc:`fix setforce/spin
<fix_setforce>`, with :doc:`fix spring/tspin <fix_spring_tspin>` (use
:doc:`fix landau/spin <fix_landau_spin>` for an energy of the spin
magnitudes), or with :doc:`fix langevin/spin <fix_langevin_spin>` and
:doc:`fix langevin/spin/llg <fix_langevin_spin_llg>`.  When the pair
style is run as a whole for the magnetic field, the spin pair styles in
it must either all provide the derivative with respect to the full spin
vector or none of them.  In the latter case no other pair style may add
to the magnetic force, which is checked at the first timestep of each
run: a pair style such as *pair_style deepspin* cannot be combined with
spin pair styles whose energies depend on the spin directions only.

With thermal noise, each processor draws its own random numbers for its
atoms in the order in which it stores them, so the trajectories depend on
the number of processors and on the sorting of the atoms; use
:doc:`atom_modify sort 0 0.0 <atom_modify>` for trajectories that can be
reproduced exactly.

Related commands
""""""""""""""""

:doc:`compute temp/spin <compute_temp_spin>`,
:doc:`fix langevin/spin/glsd <fix_langevin_spin_glsd>`,
:doc:`fix nve/spin/llg <fix_nve_spin_llg>`,
:doc:`fix landau/spin <fix_landau_spin>`

Default
"""""""

The keyword defaults are integrator = sib, lattice = moving,
maxiter = 10, and tol = 1.0e-12.

----------

.. _MaDudarev2012glsd:

**(Ma and Dudarev)** P.-W. Ma and S. L. Dudarev, Phys. Rev. B, 86,
054416 (2012).
