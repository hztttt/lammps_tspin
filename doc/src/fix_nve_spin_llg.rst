.. index:: fix nve/spin/llg

fix nve/spin/llg command
========================

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID nve/spin/llg keyword values ...

* ID, group-ID are documented in :doc:`fix <fix>` command
* nve/spin/llg = style name of this fix command
* zero or more keyword/value pairs may be appended
* keyword = *integrator* or *lattice* or *maxiter* or *tol*

  .. parsed-literal::

       *integrator* value = *sib* or *pc*
         sib = spherical midpoint method, solved by iteration
         pc = predictor-corrector method
       *lattice* value = *moving* or *frozen*
         moving = integrate the spins and the atomic positions
         frozen = integrate the spins only
       *maxiter* value = N
         N = largest number of field evaluations per implicit step (*integrator sib*)
       *tol* value = delta
         delta = convergence criterion for the change of the spin directions (*integrator sib*)

Examples
""""""""

.. code-block:: LAMMPS

   fix 1 all nve/spin/llg lattice moving
   fix 1 all nve/spin/llg lattice frozen maxiter 4

   fix 1 all precession/spin zeeman 1.0 0.0 0.0 1.0
   fix 2 all langevin/spin/llg 300.0 0.1 48279
   fix 3 all nve/spin/llg lattice moving integrator pc

Description
"""""""""""

.. versionadded:: TBD

This fix integrates the precession of the magnetic spins together with
the motion of the atoms, like :doc:`fix nve/spin <fix_nve_spin>`.
The spin directions :math:`\vec{s}_i` obey the Landau-Lifshitz-Gilbert
equation

.. math::

   \frac{d\vec{s}_i}{dt} = \vec{\omega}_i \times \vec{s}_i, \qquad
   \vec{\omega}_i = \frac{1}{1+\alpha^2}\left(\vec{H}_i - \alpha\,
   \vec{H}_i\times\vec{s}_i\right),

where :math:`\vec{H}_i` is the magnetic precession field of spin *i*
(in rad/ps, the *fm* quantity of the SPIN package) and :math:`\alpha` is
the transverse damping.  The spin magnitudes are not changed.

:doc:`Fix nve/spin <fix_nve_spin>` advances the spins one after the
other, each spin seeing the spins that have already been moved.  This
fix instead advances all spins of the group together: at
every stage of a timestep, the magnetic fields of all spins are evaluated
for the same configuration, and then all spins are updated.  The result
does not depend on the order of the atoms or on the number of
processors.  Each timestep needs a fixed number of field evaluations,
independent of the number of atoms, which makes this fix suitable for
magnetic potentials whose field has to be computed for the whole system
at once, such as machine-learning potentials.

The *integrator* keyword selects the numerical method.  With *sib* (the
default), the fix uses the spherical midpoint method
:ref:`(McLachlan) <McLachlan2014>`,

.. math::

   \vec{s}_i(t+\Delta t) - \vec{s}_i(t) = \Delta t\,\vec{\omega}_i
   \times \vec{u}_i, \qquad
   \vec{u}_i = \frac{\vec{s}_i(t) + \vec{s}_i(t+\Delta t)}
   {|\vec{s}_i(t) + \vec{s}_i(t+\Delta t)|},

with the precession vectors :math:`\vec{\omega}_i` evaluated with all
spins at their midpoint directions :math:`\vec{u}_i`.  Each spin is
moved by a rotation, which keeps the spin magnitude exactly, and the new
directions are found by repeated iteration, starting from the predictor
of the semi-implicit method of :ref:`(Mentink) <Mentink2010>`.  The
iteration stops when no component of any spin direction changes by more
than *delta* (keyword *tol*), when the changes have stopped decreasing
for two iterations in a row, or after *N* field evaluations (keyword
*maxiter*).  The changes stop decreasing at the rounding level of the
field, which for a model evaluated in single precision, as some
machine-learning potentials are on a GPU, can lie far above the default
*delta*; such steps count as not converged in the output, and the
largest final change shows the level reached.  A step that produces a
spin that is not a finite number stops the run.  The converged step is symmetric in time and, for an
undamped system with fixed atoms, symplectic: the energy shows no
long-time drift.  A small value of *maxiter*, such as 2 or 3, reduces
the cost for expensive potentials at the price of a less accurate step,
which is not symplectic.  Without damping, the energy then drifts: with
*maxiter* 2 and timesteps of 10 to 40 fs, an undamped spin with
anisotropy in a magnetic field relaxed to its energy minimum within
10 ns.  With a spin bath, *maxiter* 2 sampled the equilibrium
distribution of a spin in a field with uniaxial anisotropy as accurately
as the converged step, so the iteration to convergence matters mainly
for dynamics without damping.

With *pc*, the fix uses the predictor-corrector (Heun) method
:ref:`(Garcia-Palacios) <GarciaPalacios1998>` with two field
evaluations per timestep.  This explicit method does not conserve the
energy of an undamped system, whose energy grows slowly.  It is intended
for simulations with a spin bath, for example for sampling at finite
temperature.

When the atoms move (*lattice moving*), their positions and velocities
are integrated with velocity Verlet, and the spin step is placed in the
middle of the position update: half a velocity update, half a position
update, the spin step at these positions, the second half of the position
update, and, with the forces of the new positions and spins, the second
half of the velocity update.  This splitting is symmetric in time, so the
error of the energy exchanged between spins and lattice is of second
order in the timestep, as for :doc:`fix nve/spin <fix_nve_spin>`.

.. versionchanged:: TBD

To add damping and thermal noise, use :doc:`fix langevin/spin/llg
<fix_langevin_spin_llg>`. Existing inputs using :doc:`fix langevin/spin
<fix_langevin_spin>` are also supported. With either bath, only spins in
both fix groups are damped and thermostatted. Without a bath, the spins
precess without damping.

The thermal field alone makes each spin direction diffuse on the unit
sphere, independently of the other spins and of the energy, with the
rotational diffusion constant
:math:`D = \alpha k_B T/((1+\alpha^2)\hbar)`.  With a spin bath, a
timestep therefore consists of half a timestep of the damped precession
without thermal field, a random rotation of every spin of the bath, and
another half timestep of the damped precession.  The random rotation
turns the spin about an axis perpendicular to it by a Gaussian angle
with a variance of :math:`2D\Delta t\,(1 - D\Delta t/3)` per direction,
which reproduces rotational diffusion over the timestep to second order
in :math:`D\Delta t`.  This needs two implicit steps of half a timestep
with *integrator sib*, and four field evaluations per timestep with
*integrator pc*.  A thermal field held fixed within the timestep instead
would be reproduced only approximately by the schemes and would lower
the sampled temperature by an error of first order in the timestep; with
the random rotation, no such error was found: for a single spin in a
field with uniaxial anisotropy, the sampled temperature agreed with the
bath to better than :math:`0.1\,D\,\Delta t` up to
:math:`D\,\Delta t = 0.02` with both integrators.

:doc:`Fix setforce/spin <fix_setforce>` sets components of the
precession vector :math:`\vec{\omega}_i`, after the damping has been
included, as with :doc:`fix nve/spin
<fix_nve_spin>`.  Spins whose precession vector is set to zero therefore
keep their directions also in contact with a spin bath.

The magnetic field at the intermediate configurations of a timestep is
evaluated in one of two ways, chosen automatically.  With spin pair
styles, the field of each spin is computed from them and :doc:`fix
precession/spin <fix_precession_spin>` one spin at a time.  Magnetic pair
styles that do not belong to the SPIN package, such as *pair_style
deepspin* of DeePMD-kit, cannot compute the field of one spin alone: the
pair style is then run as a whole for every field evaluation.  This is
the case for a pair style without spin pair styles, and for a hybrid pair
style whose spin pair styles alone do not give the field of the force
computation.  The cost of a timestep is then dominated by the field
evaluations: two with *integrator pc*, and up to *maxiter* with
*integrator sib*, twice as many with a spin bath.  With *lattice
frozen*, a timestep starts from the configuration of the force
computation of the previous timestep, and its first field evaluation
takes the field of that force computation instead, one evaluation less
per timestep.  The field is evaluated again at the first timestep of a
run, with :doc:`fix setforce/spin <fix_setforce>`, and whenever a fix
or command has changed a spin, a position, or the box since that force
computation.

At the first timestep of each run, the magnetic field is rebuilt and
compared with the field of the force computation; this comparison also
settles which of the two ways is used.  A pair style that adds no
magnetic field, such as a potential of the lattice alone, is not run
again.  If a pair style, fix, or long-range solver contributes to the
field in a way that this fix cannot re-evaluate, the run stops with an
error, rather than silently integrating a different magnetic energy.
Only the field components perpendicular to the spins are compared, since
only they act on the spin directions.  A message in the log file reports
when the pair style is run as a whole after this comparison.

----------

Restart, fix_modify, output, run start/stop, minimize info
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

This fix writes the state of the random number generators of the
spin bath to :doc:`binary restart files <restart>`.  A restarted
simulation with the same number of processors and the same random number
seed continues with the same sequence of random numbers; see the
Restrictions section for the other conditions of an exact restart.

None of the :doc:`fix_modify <fix_modify>` options are relevant to this
fix.

This fix computes a global vector of 6 values, which can be accessed by
various :doc:`output commands <Howto_output>`.  The vector values are
"intensive".  Values 5 and 6 are zero with *integrator pc*, which has no
implicit steps:

  #. largest deviation of the rebuilt field at the start of the run (rad/ps)
  #. largest field component perpendicular to a spin at that time (rad/ps)
  #. difference between two evaluations of the pair style run as a whole (rad/ps)
  #. average number of field evaluations per timestep in this run, not counting fields taken from the force computation
  #. fraction of the implicit steps of this run that ended without convergence
  #. largest final change of a spin direction component in this run

This fix is not invoked during :doc:`energy minimization <minimize>`.

Restrictions
""""""""""""

This fix is part of the SPIN package.  It is only enabled if
LAMMPS was built with that package.  See the :doc:`Build package
<Build_package>` page for more info.

This fix requires :doc:`atom_style spin <atom_style>`.  It cannot be
used with :doc:`run_style respa <run_style>`, with another spin
integrator such as :doc:`fix nve/spin <fix_nve_spin>`, or with the
inertial spin dynamics commands such as :doc:`fix nve/tspin
<fix_nve_tspin>`.  Only one spin bath
and one :doc:`fix setforce/spin <fix_setforce>` are supported.

The magnetic field of the long-range dipolar solvers *ewald/dipole/spin*
and *pppm/dipole/spin* cannot be re-evaluated by this fix.

With a spin bath, each processor draws its own random numbers for its
atoms in the order in which it stores them, so the trajectories depend
on the number of processors and on the sorting of the atoms; use
:doc:`atom_modify sort 0 0.0 <atom_modify>` for trajectories that can be
reproduced exactly, for example across a restart.

Related commands
""""""""""""""""

:doc:`compute temp/spin <compute_temp_spin>`,
:doc:`fix nve/spin <fix_nve_spin>`,
:doc:`fix nve/spin/glsd <fix_nve_spin_glsd>`,
:doc:`fix langevin/spin/llg <fix_langevin_spin_llg>`,
:doc:`fix langevin/spin <fix_langevin_spin>`,
:doc:`fix precession/spin <fix_precession_spin>`

Default
"""""""

The keyword defaults are integrator = sib, lattice = moving, maxiter =
10, and tol = 1.0e-12.

----------

.. _McLachlan2014:

**(McLachlan)** R. I. McLachlan, K. Modin, and O. Verdier, Phys. Rev. E,
89, 061301 (2014).

.. _Mentink2010:

**(Mentink)** J. H. Mentink, M. V. Tretyakov, A. Fasolino,
M. I. Katsnelson, and Th. Rasing, J. Phys.: Condens. Matter, 22, 176001
(2010).

.. _GarciaPalacios1998:

**(Garcia-Palacios)** J. L. Garcia-Palacios and F. J. Lazaro,
Phys. Rev. B, 58, 14937 (1998).
