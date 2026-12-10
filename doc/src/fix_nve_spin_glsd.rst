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
* keyword = *integrator* or *lattice* or *precession* or *g* or *pscale* or *lambda* or *maxiter* or *tol*

  .. parsed-literal::

       *integrator* value = *sib* or *pc*
         sib = implicit midpoint method, solved by iteration
         pc = predictor-corrector method
       *lattice* value = *moving* or *frozen*
         moving = integrate the spins and the atomic positions
         frozen = integrate the spins only
       *precession* value = *larmor* or *lammps*
         larmor = precession rate g/hbar times the field, independent of the spin magnitude
         lammps = precession rate \|S\|/hbar times the field, as in fix nve/spin/llg
       *g* value = g factor of the Larmor precession (default 2)
       *pscale* value = factor multiplying the precession rate (default 1)
       *lambda* value = mobility of the spin vectors (Bohr magneton^2/(energy*time)),
                        only without fix langevin/spin/glsd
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

   fix move all nve/spin/glsd precession lammps tol 1.0e-6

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

With *precession larmor* (the default), :math:`\Gamma_i = g/\hbar`, the
precession of a magnetic moment with *g* Bohr magnetons per
:math:`\hbar` of angular momentum, independent of the spin magnitude.
With *precession lammps*, :math:`\Gamma_i = |\vec{S}_i|/\hbar`: the
precession of the fixed-length integrator :doc:`fix nve/spin/llg
<fix_nve_spin_llg>`, in which the precession rate of the spin direction
is the magnetic force *fm* of the SPIN package itself.  The keyword
*pscale* multiplies :math:`\Gamma_i`, for example by
:math:`1/(1+\alpha^2)` to reproduce the precession of the Gilbert form
of fix nve/spin/llg with the damping :math:`\alpha`.

The field is obtained from the magnetic force in the convention of
:doc:`fix nve/tspin <fix_nve_tspin>`,

.. math::

   \vec{H}_i = \frac{\hbar\,\vec{fm}_i}{|\vec{S}_i|}, \qquad
   \vec{fm}_i = \frac{|\vec{S}_i|}{\hbar}
   \left(-\frac{\partial E}{\partial\vec{S}_i}\right).

Its component along the spin comes from the terms whose energy depends
on the spin magnitudes:

* :doc:`fix landau/spin <fix_landau_spin>` and :doc:`fix spring/tspin
  <fix_spring_tspin>`,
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
more than *delta* or *N* field evaluations have been done; the implicit
midpoint method keeps the spin magnitudes exactly for the precession
alone.  With *precession lammps*, the spin magnitude in
:math:`\Gamma_i` of an implicit step is the mean of the magnitudes at
the beginning and the end of the step, so that for :math:`\lambda = 0`
and an energy of the spin directions only, the spins move as with the
spherical midpoint method of fix nve/spin/llg.  When the atoms move, their
positions are integrated with velocity
Verlet as in :doc:`fix nve/spin/llg <fix_nve_spin_llg>`.  The magnetic
field is evaluated as for fix nve/spin/llg.

Atoms of zero spin magnitude at the start of a timestep, such as
non-magnetic atoms, are not moved.  Start magnetic atoms from a finite
magnitude.

The mobility and the temperature are taken from :doc:`fix
langevin/spin/glsd <fix_langevin_spin_glsd>`, which must use the same
group as this fix.  Without it, the mobility can be given with the
*lambda* keyword for damped dynamics without thermal noise; it defaults
to zero.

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
  #. average number of field evaluations per timestep in this run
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
<fix_setforce>`, or with :doc:`fix langevin/spin <fix_langevin_spin>` and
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

:doc:`fix langevin/spin/glsd <fix_langevin_spin_glsd>`,
:doc:`fix nve/spin/llg <fix_nve_spin_llg>`,
:doc:`fix landau/spin <fix_landau_spin>`

Default
"""""""

The keyword defaults are integrator = sib, lattice = moving,
precession = larmor, g = 2.0, pscale = 1.0, lambda = 0.0,
maxiter = 10, and tol = 1.0e-12.

----------

.. _MaDudarev2012glsd:

**(Ma and Dudarev)** P.-W. Ma and S. L. Dudarev, Phys. Rev. B, 86,
054416 (2012).
