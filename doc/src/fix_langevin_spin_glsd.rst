.. index:: fix langevin/spin/glsd

fix langevin/spin/glsd command
==============================

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID langevin/spin/glsd keyword value ...

* ID, group-ID are documented in :doc:`fix <fix>` command
* langevin/spin/glsd = style name of this fix command
* *temp* and *lambda* are required. *seed* is required when both are positive.
* keyword = *temp* or *lambda* or *seed*

  .. parsed-literal::

       *temp* value = T
         T = temperature of the bath (temperature units)
       *lambda* value = mobility of the spin vectors (Bohr magneton^2/(energy*time))
       *seed* value = random number seed (positive integer)

Examples
""""""""

.. code-block:: LAMMPS

   fix bath all langevin/spin/glsd temp 300.0 lambda 728.0 seed 48279
   fix move all nve/spin/glsd integrator pc

Description
"""""""""""

.. versionadded:: TBD

This fix defines the spin bath of the generalized Langevin spin
dynamics of :doc:`fix nve/spin/glsd <fix_nve_spin_glsd>`: the
temperature *T*, the mobility :math:`\lambda`, and the seed of the
random numbers. This fix generates the increments
:math:`\sqrt{2\lambda k_B T\,dt}\,\vec{\xi}_i`, with three independent
Gaussian random numbers per spin. The integrator advances the
dissipation :math:`\lambda \vec{H}_i\,dt` and applies the increments in
a separate stochastic part of the timestep.  The mobility is defined only here; fix
nve/spin/glsd takes it from this fix.

.. versionchanged:: TBD

Thermal noise is active when both *temp* and *lambda* are positive.
For deterministic relaxation, set *temp* to zero with positive *lambda*.
In an existing input, remove *noise no* and set *temp* to zero.
Remove *noise yes* to use thermal noise at positive *temp* and *lambda*.

The mobility is a parameter of the atomistic model.  For a spin of
magnitude :math:`R_0`, the transverse relaxation of fix nve/spin/glsd
matches that of :doc:`fix nve/spin/llg <fix_nve_spin_llg>` with a small
Gilbert damping :math:`\alpha` at :math:`\lambda = \alpha R_0^2/\hbar`;
for example, :math:`\alpha = 0.1` and :math:`R_0 = 2.2` Bohr magnetons
give :math:`\lambda \approx 735` in metal units.  The dimensionless
damping :math:`\eta` of the GLSD integrator of GPUMD corresponds to
:math:`\lambda = g^2\eta/\hbar = 4\eta/\hbar`, with the :math:`g = 2` of
fix nve/spin/glsd.

----------

Restart, fix_modify, output, run start/stop, minimize info
""""""""""""""""""""""""""""""""""""""""""""""""""""""""""

No information about this fix is written to :doc:`binary restart files
<restart>`; fix nve/spin/glsd writes the state of the random numbers.
None of the :doc:`fix_modify <fix_modify>` options are relevant to this
fix.  No global or per-atom quantities are stored by this fix for access
by various :doc:`output commands <Howto_output>`.  This fix is not
invoked during :doc:`energy minimization <minimize>`.

Restrictions
""""""""""""

This fix is part of the SPIN package.  It is only enabled if LAMMPS was
built with that package.  See the :doc:`Build package <Build_package>`
page for more info.

This fix requires :doc:`fix nve/spin/glsd <fix_nve_spin_glsd>` with the
same group.

Related commands
""""""""""""""""

:doc:`fix nve/spin/glsd <fix_nve_spin_glsd>`,
:doc:`fix landau/spin <fix_landau_spin>`
