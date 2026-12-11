.. index:: fix langevin/spin/llg

fix langevin/spin/llg command
=============================

Syntax
""""""

.. parsed-literal::

   fix ID group-ID langevin/spin/llg T alpha seed

* ID, group-ID are documented in the :doc:`fix <fix>` command
* T = spin bath temperature (temperature units)
* alpha = Gilbert damping coefficient (unitless)
* seed = random number seed (positive integer)

Examples
""""""""

.. code-block:: LAMMPS

   fix bath all langevin/spin/llg 300.0 0.1 48279
   fix move all nve/spin/llg lattice moving

Description
"""""""""""

.. versionadded:: TBD

This fix supplies the spin bath for :doc:`fix nve/spin/llg
<fix_nve_spin_llg>`. It draws a random magnetic force for each spin
in both fix groups. The integrator applies Gilbert damping and advances
the random rotation between two deterministic half steps. At zero
temperature, the damping acts without thermal noise.

Restart and restrictions
""""""""""""""""""""""""

The integrator writes the state of the random number generator to
:doc:`binary restart files <restart>`. Recreate the spin bath with the
same seed and use the same number of MPI ranks to restore that state.
The fix has no output quantities or :doc:`fix_modify <fix_modify>`
options and does not act during minimization.

This fix requires the SPIN package, :doc:`atom_style spin <atom_style>`
and :doc:`fix nve/spin/llg <fix_nve_spin_llg>`. Only one spin bath may
be used with that integrator.

Related commands
""""""""""""""""

:doc:`fix nve/spin/llg <fix_nve_spin_llg>`,
:doc:`fix langevin/spin <fix_langevin_spin>`,
:doc:`fix langevin/spin/glsd <fix_langevin_spin_glsd>`
