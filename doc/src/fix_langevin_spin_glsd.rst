.. index:: fix langevin/spin/glsd

fix langevin/spin/glsd command
==============================

Syntax
""""""

.. code-block:: LAMMPS

   fix ID group-ID langevin/spin/glsd keyword value ...

* ID, group-ID are documented in :doc:`fix <fix>` command
* langevin/spin/glsd = style name of this fix command
* one or more keyword/value pairs; *temp* and *lambda* are required, and
  *seed* is required for thermal noise at a finite temperature
* keyword = *temp* or *lambda* or *seed* or *noise*

  .. parsed-literal::

       *temp* value = T
         T = temperature of the bath (temperature units)
       *lambda* value = mobility of the spin vectors (Bohr magneton^2/(energy*time))
       *seed* value = random number seed (positive integer)
       *noise* value = *yes* or *no*
         yes = apply the thermal noise
         no = damping only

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
random numbers.  It holds parameters only; fix nve/spin/glsd applies the
dissipation :math:`\lambda \vec{H}_i\,dt` and the thermal noise
:math:`\sqrt{2\lambda k_B T\,dt}\,\vec{\xi}_i` to each spin vector, with
three independent Gaussian random numbers per spin.

The mobility is a parameter of the atomistic model.  The mobility at
which fix nve/spin/llb with the longitudinal damping
:math:`\alpha_\parallel` has the same longitudinal response at the spin
magnitude :math:`R_0` is :math:`\lambda = \alpha_\parallel R_0^2/\hbar`;
for example, :math:`\alpha_\parallel = 0.1` and :math:`R_0 = 2.2` Bohr
magnetons give :math:`\lambda \approx 735` in metal units.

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
:doc:`fix langevin/spin/llb <fix_langevin_spin_llb>`

Default
"""""""

noise = yes
