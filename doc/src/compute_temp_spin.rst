.. index:: compute temp/spin

compute temp/spin command
=========================

Syntax
""""""

.. code-block:: LAMMPS

   compute ID group-ID temp/spin keyword value

* ID, group-ID are documented in :doc:`compute <compute>` command
* temp/spin = style name of this compute command
* zero or one keyword/value pair may be appended
* keyword = *cutoff*

  .. parsed-literal::

       *cutoff* value = Rc
         Rc = distance within which the spins of the neighbors of an atom enter (distance units)

Examples
""""""""

.. code-block:: LAMMPS

   compute tspin all temp/spin
   compute tspin all temp/spin cutoff 2.6
   fix avg all ave/time 10 100 1000 c_tspin[8] c_tspin[9]
   variable Tspin equal f_avg[1]/f_avg[2]

Description
"""""""""""

.. versionadded:: TBD

Define a computation that calculates the temperature of the spins from
the magnetic forces of the current configuration.  It is meant for the
spin dynamics of :doc:`fix nve/spin/llg <fix_nve_spin_llg>` and
:doc:`fix nve/spin/glsd <fix_nve_spin_glsd>`, where the spins have no
momenta from which a kinetic temperature could be taken, and it is not
a temperature of the atom velocities.

The estimators follow from the Boltzmann distribution: for any vector
field :math:`\vec{X}` on the spin configurations that does not depend on
the energy :math:`E`,

.. math::

   \langle \nabla \cdot \vec{X} \rangle = \frac{1}{k_B T}
   \langle \vec{X} \cdot \nabla E \rangle .

The fields used here do not depend on the magnetic energy, so that the
estimators are exact for any magnetic energy, including the single-ion
anisotropy of :doc:`fix precession/spin <fix_precession_spin>`, energies
of the spin magnitudes such as :doc:`fix landau/spin <fix_landau_spin>`,
and machine-learning potentials, and they need no second derivatives of
the energy.  The spin temperature of :doc:`compute spin <compute_spin>`
:ref:`(Nurdin) <Nurdin2>` is exact only for energies that are linear in
each spin, such as the Heisenberg exchange and the Zeeman energy.

The *transverse* temperature is that of the spin directions
:math:`\vec{s}_i`.  With :math:`\vec{m}_i` the sum of the directions of
the neighbors of atom :math:`i` within the distance *Rc*, which does not
depend on :math:`\vec{s}_i`,

.. math::

   k_B T_\perp = \frac{\left\langle \sum_i \hbar\, \vec{\omega}_i \cdot
   \left[\vec{m}_i - (\vec{s}_i \cdot \vec{m}_i)\, \vec{s}_i\right]
   \right\rangle}{\left\langle 2 \sum_i \vec{s}_i \cdot \vec{m}_i
   \right\rangle}

where :math:`\vec{\omega}_i` is the magnetic force *fm* of the SPIN
package (in rad/ps).  Only its components perpendicular to the spins
enter.  The denominator must not vanish: the spins need some order
between neighbors, which they have below and near the Curie temperature
of a ferromagnetic material or the Neel temperature of an
antiferromagnetic one; far above it, the estimate becomes noisy.

The *longitudinal* temperature is that of the spin magnitudes, which only
:doc:`fix nve/spin/glsd <fix_nve_spin_glsd>` integrates.  The field
:math:`\vec{X}_i = \vec{S}_i`, the spin vector itself, gives

.. math::

   k_B T_\parallel = \frac{\left\langle \sum_i \vec{S}_i \cdot
   \partial E / \partial \vec{S}_i \right\rangle}{3 N}
   = - \frac{\left\langle \sum_i \hbar\, \vec{s}_i \cdot \vec{\omega}_i
   \right\rangle}{3 N}

where :math:`N` is the number of spins and :math:`\vec{\omega}_i` is the
magnetic force as fix nve/spin/glsd uses it, with the forces along the
spins of the energies that depend on the spin magnitudes.  The 3 comes
from the volume element :math:`S^2\, dS\, d\Omega` of the spin vectors.
In equilibrium, :math:`T_\perp = T_\parallel`; a difference shows that
the spin directions and magnitudes are not at the same temperature.

The compute finds fix nve/spin/glsd by itself.  Without it, the
longitudinal values are zero.

The sum of the two fields is again a field of the kind above.  It gives
the temperature of all degrees of freedom of the spins,

.. math::

   T = \frac{\langle N_\perp + N_\parallel \rangle}
   {k_B \langle D_\perp + D_\parallel \rangle}

where :math:`N` and :math:`D` are the numerators and denominators of the
two estimates above.  Without fix nve/spin/glsd it equals
:math:`T_\perp`, so that it is the spin temperature of either kind of
spin dynamics.  Its statistical error is usually smaller than that of
either part.  The two parts remain useful to check that the spin
directions and magnitudes are at the same temperature: with fix
nve/spin/glsd, :math:`T_\parallel` is the more sensitive one to a too
large timestep.

Each estimate is the ratio of two averages over the run.  The compute
therefore returns the numerator and the denominator of each, which
should be averaged separately, for example with :doc:`fix ave/time
<fix_ave_time>`, and divided afterwards, as in the example above.  The
ratio of a single configuration is also returned, but it fluctuates
strongly, and its average over the run is not the temperature.

Atoms with a zero spin magnitude are skipped.  The spins of a group that
is held by :doc:`fix setforce/spin <fix_setforce>` should not be in
the group of this compute, since their magnetic force is changed by that
fix.  The estimators assume an equilibrium that a magnetic energy defines:
a spin-transfer torque, which is not the gradient of an energy, breaks
them.

Output info
"""""""""""

This compute calculates a global vector of length 9:

#. :math:`T_\perp` of this configuration (temperature units)
#. numerator of :math:`T_\perp` divided by :math:`k_B` (temperature units)
#. denominator of :math:`T_\perp` (unitless)
#. :math:`T_\parallel` of this configuration (temperature units)
#. numerator of :math:`T_\parallel` divided by :math:`k_B` (temperature units)
#. denominator of :math:`T_\parallel`, :math:`3 N` (unitless)
#. :math:`T` of this configuration, the sum of both parts (temperature units)
#. numerator of :math:`T` divided by :math:`k_B` (temperature units)
#. denominator of :math:`T` (unitless)

Values 1, 4, and 7 are "intensive", the others "extensive".  The vector can
be used by any command that uses global vector values from a compute as
input.  See the :doc:`Howto output <Howto_output>` page for an overview of
LAMMPS output options.

This compute does not define a temperature that thermostat fixes could
use through :doc:`fix_modify temp <fix_modify>`.

Restrictions
""""""""""""

This compute is part of the SPIN package.  It is only enabled if LAMMPS
was built with that package.  See the :doc:`Build package <Build_package>`
page for more info.  The atom style must be *spin*.  Without the *cutoff*
keyword, a pair style must be defined; with it, the neighbor style must be
*bin* or *nsq*.

Related commands
""""""""""""""""

:doc:`compute spin <compute_spin>`, :doc:`compute temp/tspin <compute_temp_tspin>`,
:doc:`fix nve/spin/llg <fix_nve_spin_llg>`, :doc:`fix nve/spin/glsd <fix_nve_spin_glsd>`

Default
"""""""

*Rc* is the cutoff of the pair style.

----------

.. _Nurdin2:

**(Nurdin)** Nurdin and Schotte, Phys Rev E, 61, 3579 (2000).
