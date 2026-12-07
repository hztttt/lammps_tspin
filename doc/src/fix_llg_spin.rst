.. index:: fix llg/spin

fix llg/spin command
====================

Syntax
""""""

.. parsed-literal::

   fix ID group-ID llg/spin scheme keyword values

* ID, group-ID are documented in :doc:`fix <fix>` command
* llg/spin = style name of this fix command
* scheme = *sib* or *pc*

  .. parsed-literal::

       *alpha* value = Gilbert damping parameter (default 0.0)
       *noise* value = yes or no (default no)
       *temp* value = stochastic bath temperature (K in metal units, default 0.0)
       *seed* value = positive random seed for stochastic noise
       *maxiter* value = SIB fixed-point iterations (default 2)
       *tol* value = SIB fixed-point tolerance (default 1.0e-12)
       *lattice* value = moving or frozen (default frozen)

Examples
""""""""

.. code-block:: LAMMPS

   fix 1 all precession/spin zeeman 0.01 0.0 0.0 1.0
   fix 2 all llg/spin sib alpha 0.01 maxiter 3
   fix 3 all llg/spin pc alpha 0.01
   fix 4 all llg/spin sib alpha 0.1 noise yes temp 300.0 seed 12345

Description
"""""""""""

Integrate atom-style spin directions with the Landau-Lifshitz-Gilbert equation
using the current magnetic field stored in ``fm`` by spin pair styles and
magnetic fixes.  By default the integration is deterministic.  If *noise* is
set to *yes*, this fix adds fluctuation-dissipation-consistent Langevin spin
noise for the same first-order LLG dynamics.

The *sib* scheme uses a semi-implicit B update. Each fixed-point iteration
freezes the Gilbert effective precession vector and applies the resulting
Cayley rotation, so the spin direction is norm-preserving up to round-off.

The *pc* scheme uses an explicit predictor-corrector update. It predicts a
spin with the current right-hand side, evaluates the corrected right-hand side
at that predicted spin, and normalizes the result.

The integrated equation uses the same sign convention as the SPIN package,

.. math::

   \dot{\mathbf{s}} =
   \left(\frac{\mathbf{f} - \alpha \mathbf{f}\times\mathbf{s}}
   {1+\alpha^2}\right)\times\mathbf{s},

where :math:`\mathbf{s}` is the unit spin direction and :math:`\mathbf{f}` is
the magnetic field/precession vector in ``fm``.

For stochastic LLG, an independent Gaussian thermal precession field is added
to ``fm`` before the SIB or PC update,

.. math::

   \mathbf{f}_\mathrm{th} =
   \sqrt{\frac{2\alpha k_B T}
   {\hbar M \Delta t}}\,\boldsymbol{\xi},

where the components of :math:`\boldsymbol{\xi}` are standard normal random
variables, :math:`M` is the spin magnitude stored in ``sp[i][3]``, and
:math:`\hbar M |\mathbf{f}|` is the corresponding Zeeman energy scale in the
``fm`` precession-vector convention.  This is the Langevin spin thermostat for
this direct LLG integrator.  It is separate from :doc:`fix langevin/spin
<fix_langevin_spin>`, which is designed for the spin-inertia
:doc:`fix nve/spin <fix_nve_spin>` workflow.

Restrictions
""""""""""""

This fix requires atom style spin. It updates only the spin direction and
does not integrate atom positions or velocities; use a separate lattice
integrator if atoms should move. Do not use this fix together with another
fix that also advances the same spin directions.

Related commands
""""""""""""""""

:doc:`atom_style spin <atom_style>`, :doc:`fix precession/spin <fix_precession_spin>`,
:doc:`fix nve/spin <fix_nve_spin>`
