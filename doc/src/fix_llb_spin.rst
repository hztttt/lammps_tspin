.. index:: fix llb/spin

fix llb/spin command
====================

Syntax
""""""

.. parsed-literal::

   fix ID group-ID llb/spin scheme keyword values

* ID, group-ID are documented in :doc:`fix <fix>` command
* llb/spin = style name of this fix command
* scheme = *sib* or *pc*

  .. parsed-literal::

       *alpha_perp* value = transverse Gilbert damping parameter (default 0.0)
       *lambda_parallel* value = deterministic longitudinal relaxation rate (default 0.0)
       *m_eq* value = equilibrium spin magnitude (default 1.0)
       *noise* value = none, transverse, longitudinal, or both (default none)
       *temp* value = stochastic bath temperature (K in metal units, default 0.0)
       *seed* value = positive random seed for stochastic noise
       *kappa_parallel* value = longitudinal harmonic stiffness for FDT noise
       *maxiter* value = SIB fixed-point iterations (default 2)
       *tol* value = SIB fixed-point tolerance (default 1.0e-12)
       *lattice* value = moving or frozen (default frozen)

Examples
""""""""

.. code-block:: LAMMPS

   fix 1 all precession/spin zeeman 1.0 0.0 0.0 1.0
   fix 2 all llb/spin sib alpha_perp 0.1 lambda_parallel 0.03 m_eq 1.25 maxiter 4
   fix 3 all llb/spin pc alpha_perp 0.1 lambda_parallel 0.03 m_eq 1.25
   fix 4 all llb/spin sib alpha_perp 0.1 lambda_parallel 1.3 m_eq 1.25 &
            noise both temp 300.0 seed 12345 kappa_parallel 5.0

Description
"""""""""""

Integrate atom-style spin moments with a Landau-Lifshitz-Bloch toy form that
allows the spin magnitude to relax and, optionally, fluctuate.  The current
implementation updates the full magnetic moment

.. math::

   \mathbf{m} = M \mathbf{s}, \qquad |\mathbf{s}| = 1,

by splitting the transverse direction and longitudinal magnitude dynamics.
The transverse direction follows the same field convention as
:doc:`fix llg/spin <fix_llg_spin>`,

.. math::

   \dot{\mathbf{s}} =
   \left(\frac{\mathbf{f} - \alpha_\perp \mathbf{f}\times\mathbf{s}}
   {1+\alpha_\perp^2}\right)\times\mathbf{s},

where :math:`\mathbf{f}` is the magnetic field/precession vector in ``fm``.
The longitudinal magnitude is relaxed deterministically as

.. math::

   \dot{M} = \lambda_\parallel (M_\mathrm{eq} - M).

The *sib* scheme uses the semi-implicit B update for the transverse direction
and an exact scalar update for the longitudinal relaxation.  The *pc* scheme
uses the predictor-corrector update for the transverse direction and the same
exact scalar longitudinal update.

If *noise* is not *none*, stochastic fluctuation-dissipation noise is added.
The longitudinal channel assumes the harmonic reference free energy

.. math::

   U_\parallel(M) = \frac{1}{2}\kappa_\parallel
   (M-M_\mathrm{eq})^2,

and uses the exact Ornstein-Uhlenbeck update

.. math::

   M_{n+1} = M_\mathrm{eq} + (M_n-M_\mathrm{eq})
   e^{-\lambda_\parallel\Delta t}
   + \sqrt{\frac{k_B T}{\kappa_\parallel}
   \left(1-e^{-2\lambda_\parallel\Delta t}\right)}\,\xi_\parallel.

The transverse channel adds a Gaussian thermal precession field,

.. math::

   \mathbf{f}_\mathrm{th} =
   \sqrt{\frac{2\alpha_\perp k_B T}
   {\hbar M \Delta t}}\,\boldsymbol{\xi}_\perp,

before applying the transverse SIB or PC update.  Here
:math:`\xi_\parallel` and the components of :math:`\boldsymbol{\xi}_\perp`
are independent standard normal random variables.  This is a local FDT toy
model consistent with the ``fm`` precession-vector convention where
:math:`\hbar M |\mathbf{f}|` is the corresponding Zeeman energy scale.

This fix writes both the unit spin direction ``sp[i][0..2]`` and the spin
magnitude ``sp[i][3]``.  If ``s_real`` is present, it is synchronized to the
full moment vector.

The stochastic terms are disabled by default.  Use *noise*, *temp*, *seed*,
and, for longitudinal noise, *kappa_parallel* to enable them.

Restrictions
""""""""""""

This fix requires atom style spin. It updates only the spin moment and does
not integrate atom positions or velocities; use a separate lattice integrator
if atoms should move. Do not use this fix together with another fix that also
advances the same spin moments.

Related commands
""""""""""""""""

:doc:`atom_style spin <atom_style>`, :doc:`fix llg/spin <fix_llg_spin>`,
:doc:`fix precession/spin <fix_precession_spin>`, :doc:`fix nve/spin <fix_nve_spin>`
