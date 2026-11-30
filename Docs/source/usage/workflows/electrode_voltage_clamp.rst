.. _usage-electrode-voltage-clamp:

Holding Embedded Electrodes at a Prescribed Voltage in electromagnetic PIC
==========================================================================

In an electromagnetic run, WarpX sets embedded-boundary (EB) potentials only in the initial electrostatic solve, if that solve is turned on.
Afterwards nothing maintains them: the field performs work on charge moving between the electrodes (for example after emission or before collection), and with no source to replace that energy, the electrode voltages change.

``StaircaseBiasCorrector`` acts as an ideal voltage source for one or more separate EB conductors, in the context of :ref:`electromagnetic simulations <theory-em-pic>`.
After every step it restores each conductor to its target voltage without changing the magnetic field :math:`\boldsymbol{B}`.

Method
------

WarpX's explicit Yee solver represents an EB conductor as a *staircase*: electric field :math:`\boldsymbol{E}` edges whose stencil touches a cut or covered cell are frozen (not updated).
The nodes at the ends of frozen edges are the conductor's *fixed nodes*.
The clamp works on exactly this representation.

Notation, for conductors :math:`k = 1, \dots, n` and grid nodes :math:`i`:

* :math:`\boldsymbol{E}`, :math:`\boldsymbol{B}`: the electric and magnetic fields;
* :math:`F_k`: the set of fixed nodes of conductor *k*;
* :math:`V_i`: the volume of node *i* (its control volume);
* :math:`\rho_i`, :math:`q_i = V_i \rho_i`: deposited particle charge density and charge at node *i*;
* :math:`\nabla_h`: WarpX's discrete Yee gradient and divergence; :math:`(\nabla_h \cdot \boldsymbol{E})_i` is the divergence at node *i*;
* :math:`\psi_{k,i}`: unit potential of conductor *k* at node *i*, and :math:`\boldsymbol{E}_k = -\nabla_h \psi_k` its unit field; both are per volt, so :math:`\psi_k` is dimensionless and :math:`\boldsymbol{E}_k` is in 1/m;
* :math:`Q_k`, :math:`U_k`, :math:`U^*_k`: charge, voltage and target voltage of conductor *k*; :math:`C_{jk}`: the capacitance matrix.

The clamp has four parts:

* **Actuator.** At setup, one potential :math:`\psi_k` per conductor is solved on the staircase in vacuum, without particles: 1 on the fixed nodes of conductor *k*, 0 on those of the other conductors and on grounded PEC walls.
  Its field :math:`\boldsymbol{E}_k` uses the ordinary Yee gradient, so :math:`\nabla_h \times \boldsymbol{E}_k = 0`, and it is zero on frozen edges: adding it changes neither :math:`\boldsymbol{B}` nor the frozen edges.
* **Observer.** The charge on conductor *k* is read from WarpX's own nodal divergence on the conductor's fixed nodes, minus the particle charge there:

  .. math::

     Q_k = \sum_{i \in F_k} \big[\varepsilon_0 V_i\, (\nabla_h \cdot \boldsymbol{E})_i - q_i\big].

* **Plasma contribution.** The charge the plasma induces on the conductors when all of them are grounded follows from the unit potentials, by the Shockley-Ramo theorem :cite:p:`vc-ShockleyJAP1938,vc-RamoPIRE1939`:

  .. math::

     Q_{g,k} = -\sum_i \psi_{k,i}\, q_i,

  summed over all nodes.
  ``voltage_clamp_solve_grounded`` solves this grounded problem directly and gives an independent check at any step.
  For a single point charge :math:`q` at position :math:`\boldsymbol{x}(t)`, this is the induced charge of the original theorem, :math:`Q_{g,k} = -q\, \psi_k(\boldsymbol{x})`.
  Its time derivative is the induced current of Ramo's form, with velocity :math:`\boldsymbol{v} = d\boldsymbol{x}/dt` and :math:`\boldsymbol{E}_k = -\nabla \psi_k`:

  .. math::

     i_k = \frac{dQ_{g,k}}{dt} = -q\, \nabla \psi_k(\boldsymbol{x}) \cdot \boldsymbol{v} = q\, \boldsymbol{E}_k(\boldsymbol{x}) \cdot \boldsymbol{v}.

  The unit field :math:`\boldsymbol{E}_k` is Ramo's weighting field: the field per volt on conductor *k* with all other conductors grounded, in 1/m, so that :math:`i_k` is in amperes.
  The clamp uses the charge form because it needs the induced charge at each step, not its rate of change.
  On the grid, the same time derivative goes through the discrete continuity equation of the deposited charge and current, one reason for the deposition requirements below.
* **Feedback.** The capacitance matrix is measured with the observer itself, :math:`C_{jk} = \varepsilon_0 \sum_{i \in F_j} V_i\, (\nabla_h \cdot \boldsymbol{E}_k)_i`, so that reading back a field built from the unit fields is exact.
  The voltages solve :math:`\sum_k C_{jk} U_k = Q_j - Q_{g,j}`, and the correction :math:`\boldsymbol{E} \mathrel{+}= \sum_k (U^*_k - U_k)\, \boldsymbol{E}_k` restores the targets exactly.

These identities hold only if the deposited :math:`\rho` and :math:`\boldsymbol{J}` satisfy the discrete continuity equation next to the conductors.
The clamp therefore requires Esirkepov current deposition and no current or charge filter.
With particle shapes above 1, the charge deposition uses the same reduced shape next to the EB as Esirkepov (`#7421 <https://github.com/BLAST-WarpX/warpx/pull/7421>`__).

Supported configurations
------------------------

* RZ, azimuthal mode 0, one mesh level, explicit staggered Yee solver, laboratory frame.
* Esirkepov deposition with linear particles (``particle_shape = 1``), or with quadratic and cubic particles (``particle_shape = 2, 3``) when the z boundaries are periodic.
  With PEC, ``pec_insulator`` or PMC z faces, and for ``particle_shape = 4``, the clamp's reading drifts from the line integral of :math:`E_r` and a magnetic field grows in the diode test; the cause is not resolved yet.
  No current/charge filter.
  Energy-conserving field gathering, and no particle E field read from file.
* Radial boundary: the axis and a PEC outer wall, which is the grounded potential reference.
  Axial boundaries: both periodic, or PEC, ``pec_insulator`` or PMC faces in any combination (see :ref:`below <usage-electrode-voltage-clamp-insulator>`); a PMC face needs reflecting particles.
* Listed conductors must be separate bodies.
* A conductor that touches a PEC domain boundary is part of the ground: the staircase ties it to the wall, so it cannot hold another voltage.
  Such conductors (for example a curved outer wall) are found at setup; they may be listed with potential 0 or left out, and they get no unit solve.
  Listing one with another potential aborts.
  Touching is decided on the staircase, which joins a conductor to the wall across a gap smaller than one cell.
* List every connected body as its own conductor, even if two bodies should share a voltage.
  The staircase keeps each connected body an equipotential, so the clamp holds each listed conductor exactly; for disconnected pieces listed as one conductor it holds only their combined charge, and the pieces can drift apart.
* With the Verboncoeur axis correction (``boundary.verboncoeur_axis_correction``, on by default), charge on axis nodes that do not belong to a conductor aborts the run: that case is not verified yet.
  Either keep the axis inside a conductor, or set ``boundary.verboncoeur_axis_correction = 0``.
* Particles absorbed at a PEC domain boundary need ``particles.crop_on_PEC_boundary = 1``; otherwise their current breaks the discrete Gauss law next to the wall and biases the voltage reading (requires `#7435 <https://github.com/BLAST-WarpX/warpx/pull/7435>`__ for Esirkepov).
* Emitted particles must be created inside the conductor's fixed-node shell (between the geometric surface and the represented surface).
  Particles created in free vacuum carry charge without a current, which the field cannot see.
  Emission with ``inject_from_embedded_boundary`` creates particles on the EB surface, but then advances them by a random fraction of a step without depositing current; it is not verified with the clamp yet.

Other configurations abort with a message.

Usage
-----

.. code-block:: python

   from pywarpx import callbacks
   from pywarpx.staircase_bias_corrector import StaircaseBiasCorrector

   sim.initialize_inputs()
   sim.initialize_warpx()

   clamp = StaircaseBiasCorrector(
       sim,
       correction_interval=1,
       electrodes=[
           {"name": "cathode", "region": "(x<0.03)", "potential": -1000.0},
           {"name": "anode", "region": "(x>0.03)", "potential": 0.0},
       ],
   )
   clamp.setup_after_init()        # unit potentials, capacitance matrix
   clamp.initialize_vacuum_bias()  # new run; on restart: clamp.resume_from_checkpoint()
   callbacks.installafterstep(clamp.correct_after_step)  # after particle scraping

   sim.step(n_steps)

A ``region`` is a parser expression in ``(x, y, z)`` (``x`` is the radius, ``y = 0``) that is 1 on one whole conductor and 0 on the others.
It is evaluated only on the fixed nodes, so it does not need to follow the conductor surface: any expression that separates the conductors works, however complex their (e.g. STL) geometry.
Products act as "and", sums of non-overlapping terms as "or".
For example, a rod and two end rings, split at the midplane:

.. code-block:: python

   electrodes = [
       {"name": "rod", "region": "(x<0.01)", "potential": -1000.0},
       {"name": "ring_lo", "region": "(x>0.04)*(z<0)", "potential": -500.0},
       {"name": "ring_hi", "region": "(x>0.04)*(z>=0)", "potential": -500.0},
   ]

Every conductor must be listed, grounded ones with potential 0; conductors that touch a PEC domain boundary may also be left out, since they are part of the ground.
So all bodies of a CAD model can be listed, with the wall-joined ones at potential 0.
``measure_voltage_state()`` reports those at 0 V, with their charges not measured (NaN), and ``capacitance`` has rows only for the other conductors.
A misassigned or missing node aborts at setup with a message.
``measure_voltage_state()`` returns the observer voltages and charges.

.. _usage-electrode-voltage-clamp-setup-solves:

Setup solves
^^^^^^^^^^^^

The unit potentials are multigrid (MLMG) solves, one per conductor, run once at setup.
They use the multigrid options of the electrostatic solver, :pp:param:`warpx.self_fields_max_coarsening_level` and the bottom-solver options next to it, set from Python before ``initialize_warpx()``, e.g. ``pywarpx.warpx.self_fields_max_coarsening_level = 2``.
Unless :pp:param:`warpx.self_fields_max_coarsening_level` is set, the clamp coarsens only once, because deeper multigrid levels lose thin conductors and the solve then fails to converge.
This favors a solve that always converges over a fast one.

The two kinds of options interact.
Fewer multigrid levels leave a larger problem to the bottom solver on the coarsest level.
On large grids, the bottom solver can then stop at its iteration limit (:pp:param:`warpx.self_fields_bottom_max_iters`) and, with :pp:param:`warpx.self_fields_bottom_verbosity` on, report that it failed to converge.
This is harmless as long as the multigrid solve itself converges, since every multigrid iteration starts a new bottom solve.
If the multigrid solve needs many more iterations or does not converge, raise :pp:param:`warpx.self_fields_bottom_max_iters`, or allow one more coarsening level.
A deeper cap or another bottom solver (:pp:param:`warpx.self_fields_bottom_solver`) can also be faster on large grids; check that the solve still converges for the thinnest conductor, since the depth at which it fails depends on the geometry.

.. _usage-electrode-voltage-clamp-insulator:

Insulating end faces
--------------------

A ``pec_insulator`` z face (see :pp:param:`boundary.field_lo/hi`) is PEC except on its insulator area, where it prescribes either the tangential electric field (voltage mode, ``insulator.Ex_z_*``) or the tangential magnetic field (current mode, ``insulator.Bx_z_*``, ``insulator.By_z_*``).
The clamp accepts either mode on each face, but not both and not neither on one face.
Its PEC part is grounded only where it is joined to the outer wall along the face.

**Current mode.**
On the insulator, :math:`E_r` evolves and the field update conserves the charge of each face node, :math:`\varepsilon_0 [V_i\, (D_r E_r)_i + A_i E_z(\Delta z/2)]`, with the full node volume :math:`V_i`, face area :math:`A_i` and no flux through :math:`z = -\Delta z/2`, where the magnetic field is prescribed.
Charge that particles leave on the insulator stays there.
Without trajectory cropping in the Esirkepov deposition (`#7435 <https://github.com/BLAST-WarpX/warpx/pull/7435>`__), the absorption step splits the landed charge between the face row and the next row of nodes; this is the field solver's behaviour and does not depend on the clamp.
The unit potentials are free on the insulator and satisfy this face equation, so a correction adds no charge to the insulator.
The multigrid Neumann condition differs (it mirrors the potential about the face node), so the setup iterates on it, about 30 solves per conductor for a tolerance of :math:`10^{-12}`; a plain Neumann potential would put a few percent of each correction's charge on the insulator.
As with charge on any free node, the observer pairs the unit potentials with :math:`\varepsilon_0 V_i (\nabla_h \cdot \boldsymbol{E})_i` on the free nodes, which includes the face charge that no particle carries, and with :math:`q_i` on the fixed nodes; the capacitance matrix is calibrated with the same pairing.
A conductor may end on the insulator, for example a rod standing on an insulating end face; it is clamped like any other.
A PEC plate inside the insulator area (not joined to the outer wall along the face) would float, and aborts.

**Voltage mode.**
:math:`E_r` on the whole face is prescribed (zero on its PEC part), so the unit potentials are zero on the face, as on a PEC face.
The prescribed field gives the face a potential :math:`\phi_b = \int_{r_b}^{r_\mathrm{wall}} E_r\, dr`, which induces charge on the conductors.
By reciprocity this charge is :math:`\sum_b \phi_b\, \varepsilon_0 A_b E_{z,k}(b)` over the face nodes :math:`b`, with :math:`E_{z,k}` the unit field in the first cell; the observer adds it to the plasma-induced charge :math:`Q_{g,k}` at every step, from the live :math:`E_r` on the face, so a time-dependent drive is followed.
A conductor that touches the face inward of the outermost gap is at the potential the gap sets (the gap acts as an ideal voltage source), so it cannot be clamped, and the setup aborts.

A changing drive also excites electromagnetic modes, which in a closed, lossless domain do not decay; the clamp holds the conductors' charge coordinate through them, while a line integral of :math:`E_r` oscillates about the target.
``voltage_clamp_solve_grounded`` does not include the face charge or the drive.

**Symmetry plane.**
A PMC z face with reflecting particles is a mirror plane: the domain is half of a z-symmetric system.
There :math:`E_z` is odd and :math:`E_r` even, so the unit potentials satisfy the mirror (Neumann) condition, and a face node holds half its node volume, the mirror image holding the other half (WarpX folds :math:`\rho` there, doubling it).
A conductor may end on the plane; the capacitance and the charges are those of the simulated half.

What it does not do
-------------------

* The clamp holds the voltages of the *represented* conductors.
  Next to the metal the staircase leaves field-free strips in vacuum, so near-surface forces carry the usual staircase error.
  The reported voltage is the clamp's own charge coordinate; an independent check is the line integral of :math:`E_r` between the conductors.
  That check holds only where the line integral is path-independent: a changing magnetic flux through the area between two paths (:math:`\oint \boldsymbol{E} \cdot d\boldsymbol{l} = -d\Phi_B/dt`) makes them differ, so compare along a path where this flux is negligible.
* With ``pec_insulator`` faces, ``voltage_clamp_solve_grounded`` does not see the charge on current-mode faces or the drive of voltage-mode faces, so it is no independent check there.
* There is no circuit model (no floating electrodes, no series impedance) and no dielectric charging.
* It is available from Python only; there is no inputs-file interface yet.
* Cartesian geometries (XZ, 3D), open (absorbing) field boundaries and PMC faces that absorb particles are not supported yet.
* Each correction costs one charge deposition, one nodal divergence and a few reductions; the unit potentials are solved once, at setup.

Examples and tests
------------------

``Examples/Tests/voltage_clamp`` contains the regression tests:

* vacuum: capacitance matrix against the discrete coaxial formula, static clamped field;
* a coaxial space-charge diode with and without the clamp, including the grounded-charge cross-check;
* the diode on two ranks with the anode joined to the outer wall, listed with potential 0 (and rejected at 100 V);
* checkpoint/restart during emission;
* current-mode ``pec_insulator`` faces, with rod and sleeve standing on both insulators: the vacuum case (the coaxial formula holds with the length extended by one cell, since the insulator conserves its charge with the full node volume) and the diode;
* electrons landing on a current-mode face next to a clamped rod standing on it (two ranks): their charge stays on the face;
* a voltage gap on a ``pec_insulator`` face next to a shortened rod and sleeve (two ranks);
* the upper half of the current-mode coax, with a PMC symmetry plane at the lower face: the vacuum case (length extended by half a cell, from the upper insulator only) and the diode (two ranks).

The physics example :ref:`examples-coaxial-space-charge-diode` runs the diode to steady state and compares it with the Langmuir-Blodgett law.

.. bibliography::
    :keyprefix: vc-
