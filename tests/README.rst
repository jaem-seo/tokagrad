Numerical verification suite
============================

The previous exploratory/regression tests are preserved, including caches, in
``backup/tests_20261125_pre_verification/``. They are not discovered by this suite.
No production physics, input JSON, or plotting script is modified by these tests.

Run all checks from the project root::

    python tests/run_verification.py

The default case is ``inputs/iter_flattop_bgb.json``: the complete configured
10 s simulation, not a shortened smoke test. JAX uses float64. NN fallback is
disabled in memory so missing models cannot silently pass. Typical local CPU
runtime is a few minutes; exact time depends on compilation and the machine.
The runner isolates each category in a subprocess to release compiled graphs.
It saves raw measurements, tolerances, failures, timings, input/physics/test
hashes and a ``summary.json`` under a new ``outputs/verification/<timestamp>/``.
Timestamp labels use Asia/Seoul. Every measurement is computed afresh.

Examples::

    python tests/run_verification.py --suites conservation gradients
    python tests/run_verification.py --input-file inputs/iter_flattop_bgb.json --output-dir outputs/my_verification
    python tests/run_verification.py --suites surrogates --fann-source external_models/fann-2.2.0

An existing nonempty output directory is refused. The runner continues after a
failed category to collect the other results, and returns nonzero for any
failure, error, empty suite, or skipped dependency. A failed check is evidence
to investigate; tolerances must not be loosened merely to obtain a green result.

Direct unittest discovery is also supported::

    python -m unittest discover -s tests -p 'test_*.py' -v

For that form, set ``TOKAGRAD_TEST_INPUT`` and ``TOKAGRAD_TEST_OUTPUT`` to change
the input and report directory. Ordinary unittest treats skipped dependencies
as success; use the strict runner for manuscript verification. Pytest is not
required. Test reports from direct discovery default to outputs/verification/latest.

What is tested
--------------

* ``test_grid_convergence.py``: radial finite-volume Poisson solution
  u=1-rho^2, requiring observed spatial order >1.8; full ITER runs at
  nr=16,32,64,128 (relative to the input nr=32). Poloidal ntheta, dt, all physics
  and duration stay fixed. Te, Ti, ne, current density, and edge-relative psi
  are compared against the finest finite reference, along with final Pfus.
* ``test_timestep_convergence.py``: backward-Euler particle diffusion against
  the exact frozen-coefficient semi-discrete matrix-exponential solution,
  requiring order >0.85; full ITER at dt=0.002,0.001,0.0005,0.00025 s.
  Cached closures retain their physical refresh periods, not the same step
  count. Every-step sources remain every-step. All cases end at the same time.
* ``test_conservation.py``: particle and thermal-energy budgets of production
  kernels, with independently reconstructed source/boundary terms; closed
  boundaries, convection, nonuniform meshes, changing density and volume,
  and the adiabatic V'^(5/3)nT invariant. These are not a claim that the driven
  full ITER simulation is a closed system. Pedestal/feedback/clipping can add
  or remove inventory outside these kernels.
* ``test_gradients.py``: final Pfus derivatives with respect to Ip, Paux and fGW,
  full production rollout with control-dependent initial-state regeneration.
  Central FD resolutions x/dx=1e4,1e5,1e6,1e7 are compared with forward AD.
  Both finest resolutions, for all controls, must satisfy rtol=1e-4, atol=1e-6
  in abs(x/y)*dy/dx. Analytic/unit-scaling checks are included.
* ``test_surrogates.py``: five fresh input markers for QLKNN, TGLF-NN, NEO-NN,
  EPED1-NN, checking every NN output. The latter three use original C/FANN
  float32 versus JAX float64 (rtol=2e-5, atol=2e-6, native output units).
  QLKNN's upstream is already JAX: its test verifies adapter consistency
  (rtol=atol=1e-10), not an independently rewritten network. NEO outputs are
  bootstrap-response coefficients, not neoclassical diffusivities. The raw
  TGLF scan a/LTi=0.5..10 extends beyond its default runtime clipping range.

Acceptance and interpretation
-----------------------------

Integrated grid checks require default/fine-pair relative profile L2 errors
and Pfus errors <=5%; time checks use <=1%. Profile error must also decrease
by at least 20% from the coarsest case to the second-finest, relative to the
finest reference (numerical floor 1e-8). These predeclared engineering gates
do not imply formal or monotonic convergence of the nonlinear coupled model.
The finest reference is not an exact solution. Fixed-dt radial refinement is
not joint space/time refinement, and does not establish poloidal convergence.
Failure can reflect spatial error, time/space coupling, discrete model gates,
or incomplete resolution of a stiff trajectory; it must not be presented as
proof of a specific physics bug without further isolation.

Profiles are compared by interpolating the fine solution onto each coarse
grid, without extrapolation. Te/Ti/ne/j use volume-weighted L2; psi uses radial
trapezoid-weighted L2 after edge-gauge subtraction. Scalar Pfus uses relative
error. Fixed-geometry inventory residual tolerance is 1e-9 of the initial
inventory; algebraic invariant tolerance is 5e-13. Surrogate equivalence and
AD/FD agreement test implementation consistency, not experimental validity.

Native reference dependencies
-----------------------------

The normal project installation and model weights must be available, including
``external_models/neural``. Native tests additionally need a C compiler and
official FANN 2.2.0 sources from https://github.com/libfann/fann/releases/tag/2.2.0.
An unmodified local source copy is preserved at ``external_models/fann-2.2.0``.
Alternatively set ``FANN_SOURCE=/absolute/path/to/fann-2.2.0`` or pass
``--fann-source``. ``CC`` can select the compiler. Each run compiles into a
private temporary directory and records source/network/compiler provenance;
there is no automatic download or precomputed-reference fallback. Missing
dependencies are reported as skipped checks and fail the strict runner.
