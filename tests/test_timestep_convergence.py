"""Time integration verification with physical cache periods held fixed."""
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from verification_common import (load_baseline, record_result, run_final_case,
                                 compare_profiles, timestep_config)
from tokagrad.equilibrium import solve_fixed_boundary_equilibrium
from tokagrad.grid import make_grid_from_config, infer_rho_faces
from tokagrad.solver import (initial_state, semi_implicit_density_update,
                            _centered_transport_tridiagonal_for_conservative_variable,
                            _tridiagonal_to_dense)


PROFILE_RTOL = 0.01
POWER_RTOL = 0.01
MIN_REFINEMENT_IMPROVEMENT = 0.8


class AnalyticTimestepConvergenceTests(unittest.TestCase):
    def test_backward_euler_first_order_against_exact_semidiscrete_solution(self):
        """Freeze geometry/D, and compare to exact exp(L t), eliminating spatial error."""
        machine, actuator, sim = load_baseline()
        state = initial_state(machine, actuator, sim)
        eq = solve_fixed_boundary_equilibrium(state, machine, actuator, sim)
        rho, _, _ = make_grid_from_config(sim.nr, machine.a, sim)
        Vp = eq.dV_drho
        D = jnp.ones_like(rho)
        lower, diag, upper, _ = _centered_transport_tridiagonal_for_conservative_variable(
            rho, D*eq.g1/Vp, jnp.zeros_like(rho), jnp.ones_like(rho), Vp, 0.0)
        matrix = np.asarray(_tridiagonal_to_dense(lower, diag, upper))
        eigenvalues, vectors = np.linalg.eig(matrix)
        self.assertLess(np.max(np.abs(eigenvalues.imag)), 1e-9)
        self.assertLess(np.max(eigenvalues.real), 0.0)
        start = jnp.asarray(1.0-np.asarray(rho)**2)
        duration = 20*sim.dt
        exact_U = vectors @ (np.exp(eigenvalues*duration) * np.linalg.solve(vectors, np.asarray(Vp*start)))
        exact = np.real_if_close(exact_U) / np.asarray(Vp)
        weights = np.asarray(Vp) * np.diff(np.asarray(infer_rho_faces(rho)))
        timesteps, errors = [], []
        for factor in (2., 1., .5, .25):
            dt = sim.dt*factor
            steps = round(duration/dt)
            advance = jax.jit(lambda n: jax.lax.fori_loop(
                0, steps, lambda _, value: semi_implicit_density_update(
                    value, D, jnp.zeros_like(value), rho, machine, sim, 0.0, dt, eq, 0.0), n))
            numerical = np.asarray(advance(start))
            error = np.sqrt(np.sum(weights*(numerical-exact)**2)/np.sum(weights*exact**2))
            timesteps.append(dt)
            errors.append(float(error))
        orders = np.log2(np.asarray(errors[:-1])/errors[1:])
        record_result("timestep", "semidiscrete_diffusion", {
            "dt": timesteps, "duration_s": duration, "relative_L2": errors,
            "observed_orders": orders, "minimum_order": 0.85,
            "scope": "Production implicit density kernel with frozen ITER geometry and D=1; exact linear ODE reference"})
        self.assertTrue(np.all(orders > 0.85), f"Temporal orders {orders}")

    def test_cached_model_refresh_times_are_preserved(self):
        _, _, sim = load_baseline()
        for factor in (2., 1., .5, .25):
            varied = timestep_config(sim, sim.dt*factor)
            self.assertAlmostEqual(varied.dt*varied.n_steps, sim.dt*sim.n_steps, places=12)
            for key in ("equilibrium_skip_steps", "source_skip_steps", "transport_skip_steps", "pedestal_skip_steps"):
                if getattr(sim, key) > 1:
                    self.assertAlmostEqual(getattr(sim, key)*sim.dt, getattr(varied, key)*varied.dt, places=12)
                else:
                    self.assertEqual(getattr(varied, key), 1)


class IntegratedTimestepConvergenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        machine, actuator, sim = load_baseline()
        cls.timesteps = [sim.dt*f for f in (2., 1., .5, .25)]
        cls.cases = []
        for dt in cls.timesteps:
            variant = timestep_config(sim, dt)
            print(f"\nITER timestep case dt={dt}, n_steps={variant.n_steps}", flush=True)
            cls.cases.append(run_final_case(machine, actuator, variant))
        reference = cls.cases[-1]
        cls.errors = [compare_profiles(case, reference) for case in cls.cases[:-1]]
        cls.power_errors = [abs(case["metrics"]["P_fus_MW"] / reference["metrics"]["P_fus_MW"] - 1)
                            for case in cls.cases[:-1]]
        record_result("timestep", "integrated_refinement", {
            "cases": cls.cases, "reference_dt": cls.timesteps[-1],
            "relative_profile_L2": cls.errors, "relative_Pfus_error": cls.power_errors,
            "profile_tolerance": PROFILE_RTOL, "power_tolerance": POWER_RTOL,
            "minimum_refinement_improvement_factor": MIN_REFINEMENT_IMPROVEMENT,
            "scope": "Full configured duration; cached closures keep their physical refresh times, every-step sources remain every-step. Finite reference, not exact."})

    def test_integrated_profiles_improve_with_refinement(self):
        for field in self.errors[0]:
            with self.subTest(profile=field):
                coarse, fine = self.errors[0][field], self.errors[-1][field]
                self.assertLessEqual(fine, max(MIN_REFINEMENT_IMPROVEMENT*coarse, 1e-8),
                                     f"{field}: coarse={coarse}, refined={fine}")
                self.assertLessEqual(fine, PROFILE_RTOL)
        self.assertLessEqual(self.power_errors[-1], POWER_RTOL)

    def test_default_timestep_within_declared_reference_tolerance(self):
        for field, error in self.errors[1].items():
            with self.subTest(profile=field):
                self.assertLessEqual(error, PROFILE_RTOL, f"Default dt {field} error {error}")
        self.assertLessEqual(self.power_errors[1], POWER_RTOL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
