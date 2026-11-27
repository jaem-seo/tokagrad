"""Radial-grid verification: analytic diffusion and the full ITER rollout.

The integrated acceptance criterion is an engineering check, not an assertion
of formal second-order accuracy for the NN/pedestal/limiter coupled system.
"""
from dataclasses import replace
import unittest

import jax.numpy as jnp
import numpy as np

from verification_common import (load_baseline, record_result, run_final_case,
                                 compare_profiles)
from tokagrad.grid import make_grid
from tokagrad.solver import diffusion_tridiagonal_and_edge_source, solve_tridiagonal


# Declared before measurements; do not loosen these to hide a failed case.
PROFILE_RTOL = 0.05
POWER_RTOL = 0.05
MIN_REFINEMENT_IMPROVEMENT = 0.8


class AnalyticGridConvergenceTests(unittest.TestCase):
    def test_cylindrical_poisson_second_order(self):
        """-div(grad u)=4/a², u(1)=0, u'(0)=0 has u=1-rho²."""
        machine, _, _ = load_baseline()
        grids, errors = [16, 32, 64, 128], []
        for nr in grids:
            rho, _, _ = make_grid(nr, machine.a)
            lower, diag, upper, boundary = diffusion_tridiagonal_and_edge_source(
                jnp.ones(nr), rho, machine.a, 0.0)
            numerical = solve_tridiagonal(-lower, -diag, -upper,
                                          jnp.full(nr, 4.0 / machine.a**2) + boundary)
            exact = 1.0 - np.asarray(rho)**2
            w = np.asarray(rho)
            errors.append(float(np.sqrt(np.sum(w*(np.asarray(numerical)-exact)**2) / np.sum(w*exact**2))))
        orders = np.log2(np.asarray(errors[:-1]) / errors[1:])
        record_result("grid", "analytic_poisson", {"nr": grids, "relative_L2": errors,
                      "observed_orders": orders, "minimum_order": 1.8,
                      "scope": "Uniform circular-grid FV diffusion kernel, analytic steady solution"})
        self.assertTrue(np.all(orders > 1.8), f"Spatial orders {orders}")
        self.assertLess(errors[-1], 1e-3)


class IntegratedGridConvergenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        machine, actuator, sim = load_baseline()
        if sim.nr < 8 or sim.nr % 2:
            raise ValueError("Grid verification requires even baseline nr >= 8")
        cls.grids = [sim.nr//2, sim.nr, sim.nr*2, sim.nr*4]
        cls.cases = []
        for nr in cls.grids:
            print(f"\nITER grid case nr={nr}, dt={sim.dt}, n_steps={sim.n_steps}", flush=True)
            cls.cases.append(run_final_case(machine, actuator, replace(sim, nr=nr)))
        reference = cls.cases[-1]
        cls.errors = [compare_profiles(case, reference) for case in cls.cases[:-1]]
        cls.power_errors = [abs(case["metrics"]["P_fus_MW"] / reference["metrics"]["P_fus_MW"] - 1)
                            for case in cls.cases[:-1]]
        record_result("grid", "integrated_refinement", {
            "cases": cls.cases, "reference_nr": cls.grids[-1],
            "relative_profile_L2": cls.errors, "relative_Pfus_error": cls.power_errors,
            "profile_tolerance": PROFILE_RTOL, "power_tolerance": POWER_RTOL,
            "minimum_refinement_improvement_factor": MIN_REFINEMENT_IMPROVEMENT,
            "scope": "Radial nr only; ntheta, timestep, caches, models and duration unchanged. Reference is finite, not exact.",
            "comparison": "Fine solution interpolated to each coarse grid; volume-weighted Te/Ti/ne; gauge-fixed psi radial RMS"})

    def test_integrated_profiles_improve_with_refinement(self):
        for field in self.errors[0]:
            with self.subTest(profile=field):
                coarse, fine = self.errors[0][field], self.errors[-1][field]
                self.assertLessEqual(fine, max(MIN_REFINEMENT_IMPROVEMENT*coarse, 1e-8),
                                     f"{field}: coarse={coarse}, refined={fine}")
                self.assertLessEqual(fine, PROFILE_RTOL, f"{field} finest-pair mismatch {fine}")
        self.assertLessEqual(self.power_errors[-1], POWER_RTOL)

    def test_default_grid_within_declared_reference_tolerance(self):
        for field, error in self.errors[1].items():
            with self.subTest(profile=field):
                self.assertLessEqual(error, PROFILE_RTOL, f"Default nr {field} error {error}")
        self.assertLessEqual(self.power_errors[1], POWER_RTOL)


if __name__ == "__main__":
    unittest.main(verbosity=2)
