"""Full-rollout AD versus finite-difference verification.

The default is the unmodified ITER BgB input, including its full duration and
nonsmooth production physics. Every perturbed control vector reconstructs the
initial state. Objective weights and constraint penalties are deliberately not
part of the physical final-fusion-power derivative checked here.

Run: python -m unittest discover -s tests -p 'test_gradients.py' -v
"""
from __future__ import annotations

import time
import unittest

from verification_common import load_baseline, record_result

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from tokagrad.controls import apply_control_vector, pytree_configs_from_legacy
from tokagrad.equilibrium import get_cached_geqdsk_surfaces
from tokagrad.optim_differentiable import differentiable_metrics
from tokagrad.solver import initial_state, simulate_final_dynamic_jit


CONTROLS = ("Ip_MA", "P_aux_MW", "greenwald_fraction_target")
FD_RESOLUTIONS = np.asarray([1.0e4, 1.0e5, 1.0e6, 1.0e7])
# Fixed in advance: every control must pass at BOTH smallest perturbations.
# The coarser points expose branch crossings/truncation rather than being
# silently dropped, and are recorded even when an assertion subsequently fails.
NORMALIZED_RTOL = 1.0e-4
NORMALIZED_ATOL = 1.0e-6


def normalized_derivative(derivative, controls, value):
    """Return |x/y| dy/dx without discarding the sign of the derivative."""
    controls = np.asarray(controls, dtype=np.float64)
    value = float(value)
    if (not np.isfinite(value) or value == 0.0
            or not np.all(np.isfinite(controls))):
        raise ValueError("Normalization requires finite controls and nonzero finite output")
    return np.asarray(derivative, dtype=np.float64) * np.abs(controls / value)


def central_difference(plus, minus, step):
    """Second-order central finite difference in physical control units."""
    step = float(step)
    if not np.isfinite(step) or step <= 0.0:
        raise ValueError("Finite-difference step must be positive and finite")
    return (np.asarray(plus) - np.asarray(minus)) / (2.0 * step)


def final_fusion_power_function(machine, actuator, sim):
    """Use the production rollout/metrics path without optimizer transforms."""
    base_machine, base_actuator = pytree_configs_from_legacy(machine, actuator)

    def final_fusion_power(x):
        run_machine, run_actuator, run_sim = apply_control_vector(
            x, base_machine, base_actuator, sim, names=CONTROLS
        )
        state0 = initial_state(run_machine, run_actuator, run_sim)
        final = simulate_final_dynamic_jit(
            run_machine, run_actuator, run_sim, state0=state0
        )
        return differentiable_metrics(final, run_machine, run_actuator, run_sim)["P_fus_MW"]

    return final_fusion_power


class GradientFormulaTests(unittest.TestCase):
    def test_normalization_preserves_sign_and_uses_absolute_scale(self):
        np.testing.assert_allclose(
            normalized_derivative([3.0, -4.0], [2.0, -5.0], -10.0),
            [0.6, -2.0], rtol=0.0, atol=1.0e-15,
        )
        for invalid_value in (0.0, np.nan, np.inf):
            with self.subTest(value=invalid_value), self.assertRaises(ValueError):
                normalized_derivative([1.0], [1.0], invalid_value)

    def test_central_difference_rejects_invalid_steps(self):
        for invalid_step in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(step=invalid_step), self.assertRaises(ValueError):
                central_difference(2.0, 1.0, invalid_step)

    def test_central_difference_has_second_order_convergence(self):
        # Cubic has exactly h^2 central-difference truncation error, so this
        # independently tests the denominator and physical perturbation size.
        x = 2.0
        steps = np.asarray([0.1, 0.05, 0.025])
        numerical = np.asarray([
            central_difference((x+h)**3, (x-h)**3, h) for h in steps
        ])
        errors = np.abs(numerical - 3.0*x*x)
        np.testing.assert_allclose(errors[:-1] / errors[1:], 4.0, rtol=1.0e-8)


class FullRolloutGradientTests(unittest.TestCase):
    def test_final_pfus_ad_matches_fd_for_all_controls(self):
        start = time.perf_counter()
        machine, actuator, sim = load_baseline()
        self.assertEqual(sim.simulation_model, "1.5d",
                         "This test targets the full 1.5D production solver")
        self.assertFalse(sim.differentiable_smooth_mode,
                         "This test must not replace production branches by AD smoothing")
        if sim.equilibrium_model == "geqdsk_prescribed":
            get_cached_geqdsk_surfaces(sim.geqdsk_path, machine, sim)
        x0 = np.asarray([
            float(machine.Ip) / 1.0e6,
            float(actuator.P_aux_MW),
            float(actuator.greenwald_fraction_target),
        ], dtype=np.float64)
        self.assertTrue(np.all(x0 > 0.0), "x/dx resolution requires positive controls")
        function = final_fusion_power_function(machine, actuator, sim)
        value_fn = jax.jit(function)
        ad_fn = jax.jit(jax.jacfwd(function))
        y0 = float(value_fn(jnp.asarray(x0)))
        self.assertTrue(np.isfinite(y0) and y0 > 0.0, f"Invalid baseline Pfus: {y0}")
        ad_raw = np.asarray(ad_fn(jnp.asarray(x0)))
        self.assertEqual(ad_raw.dtype, np.dtype("float64"))
        self.assertTrue(np.all(np.isfinite(ad_raw)))
        ad_normalized = normalized_derivative(ad_raw, x0, y0)
        print(f"\nPfus={y0:.9g} MW; AD |x/y|dy/dx={ad_normalized}", flush=True)

        raw = np.empty((len(FD_RESOLUTIONS), len(CONTROLS)))
        plus = np.empty_like(raw)
        minus = np.empty_like(raw)
        steps = x0[None, :] / FD_RESOLUTIONS[:, None]
        for ri, resolution in enumerate(FD_RESOLUTIONS):
            for ci in range(len(CONTROLS)):
                h = steps[ri, ci]
                xp, xm = x0.copy(), x0.copy()
                xp[ci] += h
                xm[ci] -= h
                self.assertNotEqual(xp[ci], xm[ci], "FD interval below input precision")
                plus[ri, ci] = float(value_fn(jnp.asarray(xp)))
                minus[ri, ci] = float(value_fn(jnp.asarray(xm)))
                raw[ri, ci] = central_difference(plus[ri, ci], minus[ri, ci], h)
            print(f"FD x/dx={resolution:.0e}: "
                  f"{normalized_derivative(raw[ri], x0, y0)}", flush=True)

        normalized = normalized_derivative(raw, x0, y0)
        errors = np.abs(normalized - ad_normalized[None, :])
        limits = NORMALIZED_ATOL + NORMALIZED_RTOL * np.abs(ad_normalized)
        # No best-resolution selection: both prescribed finest rows must pass.
        passed = bool(np.all(np.isfinite(raw)) and np.all(errors[-2:] <= limits))
        record_result("gradients", "final_pfus_ad_vs_fd", {
            "passed": passed,
            "metric": "P_fus_MW",
            "control_names": CONTROLS,
            "control_units": ["MA", "MW", "dimensionless"],
            "control_values": x0,
            "baseline_value": y0,
            "jax_enable_x64": bool(jax.config.jax_enable_x64),
            "jax_version": jax.__version__,
            "devices": [str(device) for device in jax.devices()],
            "ad_method": "jax.jacfwd",
            "normalization": "abs(x0/Pfus0) * dPfus/dx",
            "scope": "Full configured final-state Pfus; no weights or penalties; reinitialized per control",
            "simulation_duration_s": float(sim.dt) * int(sim.n_steps),
            "n_steps": sim.n_steps,
            "dt_s": sim.dt,
            "nr": sim.nr,
            "differentiable_smooth_mode": sim.differentiable_smooth_mode,
            "fd_resolutions": FD_RESOLUTIONS,
            "fd_steps": steps,
            "fd_plus_values": plus,
            "fd_minus_values": minus,
            "ad_raw": ad_raw,
            "fd_raw": raw,
            "ad_normalized": ad_normalized,
            "fd_normalized": normalized,
            "normalized_absolute_errors": errors,
            "normalized_relative_errors": errors / np.maximum(np.abs(ad_normalized), 1.0e-30),
            "acceptance": {
                "rule": "Every control at both fixed resolutions 1e6 and 1e7 must pass",
                "normalized_rtol": NORMALIZED_RTOL,
                "normalized_atol": NORMALIZED_ATOL,
                "normalized_absolute_error_limits": limits,
            },
            "wall_time_seconds": time.perf_counter() - start,
        })
        self.assertTrue(np.all(np.isfinite(raw)), "Nonfinite finite-difference derivative")
        for ri in (-2, -1):
            for ci, control in enumerate(CONTROLS):
                with self.subTest(control=control, resolution=FD_RESOLUTIONS[ri]):
                    np.testing.assert_allclose(
                        normalized[ri, ci], ad_normalized[ci],
                        rtol=NORMALIZED_RTOL, atol=NORMALIZED_ATOL,
                        err_msg="AD/FD disagreement; inspect saved full resolution sweep",
                    )
                    np.testing.assert_allclose(
                        raw[ri, ci], ad_raw[ci], rtol=NORMALIZED_RTOL,
                        atol=NORMALIZED_ATOL / abs(x0[ci] / y0),
                        err_msg="Raw physical-units AD/FD mismatch",
                    )


if __name__ == "__main__":
    unittest.main()
