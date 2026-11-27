"""Conservation of the production finite-volume particle and heat kernels.

The default ITER input supplies the mesh, equilibrium metrics, initial profiles,
and timestep.  Controlled sources/transport coefficients isolate the numerical
budgets: this is NOT a claim that the heated, radiating, feedback/pedestal-driven
full ITER simulation is a closed system.  No physics or input file is modified.

For fixed geometry the budgets are N = integral(n V' d rho) and
W = 3/2 integral(n T V' d rho).  A prescribed edge admits a measured boundary
flux.  For changing geometry the local heat invariant is V'^(5/3) n T, not W:
adiabatic expansion does work and therefore changes thermal energy.

Tolerances are fixed before calculation: 1e-9 of the initial inventory for
transport budgets, and 5e-13 for algebraic invariants.  The transport tolerance
allows the production kernels' 1e-12 regularization of cell widths/distances;
tests integrate with physical cell widths rather than hiding that regularizer.
"""
from __future__ import annotations

from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tests"))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from verification_common import load_baseline, record_result
from tokagrad.equilibrium import solve_fixed_boundary_equilibrium
from tokagrad.grid import infer_rho_faces
from tokagrad.solver import (
    finite_volume_flux_divergence,
    initial_state,
    semi_implicit_density_update,
    semi_implicit_heat_update,
)

BUDGET_RTOL = 1e-9
INVARIANT_RTOL = 5e-13
N20_TO_M3 = 1e20
KEV_TO_J = 1.602176634e-16


class ConservationTests(unittest.TestCase):
    """Fixed, source/boundary, and moving-volume discrete conservation checks."""

    @classmethod
    def setUpClass(cls):
        cls.machine, cls.actuator, cls.sim = load_baseline()
        cls.state = initial_state(cls.machine, cls.actuator, cls.sim)
        cls.eq = solve_fixed_boundary_equilibrium(
            cls.state, cls.machine, cls.actuator, cls.sim
        )

    def geometry(self, nonuniform=False):
        # Re-sampling the same metrics isolates mesh conservation from the
        # equilibrium reconstruction.  This is a kernel test, not a new EQDSK.
        rho = self.eq.rho
        if nonuniform:
            rho = ((jnp.arange(rho.size, dtype=rho.dtype) + 0.5) / rho.size) ** 1.35
        interp = lambda x: jnp.interp(rho, self.eq.rho, x)
        eq = SimpleNamespace(
            rho=rho,
            dV_drho=interp(self.eq.dV_drho),
            g0=interp(self.eq.g0),
            g1=interp(self.eq.g1),
        )
        return eq, interp(self.state.ne20), interp(self.state.Te)

    def check_budget(self, name, initial, final, expected_change, **details):
        initial, final, expected_change = map(float, (initial, final, expected_change))
        actual_change = final - initial
        relative_residual = abs(actual_change - expected_change) / max(abs(initial), 1e-30)
        record_result("conservation", name, {
            "initial_inventory": initial,
            "final_inventory": final,
            "actual_change": actual_change,
            "expected_source_and_boundary_change": expected_change,
            "relative_residual": relative_residual,
            "tolerance": BUDGET_RTOL,
            "passed": bool(np.isfinite(relative_residual) and relative_residual < BUDGET_RTOL),
            "scope": "isolated production kernel, not full heated ITER conservation",
            **details,
        })
        self.assertTrue(np.isfinite(relative_residual))
        self.assertLess(relative_residual, BUDGET_RTOL, name)

    def check_invariant(self, name, actual, expected, **details):
        actual, expected = np.asarray(actual), np.asarray(expected)
        relative_error = float(np.max(np.abs(actual - expected) / np.maximum(np.abs(expected), 1e-30)))
        record_result("conservation", name, {
            "max_pointwise_relative_error": relative_error,
            "tolerance": INVARIANT_RTOL,
            "passed": bool(np.isfinite(relative_error) and relative_error < INVARIANT_RTOL),
            **details,
        })
        self.assertTrue(np.isfinite(relative_error))
        self.assertLess(relative_error, INVARIANT_RTOL, name)

    def test_closed_particle_diffusion_and_convection(self):
        for nonuniform in (False, True):
            with self.subTest(nonuniform=nonuniform):
                eq, density, _ = self.geometry(nonuniform)
                rho, vp = eq.rho, eq.dV_drho
                weights = vp * jnp.diff(infer_rho_faces(rho))
                diffusion = (0.4 + rho**2).at[-1].set(0.0)
                velocity = (-0.02 * rho).at[-1].set(0.0)
                final = density
                for _ in range(10):
                    final = semi_implicit_density_update(
                        final, diffusion, jnp.zeros_like(rho), rho,
                        self.machine, self.sim, density[-1], self.sim.dt,
                        eq, 0.0, V_e=velocity,
                    )
                self.assertGreater(float(jnp.max(jnp.abs(final - density))), 1e-8)
                self.assertTrue(bool(jnp.all(final > 0)))
                self.check_budget(
                    f"closed_particle_nonuniform_{nonuniform}",
                    N20_TO_M3 * jnp.sum(weights * density),
                    N20_TO_M3 * jnp.sum(weights * final), 0.0,
                    unit="particles", steps=10, dt=self.sim.dt,
                    closed_boundary="Dn[-1] = V_e[-1] = 0; axis no flux",
                )

    def test_particle_source_and_edge_flux_budget(self):
        for nonuniform in (False, True):
            for dt in (self.sim.dt, 10 * self.sim.dt):
                with self.subTest(nonuniform=nonuniform, dt=dt):
                    eq, density, _ = self.geometry(nonuniform)
                    rho, vp = eq.rho, eq.dV_drho
                    drho = jnp.diff(infer_rho_faces(rho))
                    diffusion = 0.4 + rho**2
                    velocity = -0.02 * rho
                    source = 0.2 + 0.1 * rho
                    edge = 0.7 * density[-1]
                    final = semi_implicit_density_update(
                        density, diffusion, source, rho, self.machine, self.sim,
                        edge, dt, eq, 0.0, V_e=velocity,
                    )
                    # Independent physical boundary-flux reconstruction.  The
                    # positive sign is inward/net inventory gain, not outward.
                    A = diffusion[-1] * eq.g1[-1] / vp[-1]
                    B = eq.g0[-1] * velocity[-1]
                    boundary = A * (edge - final[-1]) / (1 - rho[-1] + 1e-12)
                    boundary -= B * (edge + final[-1]) / 2
                    source_rate = jnp.sum(vp * source * drho)
                    self.check_budget(
                        f"particle_source_edge_nonuniform_{nonuniform}_dt_{dt:g}",
                        N20_TO_M3 * jnp.sum(vp * density * drho),
                        N20_TO_M3 * jnp.sum(vp * final * drho),
                        N20_TO_M3 * dt * (source_rate + boundary),
                        unit="particles", dt=dt,
                        source_rate_per_s=float(N20_TO_M3 * source_rate),
                        inward_edge_rate_per_s=float(N20_TO_M3 * boundary),
                    )

    def test_closed_thermal_diffusion_conserves_energy(self):
        for nonuniform in (False, True):
            with self.subTest(nonuniform=nonuniform):
                eq, density, temperature = self.geometry(nonuniform)
                rho, vp = eq.rho, eq.dV_drho
                weights = vp * jnp.diff(infer_rho_faces(rho))
                chi = (0.5 + rho).at[-1].set(0.0)
                q_conv = (0.01 * rho).at[-1].set(0.0)
                final = temperature
                for _ in range(10):
                    final = semi_implicit_heat_update(
                        final, chi, density, jnp.zeros_like(rho), rho,
                        self.machine, self.sim, temperature[-1], self.sim.dt,
                        eq, 0.0, q_conv=q_conv,
                    )
                self.assertGreater(float(jnp.max(jnp.abs(final - temperature))), 1e-8)
                factor = 1.5 * N20_TO_M3 * KEV_TO_J
                self.check_budget(
                    f"closed_heat_nonuniform_{nonuniform}",
                    factor * jnp.sum(weights * density * temperature),
                    factor * jnp.sum(weights * density * final), 0.0,
                    unit="J", steps=10, dt=self.sim.dt,
                    closed_boundary="chi[-1] = q_conv[-1] = 0; axis no flux",
                )

    def test_heat_source_edge_flux_and_density_change_budget(self):
        for nonuniform in (False, True):
            for dt in (self.sim.dt, 10 * self.sim.dt):
                with self.subTest(nonuniform=nonuniform, dt=dt):
                    eq, density, temperature = self.geometry(nonuniform)
                    rho, vp = eq.rho, eq.dV_drho
                    drho = jnp.diff(infer_rho_faces(rho))
                    density_new = density * (1 + 0.03 * (1 - rho**2))
                    chi, q_conv = 0.5 + rho, 0.01 * rho
                    source = 0.8 * (1 - 0.5 * rho)
                    edge = 0.7 * temperature[-1]
                    final = semi_implicit_heat_update(
                        temperature, chi, density, source, rho,
                        self.machine, self.sim, edge, dt, eq, 0.0,
                        q_conv=q_conv, n20_old=density, n20_new=density_new,
                    )
                    A = chi[-1] * density[-1] * eq.g1[-1] / vp[-1]
                    B = eq.g0[-1] * q_conv[-1]
                    boundary = A * (edge - final[-1]) / (1 - rho[-1] + 1e-12)
                    boundary -= B * (edge + final[-1]) / 2
                    source_rate = 1.5 * jnp.sum(vp * density * source * drho)
                    conversion = N20_TO_M3 * KEV_TO_J
                    self.check_budget(
                        f"heat_source_edge_density_nonuniform_{nonuniform}_dt_{dt:g}",
                        1.5 * conversion * jnp.sum(vp * density * temperature * drho),
                        1.5 * conversion * jnp.sum(vp * density_new * final * drho),
                        conversion * dt * (source_rate + boundary),
                        unit="J", dt=dt,
                        source_power_W=float(conversion * source_rate),
                        inward_edge_power_W=float(conversion * boundary),
                        density_changed=True,
                    )

    def test_moving_volume_particle_invariant(self):
        eq, density, _ = self.geometry(True)
        vp_old = eq.dV_drho
        expansion = 1.1 + 0.03 * eq.rho
        vp_new = vp_old * expansion
        eq_new = SimpleNamespace(**{**vars(eq), "dV_drho": vp_new})
        zero = jnp.zeros_like(density)
        final = semi_implicit_density_update(
            density, zero, zero, eq.rho, self.machine, self.sim,
            density[-1], self.sim.dt, eq_new, 0.0, dV_drho_old=vp_old,
        )
        self.check_invariant(
            "moving_volume_particle_N", vp_new * final, vp_old * density,
            invariant="V'_new n_new = V'_old n_old; zero source/flux/Phi-dot",
        )

    def test_adiabatic_heat_invariant_and_expansion_work(self):
        eq, density, temperature = self.geometry(True)
        vp_old = eq.dV_drho
        expansion = 1.2
        vp_new, density_new = expansion * vp_old, density / expansion
        eq_new = SimpleNamespace(**{**vars(eq), "dV_drho": vp_new})
        zero = jnp.zeros_like(density)
        final = semi_implicit_heat_update(
            temperature, zero, density, zero, eq.rho, self.machine,
            self.sim, temperature[-1], self.sim.dt, eq_new, 0.0,
            n20_old=density, n20_new=density_new, dV_drho_old=vp_old,
        )
        self.check_invariant(
            "adiabatic_local_heat_U", vp_new**(5 / 3) * density_new * final,
            vp_old**(5 / 3) * density * temperature,
            invariant="V'^(5/3) n T; not total thermal energy",
        )
        drho = jnp.diff(infer_rho_faces(eq.rho))
        energy_ratio = jnp.sum(vp_new * density_new * final * drho) / jnp.sum(
            vp_old * density * temperature * drho
        )
        self.check_invariant(
            "adiabatic_expansion_energy", energy_ratio, expansion**(-2 / 3),
            expectation="W_new/W_old = expansion^(-2/3); adiabatic work",
            volume_expansion=expansion,
        )

    def test_explicit_flux_divergence_telescopes(self):
        eq, _, _ = self.geometry(True)
        rho, vp = eq.rho, eq.dV_drho
        faces = infer_rho_faces(rho)
        flux = (0.1 * jnp.sin(4 * faces) + 0.3 * faces).at[0].set(0)
        rate = finite_volume_flux_divergence(
            flux, rho, self.machine.a, dV_drho=vp
        )
        integrated_rate = jnp.sum(vp * jnp.diff(faces) * rate)
        expected = vp[0] * flux[0] - vp[-1] * flux[-1]
        self.check_invariant(
            "explicit_flux_divergence", integrated_rate, expected,
            identity="integral(V'*(-div F)*d rho) = V'_axis F_axis - V'_edge F_edge",
            nonuniform_mesh=True,
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
