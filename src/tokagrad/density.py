"""Density target helpers for Greenwald-based controls.

ActuatorConfig is the owner of density targets.  This module keeps backward
compatibility with older input files that may still contain nbar20/edge_ne20
or SimulationConfig.greenwald_fraction_target.

Reference: [M. Greenwald et al., Nucl. Fusion 28, 2199 (1988)].
Target fractions, edge fractions, and feedback/rescaling laws are TokaGrad
control closures rather than a predictive density-limit model.
"""
from __future__ import annotations

import jax.numpy as jnp
from .grid import infer_rho_faces


def resolve_density_average_basis(sim=None, *, greenwald=False):
    """Select the density convention without changing legacy configurations.

    Explicit ``line``/``volume`` choices apply to all global density closures.
    ``legacy`` keeps volume-based scalings/initialization/rescaling and honors
    the older feedback-only switch for Greenwald controllers and diagnostics.
    These are static configuration choices, not data-dependent JAX branches.
    """
    basis = str(getattr(sim, "density_average_basis", "legacy")).lower()
    if basis == "legacy":
        if not greenwald:
            return "volume"
        basis = str(getattr(sim, "greenwald_feedback_average_basis", "volume")).lower()
        option = "greenwald_feedback_average_basis"
    else:
        option = "density_average_basis"
    if basis in ("volume", "vol", "volume_average", "volume-averaged"):
        return "volume"
    if basis in ("line", "line_average", "line-averaged", "chord", "chord_average"):
        return "line"
    choices = "'legacy', 'volume', or 'line'" if option == "density_average_basis" else "'volume' or 'line'"
    raise ValueError(f"Unknown {option}={basis!r}. Use {choices}.")


def line_average_profile(y, rho):
    """Radial center-chord approximation, sum(y_i*d_rho_i)/sum(d_rho_i).

    This is a JAX-differentiable integral in normalized radius, not an actual
    geometry-dependent chord integral through an EQDSK equilibrium. In general
    rho=sqrt(psi_N) is not proportional to physical distance along a chord.
    """
    rho_f = infer_rho_faces(rho)
    drho = rho_f[1:] - rho_f[:-1]
    return jnp.sum(y * drho) / (jnp.sum(drho) + 1.0e-12)


def greenwald_density_1e20(machine):
    """Greenwald density in units of 1e20 m^-3: Ip[MA] / (pi a^2)."""
    return (machine.Ip / 1.0e6) / (jnp.pi * machine.a**2 + 1.0e-12)


def greenwald_fraction_target(actuator, sim=None):
    if hasattr(actuator, "greenwald_fraction_target"):
        return jnp.asarray(actuator.greenwald_fraction_target)
    if sim is not None and hasattr(sim, "greenwald_fraction_target"):
        return jnp.asarray(sim.greenwald_fraction_target)
    return jnp.asarray(0.9)


def greenwald_edge_density_fraction(actuator, sim=None):
    if hasattr(actuator, "greenwald_edge_density_fraction"):
        return jnp.asarray(actuator.greenwald_edge_density_fraction)
    if sim is not None and hasattr(sim, "greenwald_edge_density_fraction"):
        return jnp.asarray(sim.greenwald_edge_density_fraction)
    return jnp.asarray(0.25)


def target_nbar20(machine, actuator, sim=None):
    if hasattr(actuator, "nbar20") and not hasattr(actuator, "greenwald_fraction_target"):
        return jnp.asarray(actuator.nbar20)
    return greenwald_fraction_target(actuator, sim) * greenwald_density_1e20(machine)


def target_edge_ne20(machine, actuator, sim=None):
    if hasattr(actuator, "edge_ne20") and not hasattr(actuator, "greenwald_edge_density_fraction"):
        return jnp.asarray(actuator.edge_ne20)
    return greenwald_edge_density_fraction(actuator, sim) * target_nbar20(machine, actuator, sim)
