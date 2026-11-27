"""Shared L-H power balance and accepted-step thermal-energy bookkeeping.

The transient option uses a causal backward difference of the accepted
thermal stored energy.  It must not be updated during nonlinear iterations or
when a cached source/pedestal model is merely refreshed.
"""

import jax.numpy as jnp


def lh_effective_power_MW(P_abs_MW, P_rad_MW, sim, dWth_dt_MW=0.0):
    """Return the configured L-H threshold power [MW].

    ``dWth_dt_MW`` is signed: positive thermal-energy accumulation lowers the
    transient separatrix power; cooling increases it.  The old power bases
    deliberately ignore this argument and retain their original behavior.
    """
    basis = sim.pedestal_lh_power_basis
    if basis == "absorbed_heating":
        return P_abs_MW
    if basis == "net_separatrix":
        return jnp.maximum(P_abs_MW - P_rad_MW, 0.0)
    if basis == "net_separatrix_dwdt":
        return jnp.maximum(P_abs_MW - P_rad_MW - dWth_dt_MW, 0.0)
    raise ValueError(
        f"Unknown pedestal_lh_power_basis={basis!r}. "
        'Use "net_separatrix", "absorbed_heating", or "net_separatrix_dwdt".'
    )


def update_thermal_energy_rate(old_state, new_state, machine, sim, dt_s):
    """Attach the accepted-step backward thermal-energy derivative [MW].

    Each energy uses its own saved finite-volume geometry, including density,
    temperature, and volume changes.  For legacy externally supplied states
    lacking per-cell geometry, use the other endpoint's geometry; if neither
    has it, use the diagnostic's analytic-volume fallback.  ``dt_s`` must be
    the actual elapsed step, especially for the adaptive 0.5D model.

    Initial states have a zero rate (no preceding interval).  The returned
    rate is used by the *next* step's L-H gate, avoiding an algebraic loop
    between the gate, pedestal enforcement, and stored-energy change.  No
    gradient is detached, so AD includes this feedback path.
    """
    if sim.pedestal_lh_power_basis != "net_separatrix_dwdt":
        return new_state
    # Local import avoids diagnostics -> lh_power -> diagnostics at import time.
    from .diagnostics import thermal_energy_MJ

    def cell_geometry(state):
        value = jnp.asarray(state.dV_drho_prev)
        return value if value.ndim == 1 and value.size == state.Te.size else None

    old_dV = cell_geometry(old_state)
    new_dV = cell_geometry(new_state)
    if old_dV is None:
        old_dV = new_dV
    if new_dV is None:
        new_dV = old_dV
    W_old = thermal_energy_MJ(old_state, machine, sim, dV_drho=old_dV)
    W_new = thermal_energy_MJ(new_state, machine, sim, dV_drho=new_dV)
    dt = jnp.asarray(dt_s, dtype=new_state.Te.dtype)
    rate = (W_new - W_old) / jnp.maximum(dt, jnp.finfo(dt.dtype).tiny)
    return new_state._replace(dWth_dt_MW=rate)
