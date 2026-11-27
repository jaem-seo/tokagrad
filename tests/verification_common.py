"""Shared configuration and auditable output for numerical verification.

Inputs and physics modules are read-only. Set TOKAGRAD_TEST_INPUT to run a
different fixed-actuator case; the default is the unmodified ITER BgB case.
"""
from __future__ import annotations

from dataclasses import asdict, replace
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "inputs/iter_flattop_bgb.json"
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("MPLCONFIGDIR", "/tmp/tokagrad_mpl_cache")

import jax
jax.config.update("jax_enable_x64", True)
import numpy as np


def input_path():
    return Path(os.environ.get("TOKAGRAD_TEST_INPUT", DEFAULT_INPUT)).resolve()


@lru_cache(maxsize=None)
def _load(path):
    from tokagrad.input_config import load_static_input
    raw = json.loads(Path(path).read_text())
    if "waveform" in raw:
        raise ValueError("Verification requires a fixed-actuator input")
    m, a, s = load_static_input(path)
    # A missing NN must be an error, never a silently substituted transport model.
    s = replace(s, fusion_surrogates_fail_mode="raise", neonn_fail_mode="raise")
    if s.simulation_model != "1.5d":
        raise ValueError("Verification requires the 1.5D model")
    return m, a, s


def load_baseline():
    return _load(str(input_path()))


def json_default(value):
    if isinstance(value, (np.ndarray, jax.Array)):
        return np.asarray(value).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


def record_result(category, name, payload):
    """Write measurements before assertions, so failures retain their evidence."""
    output = Path(os.environ.get("TOKAGRAD_TEST_OUTPUT", ROOT / "outputs/verification/latest"))
    output.mkdir(parents=True, exist_ok=True)
    safe = lambda s: re.sub(r"[^A-Za-z0-9_.-]+", "_", str(s))
    target = output / f"{safe(category)}__{safe(name)}.json"
    p = input_path()
    data = {"category": category, "name": name, "input_file": str(p),
            "input_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            "jax_version": jax.__version__, "jax_enable_x64": jax.config.x64_enabled,
            "measurements": payload}
    temporary = target.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(data, indent=2, default=json_default, allow_nan=False) + "\n")
    temporary.replace(target)
    return target


def timestep_config(sim, dt):
    """Refine time while preserving the physical cadence of cached closures.

    Models evaluated every step remain evaluated every step. For cached models,
    require exact commensurability instead of silently rounding their cadence.
    """
    duration = sim.dt * sim.n_steps
    steps = round(duration / dt)
    if steps < 1 or not np.isclose(steps * dt, duration, rtol=1e-12, atol=1e-12):
        raise ValueError("Timestep must divide the configured final time exactly")
    changes = {"dt": float(dt), "n_steps": steps, "end_time_s": duration}
    for key in ("equilibrium_skip_steps", "source_skip_steps",
                "transport_skip_steps", "pedestal_skip_steps"):
        old = max(int(getattr(sim, key)), 1)
        if old == 1:
            changes[key] = 1
        else:
            ratio = old * sim.dt / dt
            period = round(ratio)
            if period < 1 or not np.isclose(period, ratio, rtol=1e-12, atol=1e-12):
                raise ValueError(f"{key} cadence is not commensurate with dt={dt}")
            changes[key] = period
    return replace(sim, **changes)


def run_final_case(machine, actuator, sim):
    """Compute an actual final state, retaining profiles and final observables."""
    from tokagrad.controls import pytree_configs_from_legacy
    from tokagrad.current import current_components_from_state
    from tokagrad.equilibrium import solve_fixed_boundary_equilibrium
    from tokagrad.grid import make_grid_from_config, infer_rho_faces
    from tokagrad.optim_differentiable import differentiable_metrics
    from tokagrad.solver import initial_state, simulate_final_dynamic_jit
    start = time.perf_counter()
    m, a = pytree_configs_from_legacy(machine, actuator)
    state0 = initial_state(m, a, sim)
    final = simulate_final_dynamic_jit(m, a, sim, state0=state0)
    jax.block_until_ready(final.Te)
    eq = solve_fixed_boundary_equilibrium(final, m, a, sim)
    rho, _, _ = make_grid_from_config(sim.nr, m.a, sim)
    rho = np.asarray(rho)
    faces = np.asarray(infer_rho_faces(rho))
    metrics = differentiable_metrics(final, m, a, sim)
    profiles = {"Te_keV": np.asarray(final.Te), "Ti_keV": np.asarray(final.Ti),
                "ne20": np.asarray(final.ne20),
                "j_total_A_m2": np.asarray(current_components_from_state(
                    jax.numpy.asarray(rho), final, m, a, sim, eq=eq)[-1])}
    # Psi is only defined up to an additive gauge. Compare edge-relative values.
    psi = np.asarray(final.psi_ind)
    psi_rho = faces if len(psi) == len(faces) else rho
    profiles["psi_relative"] = psi - psi[-1]
    if not all(np.isfinite(v).all() for v in profiles.values()):
        raise FloatingPointError("Nonfinite final profile")
    return {"nr": sim.nr, "dt": sim.dt, "n_steps": sim.n_steps,
            "time_s": sim.dt * sim.n_steps, "rho": rho, "rho_psi": psi_rho,
            "weights": np.asarray(eq.dV_drho) * np.diff(faces),
            "profiles": profiles,
            "metrics": {k: float(metrics[k]) for k in ("P_fus_MW", "Q", "beta_N")},
            "cadence_steps": {k: getattr(sim, k) for k in (
                "equilibrium_skip_steps", "source_skip_steps", "transport_skip_steps", "pedestal_skip_steps")},
            "wall_time_seconds": time.perf_counter() - start}


def compare_profiles(candidate, reference):
    """Weighted relative L2 on common interior cell centers, no extrapolation.

    Fine-grid reference is interpolated to candidate centers. Psi is gauge-fixed
    and compared on its own grid with radial trapezoid weights.
    """
    errors = {}
    for field, value in candidate["profiles"].items():
        psi = field == "psi_relative"
        x = candidate["rho_psi" if psi else "rho"]
        xr = reference["rho_psi" if psi else "rho"]
        mask = (x >= xr[0]) & (x <= xr[-1])
        truth = np.interp(x[mask], xr, reference["profiles"][field])
        if psi:
            coordinates = x[mask]
            intervals = np.diff(coordinates)
            weights = 0.5 * (np.r_[intervals[0], intervals] + np.r_[intervals, intervals[-1]])
            weights[[0, -1]] *= 0.5
        else:
            weights = candidate["weights"][mask]
        error = value[mask] - truth
        denominator = np.sum(weights * truth**2)
        errors[field] = float(np.sqrt(np.sum(weights * error**2) / max(denominator, 1e-30)))
    return errors
