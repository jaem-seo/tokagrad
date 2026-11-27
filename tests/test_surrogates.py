"""Fresh original/JAX surrogate equivalence checks at the ITER baseline.

These test numerical implementation equivalence, not agreement with the parent
physics solvers or experiments. QLKNN's upstream implementation is already JAX;
its test checks adapter consistency. NEO-NN returns bootstrap-response
coefficients, not independently validated neoclassical diffusivities.

Native checks need a C compiler, ``external_models/neural``, and an unpacked
official FANN 2.2.0 source tree. Set ``FANN_SOURCE=/path/to/fann-2.2.0`` (and
optionally ``CC=cc``). Local external_models/fann-2.2.0 and /tmp/fann-2.2.0
are also recognized. Missing dependencies are explicit unittest skips; the
strict verification runner must treat those as incomplete verification.
No saved prediction is used as the reference, and no download is performed.
"""
from __future__ import annotations

from functools import lru_cache
import importlib.metadata
import inspect
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import jax
import jax.numpy as jnp
import numpy as np

from verification_common import DEFAULT_INPUT, ROOT, load_baseline, record_result

sys.path.insert(0, str(ROOT / "scripts"))
from run_appendix_neural_scans import (
    beta_normalized_total,
    build_eped1nn_input,
    build_neonn_features,
    build_tglfnn_features,
    compile_native,
    initial_state,
    load_brainfuse_ensemble,
    load_neonn_ensemble,
    load_tglfnn_ensemble,
    make_grid_from_config,
    pedestal_pressure_height_from_alpha,
    pedestal_top_density20_from_profile,
    run_scan as run_native_scan,
    sha256,
    solve_fixed_boundary_equilibrium,
)
from tokagrad.qlknn_adapter import (
    QLKNN_INPUT_NAMES,
    build_qlknn_features,
    clip_inputs_to_qlknn_ranges,
    load_fusion_surrogates_qlknn_model,
    predict_fusion_surrogates_fluxes,
)

jax.config.update("jax_enable_x64", True)

# FANN evaluates float32, whereas the port uses float64. The elementwise
# tolerance accommodates float32 accumulation without masking percent errors.
NATIVE_RTOL = 2.0e-5
NATIVE_ATOL = 2.0e-6
QLKNN_RTOL = 1.0e-10
QLKNN_ATOL = 1.0e-10


def _input_path():
    return Path(os.environ.get("TOKAGRAD_TEST_INPUT", str(DEFAULT_INPUT))).resolve()


def _fann_source():
    explicit = os.environ.get("FANN_SOURCE")
    candidates = ([Path(explicit).expanduser()] if explicit else [
        ROOT / "external_models/fann-2.2.0", Path("/tmp/fann-2.2.0"),
    ])
    for path in candidates:
        if (path / "src/floatfann.c").is_file() and (path / "src/include/config.h").is_file():
            return path.resolve()
    raise unittest.SkipTest(
        "Native original/JAX checks require official FANN 2.2.0 sources: "
        "https://github.com/libfann/fann/releases/tag/2.2.0 ; "
        "unpack locally and set FANN_SOURCE=/path/to/fann-2.2.0. "
        "This skip is NOT a successful surrogate verification."
    )


@lru_cache(maxsize=1)
def _native_baseline():
    machine, actuator, sim = load_baseline()
    state = initial_state(machine, actuator, sim)
    eq = solve_fixed_boundary_equilibrium(state, machine, actuator, sim)
    rho = make_grid_from_config(sim.nr, machine.a, sim)[0]
    cell = int(np.argmin(np.abs(np.asarray(rho) - 0.5)))
    tglf, _ = build_tglfnn_features(
        rho, state.Te, state.Ti, state.ne20, eq.q, machine, sim, eq=eq)
    neo, _ = build_neonn_features(
        rho, state.Te, state.Ti, state.ne20, eq.q, machine, sim)
    width = pedestal_pressure_height_from_alpha(rho, machine, eq.q, sim)["width"]
    neped = pedestal_top_density20_from_profile(rho, state, machine, actuator, sim, width)
    beta_n = beta_normalized_total(state, machine, actuator, sim, eq=eq)
    eped = build_eped1nn_input(
        machine, actuator, sim, beta_N_proxy=beta_n, neped20=neped)
    return sim, {
        "tglfnn": tglf[cell], "neonn": neo[cell], "eped1nn": eped,
    }, {
        "input_file": str(_input_path()), "input_sha256": sha256(_input_path()),
        "baseline": "Initialized input, nearest cell to rho=0.5; only named input varied",
        "local_rho": float(rho[cell]), "local_cell": cell,
        "eped_baseline_beta_N": float(beta_n), "eped_baseline_neped20": float(neped),
    }


class TestOriginalNativeSurrogates(unittest.TestCase):
    """Five fresh markers per native model, testing every output column."""

    @classmethod
    def setUpClass(cls):
        source = _fann_source()
        compiler = os.environ.get("CC", "cc")
        if shutil.which(compiler) is None:
            raise unittest.SkipTest(f"Native surrogate checks need compiler CC={compiler!r}")
        if not (ROOT / "external_models/neural/brainfuse_lib.c").is_file():
            raise unittest.SkipTest(
                "Native checks require gafusion/neural in external_models/neural")
        cls._temporary = tempfile.TemporaryDirectory(prefix="tokagrad_surrogate_test_")
        cls.addClassCleanup(cls._temporary.cleanup)
        cls.runtime = Path(cls._temporary.name)
        cls.library, cls.native_provenance = compile_native(source, cls.runtime, compiler)

    def _compare(self, model, parameter, scan_range, output, explanation):
        sim, baseline, context = _native_baseline()
        try:
            if model == "tglfnn":
                ensemble = load_tglfnn_ensemble(
                    sim.tglfnn_model_dir, sim.tglfnn_model_name, sim.tglfnn_jax_max_nets)
            elif model == "neonn":
                ensemble = load_neonn_ensemble(
                    sim.neonn_model_dir, sim.neonn_model_name, sim.neonn_jax_max_nets)
            else:
                ensemble = load_brainfuse_ensemble(
                    sim.eped1nn_model_dir, sim.eped1nn_model_name, sim.eped1nn_jax_max_nets)
        except FileNotFoundError as exc:
            self.skipTest(f"Missing trained {model} networks: {exc}")
        result, _ = run_native_scan({
            "model": model, "label": model, "ensemble": ensemble,
            "baseline": baseline[model], "scan_parameter": parameter,
            "scan_range": scan_range, "output_name": output,
        }, self.library, self.runtime, dense_points=5)
        reference = np.asarray(result["native_all_outputs_markers"])
        actual = np.asarray(result["jax_all_outputs_markers"])
        self.assertEqual(reference.shape, (5, len(ensemble.output_names)))
        self.assertTrue(np.isfinite(reference).all())
        self.assertTrue(np.isfinite(actual).all())
        error = np.abs(actual - reference)
        tolerance = NATIVE_ATOL + NATIVE_RTOL * np.abs(reference)
        payload = {
            **context, "scope": explanation,
            "reference": "Unmodified upstream BrainFUSE C + FANN 2.2.0, float32",
            "candidate": "TokaGrad BrainFUSE JAX port, float64",
            "scan_parameter": parameter, "scan_values": result["x_reference"].tolist(),
            "input_names": list(ensemble.input_names),
            "output_names": list(ensemble.output_names),
            "input_markers": result["input_markers"].tolist(),
            "reference_all_outputs": reference.tolist(), "jax_all_outputs": actual.tolist(),
            "network_count": len(ensemble.nets), "network_sha256": result["network_sha256"],
            "native_build": self.native_provenance,
            "rtol": NATIVE_RTOL, "atol": NATIVE_ATOL,
            "max_absolute_error": float(error.max()),
            "max_error_over_tolerance": float(np.max(error / tolerance)),
            "passed": bool(np.all(error <= tolerance)),
        }
        record_result("surrogates", model, payload)
        np.testing.assert_allclose(actual, reference, rtol=NATIVE_RTOL, atol=NATIVE_ATOL,
                                   err_msg=f"Original/JAX {model}: all outputs at five markers")
        self.assertEqual(sha256(_input_path()), context["input_sha256"])

    def test_tglfnn_original_c_fann(self):
        self._compare("tglfnn", "RLTS_2", [0.5, 10.0], "OUT_ENERGY_FLUX_i",
                      "Raw network outputs; scan may exceed runtime training clipping. "
                      "Does not validate TokaGrad feature proxies or diffusivity conversion.")

    def test_neonn_original_c_fann(self):
        self._compare("neonn", "in3_nu", [-3.0, 0.0], "OUT_cte",
                      "Raw NEOjbs-NN bootstrap-response coefficients, NOT diffusivity. "
                      "Does not validate the calibrated transport mapping.")

    def test_eped1nn_original_c_fann(self):
        self._compare("eped1nn", "betan", [0.5, 3.0], "OUT_p_E1_0",
                      "All original network output branches, including raw pressure in MPa. "
                      "Does not validate EPED parent physics or pedestal profile blending.")


class TestQLKNNUpstreamAdapter(unittest.TestCase):
    def test_qlknn_upstream_adapter_consistency(self):
        """Upstream is already JAX: this is not an independent port check."""
        # Use the appendix's feature/predictor helpers directly: its run_scan()
        # asserts before returning and cannot retain numerical failure evidence.
        input_hash = sha256(_input_path())
        machine, actuator, sim = load_baseline()
        state = initial_state(machine, actuator, sim)
        eq = solve_fixed_boundary_equilibrium(state, machine, actuator, sim)
        rho = make_grid_from_config(sim.nr, machine.a, sim)[0]
        features, _ = build_qlknn_features(
            rho, state.Te, state.Ti, state.ne20, eq.q, machine, sim=sim, eq=eq)
        baseline = np.asarray([
            np.interp(0.5, np.asarray(rho), np.asarray(features[name]))
            for name in QLKNN_INPUT_NAMES
        ])
        scan_values = np.linspace(0.0, 12.0, 5)
        inputs = np.repeat(baseline[None, :], 5, axis=0)
        inputs[:, QLKNN_INPUT_NAMES.index("Ati")] = scan_values
        clipped = clip_inputs_to_qlknn_ranges(jnp.asarray(inputs), sim)
        upstream = load_fusion_surrogates_qlknn_model()
        self.assertEqual(list(upstream.config.input_names), QLKNN_INPUT_NAMES)
        reference_outputs = {
            name: np.asarray(value).reshape(-1)
            for name, value in upstream.predict(clipped[None, ...]).items()
        }
        actual_outputs = jax.jit(
            lambda x: predict_fusion_surrogates_fluxes(x, sim=sim)
        )(jnp.asarray(inputs))
        self.assertEqual(set(actual_outputs), set(reference_outputs))
        errors = {}
        predictions = {}
        passed = True
        for name, reference in reference_outputs.items():
            actual = np.asarray(actual_outputs[name])
            self.assertEqual(reference.shape, (5,))
            self.assertTrue(np.isfinite(reference).all())
            self.assertTrue(np.isfinite(actual).all())
            errors[name] = float(np.max(np.abs(actual - reference)))
            predictions[name] = {"reference": reference.tolist(), "adapter": actual.tolist()}
            passed = passed and bool(np.allclose(actual, reference, rtol=QLKNN_RTOL, atol=QLKNN_ATOL))
        record_result("surrogates", "qlknn", {
            "scope": "Upstream-versus-adapter consistency; NOT independent non-JAX-to-JAX conversion validation",
            "passed": passed,
            "input_file": str(_input_path()), "input_sha256": input_hash,
            "rtol": QLKNN_RTOL, "atol": QLKNN_ATOL,
            "scan_parameter": "Ati", "scan_values": scan_values.tolist(),
            "input_markers": np.asarray(clipped).tolist(),
            "all_outputs": predictions, "all_output_max_absolute_errors": errors,
            "max_absolute_error": max(errors.values()),
            "upstream_version": importlib.metadata.version("fusion_surrogates"),
            "model_sha256": sha256(Path(upstream.path)),
            "upstream_source_sha256": sha256(Path(inspect.getfile(type(upstream)))),
            "adapter_source_sha256": sha256(ROOT / "src/tokagrad/qlknn_adapter.py"),
        })
        for name, reference in reference_outputs.items():
            np.testing.assert_allclose(actual_outputs[name], reference, rtol=QLKNN_RTOL,
                                       atol=QLKNN_ATOL, err_msg=f"QLKNN output {name}")
        self.assertEqual(sha256(_input_path()), input_hash)


if __name__ == "__main__":
    unittest.main()
