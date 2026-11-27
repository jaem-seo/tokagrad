#!/usr/bin/env python3
"""Compare three JAX surrogates with the original GA BrainFUSE/FANN evaluator.

This is an implementation-equivalence check, not validation against the parent
TGLF, NEO or EPED physics solvers.  Native markers use unmodified upstream
``brainfuse_lib.c`` and FANN 2.2.0, compiled as a private shared library.  The
network files and ensemble subsets are identical on both paths.  No simulator
input or physics module is changed.

Example (a C compiler and an unpacked official FANN source tree are required)::

    python scripts/run_appendix_neural_scans.py \
      --fann-source /tmp/fann-2.2.0 \
      --output-dir outputs/appendix_validation_20261125

Official FANN source: https://github.com/libfann/fann/releases/tag/2.2.0
"""
from __future__ import annotations

import argparse
import ctypes
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from tokagrad.diagnostics import beta_normalized_total
from tokagrad.eped1nn_adapter import build_eped1nn_input
from tokagrad.eped1nn_jax import brainfuse_ensemble_forward, load_brainfuse_ensemble
from tokagrad.equilibrium import solve_fixed_boundary_equilibrium
from tokagrad.grid import make_grid_from_config
from tokagrad.input_config import load_static_input
from tokagrad.neonn_jax import build_neonn_features, load_neonn_ensemble
from tokagrad.pedestal import (
    pedestal_pressure_height_from_alpha,
    pedestal_top_density20_from_profile,
)
from tokagrad.solver import initial_state
from tokagrad.tglfnn_jax import build_tglfnn_features, load_tglfnn_ensemble


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_default(value):
    if isinstance(value, (np.ndarray, jax.Array)):
        return np.asarray(value).tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value).__name__)


class NativeBrainfuse:
    """Call upstream C ensemble evaluation without reimplementing its math."""

    def __init__(self, library_path: Path, ensemble, directory: Path):
        # BrainFUSE stores a global current model and supports two slots only.
        # A distinct library copy gives each model independent static storage.
        suffix = library_path.suffix
        private_library = directory / ("brainfuse_native" + suffix)
        shutil.copy2(library_path, private_library)
        self.lib = ctypes.CDLL(str(private_library))
        self.float_ptr = ctypes.POINTER(ctypes.c_float)
        self.lib.load_anns.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_char_p]
        self.lib.load_anns.restype = ctypes.c_int
        self.lib.load_anns_inputs.argtypes = [self.float_ptr]
        self.lib.load_anns_inputs.restype = ctypes.c_int
        self.lib.run_anns.argtypes = []
        self.lib.run_anns.restype = ctypes.c_int
        self.lib.get_anns_avg.argtypes = [ctypes.c_int]
        self.lib.get_anns_avg.restype = ctypes.c_float
        self.lib.get_anns_num_input.argtypes = []
        self.lib.get_anns_num_input.restype = ctypes.c_int
        self.lib.get_anns_num_output.argtypes = []
        self.lib.get_anns_num_output.restype = ctypes.c_int
        model_dir = directory / "networks"
        model_dir.mkdir()
        for net in ensemble.nets:
            source = Path(net.path)
            (model_dir / source.name).symlink_to(source.resolve())
        loaded = self.lib.load_anns(0, str(model_dir).encode(), b"brainfuse")
        if loaded != len(ensemble.nets):
            raise RuntimeError(f"Native BrainFUSE loaded {loaded} networks, expected {len(ensemble.nets)}")
        self.n_input = self.lib.get_anns_num_input()
        self.n_output = self.lib.get_anns_num_output()
        if self.n_input != len(ensemble.input_names) or self.n_output != len(ensemble.output_names):
            raise RuntimeError("Native and JAX model dimensions differ")

    def __call__(self, inputs):
        result = []
        for row in inputs:
            x = np.ascontiguousarray(row, dtype=np.float32)
            if x.shape != (self.n_input,):
                raise ValueError("Wrong native input shape")
            self.lib.load_anns_inputs(x.ctypes.data_as(self.float_ptr))
            self.lib.run_anns()
            result.append([self.lib.get_anns_avg(i) for i in range(self.n_output)])
        output = np.asarray(result, dtype=np.float64)
        if not np.isfinite(output).all():
            raise RuntimeError("Non-finite native prediction; there is no fallback")
        return output


def compile_native(fann_source: Path, output_dir: Path, cc: str):
    source = ROOT / "external_models/neural/brainfuse_lib.c"
    fann_main = fann_source / "src/floatfann.c"
    include = fann_source / "src/include"
    if not fann_main.is_file() or not (include / "config.h").is_file():
        raise FileNotFoundError("--fann-source must be an unpacked FANN 2.2.0 source tree")
    version_text = (include / "config.h").read_text()
    if 'VERSION "2.2.0"' not in version_text:
        raise ValueError("This reproducibility check requires official FANN 2.2.0")
    library = output_dir / ("libbrainfuse.dylib" if sys.platform == "darwin" else "libbrainfuse.so")
    command = [cc, "-O2", "-fPIC", "-dynamiclib" if sys.platform == "darwin" else "-shared",
               "-I" + str(include), str(fann_main), str(source), "-lm", "-o", str(library)]
    compiled = subprocess.run(command, capture_output=True, text=True, check=True)
    (output_dir / "compile.log").write_text(compiled.stdout + compiled.stderr)
    compiler_version = subprocess.run([cc, "--version"], capture_output=True, text=True, check=True).stdout
    provenance = {
        "implementation": "Unmodified gafusion/neural brainfuse_lib.c + native float FANN 2.2.0",
        "fann_source_url": "https://github.com/libfann/fann/releases/tag/2.2.0",
        "fann_source_path": str(fann_source),
        "fann_source_sha256": {
            str(p.relative_to(fann_source)): sha256(p)
            for p in sorted((fann_source / "src").rglob("*"))
            if p.is_file() and p.suffix in (".c", ".h")
        },
        "brainfuse_source": str(source), "brainfuse_source_sha256": sha256(source),
        "compile_command": command, "compiler_version": compiler_version,
        "compiled_library_sha256": sha256(library),
        "native_dtype": "float32", "jax_dtype": "float64",
    }
    return library, provenance


def run_scan(spec, native_library, output_dir, dense_points):
    ensemble = spec["ensemble"]
    base = np.asarray(spec["baseline"], dtype=np.float64)
    index = ensemble.input_names.index(spec["scan_parameter"])
    output_index = ensemble.output_names.index(spec["output_name"])
    x_ref = np.linspace(*spec["scan_range"], 5)
    # Include the marker coordinates exactly, independent of dense_points.
    x_dense = np.unique(np.r_[np.linspace(*spec["scan_range"], dense_points), x_ref])
    inputs_dense = np.repeat(base[None, :], len(x_dense), axis=0)
    inputs_dense[:, index] = x_dense
    inputs_ref = np.repeat(base[None, :], 5, axis=0)
    inputs_ref[:, index] = x_ref
    predictor = jax.jit(jax.vmap(lambda x: brainfuse_ensemble_forward(ensemble, x)))
    jax_dense_all = np.asarray(predictor(jnp.asarray(inputs_dense)))
    jax_ref_all = np.asarray(predictor(jnp.asarray(inputs_ref)))
    model_directory = output_dir / spec["model"]
    model_directory.mkdir()
    native = NativeBrainfuse(native_library, ensemble, model_directory)
    native_all = native(inputs_ref)
    scale = spec.get("output_scale", 1.0)
    y_native = native_all[:, output_index] * scale
    y_jax = jax_ref_all[:, output_index] * scale
    absolute = np.abs(y_jax - y_native)
    reference_scale = max(float(np.max(np.abs(y_native))), 1.0e-30)
    if not np.isfinite(jax_dense_all).all():
        raise RuntimeError("Non-finite JAX prediction")
    arrays = {
        "x_jax": x_dense, "y_jax": jax_dense_all[:, output_index] * scale,
        "x_reference": x_ref, "y_reference": y_native, "y_jax_reference": y_jax,
        "input_markers": inputs_ref, "native_all_outputs_markers": native_all,
        "jax_all_outputs_markers": jax_ref_all,
    }
    result = {k: v for k, v in spec.items() if k not in ("ensemble", "baseline")}
    result.update(arrays)
    result.update({
        "input_names": ensemble.input_names, "output_names": ensemble.output_names,
        "baseline_features": dict(zip(ensemble.input_names, base)),
        "fixed_features": {name: float(base[i]) for i, name in enumerate(ensemble.input_names) if i != index},
        "network_count": len(ensemble.nets),
        "network_sha256": {str(Path(net.path)): sha256(Path(net.path)) for net in ensemble.nets},
        "reference_implementation": "GA BrainFUSE C / FANN 2.2.0 (float32)",
        "errors": {
            "max_absolute": float(np.max(absolute)),
            "max_relative": float(np.max(absolute / np.maximum(np.abs(y_native), 1.0e-30))),
            "max_absolute_over_reference_max": float(np.max(absolute) / reference_scale),
            "all_outputs_max_absolute_raw_units": float(np.max(np.abs(jax_ref_all - native_all))),
        },
    })
    print(f"{spec['label']}: native={y_native}; JAX={y_jax}; errors={result['errors']}", flush=True)
    return result, {f"{spec['model']}_{key}": value for key, value in arrays.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-file", type=Path, default=ROOT / "inputs/iter_flattop_qlknn.json")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/appendix_validation_20261125")
    parser.add_argument("--fann-source", type=Path, required=True)
    parser.add_argument("--cc", default="cc")
    parser.add_argument("--dense-points", type=int, default=201)
    parser.add_argument("--tglf-scan-range", type=float, nargs=2, metavar=("MIN", "MAX"),
                        default=(0.5, 5.0), help="Native RLTS_2 = a/L_Ti scan limits")
    parser.add_argument("--rho", type=float, default=0.5, help="Nearest cell for local-model baseline features")
    args = parser.parse_args()
    if args.dense_points < 5 or not 0.0 < args.rho < 1.0:
        parser.error("Require dense-points >= 5 and 0 < rho < 1")
    if (not np.all(np.isfinite(args.tglf_scan_range))
            or args.tglf_scan_range[0] >= args.tglf_scan_range[1]):
        parser.error("Require finite, strictly increasing --tglf-scan-range MIN MAX")
    args.input_file = args.input_file.resolve()
    args.output_dir = args.output_dir.resolve()
    args.fann_source = args.fann_source.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_json = args.output_dir / "neural_scans.json"
    output_npz = args.output_dir / "neural_scans.npz"
    native_dir = args.output_dir / "native_runtime"
    if output_json.exists() or output_npz.exists() or native_dir.exists():
        raise FileExistsError("Use a new output directory: existing neural scan artifacts are preserved")
    native_dir.mkdir()
    before_hash = sha256(args.input_file)
    machine, actuator, sim = load_static_input(args.input_file)
    state = initial_state(machine, actuator, sim)
    eq = solve_fixed_boundary_equilibrium(state, machine, actuator, sim)
    rho, _, _ = make_grid_from_config(sim.nr, machine.a, sim)
    cell = int(np.argmin(np.abs(np.asarray(rho) - args.rho)))
    tglf_ensemble = load_tglfnn_ensemble(sim.tglfnn_model_dir, sim.tglfnn_model_name, sim.tglfnn_jax_max_nets)
    neo_ensemble = load_neonn_ensemble(sim.neonn_model_dir, sim.neonn_model_name, sim.neonn_jax_max_nets)
    eped_ensemble = load_brainfuse_ensemble(sim.eped1nn_model_dir, sim.eped1nn_model_name, sim.eped1nn_jax_max_nets)
    tglf_features, tglf_raw = build_tglfnn_features(rho, state.Te, state.Ti, state.ne20, eq.q, machine, sim, eq=eq)
    neo_features, _ = build_neonn_features(rho, state.Te, state.Ti, state.ne20, eq.q, machine, sim)
    width = pedestal_pressure_height_from_alpha(rho, machine, eq.q, sim)["width"]
    neped = pedestal_top_density20_from_profile(rho, state, machine, actuator, sim, width)
    beta_n = beta_normalized_total(state, machine, actuator, sim, eq=eq)
    eped_features = build_eped1nn_input(machine, actuator, sim, beta_N_proxy=beta_n, neped20=neped)
    specs = [
        {"model": "tglfnn", "label": "TGLF-NN", "ensemble": tglf_ensemble,
         "baseline": tglf_features[cell], "scan_parameter": "RLTS_2", "scan_label": r"$a/L_{T_i}$",
         "x_unit": "", "scan_range": list(args.tglf_scan_range), "output_name": "OUT_ENERGY_FLUX_i",
         "output_label": r"$Q_i/Q_{\mathrm{gB}}$", "y_unit": "",
         "notes": "Raw ion energy flux in native TGLF gyroBohm normalization, without diffusivity clipping. Only RLTS_2 varies; all other network features are fixed to the ITER initial-state adapter values (including configured training clipping)."},
        {"model": "neonn", "label": "NEO-NN", "ensemble": neo_ensemble,
         "baseline": neo_features[cell], "scan_parameter": "in3_nu", "scan_label": r"$\log_{10}\nu_* $",
         "x_unit": "", "scan_range": [-3.0, 0.0], "output_name": "OUT_cte",
         "output_label": r"$c_{T_e}$ (raw NN coefficient)", "y_unit": "",
         "notes": "Native NEOjbs-NN OUT_cte coefficient. This is NOT a neoclassical heat diffusivity, NOT a standalone bootstrap current, and does not validate TokaGrad's calibrated coefficient-to-diffusivity mapping. The scanned in3_nu is the network input labelled log10 nu-star by TokaGrad's collisionality proxy."},
        {"model": "eped1nn", "label": "EPED1-NN", "ensemble": eped_ensemble,
         "baseline": eped_features, "scan_parameter": "betan", "scan_label": r"$\beta_N$",
         "x_unit": "", "scan_range": [0.5, 3.0], "output_name": "OUT_p_E1_0",
         "output_label": r"$p_{\mathrm{ped},E1\_0}$", "y_unit": "kPa", "output_scale": 1000.0,
         "notes": "Native OUT_p_E1_0 pressure (MPa) converted to kPa. One native branch, not the branch average used by the integrated pedestal adapter. Fixed pedestal density is sampled from the initial density profile using the same initial alpha-width guess as the runtime EPED input adapter."},
    ]
    native_library, native_provenance = compile_native(args.fann_source, native_dir, args.cc)
    models, arrays = {}, {}
    for spec in specs:
        result, model_arrays = run_scan(spec, native_library, native_dir, args.dense_points)
        models[spec["model"]] = result
        arrays.update(model_arrays)
    if sha256(args.input_file) != before_hash:
        raise RuntimeError("The input changed during the run; refusing to save mixed provenance")
    source_files = [Path(__file__), *(ROOT / "src/tokagrad").glob("*.py")]
    metadata = {
        "input_file": str(args.input_file), "input_sha256": before_hash,
        "baseline_definition": "Actual initialized ITER state from the unmodified input; local features at nearest rho=0.5 cell. All non-scanned native network inputs held fixed, not an evolving simulation.",
        "local_rho": float(rho[cell]), "local_cell": cell,
        "local_Te_keV": float(state.Te[cell]), "local_Ti_keV": float(state.Ti[cell]),
        "local_ne20": float(state.ne20[cell]), "local_q": float(eq.q[cell]),
        "eped_baseline_beta_N": float(beta_n), "eped_baseline_neped20": float(neped),
        "eped_initial_width_guess": float(width),
        "machine_resolved": asdict(machine), "actuator": asdict(actuator), "simulation": asdict(sim),
        "tglf_unclipped_local_features": {k: float(np.asarray(v)[cell] if np.asarray(v).ndim else v) for k, v in tglf_raw.items()},
        "jax_version": jax.__version__, "numpy_version": np.__version__, "python": sys.version,
        "platform": platform.platform(), "native": native_provenance,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in source_files},
        "scope": "Numerical port equivalence only; no validation of training-domain applicability, physical accuracy, species reduction or transport coefficient mappings.",
    }
    np.savez_compressed(output_npz, **arrays, metadata_json=json.dumps(metadata, default=json_default))
    output_json.write_text(json.dumps({"metadata": metadata, "models": models}, indent=2, default=json_default) + "\n")
    print(f"Saved {output_json}\nSaved {output_npz}", flush=True)


if __name__ == "__main__":
    main()
