"""Parameters as data on the simulation kernel (kernel/): a model made with its controllers' parameters open
(``kernel.compile_simulation(simulation, selected=("tunable",))``) runs with other values of them, set by name,
without being made again, and gives the tables a model made with those values gives (a zero of either sign alike). What the values cannot do is
refused, saying why: a parameter of the electrical network, a value the parameter does not take, a combination the
model was not made for, a step limit that would bind. Needs cargo; the browser kernel's check needs node.
"""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import peslite
from conftest import EXAMPLES, ROOT
from test_kernel_runtime import BUILD_TIMEOUT, KERNEL, NODE_RUN, WASM, _kernel, _run, _tables

pytestmark = pytest.mark.long

# Controller parameters of each example, changed together.
CHANGES = {
    "buck-example": {"units.converter.ctrl.loops.DCVoltageControl.kp": 0.33,
                     "units.converter.ctrl.loops.InductorCurrentControl.ki": 33.0,
                     "units.converter.ctrl.references.voltage": 26.0},
    "gfl-example": {"units.vsc.ctrl.loops.SRFPLL.kp_pu": 22.0, "units.vsc.ctrl.loops.CurrentLoop.bandwidth": 250.0,
                    "units.vsc.ctrl.loops.DCVoltageControl.ki": 99.0, "units.vsc.protection.overcurrent.limit_pu": 1.3},
    "cigre-14-example": {"units.vsg.ctrl.loops.PSC.k_p_pu": 20.0, "units.vsg.ctrl.loops.VirtualImpedance.x_v_pu": 0.33,
                         "units.vsg.ctrl.references.v_ref_pu": 1.05},
    "wpt-load-example": {"units.charger.primary.ctrl.loops.PowerControl.kp": 2e-4,
                         "units.charger.primary.ctrl.loops.PowerControl.ki": 0.66,
                         "units.charger.primary.ctrl.references.power": 550.0},
}


@pytest.fixture(scope="module")
def binaries():
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not installed")
    _run(["cargo", "build", "--release", "--bins", "--locked"], cwd=KERNEL, timeout=BUILD_TIMEOUT)
    return KERNEL / "target" / "release"


def _model(name, path, selected=(), **values):
    """Example `name` made into a kernel model at `path`: with `values` for its parameters, and `selected` open."""
    from peslite.assembly import kernel
    simulation = peslite.validate_model(peslite.load(EXAMPLES / f"{name}.pes", **values))
    path.write_bytes(kernel.compile_simulation(simulation, name=name, selected=selected))
    return path


def _alike(tunable, fresh):
    """The tables of the tunable model and of a fresh one: the same bits, or both NaN, or both zero. (The tunable
    model computes every term with its parameter open: where the parameter is 0 a fresh model leaves the term out,
    and a zero comes out -0 for +0. Every other comparison here is of bits.)"""
    import numpy as np
    def values(data):
        return np.frombuffer(data, dtype=np.float64)
    def same(a, b):
        return a.shape == b.shape and bool(np.all((a.view(np.uint64) == b.view(np.uint64)) | (np.isnan(a) & np.isnan(b)) | (a == b)))
    return bool(fresh) and tunable.keys() == fresh.keys() and all(same(values(tunable[k]), values(fresh[k])) for k in fresh)


def _sets(values):
    return [item for name, value in values.items() for item in ("--set", f"{name}={value!r}")]


def _refusal(binaries, model, *flags):
    done = subprocess.run([binaries / "peslite-kernel", "run", model, "--no-cache", *flags], capture_output=True, text=True,
                          env={**os.environ, "PESK_CACHE": ""})
    assert done.returncode != 0, done.stdout[-2000:]
    return done.stderr


@pytest.mark.parametrize("name", sorted(CHANGES))
def test_changed_controller_parameters_give_the_bytes_of_a_model_made_with_them(binaries, tmp_path, name):
    tunable = _model(name, tmp_path / "tunable.pesk", ("tunable",))
    header = json.loads(tunable.read_bytes()[16:16 + int.from_bytes(tunable.read_bytes()[8:16], "little")])
    assert set(CHANGES[name]) <= {parameter["name"] for parameter in header["parameters"]}
    # with the values it was made with, the model made with them as numbers; with others, the one made with those
    for values in ({}, CHANGES[name]):
        fresh = _model(name, tmp_path / "fresh.pesk", **values)
        for engine in ("interp", "jit"):
            _, made = _kernel(binaries, fresh, tmp_path / f"fresh-{engine}", "--no-cache", "--engine", engine)
            _, set_ = _kernel(binaries, tunable, tmp_path / f"set-{engine}", "--no-cache", "--engine", engine, *_sets(values))
            assert _alike(set_, made), f"{name} {values} on {engine}: not the tables of a model made with the values"
    # open (not made numbers: --no-opt), the same
    _, open_ = _kernel(binaries, tunable, tmp_path / "open", "--no-cache", "--no-opt", *_sets(CHANGES[name]))
    assert _alike(open_, made)


def test_a_prepared_copy_and_kept_code_are_those_of_the_values(binaries, tmp_path):
    """The values are part of the model's name: a copy or code kept for one set of values is never found for another."""
    tunable = _model("gfl-example", tmp_path / "tunable.pesk", ("tunable",))
    cache = tmp_path / "cache"
    first, second = CHANGES["gfl-example"], {"units.vsc.ctrl.loops.SRFPLL.kp_pu": 18.0}
    said, kept = _kernel(binaries, tunable, tmp_path / "a", "--cache", cache, *_sets(first))
    assert said["cache"] == "stored", said
    said, again = _kernel(binaries, tunable, tmp_path / "b", "--cache", cache, *_sets(first))
    assert said["cache"] == "hit" and again == kept, said
    said, other = _kernel(binaries, tunable, tmp_path / "c", "--cache", cache, *_sets(second))
    assert said["cache"] == "stored" and not said["code"].startswith("hit"), said
    _, fresh = _kernel(binaries, _model("gfl-example", tmp_path / "fresh.pesk", **second), tmp_path / "d", "--no-cache")
    assert _alike(other, fresh)


def test_what_needs_a_new_model_is_refused_saying_why(binaries, tmp_path):
    tunable = _model("gfl-example", tmp_path / "tunable.pesk", ("tunable",))
    # a parameter of the electrical network
    said = _refusal(binaries, tunable, "--set", "units.vsc.ac_filter.l_f=2e-4")
    assert "units.vsc.ac_filter.l_f is kept as a number: the electrical network is built with it; changing it needs a new model" in said
    # a value the parameter does not take (a choice of two; a number)
    assert "-1.1 is not a value units.vsc.ctrl.loops.DCVoltageControl.output_polarity takes" in _refusal(
        binaries, tunable, "--set", "units.vsc.ctrl.loops.DCVoltageControl.output_polarity=-1.1")
    assert "is not a value units.vsc.ctrl.loops.SRFPLL.kp_pu takes" in _refusal(binaries, tunable, "--set", "units.vsc.ctrl.loops.SRFPLL.kp_pu=nan")
    assert "the model has no parameter units.vsc.nothing" in _refusal(binaries, tunable, "--set", "units.vsc.nothing=1")
    # a value the model was not made for: a window whose length is part of the model, a gain that must be positive
    said = _refusal(binaries, tunable, "--set", "units.vsc.protection.rocof.window=0.11")
    assert "the model stopped: invalid parameter combination or changed structural specialization: (std::trunc(" in said
    said = _refusal(binaries, tunable, "--set", "units.vsc.ctrl.loops.SRFPLL.kp_pu=-1")
    assert "the model stopped: invalid parameter combination or changed structural specialization: " \
           "((parameters.param_units_vsc_ctrl_loops_SRFPLL_kp_pu) <= (0.0))" in said


def test_the_step_limit_is_shown_with_the_values_of_the_run(binaries, tmp_path):
    """Averaged DCM asks for steps of at most a tenth of the switching period (5 us): a step that is longer is refused,
    in a model made with it and in one that is set to it."""
    said = _refusal(binaries, _model("buck-example", tmp_path / "made.pesk", **{"simulation.solver.dt": 12.5e-6}))
    assert "a step limit that can be 0.000005, below the step 0.0000125" in said
    tunable = _model("buck-example", tmp_path / "tunable.pesk", ("tunable",))
    assert "a step limit that can be 0.000005, below the step 0.0000125" in _refusal(binaries, tunable, "--set", "simulation.solver.dt=1.25e-5")
    _, made = _kernel(binaries, _model("buck-example", tmp_path / "fresh.pesk", **{"simulation.solver.dt": 5e-6}), tmp_path / "m", "--no-cache")
    assert _alike(_kernel(binaries, tunable, tmp_path / "s", "--no-cache", "--set", "simulation.solver.dt=5e-6")[1], made)


@pytest.fixture(scope="module")
def library(binaries):
    """The kernel as a native library, as the package loads it (``kernel_host``)."""
    _run(["cargo", "rustc", "--lib", "--release", "--locked", "--crate-type", "cdylib"], cwd=KERNEL, timeout=BUILD_TIMEOUT)
    from peslite.assembly import kernel_host
    name = {"win32": "peslite_kernel.dll", "darwin": "libpeslite_kernel.dylib"}.get(sys.platform, "libpeslite_kernel.so")
    return kernel_host.Kernel(binaries / name)


def test_the_package_runs_a_model_with_other_values(binaries, library, tmp_path):
    """kernel_host: the native library runs the tunable model with values, and refuses what the program refuses."""
    tunable = _model("gfl-example", tmp_path / "tunable.pesk", ("tunable",)).read_bytes()
    library.run_model(tunable, None, tmp_path / "set", values=CHANGES["gfl-example"])
    _, made = _kernel(binaries, _model("gfl-example", tmp_path / "fresh.pesk", **CHANGES["gfl-example"]), tmp_path / "made", "--no-cache")
    assert _alike(_tables(tmp_path / "set"), made)
    with pytest.raises(ValueError, match="kept as a number"):
        library.with_values(tunable, {"units.vsc.ac_filter.l_f": 2e-4})


def test_a_stop_in_a_run_of_the_package_is_an_exception(binaries, library, tmp_path):
    """A check of the parameters that fails in the middle of a run (the example's action setting a duty above one)
    ends the run there: Python gets the condition as an exception, and goes on (the next run is whole)."""
    from peslite.assembly import kernel
    simulation = peslite.validate_model(peslite.load(EXAMPLES / "buck-open-loop-example.pes"))
    result = simulation.export("cpp", tmp_path / "export", name="case")
    text = result.files[0].read_text("utf-8")
    old = "parameters.param_units_converter_ctrl_references_duty = 0.6;"
    stops = kernel.encode_binary(kernel.Model(text.replace(old, old.replace("0.6", "1.6")), loop=result.loop).translate())
    for engine in (0, 1):
        with pytest.raises(RuntimeError, match=r"the model stopped: invalid parameter combination or changed structural "
                                               r"specialization: \(\(parameters.param_units_converter_ctrl_references_duty\) <= \(1.0\)\)"):
            library.run_model(stops, None, tmp_path / "stopped", engine=engine)
    whole = kernel.encode_binary(kernel.Model(text, loop=result.loop).translate())
    (tmp_path / "whole.pesk").write_bytes(whole)
    library.run_model(whole, None, tmp_path / "whole")
    _, reference = _kernel(binaries, tmp_path / "whole.pesk", tmp_path / "cli", "--no-cache")
    assert reference and _tables(tmp_path / "whole") == reference


def test_the_browser_kernel_gives_the_same_bytes_with_values(binaries, tmp_path):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    tunable = _model("gfl-example", tmp_path / "tunable.pesk", ("tunable",))
    _, reference = _kernel(binaries, tunable, tmp_path / "native", "--no-cache", *_sets(CHANGES["gfl-example"]))
    values = tmp_path / "values.json"
    values.write_text(json.dumps(CHANGES["gfl-example"]))
    for engine in ("interpreter", "generated"):
        _run(["node", NODE_RUN, WASM, tunable, tmp_path / engine, engine, values])
        assert _tables(tmp_path / engine) == reference, f"the browser kernel ({engine}) differs from the native one"
