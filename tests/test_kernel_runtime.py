"""The simulation kernel (kernel/) on the bundled examples: its own unit tests, its fuzzers, and every
example it translates run every way the kernel can run it, against itself and against the Python engine.

No stored results: a table is held against the same model run another way (interpreter, compiled code,
a prepared copy, kept machine code, the browser's WebAssembly kernel), which must give the same bytes,
and against the Python engine, which must agree to the last digits a run of this length keeps. Needs
cargo; the browser kernel's checks need node.
"""

import array
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from conftest import EXAMPLES, ROOT

pytestmark = pytest.mark.long

KERNEL = ROOT / "kernel"
BINARIES = KERNEL / "target" / "release"
WASM = ROOT / "src" / "peslite" / "gui" / "web" / "kernel" / "peslite-kernel.wasm"
NODE_RUN = Path(__file__).with_name("kernel_node_run.mjs")
# Examples the Python engine runs in about a second: held against it column by column.
CHEAP = ("buck-open-loop-example", "cable-gfl-example", "magcomponent-wpt-example", "port-injection-example",
         "reference-signal-example", "series-port-injection-example", "wpt-example")


# building the kernel takes minutes; the repository bounds other processes at two
BUILD_TIMEOUT = 1800


def _run(command, **options):
    done = subprocess.run(command, capture_output=True, text=True, **options)
    assert done.returncode == 0, f"{' '.join(map(str, command))}\n{done.stdout[-2000:]}\n{done.stderr[-2000:]}"
    return done.stdout


@pytest.fixture(scope="module")
def binaries():
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not installed")
    _run(["cargo", "build", "--release", "--bins", "--locked"], cwd=KERNEL, timeout=BUILD_TIMEOUT)
    return BINARIES


def _simulation(name):
    from peslite import cli
    args = cli.export_arguments([str(EXAMPLES / f"{name}.pes")])[1]
    config, params, model, interface_text = cli._load_command_params(args)
    return cli._assemble_command(params, config, args.json, interface_text), cli.case_name(config, model)


def _translated(name, directory):
    """The example's kernel model as a file, or None where the translator refuses it (its own test says why)."""
    from peslite.assembly import kernel
    simulation, case = _simulation(name)
    try:
        data = kernel.compile_simulation(simulation, name=case)
    except kernel.Unsupported:
        return None
    path = directory / f"{name}.pesk"
    path.write_bytes(data)
    return path


def _tables(directory):
    return {path.name: path.read_bytes() for path in sorted(directory.glob("*.f64"))}


def _kernel(binary, model, out, *flags, **environment):
    line = _run([binary / "peslite-kernel", "run", model, *flags, "--out", out],
                env={**os.environ, "PESK_CACHE": "", **environment}).strip().splitlines()[-1]
    return json.loads(line), _tables(Path(out))


EXAMPLE_NAMES = sorted(path.stem for path in EXAMPLES.glob("*.pes"))


def test_unit_tests():
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not installed")
    _run(["cargo", "test", "--profile", "fast", "--lib", "--locked"], cwd=KERNEL, timeout=BUILD_TIMEOUT)


def test_fuzzers(binaries, tmp_path):
    """The optimizer, the pairing pass and the cutting of functions change no result; damage is noticed."""
    _run([binaries / "vecfuzz", "--seed", "3", "--models", "40", "--functions", "20", "--opt"])
    _run([binaries / "vecfuzz", "--faults", "--seed", "7", "--models", "60", "--functions", "20"])
    _run([binaries / "vecfuzz", "--seed", "3", "--models", "10", "--functions", "20", "--emit", tmp_path])
    _run([binaries / "twinfuzz", tmp_path, "--seed", "1"])
    _run([binaries / "twinfuzz", tmp_path, "--seed", "2", "--faults"])


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_every_way_of_running_gives_the_same_bytes(binaries, tmp_path, name):
    model = _translated(name, tmp_path)
    if model is None:
        pytest.skip("not translated (see test_kernel_translation.py)")
    _, reference = _kernel(binaries, model, tmp_path / "interp", "--no-cache", "--engine", "interp")
    assert reference, "the run wrote no table"
    cache = tmp_path / "cache"
    ways = {
        "compiled": ("--no-cache",),
        "not paired": ("--no-cache", "--no-vec"),
        "not optimized": ("--no-cache", "--no-opt"),
        "one thread": ("--no-cache",),
        "compiled in pieces at random": ("--no-cache",),
        "prepared copy kept": ("--cache", cache),
        "prepared copy and machine code found": ("--cache", cache),
    }
    environment = {"one thread": {"PESK_THREADS": "1"}, "compiled in pieces at random": {"PESK_TIER_TEST": "3"}}
    for way, flags in ways.items():
        said, tables = _kernel(binaries, model, tmp_path / way.replace(" ", "-"), *flags, **environment.get(way, {}))
        assert tables == reference, f"{name}: {way} differs from the interpreter"
    # (a model this small may finish before anything is worth compiling: then no code was kept)
    assert said["cache"] == "hit", said
    if os.name == "posix":
        assert said["code"].startswith("hit") or said["code"].startswith("miss: there is no code from an earlier run"), said
    else:
        assert said["code"] == "none: the directory is not the user's alone", said


def test_a_parameter_the_export_checks_stops_the_model(binaries, tmp_path):
    """The export checks its parameters where it sets them (validate_parameters), and so does its kernel model:
    the example's action setting a duty above one stops the model there, on either engine, saying the condition."""
    import peslite
    from peslite.assembly import kernel
    simulation = peslite.validate_model(peslite.load(EXAMPLES / "buck-open-loop-example.pes"))
    result = simulation.export("cpp", tmp_path / "export", name="case")
    text = result.files[0].read_text("utf-8")
    old = "parameters.param_units_converter_ctrl_references_duty = 0.6;"
    assert text.count(old) == 1
    model = tmp_path / "model.pesk"
    model.write_bytes(kernel.encode_binary(kernel.Model(text.replace(old, old.replace("0.6", "1.6")), loop=result.loop).translate()))
    for engine in ("interp", "jit"):
        done = subprocess.run([binaries / "peslite-kernel", "run", model, "--no-cache", "--engine", engine,
                               "--out", tmp_path / engine], capture_output=True, text=True)
        assert done.returncode != 0 and "the model stopped: invalid parameter combination or changed structural " \
            "specialization: ((parameters.param_units_converter_ctrl_references_duty) <= (1.0))" in done.stderr, done.stderr[-2000:]


def _columns(path):
    if path.suffix == ".csv":
        lines = path.read_text().splitlines()
        return lines[0].split(","), [[float(v) for v in line.split(",")] for line in lines[1:]]
    names = json.loads(path.with_suffix(".columns.json").read_text())
    data = array.array("d", path.read_bytes())
    return names, [list(data[k:k + len(names)]) for k in range(0, len(data), len(names))]


def _python_tables(name, out):
    """The Python engine's tables of an example, with every digit the output can keep."""
    import peslite
    simulation = peslite.validate_model(peslite.load(str(EXAMPLES / f"{name}.pes"), **{
        "simulation.output.precision": 17, "simulation.progress.enable": 0}))
    simulation.run(out_dir=str(out))


def _agree(name, kernel, python, relative, ignore=()):
    """Every column of the kernel's tables (in `kernel`) within `relative` of its peak of the Python engine's (in
    `python`), but those whose names end as one of `ignore`."""
    compared = 0
    for table in kernel.glob("*.f64"):
        reference = python / f"{table.stem}.csv"
        if not reference.exists():
            continue
        (names, rows), (kernel_names, kernel_rows) = _columns(reference), _columns(table)
        assert kernel_names == names and len(kernel_rows) == len(rows), f"{name}: {table.stem} has another shape"
        for c, column in enumerate(names):
            if column.endswith(tuple(ignore)):
                continue
            peak = max((abs(row[c]) for row in rows if row[c] == row[c]), default=0.0) or 1.0
            worst = max(abs(a[c] - b[c]) for a, b in zip(rows, kernel_rows) if a[c] == a[c] or b[c] == b[c])
            assert worst <= relative * peak, f"{name}: {table.stem}.{column} differs by {worst:.3g} of a peak of {peak:.3g}"
        compared += 1
    assert compared, f"{name}: no table to compare"


@pytest.mark.parametrize("name", CHEAP)
def test_the_kernel_agrees_with_the_python_engine(binaries, tmp_path, name):
    model = _translated(name, tmp_path)
    assert model is not None, f"{name} is no longer translated"
    _kernel(binaries, model, tmp_path / "kernel", "--no-cache")
    _python_tables(name, tmp_path / "python")
    # the two engines share no code; their math libraries differ in the last bit, which grows over a run
    _agree(name, tmp_path / "kernel", tmp_path / "python", 1e-8)


def test_the_browser_kernel_is_built_from_these_sources(binaries, tmp_path):
    """The committed WebAssembly kernel carries the build mark of the sources (`sh kernel/build-web.sh` after a change)."""
    model = _translated("wpt-example", tmp_path)
    mark = json.loads(_run([binaries / "peslite-kernel", "prepare", model, tmp_path / "prepared.pesk"]).strip().splitlines()[-1])["build"]
    assert mark.encode() in WASM.read_bytes(), "kernel/src changed since peslite-kernel.wasm was built"


@pytest.mark.parametrize("name", EXAMPLE_NAMES)
def test_the_browser_kernel_gives_the_same_bytes(binaries, tmp_path, name):
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    model = _translated(name, tmp_path)
    if model is None:
        pytest.skip("not translated (see test_kernel_translation.py)")
    _, reference = _kernel(binaries, model, tmp_path / "native", "--no-cache")
    for engine in ("interpreter", "generated"):
        out = tmp_path / engine
        _run(["node", NODE_RUN, WASM, model, out, engine])
        assert _tables(out) == reference, f"{name}: the browser kernel ({engine}) differs from the native one"
