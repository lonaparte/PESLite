"""The bundled predictive controllers on the simulation kernel, two ways.

* The kernel's own routine (kernel/src/predict.rs): the translator turns the export's call of its
  optimization into a call of the kernel's routine. Held against the compiled C++ export, whose
  routines it follows step for step and sum for sum (every count and every value the export's, but
  for the last bits that the platform's math library gives the circuit), and against the Python
  engine.
* The host's callback (``peslite.assembly.kernel_host``): the kernel calls the package's Python loop
  object at the loop's sampling instants, the general way for a control law the kernel has no
  routine for. Held against the Python engine, which runs the same loop objects, and against the
  kernel's routine.

Both give the same bytes interpreted and compiled. Needs cargo and a C++ compiler.
"""

import shutil
import sys

import pytest

from test_kernel_runtime import (BUILD_TIMEOUT, EXAMPLES, KERNEL, _agree, _columns, _kernel, _python_tables, _run, _simulation,
                                 _tables, _translated)

pytestmark = pytest.mark.long

PREDICTIVE = ("mpc-buck-example", "mpc-vsc-example", "mpc-vsc-matrices-example")
# What the optimizers count of their own work: another optimizer (the Python engine's) counts other steps.
COUNTS = (".iterations", ".evaluations")


@pytest.fixture(scope="module")
def library():
    """The kernel as a native library (``kernel/src/native.rs``); its program is beside it."""
    if shutil.which("cargo") is None:
        pytest.skip("cargo is not installed")
    _run(["cargo", "build", "--release", "--bins", "--locked"], cwd=KERNEL, timeout=BUILD_TIMEOUT)
    _run(["cargo", "rustc", "--lib", "--release", "--locked", "--crate-type", "cdylib"], cwd=KERNEL, timeout=BUILD_TIMEOUT)
    name = {"win32": "peslite_kernel.dll", "darwin": "libpeslite_kernel.dylib"}.get(sys.platform, "libpeslite_kernel.so")
    return KERNEL / "target" / "release" / name


def _called_back(library, name, out, engine):
    """The example on the kernel with its predictive loop called back; the number of calls."""
    from peslite.assembly import kernel_host
    host = kernel_host.Kernel(library)
    host.run(_simulation(name)[0], out, engine=engine)   # (the loops the export does not trace: the predictive one)
    return host.calls


def _routine(library, name, directory, *flags):
    """The example on the kernel with its predictive loop the kernel's routine: its tables, in `directory`/routine."""
    directory.mkdir(exist_ok=True)
    return _kernel(library.parent, _translated(name, directory), directory / "routine", "--no-cache", *flags)[1]


def _as_csv(directory):
    """The kernel's tables in `directory` written beside them as CSV, the form `_agree` holds them against."""
    for table in directory.glob("*.f64"):
        names, rows = _columns(table)
        table.with_suffix(".csv").write_text("\n".join([",".join(names)] + [",".join(map(repr, row)) for row in rows]) + "\n")
    return directory


@pytest.mark.parametrize("name", PREDICTIVE)
def test_the_routine_is_the_exports(library, tmp_path, name):
    compiler = shutil.which("g++") or shutil.which("c++")
    if compiler is None:
        pytest.skip("no C++ compiler")
    _routine(library, name, tmp_path)
    import peslite
    peslite.export(peslite.load(str(EXAMPLES / f"{name}.pes"), **{"simulation.output.precision": 17, "simulation.progress.enable": 0}),
                   "cpp", tmp_path / "export", name="case")
    executable = tmp_path / "export" / "case"
    _run([compiler, "-O3", "-DNDEBUG", "-std=c++17", tmp_path / "export" / "peslite.cpp", "-o", executable])
    _run([executable, "--out", tmp_path / "cpp"])
    # the last bits of the platform's sines, cosines and exponentials, grown over a run, as against the Python engine
    _agree(name, tmp_path / "routine", tmp_path / "cpp", 1e-8)
    # and the counts exactly: the same optimizations, step for step
    for table in (tmp_path / "routine").glob("*.f64"):
        (names, rows), (_, cpp_rows) = _columns(table), _columns(tmp_path / "cpp" / f"{table.stem}.csv")
        for k in (k for k, column in enumerate(names) if column.endswith(COUNTS)):
            assert [row[k] for row in rows] == [row[k] for row in cpp_rows], f"{name}: {table.stem}.{names[k]}"


@pytest.mark.parametrize("name", PREDICTIVE)
def test_the_routine_agrees_with_the_python_engine(library, tmp_path, name):
    """The Python engine's optimizers are other codes; they stop within the same tolerances."""
    _routine(library, name, tmp_path)
    _python_tables(name, tmp_path / "python")
    _agree(name, tmp_path / "routine", tmp_path / "python", 1e-8, ignore=COUNTS)


@pytest.mark.parametrize("name", PREDICTIVE)
def test_the_routine_agrees_with_the_callback(library, tmp_path, name):
    """The same circuit on the kernel, the optimization the kernel's routine or the package's own loop."""
    _routine(library, name, tmp_path)
    assert _called_back(library, name, tmp_path / "called-back", 1) > 0
    _agree(name, tmp_path / "routine", _as_csv(tmp_path / "called-back"), 1e-8, ignore=COUNTS)


@pytest.mark.parametrize("name", PREDICTIVE)
def test_the_called_back_loop_agrees_with_the_python_engine(library, tmp_path, name):
    calls = _called_back(library, name, tmp_path / "kernel", 1)
    assert calls > 0, f"{name}: the loop was never called"
    _python_tables(name, tmp_path / "python")
    # the same loop code on the same inputs; the circuit's arithmetic and math library are the kernel's
    _agree(name, tmp_path / "kernel", tmp_path / "python", 1e-8)


@pytest.mark.parametrize("name", PREDICTIVE)
def test_the_interpreter_and_compiled_code_give_the_same_bytes(library, tmp_path, name):
    interpreted = _called_back(library, name, tmp_path / "interp", 0)
    compiled = _called_back(library, name, tmp_path / "compiled", 1)
    assert interpreted == compiled > 0, "the host is called once at each instant, however the model is run"
    assert _tables(tmp_path / "interp") == _tables(tmp_path / "compiled"), f"{name}: compiled code differs from the interpreter"
    # the kernel's routine likewise (and every other way of running it: test_kernel_runtime.py)
    assert _routine(library, name, tmp_path / "a", "--engine", "interp") == _routine(library, name, tmp_path / "b"), name


def test_a_loop_that_raises_ends_the_run_and_the_exception_comes_back(library, tmp_path):
    """An exception in the called-back loop ends the kernel's run at that instant and is raised to
    the caller; the process goes on, and so does the next run."""
    from peslite.assembly import kernel_host
    host = kernel_host.Kernel(library)
    simulation = _simulation("mpc-buck-example")[0]
    model, layouts, _ = kernel_host.translate(simulation, lambda node: not node.cpp_export)
    calls = []

    def failing(index, t, places, count):
        calls.append(t)
        if len(calls) == 3:
            raise ValueError("the loop failed")

    with pytest.raises(ValueError, match="the loop failed"):
        host.run_model(kernel_host.translator.encode_binary(model), failing, None)
    assert len(calls) == 3, "the loop is not called again after it failed"
    assert _called_back(library, "mpc-buck-example", tmp_path / "again", 1) > 0
