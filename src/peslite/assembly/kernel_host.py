"""A simulation on the kernel in which some control loops are run by their own Python code.

The kernel runs the circuit, the events and every other controller. A loop chosen here is not written
out: at its sampling instants the kernel calls back the host (its CALL instruction), handing over in
one array of places what the loop reads (its inputs, the start-up sequence, its state) and taking back
what it writes (its state, outputs and observations); the host runs the package's own loop object on
them, the very code the Python engine runs. So any control law runs, and none is translated.

The kernel is the native library (``cargo rustc --lib --release --crate-type cdylib`` in kernel/), loaded
with ctypes: ``Kernel(path).run(simulation, out_dir)``.

A model made with its controllers' parameters open (``kernel.compile_simulation(simulation,
selected=("tunable",))``) runs with other values of them without being made again:
``Kernel(path).run_model(model_bytes, None, out_dir, values={"units.vsc.ctrl.loops.SRFPLL.kp_pu": 25.0})``.
The kernel refuses a value its model cannot take, and a parameter of the electrical network, saying why.
"""

from __future__ import annotations

import ctypes
import math
import tempfile
import traceback
from dataclasses import dataclass, field
from importlib import import_module
from pathlib import Path
from time import perf_counter
from typing import Any, Callable

from . import cpp
from . import kernel as translator
from .exporter import EXPORTERS


@dataclass
class Layout:
    """Where each value a loop reads and writes is among the places of its call: (name, place, kind),
    the kind as the export has it (``real``, ``bool``, ``complex``; a complex value takes two places)."""

    node: Any
    array: str
    inputs: list = field(default_factory=list)
    startup: int = 0
    state: list = field(default_factory=list)
    carried: list = field(default_factory=list)
    outputs: list = field(default_factory=list)
    observations: list = field(default_factory=list)
    # A limit the controller puts on one output after the loop (`limit_output`): (port, the limit object,
    # for the terminal one the place of the DC voltage it follows and its scale, the place of whether it
    # saturated). None for a loop without one.
    limit: Any = None
    count: int = 0

    @classmethod
    def of(cls, generator: Any, loop_name: str, node: Any) -> "Layout":
        # The export writes from a view of the controller in which parameters may be expressions;
        # the host runs the loop object itself, as the Python engine does.
        ctrl = getattr(generator.unit, "ctrl", None)
        graph = getattr(ctrl, "graph", None)
        layout = cls(graph.nodes[loop_name] if graph is not None else node, generator.m("external_" + loop_name))

        def place(kind):
            layout.count += 2 if kind == "complex" else 1
            return layout.count - (2 if kind == "complex" else 1)

        for port, signal in node.inputs.items():
            kind = "complex" if signal.complex_value else "real"
            layout.inputs.append((port, place(kind), kind))
        # what a loop reads of the start-up sequence: whether it runs, its ramp's value, whether it is complete
        layout.startup = place("real")
        place("real"), place("real")
        for local, value in node.get_state().items():
            kind = cpp._Expression.of(value).kind
            layout.state.append((local, place(kind), kind))
        # what the loop carries between its calls that others read, where it is a number (the rest,
        # such as a solver's last result, stays with the loop object)
        for name in node.carried:
            value = getattr(node, name)
            if isinstance(value, (bool, int, float, complex)):
                kind = cpp._Expression.of(value).kind
                layout.carried.append((name, place(kind), kind))
        for port, signal in node.outputs.items():
            kind = "complex" if signal.complex_value else "real"
            layout.outputs.append((port, place(kind), kind))
        for name in node.observe():
            layout.observations.append((name, place("real"), "real"))
        if graph is not None and loop_name in graph._limits:
            port, limit = graph._limits[loop_name]
            terminal = limit is getattr(ctrl, "_terminal_limit", None)
            layout.limit = (port, limit, place("real") if terminal else None,
                            ctrl._terminal_limit_scale if terminal else None, place("real"))
        return layout


class ExternalLoop:
    """The export's writer for a loop the host runs: the loop's members, and in its place in the
    controller the copy of what it reads into its places, the call, and the copy back."""

    shared_code = ""

    def __init__(self) -> None:
        # by the name of the places' array, which is the external's name in the kernel's model
        self.layouts: dict[str, Layout] = {}

    def _layout(self, generator, loop_name, node) -> Layout:
        layout = Layout.of(generator, loop_name, node)
        self.layouts.setdefault(layout.array, layout)
        return layout

    def members(self, generator, loop_name, node):
        layout = self._layout(generator, loop_name, node)
        lines = [f"{generator.cpp_type(value)} {generator.node(loop_name, local)} = {generator.literal(value)};"
                 for local, value in node.get_state().items()]
        lines += [f"double {generator.g(loop_name + '.' + name)} = {generator.number(value)};"
                  for name, value in node.observe().items()]
        lines += [f"{generator.cpp_type(getattr(node, name))} {generator.node(loop_name, name)} = {generator.literal(getattr(node, name))};"
                  for name, _, _ in layout.carried]
        return lines + [f"std::array<double, {layout.count}> {layout.array}{{}};"]

    @staticmethod
    def reset(_generator, _loop_name, _node):
        return []

    def lines(self, generator, loop_name, node):
        layout = self._layout(generator, loop_name, node)
        a = layout.array

        def put(at, kind, expression):
            if kind == "complex":
                return [f"{a}[{at}] = std::real({expression});", f"{a}[{at + 1}] = std::imag({expression});"]
            return [f"{a}[{at}] = {expression};"]

        def take(at, kind):
            return {"complex": f"Complex{{{a}[{at}], {a}[{at + 1}]}}", "bool": f"{a}[{at}] != 0.0"}.get(kind, f"{a}[{at}]")

        lines = [line for port, at, kind in layout.inputs for line in put(at, kind, generator.input(loop_name, port))]
        lines += [f"{a}[{layout.startup}] = {generator.m('startup_run')} ? 1.0 : 0.0;",
                  f"{a}[{layout.startup + 1}] = {generator.m('startup_value')};",
                  f"{a}[{layout.startup + 2}] = {generator.m('startup_complete')} ? 1.0 : 0.0;"]
        lines += [line for local, at, kind in layout.state
                  for line in put(at, kind, f"({generator._state(loop_name, local)} ? 1.0 : 0.0)" if kind == "bool"
                                  else generator._state(loop_name, local))]
        lines += [line for name, at, kind in layout.carried
                  for line in put(at, kind, f"({generator.node(loop_name, name)} ? 1.0 : 0.0)" if kind == "bool"
                                  else generator.node(loop_name, name))]
        if layout.limit is not None and layout.limit[2] is not None:
            lines.append(f"{a}[{layout.limit[2]}] = {generator.source('meas.u_dc')};")
        lines.append(f"pesk_external({a});")
        lines += [f"{generator._state(loop_name, local)} = {take(at, kind)};" for local, at, kind in layout.state]
        lines += [f"{generator.node(loop_name, name)} = {take(at, kind)};" for name, at, kind in layout.carried]
        lines += [f"{generator.g(loop_name + '.' + port)} = {take(at, kind)};" for port, at, kind in layout.outputs]
        lines += [f"{generator.g(loop_name + '.' + name)} = {take(at, kind)};" for name, at, kind in layout.observations]
        if layout.limit is not None:
            lines.append(f"{generator.m('command_saturated')} = {a}[{layout.limit[4]}] != 0.0;")
        return lines


def translate(simulation, chosen: Callable[[Any], bool], *, name: str = "run"):
    """The simulation as the kernel's model (the dictionary the translator makes), with the loops
    ``chosen`` takes handed to the host; and the layout of each external, in the model's order."""
    if "cpp" not in EXPORTERS:
        import_module(".cpp", __package__)
    writer = ExternalLoop()
    token = cpp.EXTERNAL_LOOPS.set(lambda node: writer if chosen(node) else None)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            result = EXPORTERS["cpp"](simulation, Path(tmp), name, (), False)
            source = result.files[0].read_text("utf-8")
    finally:
        cpp.EXTERNAL_LOOPS.reset(token)
    model = translator.Model(source, schedules=result.schedules, loop=result.loop).translate()
    # (an external that is one of the kernel's routines has no host loop: no layout)
    layouts = [writer.layouts.get(external["name"]) for external in model.get("externals", ())]
    return model, layouts, source


HOST_FUNCTION = ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_double,
                                 ctypes.POINTER(ctypes.c_double), ctypes.c_uint32)


def _value(places, at, kind):
    if kind == "complex":
        return complex(places[at], places[at + 1])
    return places[at] != 0.0 if kind == "bool" else places[at]


def _put(places, at, kind, value):
    if kind == "complex":
        value = complex(value)
        places[at], places[at + 1] = value.real, value.imag
    else:
        places[at] = float(value)


def call_loop(layout: Layout, t: float, places, outputs: dict) -> None:
    """One sampling instant of the loop: what it reads from its places, its own sampled code (as the
    Python engine calls it), what it writes back. Every value through the loop's own interfaces."""
    node = layout.node
    inputs = {port: _value(places, at, kind) for port, at, kind in layout.inputs}
    startup = node.startup
    startup.run, startup.value, startup.complete = (places[layout.startup] != 0.0, places[layout.startup + 1],
                                                    places[layout.startup + 2] != 0.0)
    node.set_state({local: _value(places, at, kind) for local, at, kind in layout.state})
    for name, at, kind in layout.carried:
        setattr(node, name, type(getattr(node, name))(_value(places, at, kind)))
    type(node).sample_evaluator(node, t, inputs, outputs)
    if layout.limit is not None:
        port, limit, u_dc, scale, saturated = layout.limit
        if u_dc is not None:   # (as the controller sets it at every sample)
            limit.limit = scale * max(0.0, places[u_dc])
        outputs[port] = limit.sample(t, outputs[port])
        places[saturated] = float(limit.saturated)
    state = node.get_state()
    for local, at, kind in layout.state:
        _put(places, at, kind, state[local])
    for name, at, kind in layout.carried:
        _put(places, at, kind, getattr(node, name))
    for port, at, kind in layout.outputs:
        _put(places, at, kind, outputs[port])
    observed = node.observe()
    for name, at, kind in layout.observations:
        _put(places, at, kind, observed[name])


class Kernel:
    """The native kernel library, and the host's function it calls back."""

    def __init__(self, path: str | Path, *, hold_lock: bool = True) -> None:
        # (PyDLL keeps the interpreter's lock through a run: a call back then does not take it again)
        self.library = (ctypes.PyDLL if hold_lock else ctypes.CDLL)(str(path))
        lib = self.library
        lib.pesk_load.restype = ctypes.c_void_p
        lib.pesk_load.argtypes = (ctypes.c_char_p, ctypes.c_size_t)
        lib.pesk_close.argtypes = (ctypes.c_void_p,)
        lib.pesk_run.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_double)
        lib.pesk_write.argtypes = (ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t)
        lib.pesk_external.argtypes = (HOST_FUNCTION, ctypes.c_void_p)
        lib.pesk_message_ptr.restype = ctypes.c_void_p
        lib.pesk_message_len.restype = ctypes.c_size_t
        lib.pesk_with.restype = ctypes.c_size_t
        lib.pesk_with.argtypes = (ctypes.c_char_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t)
        lib.pesk_with_ptr.restype = ctypes.c_void_p
        self.calls = 0
        self.seconds = 0.0

    def message(self) -> str:
        return ctypes.string_at(self.library.pesk_message_ptr(), self.library.pesk_message_len()).decode()

    def with_values(self, model_bytes: bytes, values: dict[str, float]) -> bytes:
        """The model with ``values`` for its open parameters, by name: as if it had been made with them."""
        text = "\n".join(f"{name}={float(value)!r}" for name, value in values.items()).encode()
        length = self.library.pesk_with(model_bytes, len(model_bytes), text, len(text))
        if not length:
            raise ValueError(self.message())
        return ctypes.string_at(self.library.pesk_with_ptr(), length)

    def run_model(self, model_bytes: bytes, host: Callable | None, out_dir: str | Path | None, *, engine: int = 1,
                  values: dict[str, float] | None = None) -> str:
        """Run a translated model with ``host(index, t, places, count)`` for its calls (None: it makes none), and
        with ``values`` for its open parameters; the run's report."""
        if values:
            model_bytes = self.with_values(model_bytes, values)
        failure = []

        def function(_user, index, t, places, count):
            try:
                if host is None:
                    raise RuntimeError("the model calls the host, and none was given")
                host(index, t, places, count)
                return 0
            except BaseException as error:   # (an exception may not cross the kernel: the run ends there, and it is raised)
                failure.append(error)
                traceback.print_exc()
                return 1

        self.function = HOST_FUNCTION(function)
        self.library.pesk_external(self.function, None)
        session = self.library.pesk_load(model_bytes, len(model_bytes))
        if not session:
            raise RuntimeError(self.message())
        try:
            ran = self.library.pesk_run(session, engine, math.inf)
            if failure:
                raise failure[0]
            if not ran:
                raise RuntimeError(self.message())
            report = self.message()
            if out_dir is not None:
                directory = str(out_dir).encode()
                if not self.library.pesk_write(session, directory, len(directory)):
                    raise OSError(self.message())
            return report
        finally:
            self.library.pesk_close(session)
            self.library.pesk_external(HOST_FUNCTION(), None)

    def run(self, simulation, out_dir, chosen: Callable[[Any], bool] | None = None, *, engine: int = 1) -> str:
        """Translate and run ``simulation`` with the loops ``chosen`` takes (by default those the export
        cannot write itself) run by their own code; the tables go to ``out_dir``."""
        chosen = chosen or (lambda node: not node.cpp_export)
        model, layouts, _ = translate(simulation, chosen)
        # (an external that is one of the kernel's routines has no layout: the kernel runs it, not the host)
        outputs = [None if layout is None else layout.node.initial_outputs() for layout in layouts]
        self.calls, self.seconds = 0, 0.0

        def host(index, t, places, _count):
            started = perf_counter()
            call_loop(layouts[index], t, places, outputs[index])
            self.seconds += perf_counter() - started
            self.calls += 1

        return self.run_model(translator.encode_binary(model), host, out_dir, engine=engine)
