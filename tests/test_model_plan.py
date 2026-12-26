"""Basic dependency detection and its use by the shared execution planner."""

import gc
import linecache
import random
import weakref

import pytest

from peslite.solver import Bag, Empty, Model, OutputMethod
from peslite.solver import model as kernel


def _successors(dependencies):
    successors = [[] for _ in dependencies]
    for node, deps in enumerate(dependencies):
        for dep in deps:
            successors[dep].append(node)
    return successors


def test_record_fields_have_one_ordered_contract_for_fixed_and_dynamic_records():
    class Base(Bag):
        __slots__ = ("base",)

    class Record(Base):
        __slots__ = ("value",)

    record = Record(value=2.0)
    record.base = 1.0
    assert kernel._record_fields(record) == ("base", "value")
    assert kernel._public_fields(record) == ("base", "value")

    class Dynamic:
        def method(self):
            return None

    dynamic = Dynamic()
    dynamic.first = 1.0
    dynamic._cache = 2.0
    assert kernel._record_fields(dynamic) == ("first", "_cache")
    assert kernel._public_fields(dynamic) == ("first",)


def test_dynamic_record_types_are_shared_only_for_the_same_semantic_layout():
    first = kernel.record_type("_Record", ("x", "y"))
    assert kernel.record_type("_Record", ("x", "y")) is first
    assert kernel.record_type("_Record", ("x",)) is not first
    assert kernel.record_type("_OtherRecord", ("x", "y")) is not first


def test_residual_components_exclude_blocked_downstream_nodes_from_the_loop():
    dependencies = [set(), {0}, {1, 3}, {2}, {3}, {4}, set(), {7}]
    successors = _successors(dependencies)
    order, residual = kernel._topological_order(dependencies, successors)
    assert set(order) == {0, 1, 6}
    assert set(residual) == {2, 3, 4, 5, 7}
    assert set(kernel._strong_components(successors, residual)) == {(2, 3), (4,), (5,), (7,)}


def test_dependency_analysis_matches_mutual_reachability():
    """Check SCC membership independently, including self edges and disconnected graphs."""
    rng = random.Random(317)
    for size in range(9):
        for _ in range(40):
            dependencies = [{dep for dep in range(size) if rng.random() < 0.2}
                            for _ in range(size)]
            successors = _successors(dependencies)
            order, residual = kernel._topological_order(dependencies, successors)
            position = {node: i for i, node in enumerate(order)}
            for node in order:
                assert all(dep in position and position[dep] < position[node]
                           for dep in dependencies[node])
            reach = []
            for node in range(size):
                seen, pending = {node}, [node]
                while pending:
                    for nxt in successors[pending.pop()]:
                        if nxt not in seen:
                            seen.add(nxt)
                            pending.append(nxt)
                reach.append(seen)
            expected = {tuple(member for member in range(size)
                              if member in reach[node] and node in reach[member])
                        for node in range(size)}
            actual = {(node,) for node in order}
            actual.update(kernel._strong_components(successors, residual))
            assert actual == expected
            cyclic = {node for component in expected
                      if len(component) > 1 or component[0] in dependencies[component[0]]
                      for node in component}
            assert set(residual) == {node for member in cyclic for node in reach[member]}


def test_component_plan_orders_acyclic_nodes_and_condensed_cycles():
    dependencies = ((), (0,), (1, 3), (2,), (3,), (4,), ())
    assert kernel._component_plan(dependencies) == (
        (0,), (6,), (1,), (2, 3), (4,), (5,),
    )


def test_residual_analysis_does_not_depend_on_the_python_recursion_limit():
    dependencies = [{0}] + [{node - 1} for node in range(1, 2500)]
    successors = _successors(dependencies)
    order, residual = kernel._topological_order(dependencies, successors)
    assert not order
    assert set(kernel._strong_components(successors, residual)) == {
        (node,) for node in range(len(dependencies))}


class _Input(Bag):
    __slots__ = ("x", "feedback")


class _Signal(Bag):
    __slots__ = ("x",)


class _Feedthrough:
    state_names = ()
    outputs_need_inputs = True

    def __init__(self, offset=1.0, gain=0.5):
        self.state, self.input, self.output = Empty(), _Input(), _Signal()
        self.offset, self.gain, self.calls = offset, gain, 0

    def set_outputs(self, _t):
        self.calls += 1
        self.output.x = self.offset + self.gain * (self.input.x + self.input.feedback)

    def rhs(self, _t):
        return ()


def test_stateless_output_only_connection_is_not_evaluated_by_rhs():
    class Deferred(_Feedthrough):
        output_stages = (OutputMethod(
            "set_outputs", ("x", "feedback"), ("x",), rhs=False,
        ),)

        def __init__(self):
            super().__init__()
            self.input.x = self.input.feedback = 0.0
            self.output.x = 0.0

    source, observer = Deferred(), Deferred()
    model = Model([source, observer], {(observer, "x"): (source, "x")})

    assert model.rhs_list(0.0, []) == []
    assert source.calls == observer.calls == 0
    model.evaluate_outputs(0.0)
    assert source.calls == observer.calls == 1
    assert observer.output.x == 1.5

    class Integrator(_Feedthrough):
        state_names = ("x",)

        def __init__(self):
            super().__init__()
            self.state = _Signal(x=0.0)
            self.input.x = self.input.feedback = self.output.x = 0.0

        def rhs(self, _t):
            return (self.input.x,)

    source, integrator = Deferred(), Integrator()
    continuous = Model([source, integrator], {(integrator, "x"): (source, "x")})
    assert continuous.rhs_list(0.0, [0.0]) == [1.0]
    assert source.calls == 1


def test_identical_plans_share_code_but_bind_independent_subsystems():
    first, second = _Feedthrough(offset=2.0), _Feedthrough(offset=5.0)
    left = Model({"part": first}, {})
    right = Model({"part": second}, {})
    code = left.rhs_list.__code__
    assert right.rhs_list.__code__ is code
    left.rhs_list(0.0, [])
    right.rhs_list(0.0, [])
    assert (first.output.x, second.output.x) == (2.0, 5.0)

    second.output_stages = (OutputMethod("set_outputs", ("x", "feedback"), ("x",), rhs=False),)
    right.rebuild_evaluation_plan()
    changed = right.rhs_list.__code__.co_filename
    assert changed != code.co_filename
    assert linecache.getlines(changed) == right.compiled_source.splitlines(True)
    assert linecache.getlines(code.co_filename) == left.compiled_source.splitlines(True)
    del second.output_stages
    right.rebuild_evaluation_plan()
    assert right.rhs_list.__code__ is code
    assert changed not in linecache.cache


@pytest.mark.parametrize("cyclic", [False, True])
def test_generated_source_cache_follows_model_lifetime(cyclic):
    def cached_models():
        return {name for name in linecache.cache if name.startswith("<peslite model ")}

    gc.collect()
    before = cached_models()
    live = Model({"live": _Feedthrough()}, {})
    filename = live.rhs_list.__code__.co_filename
    cleanups = weakref.getweakrefcount(live)
    for _ in range(3):
        live.rebuild_evaluation_plan()
    assert weakref.getweakrefcount(live) == cleanups
    assert linecache.getlines(filename) == live.compiled_source.splitlines(keepends=True)
    released = []
    for name in ("live", "temporary") * 16:
        part = _Feedthrough()
        temporary = Model({name: part}, {})
        if cyclic:
            part.owner = temporary
        released.append(weakref.ref(temporary))
        assert linecache.getlines(temporary.rhs_list.__code__.co_filename)
        del temporary, part
    gc.collect()
    assert all(ref() is None for ref in released)
    assert cached_models() == before | {filename}
    live.evaluate_outputs(0.0)
    assert live.subsystems[0].output.x == pytest.approx(1.0)
    assert linecache.getlines(filename) == live.compiled_source.splitlines(keepends=True)
    del live
    gc.collect()
    assert cached_models() == before


def test_acyclic_model_skips_scc_even_for_a_deep_signal_chain(monkeypatch):
    def unexpected_scc(*_args):
        pytest.fail("SCC analysis must not run on an acyclic model")

    monkeypatch.setattr(kernel, "_strong_components", unexpected_scc)
    blocks = [_Feedthrough(gain=1.0) for _ in range(1200)]
    connections = {(dst, "x"): (src, "x") for src, dst in zip(blocks, blocks[1:])}
    model = Model(blocks, connections)
    model.evaluate_outputs(0.0)
    assert not model.algebraic_loops
    assert blocks[-1].output.x == 1200.0
    assert len(model._plan) == 2399


def test_model_only_analyzes_residual_and_solves_distinct_loops_in_order(monkeypatch):
    observed = []
    analyze = kernel._strong_components

    def capture(successors, nodes):
        observed.append(set(nodes))
        return analyze(successors, nodes)

    monkeypatch.setattr(kernel, "_strong_components", capture)
    source = _Feedthrough(offset=2.0)
    first, second, downstream = (_Feedthrough() for _ in range(3))
    model = Model(
        {"source": source, "first": first, "second": second, "downstream": downstream},
        {(first, "x"): (source, "x"), (first, "feedback"): (first, "x"),
         (second, "x"): (first, "x"), (second, "feedback"): (second, "x"),
         (downstream, "x"): (second, "x")},
    )
    # Source output (0) and the first input copy (4) are topologically sortable.
    assert observed == [set(range(9)) - {0, 4}]
    assert [set(loop.labels) for loop in model.algebraic_loops] == [
        {"first.set_outputs", "first.input.feedback"},
        {"second.set_outputs", "second.input.feedback"},
    ]
    model.evaluate_outputs(0.0)
    assert first.output.x == pytest.approx(4.0)
    assert second.output.x == pytest.approx(6.0)
    assert downstream.output.x == pytest.approx(4.0)


def test_converged_scalar_feedback_needs_one_evaluation_without_a_warm_start():
    block = _Feedthrough(offset=0.0, gain=0.5)
    model = Model({"block": block}, {(block, "feedback"): (block, "x")})
    loop, = model.algebraic_loops
    block.calls = 0

    loop._scalar(0.0)

    assert block.calls == 1


def test_state_feedback_is_not_direct_feedthrough():
    class Integrator(_Feedthrough):
        state_names = ("x",)
        outputs_need_inputs = False

        def __init__(self):
            super().__init__()
            self.state = self.output = _Signal(x=3.0)

        def rhs(self, _t):
            return (self.input.x,)

    state, feedback = Integrator(), _Feedthrough()
    model = Model([state, feedback], {(feedback, "x"): (state, "x"),
                                     (state, "x"): (feedback, "x")})
    assert not model.algebraic_loops
    assert model.rhs_list(0.0, [3.0]) == [2.5]


def test_output_stage_dependencies_do_not_create_an_artificial_loop():
    class Outputs(Bag):
        __slots__ = ("value", "driven")

    class Staged(_Feedthrough):
        state_names = ("x",)
        output_stages = (OutputMethod("observe", (), ("value",)),
                         OutputMethod("drive", ("x",), ("driven",)))

        def __init__(self):
            super().__init__()
            self.state, self.output = _Signal(x=3.0), Outputs()

        def observe(self, _t):
            self.output.value = self.state.x

        def drive(self, _t):
            self.output.driven = 2.0 * self.input.x

        def rhs(self, _t):
            return (self.input.x,)

    staged, feedback = Staged(), _Feedthrough()
    model = Model([staged, feedback], {(feedback, "x"): (staged, "value"),
                                      (staged, "x"): (feedback, "x")})
    assert not model.algebraic_loops
    assert model.rhs_list(0.0, [3.0]) == [2.5]
    assert staged.output.driven == 5.0


@pytest.mark.parametrize("cyclic", [False, True])
def test_held_input_refresh_uses_the_same_dependency_plan(cyclic):
    driven, consumer, independent = (_Feedthrough() for _ in range(3))
    connections = {(consumer, "x"): (driven, "x")}
    if cyclic:
        connections[driven, "feedback"] = driven, "x"
    model = Model([independent, consumer, driven], connections,
                  {(driven, "x"): "held"})
    model.evaluate_outputs(0.0)
    calls = independent.calls
    model.set_zoh_input("held", 4.0)
    model.sync_zoh(0.0)
    expected = 6.0 if cyclic else 3.0
    assert driven.output.x == pytest.approx(expected)
    assert consumer.output.x == pytest.approx(1.0 + 0.5 * expected)
    assert independent.calls == calls


@pytest.mark.parametrize("cyclic", [False, True])
def test_selected_output_evaluator_uses_the_common_dependency_closure(cyclic):
    source, consumer, unrelated = (_Feedthrough() for _ in range(3))
    connections = {(consumer, "x"): (source, "x")}
    if cyclic:
        connections[(source, "feedback")] = source, "x"
    model = Model(
        {"source": source, "consumer": consumer, "unrelated": unrelated},
        connections,
    )

    evaluate = model.output_evaluator(((consumer, "x"),))
    evaluate(0.0, ())

    assert source.calls >= 1
    assert consumer.calls == 1
    assert unrelated.calls == 0


def test_held_numpy_scalars_enter_the_generated_equations_as_python_scalars():
    """NumPy scalar arithmetic is several times slower than Python's, with equal results."""
    import numpy as np

    driven, consumer = _Feedthrough(), _Feedthrough()
    model = Model([consumer, driven], {(consumer, "x"): (driven, "x")}, {(driven, "x"): "held"})
    model.set_zoh_input("held", np.float64(4.0))
    assert type(driven.input.x) is float and driven.input.x == 4.0
    model.set_zoh_input("held", np.complex128(1.0 + 2.0j))
    assert type(driven.input.x) is complex and driven.input.x == 1.0 + 2.0j


def test_inline_bindings_match_whole_names_and_are_replaced_once():
    program = kernel._InlineProgram.capture(
        ["value = x1 + x10"], ("value + x1",), {"x": 0, "x1": 1, "x10": 10},
    )
    assert program.namespace == {"x1": 1, "x10": 10}
    assert program.substitute({"x1": "x10", "x10": "other"}) == (
        ["value = x10 + other"], ("value + x10",),
    )


def test_group_rhs_uses_the_same_inline_lowering_as_the_full_model():
    import numpy as np

    class State(Bag):
        __slots__ = ("x",)

    class Input(Bag):
        __slots__ = ("a",)

    class Output(Bag):
        __slots__ = ("v",)

    class Part:
        state_names = ("x",)
        outputs_need_inputs = False

        def __init__(self, value):
            self.state = State(x=value)
            self.input = Input(a=0.0)
            self.output = Output(v=0.0)

        def set_outputs(self, t):
            self.output.v = self.state.x + t

        def rhs(self, _t):
            return (self.input.a - self.state.x,)

    Part.set_outputs._peslite_inline_program = kernel._InlineProgram(
        ("self.output.v = self.state.x + t",), (), {}
    )
    Part.rhs._peslite_inline_program = kernel._InlineProgram(
        (), ("self.input.a - self.state.x",), {}
    )

    source, driven = Part(1.0), Part(2.0)
    model = Model(
        {"source": source, "driven": driven},
        {(driven, "a"): (source, "v")},
    )
    group = model.groups({"driven": "inner"})["inner"]
    state = model.get_initial_values()

    derivative = model.rhs_group(0.25, state, group)
    np.testing.assert_allclose(derivative, [0.0, -0.75], rtol=0.0, atol=1e-15)
    assert "rhs" not in group.run_rhs_plan.__code__.co_names
    assert "set_outputs" not in group.run_rhs_plan.__code__.co_names

    driven.input.a = 0.9
    derivative = model.rhs_group(0.25, state, group, own=True)
    np.testing.assert_allclose(derivative, [0.0, -1.1], rtol=0.0, atol=1e-15)


def test_group_rhs_evaluates_each_complex_inline_result_once():
    import numpy as np

    class Part:
        def __init__(self):
            self.calls = 0

        def value(self):
            self.calls += 1
            return 3.0 + 4.0j

        def rhs(self, _t):
            return (self.value(),)

    Part.rhs._peslite_inline_program = kernel._InlineProgram(
        (), ("self.value()",), {}
    )
    part = Part()
    group = kernel.GroupPlan(
        (), np.zeros(2, dtype=bool), (), (), (), (),
        ((part, ((0, True),)),),
    )
    derivative = np.zeros(2)
    group.run_rhs_plan(0.0, derivative)

    np.testing.assert_array_equal(derivative, [3.0, 4.0])
    assert part.calls == 1
