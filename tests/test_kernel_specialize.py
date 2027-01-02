"""The kernel translator where a statement needs a run-time integer as a known number.

Such a statement (a loop whose bounds come from a constant table at the integer's place, a place in a local
array chosen by the integer) is made once per number the integer can have, each behind a comparison, and
what follows it is made once. Small C++ bodies are translated in the frame of an exported example and run
by a reference interpreter of the instructions written here; nothing here runs the kernel.
"""

from __future__ import annotations

import math

import pytest

import peslite
from conftest import EXAMPLES
from peslite.assembly import kernel
from peslite.assembly import kernel_ir as ir

pytestmark = pytest.mark.long

NAMES = [name for name, _ in ir.OPS]
TABLES = """
    static constexpr std::array<std::size_t, 4> offsets{{0, 2, 3, 6}};
    static constexpr std::array<double, 6> data{{1.0, 2.0, 4.0, 8.0, 16.0, 32.0}};
    static constexpr std::array<std::size_t, 3> roots{{1, 0, 1}};
"""
OFFSETS, DATA, ROOTS = [0, 2, 3, 6], [1.0, 2.0, 4.0, 8.0, 16.0, 32.0], [1, 0, 1]
ARITHMETIC = {"ADD": lambda p, q: p + q, "SUB": lambda p, q: p - q, "MUL": lambda p, q: p * q, "DIV": lambda p, q: p / q}
COMPARE = {"EQ": lambda p, q: p == q, "NE": lambda p, q: p != q, "LT": lambda p, q: p < q, "GT": lambda p, q: p > q,
           "LE": lambda p, q: p <= q, "GE": lambda p, q: p >= q}


class Trap(Exception):
    """The function stopped the model."""


@pytest.fixture(scope="module")
def export(tmp_path_factory):
    """The C++ text of a small example, the frame the bodies are translated in, and its loop's description."""
    simulation = peslite.validate_model(peslite.load(EXAMPLES / "port-injection-example.pes"))
    result = simulation.export("cpp", tmp_path_factory.mktemp("export"), name="case")
    return result.files[0].read_text("utf-8"), result.loop


def _build(export, body, parameters=(("i", "pick"), ("i", "other"), ("f", "x"))):
    """`body` translated as a function of `parameters` that returns a number; its instructions and constants."""
    model = kernel.Model(export[0], loop=export[1])
    function = model.functions[model.build("test", parameters=parameters, result="f", tokens=kernel.tokenize(TABLES + body))]
    return function, [value for _, value in sorted(model.pool.values())]


def _end(code, start, at_else=False):
    """The END (or, with `at_else`, the ELSE) that closes the construct opened at `start`."""
    depth = 0
    for k in range(start + 1, len(code)):
        name = NAMES[code[k][0]]
        if name in ("IF", "BLOCK", "LOOP"):
            depth += 1
        elif name == "ELSE" and depth == 0 and at_else:
            return k
        elif name == "END":
            if depth == 0:
                return k
            depth -= 1
    raise AssertionError(f"the construct at {start} is not closed")


def _run(function, pool, *arguments):
    """The function's result for `arguments`, instruction by instruction (Trap where it stops the model)."""
    code = [function["code"][k:k + ir.WIDTH] for k in range(0, len(function["code"]), ir.WIDTH)]
    f, b, stack, at = list(arguments) + [0.0] * function["nf"], [False] * function["nb"], [], 0
    while at < len(code):
        name, (x, y, z, w, _) = NAMES[code[at][0]], code[at][1:]
        at += 1
        if name == "CONST":
            f[x] = pool[y]
        elif name == "BCONST":
            b[x] = bool(y)
        elif name == "MOV":
            f[x] = f[y]
        elif name == "BMOV":
            b[x] = b[y]
        elif name in ARITHMETIC:
            f[x] = ARITHMETIC[name](f[y], f[z])
        elif name in COMPARE:
            b[x] = COMPARE[name](f[y], f[z])
        elif name == "SIN":
            f[x] = math.sin(f[y])
        elif name == "NEG":
            f[x] = -f[y]
        elif name == "OR":
            b[x] = b[y] or b[z]
        elif name == "AND":
            b[x] = b[y] and b[z]
        elif name == "NOT":
            b[x] = not b[y]
        elif name == "B2F":
            f[x] = float(b[y])
        elif name == "F2B":
            b[x] = f[y] != 0.0
        elif name == "SELECT":
            f[x] = f[z] if b[y] else f[w]
        elif name in ("BLOCK", "LOOP"):
            stack.append((name, at - 1))
        elif name == "IF":
            stack.append((name, at - 1))
            if not b[x]:
                at = _end(code, at - 1, at_else=True)
                if NAMES[code[at][0]] == "END":
                    stack.pop()
                at += 1
        elif name == "ELSE":
            at = _end(code, stack.pop()[1]) + 1
        elif name == "END":
            stack.pop()
        elif name in ("BR", "BRIF"):
            if name == "BRIF" and not b[y]:
                continue
            del stack[len(stack) - x:]
            kind, start = stack[-1]
            if kind == "LOOP":
                at = start + 1
            else:
                stack.pop()
                at = _end(code, start) + 1
        elif name == "TRAP":
            raise Trap
        else:
            raise NotImplementedError(name)
    return f[function["ret"][1]]


def _stops(function, pool, *arguments):
    try:
        _run(function, pool, *arguments)
    except Trap:
        return True
    return False


def _count(function, name):
    return function["code"][::ir.WIDTH].count(ir.CODE[name])


def test_repeated_statements_and_one_continuation(export):
    """Two statements need the integer (the loop's bounds; a place in a local array); the statements between and
    after them are made once, and so is each part of the table."""
    function, pool = _build(export, """
    const std::size_t slot = pick;
    std::array<double, 2> values{};
    const std::size_t begin = offsets[slot];
    for (std::size_t k = begin; k < offsets[slot + 1]; ++k) values[(k - begin) % 2] += data[k];
    double middle = std::sin(x);
    double result = values[roots[slot]] + middle;
    return result * std::sin(result);
    """)
    for slot in range(3):
        values = [0.0, 0.0]
        for k in range(OFFSETS[slot], OFFSETS[slot + 1]):
            values[(k - OFFSETS[slot]) % 2] += DATA[k]
        result = values[ROOTS[slot]] + math.sin(0.3)
        assert _run(function, pool, float(slot), 0.0, 0.3) == result * math.sin(result)
    assert _stops(function, pool, 3.0, 0.0, 0.3) and _stops(function, pool, -1.0, 0.0, 0.3)
    assert _count(function, "SIN") == 2               # the statements that do not need the integer: once
    assert _count(function, "ADD") == len(DATA) + 3   # every element of the table once; the declared sum per value
    assert _count(function, "TRAP") == 2              # one per statement made per value


def test_two_integers_nested(export):
    function, pool = _build(export, """
    const std::size_t low = pick;
    const std::size_t high = other;
    double sum = 0.0;
    for (std::size_t k = offsets[low]; k < offsets[high + 1]; ++k) sum += data[k];
    return sum + x;
    """)
    for low in range(4):
        for high in range(3):
            assert _run(function, pool, float(low), float(high), 0.5) == sum(DATA[OFFSETS[low]:OFFSETS[high + 1]], 0.0) + 0.5
    assert _stops(function, pool, 4.0, 0.0, 0.5) and _stops(function, pool, 0.0, 3.0, 0.5)


def test_asked_from_an_inner_block_and_inside_a_loop_tried_as_counted(export):
    """The statement of the integer's own block is made per value, also where the one that asks is deep inside it: in
    a block, and in a loop long enough to be tried as a counted one first (which is undone and leaves no trace)."""
    function, pool = _build(export, """
    const std::size_t slot = pick;
    double sum = 0.0;
    if (x > 0.0) {
        for (std::size_t pass = 0; pass < 20; ++pass) {
            std::array<double, 2> values{{x, 2.0 * x}};
            for (std::size_t k = offsets[slot]; k < offsets[slot + 1]; ++k) sum += data[k] * values[k % 2];
        }
    }
    const std::size_t again = offsets[slot];
    return sum + again;
    """)
    for slot in range(3):
        expected = 0.0
        for _ in range(20):
            for k in range(OFFSETS[slot], OFFSETS[slot + 1]):
                expected += DATA[k] * [0.25, 0.5][k % 2]
        assert _run(function, pool, float(slot), 0.0, 0.25) == expected + OFFSETS[slot]
        assert _run(function, pool, float(slot), 0.0, -1.0) == OFFSETS[slot]
    assert _stops(function, pool, 5.0, 0.0, 0.25)


def test_a_declaration_made_per_value_is_one_variable_after(export):
    function, pool = _build(export, """
    const std::size_t slot = pick;
    std::array<double, 2> values{{x, 2.0 * x}};
    for (std::size_t k = offsets[slot]; k < offsets[slot + 1]; ++k) values[k % 2] += data[k];
    const double chosen = values[roots[slot]], twice = 2.0 * chosen;
    const bool large = values[roots[slot]] > 3.0;
    return large ? chosen + twice : -chosen;
    """)
    for slot in range(3):
        values = [0.5, 1.0]
        for k in range(OFFSETS[slot], OFFSETS[slot + 1]):
            values[k % 2] += DATA[k]
        chosen = values[ROOTS[slot]]
        assert _run(function, pool, float(slot), 0.0, 0.5) == (chosen + 2.0 * chosen if chosen > 3.0 else -chosen)


def test_no_place_in_the_table_is_only_the_stop(export):
    function, pool = _build(export, """
    const std::size_t slot = pick;
    double sum = x;
    for (std::size_t k = offsets[slot + 4]; k < offsets[slot + 5]; ++k) sum += data[k];
    return sum;
    """)
    assert all(_stops(function, pool, float(slot), 0.0, 1.0) for slot in range(-1, 5))
    assert _count(function, "ADD") == 0 and _count(function, "TRAP") == 1


def test_an_integer_that_changes_is_not_specialized(export):
    with pytest.raises(kernel.Unsupported, match="a loop without constant bounds"):
        _build(export, """
    std::size_t slot = pick;
    double sum = 0.0;
    for (std::size_t k = offsets[slot]; k < offsets[slot + 1]; ++k) sum += data[k];
    return sum;
    """)
