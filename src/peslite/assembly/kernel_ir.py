"""The instruction set shared by the translator and the kernel.

A function is a flat list of six-integer instructions over two register files (f64 and bool) and
three memory spaces. Control is structured as in WebAssembly: IF/ELSE/END, BLOCK/END, LOOP/END,
and BR/BRIF name an enclosing construct by depth (0 is the innermost; a branch to a LOOP continues
it, to anything else leaves it).
"""

SLOTS, STATE, OUT = 0, 1, 2  # memory spaces: simulator slots, state vector, the function's output

OPS = [
    # name, operand roles (d = destination, f = f64 register, b = bool register, n = immediate)
    ("CONST", "dn"),          # d <- pool[n]
    ("BCONST", "dn"),         # d(bool) <- n
    ("MOV", "df"),
    ("BMOV", "db"),
    ("LOAD", "dnn"),          # d <- space[n][n]
    ("STORE", "nnf"),         # space[n][n] <- f
    ("LOADX", "dnnnf"),       # d <- space[base + int(f)], with base, length
    ("STOREX", "nnnff"),      # space[base + int(f)] <- f
    ("ADD", "dff"), ("SUB", "dff"), ("MUL", "dff"), ("DIV", "dff"),
    ("MIN", "dff"), ("MAX", "dff"),   # std::min(a, b) = b < a ? b : a; std::max(a, b) = a < b ? b : a
    ("NEG", "df"), ("ABS", "df"), ("SQRT", "df"), ("FLOOR", "df"), ("CEIL", "df"), ("TRUNC", "df"),
    ("SIN", "df"), ("COS", "df"), ("TAN", "df"), ("EXP", "df"), ("LOG", "df"), ("ATAN", "df"),
    ("ASIN", "df"), ("ACOS", "df"), ("SINH", "df"), ("COSH", "df"), ("TANH", "df"), ("LOG10", "df"),
    ("ATAN2", "dff"), ("POW", "dff"), ("HYPOT", "dff"), ("FMOD", "dff"), ("REMAINDER", "dff"),
    ("EQ", "dff"), ("NE", "dff"), ("LT", "dff"), ("GT", "dff"), ("LE", "dff"), ("GE", "dff"),
    ("AND", "dbb"), ("OR", "dbb"), ("NOT", "db"), ("BEQ", "dbb"), ("BNE", "dbb"),
    ("B2F", "db"), ("F2B", "df"), ("ISFINITE", "df"), ("SIGNBIT", "df"),
    ("SELECT", "dbff"), ("BSELECT", "dbbb"),
    ("IF", "b"), ("ELSE", ""), ("END", ""), ("BLOCK", ""), ("LOOP", ""),
    ("BR", "n"), ("BRIF", "nb"), ("RET", ""), ("TRAP", "n"),
    ("SINCOS", "ddf"),        # d1 <- sin(f), d2 <- cos(f); the same values as SIN and COS
    ("NOP", ""),
    # The host's function n (the model's `externals`) on space[n][n .. n + n], in place: it reads every
    # place and may write every one. For a part of a model that is code of the host's own (a controller
    # the kernel calls back at its sampling instants). Its effect cannot be undone: a call that has made
    # it is never run again (`tier::cut`).
    ("CALL", "nnnn"),
    ("EXPM1", "df"),          # exp(f) - 1 without the rounding of the subtraction
    # Two-lane f64 vector instructions, made by the kernel's pairing pass (kernel/src/vec.rs) and never by
    # the translator. V is a written vector register, v a read one; lane 0 is the lower address.
    ("VLOAD", "Vnn"),         # V <- (space[n][n], space[n][n + 1])
    ("VSTORE", "nnv"),        # space[n][n], space[n][n + 1] <- v
    ("VCONST", "Vnn"),        # V <- (pool[n], pool[n])
    ("VPACK", "Vff"),         # V <- (f, f)
    ("VEXTRACT", "dvn"),      # d <- lane n of v
    ("VSWAP", "Vv"),          # V <- (lane 1 of v, lane 0 of v)
    ("VADD", "Vvv"), ("VSUB", "Vvv"), ("VMUL", "Vvv"), ("VDIV", "Vvv"),
    ("VMIN", "Vvv"), ("VMAX", "Vvv"),   # per lane, the same comparisons as MIN and MAX
    ("VNEG", "Vv"), ("VABS", "Vv"), ("VSQRT", "Vv"),
    ("VSELECT", "Vbvv"),      # V <- b ? v : v, one condition for both lanes
    # Made by the kernel when it compiles the part of a function that has run (kernel/src/tier.rs), never
    # by the translator and never in a file: leave compiled code at exit n of the function, where the
    # interpreter goes on.
    ("EXIT", "n"),
    # CALLF f a n r m: model function f run with its parameters (its registers 0 .. n) given registers a .. a+n,
    # its results (its registers from its `ret` on, m of them) into r .. r+m. The translator makes a function
    # that several places call once; the kernel puts its code in the place of each call when it loads the
    # model (kernel/src/model.rs `inline`), so nothing after loading meets this instruction.
    ("CALLF", "nnnnn"),
    # NETWORK k a n r m: the model's network k (its tables: kernel/src/network.rs) on the mode and the inputs in
    # registers a .. a+n, its outputs into r .. r+m. Made by the translator where the export hands a network over
    # as tables; the kernel makes the instructions of each call from them when it loads the model, so nothing
    # after loading meets this one either.
    ("NETWORK", "nnnnn"),
]
# What each immediate operand must satisfy, checked once when a model is loaded (the executors do
# not check while running). One letter per operand, "." for a register:
#   p  an index into the constants          k  0 or 1               l  a lane, 0 or 1
#   s  a memory space                       i  one element of the space named before it
#   j  the first of two adjacent elements of that space
#   r  the first element of a range of that space, c  the number of elements in the range
#   e  an index into the model's externals (the host's functions)
#   x  not checked here (a branch depth is checked by linking; a trap code is free)
#   !  an instruction the kernel makes for itself: a model that contains it is refused
#   u  checked where the kernel puts the call in place (model.rs `inline`): a function, registers
# Every opcode with an immediate must be listed: generating ops.rs fails otherwise.
IMMEDIATES = {
    "CONST": ".p", "BCONST": ".k", "LOAD": ".si", "STORE": "si.", "LOADX": ".src.", "STOREX": "src..",
    "BR": "x", "BRIF": "x.", "TRAP": "x",
    "VLOAD": ".sj", "VSTORE": "sj.", "VCONST": ".pp", "VEXTRACT": "..l", "CALL": "esrc",
    "EXIT": "!", "CALLF": "uuuuu", "NETWORK": "uuuuu",
}
CODE = {name: index for index, (name, _) in enumerate(OPS)}


def checks(name, pattern):
    described = IMMEDIATES.get(name, "." * len(pattern))
    if len(described) != len(pattern) or any((a == "n") != (b != ".") for a, b in zip(pattern, described)):
        raise ValueError(f"{name}: IMMEDIATES must describe exactly the immediate operands of {pattern!r}")
    return described
BOOL_RESULT = {"BCONST", "BMOV", "EQ", "NE", "LT", "GT", "LE", "GE", "AND", "OR", "NOT", "BEQ", "BNE", "F2B",
               "ISFINITE", "SIGNBIT", "BSELECT"}


def roles(name, pattern):
    """Operand roles for analysis: F/B a written f64/bool register, f/b a read one, n an immediate."""
    return pattern.replace("d", "B" if name in BOOL_RESULT else "F")
WIDTH = 6


def rust():
    """The same table as Rust source."""
    lines = ["// Generated from front/ir.py; do not edit.", "#![allow(dead_code)]",
             f"pub const WIDTH: usize = {WIDTH};"]
    lines += [f"pub const {name}: i64 = {index};" for index, (name, _) in enumerate(OPS)]
    names = ", ".join(f'"{name}"' for name, _ in OPS)
    lines.append(f"pub const NAMES: [&str; {len(OPS)}] = [{names}];")
    patterns = ", ".join(f'"{roles(name, pattern)}"' for name, pattern in OPS)
    lines.append("/// Per opcode, the role of each operand: F/B a written f64/bool register, f/b a read one, n an immediate.")
    lines.append("/// V/v: a written/read two-lane vector register (the vector instructions, from VLOAD on).")
    lines.append(f"pub const ROLES: [&str; {len(OPS)}] = [{patterns}];")
    described = ", ".join(f'"{checks(name, pattern)}"' for name, pattern in OPS)
    lines.append("/// Per opcode, what each immediate operand must satisfy when a model is loaded (see front/ir.py).")
    lines.append(f"pub const CHECKS: [&str; {len(OPS)}] = [{described}];")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import sys
    open(sys.argv[1], "w").write(rust())
