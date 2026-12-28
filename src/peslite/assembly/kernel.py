"""Translate an exported simulator (the C++ the exporter writes) into kernel model data.

The exported C++ is the only complete form of a case today, so this reads it: members become
slots, member functions become instruction lists with every call inlined, and the settings of the
main loop become plain data. The kernel then owns the loop and the numerics.
"""
import json
import math
import re
import sys

from importlib import import_module
import io
from pathlib import Path
import tempfile

from . import kernel_ir as ir
from .kernel_ir import CODE, OUT, SLOTS, STATE
from .exporter import EXPORTERS

sys.setrecursionlimit(1_000_000)


class Unsupported(Exception):
    pass


TEMPLATED = r"static_cast|std::max|std::min|std::array|std::numeric_limits|reconcile_circuits|MovingWindow|RMSWindow|std::vector|std::pair"
TOKEN = re.compile(rf'''
    (?P<space>\s+|//[^\n]*)
  | (?P<string>"(?:[^"\\]|\\.)*")
  | (?P<char>'(?:[^'\\]|\\.)')
  | (?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>(?:{TEMPLATED})<[^<>;()]*>(?:::\w+)?|[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*)
  | (?P<op>\+\+|--|\+=|-=|\*=|/=|&&|\|\||<=|>=|==|!=|<<|>>|->|[-+*/%!<>?:(){{}}\[\],=;.&|])
''', re.X)


def tokenize(text):
    out, position = [], 0
    while position < len(text):
        match = TOKEN.match(text, position)
        if not match:
            raise Unsupported(f"cannot read {text[position:position + 50]!r}")
        position = match.end()
        if match.lastgroup != "space":
            out.append((match.lastgroup, match[0]))
    out.append(("end", ""))
    return out


# --- expressions -------------------------------------------------------------------------------

LEVELS = (("||",), ("&&",), ("==", "!="), ("<", ">", "<=", ">="), ("+", "-"), ("*", "/", "%"))
TYPES = ("double", "bool", "Complex", "auto", "int", "long long", "std::size_t", "long", "std::string",
         "std::string_view", "State")


class Parser:
    def __init__(self, items, at=0):
        self.items, self.at = items, at

    def peek(self, ahead=0):
        return self.items[self.at + ahead][1]

    def kind(self, ahead=0):
        return self.items[self.at + ahead][0]

    def take(self, expected=None):
        kind, value = self.items[self.at]
        if expected is not None and value != expected:
            context = " ".join(v for _, v in self.items[max(0, self.at - 8):self.at + 6])
            raise Unsupported(f"expected {expected!r}, found {value!r} near: {context}")
        self.at += 1
        return value

    def expression(self):
        condition = self.binary(0)
        if self.peek() == "?":
            self.take()
            when_true = self.expression()
            self.take(":")
            return ("?", condition, when_true, self.expression())
        return condition

    def binary(self, level):
        if level == len(LEVELS):
            return self.unary()
        left = self.binary(level + 1)
        while self.peek() in LEVELS[level]:
            op = self.take()
            left = (op, left, self.binary(level + 1))
        return left

    def unary(self):
        value = self.peek()
        if value in ("-", "!", "+", "*"):
            self.take()
            operand = self.unary()
            return operand if value in ("+", "*") else ("neg" if value == "-" else "not", operand)
        return self.postfix()

    def arguments(self, close):
        out = []
        while self.peek() != close:
            out.append(self.expression())
            if self.peek() == ",":
                self.take()
        self.take(close)
        return out

    def skip_balanced(self):
        """Step over one brace block starting at `{`; its token range."""
        start, depth = self.at, 0
        while True:
            value = self.take()
            depth += value == "{"
            depth -= value == "}"
            if depth == 0:
                return start, self.at

    def postfix(self):
        kind, value = self.items[self.at]
        self.at += 1
        if kind == "number":
            tree = ("num", float(value), value.isdigit())
        elif kind == "string":
            tree = ("str", value)
        elif kind == "char":
            tree = ("str", value)
        elif value == "(":
            tree = self.expression()
            self.take(")")
        elif value == "{":
            tree = ("init", self.arguments("}"))
        elif value == "[":
            # a lambda: [&](params) -> type { body }
            self.take("&"), self.take("]"), self.take("(")
            while self.take() != ")":
                pass
            result = None
            if self.peek() == "->":
                self.take()
                result = self.take()
            while self.peek() != "{":   # attributes
                self.take()
            tree = ("lambda", result, self.skip_balanced())
        elif kind != "name":
            context = " ".join(v for _, v in self.items[max(0, self.at - 8):self.at + 6])
            raise Unsupported(f"unexpected {value!r} near: {context}")
        elif value in ("true", "false"):
            tree = ("bool", value == "true")
        elif value == "nullptr":
            tree = ("bool", False)
        else:
            tree = ("name", value)
        while True:
            following = self.peek()
            if following == "(" and tree[0] in ("name", "lambda", "member"):
                self.take()
                arguments = self.arguments(")")
                if tree[0] == "member":
                    tree = ("method", tree[1], tree[2], arguments)
                elif tree[0] == "lambda":
                    tree = ("invoke", tree, arguments)
                else:
                    tree = ("call", tree[1], arguments)
            elif following == "{" and tree[0] == "name" and (tree[1] == "Complex" or tree[1].startswith("std::array")):
                self.take()
                tree = ("call", tree[1], self.arguments("}"))
            elif following == "[":
                self.take()
                index = self.expression()
                self.take("]")
                tree = ("index", tree, index)
            elif following == ".":
                self.take()
                tree = ("member", tree, self.take())
            else:
                return tree


def walk(tree):
    yield tree
    for part in tree[1:]:
        if isinstance(part, tuple) and part and isinstance(part[0], str):
            yield from walk(part)
        elif isinstance(part, list):
            for item in part:
                yield from walk(item)


MATH1 = {"std::sin": "SIN", "std::cos": "COS", "std::tan": "TAN", "std::exp": "EXP", "std::log": "LOG",
         "std::atan": "ATAN", "std::asin": "ASIN", "std::acos": "ACOS", "std::sinh": "SINH",
         "std::cosh": "COSH", "std::tanh": "TANH", "std::log10": "LOG10", "std::sqrt": "SQRT",
         "std::floor": "FLOOR", "std::ceil": "CEIL", "std::trunc": "TRUNC", "std::fabs": "ABS"}
MATH2 = {"std::atan2": "ATAN2", "std::pow": "POW", "std::hypot": "HYPOT", "std::fmod": "FMOD",
         "std::remainder": "REMAINDER"}
INTEGER = ("int", "long long", "std::size_t", "long")
ROOT3_2 = 0.866025403784438646763723170752936


class Member:
    def __init__(self, kind, slot, count, initial):
        self.kind, self.slot, self.count, self.initial = kind, slot, count, initial


class Definition:
    def __init__(self, result, name, parameters, tokens):
        self.result, self.name, self.parameters, self.tokens = result, name, parameters, tokens


class Source:
    """The exported file split into constants, members and member functions."""

    def __init__(self, text):
        self.text = text
        self.constants = {name: float(value) for name, value in
                          re.findall(r"^constexpr (?:double|std::size_t) (\w+) = ([-+\w.]+);", text, re.M)}
        self.members, self.order, self.functions, self.slots = {}, [], {}, 0
        self.state_initial = None
        start = text.index("struct RuntimeParameters {")
        if not text.startswith("struct RuntimeParameters {};", start):
            self.declare(text[start:text.index("\n};", start)].split("\n")[1:], prefix="parameters.")
        start = text.index("class Simulator {\npublic:\n") + len("class Simulator {\npublic:\n")
        self.split(text[start:text.index("\n};\n", start)])
        for match in re.finditer(r"^inline (double|bool) (\w+)\(([^)]*)\) noexcept \{\n(.*?)\n\}", text, re.M | re.S):
            self.functions.setdefault(match[2], Definition(match[1], match[2], self.parameters(match[3]),
                                                           tokenize(match[4])))

    def slot(self, name, kind, count, initial):
        self.members[name] = Member(kind, self.slots if count else -1, count, initial)
        self.order.append(name)
        self.slots += count

    def parameters(self, text):
        out = []
        for part in self.commas(text):
            part = part.strip()
            if not part:
                continue
            default = None
            if "=" in part:
                part, default = (piece.strip() for piece in part.split("=", 1))
            pieces = part.rsplit(None, 1)
            out.append((pieces[0].strip(), pieces[1].strip("&*"), default))
        return out

    @staticmethod
    def commas(text):
        depth, start = 0, 0
        for position, character in enumerate(text):
            depth += character in "({[<"
            depth -= character in ")}]>"
            if character == "," and depth == 0:
                yield text[start:position]
                start = position + 1
        yield text[start:]

    def declare(self, lines, prefix=""):
        for line in lines:
            line = line.strip()
            match = re.match(r"(?:const |static |constexpr |mutable )*(std::array<double, (\d+)>|MovingWindow<(\d+)>|long long|[\w:]+(?:<[^;=]*?>)?) (.*);$", line)
            if not match:
                continue
            kind, declarators = match[1], match[4]
            if kind == "State":
                self.state_initial = declarators[declarators.index("{") + 1:declarators.rindex("}")]
                continue
            # declarators split on commas outside brackets ("<" is not a bracket here: expressions compare)
            parts, depth, begin = [], 0, 0
            for position, character in enumerate(declarators):
                depth += character in "({["
                depth -= character in ")}]"
                if character == "," and depth == 0:
                    parts.append(declarators[begin:position])
                    begin = position + 1
            parts.append(declarators[begin:])
            for declarator in parts:
                declarator = declarator.strip()
                found = re.match(r"\w+", declarator)
                if not found:
                    raise Unsupported(f"member declaration {line[:120]!r}")
                name = found[0]
                rest = declarator[len(name):].strip()
                initial = rest[1:].strip() if rest.startswith("=") else rest if rest.startswith("{") else None
                if kind == "double":
                    self.slot(prefix + name, "f", 1, initial)
                elif kind == "bool":
                    self.slot(prefix + name, "b", 1, initial)
                elif kind == "Complex":
                    self.slot(prefix + name, "c", 2, initial)
                elif kind in INTEGER:
                    self.slot(prefix + name, "i", 1, initial)
                elif match[2]:
                    self.slot(prefix + name, "a", int(match[2]), initial)
                elif match[3]:
                    self.slot(prefix + name, "w", int(match[3]) + 2, None)
                else:
                    self.slot(prefix + name, "x", 0, None)

    def split(self, body):
        lines = body.split("\n")
        index = 0
        pending = []
        while index < len(lines):
            line = lines[index]
            stripped = line.strip()
            head = re.sub(r"template\s*<[^>]*>\s*", "", line).split("(", 1)[0]
            plain_line = re.sub(r'"(?:[^"\\]|\\.)*"', '""', line)
            balanced = plain_line.count("{") == plain_line.count("}")
            is_function = ("(" in line and "=" not in head and "{" not in head and not stripped.startswith(("using ", "//"))
                           and (not stripped.endswith(";") or re.search(r"\)\s*(const\s*)?(noexcept\s*)?\{.*\}\s*$", line)))
            is_block = not is_function and not balanced and "{" in plain_line   # a nested type: stepped over
            if is_function:
                self.declare(pending)
                pending = []
                text, depth, round_depth, opened = [], 0, 0, False
                while True:
                    current = lines[index]
                    plain = re.sub(r'"(?:[^"\\]|\\.)*"|\'(?:[^\'\\]|\\.)\'', '""', current)
                    for character in plain:
                        round_depth += (character == "(") - (character == ")")
                        if round_depth == 0 and character in "{}":
                            depth += 1 if character == "{" else -1
                            opened = True
                    text.append(current)
                    index += 1
                    if opened and depth == 0:
                        break
                self.function("\n".join(text))
                continue
            if is_block:
                depth = 0
                while True:
                    plain = re.sub(r'"(?:[^"\\]|\\.)*"', '""', lines[index])
                    depth += plain.count("{") - plain.count("}")
                    index += 1
                    if depth == 0:
                        break
                continue
            pending.append(line)
            index += 1
        self.declare(pending)

    def function(self, text):
        open_paren = text.index("(", text.index(">") if text.lstrip().startswith("template") else 0)
        depth, close = 0, open_paren
        while True:
            depth += text[close] == "("
            depth -= text[close] == ")"
            if depth == 0:
                break
            close += 1
        open_paren = text.index("(", text.index(">") if text.lstrip().startswith("template") else 0)
        header = re.sub(r"template\s*<[^>]*>", "", text[:open_paren]).split()
        header = [word for word in header if word not in ("inline", "static", "explicit", "PESLITE_FORCEINLINE", "template", "<class", "Held>")]
        name = header[-1]
        result = " ".join(header[:-1])
        body_start = close
        while True:   # the body's brace: the first one outside parentheses after the parameter list
            body_start = text.index("{", body_start + 1)
            if text.count("(", close + 1, body_start) == text.count(")", close + 1, body_start):
                break
        body = text[body_start + 1:text.rindex("}")]
        if name in ("run", "main") or name.startswith(("implicit_", "explicit_", "integrate", "step", "history", "accept_")):
            return
        try:
            tokens = tokenize(body)
        except Unsupported:
            return
        self.functions[name] = Definition(result, name, self.parameters(text[open_paren + 1:close]), tokens)


class Lambda:
    def __init__(self, result, tokens, scopes):
        # `tokens` spans the braces of the body
        self.result, self.tokens, self.scopes = result, tokens[1:-1] + [("end", "")], scopes


class Builder:
    """One kernel function under construction; calls are inlined into it."""

    def __init__(self, source, pool, name):
        self.source, self.pool, self.name = source, pool, name
        self.code, self.nf, self.nb, self.depth = [], 0, 0, 0
        self.scopes = [{}]
        self.returns = []         # (block id, result value) of the functions being inlined
        self.breaks = []          # block ids of the enclosing loops and switches
        self.parameters = ""
        self.result = None

    # --- emission
    def op(self, name, *operands):
        self.code.append([CODE[name], *operands, *([0] * (ir.WIDTH - 1 - len(operands)))])

    def f(self):
        self.nf += 1
        return self.nf - 1

    def b(self):
        self.nb += 1
        return self.nb - 1

    def constant(self, value):
        value = float(value)
        key = math.copysign(1.0, value), value if value == value else "nan"
        if key not in self.pool:
            self.pool[key] = (len(self.pool), value)
        register = self.f()
        self.op("CONST", register, self.pool[key][0])
        return register

    def open(self, name, *operands):
        self.op(name, *operands)
        self.depth += 1
        return self.depth

    def close(self):
        self.op("END")
        self.depth -= 1

    def branch(self, block):
        self.op("BR", self.depth - block)

    # --- values: ("f", r) ("i", r) ("b", r) ("c", re, im) ("a", [r...]) ("k", python value) ("x",)
    def real(self, value):
        if value[0] in ("f", "i"):
            return value[1]
        if value[0] == "k":
            return self.constant(float(value[1]))
        if value[0] == "b":
            register = self.f()
            self.op("B2F", register, value[1])
            return register
        raise Unsupported(f"a {value[0]} value where a number is needed in {self.name}")

    def boolean(self, value):
        if value[0] == "b":
            return value[1]
        if value[0] == "k":
            register = self.b()
            self.op("BCONST", register, int(bool(value[1])))
            return register
        if value[0] in ("f", "i"):
            register = self.b()
            self.op("F2B", register, value[1])
            return register
        raise Unsupported(f"a {value[0]} value where a condition is needed in {self.name}")

    def pair(self, value):
        if value[0] == "c":
            return value[1], value[2]
        return self.real(value), self.constant(0.0)

    def unary(self, name, a):
        register = self.f()
        self.op(name, register, a)
        return register

    def two(self, name, a, b):
        register = self.f()
        self.op(name, register, a, b)
        return register

    # --- names
    def lookup(self, name):
        for scope in reversed(self.scopes):
            if name in scope:
                return scope[name]
        return None

    def load(self, space, index):
        register = self.f()
        self.op("LOAD", register, space, index)
        return register

    def member_value(self, name):
        member = self.source.members[name]
        if member.kind in ("f", "i"):
            return (member.kind, self.load(SLOTS, member.slot))
        if member.kind == "b":
            register = self.b()
            self.op("F2B", register, self.load(SLOTS, member.slot))
            return ("b", register)
        if member.kind == "c":
            return ("c", self.load(SLOTS, member.slot), self.load(SLOTS, member.slot + 1))
        if member.kind == "a":
            return ("m", name)
        if member.kind == "w":
            return ("m", name)
        return ("x",)

    def store_member(self, name, value):
        member = self.source.members[name]
        if member.kind in ("f", "i"):
            self.op("STORE", SLOTS, member.slot, self.real(value))
        elif member.kind == "b":
            register = self.f()
            self.op("B2F", register, self.boolean(value))
            self.op("STORE", SLOTS, member.slot, register)
        elif member.kind == "c":
            re_part, im_part = self.pair(value)
            self.op("STORE", SLOTS, member.slot, re_part)
            self.op("STORE", SLOTS, member.slot + 1, im_part)
        elif member.kind == "a":
            if value[0] == "m":
                other = self.source.members[value[1]]
                registers = [self.load(SLOTS, other.slot + k) for k in range(member.count)]
            elif value[0] == "a":
                registers = value[1]
            else:
                raise Unsupported(f"assigning a {value[0]} to array {name}")
            for k, register in enumerate(registers):
                self.op("STORE", SLOTS, member.slot + k, register)
        elif member.kind != "x":
            raise Unsupported(f"assignment to {name}")

    # --- constant folding of what the exporter leaves constant
    def fold(self, tree):
        op = tree[0]
        if op == "num":
            return int(tree[1]) if tree[2] else tree[1]
        if op == "bool":
            return tree[1]
        if op == "name":
            bound = self.lookup(tree[1])
            if bound is not None:
                return bound[1] if bound[0] == "k" else None
            if tree[1] in self.source.constants and tree[1] not in self.source.members:
                return self.source.constants[tree[1]]
            return None
        if op == "not":
            inner = self.fold(tree[1])
            return None if inner is None else not inner
        if op == "neg":
            inner = self.fold(tree[1])
            return None if inner is None else -inner
        if op in ("&&", "||"):
            left = self.fold(tree[1])
            if left is not None and bool(left) == (op == "||"):
                return op == "||"
            right = self.fold(tree[2])
            if left is not None and right is not None:
                return bool(right)
            if right is not None and bool(right) == (op == "||") and not self.impure(tree[1]):
                return op == "||"
            return None
        if op in ("+", "-", "*", "==", "!=", "<", ">", "<=", ">=", "%"):
            left, right = self.fold(tree[1]), self.fold(tree[2])
            if left is None or right is None:
                return None
            import operator
            return {"+": operator.add, "-": operator.sub, "*": operator.mul, "==": operator.eq, "!=": operator.ne,
                    "<": operator.lt, ">": operator.gt, "<=": operator.le, ">=": operator.ge, "%": operator.mod}[op](left, right)
        if op == "?":
            condition = self.fold(tree[1])
            return None if condition is None else self.fold(tree[2] if condition else tree[3])
        return None

    def impure(self, tree):
        for node in walk(tree):
            if node[0] in ("invoke", "method"):
                return True
            if node[0] == "call":
                bound = self.lookup(node[1])
                if isinstance(bound, Lambda) or node[1].split("<")[0] in self.source.functions:
                    return True
        return False

    def size(self, tree):
        return sum(1 for _ in walk(tree))

    # --- kinds without generating code
    def kind(self, tree):
        op = tree[0]
        if op == "num":
            return "i" if tree[2] else "f"
        if op == "bool":
            return "b"
        if op == "name":
            bound = self.lookup(tree[1])
            if bound is not None:
                if isinstance(bound, Lambda):
                    return "x"
                if bound[0] == "k":
                    return "b" if isinstance(bound[1], bool) else "i" if isinstance(bound[1], int) else "f"
                return bound[0]
            if tree[1] in self.source.members:
                kind = self.source.members[tree[1]].kind
                return "m" if kind in ("a", "w") else kind
            if tree[1] in self.source.constants or tree[1].startswith("std::numeric_limits"):
                return "f"
            return "x"
        if op == "member":
            path = self.path(tree)
            if path in self.source.members:
                return self.source.members[path].kind
            return "i" if tree[2] in ("index", "count") else "f"
        if op == "index":
            return "f"
        if op == "neg":
            inner = self.kind(tree[1])
            return inner if inner in ("c", "i") else "f"
        if op == "not" or op in ("||", "&&", "==", "!=", "<", ">", "<=", ">="):
            return "b"
        if op in ("+", "-", "*", "/", "%"):
            kinds = {self.kind(tree[1]), self.kind(tree[2])}
            return "c" if "c" in kinds else "i" if kinds <= {"i", "b"} else "f"
        if op == "?":
            kinds = {self.kind(tree[2]), self.kind(tree[3])}
            return "c" if "c" in kinds else "f" if "f" in kinds else "i" if "i" in kinds else "b" if kinds == {"b"} else "f"
        if op == "call":
            name = tree[1]
            base = name.split("<")[0]
            if name in ("Complex", "unit_phasor", "std::conj", "std::polar", "abc_to_complex"):
                return "c"
            if name == "std::exp" and self.kind(tree[2][0]) == "c":
                return "c"
            if name in ("std::isfinite", "std::signbit", "std::isnan"):
                return "b"
            if name == "phases" or name.startswith("std::array"):
                return "a"
            if name.startswith("static_cast<"):
                target = name[12:-1]
                return "b" if target == "bool" else "i" if target in INTEGER else "f"
            if base in ("std::min", "std::max") and "<" in name:
                return "i" if name[name.index("<") + 1:-1] in INTEGER else "f"
            if base in ("std::min", "std::max", "std::clamp"):
                arguments = tree[2][0][1] if tree[2][0][0] == "init" else tree[2]
                return "i" if all(self.kind(a) == "i" for a in arguments) else "f"
            bound = self.lookup(name)
            if isinstance(bound, Lambda):
                return {"double": "f", "bool": "b", "Complex": "c"}.get(bound.result, "x")
            if base in self.source.functions:
                return {"double": "f", "bool": "b", "Complex": "c"}.get(self.source.functions[base].result, "x")
            return "f"
        if op == "method":
            return "f"
        if op == "invoke":
            return {"double": "f", "bool": "b", "Complex": "c"}.get(tree[1][1], "x")
        if op == "init":
            return "a"
        return "x"

    def path(self, tree):
        if tree[0] == "name":
            return tree[1]
        if tree[0] == "member":
            base = self.path(tree[1])
            return None if base is None else f"{base}.{tree[2]}"
        return None

    # --- expressions
    def gen(self, tree):
        op = tree[0]
        folded = self.fold(tree) if op in ("num", "bool", "name", "not", "neg") else None
        if folded is not None and op != "name":
            return ("k", folded)
        if op == "name":
            return self.name_value(tree[1])
        if op == "str":
            return ("x",)
        if op == "member":
            path = self.path(tree)
            if path in self.source.members:
                return self.member_value(path)
            holder = self.source.members.get(self.path(tree[1]) or "")
            if holder is not None and holder.kind == "w" and tree[2] in ("index", "count"):
                return ("i", self.load(SLOTS, holder.slot + holder.count - 2 + (tree[2] == "count")))
            base = self.gen(tree[1])
            if base[0] == "c" and tree[2] in ("real", "imag"):
                return ("f", base[1 + (tree[2] == "imag")])
            raise Unsupported(f"member access .{tree[2]} in {self.name}")
        if op == "index":
            return self.index_value(tree)
        if op == "neg":
            inner = self.gen(tree[1])
            if inner[0] == "c":
                return ("c", self.unary("NEG", inner[1]), self.unary("NEG", inner[2]))
            return ("i" if inner[0] == "i" else "f", self.unary("NEG", self.real(inner)))
        if op == "not":
            register = self.b()
            self.op("NOT", register, self.boolean(self.gen(tree[1])))
            return ("b", register)
        if op in ("&&", "||"):
            return self.logical(tree)
        if op in ("==", "!=", "<", ">", "<=", ">="):
            left, right = self.gen(tree[1]), self.gen(tree[2])
            register = self.b()
            if left[0] == "x" or right[0] == "x":
                raise Unsupported(f"comparison of text in {self.name}")
            if left[0] == "c" or right[0] == "c":
                (a, b), (c, d) = self.pair(left), self.pair(right)
                first, second = self.b(), self.b()
                self.op("EQ" if op == "==" else "NE", first, a, c)
                self.op("EQ" if op == "==" else "NE", second, b, d)
                self.op("AND" if op == "==" else "OR", register, first, second)
            elif left[0] == "b" and right[0] == "b":
                self.op("BEQ" if op == "==" else "BNE", register, left[1], right[1])
            else:
                names = {"==": "EQ", "!=": "NE", "<": "LT", ">": "GT", "<=": "LE", ">=": "GE"}
                self.op(names[op], register, self.real(left), self.real(right))
            return ("b", register)
        if op in ("+", "-", "*", "/", "%"):
            return self.arithmetic(op, self.gen(tree[1]), self.gen(tree[2]))
        if op == "?":
            return self.conditional(tree)
        if op == "call":
            return self.call(tree[1], tree[2])
        if op == "method":
            return self.method(tree)
        if op == "invoke":
            return self.inline(Lambda(tree[1][1], self.tokens[tree[1][2][0]:tree[1][2][1]], list(self.scopes)), [], "lambda")
        if op == "init":
            return ("a", [self.real(self.gen(item)) for item in tree[1]])
        raise Unsupported(f"expression {op} in {self.name}")

    def name_value(self, name):
        bound = self.lookup(name)
        if bound is not None:
            if isinstance(bound, Lambda):
                raise Unsupported(f"lambda {name} used as a value")
            return bound
        if name in self.source.members:
            return self.member_value(name)
        if name in self.source.constants:
            return ("k", self.source.constants[name])
        if name == "std::numeric_limits<double>::infinity":
            return ("k", math.inf)
        raise Unsupported(f"unknown name {name} in {self.name}")

    def index_value(self, tree):
        base, index = tree[1], tree[2]
        constant = self.fold(index)
        if base[0] == "name" and self.lookup(base[1]) is None and base[1] in ("y", "dy"):
            if constant is None:
                raise Unsupported("a computed state index")
            return ("f", self.load(STATE if base[1] == "y" else OUT, int(constant)))
        value = self.gen(base)
        if value[0] == "a":
            if constant is None:
                raise Unsupported("a computed index into a local array")
            return ("f", value[1][int(constant)])
        if value[0] == "m":
            member = self.source.members[value[1]]
            if constant is not None:
                return ("f", self.load(SLOTS, member.slot + int(constant)))
            register = self.f()
            self.op("LOADX", register, SLOTS, member.slot, member.count, self.real(self.gen(index)))
            return ("f", register)
        raise Unsupported(f"indexing a {value[0]} in {self.name}")

    def arithmetic(self, op, left, right):
        if left[0] == "k" and right[0] == "k" and op != "/":
            import operator
            return ("k", {"+": operator.add, "-": operator.sub, "*": operator.mul, "%": operator.mod}[op](left[1], right[1]))
        integers = left[0] in ("i", "b") or (left[0] == "k" and isinstance(left[1], int))
        integers = integers and (right[0] in ("i", "b") or (right[0] == "k" and isinstance(right[1], int)))
        if left[0] == "c" or right[0] == "c":
            return self.complex_arithmetic(op, left, right)
        a, b = self.real(left), self.real(right)
        if op == "%":
            return ("i", self.two("FMOD", a, b))
        if op == "/" and integers:
            return ("i", self.unary("TRUNC", self.two("DIV", a, b)))
        return ("i" if integers else "f", self.two({"+": "ADD", "-": "SUB", "*": "MUL", "/": "DIV"}[op], a, b))

    def complex_arithmetic(self, op, left, right):
        if op in "+-":
            name = "ADD" if op == "+" else "SUB"
            if left[0] == "c" and right[0] == "c":
                return ("c", self.two(name, left[1], right[1]), self.two(name, left[2], right[2]))
            if left[0] == "c":
                return ("c", self.two(name, left[1], self.real(right)), left[2])
            x = self.real(left)
            return ("c", self.two(name, x, right[1]), right[2] if op == "+" else self.unary("NEG", right[2]))
        if op == "*":
            if left[0] == "c" and right[0] == "c":
                a, b, c, d = left[1], left[2], right[1], right[2]
                return ("c", self.two("SUB", self.two("MUL", a, c), self.two("MUL", b, d)),
                        self.two("ADD", self.two("MUL", a, d), self.two("MUL", b, c)))
            if left[0] == "c":
                x = self.real(right)
                return ("c", self.two("MUL", left[1], x), self.two("MUL", left[2], x))
            x = self.real(left)
            return ("c", self.two("MUL", x, right[1]), self.two("MUL", x, right[2]))
        if op == "/":
            if right[0] != "c":
                x = self.real(right)
                return ("c", self.two("DIV", left[1], x), self.two("DIV", left[2], x))
            a, b = self.pair(left)
            c, d = right[1], right[2]
            denominator = self.two("ADD", self.two("MUL", c, c), self.two("MUL", d, d))
            return ("c", self.two("DIV", self.two("ADD", self.two("MUL", a, c), self.two("MUL", b, d)), denominator),
                    self.two("DIV", self.two("SUB", self.two("MUL", b, c), self.two("MUL", a, d)), denominator))
        raise Unsupported(f"complex {op}")

    def logical(self, tree):
        op = tree[0]
        folded = self.fold(tree)
        if folded is not None:
            return ("k", bool(folded))
        left_constant = self.fold(tree[1])
        if left_constant is not None:      # the constant side decides nothing: the other side is the value
            return ("b", self.boolean(self.gen(tree[2])))
        right_constant = self.fold(tree[2])
        if right_constant is not None:
            return ("b", self.boolean(self.gen(tree[1])))
        register = self.b()
        if not self.impure(tree[2]) and self.size(tree[2]) <= 12:
            self.op("AND" if op == "&&" else "OR", register, self.boolean(self.gen(tree[1])), self.boolean(self.gen(tree[2])))
            return ("b", register)
        self.op("BMOV", register, self.boolean(self.gen(tree[1])))
        if op == "&&":
            self.open("IF", register)
        else:
            negated = self.b()
            self.op("NOT", negated, register)
            self.open("IF", negated)
        self.op("BMOV", register, self.boolean(self.gen(tree[2])))
        self.close()
        return ("b", register)

    def conditional(self, tree):
        constant = self.fold(tree[1])
        if constant is not None:
            return self.gen(tree[2] if constant else tree[3])
        kind = self.kind(tree)
        cheap = not self.impure(tree[2]) and not self.impure(tree[3]) and self.size(tree[2]) + self.size(tree[3]) <= 16
        condition = self.boolean(self.gen(tree[1]))
        if kind == "a":
            raise Unsupported("a conditional array")
        if cheap:
            a, b = self.gen(tree[2]), self.gen(tree[3])
            if kind == "c":
                (ar, ai), (br, bi) = self.pair(a), self.pair(b)
                re_part, im_part = self.f(), self.f()
                self.op("SELECT", re_part, condition, ar, br)
                self.op("SELECT", im_part, condition, ai, bi)
                return ("c", re_part, im_part)
            if kind == "b":
                register = self.b()
                self.op("BSELECT", register, condition, self.boolean(a), self.boolean(b))
                return ("b", register)
            register = self.f()
            self.op("SELECT", register, condition, self.real(a), self.real(b))
            return (kind, register)
        result = self.variable(kind)
        self.open("IF", condition)
        self.assign(result, self.gen(tree[2]))
        self.op("ELSE")
        self.assign(result, self.gen(tree[3]))
        self.close()
        return result

    def variable(self, kind):
        if kind == "c":
            return ("c", self.f(), self.f())
        if kind == "b":
            return ("b", self.b())
        return ("i" if kind == "i" else "f", self.f())

    def assign(self, target, value):
        if target[0] == "c":
            re_part, im_part = self.pair(value)
            self.op("MOV", target[1], re_part)
            self.op("MOV", target[2], im_part)
        elif target[0] == "b":
            self.op("BMOV", target[1], self.boolean(value))
        elif target[0] == "a":
            for register, source in zip(target[1], value[1]):
                self.op("MOV", register, source)
        else:
            self.op("MOV", target[1], self.real(value))

    def fold_list(self, name, values):
        """std::min / std::max over several values, left to right."""
        integers = all(v[0] in ("i",) or (v[0] == "k" and isinstance(v[1], int)) for v in values)
        register = self.real(values[0])
        for value in values[1:]:
            register = self.two(name, register, self.real(value))
        return ("i" if integers else "f", register)

    def call(self, name, arguments):
        base = name.split("<")[0]
        bound = self.lookup(name)
        if isinstance(bound, Lambda):
            return self.inline(bound, arguments, name)
        if name.startswith("std::numeric_limits<"):
            import sys as system
            return ("k", {"infinity": math.inf, "quiet_NaN": math.nan, "max": system.float_info.max,
                          "epsilon": system.float_info.epsilon, "lowest": -system.float_info.max}[name.rsplit("::", 1)[1]])
        if name == "Complex":
            values = [self.gen(a) for a in arguments]
            if len(values) == 1 and values[0][0] == "c":
                return values[0]
            return ("c", self.real(values[0]), self.real(values[1]) if len(values) > 1 else self.constant(0.0))
        if name.startswith("std::array"):
            return ("a", [self.real(self.gen(a)) for a in arguments])
        if name in ("std::real", "std::imag"):
            value = self.gen(arguments[0])
            if value[0] == "c":
                return ("f", value[1 + (name == "std::imag")])
            return ("f", self.real(value)) if name == "std::real" else ("k", 0.0)
        if name == "std::conj":
            re_part, im_part = self.pair(self.gen(arguments[0]))
            return ("c", re_part, self.unary("NEG", im_part))
        if name == "std::abs":
            value = self.gen(arguments[0])
            if value[0] == "c":
                return ("f", self.two("HYPOT", value[1], value[2]))
            return ("i" if value[0] == "i" else "f", self.unary("ABS", self.real(value)))
        if name == "std::arg":
            re_part, im_part = self.pair(self.gen(arguments[0]))
            return ("f", self.two("ATAN2", im_part, re_part))
        if name == "std::norm":
            re_part, im_part = self.pair(self.gen(arguments[0]))
            return ("f", self.two("ADD", self.two("MUL", re_part, re_part), self.two("MUL", im_part, im_part)))
        if name == "std::polar":
            radius, angle = self.real(self.gen(arguments[0])), self.real(self.gen(arguments[1]))
            return ("c", self.two("MUL", radius, self.unary("COS", angle)), self.two("MUL", radius, self.unary("SIN", angle)))
        if name == "std::exp":
            value = self.gen(arguments[0])
            if value[0] == "c":
                scale = self.unary("EXP", value[1])
                return ("c", self.two("MUL", scale, self.unary("COS", value[2])), self.two("MUL", scale, self.unary("SIN", value[2])))
            return ("f", self.unary("EXP", self.real(value)))
        if name in MATH1:
            return ("f", self.unary(MATH1[name], self.real(self.gen(arguments[0]))))
        if name in MATH2:
            return ("f", self.two(MATH2[name], self.real(self.gen(arguments[0])), self.real(self.gen(arguments[1]))))
        if name in ("std::isfinite", "std::signbit"):
            register = self.b()
            self.op("ISFINITE" if name == "std::isfinite" else "SIGNBIT", register, self.real(self.gen(arguments[0])))
            return ("b", register)
        if name.startswith("static_cast<"):
            target, value = name[12:-1], self.gen(arguments[0])
            if target == "bool":
                return ("b", self.boolean(value))
            if target in INTEGER:
                if value[0] == "k":
                    return ("k", int(value[1]))
                return ("i", self.real(value) if value[0] in ("i", "b") else self.unary("TRUNC", self.real(value)))
            return ("f", self.real(value)) if value[0] != "k" else ("k", float(value[1]))
        if base in ("std::min", "std::max"):
            items = arguments[0][1] if len(arguments) == 1 and arguments[0][0] == "init" else arguments
            return self.fold_list("MIN" if base == "std::min" else "MAX", [self.gen(a) for a in items])
        if name == "std::clamp":
            x, low, high = (self.real(self.gen(a)) for a in arguments)
            below, above = self.b(), self.b()
            self.op("LT", below, x, low)
            self.op("LT", above, high, x)
            inner, outer = self.f(), self.f()
            self.op("SELECT", inner, above, high, x)
            self.op("SELECT", outer, below, low, inner)
            return ("f", outer)
        if name == "unit_phasor":
            angle = self.real(self.gen(arguments[1]))
            return ("c", self.unary("COS", angle), self.unary("SIN", angle))
        if name == "phases":
            re_part, im_part = self.pair(self.gen(arguments[0]))
            half = self.two("MUL", self.constant(-0.5), re_part)
            rotated = self.two("MUL", self.constant(ROOT3_2), im_part)
            return ("a", [re_part, self.two("ADD", half, rotated), self.two("SUB", half, rotated)])
        if name == "abc_to_complex":
            a, b, c = (self.real(self.gen(x)) for x in arguments)
            scale = self.constant(2.0 / 3.0)
            re_part = self.two("SUB", a, self.two("MUL", self.constant(0.5), self.two("ADD", b, c)))
            im_part = self.two("MUL", self.constant(ROOT3_2), self.two("SUB", b, c))
            return ("c", self.two("MUL", scale, re_part), self.two("MUL", scale, im_part))
        if name == "fail":
            self.op("TRAP", 1)
            return ("x",)
        if base.startswith("alarm_") or name in ("std::find",):
            return ("x",)
        if base in self.source.functions:
            scope = {}
            if base == "reconcile_circuits":
                scope["audit"] = ("k", "<false>" not in name)
            return self.inline(self.source.functions[base], arguments, base, scope)
        raise Unsupported(f"function {name} in {self.name}")

    def method(self, tree):
        path, method, arguments = self.path(tree[1]), tree[2], tree[3]
        if method in ("real", "imag"):
            value = self.gen(tree[1])
            return ("f", value[1 + (method == "imag")])
        member = self.source.members.get(path)
        if member is not None and member.kind == "w" and method == "push":
            size = member.count - 2
            index_slot, count_slot = member.slot + size, member.slot + size + 1
            value = self.real(self.gen(arguments[0]))
            index, count, capacity = self.load(SLOTS, index_slot), self.load(SLOTS, count_slot), self.constant(size)
            full = self.b()
            self.op("EQ", full, count, capacity)
            previous = self.f()
            self.op("LOADX", previous, SLOTS, member.slot, size, index)
            old = self.f()
            self.op("SELECT", old, full, previous, self.constant(0.0))
            self.op("STOREX", SLOTS, member.slot, size, index, value)
            self.op("STORE", SLOTS, index_slot, self.two("FMOD", self.two("ADD", index, self.constant(1.0)), capacity))
            self.op("STORE", SLOTS, count_slot, self.two("MIN", capacity, self.two("ADD", count, self.constant(1.0))))
            return ("f", old)
        if method in ("empty", "size", "begin", "end", "emplace_back", "clear"):
            return ("x",)
        raise Unsupported(f"method {method} in {self.name}")

    # --- inlining
    def inline(self, definition, arguments, label, extra=None):
        is_lambda = isinstance(definition, Lambda)
        result_kind = {"double": "f", "bool": "b", "Complex": "c"}.get(definition.result)
        scope = dict(extra or {})
        if not is_lambda:
            parameters = definition.parameters
            values = [self.gen(a) for a in arguments]
            for position, (kind, name, default) in enumerate(parameters):
                if position < len(values):
                    value = values[position]
                elif default is not None:
                    value = self.gen(Parser(tokenize(default)).expression()) if default not in ("{}",) else ("x",)
                else:
                    raise Unsupported(f"missing argument {name} of {label}")
                kind = kind.replace("const ", "").strip()
                if value[0] in ("k", "x", "m", "a"):
                    scope[name] = value
                elif kind == "double":
                    target = ("f", self.f())
                    self.assign(target, value)
                    scope[name] = target
                elif kind == "bool":
                    target = ("b", self.b())
                    self.assign(target, value)
                    scope[name] = target
                elif kind in INTEGER:
                    target = ("i", self.f())
                    self.assign(target, value)
                    scope[name] = target
                elif kind == "Complex":
                    target = ("c", self.f(), self.f())
                    self.assign(target, value)
                    scope[name] = target
                else:
                    scope[name] = value
        result = self.variable(result_kind) if result_kind else None
        saved_scopes, saved_tokens = self.scopes, getattr(self, "tokens", None)
        self.scopes = (list(definition.scopes) if is_lambda else [{}]) + [scope]
        block = self.open("BLOCK")
        self.returns.append((block, result))
        saved_breaks, self.breaks = self.breaks, []
        self.statements(definition.tokens)
        self.breaks = saved_breaks
        self.returns.pop()
        self.close()
        self.scopes, self.tokens = saved_scopes, saved_tokens
        return result if result else ("x",)

    # --- statements
    def statements(self, tokens):
        saved = getattr(self, "tokens", None), getattr(self, "parser", None)
        self.tokens = tokens
        self.parser = Parser(tokens)
        while self.parser.kind() != "end":
            self.statement()
        self.tokens, self.parser = saved

    def skip_statement(self):
        """Step over one statement without generating anything."""
        p = self.parser
        if p.peek() == "{":
            p.skip_balanced()
            return
        if p.peek() in ("if", "for", "while", "switch"):
            keyword = p.take()
            if p.peek() == "constexpr":
                p.take()
            depth = 0
            while True:
                value = p.take()
                depth += value == "("
                depth -= value == ")"
                if depth == 0:
                    break
            self.skip_statement()
            if keyword == "if" and p.peek() == "else":
                p.take()
                self.skip_statement()
            return
        depth = 0
        while True:
            value = p.take()
            depth += value in "({["
            depth -= value in ")}]"
            if value == ";" and depth == 0:
                return

    def block(self):
        p = self.parser
        p.take("{")
        self.scopes.append({})
        while p.peek() != "}":
            self.statement()
        p.take("}")
        self.scopes.pop()

    def statement(self):
        start = self.parser.at
        try:
            self.statement_body()
        except Unsupported as error:
            if " | at: " not in str(error):
                context = " ".join(v for _, v in self.parser.items[start:start + 40])
                raise Unsupported(f"{error} | at: {context}") from None
            raise

    def statement_body(self):
        p = self.parser
        value = p.peek()
        if value == ";":
            p.take()
        elif value == "{":
            self.block()
        elif value == "if":
            self.if_statement()
        elif value == "for":
            self.for_statement()
        elif value == "switch":
            self.switch_statement()
        elif value == "return":
            p.take()
            block, result = self.returns[-1]
            if p.peek() != ";":
                returned = self.gen(p.expression())
                if result is not None:
                    self.assign(result, returned)
            p.take(";")
            self.branch(block)
        elif value == "break":
            p.take(), p.take(";")
            self.branch(self.breaks[-1])
        elif value in ("++", "--"):
            p.take()
            target = p.postfix()
            p.take(";")
            self.store(target, self.arithmetic("+" if value == "++" else "-", self.gen(target), ("k", 1)))
        elif value in ("const", "constexpr") or value in TYPES or value.startswith(("std::array<", "std::vector", "MovingWindow")):
            self.declaration()
        elif value == "[":
            tree = p.expression()   # an invoked lambda
            p.take(";")
            self.gen(tree)
        else:
            self.expression_statement()

    def expression_statement(self):
        p = self.parser
        start = p.at
        target = p.postfix() if p.peek() != "*" else (p.take(), p.postfix())[1]
        following = p.peek()
        if following in ("=", "+=", "-=", "*=", "/="):
            p.take()
            if self.opaque(target):
                p.at = start
                self.skip_statement()
                return
            tree = p.expression()
            p.take(";")
            value = self.gen(tree)
            if following != "=":
                value = self.arithmetic(following[0], self.gen(target), value)
            self.store(target, value)
        elif following in ("++", "--"):
            p.take(), p.take(";")
            self.store(target, self.arithmetic(following[0], self.gen(target), ("k", 1)))
        elif following == ";":
            p.take()
            if target[0] in ("call", "method", "invoke"):
                self.gen(target)
        else:
            p.at = start
            tree = p.expression()
            p.take(";")
            self.gen(tree)

    def opaque(self, target):
        path = self.path(target)
        if path is None:
            return False
        bound = self.lookup(path)
        if bound is not None:
            return not isinstance(bound, Lambda) and bound[0] == "x"
        member = self.source.members.get(path)
        return member is not None and member.kind == "x"

    def store(self, target, value):
        if target[0] == "name":
            name = target[1]
            bound = self.lookup(name)
            if bound is not None:
                if bound[0] in ("k", "x"):
                    raise Unsupported(f"assignment to constant {name} in {self.name}")
                self.assign(bound, value)
                return
            if name in self.source.members:
                self.store_member(name, value)
                return
            raise Unsupported(f"assignment to unknown {name} in {self.name}")
        if target[0] == "member":
            path = self.path(target)
            if path in self.source.members:
                self.store_member(path, value)
                return
        if target[0] == "index":
            base, constant = target[1], self.fold(target[2])
            if base[0] == "name" and self.lookup(base[1]) is None and base[1] in ("y", "dy"):
                self.op("STORE", STATE if base[1] == "y" else OUT, int(constant), self.real(value))
                return
            holder = self.lookup(base[1]) if base[0] == "name" else None
            if holder is not None and holder[0] == "a":
                self.op("MOV", holder[1][int(constant)], self.real(value))
                return
            path = self.path(base)
            if path in self.source.members:
                member = self.source.members[path]
                if constant is not None:
                    self.op("STORE", SLOTS, member.slot + int(constant), self.real(value))
                else:
                    self.op("STOREX", SLOTS, member.slot, member.count, self.real(self.gen(target[2])), self.real(value))
                return
        raise Unsupported(f"assignment target {target[0]} in {self.name}")

    def declaration(self):
        p = self.parser
        while p.peek() in ("const", "constexpr", "static"):
            p.take()
        kind = p.take()
        if kind == "long" and p.peek() == "long":
            p.take()
            kind = "long long"
        if kind in ("std::string", "std::string_view") or kind.startswith(("std::vector",)):
            depth = 0
            while True:
                value = p.take()
                depth += value in "({["
                depth -= value in ")}]"
                if value == ";" and depth == 0:
                    break
            name = None
            return
        while True:
            name = p.take()
            if p.peek() == "=":
                p.take()
                tree = p.expression()
            elif p.peek() == "{":
                p.take()
                arguments = p.arguments("}")
                tree = ("call", kind, arguments) if kind.startswith("std::array") or (kind == "Complex" and arguments) else (arguments[0] if arguments else None)
            else:
                tree = None
            if tree is not None and tree[0] == "lambda":
                self.scopes[-1][name] = Lambda(tree[1], self.tokens[tree[2][0]:tree[2][1]], list(self.scopes))
            else:
                if kind == "auto":
                    actual = self.kind(tree)
                elif kind.startswith("std::array"):
                    actual = "a"
                else:
                    actual = {"double": "f", "bool": "b", "Complex": "c"}.get(kind, "i")
                value = self.gen(tree) if tree is not None else None
                if actual == "a":
                    if value is None:
                        count = int(re.search(r", (\d+)>", kind)[1])
                        value = ("a", [self.constant(0.0) for _ in range(count)])
                    target = ("a", [self.f() for _ in value[1]])
                    self.assign(target, value)
                elif actual == "x" or (value is not None and value[0] in ("x", "m")):
                    target = value if value is not None else ("x",)
                else:
                    target = self.variable(actual)
                    self.assign(target, value if value is not None else ("k", False if actual == "b" else 0.0))
                self.scopes[-1][name] = target
            if p.peek() == ",":
                p.take()
                continue
            p.take(";")
            return

    def if_statement(self):
        p = self.parser
        p.take("if")
        if p.peek() == "constexpr":
            p.take()
        p.take("(")
        tree = p.expression()
        p.take(")")
        constant = self.fold(tree)
        if constant is None and any(node[0] == "name" and self.opaque(node) for node in walk(tree)):
            constant = False
        if constant is not None:
            if constant:
                self.scoped_statement()
            else:
                self.skip_statement()
            if p.peek() == "else":
                p.take()
                if constant:
                    self.skip_statement()
                else:
                    self.scoped_statement()
            return
        self.open("IF", self.boolean(self.gen(tree)))
        self.scoped_statement()
        if p.peek() == "else":
            p.take()
            self.op("ELSE")
            self.scoped_statement()
        self.close()

    def scoped_statement(self):
        self.scopes.append({})
        self.statement()
        self.scopes.pop()

    def for_statement(self):
        p = self.parser
        p.take("for"), p.take("(")
        if p.peek() == "const" and p.peek(1) == "char":
            p.at -= 2
            self.skip_statement()
            return
        kind = p.take()
        if kind == "long":
            p.take()
        name = p.take()
        p.take("=")
        first = self.fold(p.expression())
        p.take(";")
        p.take(name)
        p.take("<")
        last = self.fold(p.expression())
        p.take(";")
        p.take("++"), p.take(name), p.take(")")
        if first is None or last is None:
            raise Unsupported(f"a loop without constant bounds in {self.name}")
        first, last = int(first), int(last)
        body = p.at
        if last - first <= 16:
            for k in range(first, last):
                p.at = body
                self.scopes.append({name: ("k", k)})
                self.statement()
                self.scopes.pop()
            if last <= first:
                self.skip_statement()
            return
        # a counted loop: BLOCK { LOOP { if (!(k < last)) break; body; ++k; continue } }
        counter = ("i", self.f())
        self.assign(counter, ("k", first))
        outer = self.open("BLOCK")
        loop = self.open("LOOP")
        done = self.b()
        self.op("GE", done, counter[1], self.constant(last))
        self.op("BRIF", self.depth - outer, done)
        self.scopes.append({name: counter})
        self.breaks.append(outer)
        self.statement()
        self.breaks.pop()
        self.scopes.pop()
        self.op("MOV", counter[1], self.two("ADD", counter[1], self.constant(1.0)))
        self.branch(loop)
        self.close()
        self.close()

    def switch_statement(self):
        p = self.parser
        p.take("switch"), p.take("(")
        selector = self.fold(p.expression())
        p.take(")")
        if selector is None:
            raise Unsupported(f"a switch on a computed value in {self.name}")
        p.take("{")
        outer = self.open("BLOCK")
        self.breaks.append(outer)
        active = False
        while p.peek() != "}":
            if p.peek() == "case":
                p.take()
                label = self.fold(p.expression())
                p.take(":")
                active = active or label == selector
            elif p.peek() == "default":
                p.take(), p.take(":")
                active = True
            elif active:
                self.statement()
            else:
                self.skip_statement()
        p.take("}")
        self.breaks.pop()
        self.close()


class Model:
    def __init__(self, text):
        self.source = Source(text)
        self.pool = {}
        self.functions = []
        self.text = text

    def build(self, name, body=None, parameters=(), result=None, scope=None, tokens=None):
        """Compile one entry function; `parameters` are (kind, name) with kind f, i or b."""
        builder = Builder(self.source, self.pool, name)
        entry = dict(scope or {})
        for kind, parameter in parameters:
            entry[parameter] = ("b", builder.b()) if kind == "b" else (kind, builder.f())
        builder.parameters = "".join("b" if kind == "b" else "f" for kind, _ in parameters)
        builder.scopes = [entry]
        value = None
        if result:
            value = builder.variable(result)
            builder.assign(value, ("k", False if result == "b" else 0.0))
        block = builder.open("BLOCK")
        builder.returns.append((block, value))
        if tokens is not None:
            builder.statements(tokens)
        else:
            body(builder)
        builder.close()
        self.functions.append({"name": name, "params": builder.parameters, "nf": builder.nf, "nb": builder.nb,
                               "ret": [result or "", value[1] if value else 0],
                               "code": [x for instruction in builder.code for x in instruction]})
        return len(self.functions) - 1

    def member_function(self, name, parameters, result=None, scope=None):
        definition = self.source.functions[name]
        return self.build(name, parameters=parameters, result=result, scope=scope, tokens=definition.tokens)

    def initial(self, builder):
        source = self.source
        for name in source.order:
            member = source.members[name]
            if member.kind == "x" or member.count == 0:
                continue
            if member.kind == "w":
                continue
            if member.initial is None or member.initial == "{}":
                continue
            text = member.initial
            if member.kind == "a":
                items = Parser(tokenize(text)).postfix()
                values = [builder.real(builder.gen(item)) for item in items[1]]
                for k, register in enumerate(values):
                    builder.op("STORE", SLOTS, member.slot + k, register)
                continue
            if text.startswith("{"):
                text = text[1:-1]
            builder.store_member(name, builder.gen(Parser(tokenize(text)).expression()))
        for k, item in enumerate(Source.commas(source.state_initial)):
            builder.op("STORE", STATE, k, builder.real(builder.gen(Parser(tokenize(item)).expression())))
        builder.statements(source.functions["Simulator"].tokens)

    def translate(self):
        text, source = self.text, self.source
        run = text[text.index("    int run(const std::filesystem::path& out) {"):]
        loop = run[run.index("        while (true) {"):]
        units = re.findall(r"next_(\w+)\(\)", re.search(r"circuit_boundary = std::min\(\{(.*?)\}\);", loop)[1])
        action_times = [float(x) for x in re.search(r"action_times\{(.*?)\};", run)[1].split(",") if x.strip()]
        integrate = text[text.index("    void integrate(double& t, double target) {"):]
        step = float(re.search(r"std::ceil\(span / ([-+\w.]+) - 1e-9\)", integrate)[1])
        entry = {"init": self.build("init", body=self.initial)}
        entry["evaluate"] = self.member_function("evaluate", [("f", "t")])
        entry["sync"] = self.member_function("sync", [("f", "t")], scope={"energy_row": ("k", False)})
        entry["reconcile"] = (self.member_function("reconcile_circuits", [("f", "t")], scope={"audit": ("k", True)})
                              if "reconcile_circuits" in source.functions else -1)
        entry["units"] = [{"name": unit,
                           "next": self.member_function(f"next_{unit}", [], result="f"),
                           "protect": self.member_function(f"protect_{unit}", [("f", "t")], result="b"),
                           "sense": self.member_function(f"sense_{unit}", [("f", "t")], result="b"),
                           "actuate": self.member_function(f"actuate_{unit}", [("f", "t")], result="b")} for unit in units]
        entry["actions"] = [self.build(f"action_{k}", parameters=[("f", "t")], scope={"action": ("k", k)},
                                       tokens=source.functions["apply_action"].tokens) for k in range(len(action_times))]
        records = []
        snapshot = run[run.index("auto snapshot = [&](bool final = false) {"):run.index("        while (true) {")]
        streams = {}
        for stream, expression in re.findall(r"^\s*(\w+) << (?:',' << )?(.*);$", snapshot, re.M):
            if expression != "'\\n'":
                streams.setdefault(stream, []).append(expression)
        for stream, expressions in streams.items():
            def body(builder, expressions=expressions):
                for k, expression in enumerate(expressions):
                    builder.op("STORE", OUT, k, builder.real(builder.gen(Parser(tokenize(expression)).expression())))
            header = re.search(rf'{stream} << "(t[^"]*)\\n";', run)
            if header:
                columns = header[1].split(",")
            else:
                names = re.search(r"state_names\{(.*?)\};", text, re.S)[1]
                columns = ["t"] + re.findall(r'"([^"]*)"', names)
            records.append({"name": stream, "columns": columns[:len(expressions)], "width": len(expressions),
                            "fid": self.build(f"record_{stream}", body=body, parameters=[("f", "t")])})
        pool = [value for _, value in sorted(self.pool.values())]
        slot_names = [None] * source.slots
        for name, member in source.members.items():
            for k in range(member.count):
                slot_names[member.slot + k] = name if member.count == 1 else f"{name}[{k}]"
        return {
            "n_state": int(source.constants["state_count"]), "n_slot": source.slots,
            "pool": [repr(value) for value in pool], "functions": self.functions, "entry": entry,
            "run": {"end": float(re.search(r"const double end = ([-+\w.]+);", run)[1]),
                    "output_period": float(re.search(r"const double output_period = ([-+\w.]+);", run)[1]),
                    "dt": step, "time_eps": source.constants["time_eps"], "action_times": action_times,
                    "stop_on_trip": "if constexpr (true) {\n                    if (trip_now) { snapshot(true); break; }" in loop},
            "records": records, "slot_names": slot_names,
        }


def encode_binary(model) -> bytes:
    """Encode a translated kernel model into the binary byte format in memory."""
    import array
    import struct
    assert sys.byteorder == "little"
    header = {key: value for key, value in model.items() if key not in ("pool", "functions")}
    header["pool_count"] = len(model["pool"])
    header["functions"] = [{**{k: v for k, v in f.items() if k != "code"}, "code_len": len(f["code"])} for f in model["functions"]]
    text = json.dumps(header).encode()
    buf = io.BytesIO()
    buf.write(b"PESKMDL1")
    buf.write(struct.pack("<Q", len(text)))
    buf.write(text)
    buf.write(b"\0" * (-(16 + len(text)) % 8))
    buf.write(array.array("d", [float(value) for value in model["pool"]]).tobytes())
    for function in model["functions"]:
        buf.write(array.array("i", function["code"]).tobytes())
    return buf.getvalue()


def write_binary(model, path):
    """Write a translated kernel model to disk in the binary format."""
    with open(path, "wb") as out:
        out.write(encode_binary(model))


def compile_simulation(simulation, *, name: str = "run", selected: tuple[str, ...] = (),
                       owned: bool = False, **options) -> bytes:
    """Lower a resolved PESLite Simulation into binary bytes for peslite-kernel."""
    if "cpp" not in EXPORTERS:
        import_module(".cpp", __package__)
    with tempfile.TemporaryDirectory() as tmp:
        cpp_result = EXPORTERS["cpp"](simulation, Path(tmp), name, selected, owned, **options)
        source = cpp_result.files[0].read_text("utf-8")
    return encode_binary(Model(source).translate())


if __name__ == "__main__":
    import time
    started = time.perf_counter()
    model = Model(open(sys.argv[1]).read()).translate()
    if sys.argv[2].endswith(".json"):
        json.dump(model, open(sys.argv[2], "w"))
    else:
        write_binary(model, sys.argv[2])
    sizes = {f["name"]: len(f["code"]) // ir.WIDTH for f in model["functions"]}
    print(json.dumps({"seconds": round(time.perf_counter() - started, 2), "slots": model["n_slot"],
                      "states": model["n_state"], "instructions": sum(sizes.values()),
                      "largest": dict(sorted(sizes.items(), key=lambda kv: -kv[1])[:5])}))
