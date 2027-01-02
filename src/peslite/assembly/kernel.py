"""Translate an exported simulator (the C++ the exporter writes) into kernel model data.

The exported C++ is the only complete form of a case today, so this reads it: members become
slots, member functions become instruction lists with every call inlined, and the settings of the
main loop become plain data. The kernel then owns the loop and the numerics.
"""
import collections
import hashlib
import json
import math
import re
import sys

from importlib import import_module
from pathlib import Path
import tempfile

from . import kernel_ir as ir
from .kernel_ir import CODE, OUT, SLOTS, STATE
from .exporter import EXPORTERS

sys.setrecursionlimit(1_000_000)


class Unsupported(Exception):
    pass


class Specialize(Exception):
    """A statement needs the run-time integer `name` as a known number: the statement is made once for each of
    `values`, the numbers it can have (those that index the constant table it is used with)."""
    def __init__(self, name, values):
        super().__init__(f"{name} in {values}")
        self.name, self.values = name, values


class Integer:
    """A constant run-time integer declared in a function being made: the expression it was made from, and the numbers
    it can have once a statement has asked for it as a known number (any other has stopped the model there)."""
    def __init__(self, tree):
        self.tree, self.values = tree, None


TEMPLATED = (r"static_cast|std::max|std::min|std::array|std::numeric_limits|MovingWindow|RMSWindow|std::vector|std::pair"
             r"|PredictiveModel|PredictiveResult")
# (a name is also one token with the constants a call gives a function template: name<true>(...))
TOKEN = re.compile(rf'''
    (?P<space>\s+|//[^\n]*)
  | (?P<string>"(?:[^"\\]|\\.)*")
  | (?P<char>'(?:[^'\\]|\\.)')
  | (?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)
  | (?P<name>(?:{TEMPLATED})<(?:[^<>;()]|<[^<>;()]*>)*>(?:::\w+)?|[A-Za-z_]\w*(?:::[A-Za-z_]\w*)*(?:<[\w., ]*>(?=\())?)
  | (?P<op>\+\+|--|\+=|-=|\*=|/=|&&|\|\||<=|>=|==|!=|<<|>>|->|[-+*/%!<>?:(){{}}\[\],=;.&|])
''', re.X)


class Tokens(list):
    """The tokens of a text, with what was parsed from them: `trees`, the position an expression begins at -> the
    expression and the position after it; `ends`, the position a statement begins at -> the position after it. A
    function's body is made many times (each inlined call, each pass of an unrolled loop, each number of a specialized
    integer); its text is parsed once."""
    def __init__(self, items=()):
        super().__init__(items)
        self.trees, self.ends = {}, {}


def tokenize(text):
    out, position = Tokens(), 0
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

LEVELS = (("||",), ("&&",), ("|",), ("==", "!="), ("<", ">", "<=", ">="), ("<<",), ("+", "-"), ("*", "/", "%"))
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
        trees = getattr(self.items, "trees", None)
        if trees is None:
            return self.parse_expression()
        known = trees.get(self.at)
        if known is None:
            start = self.at
            tree = self.parse_expression()
            known = trees[start] = tree, self.at
        self.at = known[1]
        return known[0]

    def parse_expression(self):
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
            return operand if value == "+" else ({"-": "neg", "!": "not", "*": "deref"}[value], operand)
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
            if self.peek() == "=" and tree[0] == "name":
                # a value computed at its first use: (value = expression, ready = true, value)
                self.take()
                computed = self.expression()
                self.take(",")
                ready = self.take()
                self.take("="), self.take("true"), self.take(","), self.take(tree[1])
                tree = ("memo", tree[1], ready, computed)
            self.take(")")
        elif value == "{":
            tree = ("init", self.arguments("}"))
        elif value == "[":
            # a lambda: [&](parameters) -> type { body }; [] when it reads nothing around it
            if self.peek() == "&":
                self.take()
            self.take("]"), self.take("(")
            parameters = []
            while self.peek() != ")":
                parameters.append(self.take())
            self.take(")")
            result = None
            if self.peek() == "->":
                self.take()
                result = self.take()
            while self.peek() != "{":   # attributes
                self.take()
            tree = ("lambda", result, self.skip_balanced(), " ".join(parameters))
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
            elif following in ("++", "--"):
                tree = ("post", self.take(), tree)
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


MATH1 = {"std::sin": "SIN", "std::cos": "COS", "std::tan": "TAN", "std::exp": "EXP", "std::expm1": "EXPM1", "std::log": "LOG",
         "std::atan": "ATAN", "std::asin": "ASIN", "std::acos": "ACOS", "std::sinh": "SINH",
         "std::cosh": "COSH", "std::tanh": "TANH", "std::log10": "LOG10", "std::sqrt": "SQRT",
         "std::floor": "FLOOR", "std::ceil": "CEIL", "std::trunc": "TRUNC", "std::fabs": "ABS"}
MATH2 = {"std::atan2": "ATAN2", "std::pow": "POW", "std::hypot": "HYPOT", "std::fmod": "FMOD",
         "std::remainder": "REMAINDER"}
INTEGER = ("int", "long long", "std::size_t", "long")
RESULT = {"double": "f", "bool": "b", "Complex": "c", **{kind: "i" for kind in INTEGER}}
# Texts ("t"): the kernel holds none. The export's texts are what it writes into its own files: a unit's trip cause and
# its list of alarms go into the run's summary only, and no number is computed from them. So a statement whose only
# effect is on a text is left out (an assignment to one, a local one declared, a loop over a text's characters that
# only makes a text, a unit's alarm_ function); a text used anywhere else (a condition, a number) is refused.
TEXTS = ("std::string", "std::string_view", "std::vector<std::string>")
ROOT3_2 = 0.866025403784438646763723170752936


# The predictive controllers' optimizations as the exporter writes them (the package's predictive control,
# addons/control/mpc.py): their two structures and four routines, whitespace aside, have this sum. The kernel
# has these routines itself (kernel/src/predict.rs), and a call of one becomes a call of the kernel's.
PREDICTIVE_ROUTINES = "bdce1a87758cdc98"


def predictive_routines(text):
    """The text of the exporter's predictive structures and routines in a file, or None where it has none."""
    start = text.find("template <std::size_t NX, std::size_t NU, std::size_t NY> struct PredictiveModel {")
    if start < 0:
        return None
    middle, routines = text.find("inline double predictive_integral(", start), text.find("template <std::size_t MAXIMUM>", start)
    end = text.find("\n}\n", text.find("PredictiveResult<NU> solve_fcs_mpc(", routines))
    if min(middle, routines, end) < 0:
        return ""
    return " ".join((text[start:middle] + text[routines:end + 3]).split())


class Member:
    def __init__(self, kind, slot, count, initial, shape=None):
        self.kind, self.slot, self.count, self.initial, self.shape = kind, slot, count, initial, shape or [count]


class Definition:
    def __init__(self, result, name, parameters, tokens, template=()):
        self.result, self.name, self.parameters, self.tokens, self.template = result, name, parameters, tokens, template

    def constants(self, name):
        """The template's parameters in a call under `name`: the constants the name gives, then the defaults."""
        given = name[name.index("<") + 1:-1].split(",") if "<" in name else []
        return {parameter: ("k", json.loads(text)) for (_, parameter, default), text
                in zip(self.template, given + [default for _, _, default in self.template[len(given):]]) if text}


class Source:
    """The exported file split into constants, members and member functions."""

    def __init__(self, text):
        self.text = text
        self.constants = {name: float(value) for name, value in
                          re.findall(r"^constexpr (?:double|std::size_t) (\w+) = ([-+\w.]+);", text, re.M)}
        self.enums = dict(re.findall(r"^enum class (\w+) \{([^}]*)\};", text, re.M))
        self.constants.update((f"{name}::{item.strip()}", float(k)) for name, items in self.enums.items()
                              for k, item in enumerate(items.split(",")))
        self.members, self.order, self.functions, self.slots = {}, [], {}, 0
        # what each stop of the model says (TRAP k: the k-th), in the order first made
        self.messages = {}
        self.bodies = {}          # (tokens, position) of a loop's body: the tokens and the names it mentions
        # how many places of the file call each function (a definition counts as one); and what makes a function that
        # is called once, to be called where the file calls it (`Model.share`; None: everything is inlined)
        self.calls = collections.Counter(re.findall(r"\b(\w+)\s*(?:<[^<>;(){}]*>)?\s*\(", text))
        self.share = lambda name, given: None
        # the networks the export hands over as tables, by name (`Model`), and those the model calls: (index, tables)
        self.network_data, self.networks_used = {}, {}
        # the switch schedules the export hands over as data, by their places' member (`Model`)
        self.schedule_data = {}
        self.uncounted = set()    # loop bodies, with the kinds of their names, that need their counter as a known number
        # the names the file gives containers that grow while the model runs
        self.growing = set(re.findall(r"^\s*using (\w+) = std::vector<", text, re.M))
        # the functions the code calls, by the member array they work on, in the order met: the host's own
        # (`pesk_external`, None here), or the kernel's predictive routine (the problem's sizes)
        self.externals = {}
        # whether the file's predictive routines are the kernel's (None: the file has none)
        routines = predictive_routines(text)
        self.predictive = routines and hashlib.sha256(routines.encode()).hexdigest()[:16] == PREDICTIVE_ROUTINES
        self.state_initial = None
        # the structures of the file: their template parameters and their text
        self.structs = {match[2]: (re.findall(r"(\w+)\s*(?:,|$)", match[1] or ""), match[3]) for match in
                        re.finditer(r"^(?:template\s*<([^>]*)>\s*)?struct (\w+) \{\n(.*?)\n\};", text, re.M | re.S)}
        # the parameters are laid out first; the simulator's own copies of them are not objects
        self.declare(self.structs.pop("RuntimeParameters", ((), ""))[1].split("\n"), prefix="parameters.")
        start = text.index("class Simulator {\npublic:\n") + len("class Simulator {\npublic:\n")
        self.split(text[start:text.index("\n};\n", start)])
        for match in re.finditer(r"^inline (double|bool) (\w+)\(([^)]*)\) noexcept \{\n(.*?)\n\}", text, re.M | re.S):
            self.functions.setdefault(match[2], Definition(match[1], match[2], self.parameters(match[3]),
                                                           tokenize(match[4])))
        # templates that make one of the file's structures (the predictive model of a stage)
        for match in re.finditer(r"^template <([^>]*)>\n(\w+)<([^>\n]*)> (\w+)\(([^)]*)\) noexcept \{\n(.*?)\n\}", text, re.M | re.S):
            if match[2] in self.structs:
                try:
                    tokens = tokenize(match[6])
                except Unsupported:
                    continue
                self.functions.setdefault(match[4], Definition(f"{match[2]}<{match[3]}>", match[4], self.parameters(match[5]),
                                                               tokens, self.parameters(match[1])))
        # the objects of the file, after the simulator's members
        for match in re.finditer(r"^constexpr (\w+(?:<[^>]*>)?) (\w+\{.*?\});$", text, re.M | re.S):
            if match[1].split("<")[0] in self.structs:
                self.declare([f"{match[1]} {' '.join(match[2].split())};"])

    def slot(self, name, kind, count, initial, shape=None):
        self.members[name] = Member(kind, self.slots if count else -1, count, initial, shape)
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
                lengths = re.match(r"(?:\[\d+\])*", declarator[len(name):])[0]   # of an array: double name[3][2]
                rest = declarator[len(name) + len(lengths):].strip()
                initial = rest[1:].strip() if rest.startswith("=") else rest if rest.startswith("{") else None
                if match[2] or (kind == "double" and lengths):
                    shape = [int(length) for length in re.findall(r"\d+", lengths)] or [int(match[2])]
                    self.slot(prefix + name, "a", math.prod(shape), initial, shape)
                elif kind == "double":
                    self.slot(prefix + name, "f", 1, initial)
                elif kind == "bool":
                    self.slot(prefix + name, "b", 1, initial)
                elif kind == "Complex":
                    self.slot(prefix + name, "c", 2, initial)
                elif kind in INTEGER or kind in self.enums:
                    self.slot(prefix + name, "i", 1, initial)
                elif kind in TEXTS:
                    self.slot(prefix + name, "t", 0, None)
                elif match[3]:
                    self.slot(prefix + name, "w", int(match[3]) + 2, None)
                elif kind.split("<")[0] in self.structs:
                    # an object: its fields and member functions under its name, the template's parameters replaced
                    parameters, body = self.structs[kind.split("<")[0]]
                    for parameter, argument in zip(parameters, kind[kind.find("<") + 1:-1].split(",")):
                        body = re.sub(rf"\b{parameter}\b", argument.strip(), body)
                    first = len(self.order)
                    self.split(body, f"{prefix}{name}.")
                    # its first values, when they are given, are those of its fields in their order
                    for field, text in zip(self.order[first:], self.commas((initial or "{}")[1:-1])):
                        self.members[field].initial = text.strip() or self.members[field].initial
                elif not any(member.startswith(f"{prefix}{name}.") for member in self.members):
                    # (an object whose fields are laid out under its name already, the parameters, is no unknown)
                    self.slot(prefix + name, "x", 0, None)

    def split(self, body, prefix=""):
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
                # (a template's line of its own belongs to the function after it)
                text = [pending.pop()] if pending and pending[-1].lstrip().startswith("template") else []
                self.declare(pending, prefix)
                pending = []
                depth, round_depth, opened = 0, 0, False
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
                self.function("\n".join(text), prefix)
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
        self.declare(pending, prefix)

    def function(self, text, prefix):
        open_paren = text.index("(", text.index(">") if text.lstrip().startswith("template") else 0)
        open_paren += 2 * text.startswith("()(", open_paren)   # operator()
        depth, close = 0, open_paren
        while True:
            depth += text[close] == "("
            depth -= text[close] == ")"
            if depth == 0:
                break
            close += 1
        template = re.match(r"\s*template\s*<([^>]*)>", text)
        header = text[template.end() if template else 0:open_paren].split()
        header = [word for word in header if word not in ("inline", "static", "explicit", "PESLITE_FORCEINLINE")]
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
        self.functions[prefix + name] = Definition(result, name, self.parameters(text[open_paren + 1:close]), tokens,
                                                   self.parameters(template[1]) if template else ())


class Lambda:
    def __init__(self, result, parameters, tokens, scopes, parametric=False):
        self.result, self.parameters, self.tokens, self.scopes = result, parameters, tokens, scopes
        self.parametric = parametric   # a value of the open parameters alone (`Builder.lazy`)


# A value the export computes at its first use and keeps (a lambda with a mark that it is computed)
LAZY = re.compile(r"if \( ! (\w+)_ready \) \{ \1_value = (.*) ; \1_ready = true ; \} return \1_value ; ")


# The operations of a network's tables, as the export numbers them (cpp.py `_NETWORK_OPERATIONS`) and the kernel
# makes them (kernel/src/network.rs `OPERATIONS`).
NETWORK_OPERATIONS = ["constant", "input", "neg", "abs", "+", "-", "*", "/", "<", "<=", ">", ">=", "==", "!=", "max", "min",
                      "and", "or", "select"]


class Builder:
    """One kernel function under construction; calls are inlined into it."""

    def __init__(self, source, pool, name):
        self.source, self.pool, self.name = source, pool, name
        self.code, self.nf, self.nb, self.depth = [], 0, 0, 0
        self.scopes = [{}]
        self.returns = []         # [block id, result value, result type open] of the functions being inlined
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

    def pool_index(self, value):
        value = float(value)
        key = math.copysign(1.0, value), value if value == value else "nan"
        if key not in self.pool:
            self.pool[key] = (len(self.pool), value)
        return self.pool[key][0]

    def constant(self, value):
        register = self.f()
        self.op("CONST", register, self.pool_index(value))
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

    def stop(self, message):
        """Stop the model, saying `message` (TRAP with its place among the model's messages)."""
        self.op("TRAP", self.source.messages.setdefault(message, len(self.source.messages)))

    # --- values: ("f", r) ("i", r) ("b", r) ("c", re, im) ("a", [r...]) ("k", python value) ("t",) a text ("x",)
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

    def binding(self, name):
        """What a translation of a statement can depend on of what `name` is bound to: the kind of value, how many
        items it has, whether it is a constant run-time integer and the numbers it was told apart by (not registers)."""
        bound, record = self.lookup(name), self.integer(name)[0]
        if isinstance(bound, tuple):
            shape = bound[1] if bound[0] == "k" and not isinstance(bound[1], tuple) else None
            bound = bound[0], len(bound[1]) if isinstance(bound[1], (tuple, list, dict)) else None, shape
        elif bound is not None:
            bound = id(bound)   # (a function value: its own)
        return bound, record is not None and (tuple(record.values) if record.values is not None else ())

    def integer(self, name):
        """The record of `name` where it is a constant run-time integer (`Integer`), and the depth of its scope."""
        for depth in range(len(self.scopes) - 1, -1, -1):
            if name in self.scopes[depth]:
                return self.scopes[depth].get("@" + name), depth
        return None, 0

    def derived(self, name):
        """The number a constant run-time integer has where what it was made from is known by now (a statement being
        made for one value of the integer that one was made from), as its own scope sees it."""
        record, depth = self.integer(name)
        if record is None:
            return None
        saved, self.scopes = self.scopes, self.scopes[:depth + 1]
        try:
            return self.fold(record.tree)
        finally:
            self.scopes = saved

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
        if member.kind == "t":
            return ("t",)
        raise Unsupported(f"{name}, which the kernel does not hold, in {self.name}")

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
        else:
            raise Unsupported(f"assignment to {name}, which the kernel does not hold, in {self.name}")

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
                return bound[1] if bound[0] == "k" else self.derived(tree[1])
            if tree[1] in self.source.constants and tree[1] not in self.source.members:
                return self.source.constants[tree[1]]
            return None
        if op == "str":
            return tree[1][1:-1]
        if op == "deref":   # of a text, its first character: none in an empty one
            inner = self.fold(tree[1])
            return bool(inner) if isinstance(inner, str) else inner
        if op == "index":   # of an array of constants: also any element when they are all the same
            array, index = self.fold(tree[1]), self.fold(tree[2])
            if isinstance(array, tuple) and (index is not None or len(set(array)) == 1):
                return array[int(index or 0)]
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
            if node[0] in ("invoke", "method", "memo", "post") or (node[0] == "index" and self.fold(node[2]) is None):
                return True   # (a read through an index stops the model outside the array, so it is made only where the C++ makes it)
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
                if bound[0] != "m":
                    return bound[0]
            if self.path(tree) in self.source.members:
                kind = self.source.members[self.path(tree)].kind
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
        if op in ("<<", "|", "deref"):
            return "i" if op != "deref" else self.kind(tree[1])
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
            if name in ("std::isfinite", "std::signbit", "std::isnan", "std::all_of"):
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
                return RESULT.get(bound.result, "x")
            definition = self.source.functions.get(base) or self.source.functions.get(f"{name}.operator()")
            return RESULT.get(definition.result, "x") if definition else "f"
        if op == "method":
            definition = self.source.functions.get(f"{self.path(tree[1])}.{tree[2]}")
            return RESULT.get(definition.result, "x") if definition else "f"
        if op == "invoke":
            return RESULT.get(tree[1][1], "x")
        if op == "init":
            return "a"
        if op in ("memo", "post"):
            return self.kind(tree[2] if op == "post" else ("name", tree[1]))
        return "x"

    def bits(self, tree):
        """The bits a whole number can have, where the form of its expression shows them."""
        folded = self.fold(tree)
        if isinstance(folded, (int, float)):
            return {bit for bit in range(int(folded).bit_length()) if int(folded) >> bit & 1} if folded >= 0 else None
        if tree[0] == "call" and tree[1].startswith("static_cast<") and self.kind(tree[2][0]) == "b":
            return {0}
        if tree[0] == "<<" and self.fold(tree[2]) is not None and self.bits(tree[1]) is not None:
            return {bit + int(self.fold(tree[2])) for bit in self.bits(tree[1])}
        if tree[0] == "|" and None not in (self.bits(tree[1]), self.bits(tree[2])):
            return self.bits(tree[1]) | self.bits(tree[2])
        return None

    def path(self, tree):
        if tree[0] == "deref":
            return self.path(tree[1])
        if tree[0] == "name":   # the name itself, or the member it refers to inside a member function of an object
            bound = self.lookup(tree[1])
            return bound[1] if isinstance(bound, tuple) and bound[0] == "m" else tree[1]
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
            return ("t",)
        if op == "member":
            path = self.path(tree)
            if path in self.source.members:
                return self.member_value(path)
            holder = self.source.members.get(self.path(tree[1]) or "")
            if holder is not None and holder.kind == "w" and tree[2] in ("index", "count"):
                return ("i", self.load(SLOTS, holder.slot + holder.count - 2 + (tree[2] == "count")))
            if holder is not None and holder.kind == "w" and tree[2] == "buf":   # its values come first
                return ("m", self.path(tree[1]))
            base = self.gen(tree[1])
            if base[0] == "c" and tree[2] in ("real", "imag"):
                return ("f", base[1 + (tree[2] == "imag")])
            if base[0] == "o" and tree[2] in base[1]:   # a field of a local object
                return base[1][tree[2]]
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
            if "t" in (left[0], right[0]):
                raise Unsupported(f"comparison of text in {self.name}")
            if left[0] in ("m", "p") and right[0] == left[0]:   # addresses in one array compare as their positions
                left, right = self.offset(left), self.offset(right)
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
        if op == "<<" and self.fold(tree[2]) is not None:   # a whole number moved up by a fixed count of bits
            return self.arithmetic("*", self.gen(tree[1]), ("k", 2 ** int(self.fold(tree[2]))))
        if op == "|" and None not in (self.bits(tree[1]), self.bits(tree[2])) and not self.bits(tree[1]) & self.bits(tree[2]):
            return self.arithmetic("+", self.gen(tree[1]), self.gen(tree[2]))   # fields that share no bit: their sum
        if op == "deref":   # what an address points at is its element 0; a name that stands for its object is the object
            value = self.gen(tree[1])
            return self.element(value, ("num", 0.0, True)) if value[0] in ("m", "p") and len(value) > 2 else value
        if op == "?":
            return self.conditional(tree)
        if op == "call":
            return self.call(tree[1], tree[2])
        if op == "method":
            return self.method(tree)
        if op == "lambda":
            body = self.tokens[tree[2][0] + 1:tree[2][1] - 1] + [("end", "")]   # (the range spans the braces)
            return Lambda(tree[1], self.source.parameters(tree[3]), body, list(self.scopes))
        if op == "invoke":
            return self.inline(self.gen(tree[1]), tree[2], "lambda")
        if op == "init":   # braces within braces are the rows of one array
            values = []
            for item in tree[1]:
                value = self.gen(item)
                values += value[1] if value[0] == "a" else [self.real(value)]
            return ("a", values)
        if op == "post":   # x++ is x as it was
            now = self.gen(tree[2])
            before = self.variable(now[0])
            self.assign(before, now)
            self.store(tree[2], self.arithmetic(tree[1][0], now, ("k", 1)))
            return before
        if op == "memo":
            self.store(("name", tree[1]), self.gen(tree[3]))
            self.store(("name", tree[2]), ("k", True))
            return self.name_value(tree[1])
        raise Unsupported(f"expression {op} in {self.name}")

    def name_value(self, name):
        bound = self.lookup(name)
        if bound is not None:
            if isinstance(bound, Lambda):
                raise Unsupported(f"lambda {name} used as a value")
            known = self.derived(name) if bound[0] == "i" else None
            if known is not None:
                return ("k", known)
            return self.member_value(bound[1]) if bound[0] == "m" and len(bound) == 2 else bound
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
        if self.fold(tree) is not None:
            return ("k", self.fold(tree))
        value = self.gen(base)
        if value[0] == "l":   # an element of a local array of arrays or objects
            if constant is None:
                raise Unsupported(f"a computed index into a local array of arrays in {self.name}")
            return value[1][int(constant)]
        if value[0] == "s":   # a memory space handed over as a state (one place of it is read)
            if constant is None:
                raise Unsupported(f"a computed index into a state in {self.name}")
            return ("f", self.load(value[1], int(constant)))
        if value[0] in ("a", "p") or (value[0] == "k" and isinstance(value[1], tuple)):
            # a local array, an array of constants, or an address in one: its elements are values at hand
            if value[0] == "a" and constant is None:
                self.specialize((index, None))
            at = ("k", int(constant)) if constant is not None else self.gen(index)
            at = self.arithmetic("+", value[2], at) if value[0] == "p" else at
            if at[0] == "k":   # (one element, without the list of them all: a table is read once per pass of a loop)
                item = value[1][int(at[1])]
                return item if value[0] == "p" else ("f" if value[0] == "a" else "k", item)
            items = value[1] if value[0] == "p" else [("f" if value[0] == "a" else "k", item) for item in value[1]]
            if any(isinstance(item[1], str) for item in items):
                self.specialize((index, len(items)))
                raise Unsupported(f"a text chosen by a computed index in {self.name}")
            chosen = self.real(items[0])   # by comparing the position with each in turn
            for k in range(1, len(items)):
                here, previous, chosen = self.b(), chosen, self.f()
                self.op("EQ", here, self.real(at), self.constant(k))
                self.op("SELECT", chosen, here, self.real(items[k]), previous)
            return ("f", chosen)
        if value[0] == "m":
            # an array of the simulator, or the part of one that begins `value[2]` elements in, `value[3]` indices deep
            member, depth = self.source.members[value[1]], value[3] if len(value) > 2 else 0
            last = depth + 1 == len(member.shape)
            register = self.f() if last and constant is None else None
            at = ("k", int(constant)) if constant is not None else self.gen(index)
            if not last:
                at = self.arithmetic("*", at, ("k", math.prod(member.shape[depth + 1:])))
            if len(value) > 2:
                at = self.arithmetic("+", value[2], at)
            if not last:
                return ("m", value[1], at, depth + 1)
            if at[0] == "k":
                return ("f", self.load(SLOTS, member.slot + int(at[1])))
            register = self.f() if register is None else register
            self.op("LOADX", register, SLOTS, member.slot, member.count, self.real(at))
            return ("f", register)
        raise Unsupported(f"indexing a {value[0]} in {self.name}")

    def specialize(self, *places):
        """Where the indices of `places` (each with the length of the constant table it is used with, or None) have to
        be known numbers and are not, a statement is asked for per number (`Specialize`): where an index is a constant
        run-time integer (or that plus a constant) into a table, for each number that is a place in every such table;
        or where it is made from an integer whose numbers an earlier statement has told apart, for each of those."""
        asked = {}
        for index, length in places:
            name, offset = index, 0
            if index[0] == "+" and index[1][0] == "name" and self.fold(index[2]) is not None:
                name, offset = index[1], int(self.fold(index[2]))
            record = self.integer(name[1])[0] if name[0] == "name" else None
            if record is not None and length is not None:
                inside = range(max(0, -offset), length - offset)
                known = asked.get(name[1], inside if record.values is None else record.values)
                asked[name[1]] = [value for value in known if value in inside]
        for name, values in asked.items():
            raise Specialize(name, values)
        for node in (node for index, _ in places for node in walk(index) if node[0] == "name"):
            record = self.integer(node[1])[0]
            if record is not None and record.values is not None:
                raise Specialize(node[1], record.values)

    @staticmethod
    def offset(view):
        return view[2] if len(view) > 2 else ("k", 0)

    def element(self, array, index):
        """array[index] of an array that is a value at hand, not an expression."""
        self.scopes.append({"": array})
        value = self.index_value(("index", ("name", ""), index))
        self.scopes.pop()
        return value

    def arithmetic(self, op, left, right):
        if left[0] in ("m", "p"):   # an array is the address of its first element: a step along it, or the distance of two
            if right[0] == left[0]:
                return self.arithmetic(op, self.offset(left), self.offset(right))
            return (left[0], left[1], self.arithmetic(op, self.offset(left), right), 0)
        if left[0] == "k" and right[0] == "k" and op != "/":
            import operator
            return ("k", {"+": operator.add, "-": operator.sub, "*": operator.mul, "%": operator.mod}[op](left[1], right[1]))
        integers = left[0] in ("i", "b") or (left[0] == "k" and isinstance(left[1], int))
        integers = integers and (right[0] in ("i", "b") or (right[0] == "k" and isinstance(right[1], int)))
        if left[0] == "c" or right[0] == "c":
            return self.complex_arithmetic(op, left, right)
        a, b = self.real(left), self.real(right)
        # (a whole number of C++ has no sign at zero: adding zero makes the -0 of FMOD or TRUNC that 0)
        whole = lambda register: self.two("ADD", register, self.constant(0.0))
        if op == "%" and integers and right[0] != "k":
            # The remainder of an integer by one, of either sign, is nothing. Said so, a model whose parameters are
            # made numbers knows it where they make the divisor one, as a model made with them as numbers does.
            one, register = self.b(), self.f()
            self.op("EQ", one, self.unary("ABS", b), self.constant(1.0))
            self.op("SELECT", register, one, self.constant(0.0), whole(self.two("FMOD", a, b)))
            return ("i", register)
        if op == "%":
            return ("i", whole(self.two("FMOD", a, b)) if integers else self.two("FMOD", a, b))
        if op == "/" and integers:
            return ("i", whole(self.unary("TRUNC", self.two("DIV", a, b))))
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
        elif target[0] == "o":
            for field, item in target[1].items():
                self.assign(item, value[1][field])
        elif target[0] == "l":
            for item, source in zip(target[1], value[1]):
                self.assign(item, source)
        else:
            self.op("MOV", target[1], self.real(value))

    def composite(self, kind):
        """Whether a local of type `kind` is an object of the file, or an array of arrays of numbers or of objects."""
        if kind.split("<")[0] in self.source.structs:
            return True
        inner = kind[len("std::array<"):-1].rsplit(",", 1)[0].strip() if kind.startswith("std::array<") else ""
        return inner.startswith("std::array<double,") or bool(inner) and self.composite(inner)

    def zero(self, kind):
        """A local of type `kind` as C++ value-initializes it: every number zero (a template's parameters are known)."""
        if kind.startswith("std::array<"):
            inner, count = kind[len("std::array<"):-1].rsplit(",", 1)
            count = self.fold(Parser(tokenize(count)).expression())
            if count is None:
                raise Unsupported(f"an array of a size that is not known in {self.name}")
            if inner.strip() != "double":
                return ("l", [self.zero(inner.strip()) for _ in range(int(count))])
            value = ("a", [self.f() for _ in range(int(count))])
        elif kind.split("<")[0] in self.source.structs:
            name, _, given = kind.partition("<")
            parameters, body = self.source.structs[name]
            known = [self.fold(Parser(tokenize(text)).expression()) for text in Source.commas(given[:-1])] if given else []
            if None in known:
                raise Unsupported(f"an object of {kind}, whose parameters are not known, in {self.name}")
            self.scopes.append({parameter: ("k", int(v)) for parameter, v in zip(parameters, known)})
            fields = {}
            for line in body.split("\n"):
                found = re.match(r"\s*(std::array<double, [^<>]*>|double|bool|std::size_t) (\w+)(?:\{\}| = [\w.]+);$", line)
                if not found:
                    raise Unsupported(f"a field of {name} the translator does not know: {line.strip()}")
                fields[found[2]] = self.zero(found[1])
            self.scopes.pop()
            return ("o", fields)
        else:
            value = self.variable(RESULT.get(kind, "i"))
        for register in self.flat(value):
            if value[0] == "b":
                self.op("BCONST", register, 0)
            else:
                self.op("CONST", register, self.pool_index(0.0))
        return value

    def flat(self, value):
        """The registers of a local value, in the order C++ lays out its numbers (a bool's register is a bool register)."""
        if value[0] in ("a",):
            return list(value[1])
        if value[0] in ("l", "o"):
            return [register for item in (value[1] if value[0] == "l" else value[1].values()) for register in self.flat(item)]
        if value[0] in ("f", "i", "b"):
            return [value[1]]
        raise Unsupported(f"a {value[0]} value among the numbers of a local in {self.name}")

    def local(self, tree):
        """What a target names inside a local object or a local array of arrays or objects; None for anything else."""
        if tree[0] == "name":
            bound = self.lookup(tree[1])
            return bound if isinstance(bound, tuple) and bound[0] in ("o", "l") else None
        if tree[0] not in ("member", "index"):
            return None
        holder = self.local(tree[1])
        if holder is None:
            return None
        if tree[0] == "member":
            return holder[1].get(tree[2]) if holder[0] == "o" else None
        constant = self.fold(tree[2])
        if constant is None or holder[0] not in ("l", "a"):
            raise Unsupported(f"a computed place in a local array in {self.name}")
        item = holder[1][int(constant)]
        return ("f", item) if holder[0] == "a" else item

    def predictive(self, name, arguments):
        """A predictive controller's optimization: the kernel's routine (`predict.rs`) on places of its own, in the
        order the routine has them (the export's arguments, the finite set's actions last); its result an object."""
        if not self.source.predictive:
            raise Unsupported("the predictive controllers' routines are not the kernel's")
        sizes = [int(text) for text in name[name.index("<") + 1:-1].split(",")]
        finite = name.startswith("solve_fcs_mpc")
        states, inputs, outputs, horizon, moves = sizes[:5]
        problem = {"states": states, "inputs": inputs, "outputs": outputs, "horizon": horizon, "moves": moves,
                   "actions": sizes[5] if finite else 0}
        values = [self.gen(a) for a in arguments]
        if finite:
            values.append(values.pop(4))
        registers = []
        for value in values:
            if value[0] == "k" and isinstance(value[1], tuple):
                registers += [self.constant(item) for item in value[1]]
            elif value[0] in ("k", "b"):
                registers.append(self.real(value))
            else:
                registers += self.flat(value)
        # (that these are as many as the problem's sizes make, the kernel checks as it reads the model)
        given = len(registers)
        places = f"predictive.{len(self.source.externals)}"
        self.source.slot(places, "a", given + inputs + 4, None)
        first = self.source.members[places].slot
        for k, register in enumerate(registers):
            self.op("STORE", SLOTS, first + k, register)
        self.source.externals[places] = problem
        self.op("CALL", list(self.source.externals).index(places), SLOTS, first, given + inputs + 4)
        action = [self.load(SLOTS, first + given + k) for k in range(inputs)]
        objective, iterations, evaluations, success = (self.load(SLOTS, first + given + inputs + k) for k in range(4))
        truth = self.b()
        self.op("F2B", truth, success)
        return ("o", {"action": ("a", action), "objective": ("f", objective), "iterations": ("i", iterations),
                      "evaluations": ("i", evaluations), "success": ("b", truth)})

    def schedule(self, arguments):
        """A phase-shift modulator's switch schedule: the kernel's routine (kernel/src/schedule.rs) on the member array
        the export hands it (CALL), with the sizes the export hands over as data (cpp.py `_CppExport.schedules`)."""
        target = arguments[-1] if arguments else None
        name = target[1][1] if target and target[0] == "method" and target[2] == "data" and target[1][0] == "name" else None
        data = self.source.schedule_data.get(name)
        member = self.source.members.get(name)
        sizes = {key: self.fold(argument) for key, argument in zip(("modes", "pulses", "words", "groups"), arguments)}
        if data is None or member is None or member.kind != "a" or len(arguments) != 5 or any(sizes[key] != data[key] for key in sizes):
            raise Unsupported(f"a switch schedule the export has not handed over as data in {self.name}")
        # (that the array has as many places as the sizes make, the kernel checks as it reads the model)
        self.source.externals.setdefault(name, {"schedule": sizes})
        self.op("CALL", list(self.source.externals).index(name), SLOTS, member.slot, member.count)
        return ("x",)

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
            return self.gen(("init", arguments))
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
        if name == "std::copysign":   # the magnitude of the one with the sign of the other
            magnitude, sign = self.unary("ABS", self.real(self.gen(arguments[0]))), self.real(self.gen(arguments[1]))
            negative, register = self.b(), self.f()
            self.op("SIGNBIT", negative, sign)
            self.op("SELECT", register, negative, self.unary("NEG", magnitude), magnitude)
            return ("f", register)
        if name == "std::isnan":   # only a NaN differs from itself
            register, value = self.b(), self.real(self.gen(arguments[0]))
            self.op("NE", register, value, value)
            return ("b", register)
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
                # (a whole number of C++ has no sign at zero: adding zero makes TRUNC's -0 that 0)
                return ("i", self.real(value) if value[0] in ("i", "b") else self.two("ADD", self.unary("TRUNC", self.real(value)), self.constant(0.0)))
            return ("f", self.real(value)) if value[0] != "k" else ("k", float(value[1]))
        if base in ("std::min", "std::max"):
            items = arguments[0][1] if len(arguments) == 1 and arguments[0][0] == "init" else arguments
            return self.fold_list("MIN" if base == "std::min" else "MAX", [self.gen(a) for a in items])
        if name in ("std::lower_bound", "std::upper_bound"):
            # in a sorted range: the address after the elements that come before the value (upper: that it does not come before)
            first, last, value = (self.gen(a) for a in arguments)
            if first[0] not in ("m", "p") or self.offset(first)[0] != "k" or self.offset(last)[0] != "k":
                raise Unsupported(f"{name} in a range that is not a fixed part of an array")
            x, count = self.real(value), self.offset(first)
            for k in range(int(count[1]), int(self.offset(last)[1])):
                element = self.real(self.element((*first[:2], ("k", 0), 0), ("num", float(k), True)))
                before = self.b()
                self.op("LT", before, *((element, x) if name == "std::lower_bound" else (x, element)))
                if name == "std::upper_bound":
                    after, before = before, self.b()
                    self.op("NOT", before, after)
                count = ("b", before) if count == ("k", 0) else self.arithmetic("+", count, ("b", before))
            return (*first[:2], count, 0)
        if name == "std::copy":   # one fixed part of a local array onto another
            first, last, to = (self.gen(a) for a in arguments)
            if {first[0], last[0], to[0]} != {"p"} or {first[2][0], last[2][0], to[2][0]} != {"k"}:
                raise Unsupported(f"std::copy of what is not a fixed part of a local array in {self.name}")
            for item, target in zip(first[1][first[2][1]:last[2][1]], to[1][to[2][1]:]):
                self.assign(target, item)
            return ("x",)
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
        if name == "fail":   # the text it says, where it is known here
            text = self.fold(arguments[0]) if arguments else None
            self.stop(text if isinstance(text, str) and text else f"the model stopped in {self.name}")
            return ("x",)
        if name == "std::nearbyint":   # the nearest whole number, a tie to the even one: x less its remainder by one,
            value = self.real(self.gen(arguments[0]))   # which is exact, with the sign of x (a zero result too); x where
            whole = self.unary("ABS", self.two("SUB", value, self.two("REMAINDER", value, self.constant(1.0))))   # it is
            negative, finite, signed, register = self.b(), self.b(), self.f(), self.f()   # infinite or not a number
            self.op("SIGNBIT", negative, value)
            self.op("SELECT", signed, negative, self.unary("NEG", whole), whole)
            self.op("ISFINITE", finite, value)
            self.op("SELECT", register, finite, signed, value)
            return ("f", register)
        if name == "pesk_external":   # the host's own function on a member array, in place (CALL); known by the array's name
            array = arguments[0]
            member = self.source.members.get(array[1]) if array[0] == "name" else None
            if member is None or member.kind != "a":
                raise Unsupported(f"pesk_external on what is not a member array in {self.name}")
            self.source.externals.setdefault(array[1], None)
            self.op("CALL", list(self.source.externals).index(array[1]), SLOTS, member.slot, member.count)
            return ("x",)
        if base in ("solve_ccs_mpc", "solve_fcs_mpc"):
            return self.predictive(name, arguments)
        if name == "switch_schedule":
            return self.schedule(arguments)
        if name == "std::all_of":   # over a fixed part of a local array, element by element until one fails
            first, last, predicate = (self.gen(a) for a in arguments)
            if first[0] != "p" or last[0] != "p" or first[1] != last[1] or {first[2][0], last[2][0]} != {"k"}:
                raise Unsupported(f"std::all_of over what is not a fixed part of a local array in {self.name}")
            holds = self.b()
            self.op("BCONST", holds, 1)
            for item in first[1][first[2][1]:last[2][1]]:
                self.open("IF", holds)
                self.scopes.append({"": item})
                self.op("BMOV", holds, self.boolean(self.inline(predicate, [("name", "")], "std::all_of")))
                self.scopes.pop()
                self.close()
            return ("b", holds)
        if name == "void":   # (void)(value): computed for what it does, and not used
            self.gen(arguments[0])
            return ("x",)
        if base.startswith("alarm_") and base in self.source.functions:   # a unit's alarm (TEXTS): left out where it
            body = " ".join(value for _, value in self.source.functions[base].tokens)   # only adds a text to a list of texts
            form = re.fullmatch(r"if \( std::find \( (\w+) \. begin \( \) , \1 \. end \( \) , (\w+) \) == \1 \. end \( \) \) "
                                r"\1 \. emplace_back \( \2 \) ; ", body)
            if not form or getattr(self.source.members.get(form[1]), "kind", None) != "t" or self.gen(arguments[0])[0] != "t":
                raise Unsupported(f"{base} that does more than add a text to a list of alarms in {self.name}")
            return ("x",)
        if base in self.source.network_data:
            return self.network(base, arguments)
        if base in self.source.functions:
            shared = self.source.share(name, len(arguments))
            if shared is not None:
                return self.shared(shared, arguments)
            return self.inline(self.source.functions[base], arguments, base, self.source.functions[base].constants(name))
        if f"{name}.operator()" in self.source.functions:   # an object that is called
            return self.method(("method", ("name", name), "operator()", arguments))
        raise Unsupported(f"function {name} in {self.name}")

    def method(self, tree):
        path, method, arguments = self.path(tree[1]), tree[2], tree[3]
        if method in ("real", "imag"):
            value = self.gen(tree[1])
            return ("f", value[1 + (method == "imag")])
        if f"{path}.{method}" in self.source.functions:
            # a member function of an object: inside it the object's fields and functions go by their own names
            inside = {name[len(path) + 1:]: ("m", name) for name in self.source.members if name.startswith(f"{path}.")}
            inside.update((name[len(path) + 1:], Lambda(definition.result, definition.parameters, definition.tokens, [inside]))
                          for name, definition in self.source.functions.items() if name.startswith(f"{path}."))
            return self.inline(inside[method], arguments, method)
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
        array = self.lookup(path or "")
        if method == "fill" and isinstance(array, tuple) and array[0] == "a":
            value = self.gen(arguments[0])
            for register in array[1]:
                self.assign(("f", register), value)
            return ("x",)
        if method in ("begin", "end") and isinstance(array, tuple) and isinstance(array[1], (list, tuple)):
            # the address of the first element of a local array, and the one after its last
            items = [("f" if array[0] == "a" else "k", item) for item in array[1]]
            return ("p", items, ("k", len(items) * (method == "end")), 0)
        raise Unsupported(f"method {method} in {self.name}")

    # --- inlining
    def lazy(self, definition):
        """A value the export computes at its first use (`LAZY`) that is one of the open parameters alone: computed
        where it is used. It is the same value there as at its first use (the parameters change in an action alone,
        where this is not done), and a model whose parameters are made numbers (`fold.rs`) has it as a number, as a
        model made with them as numbers does: kept from a first use in one branch, it would be no number after it."""
        found = LAZY.fullmatch(" ".join(value for kind, value in definition.tokens if kind != "end") + " ")
        if not found or definition.parameters or self.name.startswith("action_"):
            return definition
        tokens, reads = tokenize(found[2]), False
        for at, (kind, value) in enumerate(tokens):
            if kind != "name" or value.startswith("std::") or value in ("true", "false", "Complex") or tokens[at - 1][1] == ".":
                continue
            bound = self.lookup(value)
            if value == "parameters" or re.fullmatch(r"initial_\d+", value) and value in self.source.members or isinstance(bound, Lambda) and bound.parametric:
                reads = True
            else:
                return definition
        if not reads:
            return definition
        return Lambda(definition.result, [], tokenize(f"return {found[2]};") + [("end", "")], definition.scopes, parametric=True)

    def network(self, base, arguments):
        """A circuit's network the export hands over as its tables (`Source.network_data`): NETWORK on the mode and the
        inputs in registers side by side, the outputs in registers side by side. The kernel makes the instructions of
        the call from the tables when it loads the model (kernel/src/network.rs); the model holds the tables once,
        their numbers among its constants."""
        used = self.source.networks_used
        if base not in used:
            data = self.source.network_data[base]
            if data["operation_names"] != NETWORK_OPERATIONS:
                raise Unsupported(f"{base}: a network with operations the kernel does not have")
            message = lambda text: self.source.messages.setdefault(text, len(self.source.messages))
            # (one list, in the kernel's order: network.rs `Network`; a stop is its code + 1, 0 none)
            modes, coefficients = data["modes"], data["coefficients"]
            tables = [data["inputs"], data["outputs"], len(modes), len(data["operations"]), len(coefficients), self.pool_index(0.0),
                      *(self.pool_index(float(mode)) for mode in modes), *data["offsets"], *data["operations"], *data["first"],
                      *data["second"], *data["third"], *(self.pool_index(value) for value in coefficients), *data["roots"],
                      *(message(text) + 1 if text else 0 for text in data["errors"]), message("unregistered netlist structural mode") + 1]
            used[base] = len(used), tables
        index, tables = used[base]
        inputs, outputs = tables[0], tables[1]
        if len(arguments) != 1 + inputs:
            raise Unsupported(f"{base} called with {len(arguments)} arguments in {self.name}")
        values = [self.real(self.gen(argument)) for argument in arguments]
        given = [self.f() for _ in values]
        for register, value in zip(given, values):
            self.op("MOV", register, value)
        results = [self.f() for _ in range(outputs)]
        self.op("NETWORK", index, given[0], len(given), results[0] if results else 0, len(results))
        return ("a", results)

    def shared(self, shared, arguments):
        """A call of a function made once (`Model.share`): the arguments into registers side by side, CALLF, the results
        in registers side by side."""
        fid, count, kind = shared
        values = [self.real(self.gen(argument)) for argument in arguments]
        given = [self.f() for _ in values]
        for register, value in zip(given, values):
            self.op("MOV", register, value)
        results = [self.f() for _ in range(count)]
        self.op("CALLF", fid, given[0] if given else 0, len(given), results[0] if results else 0, count)
        return ("a", results) if kind == "a" else ("f", results[0]) if kind == "f" else ("x",)

    def inline(self, definition, arguments, label, extra=None):
        is_lambda = isinstance(definition, Lambda)
        result_kind = RESULT.get(definition.result)
        scope = dict(extra or {})
        values = [self.gen(a) for a in arguments]
        for position, (kind, name, default) in enumerate(definition.parameters):
            if position < len(values):
                value = values[position]
            elif default is not None:
                value = self.gen(Parser(tokenize(default)).expression()) if default not in ("{}",) else ("x",)
            else:
                raise Unsupported(f"missing argument {name} of {label}")
            writable = kind.endswith("&") and "const" not in kind
            kind = kind.replace("const ", "").strip()
            # a member handed to a reference the function may write: the parameter is the member (a copy in a
            # register would lose what the function writes there)
            argument = arguments[position] if position < len(arguments) else None
            if writable and argument is not None and argument[0] == "name":
                bound = self.lookup(argument[1])
                member = self.source.members.get(argument[1]) if bound is None else None
                if bound is not None and bound[0] == "m" and len(bound) == 2:
                    scope[name] = bound
                    continue
                if member is not None and member.kind in ("f", "i", "b", "c"):
                    scope[name] = ("m", argument[1])
                    continue
            if isinstance(value, Lambda) or value[0] in ("k", "x", "m", "a"):
                scope[name] = value
            elif kind in RESULT:
                scope[name] = self.variable(RESULT[kind])
                self.assign(scope[name], value)
            else:
                scope[name] = value
        size = re.fullmatch(r"std::array<double, (\d+)>", definition.result or "")
        if (definition.result or "").split("<")[0] in self.source.structs:   # an object, its template's parameters known
            self.scopes.append(scope)
            result = self.zero(definition.result)
            self.scopes.pop()
        else:
            result = ("a", [self.f() for _ in range(int(size[1]))]) if size else self.variable(result_kind) if result_kind else None
        saved_scopes, saved_tokens = self.scopes, getattr(self, "tokens", None)
        self.scopes = (list(definition.scopes) if is_lambda else [{}]) + [scope]
        block = self.open("BLOCK")
        # a lambda that names no result type has the type of what it returns
        self.returns.append([block, result, definition.result is None])
        saved_breaks, self.breaks = self.breaks, []
        try:
            self.statements(definition.tokens)
        except Specialize:
            self.returns.pop()
            self.breaks, self.scopes, self.tokens = saved_breaks, saved_scopes, saved_tokens
            raise
        self.breaks = saved_breaks
        result = self.returns.pop()[1]
        self.close()
        self.scopes, self.tokens = saved_scopes, saved_tokens
        return result if result else ("x",)

    # --- statements
    def statements(self, tokens):
        saved = getattr(self, "tokens", None), getattr(self, "parser", None)
        self.tokens = tokens
        self.parser = Parser(tokens)
        try:
            self.run(lambda: self.parser.kind() != "end")
        finally:
            self.tokens, self.parser = saved

    def run(self, more):
        """The statements up to the end of the present block (`more`)."""
        while more():
            self.specialized()

    def specialized(self):
        """One statement of the present block. Where it asks for a constant run-time integer declared in this block as
        a known number (`Specialize`), what it made is undone and it is made once per number the integer can have,
        each behind a comparison; another number stops the model. What follows the statement is made once: a variable
        the statement declares is the first making's, which the other makings copy theirs to."""
        scope = self.scopes[-1]
        at, size, depth, scopes, returns, breaks = (
            self.parser.at, len(self.code), self.depth, len(self.scopes), len(self.returns), len(self.breaks))
        try:
            self.statement()
        except Specialize as asked:
            record = scope.get("@" + asked.name)
            if record is None:
                raise
            del self.code[size:], self.scopes[scopes:], self.returns[returns:], self.breaks[breaks:]
            self.depth = depth
            bound = scope[asked.name]
            del scope["@" + asked.name]   # (while it is a known number it is not asked for)
            names, declared = set(scope), None
            register = self.real(bound)
            outer = self.open("BLOCK")
            if not asked.values:   # (no number is a place in the table: the statement is only the stop)
                self.parser.at = at
                self.skip_statement()
            try:
                for value in asked.values:
                    equal = self.b()
                    self.op("EQ", equal, register, self.constant(value))
                    self.open("IF", equal)
                    scope[asked.name] = ("k", value)
                    self.parser.at = at
                    self.specialized()
                    made = {name: scope.pop(name) for name in set(scope) - names}
                    declared = made if declared is None else declared
                    for name, first in declared.items():
                        if isinstance(first, Integer) or first == made[name]:
                            continue
                        if isinstance(first, Lambda) or first[0] not in "fibca" or first[0] != made[name][0]:
                            raise Unsupported(f"{name} is declared with {asked.name} as a known number in {self.name}")
                        self.assign(first, made[name])
                    self.branch(outer)
                    self.close()
            finally:
                scope[asked.name], scope["@" + asked.name] = bound, record
            self.stop(f"{asked.name} is none of {', '.join(map(str, asked.values)) or 'the places of its table'} in {self.name}")
            self.close()
            record.values = asked.values
            scope.update(declared or {})

    def skip_statement(self):
        """Step over one statement without generating anything."""
        p = self.parser
        ends = getattr(p.items, "ends", None)
        if ends is None:
            return self.step_over()
        start = p.at
        if start not in ends:
            self.step_over()
            ends[start] = p.at
        p.at = ends[start]

    def step_over(self):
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
        self.run(lambda: p.peek() != "}")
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
            target = self.returns[-1]   # the block to leave, the result's variable, whether its type is still open
            if p.peek() != ";":
                tree = p.expression()
                returned = self.gen(tree)
                kind = returned[0] if returned[0] in "fibc" else self.kind(tree)
                if target[1] is None and target[2] and kind in "fibc":
                    target[1] = self.variable(kind)
                elif target[1] is None and target[2] and returned[0] == "a":
                    target[1] = ("a", [self.f() for _ in returned[1]])
                if target[1] is not None:
                    self.assign(target[1], returned)
            p.take(";")
            self.branch(target[0])
        elif value == "break":
            p.take(), p.take(";")
            self.branch(self.breaks[-1])
        elif value in ("++", "--"):
            p.take()
            target = p.postfix()
            p.take(";")
            self.store(target, self.arithmetic("+" if value == "++" else "-", self.gen(target), ("k", 1)))
        elif (value in ("const", "constexpr", "static") or value in TYPES or value.startswith(("std::array<", "std::vector", "MovingWindow"))
              or value.split("<")[0] in self.source.structs):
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
            if self.text(target):   # (see TEXTS)
                p.at = start
                self.skip_statement()
                return
            targets = [target]
            while following == "=":   # a = b = value: the value goes to each, the last first
                mark = p.at
                try:
                    other = p.postfix() if p.kind() == "name" else None
                except Unsupported:
                    other = None
                if other is None or p.peek() != "=":
                    p.at = mark
                    break
                p.take()
                targets.append(other)
            tree = p.expression()
            p.take(";")
            value = self.gen(tree)
            if following != "=":
                value = self.arithmetic(following[0], self.gen(target), value)
            for target in reversed(targets):
                self.store(target, value)
        elif following == ";" and target[0] == "post":   # x++; no one reads the value before the step
            p.take()
            self.store(target[2], self.arithmetic(target[1][0], self.gen(target[2]), ("k", 1)))
        elif following == ";":
            p.take()
            if target[0] in ("call", "method", "invoke"):
                self.gen(target)
        else:
            p.at = start
            tree = p.expression()
            p.take(";")
            self.gen(tree)

    def text(self, target):
        """Whether `target` is a text (TEXTS)."""
        path = self.path(target)
        if path is None:
            return False
        bound = self.lookup(path)
        if bound is not None:
            return not isinstance(bound, Lambda) and bound[0] == "t"
        member = self.source.members.get(path)
        return member is not None and member.kind == "t"

    def store(self, target, value):
        place = self.local(target) if target[0] in ("member", "index") else None
        if place is not None:
            self.assign(place, value)
            return
        if target[0] == "name":
            name = self.path(target)
            bound = self.lookup(name)
            if bound is not None:
                if bound[0] in ("k", "x"):
                    raise Unsupported(f"assignment to constant {name} in {self.name}")
                if bound[0] == "m" and len(bound) == 2 and bound[1] in self.source.members:   # a reference to a member
                    self.store_member(bound[1], value)
                    return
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
                if constant is None:
                    raise Unsupported(f"a computed place in a local array in {self.name}")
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
        fixed, unchanging = False, False
        while p.peek() in ("const", "constexpr", "static"):
            word = p.take()
            fixed, unchanging = word == "constexpr" or fixed, word == "const" or unchanging
        kind = p.take()
        if kind == "long" and p.peek() == "long":
            p.take()
            kind = "long long"
        if kind in self.source.growing:
            raise Unsupported(f"a container that grows while the model runs ({kind}, a std::vector) in {self.name}")
        if kind in TEXTS:   # each name a text, what it is given not made (TEXTS)
            depth, named = 0, True
            while True:
                value = p.take()
                if named:
                    self.scopes[-1][value] = ("t",)
                depth += value in "({["
                depth -= value in ")}]"
                named = value == "," and depth == 0
                if value == ";" and depth == 0:
                    return
        if kind.startswith("std::vector"):
            raise Unsupported(f"a {kind} in {self.name}")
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
            if self.composite(kind):   # an array of arrays or of objects, or an object: zero, then what it is given
                target = self.zero(kind)
                value = self.gen(tree) if tree is not None else None
                if value is not None and value[0] == "a" and target[0] != "a":   # its numbers in order, braces aside
                    for register, given in zip(self.flat(target), value[1]):
                        self.op("MOV", register, given)
                elif value is not None:
                    self.assign(target, value)
                self.scopes[-1][name] = target
            else:
                items = [None]
                if fixed and kind.startswith("std::array") and tree:   # (the values may stand in braces of their own)
                    items = [self.fold(item) for item in (tree[2][0][1] if [item[0] for item in tree[2]] == ["init"] else tree[2])]
                if tree is not None and tree[0] == "lambda":
                    self.scopes[-1][name] = self.lazy(self.gen(tree))
                elif None not in items:   # a constexpr array of constants is a constant
                    self.scopes[-1][name] = ("k", tuple(items))
                else:
                    if kind == "auto":
                        actual = self.kind(tree)
                    elif kind.startswith("std::array"):
                        actual = "a"
                    else:
                        actual = RESULT.get(kind, "i")
                    value = self.gen(tree) if tree is not None else None
                    if (unchanging or fixed) and value is not None and value[0] == "k" and (actual == "i" or type(value[1]) is int):
                        target = ("k", int(value[1]))   # a constant integer whose value is known is that number
                    elif actual == "a":
                        given, count = value[1] if value is not None else [], re.search(r", (\d+)>", kind)
                        count = int(count[1]) if count else len(given)   # the elements that are not given are zero
                        value = ("a", given + [self.constant(0.0) for _ in range(count - len(given))])
                        target = ("a", [self.f() for _ in value[1]])
                        self.assign(target, value)
                    elif actual == "x" or (value is not None and value[0] in ("x", "m", "p")):
                        target = value if value is not None else ("x",)
                    else:
                        target = self.variable(actual)
                        self.assign(target, value if value is not None else ("k", False if actual == "b" else 0.0))
                    self.scopes[-1][name] = target
                    if target[0] == "i" and unchanging:
                        self.scopes[-1]["@" + name] = Integer(tree)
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
        if p.peek() == "const" and p.peek(1) == "char":   # over the characters of a text: left out where it only makes a text
            p.take(), p.take()
            name = p.take()
            p.take(":")
            if self.gen(p.expression())[0] != "t":
                raise Unsupported(f"a loop over the characters of what is not a text in {self.name}")
            p.take(")")
            size = len(self.code)
            self.scopes.append({name: ("t",)})
            self.statement()
            self.scopes.pop()
            if len(self.code) != size:
                raise Unsupported(f"a loop over the characters of a text that makes more than a text in {self.name}")
            return
        words = []
        while p.peek() not in ("=", ":"):
            words.append(p.take())
        name = words[-1]
        if p.take() == ":":   # over the elements of an array, each in turn under the name
            sequence = self.gen(p.expression())
            p.take(")")
            body = p.at
            count = (len(sequence[1]) if sequence[0] == "a" else
                     self.source.members[sequence[1]].shape[sequence[3] if len(sequence) > 2 else 0])
            for k in range(count):
                p.at = body
                element = self.element(sequence, ("num", float(k), True))
                if sequence[0] == "a" and "&" not in words:   # a copy: the body may change it
                    element, original = self.variable("f"), element
                    self.assign(element, original)
                self.scopes.append({name: element})
                self.statement()
                self.scopes.pop()
            if not count:
                self.skip_statement()
            return
        bounds = [p.expression()]
        p.take(";")
        p.take(name)
        p.take("<")
        bounds.append(p.expression())
        p.take(";")
        p.take("++"), p.take(name), p.take(")")
        first, last = (self.fold(bound) for bound in bounds)
        if first is None or last is None:
            tables = [(node, self.lookup(node[1][1])) for bound in bounds for node in walk(bound)
                      if node[0] == "index" and node[1][0] == "name"]
            self.specialize(*((node[2], len(table[1])) for node, table in tables if table is not None
                              and not isinstance(table, Lambda) and table[0] == "k" and isinstance(table[1], tuple)))
            raise Unsupported(f"a loop without constant bounds in {self.name}")
        first, last = int(first), int(last)
        body = p.at

        def passes():   # every pass in turn, its counter a known number
            for k in range(first, last):
                p.at = body
                self.scopes.append({name: ("k", k)})
                self.statement()
                self.scopes.pop()
            if last <= first:
                self.skip_statement()
        if last - first <= 16:
            return passes()
        # A body that needed its counter as a known number is made pass by pass where it is met again with names of the
        # same kinds (the passes are always a translation of the loop; the counted loop only a smaller one).
        if (id(p.items), body) not in self.source.bodies:
            p.at = body
            self.skip_statement()
            names = sorted({value for kind, value in p.items[body:p.at] if kind == "name"})
            self.source.bodies[id(p.items), body] = p.items, names   # (the tokens kept: their id stays theirs)
            p.at = body
        key = id(p.items), body, tuple(self.binding(name) for name in self.source.bodies[id(p.items), body][1])
        if key in self.source.uncounted:
            return passes()
        # a counted loop: BLOCK { LOOP { if (!(k < last)) break; body; ++k; continue } }
        mark = len(self.code), self.nf, self.nb, self.depth, len(self.scopes), len(self.breaks)
        try:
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
        except Unsupported:
            # the body does with its counter what only a known number can (a place in a local array): the passes instead
            del self.code[mark[0]:], self.scopes[mark[4]:], self.breaks[mark[5]:]
            self.nf, self.nb, self.depth = mark[1:4]
            self.source.uncounted.add(key)
            passes()

    def switch_statement(self):
        p = self.parser
        p.take("switch"), p.take("(")
        tree = p.expression()
        selector = self.fold(tree)
        p.take(")")
        p.take("{")
        # A selector known here chooses its statements here. Another is compared while the model runs:
        # `reached` is true from the first label that equals it on.
        value, reached = (None, None) if selector is not None else (self.real(self.gen(tree)), self.b())
        if selector is None:
            self.op("BCONST", reached, 0)
        outer = self.open("BLOCK")
        self.breaks.append(outer)
        active, ended = False, False
        while p.peek() != "}":
            if p.peek() == "case":
                p.take()
                label = self.fold(p.expression())
                p.take(":")
                if selector is None:
                    if active or label is None:   # (after default, an earlier label's statements would run first)
                        raise Unsupported(f"a switch with a label that is computed or comes after default in {self.name}")
                    equal = self.b()
                    self.op("EQ", equal, value, self.constant(label))
                    self.op("OR", reached, reached, equal)
                active = active or label == selector
            elif p.peek() == "default":
                p.take(), p.take(":")
                active = True
                if selector is None:
                    self.op("BCONST", reached, 1)
            elif selector is None:
                self.open("IF", reached)
                self.statement()
                self.close()
            elif active and ended:
                self.skip_statement()   # after the chosen statements' break nothing is reached
            elif active:
                ended = p.peek() == "break"
                self.statement()
            else:
                self.skip_statement()
        p.take("}")
        self.breaks.pop()
        self.close()


def number(text, what):
    """A number as the exporter writes one, or Unsupported."""
    text = text.strip()
    if text == "std::numeric_limits<double>::infinity()":
        return math.inf
    if text == "std::numeric_limits<double>::quiet_NaN()":
        return math.nan
    try:
        return float(text)
    except ValueError:
        raise Unsupported(f"{what} is not a number: {text[:80]}") from None


# The export's setter of one open parameter, and its refusal of one it keeps as a number (the electrical network's)
SETTER = re.compile(r'if \(path == "([^"]+)"\) \{ const double value = parse_number\(text\); if \((.*?)\) fail\("invalid value for \1"\); '
                    r'parameters\.(\w+) = value;(?: parameters\.(given_\3) = true;)? return true; \}')
KEPT = re.compile(r'if \(path == "([^"]+)"\) fail\("((?:[^"\\]|\\.)*)"\);')
# what a setter's test of a value says of the values the parameter takes, in its order (`_RuntimeParameters.invalid_value`):
# finite ones (or also infinite ones), whole ones, and those of a list
DOMAIN = {"!std::isfinite(value)": "finite", "std::isnan(value)": "infinite", "std::trunc(value) != value": "whole"}
CHOICES = re.compile(r"\(value != ([-+\w.]+)((?: && value != [-+\w.]+)*)\)")


class Model:
    def __init__(self, text, networks=(), schedules=(), loop=None):
        """`text` the exported C++ file; `networks` the network tables the export hands over as data (cpp.py
        `_CppExport.networks`): such a network is the kernel's to run (NETWORK), not translated from its text;
        `schedules` its phase-shift modulators' switch schedules (`_CppExport.schedules`): the kernel's routine; `loop`
        what the export's loop is made of and its settings (`_CppExport.loop`), without which a file is not read."""
        if loop is None:
            raise Unsupported("C++ without the exporter's description of its loop (cpp.py `_CppExport.loop`): "
                              "the kernel translates the exporter's files with it, and no other C++")
        self.loop = loop
        self.source = Source(text)
        self.source.network_data = {network["name"]: network for network in networks}
        self.source.schedule_data = {schedule["places"]: schedule for schedule in schedules}
        self.source.networks_used = {}
        self.pool = {}
        self.functions = []
        self.shares = {}
        self.source.share = self.share
        self.text = text
        self.open = self.parameters()

    def parameters(self):
        """The parameters the export leaves open: the name each is set by, its slot, its first value, the slot of the
        mark that a value was given for it (where its first value follows from others) and that mark's first value, and
        what values it takes (beside finite ones: `infinite`; only whole ones, `whole`; only those listed, `values`)."""
        members, table = self.source.members, []
        for path, test, member, given in SETTER.findall(self.text):
            parts = test.split(" || ")
            listed = CHOICES.fullmatch(parts[-1])
            domain = [DOMAIN.get(part) for part in parts[:-1 if listed else None]]
            if None in domain or domain[0] not in ("finite", "infinite"):
                raise Unsupported(f"a test of the values of {path} that is not the export's: {test}")
            item = {"name": path, "slot": members[f"parameters.{member}"].slot, "value": repr(number(members[f"parameters.{member}"].initial, path)),
                    **{key: True for key in domain if key != "finite"}}
            if listed:
                item["values"] = [repr(number(text, path)) for text in re.findall(r"value != ([-+\w.]+)", parts[-1])]
            if given:
                item["given"] = members[f"parameters.{given}"].slot
                if members[f"parameters.{given}"].initial == "true":
                    item["set"] = True
            table.append(item)
        return table

    def setting(self, key, text, what):
        """A number of the loop as the export writes it: one that is an open parameter is that parameter's first value
        here, and the parameter says it is this setting of the run (`setting`), which follows its value."""
        member = self.source.members.get(text.strip())
        item = next((item for item in self.open if member is not None and item["slot"] == member.slot), None)
        if item is None:
            return number(text, what)
        if item.setdefault("setting", key) != key:
            raise Unsupported(f"{item['name']} is two settings of the run, {item['setting']} and {key}")
        return number(member.initial, what)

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
        builder.returns.append([block, value, False])
        try:
            if tokens is not None:
                builder.statements(tokens)
            else:
                body(builder)
        except Specialize as asked:
            raise Unsupported(f"{asked.name} is needed as a known number in {name}, and it is not declared there") from None
        builder.close()
        self.functions.append({"name": name, "params": builder.parameters, "nf": builder.nf, "nb": builder.nb,
                               "ret": [result or "", value[1] if value else 0],
                               "code": [x for instruction in builder.code for x in instruction]})
        return len(self.functions) - 1

    def share(self, name, given):
        """The function of the model made from the file's function `name` called with `given` arguments, made the first
        time it is asked for: (its index, how many results, "a" an array, "f" a number, "x" nothing); None where it is
        to be inlined, as every function used to be.

        A function is made once where that makes the model smaller: several places of the file call it, its
        arguments and result are numbers, and the function with a call at each place (an argument a move, the call one
        instruction) is fewer instructions than a copy at each place. The kernel puts its code in the place of each
        call when it loads the model (CALLF), so the model runs as with the copies. What the copies had of known
        arguments (a number folded into the code) the kernel's passes fold. Where its making needs an argument as a
        known number, it is inlined; everything the attempt made is taken back."""
        if (name, given) not in self.shares:
            self.shares[name, given] = self.make_shared(name, given)
        return self.shares[name, given]

    def make_shared(self, name, given):
        base = name.split("<")[0]
        definition, source = self.source.functions[base], self.source
        sites = source.calls[base] - 1
        size = re.fullmatch(r"std::array<double, (\d+)>", definition.result or "")
        kinds = [RESULT.get(kind.replace("const ", "").strip()) for kind, _, _ in definition.parameters[:given]]
        if sites < 2 or (size is None and definition.result not in (None, "void", "double")) or any(kind not in ("f", "i") for kind in kinds):
            return None
        # (taken back unless it is made: what the attempt adds to the constants, the stops, the places, the functions)
        saved = (dict(self.pool), dict(source.messages), dict(source.members), list(source.order), source.slots,
                 dict(source.externals), len(self.functions), dict(self.shares), dict(source.networks_used))
        builder = Builder(source, self.pool, base)
        entry = {**definition.constants(name), **{parameter: (kind, builder.f()) for kind, (_, parameter, _) in zip(kinds, definition.parameters)}}
        builder.scopes = [entry]
        builder.parameters = "f" * len(kinds)
        count = int(size[1]) if size else 1 if definition.result == "double" else 0
        try:
            for _, parameter, default in definition.parameters[given:]:
                if default is None:
                    raise Unsupported(f"missing argument {parameter} of {name}")
                entry[parameter] = builder.gen(Parser(tokenize(default)).expression()) if default != "{}" else ("x",)
            result = ("a", [builder.f() for _ in range(count)]) if size else ("f", builder.f()) if count else None
            block = builder.open("BLOCK")
            builder.returns.append([block, result, False])
            builder.statements(definition.tokens)
            builder.close()
        except (Unsupported, Specialize):
            builder = None
        if builder is None or len(builder.code) + sites * (given + 1) >= sites * len(builder.code):
            pool, messages, members, order, source.slots, externals, functions, shares, networks = saved
            self.pool.clear(), self.pool.update(pool)
            source.messages.clear(), source.messages.update(messages)
            source.members.clear(), source.members.update(members)
            source.order[:] = order
            source.externals.clear(), source.externals.update(externals)
            del self.functions[functions:]
            self.shares.clear(), self.shares.update(shares)
            source.networks_used.clear(), source.networks_used.update(networks)
            return None
        self.functions.append({"name": name, "params": builder.parameters, "nf": builder.nf, "nb": builder.nb,
                               "ret": ["f" if count else "", (result[1][0] if size else result[1]) if count else 0],
                               "code": [x for instruction in builder.code for x in instruction]})
        return len(self.functions) - 1, count, "a" if size else "f" if count else "x"

    def member_function(self, name, parameters, result=None, scope=None):
        definition = self.source.functions[name]
        return self.build(name, parameters=parameters, result=result, scope={**definition.constants(name), **(scope or {})},
                          tokens=definition.tokens)

    def initial(self, builder, tokens=None):
        source = self.source
        placed = {slot for item in self.open for slot in (item["slot"], item.get("given"))}
        for name in source.order:
            member = source.members[name]
            if member.kind == "x" or member.count == 0:
                continue
            if member.kind == "w":
                continue
            if member.initial is None or member.initial == "{}" or member.slot in placed:
                continue   # (an open parameter, and its mark, have their values before this runs: the kernel's)
            self.member_initial(builder, name)
        for k, item in enumerate(Source.commas(source.state_initial)):
            builder.op("STORE", STATE, k, builder.real(builder.gen(Parser(tokenize(item)).expression())))
        builder.statements(tokens or source.functions["Simulator"].tokens)

    def derived(self):
        """The members the export derives from the open parameters where it sets them (`initial_N`), in their order."""
        return [name for name in self.source.order if re.fullmatch(r"initial_\d+", name)]

    def derive(self, builder):
        """What follows from the open parameters, as the export derives it where it sets them: its members made of
        them (`derived`), and its checks of them (`validate_parameters`). The members are made as `init` makes them, and
        so are those before them, which they may read (the time of the last event, a parameter an event sets)."""
        source, placed = self.source, {slot for item in self.open for slot in (item["slot"], item.get("given"))}
        last = max(source.order.index(name) for name in self.derived()) if self.derived() else -1
        for name in source.order[:last + 1]:
            member = source.members[name]
            if member.kind not in ("x", "w") and member.count and member.initial not in (None, "{}") and member.slot not in placed:
                self.member_initial(builder, name)
        builder.statements(source.functions["validate_parameters"].tokens)

    def member_initial(self, builder, name):
        member = self.source.members[name]
        text = member.initial
        if member.kind == "a":
            for k, register in enumerate(builder.gen(Parser(tokenize(text)).postfix())[1]):
                builder.op("STORE", SLOTS, member.slot + k, register)
            return
        if text.startswith("{"):
            text = text[1:-1]
        builder.store_member(name, builder.gen(Parser(tokenize(text)).expression()))

    def unlimited(self, entry):
        """The cap on the step, which the kernel, whose steps have one length, has to show is never below the step.

        The export reads the cap after a sync of its own. The kernel may leave both out when the derivative reads
        nothing that a sync writes (no one else runs before the next sync) and the cap is never below the step: the
        first is shown here; the second the kernel shows of the cap (`entry.limit`) with the values the run has.
        """
        lists = lambda function: [function["code"][k:k + ir.WIDTH] for k in range(0, len(function["code"]), ir.WIDTH)]
        # the slots a function names in instructions for one place (`single`) or for one of several (`ranged`)
        places = lambda fid, single, ranged, at: {
            slot for i in lists(self.functions[fid]) if i[at] == SLOTS and i[0] in (CODE[single], CODE[ranged])
            for slot in ([i[at + 1]] if i[0] == CODE[single] else range(i[at + 1], i[at + 1] + i[at + 2]))}
        seen = places(entry["sync"], "STORE", "STOREX", 1) & places(entry["evaluate"], "LOAD", "LOADX", 2)
        if seen:
            raise Unsupported(f"a step limit read after a sync that the derivative sees ({len(seen)} slots)")
        entry["limit"] = self.build("limit", parameters=[("f", "t")], tokens=tokenize("sync(t); dy[0] = solver_maximum_step();"))

    def conduction(self, step):
        """What the export's diodes that commutate at instants the state decides mean to the kernel: the watched margins,
        the change of each device, the scheduled times, how many passes settling may take and the resolution of time;
        and the constructor's statements before and after the devices first settle (the loop's description says which
        statement settles them)."""
        c, source = self.loop["commutation"], self.source
        if c["currents"]:
            raise Unsupported("diode currents watched as states while they are positive")
        if c["projection"]:
            raise Unsupported("a projection of the state after the steps between commutations")
        if c["limit"] or not c["devices"]:
            raise Unsupported("steps between commutations other than the kernel's: "
                              + ("a step limit read before each" if c["limit"] else "no device to watch"))
        if self.setting("dt", c["probe"], "the probe") != step:
            raise Unsupported("diodes looked at less often than at every step")
        if c["resolution"] is None:
            raise Unsupported("a resolution of time that is not one number times max(1, |t|)")
        count = c["devices"]
        events = {"watch": self.build("watch", parameters=[("f", "t")], tokens=tokenize(
                      "sync(t); " + " ".join(f"dy[{k}] = commutation_margin({k}, t);" for k in range(count)))),
                  "change": [self.build(f"commutate_{k}", parameters=[("f", "t")], scope={"left": ("s", OUT)},
                                        tokens=tokenize(f"commutate({k}, t, left);")) for k in range(count)],
                  "passes": int(c["passes"]), "resolution": float(c["resolution"])}
        # (a device without a schedule has none at any time)
        if c["scheduled"]:
            events["scheduled"] = self.build("scheduled", parameters=[("f", "t")], tokens=tokenize(
                " ".join(f"dy[{k}] = commutation_next({k});" for k in range(count))))
        tokens = source.functions["Simulator"].tokens
        settling = tokenize(c["settle"])[:-1] if c["settle"] else None
        at = settling and next((k for k in range(len(tokens)) if tokens[k:k + len(settling)] == settling), None)
        if at is None:
            raise Unsupported("the diodes do not settle as the model is made")
        return events, (tokens[:at] + [("end", "")], tokens[at + len(settling):])

    def integrator(self, conducting):
        """The step of the loop's integrator (0 for an adaptive one) and the adaptive one's settings, where the export's
        integrator is the kernel's: fixed Runge-Kutta 4 steps (where a step is not stable the kernel has its own way)
        or the Dormand-Prince pair with its step control."""
        i = self.loop["integrator"]
        limited = i["limit"] and not conducting
        if i["type"] == "fixed":
            refusal = ("a fixed step other than Runge-Kutta 4" if not i["rk4"] else
                       "a projection of the state after each step" if i["projection"] else
                       "a fixed step without the stability check the kernel's stiffness engine stands for"
                       if not i["stiffness_check"] else None)
            if refusal is None:
                return self.setting("dt", i["dt"], "the step"), None
        elif i["type"] == "adaptive":
            refusal = ("an adaptive pair other than Dormand-Prince 4(5)" if not i["dp45"] else
                       "a projection of the state after each step" if i["projection"] else
                       "diodes that commutate between adaptive steps" if conducting else
                       "an adaptive step with a limit read from the model" if limited else None)
            if refusal is None:
                adaptive = {"atol": self.setting("atol", i["atol"], "atol"), "rtol": self.setting("rtol", i["rtol"], "rtol"),
                            "safety": number(i["safety"], "safety"), "error": number(i["error"], "the first error")}
                for key, value in (("max_step", self.setting("max_step", i["max_step"], "the longest step")),
                                   ("h", number(i["h"], "the first step"))):
                    if math.isfinite(value):   # (none: no longest step, the first interval's length for the first step)
                        adaptive[key] = value
                return 0.0, adaptive
        else:
            refusal = f"an {i['type']} solver"
        raise Unsupported(f"the integrator is not the kernel's: {refusal}")

    def translate(self):
        loop, source = self.loop, self.source
        units = [unit["name"] for unit in loop["units"]]
        timed = [unit["name"] for unit in loop["units"] if unit["timed"]]   # the units with events of their own
        # What the kernel's loop has no place for (kernel/src/sim.rs runs one loop, and this export's has to be it).
        if loop["events"]:
            raise Unsupported(f"the main loop is not the kernel's: a discrete subsystem's events ({', '.join(loop['events'])})")
        if loop["history"]:
            raise Unsupported("the main loop is not the kernel's: the history of a delayed signal, kept at every step")
        if loop["accumulate_clocked"]:
            raise Unsupported("the main loop is not the kernel's: a measurement window closed by a unit's own clock")
        if loop["start"] != 0.0:
            raise Unsupported("a run that does not begin at t = 0")
        circuit = f"circuit_boundary = std::min({{{', '.join(f'next_{unit}()' for unit in timed)}}});" if timed else ""
        # (other boundaries than the units' and the actions' are the clocks of the units that go with every boundary:
        # each such unit is due at every event)
        clocks = loop["clocks"]
        physical = f"std::min({{circuit_boundary, {', '.join(clocks)}}})" if clocks else "circuit_boundary"
        stop = loop["stop_on_trip"]
        # A step may be capped by what the model asks for (shown below never to be the shorter). And a model may keep sums
        # over time, brought up to the present at an event of the circuit and where a unit trips, and started again after
        # the event (a boundary that is only a tick of a unit that goes with every boundary is no such event).
        conducting = loop["commutation"] is not None
        limited = loop["integrator"]["limit"] and not conducting
        sums = " ".join(loop["accumulate"])
        reseed = loop["reseed"]
        action_times = loop["action_times"]
        step, adaptive = self.integrator(conducting)
        events, constructor = self.conduction(step) if conducting else (None, None)
        entry = {"init": self.build("init", body=lambda builder: self.initial(builder, constructor and constructor[0]))}
        if self.open:
            entry["derive"] = self.build("derive", body=self.derive)
            entry["derived"] = [source.members[name].slot for name in self.derived() if source.members[name].count == 1]
        entry["evaluate"] = self.member_function("evaluate", [("f", "t")])
        # (the loop's sync and reseed call the file's sync where it is made once)
        entry["sync"] = (self.build("sync", parameters=[("f", "t")], tokens=tokenize("sync(t);")) if self.share("sync", 1) else
                         self.member_function("sync", [("f", "t")], scope={"energy_row": ("k", False)}))
        entry["reconcile"] = (self.member_function("reconcile_circuits", [("f", "t")]) if loop["reconcile"] else -1)
        # A unit that goes with every boundary has the boundary for its next event. Where other times than those of the
        # units and the actions are boundaries (a clock's ticks), they are its own times and it is due at every event.
        boundary = tokenize(f"double circuit_boundary = std::numeric_limits<double>::infinity(); {circuit} return {physical};")
        if clocks:
            boundary = tokenize(f"return std::min({{{', '.join(clocks)}}});")
        entry["units"] = [{"name": unit,
                           "next": self.build(f"next_{unit}", result="f",
                                              tokens=source.functions[f"next_{unit}"].tokens if unit in timed else boundary),
                           "protect": self.member_function(f"protect_{unit}", [("f", "t")], result="b"),
                           "sense": self.member_function(f"sense_{unit}", [("f", "t")], result="b"),
                           "actuate": self.member_function(f"actuate_{unit}", [("f", "t")], result="b"),
                           **({"every": True} if clocks and unit not in timed else {})} for unit in units]
        entry["actions"] = [self.build(f"action_{k}", parameters=[("f", "t")], scope={"action": ("k", k)},
                                       tokens=source.functions["apply_action"].tokens) for k in range(len(action_times))]
        if sums:
            entry["accumulate"] = self.build("accumulate", parameters=[("f", "t")], tokens=tokenize(sums))
        if reseed:
            entry["reseed"] = (self.build("reseed", parameters=[("f", "t")], tokens=tokenize("sync<true>(t);")) if self.share("sync<true>", 1) else
                               self.build("reseed", parameters=[("f", "t")], tokens=source.functions["sync"].tokens,
                                          scope={**source.functions["sync"].constants("sync<true>"), "energy_row": ("k", False)}))
        if limited:
            self.unlimited(entry)
        if events:
            entry["events"] = events
            if constructor[1][:-1]:
                events["start"] = self.build("start", tokens=constructor[1])
        records = []
        for record in loop["records"]:
            def body(builder, expressions=record["expressions"]):
                for k, expression in enumerate(expressions):
                    builder.op("STORE", OUT, k, builder.real(builder.gen(Parser(tokenize(expression)).expression())))
            width = len(record["expressions"])
            records.append({"name": record["name"], "columns": record["columns"][:width], "width": width,
                            "fid": self.build(f"record_{record['name']}", body=body, parameters=[("f", "t")])})
        pool = [value for _, value in sorted(self.pool.values())]
        slot_names = [None] * source.slots
        for name, member in source.members.items():
            for k in range(member.count):
                slot_names[member.slot + k] = name if member.count == 1 else f"{name}[{k}]"
        model = {
            "n_state": int(source.constants["state_count"]), "n_slot": source.slots,
            "pool": [repr(value) for value in pool], "functions": self.functions, "entry": entry,
            "run": {"end": self.setting("end", loop["end"], "the end"),
                    "output_period": self.setting("output_period", loop["output_period"], "the output period"),
                    "dt": step, "time_eps": source.constants["time_eps"], "action_times": action_times,
                    "stop_on_trip": stop, **({"adaptive": adaptive} if adaptive else {}),
                    },
            "records": records, "slot_names": slot_names,
        }
        # the open parameters; those the export keeps as numbers, with why; what each stop of the model says
        closed = [{"name": name, "message": json.loads(f'"{message}"')} for name, message in KEPT.findall(self.text)]
        for key, value in (("parameters", self.open), ("closed", closed), ("messages", list(source.messages))):
            if value:
                model[key] = value
        if source.externals:   # each external's name and the places it is handed, by name; a routine's problem
            model["externals"] = [{"name": name, "places": slot_names[source.members[name].slot:][:source.members[name].count],
                                   **(problem if problem and "schedule" in problem else {"predictive": problem} if problem else {})}
                                  for name, problem in source.externals.items()]
        if source.networks_used:
            model["networks"] = [tables for _, tables in sorted(source.networks_used.values(), key=lambda used: used[0])]
        return model


def encode_binary(model) -> bytes:
    """The model in the kernel's binary format: a JSON header, then constants and code as raw numbers."""
    import array
    import struct
    assert sys.byteorder == "little"
    header = {key: value for key, value in model.items() if key not in ("pool", "functions")}
    header["pool_count"] = len(model["pool"])
    header["functions"] = [{**{k: v for k, v in f.items() if k != "code"}, "code_len": len(f["code"])} for f in model["functions"]]
    text = json.dumps(header).encode()
    return b"".join([b"PESKMDL1", struct.pack("<Q", len(text)), text, b"\0" * (-(16 + len(text)) % 8),
                     array.array("d", [float(value) for value in model["pool"]]).tobytes(),
                     *(array.array("i", function["code"]).tobytes() for function in model["functions"])])


def write_binary(model, path):
    with open(path, "wb") as out:
        out.write(encode_binary(model))


def compile_simulation(simulation, *, name: str = "run", selected: tuple[str, ...] = (),
                       owned: bool = False, **options) -> bytes:
    """Lower a resolved PESLite Simulation into binary bytes for peslite-kernel.

    ``selected`` are the parameters the model leaves open (the exporter's ``variables``). With
    ``("tunable",)`` that is every parameter but those the electrical network is built with: the
    model then runs with other values of them, set by name, without being made again
    (``peslite-kernel run MODEL --set NAME=VALUE``, ``kernel_host.Kernel.run_model(values=...)``),
    and as fast as a model made with them as numbers (the kernel makes numbers of them where it
    prepares the model)."""
    if "cpp" not in EXPORTERS:
        import_module(".cpp", __package__)
    with tempfile.TemporaryDirectory() as tmp:
        cpp_result = EXPORTERS["cpp"](simulation, Path(tmp), name, selected, owned, **options)
        source = cpp_result.files[0].read_text("utf-8")
    return encode_binary(Model(source, cpp_result.networks, cpp_result.schedules, cpp_result.loop).translate())


if __name__ == "__main__":
    import time
    started = time.perf_counter()
    # (beside FILE.cpp, FILE.json: what the export hands over as data, {"networks", "schedules", "loop"})
    data = json.load(open(sys.argv[1].rsplit(".", 1)[0] + ".json"))
    model = Model(open(sys.argv[1]).read(), data.get("networks", ()), data.get("schedules", ()), data.get("loop")).translate()
    if sys.argv[2].endswith(".json"):
        json.dump(model, open(sys.argv[2], "w"))
    else:
        write_binary(model, sys.argv[2])
    sizes = {f["name"]: len(f["code"]) // ir.WIDTH for f in model["functions"]}
    print(json.dumps({"seconds": round(time.perf_counter() - started, 2), "slots": model["n_slot"],
                      "states": model["n_state"], "instructions": sum(sizes.values()),
                      "largest": dict(sorted(sizes.items(), key=lambda kv: -kv[1])[:5])}))
