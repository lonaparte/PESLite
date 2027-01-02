"""The kernel translator on the bundled examples.

Every example is either translated into a model for peslite-kernel or refused for a construct that
is named here, so that neither a new export construct nor a newly accepted one passes unnoticed.
Nothing here runs the kernel: the models are only decoded and checked for their form.
"""

from __future__ import annotations

import copy
import json
import re
import struct

import pytest

import peslite
from conftest import EXAMPLES
from peslite.assembly import kernel
from peslite.assembly import kernel_ir as ir

pytestmark = pytest.mark.long

# The examples the kernel cannot run yet, each with the text of the refusal that says why (none now).
REFUSED = {}


def _simulation(name):
    return peslite.validate_model(peslite.load(EXAMPLES / f"{name}.pes"))


def _decode(data):
    """The header and the instruction lists of a binary model."""
    assert data[:8] == b"PESKMDL1"
    size, = struct.unpack_from("<Q", data, 8)
    header = json.loads(data[16:16 + size])
    at = 16 + size + (-(16 + size) % 8) + 8 * header["pool_count"]
    codes = []
    for function in header["functions"]:
        codes.append(struct.unpack_from(f"<{function['code_len']}i", data, at))
        at += 4 * function["code_len"]
    assert at == len(data)
    return header, codes


@pytest.mark.parametrize("name", sorted(path.stem for path in EXAMPLES.glob("*.pes")))
def test_every_example_is_translated_or_refused_for_a_named_construct(name):
    simulation = _simulation(name)
    try:
        data = kernel.compile_simulation(simulation, name=name)
    except Exception as error:
        reason = REFUSED.get(name)
        assert reason is not None and isinstance(error, kernel.Unsupported) and reason in str(error), (
            f"{name} is not translated: {type(error).__name__}: {str(error)[:600]}")
        return
    assert name not in REFUSED, f"{name} is translated now: take it out of REFUSED and check its results"
    header, codes = _decode(data)
    assert header["n_state"] > 0 and header["records"] and len(header["slot_names"]) == header["n_slot"]
    entry = header["entry"]
    # (what a measurement sums over time between events: only the examples that average a power have it)
    averaged = ("wpt-lcc-example", "wpt-ss-example", "wpt-load-example", "wpt-phase-shift-example", "wpt-scc-example")
    assert ("accumulate" in entry, "reseed" in entry) == (name in averaged,) * 2
    # (diodes that commutate at instants the state decides; a step an error estimate chooses)
    events = entry.get("events") or {}
    commutating = ("wpt-load-example", "wpt-phase-shift-example", "wpt-scc-example")
    assert bool(events) == (name in commutating) and ("adaptive" in header["run"]) == (name == "cigre-14-example")
    # (a phase-shift modulator's switches: the kernel's routine on places of their own, its sizes as the export has them)
    schedules = [external for external in header.get("externals", ()) if "schedule" in external]
    assert len(schedules) == (name in ("wpt-phase-shift-example", "wpt-scc-example"))
    for external in schedules:
        assert external["schedule"] == {"modes": 4, "pulses": 2, "words": 2, "groups": int(name == "wpt-phase-shift-example")}
    assert (header["run"]["dt"] == 0) == ("adaptive" in header["run"])
    used = [entry["init"], entry["evaluate"], entry["sync"], *entry["actions"],
            *(entry[part] for part in ("accumulate", "reseed") if part in entry),
            *events.get("change", []), *(events[part] for part in ("watch", "scheduled", "start") if part in events),
            *(record["fid"] for record in header["records"]),
            *(unit[part] for unit in entry["units"] for part in ("next", "protect", "sense", "actuate"))]
    assert all(0 <= fid < len(codes) for fid in used) and len(entry["actions"]) == len(header["run"]["action_times"])
    opening = {ir.CODE[op] for op in ("IF", "BLOCK", "LOOP")}
    # (the predictive controllers' optimizations: calls of the kernel's routine, of the export's sizes)
    externals = [e for e in header.get("externals", []) if "schedule" not in e]
    assert [bool(e.get("predictive")) for e in externals] == [True] * name.startswith("mpc-"), externals
    for function, code in zip(header["functions"], codes):
        assert len(code) % ir.WIDTH == 0, function["name"]
        depth = 0
        for op in code[::ir.WIDTH]:
            # (the vector instructions and EXIT are the kernel's own; CALLF and NETWORK the translator's again)
            assert 0 <= op < ir.CODE["VLOAD"] or op in (ir.CODE["CALLF"], ir.CODE["NETWORK"]), f"{name}: {function['name']} has an instruction the translator does not make"
            depth += (op in opening) - (op == ir.CODE["END"])
            assert depth >= 0, function["name"]
        assert depth == 0, f"{name}: {function['name']} leaves a block open"


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    """The C++ text of an example that the kernel runs, and the export's description of its loop."""
    result = _simulation("buck-open-loop-example").export("cpp", tmp_path_factory.mktemp("export"), name="case")
    text = result.files[0].read_text("utf-8")
    kernel.Model(text, loop=result.loop).translate()
    return text, result.loop


def _changed(loop, path, value):
    """A copy of the loop's description with the item at `path` (keys, one after the other) set to `value`."""
    loop = copy.deepcopy(loop)
    *within, key = path
    holder = loop
    for part in within:
        holder = holder[part]
    holder[key] = value
    return loop


@pytest.mark.parametrize(("path", "value", "reason"), [
    (("events",), ["model_s3"], "the main loop is not the kernel's: a discrete subsystem's events (model_s3)"),
    (("history",), True, "the main loop is not the kernel's: the history of a delayed signal"),
    (("accumulate_clocked",), True, "the main loop is not the kernel's: a measurement window closed by a unit's own clock"),
    (("start",), 1e-3, "a run that does not begin at t = 0"),
    (("integrator", "rk4"), False, "the integrator is not the kernel's: a fixed step other than Runge-Kutta 4"),
    (("integrator", "projection"), True, "the integrator is not the kernel's: a projection of the state after each step"),
    (("integrator", "stiffness_check"), False, "the integrator is not the kernel's: a fixed step without the stability check"),
    (("integrator", "type"), "implicit", "the integrator is not the kernel's: an implicit solver"),
], ids=["discrete events", "a history", "a window of a unit's clock", "a later start", "another fixed step", "a projection",
        "no stability check", "an implicit solver"])
def test_a_loop_or_an_integrator_that_is_not_the_kernels_is_refused(exported, path, value, reason):
    """What the export's loop is made of comes as data (cpp.py `_CppExport.loop`): what the kernel's loop has no place
    for is refused by its cause."""
    text, loop = exported
    with pytest.raises(kernel.Unsupported) as refusal:
        kernel.Model(text, loop=_changed(loop, path, value)).translate()
    assert reason in str(refusal.value)


def test_cpp_without_the_exports_description_of_its_loop_is_refused(exported):
    with pytest.raises(kernel.Unsupported, match=re.escape("C++ without the exporter's description of its loop")):
        kernel.Model(exported[0]).translate()


@pytest.mark.parametrize(("old", "new", "reason"), [
    ("u_converter_trip_cause = cause;", "if (u_converter_switches.size() > 4) u_converter_fault = true;", "method size"),
    ("u_converter_trip_cause = cause;", "if (u_converter_trip_cause == \"OVERCURRENT\") u_converter_fault = true;",
     "comparison of text"),
    ("u_converter_trip_cause = cause;", "u_converter_switches = 0.0;",
     "assignment to u_converter_switches, which the kernel does not hold"),
    ("u_converter_trip_cause = cause;", "u_converter_fault = u_converter_switches;",
     "u_converter_switches, which the kernel does not hold"),
    ("alarm += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));", "u_converter_trip_time += 1.0;",
     "a loop over the characters of a text that makes more than a text"),
    ("u_converter_alarms.emplace_back(value);", "{ u_converter_alarms.emplace_back(value); u_converter_fault = true; }",
     "alarm_converter that does more than add a text to a list of alarms"),
], ids=["a condition on an object", "a condition on a text", "an object assigned", "an object read",
        "a loop over a text that counts", "an alarm that does more"])
def test_what_the_kernel_does_not_hold_is_left_out_only_where_it_is_a_text(exported, old, new, reason):
    """The export's texts (a unit's trip cause and alarms, written only into its summary) are left out by name; any
    other use of a text, and anything else the kernel does not hold, is refused where it is met."""
    text, loop = exported
    assert text.count(old) == 1
    with pytest.raises(kernel.Unsupported) as refusal:
        kernel.Model(text.replace(old, new), loop=loop).translate()
    assert reason in str(refusal.value)


@pytest.fixture(scope="module")
def commutating(tmp_path_factory):
    """The C++ text of an example whose diodes commutate at instants the state decides, and its loop's description."""
    result = _simulation("wpt-load-example").export("cpp", tmp_path_factory.mktemp("export"), name="case")
    return result.files[0].read_text("utf-8"), result.loop


@pytest.mark.parametrize(("item", "value", "reason"), [
    ("currents", 1, "diode currents watched as states"),
    ("projection", True, "a projection of the state after the steps"),
    ("limit", True, "steps between commutations other than the kernel's: a step limit read before each"),
    ("devices", 0, "steps between commutations other than the kernel's: no device to watch"),
    ("probe", "2e-07", "diodes looked at less often than at every step"),
    ("resolution", None, "a resolution of time that is not one number times max(1, |t|)"),
    ("settle", None, "the diodes do not settle as the model is made"),
], ids=["guarded currents", "a projection", "a step limit", "nothing to watch", "a longer probe", "another resolution", "no settling at the start"])
def test_commutating_diodes_other_than_the_kernels_are_refused(commutating, item, value, reason):
    text, loop = commutating
    kernel.Model(text, loop=loop).translate()
    with pytest.raises(kernel.Unsupported) as refusal:
        kernel.Model(text, loop=_changed(loop, ("commutation", item), value)).translate()
    assert reason in str(refusal.value)


def test_an_adaptive_step_other_than_the_kernels_is_refused(tmp_path):
    """The Dormand-Prince pair is taken with the settings the export gives; another pair, or one beside a step limit,
    is refused."""
    result = _simulation("cigre-14-example").export("cpp", tmp_path, name="case")
    text = result.files[0].read_text("utf-8")
    run = kernel.Model(text, loop=result.loop).translate()["run"]
    assert run["adaptive"] == {"atol": 1e-6, "rtol": 1e-8, "safety": 0.9, "error": 1.0} and run["dt"] == 0
    for path, value, reason in ((("integrator", "dp45"), False, "an adaptive pair other than Dormand-Prince 4(5)"),
                                (("integrator", "limit"), True, "an adaptive step with a limit read from the model")):
        with pytest.raises(kernel.Unsupported, match=re.escape(f"the integrator is not the kernel's: {reason}")):
            kernel.Model(text, loop=_changed(result.loop, path, value)).translate()


# The export's integrators and its class for commutating diodes as the kernel follows them (kernel/src/sim.rs, rk.rs):
# the loop's description says which the export has; these hold that what it then prints is that.
INTEGRATOR = (
    "inline void step(double& t, double h) { State k0, k1, k2, k3, x; rhs(t, y, k0); "
    "for (std::size_t i = 0; i < state_count; ++i) x[i] = y[i] + h * (0.5 * k0[i]); rhs(t + 0.5 * h, x, k1); "
    "for (std::size_t i = 0; i < state_count; ++i) x[i] = y[i] + h * (0.5 * k1[i]); rhs(t + 0.5 * h, x, k2); "
    "for (std::size_t i = 0; i < state_count; ++i) x[i] = y[i] + h * (k2[i]); rhs(t + 1.0 * h, x, k3); "
    "for (std::size_t i = 0; i < state_count; ++i) y[i] += (h / 6.0) * (k0[i] + 2.0 * k1[i] + 2.0 * k2[i] + k3[i]); t += h; } "
    "void integrate(double& t, double target) { const double span = target - t; if (span <= 0.0) return; "
    "const std::size_t count = std::max<std::size_t>(1, static_cast<std::size_t>(std::ceil(span / DT - 1e-9))); "
    "const double h = span / static_cast<double>(count); if (!explicit_step_allowed(t, h)) { integrate_stiff(t, target); return; } "
    "for (std::size_t k = 0; k < count; ++k) step(t, h); t = target;")


# The exporter's class that integrates between diode commutations (its runtime: a probe of one step, bracketing by
# re-integration, the settling loop). The kernel has its own way to the same instants (`sim::watched`, `settle`);
# what is taken from here: the count of devices, the settling passes, the resolution of time. @@NAME@@ are the parts
# the exporter fills in.
COMMUTATION = """class Commutation { Simulator& sim; static constexpr std::size_t commutation_count = @@COMMUTATIONS@@;
using Guards = std::array<bool, @@CURRENTS@@>; static double tolerance(double t) { return @@TOLERANCE@@; }
void raw_advance(double begin, double end, const State& initial, const HistoryCheckpoint& history) { sim.y = initial;
sim.history_restore(history); double at = begin; @@RAW_ADVANCE@@ } double margin(double t, const State& state, const Guards&
guarded) { sim.y = state; if constexpr (commutation_count != 0) sim.sync(t); double value =
std::numeric_limits<double>::infinity(); for (std::size_t k = 0; k < commutation_count; ++k) value = std::min(value,
sim.commutation_margin(k, t)); @@CURRENT_MARGINS@@ return value; } double next_time() { double next =
std::numeric_limits<double>::infinity(); for (std::size_t k = 0; k < commutation_count; ++k) next = std::min(next,
sim.commutation_next(k)); return next; } public: explicit Commutation(Simulator& owner) : sim(owner) {} void
synchronize(double t, const State* left = nullptr) { if constexpr (commutation_count == 0) return; for (int iteration = 0;
iteration < @@MAX_COMMUTATIONS@@; ++iteration) { sim.sync(t); std::array<bool, commutation_count> pending{}; bool any =
false; for (std::size_t k = 0; k < commutation_count; ++k) { pending[k] = sim.commutation_margin(k, t) < 0.0 ||
sim.commutation_next(k) <= t + tolerance(t); any = any || pending[k]; } if (!any) return; for (std::size_t k = 0; k <
commutation_count; ++k) { if (!pending[k]) continue; sim.sync(t); if (sim.commutation_next(k) <= t + tolerance(t) ||
sim.commutation_margin(k, t) < 0.0) sim.commutate(k, t, left ? *left : sim.y); } left = nullptr; } fail("commutations
cannot settle without time advancing"); } void advance(double& t, double target) { synchronize(t); sim.accept_history(t);
int stalled = 0; while (t < target - tolerance(target)) { const double begin = t; const double scheduled = next_time();
double end = std::min({target, begin + (@@PROBE@@), scheduled}); const State initial = sim.y; const auto initial_history =
sim.history_checkpoint(); const Guards guarded{{@@GUARDS@@}}; raw_advance(begin, end, initial, initial_history); State
trial = sim.y; auto trial_history = sim.history_checkpoint(); double upper_margin = margin(end, trial, guarded); State
lower_state; const State* left = nullptr; if (upper_margin < 0.0) { double lower = begin, upper = end; lower_state =
initial; double lower_margin = margin(begin, initial, guarded); bool bisect_next = false; for (int iteration = 0;
iteration < @@LOCATOR_ITERATIONS@@; ++iteration) { const double resolution = tolerance(upper), width = upper - lower; if
(width <= resolution) break; double middle = lower + 0.5 * width; bool interpolated = false; if (!bisect_next &&
lower_margin > 0.0 && upper_margin < 0.0) { const double candidate = std::max(lower + resolution, std::min( lower + width
* lower_margin / (lower_margin - upper_margin), upper - resolution)); if (lower < candidate && candidate < upper) { middle
= candidate; interpolated = true; } } bisect_next = interpolated; raw_advance(begin, middle, initial, initial_history);
double value = margin(middle, sim.y, guarded); const bool invalid = value < 0.0; if (invalid) { upper = middle;
upper_margin = value; trial = sim.y; trial_history = sim.history_checkpoint(); } else { lower = middle; lower_margin =
value; lower_state = sim.y; } if (interpolated) { const double adjacent = middle + (invalid ? -resolution : resolution);
if (lower < adjacent && adjacent < upper) { raw_advance(begin, adjacent, initial, initial_history); value = margin(adjacent,
sim.y, guarded); if (value < 0.0) { upper = adjacent; upper_margin = value; trial = sim.y; trial_history =
sim.history_checkpoint(); } else { lower = adjacent; lower_margin = value; lower_state = sim.y; } } } } end = upper; if
(lower_margin >= 0.0 && upper - lower <= tolerance(end) && scheduled > end + tolerance(end)) left = &lower_state;
@@CLAMP_CURRENTS@@ } sim.y = trial; sim.history_restore(trial_history); if (upper_margin < 0.0 || scheduled <= end) {
synchronize(end, left); sim.accept_history(end); } if (end == target) { @@PROJECT@@ t = target; return; } stalled = end -
begin <= tolerance(begin) ? stalled + 1 : 0; if (stalled >= @@MAX_COMMUTATIONS@@) fail("conduction events cannot advance
time"); t = end; } @@PROJECT@@ t = target; } };"""


def template(text):
    """A pattern for `text` with its @@NAME@@ parts as groups (the same part twice is the same text), whitespace aside."""
    pattern, seen = "", set()
    for k, piece in enumerate(re.split(r"@@(\w+)@@", " ".join(text.split()))):
        if k % 2 == 0:
            pattern += r"\s*".join(re.escape(word) for word in piece.split(" ") if word) + r"\s*"
        else:
            pattern += f"(?P={piece})" if piece in seen else f"(?P<{piece}>.*?)"
            pattern += r"\s*"
            seen.add(piece)
    return pattern


# The exporter's Dormand-Prince pair with its step control: the kernel's `sim::adaptive`, with the settings named here.
DP45 = """double adaptive_error = @@ERROR@@; void integrate(double& t, double target) { const double span = target - t; if
(span <= 0.0) return; double h = std::isfinite(adaptive_h) ? adaptive_h : span; h = std::min(h, std::min(span,
@@MAX_STEP@@)); State k1{}, k2{}, k3{}, k4{}, k5{}, k6{}, k7{}, x{}, y1{}; rhs(t, y, k1); const double end_epsilon = 1e-15 *
std::max(1.0, std::abs(target)); while (t < target - end_epsilon) { if (t + h > target) h = target - t; for (std::size_t i
= 0; i < state_count; ++i) x[i] = y[i] + h * (0.2 * k1[i]); rhs(t + h * 0.2, x, k2); for (std::size_t i = 0; i <
state_count; ++i) x[i] = y[i] + h * (0.075 * k1[i] + 0.225 * k2[i]); rhs(t + h * 0.3, x, k3); for (std::size_t i = 0; i <
state_count; ++i) x[i] = y[i] + h * (0.9777777777777777 * k1[i] + -3.7333333333333334 * k2[i] + 3.5555555555555554 *
k3[i]); rhs(t + h * 0.8, x, k4); for (std::size_t i = 0; i < state_count; ++i) x[i] = y[i] + h * (2.9525986892242035 *
k1[i] + -11.595793324188385 * k2[i] + 9.822892851699436 * k3[i] + -0.2908093278463649 * k4[i]); rhs(t + h *
0.8888888888888888, x, k5); for (std::size_t i = 0; i < state_count; ++i) x[i] = y[i] + h * (2.8462752525252526 * k1[i] +
-10.757575757575758 * k2[i] + 8.906422717743473 * k3[i] + 0.2784090909090909 * k4[i] + -0.2735313036020583 * k5[i]); rhs(t
+ h * 1.0, x, k6); for (std::size_t i = 0; i < state_count; ++i) y1[i] = y[i] + h * (0.09114583333333333 * k1[i] +
0.44923629829290207 * k3[i] + 0.6510416666666666 * k4[i] + -0.322376179245283 * k5[i] + 0.13095238095238096 * k6[i]); rhs(t
+ h, y1, k7); double error = 0.0; for (std::size_t i = 0; i < state_count; ++i) { const double estimate = std::abs(h *
(0.0012326388888888888 * k1[i] + -0.0042527702905061394 * k3[i] + 0.03697916666666667 * k4[i] + -0.05086379716981132 *
k5[i] + 0.0419047619047619 * k6[i] + -0.025 * k7[i])); error = std::max(error, estimate / (@@ATOL@@ + @@RTOL@@ *
std::max(std::abs(y[i]), std::abs(y1[i])))); } if (error <= 1.0 || h <= 1e-15) { t += h; y = y1; k1 = k7; double factor =
error == 0.0 ? 5.0 : @@SAFETY@@ * std::pow(error, -0.14) * std::pow(adaptive_error, 0.08); factor = std::clamp(factor, 0.2,
5.0); adaptive_error = std::max(error, 1e-4); h = std::min(h * factor, @@MAX_STEP@@); } else { ++n_rejected; h *=
std::max(0.1, @@SAFETY@@ * std::pow(error, -0.25)); } } adaptive_h = h; t = target; }"""


def test_the_exports_integrators_and_commutations_are_the_kernels(exported, commutating, tmp_path):
    """The description says a file's integrator is fixed Runge-Kutta 4 or Dormand-Prince 4(5), and that its diodes
    commutate as the kernel has them: what the export prints for them is the kernel's, statement for statement."""
    found = re.search(r"    inline void step\(double& t, double h\) \{.*?\n    \}\s*void integrate\(.*?(?=\n    \}\n)", exported[0], re.S)
    assert re.fullmatch(re.escape(INTEGRATOR).replace("DT", r"([-+\w.]+)"), " ".join(found[0].split()))
    result = _simulation("cigre-14-example").export("cpp", tmp_path, name="case")
    pair = re.search(r"\n    double adaptive_error = .*?\n    void integrate\(.*?\n    \}\n", result.files[0].read_text("utf-8"), re.S)
    assert re.fullmatch(template(DP45), " ".join(pair[0].split()))
    found = re.search(r"\n    class Commutation \{\n.*?\n    \};\n", commutating[0], re.S)
    assert re.fullmatch(template(COMMUTATION), " ".join(found[0].split()))


def test_a_step_limit_is_handed_to_the_kernel(tmp_path):
    """Averaged DCM asks for steps of at most a tenth of the switching period. The model has the cap as a function
    of its own (`limit`): the kernel shows it is never below the step with the values a run has, or refuses the model
    (test_kernel_parameters.py)."""
    params = peslite.load(EXAMPLES / "buck-example.pes", **{"simulation.solver.dt": 12.5e-6})
    result = peslite.validate_model(params).export("cpp", tmp_path, name="case")
    model = kernel.Model(result.files[0].read_text("utf-8"), loop=result.loop).translate()
    assert model["functions"][model["entry"]["limit"]]["name"] == "limit"


@pytest.fixture(scope="module")
def predictive(tmp_path_factory):
    """The C++ text of an example with a predictive controller."""
    result = _simulation("mpc-vsc-matrices-example").export("cpp", tmp_path_factory.mktemp("export"), name="case")
    return result.files[0].read_text("utf-8"), result.loop


def test_predictive_routines_other_than_the_kernels_are_refused(predictive):
    """A call of the export's optimization becomes the kernel's routine only where the export's routines are
    the kernel's, whitespace aside; the sizes of the problem are the call's."""
    predictive, loop = predictive
    model = kernel.Model(predictive, loop=loop).translate()
    assert [e["predictive"] for e in model["externals"]] == [
        {"states": 5, "inputs": 3, "outputs": 2, "horizon": 3, "moves": 3, "actions": 0}]
    assert kernel.Model(predictive.replace("        if (!predictive_solve<KKT>", "\n\n  if (!predictive_solve<KKT>"), loop=loop).translate() == model
    for old, new in (("128.0 * std::numeric_limits<double>::epsilon()", "64.0 * std::numeric_limits<double>::epsilon()"),
                     ("system[row * KKT + row] += 1.0e-12;", "system[row * KKT + row] += 1.0e-10;"),
                     ("std::size_t iterations = 0;\n    std::size_t evaluations = 0;", "std::size_t evaluations = 0;\n    std::size_t iterations = 0;")):
        assert predictive.count(old) == 1, old
        with pytest.raises(kernel.Unsupported, match="the predictive controllers' routines are not the kernel's"):
            kernel.Model(predictive.replace(old, new), loop=loop).translate()
