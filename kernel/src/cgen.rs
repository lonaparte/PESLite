//! Print a model as one self-contained C++17 file: a third lowering beside `jit` and `wasmgen`.
//!
//! Every model function becomes `double f(double* slots, double* y, double* out, double t)`: its
//! registers are locals (`double`, `bool`, and `V` for a two-lane vector), and every instruction
//! is one statement that means what the interpreter does for it. IF/ELSE/END, BLOCK and LOOP are
//! C++ blocks; a branch is a `goto` to where the linked instruction says it continues. The
//! constants are a table in the file. After the functions come the model's numbers and tables of
//! its functions by what they are for, and then a run that is the same text for every model: what
//! `sim::initial` and `sim::advance` do without a stiffness engine, to the end, with every record's
//! rows written as `<name>.f64` as `sim::Results::write` writes them.
//!
//! The model is printed as it is: `opt::prepare` it first for a fast program (the `cpp`
//! subcommand does). A model whose passes are left to a compiler (`Entry::late`) is refused; so
//! is a function cut down to parts or the form of a class, which no model holds.
//!
//! The program's tables are the kernel's to the bit when its math functions are the kernel's:
//! those that IEEE 754 does not fix to the last bit (`wasmgen::HOST`). With `PESK_MATH` defined
//! the file calls `pesk_sin`, ... (the `math` package beside the kernel is those as a static
//! library); without it the platform's, which differ in the last bit of some results. The file
//! itself tells GCC and Clang not to join a product and a sum into one rounding; another compiler
//! has to be told (it matters where the target has such an instruction). A NaN is a NaN: which of
//! its bit patterns comes out of an operation is the machine's and the compiler's choice, here as
//! between the kernel's own executors.

use crate::model::{Ask, Function, Ins, Model};
use crate::ops::*;
use crate::wasmgen::HOST;
use std::fmt::Write;

/// The instructions that C++ writes as an operator between their two operands.
const INFIX: [(i64, &str); 14] = [
    (ADD, "+"), (SUB, "-"), (MUL, "*"), (DIV, "/"), (EQ, "=="), (NE, "!="), (LT, "<"), (GT, ">"), (LE, "<="), (GE, ">="),
    (AND, "&"), (OR, "|"), (BEQ, "=="), (BNE, "!="),
];
/// The instructions that are a function of `<cmath>` under their own name, which IEEE 754 fixes to the last bit.
const EXACT: [i64; 7] = [ABS, SQRT, FLOOR, CEIL, TRUNC, ISFINITE, SIGNBIT];
/// The three memory spaces, as the functions' parameters.
const SPACES: [&str; 3] = ["slots", "y", "out"];

/// `text` as a C++ string literal: every byte that is not a letter, a digit or plain punctuation by its number.
fn quoted(text: &str) -> String {
    let mut out = String::from("\"");
    for byte in text.bytes() {
        if byte.is_ascii_alphanumeric() || b" _-.,:;[](){}+*/=<>".contains(&byte) { out.push(byte as char) } else { write!(out, "\\{byte:03o}").unwrap() }
    }
    out + "\""
}

/// A number as C++ reads it back to the same bits (any NaN as the one C++ can write).
fn number(value: f64) -> String {
    let sign = if value.is_sign_negative() { "-" } else { "" };
    if value.is_nan() { format!("{sign}NAN") } else if value.is_infinite() { format!("{sign}INFINITY") } else { format!("{value:?}") }
}

/// The name of function `fid` in the file: its place, which makes it one name, then the model's name for it.
fn name(model: &Model, fid: usize) -> String {
    let own: String = model.functions[fid].name.chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
    format!("f{fid}_{own}")
}

/// What the function gives back when it ends: a register, or nothing.
fn result(function: &Function) -> String {
    match function.ret_kind { 1 => format!("return f{};", function.ret), 2 => format!("return b{};", function.ret), _ => "return 0.0;".to_string() }
}

/// What an instruction computes from the operands it reads, as C++ writes it; `None` for an
/// instruction that is not a value of its operands. A vector instruction is the one it is named
/// after on each lane, so this is said once for both.
fn expression(op: i64, x: &[String]) -> Option<String> {
    Some(match op {
        MOV | BMOV | B2F => x[0].clone(),
        // the second operand only when it is strictly the smaller (the larger)
        MIN => format!("{1} < {0} ? {1} : {0}", x[0], x[1]),
        MAX => format!("{0} < {1} ? {1} : {0}", x[0], x[1]),
        NEG => format!("-{}", x[0]),
        NOT => format!("!{}", x[0]),
        F2B => format!("{} != 0.0", x[0]),
        SELECT | BSELECT => format!("{} ? {} : {}", x[0], x[1], x[2]),
        _ => if let Some((_, sign)) = INFIX.iter().find(|(infix, _)| *infix == op) {
            format!("{} {sign} {}", x[0], x[1])
        } else if EXACT.contains(&op) {
            format!("std::{}({})", NAMES[op as usize].to_lowercase(), x.join(", "))
        } else if let Some((_, host, _)) = HOST.iter().find(|(host, _, _)| *host == op) {
            format!("math::{host}({})", x.join(", "))
        } else {
            return None
        },
    })
}

/// One instruction as a statement. An operand is written by what it is (`Ins::asks`): a
/// register by its kind and number, a space by its name, any other number as it is.
fn statement(model: &Model, function: &Function, i: &Ins, out: &mut String) {
    let op = i.op as i64;
    let o = |k: usize| -> String {
        let value = i.operands()[k];
        match i.asks()[k] {
            Ask::F => format!("f{value}"),
            Ask::B => format!("b{value}"),
            Ask::V => format!("v{value}"),
            // (a space beyond the three is a base of code that a class of functions shares: never in a model)
            Ask::Space => SPACES.get(value as usize).unwrap_or_else(|| panic!("{}: a space that only shared code names", function.name)).to_string(),
            _ => value.to_string(),
        }
    };
    let reads: Vec<String> = i.reads().iter().map(|&(k, _)| o(k as usize)).collect();
    // a vector made lane by lane
    let lanes = |lane: &dyn Fn(usize) -> String| format!("V{{{}, {}}}", lane(0), lane(1));
    // the instruction a vector instruction is on each lane: the one its name names
    let scalar = NAMES[i.op as usize].strip_prefix('V').and_then(|name| NAMES.iter().position(|n| *n == name)).map(|scalar| scalar as i64);
    let _ = match op {
        NOP => return,
        CONST => writeln!(out, "{} = K[{}];", o(0), o(1)),
        BCONST => writeln!(out, "{} = {};", o(0), o(1)),
        LOAD => writeln!(out, "{} = {}[{}];", o(0), o(1), o(2)),
        STORE => writeln!(out, "{}[{}] = {};", o(0), o(1), o(2)),
        LOADX => writeln!(out, "{} = {}[{} + element({}, {}, {})];", o(0), o(1), o(2), o(4), o(3), quoted(&function.name)),
        STOREX => writeln!(out, "{}[{} + element({}, {}, {})] = {};", o(0), o(1), o(3), o(2), quoted(&function.name), o(4)),
        SINCOS => writeln!(out, "math::sincos({}, {}, {});", o(2), o(0), o(1)),
        IF => writeln!(out, "if ({}) {{", o(0)),
        ELSE => writeln!(out, "}} else {{"),
        BLOCK | LOOP => writeln!(out, "{{"),
        END => writeln!(out, "}}"),
        BR => writeln!(out, "goto L{};", i.target),
        BRIF => writeln!(out, "if ({}) goto L{};", o(1), i.target),
        RET => writeln!(out, "{}", result(function)),
        TRAP => { let (place, what) = model.stop(&function.name, i.a); writeln!(out, "stop({}, {});", quoted(&place), quoted(&what)) }
        CALL => match (model.externals[i.a as usize].predictive, model.externals[i.a as usize].schedule) {
            (Some(p), _) => writeln!(out, "predictive({}, {}, {}, {}, {}, {}, &{}[{}]);", p.states, p.inputs, p.outputs, p.horizon, p.moves, p.actions, o(1), o(2)),
            (_, Some(s)) => writeln!(out, "switch_schedule({}, {}, {}, {}, &{}[{}]);", s.modes, s.pulses, s.words, s.groups, o(1), o(2)),
            _ => writeln!(out, "pesk_external({}, t, &{}[{}], {});", o(0), o(1), o(2), o(3)),
        },
        VLOAD => writeln!(out, "{} = {};", o(0), lanes(&|lane| format!("{}[{}]", o(1), i.c as usize + lane))),
        VSTORE => writeln!(out, "{s}[{}] = {v}[0]; {s}[{}] = {v}[1];", i.b, i.b + 1, s = o(0), v = o(2)),
        VCONST => writeln!(out, "{} = {};", o(0), lanes(&|lane| format!("K[{}]", o(1 + lane)))),
        VPACK => writeln!(out, "{} = {};", o(0), lanes(&|lane| o(1 + lane))),
        VEXTRACT => writeln!(out, "{} = {}[{}];", o(0), o(1), i.c & 1),
        VSWAP => writeln!(out, "{} = {};", o(0), lanes(&|lane| format!("{}[{}]", o(1), 1 - lane))),
        // an operator of C++ takes both lanes at once (see `V` in the file); a function is called for each
        _ => match (expression(op, &reads), scalar) {
            (Some(value), _) => writeln!(out, "{} = {value};", o(0)),
            (None, Some(scalar)) if EXACT.contains(&scalar) || matches!(scalar, MIN | MAX) =>
                writeln!(out, "{} = {};", o(0), lanes(&|lane| expression(scalar, &reads.iter().map(|v| format!("{v}[{lane}]")).collect::<Vec<_>>()).unwrap())),
            (None, Some(scalar)) => writeln!(out, "{} = {};", o(0), expression(scalar, &reads).unwrap()),
            // (EXIT: only in a function cut down to the parts that run, which no model holds)
            (None, None) => panic!("{}: {} is not an instruction of a model", function.name, NAMES[i.op as usize]),
        },
    };
}

/// One function: its registers, its instructions, and a label wherever a branch continues.
fn function(model: &Model, fid: usize, out: &mut String) {
    let function = &model.functions[fid];
    let _ = writeln!(out, "static double {}(double* slots, double* y, double* out, double t) {{", name(model, fid));
    // the registers that something names (the passes leave numbers behind that nothing does), by kind
    let mut named = [vec![false; function.nf.max(1)], vec![false; function.nb.max(1)], vec![false; function.nv]];
    named[0][0] = !function.params.is_empty();
    if function.ret_kind != 0 { named[function.ret_kind as usize - 1][function.ret] = true; }
    for i in &function.code {
        for &(k, kind) in i.reads().iter().chain(i.writes()) { named[kind as usize][i.operands()[k as usize] as usize] = true; }
    }
    // (every register starts at zero, as a WebAssembly local does: no path reads what was never written)
    for ((kind, letter), named) in [("double", 'f'), ("bool", 'b'), ("V", 'v')].into_iter().zip(&named) {
        let registers: Vec<String> = (0..named.len()).filter(|&r| named[r]).map(|r| format!("{letter}{r}{{}}")).collect();
        if !registers.is_empty() { let _ = writeln!(out, "{kind} {};", registers.join(", ")); }
    }
    if !function.params.is_empty() { out.push_str("f0 = t;\n"); }
    let mut label = vec![false; function.code.len() + 1];
    for i in &function.code { if matches!(i.op as i64, BR | BRIF) { label[i.target as usize] = true; } }
    for (pc, i) in function.code.iter().enumerate() {
        if label[pc] { let _ = writeln!(out, "L{pc}:;"); }
        statement(model, function, i, out);
    }
    if label[function.code.len()] { let _ = writeln!(out, "L{}:;", function.code.len()); }
    let _ = writeln!(out, "{}\n}}\n", result(function));
}

/// The model as a C++ file.
pub fn print(model: &Model) -> String {
    let entry = &model.entry;
    assert!(entry.late.is_none(), "a model whose functions are as they are to run");
    let mut out = String::from(HEAD);
    // the kernel's math functions, or the platform's under the same names
    let math: Vec<&(i64, &str, u8)> = HOST.iter().filter(|(op, _, _)| ROLES[*op as usize].starts_with('F') && *op != SINCOS).collect();
    let arguments = |op: i64| if ROLES[op as usize].len() == 3 { ("double x, double y", "x, y") } else { ("double x", "x") };
    out.push_str("#ifdef PESK_MATH\nextern \"C\" {\n");
    for (op, host, _) in &math { let _ = writeln!(out, "double pesk_{host}({});", arguments(*op).0); }
    out.push_str("double pesk_sincos(double x, double* cosine);\n}\nnamespace math {\n");
    for (op, host, _) in &math { let _ = writeln!(out, "inline double {host}({}) {{ return pesk_{host}({}); }}", arguments(*op).0, arguments(*op).1); }
    out.push_str("inline void sincos(double x, double& sine, double& cosine) { double c; sine = pesk_sincos(x, &c); cosine = c; }\n}\n#else\nnamespace math {\n");
    for (_, host, _) in &math { let _ = writeln!(out, "using std::{host};"); }
    out.push_str("inline void sincos(double x, double& sine, double& cosine) { const double s = std::sin(x), c = std::cos(x); sine = s; cosine = c; }\n}\n#endif\n\n");

    // the kernel's predictive routine, where a model calls it
    if model.externals.iter().any(|external| external.predictive.is_some()) { out.push_str(PREDICTIVE); }
    // and its switch-schedule routine (the one file the exporter prints too)
    if model.externals.iter().any(|external| external.schedule.is_some()) { out.push_str(SCHEDULE); }
    let list = |items: Vec<String>| if items.is_empty() { "0".to_string() } else { items.join(", ") };
    let _ = writeln!(out, "static const double K[] = {{{}}};\n", list(model.pool.iter().map(|v| number(*v)).collect()));
    // (not what is kept beside the functions that run: the derivative as it was before pairing, what a derivation left behind)
    for fid in 0..model.functions.len() { if Some(fid) != entry.scalar && !entry.idle.contains(&fid) { function(model, fid, &mut out); } }

    let run = &model.run;
    let _ = writeln!(out, "static const int N_STATE = {}, N_SLOT = {}, UNITS = {}, ACTIONS = {}, RECORDS = {}, WIDTH = {};", model.n_state, model.n_slot,
                     entry.units.len(), entry.actions.len(), model.records.len(), model.records.iter().map(|r| r.width).max().unwrap_or(0));
    let _ = writeln!(out, "static const double END = {}, PERIOD = {}, DT = {}, EPS = {};", number(run.end), number(run.output_period), number(run.dt), number(run.time_eps));
    let _ = writeln!(out, "static const bool STOP_ON_TRIP = {};", run.stop_on_trip);
    let placed: String = crate::model::Parameter::placed(&model.parameters).map(|(slot, value)| format!(" slots[{slot}] = {};", number(value))).collect();
    let _ = writeln!(out, "static void place(double* slots) {{{placed} }}");
    let optional = |fid: Option<usize>| fid.map_or("nullptr".to_string(), |fid| name(model, fid));
    let _ = writeln!(out, "static Fn* const INIT = {}, * const EVALUATE = {}, * const SYNC = {}, * const RECONCILE = {}, * const NEXT_ALL = {};",
                     name(model, entry.init), name(model, entry.evaluate), name(model, entry.sync), optional(usize::try_from(entry.reconcile).ok()), optional(entry.next_all));
    let _ = writeln!(out, "static Fn* const ACCUMULATE = {}, * const RESEED = {};", optional(entry.accumulate), optional(entry.reseed));
    let units: [(&str, fn(&crate::model::Unit) -> usize); 4] = [("NEXT", |u| u.next), ("PROTECT", |u| u.protect), ("SENSE", |u| u.sense), ("ACTUATE", |u| u.actuate)];
    for (table, of) in units { let _ = writeln!(out, "static Fn* const {table}[] = {{{}}};", list(entry.units.iter().map(|u| name(model, of(u))).collect())); }
    let _ = writeln!(out, "static const char* const UNIT[] = {{{}}};", list(entry.units.iter().map(|u| quoted(&u.name)).collect()));
    let _ = writeln!(out, "static Fn* const ACTION[] = {{{}}};", list(entry.actions.iter().map(|&fid| name(model, fid)).collect()));
    let _ = writeln!(out, "static const double ACTION_TIME[] = {{{}}};", list(run.action_times.iter().map(|t| number(*t)).collect()));
    let _ = writeln!(out, "static const bool EVERY[] = {{{}}};", list(entry.units.iter().map(|u| u.every.to_string()).collect()));
    // devices watched for the instants they change at, and an adaptive step
    let events = entry.events.as_ref();
    let _ = writeln!(out, "static Fn* const WATCH = {}, * const SCHEDULED = {}, * const START = {};", optional(events.map(|e| e.watch)),
                     optional(events.and_then(|e| e.scheduled)), optional(events.and_then(|e| e.start)));
    let _ = writeln!(out, "static Fn* const CHANGE[] = {{{}}};", list(events.map_or(Vec::new(), |e| e.change.iter().map(|&fid| name(model, fid)).collect())));
    let _ = writeln!(out, "static const int DEVICES = {}, PASSES = {};\nstatic const double RESOLUTION = {};", events.map_or(0, |e| e.change.len()),
                     events.map_or(0, |e| e.passes), number(events.map_or(0.0, |e| e.resolution)));
    let adaptive = run.adaptive.as_ref();
    let _ = writeln!(out, "static const bool ADAPTIVE = {};\nstatic const double ATOL = {}, RTOL = {}, SAFETY = {}, MAX_STEP = {}, FIRST_STEP = {}, FIRST_ERROR = {};",
                     adaptive.is_some(), number(adaptive.map_or(0.0, |a| a.atol)), number(adaptive.map_or(0.0, |a| a.rtol)), number(adaptive.map_or(0.0, |a| a.safety)),
                     number(adaptive.and_then(|a| a.max_step).unwrap_or(f64::INFINITY)), number(adaptive.and_then(|a| a.h).unwrap_or(f64::NAN)), number(adaptive.map_or(0.0, |a| a.error)));
    let records = model.records.iter().map(|r| format!("{{{}, {}, {}, {}}}", quoted(&r.name), quoted(&serde_json::to_string(&r.columns).unwrap()), r.width, name(model, r.fid))).collect();
    let _ = writeln!(out, "static const struct {{ const char* name; const char* columns; int width; Fn* row; }} RECORD[] = {{{}}};", list(records));
    out + RUN
}

/// The kernel's switch-schedule routine (`schedule`) in C++, the same operations in the same order: the one file the
/// exporter prints as well (its place is build.rs's to find).
pub const SCHEDULE: &str = include_str!(env!("PESK_SWITCH_SCHEDULE"));

/// The kernel's predictive routine (`predict`) in C++: the same loops, every sum in the same order,
/// so that a printed model that calls it has the kernel's tables to the bit.
const PREDICTIVE: &str = r#"// The kernel's routine for a predictive controller's optimization (kernel/src/predict.rs), written again.
static double pmax(double a, double b) { return a < b ? b : a; }
static double pmin(double a, double b) { return b < a ? b : a; }
static double pclamp(double v, double low, double high) { return v < low ? low : high < v ? high : v; }
static double pdot(double start, const double* a, const double* b, int n) { for (int k = 0; k < n; ++k) start = start + a[k] * b[k]; return start; }

static void predictive_cost(int n, int width, double* hessian, double* linear, double& constant, const double* m, const double* offset, const double* w) {
    bool finite = true;
    for (int k = 0; k < width * n; ++k) finite = finite && std::isfinite(m[k]);
    for (int k = 0; k < width; ++k) finite = finite && std::isfinite(offset[k]);
    for (int left = 0; left < n; ++left)
        for (int row = 0; row < width; ++row)
            for (int column = 0; column < width; ++column) {
                const double factor = 2.0 * m[row * n + left] * w[row * width + column];
                if (factor == 0.0 && finite) continue;
                for (int right = 0; right < n; ++right) hessian[left * n + right] += factor * m[column * n + right];
                linear[left] += factor * offset[column];
            }
    for (int row = 0; row < width; ++row)
        for (int column = 0; column < width; ++column) constant += offset[row] * w[row * width + column] * offset[column];
}

static bool predictive_eliminate(int size, double* a, double* b) {
    double largest = 0.0;
    for (int k = 0; k < size * size; ++k) largest = pmax(largest, std::fabs(a[k]));
    const double threshold = 2.220446049250313e-16 * pmax(1.0, largest) * (double)size;
    for (int column = 0; column < size; ++column) {
        int pivot = column;
        for (int row = column + 1; row < size; ++row) if (std::fabs(a[row * size + column]) > std::fabs(a[pivot * size + column])) pivot = row;
        if (!(std::fabs(a[pivot * size + column]) > threshold)) return false;
        if (pivot != column) {
            for (int k = 0; k < size; ++k) { const double kept = a[column * size + k]; a[column * size + k] = a[pivot * size + k]; a[pivot * size + k] = kept; }
            const double kept = b[column]; b[column] = b[pivot]; b[pivot] = kept;
        }
        for (int row = column + 1; row < size; ++row) {
            const double multiplier = a[row * size + column] / a[column * size + column];
            a[row * size + column] = 0.0;
            for (int k = column + 1; k < size; ++k) a[row * size + k] -= multiplier * a[column * size + k];
            b[row] -= multiplier * b[column];
        }
    }
    for (int row = size - 1; row >= 0; --row) {
        for (int column = row + 1; column < size; ++column) b[row] -= a[row * size + column] * b[column];
        b[row] /= a[row * size + row];
    }
    for (int k = 0; k < size; ++k) if (!std::isfinite(b[k])) return false;
    return true;
}

static bool predictive_qp(int n, const double* hessian, const double* linear, double lower, double upper, int rows, const double* row_of,
                          const double* row_lower, const double* row_upper, double* z, long long limit, double tolerance, double feasibility, long long& iterations) {
    iterations = 0;
    const int most = 2 * (n + rows);
    std::vector<double> a(most * n), b(most), allowed(most), unit(n), system(4 * n * n), right(2 * n);
    int count = 0;
    const auto interval = [&](const double* row, double low, double high, double error) {
        const double limits[2] = {high, -low}, signs[2] = {1.0, -1.0};
        for (int side = 0; side < 2; ++side) {
            if (!std::isfinite(limits[side])) continue;
            for (int c = 0; c < n; ++c) a[count * n + c] = signs[side] * row[c];
            b[count] = limits[side];
            allowed[count] = error;
            ++count;
        }
    };
    for (int k = 0; k < n; ++k) {
        for (int c = 0; c < n; ++c) unit[c] = 0.0;
        unit[k] = 1.0;
        interval(unit.data(), lower, upper, feasibility);
    }
    const int bounds = count;
    for (int k = 0; k < rows; ++k) {
        double scale = 0.0;
        for (int c = 0; c < n; ++c) scale = pmax(scale, std::fabs(row_of[k * n + c]));
        if (!(scale > 0.0)) {
            if (0.0 < row_lower[k] - feasibility || 0.0 > row_upper[k] + feasibility) return false;
            continue;
        }
        for (int c = 0; c < n; ++c) unit[c] = row_of[k * n + c] / scale;
        interval(unit.data(), row_lower[k] / scale, row_upper[k] / scale, feasibility / scale);
    }
    double scale = 1.0;
    for (int k = 0; k < n * n; ++k) scale = pmax(scale, std::fabs(hessian[k]));
    for (int k = 0; k < n; ++k) scale = pmax(scale, std::fabs(linear[k]));
    for (int k = 0; k < n; ++k) z[k] = pclamp(z[k], lower, upper);
    const int sweeps = 8 * count > 32 ? 8 * count : 32;
    for (int sweep = 0; sweep < sweeps; ++sweep) {
        double violation = 0.0;
        for (int c = 0; c < count; ++c) {
            double value = -b[c], norm = 0.0;
            for (int k = 0; k < n; ++k) { value = value + a[c * n + k] * z[k]; norm = norm + a[c * n + k] * a[c * n + k]; }
            violation = pmax(violation, value - allowed[c]);
            if (value > allowed[c] && norm > 0.0) for (int k = 0; k < n; ++k) z[k] -= value / norm * a[c * n + k];
        }
        if (violation <= 0.0) break;
    }
    const auto feasible = [&](int first) {
        for (int c = first; c < count; ++c) if (pdot(-b[c], &a[c * n], z, n) > allowed[c]) return false;
        return true;
    };
    if (!feasible(0)) return false;
    std::vector<int> working;
    std::vector<bool> active(count, false);
    const double stop = pmax(tolerance, 128.0 * 2.220446049250313e-16);
    for (iterations = 1; iterations <= limit; ++iterations) {
        const int size = n + (int)working.size();
        for (int k = 0; k < size * size; ++k) system[k] = 0.0;
        for (int k = 0; k < size; ++k) right[k] = 0.0;
        for (int r = 0; r < n; ++r) {
            double gradient = linear[r] / scale;
            for (int c = 0; c < n; ++c) gradient = gradient + hessian[r * n + c] / scale * z[c];
            right[r] = -gradient;
            for (int c = 0; c < n; ++c) system[r * size + c] = hessian[r * n + c] / scale;
            system[r * size + r] += 1e-12;
        }
        for (int k = 0; k < (int)working.size(); ++k)
            for (int c = 0; c < n; ++c) {
                system[c * size + n + k] = a[working[k] * n + c];
                system[(n + k) * size + c] = a[working[k] * n + c];
            }
        if (!predictive_eliminate(size, system.data(), right.data())) return false;
        double norm = 0.0;
        for (int k = 0; k < n; ++k) norm = pmax(norm, std::fabs(right[k]));
        if (norm <= stop) {
            int leaving = -1;
            double least = -stop;
            for (int k = 0; k < (int)working.size(); ++k) if (right[n + k] < least) { least = right[n + k]; leaving = k; }
            if (leaving < 0) {
                for (int k = 0; k < n; ++k) {
                    if (!(z[k] >= lower - feasibility && z[k] <= upper + feasibility)) return false;
                    z[k] = pclamp(z[k], lower, upper);
                }
                return feasible(bounds);
            }
            active[working[leaving]] = false;
            working.erase(working.begin() + leaving);
            continue;
        }
        double alpha = 1.0;
        int blocking = -1;
        for (int c = 0; c < count; ++c) {
            if (active[c]) continue;
            double direction = 0.0, gap = b[c];
            for (int k = 0; k < n; ++k) { direction = direction + a[c * n + k] * right[k]; gap = gap - a[c * n + k] * z[k]; }
            if (direction > stop && gap / direction < alpha) { alpha = pmax(0.0, gap / direction); blocking = c; }
        }
        for (int k = 0; k < n; ++k) z[k] += alpha * right[k];
        if (blocking >= 0) {
            if ((int)working.size() == n) return false;
            active[blocking] = true;
            working.push_back(blocking);
        }
    }
    iterations = limit;
    return false;
}

// places: the stage models (A, B, C, offset each), initial state, references, previous input, Q, R, S, bounds,
// limits, actions; then what is written: the input, objective, iterations, evaluations, success
static void predictive(int x, int u, int y, int horizon, int moves, int actions, double* places) {
    const int stage_size = x * x + x * u + y * x + x;
    const double* initial = places + horizon * stage_size;
    const double* references = initial + x;
    const double* previous = references + horizon * y;
    const double *q = previous + u, *r = q + y * y, *s = r + u * u, *bounds = s + u * u, *limits = bounds + 4;
    const double* given = limits + (actions == 0 ? 3 : 2);
    double* result = (double*)given + actions * u;
    const auto A = [&](int k) { return places + k * stage_size; };
    const auto B = [&](int k) { return places + k * stage_size + x * x; };
    const auto C = [&](int k) { return places + k * stage_size + x * x + x * u; };
    const auto OFFSET = [&](int k) { return places + k * stage_size + x * x + x * u + y * x; };
    double objective = 0.0, iterations = 0.0, evaluations = 0.0;
    bool found = false;
    for (int k = 0; k < u; ++k) result[k] = 0.0;
    if (actions == 0) {
        const int n = moves * u;
        const bool bounded = std::isfinite(bounds[2]) || std::isfinite(bounds[3]);
        const int rows = bounded ? horizon * y : 0;
        std::vector<double> hessian(n * n), linear(n), free(initial, initial + x), response(x * n), next_free(x), next_response(x * n), output_free(y),
            output_response(y * n), error(y), selection(u * n), prior(u * n), step(u * n), step_offset(u), zero(u), row_of(rows * n), row_lower(rows), row_upper(rows), z(n);
        double constant = 0.0;
        for (int k = 0; k < u; ++k) step_offset[k] = -previous[k];
        for (int k = 0; k < horizon; ++k) {
            const int first = (k < moves - 1 ? k : moves - 1) * u;
            const double* reference = references + k * y;
            for (int i = 0; i < x * n; ++i) next_response[i] = 0.0;
            for (int row = 0; row < x; ++row) {
                next_free[row] = OFFSET(k)[row];
                for (int inner = 0; inner < x; ++inner) {
                    const double av = A(k)[row * x + inner];
                    next_free[row] += av * free[inner];
                    for (int c = 0; c < n; ++c) next_response[row * n + c] += av * response[inner * n + c];
                }
                for (int i = 0; i < u; ++i) next_response[row * n + first + i] += B(k)[row * u + i];
            }
            free.swap(next_free);
            response.swap(next_response);
            for (int i = 0; i < y * n; ++i) output_response[i] = 0.0;
            for (int row = 0; row < y; ++row) {
                output_free[row] = 0.0;
                for (int inner = 0; inner < x; ++inner) {
                    const double cv = C(k)[row * x + inner];
                    output_free[row] += cv * free[inner];
                    for (int c = 0; c < n; ++c) output_response[row * n + c] += cv * response[inner * n + c];
                }
                error[row] = output_free[row] - reference[row];
            }
            predictive_cost(n, y, hessian.data(), linear.data(), constant, output_response.data(), error.data(), q);
            for (int i = 0; i < u * n; ++i) selection[i] = 0.0;
            for (int row = 0; row < u; ++row) selection[row * n + first + row] = 1.0;
            predictive_cost(n, u, hessian.data(), linear.data(), constant, selection.data(), zero.data(), r);
            for (int i = 0; i < u * n; ++i) step[i] = selection[i] - prior[i];
            predictive_cost(n, u, hessian.data(), linear.data(), constant, step.data(), step_offset.data(), s);
            prior.swap(selection);
            for (int i = 0; i < u; ++i) step_offset[i] = 0.0;
            if (bounded)
                for (int row = 0; row < y; ++row) {
                    const int at = k * y + row;
                    for (int c = 0; c < n; ++c) row_of[at * n + c] = output_response[row * n + c];
                    row_lower[at] = bounds[2] - output_free[row];
                    row_upper[at] = bounds[3] - output_free[row];
                }
        }
        for (int k = 0; k < n; ++k) z[k] = previous[k % u];
        long long taken = 0;
        found = predictive_qp(n, hessian.data(), linear.data(), bounds[0], bounds[1], rows, row_of.data(), row_lower.data(), row_upper.data(), z.data(),
                              (long long)limits[0], limits[1], limits[2], taken);
        for (int k = 0; k < u; ++k) result[k] = z[k];
        objective = constant;
        for (int row = 0; row < n; ++row) {
            objective += linear[row] * z[row];
            for (int c = 0; c < n; ++c) objective += 0.5 * z[row] * hessian[row * n + c] * z[c];
        }
        iterations = evaluations = (double)taken;
    } else {
        const long long limit = (long long)limits[0];
        const double feasibility = limits[1];
        std::vector<const double*> allowed;
        for (int k = 0; k < actions; ++k) {
            bool admissible = true;
            for (int i = 0; i < u; ++i) admissible = admissible && given[k * u + i] >= bounds[0] && given[k * u + i] <= bounds[1];
            if (admissible) allowed.push_back(given + k * u);
        }
        const long long count = (long long)allowed.size();
        long long plans = 1;
        bool within = count > 0;
        for (int m = 0; m < moves && within; ++m) {
            if (plans > limit / count) { evaluations = (double)limit; within = false; break; }
            plans *= count;
        }
        if (within) {
            evaluations = (double)plans;
            std::vector<double> span(u), states((moves + 1) * x), costs(moves + 1), next(x), error(y), step(u);
            for (int i = 0; i < u; ++i) {
                double low = allowed[0][i], high = allowed[0][i];
                for (const double* action : allowed) { low = pmin(low, action[i]); high = pmax(high, action[i]); }
                span[i] = high > low ? high - low : 1.0;
            }
            double best = INFINITY, nearest = INFINITY;
            std::vector<int> choices(moves, 0);
            std::vector<const double*> priors(moves + 1, previous);
            for (int i = 0; i < x; ++i) states[i] = initial[i];
            int from = 0;
            while (true) {
                int reached = from;
                while (reached < moves) {
                    const double* input = allowed[choices[reached]];
                    double cost = costs[reached];
                    const double* before = priors[reached];
                    double* state = &states[(reached + 1) * x];
                    for (int i = 0; i < x; ++i) state[i] = states[reached * x + i];
                    bool feasible = true;
                    const int last = reached + 1 == moves ? horizon : reached + 1;
                    for (int k = reached; k < last; ++k) {
                        const double* reference = references + k * y;
                        for (int row = 0; row < x; ++row) next[row] = pdot(pdot(OFFSET(k)[row], A(k) + row * x, state, x), B(k) + row * u, input, u);
                        for (int row = 0; row < y; ++row) {
                            const double output = pdot(0.0, C(k) + row * x, next.data(), x);
                            feasible = feasible && output >= bounds[2] - feasibility && output <= bounds[3] + feasibility;
                            error[row] = output - reference[row];
                        }
                        if (!feasible) break;
                        for (int row = 0; row < y; ++row) for (int c = 0; c < y; ++c) cost += error[row] * q[row * y + c] * error[c];
                        for (int i = 0; i < u; ++i) step[i] = input[i] - before[i];
                        for (int row = 0; row < u; ++row)
                            for (int c = 0; c < u; ++c) {
                                cost += input[row] * r[row * u + c] * input[c];
                                cost += step[row] * s[row * u + c] * step[c];
                            }
                        for (int i = 0; i < x; ++i) state[i] = next[i];
                        before = input;
                    }
                    if (!feasible) break;
                    costs[reached + 1] = cost;
                    priors[reached + 1] = before;
                    ++reached;
                }
                const double cost = costs[moves];
                if (reached == moves && std::isfinite(cost)) {
                    const double* first = allowed[choices[0]];
                    double distance = 0.0;
                    for (int i = 0; i < u; ++i) distance = distance + std::fabs(first[i] - previous[i]) / span[i];
                    const double tie = 32.0 * 2.220446049250313e-16 * pmax(pmax(1.0, std::fabs(cost)), std::fabs(best));
                    const bool better = !found || cost < best - tie;
                    const bool tied = found && std::fabs(cost - best) <= tie;
                    if (better || (tied && distance < nearest)) {
                        for (int i = 0; i < u; ++i) result[i] = first[i];
                        found = true;
                        best = cost;
                        nearest = distance;
                    }
                }
                int change = (reached < moves - 1 ? reached : moves - 1);
                while (change >= 0 && !(choices[change] + 1 < count)) --change;
                if (change < 0) break;
                ++choices[change];
                for (int m = change + 1; m < moves; ++m) choices[m] = 0;
                from = change;
            }
            objective = best;
        }
    }
    if (!found) for (int k = 0; k < u; ++k) result[k] = 0.0;
    result[u] = found ? objective : 0.0;
    result[u + 1] = iterations;
    result[u + 2] = evaluations;
    result[u + 3] = found ? 1.0 : 0.0;
}

"#;

/// What every printed file starts with: what the statements of the functions call.
const HEAD: &str = r#"// A simulation model printed by the kernel as C++17. Compiled with -DPESK_MATH and linked with the
// kernel's math library its tables are the kernel's to the bit. Run with a directory to write them to.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <vector>

// A product and a sum stay two roundings (the compilers that have a word for it are told here).
#pragma STDC FP_CONTRACT OFF
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC optimize("fp-contract=off")
#endif

typedef double Fn(double* slots, double* y, double* out, double t);

// Two numbers side by side, for the instructions that compute two alike at once: the machine's
// two-lane vector where the compiler has such a type, else a pair with the same operators.
#if defined(__GNUC__)
typedef double V __attribute__((vector_size(16)));
#else
struct V {
    double lane[2];
    double& operator[](int k) { return lane[k]; }
    double operator[](int k) const { return lane[k]; }
};
static inline V operator+(V a, V b) { return V{a[0] + b[0], a[1] + b[1]}; }
static inline V operator-(V a, V b) { return V{a[0] - b[0], a[1] - b[1]}; }
static inline V operator*(V a, V b) { return V{a[0] * b[0], a[1] * b[1]}; }
static inline V operator/(V a, V b) { return V{a[0] / b[0], a[1] / b[1]}; }
static inline V operator-(V a) { return V{-a[0], -a[1]}; }
#endif

// The host's own functions (CALL): a program printed from a model that calls one is linked with them.
extern "C" void pesk_external(unsigned index, double t, double* places, unsigned count);

[[noreturn]] static void stop(const char* function, const char* what) {
    std::fprintf(stderr, "%s: %s\n", function, what);
    std::exit(1);
}

// The whole part of a number as an index: toward zero, a NaN is 0, beyond the integers the nearest.
static inline long long whole(double x) {
    return x != x ? 0 : x >= 9223372036854775808.0 ? INT64_MAX : x < -9223372036854775808.0 ? INT64_MIN : (long long)x;
}

// Which of `length` elements a register names; outside them the model is stopped.
static inline long long element(double x, long long length, const char* function) {
    const long long index = whole(x);
    if (index < 0 || index >= length) {
        std::fprintf(stderr, "%s: the model stopped: index %lld outside %lld\n", function, index, length);
        std::exit(1);
    }
    return index;
}

"#;

/// What every printed file ends with: the run. It is `sim::initial` and `sim::advance` to the
/// end for a model without a stiffness engine; a change there is a change here (a test holds the
/// two to the same calls of model functions in the same order).
const RUN: &str = r#"
// The smaller of two times; of a time and one that is not a number, the time.
static inline double least(double a, double b) { return b < a || a != a ? b : a; }

// The run's memory, each a fixed array of its own: none overlaps another, and the compiler knows.
#define ROOM(count) [(count) > 0 ? (count) : 1]
static double slots ROOM(N_SLOT), y ROOM(N_STATE), x ROOM(N_STATE), k0 ROOM(N_STATE), k1 ROOM(N_STATE), k2 ROOM(N_STATE), k3 ROOM(N_STATE);
static double row ROOM(WIDTH), next ROOM(UNITS), handled ROOM(UNITS), none[1];
static bool due ROOM(UNITS);
// the watched devices: the state where a step starts and ends, the derivative at its end, a state on the cubic
// between, the state just before an instant; per device its margin where the step starts and now, its scheduled time
static double y_start ROOM(N_STATE), y_end ROOM(N_STATE), f1 ROOM(N_STATE), xw ROOM(N_STATE), left ROOM(N_STATE);
static double m0 ROOM(DEVICES), m ROOM(DEVICES), scheduled ROOM(DEVICES);
static bool pending ROOM(DEVICES), crossing ROOM(DEVICES);
// the stages of an adaptive step
static double d1 ROOM(N_STATE), d2 ROOM(N_STATE), d3 ROOM(N_STATE), d4 ROOM(N_STATE), d5 ROOM(N_STATE), d6 ROOM(N_STATE), d7 ROOM(N_STATE), dx ROOM(N_STATE), dy ROOM(N_STATE);
static std::vector<double> tables ROOM(RECORDS);

int main(int argc, char** argv) {
    double t = 0.0;
    unsigned long long n_rhs = 0;
    const std::clock_t started = std::clock();
    const auto call = [&](Fn* f) { return f(slots, y, none, t); };
    const auto reconcile = [&] { if (RECONCILE) call(RECONCILE); };
    // what a model sums over time is brought up to the present before an event changes anything
    const auto accumulate = [&] { if (ACCUMULATE) call(ACCUMULATE); };
    const auto events = [&] {
        if (NEXT_ALL) NEXT_ALL(slots, y, next, t);
        else for (int k = 0; k < UNITS; ++k) next[k] = call(NEXT[k]);
    };
    const auto snapshot = [&] {
        call(SYNC);
        for (int r = 0; r < RECORDS; ++r) {
            RECORD[r].row(slots, y, row, t);
            tables[r].insert(tables[r].end(), row, row + RECORD[r].width);
        }
    };
    // one Runge-Kutta step: element by element the operations of the kernel's, in their order
    const auto step = [&](double h) {
        EVALUATE(slots, y, k0, t);
        for (int i = 0; i < N_STATE; ++i) x[i] = y[i] + h * (0.5 * k0[i]);
        EVALUATE(slots, x, k1, t + 0.5 * h);
        for (int i = 0; i < N_STATE; ++i) x[i] = y[i] + h * (0.5 * k1[i]);
        EVALUATE(slots, x, k2, t + 0.5 * h);
        for (int i = 0; i < N_STATE; ++i) x[i] = y[i] + h * k2[i];
        EVALUATE(slots, x, k3, t + h);
        const double sixth = h / 6.0;
        for (int i = 0; i < N_STATE; ++i) y[i] += sixth * (k0[i] + 2.0 * k1[i] + 2.0 * k2[i] + k3[i]);
        t += h;
        n_rhs += 4;
    };
    // the run's adaptive step and the error ratio of its last accepted one
    double h_carried = FIRST_STEP, error_carried = FIRST_ERROR;
    // std::min and std::max as C++ has them
    const auto mn = [](double a, double b) { return b < a ? b : a; };
    const auto mx = [](double a, double b) { return a < b ? b : a; };
    const auto adaptive = [&](double target) {
        const double span = target - t;
        double h = std::isfinite(h_carried) ? h_carried : span;
        h = mn(h, mn(span, MAX_STEP));
        double *k1 = d1, *k7 = d7;
        EVALUATE(slots, y, k1, t);
        n_rhs += 1;
        const double end_epsilon = 1e-15 * mx(1.0, std::fabs(target));
        while (t < target - end_epsilon) {
            if (t + h > target) h = target - t;
            for (int i = 0; i < N_STATE; ++i) dx[i] = y[i] + h * (0.2 * k1[i]);
            EVALUATE(slots, dx, d2, t + h * 0.2);
            for (int i = 0; i < N_STATE; ++i) dx[i] = y[i] + h * (0.075 * k1[i] + 0.225 * d2[i]);
            EVALUATE(slots, dx, d3, t + h * 0.3);
            for (int i = 0; i < N_STATE; ++i) dx[i] = y[i] + h * (0.9777777777777777 * k1[i] + -3.7333333333333334 * d2[i] + 3.5555555555555554 * d3[i]);
            EVALUATE(slots, dx, d4, t + h * 0.8);
            for (int i = 0; i < N_STATE; ++i) dx[i] = y[i] + h * (2.9525986892242035 * k1[i] + -11.595793324188385 * d2[i] + 9.822892851699436 * d3[i] + -0.2908093278463649 * d4[i]);
            EVALUATE(slots, dx, d5, t + h * 0.8888888888888888);
            for (int i = 0; i < N_STATE; ++i) dx[i] = y[i] + h * (2.8462752525252526 * k1[i] + -10.757575757575758 * d2[i] + 8.906422717743473 * d3[i] + 0.2784090909090909 * d4[i] + -0.2735313036020583 * d5[i]);
            EVALUATE(slots, dx, d6, t + h * 1.0);
            for (int i = 0; i < N_STATE; ++i) dy[i] = y[i] + h * (0.09114583333333333 * k1[i] + 0.44923629829290207 * d3[i] + 0.6510416666666666 * d4[i] + -0.322376179245283 * d5[i] + 0.13095238095238096 * d6[i]);
            EVALUATE(slots, dy, k7, t + h);
            n_rhs += 6;
            double error = 0.0;
            for (int i = 0; i < N_STATE; ++i) {
                const double estimate = std::fabs(h * (0.0012326388888888888 * k1[i] + -0.0042527702905061394 * d3[i] + 0.03697916666666667 * d4[i] + -0.05086379716981132 * d5[i] + 0.0419047619047619 * d6[i] + -0.025 * k7[i]));
                error = mx(error, estimate / (ATOL + RTOL * mx(std::fabs(y[i]), std::fabs(dy[i]))));
            }
            if (error <= 1.0 || h <= 1e-15) {
                t += h;
                for (int i = 0; i < N_STATE; ++i) y[i] = dy[i];
                double* swapped = k1; k1 = k7; k7 = swapped;
                double factor = error == 0.0 ? 5.0 : SAFETY * math::pow(error, -0.14) * math::pow(error_carried, 0.08);
                factor = factor < 0.2 ? 0.2 : 5.0 < factor ? 5.0 : factor;
                error_carried = mx(error, 1e-4);
                h = mn(h * factor, MAX_STEP);
            } else {
                h *= mx(0.1, SAFETY * math::pow(error, -0.25));
            }
        }
        h_carried = h;
    };
    // the instants closer than this to `at` are one; how many instants in a row did not move time
    const auto resolution = [&](double at) { return RESOLUTION * std::fmax(std::fabs(at), 1.0); };
    int stalled = 0;
    const auto look = [&] {
        WATCH(slots, y, m, t);
        if (SCHEDULED) SCHEDULED(slots, y, scheduled, t);
    };
    // the devices brought to a pattern that holds now (`sim::settle`)
    const auto settle = [&](bool given) {
        for (int pass = 0; pass < PASSES; ++pass) {
            look();
            const double now = t + resolution(t);
            bool any = false;
            for (int d = 0; d < DEVICES; ++d) { pending[d] = m[d] < 0.0 || scheduled[d] <= now; any = any || pending[d]; }
            if (!any) {
                for (int d = 0; d < DEVICES; ++d) m0[d] = m[d];
                return;
            }
            for (int d = 0; d < DEVICES; ++d) {
                if (!pending[d]) continue;
                look();
                if (scheduled[d] <= now || m[d] < 0.0) {
                    if (!given) for (int i = 0; i < N_STATE; ++i) left[i] = y[i];
                    CHANGE[d](slots, y, left, t);
                }
            }
            given = false;
        }
        std::fprintf(stderr, "the model stopped: its devices cannot settle without time advancing (at %.17g)\n", t);
        std::exit(1);
    };
    // Runge-Kutta steps with a look at the devices after each, an instant found inside one (`sim::watched`)
    const auto watched = [&](double target) {
        settle(false);
        while (t < target - resolution(target)) {
            double soonest = INFINITY;
            for (int d = 0; d < DEVICES; ++d) if (scheduled[d] < soonest) soonest = scheduled[d];
            const double end = std::fmin(target, soonest);
            long long count = whole(std::ceil((end - t) / DT - 1e-9));
            if (count < 1) count = 1;
            const double h = (end - t) / (double)count;
            bool found = false;
            double t0 = t, hh = h;
            for (long long k = 0; k < count; ++k) {
                const double start = t;
                for (int i = 0; i < N_STATE; ++i) y_start[i] = y[i];
                step(h);
                if (k + 1 == count) t = end;
                look();
                bool all = true;
                for (int d = 0; d < DEVICES; ++d) all = all && m[d] >= 0.0;
                if (all) {
                    for (int d = 0; d < DEVICES; ++d) m0[d] = m[d];
                    stalled = 0;
                    continue;
                }
                found = true;
                t0 = start;
                hh = t - start;
                break;
            }
            if (!found) {
                if (end < target) settle(false);
                continue;
            }
            for (int i = 0; i < N_STATE; ++i) y_end[i] = y[i];
            EVALUATE(slots, y_end, f1, t);
            n_rhs += 1;
            // the cubic through the step's ends and the derivatives there
            const auto at = [&](double theta) {
                const double a = 1.0 - theta, b = theta;
                const double h00 = (1.0 + 2.0 * b) * a * a, h10 = b * a * a, h01 = b * b * (3.0 - 2.0 * b), h11 = -b * b * a;
                for (int i = 0; i < N_STATE; ++i) xw[i] = h00 * y_start[i] + h10 * hh * k0[i] + h01 * y_end[i] + h11 * hh * f1[i];
            };
            for (int d = 0; d < DEVICES; ++d) crossing[d] = m[d] < 0.0;
            const auto least = [&](const double* v) { double l = INFINITY; for (int d = 0; d < DEVICES; ++d) if (crossing[d] && v[d] < l) l = v[d]; return l; };
            const double past = least(m);
            double lo = 0.0, hi = 1.0, low = least(m0), high = past;
            int kept = 0;
            while ((hi - lo) * hh > resolution(t0)) {
                double theta = (lo * high - hi * low) / (high - low);
                if (!(theta > lo && theta < hi)) theta = 0.5 * (lo + hi);
                if (!(theta > lo && theta < hi)) break;
                at(theta);
                WATCH(slots, xw, m, t0 + theta * hh);
                const double value = least(m);
                if (value < 0.0) { hi = theta; high = value; if (kept == -1) low *= 0.5; kept = -1; }
                else { lo = theta; low = value; if (kept == 1) high *= 0.5; kept = 1; }
            }
            at(lo);
            for (int i = 0; i < N_STATE; ++i) left[i] = xw[i];
            double theta = hi;
            high = past;
            kept = 0;
            for (;;) {
                for (int i = 0; i < N_STATE; ++i) y[i] = y_start[i];
                t = t0;
                step(theta * hh);
                t = t0 + theta * hh;
                look();
                const double value = least(m);
                if (value < 0.0) break;
                for (int i = 0; i < N_STATE; ++i) left[i] = y[i];
                const double a = theta;
                low = value;
                if (kept == 1) high *= 0.5;
                kept = 1;
                if ((1.0 - a) * hh <= resolution(t0)) {
                    for (int i = 0; i < N_STATE; ++i) y[i] = y_end[i];
                    t = t0 + hh;
                    break;
                }
                theta = (a * high - low) / (high - low);
                if (!(theta > a && theta < 1.0)) theta = 0.5 * (a + 1.0);
                if (!(theta > a && theta < 1.0)) theta = 1.0;
            }
            stalled = t - t0 <= resolution(t0) ? stalled + 1 : 0;
            if (stalled >= PASSES) {
                std::fprintf(stderr, "the model stopped: its devices change again and again without time advancing (at %.17g)\n", t);
                std::exit(1);
            }
            settle(soonest > t + resolution(t));
        }
    };
    const auto integrate = [&](double target) {
        const double span = target - t;
        if (span <= 0.0) return;
        if (ADAPTIVE) { adaptive(target); t = target; return; }
        if (WATCH) { watched(target); t = target; return; }
        long long count = whole(std::ceil(span / DT - 1e-9));
        if (count < 1) count = 1;
        const double h = span / (double)count;
        for (long long done = 0; done < count; ++done) step(h);
        t = target;
    };

    for (int k = 0; k < UNITS; ++k) handled[k] = NAN;
    // (a device that is not scheduled has no time)
    for (int d = 0; d < DEVICES; ++d) scheduled[d] = INFINITY;
    // the open parameters' values, before the model is made
    place(slots);
    INIT(slots, y, none, 0.0);
    if (WATCH) {
        settle(false);
        if (START) START(slots, y, none, 0.0);
        settle(false);
    }
    long long output_index = whole(std::ceil(t / PERIOD - 1e-9));
    if (output_index < 0) output_index = 0;
    double next_output = (double)output_index * PERIOD;
    size_t action = 0;
    // with a unit that goes with every boundary, a boundary can be its tick alone and no event of the circuit
    bool ticks = false;
    for (int k = 0; k < UNITS; ++k) ticks = ticks || EVERY[k];
    // (a run whose end is before its start has no rows)
    while (!(END < t)) {
        events();
        double circuit = INFINITY;
        for (int k = 0; k < UNITS; ++k) circuit = least(circuit, next[k]);
        if (circuit < t - EPS) {
            std::fprintf(stderr, "the model stopped: an event is due at %.17g, before the present time %.17g\n", circuit, t);
            return 1;
        }
        if (action < (size_t)ACTIONS) circuit = least(circuit, ACTION_TIME[action]);
        const double boundary = least(least(END, next_output), circuit);
        if (boundary > t + EPS) integrate(boundary); else t = boundary;
        call(SYNC);
        if (circuit <= t + EPS) {
            bool of_circuit = !ticks || (action < (size_t)ACTIONS && ACTION_TIME[action] <= t + EPS);
            for (int k = 0; k < UNITS; ++k) of_circuit = of_circuit || (!EVERY[k] && next[k] <= t + EPS);
            if (of_circuit) accumulate();
            bool applied = false;
            for (; action < (size_t)ACTIONS && ACTION_TIME[action] <= t + EPS; ++action) { call(ACTION[action]); applied = true; }
            if (applied) { reconcile(); call(SYNC); }
            if (WATCH) settle(false);
            events();
            for (int k = 0; k < UNITS; ++k) {
                const bool own = next[k] <= t + EPS;
                if (own && handled[k] == t) {
                    std::fprintf(stderr, "the model stopped: %s has an event at %.17g again after handling it\n", UNIT[k], t);
                    return 1;
                }
                if (own) handled[k] = t;
                // an action concerns every unit
                due[k] = applied || own || EVERY[k];
            }
            bool trip = false;
            for (int k = 0; k < UNITS; ++k) if (due[k]) trip = (call(PROTECT[k]) != 0.0) || trip;
            if (trip) { reconcile(); accumulate(); }
            if (STOP_ON_TRIP && trip) { snapshot(); break; }
            if (trip) call(SYNC);
            for (int k = 0; k < UNITS; ++k) if (due[k] && call(SENSE[k]) != 0.0) call(SYNC);
            for (int k = 0; k < UNITS; ++k) if (due[k]) trip = (call(ACTUATE[k]) != 0.0) || trip;
            reconcile();
            if (trip) accumulate();
            if (WATCH) settle(false);
            if (STOP_ON_TRIP && trip) { snapshot(); break; }
            if (RESEED && (of_circuit || trip)) call(RESEED);
        }
        if (t >= END - EPS) { snapshot(); break; }
        if (std::fabs(next_output - t) < EPS) {
            snapshot();
            output_index += 1;
            next_output = (double)output_index * PERIOD;
        }
    }
    const double cpu_ms = 1e3 * (double)(std::clock() - started) / CLOCKS_PER_SEC;

    // every table as its values' eight bytes, lowest first, and its column names beside it
    for (int r = 0; argc > 1 && r < RECORDS; ++r) {
        const std::string path = std::string(argv[1]) + "/" + RECORD[r].name;
        std::vector<unsigned char> bytes(8 * tables[r].size());
        for (size_t v = 0; v < tables[r].size(); ++v) {
            std::uint64_t bits;
            std::memcpy(&bits, &tables[r][v], 8);
            for (int b = 0; b < 8; ++b) bytes[8 * v + b] = (unsigned char)(bits >> (8 * b));
        }
        std::FILE* values = std::fopen((path + ".f64").c_str(), "wb");
        std::FILE* columns = std::fopen((path + ".columns.json").c_str(), "wb");
        if (!values || !columns || std::fwrite(bytes.data(), 1, bytes.size(), values) != bytes.size() || std::fputs(RECORD[r].columns, columns) < 0
            || std::fclose(values) != 0 || std::fclose(columns) != 0) {
            std::fprintf(stderr, "cannot write %s\n", path.c_str());
            return 1;
        }
    }
    std::printf("{\"n_rhs\": %llu, \"rows\": [", n_rhs);
    for (int r = 0; r < RECORDS; ++r) std::printf("%s%zu", r ? ", " : "", tables[r].size() / (RECORD[r].width > 0 ? RECORD[r].width : 1));
    std::printf("], \"cpu_ms\": %.3f}\n", cpu_ms);
    return 0;
}
"#;

#[cfg(test)]
mod tests {
    //! What can be held without a C++ compiler: every instruction has a statement, a number is
    //! written so that it reads back as itself, and the printed run calls what `sim` calls. That
    //! the statements compute what the interpreter does is checked by compiling them: a printed
    //! model's tables against the kernel's, byte for byte.
    use super::*;

    fn written(op: i64, operands: [i32; 5]) -> String {
        let function = Function { name: "f".to_string(), params: Vec::new(), nf: 8, nb: 8, nv: 8, ret_kind: 0, ret: 0, code: Vec::new(), made: false };
        let mut out = String::new();
        let model = crate::model::Model::parse(r#"{"n_state": 1, "n_slot": 4, "pool": ["0"], "externals": [{"name": "h"}, {"name": "h"}],
            "functions": [{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}],
            "entry": {"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": []},
            "run": {"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [], "stop_on_trip": false},
            "records": [], "slot_names": []}"#).unwrap();
        statement(&model, &function, &Ins::new(op, operands), &mut out);
        out
    }

    /// Every instruction a model can hold is written as a statement that ends where it should;
    /// an instruction added to the table without a form here stops this test.
    #[test]
    fn every_instruction_of_a_model_has_a_statement() {
        // (EXIT is made by the kernel for compiled code, CALLF and NETWORK when the model is loaded: never here)
        for op in (0..NAMES.len() as i64).filter(|&op| op != EXIT && op != CALLF && op != NETWORK) {
            let text = written(op, [1, 2, 1, 2, 1]);
            assert_eq!(text.is_empty(), op == NOP, "{}", NAMES[op as usize]);
            assert!(text.is_empty() || text.ends_with(";\n") || text.ends_with("{\n") || text.ends_with("}\n"), "{}: {text}", NAMES[op as usize]);
        }
        // a vector instruction is the scalar one on both lanes: at once where C++ has the operator, else lane by lane
        assert_eq!(written(VSUB, [3, 1, 2, 0, 0]), "v3 = v1 - v2;\n");
        assert_eq!(written(VMIN, [3, 1, 2, 0, 0]), "v3 = V{v2[0] < v1[0] ? v2[0] : v1[0], v2[1] < v1[1] ? v2[1] : v1[1]};\n");
        assert_eq!(written(VSQRT, [3, 1, 0, 0, 0]), "v3 = V{std::sqrt(v1[0]), std::sqrt(v1[1])};\n");
        assert_eq!(written(VSELECT, [3, 0, 1, 2, 0]), "v3 = b0 ? v1 : v2;\n");
        assert_eq!(written(ATAN2, [3, 1, 2, 0, 0]), "f3 = math::atan2(f1, f2);\n");
        assert_eq!(written(STOREX, [0, 4, 3, 1, 2]), "slots[4 + element(f1, 3, \"f\")] = f2;\n");
    }

    #[test]
    #[should_panic(expected = "not an instruction of a model")]
    fn an_exit_is_refused() { written(EXIT, [0; 5]); }

    #[test]
    #[should_panic(expected = "only shared code names")]
    fn a_space_beyond_the_three_is_refused() { written(LOAD, [1, 3, 0, 0, 0]); }

    /// A finite number is written with the digits that read back as the same bits.
    #[test]
    fn a_number_reads_back_as_itself() {
        for value in [0.0, -0.0, 1.0, -2.5, 0.1, 1e300, -1e300, 5e-324, f64::MAX, f64::MIN_POSITIVE, 2.5e-5, 1.0 / 3.0, 6.02214076e23] {
            assert_eq!(number(value).parse::<f64>().unwrap().to_bits(), value.to_bits(), "{value:?} as {}", number(value));
        }
        assert_eq!((number(f64::INFINITY), number(f64::NEG_INFINITY), number(f64::NAN)), ("INFINITY".to_string(), "-INFINITY".to_string(), "NAN".to_string()));
        assert_eq!(quoted("a \"b\"\\\n"), "\"a \\042b\\042\\134\\012\"");
    }

    /// What `text` calls, in its order: each of `marks` with what follows it up to a comma or a bracket's end.
    fn calls(text: &str, marks: &[&str]) -> Vec<String> {
        let mut found: Vec<(usize, String)> = Vec::new();
        for mark in marks {
            for (at, _) in text.match_indices(mark) {
                let rest = &text[at + mark.len()..];
                found.push((at, format!("{mark}{}", &rest[..rest.find([',', ')']).unwrap_or(0)])));
            }
        }
        found.sort();
        found.into_iter().map(|(_, call)| call).collect()
    }

    /// The printed run is `sim.rs` written a second time, so it is held to it: every call of a
    /// model function at the start, in a step, in a snapshot and in the loop of
    /// `sim::advance_with` has its statement in the printed run, in the same order, and the
    /// printed run has no other. A call added there stops this test until it is printed here.
    #[test]
    fn the_printed_run_calls_what_the_loop_calls() {
        let source = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src").join("sim.rs")).unwrap();
        // a function of sim.rs, without the lines that define its macros (their calls are counted where the macros are used)
        let of = |name: &str| -> String {
            let from = source.find(name).unwrap_or_else(|| panic!("sim.rs has `{name}`"));
            let body = &source[from..from + source[from..].find("\n}\n").unwrap()];
            body.lines().filter(|line| !line.contains("macro_rules!") && !line.contains("let value = exec.call(")).collect::<Vec<_>>().join("\n")
        };
        let kernel = ["pub fn initial<", "fn step<E: Exec, C: Carry>(model", "fn snapshot<", "pub fn advance_with<"].map(of).join("\n");
        // how a call of the kernel's begins, and the printed run's statement for it
        let same = [
            ("exec.call(model, model.entry.init", "INIT(slots"), ("rhs!(", "EVALUATE(slots"),
            ("exec.call(model, model.entry.sync", "call(SYNC"), ("exec.call(model, record.fid", "RECORD[r].row(slots"),
            // (every unit's next event time: by one function or by each unit's, `events` in the printed run)
            ("exec.call(model, all", "events("), ("call!(unit.next", "events("),
            ("integrate(model", "integrate(boundary"), ("call!(entry.sync", "call(SYNC"), ("call!(entry.actions[s.action_index]", "call(ACTION[action]"),
            ("reconcile!(", "reconcile("), ("call!(unit.protect", "call(PROTECT[k]"), ("call!(unit.sense", "call(SENSE[k]"),
            ("call!(unit.actuate", "call(ACTUATE[k]"), ("snapshot(model", "snapshot("),
            ("accumulate!(", "accumulate("), ("call!(reseed", "call(RESEED"),
            ("settle(model", "settle(false"), ("exec.call(model, start", "START(slots"),
        ];
        let mut expected: Vec<&str> = Vec::new();
        for call in calls(&kernel, &["exec.call(model, ", "call!(", "rhs!(", "reconcile!(", "accumulate!(", "snapshot(model", "integrate(model", "settle(model"]) {
            let printed = same.iter().find(|(kernel, _)| call.starts_with(kernel)).unwrap_or_else(|| panic!("sim.rs calls `{call}`, which the printed run does not")).1;
            if !(printed == "events(" && expected.last() == Some(&printed)) { expected.push(printed); }
        }
        // the printed run in the order of the kernel's functions: the start, a step, a snapshot, the loop
        let part = |from: &str, to: &str| &RUN[RUN.find(from).unwrap()..RUN.find(to).unwrap()];
        let printed = [part("    INIT(", "    long long output_index"), part("const auto step", "    // the run's adaptive step"), part("const auto snapshot", "    // one Runge-Kutta step"),
                       part("    while (!(END < t))", "    const double cpu_ms")].join("\n");
        let marks = ["INIT(", "EVALUATE(", "RECORD[r].row(", "call(", "events(", "reconcile(", "accumulate(", "snapshot(", "integrate(", "settle(", "START("];
        assert_eq!(calls(&printed, &marks), expected);
        // what an interval is made of with an adaptive step or with watched devices: the functions each calls, in order
        // (the stiffness engine, which a printed run has not, aside)
        let named = |text: &str, marks: &[(&str, &str)]| -> Vec<String> {
            let found = calls(text, &marks.iter().map(|(mark, _)| *mark).collect::<Vec<_>>());
            found.iter().filter(|call| !call.contains("engine")).map(|call| marks.iter().find(|(mark, _)| call.starts_with(mark)).unwrap().1.to_string()).collect()
        };
        for (kernel, from, to) in [("fn integrate<", "const auto integrate", "    for (int k = 0; k < UNITS; ++k) handled"), ("fn look<", "const auto look", "    // the devices brought"),
                                   ("fn settle<", "const auto settle", "    // Runge-Kutta steps with"), ("fn watched<", "const auto watched", "    const auto integrate"),
                                   ("fn adaptive<", "const auto adaptive", "    // the instants closer")] {
            let kernel = of(kernel);
            let kernel_marks = [("adaptive(model", "adaptive"), ("watched(model", "watched"), ("settle(model", "settle"), ("look(model", "look"), ("step(model", "step"),
                                ("exec.call(model, events.watch", "WATCH"), ("exec.call(model, scheduled", "SCHEDULED"), ("exec.call(model, events.change", "CHANGE"),
                                ("exec.call(model, model.entry.evaluate", "EVALUATE"), ("rhs!(", "EVALUATE"), ("engine.integrate(model", "engine")];
            let printed_marks = [("adaptive(", "adaptive"), ("watched(", "watched"), ("settle(", "settle"), ("look()", "look"), ("step(", "step"), ("WATCH(", "WATCH"),
                                 ("SCHEDULED(", "SCHEDULED"), ("CHANGE[d](", "CHANGE"), ("EVALUATE(", "EVALUATE")];
            let printed = &RUN[RUN.find(from).unwrap() + from.len()..RUN.find(to).unwrap()];
            assert_eq!(named(printed, &printed_marks), named(&kernel, &kernel_marks), "{from}");
        }
    }
}
