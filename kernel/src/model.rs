//! Model data: what the front end hands the kernel.

use crate::ops;
use serde::{Deserialize, Serialize};

/// The mark of this kernel build (a hash of its sources). A prepared model is only used by the
/// kernel build that prepared it.
pub const BUILD: &str = env!("PESK_BUILD");

#[derive(Deserialize)]
pub struct RawFunction {
    pub name: String,
    pub params: String,
    pub nf: usize,
    pub nb: usize,
    /// two-lane vector registers; only a prepared model has any
    #[serde(default)]
    pub nv: usize,
    pub ret: (String, usize),
    #[serde(default)]
    pub code: Vec<i64>,
    /// in the binary format: how many integers of code follow the header for this function
    #[serde(default)]
    pub code_len: usize,
    /// In a prepared copy kept beside the file it was made from: the part of that file (see
    /// `RawModel::source`) that is this function's code, when preparing left it as it was. The
    /// copy then does not hold that code a second time.
    #[serde(default)]
    pub from: Option<usize>,
    /// The optimizer's passes have been run on it (see `Function::made`).
    #[serde(default)]
    pub made: bool,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Unit {
    pub name: String,
    pub next: usize,
    pub protect: usize,
    pub sense: usize,
    pub actuate: usize,
    /// The unit runs at every pass that handles an event, whoever's it is; its own times (a
    /// clock's ticks) are boundaries of the loop but no events of the circuit: what is summed
    /// over time is not brought up to them (see `Entry::accumulate`).
    #[serde(default)]
    pub every: bool,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Entry {
    pub init: usize,
    pub evaluate: usize,
    pub sync: usize,
    pub reconcile: i64,
    pub units: Vec<Unit>,
    pub actions: Vec<usize>,
    /// For what a model sums over time between its events (a measurement's window): `accumulate`
    /// brings the sums up to the present, and is called at an event before anything changes and
    /// again before what a trip changes; `reseed` is called when the event has been handled, for
    /// the sums to go on from the values it left.
    #[serde(default)]
    pub accumulate: Option<usize>,
    #[serde(default)]
    pub reseed: Option<usize>,
    /// One function writing every unit's next event time to the output, when the optimizer made it.
    #[serde(default)]
    pub next_all: Option<usize>,
    /// `evaluate` as it was before pairing, kept for analyses that work on scalar instructions
    /// (differentiation, stiffness detection). Never run by the stepping loop.
    #[serde(default)]
    pub scalar: Option<usize>,
    /// Functions kept for reference that the stepping loop never runs; executors need not compile
    /// them. Made after loading, never part of a file.
    #[serde(skip)]
    pub idle: Vec<usize>,
    /// The passes of `opt` were left to whatever compiles the functions, which runs them on what
    /// it compiles (`opt::ready`); with true, pairing into vector instructions as well.
    #[serde(default)]
    pub late: Option<bool>,
    /// The stiffness engine's derivation, when it is kept with the model (`Stiff`).
    #[serde(default)]
    pub stiff: Option<Stiff>,
    /// Devices that change their pattern at instants the state decides (see `Events`).
    #[serde(default)]
    pub events: Option<Events>,
    /// What follows from the open parameters (`Model::parameters`): writes the slots derived from
    /// them and stops where they do not go together. Run by `fold::settle`, never by the loop.
    #[serde(default)]
    pub derive: Option<usize>,
    /// The slots `derive` writes that follow from the parameters (and from what `init` makes
    /// before it makes them): none of them is a parameter, or anything else of the model.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived: Vec<usize>,
    /// A cap on the step that the model asks for (its first output), which the kernel, whose steps
    /// have one length, must be shown never to be below the step (`fold::settle`). Never run.
    #[serde(default)]
    pub limit: Option<usize>,
}

/// A model's devices that change their pattern at an instant the state decides (a diode whose
/// current reaches zero) or at one they schedule themselves (see `sim`: `settle`, `watched`).
#[derive(Deserialize, Serialize, Clone)]
pub struct Events {
    /// syncs, then writes per device how far it is from changing, admissible at zero and above
    pub watch: usize,
    /// per device: changes its pattern at the present time; reads from its output the state just
    /// before the instant (n_state values)
    pub change: Vec<usize>,
    /// writes per device the time it next changes by its own schedule (infinity: none)
    #[serde(default)]
    pub scheduled: Option<usize>,
    /// what the model does at its start once its devices have settled
    #[serde(default)]
    pub start: Option<usize>,
    /// how many passes settling may take before the model is stopped
    pub passes: usize,
    /// the model's resolution of time: instants closer than this times max(1, |t|) are one
    pub resolution: f64,
}

/// What the stiffness engine derived from the derivative (`expo::attach`), kept with a prepared
/// copy so that a run that finds the copy need not derive it again. It follows from the
/// derivative's instructions as the optimizer leaves them, the constants they name and the
/// numbers of states and slots: all of that is the source file's and this kernel build's, which a
/// copy is held against before it is used.
#[derive(Deserialize, Serialize, Clone)]
pub struct Stiff {
    /// the function that writes the Jacobian's values (after the derivatives' places), which is
    /// in the model as the derivation left it
    pub jacobian: usize,
    /// where each row's values start, and each value's column
    pub row_start: Vec<usize>,
    pub col: Vec<usize>,
    /// the slots the Jacobian reads and, per bit of their numbering, the values that can depend on them
    pub watch: Vec<usize>,
    pub by_bit: Option<Vec<Vec<u32>>>,
    /// a value depends on the state or the time
    pub always: bool,
    /// the functions the derivation left behind that nothing runs
    pub idle: Vec<usize>,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Run {
    pub end: f64,
    pub output_period: f64,
    pub dt: f64,
    pub time_eps: f64,
    pub action_times: Vec<f64>,
    pub stop_on_trip: bool,
    /// A step chosen by an error estimate instead of `dt` (see `sim::adaptive`).
    #[serde(default)]
    pub adaptive: Option<Adaptive>,
}

/// A parameter the model leaves open: the value it runs with is data, set by name
/// (`Model::with_values`) without making the model again. It is in a slot before `init` runs
/// (`place`), and what follows from it is the model's `derive`.
#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Parameter {
    pub name: String,
    pub slot: usize,
    /// (as text, which also holds an infinite one)
    #[serde(with = "text")]
    pub value: f64,
    /// The slot of the mark that a value was given for it, where its first value follows from
    /// others' (the model then derives it from them unless the mark is set), and whether it is.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub given: Option<usize>,
    /// The setting of the run it is, if it is one (`Run::setting`): the run's is its value.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub setting: Option<String>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub set: bool,
    /// The values it takes, besides finite ones: also infinite ones; only whole ones; only those
    /// listed (where the parameter is a choice among some).
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub infinite: bool,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub whole: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty", with = "texts")]
    pub values: Vec<f64>,
}

impl Parameter {
    /// The parameters' values, and the marks of those given, in their slots.
    pub fn place(parameters: &[Parameter], slots: &mut [f64]) {
        for (slot, value) in Parameter::placed(parameters) { slots[slot] = value; }
    }

    /// What `place` puts where: (slot, value).
    pub fn placed(parameters: &[Parameter]) -> impl Iterator<Item = (usize, f64)> + '_ {
        parameters.iter().flat_map(|p| std::iter::once((p.slot, p.value)).chain(p.given.filter(|_| p.set).map(|given| (given, 1.0))))
    }

    /// Whether `value` is one this parameter takes.
    fn takes(&self, value: f64) -> bool {
        (value.is_finite() || self.infinite && !value.is_nan()) && (!self.whole || value.trunc() == value) && (self.values.is_empty() || self.values.contains(&value))
    }
}

/// A parameter of the model's source that the model has as a number (the electrical network's):
/// setting it needs a new model, and `message` says why.
#[derive(Deserialize, Serialize, Clone, Debug)]
pub struct Closed { pub name: String, pub message: String }

/// Numbers as texts (`text`).
mod texts {
    pub fn serialize<S: serde::Serializer>(values: &[f64], to: S) -> Result<S::Ok, S::Error> { to.collect_seq(values.iter().map(|value| value.to_string())) }
    pub fn deserialize<'d, D: serde::Deserializer<'d>>(from: D) -> Result<Vec<f64>, D::Error> {
        <Vec<String> as serde::Deserialize>::deserialize(from)?.iter().map(|text| text.parse().map_err(|_| serde::de::Error::custom(format!("{text} is no number")))).collect()
    }
}

/// A number as text: what JSON has no number for (an infinity, not a number) is written too.
mod text {
    pub fn serialize<S: serde::Serializer>(value: &f64, to: S) -> Result<S::Ok, S::Error> { to.serialize_str(&value.to_string()) }
    pub fn deserialize<'d, D: serde::Deserializer<'d>>(from: D) -> Result<f64, D::Error> {
        let text = <String as serde::Deserialize>::deserialize(from)?;
        text.parse().map_err(|_| serde::de::Error::custom(format!("{text} is no number")))
    }
}

impl Run {
    /// A setting that can be an open parameter (`from`), by its name; None for another name.
    pub fn setting(&self, key: &str) -> Option<f64> {
        let adaptive = self.adaptive.as_ref();
        match key {
            "end" => Some(self.end),
            "output_period" => Some(self.output_period),
            "dt" => Some(self.dt),
            "atol" => adaptive.map(|a| a.atol),
            "rtol" => adaptive.map(|a| a.rtol),
            "max_step" => adaptive.map(|a| a.max_step.unwrap_or(f64::INFINITY)),
            _ => None,
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn set(&mut self, key: &str, value: f64) {
        let adaptive = self.adaptive.as_mut();
        match (key, adaptive) {
            ("end", _) => self.end = value,
            ("output_period", _) => self.output_period = value,
            ("dt", _) => self.dt = value,
            ("atol", Some(a)) => a.atol = value,
            ("rtol", Some(a)) => a.rtol = value,
            ("max_step", Some(a)) => a.max_step = Some(value).filter(|step| step.is_finite()),
            _ => {}
        }
    }
}

/// The settings of an embedded Runge-Kutta pair whose error estimate chooses the step.
#[derive(Deserialize, Serialize, Clone)]
pub struct Adaptive {
    /// the error allowed per state: atol + rtol * its magnitude
    pub atol: f64,
    pub rtol: f64,
    /// the fraction of the step the estimate asks for that is taken
    pub safety: f64,
    /// the longest step; none when absent
    #[serde(default)]
    pub max_step: Option<f64>,
    /// the step the run starts with (absent: the first interval's length) and the error ratio
    /// taken as the last one before it
    #[serde(default)]
    pub h: Option<f64>,
    pub error: f64,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Record {
    pub name: String,
    pub columns: Vec<String>,
    pub width: usize,
    pub fid: usize,
}

#[derive(Deserialize)]
struct RawModel {
    n_state: usize,
    n_slot: usize,
    #[serde(default)]
    pool: Vec<String>,
    #[serde(default)]
    pool_count: usize,
    functions: Vec<RawFunction>,
    entry: Entry,
    run: Run,
    records: Vec<Record>,
    slot_names: Vec<Option<String>>,
    /// the build mark of the kernel that prepared this model, when it is a prepared one
    #[serde(default)]
    prepared: Option<String>,
    /// In a prepared copy kept beside the file it was made from: that file's name (`Source::name`)
    /// and its parts after the header (the constants, then each function's code), each as where
    /// it starts, its bytes and their sum. The copy is only good beside a file that is so.
    #[serde(default)]
    of: Option<String>,
    /// the networks the model calls with `ops::NETWORK`, each as one list of numbers (`network::Network`)
    #[serde(default)]
    networks: Vec<Vec<u32>>,
    #[serde(default)]
    source: Vec<(u64, u64, String)>,
    /// And which of that file's constants the copy's own code was made with (`Model::made_with`):
    /// the copy is good beside a file in which other constants have other values.
    #[serde(default)]
    values: Vec<u32>,
    /// How many of the constants came with the model (`Model::given`); all of them if not said.
    #[serde(default)]
    given: Option<usize>,
    #[serde(default)]
    origins: Vec<(usize, [u64; 2])>,
    #[serde(default)]
    externals: Vec<External>,
    #[serde(default)]
    parameters: Vec<Parameter>,
    #[serde(default)]
    closed: Vec<Closed>,
    #[serde(default)]
    messages: Vec<String>,
}

/// A function that the model calls (`ops::CALL`): the host's own, which the host knows by its name,
/// or one of the kernel's routines, when it says which. What else a front end says of it (which
/// places it reads and writes, by name) is for the host.
#[derive(Clone, Deserialize, Serialize)]
pub struct External {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub predictive: Option<Predictive>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub schedule: Option<Schedule>,
}

impl External {
    /// How many places a call of one of the kernel's routines is handed (None: the host's function, or sizes that
    /// are not those of a routine's problem).
    pub fn routine_places(&self) -> Option<usize> {
        self.predictive.and_then(|p| p.layout()).map(|at| at.end).or_else(|| self.schedule.and_then(|s| s.layout()).map(|at| at.end))
    }
    /// Whether it names one of the kernel's routines (and not the host's function).
    pub fn is_routine(&self) -> bool { self.predictive.is_some() || self.schedule.is_some() }
}

/// The kernel's routine for a phase-shift modulator's switch schedule (`schedule`), and its sizes: the modes of its
/// table, the most pulses a mode has, the bridge's words, and the pulse groups of complete-pulse updates (none: 0).
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct Schedule { pub modes: usize, pub pulses: usize, pub words: usize, pub groups: usize }

/// The kernel's routine for a predictive controller's optimization (`predict`), and the sizes of
/// its problem: over `horizon` stages, `moves` of them with an input of their own (the rest hold the
/// last), stage models of `states` states, `inputs` inputs and `outputs` outputs; the inputs from
/// a continuous set (`actions` 0) or from `actions` given ones.
#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq)]
pub struct Predictive { pub states: usize, pub inputs: usize, pub outputs: usize, pub horizon: usize, pub moves: usize, pub actions: usize }

/// Where the parts of a predictive problem are among the places of its call, in this order: the
/// stage models (per stage A, B, C and the offset, row-major), the initial state, the references
/// (per stage), the previous input, the weights Q, R, S of the outputs' errors, the inputs and the
/// inputs' steps, the bounds (input least and most, output least and most), the limits (of the
/// continuous set: iterations, tolerance, feasibility; of the finite one: evaluations,
/// feasibility), the actions; and from `result` on what the routine writes: the input, the
/// objective, the iterations, the evaluations and 1 if it succeeded (else 0).
#[derive(Clone, Copy, Debug)]
pub struct Layout { pub stage: usize, pub initial: usize, pub references: usize, pub previous: usize, pub weights: usize,
                    pub bounds: usize, pub limits: usize, pub actions: usize, pub result: usize, pub end: usize }

impl Predictive {
    /// The layout of the places, None where the sizes are not those of a problem (none zero, the
    /// moves at most the horizon) or do not fit a number.
    pub fn layout(&self) -> Option<Layout> {
        let &Predictive { states: x, inputs: u, outputs: y, horizon, moves, actions } = self;
        if x == 0 || u == 0 || y == 0 || moves == 0 || moves > horizon { return None; }
        let mul = |a: usize, b: usize| a.checked_mul(b);
        let stage = mul(x, x)?.checked_add(mul(x, u)?)?.checked_add(mul(y, x)?)?.checked_add(x)?;
        let initial = mul(horizon, stage)?;
        let references = initial.checked_add(x)?;
        let previous = references.checked_add(mul(horizon, y)?)?;
        let weights = previous.checked_add(u)?;
        let bounds = weights.checked_add(mul(y, y)?)?.checked_add(mul(mul(u, u)?, 2)?)?;
        let limits = bounds.checked_add(4)?;
        let actions = limits + if actions == 0 { 3 } else { 2 };
        let result = actions.checked_add(mul(self.actions, u)?)?;
        let end = result.checked_add(u)?.checked_add(4)?;
        Some(Layout { stage, initial, references, previous, weights, bounds, limits, actions, result, end })
    }
}

/// One instruction; `target` is where a control instruction continues.
#[derive(Clone, Copy, Debug)]
pub struct Ins {
    pub op: u8,
    pub a: i32,
    pub b: i32,
    pub c: i32,
    pub d: i32,
    pub e: i32,
    pub target: u32,
}

impl Ins {
    pub fn new(op: i64, [a, b, c, d, e]: [i32; 5]) -> Ins { Ins { op: op as u8, a, b, c, d, e, target: 0 } }
    pub fn operands(&self) -> [i32; 5] { [self.a, self.b, self.c, self.d, self.e] }
    /// The same instruction with other operands.
    pub fn with(&self, [a, b, c, d, e]: [i32; 5]) -> Ins { Ins { a, b, c, d, e, ..*self } }
    /// The registers it reads, as (operand, kind: 0 f64, 1 bool, 2 vector), in operand order.
    pub fn reads(&self) -> &'static [(u8, u8)] { &USES[self.op as usize].reads[..USES[self.op as usize].read as usize] }
    /// The registers it assigns, likewise.
    pub fn writes(&self) -> &'static [(u8, u8)] { &USES[self.op as usize].writes[..USES[self.op as usize].written as usize] }
    /// What each of its operands is.
    pub fn asks(&self) -> &'static [Ask] { &ASKS[self.op as usize][..ops::ROLES[self.op as usize].len()] }
    /// What it names in memory: which of its operands is the space, the space, the first place
    /// (the operand after the space) and how many places there are.
    pub fn site(&self) -> Option<(usize, i32, i32, i32)> {
        match self.op as i64 {
            ops::LOAD => Some((1, self.b, self.c, 1)),
            ops::VLOAD => Some((1, self.b, self.c, 2)),
            ops::LOADX => Some((1, self.b, self.c, self.d)),
            ops::STORE => Some((0, self.a, self.b, 1)),
            ops::VSTORE => Some((0, self.a, self.b, 2)),
            ops::STOREX => Some((0, self.a, self.b, self.c)),
            // (it writes those places too: whatever writes memory looks at CALL by itself)
            ops::CALL => Some((1, self.b, self.c, self.d)),
            _ => None,
        }
    }
}

#[derive(Clone)]
pub struct Function {
    pub name: String,
    pub params: Vec<u8>,
    pub nf: usize,
    pub nb: usize,
    /// two-lane f64 vector registers (used only after `vec::pair_model`)
    pub nv: usize,
    /// 0: nothing, 1: f64 register, 2: bool register
    pub ret_kind: u8,
    pub ret: usize,
    pub code: Vec<Ins>,
    /// The optimizer's passes have been run on it (`opt`): whatever compiles it takes it as it
    /// is. In a model whose passes are left to the back ends (`Entry::late`) the functions an
    /// earlier run compiled whole are so, from the prepared copy that run kept.
    pub made: bool,
}

pub struct Model {
    pub n_state: usize,
    pub n_slot: usize,
    pub pool: Vec<f64>,
    pub functions: Vec<Function>,
    pub entry: Entry,
    pub run: Run,
    pub records: Vec<Record>,
    pub slot_names: Vec<String>,
    /// Whether the model is ready to run: optimized, with the merged functions and, where it
    /// pays, paired. A prepared model is not prepared again.
    pub prepared: bool,
    /// How many of the constants came with the model. The ones after them are the kernel's own:
    /// what the passes and the derivation put into code is looked up among those only, so that
    /// code they make names one of the model's constants only where the model's code did, and
    /// stays right when the model's numbers change (see `made_with`).
    pub given: usize,
    /// The model's constants that code loaded from a prepared copy was made with (`made_with`).
    pub values: Vec<u32>,
    /// Of functions a prepared copy has made in place of the model's own: the sum of the function
    /// as it came (a compiler's sum of what it is given). Machine code kept by the run that made
    /// the function is filed under that sum, and found under it by a run that has the made one.
    pub origins: Vec<(usize, [u64; 2])>,
    /// The host's functions the model calls (`ops::CALL`), in the order the instructions number them.
    pub externals: Vec<External>,
    /// The networks the model's NETWORK instructions name, each one list (`network::Network::of`): made
    /// instructions when the model is loaded (`inline`).
    pub networks: Vec<Vec<u32>>,
    /// Its open parameters (see `Parameter`), and those of its source it has as numbers.
    pub parameters: Vec<Parameter>,
    pub closed: Vec<Closed>,
    /// What each stop of the model says: TRAP k stops it saying the k-th.
    pub messages: Vec<String>,
    /// The slots that hold one value for the whole of a run, which follows from the parameters
    /// alone: theirs, their marks and what `derive` derives (`Entry::derived`), where nothing but `init` writes them
    /// too; with their values (`fold::settle`, which `fold::freeze` makes numbers of).
    pub fixed: Vec<(usize, f64)>,
    /// `fold::settle` has run: what the parameters come to is known, checked and shown to suit the step.
    pub settled: bool,
}

/// What `Limits::inspect` asks of one operand. The first seven are a number below a limit (`by_ask`
/// in `Limits::of`, in this order): a register of each kind, a constant, a 0 or 1, anything, one of
/// the host's functions. The others name memory.
#[derive(Clone, Copy)]
pub enum Ask { F, B, V, Constant, Bit, Nothing, External, Space, One, Two, First, Count, Never }

/// Per opcode, what is asked of each operand: `ops::ROLES` and `ops::CHECKS` as one table, made
/// when the kernel is built, so that checking an instruction reads no text.
static ASKS: [[Ask; 5]; ops::ROLES.len()] = {
    let mut asks = [[Ask::Nothing; 5]; ops::ROLES.len()];
    let mut op = 0;
    while op < asks.len() {
        let (roles, checks) = (ops::ROLES[op].as_bytes(), ops::CHECKS[op].as_bytes());
        let mut k = 0;
        while k < roles.len() {
            asks[op][k] = match (roles[k], checks[k]) {
                (b'F' | b'f', _) => Ask::F,
                (b'B' | b'b', _) => Ask::B,
                (b'V' | b'v', _) => Ask::V,
                (_, b'p') => Ask::Constant,
                (_, b'k' | b'l') => Ask::Bit,
                (_, b'e') => Ask::External,
                (_, b's') => Ask::Space,
                (_, b'i') => Ask::One,
                (_, b'j') => Ask::Two,
                (_, b'r') => Ask::First,
                (_, b'c') => Ask::Count,
                (_, b'!') => Ask::Never,
                _ => Ask::Nothing,
            };
            k += 1;
        }
        op += 1;
    }
    asks
};

fn resolve(name: &str, raw: &[i64]) -> Result<Vec<Ins>, String> {
    if raw.len() % ops::WIDTH != 0 { return Err(format!("{name}: code length {} is not a whole number of instructions", raw.len())); }
    // a number that does not fit its field is refused, not cut down to one that does
    let mut code = Vec::with_capacity(raw.len() / ops::WIDTH);
    for w in raw.chunks_exact(ops::WIDTH) {
        let op = u8::try_from(w[0]).map_err(|_| format!("{name}: unknown opcode {}", w[0]))?;
        let field = |k: usize| i32::try_from(w[k]).map_err(|_| format!("{name}: operand {} does not fit", w[k]));
        code.push(Ins { op, a: field(1)?, b: field(2)?, c: field(3)?, d: field(4)?, e: field(5)?, target: 0 });
    }
    Ok(code)
}

/// How many instructions of a long function are one piece of work when several threads share it.
const PIECE: usize = 1 << 15;
/// The bytes of an instruction in the binary format.
const WIDE: usize = 4 * ops::WIDTH;

/// Instructions from their bytes in the binary format, written to `places`; not yet linked. Every
/// place is written, whatever the bytes are; the first opcode that is none is reported.
fn decode<'a>(name: &str, data: &[u8], places: &'a mut [std::mem::MaybeUninit<Ins>]) -> Result<&'a mut [Ins], String> {
    let mut unknown = None;
    for (place, w) in places.iter_mut().zip(data.chunks_exact(WIDE)) {
        let v = |k: usize| i32::from_le_bytes(w[4 * k..4 * k + 4].try_into().unwrap());
        if !(0..=u8::MAX as i32).contains(&v(0)) { unknown = unknown.or(Some(v(0))); }
        place.write(Ins { op: v(0) as u8, a: v(1), b: v(2), c: v(3), d: v(4), e: v(5), target: 0 });
    }
    if let Some(op) = unknown { return Err(format!("{name}: unknown opcode {op}")); }
    // the bytes are those of as many instructions as there are places, and every one was written
    Ok(unsafe { places.assume_init_mut() })
}

const NONE: u32 = u32::MAX;

/// An open IF / BLOCK / LOOP: where it starts, its ELSE, and the last branch waiting for its end.
/// The branches to one end form a list through their `target` until that end is reached.
struct Open { start: u32, other: u32, waiting: u32 }

/// What linking a piece of a function leaves for when the pieces before it are linked: the
/// instructions that concern a construct opened before the piece (an ELSE or END, or a branch
/// with the number of constructs open in the piece where it stands), the constructs the piece
/// leaves open, and the first fault in the piece itself, at which linking it stopped.
struct Loose { outer: Vec<(u32, u32)>, open: Vec<Open>, fault: Option<&'static str> }

/// An END at `end` closes `construct`: everything that waited for it continues after it.
/// `code` starts at instruction `base` of its function.
fn close(code: &mut [Ins], base: u32, construct: Open, end: u32) {
    let after = end + 1;
    let at = |index: u32| (index - base) as usize;
    if construct.other != NONE { code[at(construct.other)].target = after; }
    if code[at(construct.start)].op as i64 == ops::IF {
        code[at(construct.start)].target = if construct.other != NONE { construct.other + 1 } else { after };
    }
    let mut branch = construct.waiting;
    while branch != NONE { branch = std::mem::replace(&mut code[at(branch)].target, after); }
}

/// An ELSE at `index` for the innermost open construct, which must be an IF without one.
fn turn(code: &[Ins], base: u32, construct: &mut Open, index: u32) -> Result<(), &'static str> {
    if code[(construct.start - base) as usize].op as i64 != ops::IF || construct.other != NONE { return Err("ELSE without IF"); }
    construct.other = index;
    Ok(())
}

/// A branch at `index` to `construct`: back to the start of a loop, or on the list for the end.
fn branch(code: &mut [Ins], base: u32, construct: &mut Open, index: u32) {
    let is_loop = code[(construct.start - base) as usize].op as i64 == ops::LOOP;
    code[(index - base) as usize].target = if is_loop { construct.start + 1 } else { std::mem::replace(&mut construct.waiting, index) };
}

/// Whether an instruction decides where control goes next. (The instruction after one starts a
/// "part" of `tier`; the others are passed over with one look.)
pub fn control(op: i64) -> bool { CONTROL[op as usize] }

const CONTROL: [bool; 256] = {
    let mut control = [false; 256];
    let ops = [ops::IF, ops::ELSE, ops::END, ops::BLOCK, ops::LOOP, ops::BR, ops::BRIF, ops::RET];
    let mut k = 0;
    while k < ops.len() { control[ops[k] as usize] = true; k += 1; }
    control
};

/// Link what can be linked within `code`, the instructions from `base` on of a function of
/// `count`: the constructs that open and close there and the branches to them. The pieces of a
/// long function are linked each for itself, on several threads; `join` does the rest.
fn link_piece(base: u32, code: &mut [Ins], count: u32) -> Loose {
    let mut loose = Loose { outer: Vec::new(), open: Vec::new(), fault: None };
    let open = &mut loose.open;
    for i in 0..code.len() {
        if !CONTROL[code[i].op as usize] { continue; }
        let (op, index) = (code[i].op as i64, base + i as u32);
        if op == ops::IF || op == ops::BLOCK || op == ops::LOOP {
            open.push(Open { start: index, other: NONE, waiting: NONE });
        } else if op == ops::ELSE {
            match open.last_mut() {
                None => loose.outer.push((index, 0)),
                Some(construct) => if let Err(fault) = turn(code, base, construct, index) { loose.fault = Some(fault); break; }
            }
        } else if op == ops::END {
            match open.pop() {
                None => loose.outer.push((index, 0)),
                Some(construct) => close(code, base, construct, index),
            }
        } else if op == ops::BR || op == ops::BRIF {
            let depth = code[i].a as usize;
            if depth >= open.len() { loose.outer.push((index, open.len() as u32)); continue; }
            let at = open.len() - 1 - depth;
            branch(code, base, &mut open[at], index);
        } else {
            code[i].target = count;
        }
    }
    loose
}

/// Link a function whose pieces were linked each for itself: what they left, in their order.
fn join(name: &str, code: &mut [Ins], pieces: Vec<Loose>) -> Result<(), String> {
    let mut open: Vec<Open> = Vec::new();
    // the first branch out of every construct; said only if the constructs themselves are in order
    let mut outside = None;
    for piece in pieces {
        for (index, inner) in piece.outer {
            let op = code[index as usize].op as i64;
            if op == ops::ELSE {
                let construct = open.last_mut().ok_or_else(|| format!("{name}: ELSE without IF"))?;
                turn(code, 0, construct, index).map_err(|fault| format!("{name}: {fault}"))?;
            } else if op == ops::END {
                let construct = open.pop().ok_or_else(|| format!("{name}: unmatched END"))?;
                close(code, 0, construct, index);
            } else {
                // a branch: past the constructs its piece had open where it stands
                let depth = code[index as usize].a as usize;
                if depth - inner as usize >= open.len() {
                    outside = outside.or_else(|| Some(format!("{name}: branch depth {depth} outside {} blocks", open.len() + inner as usize)));
                    continue;
                }
                let at = open.len() - 1 - (depth - inner as usize);
                branch(code, 0, &mut open[at], index);
            }
        }
        if let Some(fault) = piece.fault { return Err(format!("{name}: {fault}")); }
        open.extend(piece.open);
    }
    if !open.is_empty() {
        return Err(format!("{name}: unclosed block"));
    }
    outside.map_or(Ok(()), Err)
}

/// Compute where each control instruction continues; call again after changing a function's code.
pub fn link(name: &str, code: &mut [Ins]) -> Result<(), String> {
    let whole = link_piece(0, code, code.len() as u32);
    join(name, code, vec![whole])
}

/// The start of a model in the binary format: the magic, then the header length, the header as
/// JSON (functions carry `code_len` instead of `code`, the model `pool_count` instead of `pool`),
/// zero padding to a multiple of 8 bytes, the constants as f64 and each function's code as i32,
/// all little-endian.
pub const MAGIC: &[u8; 8] = b"PESKMDL1";

/// A sum that names bytes: two sums over the bytes taken as pairs of words of eight. A sum takes
/// one word of a pair in by a 64-bit product, in which every bit reaches the bits above it,
/// folded onto itself by half its width, which brings the upper bits down; the other word is
/// added, turned, and is in the product of the next pair. After two more pairs every bit of a
/// pair has reached every bit of the sum, so two pairs of nothing end it. The two sums multiply
/// by different numbers and take the words of a pair the other way round, so what one of them
/// only adds the other multiplies at once.
/// (Not the two halves of the product of two words: WebAssembly has no instruction for the
/// upper half, and a browser names models with this too. Natively this costs the same: 0.14 ns
/// a byte either way; a product for every word, 0.19.)
/// The pairs go to three such sums in turn, so that one multiplication need not wait for the
/// one before: summing is done while a model is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Sum(u64, u64);

impl Sum {
    pub(crate) const START: Sum = Sum(0xcbf29ce484222325, 0x84222325cbf29ce4);

    /// (the two words of the sum, for what keeps a sum in a file of its own format: `keep`)
    #[cfg(feature = "jit")]
    pub(crate) fn words(&self) -> [u64; 2] { [self.0, self.1] }

    #[inline(always)]
    pub(crate) fn add(&mut self, first: u64, second: u64) {
        let fold = |sum: u64, word: u64, by: u64| { let product = (sum ^ word).wrapping_mul(by); product ^ (product >> 32) };
        self.0 = fold(self.0, first, 0x9e3779b97f4a7c15).wrapping_add(second.rotate_left(29));
        self.1 = fold(self.1, second.rotate_left(32), 0xd6e8feb86659fd93).wrapping_add(first.rotate_left(13));
    }

    /// Three sums that took pairs of words in turn, and the number of bytes, as one.
    fn close(lanes: [Sum; 3], bytes: usize) -> Sum {
        let mut sum = Sum::join(lanes);
        sum.add(bytes as u64, 0);
        for _ in 0..2 { sum.add(0, 0); }
        sum
    }

    pub fn bytes(bytes: &[u8]) -> Sum {
        let word = |eight: &[u8]| u64::from_le_bytes(eight.try_into().unwrap());
        let mut lanes = [Sum::START; 3];
        let mut whole = bytes.chunks_exact(48);
        for six in &mut whole {
            for (lane, pair) in lanes.iter_mut().zip(six.chunks_exact(16)) { lane.add(word(&pair[..8]), word(&pair[8..])); }
        }
        // what is left, filled up with zeros to whole pairs of words
        let mut last = [0u8; 48];
        last[..whole.remainder().len()].copy_from_slice(whole.remainder());
        for (lane, pair) in lanes.iter_mut().zip(last.chunks_exact(16)).take(whole.remainder().len().div_ceil(16)) { lane.add(word(&pair[..8]), word(&pair[8..])); }
        Sum::close(lanes, bytes.len())
    }

    /// The sum of the bytes instructions have in the binary format.
    fn code(code: &[Ins]) -> Sum {
        let words = |i: &Ins| [i.op as u64 | (i.a as u32 as u64) << 32, i.b as u32 as u64 | (i.c as u32 as u64) << 32, i.d as u32 as u64 | (i.e as u32 as u64) << 32];
        let mut lanes = [Sum::START; 3];
        let mut whole = code.chunks_exact(2);
        for two in &mut whole {
            let (one, other) = (words(&two[0]), words(&two[1]));
            lanes[0].add(one[0], one[1]);
            lanes[1].add(one[2], other[0]);
            lanes[2].add(other[1], other[2]);
        }
        if let [one] = whole.remainder() {
            let one = words(one);
            lanes[0].add(one[0], one[1]);
            lanes[1].add(one[2], 0);
        }
        Sum::close(lanes, code.len() * WIDE)
    }

    /// One sum of several, in their order.
    fn join(sums: impl IntoIterator<Item = Sum>) -> Sum {
        let mut all = Sum::START;
        for sum in sums { all.add(sum.0, sum.1); }
        all
    }

    pub fn text(&self) -> String { format!("{:016x}{:016x}", self.0, self.1) }

    /// The sum that `text` wrote.
    fn of(text: &str) -> Option<Sum> {
        if text.len() != 32 || !text.is_ascii() { return None; }
        Some(Sum(u64::from_str_radix(&text[..16], 16).ok()?, u64::from_str_radix(&text[16..], 16).ok()?))
    }
}

/// Where a model's bytes are: in memory, or in a file that is read where and when its parts are
/// wanted, by several threads at once. Reading a large file whole would write it to memory once
/// more than needed, and new memory costs more than the reading.
pub enum Source<'a> {
    Memory(&'a [u8]),
    Whole(Vec<u8>),
    #[cfg(unix)]
    File(std::fs::File, u64),
}

impl Source<'_> {
    /// A file as a source. One in the binary format is left where it is; anything else is read
    /// whole, as it will be taken in whole.
    pub fn open(path: &str) -> std::io::Result<Source<'static>> {
        #[cfg(unix)]
        {
            let file = std::fs::File::open(path)?;
            let len = file.metadata()?.len();
            let source = Source::File(file, len);
            if matches!(source.read(0, 8, "", &mut Vec::new()), Ok(start) if start == MAGIC) { return Ok(source); }
        }
        Ok(Source::Whole(std::fs::read(path)?))
    }

    fn len(&self) -> u64 {
        match self {
            Source::Memory(bytes) => bytes.len() as u64,
            Source::Whole(bytes) => bytes.len() as u64,
            #[cfg(unix)]
            Source::File(_, len) => *len,
        }
    }

    /// `len` bytes from `at` on; `buffer` is where a file's are put. Every length a model states is
    /// checked here against the bytes that are there, before anything is reserved for it.
    #[cfg_attr(not(unix), allow(unused_variables))]
    fn read<'b>(&'b self, at: u64, len: u64, what: &str, buffer: &'b mut Vec<u8>) -> Result<&'b [u8], String> {
        let truncated = || format!("truncated model: {what}");
        let end = at.checked_add(len).filter(|&end| end <= self.len()).ok_or_else(truncated)?;
        match self {
            Source::Memory(bytes) => Ok(&bytes[at as usize..end as usize]),
            Source::Whole(bytes) => Ok(&bytes[at as usize..end as usize]),
            #[cfg(unix)]
            Source::File(file, _) => {
                buffer.resize(len as usize, 0);
                std::os::unix::fs::FileExt::read_exact_at(file, buffer, at).map_err(|_| truncated())?;
                Ok(buffer)
            }
        }
    }

    /// The header of a model in the binary format, and where it ends; None for any other content.
    fn header<'b>(&'b self, buffer: &'b mut Vec<u8>) -> Result<Option<(&'b [u8], u64)>, String> {
        let mut start = Vec::new();
        if self.len() < 8 || self.read(0, 8, "", &mut start)? != MAGIC { return Ok(None); }
        let len = u64::from_le_bytes(self.read(8, 8, "header length", &mut start)?.try_into().unwrap());
        let end = len.checked_add(16 + 7).ok_or("truncated model: header")? / 8 * 8;
        // (with the padding after it, which is part of what names the model)
        Ok(Some((&self.read(0, end, "header", buffer)?[16..16 + len as usize], end)))
    }

    /// A name for a model, to keep a prepared copy of it under: the sum of its header, which says
    /// what the model consists of. The copy states what the parts after the header sum to and is
    /// used only beside a file that is so (`Model::beside`); that way the file is read once, and
    /// what is wanted of it is summed while it is loaded. Content that is not in the binary
    /// format is named by all of it.
    pub fn name(&self) -> Result<String, String> {
        let mut buffer = Vec::new();
        let named = match self.header(&mut buffer)? {
            Some((_, end)) => end,
            None => self.len(),
        };
        Ok(Sum::bytes(self.read(0, named, "header", &mut buffer)?).text())
    }
}

/// What a run adds to the model it loaded, for the copy that is kept of it (`Model::save_beside`):
/// the functions a back end ran the optimizer's passes on, whole, each in place of the model's
/// own (`Function::made`).
#[derive(Default)]
pub struct Kept {
    pub made: Vec<(usize, Function)>,
    /// and, where code is kept, what each was made from (`Model::origins`)
    pub origins: Vec<(usize, [u64; 2])>,
    /// How many of the model's functions go into the copy: all, or those it had before
    /// something was added that the copy cannot keep whole (a stiffness engine without `Stiff`).
    pub functions: Option<usize>,
}

/// A part of a model file after its header: where it starts, its bytes, and their sum (the sum
/// of the sums of its pieces, see `pieces`).
pub type Part = (u64, u64, Sum);

/// What one thread does of loading at a time. `owner`: the function it is a piece of (which has
/// `count` instructions) or, past the functions, the part of a file that is only summed.
struct Piece<'a> { owner: usize, count: usize, work: Work<'a> }

enum Work<'a> {
    /// instructions (from `base` on of their function) to be read from their bytes into `places`,
    /// checked and linked; the bytes summed if `sum`
    Read { source: &'a Source<'a>, at: u64, base: usize, places: &'a mut [std::mem::MaybeUninit<Ins>], sum: bool },
    /// instructions that are there, to be checked and linked
    Have { base: usize, code: &'a mut [Ins] },
    /// bytes to be summed and nothing else
    Sum { source: &'a Source<'a>, at: u64, bytes: u64 },
}

/// What a piece came to: what linking it left, the sum of its bytes if that was asked for, and
/// what settling its registers left (`scan`).
type Done = (usize, Result<(Option<Loose>, Sum, Vec<Event>), String>);

/// The pieces of `bytes` bytes from `start` on, as (where, how many): `PIECE` instructions each.
fn pieces(start: u64, bytes: u64) -> impl Iterator<Item = (u64, u64)> {
    let piece = (PIECE * WIDE) as u64;
    (0..bytes.div_ceil(piece)).map(move |k| (start + k * piece, (bytes - k * piece).min(piece)))
}

/// An instruction's bytes in the binary format.
fn bytes(i: &Ins) -> [u8; WIDE] {
    let mut bytes = [0; WIDE];
    for (k, value) in [i.op as i32, i.a, i.b, i.c, i.d, i.e].into_iter().enumerate() { bytes[4 * k..4 * k + 4].copy_from_slice(&value.to_le_bytes()); }
    bytes
}

/// Per opcode, what each operand of a function's instructions must be below, and the sizes of
/// the memory the function may address: what `inspect` holds instructions against.
struct Limits<'a> { below: [[u32; 5]; ops::ROLES.len()], sizes: [usize; 3], host: Host, externals: &'a [External] }

/// Where a function may call the host's functions (`ops::CALL`): the host is called at the
/// instants the model's events give, once each. A function that the loop runs more than once at an
/// instant (a derivative at each stage, the watch at each look, a sync, a record) would call it as
/// often, so such a function may not; the use that runs it so is named.
#[derive(Clone, Copy)]
enum Host { Once, Again(&'static str), Unused }

/// Per opcode and operand: the bits of the operand that count when it is held against its limit:
/// none of one that may be anything, so that it is below any limit.
const COUNTED: [[u32; 5]; ops::ROLES.len()] = {
    let mut counted = [[0; 5]; ops::ROLES.len()];
    let mut op = 0;
    while op < counted.len() {
        let mut k = 0;
        while k < 5 {
            counted[op][k] = if matches!(ASKS[op][k], Ask::Nothing) { 0 } else { u32::MAX };
            k += 1;
        }
        op += 1;
    }
    counted
};

impl<'a> Limits<'a> {
    /// An operand is an i32: read as u32, a negative one is 2^31 or more, beyond every limit there
    /// is (the registers are fewer by the check in `frame`). One that may be anything counts as
    /// 0 and has the limit 1; one that names memory has the limit 0 here, which nothing is
    /// below: those are judged one by one in `inspect`.
    fn of(model: &'a Model, function: &Function, (output, host): (usize, Host)) -> Limits<'a> {
        let externals = if matches!(host, Host::Once | Host::Unused) { model.externals.len().min(1 << 31) as u32 } else { 0 };
        let by_ask = [function.nf as u32, function.nb as u32, function.nv as u32, model.pool.len().min(1 << 31) as u32, 2, 1, externals, 0, 0, 0, 0, 0, 0];
        Limits { below: ASKS.map(|asks| asks.map(|ask| by_ask[ask as usize])), sizes: [model.n_slot, model.n_state, output], host, externals: &model.externals }
    }

    /// Everything the instructions `code` name must exist: registers of each kind, constants, the
    /// memory read and written; so the executors need no checks while running, whatever file the
    /// model came from. `base`: where in function `name` they are. The instructions are checked
    /// each for itself: a long function in pieces, on several threads.
    fn inspect(&self, name: &str, base: usize, code: &[Ins]) -> Result<(), String> {
        let within = |space: usize, first: i64, count: i64| space < 3 && first >= 0 && count >= 1 && (first + count) as usize <= self.sizes[space];
        for (index, i) in code.iter().enumerate() {
            let fail = |what: String| Err(format!("{name} instruction {}: {what}", base + index));
            let Some(limit) = self.below.get(i.op as usize) else { return fail(format!("unknown opcode {}", i.op)) };
            let (values, counted) = (i.operands(), &COUNTED[i.op as usize]);
            // most instructions name registers and constants only: one test without branches settles them
            let mut fine = true;
            for k in 0..values.len() { fine &= (values[k] as u32 & counted[k]) < limit[k]; }
            if fine { continue; }
            let (mut space, mut first) = (usize::MAX, 0i64);
            for k in 0..values.len() {
                let value = values[k] as i64;
                let ok = match ASKS[i.op as usize][k] {
                    Ask::Space => { space = if (0..3).contains(&value) { value as usize } else { usize::MAX }; space < 3 }
                    Ask::One => within(space, value, 1),
                    Ask::Two => within(space, value, 2),
                    Ask::First => { first = value; value >= 0 }
                    Ask::Count => within(space, first, value),
                    Ask::Never => return fail(format!("{} is an instruction the kernel makes for itself", ops::NAMES[i.op as usize])),
                    Ask::External => match self.host {
                        Host::Again(what) => return fail(format!("a call of the host's function in {what}, which the loop runs more than once at an instant")),
                        Host::Once | Host::Unused => (values[k] as u32) < limit[k],
                    },
                    _ => (values[k] as u32 & counted[k]) < limit[k],
                };
                if !ok { return fail(format!("{} operand {} ({}) is out of range", ops::NAMES[i.op as usize], k + 1, values[k])); }
            }
            // a routine of the kernel is handed the places of its problem, no more and no fewer
            let routine = if i.op as i64 == ops::CALL { self.externals[i.a as usize].routine_places() } else { None };
            if let Some(end) = routine.filter(|&end| end != i.d as usize) { return fail(format!("CALL hands {} places to a routine whose problem has {}", i.d, end)); }
        }
        Ok(())
    }
}

impl Model {
    /// A model from JSON text.
    pub fn parse(text: &str) -> Result<Model, String> {
        let raw: RawModel = serde_json::from_slice(text.as_bytes()).map_err(|e| e.to_string())?;
        let pool = raw.pool.iter().map(|s| s.parse::<f64>().map_err(|e| format!("constant {s}: {e}"))).collect::<Result<Vec<_>, _>>()?;
        let mut codes = raw.functions.iter().map(|f| resolve(&f.name, &f.code)).collect::<Result<Vec<_>, _>>()?;
        let (mut model, output) = Model::frame(raw, pool)?;
        let counts: Vec<usize> = codes.iter().map(Vec::len).collect();
        let work = codes.iter_mut().enumerate().flat_map(|(owner, code)| {
            let count = code.len();
            code.chunks_mut(PIECE).enumerate().map(move |(k, code)| Piece { owner, count, work: Work::Have { base: k * PIECE, code } })
        }).collect();
        let done = model.work(&output, work);
        let (_, mut seen) = model.fill(codes, &counts, done)?;
        let settled = model.inline(&mut seen, &output)?;
        model.settle(seen, &settled);
        Ok(model)
    }

    /// A model from a file's bytes: the binary format, or JSON.
    pub fn load(bytes: &[u8]) -> Result<Model, String> { Ok(Model::read(&Source::Memory(bytes), false)?.0) }

    /// (Not in the browser's kernel: the page writes the header itself, as `pesk.mjs` `with` does.)
    ///
    /// The bytes of the model `bytes` with the open parameters `values` gives (by name) set to those
    /// values: the model as it would have been made with them. What a model runs with is in its
    /// header, which names it (`Source::name`), so a prepared copy or code kept of a model is only
    /// ever found by one with the same values. A parameter the model has as a number is refused
    /// with the reason, as is a value the parameter does not take; and so is a prepared model,
    /// whose code has the values it was prepared with in it.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn with_values(bytes: &[u8], values: &[(String, f64)]) -> Result<Vec<u8>, String> {
        let source = Source::Memory(bytes);
        let mut buffer = Vec::new();
        let (header, rest) = match source.header(&mut buffer)? {
            Some((header, end)) => (header, &bytes[end as usize..]),
            None => (bytes, &[][..]),
        };
        let mut header: serde_json::Value = serde_json::from_slice(header).map_err(|e| e.to_string())?;
        if header.get("prepared").is_some_and(|mark| !mark.is_null()) || header.get("of").is_some() {
            return Err("a prepared model has the values it was prepared with in its code: set them on the model it was prepared from".to_string());
        }
        // (each part read as the model's header is: one reader of these for both)
        let part = |name: &str| serde_json::to_vec(header.get(name).unwrap_or(&serde_json::json!([]))).expect("a part of the header");
        let mut parameters: Vec<Parameter> = serde_json::from_slice(&part("parameters")).map_err(|e| e.to_string())?;
        let closed: Vec<Closed> = serde_json::from_slice(&part("closed")).map_err(|e| e.to_string())?;
        let mut run: Run = serde_json::from_slice(&part("run")).map_err(|e| e.to_string())?;
        for (name, value) in values {
            let Some(parameter) = parameters.iter_mut().find(|parameter| parameter.name == *name) else {
                return Err(match closed.iter().find(|closed| closed.name == *name) {
                    Some(closed) => format!("{}; changing it needs a new model", closed.message),
                    None => format!("the model has no parameter {name}"),
                });
            };
            if !parameter.takes(*value) { return Err(format!("{value} is not a value {name} takes")); }
            (parameter.value, parameter.set) = (*value, parameter.given.is_some());
            if let Some(key) = &parameter.setting { run.set(key, *value); }
        }
        header["parameters"] = serde_json::json!(parameters);
        header["run"] = serde_json::json!(run);
        let text = serde_json::to_vec(&header).expect("header");
        if rest.is_empty() && !bytes.starts_with(MAGIC) { return Ok(text); }
        let mut out = Vec::with_capacity(32 + text.len() + rest.len());
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(text.len() as u64).to_le_bytes());
        out.extend_from_slice(&text);
        while out.len() % 8 != 0 { out.push(0); }
        out.extend_from_slice(rest);
        Ok(out)
    }

    /// Values for `with_values` as a host writes them: NAME=VALUE, one to a line (or each its own
    /// item of `lines`).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn assignments<'a>(lines: impl IntoIterator<Item = &'a str>) -> Result<Vec<(String, f64)>, String> {
        lines.into_iter().flat_map(str::lines).map(str::trim).filter(|line| !line.is_empty()).map(|line| {
            let (name, value) = line.split_once('=').ok_or_else(|| format!("{line}: a parameter is set as NAME=VALUE"))?;
            let value = value.trim().parse::<f64>().map_err(|_| format!("{line}: {} is no number", value.trim()))?;
            Ok((name.trim().to_string(), value))
        }).collect()
    }

    /// What the model says where TRAP `code` stops it.
    /// What a stop of the model says: where (`function`, and the functions put in place in it that the stop is inside:
    /// "evaluate → network_s7"), and what (`stopped`).
    pub fn stop(&self, function: &str, code: i32) -> (String, String) {
        match usize::try_from(code).ok().and_then(|code| self.messages.get(code)).and_then(|message| message.split_once(INSIDE)) {
            Some((path, message)) => (format!("{function} → {path}"), format!("the model stopped: {message}")),
            None => (function.to_string(), self.stopped(code)),
        }
    }

    pub fn stopped(&self, code: i32) -> String {
        match usize::try_from(code).ok().and_then(|code| self.messages.get(code)) {
            Some(message) => format!("the model stopped: {message}"),
            None => format!("the model stopped (code {code})"),
        }
    }

    /// A model from a file.
    pub fn open(path: &str) -> Result<Model, String> {
        Ok(Model::read(&Source::open(path).map_err(|e| format!("{path}: {e}"))?, false)?.0)
    }

    /// A model from where its bytes are. With `sums`, also the parts after its header, for
    /// keeping a prepared copy beside it (`save_beside`).
    pub fn read(source: &Source, sums: bool) -> Result<(Model, Vec<Part>), String> { Model::build(source, None, sums) }

    /// A model from a prepared copy that was kept beside `source`, whose name is `name`
    /// (`save_beside`): what the copy has of its own, and the functions it left in `source`, read
    /// from there. The copy says what the parts of `source` sum to; with any other content there
    /// it is refused, so it is never used for another model than the one it was prepared from.
    /// With the model, the parts of `source` as the copy states them, for keeping a copy again.
    pub fn beside(saved: &Source, source: &Source, name: &str) -> Result<(Model, Vec<Part>), String> {
        Model::build(saved, Some((source, name)), false)
    }

    fn build(file: &Source, beside: Option<(&Source, &str)>, sums: bool) -> Result<(Model, Vec<Part>), String> {
        let mut buffer = Vec::new();
        let Some((header, mut at)) = file.header(&mut buffer)? else {
            let text = file.read(0, file.len(), "", &mut buffer)?;
            return Ok((Model::parse(std::str::from_utf8(text).map_err(|e| e.to_string())?)?, Vec::new()));
        };
        let mut raw: RawModel = serde_json::from_slice(header).map_err(|e| e.to_string())?;
        crate::par::mark("header");
        let other = "not the file this was prepared from";
        if raw.of.as_deref() != beside.map(|(_, name)| name) {
            return Err(if beside.is_some() { other } else { "a prepared copy that goes with the file it was prepared from" }.to_string());
        }
        let constants = (at, raw.pool_count.checked_mul(8).ok_or("truncated model: constants")? as u64);
        let mut pool: Vec<f64> = file.read(at, constants.1, "constants", &mut buffer)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        at += constants.1;
        // Where each function's code is: in the file, one after the other, or, for a copy kept
        // beside the file it was prepared from, a part of that file.
        let stated = std::mem::take(&mut raw.source);
        // The numbers of a model are the file's, whatever they were when the copy was made: a model
        // of which only numbers were changed finds the copy of its code. Except where the copy's
        // code was made with a number (`made_with`): that number must be what it was.
        // (A copy that states no parts is of a file that is not in this format: it is named by all
        // of that file's bytes, and has everything itself.)
        if let (Some((beside, _)), Some(&(start, bytes, _))) = (beside, stated.first()) {
            if bytes % 8 != 0 || bytes / 8 > pool.len() as u64 { return Err(other.to_string()); }
            let mut theirs = Vec::new();
            let theirs = beside.read(start, bytes, "constants", &mut theirs)?.chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap()));
            let was: Vec<u64> = pool.iter().map(|value| value.to_bits()).collect();
            for (place, value) in pool.iter_mut().zip(theirs) { *place = value; }
            if raw.values.iter().any(|&k| pool.get(k as usize).is_none_or(|value| value.to_bits() != was[k as usize])) { return Err(other.to_string()); }
        }
        let from: Vec<Option<usize>> = raw.functions.iter().map(|f| f.from).collect();
        let mut places: Vec<(&Source, u64, usize)> = Vec::new();
        for f in &raw.functions {
            if f.code_len % ops::WIDTH != 0 { return Err(format!("{}: code length {} is not a whole number of instructions", f.name, f.code_len)); }
            let bytes = f.code_len.checked_mul(4).ok_or("truncated model: code")? as u64;
            let (source, start) = match (f.from, beside) {
                (None, _) => { at = at.saturating_add(bytes); (file, at - bytes) }
                (Some(part), Some((beside, _))) => match stated.get(part) {
                    Some(&(start, there, _)) if there == bytes => (beside, start),
                    _ => return Err(format!("{}: {other}", f.name)),
                },
                (Some(_), None) => return Err(format!("{}: {other}", f.name)),
            };
            // (an instruction's place in its function is kept in 32 bits)
            if start.checked_add(bytes).is_none_or(|end| end > source.len()) || f.code_len / ops::WIDTH >= NONE as usize { return Err(format!("truncated model: {}", f.name)); }
            places.push((source, start, f.code_len / ops::WIDTH));
        }
        let (mut model, output) = Model::frame(raw, pool)?;
        // The code is read piece by piece from where it is, straight into its place, and checked
        // and linked while a piece is at hand.
        let counts: Vec<usize> = places.iter().map(|place| place.2).collect();
        let mut codes: Vec<Vec<Ins>> = counts.iter().map(|&count| Vec::with_capacity(count)).collect();
        let mut work: Vec<Piece> = Vec::new();
        for (owner, (code, &(source, start, count))) in codes.iter_mut().zip(&places).enumerate() {
            // (what comes from the file beside is always summed: it must be what the copy says)
            let sum = sums || from[owner].is_some();
            for (k, places) in code.spare_capacity_mut()[..count].chunks_mut(PIECE).enumerate() {
                work.push(Piece { owner, count, work: Work::Read { source, at: start + (k * PIECE * WIDE) as u64, base: k * PIECE, places, sum } });
            }
        }
        // What is only summed: the constants, when the parts are asked for; and of the file beside
        // a copy, every part the copy takes no code from (all of that file must be as the copy says).
        let mut only: Vec<(usize, &Source, u64, u64)> = Vec::new();
        if sums { only.push((0, file, constants.0, constants.1)); }
        if let Some((beside, _)) = beside {
            // (its constants have been read, above)
            let unused = |part: &usize| *part != 0 && !from.contains(&Some(*part));
            only.extend((0..stated.len()).filter(unused).map(|part| (part, beside, stated[part].0, stated[part].1)));
        }
        for (k, &(_, source, start, bytes)) in only.iter().enumerate() {
            work.extend(pieces(start, bytes).map(|(at, bytes)| Piece { owner: counts.len() + k, count: 0, work: Work::Sum { source, at, bytes } }));
        }
        let done = model.work(&output, work);
        let (found, mut seen) = model.fill(codes, &counts, done)?;
        let settled = model.inline(&mut seen, &output)?;
        crate::par::mark("read, check, link, scan");
        let (code, rest) = found.split_at(counts.len());
        if beside.is_some() {
            let read = from.iter().zip(code).filter_map(|(part, sum)| part.map(|part| (part, sum)));
            let summed = only.iter().map(|only| only.0).zip(rest);
            if read.chain(summed).any(|(part, sum)| stated[part].2 != sum.text()) { return Err(other.to_string()); }
        }
        let parts = if beside.is_some() {
            // (all of them were held against what was read, or summed, just now)
            stated.iter().map(|(at, bytes, sum)| Some((*at, *bytes, Sum::of(sum)?))).collect::<Option<Vec<Part>>>().ok_or(other)?
        } else if !sums { Vec::new() } else {
            let functions = places.iter().zip(code).map(|(&(_, start, count), &sum)| (start, (count * WIDE) as u64, sum));
            std::iter::once((constants.0, constants.1, rest[0])).chain(functions).collect()
        };
        model.settle(seen, &settled);
        crate::par::mark("settle");
        Ok((model, parts))
    }

    /// Do the pieces of loading, on several threads.
    fn work(&self, output: &[(usize, Host)], work: Vec<Piece>) -> Vec<Done> {
        let limits: Vec<Limits> = self.functions.iter().zip(output).map(|(function, &output)| Limits::of(self, function, output)).collect();
        crate::par::map(work.into_iter(), || (Vec::new(), Certain::default()), |(buffer, certain), piece| {
            let Piece { owner, count, work } = piece;
            // instructions that are there: checked, linked and, while they are at hand, gone
            // through for registers that may be read before they are assigned (a prepared model
            // was settled before it was saved)
            let mut own = |base: usize, code: &mut [Ins]| -> Result<(Loose, Vec<Event>), String> {
                let function = &self.functions[owner];
                limits[owner].inspect(&function.name, base, code)?;
                let loose = link_piece(base as u32, code, count as u32);
                Ok((loose, if self.prepared { Vec::new() } else { scan(function, code, base, count, certain) }))
            };
            (owner, match work {
                Work::Read { source, at, base, places, sum } => (|| {
                    let name = &self.functions[owner].name;
                    let data = source.read(at, (places.len() * WIDE) as u64, name, buffer)?;
                    let (loose, events) = own(base, decode(name, data, places)?)?;
                    Ok((Some(loose), if sum { Sum::bytes(data) } else { Sum::START }, events))
                })(),
                Work::Have { base, code } => own(base, code).map(|(loose, events)| (Some(loose), Sum::START, events)),
                Work::Sum { source, at, bytes } => source.read(at, bytes, "", buffer).map(|data| (None, Sum::bytes(data), Vec::new())),
            })
        })
    }

    /// Put the functions' code in place when its pieces are done, and link what the pieces left.
    /// The first fault of a piece, in their order, is the model's. Per owner of pieces, the sum
    /// of their sums; per function, what settling its pieces left.
    fn fill(&mut self, codes: Vec<Vec<Ins>>, counts: &[usize], done: Vec<Done>) -> Result<(Vec<Sum>, Vec<Vec<Vec<Event>>>), String> {
        let owners = done.iter().map(|(owner, _)| owner + 1).max().unwrap_or(0).max(codes.len());
        let mut loose: Vec<Vec<Loose>> = (0..owners).map(|_| Vec::new()).collect();
        let mut sums: Vec<Vec<Sum>> = vec![Vec::new(); owners];
        let mut seen: Vec<Vec<Vec<Event>>> = vec![Vec::new(); codes.len()];
        for (owner, result) in done {
            let (links, sum, events) = result?;
            if links.is_some() { seen[owner].push(events); }
            loose[owner].extend(links);
            sums[owner].push(sum);
        }
        for (((function, mut code), &count), loose) in self.functions.iter_mut().zip(codes).zip(counts).zip(loose) {
            // every piece of the function was written
            unsafe { code.set_len(count); }
            join(&function.name, &mut code, loose)?;
            function.code = code;
        }
        Ok((sums.into_iter().map(Sum::join).collect(), seen))
    }

    /// The model without its code, from what the file says of it, and per function the output it
    /// may address and whether it may call the host. What the model's entry points to must exist,
    /// and its sizes and run settings be usable; the instructions are held against this (`Limits`).
    fn frame(raw: RawModel, pool: Vec<f64>) -> Result<(Model, Vec<(usize, Host)>), String> {
        let prepared = match &raw.prepared {
            Some(mark) if mark == BUILD => true,
            Some(mark) => return Err(format!("{STALE} ({mark}, this is {BUILD})")),
            None => false,
        };
        let functions = raw.functions.iter().map(|f| Function {
            name: f.name.clone(),
            params: f.params.bytes().collect(),
            nf: f.nf.max(1),
            nb: f.nb.max(1),
            nv: f.nv,
            ret_kind: match f.ret.0.as_str() { "" => 0, "b" => 2, _ => 1 },
            ret: f.ret.1,
            code: Vec::new(),
            made: f.made,
        }).collect();
        // (a model with nothing to settle is settled as it is)
        let settled = raw.parameters.is_empty() && raw.entry.derive.is_none() && raw.entry.limit.is_none();
        let model = Model {
            n_state: raw.n_state,
            n_slot: raw.n_slot,
            given: raw.given.unwrap_or(pool.len()).min(pool.len()),
            values: raw.values,
            origins: raw.origins,
            externals: raw.externals,
            networks: raw.networks,
            pool,
            functions,
            entry: raw.entry,
            run: raw.run,
            records: raw.records,
            slot_names: raw.slot_names.into_iter().map(|n| n.unwrap_or_default()).collect(),
            prepared,
            parameters: raw.parameters,
            closed: raw.closed,
            messages: raw.messages,
            fixed: Vec::new(),
            settled,
        };
        let count = model.functions.len();
        let entry = &model.entry;
        // every use the model makes of a function, with the output that use lets it address (the
        // derivatives, a record's row, one time per unit, nothing for the rest) and whether the loop
        // runs it once at an instant: the start, an action, a unit's protection, sensing and actuation
        let mut uses: Vec<(usize, &'static str, usize, bool)> = vec![(entry.init, "init", 0, true), (entry.evaluate, "evaluate", model.n_state, false), (entry.sync, "sync", 0, false)];
        if entry.reconcile >= 0 { uses.push((entry.reconcile as usize, "reconcile", 0, false)); }
        for (fid, what) in [(entry.accumulate, "accumulate"), (entry.reseed, "reseed")] { uses.extend(fid.map(|fid| (fid, what, 0, false))); }
        if let Some(events) = &entry.events {
            uses.push((events.watch, "the watch", events.change.len(), false));
            uses.extend(events.scheduled.map(|fid| (fid, "the schedule", events.change.len(), false)));
            uses.extend(events.start.map(|fid| (fid, "the start", 0, true)));
            for &fid in &events.change { uses.push((fid, "a change of pattern", model.n_state, false)); }
        }
        for unit in &entry.units {
            uses.push((unit.next, "a unit's next event time", 0, false));
            for fid in [unit.protect, unit.sense, unit.actuate] { uses.push((fid, "a unit", 0, true)); }
        }
        for &fid in &entry.actions { uses.push((fid, "an action", 0, true)); }
        // (run by `fold::settle` alone, before any run: it may not call the host)
        uses.extend(entry.derive.map(|fid| (fid, "the derivation of the parameters", 0, false)));
        uses.extend(entry.limit.map(|fid| (fid, "the step limit", 1, false)));
        for record in &model.records { uses.push((record.fid, "a record", record.width, false)); }
        if let Some(fid) = entry.next_all { uses.push((fid, "the merged next-event function", entry.units.len(), false)); }
        if let Some(fid) = entry.scalar { uses.push((fid, "the scalar derivative", model.n_state, false)); }
        if let Some(stiff) = &entry.stiff {
            // what the engine is made of must fit the model, as everything else read from a file
            let (n, nnz) = (model.n_state, stiff.col.len());
            let rows = stiff.row_start.len() == n + 1 && stiff.row_start[0] == 0 && stiff.row_start[n] == nnz && stiff.row_start.windows(2).all(|pair| pair[0] <= pair[1]);
            let lists = stiff.by_bit.as_ref().is_none_or(|lists| lists.len() == 64 && lists.iter().flatten().all(|&value| (value as usize) < nnz));
            if !rows || !lists || stiff.col.iter().any(|&column| column >= n) || stiff.watch.iter().any(|&slot| slot >= model.n_slot) || stiff.idle.iter().any(|&fid| fid >= count) {
                return Err("the kept stiffness derivation does not fit the model".to_string());
            }
            uses.push((stiff.jacobian, "the Jacobian", n.saturating_add(nnz), false));
        }
        // a function with several uses may address what every one of them gives it, and call the
        // host if every one runs it once; one with none addresses nothing (and never runs)
        let mut output: Vec<Option<(usize, Host)>> = vec![None; count];
        for (fid, what, size, once) in uses {
            if fid >= count { return Err(format!("{what} names function {fid}, and there are {count}")); }
            let host = if once { Host::Once } else { Host::Again(what) };
            output[fid] = Some(match output[fid] {
                None => (size, host),
                Some((before, earlier)) => (before.min(size), if matches!(earlier, Host::Once) { host } else { earlier }),
            });
        }
        let output: Vec<(usize, Host)> = output.into_iter().map(|reach| reach.unwrap_or((0, Host::Unused))).collect();
        // (what the loop never runs: no executor compiles it, and no pass pairs it)
        let idle: Vec<usize> = entry.derive.into_iter().chain(entry.limit).collect();
        // sizes a real model never comes near, and run settings the stepping loop cannot work with
        let limit = 1usize << 28;
        for list in &model.networks { crate::network::Network::of(list).ok_or("a network whose tables do not fit together")?.check(&model.pool)?; }
        if model.externals.iter().filter_map(|external| external.predictive).any(|p| p.layout().is_none_or(|at| at.end > limit)) {
            return Err("a predictive problem whose sizes are not those of one".to_string());
        }
        if model.externals.iter().filter_map(|external| external.schedule).any(|s| s.layout().is_none_or(|at| at.end > limit)) {
            return Err("a switch schedule whose sizes are not those of one".to_string());
        }
        if model.externals.iter().any(|external| external.predictive.is_some() && external.schedule.is_some()) {
            return Err("an external that is two of the kernel's routines".to_string());
        }
        let registers = model.functions.iter().try_fold(0usize, |sum, f| [f.nf, f.nb, f.nv].iter().try_fold(sum, |sum, &n| sum.checked_add(n)));
        if model.n_state > limit || model.n_slot > limit || model.records.iter().any(|r| r.width > limit) || registers.is_none_or(|sum| sum > limit) {
            return Err("a size in the model is beyond any real model".to_string());
        }
        let run = &model.run;
        let positive = |value: f64| value.is_finite() && value > 0.0;
        let adaptive = run.adaptive.as_ref().is_none_or(|a| positive(a.atol + a.rtol) && a.atol >= 0.0 && a.rtol >= 0.0 && positive(a.safety)
            && a.error.is_finite() && a.max_step.is_none_or(|h| h > 0.0) && a.h.is_none_or(positive));
        let events = entry.events.as_ref().is_none_or(|e| e.resolution.is_finite() && e.resolution >= 0.0);
        // (an adaptive run has no fixed step: its `dt` is 0)
        if !(positive(run.dt) || run.adaptive.is_some() && run.dt == 0.0) || !adaptive || !events || !positive(run.output_period) || !run.end.is_finite() || run.end < 0.0
            || !run.time_eps.is_finite() || run.time_eps < 0.0 || run.action_times.iter().any(|t| !t.is_finite())
            || run.action_times.len() != entry.actions.len() {
            return Err("the run settings are not usable".to_string());
        }
        if model.slot_names.len() > model.n_slot { return Err("more slot names than slots".to_string()); }
        if entry.derived.iter().any(|&slot| slot >= model.n_slot) { return Err("a derived slot that the model does not have".to_string()); }
        // a parameter in a slot of the model, with a value it takes; a setting of the run that is one is its value
        for parameter in &model.parameters {
            if parameter.slot >= model.n_slot || parameter.given.is_some_and(|given| given >= model.n_slot) {
                return Err(format!("the parameter {} does not fit the model", parameter.name));
            }
            if !parameter.takes(parameter.value) { return Err(format!("{} is not a value {} takes", parameter.value, parameter.name)); }
        }
        for (parameter, key) in model.parameters.iter().filter_map(|parameter| Some((parameter, parameter.setting.as_deref()?))) {
            if run.setting(key).is_none_or(|setting| setting.to_bits() != parameter.value.to_bits()) {
                return Err(format!("the run's {key} is not the parameter {} it is said to be", parameter.name));
            }
        }
        for function in &model.functions {
            if function.ret_kind == 1 && function.ret >= function.nf || function.ret_kind == 2 && function.ret >= function.nb {
                return Err(format!("{}: result register out of range", function.name));
            }
            let reals = function.params.iter().filter(|&&p| p != b'b').count();
            if reals > function.nf || function.params.len() - reals > function.nb {
                return Err(format!("{}: more parameters than registers", function.name));
            }
        }
        let mut model = model;
        model.entry.idle.extend(idle);
        Ok((model, output))
    }

    /// What a run that ends adds to this model, as it goes into the copy that is kept (`save_beside`);
    /// None if that is nothing. `kept`: what the back end made (its `kept`); `before`:
    /// how many functions the model had before a stiffness engine was attached; `found`: the model
    /// was loaded from a copy, which need not be written again for nothing.
    ///
    /// Some functions stay as the model has them: the Jacobian's, which a kept derivation reads as
    /// it was derived; the derivative, unless its scalar form is there for a later derivation;
    /// and what an engine added whose derivation cannot be kept.
    pub fn keeping(&self, mut kept: Kept, before: usize, found: bool) -> Option<Kept> {
        let jacobian = self.entry.stiff.as_ref().map(|stiff| stiff.jacobian);
        kept.made.retain(|(fid, _)| Some(*fid) != jacobian && (*fid != self.entry.evaluate || self.entry.scalar.is_some()));
        kept.functions = (self.entry.stiff.is_none() && before < self.functions.len()).then_some(before);
        (!found || !kept.made.is_empty()).then_some(kept)
    }

    /// The model in the binary format, for `load`. A prepared model carries this kernel's build mark.
    pub fn save(&self) -> Vec<u8> { self.write(None) }

    /// A prepared model as a copy to keep beside the file it was loaded from, for `beside`. `name`
    /// and `parts` are that file's (`Source::name`, `read`). A function that is still as the file
    /// has it is left there, so the copy holds what preparing made and costs what that takes to
    /// read: a model's prepared copy is worth keeping whatever the model's size. `kept`: what the
    /// run that ends made of the model's functions and found out about them (`Kept`).
    pub fn save_beside(&self, name: &str, parts: &[Part], kept: &Kept) -> Vec<u8> { self.write(Some((name, parts, kept))) }

    /// The model's constants that the passes can have acted on when they made code of the given
    /// functions, which are the model's own, as they came: those the functions name whose value
    /// is zero, one or minus one. Multiplying by such a constant, dividing by it or subtracting
    /// it is replaced with a copy or a negation, and a product with zero is known to be zero
    /// (`opt::number`); nothing else that makes code reads a constant's value, and what the
    /// passes put in themselves is not among the model's constants (`given`). So code made from
    /// these functions is the code that would be made again, bit for bit in what it computes, for
    /// as long as these constants are what they were, whatever the model's other numbers are. (A
    /// constant that becomes zero or one later is no trouble: the code then multiplies by it.)
    fn made_with<'a>(&self, functions: impl Iterator<Item = &'a Function>) -> Vec<u32> {
        let acted_on = |k: &u32| self.pool.get(*k as usize).is_some_and(|value| *value == 0.0 || value.abs() == 1.0);
        let mut named: Vec<u32> = functions.flat_map(|function| &function.code).flat_map(|i| {
            let operands = i.operands();
            ASKS[i.op as usize].iter().zip(operands).filter(|(ask, _)| matches!(ask, Ask::Constant)).map(|(_, operand)| operand as u32).collect::<Vec<u32>>()
        }).filter(|&k| (k as usize) < self.given).filter(acted_on).chain(self.values.iter().copied()).collect();
        named.sort_unstable();
        named.dedup();
        named
    }

    fn write(&self, beside: Option<(&str, &[Part], &Kept)>) -> Vec<u8> {
        let parts = beside.map_or(&[][..], |(_, parts, _)| parts);
        // the functions as they are written: one that a run made in place of the model's own
        let count = beside.and_then(|(_, _, kept)| kept.functions).unwrap_or(self.functions.len());
        let mut written: Vec<&Function> = self.functions[..count].iter().collect();
        for (fid, function) in beside.iter().flat_map(|(_, _, kept)| &kept.made) { if let Some(place) = written.get_mut(*fid) { *place = function; } }
        // (what a derivation left behind that nothing runs is in a copy in name only: such
        // functions may address what no function of a model may)
        let idle = self.entry.stiff.iter().filter(|_| beside.is_some()).flat_map(|stiff| &stiff.idle).filter(|&&fid| fid < count);
        let hollow: Vec<(usize, Function)> = idle.map(|&fid| (fid, Function { code: Vec::new(), ..self.functions[fid].clone() })).collect();
        for (fid, function) in &hollow { written[*fid] = function; }
        let written = &written;
        // Which functions are as their part of the file is (the first part is the constants): those
        // of the same length whose bytes sum to the same.
        let length = |fid: usize| (written[fid].code.len() * WIDE) as u64;
        let own = |fid: usize| parts.get(fid + 1).filter(|part| part.1 == length(fid));
        let work: Vec<(usize, &[Ins])> = (0..written.len()).filter(|&fid| own(fid).is_some())
            .flat_map(|fid| written[fid].code.chunks(PIECE).map(move |code| (fid, code))).collect();
        let sums = crate::par::map(work.into_iter(), || (), |_, (fid, code)| (fid, Sum::code(code)));
        let from = |fid: usize| own(fid).filter(|part| part.2 == Sum::join(sums.iter().filter(|sum| sum.0 == fid).map(|sum| sum.1))).map(|_| fid + 1);
        let functions: Vec<serde_json::Value> = written.iter().enumerate().map(|(fid, f)| {
            let mut function = serde_json::json!({
                "name": f.name, "params": String::from_utf8_lossy(&f.params), "nf": f.nf, "nb": f.nb, "nv": f.nv,
                "ret": [match f.ret_kind { 1 => "f", 2 => "b", _ => "" }, f.ret], "code_len": f.code.len() * ops::WIDTH,
            });
            if let Some(part) = from(fid) { function["from"] = part.into(); }
            if f.made { function["made"] = true.into(); }
            function
        }).collect();
        let mut header = serde_json::json!({
            "n_state": self.n_state, "n_slot": self.n_slot, "pool_count": self.pool.len(), "given": self.given, "functions": functions,
            "entry": self.entry, "run": self.run, "records": self.records, "slot_names": self.slot_names,
            "prepared": if self.prepared { Some(BUILD) } else { None },
        });
        if !self.externals.is_empty() { header["externals"] = serde_json::json!(self.externals); }
        for (key, value) in [("parameters", serde_json::json!(self.parameters)), ("closed", serde_json::json!(self.closed)), ("messages", serde_json::json!(self.messages))] {
            if value.as_array().is_some_and(|list| !list.is_empty()) { header[key] = value; }
        }
        if let Some((name, parts, kept)) = beside {
            header["of"] = name.into();
            header["source"] = parts.iter().map(|&(at, bytes, sum)| serde_json::json!([at, bytes, sum.text()])).collect();
            // The constants of the file that the copy's own code was made with: by the functions
            // made in this run, and the derivative when its derivation is kept, as the model has
            // them (it has its own until a copy is written); with those of the copy it came from.
            let replaced = kept.made.iter().filter_map(|(fid, _)| self.functions.get(*fid));
            let derived = self.entry.stiff.iter().filter_map(|_| self.functions.get(self.entry.evaluate)).filter(|function| !function.made);
            header["values"] = self.made_with(replaced.chain(derived)).into();
            let origins: Vec<&(usize, [u64; 2])> = kept.origins.iter().chain(self.origins.iter().filter(|old| !kept.origins.iter().any(|new| new.0 == old.0))).collect();
            header["origins"] = serde_json::json!(origins);
            // (what points at a function that is not written is not in the copy)
            if self.entry.scalar.is_some_and(|fid| fid >= count) { header["entry"]["scalar"] = serde_json::Value::Null; }
            if self.entry.stiff.as_ref().is_some_and(|stiff| stiff.jacobian >= count) { header["entry"]["stiff"] = serde_json::Value::Null; }
        }
        let header = serde_json::to_vec(&header).expect("header");
        let inside = |fid: &usize| from(*fid).is_none();
        let instructions: usize = (0..written.len()).filter(inside).map(|fid| written[fid].code.len()).sum();
        let mut out = Vec::with_capacity(32 + header.len() + 8 * self.pool.len() + WIDE * instructions);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        while out.len() % 8 != 0 { out.push(0); }
        for value in &self.pool { out.extend_from_slice(&value.to_le_bytes()); }
        for fid in (0..written.len()).filter(inside) {
            // (an instruction at a time: the output grows once for six integers)
            for i in &written[fid].code { out.extend_from_slice(&bytes(i)); }
        }
        out
    }

    /// A register read on some path before anything was assigned to it would hold zero in compiled
    /// code and a leftover in the interpreter: give such registers an explicit zero at entry.
    /// `seen`: per function, what going through its pieces left (`scan`). A prepared model was
    /// settled before it was saved.
    /// Every NETWORK made instructions (`network::code`) and every CALLF put in place: the arguments moved into the
    /// called function's parameters, its code (its registers numbered after the caller's) in a block that a RET of it
    /// leaves, its results moved out (`Placing`). Made from each function's own code, the called functions' put in
    /// place where they are met: nothing is made twice. What runs the model never meets a call. A function that is
    /// only called, and has no use of its own, is left without code: nothing compiles or optimizes it. (On one
    /// thread: tried side by side (`par::map`), starting threads cost more than the copying they took over.)
    ///
    /// Nothing is checked again as a whole: each part was checked as it was read (a called function with its own
    /// limits), the registers of a copy are counted by construction, and the two things a called function's limits
    /// do not cover are held where it is put in place: it calls the host only where its caller may (`Host`), and it
    /// addresses no more of the output than its caller has. Nor scanned again: a called function is settled before
    /// it is put in place, so its copy assigns each of its registers before reading it; the caller was scanned with
    /// a call reading its arguments and assigning its results (`scan`), which is what the copy does. Hands back
    /// which functions it settled.
    fn inline(&mut self, seen: &mut [Vec<Vec<Event>>], output: &[(usize, Host)]) -> Result<Vec<bool>, String> {
        let count = self.functions.len();
        let mut settled = vec![false; count];
        let calls = |f: &Function| f.code.iter().any(|i| i.op as i64 == ops::CALLF || i.op as i64 == ops::NETWORK);
        if self.prepared || !self.functions.iter().any(calls) { return Ok(settled); }
        crate::par::mark("pieces read, checked");
        let mut called = vec![false; count];
        for function in &self.functions {
            for i in function.code.iter().filter(|i| i.op as i64 == ops::CALLF) {
                if i.a as u32 as usize >= count { return Err(format!("{} calls function {}, and there are {count}", function.name, i.a)); }
                called[i.a as usize] = true;
            }
        }
        let zero = self.zero();
        for fid in (0..count).filter(|&fid| called[fid]) {
            settle_function(&mut self.functions[fid], std::mem::take(&mut seen[fid]), zero, &mut Certain::default());
            settled[fid] = true;
        }
        let functions: &[Function] = &self.functions;
        // (a function that is only called is not made: it is left without code below)
        let only_called = |fid: usize| called[fid] && matches!(output[fid].1, Host::Unused);
        // how long each function's code is with its calls in place (its networks' instructions aside): room for it
        let mut length: Vec<Option<usize>> = vec![None; count];
        fn long(functions: &[Function], length: &mut [Option<usize>], fid: usize, depth: usize) -> usize {
            if let Some(known) = length[fid] { return known; }
            // (a call of itself is refused while the code is made; here it only must not go on for ever)
            if depth > functions.len() { return 0; }
            let calls = functions[fid].code.iter().filter(|i| i.op as i64 == ops::CALLF);
            let more: usize = calls.map(|i| (i.c + i.e) as u32 as usize + 2 + long(functions, length, i.a as usize, depth + 1)).fold(0, usize::saturating_add);
            *length[fid].insert(functions[fid].code.len().saturating_add(more))
        }
        let order: Vec<usize> = (0..count).filter(|&fid| calls(&functions[fid]) && !only_called(fid)).collect();
        let made: Vec<(usize, usize)> = order.iter().map(|&fid| (fid, long(functions, &mut length, fid, 0).min(NONE as usize))).collect();
        // (the functions side by side: each is made from the others' code as it came)
        let networks = &self.networks;
        let made = made.into_iter().map(|(fid, room)| -> Result<Placing, String> {
            let caller = &functions[fid];
            let mut placing = Placing { functions, networks, output, code: Vec::with_capacity(room), nf: caller.nf, nb: caller.nb, stops: Vec::new() };
            placing.put(fid, fid, &mut vec![fid], "", (0, 0))?;
            if placing.nf.max(placing.nb) > 1 << 28 { return Err(format!("{}: more registers than any real model has, with its calls in place", caller.name)); }
            link(&caller.name, &mut placing.code)?;
            Ok(placing)
        }).collect::<Vec<_>>();
        // a stop inside a called function: a message of the model that says inside what (`INSIDE`), one per place
        // and message, in the order the functions are made
        // (a few: no table to look them up in)
        let mut there: Vec<(String, i32, i32)> = Vec::new();
        let made = made.into_iter().map(|placing| placing.map(|p| (p.code, p.nf, p.nb, p.stops))).collect::<Result<Vec<_>, String>>()?;
        for (fid, (mut code, nf, nb, stops)) in order.into_iter().zip(made) {
            for (at, inside, stop) in stops {
                let Some(message) = usize::try_from(stop).ok().and_then(|k| self.messages.get(k)) else { continue };
                let message = format!("{inside}{INSIDE}{message}");
                code[at].a = match there.iter().find(|(place, code, _)| *place == inside && *code == stop) {
                    Some(&(_, _, made)) => made,
                    None => {
                        self.messages.push(message);
                        there.push((inside, stop, self.messages.len() as i32 - 1));
                        self.messages.len() as i32 - 1
                    }
                };
            }
            (self.functions[fid].code, self.functions[fid].nf, self.functions[fid].nb) = (code, nf, nb);
        }
        crate::par::mark("calls put in place");
        for fid in 0..count {
            if only_called(fid) {
                self.functions[fid].code.clear();
                (seen[fid], settled[fid]) = (Vec::new(), false);
            }
        }
        Ok(settled)
    }

    /// Where `value` 0 is among the constants, put there if it is not.
    fn zero(&mut self) -> usize {
        match self.pool.iter().position(|v| v.to_bits() == 0) {
            Some(index) => index,
            None => { self.pool.push(0.0); self.pool.len() - 1 }
        }
    }

    fn settle(&mut self, seen: Vec<Vec<Vec<Event>>>, settled: &[bool]) {
        if self.prepared { return; }
        let zero = self.zero();
        let mut certain = Certain::default();
        for ((function, pieces), &done) in self.functions.iter_mut().zip(seen).zip(settled) {
            if !done { settle_function(function, pieces, zero, &mut certain); }
        }
    }
}

/// In a message of the model, what comes before it is the functions put in place a stop is inside ("sync →
/// network_s7"), outermost first; the caller's name goes in front of it (`Model::stop`).
pub const INSIDE: char = '\u{1f}';

/// Registers a function may read before it assigns them (`pieces`: what `scan` found) set to zero where it begins.
fn settle_function(function: &mut Function, pieces: Vec<Vec<Event>>, zero: usize, certain: &mut Certain) {
    let reads = match pieces.len() {
        // (a function without instructions still hands back its result register)
        0 => scan(function, &[], 0, 0, certain),
        1 => pieces.into_iter().flatten().collect(),
        _ => replay(function, &pieces, certain),
    };
    let Some(doubtful) = unsettled(function, &reads) else { return };
    let need = followed(function, &doubtful);
    if need.iter().all(|list| list.is_empty()) { return; }
    let ins = |op: i64, a: usize, b: usize, c: usize| Ins { op: op as u8, a: a as i32, b: b as i32, c: c as i32, d: 0, e: 0, target: 0 };
    let zeros = need[0].iter().map(|&r| ins(ops::CONST, r, zero, 0)).chain(need[1].iter().map(|&r| ins(ops::BCONST, r, 0, 0)))
        .chain(need[2].iter().map(|&r| ins(ops::VCONST, r, zero, zero))).collect::<Vec<_>>();
    function.code.splice(0..0, zeros);
    link(&function.name, &mut function.code).expect("link");
}

/// Per opcode and operand: which of the caller's registers come before a called function's where its code is put
/// in place (`place`): 1 its f64 registers, 2 its bool registers, 0 none (the operand is no register).
static RENUMBER: [[u8; 5]; 256] = {
    let mut by = [[0u8; 5]; 256];
    let mut op = 0;
    while op < ops::ROLES.len() {
        let roles = ops::ROLES[op].as_bytes();
        let mut k = 0;
        while k < roles.len() {
            by[op][k] = match roles[k] { b'F' | b'f' => 1, b'B' | b'b' => 2, _ => 0 };
            k += 1;
        }
        op += 1;
    }
    by
};

/// A function's code being made with its calls in place and its networks made instructions (`Model::inline`).
struct Placing<'a> {
    functions: &'a [Function],
    networks: &'a [Vec<u32>],
    output: &'a [(usize, Host)],
    /// the stops inside called functions: where in the code, the functions put in place it is inside, its code
    stops: Vec<(usize, String, i32)>,
    /// the code so far, and the registers it has
    code: Vec<Ins>,
    nf: usize,
    nb: usize,
}

impl<'a> Placing<'a> {
    /// The code of function `fid` put into `top`'s, with its registers `shift` (f64, bool) after the caller's (none
    /// for `top` itself); `inside` the functions put in place that it is inside ("" for `top`); `on` the functions on
    /// the way to it (a call of one of them is a call of itself).
    fn put(&mut self, top: usize, fid: usize, on: &mut Vec<usize>, inside: &str, (shift_f, shift_b): (usize, usize)) -> Result<(), String> {
        let functions: &'a [Function] = self.functions;
        let function = &functions[fid];
        let (own, outputs, host) = (function.nf, self.output[top].0, self.output[top].1);
        // what the callee's own limits do not cover: how much of the output there is, where the host may be called
        let wider = top != fid && self.output[fid].0 > outputs;
        let within = |first: i64, count: i64| first >= 0 && count >= 0 && (first + count) as usize <= own;
        let plain = |op: i64, a: usize, b: usize| Ins::new(op, [a as i32, b as i32, 0, 0, 0]);
        let shift = [0, shift_f as i32, shift_b as i32, 0];
        // (the memory spaces: the slots, the state, the output)
        const OUT: i32 = 2;
        // (how many constructs of a called function's code are open: a RET leaves them all and the block)
        let mut depth = 0;
        let code = &function.code;
        let mut at = 0;
        while at < code.len() {
            // the run up to the next call or network: as it is in `top`'s own code, else numbered after the caller's
            let end = code[at..].iter().position(|i| i.op as i64 == ops::CALLF || i.op as i64 == ops::NETWORK).map_or(code.len(), |p| at + p);
            if top == fid {
                self.code.extend_from_slice(&code[at..end]);
            } else {
                for (at, j) in code.iter().enumerate().take(end).skip(at) {
                    let mut copy = *j;
                    let by = &RENUMBER[j.op as usize];
                    let shifted = |k: usize| shift[(by[k] & 3) as usize];
                    (copy.a, copy.b, copy.c, copy.d, copy.e) = (j.a + shifted(0), j.b + shifted(1), j.c + shifted(2), j.d + shifted(3), j.e + shifted(4));
                    if CONTROL[j.op as usize] || j.op as i64 == ops::CALL || j.op as i64 == ops::TRAP || wider {
                        match j.op as i64 {
                            ops::RET => copy = plain(ops::BR, depth, 0),
                            ops::BLOCK | ops::LOOP | ops::IF => depth += 1,
                            ops::END => depth -= 1,
                            ops::TRAP => self.stops.push((self.code.len(), inside.to_string(), j.a)),
                            ops::CALL => if let Host::Again(what) = host {
                                return Err(format!("{} instruction {at}: a call of the host's function in {what}, which the loop runs more than once at an instant", function.name));
                            },
                            _ => {}
                        }
                        if wider && j.site().is_some_and(|(_, space, first, count)| space == OUT && first as i64 + count as i64 > outputs as i64) {
                            let caller = &functions[top].name;
                            return Err(format!("{caller}: {} addresses more of the output than {caller} has", function.name));
                        }
                    }
                    self.code.push(copy);
                }
            }
            if end == code.len() { break; }
            let j = &code[end];
            at = end + 1;
            let [k, a, n, r, m] = j.operands().map(|x| x as i64);
            if j.op as i64 == ops::NETWORK {
                let network = usize::try_from(k).ok().and_then(|k| self.networks.get(k)).and_then(|list| crate::network::Network::of(list));
                let Some(network) = network.filter(|net| n as usize == 1 + net.inputs && m as usize == net.outputs && within(a, n) && within(r, m)) else {
                    return Err(format!("{}: a network call that does not fit it", function.name));
                };
                crate::network::code(&network, a as usize + shift_f, r as usize + shift_f, self.nf, self.nb, &mut self.code);
                let (f, b) = network.registers();
                (self.nf, self.nb) = (self.nf + f, self.nb + b);
                continue;
            }
            let callee = &functions[k as usize];
            let fits = n as usize == callee.params.len() && callee.params.iter().all(|&kind| kind == b'f') && callee.nv == 0
                && within(a, n) && within(r, m) && (m == 0 || (callee.ret_kind == 1 && (callee.ret + m as usize) <= callee.nf));
            if on.contains(&(k as usize)) { return Err(format!("{} calls itself", callee.name)); }
            if !fits { return Err(format!("{}: a call of {} that does not fit it", function.name, callee.name)); }
            let (base_f, base_b) = (self.nf, self.nb);
            (self.nf, self.nb) = (self.nf + callee.nf, self.nb + callee.nb);
            self.code.push(plain(ops::BLOCK, 0, 0));
            for x in 0..n as usize { self.code.push(plain(ops::MOV, base_f + x, a as usize + shift_f + x)); }
            on.push(k as usize);
            let path = if inside.is_empty() { callee.name.clone() } else { format!("{inside} → {}", callee.name) };
            self.put(top, k as usize, on, &path, (base_f, base_b))?;
            on.pop();
            self.code.push(plain(ops::END, 0, 0));
            for x in 0..m as usize { self.code.push(plain(ops::MOV, r as usize + shift_f + x, base_f + callee.ret + x)); }
            // (an instruction's place in its function is kept in 32 bits, as a file's are: `NONE`)
            if self.code.len() >= NONE as usize { return Err(format!("{}: too long with its calls in place", functions[top].name)); }
        }
        Ok(())
    }
}

/// Where `value` is among the constants the kernel has put after the model's own (those from
/// `given` on): put there now if it is not. Never one of the model's own: code that a pass or a
/// derivation makes must not depend on what the model's numbers happen to be.
pub fn own_constant(pool: &mut Vec<f64>, given: usize, value: f64) -> usize {
    match pool[given..].iter().position(|v| v.to_bits() == value.to_bits()) {
        Some(index) => given + index,
        None => { pool.push(value); pool.len() - 1 }
    }
}

/// How the error for a prepared model from another kernel build starts.
pub const STALE: &str = "prepared by another kernel build";

/// Per opcode, the operands that are registers, as (operand, kind: f64, bool, vector): those read
/// (the first `read` of `reads`) and those assigned.
#[derive(Clone, Copy)]
struct Uses { reads: [(u8, u8); 4], read: u8, writes: [(u8, u8); 2], written: u8 }

static USES: [Uses; ops::ROLES.len()] = {
    let mut uses = [Uses { reads: [(0, 0); 4], read: 0, writes: [(0, 0); 2], written: 0 }; ops::ROLES.len()];
    let mut op = 0;
    while op < uses.len() {
        let roles = ops::ROLES[op].as_bytes();
        let mut k = 0;
        while k < roles.len() {
            let kind = match roles[k] { b'f' | b'F' => 0, b'b' | b'B' => 1, _ => 2 };
            if matches!(roles[k], b'f' | b'b' | b'v') {
                uses[op].reads[uses[op].read as usize] = (k as u8, kind);
                uses[op].read += 1;
            } else if matches!(roles[k], b'F' | b'B' | b'V') {
                uses[op].writes[uses[op].written as usize] = (k as u8, kind);
                uses[op].written += 1;
            }
            k += 1;
        }
        op += 1;
    }
    uses
};

/// Per opcode of a plain instruction (one that assigns its first operand, a register, reads its
/// second and third if they are registers, and does nothing else `scan` cares for): the kinds
/// of the three operands, 3 for one that is no register, and a 1. Zeros for every other opcode.
const PLAIN: [[u8; 4]; ops::ROLES.len()] = {
    /// The kind of register an operand is by its role (f64, bool, vector), 3 if it is none; and whether it is assigned.
    const fn register(roles: &[u8], k: usize) -> (u8, bool) {
        if k >= roles.len() { return (3, false); }
        match roles[k] { b'f' => (0, false), b'b' => (1, false), b'v' => (2, false), b'F' => (0, true), b'B' => (1, true), b'V' => (2, true), _ => (3, false) }
    }
    let mut plain = [[0; 4]; ops::ROLES.len()];
    let mut op = 0;
    while op < plain.len() {
        let roles = ops::ROLES[op].as_bytes();
        let (a, b, c) = (register(roles, 0), register(roles, 1), register(roles, 2));
        if !CONTROL[op] && a.1 && !b.1 && !c.1 && register(roles, 3).0 == 3 && register(roles, 4).0 == 3 { plain[op] = [a.0, b.0, c.0, 1]; }
        op += 1;
    }
    plain
};

/// The registers a function may read before assigning them, per kind: f64, bool, vector.
#[cfg(test)]
fn unassigned(function: &Function) -> [Vec<usize>; 3] {
    let reads = scan(function, &function.code, 0, function.code.len(), &mut Certain::default());
    unsettled(function, &reads).map_or_else(Default::default, |doubtful| followed(function, &doubtful))
}

/// What `scan` and `replay` keep of a function while they go through it: which registers are
/// certain to be assigned at this point, as far as that shows without following paths.
///
/// Certain is an assignment earlier in the same arm of a construct or in one around it: control
/// enters an arm at its start only, and what is nested later in it through the arm. For what
/// follows a construct, its own assignments count
/// - of a LOOP all: it is left at its end only;
/// - of a BLOCK those before the first branch to its end, which come before every way out;
/// - of an IF with an ELSE, if no branch goes to its end, those made in both arms.
/// A front end assigns nearly every register so before its uses; only a register read without
/// such an assignment needs its paths followed (`followed`).
#[derive(Default)]
struct Certain {
    /// per register (the three kinds in one row), and after them a place that always counts as
    /// assigned, for the operands of a plain instruction that are no registers
    set: Vec<bool>,
    /// What is assigned at this point, in the order it came to be; an open construct's are those
    /// from its `first` on. The first arm's of an IF stay to its end, no longer counted as assigned.
    log: Vec<u32>,
    open: Vec<Scope>,
}

/// An open construct: its opcode; where in the log its own assignments start, those of its
/// second arm, and those that came after the first branch to its end.
struct Scope { op: u8, first: usize, second: Option<usize>, left: Option<usize> }

/// What a piece of a function leaves for when the pieces before it are known (`scan`), in its
/// order: registers read that the piece did not assign, registers assigned outside every
/// construct the piece opened, and the constructs: opened and not closed in the piece, an ELSE
/// or END of one opened before it, a branch to one (counted outwards from the innermost of them).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Event { Read(u32), Assign(u32), Open(u8), Else, End, Leave(u32) }

impl Certain {
    /// Begin on a function with `registers` registers, none of them assigned.
    fn start(&mut self, registers: usize) {
        if let Some(last) = self.set.last_mut() { *last = false; }
        self.set.resize(registers + 1, false);
        self.set[registers] = true;
    }

    /// Whether the register was not assigned before.
    #[inline(always)]
    fn assign(&mut self, register: usize) -> bool {
        let new = !std::mem::replace(&mut self.set[register], true);
        if new { self.log.push(register as u32); }
        new
    }

    fn begin(&mut self, op: u8) { self.open.push(Scope { op, first: self.log.len(), second: None, left: None }); }

    fn turn(&mut self) {
        let scope = self.open.last_mut().expect("a linked function");
        for &register in &self.log[scope.first..] { self.set[register as usize] = false; }
        scope.second = Some(self.log.len());
    }

    /// The innermost construct ends; where in the log what stays assigned of it starts.
    fn end(&mut self) -> usize {
        let (scope, log, set) = (self.open.pop().expect("a linked function"), &mut self.log, &mut self.set);
        let end = log.len();
        // where what stays assigned ends: the rest is no longer
        let stays = match (scope.op as i64, scope.second, scope.left) {
            (ops::LOOP, ..) => end,
            (ops::BLOCK, _, left) => left.unwrap_or(end),
            (_, Some(second), None) => {
                // the first arm's that are counted as assigned were assigned by the second too
                for at in scope.first..second {
                    let register = log[at];
                    if std::mem::replace(&mut set[register as usize], false) { log.push(register); }
                }
                for &register in &log[second..end] { set[register as usize] = false; }
                for &register in &log[end..] { set[register as usize] = true; }
                log.copy_within(end.., scope.first);
                log.truncate(scope.first + log.len() - end);
                log.len()
            }
            _ => scope.first,
        };
        for &register in &log[stays..] { set[register as usize] = false; }
        log.truncate(stays);
        scope.first
    }

    /// A branch to the end of the construct `depth` out from the innermost.
    fn leave(&mut self, depth: usize) {
        let to = self.open.len().wrapping_sub(1).wrapping_sub(depth);
        // (where that construct's own assignments end for now)
        let own = self.open.get(to.wrapping_add(1)).map_or(self.log.len(), |inner| inner.first);
        if let Some(scope) = self.open.get_mut(to) { scope.left.get_or_insert(own); }
    }

    /// Nothing is assigned any more, and no construct open.
    fn clear(&mut self) {
        for &register in &self.log { self.set[register as usize] = false; }
        self.log.clear();
        self.open.clear();
    }
}

/// Where the registers of each kind start when the three kinds are in one row, and their number.
fn row(function: &Function) -> [usize; 4] { [0, function.nf, function.nf + function.nb, function.nf + function.nb + function.nv] }

/// The parameters' places in that row: they arrive in the first registers of their kind, in order.
fn parameters(function: &Function) -> impl Iterator<Item = usize> + '_ {
    function.params.iter().enumerate().map(|(k, parameter)| {
        let before = function.params[..k].iter().filter(|&&p| (p == b'b') == (*parameter == b'b')).count();
        row(function)[(*parameter == b'b') as usize] + before
    })
}

/// Go through `code`, the instructions from `base` on of a function of `count`. If they are all of it: the registers read
/// somewhere without an assignment that is certain to come first (see `Certain`), each as a
/// `Read`. If they are a `piece` of it: what cannot be said without the pieces before
/// (`replay` says it): a register the piece did not assign may have been assigned before it, a
/// construct it did not open decides at its end what of the piece's assignments stays, and what
/// the piece leaves assigned and open is the next piece's start. A long function's pieces are
/// gone through on several threads.
fn scan(function: &Function, code: &[Ins], base: usize, count: usize, certain: &mut Certain) -> Vec<Event> {
    let (piece, last) = (code.len() < count, base + code.len() == count);
    let first = row(function);
    certain.start(first[3]);
    let mut events = Vec::new();
    if !piece { for register in parameters(function) { certain.assign(register); } }
    // the result register is read when the function ends, wherever that is
    let result = match function.ret_kind { 1 => Some(function.ret), 2 => Some(first[1] + function.ret), _ => None };
    for i in code {
        // most instructions are plain: the same few steps for each, whatever it is
        let plain = &PLAIN[i.op as usize];
        if plain[3] != 0 {
            // (a kind is 0 to 3, which is said again here so that it need not be looked at when it is used)
            let place = |kind: u8, value: i32| first[(kind & 3) as usize] + (value as u32 & [u32::MAX, u32::MAX, u32::MAX, 0][(kind & 3) as usize]) as usize;
            let (b, c) = (place(plain[1], i.b), place(plain[2], i.c));
            if !(certain.set[b] & certain.set[c]) { for register in [b, c] { if !certain.set[register] { events.push(Event::Read(register as u32)); } } }
            let a = place(plain[0], i.a);
            if certain.assign(a) && piece && certain.open.is_empty() { events.push(Event::Assign(a as u32)); }
            continue;
        }
        if matches!(i.op as i64, ops::CALLF | ops::NETWORK) {
            // a call reads its arguments and assigns its results (registers a .. a+n, r .. r+m; those out of range are
            // refused where the call is put in place)
            let [_, a, n, r, m] = i.operands().map(|x| x as u32 as usize);
            let (arguments, results) = (a..a.saturating_add(n).min(function.nf), r..r.saturating_add(m).min(function.nf));
            for register in arguments { if !certain.set[register] { events.push(Event::Read(register as u32)); } }
            for register in results { if certain.assign(register) && piece && certain.open.is_empty() { events.push(Event::Assign(register as u32)); } }
            continue;
        }
        if !CONTROL[i.op as usize] {
            let values = i.operands();
            for &(operand, kind) in i.reads() {
                let register = first[kind as usize] + values[operand as usize] as usize;
                if !certain.set[register] { events.push(Event::Read(register as u32)); }
            }
            for &(operand, kind) in i.writes() {
                let register = first[kind as usize] + values[operand as usize] as usize;
                if certain.assign(register) && piece && certain.open.is_empty() { events.push(Event::Assign(register as u32)); }
            }
            continue;
        }
        // (the only registers control instructions name: the conditions of IF and BRIF)
        const { assert!(matches!(ops::ROLES[ops::IF as usize].as_bytes(), b"b") && matches!(ops::ROLES[ops::BRIF as usize].as_bytes(), b"nb")) };
        let condition = |certain: &Certain, events: &mut Vec<Event>, register: i32| {
            if !certain.set[first[1] + register as usize] { events.push(Event::Read((first[1] + register as usize) as u32)); }
        };
        match i.op as i64 {
            ops::IF | ops::BLOCK | ops::LOOP => {
                if i.op as i64 == ops::IF { condition(certain, &mut events, i.a); }
                certain.begin(i.op);
            }
            // of a construct opened before the piece: what the piece has assigned so far was
            // assigned in that construct, which alone knows what of it stays
            ops::ELSE | ops::END if certain.open.is_empty() => {
                certain.clear();
                events.push(if i.op as i64 == ops::ELSE { Event::Else } else { Event::End });
            }
            ops::ELSE => certain.turn(),
            ops::END => {
                let stays = certain.end();
                if piece && certain.open.is_empty() { events.extend(certain.log[stays..].iter().map(|&register| Event::Assign(register))); }
            }
            ops::BR | ops::BRIF => {
                if i.op as i64 == ops::BRIF { condition(certain, &mut events, i.b); }
                let (depth, open) = (i.a as usize, certain.open.len());
                if depth < open { certain.leave(depth); } else if piece { events.push(Event::Leave((depth - open).min(u32::MAX as usize) as u32)); }
            }
            _ => if let Some(register) = result { if !certain.set[register] { events.push(Event::Read(register as u32)); } }
        }
    }
    if last { if let Some(register) = result { if !certain.set[register] { events.push(Event::Read(register as u32)); } } }
    // What the piece leaves open, for the pieces after it: each construct with what is assigned in
    // it, in the order it came to be, the ELSE and the first branch to its end where they were.
    let Certain { log, open, .. } = &*certain;
    for (k, scope) in open.iter().enumerate() {
        events.push(Event::Open(scope.op));
        let end = open.get(k + 1).map_or(log.len(), |inner| inner.first);
        for at in scope.first..=end {
            if scope.second == Some(at) { events.push(Event::Else); }
            if scope.left == Some(at) { events.push(Event::Leave(0)); }
            if at < end { events.push(Event::Assign(log[at])); }
        }
    }
    certain.clear();
    events
}

/// What the pieces of a function left (`scan`), gone through in their order: the registers that
/// are read without an assignment that is certain to come first, each as a `Read`.
fn replay(function: &Function, pieces: &[Vec<Event>], certain: &mut Certain) -> Vec<Event> {
    certain.start(row(function)[3]);
    for register in parameters(function) { certain.assign(register); }
    let mut reads = Vec::new();
    for &event in pieces.iter().flatten() {
        match event {
            Event::Read(register) => if !certain.set[register as usize] { reads.push(event); }
            Event::Assign(register) => { certain.assign(register as usize); }
            Event::Open(op) => certain.begin(op),
            Event::Else => certain.turn(),
            Event::End => { certain.end(); }
            Event::Leave(depth) => certain.leave(depth as usize),
        }
    }
    certain.clear();
    reads
}

/// The registers that `reads` name, marked per kind; None if there are none.
fn unsettled(function: &Function, reads: &[Event]) -> Option<[Vec<bool>; 3]> {
    if reads.is_empty() { return None; }
    let first = row(function);
    let mut doubtful = vec![false; first[3]];
    for event in reads { if let Event::Read(register) = event { doubtful[*register as usize] = true; } }
    Some([doubtful[..first[1]].to_vec(), doubtful[first[1]..first[2]].to_vec(), doubtful[first[2]..].to_vec()])
}

/// Of the registers marked in `doubtful`, those a function may read before assigning them, by
/// following what every path assigns.
fn followed(function: &Function, doubtful: &[Vec<bool>; 3]) -> [Vec<usize>; 3] {
    #[derive(Default)]
    struct Frame {
        is_loop: bool,
        is_if: bool,
        saw_else: bool,
        // whether control can come to the construct at all
        alive: bool,
        // where in `log` this construct's part starts
        base: usize,
        // for each way out of the construct seen so far (a branch, the end of the first arm):
        // what that path assigned inside it
        ways: Vec<Vec<(u8, usize)>>,
    }
    let mut set: [Vec<bool>; 3] = [vec![false; function.nf], vec![false; function.nb], vec![false; function.nv]];
    for register in parameters(function) { if register < function.nf { set[0][register] = true; } else { set[1][register - function.nf] = true; } }
    let mut need: [Vec<usize>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    // the open constructs, and the registers first assigned on the current path, as (kind,
    // register), in the order it happened: each open construct's are those from its `base` on
    let mut frames: Vec<Frame> = Vec::new();
    let mut log: Vec<(u8, usize)> = Vec::new();
    // for the end of a construct: what the path that reaches it assigned inside; per register, the
    // ways out that assigned it, and the last way counted (numbered from 1 through the function)
    let mut last: Vec<(u8, usize)> = Vec::new();
    let mut times: [Vec<u32>; 3] = [vec![0; function.nf], vec![0; function.nb], vec![0; function.nv]];
    let mut counted = times.clone();
    let mut ways = 0u32;
    let mut reachable = true;
    // the result register is read when the function ends, wherever that is
    let result = match function.ret_kind { 1 => Some((0usize, function.ret)), 2 => Some((1, function.ret)), _ => None }.filter(|&(k, r)| doubtful[k][r]);
    let mut result_unset = false;
    for i in &function.code {
        let op = i.op as i64;
        if reachable && op == ops::RET { if let Some((k, r)) = result { if !set[k][r] { result_unset = true; } } }
        match op {
            ops::IF | ops::BLOCK | ops::LOOP => {
                if reachable && op == ops::IF && doubtful[1][i.a as usize] && !set[1][i.a as usize] { need[1].push(i.a as usize); set[1][i.a as usize] = true; }
                frames.push(Frame { is_loop: op == ops::LOOP, is_if: op == ops::IF, alive: reachable, base: log.len(), ..Default::default() });
                continue;
            }
            ops::ELSE => {
                let frame = frames.last_mut().unwrap();
                let first: Vec<(u8, usize)> = log.drain(frame.base..).collect();
                for &(k, r) in &first { set[k as usize][r] = false; }
                if reachable { frame.ways.push(first); }
                frame.saw_else = true;
                // the other arm is come to whenever the construct is
                reachable = frame.alive;
                continue;
            }
            ops::END => {
                let frame = frames.pop().unwrap();
                last.clear();
                last.extend(log.drain(frame.base..));
                for &(k, r) in &last { set[k as usize][r] = false; }
                // the ways out: those seen so far, the end of the code if it is reached, and past an IF without ELSE
                let paths = frame.ways.iter().map(Vec::as_slice).chain(reachable.then_some(&last[..]));
                let total = frame.ways.len() + reachable as usize + (frame.is_if && !frame.saw_else && frame.alive) as usize;
                reachable = total > 0;
                // what every way out assigned is assigned afterwards; one way naming a register twice counts once
                for way in paths.clone() {
                    ways += 1;
                    for &(k, r) in way {
                        if counted[k as usize][r] != ways { counted[k as usize][r] = ways; times[k as usize][r] += 1; }
                    }
                }
                for &(k, r) in paths.flatten() {
                    if times[k as usize][r] as usize == total { set[k as usize][r] = true; log.push((k, r)); }
                    times[k as usize][r] = 0;
                }
                continue;
            }
            _ => {}
        }
        if !reachable { continue; }
        let values = i.operands();
        if matches!(op, ops::CALLF | ops::NETWORK) {
            // (a called function is settled on its own code, its calls in it: a call reads its arguments and assigns
            // its results)
            let [_, a, n, r, m] = values.map(|x| x as u32 as usize);
            for x in a..a.saturating_add(n).min(function.nf) { if doubtful[0][x] && !set[0][x] { need[0].push(x); set[0][x] = true; } }
            for x in r..r.saturating_add(m).min(function.nf) { if doubtful[0][x] && !set[0][x] { set[0][x] = true; log.push((0, x)); } }
        }
        for &(operand, k) in i.reads() {
            let (k, r) = (k as usize, values[operand as usize] as usize);
            if doubtful[k][r] && !set[k][r] { need[k].push(r); set[k][r] = true; }
        }
        for &(operand, k) in i.writes() {
            let r = values[operand as usize] as usize;
            if doubtful[k as usize][r] && !set[k as usize][r] { set[k as usize][r] = true; log.push((k, r)); }
        }
        if op == ops::BR || op == ops::BRIF {
            // what this path assigned inside the target construct, counted from its opening
            let (depth, count) = (i.a as usize, frames.len());
            if depth < count && !frames[count - 1 - depth].is_loop {
                let target = &mut frames[count - 1 - depth];
                target.ways.push(log[target.base..].to_vec());
            }
        }
        if op == ops::BR || op == ops::RET { reachable = false; }
    }
    if let Some((k, r)) = result {
        if (reachable && !set[k][r]) || result_unset { need[k].push(r); }
    }
    for list in need.iter_mut() { list.sort_unstable(); list.dedup(); }
    need
}

#[cfg(test)]
mod tests {
    use super::*;

    fn random(seed: u64) -> impl FnMut(u64) -> u64 {
        let mut state = seed;
        move |below| crate::tier::random(&mut state) % below
    }

    /// Instructions of a body nested `depth` deep in constructs: assignments and reads of a few
    /// registers, constructs of every kind, branches out of them, now and then a return.
    fn body(next: &mut impl FnMut(u64) -> u64, depth: usize, code: &mut Vec<Ins>) {
        let ins = |op: i64, a: u64, b: u64, c: u64| Ins { op: op as u8, a: a as i32, b: b as i32, c: c as i32, d: 0, e: 0, target: 0 };
        let (f, b) = (12, 6);
        for _ in 0..next(7) {
            match next(if depth < 5 { 14 } else { 8 }) {
                0 => code.push(ins(ops::CONST, next(f), 0, 0)),
                1 | 2 => code.push(ins(ops::MOV, next(f), next(f), 0)),
                3 => code.push(ins(ops::ADD, next(f), next(f), next(f))),
                4 => code.push(ins(ops::LT, next(b), next(f), next(f))),
                5 => match next(4) {
                    // (instructions that are not plain: more operands read, two assigned, none assigned)
                    0 => code.push(Ins { d: next(f) as i32, ..ins(ops::SELECT, next(f), next(b), next(f)) }),
                    1 => code.push(ins(ops::SINCOS, next(f), next(f), next(f))),
                    2 => code.push(ins(ops::STORE, 0, next(4), next(f))),
                    _ => code.push(ins(ops::BCONST, next(b), next(2), 0)),
                },
                6 => if depth > 0 { code.push(ins(if next(2) == 0 { ops::BR } else { ops::BRIF }, next(depth as u64), next(b), 0)) },
                7 => if next(6) == 0 { code.push(ins(ops::RET, 0, 0, 0)) },
                8 | 9 | 10 => {
                    code.push(ins(ops::IF, next(b), 0, 0));
                    body(next, depth + 1, code);
                    if next(3) > 0 { code.push(ins(ops::ELSE, 0, 0, 0)); body(next, depth + 1, code); }
                    code.push(ins(ops::END, 0, 0, 0));
                }
                kind => {
                    code.push(ins(if kind == 13 { ops::LOOP } else { ops::BLOCK }, 0, 0, 0));
                    body(next, depth + 1, code);
                    // (often the way a front end leaves a block: by a branch at its end)
                    if next(2) == 0 { code.push(ins(ops::BR, 0, 0, 0)); }
                    code.push(ins(ops::END, 0, 0, 0));
                }
            }
        }
    }

    fn function(seed: u64) -> Function {
        let mut next = random(seed);
        let mut code = Vec::new();
        // most registers are assigned at the start in three functions of four, as by a front end
        // that assigns before it reads: what is left unassigned is what the constructs decide
        let most = next(4) > 0;
        for register in 0..12 {
            if most && next(8) > 0 { code.push(Ins { op: ops::CONST as u8, a: register, b: 0, c: 0, d: 0, e: 0, target: 0 }); }
            if most && register < 6 && next(8) > 0 { code.push(Ins { op: ops::BCONST as u8, a: register, b: 0, c: 0, d: 0, e: 0, target: 0 }); }
        }
        body(&mut next, 0, &mut code);
        Function { name: "f".to_string(), params: b"f".to_vec(), nf: 12, nb: 6, nv: 0, ret_kind: 1 + next(2) as u8, ret: next(6) as usize, code, made: false }
    }

    /// Linking as it was done before pieces: a function in one go, with every construct on one stack.
    fn link_whole(name: &str, code: &mut [Ins]) -> Result<(), String> {
        let count = code.len();
        let mut open: Vec<Open> = Vec::new();
        let mut outside = None;
        for i in 0..count {
            let op = code[i].op as i64;
            if op == ops::IF || op == ops::BLOCK || op == ops::LOOP {
                open.push(Open { start: i as u32, other: NONE, waiting: NONE });
            } else if op == ops::ELSE {
                let construct = open.last_mut().ok_or_else(|| format!("{name}: ELSE without IF"))?;
                if code[construct.start as usize].op as i64 != ops::IF || construct.other != NONE { return Err(format!("{name}: ELSE without IF")); }
                construct.other = i as u32;
            } else if op == ops::END {
                let construct = open.pop().ok_or_else(|| format!("{name}: unmatched END"))?;
                let after = i as u32 + 1;
                if construct.other != NONE { code[construct.other as usize].target = after; }
                if code[construct.start as usize].op as i64 == ops::IF {
                    code[construct.start as usize].target = if construct.other != NONE { construct.other + 1 } else { after };
                }
                let mut branch = construct.waiting;
                while branch != NONE { branch = std::mem::replace(&mut code[branch as usize].target, after); }
            } else if op == ops::BR || op == ops::BRIF {
                let depth = code[i].a as usize;
                if depth >= open.len() {
                    outside = outside.or_else(|| Some(format!("{name}: branch depth {depth} outside {} blocks", open.len())));
                    continue;
                }
                let at = open.len() - 1 - depth;
                let construct = &mut open[at];
                code[i].target = if code[construct.start as usize].op as i64 == ops::LOOP { construct.start + 1 } else { std::mem::replace(&mut construct.waiting, i as u32) };
            } else if op == ops::RET {
                code[i].target = count as u32;
            }
        }
        if !open.is_empty() { return Err(format!("{name}: unclosed block")); }
        outside.map_or(Ok(()), Err)
    }

    /// A function linked in pieces, wherever they are cut, is linked as in one go; and a function
    /// that is out of order is refused for the same reason.
    #[test]
    fn linked_in_pieces() {
        let (mut fine, mut refused) = (0, 0);
        for seed in 0..4000 {
            let mut next = random(seed ^ 0xabcdef);
            let mut code = function(seed).code;
            // some out of order: an instruction taken out, a branch too far, an ELSE or END too many
            match next(4) {
                0 if !code.is_empty() => { code.remove(next(code.len() as u64) as usize); }
                1 if !code.is_empty() => { let at = next(code.len() as u64) as usize; code[at] = Ins { op: [ops::ELSE, ops::END, ops::BR][next(3) as usize] as u8, a: next(9) as i32 - 1, ..code[at] }; }
                _ => {}
            }
            let mut whole = code.clone();
            let expected = link_whole("f", &mut whole);
            for _ in 0..4 {
                let mut pieced = code.clone();
                let count = pieced.len() as u32;
                let (mut loose, mut base) = (Vec::new(), 0);
                let mut rest = &mut pieced[..];
                while !rest.is_empty() {
                    let (piece, after) = rest.split_at_mut(1 + next(rest.len() as u64) as usize);
                    loose.push(link_piece(base, piece, count));
                    base += piece.len() as u32;
                    rest = after;
                }
                let got = join("f", &mut pieced, loose);
                assert_eq!(got, expected, "seed {seed}");
                if got.is_ok() { assert!(pieced.iter().zip(&whole).all(|(a, b)| a.target == b.target), "seed {seed}"); }
            }
            let mut again = code.clone();
            assert_eq!(link("f", &mut again), expected, "seed {seed}");
            if expected.is_ok() { fine += 1 } else { refused += 1 }
        }
        assert!(fine > 1000 && refused > 500, "{fine} linked, {refused} refused");
    }

    /// The registers that need a zero are the same found the short way (`unassigned`: paths are
    /// followed only for registers the first pass could not settle) and by following every
    /// register's paths; and the first pass settles most.
    #[test]
    fn settled_without_following() {
        let (mut needing, mut settled, mut followed_some, mut cut) = (0, 0, 0, 0);
        for seed in 0..6000 {
            let mut function = function(seed);
            link("f", &mut function.code).unwrap();
            let all = [vec![true; function.nf], vec![true; function.nb], vec![true; function.nv]];
            let expected = followed(&function, &all);
            assert_eq!(unassigned(&function), expected, "seed {seed}");
            let count = function.code.len();
            let whole = scan(&function, &function.code, 0, count, &mut Certain::default());
            match unsettled(&function, &whole) {
                None => { settled += 1; assert!(expected.iter().all(Vec::is_empty), "seed {seed}"); }
                Some(doubtful) => {
                    followed_some += 1;
                    for (kind, need) in expected.iter().enumerate() { for &register in need { assert!(doubtful[kind][register], "seed {seed}"); } }
                }
            }
            // gone through in pieces, wherever they are cut, the same registers are left unsettled
            let mut next = random(seed ^ 0x5eed);
            for _ in 0..3 {
                let (mut pieces, mut at, mut certain) = (Vec::new(), 0, Certain::default());
                while at < count {
                    let end = at + 1 + next((count - at) as u64) as usize;
                    pieces.push(scan(&function, &function.code[at..end], at, count, &mut certain));
                    at = end;
                }
                if pieces.len() < 2 { continue; }
                cut += pieces.len();
                assert_eq!(unsettled(&function, &replay(&function, &pieces, &mut certain)), unsettled(&function, &whole), "seed {seed}, in {} pieces", pieces.len());
            }
            if !expected.iter().all(Vec::is_empty) { needing += 1; }
        }
        assert!(cut > 10_000 && needing > 500 && settled > 500 && followed_some > needing + 100, "{needing} need zeros, {settled} settled at once, {followed_some} followed");
    }

    fn model(functions: usize) -> Model {
        let mut next = random(functions as u64);
        let texts: Vec<String> = (0..functions).map(|k| {
            let mut function = function(1000 + k as u64);
            // (enough of them long enough to be in several pieces of a small size)
            for _ in 0..next(4) { let more = self::function(next(1 << 20)).code; function.code.extend(more); }
            let flat: Vec<String> = function.code.iter().flat_map(|i| [i.op as i32, i.a, i.b, i.c, i.d, i.e]).map(|v| v.to_string()).collect();
            format!(r#"{{"name": "f{k}", "params": "f", "nf": 12, "nb": 6, "ret": ["f", 0], "code": [{}]}}"#, flat.join(", "))
        }).collect();
        let text = format!(
            r#"{{"n_state": 2, "n_slot": 4, "pool": ["0.0", "1.0"], "functions": [{}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 1.0, "output_period": 0.1, "dt": 0.01, "time_eps": 1e-10, "action_times": [], "stop_on_trip": false}},
                "records": [], "slot_names": []}}"#, texts.join(", "));
        Model::parse(&text).expect("test model")
    }

    fn same(a: &Model, b: &Model) -> bool {
        a.pool.iter().map(|v| v.to_bits()).eq(b.pool.iter().map(|v| v.to_bits())) && a.functions.len() == b.functions.len()
            && a.functions.iter().zip(&b.functions).all(|(f, g)| {
                (&f.name, &f.params, f.nf, f.nb, f.nv, f.ret_kind, f.ret) == (&g.name, &g.params, g.nf, g.nb, g.nv, g.ret_kind, g.ret)
                    && f.code.len() == g.code.len() && f.code.iter().zip(&g.code).all(|(i, j)| bytes(i) == bytes(j) && i.target == j.target)
            })
    }

    /// A model saved and loaded is the same model; a prepared copy kept beside the file it came
    /// from holds only the functions that changed, loads to the same model beside that file, and
    /// is refused beside any other, or when it is damaged.
    #[test]
    fn kept_beside_its_file() {
        let model = model(9);
        let file = model.save();
        assert!(same(&Model::load(&file).unwrap(), &model));
        let source = Source::Memory(&file);
        let name = source.name().unwrap();
        let (mut loaded, parts) = Model::read(&source, true).unwrap();
        assert_eq!(parts.len(), 1 + model.functions.len());
        // "prepare": some functions change, one is added
        loaded.functions[2].code.insert(0, Ins { op: ops::NOP as u8, a: 0, b: 0, c: 0, d: 0, e: 0, target: 0 });
        loaded.functions[5].code[0].a ^= 1;
        for fid in [2, 5] { link("f", &mut loaded.functions[fid].code).unwrap(); }
        loaded.functions.push(loaded.functions[1].clone());
        loaded.pool.push(2.5);
        loaded.prepared = true;
        let copy = loaded.save_beside(&name, &parts, &Kept::default());
        let whole = loaded.save();
        assert!(copy.len() < whole.len());
        let saved = Source::Memory(&copy);
        let (back, stated) = Model::beside(&saved, &source, &name).unwrap();
        assert!(back.prepared && same(&back, &loaded) && same(&Model::load(&whole).unwrap(), &loaded));
        // (with the file's parts as the copy states them, for keeping a copy again)
        assert!(stated == parts);
        // What a run adds: a function made in place of the model's own, and what it found; and
        // only as many of the model's functions as are asked for.
        let mut made = loaded.functions[3].clone();
        made.code.truncate(made.code.len() / 2);
        made.code.retain(|i| !control(i.op as i64));
        made.made = true;
        let kept = Kept { made: vec![(3, made.clone())], origins: vec![(3, [7, 8])], functions: Some(model.functions.len()) };
        let (with, _) = Model::beside(&Source::Memory(&loaded.save_beside(&name, &parts, &kept)), &source, &name).unwrap();
        assert_eq!(with.functions.len(), model.functions.len());
        assert!(with.functions[3].made && with.functions[3].code.len() == made.code.len() && !with.functions[2].made);
        assert_eq!(with.origins, kept.origins);
        // alone, or beside a file with another name or other code, it is refused
        assert!(Model::load(&copy).is_err());
        assert!(Model::beside(&saved, &source, "another").is_err());
        let header = u64::from_le_bytes(file[8..16].try_into().unwrap()) as usize;
        for at in [file.len() - 5, file.len() - 2000] {
            let mut other = file.clone();
            other[at] ^= 1;
            let other = Source::Memory(&other);
            assert_eq!(other.name().unwrap(), name);
            assert!(Model::beside(&saved, &other, &name).is_err(), "a change at {at} of the file beside");
        }
        // Another number in the file: the copy is good for it, and the model has the file's number,
        // unless code in the copy was made with that number: it is zero, one or minus one, and
        // the model's own code of a function the copy has made names it. (Function 3 is made;
        // function 0 is not, and neither are the changed ones, which nothing here made.)
        let with_made = loaded.save_beside(&name, &parts, &kept);
        let constants = (16 + header + 7) / 8 * 8;
        let made_with = loaded.made_with([&loaded.functions[3]].into_iter());
        assert!(!made_with.is_empty() && made_with.iter().all(|&k| loaded.pool[k as usize] == 0.0 || loaded.pool[k as usize].abs() == 1.0));
        for k in 0..model.pool.len() {
            let mut other = file.clone();
            other[constants + 8 * k + 6] ^= 1;
            let value = f64::from_le_bytes(other[constants + 8 * k..][..8].try_into().unwrap());
            let other = Source::Memory(&other);
            assert_eq!(other.name().unwrap(), name);
            // (the copy without anything made is good for every number)
            let (plain, _) = Model::beside(&saved, &other, &name).expect("nothing made");
            assert!(plain.pool[k].to_bits() == value.to_bits() && plain.pool[model.pool.len()..] == loaded.pool[model.pool.len()..]);
            assert_eq!(Model::beside(&Source::Memory(&with_made), &other, &name).is_err(), made_with.contains(&(k as u32)), "constant {k}");
        }
        // a change in the header gives the file another name
        let mut other = file.clone();
        other[40] ^= 1;
        assert_ne!(Source::Memory(&other).name().unwrap(), name);
        // the code left in the file is checked against what the copy says of the function
        let text = String::from_utf8_lossy(&copy[16..16 + u64::from_le_bytes(copy[8..16].try_into().unwrap()) as usize]).to_string();
        assert!(text.contains(r#""from":1"#) && text.contains(r#""nf":12"#));
        let fewer = text.replace(r#""nf":12"#, r#""nf": 1"#);
        let mut damaged = copy[..16].to_vec();
        damaged.extend_from_slice(fewer.as_bytes());
        damaged.extend_from_slice(&copy[16 + text.len()..]);
        let refusal = Model::beside(&Source::Memory(&damaged), &source, &name).err().expect("a register that is not there");
        assert!(refusal.contains("out of range"), "{refusal}");
    }

    /// The sum of a part is that of its pieces, however the part is come by: read into place or only summed.
    #[test]
    fn sums() {
        let bytes: Vec<u8> = (0..200_000u32).flat_map(|k| k.wrapping_mul(2654435761).to_le_bytes()).collect();
        assert_ne!(Sum::bytes(&bytes), Sum::bytes(&bytes[..bytes.len() - 1]));
        for (at, bit) in [(0, 1), (77_777, 4), (bytes.len() - 1, 128)] {
            let mut other = bytes.clone();
            other[at] ^= bit;
            assert_ne!(Sum::bytes(&bytes), Sum::bytes(&other));
        }
        // a short end is not the same as the zeros it is filled up with, whatever its length
        assert_ne!(Sum::bytes(&[1, 2, 3]), Sum::bytes(&[1, 2, 3, 0]));
        let all: std::collections::HashSet<String> = (0..200).map(|len| Sum::bytes(&vec![0u8; len]).text()).collect();
        assert_eq!(all.len(), 200);
        // every byte counts, in every place of the six words taken in at a time
        for at in 0..150 {
            let mut other = bytes[..150].to_vec();
            other[at] ^= 1;
            assert_ne!(Sum::bytes(&bytes[..150]), Sum::bytes(&other), "byte {at}");
        }
        // instructions sum to what their bytes do
        for seed in 0..50 {
            let code = function(seed).code;
            let flat: Vec<u8> = code.iter().flat_map(super::bytes).collect();
            assert_eq!(Sum::code(&code), Sum::bytes(&flat), "seed {seed}");
        }
        assert_eq!(pieces(8, 0).count(), 0);
        let piece = (PIECE * WIDE) as u64;
        assert_eq!(pieces(8, 2 * piece + 24).collect::<Vec<_>>(), vec![(8, piece), (8 + piece, piece), (8 + 2 * piece, 24)]);
    }
}

#[cfg(test)]
mod limits {
    //! What a model file must satisfy: for every operand of every instruction, the first value
    //! past its limit is refused and the last value inside it accepted; and so for everything
    //! else a model names (functions, results, run settings, the mark of a prepared model).
    use super::*;
    use crate::ops::*;

    const NF: i64 = 4;
    const NB: i64 = 3;
    const NV: i64 = 2;
    const POOL: i64 = 3;
    // the host's functions the model names
    const EXTERNALS: i64 = 2;
    // slots, state, and the output of the function under test (the row of a record)
    const SIZES: [i64; 3] = [6, 5, 4];

    /// A model whose function 1 is `code`, used as a record.
    fn text(code: &[[i64; 6]], change: impl Fn(String) -> String) -> String {
        let flat = code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        change(format!(
            r#"{{"n_state": {}, "n_slot": {}, "pool": ["0.0", "1.0", "2.0"], "externals": [{{"name": "a"}}, {{"name": "b"}}], "functions": [
                {{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}},
                {{"name": "tested", "params": "f", "nf": {NF}, "nb": {NB}, "nv": {NV}, "ret": ["f", 1], "code": [{flat}]}}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": [0]}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 1e-9, "action_times": [0.5], "stop_on_trip": false}},
                "records": [{{"name": "row", "columns": [], "width": {}, "fid": 1}}], "slot_names": []}}"#, SIZES[1], SIZES[0], SIZES[2]))
    }
    fn accepted(code: &[[i64; 6]]) -> Result<(), String> { Model::parse(&text(code, |t| t)).map(|_| ()) }
    /// The same with function 1 used as an action instead, which may call the host and has no output.
    fn accepted_as_action(code: &[[i64; 6]]) -> Result<(), String> {
        Model::parse(&text(code, |t| t.replace(r#""actions": [0]"#, r#""actions": [1]"#).replace(r#""fid": 1"#, r#""fid": 0"#))).map(|_| ())
    }

    /// An instruction of `op` with operands that are in order, inside the constructs it needs:
    /// (the code, where the instruction is in it).
    fn valid(op: i64, space: i64) -> (Vec<[i64; 6]>, usize) {
        let roles = ROLES[op as usize].as_bytes();
        let checks = CHECKS[op as usize].as_bytes();
        let mut i = [op, 0, 0, 0, 0, 0];
        for k in 0..roles.len() {
            i[1 + k] = match (roles[k], checks[k]) {
                (b'F' | b'f' | b'B' | b'b' | b'V' | b'v', _) => 1,
                (_, b'p') => 1,
                (_, b's') => space,
                (_, b'r') => 1,
                (_, b'c') => 2,
                _ => 0,
            };
        }
        let plain = |op: i64| [op, 0, 0, 0, 0, 0];
        match op {
            IF | BLOCK | LOOP => (vec![i, plain(END)], 0),
            ELSE => (vec![plain(IF), i, plain(END)], 1),
            END => (vec![plain(BLOCK), i], 1),
            BR | BRIF => (vec![plain(BLOCK), plain(BLOCK), i, plain(END), plain(END)], 2),
            _ => (vec![i], 0),
        }
    }

    #[test]
    fn every_operand_is_held_to_its_limit() {
        let mut tried = 0;
        for op in 0..NAMES.len() as i64 {
            let roles = ROLES[op as usize].as_bytes();
            let checks = CHECKS[op as usize].as_bytes();
            if checks.contains(&b'!') {
                assert!(accepted(&[[op, 0, 0, 0, 0, 0]]).is_err(), "{}: an instruction the kernel makes for itself, in a file", NAMES[op as usize]);
                continue;
            }
            // (checked where the call is put in place: `calls`)
            if checks.contains(&b'u') { continue; }
            // (a call of the host only where the loop runs a function once at an instant: not in a record,
            // so in an action, which has no output)
            let accepted = |code: &[[i64; 6]]| if op == CALL { accepted_as_action(code) } else { accepted(code) };
            let spaces: &[i64] = if op == CALL { &[0, 1] } else if checks.contains(&b's') { &[0, 1, 2] } else { &[0] };
            for &space in spaces {
                let (code, at) = valid(op, space);
                assert_eq!(accepted(&code), Ok(()), "{} with operands in order", NAMES[op as usize]);
                for k in 0..roles.len() {
                    // the first value that is too large, and whether the one before it is the largest allowed
                    let limit = match (roles[k], checks[k]) {
                        (b'F' | b'f', _) => NF, (b'B' | b'b', _) => NB, (b'V' | b'v', _) => NV,
                        (_, b'p') => POOL, (_, b'k' | b'l') => 2, (_, b's') => spaces.len() as i64, (_, b'e') => EXTERNALS,
                        (_, b'i') => SIZES[space as usize], (_, b'j') => SIZES[space as usize] - 1,
                        // a table from its first element 1: as many elements as are left
                        (_, b'c') => SIZES[space as usize],
                        // a branch out of the two blocks it is in
                        (_, b'x') if matches!(op, BR | BRIF) => 2,
                        _ => continue,
                    };
                    let with = |value: i64| { let mut changed = code.clone(); changed[at][1 + k] = value; accepted(&changed) };
                    let what = format!("{} operand {} (space {space})", NAMES[op as usize], k + 1);
                    assert!(with(limit).is_err(), "{what}: {limit} is past the limit");
                    assert!(with(-1).is_err(), "{what}: -1");
                    assert!(with(i32::MAX as i64).is_err(), "{what}: the largest number");
                    assert!(with(i32::MAX as i64 + 1).is_err(), "{what}: a number that does not fit");
                    assert_eq!(with(limit - 1), Ok(()), "{what}: {} is the last inside the limit", limit - 1);
                    if checks[k] == b'c' { assert!(with(0).is_err(), "{what}: a table of no elements"); }
                    tried += 1;
                }
                // the first element of a table: not before the space
                if let Some(k) = checks.iter().position(|c| *c == b'r') {
                    let mut changed = code.clone();
                    changed[at][1 + k] = -1;
                    assert!(accepted(&changed).is_err(), "{}: a table that starts before its space", NAMES[op as usize]);
                    changed[at][1 + k] = SIZES[space as usize] - 2;
                    assert_eq!(accepted(&changed), Ok(()), "{}: a table that ends with its space", NAMES[op as usize]);
                    changed[at][1 + k] = SIZES[space as usize] - 1;
                    assert!(accepted(&changed).is_err(), "{}: a table that ends past its space", NAMES[op as usize]);
                }
            }
        }
        assert!(tried > 150, "{tried} operands tried");
        assert!(accepted(&[[NAMES.len() as i64, 0, 0, 0, 0, 0]]).is_err(), "an opcode past the last");
        assert!(accepted(&[[-1, 0, 0, 0, 0, 0]]).is_err() && accepted(&[[256 + ADD, 1, 1, 1, 0, 0]]).is_err(), "an opcode that is no byte");
    }

    #[test]
    fn constructs_must_be_in_order() {
        let plain = |op: i64| [op, 0, 0, 0, 0, 0];
        for (what, code) in [
            ("an ELSE in a BLOCK", vec![plain(BLOCK), plain(ELSE), plain(END)]),
            ("an ELSE in a LOOP", vec![plain(LOOP), plain(ELSE), plain(END)]),
            ("a second ELSE", vec![plain(IF), plain(ELSE), plain(ELSE), plain(END)]),
            ("an ELSE outside", vec![plain(ELSE)]),
            ("an END too many", vec![plain(BLOCK), plain(END), plain(END)]),
            ("a BLOCK left open", vec![plain(BLOCK)]),
            ("a branch out of the function", vec![[BR, 0, 0, 0, 0, 0]]),
            ("a branch one construct too far", vec![plain(BLOCK), [BRIF, 1, 0, 0, 0, 0], plain(END)]),
        ] {
            assert!(accepted(&code).is_err(), "{what}");
        }
        assert_eq!(accepted(&[plain(IF), plain(ELSE), plain(END), plain(LOOP), [BRIF, 0, 0, 0, 0, 0], plain(END)]), Ok(()));
    }

    /// Where an IF, an ELSE and a branch continue: the interpreter goes by these.
    #[test]
    fn where_control_continues() {
        let plain = |op: i64| Ins { op: op as u8, a: 0, b: 0, c: 0, d: 0, e: 0, target: 0 };
        let branch = |op: i64, depth: i32| Ins { a: depth, ..plain(op) };
        // 0 IF, 1 NOP, 2 ELSE, 3 NOP, 4 END, 5 IF, 6 END, 7 LOOP, 8 BLOCK, 9 BRIF 0, 10 BR 1, 11 END, 12 END, 13 RET
        let mut code = vec![plain(IF), plain(NOP), plain(ELSE), plain(NOP), plain(END), plain(IF), plain(END),
                            plain(LOOP), plain(BLOCK), branch(BRIF, 0), branch(BR, 1), plain(END), plain(END), plain(RET)];
        link("f", &mut code).unwrap();
        let targets: Vec<u32> = [0, 2, 5, 9, 10, 13].iter().map(|&at: &usize| code[at].target).collect();
        // an IF that is false: past its ELSE, or past its END; an ELSE: past the END; out of a block: past its END; to a loop: its first instruction; a return: the end
        assert_eq!(targets, [3, 5, 7, 12, 8, 14]);
    }

    #[test]
    fn what_else_a_model_names() {
        let ok = |change: &dyn Fn(String) -> String| Model::parse(&text(&[], change)).map(|_| ());
        let swap = |from: &'static str, to: &'static str| move |t: String| { assert!(t.contains(from), "{from}"); t.replacen(from, to, 1) };
        assert_eq!(ok(&|t| t), Ok(()));
        for (what, from, to, fine) in [
            ("a result register past the last", r#""ret": ["f", 1]"#, r#""ret": ["f", 4]"#, false),
            ("the last register as the result", r#""ret": ["f", 1]"#, r#""ret": ["f", 3]"#, true),
            ("a bool result past the last", r#""ret": ["f", 1]"#, r#""ret": ["b", 3]"#, false),
            ("the last bool register as the result", r#""ret": ["f", 1]"#, r#""ret": ["b", 2]"#, true),
            ("more parameters than registers", r#""params": "f", "nf": 4"#, r#""params": "fffff", "nf": 4"#, false),
            ("more bool parameters than registers", r#""params": "f", "nf": 4"#, r#""params": "bbbb", "nf": 4"#, false),
            ("a function past the last", r#""sync": 0"#, r#""sync": 2"#, false),
            ("the last function", r#""sync": 0"#, r#""sync": 1"#, true),
            ("a record's function past the last", r#""fid": 1"#, r#""fid": 2"#, false),
            ("an action past the last function", r#""actions": [0]"#, r#""actions": [2]"#, false),
            ("more action times than actions", r#""action_times": [0.5]"#, r#""action_times": [0.5, 0.6]"#, false),
            ("an action without a time", r#""action_times": [0.5]"#, r#""action_times": []"#, false),
            ("a step of zero", r#""dt": 0.25"#, r#""dt": 0.0"#, false),
            ("a negative step", r#""dt": 0.25"#, r#""dt": -0.25"#, false),
            ("an output period of zero", r#""output_period": 0.5"#, r#""output_period": 0.0"#, false),
            ("a negative end", r#""end": 1.0"#, r#""end": -1.0"#, false),
            ("an end at the start", r#""end": 1.0"#, r#""end": 0.0"#, true),
            ("a negative time tolerance", r#""time_eps": 1e-9"#, r#""time_eps": -1e-9"#, false),
            ("more slot names than slots", r#""slot_names": []"#, r#""slot_names": ["a", "b", "c", "d", "e", "f", "g"]"#, false),
        ] {
            assert_eq!(ok(&swap(from, to)).is_ok(), fine, "{what}");
        }
        // a function with two uses may address no more than the smaller output either gives it
        let stores = |index: i64| [[STORE, 2, index, 1, 0, 0]];
        let both = |t: String| t.replacen(r#""evaluate": 0"#, r#""evaluate": 1"#, 1);
        assert_eq!(Model::parse(&text(&stores(3), |t| t)).map(|_| ()), Ok(()), "the last element of a record's row");
        assert_eq!(Model::parse(&text(&stores(3), both)).map(|_| ()), Ok(()), "the same as the derivative too: five states");
        let narrow = |t: String| both(t).replacen(r#""width": 4"#, r#""width": 3"#, 1);
        assert!(Model::parse(&text(&stores(3), narrow)).is_err(), "a row of three and five states: element 3 is past the row");
    }

    /// A prepared model is one this kernel build prepared: with another build's mark it is refused, and says so.
    #[test]
    fn a_model_prepared_by_another_build() {
        let mut model = Model::parse(&text(&[[VLOAD, 1, 0, 0, 0, 0], [VSTORE, 2, 0, 1, 0, 0]], |t| t)).unwrap();
        model.prepared = true;
        let bytes = model.save();
        let again = Model::load(&bytes).expect("its own prepared model");
        assert!(again.prepared);
        // (what was saved is what is loaded: the vector registers too)
        let length = model.functions[1].code.len();
        assert_eq!((again.functions[1].nf, again.functions[1].nb, again.functions[1].nv, again.functions[1].code.len()), (NF as usize, NB as usize, NV as usize, length));
        let text = String::from_utf8_lossy(&bytes).into_owned();
        let at = text.find(BUILD).expect("the mark in the file");
        let mut other = bytes.clone();
        other[at] = if other[at] == b'0' { b'1' } else { b'0' };
        let error = Model::load(&other).err().expect("another build's mark");
        assert!(error.starts_with(STALE), "{error}");
        // an opcode that is no byte, in the binary format
        let code_at = bytes.len() - length * 4 * WIDTH;
        let mut wide = bytes.clone();
        wide[code_at..code_at + 4].copy_from_slice(&(256 + model.functions[1].code[0].op as i32).to_le_bytes());
        assert!(Model::load(&wide).is_err(), "an opcode cut down to a byte would be another instruction");
    }

    /// Registers read before anything was assigned to them are given a zero at the start, of
    /// every kind: in the first arm of an IF only, the else arm still reads the register unassigned.
    #[test]
    fn registers_read_before_they_are_assigned() {
        let code = [
            [LT, 0, 1, 2, 0, 0],          // b0 from f1, f2: both read unassigned
            [IF, 0, 0, 0, 0, 0],
            [CONST, 3, 1, 0, 0, 0],       //   f3 assigned in the first arm
            [BCONST, 1, 1, 0, 0, 0],      //   and b1
            [ELSE, 0, 0, 0, 0, 0],
            [MOV, 1, 3, 0, 0, 0],         //   the else arm reads f3: unassigned there
            [NOT, 2, 1, 0, 0, 0],         //   and b1
            [END, 0, 0, 0, 0, 0],
            [VADD, 1, 0, 0, 0, 0],        // v0 read unassigned
        ];
        let model = Model::parse(&text(&code, |t| t)).unwrap();
        let function = &model.functions[1];
        let zeroed = |op: i64| -> Vec<i32> { function.code.iter().take_while(|i| matches!(i.op as i64, CONST | BCONST | VCONST)).filter(|i| i.op as i64 == op).map(|i| i.a).collect() };
        assert_eq!((zeroed(CONST), zeroed(BCONST), zeroed(VCONST)), (vec![1, 2, 3], vec![1], vec![0]));
        assert_eq!(function.code.len(), code.len() + 5);
    }
}

#[cfg(test)]
mod calls {
    //! CALLF: a function the translator made once, put in the place of each call when the model is loaded. What
    //! runs is what the function's code written in each place would do, on every executor; a call that does not
    //! fit the function, or a function that calls itself, is refused; and the called code is held to the limits of
    //! where it now runs.
    use super::*;
    use crate::interp::Interp;
    use crate::ops::*;

    fn json(code: &[[i64; 6]]) -> String { code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(",") }

    /// g(a, b): (a + b, a b) where a < b (left by RET from inside an IF), else (2 (a + b), a b).
    fn g() -> Vec<[i64; 6]> {
        vec![[ADD, 2, 0, 1, 0, 0], [MUL, 3, 0, 1, 0, 0], [LT, 0, 0, 1, 0, 0], [IF, 0, 0, 0, 0, 0], [RET, 0, 0, 0, 0, 0],
             [END, 0, 0, 0, 0, 0], [ADD, 2, 2, 2, 0, 0]]
    }

    /// f (function 1, an action; or the derivative with `evaluate`): slots 2, 3 = g(g(slot 0, slot 1)), and slot 1 =
    /// slot 2 where slot 0 < slot 1 (a bool the calls' own must not touch); g is function 2, used by nothing else, or
    /// by a record with `recorded`.
    fn model(f: &[[i64; 6]], g: &[[i64; 6]], evaluate: bool, recorded: bool) -> Result<Model, String> { Model::parse(&text(f, g, evaluate, recorded)) }

    fn text(f: &[[i64; 6]], g: &[[i64; 6]], evaluate: bool, recorded: bool) -> String {
        let (entry, times) = if evaluate { (r#""init": 0, "evaluate": 1, "sync": 0, "reconcile": -1, "units": [], "actions": []"#, "") }
                             else { (r#""init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": [1]"#, "0.5") };
        format!(
            r#"{{"n_state": 1, "n_slot": 4, "pool": ["0"], "externals": [{{"name": "h", "places": ["p"]}}], "messages": ["g fails"],
                "functions": [{{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}},
                              {{"name": "f", "params": "f", "nf": 8, "nb": 1, "ret": ["", 0], "code": [{}]}},
                              {{"name": "g", "params": "ff", "nf": 4, "nb": 1, "ret": ["f", 2], "code": [{}]}}],
                "entry": {{{entry}}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [{times}], "stop_on_trip": false}},
                "records": [{{"name": "r", "columns": [], "width": 0, "fid": {}}}], "slot_names": []}}"#,
            json(f), json(g), if recorded { 2 } else { 0 })
    }

    fn f() -> Vec<[i64; 6]> {
        vec![[LOAD, 1, 0, 0, 0, 0], [LOAD, 2, 0, 1, 0, 0], [LT, 0, 1, 2, 0, 0], [CALLF, 2, 1, 2, 3, 2], [CALLF, 2, 3, 2, 5, 2],
             [STORE, 0, 2, 5, 0, 0], [STORE, 0, 3, 6, 0, 0], [IF, 0, 0, 0, 0, 0], [STORE, 0, 1, 5, 0, 0], [END, 0, 0, 0, 0, 0]]
    }

    #[test]
    fn a_call_runs_the_function_in_its_place() {
        for recorded in [false, true] {
            let plain = std::sync::Arc::new(model(&f(), &g(), false, recorded).unwrap());
            assert!(plain.functions.iter().flat_map(|f| &f.code).all(|i| i.op as i64 != CALLF), "a call left");
            // (a call assigns its results: nothing f reads is unassigned, so nothing is set to zero before its first LOAD)
            assert_eq!(plain.functions[1].code[0].op as i64, LOAD, "registers set to zero that every way assigns");
            // (g is only called: no code of its own but the zero of its result; used by a record, it keeps it)
            assert_eq!(plain.functions[2].code.iter().all(|i| i.op as i64 == CONST), !recorded);
            let mut optimized = model(&f(), &g(), false, recorded).unwrap();
            crate::opt::prepare(&mut optimized, true);
            let optimized = std::sync::Arc::new(optimized);
            let run = |exec: &mut dyn crate::sim::Exec, model: &Model| {
                let (mut slots, mut y) = (vec![1.0, 2.0, 0.0, 0.0], vec![0.0]);
                exec.call(model, 1, 0.5, &mut slots, &mut y, &mut []);
                slots
            };
            // g(1, 2) = (3, 2): 1 < 2, left by RET; g(3, 2) = (10, 6); 1 < 2: slot 1 = 10
            let want = vec![1.0, 10.0, 10.0, 6.0];
            assert_eq!(run(&mut Interp::new(&plain), &plain), want, "interpreted");
            assert_eq!(run(&mut Interp::new(&optimized), &optimized), want, "optimized and interpreted");
            #[cfg(feature = "jit")]
            assert_eq!(run(&mut crate::jit::Jit::whole(&plain, &[1]), &plain), want, "compiled");
        }
    }

    #[test]
    fn a_stop_in_a_called_function_names_its_caller() {
        let mut failing = g();
        failing.insert(0, [TRAP, 0, 0, 0, 0, 0]);
        let plain = std::sync::Arc::new(model(&f(), &failing, false, false).unwrap());
        let mut executors: Vec<Box<dyn crate::sim::Exec>> = vec![Box::new(Interp::new(&plain))];
        #[cfg(feature = "jit")]
        executors.push(Box::new(crate::jit::Jit::whole(&plain, &[1])));
        for exec in executors.iter_mut() {
            crate::host::take();
            exec.call(&plain, 1, 0.5, &mut [1.0, 2.0, 0.0, 0.0], &mut [0.0], &mut []);
            assert_eq!(crate::host::take().as_deref(), Some("f → g: the model stopped: g fails"));
        }
        // (the function's own stop, where it runs by itself, says only its own name)
        assert_eq!(plain.stop("g", 0), ("g".to_string(), "the model stopped: g fails".to_string()));
    }

    #[test]
    fn a_call_that_does_not_fit_or_calls_itself_is_refused() {
        let refused = |f: &[[i64; 6]], g: &[[i64; 6]]| model(f, g, false, false).err().unwrap_or_default();
        let with = |k: usize, call: [i64; 6]| { let mut code = f(); code[k] = call; code };
        assert!(refused(&with(3, [CALLF, 2, 1, 1, 3, 2]), &g()).contains("a call of g that does not fit it"), "too few arguments");
        assert!(refused(&with(3, [CALLF, 2, 7, 2, 3, 2]), &g()).contains("does not fit"), "arguments past the caller's registers");
        assert!(refused(&with(3, [CALLF, 2, 1, 2, 7, 2]), &g()).contains("does not fit"), "results past the caller's registers");
        assert!(refused(&with(3, [CALLF, 2, 1, 2, 3, 3]), &g()).contains("does not fit"), "results past the function's registers");
        assert!(refused(&with(3, [CALLF, 2, -1, 2, 3, 2]), &g()).contains("does not fit"), "a negative register");
        assert!(refused(&with(3, [CALLF, 9, 1, 2, 3, 2]), &g()).contains("calls function 9, and there are 3"));
        assert!(refused(&with(3, [CALLF, 0, 1, 1, 3, 0]), &g()).is_empty(), "a call of a function with no result");
        let mut itself = g();
        itself.push([CALLF, 2, 0, 2, 2, 2]);
        assert!(refused(&f(), &itself).contains("g calls itself"));
        let mut back = g();
        back.push([CALLF, 1, 0, 0, 0, 0]);
        assert!(refused(&f(), &back).contains("calls itself"), "f calls g, which calls f");
    }

    #[test]
    fn the_called_code_is_held_to_where_it_runs() {
        // g calls the host: from an action (once at an instant) that is allowed, from the derivative it is not
        let mut hosting = g();
        hosting.insert(0, [CALL, 0, 0, 0, 1, 0]);
        assert!(model(&f(), &hosting, false, false).is_ok());
        let refused = model(&f(), &hosting, true, false).err().unwrap_or_default();
        assert!(refused.contains("a call of the host's function in evaluate"), "{refused}");
        // g reads a register before it assigns it: zero at every call, as in a function of its own (f run twice
        // by one interpreter: what the first run left there is not read by the second)
        let unset = [[ADD, 2, 0, 1, 0, 0], [ADD, 3, 3, 0, 0, 0]];
        let unsettled = model(&f(), &unset, false, false).unwrap();
        // g addresses more of the output than f has (g a record of four values, f an action)
        let mut writing = g();
        writing.push([STORE, 2, 3, 2, 0, 0]);
        let refused = Model::parse(&text(&f(), &writing, false, true).replace(r#""width": 0, "fid": 2"#, r#""width": 4, "fid": 2"#)).err().unwrap_or_default();
        assert!(refused.contains("f: g addresses more of the output than f has"), "{refused}");
        let mut interp = Interp::new(&unsettled);
        for _ in 0..2 {
            let (mut slots, mut y) = (vec![1.0, 2.0, 0.0, 0.0], vec![0.0]);
            crate::sim::Exec::call(&mut interp, &unsettled, 1, 0.5, &mut slots, &mut y, &mut []);
            // g(1, 2) = (3, 0 + 1), g(3, 1) = (4, 0 + 3); 1 < 2: slot 1 = 4
            assert_eq!(slots, vec![1.0, 4.0, 4.0, 3.0]);
        }
    }
}

#[cfg(test)]
mod networks {
    //! NETWORK: a network's tables made into instructions when the model is loaded. Each operation gives the bits
    //! the export's loop gives (its C++: a comparison 1 or 0, `!= 0.0` tests, `std::max`/`std::min`), signed zeros
    //! and NaN included, on every executor; tables that do not fit together, and a call that does not fit its
    //! network, are refused; a mode the export fails in, and one it does not have, stop the model saying so.
    use super::*;
    use crate::interp::Interp;
    use crate::ops::*;

    const INPUTS: usize = 3;
    const OUTPUTS: usize = 5;
    /// what the inputs are, in turn: every kind of number an operation can meet
    const SPECIAL: [f64; 10] = [0.0, -0.0, 1.0, -1.0, 0.5, -2.5, f64::INFINITY, f64::NEG_INFINITY, f64::NAN, 3.0];

    fn json<T: ToString>(values: &[T]) -> String { values.iter().map(|v| v.to_string()).collect::<Vec<_>>().join(",") }

    /// Three modes (3, 5, 9), programs of `length` operations drawn from `seed`: every operation, operands among the
    /// values before; coefficients the special numbers.
    struct Tables { operations: Vec<u32>, first: Vec<u32>, second: Vec<u32>, third: Vec<u32>, roots: Vec<u32>, offsets: Vec<u32>,
                    modes: Vec<u32>, coefficients: Vec<u32>, stops: Vec<u32>, zero: u32 }

    fn tables(seed: u64, length: usize) -> Tables {
        let mut state = seed;
        let mut next = |n: u64| { state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407); (state >> 33) % n };
        // (constants: +0, the modes 3, 5, 9, then the special numbers as coefficients; the unknown mode's stop is message 1)
        let mut t = Tables { operations: vec![], first: vec![], second: vec![], third: vec![], roots: vec![], offsets: vec![0],
                             modes: vec![1, 2, 3], coefficients: (4..4 + SPECIAL.len() as u32).collect(), stops: vec![0, 0, 0, 2], zero: 0 };
        for _ in 0..3 {
            for index in 0..length {
                // (the first values are inputs and constants: every later operation has values to work on)
                let operation = if index < 3 { (index % 2) as u32 } else { next(19) as u32 };
                let operand = |next: &mut dyn FnMut(u64) -> u64| if index == 0 { 0 } else { next(index as u64) as u32 };
                let (a, b, c) = match operation {
                    0 => (next(SPECIAL.len() as u64) as u32, 0, 0),
                    1 => (next(INPUTS as u64) as u32, 0, 0),
                    _ => (operand(&mut next), operand(&mut next), operand(&mut next)),
                };
                t.operations.push(operation); t.first.push(a); t.second.push(b); t.third.push(c);
            }
            // (and one output that is no value of the program: zero)
            t.roots.extend((0..OUTPUTS - 1).map(|_| next(length as u64) as u32).chain([length as u32 + 7]));
            t.offsets.push(t.operations.len() as u32);
        }
        t
    }

    /// The export's loop (cpp.py `runtime_network_methods`), written as its C++ means it.
    fn export(t: &Tables, slot: usize, inputs: &[f64]) -> Vec<f64> {
        let (begin, end) = (t.offsets[slot] as usize, t.offsets[slot + 1] as usize);
        let mut values = vec![0.0f64; end - begin + 8];
        for absolute in begin..end {
            let (a, b, c) = (t.first[absolute] as usize, t.second[absolute] as usize, t.third[absolute] as usize);
            let (x, y, z) = (values[a], values[b], values[c]);
            values[absolute - begin] = match t.operations[absolute] {
                0 => SPECIAL[a], 1 => inputs[a], 2 => -x, 3 => x.abs(),
                4 => x + y, 5 => x - y, 6 => x * y, 7 => x / y,
                8 => (x < y) as u8 as f64, 9 => (x <= y) as u8 as f64, 10 => (x > y) as u8 as f64,
                11 => (x >= y) as u8 as f64, 12 => (x == y) as u8 as f64, 13 => (x != y) as u8 as f64,
                14 => if x < y { y } else { x },          // std::max
                15 => if y < x { y } else { x },          // std::min
                16 => (x != 0.0 && y != 0.0) as u8 as f64,
                17 => (x != 0.0 || y != 0.0) as u8 as f64,
                _ => if x != 0.0 { y } else { z },
            };
        }
        t.roots[slot * OUTPUTS..(slot + 1) * OUTPUTS].iter().map(|&r| values.get(r as usize).copied().unwrap_or(0.0)).collect()
    }

    /// Function 1 (an action): the network on slot 0 (the mode) and slots 1..=3, its outputs into slots 4.. .
    fn model(t: &Tables, change: impl Fn(String) -> String) -> Result<Model, String> {
        let mut code = vec![[LOAD, 1, 0, 0, 0, 0], [LOAD, 2, 0, 1, 0, 0], [LOAD, 3, 0, 2, 0, 0], [LOAD, 4, 0, 3, 0, 0],
                            [NETWORK, 0, 1, 4, 5, OUTPUTS as i64]];
        code.extend((0..OUTPUTS as i64).map(|k| [STORE, 0, 4 + k, 5 + k, 0, 0]));
        // (constants: +0, the modes 3, 5, 9, then the special numbers as coefficients)
        let pool = [0.0, 3.0, 5.0, 9.0].iter().chain(&SPECIAL).map(|v| format!("\"{v:?}\"")).collect::<Vec<_>>().join(",");
        let head = [INPUTS as u32, OUTPUTS as u32, t.modes.len() as u32, t.operations.len() as u32, t.coefficients.len() as u32, t.zero];
        let network = json(&[&head[..], &t.modes, &t.offsets, &t.operations, &t.first, &t.second, &t.third, &t.coefficients, &t.roots, &t.stops].concat());
        Model::parse(&change(format!(
            r#"{{"n_state": 1, "n_slot": {}, "pool": [{pool}], "networks": [[{network}]], "messages": ["the export fails here", "unregistered netlist structural mode"],
                "functions": [{{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}},
                              {{"name": "f", "params": "f", "nf": {}, "nb": 1, "ret": ["", 0], "code": [{}]}}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": [1]}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [0.5], "stop_on_trip": false}},
                "records": [{{"name": "r", "columns": [], "width": 0, "fid": 0}}], "slot_names": []}}"#,
            4 + OUTPUTS, 5 + OUTPUTS, json(&code.iter().flatten().collect::<Vec<_>>()))))
    }

    #[test]
    fn every_operation_gives_the_exports_bits() {
        let mut compared = 0;
        for seed in 0..40 {
            let t = tables(seed, 24);
            let plain = std::sync::Arc::new(model(&t, |s| s).unwrap());
            assert!(plain.functions[1].code.iter().all(|i| i.op as i64 != NETWORK), "a NETWORK left");
            let mut optimized = model(&t, |s| s).unwrap();
            crate::opt::prepare(&mut optimized, true);
            let optimized = std::sync::Arc::new(optimized);
            let mut executors: Vec<(&str, Box<dyn crate::sim::Exec>, &Model)> = vec![("interpreted", Box::new(Interp::new(&plain)), &plain),
                                                                                       ("optimized", Box::new(Interp::new(&optimized)), &optimized)];
            #[cfg(feature = "jit")]
            executors.push(("compiled", Box::new(crate::jit::Jit::whole(&plain, &[1])), &plain));
            for (slot, mode) in [3.0, 5.0, 9.0].into_iter().enumerate() {
                for k in 0..SPECIAL.len() {
                    let inputs = [SPECIAL[k], SPECIAL[(k + 3) % SPECIAL.len()], SPECIAL[(k + 7) % SPECIAL.len()]];
                    let want: Vec<u64> = export(&t, slot, &inputs).iter().map(|v| v.to_bits()).collect();
                    for (what, exec, model) in executors.iter_mut() {
                        let mut slots = vec![0.0; 4 + OUTPUTS];
                        slots[0] = mode;
                        slots[1..4].copy_from_slice(&inputs);
                        exec.call(model, 1, 0.5, &mut slots, &mut [0.0], &mut []);
                        let got: Vec<u64> = slots[4..].iter().map(|v| v.to_bits()).collect();
                        assert_eq!(got, want, "{what}: seed {seed}, mode {mode}, inputs {inputs:?}");
                        compared += 1;
                    }
                }
            }
        }
        assert!(compared >= 40 * 3 * SPECIAL.len() * 2);
    }

    #[test]
    fn tables_that_do_not_fit_and_calls_that_do_not_fit_are_refused() {
        let t = tables(1, 12);
        assert!(model(&t, |s| s).is_ok());
        let refused = |from: &str, to: &str| model(&t, |s| { assert!(s.contains(from), "{from}"); s.replacen(from, to, 1) }).err().unwrap_or_default();
        let before = |change: &dyn Fn(&mut Tables)| { let mut u = tables(1, 12); change(&mut u); model(&u, |s| s).err().unwrap_or_default() };
        // (the first three operations are always constant, input, constant: see `tables`)
        let (unfit, unmade) = ("a network whose tables do not fit together", "names what its program does not have before it");
        assert!(before(&|u| u.modes = vec![1, 3, 2]).contains(unfit), "modes not ascending");
        assert!(before(&|u| u.modes = vec![1, 2, 10]).contains(unfit), "a mode that is no whole number (+inf)");
        assert!(before(&|u| u.modes = vec![1, 2, 99]).contains(unfit), "a mode outside the constants");
        assert!(before(&|u| u.zero = 1).contains(unfit), "a zero that is not +0");
        assert!(before(&|u| u.coefficients[0] = 99).contains(unfit), "a coefficient outside the constants");
        assert!(before(&|u| u.stops = vec![0, 0, 2]).contains(unfit), "a stop too few");
        assert!(before(&|u| u.stops = vec![0, 0, 0, 0]).contains(unfit), "no stop for a mode there is not");
        assert!(before(&|u| u.offsets[0] = 1).contains(unfit), "a program that does not begin at 0");
        assert!(before(&|u| u.operations[0] = 19).contains(unmade), "no such operation");
        assert!(before(&|u| u.operations[0] = 2).contains(unmade), "an operand not made yet");
        assert!(before(&|u| { u.operations[1] = 4; u.first[1] = 0; u.second[1] = 1; }).contains(unmade), "a second operand not made yet");
        assert!(before(&|u| { u.operations[2] = 18; u.first[2] = 0; u.second[2] = 1; u.third[2] = 2; }).contains(unmade), "a third operand not made yet");
        assert!(before(&|u| { u.operations[1] = 1; u.first[1] = INPUTS as u32; }).contains(unmade), "an input the call does not hand over");
        assert!(before(&|u| { u.operations[0] = 0; u.first[0] = SPECIAL.len() as u32; }).contains(unmade), "a coefficient there is not");
        assert!(refused(&format!("{NETWORK},0,1,4,5,{OUTPUTS}"), &format!("{NETWORK},0,1,3,5,{OUTPUTS}")).contains("does not fit"), "an input too few");
        assert!(refused(&format!("{NETWORK},0,1,4,5,{OUTPUTS}"), &format!("{NETWORK},0,1,4,5,4")).contains("does not fit"), "an output too few");
        assert!(refused(&format!("{NETWORK},0,1,4,5,{OUTPUTS}"), &format!("{NETWORK},1,1,4,5,{OUTPUTS}")).contains("does not fit"), "no such network");
        assert!(refused(&format!("{NETWORK},0,1,4,5,{OUTPUTS}"), &format!("{NETWORK},0,1,4,7,{OUTPUTS}")).contains("does not fit"), "outputs past the registers");
    }

    #[test]
    fn a_mode_the_export_fails_in_or_does_not_have_stops_the_model() {
        let t = tables(2, 12);
        let mut t = t;
        t.stops = vec![0, 1, 0, 2];
        let failing = model(&t, |s| s).unwrap();
        for (mode, says) in [(5.0, "the export fails here"), (4.0, "unregistered netlist structural mode"), (3.5, "unregistered netlist structural mode")] {
            let mut slots = vec![0.0; 4 + OUTPUTS];
            slots[0] = mode;
            crate::host::take();
            crate::sim::Exec::call(&mut Interp::new(&failing), &failing, 1, 0.5, &mut slots, &mut [0.0], &mut []);
            let said = crate::host::take().unwrap_or_default();
            assert!(said.contains(says), "mode {mode}: {said}");
            assert!(slots[4..].iter().all(|&v| v == 0.0), "mode {mode}: outputs written after the stop");
        }
    }
}
