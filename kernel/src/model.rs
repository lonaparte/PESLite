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
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Unit {
    pub name: String,
    pub next: usize,
    pub protect: usize,
    pub sense: usize,
    pub actuate: usize,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Entry {
    pub init: usize,
    pub evaluate: usize,
    pub sync: usize,
    pub reconcile: i64,
    pub units: Vec<Unit>,
    pub actions: Vec<usize>,
    /// `evaluate` split into its time-only part and the rest, when the optimizer did so.
    #[serde(default)]
    pub stage: Option<Stage>,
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
}

/// The derivative function in parts: what depends on slots alone, on time alone, and the rest.
#[derive(Deserialize, Serialize, Clone, Copy, Debug)]
pub struct Stage {
    pub slots: Option<usize>,
    pub time: Option<usize>,
    pub state: usize,
}

#[derive(Deserialize, Serialize, Clone)]
pub struct Run {
    pub end: f64,
    pub output_period: f64,
    pub dt: f64,
    pub time_eps: f64,
    pub action_times: Vec<f64>,
    pub stop_on_trip: bool,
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
}

/// What `check` asks of one operand. The first six are a number below a limit (`by_ask` there, in
/// this order): a register of each kind, a constant, a 0 or 1, anything. The others name memory.
#[derive(Clone, Copy)]
enum Ask { F, B, V, Constant, Bit, Nothing, Space, One, Two, First, Count, Never }

/// Per opcode, what is asked of each operand: `ops::ROLES` and `ops::CHECKS` as one table, made
/// when the kernel is built, so that checking an instruction reads no text.
const ASKS: [[Ask; 5]; ops::ROLES.len()] = {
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
    link(name, &mut code)?;
    Ok(code)
}

/// How many instructions of a long function are one piece of work when several threads share it.
const PIECE: usize = 1 << 15;

/// A function's code from its bytes in the binary format, not yet linked.
fn decode(name: &str, data: &[u8]) -> Result<Vec<Ins>, String> {
    let wide = 4 * ops::WIDTH;
    let count = data.len() / wide;
    let mut code: Vec<Ins> = Vec::with_capacity(count);
    // Memory is first written here, which is most of the work for a long function, so its pieces
    // are written by several threads. Every instruction is written, whatever its bytes are; a
    // piece reports its first opcode that is none.
    let pieces = code.spare_capacity_mut()[..count].chunks_mut(PIECE).zip(data.chunks(PIECE * wide));
    let unknown = crate::par::map(pieces, || (), |_, (places, data)| {
        let mut unknown = None;
        for (place, w) in places.iter_mut().zip(data.chunks_exact(wide)) {
            let v = |k: usize| i32::from_le_bytes(w[4 * k..4 * k + 4].try_into().unwrap());
            if !(0..=u8::MAX as i32).contains(&v(0)) { unknown = unknown.or(Some(v(0))); }
            place.write(Ins { op: v(0) as u8, a: v(1), b: v(2), c: v(3), d: v(4), e: v(5), target: 0 });
        }
        unknown
    });
    if let Some(op) = unknown.into_iter().flatten().next() { return Err(format!("{name}: unknown opcode {op}")); }
    // the pieces are the first `count` places, and every one was written
    unsafe { code.set_len(count); }
    Ok(code)
}

/// Compute where each control instruction continues; call again after changing a function's code.
pub fn link(name: &str, code: &mut [Ins]) -> Result<(), String> {
    const NONE: u32 = u32::MAX;
    /// An open IF / BLOCK / LOOP: where it starts, its ELSE, and the last branch waiting for its end.
    /// The branches to one end form a list through their `target` until that end is reached.
    struct Open { start: u32, other: u32, waiting: u32 }
    let count = code.len();
    let mut open: Vec<Open> = Vec::new();
    // the first branch out of every construct; said only if the constructs themselves are in order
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
    if !open.is_empty() {
        return Err(format!("{name}: unclosed block"));
    }
    outside.map_or(Ok(()), Err)
}

/// The start of a model in the binary format: the magic, then the header length, the header as
/// JSON (functions carry `code_len` instead of `code`, the model `pool_count` instead of `pool`),
/// zero padding to a multiple of 8 bytes, the constants as f64 and each function's code as i32,
/// all little-endian.
pub const MAGIC: &[u8; 8] = b"PESKMDL1";

impl Model {
    /// A model from JSON text.
    pub fn parse(text: &str) -> Result<Model, String> {
        let raw: RawModel = serde_json::from_str(text).map_err(|e| e.to_string())?;
        let pool = raw.pool.iter().map(|s| s.parse::<f64>().map_err(|e| format!("constant {s}: {e}"))).collect::<Result<Vec<_>, _>>()?;
        let codes = raw.functions.iter().map(|f| resolve(&f.name, &f.code)).collect::<Result<Vec<_>, _>>()?;
        Model::assemble(raw, pool, codes)
    }

    /// A model from a file's bytes: the binary format, or JSON.
    pub fn load(bytes: &[u8]) -> Result<Model, String> {
        if !bytes.starts_with(MAGIC) {
            return Model::parse(std::str::from_utf8(bytes).map_err(|e| e.to_string())?);
        }
        // every length in the file is checked against the bytes that are there before anything is reserved for it
        let part = |at: usize, len: usize, what: &str| -> Result<&[u8], String> {
            at.checked_add(len).and_then(|end| bytes.get(at..end)).ok_or_else(|| format!("truncated model: {what}"))
        };
        let header_len = usize::try_from(u64::from_le_bytes(part(8, 8, "header length")?.try_into().unwrap())).map_err(|_| "truncated model: header")?;
        let raw: RawModel = serde_json::from_slice(part(16, header_len, "header")?).map_err(|e| e.to_string())?;
        let mut at = (16 + header_len).div_ceil(8) * 8;
        let pool: Vec<f64> = part(at, raw.pool_count.checked_mul(8).ok_or("truncated model: constants")?, "constants")?
            .chunks_exact(8).map(|b| f64::from_le_bytes(b.try_into().unwrap())).collect();
        at += 8 * pool.len();
        let mut codes = Vec::with_capacity(raw.functions.len());
        for f in &raw.functions {
            if f.code_len % ops::WIDTH != 0 { return Err(format!("{}: code length {} is not a whole number of instructions", f.name, f.code_len)); }
            let data = part(at, f.code_len.checked_mul(4).ok_or("truncated model: code")?, &f.name)?;
            at += data.len();
            let mut code = decode(&f.name, data)?;
            link(&f.name, &mut code)?;
            codes.push(code);
        }
        Model::assemble(raw, pool, codes)
    }

    fn assemble(raw: RawModel, pool: Vec<f64>, codes: Vec<Vec<Ins>>) -> Result<Model, String> {
        let prepared = match &raw.prepared {
            Some(mark) if mark == BUILD => true,
            Some(mark) => return Err(format!("{STALE} ({mark}, this is {BUILD})")),
            None => false,
        };
        let mut functions = Vec::new();
        for (f, code) in raw.functions.iter().zip(codes) {
            functions.push(Function {
                name: f.name.clone(),
                params: f.params.bytes().collect(),
                nf: f.nf.max(1),
                nb: f.nb.max(1),
                nv: f.nv,
                ret_kind: match f.ret.0.as_str() { "" => 0, "b" => 2, _ => 1 },
                ret: f.ret.1,
                code,
            });
        }
        let mut model = Model {
            n_state: raw.n_state,
            n_slot: raw.n_slot,
            pool,
            functions,
            entry: raw.entry,
            run: raw.run,
            records: raw.records,
            slot_names: raw.slot_names.into_iter().map(|n| n.unwrap_or_default()).collect(),
            prepared,
        };
        model.check()?;
        // a prepared model was settled before it was saved
        if !prepared { model.settle(); }
        Ok(model)
    }

    /// The model in the binary format, for `load`. A prepared model carries this kernel's build mark.
    pub fn save(&self) -> Vec<u8> {
        let functions: Vec<serde_json::Value> = self.functions.iter().map(|f| serde_json::json!({
            "name": f.name, "params": String::from_utf8_lossy(&f.params), "nf": f.nf, "nb": f.nb, "nv": f.nv,
            "ret": [match f.ret_kind { 1 => "f", 2 => "b", _ => "" }, f.ret], "code_len": f.code.len() * ops::WIDTH,
        })).collect();
        let header = serde_json::to_vec(&serde_json::json!({
            "n_state": self.n_state, "n_slot": self.n_slot, "pool_count": self.pool.len(), "functions": functions,
            "entry": self.entry, "run": self.run, "records": self.records, "slot_names": self.slot_names,
            "prepared": if self.prepared { Some(BUILD) } else { None },
        })).expect("header");
        let instructions: usize = self.functions.iter().map(|f| f.code.len()).sum();
        let mut out = Vec::with_capacity(32 + header.len() + 8 * self.pool.len() + 4 * ops::WIDTH * instructions);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        while out.len() % 8 != 0 { out.push(0); }
        for value in &self.pool { out.extend_from_slice(&value.to_le_bytes()); }
        for function in &self.functions {
            for i in &function.code {
                // (an instruction at a time: the output grows once for six integers)
                let mut bytes = [0; 4 * ops::WIDTH];
                for (k, value) in [i.op as i32, i.a, i.b, i.c, i.d, i.e].into_iter().enumerate() { bytes[4 * k..4 * k + 4].copy_from_slice(&value.to_le_bytes()); }
                out.extend_from_slice(&bytes);
            }
        }
        out
    }

    /// Everything a function names must exist: its registers of each kind, its constants, the
    /// memory it reads and writes, the functions the model's entry points to. Checked once here,
    /// so the executors need no checks while running, whatever file the model came from.
    pub fn check(&self) -> Result<(), String> {
        let count = self.functions.len();
        let entry = &self.entry;
        // every use the model makes of a function, with the output that use lets it address:
        // the derivatives, a record's row, one time per unit, nothing for the rest
        let mut uses: Vec<(usize, &str, usize)> = vec![(entry.init, "init", 0), (entry.evaluate, "evaluate", self.n_state), (entry.sync, "sync", 0)];
        if entry.reconcile >= 0 { uses.push((entry.reconcile as usize, "reconcile", 0)); }
        for unit in &entry.units { for fid in [unit.next, unit.protect, unit.sense, unit.actuate] { uses.push((fid, "a unit", 0)); } }
        for &fid in &entry.actions { uses.push((fid, "an action", 0)); }
        for record in &self.records { uses.push((record.fid, "a record", record.width)); }
        if let Some(fid) = entry.next_all { uses.push((fid, "the merged next-event function", entry.units.len())); }
        if let Some(fid) = entry.scalar { uses.push((fid, "the scalar derivative", self.n_state)); }
        if let Some(stage) = entry.stage {
            for fid in [stage.slots, stage.time].into_iter().flatten() { uses.push((fid, "a part of evaluate", 0)); }
            uses.push((stage.state, "a part of evaluate", self.n_state));
        }
        // a function with several uses may address what every one of them gives it; one with none, nothing
        let mut output: Vec<Option<usize>> = vec![None; count];
        for (fid, what, size) in uses {
            if fid >= count { return Err(format!("{what} names function {fid}, and there are {count}")); }
            output[fid] = Some(output[fid].map_or(size, |before| before.min(size)));
        }
        let output: Vec<usize> = output.into_iter().map(|size| size.unwrap_or(0)).collect();
        // sizes a real model never comes near, and run settings the stepping loop cannot work with
        let limit = 1usize << 28;
        let registers = self.functions.iter().try_fold(0usize, |sum, f| [f.nf, f.nb, f.nv].iter().try_fold(sum, |sum, &n| sum.checked_add(n)));
        if self.n_state > limit || self.n_slot > limit || self.records.iter().any(|r| r.width > limit) || registers.is_none_or(|sum| sum > limit) {
            return Err("a size in the model is beyond any real model".to_string());
        }
        let run = &self.run;
        let positive = |value: f64| value.is_finite() && value > 0.0;
        if !positive(run.dt) || !positive(run.output_period) || !run.end.is_finite() || run.end < 0.0
            || !run.time_eps.is_finite() || run.time_eps < 0.0 || run.action_times.iter().any(|t| !t.is_finite())
            || run.action_times.len() != entry.actions.len() {
            return Err("the run settings are not usable".to_string());
        }
        if self.slot_names.len() > self.n_slot { return Err("more slot names than slots".to_string()); }
        for (fid, function) in self.functions.iter().enumerate() {
            let sizes = [self.n_slot, self.n_state, output[fid]];
            if function.ret_kind == 1 && function.ret >= function.nf || function.ret_kind == 2 && function.ret >= function.nb {
                return Err(format!("{}: result register out of range", function.name));
            }
            let reals = function.params.iter().filter(|&&p| p != b'b').count();
            if reals > function.nf || function.params.len() - reals > function.nb {
                return Err(format!("{}: more parameters than registers", function.name));
            }
            // Per opcode, what each operand must be below. An operand is an i32: read as u32, a
            // negative one is 2^31 or more, beyond every limit there is (the registers are fewer by
            // the check above). One that may be anything is given a limit beyond every u32, and one
            // that names memory the limit 0 here: those are judged one by one below.
            let by_ask = [function.nf as u64, function.nb as u64, function.nv as u64, self.pool.len().min(1 << 31) as u64, 2, u64::MAX, 0, 0, 0, 0, 0, 0];
            let limits = ASKS.map(|asks| asks.map(|ask| by_ask[ask as usize]));
            let below = |value: i32, limit: u64| (value as u32 as u64) < limit;
            let within = |space: usize, first: i64, count: i64| space < 3 && first >= 0 && count >= 1 && (first + count) as usize <= sizes[space];
            // the instructions are checked each for itself: a long function in pieces, on several threads
            let pieces = function.code.chunks(PIECE).enumerate();
            crate::par::map(pieces, || (), |_, (piece, code)| {
                for (index, i) in code.iter().enumerate() {
                    let fail = |what: String| Err(format!("{} instruction {}: {what}", function.name, piece * PIECE + index));
                    let Some(limit) = limits.get(i.op as usize) else { return fail(format!("unknown opcode {}", i.op)) };
                    let values = [i.a, i.b, i.c, i.d, i.e];
                    // most instructions name registers and constants only: one test without branches settles them
                    let mut fine = true;
                    for k in 0..values.len() { fine &= below(values[k], limit[k]); }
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
                            _ => below(values[k], limit[k]),
                        };
                        if !ok { return fail(format!("{} operand {} ({}) is out of range", ops::NAMES[i.op as usize], k + 1, values[k])); }
                    }
                }
                Ok(())
            }).into_iter().collect::<Result<(), String>>()?;
        }
        Ok(())
    }

    /// A register read on some path before anything was assigned to it would hold zero in compiled
    /// code and a leftover in the interpreter: give such registers an explicit zero at entry.
    pub fn settle(&mut self) -> usize {
        let zero = match self.pool.iter().position(|v| v.to_bits() == 0) {
            Some(index) => index,
            None => { self.pool.push(0.0); self.pool.len() - 1 }
        };
        let mut total = 0;
        for function in self.functions.iter_mut() {
            let need = unassigned(function);
            if need.iter().all(|list| list.is_empty()) { continue; }
            total += need.iter().map(|list| list.len()).sum::<usize>();
            let ins = |op: i64, a: usize, b: usize, c: usize| Ins { op: op as u8, a: a as i32, b: b as i32, c: c as i32, d: 0, e: 0, target: 0 };
            let mut code: Vec<Ins> = need[0].iter().map(|&r| ins(ops::CONST, r, zero, 0)).collect();
            code.extend(need[1].iter().map(|&r| ins(ops::BCONST, r, 0, 0)));
            code.extend(need[2].iter().map(|&r| ins(ops::VCONST, r, zero, zero)));
            code.extend_from_slice(&function.code);
            function.code = code;
            link(&function.name, &mut function.code).expect("link");
        }
        total
    }
}

/// A model file larger than this is not worth keeping prepared: finding and reading the copy
/// costs more than preparing again.
pub const LARGEST_KEPT: usize = 64 << 20;

/// How the error for a prepared model from another kernel build starts.
pub const STALE: &str = "prepared by another kernel build";

/// The registers a function may read before assigning them, per kind: f64, bool, vector.
fn unassigned(function: &Function) -> [Vec<usize>; 3] {
    #[derive(Default)]
    struct Frame {
        is_loop: bool,
        is_if: bool,
        saw_else: bool,
        // where in `log` this construct's part starts
        base: usize,
        // for each way out of the construct seen so far (a branch, the end of the first arm):
        // what that path assigned inside it
        ways: Vec<Vec<(u8, usize)>>,
    }
    let kind = |role: u8| match role { b'F' | b'f' => 0u8, b'B' | b'b' => 1, _ => 2 };
    let mut set: [Vec<bool>; 3] = [vec![false; function.nf], vec![false; function.nb], vec![false; function.nv]];
    for (k, parameter) in function.params.iter().enumerate() {
        // parameters arrive in the first registers of their kind, in order
        let before = function.params[..k].iter().filter(|&&p| (p == b'b') == (*parameter == b'b')).count();
        set[(*parameter == b'b') as usize][before] = true;
    }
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
    let result = match function.ret_kind { 1 => Some((0usize, function.ret)), 2 => Some((1, function.ret)), _ => None };
    let mut result_unset = false;
    for i in &function.code {
        let op = i.op as i64;
        if reachable && op == ops::RET { if let Some((k, r)) = result { if !set[k][r] { result_unset = true; } } }
        match op {
            ops::IF | ops::BLOCK | ops::LOOP => {
                if reachable && op == ops::IF && !set[1][i.a as usize] { need[1].push(i.a as usize); set[1][i.a as usize] = true; }
                frames.push(Frame { is_loop: op == ops::LOOP, is_if: op == ops::IF, base: log.len(), ..Default::default() });
                continue;
            }
            ops::ELSE => {
                let frame = frames.last_mut().unwrap();
                let first: Vec<(u8, usize)> = log.drain(frame.base..).collect();
                for &(k, r) in &first { set[k as usize][r] = false; }
                if reachable { frame.ways.push(first); }
                frame.saw_else = true;
                // a frame is only opened on a reachable path or skipped as a whole: the other branch starts reachable
                reachable = true;
                continue;
            }
            ops::END => {
                let frame = frames.pop().unwrap();
                last.clear();
                last.extend(log.drain(frame.base..));
                for &(k, r) in &last { set[k as usize][r] = false; }
                // the ways out: those seen so far, the end of the code if it is reached, and past an IF without ELSE
                let paths = frame.ways.iter().map(Vec::as_slice).chain(reachable.then_some(&last[..]));
                let total = frame.ways.len() + reachable as usize + (frame.is_if && !frame.saw_else) as usize;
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
        let values = [i.a, i.b, i.c, i.d, i.e];
        let roles = ops::ROLES[i.op as usize].as_bytes();
        for (position, role) in roles.iter().enumerate() {
            if matches!(role, b'f' | b'b' | b'v') {
                let (k, r) = (kind(*role) as usize, values[position] as usize);
                if !set[k][r] { need[k].push(r); set[k][r] = true; }
            }
        }
        for (position, role) in roles.iter().enumerate() {
            if matches!(role, b'F' | b'B' | b'V') {
                let (k, r) = (kind(*role), values[position] as usize);
                if !set[k as usize][r] { set[k as usize][r] = true; log.push((k, r)); }
            }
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
