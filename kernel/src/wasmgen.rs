//! Lower model functions to WebAssembly, for hosts with a WebAssembly engine and no compiler.
//!
//! A module holds the functions found worth generating since the last one (`Tiered` below asks
//! `tier::decide`), each `(i32 slots, i32 y, i32 out, f64 t) -> f64`, whole or cut down to the parts
//! that go on running (`tier::cut`). It imports, from the namespace `k`:
//!   `memory`  the kernel's linear memory (the three pointers are addresses in it),
//!   and the math functions it uses (`sin`, ..., `sincos`, `trap`), which the host takes from the
//!   kernel's exports so that results are the interpreter's.
//! It exports each function under the number of its place in the kernel's function table, where the
//! host puts it: model function `fid` has one place for good, so a function generated again replaces
//! its older code. The kernel calls them by table index. (The module does not write the table itself:
//! an engine then keeps the table up to date in every module ever made, and growing it for the next
//! model took milliseconds.) The IR's control flow is WebAssembly's, so IF/ELSE/END, BLOCK,
//! LOOP, BR and BRIF map one to one; f64 registers are f64 locals and bool registers are i32 locals.
//! The two-lane vector registers of `vec::pair` are v128 locals and its instructions are f64x2
//! instructions of the fixed-width SIMD proposal (every engine has had it since 2021-2023).
//!
//! Where control would enter a part that was left out (`EXIT`), the function says so and returns,
//! and the interpreter runs the call again; `tier::cut` has seen to it that it can.

use crate::model::{Function, Model};
use crate::ops::*;

/// One function to generate: its place in the function table, and the function, whole or cut down.
pub struct Part<'a> {
    pub place: u32,
    pub function: &'a Function,
}

/// Addresses in the kernel's memory that generated code writes to.
#[derive(Clone, Copy)]
pub struct Cells {
    /// Eight bytes that may be overwritten at any time (the cosine of SINCOS passes through them).
    pub scratch: u32,
    /// A byte that a function sets to 1 when its call comes to an EXIT.
    pub left: u32,
}

pub struct Generated {
    /// The module.
    pub bytes: Vec<u8>,
    /// Per function: name, instructions, registers, locals, registers that are constants, that wait on
    /// the operand stack, that nothing reads, and that keep a local of their own; bytes of code; exits.
    pub report: Vec<(String, [usize; 9])>,
}

// value types
const I32: u8 = 0x7F;
const F64: u8 = 0x7C;
const V128: u8 = 0x7B;
// the module's function types
const T_MODEL: u8 = 0; // (i32, i32, i32, f64) -> f64
const T_F1: u8 = 1; // (f64) -> f64
const T_F2: u8 = 2; // (f64, f64) -> f64
const T_SINCOS: u8 = 3; // (f64, i32) -> f64: returns the sine, stores the cosine at the address
const T_TRAP: u8 = 4; // (i32) -> ()

/// Imported functions: the instruction that needs it, its import name, its type.
pub const HOST: [(i64, &str, u8); 19] = [
    (SIN, "sin", T_F1), (COS, "cos", T_F1), (TAN, "tan", T_F1), (EXP, "exp", T_F1), (LOG, "log", T_F1),
    (ATAN, "atan", T_F1), (ASIN, "asin", T_F1), (ACOS, "acos", T_F1), (SINH, "sinh", T_F1),
    (COSH, "cosh", T_F1), (TANH, "tanh", T_F1), (LOG10, "log10", T_F1),
    (ATAN2, "atan2", T_F2), (POW, "pow", T_F2), (HYPOT, "hypot", T_F2), (FMOD, "fmod", T_F2),
    (REMAINDER, "remainder", T_F2), (SINCOS, "sincos", T_SINCOS), (TRAP, "trap", T_TRAP),
];

// instructions
const UNREACHABLE: u8 = 0x00;
const W_BLOCK: u8 = 0x02;
const W_LOOP: u8 = 0x03;
const W_IF: u8 = 0x04;
const W_ELSE: u8 = 0x05;
const W_END: u8 = 0x0B;
const W_BR: u8 = 0x0C;
const W_BR_IF: u8 = 0x0D;
const RETURN: u8 = 0x0F;
const CALL: u8 = 0x10;
const DROP: u8 = 0x1A;
const W_SELECT: u8 = 0x1B;
const LOCAL_GET: u8 = 0x20;
const LOCAL_SET: u8 = 0x21;
const LOCAL_TEE: u8 = 0x22;
const F64_LOAD: u8 = 0x2B;
const F64_STORE: u8 = 0x39;
const I32_STORE8: u8 = 0x3A;
const I32_CONST: u8 = 0x41;
const I64_CONST: u8 = 0x42;
const F64_CONST: u8 = 0x44;
const I32_EQ: u8 = 0x46;
const I32_NE: u8 = 0x47;
const I32_GE_U: u8 = 0x4F;
const F64_EQ: u8 = 0x61;
const F64_NE: u8 = 0x62;
const F64_LT: u8 = 0x63;
const F64_GT: u8 = 0x64;
const F64_LE: u8 = 0x65;
const F64_GE: u8 = 0x66;
const I32_ADD: u8 = 0x6A;
const I32_AND: u8 = 0x71;
const I32_OR: u8 = 0x72;
const I32_XOR: u8 = 0x73;
const I32_SHL: u8 = 0x74;
const I64_SHR_U: u8 = 0x88;
const F64_ABS: u8 = 0x99;
const F64_NEG: u8 = 0x9A;
const F64_CEIL: u8 = 0x9B;
const F64_FLOOR: u8 = 0x9C;
const F64_TRUNC: u8 = 0x9D;
const F64_SQRT: u8 = 0x9F;
const F64_ADD: u8 = 0xA0;
const F64_SUB: u8 = 0xA1;
const F64_MUL: u8 = 0xA2;
const F64_DIV: u8 = 0xA3;
const I32_WRAP_I64: u8 = 0xA7;
const F64_CONVERT_I32_U: u8 = 0xB8;
const I64_REINTERPRET_F64: u8 = 0xBD;
const VOID: u8 = 0x40; // block type: no result
// vector instructions: this prefix, then the instruction's number as LEB128
const SIMD: u8 = 0xFD;
const V128_LOAD: u8 = 0x00;
const V128_STORE: u8 = 0x0B;
const V128_CONST: u8 = 0x0C;
const I8X16_SHUFFLE: u8 = 0x0D;
const F64X2_SPLAT: u8 = 0x14;
const F64X2_EXTRACT_LANE: u8 = 0x21;
const F64X2_REPLACE_LANE: u8 = 0x22;
const F64X2_ABS: u8 = 0xEC;
const F64X2_NEG: u8 = 0xED;
const F64X2_SQRT: u8 = 0xEF;
const F64X2_ADD: u8 = 0xF0;
const F64X2_SUB: u8 = 0xF1;
const F64X2_MUL: u8 = 0xF2;
const F64X2_DIV: u8 = 0xF3;
const F64X2_PMIN: u8 = 0xF6; // pmin(a, b) = b < a ? b : a, which is MIN
const F64X2_PMAX: u8 = 0xF7; // pmax(a, b) = a < b ? b : a, which is MAX

fn leb(out: &mut Vec<u8>, mut value: u64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if value == 0 { out.push(byte); return; }
        out.push(byte | 0x80);
    }
}

fn sleb(out: &mut Vec<u8>, mut value: i64) {
    loop {
        let byte = (value & 0x7F) as u8;
        value >>= 7;
        if (value == 0 && byte & 0x40 == 0) || (value == -1 && byte & 0x40 != 0) { out.push(byte); return; }
        out.push(byte | 0x80);
    }
}

fn name(out: &mut Vec<u8>, text: &str) {
    leb(out, text.len() as u64);
    out.extend_from_slice(text.as_bytes());
}

fn section(module: &mut Vec<u8>, id: u8, payload: &[u8]) {
    module.push(id);
    leb(module, payload.len() as u64);
    module.extend_from_slice(payload);
}

/// A module of `parts`, functions of `model`. `packed` chooses how registers become locals (see
/// `layout`); the instructions and their order are the same either way.
pub fn generate(model: &Model, parts: &[Part], cells: Cells, packed: bool) -> Generated {
    // which host functions are needed, and their function indices (imports come first)
    let mut needed = [false; 256];
    for part in parts {
        for i in &part.function.code { needed[i.op as usize] = true; }
    }
    let mut host = [u32::MAX; 256];
    let mut imports = 0u32;
    for (op, _, _) in HOST {
        if needed[op as usize] { host[op as usize] = imports; imports += 1; }
    }

    let mut module: Vec<u8> = Vec::new();
    module.extend_from_slice(b"\0asm\x01\0\0\0");
    let mut s: Vec<u8> = Vec::new();

    // types
    s.push(5);
    s.extend_from_slice(&[0x60, 4, I32, I32, I32, F64, 1, F64]);
    s.extend_from_slice(&[0x60, 1, F64, 1, F64]);
    s.extend_from_slice(&[0x60, 2, F64, F64, 1, F64]);
    s.extend_from_slice(&[0x60, 2, F64, I32, 1, F64]);
    s.extend_from_slice(&[0x60, 1, I32, 0]);
    section(&mut module, 1, &s);

    // imports: functions first (so their indices start at 0), then the memory
    s.clear();
    leb(&mut s, imports as u64 + 1);
    for (op, text, kind) in HOST {
        if needed[op as usize] { name(&mut s, "k"); name(&mut s, text); s.push(0x00); s.push(kind); }
    }
    name(&mut s, "k"); name(&mut s, "memory"); s.extend_from_slice(&[0x02, 0x00, 0x00]);
    section(&mut module, 2, &s);

    // functions
    s.clear();
    leb(&mut s, parts.len() as u64);
    for _ in parts { s.push(T_MODEL); }
    section(&mut module, 3, &s);

    // exports: function k under the number of its place
    s.clear();
    leb(&mut s, parts.len() as u64);
    for (k, part) in parts.iter().enumerate() {
        name(&mut s, &part.place.to_string());
        s.push(0x00);
        leb(&mut s, imports as u64 + k as u64);
    }
    section(&mut module, 7, &s);

    // code
    s.clear();
    leb(&mut s, parts.len() as u64);
    let mut body: Vec<u8> = Vec::new();
    let mut report = Vec::new();
    for part in parts {
        body.clear();
        let function = part.function;
        let layout = lower(model, function, &host, cells, packed, &mut body);
        let count = |flags: &[bool]| flags.iter().filter(|&&f| f).count();
        report.push((function.name.clone(), [function.code.len(), function.nf + function.nb + function.nv, (layout.f64_locals + layout.i32_locals + layout.v128_locals) as usize,
                     layout.constant.iter().filter(|c| c.is_some()).count(), count(&layout.carried), count(&layout.unread), count(&layout.alone), body.len(),
                     function.code.iter().filter(|i| i.op as i64 == EXIT).count()]));
        leb(&mut s, body.len() as u64);
        s.extend_from_slice(&body);
    }
    section(&mut module, 10, &s);

    // names, for profilers and stack traces
    s.clear();
    name(&mut s, "name");
    let mut names: Vec<u8> = Vec::new();
    leb(&mut names, parts.len() as u64);
    for (k, part) in parts.iter().enumerate() {
        leb(&mut names, imports as u64 + k as u64);
        name(&mut names, &part.function.name);
    }
    s.push(1);
    leb(&mut s, names.len() as u64);
    s.extend_from_slice(&names);
    section(&mut module, 0, &s);

    Generated { bytes: module, report }
}

/// An operand of an instruction that names a register: which of the instruction's five numbers it is
/// (0 for `a`) and the register's kind (0 f64, 1 bool, 2 vector).
#[derive(Clone, Copy)]
struct Operand {
    field: u8,
    kind: u8,
}

const FA: Operand = Operand { field: 0, kind: 0 };
const FB: Operand = Operand { field: 1, kind: 0 };
const FC: Operand = Operand { field: 2, kind: 0 };
const FD: Operand = Operand { field: 3, kind: 0 };
const FE: Operand = Operand { field: 4, kind: 0 };
const BA: Operand = Operand { field: 0, kind: 1 };
const BB: Operand = Operand { field: 1, kind: 1 };
const BC: Operand = Operand { field: 2, kind: 1 };
const BD: Operand = Operand { field: 3, kind: 1 };
const VA: Operand = Operand { field: 0, kind: 2 };
const VB: Operand = Operand { field: 1, kind: 2 };
const VC: Operand = Operand { field: 2, kind: 2 };
const VD: Operand = Operand { field: 3, kind: 2 };

/// What an instruction reads and writes, and how it becomes WebAssembly: the one table `layout` and
/// `lower` both go by, so that where `layout` expects a value is where `lower` pushes it.
#[derive(Clone, Copy)]
struct Form {
    /// The operands read, in the order their values are pushed (twice if pushed twice).
    reads: &'static [Operand],
    /// How many leading reads are the first things the lowering pushes, so may already be on the stack.
    prefix: usize,
    writes: &'static [Operand],
    control: bool,
    /// For most instructions the lowering is: the operands pushed, these bytes (and for a function of the
    /// host, its call), the results popped. None: the instruction has a lowering of its own in `lower`.
    code: Option<&'static [u8]>,
}

/// The form of every instruction, by its number. (An instruction without one fails the build.)
static FORMS: [Form; NAMES.len()] = {
    let mut forms = [form(NOP); NAMES.len()];
    let mut op = 0;
    while op < forms.len() {
        forms[op] = form(op as i64);
        op += 1;
    }
    forms
};

const fn form(op: i64) -> Form {
    const fn pure(reads: &'static [Operand], prefix: usize, writes: &'static [Operand], code: &'static [u8]) -> Form {
        Form { reads, prefix, writes, control: false, code: Some(code) }
    }
    const fn own(reads: &'static [Operand], prefix: usize, writes: &'static [Operand], control: bool) -> Form {
        Form { reads, prefix, writes, control, code: None }
    }
    const fn construct(reads: &'static [Operand], code: &'static [u8]) -> Form {
        Form { reads, prefix: reads.len(), writes: &[], control: true, code: Some(code) }
    }
    const fn unary(code: &'static [u8]) -> Form { pure(&[FB], 1, &[FA], code) }
    const fn binary(code: &'static [u8]) -> Form { pure(&[FB, FC], 2, &[FA], code) }
    const fn compare(code: &'static [u8]) -> Form { pure(&[FB, FC], 2, &[BA], code) }
    const fn logic(code: &'static [u8]) -> Form { pure(&[BB, BC], 2, &[BA], code) }
    const fn vunary(code: &'static [u8]) -> Form { pure(&[VB], 1, &[VA], code) }
    const fn vbinary(code: &'static [u8]) -> Form { pure(&[VB, VC], 2, &[VA], code) }
    match op {
        CONST | LOAD => own(&[], 0, &[FA], false),
        BCONST => own(&[], 0, &[BA], false),
        MOV => own(&[FB], 1, &[FA], false),
        BMOV => own(&[BB], 1, &[BA], false),
        STORE => own(&[FC], 0, &[], false),
        LOADX => own(&[FE], 1, &[FA], false),
        STOREX => own(&[FD, FE], 1, &[], false),
        ADD => binary(&[F64_ADD]),
        SUB => binary(&[F64_SUB]),
        MUL => binary(&[F64_MUL]),
        DIV => binary(&[F64_DIV]),
        // std::min(a, b) = b < a ? b : a and std::max(a, b) = a < b ? b : a (not f64.min / f64.max)
        MIN => pure(&[FC, FB, FC, FB], 0, &[FA], &[F64_LT, W_SELECT]),
        MAX => pure(&[FC, FB, FB, FC], 0, &[FA], &[F64_LT, W_SELECT]),
        NEG => unary(&[F64_NEG]),
        ABS => unary(&[F64_ABS]),
        SQRT => unary(&[F64_SQRT]),
        FLOOR => unary(&[F64_FLOOR]),
        CEIL => unary(&[F64_CEIL]),
        TRUNC => unary(&[F64_TRUNC]),
        // the host's functions: nothing but the call
        SIN | COS | TAN | EXP | LOG | ATAN | ASIN | ACOS | SINH | COSH | TANH | LOG10 => unary(&[]),
        ATAN2 | POW | HYPOT | FMOD | REMAINDER => binary(&[]),
        SINCOS => own(&[FC], 1, &[FA, FB], false),
        EQ => compare(&[F64_EQ]),
        NE => compare(&[F64_NE]),
        LT => compare(&[F64_LT]),
        GT => compare(&[F64_GT]),
        LE => compare(&[F64_LE]),
        GE => compare(&[F64_GE]),
        AND => logic(&[I32_AND]),
        OR => logic(&[I32_OR]),
        BEQ => logic(&[I32_EQ]),
        BNE => logic(&[I32_NE]),
        NOT => pure(&[BB], 1, &[BA], &[I32_CONST, 1, I32_XOR]),
        B2F => pure(&[BB], 1, &[FA], &[F64_CONVERT_I32_U]),
        F2B => pure(&[FB], 1, &[BA], &[F64_CONST, 0, 0, 0, 0, 0, 0, 0, 0, F64_NE]),
        // |x| < infinity
        ISFINITE => pure(&[FB], 1, &[BA], &[F64_ABS, F64_CONST, 0, 0, 0, 0, 0, 0, 0xF0, 0x7F, F64_LT]),
        SIGNBIT => pure(&[FB], 1, &[BA], &[I64_REINTERPRET_F64, I64_CONST, 63, I64_SHR_U, I32_WRAP_I64]),
        SELECT => pure(&[FC, FD, BB], 3, &[FA], &[W_SELECT]),
        BSELECT => pure(&[BC, BD, BB], 3, &[BA], &[W_SELECT]),
        IF => construct(&[BA], &[W_IF, VOID]),
        ELSE => construct(&[], &[W_ELSE]),
        END => construct(&[], &[W_END]),
        BLOCK => construct(&[], &[W_BLOCK, VOID]),
        LOOP => construct(&[], &[W_LOOP, VOID]),
        BRIF => own(&[BB], 1, &[], true),
        // RET reads the function's result, which is no operand of it: see `shapes`
        BR | RET | TRAP | EXIT => own(&[], 0, &[], true),
        NOP => pure(&[], 0, &[], &[]),
        VLOAD | VCONST => own(&[], 0, &[VA], false),
        VSTORE => own(&[VC], 0, &[], false),
        // one register for both lanes is read once: see `shapes`
        VPACK => own(&[FB, FC], 1, &[VA], false),
        VEXTRACT => own(&[VB], 1, &[FA], false),
        VSWAP => pure(&[VB, VB], 2, &[VA], &[SIMD, I8X16_SHUFFLE, 8, 9, 10, 11, 12, 13, 14, 15, 0, 1, 2, 3, 4, 5, 6, 7]),
        // (a vector instruction's number is LEB128: two bytes from 0x80 on)
        VADD => vbinary(&[SIMD, F64X2_ADD, 1]),
        VSUB => vbinary(&[SIMD, F64X2_SUB, 1]),
        VMUL => vbinary(&[SIMD, F64X2_MUL, 1]),
        VDIV => vbinary(&[SIMD, F64X2_DIV, 1]),
        VMIN => vbinary(&[SIMD, F64X2_PMIN, 1]),
        VMAX => vbinary(&[SIMD, F64X2_PMAX, 1]),
        VNEG => vunary(&[SIMD, F64X2_NEG, 1]),
        VABS => vunary(&[SIMD, F64X2_ABS, 1]),
        VSQRT => vunary(&[SIMD, F64X2_SQRT, 1]),
        VSELECT => pure(&[VC, VD, BB], 3, &[VA], &[W_SELECT]),
        _ => panic!("unknown instruction"),
    }
}

/// An instruction's `Form` with its registers, numbered as one file: f64 register r is r, bool register
/// r is nf + r, vector register r is nf + nb + r.
struct Shape {
    reads: [u32; 4],
    writes: [u32; 2],
    n_reads: u8,
    n_writes: u8,
    prefix: u8,
    control: bool,
}

impl Shape {
    fn reads(&self) -> &[u32] { &self.reads[..self.n_reads as usize] }
    fn writes(&self) -> &[u32] { &self.writes[..self.n_writes as usize] }
}

/// The shape of every instruction of a function. `layout` reads them three times and `lower` once.
fn shapes(function: &Function) -> Vec<Shape> {
    let first = [0, function.nf as u32, (function.nf + function.nb) as u32];
    function.code.iter().map(|i| {
        let form = &FORMS[i.op as usize];
        let fields = [i.a, i.b, i.c, i.d, i.e];
        let register = |operand: &Operand| fields[operand.field as usize] as u32 + first[operand.kind as usize];
        let mut s = Shape { reads: [0; 4], writes: [0; 2], n_reads: form.reads.len() as u8, n_writes: form.writes.len() as u8, prefix: form.prefix as u8, control: form.control };
        for (to, from) in s.reads.iter_mut().zip(form.reads) { *to = register(from); }
        for (to, from) in s.writes.iter_mut().zip(form.writes) { *to = register(from); }
        match (i.op as i64, result(function)) {
            (RET, Some(r)) => { s.reads[0] = r; s.n_reads = 1; }
            (VPACK, _) if i.b == i.c => s.n_reads = 1,
            _ => {}
        }
        s
    }).collect()
}

/// The register a function returns, if any.
fn result(function: &Function) -> Option<u32> {
    match function.ret_kind { 1 => Some(function.ret as u32), 2 => Some((function.nf + function.ret) as u32), _ => None }
}

/// Where each register of one function lives in the WebAssembly function.
struct Layout {
    /// The register has one assignment, a constant: every read is that constant (pool index or bool value).
    constant: Vec<Option<i32>>,
    /// The register's one value is assigned once, read once, and waits on the operand stack in between.
    carried: Vec<bool>,
    /// Nothing reads the register.
    unread: Vec<bool>,
    /// The register has a local that it shares with no other.
    alone: Vec<bool>,
    /// The register's local (its index in the function), for the registers that have one.
    local: Vec<u32>,
    f64_locals: u32,
    i32_locals: u32,
    /// The locals of vector registers; they come after the i32 locals.
    v128_locals: u32,
    /// An i32 local for index arithmetic.
    temporary: u32,
}

const NO_LOCAL: u32 = u32::MAX;
/// A generated function's parameters come before its locals; the last one is the time.
const PARAMETERS: u32 = 4;
const T: u32 = 3;
/// Values waiting on the operand stack at one time, at most.
const DEEPEST: usize = 24;

struct Frame {
    kind: i64, // IF, BLOCK or LOOP
    entry: Option<Vec<u64>>,
    entry_reachable: bool,
    exit: Option<Vec<u64>>,
}

fn meet(exit: &mut Option<Vec<u64>>, state: &[u64]) {
    match exit {
        None => *exit = Some(state.to_vec()),
        Some(exit) => for (a, b) in exit.iter_mut().zip(state) { *a &= *b; },
    }
}

/// Decide where registers live.
///
/// Plain: every register is a local of its own (zero until assigned, as in the native backend).
/// Packed, which engines compile faster and whose baseline code runs faster:
///   - a register assigned once, by CONST or BCONST, is no local: its reads are the constant;
///   - a register assigned once and read once, by a later instruction of the same straight-line run whose
///     first operands it is, stays on the operand stack (instructions keep their order);
///   - the other registers share locals: two registers whose spans of instructions (first to last
///     occurrence, widened to the end of a loop they enter with a value) do not overlap use the same local.
/// Sharing needs every read to follow an assignment on every path; a register that may be read before
/// it is assigned keeps a local of its own, so it still reads zero.
fn layout(function: &Function, shapes: &[Shape], packed: bool) -> Layout {
    let nf = function.nf as u32;
    let nb = function.nb as u32;
    let n = function.nf + function.nb + function.nv;
    // the kind of local a register needs: f64, i32, v128
    let kind_of = |r: u32| if r < nf { 0usize } else if r < nf + nb { 1 } else { 2 };
    let code = &function.code;
    let result = result(function);
    let parameter = !function.params.is_empty();
    let needs_temporary = code.iter().any(|i| i.op as i64 == LOADX || i.op as i64 == STOREX);

    if !packed {
        // f64 registers, bool registers, the temporary, vector registers
        let mut local: Vec<u32> = (0..n as u32).map(|r| PARAMETERS + r + (r >= nf + nb) as u32).collect();
        if parameter { local[0] = T; }
        return Layout { constant: vec![None; n], carried: vec![false; n], unread: vec![false; n], alone: vec![true; n], local,
                        f64_locals: nf, i32_locals: nb + 1, v128_locals: function.nv as u32, temporary: PARAMETERS + nf + nb };
    }

    // 1. counts, the last occurrence of every register, and which reads might come before any assignment
    let mut uses = vec![0u32; n];
    let mut assignments = vec![0u32; n];
    let mut constant: Vec<Option<i32>> = vec![None; n];
    let mut last = vec![0u32; n];
    let mut early = vec![false; n]; // read where it is not certainly assigned
    let mut assigned = vec![0u64; n.div_ceil(64)];
    let mut reachable = true;
    let mut frames: Vec<Frame> = Vec::new();
    // A register that occurs in a loop and also before it may hold its value from one iteration to the
    // next, so its span is widened to the loop's end. (One that first occurs inside the loop is assigned in
    // every iteration before it is read there, or it is `early`.)
    let mut first = vec![u32::MAX; n];
    let mut loops: Vec<(u32, Vec<u32>)> = Vec::new(); // start, registers held to the end
    let mut held = vec![0u32; n]; // the depth (from 1) of the loop a register is held by
    if parameter { assigned[0] |= 1; }
    for (index, (i, s)) in code.iter().zip(shapes).enumerate() {
        for &r in s.reads().iter().chain(s.writes()) {
            let k = r as usize;
            last[k] = index as u32;
            if first[k] == u32::MAX { first[k] = index as u32; }
            if let Some(depth) = loops.iter().position(|(start, _)| *start > first[k]) {
                if held[k] == 0 || held[k] > depth as u32 + 1 { held[k] = depth as u32 + 1; loops[depth].1.push(r); }
            }
        }
        for &r in s.reads() {
            uses[r as usize] += 1;
            if reachable && assigned[r as usize / 64] >> (r % 64) & 1 == 0 { early[r as usize] = true; }
        }
        for &r in s.writes() {
            assignments[r as usize] += 1;
            assigned[r as usize / 64] |= 1 << (r % 64);
        }
        match i.op as i64 {
            CONST | BCONST => constant[s.writes[0] as usize] = Some(i.b),
            IF => frames.push(Frame { kind: IF, entry: Some(assigned.clone()), entry_reachable: reachable, exit: None }),
            BLOCK => frames.push(Frame { kind: BLOCK, entry: None, entry_reachable: reachable, exit: None }),
            LOOP => { frames.push(Frame { kind: LOOP, entry: None, entry_reachable: reachable, exit: None }); loops.push((index as u32, Vec::new())); }
            ELSE => {
                let frame = frames.last_mut().expect("ELSE outside IF");
                if reachable { meet(&mut frame.exit, &assigned); }
                if let Some(entry) = frame.entry.take() { assigned = entry; }
                reachable = frame.entry_reachable;
            }
            END => {
                let mut frame = frames.pop().expect("unmatched END");
                if frame.kind == LOOP {
                    let depth = loops.len() as u32;
                    for r in loops.pop().unwrap().1 {
                        last[r as usize] = index as u32;
                        if held[r as usize] == depth { held[r as usize] = 0; }
                    }
                } else {
                    if reachable { meet(&mut frame.exit, &assigned); }
                    // an IF without ELSE is also left without running its body
                    if let Some(entry) = &frame.entry { if frame.entry_reachable { meet(&mut frame.exit, entry); } }
                    match frame.exit {
                        Some(exit) => { assigned = exit; reachable = true; }
                        None => reachable = false,
                    }
                }
            }
            BR | BRIF => {
                let target = frames.len() - 1 - i.a as usize;
                // a branch to a loop goes back to its start, where no more is assigned than now
                if reachable && frames[target].kind != LOOP { meet(&mut frames[target].exit, &assigned); }
                if i.op as i64 == BR { reachable = false; }
            }
            RET | TRAP | EXIT => reachable = false,
            _ => {}
        }
    }
    if let Some(r) = result {
        uses[r as usize] += 1;
        last[r as usize] = code.len() as u32;
        if reachable && assigned[r as usize / 64] >> (r % 64) & 1 == 0 { early[r as usize] = true; }
    }
    if parameter { early[0] = true; } // the parameter is not the function's to place
    for r in 0..n {
        if assignments[r] != 1 || early[r] { constant[r] = None; }
    }

    // 2. which values wait on the operand stack: simulate it
    let mut carried = vec![false; n];
    let mut waiting: Vec<u32> = Vec::new();
    for s in shapes {
        let mut take = 0;
        for m in (1..=(s.prefix as usize).min(waiting.len())).rev() {
            if waiting[waiting.len() - m..] == s.reads[..m] { take = m; break; }
        }
        waiting.truncate(waiting.len() - take);
        // a waiting value that is read but is not on top where it is needed goes through a local after all
        for r in &s.reads()[take..] {
            if let Some(position) = waiting.iter().position(|w| w == r) { carried[waiting.remove(position) as usize] = false; }
        }
        if s.control { for r in waiting.drain(..) { carried[r as usize] = false; } }
        for &r in s.writes() {
            let k = r as usize;
            if assignments[k] == 1 && uses[k] == 1 && !early[k] && constant[k].is_none() {
                if waiting.len() == DEEPEST { carried[waiting.remove(0) as usize] = false; }
                carried[k] = true;
                waiting.push(r);
            }
        }
    }
    for r in waiting { carried[r as usize] = false; }

    // 3. locals for the rest, shared between registers whose spans do not overlap
    let unread: Vec<bool> = uses.iter().map(|&u| u == 0).collect();
    let placed = |r: usize| !unread[r] && !carried[r] && constant[r].is_none();
    let mut local = vec![NO_LOCAL; n];
    let mut ends: Vec<(u32, u32)> = (0..n).filter(|&r| placed(r) && !early[r]).map(|r| (last[r], r as u32)).collect();
    ends.sort_unstable();
    let mut cursor = 0;
    let mut free: [Vec<u32>; 3] = [Vec::new(), Vec::new(), Vec::new()];
    let mut next = [0u32; 3];
    if parameter { local[0] = T; }
    let mut late: Vec<u32> = Vec::new(); // registers whose local is free once the current instruction is over
    macro_rules! place { ($register:expr, $index:expr) => {{
        let r: u32 = $register;
        let k = r as usize;
        if local[k] == NO_LOCAL && placed(k) {
            let kind = kind_of(r);
            // a register that may be read before it is assigned never shares
            local[k] = match free[kind].pop() {
                Some(id) if !early[k] => id,
                other => { free[kind].extend(other); next[kind] += 1; next[kind] - 1 }
            };
            if !early[k] && last[k] as usize == $index { late.push(r); }
        }
    }}; }
    // the function ends by reading its result
    let mut end = Shape { reads: [0; 4], writes: [0; 2], n_reads: 0, n_writes: 0, prefix: 0, control: true };
    if let Some(r) = result { (end.reads[0], end.n_reads) = (r, 1); }
    for index in 0..=code.len() {
        let s = shapes.get(index).unwrap_or(&end);
        // A span that ends here ends before this instruction assigns, so a result may take the local of an
        // operand. Not so for a register this instruction itself assigns (a value nothing reads): its
        // local stays taken until the instruction is over, or another result of the instruction would land in it.
        while cursor < ends.len() && ends[cursor].0 as usize == index {
            let r = ends[cursor].1;
            cursor += 1;
            if local[r as usize] == NO_LOCAL { continue; }
            if s.writes().contains(&r) { late.push(r); } else { free[kind_of(r)].push(local[r as usize]); }
        }
        for &r in s.reads().iter().chain(s.writes()) { place!(r, index); }
        for r in late.drain(..) { free[kind_of(r)].push(local[r as usize]); }
    }
    let [f64_locals, mut i32_locals, v128_locals] = next;
    let temporary = PARAMETERS + f64_locals + i32_locals;
    if needs_temporary { i32_locals += 1; }
    for (r, id) in local.iter_mut().enumerate() {
        if *id == NO_LOCAL || (r == 0 && parameter) { continue; }
        *id += PARAMETERS + match kind_of(r as u32) { 0 => 0, 1 => f64_locals, _ => f64_locals + i32_locals };
    }
    let alone = (0..n).map(|r| early[r] && local[r] != NO_LOCAL).collect();
    Layout { constant, carried, unread, alone, local, f64_locals, i32_locals, v128_locals, temporary }
}

/// A function body being written. What `lower` appends is functions, not macros: every use of a macro
/// is expanded where it stands, and `lower` was 91 KB of WebAssembly in the kernel that way, which an
/// engine compiles before it can generate a model's first module (some 3 ms of the 7 that took).
struct Body<'a> {
    model: &'a Model,
    l: &'a Layout,
    nf: u32,
    out: &'a mut Vec<u8>,
}

impl Body<'_> {
    /// An instruction with one index: of a local, a function, a label.
    fn indexed(&mut self, code: u8, index: u32) {
        self.out.push(code);
        leb(self.out, index as u64);
    }
    fn i32(&mut self, value: i32) {
        self.out.push(I32_CONST);
        sleb(self.out, value as i64);
    }
    fn f64(&mut self, value: f64) {
        self.out.push(F64_CONST);
        self.out.extend_from_slice(&value.to_le_bytes());
    }
    /// Push a register's value. (This and `set` are most of what lowering does: kept in its loop.)
    #[inline(always)]
    fn get(&mut self, register: u32) {
        let r = register as usize;
        if let Some(value) = self.l.constant[r] {
            if register < self.nf { self.f64(self.model.pool[value as usize]) } else { self.i32(value as u8 as i32) }
        } else if !self.l.carried[r] {
            self.indexed(LOCAL_GET, self.l.local[r]);
        }
    }
    /// Pop a value into a register.
    #[inline(always)]
    fn set(&mut self, register: u32) {
        let r = register as usize;
        if self.l.unread[r] { self.out.push(DROP) } else if !self.l.carried[r] { self.indexed(LOCAL_SET, self.l.local[r]) }
    }
    /// A load or store (`code`) of element `offset` of the space whose address is on the stack. An
    /// element is an f64, so aligned to eight bytes; a vector is two of them side by side.
    fn memory(&mut self, code: &[u8], offset: i32) {
        self.out.extend_from_slice(code);
        self.out.push(3);
        leb(self.out, offset as u64 * 8);
    }
    /// Push the address of element int(register) of a run of `length` elements of a space; traps outside
    /// the run, as the interpreter does.
    fn element(&mut self, space: i32, length: i32, register: u32) {
        let temporary = self.l.temporary;
        self.get(register);
        self.out.extend_from_slice(&[0xFC, 0x02]); // i32.trunc_sat_f64_s: NaN gives 0, like Rust's `as`
        self.indexed(LOCAL_TEE, temporary);
        if length <= 0 {
            self.out.extend_from_slice(&[DROP, UNREACHABLE]);
        } else {
            self.i32(length);
            self.out.extend_from_slice(&[I32_GE_U, W_IF, VOID, UNREACHABLE, W_END]);
        }
        self.indexed(LOCAL_GET, space as u32);
        self.indexed(LOCAL_GET, temporary);
        self.out.extend_from_slice(&[I32_CONST, 3, I32_SHL, I32_ADD]);
    }
    /// Push what the function returns.
    fn result(&mut self, function: &Function) {
        match function.ret_kind {
            1 => self.get(function.ret as u32),
            2 => { self.get(self.nf + function.ret as u32); self.out.push(F64_CONVERT_I32_U); }
            _ => self.f64(0.0),
        }
    }
}

/// One function body: local declarations, instructions, end.
fn lower(model: &Model, function: &Function, host: &[u32; 256], cells: Cells, packed: bool, out: &mut Vec<u8>) -> Layout {
    let shapes = shapes(function);
    let l = layout(function, &shapes, packed);
    let scratch = cells.scratch;
    out.push(if l.v128_locals > 0 { 3 } else { 2 });
    leb(out, l.f64_locals as u64);
    out.push(F64);
    leb(out, l.i32_locals as u64);
    out.push(I32);
    if l.v128_locals > 0 {
        leb(out, l.v128_locals as u64);
        out.push(V128);
    }

    let mut body = Body { model, l: &l, nf: function.nf as u32, out };
    for (i, s) in function.code.iter().zip(&shapes) {
        if let Some(code) = FORMS[i.op as usize].code {
            for &r in s.reads() { body.get(r); }
            body.out.extend_from_slice(code);
            if host[i.op as usize] != u32::MAX { body.indexed(CALL, host[i.op as usize]); }
            for &r in s.writes() { body.set(r); }
            continue;
        }
        // the others, with their registers as `shapes` numbered them
        let (read, written) = (s.reads, s.writes[0]);
        match i.op as i64 {
            CONST => if l.constant[written as usize].is_none() { body.f64(model.pool[i.b as usize]); body.set(written); }
            BCONST => if l.constant[written as usize].is_none() { body.i32(i.b as u8 as i32); body.set(written); }
            // a move between two registers that share a local is nothing
            MOV | BMOV => if l.local[written as usize] == NO_LOCAL || l.local[written as usize] != l.local[read[0] as usize] { body.get(read[0]); body.set(written); }
            LOAD => { body.indexed(LOCAL_GET, i.b as u32); body.memory(&[F64_LOAD], i.c); body.set(written); }
            STORE => { body.indexed(LOCAL_GET, i.a as u32); body.get(read[0]); body.memory(&[F64_STORE], i.b); }
            LOADX => { body.element(i.b, i.d, read[0]); body.memory(&[F64_LOAD], i.c); body.set(written); }
            STOREX => { body.element(i.a, i.c, read[0]); body.get(read[1]); body.memory(&[F64_STORE], i.b); }
            // the host returns the sine and leaves the cosine in the scratch
            SINCOS => {
                body.get(read[0]);
                body.i32(scratch as i32);
                body.indexed(CALL, host[SINCOS as usize]);
                body.set(written);
                body.i32(scratch as i32);
                body.memory(&[F64_LOAD], 0);
                body.set(s.writes[1]);
            }
            BR => body.indexed(W_BR, i.a as u32),
            BRIF => { body.get(read[0]); body.indexed(W_BR_IF, i.a as u32); }
            RET => { body.result(function); body.out.push(RETURN); }
            TRAP => { body.i32(i.a); body.indexed(CALL, host[TRAP as usize]); body.out.push(UNREACHABLE); }
            // The call is to be run again by the interpreter: say so, where the caller looks after a call
            // of a function that has exits, and return. (What is returned here is not looked at.)
            EXIT => {
                body.i32(0);
                body.i32(1);
                body.out.extend_from_slice(&[I32_STORE8, 0]);
                leb(body.out, cells.left as u64);
                body.indexed(LOCAL_GET, T);
                body.out.push(RETURN);
            }
            VLOAD => { body.indexed(LOCAL_GET, i.b as u32); body.memory(&[SIMD, V128_LOAD], i.c); body.set(written); }
            VSTORE => { body.indexed(LOCAL_GET, i.a as u32); body.get(read[0]); body.memory(&[SIMD, V128_STORE], i.b); }
            VCONST => {
                body.out.extend_from_slice(&[SIMD, V128_CONST]);
                body.out.extend_from_slice(&model.pool[i.b as usize].to_le_bytes());
                body.out.extend_from_slice(&model.pool[i.c as usize].to_le_bytes());
                body.set(written);
            }
            // the first register in both lanes, then the second in lane 1 if it is another
            VPACK => {
                body.get(read[0]);
                body.out.extend_from_slice(&[SIMD, F64X2_SPLAT]);
                if s.n_reads == 2 {
                    body.get(read[1]);
                    body.out.extend_from_slice(&[SIMD, F64X2_REPLACE_LANE, 1]);
                }
                body.set(written);
            }
            VEXTRACT => { body.get(read[0]); body.out.extend_from_slice(&[SIMD, F64X2_EXTRACT_LANE, (i.c & 1) as u8]); body.set(written); }
            other => unreachable!("instruction {other} has a form with code"),
        }
    }
    body.result(function);
    out.push(W_END);
    l
}

/// Runs a model's functions in the interpreter and, as the run shows which of them and which parts
/// of them are worth it (`tier::decide`), as generated code: what `jit` does with threads, done
/// with a host that compiles when the run pauses.
///
/// Every function starts in the interpreter, which records where control goes and counts the
/// instructions it runs. A function is asked for when it is first called (all of it may be cheap
/// enough to generate on the strength of that) and whenever the interpreter has done enough for
/// it since; the run then pauses at the next row it records, and the host has every function that
/// waits decided on (`generate`), compiles the module of what was found worth it, and says when
/// that is in place (`bind`). Where a call comes to a part its code does not have, the code says
/// so and the interpreter runs the call again; what it reaches is in the next look at the function.
///
/// Nothing is measured where speed matters: a call of generated code is a read of the function's
/// present code, the call, and for a function that has exits a look at one byte. The interpreter
/// counts its instructions anyway; the host has the clock and gives the times (`tier::Rates`).
#[cfg(target_arch = "wasm32")]
pub struct Tiered {
    /// Per function: how it runs at present.
    code: Vec<Code>,
    /// Runs what has no code, and the calls that left their code. Also the plain interpreter for a
    /// host that asks for it.
    pub interp: crate::interp::Interp,
    tiers: Vec<Tier>,
    /// The functions asked for, in the order they were.
    waiting: Vec<usize>,
    /// The functions of the module the host is putting in place, and whether each has exits.
    pending: Vec<(usize, bool)>,
    /// The table index of function 0; function `fid` is at `first + fid`.
    first: u32,
    /// How many functions have been generated, the repeated ones included.
    made: u64,
    /// A test of the exits (`stress`): its seed.
    stress: Option<u64>,
    /// A test of that test: see `tier::Fault`.
    pub fault: crate::tier::Fault,
}

/// How a function runs.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy)]
enum Code {
    /// In the interpreter.
    None,
    /// As generated code without exits: a call stays in it, and nothing is asked after it.
    All(Compiled),
    /// As generated code with exits: a call may leave it.
    Parts(Compiled),
}

#[cfg(target_arch = "wasm32")]
type Compiled = unsafe extern "C" fn(*mut f64, *mut f64, *mut f64, f64) -> f64;

/// Where a function stands.
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Copy, PartialEq, Default)]
enum State {
    #[default]
    Idle,
    /// asked for: decided on when the host next generates
    Waiting,
    /// its code is the whole function, or is to stay as it is: it is not asked for again
    Settled,
}

/// What one function has come to. (Nothing here is touched by a call that stays in generated code.)
#[cfg(target_arch = "wasm32")]
#[derive(Clone, Default)]
struct Tier {
    state: State,
    /// It has been called.
    called: bool,
    /// Instructions interpreted for the function since its present code was decided on (ever, if
    /// it has none), and in all; its first call, which is often not like the others, is in neither.
    lost: u64,
    total: u64,
    /// The function is asked for when `lost` reaches this.
    next: u64,
    /// calls of it that were interpreted, the first not counted
    calls: u64,
    /// It has been looked at with the price known (`tier::decide`).
    looked: bool,
    /// What the interpreter has reached since the function was last decided on, in the pieces it
    /// was taken in; and the parts its present code has.
    windows: Vec<Vec<u8>>,
    kept: Vec<u8>,
    /// A tool asked for it (`want`): all of it, or what has run of it.
    wanted: Option<bool>,
    /// For reports: how often it was generated, the calls that left its code, and the instructions
    /// the interpreter ran for those.
    generated: u32,
    exits: u64,
    again: u64,
}

/// Where generated code leaves the cosine of SINCOS, and where it says (with a 1) that a call came
/// to a part the code does not have.
#[cfg(target_arch = "wasm32")]
static mut SCRATCH: f64 = 0.0;
#[cfg(target_arch = "wasm32")]
static mut LEFT: u8 = 0;

#[cfg(target_arch = "wasm32")]
impl Tiered {
    pub fn new(model: &Model) -> Tiered {
        let count = model.functions.len();
        Tiered { code: vec![Code::None; count], interp: crate::interp::Interp::new(model), tiers: vec![Tier::default(); count],
                 waiting: Vec::new(), pending: Vec::new(), first: 0, made: 0, stress: None, fault: Default::default() }
    }

    /// How many functions wait to be decided on.
    pub fn waiting(&self) -> usize { self.waiting.len() }

    /// Ask for function `fid`, unless it is asked for already or settled.
    fn ask(&mut self, fid: usize) {
        if self.tiers[fid].state != State::Idle { return; }
        self.tiers[fid].state = State::Waiting;
        self.waiting.push(fid);
    }

    /// Have function `fid` generated when the host next generates, whatever the run shows: all of
    /// it, or (`parts`) what the interpreter has reached of it after its first call. For tools
    /// and tests.
    pub fn want(&mut self, fid: usize, parts: bool) {
        self.tiers[fid].wanted = Some(parts);
        // (a settled function too)
        if self.tiers[fid].state == State::Settled { self.tiers[fid].state = State::Idle; }
        self.ask(fid);
    }

    /// Test the exits: every function is looked at after every interpreted call and generated
    /// with parts left out at random, so that calls leave their code all the time and at all places.
    /// Code there is already is given up: every function starts again in the interpreter.
    pub fn stress(&mut self, seed: u64) {
        self.stress = Some(seed);
        self.code.fill(Code::None);
        self.waiting.clear();
        for tier in &mut self.tiers { (tier.state, tier.next) = (State::Idle, 0); }
    }

    /// Decide on the functions that wait, and make one module of what is found worth generating,
    /// for the host to instantiate on this instance's memory; None if nothing is. `first` is the
    /// table index the host set aside for the model's function 0; `rates`, the times as it knows them.
    ///
    /// While nothing is known of the price, one function is decided on and the others wait until
    /// its module has told the price: as in `jit`, the derivative in a model with states, else
    /// the function called most often.
    pub fn generate(&mut self, model: &Model, first: u32, packed: bool, rates: &crate::tier::Rates) -> Option<Generated> {
        use crate::tier::{self, Code::{Parts, Whole}};
        self.first = first;
        let priced = rates.price.is_some() || self.stress.is_some();
        let asked = |tier: &Tier| priced || tier.wanted.is_some();
        let mut chosen: Vec<usize> = self.waiting.iter().copied().filter(|&fid| asked(&self.tiers[fid])).collect();
        if !priced {
            let derivative = model.entry.stage.map_or(model.entry.evaluate, |stage| stage.state);
            let ran = |fid: &usize| !asked(&self.tiers[*fid]) && self.tiers[*fid].calls > 0;
            chosen.extend(if model.n_state > 0 { self.waiting.iter().copied().find(|fid| *fid == derivative && ran(fid)) }
                          else { self.waiting.iter().copied().rev().filter(ran).max_by_key(|&fid| self.tiers[fid].calls) });
        }
        self.waiting.retain(|fid| !chosen.contains(fid));
        // the functions to generate: None for all of one, or what it was cut down to
        let mut found: Vec<(usize, Option<Function>)> = Vec::new();
        for fid in chosen {
            let (function, tier) = (&model.functions[fid], &mut self.tiers[fid]);
            // what the interpreter has reached since the function was asked for belongs to the look at it
            if tier.total > 0 { tier.windows.push(self.interp.take(fid)); }
            let windows = std::mem::take(&mut tier.windows);
            let code = match (tier.wanted.take(), self.stress) {
                (Some(false), _) => Some(Whole),
                (Some(true), _) => { tier::join(&mut tier.kept, &windows); Some(Parts(tier::cut(function, &tier.kept))) }
                (None, None) => {
                    let first = rates.price.is_some() && !std::mem::replace(&mut tier.looked, true);
                    tier::decide(function, &mut tier.kept, &windows, tier.lost, tier.total, rates, first)
                }
                (None, Some(seed)) => {
                    tier::join(&mut tier.kept, &windows);
                    (!tier.kept.is_empty()).then(|| Parts(tier::cut(function, &tier::forget(&tier.kept, seed ^ (self.made << 32) ^ fid as u64))))
                }
            };
            tier.state = match code {
                // asked again when the interpreter has done as much again (in the test, at once)
                None => { tier.next = if self.stress.is_some() { 0 } else { 2 * tier.lost }; State::Idle }
                Some(Whole) => { found.push((fid, None)); State::Settled }
                Some(Parts(mut short)) => {
                    (tier.lost, tier.next) = (0, 0);
                    tier::damage(&mut short, self.fault, |_| 0);
                    let exits = short.code.iter().any(|i| i.op as i64 == EXIT);
                    found.push((fid, Some(short)));
                    if exits { State::Idle } else { State::Settled }
                }
            };
            // what was generated before the price was known gets its first look when it is
            if !priced { self.ask(fid); }
        }
        if found.is_empty() { return None; }
        let parts: Vec<Part> = found.iter().map(|(fid, short)| Part { place: first + *fid as u32, function: short.as_ref().unwrap_or(&model.functions[*fid]) }).collect();
        let generated = generate(model, &parts, Cells { scratch: (&raw mut SCRATCH) as u32, left: (&raw mut LEFT) as u32 }, packed);
        self.pending = found.iter().zip(&generated.report).map(|((fid, _), (_, numbers))| (*fid, numbers[8] > 0)).collect();
        self.made += found.len() as u64;
        Some(generated)
    }

    /// The module of the last `generate` is in place: its functions run from now on.
    ///
    /// # Safety
    /// The module has been instantiated on this instance's memory and its functions are in the table.
    pub unsafe fn bind(&mut self) {
        for (fid, exits) in std::mem::take(&mut self.pending) {
            // on wasm32 a function pointer is an index into the function table
            let function = unsafe { std::mem::transmute::<usize, Compiled>(self.first as usize + fid) };
            self.code[fid] = if exits { Code::Parts(function) } else { Code::All(function) };
            self.tiers[fid].generated += 1;
        }
    }

    /// Per function that was generated: its name, how often, the calls that left its code and the
    /// instructions the interpreter ran for them; as JSON.
    pub fn report(&self, model: &Model) -> String {
        let rows: Vec<String> = self.tiers.iter().zip(&model.functions).filter(|(tier, _)| tier.generated > 0).map(|(tier, function)| format!(
            "{{\"name\":{},\"generated\":{},\"exits\":{},\"again\":{}}}", serde_json::to_string(&function.name).unwrap(), tier.generated, tier.exits, tier.again)).collect();
        format!("[{}]", rows.join(","))
    }

    /// A call of a function that has no code for it: none at all, or none for where the call went.
    #[inline(never)]
    fn interpret(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        let before = self.interp.ran;
        let value = self.interp.call(model, fid, t, slots, y, out);
        let ran = self.interp.ran - before;
        let tier = &mut self.tiers[fid];
        if !std::mem::replace(&mut tier.called, true) {
            // a first call is often not like the others (it sets things up): what it reached is no
            // guide and it is not counted, but the function is asked for, in case all of it is cheap
            // enough to generate on the strength of being used
            self.interp.take(fid);
            self.ask(fid);
        } else {
            tier.lost += ran;
            tier.total += ran;
            tier.calls += 1;
            if tier.lost >= tier.next && tier.state == State::Idle {
                let window = self.interp.take(fid);
                self.tiers[fid].windows.push(window);
                self.ask(fid);
            }
        }
        value
    }
}

#[cfg(target_arch = "wasm32")]
impl crate::sim::Exec for Tiered {
    /// A run pauses at the next row when functions wait for the host: a row's time is one the run
    /// stops at anyway, so a run paused there records exactly what a run in one piece does.
    fn pause(&self) -> bool { !self.waiting.is_empty() }

    #[inline]
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        match self.code[fid] {
            Code::All(function) => unsafe { function(slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr(), t) },
            Code::Parts(function) => {
                let value = unsafe { function(slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr(), t) };
                if unsafe { LEFT } == 0 { return value; }
                unsafe { LEFT = 0; }
                let before = self.interp.ran;
                let value = self.interpret(model, fid, t, slots, y, out);
                self.tiers[fid].exits += 1;
                self.tiers[fid].again += self.interp.ran - before;
                value
            }
            Code::None => self.interpret(model, fid, t, slots, y, out),
        }
    }
}
