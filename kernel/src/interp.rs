//! The reference executor: runs a function's instructions directly.
//!
//! It also keeps the record of which parts of each function control has reached, which says what
//! is worth compiling (`tier`); keeping it costs nothing that can be measured.

use crate::model::{Function, Model};
use crate::ops::*;

/// Register files, one set per function, reused between calls, and the record of what ran.
pub struct Interp {
    f: Vec<Vec<f64>>,
    b: Vec<Vec<u8>>,
    /// two-lane vector registers (functions that `vec::pair` changed)
    v: Vec<Vec<[f64; 2]>>,
    /// Per function and instruction: whether control has arrived there by a control instruction
    /// (a branch taken or not, the end of a construct) since the record was last taken (`take`).
    /// Instruction 0 counts as arrived at in every call. A stretch without control instructions
    /// has run if its first instruction is marked. Empty until the function is called.
    reached: Vec<Vec<u8>>,
    /// Whether the last call came to an EXIT: the function was one cut down to parts of another
    /// (`tier::cut`) and control would have entered a part that is not there. The interpreter runs
    /// such functions as the reference for the compilers, which do the same in machine code.
    pub left: bool,
    /// Instructions run here so far, in all functions: the interpreter's own clock. What the
    /// interpreter did for a function is the difference before and after, the same on every
    /// machine and in every run. (Counting takes a few percent of the interpreter's time, and the
    /// interpreter only has the time that compiling was not worth.)
    pub ran: u64,
}

#[inline(always)]
pub fn cmin(a: f64, b: f64) -> f64 { if b < a { b } else { a } }
#[inline(always)]
pub fn cmax(a: f64, b: f64) -> f64 { if a < b { b } else { a } }

impl Interp {
    pub fn new(model: &Model) -> Interp {
        Interp {
            f: model.functions.iter().map(|f| vec![0.0; f.nf]).collect(),
            b: model.functions.iter().map(|f| vec![0; f.nb]).collect(),
            v: model.functions.iter().map(|f| vec![[0.0; 2]; f.nv]).collect(),
            reached: vec![Vec::new(); model.functions.len()],
            left: false,
            ran: 0,
        }
    }

    /// Which instructions of function `fid` control has arrived at since the record was taken.
    pub fn record(&self, fid: usize) -> &[u8] { &self.reached[fid] }

    /// Take the record of function `fid`: what it reaches from now on is a record of its own.
    pub fn take(&mut self, fid: usize) -> Vec<u8> { std::mem::take(&mut self.reached[fid]) }

    /// Run function `fid` with `t` as its first f64 parameter; the result as f64 (a bool as 0 or 1).
    pub fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        let function: &Function = &model.functions[fid];
        let f = self.f[fid].as_mut_ptr();
        let b = self.b[fid].as_mut_ptr();
        // a function paired after this interpreter was made has more vector registers than were set aside
        if self.v[fid].len() < function.nv { self.v[fid].resize(function.nv, [0.0; 2]); }
        let v = self.v[fid].as_mut_ptr();
        if !function.params.is_empty() { unsafe { *f = t; } }
        // one more than the instructions: control arrives past the last one when the function ends
        if self.reached[fid].len() != function.code.len() + 1 { self.reached[fid] = vec![0; function.code.len() + 1]; }
        let reached = self.reached[fid].as_mut_ptr();
        self.left = false;
        let mut ran = 0u64;
        let pool = model.pool.as_ptr();
        let code = function.code.as_ptr();
        let count = function.code.len();
        let spaces: [*mut f64; 3] = [slots.as_mut_ptr(), y.as_mut_ptr(), out.as_mut_ptr()];
        let lengths: [usize; 3] = [slots.len(), y.len(), out.len()];
        unsafe {
            let mut pc = 0;
            *reached = 1;
            macro_rules! rf { ($i:expr) => { *f.add($i as usize) }; }
            macro_rules! rb { ($i:expr) => { *b.add($i as usize) }; }
            macro_rules! un { ($i:ident, $e:expr) => {{ let x = rf!($i.b); rf!($i.a) = $e(x); }}; }
            macro_rules! bin { ($i:ident, $e:expr) => {{ let x = rf!($i.b); let y = rf!($i.c); rf!($i.a) = $e(x, y); }}; }
            macro_rules! cmp { ($i:ident, $o:tt) => {{ rb!($i.a) = (rf!($i.b) $o rf!($i.c)) as u8; }}; }
            // vector registers: each lane is computed by the scalar operation
            macro_rules! rv { ($i:expr) => { *v.add($i as usize) }; }
            macro_rules! vun { ($i:ident, $e:expr) => {{ let x = rv!($i.b); rv!($i.a) = [$e(x[0]), $e(x[1])]; }}; }
            macro_rules! vbin { ($i:ident, $e:expr) => {{ let x = rv!($i.b); let y = rv!($i.c); rv!($i.a) = [$e(x[0], y[0]), $e(x[1], y[1])]; }}; }
            // after a control instruction: note where control went
            macro_rules! go { ($to:expr) => {{ pc = $to; *reached.add(pc) = 1; }}; }
            while pc < count {
                let i = &*code.add(pc);
                pc += 1;
                ran += 1;
                match i.op as i64 {
                    CONST => rf!(i.a) = *pool.add(i.b as usize),
                    BCONST => rb!(i.a) = i.b as u8,
                    MOV => rf!(i.a) = rf!(i.b),
                    BMOV => rb!(i.a) = rb!(i.b),
                    LOAD => {
                        debug_assert!((i.c as usize) < lengths[i.b as usize]);
                        rf!(i.a) = *spaces[i.b as usize].add(i.c as usize)
                    }
                    STORE => {
                        debug_assert!((i.b as usize) < lengths[i.a as usize]);
                        *spaces[i.a as usize].add(i.b as usize) = rf!(i.c)
                    }
                    LOADX => {
                        let index = rf!(i.e) as i64;
                        if index < 0 || index >= i.d as i64 { panic!("{}: the model stopped: index {} outside {}", function.name, index, i.d); }
                        rf!(i.a) = *spaces[i.b as usize].add(i.c as usize + index as usize)
                    }
                    STOREX => {
                        let index = rf!(i.d) as i64;
                        if index < 0 || index >= i.c as i64 { panic!("{}: the model stopped: index {} outside {}", function.name, index, i.c); }
                        *spaces[i.a as usize].add(i.b as usize + index as usize) = rf!(i.e)
                    }
                    ADD => bin!(i, |x: f64, y: f64| x + y),
                    SUB => bin!(i, |x: f64, y: f64| x - y),
                    MUL => bin!(i, |x: f64, y: f64| x * y),
                    DIV => bin!(i, |x: f64, y: f64| x / y),
                    MIN => bin!(i, cmin),
                    MAX => bin!(i, cmax),
                    NEG => un!(i, |x: f64| -x),
                    ABS => un!(i, f64::abs),
                    SQRT => un!(i, f64::sqrt),
                    FLOOR => un!(i, f64::floor),
                    CEIL => un!(i, f64::ceil),
                    TRUNC => un!(i, f64::trunc),
                    SIN => un!(i, libm::sin),
                    COS => un!(i, libm::cos),
                    TAN => un!(i, libm::tan),
                    EXP => un!(i, libm::exp),
                    LOG => un!(i, libm::log),
                    ATAN => un!(i, libm::atan),
                    ASIN => un!(i, libm::asin),
                    ACOS => un!(i, libm::acos),
                    SINH => un!(i, libm::sinh),
                    COSH => un!(i, libm::cosh),
                    TANH => un!(i, libm::tanh),
                    LOG10 => un!(i, libm::log10),
                    ATAN2 => bin!(i, libm::atan2),
                    POW => bin!(i, libm::pow),
                    HYPOT => bin!(i, libm::hypot),
                    FMOD => bin!(i, libm::fmod),
                    REMAINDER => bin!(i, libm::remainder),
                    SINCOS => { let (sin, cos) = libm::sincos(rf!(i.c)); rf!(i.a) = sin; rf!(i.b) = cos; }
                    NOP => {}
                    EQ => cmp!(i, ==),
                    NE => cmp!(i, !=),
                    LT => cmp!(i, <),
                    GT => cmp!(i, >),
                    LE => cmp!(i, <=),
                    GE => cmp!(i, >=),
                    AND => rb!(i.a) = rb!(i.b) & rb!(i.c),
                    OR => rb!(i.a) = rb!(i.b) | rb!(i.c),
                    NOT => rb!(i.a) = rb!(i.b) ^ 1,
                    BEQ => rb!(i.a) = (rb!(i.b) == rb!(i.c)) as u8,
                    BNE => rb!(i.a) = (rb!(i.b) != rb!(i.c)) as u8,
                    B2F => rf!(i.a) = rb!(i.b) as f64,
                    F2B => rb!(i.a) = (rf!(i.b) != 0.0) as u8,
                    ISFINITE => rb!(i.a) = rf!(i.b).is_finite() as u8,
                    SIGNBIT => rb!(i.a) = rf!(i.b).is_sign_negative() as u8,
                    SELECT => rf!(i.a) = if rb!(i.b) != 0 { rf!(i.c) } else { rf!(i.d) },
                    BSELECT => rb!(i.a) = if rb!(i.b) != 0 { rb!(i.c) } else { rb!(i.d) },
                    IF => go!(if rb!(i.a) == 0 { i.target as usize } else { pc }),
                    ELSE => go!(i.target as usize),
                    END | BLOCK | LOOP => go!(pc),
                    BR => go!(i.target as usize),
                    BRIF => go!(if rb!(i.b) != 0 { i.target as usize } else { pc }),
                    RET => pc = count,
                    EXIT => { self.left = true; self.ran += ran; return 0.0; }
                    TRAP => panic!("{}: the model stopped (code {})", function.name, i.a),
                    VLOAD => {
                        debug_assert!((i.c as usize) + 1 < lengths[i.b as usize]);
                        let p = spaces[i.b as usize].add(i.c as usize);
                        rv!(i.a) = [*p, *p.add(1)]
                    }
                    VSTORE => {
                        debug_assert!((i.b as usize) + 1 < lengths[i.a as usize]);
                        let p = spaces[i.a as usize].add(i.b as usize);
                        let x = rv!(i.c);
                        *p = x[0];
                        *p.add(1) = x[1]
                    }
                    VCONST => rv!(i.a) = [*pool.add(i.b as usize), *pool.add(i.c as usize)],
                    VPACK => rv!(i.a) = [rf!(i.b), rf!(i.c)],
                    VEXTRACT => rf!(i.a) = rv!(i.b)[(i.c & 1) as usize],
                    VSWAP => { let x = rv!(i.b); rv!(i.a) = [x[1], x[0]] }
                    VADD => vbin!(i, |x: f64, y: f64| x + y),
                    VSUB => vbin!(i, |x: f64, y: f64| x - y),
                    VMUL => vbin!(i, |x: f64, y: f64| x * y),
                    VDIV => vbin!(i, |x: f64, y: f64| x / y),
                    VMIN => vbin!(i, cmin),
                    VMAX => vbin!(i, cmax),
                    VNEG => vun!(i, |x: f64| -x),
                    VABS => vun!(i, f64::abs),
                    VSQRT => vun!(i, f64::sqrt),
                    VSELECT => rv!(i.a) = if rb!(i.b) != 0 { rv!(i.c) } else { rv!(i.d) },
                    other => panic!("unknown instruction {other}"),
                }
            }
            self.ran += ran;
            match function.ret_kind {
                1 => rf!(function.ret),
                2 => rb!(function.ret) as f64,
                _ => 0.0,
            }
        }
    }
}
