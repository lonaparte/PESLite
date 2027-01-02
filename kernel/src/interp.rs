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
    /// For tests of what changes functions: a call may run this many instructions and no more.
    /// A function that a change has made run on for ever then fails its test instead of holding it.
    #[cfg(test)]
    pub fuel: Option<u64>,
}

/// Function `fid` of `model` run once on `slots` with `out` for its output (no state): what the parts
/// of the kernel built without the interpreter are given to run a function with (`fold::Run`).
pub fn run(model: &Model, fid: usize, slots: &mut [f64], out: &mut [f64]) { Interp::new(model).call(model, fid, 0.0, slots, &mut [], out); }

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
            #[cfg(test)]
            fuel: None,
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
                #[cfg(test)]
                if self.fuel.is_some_and(|fuel| ran > fuel) { panic!("a call that does not end: more than {} instructions", self.fuel.unwrap()); }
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
                        if index < 0 || index >= i.d as i64 { crate::host::outside(&function.name, rf!(i.e), i.d); pc = count; continue; }
                        rf!(i.a) = *spaces[i.b as usize].add(i.c as usize + index as usize)
                    }
                    STOREX => {
                        let index = rf!(i.d) as i64;
                        if index < 0 || index >= i.c as i64 { crate::host::outside(&function.name, rf!(i.d), i.c); pc = count; continue; }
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
                    EXPM1 => un!(i, libm::expm1),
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
                    CALL => {
                        let places = spaces[i.b as usize].add(i.c as usize);
                        let external = &model.externals[i.a as usize];
                        match (&external.predictive, &external.schedule) {
                            (Some(p), _) => crate::predict::solve(p, std::slice::from_raw_parts_mut(places, i.d as usize)),
                            (_, Some(s)) => crate::schedule::run(s, std::slice::from_raw_parts_mut(places, i.d as usize)),
                            _ => crate::host::call(i.a as u64, t, places, i.d as u64),
                        }
                    }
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
                    // the run ends here, saying what the model says (`host::fail`): the call ends now
                    TRAP => { let (place, what) = model.stop(&function.name, i.a); crate::host::fail(format!("{place}: {what}")); pc = count; }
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

impl crate::sim::Exec for Interp {
    #[inline]
    fn call(&mut self, model: &Model, fid: usize, t: f64, slots: &mut [f64], y: &mut [f64], out: &mut [f64]) -> f64 {
        Interp::call(self, model, fid, t, slots, y, out)
    }
}

#[cfg(test)]
mod tests {
    //! Every instruction on the values where mistakes hide (zeros of both signs, infinities, NaN,
    //! the smallest and very large numbers, ties): what the interpreter computes is what the
    //! instruction is defined to compute, and compiled code computes the same bits.
    use super::*;
    use crate::model::Model;

    const VALUES: [f64; 16] = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -2.5, 3.0, 0.1, 7.0, 1e300, -1e300, 5e-324, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];

    type Expected = Box<dyn Fn(f64, f64, f64) -> Vec<f64>>;

    /// What an instruction with f64 operands `a` (and `b`) is defined to give.
    fn defined(op: i64, a: f64, b: f64) -> f64 {
        let truth = |t: bool| t as u8 as f64;
        match op {
            ADD => a + b, SUB => a - b, MUL => a * b, DIV => a / b,
            // the second operand only when it is strictly the smaller (the larger): of two equal values, or with a NaN, the first
            MIN => if b < a { b } else { a },
            MAX => if a < b { b } else { a },
            NEG => -a, ABS => a.abs(), SQRT => a.sqrt(), FLOOR => a.floor(), CEIL => a.ceil(), TRUNC => a.trunc(),
            SIN => libm::sin(a), COS => libm::cos(a), TAN => libm::tan(a), EXP => libm::exp(a), EXPM1 => libm::expm1(a), LOG => libm::log(a), ATAN => libm::atan(a),
            ASIN => libm::asin(a), ACOS => libm::acos(a), SINH => libm::sinh(a), COSH => libm::cosh(a), TANH => libm::tanh(a), LOG10 => libm::log10(a),
            ATAN2 => libm::atan2(a, b), POW => libm::pow(a, b), HYPOT => libm::hypot(a, b), FMOD => libm::fmod(a, b), REMAINDER => libm::remainder(a, b),
            EQ => truth(a == b), NE => truth(a != b), LT => truth(a < b), GT => truth(a > b), LE => truth(a <= b), GE => truth(a >= b),
            // a number is true when it is not zero (a NaN is true), and its sign is its sign bit
            F2B => truth(a != 0.0), ISFINITE => truth(a.is_finite()), SIGNBIT => truth(a.to_bits() >> 63 == 1),
            MOV => a,
            other => panic!("no definition for instruction {other}"),
        }
    }

    /// One function per instruction (or small construct), each writing up to three results to the
    /// output from the slots a, b, c: registers f1, f2, f3 hold them, b1, b2, b3 whether each is not zero.
    fn cases() -> Vec<(String, Vec<[i64; 6]>, (&'static str, usize), Expected)> {
        let start: Vec<[i64; 6]> = vec![[LOAD, 1, 0, 0, 0, 0], [LOAD, 2, 0, 1, 0, 0], [LOAD, 3, 0, 2, 0, 0], [F2B, 1, 1, 0, 0, 0], [F2B, 2, 2, 0, 0, 0], [F2B, 3, 3, 0, 0, 0]];
        let with = |body: &[[i64; 6]]| -> Vec<[i64; 6]> { start.iter().chain(body).copied().collect() };
        let truth = |t: bool| t as u8 as f64;
        let mut cases: Vec<(String, Vec<[i64; 6]>, (&'static str, usize), Expected)> = Vec::new();
        let name = |op: i64| NAMES[op as usize].to_string();
        for op in [ADD, SUB, MUL, DIV, MIN, MAX, ATAN2, POW, HYPOT, FMOD, REMAINDER] {
            cases.push((name(op), with(&[[op, 4, 1, 2, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, b, _| vec![defined(op, a, b)])));
            // the same with both operands one register, and with the result in an operand's register
            cases.push((name(op) + " of a register with itself", with(&[[op, 4, 1, 1, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, _, _| vec![defined(op, a, a)])));
            cases.push((name(op) + " into its operand", with(&[[op, 2, 1, 2, 0, 0], [STORE, 2, 0, 2, 0, 0]]), ("", 0), Box::new(move |a, b, _| vec![defined(op, a, b)])));
        }
        for op in [NEG, ABS, SQRT, FLOOR, CEIL, TRUNC, SIN, COS, TAN, EXP, EXPM1, LOG, ATAN, ASIN, ACOS, SINH, COSH, TANH, LOG10, MOV] {
            cases.push((name(op), with(&[[op, 4, 1, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, _, _| vec![defined(op, a, 0.0)])));
        }
        for op in [EQ, NE, LT, GT, LE, GE] {
            cases.push((name(op), with(&[[op, 0, 1, 2, 0, 0], [B2F, 4, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, b, _| vec![defined(op, a, b)])));
        }
        for op in [F2B, ISFINITE, SIGNBIT] {
            cases.push((name(op), with(&[[op, 0, 1, 0, 0, 0], [B2F, 4, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, _, _| vec![defined(op, a, 0.0)])));
        }
        let on = |x: f64| x != 0.0;
        let logic: [(i64, fn(bool, bool) -> bool); 4] = [(AND, |x, y| x & y), (OR, |x, y| x | y), (BEQ, |x, y| x == y), (BNE, |x, y| x != y)];
        for (op, rule) in logic {
            cases.push((name(op), with(&[[op, 0, 1, 2, 0, 0], [B2F, 4, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, b, _| vec![truth(rule(on(a), on(b)))])));
        }
        cases.push((name(NOT), with(&[[NOT, 0, 1, 0, 0, 0], [B2F, 4, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, _, _| vec![truth(!on(a))])));
        // a negation is 0 or 1, whatever reads it: as a condition, negated again, compared
        cases.push(("NOT as a condition".into(), with(&[[NOT, 0, 1, 0, 0, 0], [SELECT, 4, 0, 2, 3, 0], [STORE, 2, 0, 4, 0, 0], [NOT, 0, 0, 0, 0, 0], [BEQ, 0, 0, 1, 0, 0], [B2F, 5, 0, 0, 0, 0], [STORE, 2, 1, 5, 0, 0]]), ("", 0),
                    Box::new(move |a, b, c| vec![if !on(a) { b } else { c }, 1.0])));
        cases.push((name(BMOV), with(&[[BMOV, 0, 2, 0, 0, 0], [B2F, 4, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |_, b, _| vec![truth(on(b))])));
        cases.push((name(SELECT), with(&[[SELECT, 4, 3, 1, 2, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, b, c| vec![if on(c) { a } else { b }])));
        cases.push((name(BSELECT), with(&[[BSELECT, 0, 3, 1, 2, 0], [B2F, 4, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0), Box::new(move |a, b, c| vec![truth(if on(c) { on(a) } else { on(b) })])));
        cases.push((name(SINCOS), with(&[[SINCOS, 4, 5, 1, 0, 0], [STORE, 2, 0, 4, 0, 0], [STORE, 2, 1, 5, 0, 0]]), ("", 0), Box::new(move |a, _, _| { let (s, c) = libm::sincos(a); vec![s, c] })));
        cases.push(("IF and ELSE".into(), with(&[[IF, 3, 0, 0, 0, 0], [MOV, 4, 1, 0, 0, 0], [ELSE, 0, 0, 0, 0, 0], [MOV, 4, 2, 0, 0, 0], [END, 0, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0),
                    Box::new(move |a, b, c| vec![if on(c) { a } else { b }])));
        cases.push(("IF without ELSE".into(), with(&[[MOV, 4, 2, 0, 0, 0], [IF, 3, 0, 0, 0, 0], [MOV, 4, 1, 0, 0, 0], [END, 0, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0),
                    Box::new(move |a, b, c| vec![if on(c) { a } else { b }])));
        cases.push(("BLOCK and BRIF".into(), with(&[[MOV, 4, 1, 0, 0, 0], [BLOCK, 0, 0, 0, 0, 0], [BRIF, 0, 3, 0, 0, 0], [MOV, 4, 2, 0, 0, 0], [END, 0, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0),
                    Box::new(move |a, b, c| vec![if on(c) { a } else { b }])));
        cases.push(("BRIF out of two constructs".into(), with(&[[MOV, 4, 1, 0, 0, 0], [BLOCK, 0, 0, 0, 0, 0], [IF, 1, 0, 0, 0, 0], [BRIF, 1, 3, 0, 0, 0], [MOV, 4, 2, 0, 0, 0], [END, 0, 0, 0, 0, 0], [ADD, 4, 4, 4, 0, 0], [END, 0, 0, 0, 0, 0], [STORE, 2, 0, 4, 0, 0]]), ("", 0),
                    Box::new(move |a, b, c| vec![if on(a) { if on(c) { a } else { b + b } } else { a + a }])));
        cases.push(("RET inside an IF".into(), with(&[[STORE, 2, 0, 1, 0, 0], [IF, 3, 0, 0, 0, 0], [RET, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0], [STORE, 2, 0, 2, 0, 0]]), ("", 0),
                    Box::new(move |a, b, c| vec![if on(c) { a } else { b }])));
        // loops: three rounds left by a branch out of the block around the loop, with a branch back to its start; and
        // three rounds as long as a branch back is taken (f5 = 1, f6 the round, f7 = 3)
        let counted: Vec<[i64; 6]> = vec![[BCONST, 0, 1, 0, 0, 0], [B2F, 5, 0, 0, 0, 0], [BCONST, 0, 0, 0, 0, 0], [B2F, 6, 0, 0, 0, 0], [ADD, 7, 5, 5, 0, 0], [ADD, 7, 7, 5, 0, 0], [MOV, 4, 1, 0, 0, 0]];
        let rounds = |body: &[[i64; 6]]| -> Vec<[i64; 6]> { start.iter().chain(&counted).chain(body).chain(&[[STORE, 2, 0, 4, 0, 0], [STORE, 2, 1, 6, 0, 0]]).copied().collect() };
        cases.push(("LOOP left by BRIF, BR back".into(), rounds(&[[BLOCK, 0, 0, 0, 0, 0], [LOOP, 0, 0, 0, 0, 0], [LT, 0, 6, 7, 0, 0], [NOT, 0, 0, 0, 0, 0], [BRIF, 1, 0, 0, 0, 0],
                                                               [ADD, 4, 4, 2, 0, 0], [ADD, 6, 6, 5, 0, 0], [BR, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0]]), ("", 0),
                    Box::new(move |a, b, _| vec![a + b + b + b, 3.0])));
        cases.push(("LOOP with BRIF back".into(), rounds(&[[LOOP, 0, 0, 0, 0, 0], [ADD, 4, 4, 2, 0, 0], [ADD, 6, 6, 5, 0, 0], [LT, 0, 6, 7, 0, 0], [BRIF, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0]]), ("", 0),
                    Box::new(move |a, b, _| vec![a + b + b + b, 3.0])));
        cases.push(("BR back from inside an IF".into(), rounds(&[[BLOCK, 0, 0, 0, 0, 0], [LOOP, 0, 0, 0, 0, 0], [ADD, 6, 6, 5, 0, 0], [LE, 0, 6, 7, 0, 0], [IF, 0, 0, 0, 0, 0], [ADD, 4, 4, 2, 0, 0], [BR, 1, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0],
                                                              [BR, 1, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0]]), ("", 0),
                    Box::new(move |a, b, _| vec![a + b + b + b, 4.0])));
        // the result of a function: an f64 register, a bool register
        cases.push(("an f64 result".into(), with(&[[SUB, 4, 1, 2, 0, 0]]), ("f", 4), Box::new(move |a, b, _| vec![f64::NAN, f64::NAN, f64::NAN, a - b])));
        cases.push(("a bool result".into(), with(&[[LT, 0, 1, 2, 0, 0], [MOV, 0, 3, 0, 0, 0]]), ("b", 0), Box::new(move |a, b, _| vec![f64::NAN, f64::NAN, f64::NAN, truth(a < b)])));
        cases.push(("the time".into(), vec![[STORE, 2, 0, 0, 0, 0]], ("f", 0), Box::new(move |_, _, _| vec![0.375, f64::NAN, f64::NAN, 0.375])));
        // vectors: lane 0 from (a, b), lane 1 from (b, a)
        let pack: Vec<[i64; 6]> = vec![[VPACK, 0, 1, 2, 0, 0], [VPACK, 1, 2, 1, 0, 0]];
        let lanes: Vec<[i64; 6]> = vec![[VEXTRACT, 4, 2, 0, 0, 0], [VEXTRACT, 5, 2, 1, 0, 0], [STORE, 2, 0, 4, 0, 0], [STORE, 2, 1, 5, 0, 0]];
        let vector = |body: &[[i64; 6]]| -> Vec<[i64; 6]> { start.iter().chain(&pack).chain(body).chain(&lanes).copied().collect() };
        for (op, scalar) in [(VADD, ADD), (VSUB, SUB), (VMUL, MUL), (VDIV, DIV), (VMIN, MIN), (VMAX, MAX)] {
            cases.push((name(op), vector(&[[op, 2, 0, 1, 0, 0]]), ("", 0), Box::new(move |a, b, _| vec![defined(scalar, a, b), defined(scalar, b, a)])));
        }
        for (op, scalar) in [(VNEG, NEG), (VABS, ABS), (VSQRT, SQRT)] {
            cases.push((name(op), vector(&[[op, 2, 0, 0, 0, 0]]), ("", 0), Box::new(move |a, b, _| vec![defined(scalar, a, 0.0), defined(scalar, b, 0.0)])));
        }
        cases.push((name(VSWAP), vector(&[[VSWAP, 2, 0, 0, 0, 0]]), ("", 0), Box::new(move |a, b, _| vec![b, a])));
        cases.push((name(VSELECT), vector(&[[VSELECT, 2, 3, 0, 1, 0]]), ("", 0), Box::new(move |a, b, c| if on(c) { vec![a, b] } else { vec![b, a] })));
        cases.push(("VPACK of a register with itself".into(), vector(&[[VPACK, 2, 1, 1, 0, 0]]), ("", 0), Box::new(move |a, _, _| vec![a, a])));
        cases.push(("VLOAD and VSTORE".into(), vec![[VLOAD, 0, 0, 1, 0, 0], [VSTORE, 2, 1, 0, 0, 0], [VLOAD, 1, 0, 0, 0, 0], [VEXTRACT, 4, 1, 1, 0, 0], [STORE, 2, 0, 4, 0, 0]], ("", 0),
                    Box::new(move |_, b, c| vec![b, b, c])));
        cases.push((name(VCONST), vec![[VCONST, 2, 0, 1, 0, 0], [VEXTRACT, 4, 2, 0, 0, 0], [VEXTRACT, 5, 2, 1, 0, 0], [STORE, 2, 0, 4, 0, 0], [STORE, 2, 1, 5, 0, 0], [CONST, 6, 1, 0, 0, 0], [STORE, 2, 2, 6, 0, 0]], ("", 0),
                    Box::new(move |_, _, _| vec![-2.5, 1e300, 1e300])));
        cases
    }

    fn model(cases: &[(String, Vec<[i64; 6]>, (&'static str, usize), Expected)], extra: &str) -> Model {
        let text = |name: &str, code: &[[i64; 6]], ret: (&str, usize)| format!(
            r#"{{"name": "{name}", "params": "f", "nf": 10, "nb": 4, "nv": 3, "ret": ["{}", {}], "code": [{}]}}"#, ret.0, ret.1,
            code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        let functions: Vec<String> = std::iter::once(text("nothing", &[], ("", 0))).chain(cases.iter().map(|case| text(&case.0, &case.1, case.2))).collect();
        let records: Vec<String> = (0..cases.len()).map(|k| format!(r#"{{"name": "r{k}", "columns": [], "width": 3, "fid": {}}}"#, k + 1)).collect();
        let json = format!(
            r#"{{"n_state": 1, "n_slot": 6, "pool": ["-2.5", "1e300"], "functions": [{}{extra}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [], "stop_on_trip": false}},
                "records": [{}], "slot_names": []}}"#, functions.join(","), records.join(","));
        Model::parse(&json).expect("the test model")
    }

    /// The same bits, or both not a number.
    fn same(x: f64, y: f64) -> bool { x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan()) }

    #[test]
    fn every_instruction_on_the_values_where_mistakes_hide() {
        let cases = cases();
        let model = std::sync::Arc::new(model(&cases, ""));
        let mut interp = Interp::new(&model);
        #[cfg(feature = "jit")]
        let mut compiled = crate::jit::Jit::whole(&model, &(1..=cases.len()).collect::<Vec<_>>());
        let mut checked = 0;
        for &a in &VALUES { for &b in &VALUES { for c in [0.0, 1.0, f64::NAN] {
            for (k, (name, _, _, expected)) in cases.iter().enumerate() {
                let want = expected(a, b, c);
                let run = |exec: &mut dyn crate::sim::Exec| -> Vec<f64> {
                    let (mut slots, mut y, mut out) = (vec![a, b, c, 0.0, 0.0, 0.0], vec![0.0], vec![f64::NAN; 3]);
                    let result = exec.call(&model, k + 1, 0.375, &mut slots, &mut y, &mut out);
                    assert!(same(slots[0], a) && same(slots[1], b) && same(slots[2], c), "{name} changed its operands");
                    out.push(result);
                    out
                };
                let got = run(&mut interp);
                for (index, value) in want.iter().enumerate() {
                    // (a NaN in what is wanted beyond the results a case names: that place is not looked at)
                    if index < 3 && value.is_nan() && want.len() == 4 { continue; }
                    assert!(same(got[index], *value), "{name} of {a:?}, {b:?}, {c:?}: result {index} is {:?}, defined as {value:?}", got[index]);
                }
                #[cfg(feature = "jit")]
                {
                    let machine = run(&mut compiled);
                    for index in 0..4 { assert!(same(machine[index], got[index]), "{name} of {a:?}, {b:?}, {c:?}: compiled code gives {:?} for result {index}, the interpreter {:?}", machine[index], got[index]); }
                }
                checked += 1;
            }
        } } }
        assert!(checked > 50_000);
    }

    /// A model whose function 1 reads and whose function 2 writes through an index, a table of three.
    fn indexed() -> std::sync::Arc<Model> {
        let cases = vec![
            ("LOADX".to_string(), vec![[LOAD, 1, 0, 0, 0, 0], [LOADX, 4, 0, 3, 3, 1], [STORE, 2, 0, 4, 0, 0]], ("", 0), Box::new(|_, _, _| Vec::new()) as Expected),
            ("STOREX".to_string(), vec![[LOAD, 1, 0, 0, 0, 0], [LOAD, 2, 0, 1, 0, 0], [STOREX, 2, 0, 3, 1, 2]], ("", 0), Box::new(|_, _, _| Vec::new()) as Expected),
        ];
        std::sync::Arc::new(model(&cases, ""))
    }

    /// A read or a write through an index: every index inside the table reads and writes its
    /// element, in the interpreter and in compiled code.
    #[test]
    fn an_index_inside_its_table() {
        let model = indexed();
        let mut interp = Interp::new(&model);
        #[cfg(feature = "jit")]
        let mut compiled = crate::jit::Jit::whole(&model, &[1, 2]);
        // (an index is the whole part of its register: 2.9 is element 2)
        for (index, element) in [(0.0, 0), (1.0, 1), (2.0, 2), (2.9, 2), (-0.0, 0), (0.5, 0), (-0.9, 0), (f64::NAN, 0)] {
            let mut executors: Vec<&mut dyn crate::sim::Exec> = vec![&mut interp];
            #[cfg(feature = "jit")]
            executors.push(&mut compiled);
            for exec in executors {
                let (mut slots, mut y, mut out) = (vec![index, 42.0, 0.0, 10.0, 11.0, 12.0], vec![0.0], vec![-1.0; 3]);
                exec.call(&model, 1, 0.0, &mut slots, &mut y, &mut out);
                assert_eq!(out, [10.0 + element as f64, -1.0, -1.0], "LOADX with index {index}");
                let mut out = vec![-1.0; 3];
                exec.call(&model, 2, 0.0, &mut slots, &mut y, &mut out);
                let mut want = [-1.0; 3];
                want[element] = 42.0;
                assert_eq!(out, want, "STOREX with index {index}");
            }
        }
    }

    /// One past the table, before it and far off, a read (function 1, "LOADX") or a write (2,
    /// "STOREX") ends the run there, saying where (`host::outside`), interpreted and compiled: the
    /// call returns, nothing is read or written there or after; inside, it goes on as before.
    #[test]
    fn an_index_outside_its_table_stops_the_model() {
        let model = indexed();
        let cases = [(1, 3.0, "3"), (1, -1.0, "-1"), (2, 3.0, "3"), (2, -1.0, "-1"), (1, 1e300, "9223372036854775807"), (2, f64::NEG_INFINITY, "-9223372036854775808"), (1, 2.0, ""), (2, 2.0, "")];
        let mut interp = Interp::new(&model);
        #[cfg(feature = "jit")]
        let mut compiled = crate::jit::Jit::whole(&model, &[1, 2]);
        for (function, index, said) in cases {
            let mut executors: Vec<(&str, &mut dyn crate::sim::Exec)> = vec![("interpreted", &mut interp)];
            #[cfg(feature = "jit")]
            executors.push(("compiled", &mut compiled));
            for (how, exec) in executors {
                let (mut slots, mut y, mut out) = (vec![index, 42.0, 0.0, 10.0, 11.0, 12.0], vec![0.0], vec![-1.0; 3]);
                exec.call(&model, function, 0.0, &mut slots, &mut y, &mut out);
                let name = &model.functions[function].name;
                if said.is_empty() {
                    assert_eq!(crate::host::take(), None, "{how} {name} at {index}");
                    continue;
                }
                assert_eq!(crate::host::take(), Some(format!("{name}: the model stopped: index {said} outside 3")), "{how}");
                assert_eq!((slots, out), (vec![index, 42.0, 0.0, 10.0, 11.0, 12.0], vec![-1.0; 3]), "{how} {name} at {index}: nothing written");
            }
        }
    }
}
