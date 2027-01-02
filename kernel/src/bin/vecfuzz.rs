//! Differential test of the pairing pass (`peslite_kernel::vec`).
//!
//! vecfuzz [--seed S] [--models N] [--functions N] [--opt] [--loose] [--emit DIR] [--faults]
//!
//! Random functions shaped like lowered complex arithmetic (two scalar chains over adjacent memory
//! elements) and like the things that must stop a pairing: a store between two loads of a pair, a load
//! or another store between two stores, the two halves in different order or far apart or on the two
//! sides of an IF / BLOCK / LOOP, operands shared between the halves, registers assigned again between
//! the halves, the condition of a SELECT changed between the halves, MOV chains, a half that depends on
//! the other half; both parts assigned in each arm of a conditional and read after it, the end of a
//! derivative (`re + 0 * im` and `im` stored side by side), sums across the two parts. Every function is run on several inputs
//!   - by the interpreter, as generated: the reference;
//!   - by the interpreter after `vec::pair_with`;
//!   - by the native compiler after `vec::pair_with`,
//! and the result and the three memory spaces are compared bit for bit (any NaN equals any NaN, as in
//! web/fuzz.mjs). With --opt the scalar optimizer runs first, and the reference is its output run by the
//! interpreter. --emit DIR also writes each model as DIR/vec-<seed>-<k>.json for `node web/fuzz.mjs --vec-models DIR`,
//! which does the same comparison with the WebAssembly backend. Exit status 1 if anything differs.
//!
//! The same functions also test the exits of compiled code (`peslite_kernel::tier`, `peslite_kernel::jit`), see `exits`.
//! vecfuzz --faults [--seed S] [--models N] [--functions N] does only that, with a fault put into
//! every cut-down function, and says how often each kind of fault was noticed: exit status 1 if
//! one never was.
use peslite_kernel::{interp::Interp, jit::Jit, model::Model, ops, tier, vec};
use std::sync::Arc;

const POOL: [&str; 22] = ["0", "-0", "1", "-1", "0.5", "2", "3", "-2.5", "3.141592653589793", "0.001", "1e10", "1e300", "1e-300", "5e-324",
    "inf", "-inf", "7", "0.1", "1.9", "2.5", "-0.3", "NaN"];
const SLOTS: usize = 24;
const STATE: usize = 16;

mod fuzz;
use fuzz::{call, cut_down, difference, Exits, Rng, FAULTS};

type I = [i64; 6];

struct Gen {
    rng: Rng,
    code: Vec<i64>,
    nf: i64,
    nb: i64,
    complexes: Vec<(i64, i64)>,
    reals: Vec<i64>,
    bools: Vec<i64>,
    /// second halves waiting to be emitted, per open scope
    pending: Vec<Vec<I>>,
    /// constructs a branch may leave (false: a loop)
    frames: Vec<bool>,
    budget: usize,
}

impl Gen {
    fn emit(&mut self, i: I) { self.code.extend_from_slice(&i); }
    fn op(&mut self, name: i64, a: i64, b: i64, c: i64, d: i64) { self.emit([name, a, b, c, d, 0]); }
    fn new_f(&mut self) -> i64 { self.nf += 1; self.nf - 1 }
    fn new_b(&mut self) -> i64 { self.nb += 1; self.nb - 1 }
    /// A register to assign: a new one, or sometimes one that already holds something.
    fn dest(&mut self) -> i64 {
        if self.rng.chance(0.1) && !self.reals.is_empty() { return self.reals[self.rng.pick(self.reals.len())]; }
        if self.rng.chance(0.05) && !self.complexes.is_empty() {
            let (re, im) = self.complexes[self.rng.pick(self.complexes.len())];
            return if self.rng.chance(0.5) { re } else { im };
        }
        self.new_f()
    }
    fn dest_b(&mut self) -> i64 {
        if self.rng.chance(0.15) && !self.bools.is_empty() { return self.bools[self.rng.pick(self.bools.len())]; }
        self.new_b()
    }
    fn recent<T: Copy>(rng: &mut Rng, list: &[T]) -> T {
        let n = list.len();
        if rng.chance(0.6) { list[n - 1 - rng.pick(n.min(4))] } else { list[rng.pick(n)] }
    }
    fn real(&mut self) -> i64 {
        if self.reals.is_empty() || self.rng.chance(0.1) {
            let r = self.new_f();
            if self.rng.chance(0.5) { let c = self.rng.pick(POOL.len()) as i64; self.op(ops::CONST, r, c, 0, 0); }
            else { let (s, k) = self.element(1); self.op(ops::LOAD, r, s, k, 0); }
            self.reals.push(r);
        }
        if self.rng.chance(0.1) && !self.complexes.is_empty() {
            let (re, im) = Self::recent(&mut self.rng, &self.complexes);
            return if self.rng.chance(0.5) { re } else { im };
        }
        Self::recent(&mut self.rng, &self.reals)
    }
    fn boolean(&mut self) -> i64 {
        if self.bools.is_empty() || self.rng.chance(0.15) {
            let (x, y) = (self.real(), self.real());
            let b = self.new_b();
            let op = [ops::LT, ops::GE, ops::NE, ops::LE][self.rng.pick(4)];
            self.op(op, b, x, y, 0);
            self.bools.push(b);
        }
        Self::recent(&mut self.rng, &self.bools)
    }
    /// A memory space and an index with `width` elements from it inside.
    fn element(&mut self, width: usize) -> (i64, i64) {
        let s = self.rng.pick(3);
        let size = if s == 0 { SLOTS } else { STATE };
        // a small range, so that loads and stores often meet
        let k = if self.rng.chance(0.7) { self.rng.pick(8.min(size - width + 1)) } else { self.rng.pick(size - width + 1) };
        (s as i64, k as i64)
    }
    fn complex(&mut self) -> (i64, i64) {
        if self.complexes.is_empty() || self.rng.chance(0.12) { self.load_complex(); }
        if self.rng.chance(0.04) {
            // two unrelated scalars as a pair
            return (self.real(), self.real());
        }
        Self::recent(&mut self.rng, &self.complexes)
    }
    /// Emit the two halves of a pair: in either order, apart, or with the second half after later statements.
    fn halves(&mut self, first: I, second: I) {
        let (a, b) = if self.rng.chance(0.2) { (second, first) } else { (first, second) };
        self.emit(a);
        match self.rng.pick(10) {
            0..=5 => self.emit(b),
            6 | 7 => { self.simple(); self.emit(b); }
            _ => self.pending.last_mut().unwrap().push(b),
        }
    }
    fn flush_one(&mut self) {
        let scope = self.pending.last_mut().unwrap();
        if scope.is_empty() { return; }
        let k = self.rng.pick(scope.len());
        let i = self.pending.last_mut().unwrap().remove(k);
        self.emit(i);
    }
    fn load_complex(&mut self) {
        let (re, im) = (self.dest(), self.dest());
        let (s, k) = self.element(2);
        let second = match self.rng.pick(14) { 0 => k + 2, 1 => k, 2 => k - 1, _ => k + 1 }.clamp(0, STATE as i64 - 1);
        if self.rng.chance(0.06) {
            // the second part from another space
            let other = (s + 1 + self.rng.pick(2) as i64) % 3;
            self.halves([ops::LOAD, re, s, k, 0, 0], [ops::LOAD, im, other, second, 0, 0]);
        } else if self.rng.chance(0.15) {
            // a store to one of the two between the loads
            self.op(ops::LOAD, re, s, k, 0);
            let from = self.real();
            let which = if self.rng.chance(0.5) { k } else { second };
            self.op(ops::STORE, s, which, from, 0);
            self.op(ops::LOAD, im, s, second, 0);
        } else {
            self.halves([ops::LOAD, re, s, k, 0, 0], [ops::LOAD, im, s, second, 0, 0]);
        }
        self.complexes.push((re, im));
    }
    fn store_complex(&mut self) {
        let (re, im) = self.complex();
        let (s, k) = self.element(2);
        let second = match self.rng.pick(14) { 0 => k, 1 => k - 1, 2 => k + 2, _ => k + 1 }.clamp(0, STATE as i64 - 1);
        match self.rng.pick(11) {
            10 => {
                // the second part to another space
                let other = (s + 1 + self.rng.pick(2) as i64) % 3;
                self.halves([ops::STORE, s, k, re, 0, 0], [ops::STORE, other, second, im, 0, 0]);
            }
            0 => {
                // a load of one of the two between the stores
                self.op(ops::STORE, s, k, re, 0);
                let r = self.dest();
                let which = if self.rng.chance(0.5) { k } else { second };
                self.op(ops::LOAD, r, s, which, 0);
                self.reals.push(r);
                self.op(ops::STORE, s, second, im, 0);
            }
            1 => {
                // another store to one of the two between or after
                self.op(ops::STORE, s, k, re, 0);
                let from = self.real();
                let which = if self.rng.chance(0.5) { k } else { second };
                self.op(ops::STORE, s, which, from, 0);
                self.op(ops::STORE, s, second, im, 0);
            }
            _ => self.halves([ops::STORE, s, k, re, 0, 0], [ops::STORE, s, second, im, 0, 0]),
        }
    }
    /// Statements without control flow.
    fn simple(&mut self) {
        match self.rng.pick(100) {
            0..=7 => self.load_complex(),
            8..=10 => { let r = self.dest(); let (s, k) = self.element(1); self.op(ops::LOAD, r, s, k, 0); self.reals.push(r); }
            11..=29 => {
                // the same operation on both parts
                let (a, b) = (self.complex(), self.complex());
                let op = [ops::ADD, ops::SUB, ops::MUL, ops::DIV, ops::ADD, ops::MUL, ops::MIN, ops::MAX][self.rng.pick(8)];
                let (re, im) = (self.dest(), self.dest());
                let swap = self.rng.chance(0.15); // the operands of one half exchanged
                let second = if swap { [op, im, b.1, a.1, 0, 0] } else { [op, im, a.1, b.1, 0, 0] };
                self.halves([op, re, a.0, b.0, 0, 0], second);
                self.complexes.push((re, im));
            }
            30..=37 => {
                // both parts with one scalar, or with one or two constants
                let a = self.complex();
                let (x, y) = match self.rng.pick(3) {
                    0 => { let s = self.real(); (s, s) }
                    1 => { let c = self.new_f(); let k = self.rng.pick(POOL.len()) as i64; self.op(ops::CONST, c, k, 0, 0); (c, c) }
                    _ => {
                        let (c, d) = (self.new_f(), self.new_f());
                        let (k, l) = (self.rng.pick(POOL.len()) as i64, self.rng.pick(POOL.len()) as i64);
                        self.op(ops::CONST, c, k, 0, 0);
                        self.op(ops::CONST, d, l, 0, 0);
                        (c, d)
                    }
                };
                let op = [ops::MUL, ops::MUL, ops::ADD, ops::SUB, ops::DIV][self.rng.pick(5)];
                let (re, im) = (self.dest(), self.dest());
                let front = self.rng.chance(0.5);
                let first = if front { [op, re, x, a.0, 0, 0] } else { [op, re, a.0, x, 0, 0] };
                let second = if front != self.rng.chance(0.1) { [op, im, y, a.1, 0, 0] } else { [op, im, a.1, y, 0, 0] };
                self.halves(first, second);
                self.complexes.push((re, im));
            }
            38..=42 => {
                // a complex product
                let (a, b) = (self.complex(), self.complex());
                let (t1, t2, t3, t4, re, im) = (self.new_f(), self.new_f(), self.new_f(), self.new_f(), self.dest(), self.dest());
                self.halves([ops::MUL, t1, a.0, b.0, 0, 0], [ops::MUL, t3, a.0, b.1, 0, 0]);
                self.halves([ops::MUL, t2, a.1, b.1, 0, 0], [ops::MUL, t4, a.1, b.0, 0, 0]);
                self.flush_all();
                self.halves([ops::SUB, re, t1, t2, 0, 0], [ops::ADD, im, t3, t4, 0, 0]);
                self.complexes.push((re, im));
            }
            43..=47 => {
                let a = self.complex();
                let op = [ops::NEG, ops::ABS, ops::SQRT, ops::NEG][self.rng.pick(4)];
                let (re, im) = (self.dest(), self.dest());
                if self.rng.chance(0.15) {
                    // only one part
                    self.op(op, re, a.0, 0, 0);
                    self.op(ops::MOV, im, a.1, 0, 0);
                } else {
                    self.halves([op, re, a.0, 0, 0, 0], [op, im, a.1, 0, 0, 0]);
                }
                self.complexes.push((re, im));
            }
            48..=54 => {
                // a choice between two pairs
                let (a, b) = (self.complex(), self.complex());
                let c = self.boolean();
                let (re, im) = (self.dest(), self.dest());
                match self.rng.pick(8) {
                    0 => {
                        // the condition changes between the halves
                        self.op(ops::SELECT, re, c, a.0, b.0);
                        let (x, y) = (self.real(), self.real());
                        self.op(ops::GT, c, x, y, 0);
                        self.op(ops::SELECT, im, c, a.1, b.1);
                    }
                    1 => { let d = self.boolean(); self.halves([ops::SELECT, re, c, a.0, b.0, 0], [ops::SELECT, im, d, a.1, b.1, 0]); }
                    2 | 3 => {
                        let d = self.new_b();
                        self.op(ops::BMOV, d, c, 0, 0);
                        self.bools.push(d);
                        self.halves([ops::SELECT, re, c, a.0, b.0, 0], [ops::SELECT, im, d, a.1, b.1, 0]);
                    }
                    _ => self.halves([ops::SELECT, re, c, a.0, b.0, 0], [ops::SELECT, im, c, a.1, b.1, 0]),
                }
                self.complexes.push((re, im));
            }
            55..=64 => self.store_complex(),
            65..=67 => { let from = self.real(); let (s, k) = self.element(1); self.op(ops::STORE, s, k, from, 0); }
            68..=71 => {
                // copies
                let a = self.complex();
                let (re, im) = (self.dest(), self.dest());
                self.halves([ops::MOV, re, a.0, 0, 0, 0], [ops::MOV, im, a.1, 0, 0, 0]);
                self.complexes.push(if self.rng.chance(0.1) { (im, re) } else { (re, im) });
            }
            72..=75 => {
                // one part of a pair computed again, or the second half computed from the first
                let a = self.complex();
                let x = self.real();
                if self.rng.chance(0.5) {
                    self.op(ops::ADD, a.0, a.0, x, 0);
                } else {
                    let (re, im) = (self.dest(), self.dest());
                    self.op(ops::ADD, re, a.0, x, 0);
                    self.op(ops::ADD, im, re, x, 0);
                    self.complexes.push((re, im));
                }
            }
            76..=83 => {
                let (x, y) = (self.real(), self.real());
                match self.rng.pick(8) {
                    0 | 1 => { let r = self.dest(); let op = [ops::ADD, ops::SUB, ops::MUL, ops::DIV][self.rng.pick(4)]; self.op(op, r, x, y, 0); self.reals.push(r); }
                    2 => { let r = self.dest(); let op = [ops::SIN, ops::COS, ops::EXP, ops::SQRT, ops::ATAN][self.rng.pick(5)]; self.op(op, r, x, 0, 0); self.reals.push(r); }
                    3 => { let r = self.dest(); let op = [ops::HYPOT, ops::ATAN2, ops::MIN, ops::MAX][self.rng.pick(4)]; self.op(op, r, x, y, 0); self.reals.push(r); }
                    4 => { let (s, c) = (self.dest(), self.dest()); if s != c { self.op(ops::SINCOS, s, c, x, 0); self.complexes.push((c, s)); } }
                    5 => { let b = self.dest_b(); let op = [ops::LT, ops::GT, ops::EQ, ops::NE, ops::LE, ops::GE][self.rng.pick(6)]; self.op(op, b, x, y, 0); self.bools.push(b); }
                    6 => {
                        let (p, q) = (self.boolean(), self.boolean());
                        let b = self.dest_b();
                        let op = [ops::AND, ops::OR, ops::BNE][self.rng.pick(3)];
                        self.op(op, b, p, q, 0);
                        self.bools.push(b);
                    }
                    _ => { let b = self.dest_b(); self.op(ops::ISFINITE, b, x, 0, 0); self.bools.push(b); }
                }
            }
            84..=86 => {
                // a table element: these end a straight-line region
                let index = self.new_f();
                let c = [0i64, 2, 4, 5][self.rng.pick(4)]; // constants whose integer part is 0, 1 or 2
                self.op(ops::CONST, index, c, 0, 0);
                let (s, base) = (self.rng.pick(3) as i64, self.rng.pick(5) as i64);
                if self.rng.chance(0.5) { let r = self.dest(); self.emit([ops::LOADX, r, s, base, 3, index]); self.reals.push(r); }
                else { let from = self.real(); self.emit([ops::STOREX, s, base, 3, index, from]); }
            }
            87..=89 => self.flush_one(),
            90..=92 => {
                // the end of a derivative: lane 0 is `re + z * im`, lane 1 is `im`, stored side by side
                let a = self.complex();
                let (z, t, r) = (self.new_f(), self.new_f(), self.dest());
                let k = [0i64, 0, 2, 1, 14][self.rng.pick(5)]; // mostly zero, as the translator has it
                self.op(ops::CONST, z, k, 0, 0);
                self.op(ops::MUL, t, z, a.1, 0);
                if self.rng.chance(0.85) { self.op(ops::ADD, r, a.0, t, 0); } else { self.op(ops::ADD, r, t, a.0, 0); }
                let (s, e) = self.element(2);
                self.halves([ops::STORE, s, e, r, 0, 0], [ops::STORE, s, e + 1, a.1, 0, 0]);
                self.complexes.push((r, a.1));
            }
            93..=95 => {
                // sums across the two parts: a dot product, or a running sum that takes one part after the other
                let (a, b) = (self.complex(), self.complex());
                let (p, q, s) = (self.new_f(), self.new_f(), self.dest());
                self.halves([ops::MUL, p, a.0, b.0, 0, 0], [ops::MUL, q, a.1, b.1, 0, 0]);
                self.flush_all();
                if self.rng.chance(0.5) {
                    let op = [ops::ADD, ops::SUB, ops::ADD][self.rng.pick(3)];
                    if self.rng.chance(0.8) { self.op(op, s, p, q, 0); } else { self.op(op, s, q, p, 0); }
                } else {
                    let (x, u) = (self.real(), self.new_f());
                    self.op(ops::ADD, u, x, p, 0);
                    self.op(ops::ADD, s, u, q, 0);
                }
                self.reals.push(s);
            }
            _ => { let r = self.dest(); let c = self.rng.pick(POOL.len()) as i64; self.op(ops::CONST, r, c, 0, 0); self.reals.push(r); }
        }
    }
    fn flush_all(&mut self) {
        while !self.pending.last().unwrap().is_empty() { self.flush_one(); }
    }
    fn scope(&mut self, is_loop: bool, length: usize) {
        // what a scope defines stays usable after it now and then: such a read sees whichever value is there
        let marks = (self.complexes.len(), self.reals.len(), self.bools.len());
        self.pending.push(Vec::new());
        self.frames.push(!is_loop);
        self.block(length);
        self.flush_all();
        self.frames.pop();
        self.pending.pop();
        if !self.rng.chance(0.25) {
            self.complexes.truncate(marks.0.max(1));
            self.reals.truncate(marks.1.max(1));
            self.bools.truncate(marks.2.max(1));
        }
    }
    fn block(&mut self, length: usize) {
        for _ in 0..length {
            if self.budget == 0 { return; }
            self.budget -= 1;
            let kind = self.rng.pick(100);
            let deep = self.frames.len() >= 4;
            if kind < 72 || deep { self.simple(); continue; }
            match kind {
                72..=75 => {
                    // The two halves of a pair on the two sides of a conditional that is in the way: it leaves the
                    // enclosing block, returns, or reads or writes what the pair stores or loads.
                    let (a, b) = (self.complex(), self.complex());
                    let (re, im) = (self.new_f(), self.new_f());
                    let (s, k) = self.element(2);
                    let halves: [I; 2] = match self.rng.pick(3) {
                        0 => [[ops::STORE, s, k, a.0, 0, 0], [ops::STORE, s, k + 1, a.1, 0, 0]],
                        1 => [[ops::LOAD, re, s, k, 0, 0], [ops::LOAD, im, s, k + 1, 0, 0]],
                        _ => [[ops::SUB, re, a.0, b.0, 0, 0], [ops::SUB, im, a.1, b.1, 0, 0]],
                    };
                    let wrapped = self.rng.chance(0.7);
                    if wrapped { self.op(ops::BLOCK, 0, 0, 0, 0); }
                    self.emit(halves[0]);
                    let d = self.boolean();
                    self.op(ops::IF, d, 0, 0, 0);
                    match self.rng.pick(if wrapped { 6 } else { 5 }) {
                        0 => { self.op(ops::RET, 0, 0, 0, 0); }
                        1 => { let r = self.new_f(); let which = k + self.rng.pick(2) as i64; self.op(ops::LOAD, r, s, which, 0); self.reals.push(r); let (s2, k2) = self.element(1); self.op(ops::STORE, s2, k2, r, 0); }
                        2 => { let x = self.real(); let which = k + self.rng.pick(2) as i64; self.op(ops::STORE, s, which, x, 0); }
                        3 => { let x = self.real(); self.op(ops::NEG, a.1, x, 0, 0); }
                        4 => { let x = self.real(); self.op(ops::NEG, re, x, 0, 0); }
                        _ => { let e = self.boolean(); self.op(ops::BRIF, 1, e, 0, 0); let x = self.real(); let (s2, k2) = self.element(1); self.op(ops::STORE, s2, k2, x, 0); }
                    }
                    self.op(ops::END, 0, 0, 0, 0);
                    self.emit(halves[1]);
                    if halves[0][0] != ops::STORE {
                        // and something that depends on both
                        let (re2, im2) = (self.new_f(), self.new_f());
                        self.halves([ops::MUL, re2, re, b.0, 0, 0], [ops::MUL, im2, im, b.1, 0, 0]);
                        self.flush_all();
                        let (s2, k2) = self.element(2);
                        self.halves([ops::STORE, s2, k2, re2, 0, 0], [ops::STORE, s2, k2 + 1, im2, 0, 0]);
                        self.flush_all();
                    }
                    if wrapped { self.op(ops::END, 0, 0, 0, 0); }
                }
                76..=79 if !deep => {
                    // A pair, then a conditional that may assign one of its registers or the condition of a SELECT
                    // again, then users of the pair: what they read is only known after the conditional.
                    let (a, b) = (self.complex(), self.complex());
                    let c = self.boolean();
                    let (re, im) = (self.new_f(), self.new_f());
                    let select = self.rng.chance(0.4);
                    if select { self.op(ops::SELECT, re, c, a.0, b.0); } else { self.halves([ops::MUL, re, a.0, b.0, 0, 0], [ops::MUL, im, a.1, b.1, 0, 0]); self.flush_all(); }
                    let d = self.boolean();
                    self.op(ops::IF, d, 0, 0, 0);
                    match self.rng.pick(4) {
                        0 => { let x = self.real(); self.op(ops::ADD, re, x, x, 0); }
                        1 => { let x = self.real(); self.op(ops::MOV, im, x, 0, 0); }
                        2 => { let (x, y) = (self.real(), self.real()); self.op(ops::GT, c, x, y, 0); }
                        _ => { let k = self.rng.pick(POOL.len()) as i64; self.op(ops::CONST, a.0, k, 0, 0); }
                    }
                    if self.rng.chance(0.3) { self.op(ops::ELSE, 0, 0, 0, 0); let x = self.real(); self.op(ops::SUB, im, x, re, 0); }
                    self.op(ops::END, 0, 0, 0, 0);
                    if select { self.op(ops::SELECT, im, c, a.1, b.1); }
                    let (re2, im2) = (self.new_f(), self.new_f());
                    self.halves([ops::ADD, re2, re, a.0, 0, 0], [ops::ADD, im2, im, a.1, 0, 0]);
                    self.complexes.push((re, im));
                    self.complexes.push((re2, im2));
                }
                80..=82 => {
                    // Two or three conditionals on one condition in a row, the halves of pairs spread over them: the
                    // pass joins them, unless the first assigns the condition or branches to its own end.
                    let c = self.boolean();
                    let count = 2 + self.rng.pick(2);
                    let spoil = self.rng.pick(8); // 0: assign the condition inside, 1: branch to the own end
                    let with_else = self.rng.chance(0.5);
                    let mut carried: Vec<I> = Vec::new();
                    for k in 0..count {
                        self.op(ops::IF, c, 0, 0, 0);
                        self.pending.push(std::mem::take(&mut carried));
                        self.frames.push(true);
                        let n = 1 + self.rng.pick(5);
                        self.block(n);
                        if k == 0 && spoil == 0 { let (x, y) = (self.real(), self.real()); self.op(ops::GT, c, x, y, 0); }
                        if k == 0 && spoil == 1 { let d = self.boolean(); self.op(ops::BRIF, 0, d, 0, 0); let n = 1 + self.rng.pick(3); self.block(n); }
                        // some second halves wait for the next conditional
                        let mut waiting = self.pending.pop().unwrap();
                        if k + 1 < count { while waiting.len() > 1 && self.rng.chance(0.5) { let i = waiting.remove(0); self.emit(i); } carried = waiting; }
                        else { for i in waiting { self.emit(i); } }
                        self.frames.pop();
                        if with_else || self.rng.chance(0.2) { self.op(ops::ELSE, 0, 0, 0, 0); let n = 1 + self.rng.pick(3); self.scope(false, n); }
                        self.op(ops::END, 0, 0, 0, 0);
                    }
                }
                83..=84 => {
                    // Both parts of a quantity assigned in each arm of a conditional (or of two conditionals on one
                    // condition), then read after it; now and then one arm assigns only one part, or the parts the
                    // other way round, or there is no second arm.
                    let (a, b) = (self.complex(), self.complex());
                    let c = self.boolean();
                    let (re, im) = (self.new_f(), self.new_f());
                    let twin = self.rng.chance(0.3);
                    let odd = self.rng.pick(8);
                    self.op(ops::IF, c, 0, 0, 0);
                    let (x, y) = (self.new_f(), self.new_f());
                    self.halves([ops::MUL, x, a.0, b.0, 0, 0], [ops::MUL, y, a.1, b.1, 0, 0]);
                    self.pending.push(Vec::new());
                    self.frames.push(true);
                    let n = self.rng.pick(3);
                    self.block(n);
                    self.flush_all();
                    self.frames.pop();
                    self.pending.pop();
                    self.op(ops::MOV, re, x, 0, 0);
                    if twin { self.op(ops::END, 0, 0, 0, 0); self.op(ops::IF, c, 0, 0, 0); }
                    if odd != 0 { self.op(ops::MOV, im, y, 0, 0); }
                    if odd != 1 {
                        self.op(ops::ELSE, 0, 0, 0, 0);
                        let z = self.real();
                        if odd == 2 { self.op(ops::MOV, im, z, 0, 0); self.op(ops::MOV, re, a.0, 0, 0); }
                        else { self.op(ops::MOV, re, z, 0, 0); if odd != 3 { self.op(ops::MOV, im, if odd == 4 { a.1 } else { z }, 0, 0); } }
                    }
                    self.op(ops::END, 0, 0, 0, 0);
                    // read as a pair, and as the end of a derivative
                    let (re2, im2) = (self.new_f(), self.new_f());
                    self.halves([ops::SUB, re2, re, b.0, 0, 0], [ops::SUB, im2, im, b.1, 0, 0]);
                    let (z, t, r) = (self.new_f(), self.new_f(), self.new_f());
                    self.op(ops::CONST, z, 0, 0, 0);
                    self.op(ops::MUL, t, z, im, 0);
                    self.op(ops::ADD, r, re, t, 0);
                    let (s, e) = self.element(2);
                    self.halves([ops::STORE, s, e, r, 0, 0], [ops::STORE, s, e + 1, im, 0, 0]);
                    self.complexes.push((re, im));
                    self.complexes.push((re2, im2));
                }
                85..=87 => {
                    let c = self.boolean();
                    self.op(ops::IF, c, 0, 0, 0);
                    let n = 1 + self.rng.pick(6);
                    self.scope(false, n);
                    if self.rng.chance(0.6) { self.op(ops::ELSE, 0, 0, 0, 0); let n = 1 + self.rng.pick(6); self.scope(false, n); }
                    self.op(ops::END, 0, 0, 0, 0);
                }
                88..=91 => {
                    self.op(ops::BLOCK, 0, 0, 0, 0);
                    let n = 1 + self.rng.pick(8);
                    self.scope(false, n);
                    self.op(ops::END, 0, 0, 0, 0);
                }
                92..=94 => {
                    let (counter, one, limit, again) = (self.new_f(), self.new_f(), self.new_f(), self.new_b());
                    self.op(ops::CONST, counter, 0, 0, 0);
                    self.op(ops::CONST, one, 2, 0, 0);
                    let k = [5i64, 6][self.rng.pick(2)];
                    self.op(ops::CONST, limit, k, 0, 0);
                    self.op(ops::LOOP, 0, 0, 0, 0);
                    let n = 1 + self.rng.pick(8);
                    self.scope(true, n);
                    self.op(ops::ADD, counter, counter, one, 0);
                    self.op(ops::LT, again, counter, limit, 0);
                    self.op(ops::BRIF, 0, again, 0, 0);
                    self.op(ops::END, 0, 0, 0, 0);
                }
                95..=97 => {
                    // leave an enclosing construct that is not a loop
                    let targets: Vec<usize> = self.frames.iter().enumerate().filter(|(_, leave)| **leave).map(|(k, _)| self.frames.len() - 1 - k).collect();
                    if targets.is_empty() { self.simple(); continue; }
                    let depth = targets[self.rng.pick(targets.len())] as i64;
                    let c = self.boolean();
                    self.op(ops::BRIF, depth, c, 0, 0);
                }
                98 => { if self.frames.is_empty() { self.simple(); } else { let c = self.boolean(); self.op(ops::IF, c, 0, 0, 0); self.op(ops::RET, 0, 0, 0, 0); self.op(ops::END, 0, 0, 0, 0); } }
                99 => {
                    // A pair, a conditional that is over at once and reads one of the pair's registers, and
                    // the same registers assigned again in the same stretch: what the conditional reads is
                    // then not the last value its register is given here, and must be there all the same.
                    let (x, y, u, v) = (self.real(), self.real(), self.real(), self.real());
                    let (first, second) = (self.new_f(), self.new_f());
                    let op = [ops::ADD, ops::MUL, ops::SUB][self.rng.pick(3)];
                    self.op(op, first, x, y, 0);
                    self.op(op, second, u, v, 0);
                    // (used as one before the conditional too: the first pair is then worth making)
                    let (s, k) = self.element(2);
                    self.op(ops::STORE, s, k, first, 0);
                    self.op(ops::STORE, s, k + 1, second, 0);
                    let c = self.boolean();
                    let (s, k) = self.element(1);
                    let read = if self.rng.chance(0.5) { first } else { second };
                    self.op(ops::IF, c, 0, 0, 0);
                    self.op(ops::STORE, s, k, read, 0);
                    self.op(ops::END, 0, 0, 0, 0);
                    self.op(op, first, y, u, 0);
                    self.op(op, second, v, x, 0);
                    // (and the pair is used as one, so that it is worth pairing)
                    let (s, k) = self.element(2);
                    self.op(ops::STORE, s, k, first, 0);
                    self.op(ops::STORE, s, k + 1, second, 0);
                    self.reals.extend([first, second]);
                }
                _ => self.simple(),
            }
        }
    }
}

fn function(rng: &mut Rng, name: &str) -> String {
    let seed = rng.next();
    let mut g = Gen { rng: Rng(seed), code: Vec::new(), nf: 1, nb: 1, complexes: Vec::new(), reals: vec![0], bools: Vec::new(), pending: vec![Vec::new()],
                      frames: Vec::new(), budget: 0 };
    g.budget = 15 + g.rng.pick(90);
    let budget = g.budget;
    g.block(budget);
    g.flush_all();
    // most functions end as a derivative function does: every pair stored
    if g.rng.chance(0.7) {
        for k in 0..g.complexes.len().min(STATE / 2) {
            let (re, im) = g.complexes[g.complexes.len() - 1 - k];
            g.halves([ops::STORE, 2, 2 * k as i64, re, 0, 0], [ops::STORE, 2, 2 * k as i64 + 1, im, 0, 0]);
        }
        g.flush_all();
    }
    let ret = match g.rng.pick(3) { 0 => "[\"\", 0]".to_string(), 1 => format!("[\"f\", {}]", g.real()), _ => format!("[\"b\", {}]", g.boolean()) };
    let code: Vec<String> = g.code.iter().map(|v| v.to_string()).collect();
    format!("{{\"name\": \"{name}\", \"params\": \"f\", \"nf\": {}, \"nb\": {}, \"ret\": {ret}, \"code\": [{}]}}", g.nf, g.nb, code.join(","))
}

fn model_json(rng: &mut Rng, functions: usize) -> String {
    let mut bodies: Vec<String> = (0..functions).map(|k| function(rng, &format!("f{k}"))).collect();
    // The model's own entry points get an empty function of their own: a function may only address the output
    // that every one of its uses gives it, and init and sync give none.
    bodies.push("{\"name\": \"none\", \"params\": \"\", \"nf\": 1, \"nb\": 1, \"ret\": [\"\", 0], \"code\": []}".to_string());
    let pool: Vec<String> = POOL.iter().map(|c| format!("\"{c}\"")).collect();
    let columns: Vec<String> = (0..STATE).map(|k| format!("\"c{k}\"")).collect();
    // a record per function, so that each may write a whole output row
    let records: Vec<String> = (0..functions).map(|k| format!("{{\"name\": \"r{k}\", \"columns\": [{}], \"width\": {STATE}, \"fid\": {k}}}", columns.join(","))).collect();
    let names = vec!["null"; SLOTS].join(",");
    format!("{{\"n_state\": {STATE}, \"n_slot\": {SLOTS}, \"pool\": [{}], \"functions\": [{}], \
             \"entry\": {{\"init\": {functions}, \"evaluate\": {functions}, \"sync\": {functions}, \"reconcile\": -1, \"units\": [], \"actions\": []}}, \
             \"run\": {{\"end\": 0, \"output_period\": 1, \"dt\": 1, \"time_eps\": 1e-10, \"action_times\": [], \"stop_on_trip\": false}}, \
             \"records\": [{}], \"slot_names\": [{names}]}}", pool.join(","), bodies.join(","), records.join(","))
}

/// The exits of compiled code. Every function of `model` is cut down (`tier::cut`) by the record
/// of some of its calls with parts forgotten at random, compiled so, and called on every input:
/// where the code leaves a call, the interpreter (with the registers another call left it) runs
/// it again, as in a run. Result and memory must be those of the whole function in the
/// interpreter, bit for bit. With a `fault` the cut-down function is damaged first, and
/// `different` counts the functions where that showed.
fn exits(model: &Arc<Model>, functions: usize, rng: &mut Rng, fault: Option<tier::Fault>, found: &mut Exits) {
    let mut jit = Jit::new(model, std::time::Instant::now());
    for fid in 0..functions {
        let function = &model.functions[fid];
        // (a damaged function may compute an index out of range, which stops the program, or never leave a loop)
        if fault.is_some() && function.code.iter().any(|i| matches!(i.op as i64, ops::LOADX | ops::STOREX | ops::LOOP)) { continue; }
        let whole: Vec<Vec<u64>> = (0..3).map(|input| call(&mut Interp::new(model), model, fid, input)).collect();
        for _ in 0..2 {
            let mut recorder = Interp::new(model);
            for input in 0..3 { if rng.chance(0.6) { call(&mut recorder, model, fid, input); } }
            let Some(short) = cut_down(function, recorder.record(fid).to_vec(), rng, fault) else { continue };
            jit.fix(fid, &short);
            found.compare(&mut jit, model, whole.iter().enumerate().map(|(input, whole)| (fid, input, whole)), "cut down and compiled", fault.is_some());
        }
    }
}

fn main() {
    let arguments: Vec<String> = std::env::args().collect();
    let option = |name: &str| arguments.iter().position(|a| a == name).map(|i| arguments[i + 1].clone());
    let flag = |name: &str| arguments.iter().any(|a| a == name);
    let seed: u64 = option("--seed").map(|v| v.parse().unwrap()).unwrap_or(1);
    let models: usize = option("--models").map(|v| v.parse().unwrap()).unwrap_or(50);
    let functions: usize = option("--functions").map(|v| v.parse().unwrap()).unwrap_or(20);
    let mut options = vec::Options::default();
    // --loose: pair whatever can be paired and keep it whether it pays or not
    if flag("--loose") { options.evidence = 0; options.cost = [-8; 5]; }
    let emit = option("--emit");
    if let Some(directory) = &emit { std::fs::create_dir_all(directory).unwrap(); }
    let mut rng = Rng(seed.wrapping_mul(0x2545_F491_4F6C_DD1D) ^ 0xABCD);
    if flag("--faults") {
        // every model with every kind of fault: [cut-down functions damaged, calls compared, damaged functions noticed]
        let mut noticed = [[0usize; 3]; FAULTS.len()];
        for _ in 0..models {
            let mut model = Model::parse(&model_json(&mut rng, functions)).unwrap();
            for function in model.functions.iter_mut() { vec::pair_with(function, &options); }
            // and with the passes left to the compiler, which then runs them on the damaged function
            let mut late = Model::parse(&model_json(&mut rng, functions)).unwrap();
            peslite_kernel::opt::prepare_late(&mut late, true);
            for model in [Arc::new(model), Arc::new(late)] {
                for (k, &(fault, _)) in FAULTS.iter().enumerate() {
                    let mut found = Exits::default();
                    exits(&model, functions, &mut rng, Some(fault), &mut found);
                    noticed[k] = [noticed[k][0] + found.compared / 3, noticed[k][1] + found.compared, noticed[k][2] + found.different];
                }
            }
        }
        let list: Vec<String> = FAULTS.iter().zip(&noticed).map(|((_, name), n)| format!("\"{name}\": {{\"functions\": {}, \"noticed\": {}}}", n[0], n[2])).collect();
        println!("{{\"seed\": {seed}, \"models\": {models}, \"faults\": {{{}}}}}", list.join(", "));
        std::process::exit(if noticed.iter().any(|n| n[2] == 0) { 1 } else { 0 });
    }
    let mut left = Exits::default();
    let (mut late_left, mut late_compared) = (Exits::default(), 0usize);
    let (mut compared, mut different, mut optimizer_different, mut compiler_different) = (0usize, 0usize, 0usize, 0usize);
    let mut total = vec::Stats::default();
    let (mut with_pairs, mut instructions) = (0usize, 0usize);
    for m in 0..models {
        let json = model_json(&mut rng, functions);
        if let Some(directory) = &emit { std::fs::write(format!("{directory}/vec-{seed}-{m}.json"), &json).unwrap(); }
        let raw = Model::parse(&json).unwrap_or_else(|e| panic!("model {m}: {e}"));
        let mut base = Model::parse(&json).unwrap();
        if flag("--opt") { peslite_kernel::opt::optimize(&mut base); }
        let mut paired = Model::parse(&json).unwrap();
        if flag("--opt") { peslite_kernel::opt::optimize(&mut paired); }
        for function in paired.functions.iter_mut() {
            let stats = vec::pair_with(function, &options);
            instructions += stats.before;
            if stats.paired > 0 { with_pairs += 1; }
            total.paired += stats.paired; total.candidates += stats.candidates; total.dissolved += stats.dissolved; total.pruned += stats.pruned;
            total.packs += stats.packs; total.constants += stats.constants; total.swaps += stats.swaps; total.extracts += stats.extracts;
            total.loads += stats.loads; total.stores += stats.stores;
            // a second run must change nothing
            let again = vec::pair_with(function, &options);
            if again.paired != 0 || again.after != stats.after { different += 1; eprintln!("DIFFERENT: pairing twice changed {} of model {m}", function.name); }
        }
        // every function compiled whole: this is a test of the code, not of when it is made
        let every: Vec<usize> = (0..functions).collect();
        let (base, paired) = (Arc::new(base), Arc::new(paired));
        let mut paired_jit = Jit::whole(&paired, &every);
        let mut base_jit = Jit::whole(&base, &every);
        for fid in 0..functions {
            for input in 0..3 {
                // The interpreter keeps its registers from one call to the next and compiled code starts from
                // zeros, so a function that reads a register before assigning it (which `Model::settle` is
                // meant to rule out) would depend on the calls before: a new interpreter for every call.
                let (mut raw_interp, mut base_interp, mut paired_interp) = (Interp::new(&raw), Interp::new(&base), Interp::new(&paired));
                let reference = call(&mut base_interp, &base, fid, input);
                if flag("--opt") {
                    // the scalar optimizer against the function as generated: not this pass's doing either
                    let unoptimized = call(&mut raw_interp, &raw, fid, input);
                    if reference != unoptimized {
                        optimizer_different += 1;
                        if optimizer_different <= 3 {
                            eprintln!("the optimizer alone changes function f{fid} of model {m} (seed {seed}), input {input}, {}", difference(&reference, &unoptimized));
                        }
                    }
                }
                // the compiler against the interpreter, without pairing: not this pass's doing
                if reference != call(&mut base_jit, &base, fid, input) { compiler_different += 1; continue; }
                for (what, result) in [("interpreter", call(&mut paired_interp, &paired, fid, input)), ("compiler", call(&mut paired_jit, &paired, fid, input))] {
                    compared += 1;
                    if result != reference {
                        different += 1;
                        if different <= 5 {
                            eprintln!("DIFFERENT: paired + {what}, function f{fid} of model {m} (seed {seed}), input {input}, {}", difference(&result, &reference));
                        }
                    }
                }
            }
        }
        exits(&paired, functions, &mut rng, None, &mut left);
        // the same functions with the passes left to the compiler (`opt::prepare_late`), which
        // runs them on what it compiles: whole functions, and functions cut down to parts, with their exits.
        // The reference is the function as generated, in the interpreter. (Random choices of its own, so that
        // the models after this one are the same with and without it.)
        let mut late = Model::parse(&json).unwrap();
        peslite_kernel::opt::prepare_late(&mut late, true);
        let late = Arc::new(late);
        let mut late_jit = Jit::whole(&late, &every);
        for fid in 0..functions {
            for input in 0..3 {
                late_compared += 1;
                let reference = call(&mut Interp::new(&raw), &raw, fid, input);
                if call(&mut late_jit, &late, fid, input) != reference {
                    different += 1;
                    eprintln!("DIFFERENT: the passes run by the compiler, function f{fid} of model {m} (seed {seed}), input {input}");
                }
            }
        }
        let mut late_rng = Rng(seed ^ (m as u64) << 20 ^ 0x1A7E);
        exits(&late, functions, &mut late_rng, None, &mut late_left);
    }
    different += late_left.different;
    different += left.different;
    println!("{{\"seed\": {seed}, \"models\": {models}, \"functions\": {}, \"instructions\": {instructions}, \"functions_with_pairs\": {with_pairs}, \"candidates\": {}, \
              \"could_not_be_brought_together\": {}, \"did_not_pay\": {}, \"paired_instructions\": {}, \"vector_loads\": {}, \"vector_stores\": {}, \"packs\": {}, \"constants\": {}, \
              \"swaps\": {}, \"extracts\": {}, \"compared\": {compared}, \"cut_down_compared\": {}, \"cut_down_left_their_code\": {}, \"cut_down_different\": {}, \"late_compared\": {late_compared}, \"late_cut_down_compared\": {}, \"late_cut_down_left_their_code\": {}, \"late_cut_down_different\": {}, \"different\": {different}, \"optimizer_different\": {optimizer_different}, \"compiler_different_without_pairing\": {compiler_different}}}",
             models * functions, total.candidates, total.dissolved, total.pruned, total.paired, total.loads, total.stores, total.packs, total.constants, total.swaps, total.extracts,
             left.compared, left.left, left.different, late_left.compared, late_left.left, late_left.different);
    std::process::exit(if different > 0 { 1 } else { 0 });
}
