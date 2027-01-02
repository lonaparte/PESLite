//! Optimizations on model functions, shared by every executor.
//!
//! Value numbering removes repeated computations (including repeated math calls and repeated
//! reads of the same memory), forwards stored values to later reads, and joins a sine and a
//! cosine of the same argument into one call. A use count then drops what nothing reads.

use crate::model::{Function, Ins, Model, link};
use crate::ops::*;
use std::collections::HashMap;

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub before: usize,
    pub after: usize,
    pub reused: usize,
    pub loads: usize,
    pub joined: usize,
    /// exponentials of an exact zero replaced by a test
    pub folded: usize,
}

pub fn pure(op: i64) -> bool {
    !matches!(op, LOAD | STORE | LOADX | STOREX | CALL | IF | ELSE | END | BLOCK | LOOP | BR | BRIF | RET | TRAP | NOP | MOV | BMOV | SINCOS | EXIT)
}

type Key = (u8, [u32; 4]);

const NONE: u32 = u32::MAX;

/// A hasher for the keys of this pass, which are a few small integers of its own making. The
/// standard one withstands keys chosen to collide, and costs more than the numbering itself.
#[derive(Default)]
struct Mix(u64);

impl std::hash::Hasher for Mix {
    fn write(&mut self, bytes: &[u8]) {
        for part in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..part.len()].copy_from_slice(part);
            self.0 = (self.0.rotate_left(29) ^ u64::from_le_bytes(word)).wrapping_mul(0x9e37_79b9_7f4a_7c15);
        }
    }
    // a table takes the low bits, where a product is poorest: fold the high half into them
    fn finish(&self) -> u64 { self.0 ^ self.0 >> 32 }
}

type Map<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Mix>>;

/// What is known of a value. A value number names one value for good, so this is never undone.
#[derive(Clone, Copy)]
struct Known {
    /// a register that was given the value; it may hold another by now
    holder: u32,
    /// the value is this constant
    constant: Option<f64>,
    /// the value is the exact negation of that one
    neg: u32,
    /// the value is (plus or minus zero) times that one
    zero_times: u32,
}

impl Known {
    const NOTHING: Known = Known { holder: NONE, constant: None, neg: NONE, zero_times: NONE };
}

/// The registers of one kind, or the elements of one memory space: the value each holds.
///
/// A scope that ends takes back what was bound in it (`Numbering::rewind`). After a construct
/// where control flow joins, what was assigned in it holds a value that nothing is known of.
/// Saying so for each such cell when the construct ends would be repeated by every construct
/// around it when that ends: for an assignment thirty constructs deep, thirty times, and the
/// pass would take time in proportion to the depth as well as the length. Instead a cell notes
/// when it was last assigned, which is never taken back, and is found out when it is next looked
/// at (`Numbering::lapsed`): each assignment is dealt with once, however deep.
#[derive(Default)]
struct Cells {
    value: Vec<u32>,
    /// when each was given its value: taken back with the value
    bound: Vec<u32>,
    /// when each was last assigned, whether that still stands or not
    last: Vec<u32>,
}

/// The cells: f64 registers, bool registers, per memory space the time up to which what was known
/// of it is void (a store to an element known only when it runs voids all of them), and then the
/// elements of each space as far as any was named (NONE: nothing known; a table and no map, since
/// the functions come from a checked model and an element is within its space). A function names
/// the three spaces of a model; the form of a class names more (`twin`): each is a space of its
/// own here, since no two names of a form are ever one element.
const F: usize = 0;
const B: usize = 1;
const FLOOR: usize = 2;
const SPACE: usize = 3;

/// A cell, with a value it held and when it was given that.
type Bound = (u32, u32, u32, u32);

struct Scope {
    is_loop: bool,
    is_if: bool,
    branched: bool,
    /// one arm of the IF only leaves the call (`leaves`): the other is the only way to its end
    one_way: bool,
    /// when the construct began, and the arm of it that control is in
    opened: u32,
    arm: u32,
    /// how much of `Numbering::keys`, `trigs` and `log` was there before it
    keys: usize,
    trigs: usize,
    log: usize,
    /// what was found to have lapsed in this scope while a scope inside it was open
    late: Vec<Bound>,
}

struct Numbering {
    cells: Vec<Cells>,
    /// per value number (an f64 and a bool register never hold the same one)
    known: Vec<Known>,
    table: Map<Key, u32>,
    scopes: Vec<Scope>,
    trig: Map<u32, (usize, bool)>, // argument value -> (instruction, is sine) of a lone SIN or COS
    /// What the open scopes put into `table` and `trig`, and what their cells held before they
    /// bound them, in the order it happened; each scope knows where its part starts.
    keys: Vec<Key>,
    trigs: Vec<u32>,
    log: Vec<Bound>,
    /// The time: two for every instruction, the later one when it assigns. What is found out
    /// while an instruction is looked at is bound at the earlier one, before its assignments.
    now: u32,
}

impl Numbering {
    fn fresh(&mut self) -> u32 {
        self.known.push(Known::NOTHING);
        self.known.len() as u32 - 1
    }
    /// Whether a cell no longer holds what it is bound to: it was assigned later, in a scope that
    /// took the assignment back when it ended, and the assignment may have happened all the
    /// same. If so, how many of the open scopes the assignment was in: the innermost of them is
    /// where the cell became unknown.
    fn lapsed(&self, file: usize, index: usize) -> Option<usize> {
        let cells = &self.cells[file];
        let last = cells.last[index];
        if last <= cells.bound[index] { return None; }
        // If the innermost open construct the assignment was in has it in the arm control is in,
        // a construct inside that arm has ended since, and control may have come through the
        // assignment. If not, it was in the first arm and this is the second.
        let within = self.scopes.partition_point(|scope| scope.opened < last);
        (within == 0 || self.scopes[within - 1].arm < last).then_some(within)
    }
    /// What a cell holds now.
    fn value(&mut self, file: usize, index: usize) -> u32 {
        if let Some(within) = self.lapsed(file, index) {
            let unknown = match file { F | B => self.fresh(), FLOOR => self.now - 2, _ => NONE };
            self.bind(within, file, index, unknown, self.now - 1);
        }
        self.cells[file].value[index]
    }
    /// Give a cell a value, at time `when`, to be taken back when the innermost of the `within`
    /// outermost open scopes ends (never, with none).
    fn bind(&mut self, within: usize, file: usize, index: usize, value: u32, when: u32) {
        let cells = &mut self.cells[file];
        let before = (file as u32, index as u32, cells.value[index], cells.bound[index]);
        if within == self.scopes.len() { if within > 0 { self.log.push(before); } } else if within > 0 { self.scopes[within - 1].late.push(before); }
        (cells.value[index], cells.bound[index]) = (value, when);
        if file <= B && self.held(file, value).is_none() { self.known[value as usize].holder = index as u32; }
    }
    /// Assign a cell.
    fn set(&mut self, file: usize, index: usize, value: u32) {
        // (what it held is put back when the scope ends, so that has to be right first)
        self.value(file, index);
        self.bind(self.scopes.len(), file, index, value, self.now);
        self.cells[file].last[index] = self.now;
    }
    /// A register of kind `file` that holds `value` now.
    fn held(&self, file: usize, value: u32) -> Option<usize> {
        let holder = self.known[value as usize].holder as usize;
        (self.cells[file].value.get(holder) == Some(&value) && self.lapsed(file, holder).is_none()).then_some(holder)
    }
    /// One more register of kind `file`, never assigned by the function as it came.
    fn extra(&mut self, file: usize, value: u32) {
        let cells = &mut self.cells[file];
        cells.value.push(value);
        cells.bound.push(0);
        cells.last.push(0);
    }
    fn constant(&self, value: u32) -> Option<f64> { self.known[value as usize].constant }
    fn neg(&self, value: u32) -> Option<u32> { Some(self.known[value as usize].neg).filter(|&v| v != NONE) }
    /// The cells of a space's elements, which are there from when the space is first named.
    fn space(&mut self, space: i32) -> usize {
        let file = SPACE + space as usize;
        while self.cells.len() <= file {
            self.cells.push(Cells::default());
            let floor = &mut self.cells[FLOOR];
            for list in [&mut floor.value, &mut floor.bound, &mut floor.last] { list.push(0); }
        }
        file
    }
    fn memory(&mut self, space: i32, index: i32) -> Option<u32> {
        let (file, index) = (self.space(space), index as usize);
        let floor = self.value(FLOOR, space as usize);
        if index >= self.cells[file].value.len() { return None; }
        let value = self.value(file, index);
        (value != NONE && self.cells[file].bound[index] > floor).then_some(value)
    }
    fn set_memory(&mut self, space: i32, index: i32, value: Option<u32>) {
        let (file, index) = (self.space(space), index as usize);
        // (the floor is found out now: found out later, it would be put above this)
        self.value(FLOOR, space as usize);
        let cells = &mut self.cells[file];
        if index >= cells.value.len() {
            if value.is_none() { return; }
            for list in [&mut cells.value, &mut cells.bound, &mut cells.last] { list.resize(index + 1, 0); }
            cells.value[index..].fill(NONE);
        }
        self.set(file, index, value.unwrap_or(NONE));
    }
    fn clear_memory(&mut self, space: i32) {
        self.space(space);
        self.set(FLOOR, space as usize, self.now);
    }
    /// A construct begins.
    fn open(&mut self, is_loop: bool, is_if: bool) {
        self.scopes.push(Scope { is_loop, is_if, branched: false, one_way: false, opened: self.now, arm: self.now, keys: self.keys.len(), trigs: self.trigs.len(), log: self.log.len(), late: Vec::new() });
    }
    /// Undo what the current scope did to the numbering.
    fn rewind(&mut self) {
        let scope = self.scopes.last_mut().unwrap();
        for key in self.keys.drain(scope.keys..) { self.table.remove(&key); }
        for argument in self.trigs.drain(scope.trigs..) { self.trig.remove(&argument); }
        // A cell bound several times is put back to what it held first, which is what it was
        // given earliest: that way the order of putting back does not matter.
        for (file, index, value, bound) in self.log.drain(scope.log..).chain(scope.late.drain(..)) {
            let cells = &mut self.cells[file as usize];
            if bound <= cells.bound[index as usize] { (cells.value[index as usize], cells.bound[index as usize]) = (value, bound); }
        }
    }
    /// A construct ends. Where control flow joins, what the construct assigned is unknown from
    /// here on: taken back, it has lapsed. A block nothing branches out of is not such a place,
    /// nor an IF with one way to its end: what they computed stays known, as part of the scope
    /// around them.
    fn close(&mut self) {
        let scope = self.scopes.last().unwrap();
        if scope.branched || scope.is_loop || (scope.is_if && !scope.one_way) { self.rewind(); }
        let scope = self.scopes.pop().unwrap();
        self.log.extend(scope.late);
    }
    /// A key of the table that the current scope put there.
    fn keep(&mut self, key: Key, value: u32) {
        self.table.insert(key, value);
        if !self.scopes.is_empty() { self.keys.push(key); }
    }
    /// Everything a loop assigns is unknown where it begins: control comes there from its end too.
    fn before_loop(&mut self, code: &[Ins], start: usize) {
        let mut depth = 0;
        for i in &code[start..] {
            let op = i.op as i64;
            if matches!(op, IF | BLOCK | LOOP) { depth += 1; }
            if op == END { depth -= 1; if depth == 0 { break; } }
            for &(k, file) in i.writes() {
                let value = self.fresh();
                self.set(file as usize, i.operands()[k as usize] as usize, value);
            }
            if op == STORE { self.set_memory(i.a, i.b, None); }
            if op == STOREX { self.clear_memory(i.a); }
            if op == CALL { self.clear_memory(i.b); }
        }
    }
}

/// Whether the arm that starts at `from` does nothing but leave the call (`tier::cut` makes such
/// arms of the parts that never ran: memory put back, then EXIT): if so, where it ends.
fn leaves(code: &[Ins], from: usize) -> Option<usize> {
    let exit = from + code[from..].iter().position(|i| i.op as i64 != STORE)?;
    (code[exit].op as i64 == EXIT && matches!(code.get(exit + 1)?.op as i64, ELSE | END)).then_some(exit + 1)
}

fn number(function: &mut Function, pool: Option<&[f64]>, stats: &mut Stats) {
    // each register starts with a value of its own, f64 registers first; value 0 and the one after those are nobody's
    let (nf, nb) = (function.nf, function.nb);
    let file = |values: std::ops::Range<usize>| Cells { value: values.clone().map(|k| k as u32 + 1).collect(), bound: vec![0; values.len()], last: vec![0; values.len()] };
    let mut n = Numbering {
        cells: vec![file(0..nf), file(nf..nf + nb), Cells::default()],
        known: vec![Known::NOTHING; nf + nb + 2], table: Map::default(), scopes: Vec::new(), trig: Map::default(),
        keys: Vec::new(), trigs: Vec::new(), log: Vec::new(), now: 0,
    };
    let mut inserted: Vec<(usize, Vec<Ins>)> = Vec::new(); // instructions to put before an index, afterwards
    let plain = |op: i64, a: i32, b: i32, c: i32, d: i32| Ins::new(op, [a, b, c, d, 0]);
    // the constants an exponential of zero is replaced with, where the model has them: the last
    // of that value, which is the kernel's own, after the model's (`constants`)
    let place = |value: f64| pool.and_then(|pool| pool.iter().rposition(|v| v.to_bits() == value.to_bits()));
    let mut one_and_nan: Option<Option<(usize, usize)>> = None;
    let mut code = std::mem::take(&mut function.code);
    let mut dead = 0usize; // nesting depth of code after an unconditional branch
    let mut index = 0;
    while index < code.len() {
        let mut i = code[index];
        let mut op = i.op as i64;
        n.now = 2 * index as u32 + 2;
        if dead == 0 {
            // read each operand from the first register still holding its value: copies then drop out
            let mut values = i.operands();
            let mut changed = false;
            for &(k, file) in i.reads() {
                let r = values[k as usize] as usize;
                let value = n.value(file as usize, r);
                if let Some(h) = n.held(file as usize, value) { if h != r { values[k as usize] = h as i32; changed = true; } }
            }
            if changed {
                i = i.with(values);
                code[index] = i;
            }
            // multiplying or dividing by one or minus one, subtracting zero: exact copies and negations
            if matches!(op, MUL | DIV | SUB) {
                let (x, y) = (n.value(F, i.b as usize), n.value(F, i.c as usize));
                let (x, y) = (n.constant(x), n.constant(y));
                let one = |v: Option<f64>| v == Some(1.0);
                let minus = |v: Option<f64>| v == Some(-1.0);
                let reduced = if op == MUL && one(y) || op == DIV && one(y) || op == SUB && y.map(|v| v.to_bits() == 0).unwrap_or(false) { Some((MOV, i.b)) }
                    else if op == MUL && one(x) { Some((MOV, i.c)) }
                    else if (op == MUL || op == DIV) && minus(y) { Some((NEG, i.b)) }
                    else if op == MUL && minus(x) { Some((NEG, i.c)) }
                    else { None };
                if let Some((new_op, source)) = reduced {
                    i = plain(new_op, i.a, source, 0, 0);
                    code[index] = i;
                    op = new_op;
                }
            }
        }
        if dead > 0 {
            // skipped until the END (or, directly inside an IF, the ELSE) of the construct the branch was in
            if matches!(op, IF | BLOCK | LOOP) { dead += 1; }
            else if op == END || (op == ELSE && dead == 1) { dead -= 1; }
            if dead > 0 { code[index].op = NOP as u8; index += 1; continue; }
        }
        match op {
            IF | BLOCK | LOOP => {
                if op == LOOP { n.before_loop(&code, index); }
                n.open(op == LOOP, op == IF);
                // An arm that only leaves the call is not looked at: nothing comes of it here.
                if let Some(end) = Some(index + 1).filter(|_| op == IF).and_then(|from| leaves(&code, from)) {
                    n.scopes.last_mut().unwrap().one_way = true;
                    index = end;
                    continue;
                }
            }
            ELSE => {
                // (and with such a second arm, the first is the way to the end: it stays as it is)
                if let Some(end) = leaves(&code, index + 1) {
                    n.scopes.last_mut().unwrap().one_way = true;
                    index = end;
                    continue;
                }
                n.rewind();
                n.scopes.last_mut().unwrap().arm = n.now;
            }
            END => n.close(),
            BR | BRIF | RET => {
                let depth = if op == RET { n.scopes.len().saturating_sub(1) } else { i.a as usize };
                let count = n.scopes.len();
                if depth < count { n.scopes[count - 1 - depth].branched = true; }
                if op != BRIF { dead = 1; }
            }
            // the call ends here, and what it did is of no account
            EXIT => dead = 1,
            MOV => { let v = n.value(F, i.b as usize); n.set(F, i.a as usize, v); }
            BMOV => { let v = n.value(B, i.b as usize); n.set(B, i.a as usize, v); }
            LOAD => {
                match n.memory(i.b, i.c) {
                    Some(value) => {
                        if let Some(holder) = n.held(F, value) {
                            code[index] = plain(MOV, i.a, holder as i32, 0, 0);
                            stats.loads += 1;
                        }
                        n.set(F, i.a as usize, value);
                    }
                    None => {
                        let value = n.fresh();
                        n.set_memory(i.b, i.c, Some(value));
                        n.set(F, i.a as usize, value);
                    }
                }
            }
            STORE => { let v = n.value(F, i.c as usize); n.set_memory(i.a, i.b, Some(v)); }
            STOREX => n.clear_memory(i.a),
            // the host may have written any of its places; what it read was stored before
            CALL => n.clear_memory(i.b),
            LOADX => { let v = n.fresh(); n.set(F, i.a as usize, v); }
            SINCOS => {
                let (s, c) = (n.fresh(), n.fresh());
                n.set(F, i.a as usize, s);
                n.set(F, i.b as usize, c);
            }
            TRAP | NOP => {}
            _ if pure(op) => {
                // the key: the operands after the result, registers by the values they hold
                let values = i.operands();
                let mut key: Key = (i.op, [0; 4]);
                for k in 1..i.asks().len() { key.1[k - 1] = values[k] as u32; }
                for &(k, file) in i.reads() { key.1[k as usize - 1] = n.value(file as usize, values[k as usize] as usize); }
                // (the values as the instruction has them, before the two of a commutative one are put in order)
                let (x, y) = (key.1[0], key.1[1]);
                if matches!(op, ADD | MUL | AND | OR | BEQ | BNE | EQ | NE) && key.1[0] > key.1[1] { key.1.swap(0, 1); }
                let result = i.writes()[0].1 as usize;
                // exp of (zero times x) is one when x is finite and not a number otherwise: no call needed
                if op == EXP {
                    let source = Some(n.known[x as usize].zero_times).filter(|&x| x != NONE).and_then(|x| n.held(F, x));
                    let constants = *one_and_nan.get_or_insert_with(|| place(1.0).zip(place(f64::NAN)));
                    if let (Some(source), Some((one, nan))) = (source, constants) {
                        let (r_one, r_nan, r_test) = (function.nf as i32, function.nf as i32 + 1, function.nb as i32);
                        function.nf += 2;
                        function.nb += 1;
                        for file in [F, F, B] { let v = n.fresh(); n.extra(file, v); }
                        inserted.push((index, vec![plain(CONST, r_one, one as i32, 0, 0), plain(CONST, r_nan, nan as i32, 0, 0),
                                                   plain(ISFINITE, r_test, source as i32, 0, 0)]));
                        code[index] = plain(SELECT, i.a, r_test, r_one, r_nan);
                        let value = n.fresh();
                        n.set(F, i.a as usize, value);
                        stats.folded += 1;
                        index += 1;
                        continue;
                    }
                }
                // a sine or cosine of the exact negation of a value whose sine or cosine is at hand
                if op == SIN || op == COS {
                    if let Some(mirror) = n.neg(x) {
                        if let Some(holder) = n.table.get(&(i.op, [mirror, 0, 0, 0])).copied().and_then(|v| n.held(F, v)) {
                            code[index] = plain(if op == SIN { NEG } else { MOV }, i.a, holder as i32, 0, 0);
                            let value = if op == SIN { n.fresh() } else { n.cells[F].value[holder] };
                            n.set(F, i.a as usize, value);
                            stats.reused += 1;
                            index += 1;
                            continue;
                        }
                    }
                }
                let known = n.table.get(&key).copied();
                let holder = known.and_then(|v| n.held(result, v));
                if let (Some(value), Some(holder)) = (known, holder) {
                    code[index] = plain(if result == B { BMOV } else { MOV }, i.a, holder as i32, 0, 0);
                    stats.reused += 1;
                    n.set(result, i.a as usize, value);
                } else {
                    // a sine and a cosine of one value, the first still in an enclosing scope: one call for both
                    let mut joined = false;
                    if op == SIN || op == COS {
                        // the earlier lone sine or cosine may be of this argument or of its exact negation
                        let mirror = n.neg(x).filter(|m| n.trig.get(&x).is_none() && n.trig.contains_key(m));
                        let (mirrored, argument) = (mirror.is_some(), mirror.unwrap_or(x));
                        if let Some(&(earlier, was_sine)) = n.trig.get(&argument) {
                            if was_sine != (op == SIN) {
                                let extra = function.nf as i32;
                                function.nf += 1;
                                let first = code[earlier];
                                code[earlier] = if was_sine { plain(SINCOS, first.a, extra, first.b, 0) } else { plain(SINCOS, extra, first.a, first.b, 0) };
                                // sin(-x) is -sin(x) and cos(-x) is cos(x), exactly
                                let flip = mirrored && op == SIN;
                                code[index] = plain(if flip { NEG } else { MOV }, i.a, extra, 0, 0);
                                let value = n.fresh();
                                n.extra(F, value);
                                n.known[value as usize].holder = extra as u32;
                                let value = if flip { n.fresh() } else { value };
                                n.set(F, i.a as usize, value);
                                n.keep(key, value);
                                n.trig.remove(&argument);
                                stats.joined += 1;
                                joined = true;
                            }
                        } else {
                            n.trig.insert(x, (index, op == SIN));
                            if !n.scopes.is_empty() { n.trigs.push(x); }
                        }
                    }
                    if !joined {
                        let value = match known { Some(v) => v, None => n.fresh() };
                        n.keep(key, value);
                        n.set(result, i.a as usize, value);
                        // what is known about the new value
                        if op == CONST { if let Some(pool) = pool { n.known[value as usize].constant = Some(pool[i.b as usize]); } }
                        if op == NEG {
                            if n.neg(value).is_none() { n.known[value as usize].neg = x; }
                            if n.neg(x).is_none() { n.known[x as usize].neg = value; }
                        }
                        if op == MUL {
                            let zero = |v: u32| n.constant(v) == Some(0.0);
                            if zero(x) { n.known[value as usize].zero_times = y; } else if zero(y) { n.known[value as usize].zero_times = x; }
                        }
                    }
                }
            }
            _ => {}
        }
        index += 1;
    }
    if !inserted.is_empty() {
        let mut out = Vec::with_capacity(code.len() + 3 * inserted.len());
        let mut next = inserted.into_iter().peekable();
        for (position, instruction) in code.into_iter().enumerate() {
            while next.peek().map(|(at, _)| *at == position).unwrap_or(false) { out.extend(next.next().unwrap().1); }
            out.push(instruction);
        }
        code = out;
    }
    function.code = code;
}

/// Take out what only stands in the way, of the passes and of whatever compiles the function: a
/// branch to the end of the block it is the last instruction of, which does nothing; and then
/// every block that nothing branches out of, which is its instructions and no more (a branch
/// across it counts one construct less).
fn tidy(function: &mut Function) {
    let code = &mut function.code;
    // the open constructs, and per construct (where it begins) whether a branch goes to it
    let mut open: Vec<usize> = Vec::new();
    let mut target = vec![false; code.len()];
    for index in 0..code.len() {
        match code[index].op as i64 {
            IF | BLOCK | LOOP => open.push(index),
            END => { open.pop(); }
            BR | BRIF => {
                let Some(&to) = open.len().checked_sub(1 + code[index].a as usize).and_then(|at| open.get(at)) else { continue };
                // (a branch to a loop goes to its start)
                let nothing = code[index].op as i64 == BR && code[index].a == 0 && code[to].op as i64 != LOOP && code.get(index + 1).is_some_and(|next| next.op as i64 == END);
                if nothing { code[index].op = NOP as u8; } else { target[to] = true; }
            }
            _ => {}
        }
    }
    // the open constructs again: whether each is taken out, and how many are, up to and with it
    let mut open: Vec<(bool, i32)> = Vec::new();
    for index in 0..code.len() {
        let op = code[index].op as i64;
        match op {
            IF | BLOCK | LOOP => {
                let out = op == BLOCK && !target[index];
                open.push((out, open.last().map_or(0, |around| around.1) + out as i32));
                if out { code[index].op = NOP as u8; }
            }
            END => if open.pop().is_some_and(|(out, _)| out) { code[index].op = NOP as u8; }
            BR | BRIF => {
                if let Some(to) = open.len().checked_sub(1 + code[index].a as usize) { code[index].a -= open[open.len() - 1].1 - open[to].1; }
            }
            _ => {}
        }
    }
    code.retain(|i| i.op as i64 != NOP);
}

pub fn optimize_function(function: &mut Function) -> Stats { optimize_with(function, None) }

/// As `optimize_function`, with the model's constants: more can be simplified when their values are known.
pub fn optimize_with(function: &mut Function, pool: Option<&[f64]>) -> Stats {
    let mut stats = Stats { before: function.code.len(), ..Default::default() };
    // these passes read and write scalar instructions only: a paired function is left alone
    if function.nv > 0 || function.code.iter().any(|i| (VLOAD..=VSELECT).contains(&(i.op as i64))) {
        stats.after = function.code.len();
        return stats;
    }
    tidy(function);
    link(&function.name, &mut function.code).expect("link");
    number(function, pool, &mut stats);
    // (the numbering leaves nothing after a branch that is always taken: more to take out)
    tidy(function);
    link(&function.name, &mut function.code).expect("link");
    slice(function);
    link(&function.name, &mut function.code).expect("link");
    stats.after = function.code.len();
    stats
}

/// The constants the passes put into functions (see `number`: an exponential of zero becomes a
/// choice between one and not-a-number) are added after the model's own, where they are not
/// there yet (`model::own_constant`), so that a pass finds them whenever it runs and the constants
/// themselves never change after this.
fn constants(model: &mut Model) {
    for value in [1.0, f64::NAN] { crate::model::own_constant(&mut model.pool, model.given, value); }
}

/// Run the passes over every function of the model, on several threads: the functions are
/// optimized independently of each other.
pub fn optimize(model: &mut Model) -> Vec<Stats> {
    constants(model);
    let Model { functions, pool, .. } = model;
    crate::par::map(functions.iter_mut(), || (), |_, function| optimize_with(function, Some(pool)))
}

/// Items as one list per group, side by side, each in the order its items came: where each
/// group's list starts (and after the last, where it ends), and the items. `each` hands over
/// every (group, item), the same ones each of the two times it is asked.
pub(crate) fn grouped<T: Copy + Default>(groups: usize, each: impl Fn(&mut dyn FnMut(usize, T))) -> (Vec<u32>, Vec<T>) {
    let mut starts = vec![0u32; groups + 1];
    each(&mut |group, _| starts[group + 1] += 1);
    for group in 0..groups { starts[group + 1] += starts[group]; }
    let mut next = starts.clone();
    let mut items = vec![T::default(); starts[groups] as usize];
    each(&mut |group, item| { items[next[group] as usize] = item; next[group] += 1; });
    (starts, items)
}

/// Keep only what a side effect or the result needs, with the control flow that decides it.
///
/// An instruction is kept when it has an effect of its own, or assigns a register that a kept
/// instruction reads (wherever in the function that is: this does not follow the order of the
/// instructions); a construct when anything in it is kept, and then also what its condition
/// needs and the branches to it. Every instruction is looked at once, when it turns out to be
/// kept, and every register once, when it turns out to be read.
pub fn slice(function: &mut Function) {
    let code = &function.code;
    let count = code.len();
    // per instruction: the innermost construct around it; for an ELSE or END the construct it
    // belongs to, for a branch the one it goes to (all as the position of the opening instruction)
    let mut parent = vec![NONE; count];
    let mut of = vec![NONE; count];
    // registers as one list, the f64 ones first
    let key = |kind: u8, r: i32| [0, function.nf][kind as usize] + r as usize;
    let mut stack: Vec<u32> = Vec::new();
    for (index, i) in code.iter().enumerate() {
        let op = i.op as i64;
        if op == END || op == ELSE { of[index] = *stack.last().unwrap(); }
        if op == END { stack.pop(); }
        parent[index] = stack.last().copied().unwrap_or(NONE);
        if matches!(op, IF | BLOCK | LOOP) { stack.push(index as u32); }
        if op == BR || op == BRIF { of[index] = stack.len().checked_sub(1 + i.a as usize).map_or(NONE, |at| stack[at]); }
    }
    // per register, the instructions that assign it
    let (starts, assigning) = grouped(function.nf + function.nb, |put| for (index, i) in code.iter().enumerate() {
        for &(k, kind) in i.writes() { put(key(kind, i.operands()[k as usize]), index as u32); }
    });
    // per construct the branches to it, as a list through `next`
    let mut first = vec![NONE; count];
    let mut next = vec![NONE; count];
    for (index, i) in code.iter().enumerate() {
        if matches!(i.op as i64, BR | BRIF) && of[index] != NONE { next[index] = std::mem::replace(&mut first[of[index] as usize], index as u32); }
    }
    let mut live = vec![false; count];
    let mut live_construct = vec![false; count];
    let mut used = vec![false; function.nf + function.nb];
    // the instructions found to be kept and not looked at yet
    let mut found: Vec<u32> = Vec::new();
    macro_rules! keep { ($index:expr) => {{ let index = $index as usize; if !live[index] { live[index] = true; found.push(index as u32); } }}; }
    macro_rules! read { ($register:expr) => {{
        let register = $register;
        if !used[register] {
            used[register] = true;
            for at in starts[register]..starts[register + 1] { keep!(assigning[at as usize]); }
        }
    }}; }
    for (index, i) in code.iter().enumerate() {
        let effect = match i.op as i64 { STORE | STOREX | CALL | TRAP | LOADX | RET | EXIT => true, BR | BRIF => of[index] == NONE, _ => false };
        if effect { keep!(index); }
    }
    if function.ret_kind == 1 { read!(function.ret); }
    if function.ret_kind == 2 { read!(function.nf + function.ret); }
    while let Some(index) = found.pop() {
        let i = &code[index as usize];
        for &(k, kind) in i.reads() { read!(key(kind, i.operands()[k as usize])); }
        // the constructs around it are kept; a kept IF reads its condition, and the branches to a kept construct are kept
        let mut construct = parent[index as usize];
        while construct != NONE && !live_construct[construct as usize] {
            live_construct[construct as usize] = true;
            let opening = &code[construct as usize];
            if opening.op as i64 == IF { read!(function.nf + opening.a as usize); }
            let mut branch = first[construct as usize];
            while branch != NONE { keep!(branch); branch = next[branch as usize]; }
            construct = parent[construct as usize];
        }
    }
    // (the depth of a kept branch counts the constructs around it, which are all kept: it stays as it is)
    let mut index = 0;
    function.code.retain(|i| {
        index += 1;
        match i.op as i64 {
            IF | BLOCK | LOOP => live_construct[index - 1],
            ELSE | END => live_construct[of[index - 1] as usize],
            _ => live[index - 1],
        }
    });
}

/// One function computing every unit's next event time into the output, in unit order: the loop
/// asks for them twice per iteration, and one call is cheaper than one per unit. The function is
/// the units' own put one after the other, not optimized.
pub fn merge_next(model: &mut Model) -> Option<usize> {
    if model.entry.units.len() < 2 { return None; }
    let mut code = Vec::new();
    let (mut nf, mut nb) = (0usize, 0usize);
    for (k, unit) in model.entry.units.iter().enumerate() {
        let part = &model.functions[unit.next];
        if !part.params.is_empty() || part.ret_kind != 1 || part.nv != 0 { return None; }
        for i in &part.code {
            let mut values = i.operands();
            for &(k, kind) in i.reads().iter().chain(i.writes()) { values[k as usize] += [nf, nb][kind as usize] as i32; }
            if i.op as i64 == RET { return None; }
            code.push(i.with(values));
        }
        code.push(Ins::new(STORE, [2, k as i32, (part.ret + nf) as i32, 0, 0]));
        nf += part.nf;
        nb += part.nb;
    }
    let mut function = Function { name: "next.all".to_string(), params: Vec::new(), nf: nf.max(1), nb: nb.max(1), nv: 0, ret_kind: 0, ret: 0, code, made: false };
    link(&function.name, &mut function.code).ok()?;
    model.functions.push(function);
    Some(model.functions.len() - 1)
}

/// Make a model ready to run with every function optimized and, with `vectors`, paired into
/// vector instructions where it is: for a host or a tool that runs the functions as they are in
/// the model (the interpreter alone, a test of the passes). A run that compiles what it uses is
/// better served by `prepare_late`. A model that is already prepared, such as one loaded from a
/// cache, is left as it is.
pub fn prepare(model: &mut Model, vectors: bool) {
    if model.prepared { return; }
    model.entry.next_all = merge_next(model);
    crate::par::mark("merge next");
    optimize(model);
    crate::par::mark("optimize");
    // last: the other passes do not know vector instructions
    if vectors { pair(model); }
    for function in &mut model.functions { function.made = true; }
    crate::par::mark("pair");
    model.prepared = true;
}

/// Make a model ready to run, leaving the passes to whatever compiles its functions: a back end
/// runs them on what it is about to compile, when it compiles it (`ready`), so they cost in
/// proportion to the code that is made and nothing for what never runs or stays interpreted.
/// The functions stay as they came; the interpreter runs them so for as long as it does.
pub fn prepare_late(model: &mut Model, vectors: bool) {
    if model.prepared { return; }
    constants(model);
    model.entry.next_all = merge_next(model);
    model.entry.late = Some(vectors);
    model.prepared = true;
}

/// Run the passes now that were left to the back ends (`prepare_late`), on every function they
/// have not been run on: for a model that turns out to be run by the interpreter alone, where no
/// code will be made and nothing else would run them.
pub fn finish(model: &mut Model) {
    let Some(vectors) = model.entry.late.take() else { return };
    // (not the Jacobian's function of a kept derivation: the stiffness engine reads it as it was derived)
    let jacobian = model.entry.stiff.as_ref().map(|stiff| stiff.jacobian);
    let Model { functions, pool, .. } = model;
    crate::par::map(functions.iter_mut().enumerate(), || (), |_, (fid, function)| if !function.made && Some(fid) != jacobian { optimize_with(function, Some(pool)); });
    // (pairing leaves alone what is paired, and keeps the derivative's scalar form if none is there)
    if vectors { pair(model); }
    for (fid, function) in model.functions.iter_mut().enumerate() { function.made = Some(fid) != jacobian; }
}

/// `function`, one of `model`'s or one cut down to parts (`tier::cut`), as a back end is to
/// compile it: with the passes run on it now, if they were left for now (`prepare_late`).
pub fn ready<'a>(model: &Model, function: &'a Function) -> std::borrow::Cow<'a, Function> {
    let Some(vectors) = model.entry.late.filter(|_| !function.made) else { return std::borrow::Cow::Borrowed(function) };
    let mut function = function.clone();
    optimize_with(&mut function, Some(&model.pool));
    if vectors { crate::vec::pair_with(&mut function, &crate::vec::Options::default()); }
    function.made = true;
    std::borrow::Cow::Owned(function)
}

/// Pair the scalar instructions of an optimized model into vector instructions; how many were paired.
/// Differentiation and stiffness detection work on scalar instructions, so the derivative as it
/// is now stays in the model beside the paired one.
pub fn pair(model: &mut Model) -> usize {
    if model.entry.scalar.is_some() { return 0; }
    let mut scalar = model.functions[model.entry.evaluate].clone();
    scalar.name = "evaluate.scalar".to_string();
    let paired = crate::vec::pair_model(model);
    if model.functions[model.entry.evaluate].nv > 0 {
        model.functions.push(scalar);
        model.entry.scalar = Some(model.functions.len() - 1);
    }
    paired
}

/// Attach stiffness detection and the exponential stepper to a prepared model. The analysis reads
/// the scalar derivative; the functions it adds are optimized and paired like the rest: here, or
/// when they are compiled.
pub fn stiff(model: &mut Model) -> Option<crate::expo::Engine> {
    // NEEDED BY events: an adaptive step keeps itself stable by its error estimate, and the steps
    // between watched devices' instants are Runge-Kutta's (`sim::watched`): no engine for either.
    if model.run.adaptive.is_some() || model.entry.events.is_some() { return None; }
    // kept with the prepared copy the model was loaded from: nothing to derive
    if let Some(kept) = model.entry.stiff.clone() {
        model.entry.idle.extend(&kept.idle);
        return Some(crate::expo::Engine::restore(model, &kept, crate::expo::Config::default()));
    }
    let evaluate = model.entry.evaluate;
    // With the passes left for when code is made, the derivative is as it came: the analysis gets
    // an optimized copy, the one function optimized before the run, because the run needs the
    // result before its first step.
    if model.entry.late.is_some() && model.entry.scalar.is_none() {
        let mut scalar = model.functions[evaluate].clone();
        scalar.name = "evaluate.scalar".to_string();
        optimize_with(&mut scalar, Some(&model.pool));
        model.functions.push(scalar);
        model.entry.scalar = Some(model.functions.len() - 1);
        crate::par::mark("stiff: derivative's passes");
    }
    let before = model.functions.len();
    if let Some(scalar) = model.entry.scalar { model.entry.evaluate = scalar; }
    let engine = crate::expo::attach(model, crate::expo::Config::default()).ok();
    model.entry.evaluate = evaluate;
    if let Some(fid) = engine.as_ref().and_then(|e| e.jacobian_function()) {
        if model.entry.late.is_none() {
            optimize_function(&mut model.functions[fid]);
            if model.functions[evaluate].nv > 0 { crate::vec::pair_with(&mut model.functions[fid], &crate::vec::Options::default()); }
        }
        // the derivation leaves other functions behind that the engine does not run
        let idle: Vec<usize> = (before..model.functions.len()).filter(|&f| f != fid).collect();
        model.entry.idle.extend(&idle);
        // With the passes left for when code is made, the Jacobian's function stays as the engine
        // read it, and what was derived can be kept with a prepared copy of the model.
        if model.entry.late.is_some() { model.entry.stiff = engine.as_ref().and_then(|e| e.kept()).map(|kept| crate::model::Stiff { idle, ..kept }); }
    }
    engine
}

#[cfg(test)]
mod tests {
    //! The optimizer changes no result: small functions, one for each thing it rewrites and each
    //! thing that must stop a rewrite, run as they are and optimized on the values where mistakes
    //! hide. Everything a call leaves behind is compared bit for bit.
    use super::*;
    use crate::interp::Interp;

    const VALUES: [f64; 14] = [0.0, -0.0, 1.0, -1.0, 0.5, 2.0, -2.5, 3.0, 0.1, 1e300, 5e-324, f64::INFINITY, f64::NEG_INFINITY, f64::NAN];
    const WIDTH_OUT: usize = 12;
    // constants: registers are loaded from these by index
    const POOL: [&str; 5] = ["0.0", "1.0", "-1.0", "-0.0", "2.0"];
    const ZERO: i64 = 0;
    const ONE: i64 = 1;
    const MINUS_ONE: i64 = 2;
    const MINUS_ZERO: i64 = 3;

    /// The functions: f1, f2, f3 hold the slots a, b, c and b1, b2, b3 whether each is not zero;
    /// slot 3 is a count for loops, slot 4 an index, slots 5 to 7 a table.
    fn cases() -> Vec<(&'static str, Vec<[i64; 6]>)> {
        let start: Vec<[i64; 6]> = vec![[LOAD, 1, 0, 0, 0, 0], [LOAD, 2, 0, 1, 0, 0], [LOAD, 3, 0, 2, 0, 0], [F2B, 1, 1, 0, 0, 0], [F2B, 2, 2, 0, 0, 0], [F2B, 3, 3, 0, 0, 0]];
        let with = |body: &[[i64; 6]]| -> Vec<[i64; 6]> { start.iter().chain(body).copied().collect() };
        let out = |index: i64, register: i64| [STORE, 2, index, register, 0, 0];
        let mut cases = vec![
            ("a store between two reads of one slot", with(&[[LOAD, 4, 0, 5, 0, 0], [STORE, 0, 5, 1, 0, 0], [LOAD, 5, 0, 5, 0, 0], out(0, 4), out(1, 5), [LOAD, 6, 0, 5, 0, 0], out(2, 6)])),
            ("a store through an index between two reads", with(&[[LOAD, 4, 0, 4, 0, 0], [LOAD, 5, 0, 6, 0, 0], [STOREX, 0, 5, 3, 4, 1], [LOAD, 6, 0, 6, 0, 0], out(0, 6), out(1, 5), [LOAD, 7, 0, 0, 0, 0], out(2, 7)])),
            ("a store through an index and nothing else", with(&[[LOAD, 4, 0, 4, 0, 0], [STOREX, 0, 5, 3, 4, 2]])),
            ("a read through an index after a store", with(&[[LOAD, 4, 0, 4, 0, 0], [LOADX, 5, 0, 5, 3, 4], [STORE, 0, 6, 1, 0, 0], [LOADX, 6, 0, 5, 3, 4], out(0, 5), out(1, 6)])),
            // slot 0 is read before the loop and read, raised and stored in every round of it
            ("a loop that stores what it reads", with(&[
                [LOAD, 4, 0, 3, 0, 0], [CONST, 5, ZERO, 0, 0, 0], [CONST, 6, ONE, 0, 0, 0], [LOAD, 7, 0, 0, 0, 0],
                [BLOCK, 0, 0, 0, 0, 0], [LOOP, 0, 0, 0, 0, 0], [LT, 0, 5, 4, 0, 0], [NOT, 4, 0, 0, 0, 0], [BRIF, 1, 4, 0, 0, 0],
                [LOAD, 8, 0, 0, 0, 0], [ADD, 8, 8, 6, 0, 0], [STORE, 0, 0, 8, 0, 0], [ADD, 5, 5, 6, 0, 0], [ADD, 9, 9, 2, 0, 0], [BR, 0, 0, 0, 0, 0],
                [END, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0],
                [LOAD, 10, 0, 0, 0, 0], out(0, 10), out(1, 7), out(2, 9), out(3, 5)])),
            ("a block that ends with a branch to its end", with(&[[BLOCK, 0, 0, 0, 0, 0], [ADD, 4, 1, 2, 0, 0], [BR, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0], out(0, 4)])),
            ("a - b and b - a", with(&[[SUB, 4, 1, 2, 0, 0], [SUB, 5, 2, 1, 0, 0], out(0, 4), out(1, 5), [ADD, 6, 1, 2, 0, 0], [ADD, 7, 2, 1, 0, 0], out(2, 6), out(3, 7),
                                     [DIV, 8, 1, 2, 0, 0], [DIV, 9, 2, 1, 0, 0], out(4, 8), out(5, 9), [LT, 0, 1, 2, 0, 0], [LT, 4, 2, 1, 0, 0], [B2F, 10, 0, 0, 0, 0], [B2F, 11, 4, 0, 0, 0], out(6, 10), out(7, 11)])),
            ("ones, minus ones and zeros", with(&[
                [CONST, 4, ONE, 0, 0, 0], [CONST, 5, MINUS_ONE, 0, 0, 0], [CONST, 6, ZERO, 0, 0, 0], [CONST, 7, MINUS_ZERO, 0, 0, 0],
                [MUL, 8, 1, 4, 0, 0], out(0, 8), [MUL, 8, 4, 1, 0, 0], out(1, 8), [DIV, 8, 1, 4, 0, 0], out(2, 8), [DIV, 8, 4, 1, 0, 0], out(3, 8),
                [MUL, 8, 1, 5, 0, 0], out(4, 8), [MUL, 8, 5, 1, 0, 0], out(5, 8), [DIV, 8, 1, 5, 0, 0], out(6, 8), [DIV, 8, 5, 1, 0, 0], out(7, 8),
                [SUB, 8, 1, 6, 0, 0], out(8, 8), [SUB, 8, 1, 7, 0, 0], out(9, 8), [SUB, 8, 6, 1, 0, 0], out(10, 8), [ADD, 8, 1, 7, 0, 0], out(11, 8)])),
            ("sines and cosines of a value and of its negation", with(&[
                [SIN, 4, 1, 0, 0, 0], [NEG, 5, 1, 0, 0, 0], [SIN, 6, 5, 0, 0, 0], out(0, 4), out(1, 6),
                [COS, 7, 2, 0, 0, 0], [NEG, 8, 2, 0, 0, 0], [COS, 9, 8, 0, 0, 0], out(2, 7), out(3, 9)])),
            ("a sine and a cosine of one value", with(&[[SIN, 4, 1, 0, 0, 0], [COS, 5, 1, 0, 0, 0], out(0, 4), out(1, 5), [COS, 6, 2, 0, 0, 0], [SIN, 7, 2, 0, 0, 0], out(2, 6), out(3, 7)])),
            ("a sine, and the cosine of the negation", with(&[[SIN, 4, 1, 0, 0, 0], [NEG, 5, 1, 0, 0, 0], [COS, 6, 5, 0, 0, 0], out(0, 4), out(1, 6)])),
            ("a cosine, and the sine of the negation", with(&[[COS, 4, 1, 0, 0, 0], [NEG, 5, 1, 0, 0, 0], [SIN, 6, 5, 0, 0, 0], out(0, 4), out(1, 6)])),
            ("the exponential of zero times a value", with(&[[CONST, 4, ZERO, 0, 0, 0], [MUL, 5, 4, 1, 0, 0], [EXP, 6, 5, 0, 0, 0], out(0, 6), [MUL, 7, 2, 4, 0, 0], [EXP, 8, 7, 0, 0, 0], out(1, 8),
                                                         [CONST, 9, MINUS_ZERO, 0, 0, 0], [MUL, 10, 9, 3, 0, 0], [EXP, 11, 10, 0, 0, 0], out(2, 11)])),
            ("a sum in the first arm of an IF, and again after it", with(&[[IF, 3, 0, 0, 0, 0], [ADD, 4, 1, 2, 0, 0], out(0, 4), [END, 0, 0, 0, 0, 0], [ADD, 5, 1, 2, 0, 0], out(1, 5)])),
            ("a product in the else arm, and again after it", with(&[[IF, 3, 0, 0, 0, 0], out(0, 1), [ELSE, 0, 0, 0, 0, 0], [MUL, 4, 1, 2, 0, 0], out(0, 4), [END, 0, 0, 0, 0, 0], [MUL, 5, 1, 2, 0, 0], out(1, 5)])),
            ("a sum in both arms, and again after them", with(&[[IF, 3, 0, 0, 0, 0], [ADD, 4, 1, 2, 0, 0], [ELSE, 0, 0, 0, 0, 0], [ADD, 4, 1, 2, 0, 0], [END, 0, 0, 0, 0, 0], [ADD, 5, 1, 2, 0, 0], out(0, 4), out(1, 5)])),
            // (joined into one call inside the arm, whose second result is in a register of the optimizer's own:
            // nothing after the arm may be read from it, whether the arm ran or not)
            ("a sine and a cosine in an arm, and again after it", with(&[[IF, 3, 0, 0, 0, 0], [SIN, 4, 1, 0, 0, 0], [COS, 5, 1, 0, 0, 0], out(0, 4), out(1, 5), [END, 0, 0, 0, 0, 0],
                                                                         [COS, 6, 1, 0, 0, 0], out(2, 6), [SIN, 7, 1, 0, 0, 0], out(3, 7)])),
            ("a cosine and a sine in the else arm, and again after it", with(&[[IF, 3, 0, 0, 0, 0], out(0, 2), [ELSE, 0, 0, 0, 0, 0], [COS, 4, 2, 0, 0, 0], [SIN, 5, 2, 0, 0, 0], out(0, 4), out(1, 5), [END, 0, 0, 0, 0, 0],
                                                                               [SIN, 6, 2, 0, 0, 0], out(2, 6), [COS, 7, 2, 0, 0, 0], out(3, 7)])),
            ("a bool assigned again in an arm", with(&[[LT, 0, 1, 2, 0, 0], [IF, 3, 0, 0, 0, 0], [LT, 0, 2, 1, 0, 0], [END, 0, 0, 0, 0, 0], [LT, 4, 1, 2, 0, 0], [B2F, 4, 4, 0, 0, 0], out(0, 4), [B2F, 5, 0, 0, 0, 0], out(1, 5)])),
            ("a register assigned again in an arm", with(&[[ADD, 4, 1, 2, 0, 0], [IF, 3, 0, 0, 0, 0], [MOV, 4, 3, 0, 0, 0], [END, 0, 0, 0, 0, 0], [ADD, 5, 1, 2, 0, 0], out(0, 5), out(1, 4)])),
            ("a slot stored in an arm", with(&[[LOAD, 4, 0, 5, 0, 0], [IF, 3, 0, 0, 0, 0], [STORE, 0, 5, 1, 0, 0], [END, 0, 0, 0, 0, 0], [LOAD, 5, 0, 5, 0, 0], out(0, 5), out(1, 4)])),
            ("a sum in a block that is left early", with(&[[BLOCK, 0, 0, 0, 0, 0], [BRIF, 0, 3, 0, 0, 0], [ADD, 4, 1, 2, 0, 0], out(0, 4), [END, 0, 0, 0, 0, 0], [ADD, 5, 1, 2, 0, 0], out(1, 5)])),
            ("a sum in a block that is not left", with(&[[BLOCK, 0, 0, 0, 0, 0], [ADD, 4, 1, 2, 0, 0], out(0, 4), [END, 0, 0, 0, 0, 0], [ADD, 5, 1, 2, 0, 0], out(1, 5)])),
            ("a register that held a sum and holds something else", with(&[[ADD, 4, 1, 2, 0, 0], out(0, 4), [MOV, 4, 3, 0, 0, 0], [ADD, 5, 1, 2, 0, 0], out(1, 5), out(2, 4)])),
            ("a slot read twice with its register assigned between", with(&[[LOAD, 4, 0, 5, 0, 0], out(0, 4), [NEG, 4, 4, 0, 0, 0], [LOAD, 5, 0, 5, 0, 0], out(1, 5), out(2, 4)])),
            ("a store under a condition computed for it", with(&[[LT, 0, 1, 2, 0, 0], [IF, 0, 0, 0, 0, 0], out(0, 1), [END, 0, 0, 0, 0, 0]])),
            ("a return under a condition", with(&[out(0, 1), [IF, 3, 0, 0, 0, 0], [RET, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0], out(0, 2)])),
            ("code after a branch", with(&[[BLOCK, 0, 0, 0, 0, 0], out(0, 1), [BR, 0, 0, 0, 0, 0], out(0, 2), [END, 0, 0, 0, 0, 0], [ADD, 4, 1, 2, 0, 0], out(1, 4)])),
        ];
        // a long conditional with a store in it: what it wrote is unknown after it (there is no
        // length at which the pass gives up any more; the case stays for the length it had)
        let mut long = vec![[LOAD, 4, 0, 5, 0, 0], [CONST, 6, ONE, 0, 0, 0], [IF, 3, 0, 0, 0, 0], [STORE, 0, 5, 1, 0, 0], [MOV, 7, 2, 0, 0, 0]];
        long.extend(std::iter::repeat([ADD, 8, 8, 6, 0, 0]).take(4097));
        long.extend([[END, 0, 0, 0, 0, 0], [LOAD, 5, 0, 5, 0, 0], out(0, 5), out(1, 4), [MOV, 9, 2, 0, 0, 0], out(2, 7), out(3, 8), out(4, 9)]);
        cases.push(("a store inside a conditional too long to be numbered", with(&long)));
        cases
    }

    fn model(cases: &[(&'static str, Vec<[i64; 6]>)]) -> Model {
        let text = |name: &str, code: &[[i64; 6]]| format!(
            r#"{{"name": "{name}", "params": "f", "nf": 12, "nb": 5, "ret": ["f", 4], "code": [{}]}}"#, code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(","));
        let functions: Vec<String> = std::iter::once(text("nothing", &[])).chain(cases.iter().map(|case| text(case.0, &case.1))).collect();
        let records: Vec<String> = (0..cases.len()).map(|k| format!(r#"{{"name": "r{k}", "columns": [], "width": {WIDTH_OUT}, "fid": {}}}"#, k + 1)).collect();
        let json = format!(
            r#"{{"n_state": 1, "n_slot": 8, "pool": [{}], "functions": [{}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [], "stop_on_trip": false}},
                "records": [{}], "slot_names": []}}"#,
            POOL.iter().map(|c| format!("\"{c}\"")).collect::<Vec<_>>().join(","), functions.join(","), records.join(","));
        Model::parse(&json).expect("the test model")
    }

    #[test]
    fn the_optimizer_changes_no_result() {
        let cases = cases();
        let plain = model(&cases);
        let mut optimized = model(&cases);
        let stats = optimize(&mut optimized);
        // it did what the cases are there for: reads forwarded, values reused, sines and cosines joined, exponentials of zero replaced
        let total = |pick: fn(&Stats) -> usize| stats.iter().map(pick).sum::<usize>();
        assert!(total(|s| s.loads) >= 2 && total(|s| s.reused) >= 8 && total(|s| s.joined) >= 4 && total(|s| s.folded) >= 3,
                "forwarded {}, reused {}, joined {}, folded {}", total(|s| s.loads), total(|s| s.reused), total(|s| s.joined), total(|s| s.folded));
        let same = |x: f64, y: f64| x.to_bits() == y.to_bits() || (x.is_nan() && y.is_nan());
        let (mut before, mut after) = (Interp::new(&plain), Interp::new(&optimized));
        let mut calls = 0;
        for (k, (name, _)) in cases.iter().enumerate() {
            for &a in &VALUES { for &b in &VALUES { for c in [0.0, 1.0, f64::NAN, -2.5] { for (count, index) in [(0.0, 0.0), (1.0, 1.0), (3.0, 2.0)] {
                let run = |interp: &mut Interp, model: &Model| -> Vec<f64> {
                    let (mut slots, mut y, mut out) = (vec![a, b, c, count, index, 10.0, 11.0, 12.0], vec![0.25], vec![-7.0; WIDTH_OUT]);
                    let result = interp.call(model, k + 1, 0.375, &mut slots, &mut y, &mut out);
                    slots.into_iter().chain(y).chain(out).chain([result]).collect()
                };
                // (the passes take instructions out, or put two where one was: a call that runs more
                // than twice what it ran before them does not end)
                let ran = before.ran;
                let was = run(&mut before, &plain);
                after.fuel = Some(2 * (before.ran - ran) + 2);
                let is = run(&mut after, &optimized);
                for place in 0..was.len() {
                    assert!(same(was[place], is[place]), "{name} of {a:?}, {b:?}, {c:?}, count {count}, index {index}: place {place} was {:?}, optimized {:?}", was[place], is[place]);
                }
                calls += 1;
            } } } }
        }
        assert!(calls > 50_000);
    }

    /// The constants the passes put into code are the kernel's own, after the model's, whenever the
    /// passes run: a model that has a one of its own gets another, so that no code a pass makes
    /// names a number of the model that the model's own code did not.
    #[test]
    fn the_passes_have_constants_of_their_own() {
        for late in [false, true] {
            let mut model = model(&[("one", vec![[CONST, 0, ONE, 0, 0, 0], [STORE, 2, 0, 0, 0, 0]])]);
            let given = model.pool.len();
            assert!(model.given == given && model.pool.iter().any(|v| *v == 1.0));
            if late { prepare_late(&mut model, true); } else { prepare(&mut model, true); }
            let own = &model.pool[given..];
            assert!(own.iter().any(|v| v.to_bits() == 1.0f64.to_bits()) && own.iter().any(|v| v.is_nan()), "{own:?}");
        }
    }

    /// The merged next-event function gives every unit's time, in unit order, as the units' own functions do.
    #[test]
    fn one_function_for_every_units_next_event() {
        let unit = |k: usize| format!(r#"{{"name": "next{k}", "params": "", "nf": 3, "nb": 1, "ret": ["f", 2], "code": [{LOAD},1,0,{k},0,0, {CONST},0,{k},0,0,0, {ADD},2,1,0,0,0]}}"#);
        let json = format!(
            r#"{{"n_state": 1, "n_slot": 3, "pool": ["0.5", "1.5", "2.5"], "functions": [
                {{"name": "nothing", "params": "f", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}}, {}, {}, {}],
                "entry": {{"init": 0, "evaluate": 0, "sync": 0, "reconcile": -1, "actions": [],
                           "units": [{{"name": "a", "next": 1, "protect": 0, "sense": 0, "actuate": 0}}, {{"name": "b", "next": 2, "protect": 0, "sense": 0, "actuate": 0}}, {{"name": "c", "next": 3, "protect": 0, "sense": 0, "actuate": 0}}]}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.25, "time_eps": 0.0, "action_times": [], "stop_on_trip": false}},
                "records": [], "slot_names": []}}"#, unit(0), unit(1), unit(2));
        let mut model = Model::parse(&json).expect("the test model");
        let all = merge_next(&mut model).expect("a merged function");
        model.entry.next_all = Some(all);
        Model::load(&model.save()).map(|_| ()).expect("the merged function is in order");
        let mut interp = Interp::new(&model);
        let (mut slots, mut y, mut out) = (vec![10.0, 200.0, 3000.0], vec![0.0], vec![0.0; 3]);
        interp.call(&model, all, 0.0, &mut slots, &mut y, &mut out);
        let own: Vec<f64> = (1..=3).map(|fid| interp.call(&model, fid, 0.0, &mut slots, &mut y, &mut [])).collect();
        assert_eq!(out, own);
        assert_eq!(out, [10.5, 201.5, 3002.5]);
    }
}
