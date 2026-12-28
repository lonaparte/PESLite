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
    pub hoisted: usize,
    /// exponentials of an exact zero replaced by a test
    pub folded: usize,
}

fn operands(i: &Ins) -> [i32; 5] { [i.a, i.b, i.c, i.d, i.e] }

fn pure(op: i64) -> bool {
    !matches!(op, LOAD | STORE | LOADX | STOREX | IF | ELSE | END | BLOCK | LOOP | BR | BRIF | RET | TRAP | NOP | MOV | BMOV | SINCOS)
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

/// One change to the memory numbering, with what it replaced.
enum Undo {
    Slot(i32, i32, Option<u32>),
    Space(i32, Vec<u32>),
}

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

#[derive(Default)]
struct Scope {
    is_loop: bool,
    is_if: bool,
    branched: bool,
    keys: Vec<Key>,
    f: Vec<(usize, u32)>,
    b: Vec<(usize, u32)>,
    // what the scope changed in the memory numbering, in the order it happened
    memory: Vec<Undo>,
    other: Option<Box<Scope>>, // what the first branch of an IF assigned
    trig: Vec<u32>,
}

struct Numbering {
    f: Vec<u32>,
    b: Vec<u32>,
    /// per value number (an f64 and a bool register never hold the same one)
    known: Vec<Known>,
    table: Map<Key, u32>,
    /// per space and element, as far as any was named: the value it holds, NONE when that is not known
    /// (a table and no map: the functions come from a checked model, so an element is within its space)
    memory: [Vec<u32>; 3],
    scopes: Vec<Scope>,
    trig: Map<u32, (usize, bool)>, // argument value -> (instruction, is sine) of a lone SIN or COS
}

impl Numbering {
    fn fresh(&mut self) -> u32 {
        self.known.push(Known::NOTHING);
        self.known.len() as u32 - 1
    }
    fn set_f(&mut self, register: usize, value: u32) {
        let old = self.f[register];
        if let Some(scope) = self.scopes.last_mut() { scope.f.push((register, old)); }
        self.f[register] = value;
        if self.held_f(value).is_none() { self.known[value as usize].holder = register as u32; }
    }
    fn set_b(&mut self, register: usize, value: u32) {
        let old = self.b[register];
        if let Some(scope) = self.scopes.last_mut() { scope.b.push((register, old)); }
        self.b[register] = value;
        if self.held_b(value).is_none() { self.known[value as usize].holder = register as u32; }
    }
    fn held_f(&self, value: u32) -> Option<usize> { Some(self.known[value as usize].holder as usize).filter(|&h| self.f.get(h) == Some(&value)) }
    fn held_b(&self, value: u32) -> Option<usize> { Some(self.known[value as usize].holder as usize).filter(|&h| self.b.get(h) == Some(&value)) }
    fn constant(&self, value: u32) -> Option<f64> { self.known[value as usize].constant }
    fn neg(&self, value: u32) -> Option<u32> { Some(self.known[value as usize].neg).filter(|&v| v != NONE) }
    fn memory(&self, space: i32, index: i32) -> Option<u32> {
        self.memory[space as usize].get(index as usize).copied().filter(|&v| v != NONE)
    }
    fn put_memory(&mut self, space: i32, index: i32, value: Option<u32>) {
        let (elements, index) = (&mut self.memory[space as usize], index as usize);
        if index >= elements.len() && value.is_some() { elements.resize(index + 1, NONE); }
        if index < elements.len() { elements[index] = value.unwrap_or(NONE); }
    }
    fn set_memory(&mut self, space: i32, index: i32, value: Option<u32>) {
        let old = self.memory(space, index);
        if let Some(scope) = self.scopes.last_mut() { scope.memory.push(Undo::Slot(space, index, old)); }
        self.put_memory(space, index, value);
    }
    fn clear_memory(&mut self, space: i32) {
        let old = std::mem::take(&mut self.memory[space as usize]);
        if let Some(scope) = self.scopes.last_mut() { scope.memory.push(Undo::Space(space, old)); }
    }
    /// Undo what the current scope did to the numbering, returning what it assigned.
    fn rewind(&mut self) -> Scope {
        let scope = self.scopes.last_mut().unwrap();
        let mut done = Scope { is_loop: scope.is_loop, is_if: scope.is_if, branched: scope.branched, ..Default::default() };
        done.f = std::mem::take(&mut scope.f);
        done.b = std::mem::take(&mut scope.b);
        done.memory = std::mem::take(&mut scope.memory);
        for key in std::mem::take(&mut scope.keys) { self.table.remove(&key); }
        for argument in std::mem::take(&mut scope.trig) { self.trig.remove(&argument); }
        for &(register, old) in done.f.iter().rev() { self.f[register] = old; }
        for &(register, old) in done.b.iter().rev() { self.b[register] = old; }
        // strictly in reverse order: a cleared space is restored to what it held when it was cleared
        for undo in done.memory.iter().rev() {
            match undo {
                Undo::Slot(space, index, old) => self.put_memory(*space, *index, *old),
                Undo::Space(space, old) => { self.memory[*space as usize] = old.clone(); }
            }
        }
        done
    }
    /// After a join of control flow: everything either path assigned has an unknown value.
    fn merge(&mut self, parts: &[&Scope]) {
        for part in parts {
            for &(register, _) in &part.f { let v = self.fresh(); self.set_f(register, v); }
            for &(register, _) in &part.b { let v = self.fresh(); self.set_b(register, v); }
            for undo in &part.memory {
                match undo {
                    Undo::Slot(space, index, _) => self.set_memory(*space, *index, None),
                    Undo::Space(space, _) => self.clear_memory(*space),
                }
            }
        }
    }
}

/// Registers assigned and memory written anywhere inside the construct opening at `start`.
fn writes(code: &[Ins], start: usize) -> (Vec<usize>, Vec<usize>, Vec<(i32, i32)>, Vec<i32>) {
    let (mut f, mut b, mut memory, mut spaces) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let mut depth = 0;
    for i in &code[start..] {
        let op = i.op as i64;
        if matches!(op, IF | BLOCK | LOOP) { depth += 1; }
        if op == END { depth -= 1; if depth == 0 { break; } }
        let values = operands(i);
        for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
            if role == b'F' { f.push(values[k] as usize); }
            if role == b'B' { b.push(values[k] as usize); }
        }
        if op == STORE { memory.push((i.a, i.b)); }
        if op == STOREX { spaces.push(i.a); }
    }
    (f, b, memory, spaces)
}

fn number(function: &mut Function, mut pool: Option<&mut Vec<f64>>, stats: &mut Stats) {
    // each register starts with a value of its own, f64 registers first; value 0 and the one after those are nobody's
    let mut n = Numbering {
        f: (0..function.nf).map(|k| k as u32 + 1).collect(), b: (0..function.nb).map(|k| (function.nf + k) as u32 + 1).collect(),
        known: vec![Known::NOTHING; function.nf + function.nb + 2], table: Map::default(), memory: [Vec::new(), Vec::new(), Vec::new()],
        scopes: Vec::new(), trig: Map::default(),
    };
    let mut inserted: Vec<(usize, Vec<Ins>)> = Vec::new(); // instructions to put before an index, afterwards
    let plain = |op: i64, a: i32, b: i32, c: i32, d: i32| Ins { op: op as u8, a, b, c, d, e: 0, target: 0 };
    let mut code = std::mem::take(&mut function.code);
    let copies = std::env::var("PESK_NO_COPY").is_err(); // asked once: the environment is slow to search
    let mut dead = 0usize; // nesting depth of code after an unconditional branch
    let mut index = 0;
    while index < code.len() {
        let mut i = code[index];
        let mut op = i.op as i64;
        if dead == 0 && copies {
            // read each operand from the first register still holding its value: copies then drop out
            let roles = ROLES[i.op as usize].as_bytes();
            let mut values = operands(&i);
            let mut changed = false;
            for k in 0..roles.len() {
                let r = values[k] as usize;
                let holder = match roles[k] { b'f' => n.held_f(n.f[r]), b'b' => n.held_b(n.b[r]), _ => None };
                if let Some(h) = holder { if h != r { values[k] = h as i32; changed = true; } }
            }
            if changed {
                i = Ins { op: i.op, a: values[0], b: values[1], c: values[2], d: values[3], e: values[4], target: i.target };
                code[index] = i;
            }
            // multiplying or dividing by one or minus one, subtracting zero: exact copies and negations
            if matches!(op, MUL | DIV | SUB) {
                let (x, y) = (n.constant(n.f[i.b as usize]), n.constant(n.f[i.c as usize]));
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
        // a construct too large to be worth numbering (a topology change spelled out for every
        // combination): everything it writes becomes unknown, and it is left as it is
        if op == IF && dead == 0 {
            let mut end = index;
            let mut depth = 0;
            while end < code.len() {
                let o = code[end].op as i64;
                if matches!(o, IF | BLOCK | LOOP) { depth += 1; }
                if o == END { depth -= 1; if depth == 0 { break; } }
                if end - index > OPAQUE { break; }
                end += 1;
            }
            if end - index > OPAQUE {
                // find the real end, then forget what the construct may have changed
                let mut end = index;
                let mut depth = 0;
                loop {
                    let o = code[end].op as i64;
                    if matches!(o, IF | BLOCK | LOOP) { depth += 1; }
                    if o == END { depth -= 1; if depth == 0 { break; } }
                    if matches!(o, BR | BRIF | RET) {
                        // a branch that leaves the construct reaches an enclosing scope: note it there
                        let levels = if o == RET { usize::MAX } else { code[end].a as usize };
                        let count = n.scopes.len();
                        if levels == usize::MAX {
                            if count > 0 { n.scopes[0].branched = true; }
                        } else if levels >= depth as usize && levels - (depth as usize) < count {
                            n.scopes[count - 1 - (levels - depth as usize)].branched = true;
                        }
                    }
                    end += 1;
                }
                let (f, b, memory, spaces) = writes(&code, index);
                for register in f { let v = n.fresh(); n.set_f(register, v); }
                for register in b { let v = n.fresh(); n.set_b(register, v); }
                for (space, slot) in memory { n.set_memory(space, slot, None); }
                for space in spaces { n.clear_memory(space); }
                index = end + 1;
                continue;
            }
        }
        match op {
            IF | BLOCK | LOOP => {
                if op == LOOP {
                    let (f, b, memory, spaces) = writes(&code, index);
                    for register in f { let v = n.fresh(); n.set_f(register, v); }
                    for register in b { let v = n.fresh(); n.set_b(register, v); }
                    for (space, slot) in memory { n.set_memory(space, slot, None); }
                    for space in spaces { n.clear_memory(space); }
                }
                n.scopes.push(Scope { is_loop: op == LOOP, is_if: op == IF, ..Default::default() });
            }
            ELSE => {
                let first = n.rewind();
                n.scopes.last_mut().unwrap().other = Some(Box::new(first));
            }
            END => {
                let branched = n.scopes.last().unwrap().branched;
                let is_if = n.scopes.last().unwrap().is_if;
                let is_loop = n.scopes.last().unwrap().is_loop;
                if branched || is_if || is_loop {
                    let last = n.rewind();
                    let other = n.scopes.last_mut().unwrap().other.take();
                    n.scopes.pop();
                    match &other { Some(first) => n.merge(&[first, &last]), None => n.merge(&[&last]) }
                } else {
                    // a block nothing branches out of: what it computed stays known
                    let scope = n.scopes.pop().unwrap();
                    if let Some(parent) = n.scopes.last_mut() {
                        parent.keys.extend(scope.keys);
                        parent.f.extend(scope.f);
                        parent.b.extend(scope.b);
                        parent.memory.extend(scope.memory);
                        parent.trig.extend(scope.trig);
                    }
                }
            }
            BR | BRIF | RET => {
                let depth = if op == RET { n.scopes.len().saturating_sub(1) } else { i.a as usize };
                let count = n.scopes.len();
                if depth < count { n.scopes[count - 1 - depth].branched = true; }
                if op != BRIF { dead = 1; }
            }
            MOV => { let v = n.f[i.b as usize]; n.set_f(i.a as usize, v); }
            BMOV => { let v = n.b[i.b as usize]; n.set_b(i.a as usize, v); }
            LOAD => {
                match n.memory(i.b, i.c) {
                    Some(value) => {
                        if let Some(holder) = n.held_f(value) {
                            code[index] = Ins { op: MOV as u8, a: i.a, b: holder as i32, c: 0, d: 0, e: 0, target: 0 };
                            stats.loads += 1;
                        }
                        n.set_f(i.a as usize, value);
                    }
                    None => {
                        let value = n.fresh();
                        n.set_memory(i.b, i.c, Some(value));
                        n.set_f(i.a as usize, value);
                    }
                }
            }
            STORE => { let v = n.f[i.c as usize]; n.set_memory(i.a, i.b, Some(v)); }
            STOREX => n.clear_memory(i.a),
            LOADX => { let v = n.fresh(); n.set_f(i.a as usize, v); }
            SINCOS => {
                let (s, c) = (n.fresh(), n.fresh());
                n.set_f(i.a as usize, s);
                n.set_f(i.b as usize, c);
            }
            TRAP | NOP => {}
            _ if pure(op) => {
                let roles = ROLES[i.op as usize].as_bytes();
                let values = operands(&i);
                let mut key: Key = (i.op, [0; 4]);
                for k in 1..roles.len() {
                    key.1[k - 1] = match roles[k] { b'f' => n.f[values[k] as usize], b'b' => n.b[values[k] as usize], _ => values[k] as u32 };
                }
                if matches!(op, ADD | MUL | AND | OR | BEQ | BNE | EQ | NE) && key.1[0] > key.1[1] { key.1.swap(0, 1); }
                let boolean = roles[0] == b'B';
                // exp of (zero times x) is one when x is finite and not a number otherwise: no call needed
                if op == EXP {
                    if let (Some(x), Some(pool)) = (Some(n.known[key.1[0] as usize].zero_times).filter(|&x| x != NONE), pool.as_deref_mut()) {
                        if let Some(source) = n.held_f(x) {
                            let mut constant = |value: f64| match pool.iter().position(|v| v.to_bits() == value.to_bits()) {
                                Some(at) => at,
                                None => { pool.push(value); pool.len() - 1 }
                            };
                            let (one, nan) = (constant(1.0), constant(f64::NAN));
                            let (r_one, r_nan, r_test) = (function.nf as i32, function.nf as i32 + 1, function.nb as i32);
                            function.nf += 2;
                            function.nb += 1;
                            n.f.push(0); n.f.push(0); n.b.push(0);
                            for r in [r_one, r_nan] { let v = n.fresh(); n.f[r as usize] = v; }
                            let v = n.fresh(); n.b[r_test as usize] = v;
                            inserted.push((index, vec![plain(CONST, r_one, one as i32, 0, 0), plain(CONST, r_nan, nan as i32, 0, 0),
                                                       plain(ISFINITE, r_test, source as i32, 0, 0)]));
                            code[index] = plain(SELECT, i.a, r_test, r_one, r_nan);
                            let value = n.fresh();
                            n.set_f(i.a as usize, value);
                            stats.folded += 1;
                            index += 1;
                            continue;
                        }
                    }
                }
                // a sine or cosine of the exact negation of a value whose sine or cosine is at hand
                if op == SIN || op == COS {
                    if let Some(mirror) = n.neg(key.1[0]) {
                        if let Some(holder) = n.table.get(&(i.op, [mirror, 0, 0, 0])).copied().and_then(|v| n.held_f(v)) {
                            code[index] = plain(if op == SIN { NEG } else { MOV }, i.a, holder as i32, 0, 0);
                            let value = if op == SIN { n.fresh() } else { n.f[holder] };
                            n.set_f(i.a as usize, value);
                            stats.reused += 1;
                            index += 1;
                            continue;
                        }
                    }
                }
                let known = n.table.get(&key).copied();
                let holder = known.and_then(|v| if boolean { n.held_b(v) } else { n.held_f(v) });
                if let (Some(value), Some(holder)) = (known, holder) {
                    code[index] = Ins { op: if boolean { BMOV } else { MOV } as u8, a: i.a, b: holder as i32, c: 0, d: 0, e: 0, target: 0 };
                    stats.reused += 1;
                    if boolean { n.set_b(i.a as usize, value); } else { n.set_f(i.a as usize, value); }
                } else {
                    // a sine and a cosine of one value, the first still in an enclosing scope: one call for both
                    let mut joined = false;
                    if op == SIN || op == COS {
                        let own = key.1[0];
                        // the earlier lone sine or cosine may be of this argument or of its exact negation
                        let mirror = n.neg(own).filter(|m| n.trig.get(&own).is_none() && n.trig.contains_key(m));
                        let (mirrored, argument) = (mirror.is_some(), mirror.unwrap_or(own));
                        if let Some(&(earlier, was_sine)) = n.trig.get(&argument) {
                            if was_sine != (op == SIN) {
                                let extra = function.nf as i32;
                                function.nf += 1;
                                n.f.push(0);
                                let first = code[earlier];
                                code[earlier] = if was_sine {
                                    Ins { op: SINCOS as u8, a: first.a, b: extra, c: first.b, d: 0, e: 0, target: 0 }
                                } else {
                                    Ins { op: SINCOS as u8, a: extra, b: first.a, c: first.b, d: 0, e: 0, target: 0 }
                                };
                                // sin(-x) is -sin(x) and cos(-x) is cos(x), exactly
                                let flip = mirrored && op == SIN;
                                code[index] = Ins { op: if flip { NEG } else { MOV } as u8, a: i.a, b: extra, c: 0, d: 0, e: 0, target: 0 };
                                let value = n.fresh();
                                n.f[extra as usize] = value;
                                n.known[value as usize].holder = extra as u32;
                                let value = if flip { n.fresh() } else { value };
                                n.set_f(i.a as usize, value);
                                n.table.insert(key, value);
                                if let Some(scope) = n.scopes.last_mut() { scope.keys.push(key); }
                                n.trig.remove(&argument);
                                stats.joined += 1;
                                joined = true;
                            }
                        } else {
                            n.trig.insert(own, (index, op == SIN));
                            if let Some(scope) = n.scopes.last_mut() { scope.trig.push(own); }
                        }
                    }
                    if !joined {
                        let value = match known { Some(v) => v, None => n.fresh() };
                        n.table.insert(key, value);
                        if let Some(scope) = n.scopes.last_mut() { scope.keys.push(key); }
                        if boolean { n.set_b(i.a as usize, value); } else { n.set_f(i.a as usize, value); }
                        // what is known about the new value
                        if op == CONST { if let Some(pool) = pool.as_deref() { n.known[value as usize].constant = Some(pool[i.b as usize]); } }
                        if op == NEG {
                            let source = key.1[0];
                            if n.neg(value).is_none() { n.known[value as usize].neg = source; }
                            if n.neg(source).is_none() { n.known[source as usize].neg = value; }
                        }
                        if op == MUL {
                            let zero = |v: u32| n.constant(v) == Some(0.0);
                            let (x, y) = (n.f[i.b as usize], n.f[i.c as usize]);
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

/// A branch to the end of the block it is the last instruction of does nothing.
fn trailing_branches(function: &mut Function) {
    if function.code.len() > LARGEST_SLICED { return; }
    for index in 0..function.code.len().saturating_sub(1) {
        let i = function.code[index];
        if i.op as i64 == BR && i.a == 0 && function.code[index + 1].op as i64 == END {
            // only when the innermost construct is not a loop: find its opening
            let mut depth = 0;
            let mut k = index;
            let mut is_loop = false;
            while k > 0 {
                k -= 1;
                let op = function.code[k].op as i64;
                if op == END { depth += 1; }
                if matches!(op, IF | BLOCK | LOOP) { if depth == 0 { is_loop = op == LOOP; break; } depth -= 1; }
            }
            if !is_loop { function.code[index].op = NOP as u8; }
        }
    }
    function.code.retain(|i| i.op as i64 != NOP);
}

pub fn optimize_function(function: &mut Function) -> Stats { optimize_with(function, None) }

/// As `optimize_function`, with the model's constants: more can be simplified when their values are known.
pub fn optimize_with(function: &mut Function, pool: Option<&mut Vec<f64>>) -> Stats {
    let mut stats = Stats { before: function.code.len(), ..Default::default() };
    // these passes read and write scalar instructions only: a paired function is left alone
    if function.nv > 0 || function.code.iter().any(|i| i.op as i64 >= VLOAD) {
        stats.after = function.code.len();
        return stats;
    }
    let off = |name: &str| std::env::var(name).is_ok();
    if !off("PESK_NO_TRAIL") { trailing_branches(function); }
    link(&function.name, &mut function.code).expect("link");
    if !off("PESK_NO_NUMBER") { number(function, pool, &mut stats); }
    function.code.retain(|i| i.op as i64 != NOP);
    link(&function.name, &mut function.code).expect("link");
    if function.code.len() > LARGEST_SLICED {
        stats.after = function.code.len();
        return stats;
    }
    if !off("PESK_NO_SLICE") { slice(function); }
    link(&function.name, &mut function.code).expect("link");
    if std::env::var("PESK_HOIST").is_ok() {   // measured: no gain, so off unless asked for
        stats.hoisted = hoist_calls(function);
        link(&function.name, &mut function.code).expect("link");
    }
    stats.after = function.code.len();
    stats
}

/// A construct with more instructions than this inside a function is left unoptimized.
pub const OPAQUE: usize = 6_000;
/// Functions larger than this get only the numbering pass: the other passes scan the whole function repeatedly.
pub const LARGEST_SLICED: usize = 60_000;

pub fn optimize(model: &mut Model) -> Vec<Stats> {
    let Model { functions, pool, entry, .. } = model;
    let known = pool.len();
    // The functions are optimized independently, on several threads, each thread with constants
    // of its own. The only constants a function adds are those for an exponential of zero (see
    // `number`), the same ones in the same places whichever function adds them first: they are
    // added to the model's once.
    let done = crate::par::map(functions.iter_mut().enumerate(), || pool.clone(), |pool, (index, function)| {
        // set-up and topology-change functions are cold: when large, little of them ever runs
        // (and only that is compiled, see `tier`), which is not worth the passes over all of them
        let cold = index == entry.init || index as i64 == entry.reconcile || entry.actions.contains(&index);
        if function.code.len() > LARGEST_SLICED || (cold && function.code.len() > COLD_LARGEST) {
            return (Stats { before: function.code.len(), after: function.code.len(), ..Default::default() }, Vec::new());
        }
        (optimize_with(function, Some(pool)), pool[known..].to_vec())
    });
    let (stats, added): (Vec<Stats>, Vec<Vec<f64>>) = done.into_iter().unzip();
    pool.extend(added.into_iter().find(|added| !added.is_empty()).unwrap_or_default());
    stats
}

/// A cold function with more instructions than this is left as it is.
pub const COLD_LARGEST: usize = 8_000;

// --- splitting the derivative function into a time-only part and the rest -----------------------

struct Taint {
    f: Vec<bool>,
    b: Vec<bool>,
}

/// Per instruction: is it executed under a condition that depends on the state.
fn control(code: &[Ins], taint: &Taint) -> Vec<bool> {
    let mut out = vec![false; code.len()];
    let mut stack: Vec<bool> = vec![false]; // the function level, then one entry per open construct
    for (index, i) in code.iter().enumerate() {
        let op = i.op as i64;
        let current = *stack.last().unwrap();
        match op {
            IF => { out[index] = current; stack.push(current || taint.b[i.a as usize]); }
            BLOCK => { out[index] = current; stack.push(current); }
            LOOP => { out[index] = current; stack.push(true); }
            ELSE => { out[index] = stack[stack.len() - 2]; }
            END => { stack.pop(); out[index] = *stack.last().unwrap(); }
            BR | BRIF | RET => {
                let dirty = current || (op == BRIF && taint.b[i.b as usize]);
                out[index] = dirty;
                if dirty {
                    let depth = if op == RET { stack.len() - 1 } else { (i.a as usize + 1).min(stack.len() - 1) };
                    let count = stack.len();
                    for k in 0..depth { stack[count - 1 - k] = true; }
                    if op == RET { stack[0] = true; }
                }
            }
            _ => out[index] = current,
        }
    }
    out
}

fn movable(op: i64) -> bool { pure(op) || matches!(op, MOV | BMOV | LOAD | SINCOS) }

/// Split `evaluate` into a function of time and slots only, and the rest. The first part's results
/// travel through extra slots, so it need run only when the time or the slots change.
pub fn split_evaluate(model: &mut Model) -> Option<crate::model::Stage> {
    // first what depends on slots alone (it changes only at events), then what depends on time alone
    let evaluate = model.entry.evaluate;
    let by_slots = split(model, evaluate, false, "evaluate.slots", "evaluate.rest");
    let remaining = by_slots.map(|(_, rest)| rest).unwrap_or(evaluate);
    let by_time = if std::env::var("PESK_SPLIT_SLOTS_ONLY").is_ok() { None } else { split(model, remaining, true, "evaluate.time", "evaluate.state") };
    if by_slots.is_none() && by_time.is_none() { return None; }
    Some(crate::model::Stage {
        slots: by_slots.map(|(first, _)| first),
        time: by_time.map(|(first, _)| first),
        state: by_time.map(|(_, rest)| rest).unwrap_or(remaining),
    })
}

/// Split function `fid` in two: a first part free of the state (and, unless `by_time`, of the time)
/// whose results travel through extra slots, and the rest.
fn split(model: &mut Model, fid: usize, by_time: bool, first_name: &str, rest_name: &str) -> Option<(usize, usize)> {
    let original = &model.functions[fid];
    let code = original.code.clone();
    if original.params.len() != 1 || code.iter().any(|i| i.op as i64 == RET) { return None; }
    let mut stored = std::collections::HashSet::new();
    let mut every_slot = false;
    for i in &code {
        if i.op as i64 == STORE && i.a == 0 { stored.insert(i.b); }
        if i.op as i64 == STOREX && i.a == 0 { every_slot = true; }
        for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
            if role == b'F' && operands(i)[k] == 0 { return None; } // the time parameter is reassigned
        }
    }
    // registers whose value can vary between calls: they depend on the time or on memory
    let mut varies = Taint { f: vec![false; original.nf], b: vec![false; original.nb] };
    varies.f[0] = by_time;
    loop {
        let under = control(&code, &varies);
        let mut changed = false;
        for (index, i) in code.iter().enumerate() {
            let op = i.op as i64;
            let values = operands(i);
            let roles = ROLES[i.op as usize].as_bytes();
            let mut dirty = under[index] || (!by_time && matches!(op, LOAD | LOADX));
            for (k, role) in roles.iter().enumerate() {
                if *role == b'f' && varies.f[values[k] as usize] { dirty = true; }
                if *role == b'b' && varies.b[values[k] as usize] { dirty = true; }
            }
            if dirty {
                for (k, role) in roles.iter().enumerate() {
                    if *role == b'F' && !varies.f[values[k] as usize] { varies.f[values[k] as usize] = true; changed = true; }
                    if *role == b'B' && !varies.b[values[k] as usize] { varies.b[values[k] as usize] = true; changed = true; }
                }
            }
        }
        if !changed { break; }
    }
    let mut taint = Taint { f: vec![false; original.nf], b: vec![false; original.nb] };
    taint.f[0] = !by_time;
    let (in_pre, under) = loop {
        // which registers ever hold something that depends on the state
        loop {
            let under = control(&code, &taint);
            let mut changed = false;
            for (index, i) in code.iter().enumerate() {
                let op = i.op as i64;
                let values = operands(i);
                let roles = ROLES[i.op as usize].as_bytes();
                let mut dirty = under[index] || !movable(op);
                if op == LOAD && (i.b != 0 || every_slot || stored.contains(&i.c)) { dirty = true; }
                for (k, role) in roles.iter().enumerate() {
                    if *role == b'f' && taint.f[values[k] as usize] { dirty = true; }
                    if *role == b'b' && taint.b[values[k] as usize] { dirty = true; }
                }
                if dirty {
                    for (k, role) in roles.iter().enumerate() {
                        if *role == b'F' && !taint.f[values[k] as usize] { taint.f[values[k] as usize] = true; changed = true; }
                        if *role == b'B' && !taint.b[values[k] as usize] { taint.b[values[k] as usize] = true; changed = true; }
                    }
                }
            }
            if !changed { break; }
        }
        let under = control(&code, &taint);
        let in_pre: Vec<bool> = code.iter().enumerate().map(|(index, i)| {
            let op = i.op as i64;
            if !movable(op) || under[index] { return false; }
            let values = operands(i);
            let free = ROLES[i.op as usize].bytes().enumerate().all(|(k, role)| match role {
                b'F' => !taint.f[values[k] as usize],
                b'B' => !taint.b[values[k] as usize],
                _ => true,
            });
            // constants are not moved: both parts compute them
            let varying = ROLES[i.op as usize].bytes().enumerate().any(|(k, role)| match role {
                b'F' => varies.f[values[k] as usize],
                b'B' => varies.b[values[k] as usize],
                _ => false,
            });
            free && varying
        }).collect();
        // a value handed over must be final before the rest first reads it
        let mut last_def_f = vec![None; original.nf];
        let mut last_def_b = vec![None; original.nb];
        let mut first_use_f = vec![None; original.nf];
        let mut first_use_b = vec![None; original.nb];
        for (index, i) in code.iter().enumerate() {
            let values = operands(i);
            for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                let r = values[k] as usize;
                match role {
                    b'F' => last_def_f[r] = Some(index),
                    b'B' => last_def_b[r] = Some(index),
                    b'f' if !in_pre[index] && first_use_f[r].is_none() => first_use_f[r] = Some(index),
                    b'b' if !in_pre[index] && first_use_b[r].is_none() => first_use_b[r] = Some(index),
                    _ => {}
                }
            }
        }
        let mut demoted = false;
        for r in 1..original.nf {
            if !taint.f[r] && varies.f[r] { if let Some(u) = first_use_f[r] { if last_def_f[r].map(|d| d > u).unwrap_or(true) { taint.f[r] = true; demoted = true; } } }
        }
        for r in 0..original.nb {
            if !taint.b[r] && varies.b[r] { if let Some(u) = first_use_b[r] { if last_def_b[r].map(|d| d > u).unwrap_or(true) { taint.b[r] = true; demoted = true; } } }
        }
        if !demoted { break (in_pre, under); }
    };
    if in_pre.iter().filter(|&&x| x).count() < 4 { return None; }
    // values handed from the first part to the rest
    let mut hand_f = Vec::new();
    let mut hand_b = Vec::new();
    {
        let mut seen_f = vec![false; original.nf];
        let mut seen_b = vec![false; original.nb];
        for (index, i) in code.iter().enumerate() {
            if in_pre[index] { continue; }
            let values = operands(i);
            for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                let r = values[k] as usize;
                if role == b'f' && r != 0 && !taint.f[r] && varies.f[r] && !seen_f[r] { seen_f[r] = true; hand_f.push(r); }
                if role == b'b' && !taint.b[r] && varies.b[r] && !seen_b[r] { seen_b[r] = true; hand_b.push(r); }
            }
        }
    }
    let base = model.n_slot as i32;
    let scratch = original.nf as i32;
    let ins = |op: i64, a: i32, b: i32, c: i32| Ins { op: op as u8, a, b, c, d: 0, e: 0, target: 0 };
    // the first part: movable instructions and the control around them that does not depend on the state
    let mut pre = Vec::new();
    let mut kept: Vec<bool> = Vec::new();
    for (index, i) in code.iter().enumerate() {
        let op = i.op as i64;
        match op {
            IF => { let keep = !under[index] && !taint.b[i.a as usize]; kept.push(keep); if keep { pre.push(*i); } }
            BLOCK => { let keep = !under[index]; kept.push(keep); if keep { pre.push(*i); } }
            LOOP => { kept.push(false); }
            ELSE => { if *kept.last().unwrap() { pre.push(*i); } }
            END => { if kept.pop().unwrap() { pre.push(*i); } }
            BR | BRIF => {
                if !under[index] {
                    // depths count kept constructs only
                    let depth = i.a as usize;
                    let count = kept.len();
                    let dropped = (0..depth).filter(|k| !kept[count - 1 - k]).count();
                    let mut branch = *i;
                    branch.a = (depth - dropped) as i32;
                    pre.push(branch);
                }
            }
            _ => {
                let values = operands(i);
                let free = movable(op) && !under[index] && ROLES[i.op as usize].bytes().enumerate().all(|(k, role)| match role {
                    b'F' => !taint.f[values[k] as usize],
                    b'B' => !taint.b[values[k] as usize],
                    _ => true,
                });
                if free { pre.push(*i); }
            }
        }
    }
    for (k, r) in hand_f.iter().enumerate() { pre.push(ins(STORE, 0, base + k as i32, *r as i32)); }
    for (k, r) in hand_b.iter().enumerate() {
        pre.push(ins(B2F, scratch, *r as i32, 0));
        pre.push(ins(STORE, 0, base + (hand_f.len() + k) as i32, scratch));
    }
    let mut main = Vec::new();
    for (k, r) in hand_f.iter().enumerate() { main.push(ins(LOAD, *r as i32, 0, base + k as i32)); }
    for (k, r) in hand_b.iter().enumerate() {
        main.push(ins(LOAD, scratch, 0, base + (hand_f.len() + k) as i32));
        main.push(ins(F2B, *r as i32, scratch, 0));
    }
    for (index, i) in code.iter().enumerate() { if !in_pre[index] { main.push(*i); } }
    let make = |name: &str, code: Vec<Ins>| {
        let mut function = Function { name: name.to_string(), params: original.params.clone(), nf: original.nf + 1, nv: 0, nb: original.nb, ret_kind: 0, ret: 0, code };
        link(&function.name, &mut function.code).expect("split");
        slice(&mut function);
        link(&function.name, &mut function.code).expect("split");
        function
    };
    let (first, rest) = (make(first_name, pre), make(rest_name, main));
    let handed = hand_f.len() + hand_b.len();
    if std::env::var("PESK_SIZES").is_ok() { eprintln!("{first_name}: hands over {handed} values"); }
    model.n_slot += handed;
    for k in 0..handed { model.slot_names.push(format!("{first_name}[{k}]")); }
    model.functions.push(first);
    model.functions.push(rest);
    Some((model.functions.len() - 2, model.functions.len() - 1))
}

/// Keep only what a side effect or the result needs, with the control flow that decides it.
pub fn slice(function: &mut Function) {
    let count = function.code.len();
    // the construct each instruction opens/closes and the constructs enclosing each instruction
    let mut opening = vec![usize::MAX; count]; // for ELSE/END: the index of their IF/BLOCK/LOOP
    let mut parent = vec![usize::MAX; count];  // innermost enclosing construct's opening index
    let mut stack: Vec<usize> = Vec::new();
    for (index, i) in function.code.iter().enumerate() {
        let op = i.op as i64;
        if op == END || op == ELSE { opening[index] = *stack.last().unwrap(); }
        if op == END { stack.pop(); }
        parent[index] = stack.last().copied().unwrap_or(usize::MAX);
        if matches!(op, IF | BLOCK | LOOP) { stack.push(index); }
    }
    let target_of = |index: usize, depth: usize| -> usize {
        let mut construct = parent[index];
        for _ in 0..depth { if construct == usize::MAX { break; } construct = parent[construct]; }
        construct
    };
    let mut live = vec![false; count];
    let mut live_construct = vec![false; count];
    let mut used_f = vec![false; function.nf];
    let mut used_b = vec![false; function.nb];
    if function.ret_kind == 1 { used_f[function.ret] = true; }
    if function.ret_kind == 2 { used_b[function.ret] = true; }
    // What is live does not depend on the order of the instructions (a register is used when any
    // live instruction reads it), so any order of asking reaches the same answer. Backwards, most
    // instructions are asked after their readers, and a few rounds do.
    loop {
        let mut changed = false;
        for (index, i) in function.code.iter().enumerate().rev() {
            if live[index] { continue; }
            let op = i.op as i64;
            let values = operands(i);
            let now = match op {
                STORE | STOREX | TRAP | LOADX => true,
                IF | ELSE | END | BLOCK | LOOP | NOP => false,
                BR | BRIF => { let t = target_of(index, i.a as usize); t == usize::MAX || live_construct[t] }
                RET => true,
                _ => ROLES[i.op as usize].bytes().enumerate().any(|(k, role)|
                    (role == b'F' && used_f[values[k] as usize]) || (role == b'B' && used_b[values[k] as usize])),
            };
            if !now { continue; }
            live[index] = true;
            changed = true;
            for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                if role == b'f' { used_f[values[k] as usize] = true; }
                if role == b'b' { used_b[values[k] as usize] = true; }
            }
            // the constructs around it are live, and a live IF reads its condition
            let mut construct = parent[index];
            while construct != usize::MAX && !live_construct[construct] {
                live_construct[construct] = true;
                if function.code[construct].op as i64 == IF { used_b[function.code[construct].a as usize] = true; }
                construct = parent[construct];
            }
        }
        if !changed { break; }
    }
    let mut kept = Vec::with_capacity(count);
    for (index, i) in function.code.iter().enumerate() {
        let op = i.op as i64;
        let keep = match op {
            IF | BLOCK | LOOP => live_construct[index],
            ELSE | END => live_construct[opening[index]],
            _ => live[index],
        };
        if keep {
            let mut instruction = *i;
            if op == BR || op == BRIF {
                // depths count the constructs that remain (every construct around a kept branch is live)
                instruction.a = i.a;
            }
            kept.push(instruction);
        }
    }
    function.code = kept;
}

fn is_call(op: i64) -> bool {
    matches!(op, SIN | COS | TAN | EXP | LOG | ATAN | ASIN | ACOS | SINH | COSH | TANH | LOG10 | ATAN2 | POW | HYPOT | FMOD | REMAINDER | SINCOS)
}

/// Move math calls, with what their arguments need, to the start of the function when that is
/// safe. A call in the middle of a long computation forces every value in use to be saved and
/// restored around it; at the start there is nothing to save.
pub fn hoist_calls(function: &mut Function) -> usize {
    let code = &function.code;
    let count = code.len();
    if count < 3 || code[0].op as i64 != BLOCK || code[count - 1].op as i64 != END { return 0; }
    // top-level units inside the outer block: single instructions or whole constructs
    let mut units: Vec<(usize, usize)> = Vec::new();
    let mut index = 1;
    while index < count - 1 {
        let op = code[index].op as i64;
        let mut end = index;
        if matches!(op, IF | BLOCK | LOOP) {
            let mut depth = 0;
            loop {
                let o = code[end].op as i64;
                if matches!(o, IF | BLOCK | LOOP) { depth += 1; }
                if o == END { depth -= 1; if depth == 0 { break; } }
                end += 1;
            }
        }
        units.push((index, end));
        index = end + 1;
    }
    let mut defs_f = vec![0u32; function.nf];
    let mut defs_b = vec![0u32; function.nb];
    let mut stored = std::collections::HashSet::new();
    let mut stores_anywhere = [false; 3];
    for i in code.iter() {
        let values = operands(i);
        for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
            if role == b'F' { defs_f[values[k] as usize] += 1; }
            if role == b'B' { defs_b[values[k] as usize] += 1; }
        }
        if i.op as i64 == STORE { stored.insert((i.a, i.b)); }
        if i.op as i64 == STOREX { stores_anywhere[i.a as usize] = true; }
    }
    struct Unit { movable: bool, call: bool, def_f: Vec<usize>, def_b: Vec<usize>, use_f: Vec<usize>, use_b: Vec<usize> }
    let mut info: Vec<Unit> = Vec::new();
    let mut owner_f = vec![usize::MAX; function.nf]; // the one unit defining a register, when exclusive
    let mut owner_b = vec![usize::MAX; function.nb];
    for (k, &(start, end)) in units.iter().enumerate() {
        let mut unit = Unit { movable: true, call: false, def_f: vec![], def_b: vec![], use_f: vec![], use_b: vec![] };
        let mut depth = 0i32;
        for i in &code[start..=end] {
            let op = i.op as i64;
            if matches!(op, IF | BLOCK | LOOP) { depth += 1; }
            if op == END { depth -= 1; }
            match op {
                STORE | STOREX | TRAP | LOADX | RET | LOOP => unit.movable = false,
                BR | BRIF => if i.a as i32 >= depth { unit.movable = false },
                LOAD => if i.b != 0 || stores_anywhere[0] || stored.contains(&(i.b, i.c)) { unit.movable = false },
                _ => {}
            }
            let values = operands(i);
            for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                let r = values[k] as usize;
                match role { b'F' => unit.def_f.push(r), b'B' => unit.def_b.push(r), b'f' => unit.use_f.push(r), b'b' => unit.use_b.push(r), _ => {} }
            }
        }
        unit.call = start == end && is_call(code[start].op as i64);
        // exclusive: nothing outside this unit assigns the registers it assigns
        for &r in &unit.def_f {
            if defs_f[r] as usize == unit.def_f.iter().filter(|&&x| x == r).count() { owner_f[r] = k; } else { unit.movable = false; }
        }
        for &r in &unit.def_b {
            if defs_b[r] as usize == unit.def_b.iter().filter(|&&x| x == r).count() { owner_b[r] = k; } else { unit.movable = false; }
        }
        info.push(unit);
    }
    let parameter = if function.params.is_empty() { usize::MAX } else { 0 };
    let mut chosen = vec![false; units.len()];
    let mut hoisted = 0;
    for k in 0..units.len() {
        if !info[k].call || !info[k].movable { continue; }
        // everything the call needs, transitively; give up if any of it cannot move
        let mut need = vec![k];
        let mut seen = vec![false; units.len()];
        seen[k] = true;
        let mut ok = true;
        let mut at = 0;
        while at < need.len() && ok {
            let unit = need[at];
            at += 1;
            let mut sources: Vec<usize> = Vec::new();
            for &r in &info[unit].use_f {
                if r == parameter && defs_f[r] == 0 { continue; }
                if info[unit].def_f.contains(&r) && owner_f[r] == unit { continue; }
                if owner_f[r] == usize::MAX { ok = false; break; }
                sources.push(owner_f[r]);
            }
            for &r in &info[unit].use_b {
                if info[unit].def_b.contains(&r) && owner_b[r] == unit { continue; }
                if owner_b[r] == usize::MAX { ok = false; break; }
                sources.push(owner_b[r]);
            }
            for source in sources {
                if source > unit || !info[source].movable { ok = false; break; }
                if !seen[source] { seen[source] = true; need.push(source); }
            }
        }
        if ok {
            for unit in need { chosen[unit] = true; }
            hoisted += 1;
        }
    }
    if hoisted == 0 { return 0; }
    let mut out = Vec::with_capacity(count);
    out.push(code[0]);
    for pass in [true, false] {
        for (k, &(start, end)) in units.iter().enumerate() {
            if chosen[k] == pass { out.extend_from_slice(&code[start..=end]); }
        }
    }
    out.push(code[count - 1]);
    function.code = out;
    hoisted
}

/// One function computing every unit's next event time into the output, in unit order: the loop
/// asks for them twice per iteration, and one call is cheaper than one per unit.
pub fn merge_next(model: &mut Model) -> Option<usize> {
    if model.entry.units.len() < 2 { return None; }
    let mut code = Vec::new();
    let (mut nf, mut nb) = (0usize, 0usize);
    for (k, unit) in model.entry.units.iter().enumerate() {
        let part = &model.functions[unit.next];
        if !part.params.is_empty() || part.ret_kind != 1 || part.nv != 0 { return None; }
        for i in &part.code {
            let mut values = operands(i);
            for (position, role) in ROLES[i.op as usize].bytes().enumerate() {
                match role { b'F' | b'f' => values[position] += nf as i32, b'B' | b'b' => values[position] += nb as i32, _ => {} }
            }
            if i.op as i64 == RET { return None; }
            code.push(Ins { op: i.op, a: values[0], b: values[1], c: values[2], d: values[3], e: values[4], target: 0 });
        }
        code.push(Ins { op: STORE as u8, a: 2, b: k as i32, c: (part.ret + nf) as i32, d: 0, e: 0, target: 0 });
        nf += part.nf;
        nb += part.nb;
    }
    let mut function = Function { name: "next.all".to_string(), params: Vec::new(), nf: nf.max(1), nb: nb.max(1), nv: 0, ret_kind: 0, ret: 0, code };
    link(&function.name, &mut function.code).ok()?;
    optimize_with(&mut function, Some(&mut model.pool));
    model.functions.push(function);
    Some(model.functions.len() - 1)
}

/// Everything a model needs before it runs: the scalar passes, the merged next-event function and,
/// last, the pairing into vector instructions (the other passes do not know those). A model that
/// is already prepared, such as one loaded from a cache, is left as it is.
pub fn prepare(model: &mut Model, vectors: bool) -> Vec<Stats> { prepare_with(model, vectors, false) }

/// As `prepare`; `split` also splits the derivative into parts cached separately (an experiment).
pub fn prepare_with(model: &mut Model, vectors: bool, split: bool) -> Vec<Stats> {
    if model.prepared { return Vec::new(); }
    let stats = optimize(model);
    model.entry.next_all = merge_next(model);
    if split { model.entry.stage = split_evaluate(model); }
    if vectors { pair(model); }
    model.prepared = true;
    stats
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
/// the scalar derivative; the functions it adds are optimized and paired like the rest.
pub fn stiff(model: &mut Model) -> Option<crate::expo::Engine> {
    let evaluate = model.entry.evaluate;
    let before = model.functions.len();
    if let Some(scalar) = model.entry.scalar { model.entry.evaluate = scalar; }
    let engine = crate::expo::attach(model, crate::expo::Config::default()).ok();
    model.entry.evaluate = evaluate;
    if let Some(fid) = engine.as_ref().and_then(|e| e.jacobian_function()) {
        optimize_function(&mut model.functions[fid]);
        if model.functions[evaluate].nv > 0 { crate::vec::pair(&mut model.functions[fid]); }
        // the derivation leaves other functions behind that the engine does not run
        model.entry.idle.extend((before..model.functions.len()).filter(|&f| f != fid));
    }
    engine
}
