//! Automatic differentiation of model functions, done on the instruction list.
//!
//! A function `f(t, y)` reads `n_in` values from the state space and writes `n_out` values to the
//! output space. Three things are derived from its instructions, each an ordinary `Function` that
//! both executors run once it has been appended to `model.functions`:
//!
//! * the product function (`Mode::Jvp`, made by [`Jacobian::new`]): the function and one
//!   Jacobian-vector product in one pass. The state space holds `[y (n_in), seed (n_in)]` and
//!   the output space `[f (n_out), J·seed (n_out)]`.
//! * [`jacobian`]: the function and every structurally non-zero Jacobian entry in one pass. The
//!   state space holds `[y (n_in)]` and the output space `[f (n_out), values (non-zeros)]`, the
//!   values in the row-compressed order of the returned [`Pattern`]. Each register carries one
//!   tangent per state it can depend on, so no seed and no colouring is needed.
//! * [`pattern`] and [`colour`]: which output can depend on which state, and a grouping of the
//!   columns so that the whole Jacobian comes out of as many runs of the product function as
//!   there are groups.
//!
//! Registers are mutable, so every analysis here is per register over the whole function (a
//! register's set is the union over all its assignments). Control flow is copied unchanged: the
//! tangent follows the path the values take. Tangents are kept only for registers that both can
//! depend on the state and reach an output, and copies between tangents that are assigned once are
//! removed, so a derived function is not much larger than the function itself.
//!
//! [`varies`] says, for each output of a function, whether it can change with the state, with the
//! time only, or with neither; applied to a one-pass Jacobian function it tells which entries are
//! fixed until a slot changes.
//!
//! Conventions at points where the derivative is not defined: `ABS` uses the sign bit of its
//! argument (+1 at +0), `MIN`/`MAX`/`SELECT` take the tangent of the operand they return, `HYPOT`
//! has zero tangent at the origin, `FLOOR`/`CEIL`/`TRUNC` and everything that passes through a
//! bool have zero tangent, `SQRT` at zero gives an infinite (or NaN) tangent, and `POW` with a
//! state-dependent exponent needs a positive base. Slots are constants, except slots the function
//! writes: those carry a tangent from the write to later reads in the same call.

use crate::model::{Function, Ins, Model, link};
use crate::ops::*;
use crate::sim::Exec;

const SLOTS: i32 = 0;
const STATE: i32 = 1;
const OUT: i32 = 2;

// ------------------------------------------------------------------------------------------------
// instruction operands

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind { Pure, Load, Store, LoadX, StoreX, Open, Else, End, Branch, Ret, Trap, Nop }

/// What an instruction reads and writes. `smooth` says the f64 sources carry tangent to the destination.
struct Shape {
    kind: Kind,
    fd: [i32; 2],
    bd: i32,
    fs: [i32; 2],
    bs: [i32; 3],
    smooth: bool,
}

fn name_of(op: u8) -> &'static str {
    NAMES.get(op as usize).copied().unwrap_or("?")
}

fn shape(i: &Ins) -> Result<Shape, String> {
    let (a, b, c, d, e) = (i.a, i.b, i.c, i.d, i.e);
    let mut s = Shape { kind: Kind::Pure, fd: [-1; 2], bd: -1, fs: [-1; 2], bs: [-1; 3], smooth: false };
    match i.op as i64 {
        CONST => s.fd[0] = a,
        BCONST => s.bd = a,
        MOV | NEG | ABS | SQRT | SIN | COS | TAN | EXP | EXPM1 | LOG | ATAN | ASIN | ACOS | SINH | COSH | TANH | LOG10 => {
            s.fd[0] = a;
            s.fs[0] = b;
            s.smooth = true;
        }
        FLOOR | CEIL | TRUNC => { s.fd[0] = a; s.fs[0] = b; }
        BMOV | NOT => { s.bd = a; s.bs[0] = b; }
        LOAD => { s.kind = Kind::Load; s.fd[0] = a; }
        STORE => { s.kind = Kind::Store; s.fs[0] = c; }
        LOADX => { s.kind = Kind::LoadX; s.fd[0] = a; s.fs[0] = e; }
        STOREX => { s.kind = Kind::StoreX; s.fs = [e, d]; }
        ADD | SUB | MUL | DIV | MIN | MAX | ATAN2 | POW | HYPOT | FMOD | REMAINDER => {
            s.fd[0] = a;
            s.fs = [b, c];
            s.smooth = true;
        }
        EQ | NE | LT | GT | LE | GE => { s.bd = a; s.fs = [b, c]; }
        AND | OR | BEQ | BNE => { s.bd = a; s.bs = [b, c, -1]; }
        B2F => { s.fd[0] = a; s.bs[0] = b; }
        F2B | ISFINITE | SIGNBIT => { s.bd = a; s.fs[0] = b; }
        SELECT => { s.fd[0] = a; s.bs[0] = b; s.fs = [c, d]; s.smooth = true; }
        BSELECT => { s.bd = a; s.bs = [b, c, d]; }
        IF => { s.kind = Kind::Open; s.bs[0] = a; }
        BLOCK | LOOP => s.kind = Kind::Open,
        ELSE => s.kind = Kind::Else,
        END => s.kind = Kind::End,
        BR => s.kind = Kind::Branch,
        BRIF => { s.kind = Kind::Branch; s.bs[0] = b; }
        RET => s.kind = Kind::Ret,
        TRAP => s.kind = Kind::Trap,
        NOP => s.kind = Kind::Nop,
        SINCOS => { s.fd = [a, b]; s.fs[0] = c; s.smooth = true; }
        other => return Err(format!("no derivative rule for instruction {other} ({})", name_of(i.op))),
    }
    Ok(s)
}

// ------------------------------------------------------------------------------------------------
// sets of small integers, one per variable

#[derive(Clone)]
struct Sets {
    words: usize,
    data: Vec<u64>,
}

impl Sets {
    fn new(count: usize, bits: usize) -> Sets {
        let words = bits.div_ceil(64).max(1);
        Sets { words, data: vec![0; count * words] }
    }
    fn get(&self, v: usize) -> &[u64] { &self.data[v * self.words..(v + 1) * self.words] }
    fn is_empty(&self, v: usize) -> bool { self.get(v).iter().all(|w| *w == 0) }
    fn insert(&mut self, v: usize, bit: usize) -> bool {
        let word = &mut self.data[v * self.words + bit / 64];
        let before = *word;
        *word |= 1 << (bit % 64);
        *word != before
    }
    /// `set[v] |= words & mask`; true when the set grew.
    fn add(&mut self, v: usize, words: &[u64], mask: Option<&[u64]>) -> bool {
        let mut grew = false;
        for k in 0..self.words {
            let word = &mut self.data[v * self.words + k];
            let before = *word;
            *word |= words[k] & mask.map_or(u64::MAX, |m| m[k]);
            grew |= *word != before;
        }
        grew
    }
    fn members(&self, v: usize) -> Vec<u32> {
        let mut list = Vec::new();
        for (k, word) in self.get(v).iter().enumerate() {
            let mut w = *word;
            while w != 0 {
                list.push((k * 64) as u32 + w.trailing_zeros());
                w &= w - 1;
            }
        }
        list
    }
}

fn or_into(target: &mut [u64], source: &[u64]) -> bool {
    let mut grew = false;
    for (t, s) in target.iter_mut().zip(source) {
        let before = *t;
        *t |= *s;
        grew |= *t != before;
    }
    grew
}

// ------------------------------------------------------------------------------------------------
// variables: f64 registers, bool registers, and the memory cells the function can write

struct Vars {
    nf: usize,
    nb: usize,
    n_in: usize,
    n_out: usize,
    /// slot index -> variable, for slots the function writes
    slot: std::collections::HashMap<usize, usize>,
    count: usize,
}

impl Vars {
    fn new(function: &Function, n_in: usize, n_out: usize) -> Result<Vars, String> { Vars::with(function, n_in, n_out, true) }

    /// As `new`; without `slot_cells` the slots the function writes get no variable: their
    /// tangents then live in memory beside the slots, not in registers.
    fn with(function: &Function, n_in: usize, n_out: usize, slot_cells: bool) -> Result<Vars, String> {
        let name = &function.name;
        let mut vars = Vars { nf: function.nf, nb: function.nb, n_in, n_out, slot: Default::default(), count: function.nf + function.nb + n_out + n_in };
        let limit = |space: i32| if space == STATE { n_in } else { n_out };
        let what = |space: i32| if space == STATE { "state" } else { "output" };
        for i in &function.code {
            let s = shape(i).map_err(|e| format!("{name}: {e}"))?;
            for r in s.fd.iter().chain(&s.fs) {
                if *r >= function.nf as i32 { return Err(format!("{name}: f64 register {r} outside {}", function.nf)); }
            }
            for r in s.bs.iter().chain([&s.bd]) {
                if *r >= function.nb as i32 { return Err(format!("{name}: bool register {r} outside {}", function.nb)); }
            }
            let Some((_, space, first, length)) = i.site() else { continue };
            if !(SLOTS..=OUT).contains(&space) || first < 0 || length < 0 {
                return Err(format!("{name}: {} with space {space}, index {first}, length {length}", name_of(i.op)));
            }
            if space != SLOTS && (first + length) as usize > limit(space) {
                return Err(format!("{name}: {} reaches {} index {}, but the function is differentiated with {} {} values",
                                   name_of(i.op), what(space), first + length - 1, limit(space), what(space)));
            }
            if slot_cells && space == SLOTS && matches!(s.kind, Kind::Store | Kind::StoreX) {
                for index in first..first + length {
                    let next = vars.count;
                    if let std::collections::hash_map::Entry::Vacant(entry) = vars.slot.entry(index as usize) {
                        entry.insert(next);
                        vars.count += 1;
                    }
                }
            }
        }
        Ok(vars)
    }
    fn f(&self, r: i32) -> usize { r as usize }
    fn b(&self, r: i32) -> usize { self.nf + r as usize }
    fn out(&self, i: usize) -> usize { self.nf + self.nb + i }
    fn state(&self, j: usize) -> usize { self.nf + self.nb + self.n_out + j }
    /// The variable of a memory cell; a slot the function never writes has none (it is a constant).
    fn cell(&self, space: i32, index: usize) -> Option<usize> {
        match space {
            SLOTS => self.slot.get(&index).copied(),
            STATE => Some(self.state(index)),
            _ => Some(self.out(index)),
        }
    }
}

// ------------------------------------------------------------------------------------------------
// dependence on the states

/// Whether the slots a function reads count as something its values depend on, and how.
#[derive(Clone, Copy, PartialEq)]
enum Slots {
    /// slots are constants
    Fixed,
    /// one member, after the states and the time, for "some slot"
    Any,
    /// a member per slot, after the states and the time; the count of slots
    Each(usize),
}

/// For every variable, the states its value can depend on. With `through_conditions` this is any
/// dependence (data, and control through IF / BRIF / RET); without, only dependence that carries a
/// derivative. With `time`, member `n_in` of a set says the value can depend on the time parameter.
fn dependence(function: &Function, vars: &Vars, through_conditions: bool, time: bool) -> Result<Sets, String> {
    dependence_on(function, vars, through_conditions, time, Slots::Fixed)
}

/// As `dependence`, with the slots the function reads as members too (see `Slots`), after the
/// states and the member for the time, which is then always there.
fn dependence_on(function: &Function, vars: &Vars, through_conditions: bool, time: bool, slots: Slots) -> Result<Sets, String> {
    let tc = through_conditions;
    let time = time || slots != Slots::Fixed;
    let slot_base = vars.n_in + 1;
    let slot_member = |index: usize| match slots { Slots::Fixed => None, Slots::Any => Some(slot_base), Slots::Each(_) => Some(slot_base + index) };
    let members = vars.n_in + time as usize + match slots { Slots::Fixed => 0, Slots::Any => 1, Slots::Each(count) => count };
    let mut sets = Sets::new(vars.count, members);
    if time && !function.params.is_empty() { sets.insert(vars.f(0), vars.n_in); }
    let words = sets.words;
    let name = &function.name;
    // what the conditions that decide whether a loop goes round again depend on; kept between passes
    let mut loop_taint: std::collections::HashMap<usize, Vec<u64>> = Default::default();
    struct Frame { open: usize, is_loop: bool, taint: Vec<u64> }
    let mut acc = vec![0u64; words];
    loop {
        let mut changed = false;
        let mut frames = vec![Frame { open: usize::MAX, is_loop: false, taint: vec![0; words] }];
        let mut pc = vec![0u64; words];
        let recompute = |frames: &Vec<Frame>, pc: &mut Vec<u64>| {
            pc.iter_mut().for_each(|w| *w = 0);
            for frame in frames { or_into(pc, &frame.taint); }
        };
        for (index, i) in function.code.iter().enumerate() {
            let s = shape(i)?;
            acc.iter_mut().for_each(|w| *w = 0);
            match s.kind {
                Kind::Open => {
                    let op = i.op as i64;
                    let mut taint = vec![0u64; words];
                    if tc && op == IF { taint.copy_from_slice(sets.get(vars.b(i.a))); }
                    if tc && op == LOOP { if let Some(kept) = loop_taint.get(&index) { taint.copy_from_slice(kept); } }
                    frames.push(Frame { open: index, is_loop: op == LOOP, taint });
                    recompute(&frames, &mut pc);
                }
                Kind::End => {
                    if frames.len() < 2 { return Err(format!("{name}: unmatched END")); }
                    frames.pop();
                    recompute(&frames, &mut pc);
                }
                Kind::Branch | Kind::Ret => {
                    if !tc { continue; }
                    // whatever is skipped runs only when this branch is not taken
                    acc.copy_from_slice(&pc);
                    if s.bs[0] >= 0 { or_into(&mut acc, sets.get(vars.b(s.bs[0]))); }
                    let target = if s.kind == Kind::Ret { 0 } else {
                        let depth = i.a as usize;
                        if depth + 1 >= frames.len() { return Err(format!("{name}: branch depth {depth} outside {} blocks", frames.len() - 1)); }
                        frames.len() - 1 - depth
                    };
                    for k in target..frames.len() {
                        if k != target && !frames[k].is_loop { continue; }
                        or_into(&mut frames[k].taint, &acc);
                        if frames[k].is_loop {
                            let kept = loop_taint.entry(frames[k].open).or_insert_with(|| vec![0; words]);
                            changed |= or_into(kept, &acc);
                        }
                    }
                    recompute(&frames, &mut pc);
                }
                Kind::Else | Kind::Trap | Kind::Nop => {}
                Kind::Pure => {
                    if tc {
                        acc.copy_from_slice(&pc);
                        for r in s.bs { if r >= 0 { or_into(&mut acc, sets.get(vars.b(r))); } }
                    }
                    if tc || s.smooth {
                        for r in s.fs { if r >= 0 { or_into(&mut acc, sets.get(vars.f(r))); } }
                    }
                    for d in s.fd { if d >= 0 { changed |= sets.add(vars.f(d), &acc, None); } }
                    if tc && s.bd >= 0 { changed |= sets.add(vars.b(s.bd), &acc, None); }
                }
                Kind::Load | Kind::LoadX => {
                    let (space, first, length) = if s.kind == Kind::Load { (i.b, i.c as usize, 1) } else { (i.b, i.c as usize, i.d as usize) };
                    if tc {
                        acc.copy_from_slice(&pc);
                        if s.fs[0] >= 0 { or_into(&mut acc, sets.get(vars.f(s.fs[0]))); }
                    }
                    for index in first..first + length {
                        if space == STATE { acc[index / 64] |= 1 << (index % 64); }
                        if space == SLOTS { if let Some(member) = slot_member(index) { acc[member / 64] |= 1 << (member % 64); } }
                        if let Some(cell) = vars.cell(space, index) { or_into(&mut acc, sets.get(cell)); }
                    }
                    changed |= sets.add(vars.f(s.fd[0]), &acc, None);
                }
                Kind::Store | Kind::StoreX => {
                    let (space, first, length) = if s.kind == Kind::Store { (i.a, i.b as usize, 1) } else { (i.a, i.b as usize, i.c as usize) };
                    if tc {
                        acc.copy_from_slice(&pc);
                        if s.fs[1] >= 0 { or_into(&mut acc, sets.get(vars.f(s.fs[1]))); }
                    }
                    or_into(&mut acc, sets.get(vars.f(s.fs[0])));
                    for index in first..first + length {
                        if let Some(cell) = vars.cell(space, index) { changed |= sets.add(cell, &acc, None); }
                    }
                }
            }
        }
        if frames.len() != 1 { return Err(format!("{name}: unclosed block")); }
        if !changed { break; }
    }
    Ok(sets)
}

/// Which entries of a Jacobian can be non-zero, row by row (rows are outputs, columns are states).
#[derive(Clone, Debug, PartialEq)]
pub struct Pattern {
    pub rows: usize,
    pub cols: usize,
    /// `row_start[i]..row_start[i + 1]` are the positions of row `i` in `col` (and in a value array)
    pub row_start: Vec<usize>,
    pub col: Vec<usize>,
}

impl Pattern {
    fn from_sets(sets: &Sets, vars: &Vars) -> Pattern {
        let mut row_start = vec![0];
        let mut col = Vec::new();
        for i in 0..vars.n_out {
            col.extend(sets.members(vars.out(i)).into_iter().map(|j| j as usize).filter(|j| *j < vars.n_in));
            row_start.push(col.len());
        }
        Pattern { rows: vars.n_out, cols: vars.n_in, row_start, col }
    }
    pub fn nonzeros(&self) -> usize { self.col.len() }
    pub fn row(&self, i: usize) -> &[usize] { &self.col[self.row_start[i]..self.row_start[i + 1]] }
    pub fn position(&self, i: usize, j: usize) -> Option<usize> {
        self.row(i).binary_search(&j).ok().map(|k| self.row_start[i] + k)
    }
    pub fn contains(&self, i: usize, j: usize) -> bool { self.position(i, j).is_some() }
}

/// Which outputs of `function` can depend on which states. With `through_conditions` the answer
/// covers every way a state can change an output, including through IF / BRIF / RET conditions and
/// through piecewise-constant instructions: it is what finite differences need, and it is a
/// superset of the entries a derivative can be non-zero in. Without it, only the latter.
pub fn pattern(function: &Function, n_in: usize, n_out: usize, through_conditions: bool) -> Result<Pattern, String> {
    let vars = Vars::new(function, n_in, n_out)?;
    let sets = dependence(function, &vars, through_conditions, false)?;
    Ok(Pattern::from_sets(&sets, &vars))
}

// ------------------------------------------------------------------------------------------------
// colouring

/// Columns grouped so that no row has two entries in one group.
#[derive(Clone, Debug)]
pub struct Colouring {
    /// the group of each column
    pub colour: Vec<usize>,
    pub count: usize,
}

/// Greedy colouring of the column-intersection graph, the best of four vertex orders.
pub fn colour(pattern: &Pattern) -> Colouring {
    let n = pattern.cols;
    let words = n.div_ceil(64).max(1);
    let mut adjacent = vec![0u64; n * words];
    for i in 0..pattern.rows {
        let row = pattern.row(i);
        for &j in row {
            for &k in row {
                if j != k { adjacent[j * words + k / 64] |= 1 << (k % 64); }
            }
        }
    }
    let neighbours = |j: usize| -> Vec<usize> {
        (0..n).filter(|k| adjacent[j * words + k / 64] >> (k % 64) & 1 != 0).collect()
    };
    let lists: Vec<Vec<usize>> = (0..n).map(neighbours).collect();
    let degree: Vec<usize> = lists.iter().map(|l| l.len()).collect();
    let assign = |order: &[usize]| -> (Vec<usize>, usize) {
        let mut colour = vec![usize::MAX; n];
        let mut count = 0;
        let mut used = vec![usize::MAX; n + 1];
        for &j in order {
            for &k in &lists[j] { if colour[k] != usize::MAX { used[colour[k]] = j; } }
            let c = (0..=n).find(|c| used[*c] != j).unwrap();
            colour[j] = c;
            count = count.max(c + 1);
        }
        (colour, count)
    };
    let natural: Vec<usize> = (0..n).collect();
    let mut largest_first = natural.clone();
    largest_first.sort_by_key(|&j| std::cmp::Reverse(degree[j]));
    // smallest last: repeatedly remove a vertex of least remaining degree, colour in reverse
    let mut smallest_last = Vec::with_capacity(n);
    {
        let mut remaining = degree.clone();
        let mut removed = vec![false; n];
        for _ in 0..n {
            let j = (0..n).filter(|j| !removed[*j]).min_by_key(|&j| remaining[j]).unwrap();
            removed[j] = true;
            smallest_last.push(j);
            for &k in &lists[j] { if !removed[k] { remaining[k] -= 1; } }
        }
        smallest_last.reverse();
    }
    let mut best = assign(&natural);
    for order in [&largest_first, &smallest_last] {
        let candidate = assign(order);
        if candidate.1 < best.1 { best = candidate; }
    }
    // saturation degree: always colour the vertex whose neighbours use the most colours
    {
        let mut colour = vec![usize::MAX; n];
        let mut count = 0;
        for _ in 0..n {
            let saturation = |j: usize| {
                let mut seen: Vec<usize> = lists[j].iter().map(|&k| colour[k]).filter(|c| *c != usize::MAX).collect();
                seen.sort_unstable();
                seen.dedup();
                seen.len()
            };
            let j = (0..n).filter(|j| colour[*j] == usize::MAX).max_by_key(|&j| (saturation(j), degree[j])).unwrap();
            let c = (0..=n).find(|c| lists[j].iter().all(|&k| colour[k] != *c)).unwrap();
            colour[j] = c;
            count = count.max(c + 1);
        }
        if count < best.1 { best = (colour, count); }
    }
    Colouring { colour: best.0, count: best.1 }
}

// ------------------------------------------------------------------------------------------------
// which registers are certainly assigned

struct Assigned {
    /// f64 registers that some path reads before it assigns them
    read_early: Vec<bool>,
    /// outputs that every path to the end of the function stores
    out_stored: Vec<bool>,
}

fn assigned(function: &Function, n_out: usize) -> Result<Assigned, String> {
    let nf = function.nf;
    let name = &function.name;
    let words = (nf + n_out).div_ceil(64).max(1);
    type Bits = Option<Vec<u64>>;   // None: this point is not reached
    fn meet(into: &mut Bits, other: &Bits) {
        match (into.as_mut(), other) {
            (None, _) => *into = other.clone(),
            (Some(a), Some(b)) => a.iter_mut().zip(b).for_each(|(x, y)| *x &= *y),
            (Some(_), None) => {}
        }
    }
    struct Frame { is_loop: bool, is_if: bool, has_else: bool, saved: Bits, exit: Bits }
    let mut state: Bits = Some(vec![0; words]);
    let mut at_return: Bits = None;
    let mut frames: Vec<Frame> = Vec::new();
    let mut read_early = vec![false; nf];
    for i in &function.code {
        let s = shape(i)?;
        if let Some(bits) = state.as_mut() {
            for r in s.fs {
                if r >= 0 && bits[r as usize / 64] >> (r as usize % 64) & 1 == 0 { read_early[r as usize] = true; }
            }
            for d in s.fd {
                if d >= 0 { bits[d as usize / 64] |= 1 << (d as usize % 64); }
            }
            if s.kind == Kind::Store && i.a == OUT {
                let bit = nf + i.b as usize;
                bits[bit / 64] |= 1 << (bit % 64);
            }
        }
        match s.kind {
            Kind::Open => {
                let op = i.op as i64;
                frames.push(Frame { is_loop: op == LOOP, is_if: op == IF, has_else: false, saved: if op == IF { state.clone() } else { None }, exit: None });
            }
            Kind::Else => {
                let frame = frames.last_mut().ok_or_else(|| format!("{name}: ELSE without IF"))?;
                meet(&mut frame.exit, &state);
                state = frame.saved.take();
                frame.has_else = true;
            }
            Kind::End => {
                let mut frame = frames.pop().ok_or_else(|| format!("{name}: unmatched END"))?;
                if !frame.is_loop {
                    meet(&mut frame.exit, &state);
                    if frame.is_if && !frame.has_else { meet(&mut frame.exit, &frame.saved); }
                    state = frame.exit;
                }
            }
            Kind::Branch => {
                let depth = i.a as usize;
                if depth >= frames.len() { return Err(format!("{name}: branch depth {depth} outside {} blocks", frames.len())); }
                let at = frames.len() - 1 - depth;
                // going round a loop again cannot un-assign anything, so only exits are merged
                if !frames[at].is_loop { meet(&mut frames[at].exit, &state); }
                if i.op as i64 == BR { state = None; }
            }
            Kind::Ret => { meet(&mut at_return, &state); state = None; }
            Kind::Trap => state = None,
            _ => {}
        }
    }
    meet(&mut at_return, &state);
    let out_stored = (0..n_out).map(|k| at_return.as_ref().is_none_or(|bits| bits[(nf + k) / 64] >> ((nf + k) % 64) & 1 != 0)).collect();
    Ok(Assigned { read_early, out_stored })
}

// ------------------------------------------------------------------------------------------------
// the transform

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Jvp,
    Jacobian,
    /// `Jvp` with the time and the slots as inputs too, and the slots, the state and the f64
    /// result as outputs: see `tangent`. The number of slots.
    Tangent(usize),
}

#[derive(Clone, Copy)]
enum Coef { One, Neg, Mul(usize), NegMul(usize), Div(usize) }

/// One tangent component of an instruction: the tangent registers of its two operands (None: zero) and of its result.
type Comp = (Option<usize>, Option<usize>, usize);

struct Builder<'a> {
    pool: &'a mut Vec<f64>,
    /// how many of the constants are the model's own: the ones looked up here are after them
    given: usize,
    prologue: Vec<Ins>,
    body: Vec<Ins>,
    nf: usize,
    nb: usize,
    constants: Vec<(u64, usize)>,
    zero_index: usize,
    /// scratch registers: partial derivatives, sums of products, the result when it overwrites an operand
    p: [usize; 3],
    l: [usize; 2],
    r: [usize; 2],
    cb: usize,
    spare: Vec<usize>,
}

fn ins(op: i64, a: usize, b: usize, c: usize, d: usize, e: usize) -> Ins { Ins::new(op, [a, b, c, d, e].map(|v| v as i32)) }

impl Builder<'_> {
    fn reg(&mut self) -> usize { self.nf += 1; self.nf - 1 }
    /// A register that holds `value` for the whole call.
    fn constant(&mut self, value: f64) -> usize {
        if let Some((_, register)) = self.constants.iter().find(|(bits, _)| *bits == value.to_bits()) { return *register; }
        let register = self.reg();
        let index = crate::model::own_constant(self.pool, self.given, value);
        self.prologue.push(ins(CONST, register, index, 0, 0, 0));
        self.constants.push((value.to_bits(), register));
        register
    }
    fn op(&mut self, op: i64, a: usize, b: usize, c: usize) { self.body.push(ins(op, a, b, c, 0, 0)); }
    fn zero(&mut self, d: usize) { self.body.push(ins(CONST, d, self.zero_index, 0, 0, 0)); }
    fn spare(&mut self, k: usize) -> usize {
        while self.spare.len() <= k { let register = self.reg(); self.spare.push(register); }
        self.spare[k]
    }

    fn term(&mut self, dt: usize, t: usize, c: Coef) {
        match c {
            Coef::One => self.op(MOV, dt, t, 0),
            Coef::Neg => self.op(NEG, dt, t, 0),
            Coef::Mul(p) => self.op(MUL, dt, t, p),
            Coef::Div(p) => self.op(DIV, dt, t, p),
            Coef::NegMul(p) => { let l = self.l[0]; self.op(MUL, l, t, p); self.op(NEG, dt, l, 0); }
        }
    }
    fn part(&mut self, scratch: usize, t: usize, c: Coef) -> (usize, bool) {
        match c {
            Coef::One => (t, false),
            Coef::Neg => (t, true),
            Coef::Mul(p) => { self.op(MUL, scratch, t, p); (scratch, false) }
            Coef::Div(p) => { self.op(DIV, scratch, t, p); (scratch, false) }
            Coef::NegMul(p) => { self.op(MUL, scratch, t, p); (scratch, true) }
        }
    }
    /// `dt <- ca·a + cb·b`, where a missing tangent is zero. The destination is written last.
    fn lin(&mut self, comp: &Comp, ca: Coef, cb: Coef) {
        let (a, b, dt) = *comp;
        match (a, b) {
            (None, None) => self.zero(dt),
            (Some(t), None) => self.term(dt, t, ca),
            (None, Some(t)) => self.term(dt, t, cb),
            (Some(ta), Some(tb)) => {
                let (u, minus_u) = self.part(self.l[0], ta, ca);
                let (v, minus_v) = self.part(self.l[1], tb, cb);
                match (minus_u, minus_v) {
                    (false, false) => self.op(ADD, dt, u, v),
                    (false, true) => self.op(SUB, dt, u, v),
                    (true, false) => self.op(SUB, dt, v, u),
                    (true, true) => { let l = self.l[0]; self.op(ADD, l, u, v); self.op(NEG, dt, l, 0); }
                }
            }
        }
    }
    /// The coefficient `1 / register`: a division per component when there is one, a reciprocal when there are several.
    fn recip(&mut self, register: usize, components: usize) -> Coef {
        if components == 1 { return Coef::Div(register); }
        let (one, p) = (self.constant(1.0), self.p[0]);
        self.op(DIV, p, one, register);
        Coef::Mul(p)
    }

    /// The instruction with its result in `r`, then the tangent of the result for every component.
    /// The operands still hold their values afterwards unless `r` is one of them, which the caller
    /// allows only for the rules that never look at a value (MOV, ADD, SUB, NEG, SELECT).
    fn rule(&mut self, i: &Ins, r: usize, comps: &[Comp]) -> Result<(), String> {
        let op = i.op as i64;
        let (x, y) = if op == SELECT { (i.c as usize, i.d as usize) } else { (i.b as usize, i.c as usize) };
        let any_a = comps.iter().any(|c| c.0.is_some());
        let any_b = comps.iter().any(|c| c.1.is_some());
        let k = comps.len();
        let [p0, p1, p2] = self.p;
        let [l0, _] = self.l;
        let cb = self.cb;
        match op {
            SIN => self.body.push(ins(SINCOS, r, p0, x, 0, 0)),
            COS => self.body.push(ins(SINCOS, p0, r, x, 0, 0)),
            _ => self.body.push(Ins { a: r as i32, ..*i }),
        }
        if !any_a && !any_b {
            for c in comps { self.zero(c.2); }
            return Ok(());
        }
        let (ca, cb_coef): (Coef, Coef) = match op {
            MOV => (Coef::One, Coef::One),
            ADD => (Coef::One, Coef::One),
            SUB => (Coef::One, Coef::Neg),
            NEG => (Coef::Neg, Coef::One),
            MUL => (Coef::Mul(y), Coef::Mul(x)),
            DIV => {
                if !any_b {
                    (self.recip(y, k), Coef::One)
                } else if k == 1 {
                    // (a' - r·b') / b
                    let (at, bt, dt) = comps[0];
                    self.op(MUL, l0, r, bt.unwrap());
                    match at {
                        Some(at) => { self.op(SUB, l0, at, l0); self.op(DIV, dt, l0, y); }
                        None => { self.op(DIV, l0, l0, y); self.op(NEG, dt, l0, 0); }
                    }
                    return Ok(());
                } else {
                    let one = self.constant(1.0);
                    self.op(DIV, p0, one, y);
                    self.op(MUL, p1, r, p0);
                    (Coef::Mul(p0), Coef::NegMul(p1))
                }
            }
            MIN | MAX | SELECT => {
                // the tangent of whichever operand the instruction returns
                let zero = self.constant(0.0);
                let (condition, when_true, when_false) = match op {
                    MIN => { self.body.push(ins(LT, cb, y, x, 0, 0)); (cb, 1, 0) }
                    MAX => { self.body.push(ins(LT, cb, x, y, 0, 0)); (cb, 1, 0) }
                    _ => (i.b as usize, 0, 1),
                };
                for c in comps {
                    let side = [c.0.unwrap_or(zero), c.1.unwrap_or(zero)];
                    self.body.push(ins(SELECT, c.2, condition, side[when_true], side[when_false], 0));
                }
                return Ok(());
            }
            ABS => {
                let (one, minus_one) = (self.constant(1.0), self.constant(-1.0));
                self.body.push(ins(SIGNBIT, cb, x, 0, 0, 0));
                self.body.push(ins(SELECT, p0, cb, minus_one, one, 0));
                (Coef::Mul(p0), Coef::One)
            }
            SQRT => { let half = self.constant(0.5); self.op(DIV, p0, half, r); (Coef::Mul(p0), Coef::One) }
            SIN => (Coef::Mul(p0), Coef::One),
            COS => { self.op(NEG, p0, p0, 0); (Coef::Mul(p0), Coef::One) }
            TAN => { let one = self.constant(1.0); self.op(MUL, p0, r, r); self.op(ADD, p0, p0, one); (Coef::Mul(p0), Coef::One) }
            EXP => (Coef::Mul(r), Coef::One),
            EXPM1 => { self.op(EXP, p0, x, 0); (Coef::Mul(p0), Coef::One) }
            LOG => (self.recip(x, k), Coef::One),
            ATAN => { let one = self.constant(1.0); self.op(MUL, p0, x, x); self.op(ADD, p0, p0, one); (self.recip(p0, k), Coef::One) }
            ASIN | ACOS => {
                let one = self.constant(1.0);
                self.op(MUL, p0, x, x);
                self.op(SUB, p0, one, p0);
                self.op(SQRT, p0, p0, 0);
                if op == ACOS { self.op(NEG, p0, p0, 0); }
                (self.recip(p0, k), Coef::One)
            }
            SINH => { self.op(COSH, p0, x, 0); (Coef::Mul(p0), Coef::One) }
            COSH => { self.op(SINH, p0, x, 0); (Coef::Mul(p0), Coef::One) }
            TANH => { let one = self.constant(1.0); self.op(MUL, p0, r, r); self.op(SUB, p0, one, p0); (Coef::Mul(p0), Coef::One) }
            LOG10 => { let ln10 = self.constant(std::f64::consts::LN_10); self.op(MUL, p0, x, ln10); (self.recip(p0, k), Coef::One) }
            ATAN2 => {
                // atan2(x, y): d/dx = y / (x² + y²), d/dy = -x / (x² + y²)
                self.op(MUL, p0, x, x);
                self.op(MUL, p1, y, y);
                self.op(ADD, p2, p0, p1);
                if any_a { self.op(DIV, p0, y, p2); }
                if any_b { self.op(DIV, p1, x, p2); }
                (Coef::Mul(p0), Coef::NegMul(p1))
            }
            POW => {
                // d/dx = y·x^(y-1), d/dy = x^y·ln x
                if any_a {
                    let one = self.constant(1.0);
                    self.op(SUB, p0, y, one);
                    self.op(POW, p0, x, p0);
                    self.op(MUL, p0, p0, y);
                }
                if any_b { self.op(LOG, p1, x, 0); self.op(MUL, p1, p1, r); }
                (Coef::Mul(p0), Coef::Mul(p1))
            }
            HYPOT => {
                // x / r and y / r, and zero at the origin
                let zero = self.constant(0.0);
                self.body.push(ins(EQ, cb, r, zero, 0, 0));
                if any_a { self.op(DIV, p0, x, r); self.body.push(ins(SELECT, p0, cb, zero, p0, 0)); }
                if any_b { self.op(DIV, p1, y, r); self.body.push(ins(SELECT, p1, cb, zero, p1, 0)); }
                (Coef::Mul(p0), Coef::Mul(p1))
            }
            FMOD | REMAINDER => {
                // r = x - n·y with n an integer, constant near this point
                if any_b {
                    let half = self.constant(0.5);
                    self.op(SUB, p0, x, r);
                    self.op(DIV, p0, p0, y);
                    self.op(ADD, p0, p0, half);
                    self.op(FLOOR, p0, p0, 0);
                }
                (Coef::One, Coef::NegMul(p0))
            }
            _ => return Err(format!("no derivative rule for {}", name_of(i.op))),
        };
        for c in comps { self.lin(c, ca, cb_coef); }
        Ok(())
    }
}

/// Remove the copies the transform leaves between registers that are each assigned once: most
/// tangents of a sparse sum or of a MOV are another register's tangent unchanged, and a tangent
/// times one is the other factor. `own` is the first register the transform added; `early` marks
/// the original registers that some path reads before assigning. A function with a loop is left
/// alone, because there "assigned by one instruction" does not mean "assigned once".
fn forward_copies(code: &mut Vec<Ins>, registers: usize, own: usize, early: &[bool], has_parameter: bool, one: Option<usize>) {
    if code.iter().any(|i| i.op as i64 == LOOP) { return; }
    let mut writers = vec![0u32; registers];
    if has_parameter { writers[0] += 1; }
    for i in code.iter() {
        for &(k, kind) in i.writes() { if kind == 0 { writers[i.operands()[k as usize] as usize] += 1; } }
    }
    // without loops every read of a register comes after its assignment in program order, so one pass is enough
    let assigned_once = |r: usize| writers[r] == 1 && (r >= own || !early[r]);
    let mut alias: Vec<u32> = (0..registers as u32).collect();
    code.retain_mut(|i| {
        let mut values = i.operands();
        for &(k, kind) in i.reads() { if kind == 0 { values[k as usize] = alias[values[k as usize] as usize] as i32; } }
        *i = i.with(values);
        let source = match i.op as i64 {
            MOV => Some(i.b),
            MUL if Some(i.b as usize) == one => Some(i.c),
            MUL if Some(i.c as usize) == one => Some(i.b),
            SELECT if i.c == i.d => Some(i.c),
            _ => None,
        };
        if let Some(source) = source {
            let (x, y) = (i.a as usize, source as usize);
            if x >= own && assigned_once(x) && assigned_once(y) {
                alias[x] = y as u32;
                return false;
            }
        }
        true
    });
}

struct Derived {
    function: Function,
    /// the entries a derivative can be non-zero in; in Jacobian mode, the layout of the values
    pattern: Pattern,
}

fn derive(function: &Function, pool: &mut Vec<f64>, given: usize, n_in: usize, n_out: usize, mode: Mode) -> Result<Derived, String> {
    let name = &function.name;
    let wrap = |e: String| if e.starts_with(name.as_str()) { e } else { format!("{name}: {e}") };
    // with slots as inputs their tangents are in memory beside them, as the state's are
    let slot_tangents = match mode { Mode::Tangent(n_slot) => Some(n_slot), _ => None };
    let vars = Vars::with(function, n_in, n_out, slot_tangents.is_none())?;
    let smooth = dependence_on(function, &vars, false, false, if slot_tangents.is_some() { Slots::Any } else { Slots::Fixed }).map_err(wrap)?;
    let pattern = Pattern::from_sets(&smooth, &vars);
    let shapes: Vec<Shape> = function.code.iter().map(shape).collect::<Result<_, _>>().map_err(wrap)?;

    // `can`: the tangent components a variable can carry. One per state it depends on, or just one (the seed direction).
    let universe = if mode == Mode::Jacobian { n_in } else { 1 };
    let can = if mode == Mode::Jacobian { smooth.clone() } else {
        let mut one = Sets::new(vars.count, 1);
        for v in 0..vars.count { if !smooth.is_empty(v) { one.insert(v, 0); } }
        for j in 0..n_in { one.insert(vars.state(j), 0); }
        one
    };
    // `need`: the components that reach an output (or a written state), found backwards
    let mut need = Sets::new(vars.count, universe);
    if slot_tangents.is_some() && function.ret_kind == 1 {
        let all = can.get(vars.f(function.ret as i32)).to_vec();
        need.add(vars.f(function.ret as i32), &all, None);
    }
    loop {
        let mut changed = false;
        for (i, s) in function.code.iter().zip(&shapes).rev() {
            match s.kind {
                Kind::Pure if s.smooth => {
                    for d in s.fd {
                        if d < 0 { continue; }
                        let wanted = need.get(vars.f(d)).to_vec();
                        for r in s.fs { if r >= 0 { changed |= need.add(vars.f(r), &wanted, Some(can.get(vars.f(r)))); } }
                    }
                }
                Kind::Load | Kind::LoadX => {
                    let (space, first, length) = if s.kind == Kind::Load { (i.b, i.c as usize, 1) } else { (i.b, i.c as usize, i.d as usize) };
                    let wanted = need.get(vars.f(s.fd[0])).to_vec();
                    for index in first..first + length {
                        if let Some(cell) = vars.cell(space, index) { changed |= need.add(cell, &wanted, Some(can.get(cell))); }
                    }
                }
                Kind::Store | Kind::StoreX => {
                    let (space, first, length) = if s.kind == Kind::Store { (i.a, i.b as usize, 1) } else { (i.a, i.b as usize, i.c as usize) };
                    let value = vars.f(s.fs[0]);
                    if space == SLOTS && slot_tangents.is_none() {
                        for index in first..first + length {
                            let wanted = need.get(vars.cell(space, index).unwrap()).to_vec();
                            changed |= need.add(value, &wanted, Some(can.get(value)));
                        }
                    } else {
                        let all = can.get(value).to_vec();
                        changed |= need.add(value, &all, None);
                    }
                }
                _ => {}
            }
        }
        if !changed { break; }
    }
    // tangent registers: one per variable and component that is both possible and needed
    let mut b = Builder { given: given.min(pool.len()), pool, prologue: Vec::new(), body: Vec::new(), nf: function.nf, nb: function.nb + 1, constants: Vec::new(),
                          zero_index: 0, p: [0; 3], l: [0; 2], r: [0; 2], cb: function.nb, spare: Vec::new() };
    b.zero_index = crate::model::own_constant(b.pool, b.given, 0.0);
    b.p = [b.reg(), b.reg(), b.reg()];
    b.l = [b.reg(), b.reg()];
    b.r = [b.reg(), b.reg()];
    let mut tan: Vec<Vec<u32>> = Vec::with_capacity(vars.count);
    let mut first: Vec<usize> = Vec::with_capacity(vars.count);
    for v in 0..vars.count {
        let is_register = v < vars.nf;
        let is_shadowed_cell = v >= vars.nf + vars.nb && !(vars.state(0)..vars.state(0) + n_in).contains(&v);
        let members: Vec<u32> = if is_register || is_shadowed_cell {
            can.get(v).iter().zip(need.get(v)).enumerate()
                .flat_map(|(k, (c, n))| { let w = c & n; (0..64).filter(move |bit| w >> bit & 1 != 0).map(move |bit| (k * 64 + bit) as u32) }).collect()
        } else { Vec::new() };
        first.push(b.nf);
        b.nf += members.len();
        tan.push(members);
    }
    let at = |v: usize, component: u32| -> Option<usize> { tan[v].binary_search(&component).ok().map(|k| first[v] + k) };
    let seed = 0u32;

    let jacobian = mode == Mode::Jacobian;
    let refuse = |i: &Ins, why: &str| -> String { format!("{name}: cannot differentiate {} ({why})", name_of(i.op)) };
    // The tangent of an f64 result is stored where the function ends. So that every way out comes
    // by there, the body is one block and a RET inside it leaves that block.
    let result_tangent = slot_tangents.filter(|_| function.ret_kind == 1);
    let mut depth = 0usize;
    for (i, s) in function.code.iter().zip(&shapes) {
        match s.kind {
            Kind::Open => { depth += 1; b.body.push(*i); }
            Kind::End => { depth = depth.saturating_sub(1); b.body.push(*i); }
            Kind::Ret if result_tangent.is_some() => b.body.push(ins(BR, depth, 0, 0, 0, 0)),
            Kind::Pure if i.op as i64 == SINCOS => {
                let (d1, d2, x) = (i.a as usize, i.b as usize, i.c as usize);
                let (t1, t2) = (tan[d1].clone(), tan[d2].clone());
                if t1.is_empty() && t2.is_empty() {
                    b.body.push(*i);
                } else if d1 != x && d2 != x && d1 != d2 {
                    b.body.push(*i);
                    for (k, component) in t1.iter().enumerate() {
                        match at(x, *component) { Some(xt) => b.op(MUL, first[d1] + k, xt, d2), None => b.zero(first[d1] + k) }
                    }
                    if !t2.is_empty() {
                        let p = b.p[0];
                        b.op(NEG, p, d1, 0);
                        for (k, component) in t2.iter().enumerate() {
                            match at(x, *component) { Some(xt) => b.op(MUL, first[d2] + k, xt, p), None => b.zero(first[d2] + k) }
                        }
                    }
                } else {
                    // a destination is the argument (or the other destination): go through scratch registers
                    let [r1, r2] = b.r;
                    b.body.push(ins(SINCOS, r1, r2, x, 0, 0));
                    let p = b.p[0];
                    b.op(NEG, p, r1, 0);
                    let mut moves = Vec::new();
                    for (k, component) in t1.iter().enumerate() {
                        let scratch = b.spare(moves.len());
                        match at(x, *component) { Some(xt) => b.op(MUL, scratch, xt, r2), None => b.zero(scratch) }
                        moves.push((first[d1] + k, scratch));
                    }
                    for (k, component) in t2.iter().enumerate() {
                        let scratch = b.spare(moves.len());
                        match at(x, *component) { Some(xt) => b.op(MUL, scratch, xt, p), None => b.zero(scratch) }
                        moves.push((first[d2] + k, scratch));
                    }
                    b.op(MOV, d1, r1, 0);
                    b.op(MOV, d2, r2, 0);
                    for (register, scratch) in moves { b.op(MOV, register, scratch, 0); }
                }
            }
            Kind::Pure => {
                let d = s.fd[0];
                if d < 0 || tan[d as usize].is_empty() {
                    b.body.push(*i);
                    continue;
                }
                let d = d as usize;
                if !s.smooth {
                    b.body.push(*i);
                    for k in 0..tan[d].len() { b.zero(first[d] + k); }
                    continue;
                }
                let (x, y) = (s.fs[0], s.fs[1]);
                let mut comps: Vec<Comp> = tan[d].iter().enumerate().map(|(k, component)| {
                    (at(x as usize, *component), if y >= 0 { at(y as usize, *component) } else { None }, first[d] + k)
                }).collect();
                let overwrites = d as i32 == x || d as i32 == y;
                let value_free = matches!(i.op as i64, MOV | ADD | SUB | NEG | SELECT);
                if !overwrites || value_free {
                    b.rule(i, d, &comps).map_err(wrap)?;
                } else {
                    let r = b.r[0];
                    let finals: Vec<usize> = comps.iter().map(|c| c.2).collect();
                    for (k, c) in comps.iter_mut().enumerate() { c.2 = b.spare(k); }
                    b.rule(i, r, &comps).map_err(wrap)?;
                    b.op(MOV, d, r, 0);
                    for (k, register) in finals.into_iter().enumerate() { let scratch = b.spare(k); b.op(MOV, register, scratch, 0); }
                }
            }
            Kind::Load => {
                let (d, space, index) = (i.a as usize, i.b, i.c as usize);
                b.body.push(*i);
                for (k, component) in tan[d].iter().enumerate() {
                    let dt = first[d] + k;
                    if space == STATE && !jacobian {
                        b.body.push(ins(LOAD, dt, STATE as usize, n_in + index, 0, 0));
                    } else if let (SLOTS, Some(n_slot)) = (space, slot_tangents) {
                        b.body.push(ins(LOAD, dt, SLOTS as usize, n_slot + index, 0, 0));
                    } else if space == STATE {
                        if *component as usize == index { let one = b.constant(1.0); b.op(MOV, dt, one, 0); } else { b.zero(dt); }
                    } else {
                        match vars.cell(space, index).and_then(|cell| at(cell, *component)) { Some(shadow) => b.op(MOV, dt, shadow, 0), None => b.zero(dt) }
                    }
                }
            }
            Kind::Store => {
                let (space, index, value) = (i.a, i.b as usize, i.c as usize);
                b.body.push(*i);
                if space == STATE {
                    if jacobian { return Err(refuse(i, "the function writes the state, which the one-pass Jacobian does not support")); }
                    let source = match at(value, seed) { Some(t) => t, None => b.constant(0.0) };
                    b.body.push(ins(STORE, STATE as usize, n_in + index, source, 0, 0));
                    continue;
                }
                if let (SLOTS, Some(n_slot)) = (space, slot_tangents) {
                    let source = match at(value, seed) { Some(t) => t, None => b.constant(0.0) };
                    b.body.push(ins(STORE, SLOTS as usize, n_slot + index, source, 0, 0));
                }
                if space == OUT && !jacobian {
                    let source = match at(value, seed) { Some(t) => t, None => b.constant(0.0) };
                    b.body.push(ins(STORE, OUT as usize, n_out + index, source, 0, 0));
                } else if space == OUT {
                    for position in pattern.row_start[index]..pattern.row_start[index + 1] {
                        let source = match at(value, pattern.col[position] as u32) { Some(t) => t, None => b.constant(0.0) };
                        b.body.push(ins(STORE, OUT as usize, n_out + position, source, 0, 0));
                    }
                }
                // a cell the function reads back keeps its tangent in registers
                if let Some(cell) = vars.cell(space, index) {
                    for (k, component) in tan[cell].iter().enumerate() {
                        match at(value, *component) { Some(t) => b.op(MOV, first[cell] + k, t, 0), None => b.zero(first[cell] + k) }
                    }
                }
            }
            Kind::LoadX => {
                let (d, space, base, length, index) = (i.a as usize, i.b, i.c as usize, i.d as usize, i.e as usize);
                if let (SLOTS, Some(n_slot)) = (space, slot_tangents) {
                    // before the instruction itself, which may overwrite its index register
                    if !tan[d].is_empty() { b.body.push(ins(LOADX, first[d], SLOTS as usize, n_slot + base, length, index)); }
                    b.body.push(*i);
                } else if space != STATE {
                    if (base..base + length).any(|k| vars.cell(space, k).is_some_and(|cell| !tan[cell].is_empty())) {
                        return Err(refuse(i, "it reads, with a computed index, cells that the function has written state-dependent values to"));
                    }
                    b.body.push(*i);
                    for k in 0..tan[d].len() { b.zero(first[d] + k); }
                } else if !jacobian {
                    // before the instruction itself, which may overwrite its index register
                    if !tan[d].is_empty() { b.body.push(ins(LOADX, first[d], STATE as usize, n_in + base, length, index)); }
                    b.body.push(*i);
                } else {
                    if !tan[d].is_empty() {
                        let (one, zero, l0, cb) = (b.constant(1.0), b.constant(0.0), b.l[0], b.cb);
                        b.op(TRUNC, l0, index, 0);
                        for (k, component) in tan[d].clone().iter().enumerate() {
                            let j = *component as usize;
                            if j < base || j >= base + length { b.zero(first[d] + k); continue; }
                            let which = b.constant((j - base) as f64);
                            b.body.push(ins(EQ, cb, l0, which, 0, 0));
                            b.body.push(ins(SELECT, first[d] + k, cb, one, zero, 0));
                        }
                    }
                    b.body.push(*i);
                }
            }
            Kind::StoreX => {
                let (space, base, length, index, value) = (i.a, i.b as usize, i.c as usize, i.d as usize, i.e as usize);
                if (base..base + length).any(|k| space != STATE && vars.cell(space, k).is_some_and(|cell| !tan[cell].is_empty())) {
                    return Err(refuse(i, "it writes, with a computed index, cells whose state-dependent values the function reads back"));
                }
                if space == SLOTS && slot_tangents.is_none() {
                    b.body.push(*i);
                } else if !jacobian {
                    let source = match at(value, seed) { Some(t) => t, None => b.constant(0.0) };
                    b.body.push(*i);
                    let shift = match space { STATE => n_in, OUT => n_out, _ => slot_tangents.unwrap() };
                    b.body.push(ins(STOREX, space as usize, shift + base, length, index, source));
                } else {
                    if space == STATE { return Err(refuse(i, "the function writes the state, which the one-pass Jacobian does not support")); }
                    if (base..base + length).any(|k| !pattern.row(k).is_empty()) {
                        return Err(refuse(i, "the one-pass Jacobian cannot place the derivatives of an output chosen by a computed index"));
                    }
                    b.body.push(*i);
                }
            }
            _ => b.body.push(*i),
        }
    }

    // set-up that runs once per call: constants, and zero for every tangent that might be read or left unwritten
    let zero = b.constant(0.0);
    let facts = assigned(function, n_out).map_err(wrap)?;
    let zero_index = b.zero_index;
    for v in 0..vars.count {
        let early = if v < vars.nf { facts.read_early[v] } else { true };
        if early { for k in 0..tan[v].len() { b.prologue.push(ins(CONST, first[v] + k, zero_index, 0, 0, 0)); } }
    }
    for index in 0..n_out {
        if facts.out_stored[index] { continue; }
        if jacobian {
            for position in pattern.row_start[index]..pattern.row_start[index + 1] { b.prologue.push(ins(STORE, OUT as usize, n_out + position, zero, 0, 0)); }
        } else {
            b.prologue.push(ins(STORE, OUT as usize, n_out + index, zero, 0, 0));
        }
    }
    if let Some(n_slot) = slot_tangents {
        // the seed of the time, after the zeros above
        if !function.params.is_empty() {
            if let Some(register) = at(vars.f(0), seed) { b.prologue.push(ins(LOAD, register, SLOTS as usize, 2 * n_slot, 0, 0)); }
        }
    }
    let mut code = std::mem::take(&mut b.prologue);
    if let Some(n_slot) = result_tangent {
        code.push(ins(BLOCK, 0, 0, 0, 0, 0));
        code.append(&mut b.body);
        code.push(ins(END, 0, 0, 0, 0, 0));
        let source = match at(vars.f(function.ret as i32), seed) { Some(t) => t, None => zero };
        code.push(ins(STORE, SLOTS as usize, 2 * n_slot + 1, source, 0, 0));
    }
    code.append(&mut b.body);
    let one = b.constants.iter().find(|(bits, _)| *bits == 1.0f64.to_bits()).map(|(_, register)| *register);
    forward_copies(&mut code, b.nf, function.nf, &facts.read_early, !function.params.is_empty(), one);
    let derived_name = format!("{name}.{}", match mode { Mode::Jacobian => "jacobian", Mode::Jvp => "jvp", Mode::Tangent(_) => "tangent" });
    link(&derived_name, &mut code)?;
    Ok(Derived {
        function: Function { name: derived_name, params: function.params.clone(), nf: b.nf, nv: 0, made: false, nb: b.nb, ret_kind: function.ret_kind, ret: function.ret, code },
        pattern,
    })
}

/// The function and its whole Jacobian in one pass: the result reads `[y (n_in)]` from the state
/// space and writes `[f (n_out), values]` to the output space, the values being the entries of the
/// returned pattern in row-compressed order. Errors on a function that writes the state or stores
/// a state-dependent output through a computed index.
pub fn jacobian(function: &Function, pool: &mut Vec<f64>, given: usize, n_in: usize, n_out: usize) -> Result<(Function, Pattern), String> {
    let derived = derive(function, pool, given, n_in, n_out, Mode::Jacobian)?;
    Ok((derived.function, derived.pattern))
}

/// The function and its tangent for one direction in everything it reads and writes, in one pass:
/// the time, the state, the slots, the output and an f64 result. The derived function reads
/// `[y (n_state), seed (n_state)]` from the state space and `[slots (n_slot), seed (n_slot), seed
/// of the time]` from the slots, and writes the tangent of whatever the function writes beside it:
/// of a slot at `n_slot + index`, of a state at `n_state + index`, of an output at `n_out +
/// index`, and of an f64 result at slot `2 n_slot + 1`. What the function leaves alone keeps its
/// seed, so the three memories after the call are the tangent of the model's memories after it.
/// Values and control flow are those of the function itself, bit for bit.
pub fn tangent(function: &Function, pool: &mut Vec<f64>, given: usize, n_state: usize, n_out: usize, n_slot: usize) -> Result<Function, String> {
    Ok(derive(function, pool, given, n_state, n_out, Mode::Tangent(n_slot))?.function)
}

/// Something a function writes.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Cell { Slot(usize), State(usize), Out(usize), Result }

/// What each thing a function writes can depend on through arithmetic (the dependence a
/// derivative follows; conditions are not followed).
pub struct Flow {
    n_state: usize,
    /// per cell the function writes: the members its value can depend on. A member is a state
    /// (`0..n_state`), the time (`n_state`) or a slot (after those).
    pub writes: Vec<(Cell, Vec<u32>)>,
}

impl Flow {
    /// The slot a member stands for, if it is one.
    pub fn slot(&self, member: u32) -> Option<usize> { (member as usize).checked_sub(self.n_state + 1) }
}

/// The flow of one function with `n_state` states, `n_out` outputs and `n_slot` slots.
pub fn flow(function: &Function, n_state: usize, n_out: usize, n_slot: usize) -> Result<Flow, String> {
    let vars = Vars::new(function, n_state, n_out)?;
    let sets = dependence_on(function, &vars, false, false, Slots::Each(n_slot))?;
    let mut writes: Vec<(Cell, Vec<u32>)> = vars.slot.iter().map(|(&slot, &variable)| (Cell::Slot(slot), sets.members(variable))).collect();
    writes.extend((0..n_state).map(|j| (Cell::State(j), sets.members(vars.state(j)))));
    writes.extend((0..n_out).map(|i| (Cell::Out(i), sets.members(vars.out(i)))));
    if function.ret_kind == 1 { writes.push((Cell::Result, sets.members(vars.f(function.ret as i32)))); }
    writes.retain(|(_, members)| !members.is_empty());
    writes.sort();
    Ok(Flow { n_state, writes })
}

/// What an output of a function can vary with, besides the slots.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Varies {
    /// with nothing: the value is fixed until a slot changes
    Never,
    /// with the time parameter only
    WithTime,
    /// with the state (and possibly the time)
    WithState,
}

/// For each of the first `n_out` outputs of `function`, what its value can vary with (any kind of
/// dependence, conditions included). Applied to a one-pass Jacobian function with `n_out` set to
/// all its outputs, the entries after the first few say which Jacobian values need recomputing
/// when only the state has moved.
pub fn varies(function: &Function, n_in: usize, n_out: usize) -> Result<Vec<Varies>, String> {
    let vars = Vars::new(function, n_in, n_out)?;
    let sets = dependence(function, &vars, true, true)?;
    Ok((0..n_out).map(|i| {
        let members = sets.members(vars.out(i));
        if members.iter().any(|j| (*j as usize) < n_in) { Varies::WithState } else if members.is_empty() { Varies::Never } else { Varies::WithTime }
    }).collect())
}

// ------------------------------------------------------------------------------------------------
// a function's Jacobian, ready to evaluate

/// The Jacobian of one model function by column groups, for a function whose whole Jacobian
/// cannot be had in one pass: its product function and the buffers to run it. Create it before
/// the executors: it appends the function to the model.
pub struct Jacobian {
    n_in: usize,
    n_out: usize,
    /// the product function: reads `[y (n_in), seed (n_in)]` from the state space and writes
    /// `[f (n_out), J·seed (n_out)]` to the output space. A function that writes the state
    /// writes the tangent of what it wrote over the seed.
    pub jvp_fid: usize,
    /// every way an output can depend on a state: the layout of `compressed`
    pub pattern: Pattern,
    seeds: Vec<f64>,
    /// per group: (row, position in the values)
    by_colour: Vec<Vec<(u32, u32)>>,
    point: Vec<f64>,
    out: Vec<f64>,
    values: Vec<f64>,
}

impl Jacobian {
    /// Differentiate `model.functions[fid]` as a function of `n_in` states with `n_out` outputs.
    /// Constants the rules need are appended to the model's. LOADX and STOREX are differentiated
    /// when they address the state or the output, and when they address slots that carry no
    /// tangent; otherwise this returns an error.
    pub fn new(model: &mut Model, fid: usize, n_in: usize, n_out: usize) -> Result<Jacobian, String> {
        let function = &model.functions[fid];
        let pattern = pattern(function, n_in, n_out, true)?;
        crate::par::mark("stiff: pattern");
        let colouring = colour(&pattern);
        crate::par::mark("stiff: colouring");
        let derived = derive(function, &mut model.pool, model.given, n_in, n_out, Mode::Jvp)?;
        crate::par::mark("stiff: product function");
        model.functions.push(derived.function);
        let mut seeds = vec![0.0; colouring.count * n_in];
        let mut by_colour = vec![Vec::new(); colouring.count];
        for j in 0..n_in { seeds[colouring.colour[j] * n_in + j] = 1.0; }
        for i in 0..n_out {
            for p in pattern.row_start[i]..pattern.row_start[i + 1] { by_colour[colouring.colour[pattern.col[p]]].push((i as u32, p as u32)); }
        }
        Ok(Jacobian {
            n_in, n_out, jvp_fid: model.functions.len() - 1, seeds, by_colour,
            point: vec![0.0; 2 * n_in], out: vec![0.0; 2 * n_out], values: vec![0.0; pattern.nonzeros()], pattern,
        })
    }

    /// What the stiffness engine needs of `evaluate` where its whole Jacobian can be had in one
    /// pass: that function (added to the model), its pattern, and which entries vary. None where
    /// it cannot be, with the model as it was: `new` then says whether the function can be
    /// differentiated at all.
    pub fn in_one_pass(model: &mut Model) -> Result<Option<(usize, Pattern, Vec<Varies>)>, String> {
        let (function, n) = (&model.functions[model.entry.evaluate], model.n_state);
        let constants = model.pool.len();
        let Ok((derived, smooth)) = jacobian(function, &mut model.pool, model.given, n, n) else {
            model.pool.truncate(constants);
            return Ok(None);
        };
        crate::par::mark("stiff: Jacobian function");
        let entry_varies = varies(&derived, n, n + smooth.nonzeros())?.split_off(n);
        model.functions.push(derived);
        Ok(Some((model.functions.len() - 1, smooth, entry_varies)))
    }

    /// The Jacobian from one run of the product function per column group; values in the order
    /// of `self.pattern`.
    pub fn compressed<E: Exec>(&mut self, model: &Model, exec: &mut E, t: f64, slots: &mut [f64], y: &[f64]) -> &[f64] {
        let (n_in, n_out) = (self.n_in, self.n_out);
        self.point[..n_in].copy_from_slice(&y[..n_in]);
        for (c, entries) in self.by_colour.iter().enumerate() {
            self.point[n_in..].copy_from_slice(&self.seeds[c * n_in..(c + 1) * n_in]);
            exec.call(model, self.jvp_fid, t, slots, &mut self.point, &mut self.out);
            for &(row, position) in entries { self.values[position as usize] = self.out[n_out + row as usize]; }
        }
        &self.values
    }
}

#[cfg(test)]
#[path = "ad/tests.rs"] // (said in full: this file is named by its path in `prep.rs`, and its modules are then looked for beside it)
mod tests;
