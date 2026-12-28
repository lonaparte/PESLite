//! Pairing of isomorphic scalar computations into two-lane vector instructions (SLP vectorization).
//!
//! The translator lowers complex arithmetic to two scalar chains, one for the real and one for the
//! imaginary part, and stores a complex state as two adjacent f64. This pass finds pairs of scalar
//! instructions that do the same operation on the two parts and replaces each pair by one vector
//! instruction (`VLOAD` … `VSELECT` in `ops`). A lane computes exactly what the scalar instruction
//! computed (the same IEEE operation on the same operands in the same order), so results do not change.
//!
//! How it works, per function:
//!
//! 0. *Conditionals joined.* `IF c … END` directly followed by `IF c … END` on the same bool register
//!    becomes one IF with the bodies one after the other (the translator emits the real and the
//!    imaginary part of a conditional quantity as two such IFs), unless the first assigns `c` or
//!    branches to its own end.
//! 1. *Regions and values.* A region is a maximal run, in one arm of a construct, of instructions
//!    without control flow and of whole nested constructs that are closed: nothing branches out of
//!    them and nothing in them can stop the model (RET, TRAP, LOADX, STOREX). Control enters a region
//!    at its first item and leaves it after its last, so its items may be reordered as far as their
//!    dependencies allow; a closed construct is one item, never taken apart, that reads and may
//!    write whatever its instructions read and write. Every read of an f64 register is resolved,
//!    where possible, to the instruction that computed the value it sees: the last write of the
//!    register earlier in the same region (if no construct in between may write it), or the
//!    register's only assignment in the function when that assignment structurally dominates the
//!    read. MOVs are looked through. A read that cannot be resolved is "opaque": it just reads its
//!    register.
//! 2. *Candidates.* Seeds are stores to, and loads of, two adjacent elements of one memory space in
//!    one region. From a pair of instructions the pass grows backwards through the operands (the two
//!    instructions that computed a pair of operands) and forwards through the users of the two
//!    results (two users that do the same thing with lane 0 and lane 1). Sums of products all look
//!    alike, so two instructions are only paired on evidence that they are the two parts of one
//!    quantity (`Pass::evidence`). Both instructions of a pair are always in the same region.
//! 3. *Legality.* Within a region, an item may only move relative to another if they are independent.
//!    The pass builds the region's dependency graph (register def-use, anti- and output
//!    dependencies, since registers are reassigned; loads and stores of the same element; a closed
//!    construct is a node like an instruction), merges the two instructions of each pair into one
//!    node and sorts topologically. A cycle means a pair cannot be brought together: one pair on the
//!    cycle is dissolved and the sort repeated. The emitted order is that topological order, so
//!    every dependency of the original order is kept.
//! 4. *Profit.* A pair saves one instruction; it costs an instruction for each operand that has to be
//!    put together from scalars (`VPACK`), from two constants (`VCONST`), or lane-swapped (`VSWAP`),
//!    and one `VEXTRACT` for each lane that a scalar instruction still reads. Pairs whose removal does
//!    not make the function more expensive are removed until none is left, then whole connected
//!    groups that do not pay. A function in which nothing pays is left exactly as it was.
//! 5. *Emission.* Vector registers are new and assigned once. A vector made in one region is used in
//!    another only if the first dominates the second. After a pair, each lane is extracted into the
//!    register the scalar instruction wrote; a final sweep removes every instruction whose results
//!    nothing reads (the extracts, MOVs and constants that pairing made dead).
//!
//! What must hold for the result to be right is steps 1, 3 and 5; steps 2 and 4 only decide how good
//! it is. `bin/vecfuzz.rs` tests the pass against the interpreter on random functions.
//!
//! Math calls are never paired. The other passes (`opt`, `ad`) do not know vector instructions: run
//! this last. `pair` leaves a function that already contains vector instructions untouched.

use crate::model::{Function, Ins, Model, link};
use crate::ops::*;
use std::cmp::Reverse;
use std::collections::BinaryHeap;

const NONE: u32 = u32::MAX;
const MULTI: u32 = u32::MAX - 1;
/// How many operands down two instructions are compared before they are paired.
const DEPTH: u32 = 3;

/// What the pass may do.
#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// May two loads of adjacent slots (memory space 0) become one vector load.
    pub slot_loads: bool,
    /// May two stores to adjacent slots become one vector store.
    pub slot_stores: bool,
    /// May the operands of one lane of an ADD or MUL be exchanged to line the pair up. The sum or product is
    /// the same number; only which NaN comes out when both operands are NaN could differ.
    pub commute: bool,
    /// Costs, in quarters of an instruction: a VPACK of two scalars, of one scalar twice, a VCONST, a VSWAP,
    /// a VEXTRACT.
    pub cost: [i32; 5],
    /// How sure the pass must be that two instructions belong together before it pairs them on the strength
    /// of their users alone: 2 (see `Pass::evidence`), or less to try more pairs. What is tried decides how
    /// good the result is, never whether it is right; the differential test runs with 0 as well.
    pub evidence: i32,
    /// Two instructions that share one operand exactly (the same value, the same constant, the two lanes of
    /// one vector) count as possibly belonging together even when their other operands cannot be paired.
    /// Without it, a step that two chains have in common is paired along the wrong axis when its inputs
    /// differ in shape, and the result has to be taken apart and put together again.
    pub shared: bool,
}

impl Default for Options {
    fn default() -> Options {
        Options { slot_loads: true, slot_stores: true, commute: false, cost: [4, 4, 2, 4, 4], evidence: 2, shared: true }
    }
}

impl Options {
    /// The pass as it was before `shared` (for measuring what that gained).
    pub fn first_round() -> Options {
        Options { shared: false, ..Options::default() }
    }
}

/// What `pair_with` did to one function.
#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    /// instructions before and after
    pub before: usize,
    pub after: usize,
    /// scalar instructions replaced by vector instructions (two per pair)
    pub paired: usize,
    /// pairs found, pairs that could not be brought together, pairs that did not pay
    pub candidates: usize,
    pub dissolved: usize,
    pub pruned: usize,
    /// instructions added around the pairs
    pub packs: usize,
    pub constants: usize,
    pub swaps: usize,
    pub extracts: usize,
    /// vector loads and stores among the pairs
    pub loads: usize,
    pub stores: usize,
    /// conditionals joined to the one before
    pub joined: usize,
}

/// Pair what can be paired in one function; the number of scalar instructions replaced.
pub fn pair(function: &mut Function) -> usize { pair_with(function, &Options::default()).paired }

/// Run `pair` on the functions of the stepping loop. Call it last, after `opt::optimize` and
/// after any derived functions were made: the other passes do not know vector instructions.
pub fn pair_model(model: &mut Model) -> usize {
    pair_model_with(model, &Options::default()).iter().map(|s| s.paired).sum()
}

/// `pair_model` with options; what was done to each function (untouched ones report nothing paired).
pub fn pair_model_with(model: &mut Model, options: &Options) -> Vec<Stats> {
    let mut options = *options;
    // `sim::Work` finds out which functions write slots that the cached parts of a split derivative read by
    // looking for LOAD and STORE on space 0: keep those scalar while the derivative is split.
    if model.entry.stage.is_some() {
        options.slot_loads = false;
        options.slot_stores = false;
    }
    // set-up and topology-change functions run a few times: not worth the pass
    let entry = &model.entry;
    // the scalar copy of the derivative and what the stepping loop never calls stay as they are
    let never: Vec<usize> = entry.scalar.into_iter().chain(entry.idle.iter().copied()).collect();
    let cold: Vec<usize> = [entry.init].into_iter().chain((entry.reconcile >= 0).then_some(entry.reconcile as usize)).chain(entry.actions.iter().copied()).collect();
    // the functions are paired independently of each other: on several threads
    crate::par::map(model.functions.iter_mut().enumerate(), || (), |_, (fid, function)| {
        // (`jit` also takes a function of more than 100 000 instructions for cold, and may then hand a copy of it
        // to the scalar optimizer)
        if cold.contains(&fid) || function.code.len() > 100_000 || never.contains(&fid) { return Stats { before: function.code.len(), after: function.code.len(), ..Stats::default() }; }
        pair_with(function, &options)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind { Load, Store, Binary, Unary, Select }

fn kind(op: i64) -> Option<Kind> {
    match op {
        LOAD => Some(Kind::Load),
        STORE => Some(Kind::Store),
        ADD | SUB | MUL | DIV | MIN | MAX => Some(Kind::Binary),
        NEG | ABS | SQRT => Some(Kind::Unary),
        SELECT => Some(Kind::Select),
        _ => None,
    }
}

fn vector_op(op: i64) -> i64 {
    match op {
        LOAD => VLOAD, STORE => VSTORE, ADD => VADD, SUB => VSUB, MUL => VMUL, DIV => VDIV, MIN => VMIN, MAX => VMAX,
        NEG => VNEG, ABS => VABS, SQRT => VSQRT, SELECT => VSELECT,
        other => unreachable!("no vector form of {other}"),
    }
}

/// Instructions that are not plain items of a region: control flow, and what can stop the model.
fn barrier(op: i64) -> bool {
    matches!(op, IF | ELSE | END | BLOCK | LOOP | BR | BRIF | RET | TRAP | LOADX | STOREX)
}

/// The one sort of this pass, so that there is one copy of the sorting code: ascending, repeats removed.
#[inline(never)]
fn sorted(list: &mut Vec<u64>) {
    list.sort_unstable();
    list.dedup();
}

/// A register as a key: f64 register r is 2r, bool register r is 2r + 1.
fn f_key(r: i32) -> u64 { 2 * r as u64 }
fn b_key(r: i32) -> u64 { 2 * r as u64 + 1 }
/// A memory element as a key; the element after it has the next key.
fn element_key(space: i32, index: i32) -> u64 { (space as u64) << 32 | index as u32 as u64 }

/// What a closed construct reads and may write: registers and memory elements as keys. The lists are as
/// the instructions gave them until `tidy` sorts them and removes the repeats, which is done for the
/// constructs whose lists are read in order (see `Pass::dependencies`): sorting all of them costs more than
/// the rest of the analysis.
#[derive(Default, Clone)]
struct Summary {
    reads: Vec<u64>,
    writes: Vec<u64>,
    loads: Vec<u64>,
    stores: Vec<u64>,
}

impl Summary {
    fn tidy(&mut self) {
        for list in [&mut self.reads, &mut self.writes, &mut self.loads, &mut self.stores] { sorted(list); }
    }
    fn absorb(&mut self, other: &Summary) {
        self.reads.extend_from_slice(&other.reads);
        self.writes.extend_from_slice(&other.writes);
        self.loads.extend_from_slice(&other.loads);
        self.stores.extend_from_slice(&other.stores);
    }
}

/// Step 0: join each IF with the IFs on the same condition that directly follow it. Returns the new code
/// and how many IFs were joined to the one before; None if there is nothing to join.
fn join_conditionals(code: &[Ins]) -> Option<(Vec<Ins>, usize)> {
    let n = code.len();
    // where each construct ends and where an IF has its ELSE
    let mut end_of = vec![NONE; n];
    let mut else_of = vec![NONE; n];
    let mut open: Vec<usize> = Vec::new();
    let mut deepest = 0;
    let mut any = false;
    for (index, i) in code.iter().enumerate() {
        match i.op as i64 {
            IF | BLOCK | LOOP => { open.push(index); deepest = deepest.max(open.len()); }
            ELSE => else_of[*open.last()?] = index as u32,
            END => {
                let start = open.pop()?;
                end_of[start] = index as u32;
                any |= code[start].op as i64 == IF && code.get(index + 1).is_some_and(|next| next.op as i64 == IF && next.a == code[start].a);
            }
            _ => {}
        }
    }
    if !open.is_empty() || !any || deepest > 200 { return None; }
    // An IF may take the next one in if it leaves the condition alone and never branches to its own end
    // (such a branch would skip the second body too).
    let takes_next = |start: usize| -> bool {
        let condition = code[start].a;
        let mut level = 0i32; // constructs open inside the IF
        for i in &code[start + 1..end_of[start] as usize] {
            let op = i.op as i64;
            match op {
                IF | BLOCK | LOOP => level += 1,
                END => level -= 1,
                BR | BRIF => if i.a == level { return false; },
                _ => {}
            }
            let values = operands(i);
            if ROLES[i.op as usize].bytes().enumerate().any(|(k, role)| role == b'B' && values[k] == condition) { return false; }
        }
        true
    };
    fn rewrite(code: &[Ins], end_of: &[u32], else_of: &[u32], takes_next: &dyn Fn(usize) -> bool, from: usize, to: usize, out: &mut Vec<Ins>, joined: &mut usize) {
        let mut p = from;
        while p < to {
            let op = code[p].op as i64;
            if op == IF {
                let mut chain = vec![p];
                loop {
                    let last = *chain.last().unwrap();
                    let next = end_of[last] as usize + 1;
                    if next < to && code[next].op as i64 == IF && code[next].a == code[p].a && takes_next(last) { chain.push(next); } else { break; }
                }
                *joined += chain.len() - 1;
                out.push(code[p]);
                for &c in &chain {
                    let stop = if else_of[c] != NONE { else_of[c] } else { end_of[c] } as usize;
                    rewrite(code, end_of, else_of, takes_next, c + 1, stop, out, joined);
                }
                if let Some(&with_else) = chain.iter().find(|&&c| else_of[c] != NONE) {
                    out.push(code[else_of[with_else] as usize]);
                    for &c in &chain {
                        if else_of[c] != NONE { rewrite(code, end_of, else_of, takes_next, else_of[c] as usize + 1, end_of[c] as usize, out, joined); }
                    }
                }
                let last = *chain.last().unwrap();
                out.push(code[end_of[last] as usize]);
                p = end_of[last] as usize + 1;
            } else if op == BLOCK || op == LOOP {
                out.push(code[p]);
                rewrite(code, end_of, else_of, takes_next, p + 1, end_of[p] as usize, out, joined);
                out.push(code[end_of[p] as usize]);
                p = end_of[p] as usize + 1;
            } else {
                out.push(code[p]);
                p += 1;
            }
        }
    }
    let mut out = Vec::with_capacity(n);
    let mut joined = 0;
    rewrite(code, &end_of, &else_of, &takes_next, 0, n, &mut out, &mut joined);
    (joined > 0).then_some((out, joined))
}

fn operands(i: &Ins) -> [i32; 5] { [i.a, i.b, i.c, i.d, i.e] }

fn ins(op: i64, a: i32, b: i32, c: i32, d: i32) -> Ins { Ins { op: op as u8, a, b, c, d, e: 0, target: 0 } }

/// Two instructions made one: `lane[k]` is the position of the instruction whose result is lane k.
#[derive(Clone, Copy)]
struct Pack {
    lane: [u32; 2],
    /// the operands of lane 1 are exchanged (ADD, MUL)
    flip: bool,
    alive: bool,
}

/// Where a vector operand comes from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Arg {
    /// the result of a pair, as it is
    Vec(u32),
    /// the result of a pair, lanes exchanged
    Swap(u32),
    /// two constants of the pool
    Const(i32, i32),
    /// two scalar values named by the instructions that computed them, each in a register assigned only once
    Gather(u32, u32),
    /// the two registers the scalar instructions read
    Inline,
}

struct Pass<'a> {
    code: &'a [Ins],
    options: Options,
    /// per position: the region it is an item of (a plain instruction, or the first instruction of a closed
    /// construct), NONE for the others
    region: Vec<u32>,
    /// per region: first position and one past the last
    regions: Vec<(u32, u32)>,
    /// per region: its items, each a first and a last position (the same for a plain instruction)
    items: Vec<Vec<(u32, u32)>>,
    /// per position that is an item: its index among the items of its region
    slot: Vec<u32>,
    /// per position: the region whose first item starts here
    first: Vec<u32>,
    /// per closed construct: what it reads and may write; and per position, the construct that starts there
    summaries: Vec<Summary>,
    summary_at: Vec<u32>,
    /// per position: the innermost construct arm it is in (numbered in preorder), and per arm its last descendant
    arm: Vec<u32>,
    arm_last: Vec<u32>,
    /// per f64 register: the position of its only assignment, NONE without one, MULTI otherwise
    fdef: Vec<u32>,
    /// per position that assigns one f64 register: the position whose value it is (its own, unless it is a
    /// MOV of a resolved value); NONE for others
    val: Vec<u32>,
    /// per position and operand: for a read of an f64 / bool register, the position that computed the value
    rf: Vec<[u32; 5]>,
    rb: Vec<[u32; 5]>,
    /// the reads resolved to each value (a position), MOVs that only pass it on excluded: as (position,
    /// operand), those of one value side by side from where `user_start` says, in the order of the code
    user_list: Vec<(u32, u8)>,
    user_start: Vec<u32>,
    /// per position (as a value): something may read it from a register without being among `users`
    opaque: Vec<bool>,
    /// per bool register: the positions that assign it, ascending
    bwrites: Vec<Vec<u32>>,
    packs: Vec<Pack>,
    /// per position: the pair it belongs to
    pack_of: Vec<u32>,
}

impl<'a> Pass<'a> {
    /// The analysis of step 1; None if the function is not well formed.
    fn new(code: &'a [Ins], function: &Function, options: &Options) -> Option<Pass<'a>> {
        let n = code.len();
        let (nf, nb) = (function.nf, function.nb);
        // which constructs are closed, where they end, and what they read and write
        let mut end_of = vec![NONE; n];
        let mut closed = vec![false; n];
        let mut summaries: Vec<Summary> = Vec::new();
        let mut summary_at = vec![NONE; n];
        {
            let mut open: Vec<(usize, bool, Summary)> = Vec::new(); // first instruction, still closed, summary so far
            for (index, i) in code.iter().enumerate() {
                let op = i.op as i64;
                if matches!(op, IF | BLOCK | LOOP) { open.push((index, true, Summary::default())); }
                match op {
                    RET | TRAP | LOADX | STOREX => for frame in open.iter_mut() { frame.1 = false; },
                    BR | BRIF => {
                        // every construct the branch leaves
                        let target = open.len().checked_sub(1 + i.a as usize)?;
                        for frame in open[target + 1..].iter_mut() { frame.1 = false; }
                    }
                    _ => {}
                }
                if let Some(frame) = open.last_mut() {
                    let values = operands(i);
                    for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                        match role {
                            b'f' => frame.2.reads.push(f_key(values[k])),
                            b'b' => frame.2.reads.push(b_key(values[k])),
                            b'F' => frame.2.writes.push(f_key(values[k])),
                            b'B' => frame.2.writes.push(b_key(values[k])),
                            _ => {}
                        }
                    }
                    if op == LOAD { frame.2.loads.push(element_key(i.b, i.c)); }
                    if op == STORE { frame.2.stores.push(element_key(i.a, i.b)); }
                }
                if op == END {
                    let (start, is_closed, summary) = open.pop()?;
                    end_of[start] = index as u32;
                    closed[start] = is_closed;
                    if let Some(parent) = open.last_mut() { parent.2.absorb(&summary); }
                    if is_closed { summary_at[start] = summaries.len() as u32; summaries.push(summary); }
                }
            }
            if !open.is_empty() { return None; }
        }
        // regions and arms
        let mut region = vec![NONE; n];
        let mut regions: Vec<(u32, u32)> = Vec::new();
        let mut items: Vec<Vec<(u32, u32)>> = Vec::new();
        let mut slot = vec![NONE; n];
        let mut first = vec![NONE; n];
        let mut arm = vec![0u32; n];
        let mut arm_last = vec![0u32];
        let mut stack = vec![0u32];
        let mut current = vec![NONE]; // per open arm: the region being built in it
        for (index, i) in code.iter().enumerate() {
            let op = i.op as i64;
            let is_item = !barrier(op) || (matches!(op, IF | BLOCK | LOOP) && closed[index]);
            if is_item {
                let here = current.last_mut()?;
                if *here == NONE {
                    *here = regions.len() as u32;
                    regions.push((index as u32, index as u32));
                    items.push(Vec::new());
                    first[index] = *here;
                }
                let r = *here as usize;
                let last = if barrier(op) { end_of[index] } else { index as u32 };
                region[index] = r as u32;
                slot[index] = items[r].len() as u32;
                items[r].push((index as u32, last));
                regions[r].1 = last + 1;
            } else if !matches!(op, END) {
                // what is not an item ends the region of its arm (an END belongs to the construct it closes)
                *current.last_mut()? = NONE;
            }
            match op {
                IF | BLOCK | LOOP => {
                    arm[index] = *stack.last()?;
                    stack.push(arm_last.len() as u32);
                    arm_last.push(0);
                    current.push(NONE);
                }
                ELSE => {
                    let ended = stack.pop()?;
                    arm_last[ended as usize] = arm_last.len() as u32 - 1;
                    arm[index] = *stack.last()?;
                    stack.push(arm_last.len() as u32);
                    arm_last.push(0);
                }
                END => {
                    let ended = stack.pop()?;
                    arm_last[ended as usize] = arm_last.len() as u32 - 1;
                    arm[index] = *stack.last()?;
                    current.pop()?;
                }
                _ => arm[index] = *stack.last()?,
            }
        }
        if stack.len() != 1 { return None; }
        arm_last[0] = arm_last.len() as u32 - 1;

        // assignments per register; parameters arrive in the first registers of their kind
        let mut fdef = vec![NONE; nf];
        let mut bdef = vec![NONE; nb];
        let mut bwrites: Vec<Vec<u32>> = vec![Vec::new(); nb];
        let parameters_b = function.params.iter().filter(|&&p| p == b'b').count();
        let parameters_f = function.params.len() - parameters_b;
        for r in 0..parameters_f.min(nf) { fdef[r] = MULTI; }
        for r in 0..parameters_b.min(nb) { bdef[r] = MULTI; }
        for (index, i) in code.iter().enumerate() {
            let values = operands(i);
            for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                let r = values[k] as usize;
                match role {
                    b'F' => { if r >= nf { return None; } fdef[r] = if fdef[r] == NONE { index as u32 } else { MULTI }; }
                    b'B' => { if r >= nb { return None; } bdef[r] = if bdef[r] == NONE { index as u32 } else { MULTI }; bwrites[r].push(index as u32); }
                    b'f' => if r >= nf { return None; },
                    b'b' => if r >= nb { return None; },
                    _ => {}
                }
            }
        }

        let mut pass = Pass {
            code, options: *options, region, regions, items, slot, first, summaries, summary_at, arm, arm_last, fdef, val: vec![NONE; n], rf: vec![[NONE; 5]; n], rb: vec![[NONE; 5]; n],
            user_list: Vec::new(), user_start: vec![0; n + 1], opaque: vec![false; n], bwrites, packs: Vec::new(), pack_of: vec![NONE; n],
        };

        // resolve every read: one pass in order, remembering the last write of each register in the region
        let mut last_f = vec![(NONE, NONE); nf]; // (region, position)
        let mut last_b = vec![(NONE, NONE); nb];
        let mut bval = vec![NONE; n];
        let mut later = vec![false; n]; // the register this position assigns is assigned again in the region
        let mut observed = vec![false; n]; // a construct that follows in the region reads the register this position assigned
        for (index, i) in code.iter().enumerate() {
            let op = i.op as i64;
            let values = operands(i);
            let here = pass.region[index];
            let roles = ROLES[i.op as usize].as_bytes();
            if here != NONE && barrier(op) {
                // A closed construct in a region. What it reads from a register assigned more than once, it reads
                // from the register; what it may write is no longer known afterwards.
                let summary = &pass.summaries[pass.summary_at[index] as usize];
                for &key in &summary.reads {
                    let r = (key / 2) as usize;
                    if key % 2 == 0 && pass.fdef[r] == MULTI && last_f[r].0 == here { observed[last_f[r].1 as usize] = true; }
                }
                // (what the construct's own instructions assign is found again below, as assigned in another
                // region; this says it of the whole construct)
                for &key in &summary.writes {
                    let r = (key / 2) as usize;
                    if key % 2 == 0 { last_f[r] = (NONE, NONE); } else { last_b[r] = (NONE, NONE); }
                }
            }
            for (k, role) in roles.iter().enumerate() {
                let r = values[k] as usize;
                if *role == b'f' {
                    pass.rf[index][k] = if here != NONE && last_f[r].0 == here { pass.val[last_f[r].1 as usize] }
                        else if pass.fdef[r] < MULTI && pass.dominates(pass.fdef[r], index as u32) { pass.val[pass.fdef[r] as usize] }
                        else { NONE };
                } else if *role == b'b' {
                    pass.rb[index][k] = if here != NONE && last_b[r].0 == here { bval[last_b[r].1 as usize] }
                        else if bdef[r] < MULTI && pass.dominates(bdef[r], index as u32) { bval[bdef[r] as usize] }
                        else { NONE };
                }
            }
            let written_f = roles.iter().filter(|&&role| role == b'F').count();
            let written_b = roles.iter().filter(|&&role| role == b'B').count();
            if written_f == 1 && written_b == 0 {
                pass.val[index] = if op == MOV && pass.rf[index][1] != NONE { pass.rf[index][1] } else { index as u32 };
            } else if written_b == 1 && written_f == 0 {
                bval[index] = if op == BMOV && pass.rb[index][1] != NONE { pass.rb[index][1] } else { index as u32 };
            }
            for (k, role) in roles.iter().enumerate() {
                let r = values[k] as usize;
                if *role == b'F' {
                    if here != NONE && last_f[r].0 == here { later[last_f[r].1 as usize] = true; }
                    last_f[r] = (here, index as u32);
                } else if *role == b'B' {
                    last_b[r] = (here, index as u32);
                }
            }
        }

        // users of each value, and which values a register may carry to a read that was not resolved
        let mut uses: Vec<(u32, (u32, u8))> = Vec::new();
        let mut escapes = vec![false; nf];
        if function.ret_kind == 1 {
            if function.ret >= nf { return None; }
            escapes[function.ret] = true;
        }
        for (index, i) in code.iter().enumerate() {
            let values = operands(i);
            let passes_on = i.op as i64 == MOV && pass.val[index] != index as u32 && pass.val[index] != NONE;
            for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                if role != b'f' { continue; }
                let value = pass.rf[index][k];
                if value == NONE { escapes[values[k] as usize] = true; }
                else if !passes_on { uses.push((value, (index as u32, k as u8))); }
            }
        }
        // each value's users to their place: counted, then put there in the order they were found
        for &(value, _) in &uses { pass.user_start[value as usize + 1] += 1; }
        for value in 0..n { pass.user_start[value + 1] += pass.user_start[value]; }
        let mut next = pass.user_start.clone();
        pass.user_list = vec![(0, 0); uses.len()];
        for &(value, user) in &uses {
            pass.user_list[next[value as usize] as usize] = user;
            next[value as usize] += 1;
        }
        for (index, i) in code.iter().enumerate() {
            let value = pass.val[index];
            if value == NONE { continue; }
            let values = operands(i);
            for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
                // the last assignment of the register in a region is what a read elsewhere sees
                if role == b'F' && ((escapes[values[k] as usize] && !later[index]) || observed[index]) { pass.opaque[value as usize] = true; }
            }
        }
        Some(pass)
    }

    /// Whenever control is at `q`, the instruction at `p` was executed since, and nothing between: `p` comes
    /// first and the construct arm that holds `p` also holds `q`.
    fn dominates(&self, p: u32, q: u32) -> bool {
        let (a, b) = (self.arm[p as usize], self.arm[q as usize]);
        p < q && a <= b && b <= self.arm_last[a as usize]
    }

    fn op(&self, position: u32) -> i64 { self.code[position as usize].op as i64 }

    fn users(&self, value: u32) -> &[(u32, u8)] {
        &self.user_list[self.user_start[value as usize] as usize..self.user_start[value as usize + 1] as usize]
    }

    /// The register `position` assigns is assigned nowhere else.
    fn sole(&self, position: u32) -> bool {
        self.fdef[self.code[position as usize].a as usize] == position
    }

    /// Whether two instructions may become one pair, and which is lane 0.
    fn can_pair(&self, a: u32, b: u32) -> Option<(u32, u32)> {
        if a == b || self.pack_of[a as usize] != NONE || self.pack_of[b as usize] != NONE { return None; }
        if self.region[a as usize] == NONE || self.region[a as usize] != self.region[b as usize] { return None; }
        let (ia, ib) = (&self.code[a as usize], &self.code[b as usize]);
        if ia.op != ib.op { return None; }
        let kind = kind(ia.op as i64)?;
        // neither may use the other's result
        if self.rf[a as usize].contains(&b) || self.rf[b as usize].contains(&a) { return None; }
        match kind {
            Kind::Load => {
                if ia.b != ib.b || (ia.c - ib.c).abs() != 1 || ia.a == ib.a { return None; }
                if ia.b == 0 && !self.options.slot_loads { return None; }
                Some(if ia.c < ib.c { (a, b) } else { (b, a) })
            }
            Kind::Store => {
                if ia.a != ib.a || (ia.b - ib.b).abs() != 1 { return None; }
                if ia.a == 0 && !self.options.slot_stores { return None; }
                Some(if ia.b < ib.b { (a, b) } else { (b, a) })
            }
            Kind::Binary | Kind::Unary => (ia.a != ib.a).then_some((a, b)),
            Kind::Select => (ia.a != ib.a && self.same_condition(a, b)).then_some((a, b)),
        }
    }

    /// Two SELECTs choose by the same bool value.
    fn same_condition(&self, a: u32, b: u32) -> bool {
        let (va, vb) = (self.rb[a as usize][1], self.rb[b as usize][1]);
        if va != NONE && va == vb { return true; }
        let (ra, rb) = (self.code[a as usize].b, self.code[b as usize].b);
        if ra != rb { return false; }
        // the same register, not assigned between the two
        let (low, high) = (a.min(b), a.max(b));
        let writes = &self.bwrites[ra as usize];
        let first = writes.partition_point(|&w| w <= low);
        first == writes.len() || writes[first] >= high
    }

    /// The operand positions that line up: (operand of the lane 0 instruction, of the lane 1 instruction).
    fn operand_pairs(&self, op: i64, flip: bool) -> ([(u8, u8); 2], usize) {
        match kind(op) {
            Some(Kind::Store) => ([(2, 2), (0, 0)], 1),
            Some(Kind::Binary) => (if flip { [(1, 2), (2, 1)] } else { [(1, 1), (2, 2)] }, 2),
            Some(Kind::Unary) => ([(1, 1), (0, 0)], 1),
            Some(Kind::Select) => ([(2, 2), (3, 3)], 2),
            _ => ([(0, 0); 2], 0),
        }
    }

    /// Where the vector operand comes from that holds operand `k0` of `p0` in lane 0 and `k1` of `p1` in lane 1.
    fn arg(&self, p0: u32, k0: u8, p1: u32, k1: u8) -> Arg {
        let (d0, d1) = (self.rf[p0 as usize][k0 as usize], self.rf[p1 as usize][k1 as usize]);
        if d0 == NONE || d1 == NONE { return Arg::Inline; }
        let (q0, q1) = (self.pack_of[d0 as usize], self.pack_of[d1 as usize]);
        if q0 != NONE && q0 == q1 && d0 != d1 && kind(self.op(d0)) != Some(Kind::Store) {
            return if self.packs[q0 as usize].lane[0] == d0 { Arg::Vec(q0) } else { Arg::Swap(q0) };
        }
        if self.op(d0) == CONST && self.op(d1) == CONST {
            return Arg::Const(self.code[d0 as usize].b, self.code[d1 as usize].b);
        }
        if self.sole(d0) && self.sole(d1) { Arg::Gather(d0, d1) } else { Arg::Inline }
    }

    fn arg_cost(&self, arg: Arg) -> i32 {
        let [pack, splat, constant, swap, _] = self.options.cost;
        match arg {
            Arg::Vec(_) => 0,
            Arg::Swap(_) => swap,
            Arg::Const(..) => constant,
            Arg::Gather(a, b) if a == b => splat,
            Arg::Gather(..) | Arg::Inline => pack,
        }
    }

    /// How sure it is that two instructions compute the two parts of one quantity: 0 not, or they cannot pair;
    /// 2 they can, their operands line up, and at least one operand pair is certain (the same value, the same
    /// constant, a pair that exists, two adjacent loads, or two instructions of which this holds in turn);
    /// 1 nothing speaks against it as far as `depth` operands down. Long sums of products all look alike, so
    /// without this a chain would be paired with whichever other chain a wrong first guess led to.
    fn evidence(&self, d0: u32, d1: u32, depth: u32) -> i32 {
        let Some((first, _)) = self.can_pair(d0, d1) else { return 0 };
        let op = self.op(d0);
        if kind(op) == Some(Kind::Load) { return if first == d0 { 2 } else { 1 }; }
        if depth == 0 { return 1; }
        let (pairs, count) = self.operand_pairs(op, false);
        let (mut certain, mut impossible) = (false, false);
        for &(k0, k1) in &pairs[..count] {
            match self.operand_evidence(d0, k0, d1, k1, depth - 1) {
                0 => impossible = true,
                2 => certain = true,
                _ => {}
            }
        }
        // One operand shared exactly and the other not pairable: the two may still be the same step of two
        // chains whose inputs differ in shape (`c + k * a` in one, `k * -b` in the other).
        if impossible { return (certain && self.options.shared) as i32; }
        if certain { 2 } else { 1 }
    }

    /// The same for operand `k0` of `p0` and operand `k1` of `p1`.
    fn operand_evidence(&self, p0: u32, k0: u8, p1: u32, k1: u8, depth: u32) -> i32 {
        let (d0, d1) = (self.rf[p0 as usize][k0 as usize], self.rf[p1 as usize][k1 as usize]);
        if d0 == NONE || d1 == NONE { return 0; }
        if d0 == d1 { return 2; }
        let (q0, q1) = (self.pack_of[d0 as usize], self.pack_of[d1 as usize]);
        if q0 != NONE || q1 != NONE {
            return if q0 != q1 { 0 } else if self.packs[q0 as usize].lane[0] == d0 { 2 } else { 1 };
        }
        if self.op(d0) == CONST && self.op(d1) == CONST {
            return if self.code[d0 as usize].b == self.code[d1 as usize].b { 2 } else { 1 };
        }
        self.evidence(d0, d1, depth)
    }

    /// How well two operands line up, for choosing among candidates: 4 is certain and free, 0 means a VPACK.
    fn quality(&self, p0: u32, k0: u8, p1: u32, k1: u8) -> i32 {
        let (d0, d1) = (self.rf[p0 as usize][k0 as usize], self.rf[p1 as usize][k1 as usize]);
        if d0 == NONE || d1 == NONE { return 0; }
        if d0 == d1 { return 4; }
        let (q0, q1) = (self.pack_of[d0 as usize], self.pack_of[d1 as usize]);
        if q0 != NONE || q1 != NONE {
            return if q0 != q1 { 0 } else if self.packs[q0 as usize].lane[0] == d0 { 4 } else { 2 };
        }
        if self.op(d0) == CONST && self.op(d1) == CONST {
            return if self.code[d0 as usize].b == self.code[d1 as usize].b { 4 } else { 3 };
        }
        match self.evidence(d0, d1, DEPTH) { 2 => 3, 1 => 2, _ => 0 }
    }

    /// For two instructions that can pair: whether to exchange the operands of lane 1, and how well they line up.
    fn line_up(&self, l0: u32, l1: u32) -> (bool, i32) {
        let op = self.op(l0);
        let score = |flip: bool| {
            let (pairs, count) = self.operand_pairs(op, flip);
            pairs[..count].iter().map(|&(k0, k1)| self.quality(l0, k0, l1, k1)).sum::<i32>()
        };
        let straight = score(false);
        if self.options.commute && matches!(op, ADD | MUL) {
            let flipped = score(true);
            if flipped > straight { return (true, flipped); }
        }
        (false, straight)
    }

    fn make(&mut self, l0: u32, l1: u32, flip: bool) -> u32 {
        let id = self.packs.len() as u32;
        self.packs.push(Pack { lane: [l0, l1], flip, alive: true });
        self.pack_of[l0 as usize] = id;
        self.pack_of[l1 as usize] = id;
        id
    }

    fn dissolve(&mut self, id: u32) {
        let pack = &mut self.packs[id as usize];
        pack.alive = false;
        let lanes = pack.lane;
        for position in lanes { self.pack_of[position as usize] = NONE; }
    }

    fn restore(&mut self, id: u32) {
        let pack = &mut self.packs[id as usize];
        pack.alive = true;
        let lanes = pack.lane;
        for position in lanes { self.pack_of[position as usize] = id; }
    }

    /// The vector operands of a pair.
    fn args(&self, id: u32) -> ([Arg; 2], usize) {
        let pack = &self.packs[id as usize];
        let (pairs, count) = self.operand_pairs(self.op(pack.lane[0]), pack.flip);
        let mut args = [Arg::Inline; 2];
        for (slot, &(k0, k1)) in pairs[..count].iter().enumerate() { args[slot] = self.arg(pack.lane[0], k0, pack.lane[1], k1); }
        (args, count)
    }

    /// Grow backwards from the pairs in `work`: pair the instructions that computed two operands.
    fn grow_back(&mut self, work: &mut Vec<u32>, made: &mut Vec<u32>) {
        while let Some(id) = work.pop() {
            let pack = self.packs[id as usize];
            let (pairs, count) = self.operand_pairs(self.op(pack.lane[0]), pack.flip);
            for &(k0, k1) in &pairs[..count] {
                let (d0, d1) = (self.rf[pack.lane[0] as usize][k0 as usize], self.rf[pack.lane[1] as usize][k1 as usize]);
                if d0 == NONE || d1 == NONE || self.evidence(d0, d1, DEPTH) < self.options.evidence { continue; }
                if let Some((l0, l1)) = self.can_pair(d0, d1) {
                    let (flip, _) = self.line_up(l0, l1);
                    let new = self.make(l0, l1, flip);
                    work.push(new);
                    made.push(new);
                }
            }
        }
    }

    /// Grow forwards from one pair: pair a user of lane 0 with a user of lane 1 that does the same with it,
    /// if their other operands line up at least as well as `least`.
    fn grow_forward(&mut self, id: u32, least: i32, made: &mut Vec<u32>) {
        let pack = self.packs[id as usize];
        if !pack.alive || kind(self.op(pack.lane[0])) == Some(Kind::Store) { return; }
        let (v0, v1) = (pack.lane[0], pack.lane[1]);
        for index in 0..self.users(v0).len() {
            let (u0, k0) = self.users(v0)[index];
            if self.pack_of[u0 as usize] != NONE || kind(self.op(u0)).is_none() { continue; }
            let mut best: Option<(i32, u32, u32, u32, bool)> = None; // (score, distance, lane 0, lane 1, flip)
            for &(u1, k1) in self.users(v1) {
                let Some((l0, l1)) = self.can_pair(u0, u1) else { continue };
                // the operands that hold the two lanes must line up
                let op = self.op(u0);
                let flip = k0 != k1;
                if flip && !(self.options.commute && matches!(op, ADD | MUL)) { continue; }
                let (pairs, count) = self.operand_pairs(op, flip);
                let (ka, kb) = if l0 == u0 { (k0, k1) } else { (k1, k0) };
                if !pairs[..count].contains(&(ka, kb)) { continue; }
                let mut score = 0;
                let mut worst = 4;
                for &(a, b) in &pairs[..count] {
                    let q = self.quality(l0, a, l1, b);
                    score += q;
                    if (a, b) != (ka, kb) { worst = worst.min(q); }
                }
                if worst < least { continue; }
                let distance = u0.abs_diff(u1);
                if best.is_none_or(|(s, d, ..)| score > s || (score == s && distance < d)) { best = Some((score, distance, l0, l1, flip)); }
            }
            if let Some((_, _, l0, l1, flip)) = best {
                let new = self.make(l0, l1, flip);
                made.push(new);
                let mut work = vec![new];
                self.grow_back(&mut work, made);
            }
        }
    }

    /// Step 2: seeds and growth.
    fn candidates(&mut self) {
        let mut made: Vec<u32> = Vec::new();
        // adjacent stores and adjacent loads of each region: (score, position, position)
        let mut stores: Vec<(i32, u32, u32)> = Vec::new();
        let mut loads: Vec<(i32, u32, u32)> = Vec::new();
        // per region, the stores (then the loads) by element; an element stored or loaded twice is left alone
        let mut places: Vec<u64> = Vec::new();
        let mut adjacent: Vec<(u32, u32)> = Vec::new();
        for r in 0..self.regions.len() {
            for wanted in [STORE, LOAD] {
                places.clear();
                for (k, &(position, _)) in self.items[r].iter().enumerate() {
                    let i = &self.code[position as usize];
                    if i.op as i64 != wanted { continue; }
                    let (space, index) = if wanted == STORE { (i.a, i.b) } else { (i.b, i.c) };
                    // the element, then which item: `k` is below 2^31 and a space below 4
                    places.push((space as u64) << 62 | (index as u32 as u64) << 31 | k as u64);
                }
                if places.len() < 2 { continue; }
                sorted(&mut places);
                let element = |place: u64| place >> 31;
                let position = |place: u64| self.items[r][(place & 0x7FFF_FFFF) as usize].0;
                adjacent.clear();
                for k in 0..places.len() - 1 {
                    let (here, next) = (places[k], places[k + 1]);
                    let alone = |k: usize| (k == 0 || element(places[k - 1]) != element(places[k])) && (k + 1 == places.len() || element(places[k + 1]) != element(places[k]));
                    // the same space (its number is on top of the element's) and the next index
                    if element(next) == element(here) + 1 && element(next) >> 31 == element(here) >> 31 && alone(k) && alone(k + 1) {
                        adjacent.push((position(here), position(next)));
                    }
                }
                for &(first, second) in &adjacent {
                    if self.can_pair(first, second).is_none() { continue; }
                    if wanted == STORE {
                        let score = self.quality(first, 2, second, 2);
                        if score >= self.options.evidence + 1 { stores.push((score, first, second)); }
                        continue;
                    }
                    // evidence that the two are the parts of one quantity: users that do the same with both
                    let mut score = 0;
                    for &(u0, k0) in self.users(first) {
                        let same = self.users(second).iter().any(|&(u1, k1)| {
                            if k0 != k1 || self.can_pair(u0, u1).is_none() { return false; }
                            let (pairs, count) = self.operand_pairs(self.op(u0), false);
                            pairs[..count].iter().all(|&(a, b)| (a, b) == (k0, k1) || self.quality(u0, a, u1, b) == 4)
                        });
                        if same { score += 1; }
                    }
                    if score >= 1 { loads.push((score, first, second)); }
                }
            }
        }
        // the surest first; among equals, in the order of the code
        let ranked = |list: &[(i32, u32, u32)]| -> Vec<(u32, u32)> {
            let mut keys: Vec<u64> = list.iter().enumerate().map(|(k, &(score, ..))| ((i32::MAX - score) as u64) << 32 | k as u64).collect();
            sorted(&mut keys);
            keys.iter().map(|&key| { let (_, first, second) = list[(key & 0xFFFF_FFFF) as usize]; (first, second) }).collect()
        };
        let (stores, loads) = (ranked(&stores), ranked(&loads));
        for (first, second) in stores {
            if let Some((l0, l1)) = self.can_pair(first, second) {
                let id = self.make(l0, l1, false);
                made.push(id);
                self.grow_back(&mut vec![id], &mut made);
            }
        }
        for (first, second) in loads {
            if let Some((l0, l1)) = self.can_pair(first, second) { made.push(self.make(l0, l1, false)); }
        }
        // forwards from every pair, the surest matches first
        for least in [4, 3, 2, 0] {
            let mut next = 0;
            let mut all: Vec<u32> = (0..self.packs.len() as u32).collect();
            while next < all.len() {
                let before = made.len();
                self.grow_forward(all[next], least, &mut made);
                all.extend_from_slice(&made[before..]);
                next += 1;
            }
        }
    }

    /// Whether the read at operand `k` of `user` needs the value in a scalar register.
    fn scalar_use(&self, user: u32, k: u8) -> bool {
        let id = self.pack_of[user as usize];
        if id == NONE { return true; }
        let pack = &self.packs[id as usize];
        let lane = (pack.lane[1] == user) as usize;
        let (pairs, count) = self.operand_pairs(self.op(user), pack.flip);
        for &(k0, k1) in &pairs[..count] {
            if [k0, k1][lane] == k { return !matches!(self.arg(pack.lane[0], k0, pack.lane[1], k1), Arg::Vec(_) | Arg::Swap(_)); }
        }
        true
    }

    /// Whether the value computed at `position` (a lane of a pair) must also be in its scalar register.
    fn demand(&self, position: u32) -> bool {
        self.opaque[position as usize] || self.users(position).iter().any(|&(user, k)| self.scalar_use(user, k))
    }

    /// What a pair costs, in quarters of an instruction (the two scalar instructions cost 8).
    fn cost(&self, id: u32) -> i32 {
        let pack = &self.packs[id as usize];
        let (args, count) = self.args(id);
        let mut total = 4 + args[..count].iter().map(|&a| self.arg_cost(a)).sum::<i32>();
        if kind(self.op(pack.lane[0])) != Some(Kind::Store) {
            for lane in pack.lane { if self.demand(lane) { total += self.options.cost[4]; } }
        }
        total
    }

    /// The pairs whose cost depends on whether `id` is a pair: its operands and its users.
    fn neighbours(&self, id: u32) -> Vec<u32> {
        let pack = &self.packs[id as usize];
        let mut out = Vec::new();
        let (args, count) = self.args(id);
        for arg in &args[..count] { if let Arg::Vec(q) | Arg::Swap(q) = *arg { out.push(q); } }
        for lane in pack.lane {
            for &(user, _) in self.users(lane) {
                let q = self.pack_of[user as usize];
                if q != NONE { out.push(q); }
            }
        }
        // a few at most: no repeats, and not the pair itself
        let mut unique: Vec<u32> = Vec::with_capacity(out.len());
        for q in out { if q != id && !unique.contains(&q) { unique.push(q); } }
        unique
    }

    /// Step 4: drop the pairs that do not pay. Returns how many.
    fn prune(&mut self) -> usize {
        let mut dropped = 0;
        let mut work: Vec<u32> = (0..self.packs.len() as u32).filter(|&q| self.packs[q as usize].alive).collect();
        let mut queued = vec![true; self.packs.len()];
        while let Some(id) = work.pop() {
            queued[id as usize] = false;
            if !self.packs[id as usize].alive { continue; }
            let around = self.neighbours(id);
            let before = self.cost(id) + around.iter().map(|&q| self.cost(q)).sum::<i32>();
            self.dissolve(id);
            let after = 8 + around.iter().map(|&q| self.cost(q)).sum::<i32>();
            if after <= before {
                dropped += 1;
                for q in around { if !queued[q as usize] { queued[q as usize] = true; work.push(q); } }
            } else {
                self.restore(id);
            }
        }
        // connected groups that cost as much as the scalar code
        let mut group: Vec<u32> = (0..self.packs.len() as u32).collect();
        fn find(group: &mut [u32], mut x: u32) -> u32 {
            while group[x as usize] != x { group[x as usize] = group[group[x as usize] as usize]; x = group[x as usize]; }
            x
        }
        let alive: Vec<u32> = (0..self.packs.len() as u32).filter(|&q| self.packs[q as usize].alive).collect();
        for &id in &alive {
            let (args, count) = self.args(id);
            for arg in &args[..count] {
                if let Arg::Vec(q) | Arg::Swap(q) = *arg {
                    let (a, b) = (find(&mut group, id), find(&mut group, q));
                    group[a as usize] = b;
                }
            }
        }
        let mut totals = vec![(0i32, 0i32); self.packs.len()]; // per group, at its root: cost as pairs, cost as scalars
        for &id in &alive {
            let root = find(&mut group, id) as usize;
            totals[root].0 += self.cost(id);
            totals[root].1 += 8;
        }
        for &id in &alive {
            let (cost, scalar) = totals[find(&mut group, id) as usize];
            if cost >= scalar { self.dissolve(id); dropped += 1; }
        }
        dropped
    }

    /// The dependencies between the items of a region, as pairs of their first positions (earlier, later).
    fn dependencies(&mut self, r: usize) -> Vec<(u32, u32)> {
        for k in 0..self.items[r].len() {
            let (position, last) = self.items[r][k];
            if last != position { self.summaries[self.summary_at[position as usize] as usize].tidy(); }
        }
        /// Per thing that is read and assigned (a register, a memory element): its last assignment in the
        /// region and the reads since, as a list threaded through `links`.
        struct Table { last: Vec<u32>, readers: Vec<u32>, links: Vec<(u32, u32)> }
        impl Table {
            fn new(size: usize) -> Table { Table { last: vec![NONE; size], readers: vec![NONE; size], links: Vec::new() } }
            fn read(&mut self, key: usize, position: u32, edges: &mut Vec<(u32, u32)>) {
                if self.last[key] != NONE && self.last[key] != position { edges.push((self.last[key], position)); }
                self.links.push((position, self.readers[key]));
                self.readers[key] = self.links.len() as u32 - 1;
            }
            // An assignment comes after the one before it and after every read of that one. For a construct,
            // which only may assign, that is enough too: what comes later depends on the construct, and
            // through it on the assignment before.
            fn write(&mut self, key: usize, position: u32, edges: &mut Vec<(u32, u32)>) {
                if self.last[key] != NONE && self.last[key] != position { edges.push((self.last[key], position)); }
                let mut link = self.readers[key];
                while link != NONE {
                    let (reader, next) = self.links[link as usize];
                    if reader != position { edges.push((reader, position)); }
                    link = next;
                }
                self.last[key] = position;
                self.readers[key] = NONE;
            }
        }
        let mut edges: Vec<(u32, u32)> = Vec::new();
        // f64 register r is r, bool register r comes after them
        let nf = self.fdef.len();
        let mut registers = Table::new(nf + self.bwrites.len());
        let register = |key: u64| if key % 2 == 0 { (key / 2) as usize } else { nf + (key / 2) as usize };
        // the memory elements the region names, numbered in order
        let mut elements: Vec<u64> = Vec::new();
        for &(position, last) in &self.items[r] {
            if last != position {
                let summary = &self.summaries[self.summary_at[position as usize] as usize];
                elements.extend_from_slice(&summary.loads);
                elements.extend_from_slice(&summary.stores);
            } else {
                let i = &self.code[position as usize];
                if i.op as i64 == LOAD { elements.push(element_key(i.b, i.c)); }
                if i.op as i64 == STORE { elements.push(element_key(i.a, i.b)); }
            }
        }
        sorted(&mut elements);
        let mut memory = Table::new(elements.len());
        let element = |key: u64| elements.binary_search(&key).expect("an element of the region");
        for &(position, last) in &self.items[r] {
            if last != position {
                let summary = &self.summaries[self.summary_at[position as usize] as usize];
                for &key in &summary.reads { registers.read(register(key), position, &mut edges); }
                for &key in &summary.writes { registers.write(register(key), position, &mut edges); }
                for &key in &summary.loads { memory.read(element(key), position, &mut edges); }
                for &key in &summary.stores { memory.write(element(key), position, &mut edges); }
                continue;
            }
            let i = &self.code[position as usize];
            let values = operands(i);
            let roles = ROLES[i.op as usize].as_bytes();
            for (k, role) in roles.iter().enumerate() {
                match role {
                    b'f' => registers.read(values[k] as usize, position, &mut edges),
                    b'b' => registers.read(nf + values[k] as usize, position, &mut edges),
                    _ => {}
                }
            }
            for (k, role) in roles.iter().enumerate() {
                match role {
                    b'F' => registers.write(values[k] as usize, position, &mut edges),
                    b'B' => registers.write(nf + values[k] as usize, position, &mut edges),
                    _ => {}
                }
            }
            match i.op as i64 {
                LOAD => memory.read(element(element_key(i.b, i.c)), position, &mut edges),
                STORE => memory.write(element(element_key(i.a, i.b)), position, &mut edges),
                _ => {}
            }
        }
        edges
    }

    /// Step 3 for one region: an order of its items, by first position (a pair appears once, as the earlier
    /// of its two instructions), that keeps every dependency; or a pair that has to go.
    fn schedule(&self, r: usize, edges: &[(u32, u32)]) -> Result<Vec<u32>, u32> {
        let items = &self.items[r];
        let length = items.len();
        let at = |position: u32| self.slot[position as usize] as usize;
        let unit = |position: u32| -> u32 {
            let id = self.pack_of[position as usize];
            if id == NONE { position } else { let lane = self.packs[id as usize].lane; lane[0].min(lane[1]) }
        };
        let members = |u: u32| -> ([u32; 2], usize) {
            let id = self.pack_of[u as usize];
            if id == NONE { ([u, u], 1) } else { (self.packs[id as usize].lane, 2) }
        };
        // a pair goes where its later instruction was
        let key = |u: u32| -> u32 { let (m, count) = members(u); if count == 2 { m[0].max(m[1]) } else { u } };
        // successors and predecessors, by item
        let mut first_out = vec![0u32; length + 1];
        let mut first_in = vec![0u32; length + 1];
        for &(a, b) in edges {
            if unit(a) == unit(b) { return Err(self.pack_of[a as usize]); }
            first_out[at(a) + 1] += 1;
            first_in[at(b) + 1] += 1;
        }
        for k in 0..length { first_out[k + 1] += first_out[k]; first_in[k + 1] += first_in[k]; }
        let mut out = vec![0u32; edges.len()];
        let mut into = vec![0u32; edges.len()];
        let (mut next_out, mut next_in) = (first_out.clone(), first_in.clone());
        for &(a, b) in edges {
            out[next_out[at(a)] as usize] = b;
            next_out[at(a)] += 1;
            into[next_in[at(b)] as usize] = a;
            next_in[at(b)] += 1;
        }
        let mut waiting = vec![0u32; length];
        for &(_, b) in edges { waiting[at(unit(b))] += 1; }
        let mut ready: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
        let mut units = 0;
        for &(position, _) in items {
            if unit(position) != position { continue; }
            units += 1;
            if waiting[at(position)] == 0 { ready.push(Reverse((key(position), position))); }
        }
        let mut order = Vec::with_capacity(units);
        let mut done = vec![false; length];
        while let Some(Reverse((_, u))) = ready.pop() {
            order.push(u);
            done[at(u)] = true;
            let (m, count) = members(u);
            for &position in &m[..count] {
                let k = at(position);
                for &b in &out[first_out[k] as usize..first_out[k + 1] as usize] {
                    let ub = unit(b);
                    waiting[at(ub)] -= 1;
                    if waiting[at(ub)] == 0 { ready.push(Reverse((key(ub), ub))); }
                }
            }
        }
        if order.len() == units { return Ok(order); }
        // a cycle: walk back from something that never became ready until a unit repeats
        let mut seen = vec![NONE; length]; // per item: where it is on the path
        let mut path: Vec<u32> = Vec::new();
        let mut current = items.iter().map(|&(position, _)| unit(position)).find(|&u| !done[at(u)]).unwrap();
        loop {
            if seen[at(current)] != NONE {
                // the pair on the cycle whose instructions are furthest apart
                let on_cycle = path[seen[at(current)] as usize..].iter().copied().filter(|&u| self.pack_of[u as usize] != NONE);
                let widest = on_cycle.max_by_key(|&u| { let (m, _) = members(u); m[0].abs_diff(m[1]) });
                return Err(self.pack_of[widest.expect("a dependency cycle without a pair") as usize]);
            }
            seen[at(current)] = path.len() as u32;
            path.push(current);
            let (m, count) = members(current);
            let mut previous = NONE;
            'find: for &position in &m[..count] {
                let k = at(position);
                for &a in &into[first_in[k] as usize..first_in[k + 1] as usize] {
                    if !done[at(unit(a))] { previous = unit(a); break 'find; }
                }
            }
            if previous == NONE {
                // cannot happen (what is not ready waits for something not done); give up on any pair left
                let any = items.iter().map(|&(position, _)| position).find(|&p| !done[at(unit(p))] && self.pack_of[p as usize] != NONE);
                return Err(self.pack_of[any.expect("a region that cannot be ordered without pairs") as usize]);
            }
            current = previous;
        }
    }
}

/// Step 5: writes the new code.
struct Emitter<'p, 'a> {
    pass: &'p Pass<'a>,
    /// per region: the order of its items, if it has pairs
    orders: &'p [Option<Vec<u32>>],
    new: Vec<Ins>,
    /// vector registers so far
    nv: i32,
    /// per pair: its vector register
    vreg: Vec<i32>,
    /// vectors that several pairs can share: the source, the region that made it, its register
    shared: Vec<(Arg, u32, i32)>,
    stats: Stats,
    failed: bool,
}

impl Emitter<'_, '_> {
    /// The instructions from `from` up to `to`, regions with pairs in their new order.
    fn range(&mut self, from: u32, to: u32) {
        let mut position = from;
        while position < to {
            let r = self.pass.first[position as usize];
            if r != NONE && self.orders[r as usize].is_some() {
                self.region(r);
                position = self.pass.regions[r as usize].1;
            } else {
                self.new.push(self.pass.code[position as usize]);
                position += 1;
            }
        }
    }

    fn region(&mut self, r: u32) {
        let pass = self.pass;
        let orders = self.orders;
        for &u in orders[r as usize].as_ref().unwrap() {
            let id = pass.pack_of[u as usize];
            if id != NONE { self.pair(id, r); continue; }
            let (start, last) = pass.items[r as usize][pass.slot[u as usize] as usize];
            self.new.push(pass.code[start as usize]);
            if last != start {
                // a construct: its own regions inside
                self.range(start + 1, last);
                self.new.push(pass.code[last as usize]);
            }
        }
    }

    fn pair(&mut self, id: u32, r: u32) {
        let pass = self.pass;
        let code = pass.code;
        let pack = pass.packs[id as usize];
        let (i0, i1) = (code[pack.lane[0] as usize], code[pack.lane[1] as usize]);
        let op = i0.op as i64;
        let (pairs, count) = pass.operand_pairs(op, pack.flip);
        let start = pass.regions[r as usize].0;
        let mut sources = [0i32; 2];
        for (slot, &(k0, k1)) in pairs[..count].iter().enumerate() {
            let arg = pass.arg(pack.lane[0], k0, pack.lane[1], k1);
            if let Arg::Vec(q) = arg {
                if self.vreg[q as usize] < 0 { self.failed = true; }
                sources[slot] = self.vreg[q as usize];
                continue;
            }
            // one made earlier in this region, or in a region that dominates this one
            let made = self.shared.iter().find(|&&(source, region, _)| {
                source == arg && (region == r || pass.dominates(pass.regions[region as usize].1 - 1, start))
            }).map(|&(_, _, register)| register);
            if let Some(register) = made { sources[slot] = register; continue; }
            let register = self.nv;
            self.nv += 1;
            match arg {
                Arg::Swap(q) => {
                    if self.vreg[q as usize] < 0 { self.failed = true; }
                    self.new.push(ins(VSWAP, register, self.vreg[q as usize], 0, 0));
                }
                Arg::Const(a, b) => self.new.push(ins(VCONST, register, a, b, 0)),
                Arg::Gather(d0, d1) => self.new.push(ins(VPACK, register, code[d0 as usize].a, code[d1 as usize].a, 0)),
                Arg::Inline | Arg::Vec(_) => self.new.push(ins(VPACK, register, operands(&i0)[k0 as usize], operands(&i1)[k1 as usize], 0)),
            }
            if arg != Arg::Inline { self.shared.push((arg, r, register)); }
            sources[slot] = register;
        }
        let result = self.nv;
        match kind(op).unwrap() {
            Kind::Store => { self.new.push(ins(VSTORE, i0.a, i0.b, sources[0], 0)); self.stats.stores += 1; }
            other => {
                self.nv += 1;
                self.vreg[id as usize] = result;
                match other {
                    Kind::Load => { self.new.push(ins(VLOAD, result, i0.b, i0.c, 0)); self.stats.loads += 1; }
                    Kind::Binary => self.new.push(ins(vector_op(op), result, sources[0], sources[1], 0)),
                    Kind::Unary => self.new.push(ins(vector_op(op), result, sources[0], 0, 0)),
                    _ => self.new.push(ins(VSELECT, result, i0.b, sources[0], sources[1])),
                }
                // each lane into the register the scalar instruction assigned; the sweep removes those nothing reads
                self.new.push(ins(VEXTRACT, i0.a, result, 0, 0));
                self.new.push(ins(VEXTRACT, i1.a, result, 1, 0));
            }
        }
        self.stats.paired += 2;
    }
}

/// `pair` with options; what it did.
pub fn pair_with(function: &mut Function, options: &Options) -> Stats {
    let unchanged = Stats { before: function.code.len(), after: function.code.len(), ..Stats::default() };
    // already paired, or instructions this pass does not know: leave it
    if function.nv != 0 || function.code.iter().any(|i| i.op as i64 > NOP) { return unchanged; }
    let joined = join_conditionals(&function.code);
    let (code, joined) = match &joined { Some((code, count)) => (&code[..], *count), None => (&function.code[..], 0) };
    let Some(mut pass) = Pass::new(code, function, options) else { return unchanged };
    pass.candidates();
    let mut stats = Stats { candidates: pass.packs.len(), joined, ..unchanged };
    if pass.packs.is_empty() { return unchanged; }

    // legality: every region with pairs must have an order
    let regions = pass.regions.len();
    let mut edges: Vec<Option<Vec<(u32, u32)>>> = vec![None; regions];
    for k in 0..pass.packs.len() {
        let r = pass.region[pass.packs[k].lane[0] as usize] as usize;
        if edges[r].is_none() { edges[r] = Some(pass.dependencies(r)); }
    }
    for r in 0..regions {
        let Some(edges) = &edges[r] else { continue };
        while let Err(id) = pass.schedule(r, edges) {
            pass.dissolve(id);
            stats.dissolved += 1;
        }
    }
    stats.pruned = pass.prune();
    let mut orders: Vec<Option<Vec<u32>>> = vec![None; regions];
    let mut any = false;
    for pack in pass.packs.iter().filter(|p| p.alive) {
        let r = pass.region[pack.lane[0] as usize] as usize;
        if orders[r].is_some() { continue; }
        // removing pairs cannot make a cycle
        match pass.schedule(r, edges[r].as_ref().unwrap()) {
            Ok(order) => { orders[r] = Some(order); any = true; }
            Err(_) => return unchanged,
        }
    }
    if !any { return Stats { candidates: stats.candidates, dissolved: stats.dissolved, pruned: stats.pruned, ..unchanged }; }

    let mut emitter = Emitter { pass: &pass, orders: &orders, new: Vec::with_capacity(code.len()), nv: 0, vreg: vec![-1; pass.packs.len()],
                                shared: Vec::new(), stats, failed: false };
    emitter.range(0, code.len() as u32);
    let Emitter { mut new, nv, mut stats, failed, .. } = emitter;
    if failed { return unchanged; }
    sweep(function, nv as usize, &mut new);
    let count = |op: i64| new.iter().filter(|i| i.op as i64 == op).count();
    (stats.extracts, stats.packs, stats.constants, stats.swaps) = (count(VEXTRACT), count(VPACK), count(VCONST), count(VSWAP));
    if link(&function.name, &mut new).is_err() { return unchanged; }
    stats.after = new.len();
    function.code = new;
    function.nv = nv as usize;
    stats
}

/// Remove the instructions whose results nothing reads: they have no other effect.
fn sweep(function: &Function, nv: usize, code: &mut Vec<Ins>) {
    let removable = |op: i64| !barrier(op) && !matches!(op, STORE | VSTORE | NOP);
    // how often each register is read: f64, bool, vector
    let mut reads: [Vec<u32>; 3] = [vec![0; function.nf], vec![0; function.nb], vec![0; nv]];
    let file = |role: u8| match role { b'f' | b'F' => Some(0), b'b' | b'B' => Some(1), b'v' | b'V' => Some(2), _ => None };
    for i in code.iter() {
        let values = operands(i);
        for (k, role) in ROLES[i.op as usize].bytes().enumerate() {
            if role.is_ascii_lowercase() { if let Some(f) = file(role) { reads[f][values[k] as usize] += 1; } }
        }
    }
    match function.ret_kind {
        1 => reads[0][function.ret] += 1,
        2 => reads[1][function.ret] += 1,
        _ => {}
    }
    let mut dead = vec![false; code.len()];
    loop {
        let mut changed = false;
        for index in (0..code.len()).rev() {
            let i = &code[index];
            if dead[index] || !removable(i.op as i64) { continue; }
            let values = operands(i);
            let roles = ROLES[i.op as usize].as_bytes();
            let mut writes = 0;
            let unread = roles.iter().enumerate().all(|(k, &role)| {
                if !role.is_ascii_uppercase() { return true; }
                writes += 1;
                file(role).is_some_and(|f| reads[f][values[k] as usize] == 0)
            });
            if !unread || writes == 0 { continue; }
            dead[index] = true;
            changed = true;
            for (k, &role) in roles.iter().enumerate() {
                if role.is_ascii_lowercase() { if let Some(f) = file(role) { reads[f][values[k] as usize] -= 1; } }
            }
        }
        if !changed { break; }
    }
    let mut index = 0;
    code.retain(|_| { index += 1; !dead[index - 1] });
}
