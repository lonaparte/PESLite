//! A model's open parameters: what follows from their values, checked, and made numbers.
//!
//! A model with open parameters (`Model::parameters`) reads them from slots, which hold them
//! before `init` runs (`Parameter::place`). Its `derive` writes what follows from them into slots
//! of its own and stops where they do not go together. `settle` runs it once the model is loaded:
//! a model whose values do not go together is refused there, saying why. The slots that only
//! the parameters decide (theirs, their marks, what `derive` derives, where nothing but `init`
//! writes them too) hold one value for the whole of a run: `freeze` makes numbers of them where
//! the model is prepared, and of whatever the functions compute from such slots alone. Those
//! instructions become constants, the choices they decide are taken, and the passes of `opt` take
//! out what is left over. The numbers are the interpreter's, from running the instructions
//! themselves: a frozen model computes the bits the open one does, which is what a model made
//! with the values as numbers computes.
//!
//! A cap on the step the model asks for (`Entry::limit`) is shown never to be below the step by
//! `least`, on the cap as the values leave it (frozen): with other values it may be, and a model
//! whose cap can be the shorter is refused, as the kernel's steps have one length.

use crate::model::{Function, Ins, Model, Parameter, link, own_constant};
use crate::ops::*;

/// Runs function `fid` of a model on slots (and, for its output, the last), as the interpreter does:
/// what a front end gives (`interp::run`), as this part of the kernel is built without one.
pub type Run<'a> = &'a mut dyn FnMut(&Model, usize, &mut [f64], &mut [f64]);

const SLOTS: i32 = 0;
const OUT: i32 = 2;

/// What the model's parameters come to, before any run: `derive` run on them (a stop there is
/// the model refused, with what it says), the slots that hold one value for the whole of a run
/// with their values (`Model::fixed`), and the step limit shown never to be below the step.
pub fn settle(model: &mut Model, run: Run) -> Result<(), String> {
    if model.parameters.is_empty() && model.entry.derive.is_none() && model.entry.limit.is_none() {
        model.settled = true;
        return Ok(());
    }
    let mut slots = vec![0.0; model.n_slot];
    Parameter::place(&model.parameters, &mut slots);
    let mut candidate = vec![false; model.n_slot];
    for parameter in &model.parameters {
        candidate[parameter.slot] = true;
        if let Some(given) = parameter.given { candidate[given] = true; }
    }
    if let Some(derive) = model.entry.derive {
        // (a stop there ends the call and is said: `host::fail`)
        run(model, derive, &mut slots, &mut []);
        if let Some(failure) = crate::host::take() { return Err(failure); }
        for &slot in &model.entry.derived { candidate[slot] = true; }
    }
    // (what another function writes holds other values at other times; `init` writes what `derive` does)
    for (fid, function) in model.functions.iter().enumerate() {
        if fid == model.entry.init || Some(fid) == model.entry.derive { continue; }
        for (first, count) in written(function) { candidate[first..first + count].fill(false); }
    }
    model.fixed = (0..model.n_slot).filter(|&slot| candidate[slot]).map(|slot| (slot, slots[slot])).collect();
    if let Some(limit) = model.entry.limit {
        // the cap as the values leave it, on a copy: the model's own is made so where it is prepared
        let copy = Function { name: "limit.frozen".to_string(), ..model.functions[limit].clone() };
        model.functions.push(copy);
        let fid = model.functions.len() - 1;
        fold(model, &[fid], run);
        let least = least(&model.functions[fid].code, &model.pool);
        model.functions.pop();
        let step = model.run.dt;
        if !(least >= step) {
            return Err(format!("a step limit that can be {least}, below the step {step}: the kernel's steps have one length"));
        }
    }
    model.settled = true;
    Ok(())
}

/// The slots a function writes: (the first, how many) of each instruction that writes slots.
fn written(function: &Function) -> impl Iterator<Item = (usize, usize)> + '_ {
    function.code.iter().filter(|i| matches!(i.op as i64, STORE | VSTORE | STOREX | CALL))
        .filter_map(Ins::site).filter(|&(_, space, ..)| space == SLOTS).map(|(_, _, first, count)| (first as usize, count as usize))
}

/// `opt::prepare` of a model whose parameters' values are made numbers first (`freeze`).
pub fn prepare(model: &mut Model, vectors: bool, run: Run) -> Frozen {
    let frozen = freeze(model, run);
    crate::opt::prepare(model, vectors);
    frozen
}

/// `opt::prepare_late` likewise.
pub fn prepare_late(model: &mut Model, vectors: bool, run: Run) -> Frozen {
    let frozen = freeze(model, run);
    crate::opt::prepare_late(model, vectors);
    frozen
}

/// What `freeze` did: slots that are numbers, instructions made constants, choices taken.
#[derive(Default, Debug, Clone, Copy)]
pub struct Frozen { pub slots: usize, pub constants: usize, pub choices: usize }

/// Make numbers, in every function but `derive`, of the slots `settle` found to hold one value
/// for a whole run, and of what follows from them alone. Before the model is prepared.
pub fn freeze(model: &mut Model, run: Run) -> Frozen {
    assert!(model.settled, "a model's parameters are settled before it is frozen");
    if model.fixed.is_empty() || model.prepared { return Frozen::default(); }
    let fids: Vec<usize> = (0..model.functions.len()).filter(|&fid| Some(fid) != model.entry.derive).collect();
    let frozen = fold(model, &fids, run);
    // Nothing reads a fixed slot now but `derive`, which runs on slots of its own (`settle`): what
    // `init` stores there is for nobody.
    let fixed: Vec<bool> = (0..model.n_slot).map(|slot| model.fixed.binary_search_by_key(&slot, |&(slot, _)| slot).is_ok()).collect();
    for &fid in &fids {
        let function = &mut model.functions[fid];
        let before = function.code.len();
        function.code.retain(|i| !(i.op as i64 == STORE && i.a == SLOTS && fixed[i.b as usize]));
        if function.code.len() < before {
            link(&function.name, &mut function.code).expect("a function without stores still links");
            crate::opt::optimize_with(function, Some(&model.pool));
        }
    }
    // Code made from these functions now has numbers in it that follow from the model's (those
    // `derive` and the frozen instructions computed with): a prepared copy of it is good only
    // beside a file whose numbers are all what they were (`Model::made_with`).
    if frozen.constants + frozen.choices > 0 { model.values = (0..model.given as u32).collect(); }
    Frozen { slots: model.fixed.len(), ..frozen }
}

/// Rounds of making constants and taking choices in functions `fids`, each round followed by the
/// passes of `opt` on what changed: a choice that is taken leaves a variable with fewer
/// assignments, and the passes then read a copy from where it came, so more is a number after
/// them. Until nothing more is.
fn fold(model: &mut Model, fids: &[usize], run: Run) -> Frozen {
    let mut fixed = vec![None; model.n_slot];
    for &(slot, value) in &model.fixed { fixed[slot] = Some(value); }
    let mut frozen = Frozen::default();
    let mut pending = fids.to_vec();
    while !pending.is_empty() {
        let changed = once(model, &pending, &fixed, &mut frozen, run);
        let Model { functions, pool, .. } = model;
        for &fid in &changed { crate::opt::optimize_with(&mut functions[fid], Some(pool)); }
        pending = changed;
    }
    frozen
}

/// One round of `fold`: per function, the instructions that compute numbers run on their own
/// (by the interpreter: `run`), made constants, and the choices they decide
/// taken. The functions that changed.
fn once(model: &mut Model, fids: &[usize], fixed: &[Option<f64>], frozen: &mut Frozen, run: Run) -> Vec<usize> {
    let plans: Vec<(usize, Plan)> = fids.iter().map(|&fid| (fid, Plan::of(&model.functions[fid], fixed, model.given)))
        .filter(|(fid, plan)| !plan.choices.is_empty() || plan.constant.iter().any(|&(index, follows)| follows && !constant(&model.functions[*fid].code[index])))
        .collect();
    if plans.is_empty() { return Vec::new(); }
    // the instructions that are numbers, of each function, as a function of their own: each result
    // to a place of the output (a bool by way of one more f64 register)
    let base = model.functions.len();
    for (fid, plan) in &plans {
        let function = &model.functions[*fid];
        let (mut code, spare) = (Vec::new(), function.nf as i32);
        for (place, &(index, _)) in plan.constant.iter().enumerate() {
            let i = function.code[index];
            let (operand, file) = i.writes()[0];
            let register = i.operands()[operand as usize];
            code.push(i);
            if file == 1 { code.push(Ins::new(B2F, [spare, register, 0, 0, 0])); }
            code.push(Ins::new(STORE, [OUT, place as i32, if file == 1 { spare } else { register }, 0, 0]));
        }
        model.functions.push(Function { name: "constants".to_string(), params: Vec::new(), nf: function.nf + 1, nb: function.nb, nv: 0, ret_kind: 0, ret: 0, code, made: false });
    }
    let mut slots: Vec<f64> = fixed.iter().map(|value| value.unwrap_or(0.0)).collect();
    let values: Vec<Vec<f64>> = plans.iter().enumerate().map(|(k, (_, plan))| {
        let mut values = vec![0.0; plan.constant.len()];
        run(model, base + k, &mut slots, &mut values);
        values
    }).collect();
    model.functions.truncate(base);
    // the same instructions as constants; then the choices that a constant decides
    let Model { functions, pool, given, .. } = model;
    let mut changed = Vec::new();
    for ((fid, plan), values) in plans.iter().zip(&values) {
        let before = *frozen;
        let Function { name, code, .. } = &mut functions[*fid];
        for (&(index, follows), &value) in plan.constant.iter().zip(values) {
            if !follows || constant(&code[index]) { continue; }
            let (operand, file) = code[index].writes()[0];
            let register = code[index].operands()[operand as usize];
            frozen.constants += 1;
            code[index] = if file == 1 { Ins::new(BCONST, [register, (value != 0.0) as i32, 0, 0, 0]) }
                else { Ins::new(CONST, [register, own_constant(pool, *given, value) as i32, 0, 0, 0]) };
        }
        for &(index, by, operands) in &plan.choices {
            let (i, taken) = (code[index], values[by] != 0.0);
            // (a choice of a number is that number, as decided as the constants above are)
            let chosen = operands[if taken { 0 } else { 1 }].map(|at| values[at]);
            match i.op as i64 {
                NOP => continue, // (inside an arm that an earlier choice left out)
                IF => {
                    let (other, end) = arms(code, index);
                    let left_out = if taken { other.map_or(end..end, |other| other..end) } else { index + 1..other.map_or(end + 1, |other| other + 1) };
                    for instruction in &mut code[left_out] { instruction.op = NOP as u8; }
                    // (what stays is a block: the branches inside it count the same constructs)
                    code[index].op = if other.is_none() && !taken { NOP } else { BLOCK } as u8;
                }
                BRIF => code[index] = if taken { Ins::new(BR, [i.a, 0, 0, 0, 0]) } else { Ins::new(NOP, [0; 5]) },
                SELECT => code[index] = match chosen {
                    Some(value) => Ins::new(CONST, [i.a, own_constant(pool, *given, value) as i32, 0, 0, 0]),
                    None => Ins::new(MOV, [i.a, if taken { i.c } else { i.d }, 0, 0, 0]),
                },
                BSELECT => code[index] = match chosen {
                    Some(value) => Ins::new(BCONST, [i.a, (value != 0.0) as i32, 0, 0, 0]),
                    None => Ins::new(BMOV, [i.a, if taken { i.c } else { i.d }, 0, 0, 0]),
                },
                _ => unreachable!("a choice is an IF, BRIF, SELECT or BSELECT"),
            }
            frozen.choices += 1;
        }
        code.retain(|i| i.op as i64 != NOP);
        link(name, code).expect("a function with choices taken still links");
        if (frozen.constants, frozen.choices) != (before.constants, before.choices) { changed.push(*fid); }
    }
    changed
}

/// (a constant, or a copy, is made already: the passes make copies of constants that are the same)
fn constant(i: &Ins) -> bool { matches!(i.op as i64, CONST | BCONST | MOV | BMOV) }

/// Of the IF at `index`: its ELSE, if it has one, and its END.
fn arms(code: &[Ins], index: usize) -> (Option<usize>, usize) {
    let mut depth = 0;
    let mut other = None;
    for (at, i) in code.iter().enumerate().skip(index + 1) {
        match i.op as i64 {
            IF | BLOCK | LOOP => depth += 1,
            ELSE if depth == 0 => other = Some(at),
            END if depth == 0 => return (other, at),
            END => depth -= 1,
            _ => {}
        }
    }
    unreachable!("an IF without its END")
}

/// Where the LOOP at `index` ends.
fn end_of(code: &[Ins], index: usize) -> usize {
    let mut depth = 0;
    for (at, i) in code.iter().enumerate().skip(index + 1) {
        match i.op as i64 {
            IF | BLOCK | LOOP => depth += 1,
            END if depth == 0 => return at,
            END => depth -= 1,
            _ => {}
        }
    }
    unreachable!("a LOOP without its END")
}

/// The instructions of a function that compute numbers (`constant`, each with whether the number
/// follows from a fixed slot), and those that choose by one that does (`choices`: IF, BRIF, SELECT,
/// BSELECT, each with which of `constant` computes what it chooses by and, of a SELECT or BSELECT,
/// which computes each of the two it chooses between, where one does). Only what follows from a
/// fixed slot is made a constant or decided: that is what a model made with the values as numbers
/// has as numbers (the exporter computes them); what the model computes from its own constants
/// alone it computes either way, and stays as it is. A constant that an earlier round made (one of
/// the kernel's own constants, from `given` on) follows from a fixed slot too.
///
/// An instruction computes a number where it reads only constants, slots that are fixed and
/// registers that hold numbers there. A register holds one from an assignment that computes one
/// until its next assignment, and no further than the construct the assignment is in: where a
/// construct ends (an arm of an IF is one of its own), whatever was assigned in it is no number
/// any more, and where a loop begins, whatever is assigned in it. So the assignment a reader
/// takes a number from is the last one to that register before it in the code, and control
/// cannot come to the reader without passing it: running the instructions of `constant` one
/// after the other gives every reader the value it reads.
struct Plan { constant: Vec<(usize, bool)>, choices: Vec<(usize, usize, [Option<usize>; 2])> }

impl Plan {
    fn of(function: &Function, fixed: &[Option<f64>], given: usize) -> Plan {
        // per register: which of `constant` gave it the number it holds
        let mut number: [Vec<Option<usize>>; 2] = [vec![None; function.nf], vec![None; function.nb]];
        // per open construct, the registers assigned in it
        let mut open: Vec<Vec<(usize, usize)>> = vec![Vec::new()];
        let mut plan = Plan { constant: Vec::new(), choices: Vec::new() };
        let assigned = |i: &Ins| i.writes().iter().filter(|&&(_, file)| file < 2).map(|&(operand, file)| (file as usize, i.operands()[operand as usize] as usize)).collect::<Vec<_>>();
        for (index, i) in function.code.iter().enumerate() {
            let operands = i.operands();
            let op = i.op as i64;
            let known = |number: &[Vec<Option<usize>>; 2]| i.reads().iter().all(|&(operand, file)| file < 2 && number[file as usize][operands[operand as usize] as usize].is_some());
            match op {
                IF | BLOCK | LOOP => {
                    if let Some(by) = number[1][operands[0] as usize].filter(|&by| op == IF && plan.constant[by].1) { plan.choices.push((index, by, [None; 2])); }
                    if op == LOOP {
                        for (file, register) in function.code[index..end_of(&function.code, index)].iter().flat_map(assigned) { number[file][register] = None; }
                    }
                    open.push(Vec::new());
                }
                ELSE | END => {
                    let inside = open.pop().expect("a construct");
                    for &(file, register) in &inside { number[file][register] = None; }
                    // (what an arm assigned is assigned in the IF, and in whatever the construct is in)
                    if op == ELSE { open.push(inside); } else { open.last_mut().expect("a construct").extend(inside); }
                }
                BRIF | SELECT | BSELECT if number[1][operands[1] as usize].is_some_and(|by| plan.constant[by].1) && !(op != BRIF && known(&number)) => {
                    let file = (op == BSELECT) as usize;
                    let operand = |k: usize| if op == BRIF { None } else { number[file][operands[k] as usize] };
                    plan.choices.push((index, number[1][operands[1] as usize].expect("a number"), [operand(2), operand(3)]));
                    for (file, register) in assigned(i) { number[file][register] = None; open.last_mut().expect("a construct").push((file, register)); }
                }
                _ => {
                    let computes = i.writes().len() == 1 && match op {
                        LOAD => operands[1] == SLOTS && fixed[operands[2] as usize].is_some(),
                        MOV | BMOV => known(&number),
                        _ => crate::opt::pure(op) && known(&number),
                    };
                    // (from a fixed slot: one read, or a register that holds a number that follows from one)
                    let follows = op == LOAD || op == CONST && operands[1] as usize >= given
                        || i.reads().iter().any(|&(operand, file)| number[file as usize][operands[operand as usize] as usize].is_some_and(|by| plan.constant[by].1));
                    for (file, register) in assigned(i) {
                        number[file][register] = computes.then_some(plan.constant.len());
                        open.last_mut().expect("a construct").push((file, register));
                    }
                    if computes && i.writes()[0].1 < 2 { plan.constant.push((index, follows)); }
                }
            }
        }
        plan
    }
}

/// What is known of the registers and places at a point: a lower bound of each, minus infinity
/// where nothing is known; none where no path arrives. The f64 registers, then each memory space's
/// places, as far as the code names them.
type Known = Option<Vec<f64>>;

/// The least value a function can leave in its first output, as far as constants, copies and
/// choices show it (minus infinity where they do not).
///
/// One pass in the order of the instructions: what is known at every instruction, both ways of an
/// IF and every way out of a BLOCK brought together at its END (the least of each). A way that
/// stops the model leads nowhere.
pub fn least(code: &[Ins], pool: &[f64]) -> f64 {
    const MISSING: f64 = f64::NEG_INFINITY;
    // where each register and place is among the known values
    let registers = code.iter().flat_map(|i| i.writes().iter().chain(i.reads()).filter(|&&(_, file)| file == 0).map(move |&(k, _)| i.operands()[k as usize] as usize + 1)).max().unwrap_or(0);
    let mut start = [0usize; 4];
    for (_, space, first, count) in code.iter().filter_map(Ins::site) { start[space as usize + 1] = start[space as usize + 1].max((first + count) as usize); }
    start[0] = registers;
    for space in 1..4 { start[space] += start[space - 1]; }
    let place = |space: i32, index: i32| start[space as usize] + index as usize;
    let mut low: Known = Some(vec![MISSING; start[3]]);
    // per construct: its kind, what is known at its start, the ways out of it
    let mut frames: Vec<(i64, Known, Vec<Known>)> = Vec::new();
    let mut ends: Vec<Known> = Vec::new();
    let join = |ways: Vec<Known>| ways.into_iter().flatten().reduce(|mut a, b| { for (x, y) in a.iter_mut().zip(b) { *x = x.min(y); } a });
    for (position, i) in code.iter().enumerate() {
        let op = i.op as i64;
        match op {
            IF | BLOCK | LOOP => {
                // whatever a pass of the loop writes is not known at its start
                if let (LOOP, Some(known)) = (op, low.as_mut()) {
                    for j in &code[position..end_of(code, position)] {
                        for &(operand, file) in j.writes() { if file == 0 { known[j.operands()[operand as usize] as usize] = MISSING; } }
                        if matches!(j.op as i64, STORE | VSTORE | STOREX | CALL) { known[registers..].fill(MISSING); }
                    }
                }
                frames.push((op, low.clone(), Vec::new()));
            }
            ELSE => {
                let frame = frames.last_mut().expect("a construct");
                frame.2.push(low.take());
                low = frame.1.take();
            }
            END => {
                let (kind, start, mut ways) = frames.pop().expect("a construct");
                ways.push(low);
                if kind == IF { ways.push(start); }
                low = join(ways);
            }
            BR | BRIF | RET | TRAP => {
                let target = if matches!(op, BR | BRIF) { frames.len().checked_sub(1 + i.a as usize) } else { None };
                if op != TRAP && !target.is_some_and(|t| frames[t].0 == LOOP) {
                    match target { Some(t) => frames[t].2.push(low.clone()), None => ends.push(low.clone()) }
                }
                if op != BRIF { low = None; }
            }
            _ => {
                let Some(known) = low.as_mut() else { continue };
                let of = |known: &[f64], registers: &[i32]| registers.iter().map(|&r| known[r as usize]).fold(f64::INFINITY, f64::min);
                let value = match op {
                    CONST => pool[i.b as usize],
                    MOV => of(known, &[i.b]),
                    SELECT => of(known, &[i.c, i.d]),
                    MIN => of(known, &[i.b, i.c]),
                    MAX => of(known, &[i.b]).max(of(known, &[i.c])),
                    LOAD => known[place(i.b, i.c)],
                    STORE => of(known, &[i.c]),
                    _ => MISSING,
                };
                // (a NaN is not known either)
                let value = if value > MISSING { value } else { MISSING };
                match op {
                    STORE => known[place(i.a, i.b)] = value,
                    STOREX => known[start[i.a as usize]..start[i.a as usize + 1]].fill(MISSING),
                    CALL => known[start[i.b as usize]..start[i.b as usize + 1]].fill(MISSING),
                    _ => {}
                }
                for &(operand, file) in i.writes() { if file == 0 { known[i.operands()[operand as usize] as usize] = value; } }
            }
        }
    }
    ends.push(low);
    join(ends).map_or(MISSING, |known| known.get(place(OUT, 0)).copied().filter(|_| start[3] > start[2]).unwrap_or(MISSING))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::{Interp, run};
    use crate::model::Source;

    /// One parameter p (slot 0, the mark that it was given in slot 1, its value the step) and a
    /// slot 2 derived from it, q = p where p was given and 3 otherwise, which must be above one
    /// (else the model stops saying so); `init` writes q as `derive` does. `evaluate` writes
    /// dy[0] = (q > 1 ? 2 q : -1) + s y[0] with s in slot 3 (which it writes itself), and the
    /// model asks for steps of at most q / 2 + 1. Another parameter, n, takes 1 or 2 alone, and
    /// another, r, the model has as a number.
    fn text() -> String { with_evaluate(None) }

    /// The model, with another `evaluate` (its code, registers, bools) where one is given.
    fn with_evaluate(other: Option<(&[[i64; 6]], usize, usize)>) -> String {
        let derive = [[LOAD, 0, 0, 0, 0, 0], [LOAD, 1, 0, 1, 0, 0], [F2B, 0, 1, 0, 0, 0], [CONST, 2, 0, 0, 0, 0], [SELECT, 3, 0, 0, 2, 0], [STORE, 0, 2, 3, 0, 0],
                      [CONST, 4, 1, 0, 0, 0], [GT, 1, 3, 4, 0, 0], [NOT, 2, 1, 0, 0, 0], [IF, 2, 0, 0, 0, 0], [TRAP, 0, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0]];
        let evaluate = [
            [LOAD, 1, 0, 2, 0, 0], [CONST, 2, 1, 0, 0, 0], [GT, 0, 1, 2, 0, 0], [CONST, 3, 2, 0, 0, 0], [MOV, 4, 3, 0, 0, 0],
            [IF, 0, 0, 0, 0, 0], [CONST, 5, 3, 0, 0, 0], [MUL, 6, 1, 5, 0, 0], [MOV, 4, 6, 0, 0, 0], [ELSE, 0, 0, 0, 0, 0], [TRAP, 1, 0, 0, 0, 0], [END, 0, 0, 0, 0, 0],
            // (a choice the model's own constants decide: not the parameters', it stays)
            [BCONST, 3, 1, 0, 0, 0], [SELECT, 11, 3, 4, 0, 0], [MOV, 4, 11, 0, 0, 0],
            [LOAD, 7, 1, 0, 0, 0], [STORE, 0, 3, 7, 0, 0], [LOAD, 8, 0, 3, 0, 0], [MUL, 9, 8, 7, 0, 0], [ADD, 10, 4, 9, 0, 0], [STORE, 2, 0, 10, 0, 0]];
        let limit = [[LOAD, 1, 0, 2, 0, 0], [CONST, 2, 4, 0, 0, 0], [MUL, 3, 1, 2, 0, 0], [CONST, 4, 1, 0, 0, 0], [ADD, 5, 3, 4, 0, 0], [STORE, 2, 0, 5, 0, 0]];
        let code = |code: &[[i64; 6]]| code.iter().flatten().map(|v| v.to_string()).collect::<Vec<_>>().join(",");
        let (evaluate, nf, nb) = other.unwrap_or((&evaluate, 12, 4));
        format!(
            r#"{{"n_state": 1, "n_slot": 4, "pool": ["3.0", "1.0", "-1.0", "2.0", "0.5"],
                "functions": [{{"name": "init", "params": "", "nf": 4, "nb": 1, "ret": ["", 0], "code": [{}]}},
                              {{"name": "evaluate", "params": "f", "nf": {nf}, "nb": {nb}, "ret": ["", 0], "code": [{}]}},
                              {{"name": "sync", "params": "f", "nf": 1, "nb": 0, "ret": ["", 0], "code": []}},
                              {{"name": "record", "params": "f", "nf": 2, "nb": 0, "ret": ["", 0], "code": [{}]}},
                              {{"name": "derive", "params": "", "nf": 5, "nb": 3, "ret": ["", 0], "code": [{}]}},
                              {{"name": "limit", "params": "f", "nf": 6, "nb": 0, "ret": ["", 0], "code": [{}]}}],
                "entry": {{"init": 0, "evaluate": 1, "sync": 2, "reconcile": -1, "units": [], "actions": [], "derive": 4, "derived": [2], "limit": 5}},
                "run": {{"end": 1.0, "output_period": 0.5, "dt": 0.125, "time_eps": 1e-12, "action_times": [], "stop_on_trip": false}},
                "records": [{{"name": "states", "columns": ["t", "y"], "width": 1, "fid": 3}}], "slot_names": [],
                "parameters": [{{"name": "p", "slot": 0, "value": "0.125", "given": 1, "setting": "dt"}}, {{"name": "n", "slot": 3, "value": "1", "whole": true, "values": ["1", "2"]}}],
                "closed": [{{"name": "r", "message": "r is kept as a number: the electrical network is built with it"}}],
                "messages": ["q is not above one", "never"]}}"#,
            code(&derive[..6]), code(evaluate), code(&[[LOAD, 1, 1, 0, 0, 0], [STORE, 2, 0, 1, 0, 0]]), code(&derive), code(&limit))
    }

    /// The model with `values`, loaded and settled.
    fn model(values: &[(&str, f64)]) -> Result<Model, String> {
        let values: Vec<(String, f64)> = values.iter().map(|&(name, value)| (name.to_string(), value)).collect();
        let mut model = Model::load(&Model::with_values(text().as_bytes(), &values)?)?;
        settle(&mut model, &mut run).map(|_| model)
    }

    fn derivative(model: &Model) -> f64 {
        let mut slots = vec![0.0; model.n_slot];
        Parameter::place(&model.parameters, &mut slots);
        let (mut out, mut interp) = ([0.0], Interp::new(model));
        interp.call(model, model.entry.init, 0.0, &mut slots, &mut [0.0], &mut []);
        interp.call(model, model.entry.evaluate, 0.0, &mut slots, &mut [0.5], &mut out);
        out[0]
    }

    #[test]
    fn a_value_is_set_by_name_and_only_where_the_model_takes_it() {
        // the value is the step too, and the parameter is marked as given
        let set = model(&[("p", 1.25)]).expect("p = 1.25");
        assert_eq!((set.parameters[0].value, set.parameters[0].set, set.run.dt), (1.25, true, 1.25));
        let refused = |values: &[(&str, f64)]| model(values).err().expect("refused");
        assert_eq!(refused(&[("q", 1.0)]), "the model has no parameter q");
        assert_eq!(refused(&[("r", 1.0)]), "r is kept as a number: the electrical network is built with it; changing it needs a new model");
        assert_eq!(refused(&[("p", f64::NAN)]), "NaN is not a value p takes");
        assert_eq!(refused(&[("p", f64::INFINITY)]), "inf is not a value p takes");
        assert_eq!(refused(&[("n", 1.5)]), "1.5 is not a value n takes");
        assert_eq!(refused(&[("n", 3.0)]), "3 is not a value n takes");
        assert!(model(&[("n", 2.0)]).is_ok());
        assert_eq!(Model::assignments(["p = 0.5\n\nn=2"]).expect("two"), vec![("p".to_string(), 0.5), ("n".to_string(), 2.0)]);
        assert!(Model::assignments(["p"]).is_err() && Model::assignments(["p=x"]).is_err());
    }

    #[test]
    fn what_follows_from_the_values_is_derived_and_checked() {
        // q is p where p was given, 3 where it was not; slots 0 to 2 hold one value for a run, slot 3 does not
        assert_eq!(model(&[]).expect("defaults").fixed, vec![(0, 0.125), (1, 0.0), (2, 3.0)]);
        assert_eq!(model(&[("p", 1.5)]).expect("given").fixed, vec![(0, 1.5), (1, 1.0), (2, 1.5)]);
        // a q not above one stops the model, which says why
        assert_eq!(model(&[("p", 0.5)]).err(), Some("derive: the model stopped: q is not above one".to_string()));
        // and a step longer than the model allows (q / 2 + 1) is refused
        let error = model(&[("p", 4.0)]).err().expect("the step limit");
        assert!(error.starts_with("a step limit that can be 3, below the step 4"), "{error}");
        assert!(model(&[("p", 2.0)]).is_ok());
    }

    #[test]
    fn a_frozen_model_computes_what_the_open_one_does() {
        for values in [&[][..], &[("p", 1.5)], &[("p", 2.0), ("n", 2.0)]] {
            let open = model(values).expect("the model");
            let mut frozen = model(values).expect("the model");
            let did = freeze(&mut frozen, &mut run);
            // slots 0 to 2; (in evaluate) the load of q, the comparison, the product and the copy; the IF
            assert!(did.slots == 3 && did.constants >= 4 && did.choices == 1, "{values:?}: {did:?}");
            assert_eq!(derivative(&frozen).to_bits(), derivative(&open).to_bits());
            // what the parameter decides is gone and no fixed slot is read; the product with the
            // state stays, and so does the choice the model's own constant makes
            let code = &frozen.functions[frozen.entry.evaluate].code;
            assert!(code.iter().all(|i| !matches!(i.op as i64, IF | ELSE | TRAP | GT)));
            assert_eq!(code.iter().filter(|i| i.op as i64 == MUL).count(), 1);
            assert_eq!(code.iter().filter(|i| i.op as i64 == SELECT).count(), 1);
            assert!(code.iter().all(|i| !(i.op as i64 == LOAD && i.b == SLOTS && i.c < 3)));
            // `init` no longer stores q, which nothing reads; `derive` is as it was
            assert!(frozen.functions[frozen.entry.init].code.iter().all(|i| i.op as i64 != STORE));
            assert_eq!(frozen.functions[4].code.len(), open.functions[4].code.len());
            // a run of each, both engines' reference: the same rows
            let rows = |model: &Model| crate::sim::run(model, &mut Interp::new(model), None, f64::INFINITY).2.tables;
            assert_eq!(rows(&frozen).iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>(), rows(&open).iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>());
        }
    }

    #[test]
    fn a_number_lasts_until_its_register_is_assigned_where_control_may_not_go() {
        // r1 = q, then 2 q in an arm taken where y > 1 (a number either way, a different one); then a loop of three
        // passes that adds r4 (q at first, y more at each pass) to r1: what r1 is after it
        let evaluate = [[LOAD, 1, 0, 2, 0, 0], [LOAD, 2, 1, 0, 0, 0], [CONST, 3, 1, 0, 0, 0], [GT, 0, 2, 3, 0, 0],
                        [IF, 0, 0, 0, 0, 0], [ADD, 1, 1, 1, 0, 0], [END, 0, 0, 0, 0, 0],
                        [LOAD, 4, 0, 2, 0, 0], [CONST, 5, 0, 0, 0, 0], [MUL, 6, 1, 3, 0, 0],
                        [LOOP, 0, 0, 0, 0, 0], [MUL, 7, 4, 3, 0, 0], [ADD, 6, 6, 7, 0, 0], [ADD, 4, 4, 2, 0, 0], [SUB, 5, 5, 3, 0, 0], [GT, 1, 5, 3, 0, 0], [BRIF, 0, 1, 0, 0, 0], [END, 0, 0, 0, 0, 0],
                        [STORE, 2, 0, 6, 0, 0]];
        let model = |values: &[(&str, f64)]| {
            let values: Vec<(String, f64)> = values.iter().map(|&(name, value)| (name.to_string(), value)).collect();
            let mut model = Model::load(&Model::with_values(with_evaluate(Some((&evaluate, 8, 2))).as_bytes(), &values).expect("values")).expect("model");
            settle(&mut model, &mut run).expect("settled");
            model
        };
        for values in [&[][..], &[("p", 1.5)]] {
            let (open, mut frozen) = (model(values), model(values));
            freeze(&mut frozen, &mut run);
            for y in [-1.0, 0.25, 2.0] {
                let run = |model: &Model| {
                    let mut slots = vec![0.0; model.n_slot];
                    Parameter::place(&model.parameters, &mut slots);
                    let (mut out, mut interp) = ([0.0], Interp::new(model));
                    interp.call(model, model.entry.init, 0.0, &mut slots, &mut [0.0], &mut []);
                    interp.call(model, model.entry.evaluate, 0.0, &mut slots, &mut [y], &mut out);
                    out[0]
                };
                assert_eq!(run(&frozen).to_bits(), run(&open).to_bits(), "{values:?}, y = {y}");
            }
        }
    }

    #[test]
    fn a_model_with_other_values_is_another_model() {
        let name = |values: &[(&str, f64)]| {
            let values: Vec<(String, f64)> = values.iter().map(|&(name, value)| (name.to_string(), value)).collect();
            Source::Memory(&Model::with_values(text().as_bytes(), &values).expect("values")).name().expect("a name")
        };
        assert_eq!(name(&[("p", 1.5)]), name(&[("p", 1.5)]));
        assert_ne!(name(&[("p", 1.5)]), name(&[("p", 2.0)]));
        assert_ne!(name(&[("p", 1.5)]), name(&[]));
        // a prepared copy kept of one is never taken beside another (the binary format, as a host keeps it)
        let binary = |values: &[(&str, f64)]| {
            let values: Vec<(String, f64)> = values.iter().map(|&(name, value)| (name.to_string(), value)).collect();
            let model = Model::load(&Model::with_values(text().as_bytes(), &values).expect("values")).expect("model");
            model.save()
        };
        let (first, second) = (binary(&[("p", 1.5)]), binary(&[("p", 2.0)]));
        let (source, other) = (Source::Memory(&first), Source::Memory(&second));
        let (loaded, parts) = Model::read(&source, true).expect("first");
        let mut prepared = loaded;
        settle(&mut prepared, &mut run).expect("settled");
        crate::fold::prepare(&mut prepared, false, &mut run);
        let copy = prepared.save_beside(&source.name().unwrap(), &parts, &crate::model::Kept::default());
        assert!(Model::beside(&Source::Memory(&copy), &source, &source.name().unwrap()).is_ok());
        assert!(Model::beside(&Source::Memory(&copy), &other, &other.name().unwrap()).is_err());
        // and a prepared model has its values in its code: they are not set on it
        assert!(Model::with_values(&prepared.save(), &[("p".to_string(), 2.0)]).is_err());
    }

    #[test]
    fn a_stop_says_what_the_model_says_there() {
        let model = model(&[]).expect("the model");
        // q below one, behind the model's back: evaluate comes to its stop, which ends the run there
        let mut slots = vec![0.0; model.n_slot];
        slots[2] = 0.5;
        Interp::new(&model).call(&model, model.entry.evaluate, 0.0, &mut slots, &mut [0.5], &mut [0.0]);
        assert_eq!(crate::host::take().as_deref(), Some("evaluate: the model stopped: never"));
    }

    #[test]
    fn the_least_a_function_leaves_is_what_its_constants_and_choices_show() {
        let ins = |op: i64, a: i32, b: i32, c: i32, d: i32| Ins::new(op, [a, b, c, d, 0]);
        let pool = [1.0, 2.0, 5.0, f64::NAN];
        // the least of both arms, the larger of a MAX, what a store and a load carry, a stop that leads nowhere
        let code = [ins(LOAD, 0, 0, 0, 0), ins(F2B, 0, 0, 0, 0), ins(CONST, 1, 1, 0, 0), ins(IF, 0, 0, 0, 0), ins(CONST, 1, 2, 0, 0), ins(ELSE, 0, 0, 0, 0),
                     ins(CONST, 2, 0, 0, 0), ins(MAX, 1, 2, 1, 0), ins(END, 0, 0, 0, 0), ins(STORE, 0, 1, 1, 0), ins(LOAD, 3, 0, 1, 0),
                     ins(CONST, 4, 0, 0, 0), ins(IF, 0, 0, 0, 0), ins(TRAP, 0, 0, 0, 0), ins(END, 0, 0, 0, 0), ins(MIN, 5, 3, 1, 0), ins(STORE, 2, 0, 5, 0)];
        assert_eq!(least(&code, &pool), 2.0);
        // a NaN or anything computed is not known
        assert_eq!(least(&[ins(CONST, 0, 3, 0, 0), ins(STORE, 2, 0, 0, 0)], &pool), f64::NEG_INFINITY);
        assert_eq!(least(&[ins(CONST, 0, 1, 0, 0), ins(ADD, 1, 0, 0, 0), ins(STORE, 2, 0, 1, 0)], &pool), f64::NEG_INFINITY);
        // what a loop writes is not known where it begins
        let looped = [ins(CONST, 0, 2, 0, 0), ins(LOOP, 0, 0, 0, 0), ins(STORE, 2, 0, 0, 0), ins(CONST, 0, 0, 0, 0), ins(END, 0, 0, 0, 0)];
        assert_eq!(least(&looped, &pool), f64::NEG_INFINITY);
    }
}
