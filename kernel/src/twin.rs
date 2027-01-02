//! Functions that are one computation on different memory share their compiled code.
//!
//! A front end writes out each unit's functions separately, so a model with eight units of a kind
//! has every function of that kind eight times: the same instructions, naming other places in
//! memory and, where the units' parameters differ, other constants. Compiling costs by the
//! instruction, so eight copies cost eight times what one does, and each copy has to earn its
//! compiling by itself. Here such functions are found (`find`) and put in a class with one
//! `form`: the code of the first of them, the lead, with the places and constants that differ
//! between the members taken from `cells`, of which every member has its own. The back ends
//! compile the form once and run every member's calls in that code, each with its member's cells.
//! The interpreter knows nothing of this: it runs every member as it stands in the model, which
//! is also what a call does that leaves the shared code by an EXIT.
//!
//! What "the same computation" means is decided exactly, never by likeness: the same
//! instructions; registers the same up to renaming, one to one; every number that is not a
//! register, a place in memory or a constant the same; constants compared by value. The places in
//! memory must correspond one to one: the place a member names where the lead names another is
//! the same wherever the lead names that place, and two places of the lead are never one place
//! of the member. Then whatever holds of the lead's code and depends only on which of its places
//! are the same (what a store may overwrite, what `tier::cut` puts back before an EXIT) holds of
//! every member's.
//!
//! In a form, the places that are the same distance away in every member are a base of their own:
//! a memory instruction names base k as space 3 + k, and the code adds cell k, the member's
//! distance in bytes, to the start of the space the base lies in (`Class::bases`). Places all
//! members share keep their space. A constant that differs between members is read from the
//! cells, which are the last base. The interpreter never sees a form. `tier::cut` does, and the
//! passes a back end runs on what it compiles (`opt::ready`), which take a form as one function
//! with more spaces: two names of a form are one place or neighbours in every member exactly
//! when they are in the form (one space and the same or the next index), and that is all those
//! passes ask of memory. What they make of a form is therefore right for every member; a
//! constant in the cells is to them a place nothing writes, with a value they do not know.

use crate::model::{Ask, Function, Ins, Model};
use crate::ops::*;

/// In `Class::bases`: the base is the member's cells themselves.
pub const CELLS: u8 = 3;

/// Functions that share their code.
pub struct Class {
    /// The functions, in the model's order; the first is the lead.
    pub members: Vec<usize>,
    /// What is compiled for all of them: the lead's instructions, one for one (so that what an
    /// interpreter records of any member's calls says which parts of the form have run).
    pub form: Function,
    /// Per base the form names beyond the three spaces (base k as space 3 + k): the space it lies
    /// in, at the distance cell k holds; or `CELLS`.
    pub bases: Vec<u8>,
}

/// The classes of a model's functions.
pub struct Twins {
    /// per function: the first member of its class; itself if it has none
    lead: Vec<usize>,
    /// per function: its class among `classes`, if it is in one
    class: Vec<Option<u32>>,
    classes: Vec<Class>,
    /// Per function: the distances of its bases in bytes (as i64), then its constants (as f64),
    /// in the order the form names them. Nothing for a function in no class.
    cells: Vec<Box<[u64]>>,
}

impl Twins {
    /// Every function for itself.
    pub fn none(model: &Model) -> Twins {
        let count = model.functions.len();
        Twins { lead: (0..count).collect(), class: vec![None; count], classes: Vec::new(), cells: (0..count).map(|_| Box::default()).collect() }
    }

    /// The function whose tier, queue place and code stand for `fid`: the lead of its class.
    #[inline]
    pub fn lead(&self, fid: usize) -> usize { self.lead[fid] }

    /// The class `fid` is in, if any.
    pub fn class(&self, fid: usize) -> Option<&Class> { self.class[fid].map(|class| &self.classes[class as usize]) }

    pub fn classes(&self) -> &[Class] { &self.classes }

    /// The functions that run in the code made for `fid`'s class: `fid` alone if it has none.
    pub fn members(&self, fid: usize) -> &[usize] {
        match self.class(fid) { Some(class) => &class.members, None => &self.lead[fid..=fid] }
    }

    /// What a back end compiles for the class of `fid`: its form, or the function itself.
    pub fn function<'a>(&'a self, model: &'a Model, fid: usize) -> &'a Function {
        self.class(fid).map_or(&model.functions[fid], |class| &class.form)
    }

    /// The bases the code of `fid`'s class names beyond the three spaces (see `Class::bases`).
    pub fn bases(&self, fid: usize) -> &[u8] { self.class(fid).map_or(&[], |class| &class.bases) }

    /// What a call of `fid` gives its class's code. (Never read by code that names no base.)
    #[inline]
    pub fn cells(&self, fid: usize) -> *const u64 { self.cells[fid].as_ptr() }

    pub fn cell_values(&self, fid: usize) -> &[u64] { &self.cells[fid] }
}

/// How one function is another on other memory: per place in memory the lead's code names, in
/// the order of its instructions, how far away the other's place is; per constant, the other's value.
struct Relation {
    shifts: Vec<i64>,
    values: Vec<u64>,
}

/// A space and a place in it (or one past a place) as one number, to sort by. (A model has no
/// more than 2^28 places in a space, `Model::frame` sees to that.)
fn key(space: i32, place: i64) -> u32 { (space as u32) << 29 | place as u32 }

/// Whether `other` is `lead` on other memory and with other constants, and if so, how.
fn relate(pool: &[f64], lead: &Function, other: &Function) -> Option<Relation> {
    if lead.code.len() != other.code.len() || lead.params != other.params || lead.ret_kind != other.ret_kind { return None; }
    // the registers of the one as those of the other, per kind, and back: unset until met
    const UNSET: u32 = u32::MAX;
    let mut to = [vec![UNSET; lead.nf], vec![UNSET; lead.nb], vec![UNSET; lead.nv]];
    let mut from = [vec![UNSET; other.nf], vec![UNSET; other.nb], vec![UNSET; other.nv]];
    let mut same = |kind: usize, a: i32, b: i32| {
        let (a, b) = (a as usize, b as usize);
        if to[kind][a] == UNSET && from[kind][b] == UNSET { to[kind][a] = b as u32; from[kind][b] = a as u32; }
        to[kind][a] == b as u32
    };
    // parameters arrive in the first registers of their kind, and the result is read from one
    let reals = lead.params.iter().filter(|&&p| p != b'b').count();
    for r in 0..reals { same(0, r as i32, r as i32); }
    for r in 0..lead.params.len() - reals { same(1, r as i32, r as i32); }
    if lead.ret_kind > 0 && !same(lead.ret_kind as usize - 1, lead.ret as i32, other.ret as i32) { return None; }
    let mut relation = Relation { shifts: Vec::new(), values: Vec::new() };
    // the places: (space and first place, which place of the relation); and one past the last of each
    let mut places: Vec<(u32, u32)> = Vec::new();
    let mut ends: Vec<i64> = Vec::new();
    for (x, y) in lead.code.iter().zip(&other.code) {
        if x.op != y.op { return None; }
        let (vx, vy) = (x.operands(), y.operands());
        for (k, ask) in x.asks().iter().enumerate() {
            let fine = match ask {
                Ask::F => same(0, vx[k], vy[k]),
                Ask::B => same(1, vx[k], vy[k]),
                Ask::V => same(2, vx[k], vy[k]),
                Ask::Constant => { relation.values.push(pool[vy[k] as usize].to_bits()); true }
                // where a place is: looked at below, with the instruction as a whole
                Ask::One | Ask::Two | Ask::First => true,
                // a space, a number of places, a branch's depth, a lane, a bit: the same or it is another computation
                _ => vx[k] == vy[k],
            };
            if !fine { return None; }
        }
        if let (Some((_, space, first, count)), Some((_, _, second, _))) = (x.site(), y.site()) {
            places.push((key(space, first as i64), ends.len() as u32));
            ends.push(first as i64 + count as i64);
            relation.shifts.push(second as i64 - first as i64);
        }
    }
    // One distance per place: instructions whose places overlap agree on it. (Sorted by where they
    // start, each is compared with the stretch of overlapping ones before it, which agree already.)
    // And no place of the other for two of the lead's: where the stretches land, none overlaps the next.
    places.sort_unstable();
    let mut landed: Vec<(u32, u32)> = Vec::new();
    let (mut start, mut end, mut shift) = (0u32, 0u32, 0i64);
    for (at, &(first, place)) in places.iter().enumerate() {
        let place = place as usize;
        let last = first >> 29 << 29 | ends[place] as u32;
        if at > 0 && first < end {
            if relation.shifts[place] != shift { return None; }
            end = end.max(last);
            continue;
        }
        if at > 0 { landed.push((start.wrapping_add_signed(shift as i32), end.wrapping_add_signed(shift as i32))); }
        (start, end, shift) = (first, last, relation.shifts[place]);
    }
    if !places.is_empty() { landed.push((start.wrapping_add_signed(shift as i32), end.wrapping_add_signed(shift as i32))); }
    landed.sort_unstable();
    if landed.windows(2).any(|pair| pair[1].0 < pair[0].1) { return None; }
    Some(relation)
}

/// What decides early that two functions are not twins: everything `relate` wants the same,
/// folded into one number.
fn outline(function: &Function) -> u32 {
    let mut sum = 0xcbf29ce484222325u64 ^ function.code.len() as u64;
    let mut fold = |value: u64| sum = (sum ^ value).wrapping_mul(0x100000001b3).rotate_left(23);
    fold(function.ret_kind as u64);
    for &parameter in &function.params { fold(parameter as u64); }
    for i in &function.code {
        fold(i.op as u64);
        for (k, ask) in i.asks().iter().enumerate() {
            if !matches!(ask, Ask::F | Ask::B | Ask::V | Ask::Constant | Ask::One | Ask::Two | Ask::First) { fold(i.operands()[k] as u32 as u64); }
        }
    }
    (sum >> 32) as u32
}

/// The classes of `model`'s functions: every two functions that are the same computation on other
/// memory are in one class.
///
/// What this costs is in proportion to the functions that have another of their length: only
/// those are read (a model's longest functions are of one length each), once for their outline
/// and once more against the lead of each class with that outline, which is one class unless two
/// outlines fall together.
pub fn find(model: &Model) -> Twins {
    let mut twins = Twins::none(model);
    // (pairs of numbers of one size throughout, so that one way of sorting serves; lengths cut
    // down to that size only make more functions be looked at)
    let mut by_length: Vec<(u32, u32)> = model.functions.iter().enumerate().map(|(fid, function)| (function.code.len() as u32, fid as u32)).collect();
    by_length.sort_unstable();
    let mut by_outline: Vec<(u32, u32)> = Vec::new();
    for run in by_length.chunk_by(|a, b| a.0 == b.0) {
        if run.len() > 1 { for &(_, fid) in run { by_outline.push((outline(&model.functions[fid as usize]), fid)); } }
    }
    by_outline.sort_unstable();
    // the classes, by their leads: the model's order, so that the same model always gives the same classes
    let mut found: Vec<(Vec<usize>, Vec<Relation>)> = Vec::new();
    for run in by_outline.chunk_by(|a, b| a.0 == b.0) {
        let start = found.len();
        for &(_, fid) in run {
            let fid = fid as usize;
            // being twins goes both ways and carries over, so a function is in the first class whose lead it is a twin of
            let mut class = start;
            let relation = loop {
                let Some((members, _)) = found.get(class) else { break relate(&model.pool, &model.functions[fid], &model.functions[fid]).expect("a function is its own twin") };
                if let Some(relation) = relate(&model.pool, &model.functions[members[0]], &model.functions[fid]) { break relation; }
                class += 1;
            };
            if class == found.len() { found.push((Vec::new(), Vec::new())); }
            found[class].0.push(fid);
            found[class].1.push(relation);
        }
    }
    let mut order: Vec<(u32, u32)> = Vec::new();
    for (at, (members, _)) in found.iter().enumerate() { if members.len() > 1 { order.push((members[0] as u32, at as u32)); } }
    order.sort_unstable();
    for (_, at) in order {
        let (members, relations) = std::mem::take(&mut found[at as usize]);
        let class = twins.classes.len() as u32;
        let (form, bases, cells) = form(&model.functions[members[0]], &relations);
        for (&fid, cells) in members.iter().zip(cells) {
            twins.lead[fid] = members[0];
            twins.class[fid] = Some(class);
            twins.cells[fid] = cells;
        }
        twins.classes.push(Class { members, form, bases });
    }
    twins
}

/// The form of a class from its lead and how each member (the lead first) is related to it; the
/// bases the form names; and every member's cells.
fn form(lead: &Function, relations: &[Relation]) -> (Function, Vec<u8>, Vec<Box<[u64]>>) {
    let mut form = lead.clone();
    // The places that are the same distances away in every member, in one space, are one base:
    // its space and the first such place of the relations. Those at no distance in any member
    // stay what they are. (A base is looked for among those there are: a call pays for each.)
    let mut bases: Vec<(u8, usize)> = Vec::new();
    // Constants: the values the members have in one place of the code are one cell, a vector's
    // two a pair of cells side by side: the first such constant of the relations, how many, and
    // the first cell among those of constants.
    let mut constants: Vec<(usize, usize, usize)> = Vec::new();
    let mut cells = 0;
    // an instruction that reads its constants from cells, and from which
    let mut reads: Vec<(usize, usize)> = Vec::new();
    let (mut place, mut constant) = (0, 0);
    for (pc, i) in form.code.iter_mut().enumerate() {
        if let Some((operand, space, _, _)) = i.site() {
            if relations.iter().any(|relation| relation.shifts[place] != 0) {
                let like = |&(of, first): &(u8, usize)| of == space as u8 && relations.iter().all(|relation| relation.shifts[place] == relation.shifts[first]);
                let base = bases.iter().position(like).unwrap_or_else(|| { bases.push((space as u8, place)); bases.len() - 1 });
                if operand == 0 { i.a = 3 + base as i32 } else { i.b = 3 + base as i32 }
            }
            place += 1;
        }
        let count = i.asks().iter().filter(|ask| matches!(ask, Ask::Constant)).count();
        if (constant..constant + count).any(|k| relations.iter().any(|relation| relation.values[k] != relations[0].values[k])) {
            let like = |&(first, of, _): &(usize, usize, usize)| of == count && (0..count).all(|k| relations.iter().all(|relation| relation.values[constant + k] == relation.values[first + k]));
            let at = constants.iter().position(like).unwrap_or_else(|| { constants.push((constant, count, cells)); cells += count; constants.len() - 1 });
            reads.push((pc, constants[at].2));
        }
        constant += count;
    }
    let distances = bases.len();
    for (pc, cell) in reads {
        let i = &mut form.code[pc];
        // (the two are the only instructions that name constants)
        let read = if i.op as i64 == CONST { LOAD } else { VLOAD };
        *i = Ins::new(read, [i.a, 3 + distances as i32, (distances + cell) as i32, 0, 0]);
    }
    let mut all = Vec::new();
    for relation in relations {
        let mut cells: Vec<u64> = Vec::new();
        for &(_, first) in &bases { cells.push((relation.shifts[first] * 8) as u64); }
        for &(first, count, _) in &constants { cells.extend_from_slice(&relation.values[first..first + count]); }
        all.push(cells.into_boxed_slice());
    }
    let mut bases: Vec<u8> = bases.into_iter().map(|(space, _)| space).collect();
    if !constants.is_empty() { bases.push(CELLS); }
    (form, bases, all)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::interp::Interp;

    /// A model of the given functions (name, code); each has 16 f64, 4 bool and 2 vector
    /// registers, the time as parameter and returns f64 register 1. 40 slots, 8 states.
    fn model(functions: &[(&str, Vec<[i64; 6]>)]) -> Model {
        let bodies: Vec<String> = functions.iter().map(|(name, code)| {
            let flat: Vec<String> = code.iter().flatten().map(|v| v.to_string()).collect();
            format!(r#"{{"name": "{name}", "params": "f", "nf": 16, "nb": 4, "nv": 2, "ret": ["f", 1], "code": [{}]}}"#, flat.join(", "))
        }).collect();
        let records: Vec<String> = (0..functions.len()).map(|k| format!(r#"{{"name": "r{k}", "columns": [], "width": 8, "fid": {k}}}"#)).collect();
        let nothing = functions.len();
        let text = format!(
            r#"{{"n_state": 8, "n_slot": 40, "pool": ["0.0", "1.0", "2.5", "-3.0", "2.5"],
                "functions": [{}, {{"name": "nothing", "params": "", "nf": 1, "nb": 1, "ret": ["", 0], "code": []}}],
                "entry": {{"init": {nothing}, "evaluate": {nothing}, "sync": {nothing}, "reconcile": -1, "units": [], "actions": []}},
                "run": {{"end": 1.0, "output_period": 0.1, "dt": 0.01, "time_eps": 1e-10, "action_times": [], "stop_on_trip": false}},
                "records": [{}], "slot_names": []}}"#, bodies.join(", "), records.join(", "));
        Model::parse(&text).expect("test model")
    }

    /// A unit's function: reads its own slots at `own`, a place all units share, a table of three
    /// at `table` (by an index it reads), a pair at `pair`; its state at `state`; writes all of them.
    /// `gain` is a constant, `registers` are added to the numbers of the registers it uses freely.
    fn unit(own: i64, table: i64, pair: i64, state: i64, gain: i64, registers: i64) -> Vec<[i64; 6]> {
        let r = |k: i64| k + registers;
        vec![
            [LOAD, r(2), 0, own, 0, 0],             // own slot
            [LOAD, r(3), 0, 39, 0, 0],              // a slot every unit shares
            [CONST, r(4), gain, 0, 0, 0],
            [MUL, r(5), r(2), r(4), 0, 0],
            [ADD, r(5), r(5), r(3), 0, 0],
            [LOAD, r(6), 0, own + 1, 0, 0],         // an index: 0, 1 or 2
            [LOADX, r(7), 0, table, 3, r(6)],
            [ADD, r(5), r(5), r(7), 0, 0],
            [VLOAD, 0, 0, pair, 0, 0],
            [VCONST, 1, gain, 1, 0, 0],
            [VMUL, 0, 0, 1, 0, 0],
            [VSTORE, 0, pair, 0, 0, 0],
            [LOAD, r(8), 1, state, 0, 0],
            [LT, 1, r(8), r(5), 0, 0],
            [IF, 1, 0, 0, 0, 0],
            [STOREX, 0, table, 3, r(6), r(5)],
            [STORE, 1, state, r(5), 0, 0],
            [ELSE, 0, 0, 0, 0, 0],
            [STORE, 0, own, r(8), 0, 0],
            [STORE, 2, 3, r(8), 0, 0],              // the output is shared too
            [END, 0, 0, 0, 0, 0],
            [ADD, 1, r(5), 0, 0, 0],
        ]
    }

    fn classes(twins: &Twins) -> Vec<Vec<usize>> { twins.classes().iter().map(|class| class.members.clone()).collect() }

    /// Functions that are twins: on memory laid out differently for each (no one distance per
    /// space), with other registers, with a constant of another value and one of the same value
    /// at another place in the pool.
    #[test]
    fn twins_are_found() {
        let model = model(&[("a", unit(0, 10, 20, 0, 2, 0)), ("b", unit(2, 14, 30, 5, 2, 0)), ("c", unit(4, 17, 22, 2, 3, 3)), ("d", unit(6, 24, 32, 6, 4, 1))]);
        let twins = find(&model);
        assert_eq!(classes(&twins), vec![vec![0, 1, 2, 3]]);
        let class = twins.class(2).unwrap();
        // own slots, the table, the pair, the state are a base each; the constants are the last
        assert_eq!(class.bases, vec![0, 0, 0, 1, CELLS]);
        // the shared slot and the output stay where they are
        assert!(class.form.code.iter().any(|i| i.op as i64 == LOAD && (i.b, i.c) == (0, 39)));
        assert!(class.form.code.iter().any(|i| i.op as i64 == STORE && (i.a, i.b) == (2, 3)));
        // d's gain is the lead's value from another place in the pool: its cells say so, c's say -3
        let gain = |fid: usize| f64::from_bits(twins.cell_values(fid)[4]);
        assert_eq!([gain(0), gain(1), gain(2), gain(3)], [2.5, 2.5, -3.0, 2.5]);
        assert_eq!(twins.cell_values(1)[..4], [16, 32, 80, 40]);
        assert_eq!((twins.lead(3), twins.members(3), twins.members(4)), (0, &[0, 1, 2, 3][..], &[4][..]));
    }

    /// Functions that are not: each is the first with one thing changed.
    #[test]
    fn what_is_not_a_twin() {
        let first = || unit(0, 10, 20, 0, 2, 0);
        let changed = |pc: usize, operand: usize, value: i64| { let mut code = unit(2, 14, 30, 5, 2, 0); code[pc][operand] = value; code };
        let alone = |code: Vec<[i64; 6]>, why: &str| {
            let model = model(&[("a", first()), ("b", code)]);
            assert!(relate(&model.pool, &model.functions[0], &model.functions[1]).is_none(), "{why}");
            assert!(classes(&find(&model)).is_empty(), "{why}");
        };
        // (the unchanged one is a twin)
        assert_eq!(classes(&find(&model(&[("a", first()), ("b", changed(0, 0, LOAD))]))), vec![vec![0, 1]]);
        alone(changed(4, 0, SUB), "another instruction");
        alone(changed(4, 2, 3), "another register read: the shared slot's instead of the sum");
        alone(changed(3, 1, 6), "one register of the lead, two of the other");
        alone(changed(6, 4, 4), "a table of four");
        alone(changed(15, 3, 2), "a table of two stored to");
        alone(changed(12, 2, 0), "the state read from the slots");
        alone(changed(19, 1, 1), "another space");
        alone(changed(21, 1, 6), "another result");
        // The places: b's own slot is 2 where it is read and must be where it is stored; the pair
        // must not be read at one place and stored at another; the table read is the table stored.
        alone(changed(18, 2, 3), "one place of the lead, two of the other");
        alone(changed(11, 2, 31), "a pair stored one further than it was read");
        alone(changed(15, 2, 15), "a table stored one further than it was read");
        // two places of the lead that are one of the other: the own slot and the index
        alone(changed(5, 3, 2), "two places of the lead, one of the other");
        // the table reaching into the pair
        alone(changed(8, 3, 16), "a pair inside the table");
        // other parameters, another kind of result
        let mut other = model(&[("a", first()), ("b", unit(2, 14, 30, 5, 2, 0))]);
        other.functions[1].params.clear();
        assert!(classes(&find(&other)).is_empty(), "no parameter");
        // a result of another kind; a result read from another register (the registers of twins
        // correspond one to one, and the lead's result register is the other's)
        let pair = || model(&[("a", first()), ("b", unit(2, 14, 30, 5, 2, 0))]);
        let apart = |model: &Model, why: &str| assert!(relate(&model.pool, &model.functions[0], &model.functions[1]).is_none() && classes(&find(model)).is_empty(), "{why}");
        let mut other = pair();
        (other.functions[0].ret_kind, other.functions[1].ret_kind) = (1, 2);
        apart(&other, "a result of another kind");
        let mut other = pair();
        for function in &mut other.functions { (function.ret_kind, function.ret) = (1, 1); }
        assert_eq!(classes(&find(&other)), vec![vec![0, 1]], "the same result register");
        other.functions[1].ret = 2;
        apart(&other, "the result read from another register");
        // two registers of the lead that are one of the other, and the other way round, in the
        // smallest case: the sum of two constants against the sum of one with itself
        // (in registers that are neither the parameter's nor the result's, which correspond from the start)
        let two = vec![[CONST, 7, 0, 0, 0, 0], [CONST, 8, 0, 0, 0, 0], [ADD, 9, 7, 8, 0, 0], [STORE, 2, 0, 9, 0, 0]];
        let one = vec![[CONST, 7, 0, 0, 0, 0], [CONST, 7, 0, 0, 0, 0], [ADD, 9, 7, 7, 0, 0], [STORE, 2, 0, 9, 0, 0]];
        assert_eq!(classes(&find(&model(&[("a", two.clone()), ("b", two.clone())]))), vec![vec![0, 1]]);
        apart(&model(&[("a", two.clone()), ("b", one.clone())]), "two registers of the lead, one of the other");
        apart(&model(&[("a", one), ("b", two)]), "one register of the lead, two of the other");
        // a constant of another value alone does not part them: it becomes a cell
        let twins = find(&model(&[("a", first()), ("b", changed(2, 2, 3))]));
        assert_eq!(classes(&twins), vec![vec![0, 1]]);
        assert_eq!(f64::from_bits(*twins.cell_values(1).last().unwrap()), -3.0);
    }

    /// The same functions and nothing shifted: one class without bases or cells. Functions of
    /// one length that are not twins stay alone.
    #[test]
    fn the_same_function_twice() {
        let mut other = unit(0, 10, 20, 0, 2, 0);
        other[4][0] = SUB;
        let model = model(&[("a", unit(0, 10, 20, 0, 2, 0)), ("b", unit(0, 10, 20, 0, 2, 0)), ("c", other)]);
        let twins = find(&model);
        assert_eq!(classes(&twins), vec![vec![0, 1]]);
        assert!(twins.bases(1).is_empty() && twins.cell_values(1).is_empty());
        assert_eq!(twins.function(&model, 2).code.len(), model.functions[2].code.len());
    }

    /// A form run with a member's cells is that member: an interpreter of forms (the three spaces
    /// and the cells as one memory, as the back ends see it) against the interpreter of the model,
    /// for the form whole and cut down to what other members' calls reached, where a call that
    /// comes to an EXIT is run again by the model's interpreter from the memory the form left.
    #[test]
    fn a_form_is_every_member() {
        let model = model(&[("a", unit(0, 10, 20, 0, 2, 0)), ("b", unit(2, 14, 30, 5, 2, 0)), ("c", unit(4, 17, 22, 2, 3, 3)), ("d", unit(6, 24, 32, 6, 4, 1))]);
        let twins = find(&model);
        let class = twins.class(0).unwrap();
        let memory = |seed: usize| -> [Vec<f64>; 3] {
            let value = |k: usize| ((k * 7 + seed * 13) % 11) as f64 - 4.0;
            let mut slots: Vec<f64> = (0..40).map(value).collect();
            // the indices into the tables
            for own in [0, 2, 4, 6] { slots[own + 1] = ((seed + own) % 3) as f64; }
            [slots, (0..8).map(|k| value(k + 50)).collect(), (0..8).map(|k| value(k + 70)).collect()]
        };
        let (mut left, mut finished) = (0, 0);
        for seed in 0..40 {
            // what some calls of some members reached, as the record the form is cut down by
            let mut recorder = Interp::new(&model);
            let mut kept = Vec::new();
            for (k, &member) in class.members.iter().enumerate() {
                if (seed >> k) & 1 == 1 {
                    let [mut slots, mut y, mut out] = memory(seed + k);
                    recorder.call(&model, member, 0.5, &mut slots, &mut y, &mut out);
                    crate::tier::join(&mut kept, &[recorder.take(member)]);
                }
            }
            let short = crate::tier::cut(&class.form, &kept);
            for input in 0..6 {
                for &member in &class.members {
                    let [mut slots, mut y, mut out] = memory(input);
                    let whole = Interp::new(&model).call(&model, member, 0.25, &mut slots, &mut y, &mut out);
                    let expected: Vec<u64> = std::iter::once(whole).chain(slots).chain(y).chain(out).map(f64::to_bits).collect();
                    for form in [&class.form, &short] {
                        let [mut slots, mut y, mut out] = memory(input);
                        let mut result = run(form, &class.bases, twins.cell_values(member), &model.pool, 0.25, [&mut slots, &mut y, &mut out]);
                        if result.is_none() {
                            left += 1;
                            result = Some(Interp::new(&model).call(&model, member, 0.25, &mut slots, &mut y, &mut out));
                        } else {
                            finished += 1;
                        }
                        let got: Vec<u64> = result.into_iter().chain(slots).chain(y).chain(out).map(f64::to_bits).collect();
                        assert_eq!(got, expected, "member {member}, input {input}, record {seed}");
                    }
                }
            }
        }
        assert!(left > 100 && finished > 1000, "{left} calls left by an exit, {finished} finished");
    }

    /// The same through the compiler: the form, whole and cut down, compiled once and called as
    /// every member. A call that leaves the code is run again by the interpreter, as in a run;
    /// the form stores to a pair of places it has read before any exit, so those are put back
    /// through the member's bases.
    #[cfg(feature = "jit")]
    #[test]
    fn calls_through_shared_code() { through_shared_code(false); }

    /// And with the optimizer's passes left to the compiler, which runs them on the form: the
    /// bases are spaces to them, and the constants in the cells memory nothing writes.
    #[cfg(feature = "jit")]
    #[test]
    fn calls_through_shared_code_optimized_as_a_form() { through_shared_code(true); }

    #[cfg(feature = "jit")]
    fn through_shared_code(late: bool) {
        use crate::sim::Exec;
        let mut model = model(&[("a", unit(0, 10, 20, 0, 2, 0)), ("b", unit(2, 14, 30, 5, 2, 0)), ("c", unit(4, 17, 22, 2, 3, 3)), ("d", unit(6, 24, 32, 6, 4, 1))]);
        if late { crate::opt::prepare_late(&mut model, true); }
        let model = std::sync::Arc::new(model);
        let twins = find(&model);
        let class = twins.class(0).unwrap();
        let memory = |seed: usize| -> [Vec<f64>; 3] {
            let value = |k: usize| ((k * 7 + seed * 13) % 11) as f64 - 4.0;
            let mut slots: Vec<f64> = (0..40).map(value).collect();
            for own in [0, 2, 4, 6] { slots[own + 1] = ((seed + own) % 3) as f64; }
            [slots, (0..8).map(|k| value(k + 50)).collect(), (0..8).map(|k| value(k + 70)).collect()]
        };
        let outcome = |exec: &mut dyn Exec, member: usize, input: usize| -> Vec<u64> {
            let [mut slots, mut y, mut out] = memory(input);
            let result = exec.call(&model, member, 0.25, &mut slots, &mut y, &mut out);
            std::iter::once(result).chain(slots).chain(y).chain(out).map(f64::to_bits).collect()
        };
        let mut jit = crate::jit::Jit::new(&model, std::time::Instant::now());
        for seed in 0..16 {
            // the whole form, then the form cut down to what the members chosen by `seed` reached
            let mut kept = Vec::new();
            let mut recorder = Interp::new(&model);
            for (k, &member) in class.members.iter().enumerate() {
                if (seed >> k) & 1 == 1 { outcome(&mut recorder, member, seed + k); crate::tier::join(&mut kept, &[recorder.take(member)]); }
            }
            let short = crate::tier::cut(&class.form, &kept);
            let exit = short.code.iter().position(|i| i.op as i64 == EXIT);
            // (cut down to nothing, the form is an exit and no more)
            assert!(exit.is_none_or(|exit| exit == 0 || short.code[exit - 1].op as i64 == STORE && short.code[exit - 1].a >= 3), "before an exit, places are put back through a base");
            for form in [&class.form, &short] {
                jit.share(0, form);
                for input in 0..6 {
                    for &member in &class.members {
                        assert_eq!(outcome(&mut jit, member, input), outcome(&mut Interp::new(&model), member, input), "member {member}, input {input}, record {seed}");
                    }
                }
            }
        }
        let exits = jit.stats().exits;
        // (the arm that stores was reached by some records and not by others; the other arm is
        // never cut, see `tier::cut`: after the arm's store to the table nothing can be run again)
        assert!(exits > 30 && exits < 16 * 6 * 4, "{exits} calls left by an exit");
    }

    /// Run a form as the back ends compile it: every place through its base. None if the call
    /// came to an EXIT. (Only the instructions `unit` uses.)
    fn run(form: &Function, bases: &[u8], cells: &[u64], pool: &[f64], t: f64, spaces: [&mut Vec<f64>; 3]) -> Option<f64> {
        // one memory: the three spaces, then the cells; a base is where its places start in it
        let starts = [0, spaces[0].len(), spaces[0].len() + spaces[1].len()];
        let end = starts[2] + spaces[2].len();
        let mut memory: Vec<u64> = spaces.iter().flat_map(|space| space.iter().map(|v| v.to_bits())).chain(cells.iter().copied()).collect();
        let mut base: Vec<i64> = starts.iter().map(|&start| start as i64).collect();
        for (k, &space) in bases.iter().enumerate() {
            base.push(if space == CELLS { end as i64 } else { starts[space as usize] as i64 + cells[k] as i64 / 8 });
        }
        let (mut f, mut b, mut v) = (vec![0.0f64; form.nf], vec![false; form.nb], vec![[0.0f64; 2]; form.nv]);
        f[0] = t;
        let mut pc = 0;
        let mut result = Some(());
        while pc < form.code.len() {
            let i = &form.code[pc];
            pc += 1;
            let at = |space: i32, index: i32| (base[space as usize] + index as i64) as usize;
            let (fa, fb, fc) = (i.a as usize, i.b as usize, i.c as usize);
            match i.op as i64 {
                LOAD => f[fa] = f64::from_bits(memory[at(i.b, i.c)]),
                STORE => memory[at(i.a, i.b)] = f[fc].to_bits(),
                LOADX => { let index = f[i.e as usize] as i32; assert!(index >= 0 && index < i.d); f[fa] = f64::from_bits(memory[at(i.b, i.c + index)]); }
                STOREX => { let index = f[i.d as usize] as i32; assert!(index >= 0 && index < i.c); memory[at(i.a, i.b + index)] = f[i.e as usize].to_bits(); }
                VLOAD => v[fa] = [f64::from_bits(memory[at(i.b, i.c)]), f64::from_bits(memory[at(i.b, i.c + 1)])],
                VSTORE => { memory[at(i.a, i.b)] = v[fc][0].to_bits(); memory[at(i.a, i.b + 1)] = v[fc][1].to_bits(); }
                CONST => f[fa] = pool[fb],
                VCONST => v[fa] = [pool[fb], pool[fc]],
                MUL => f[fa] = f[fb] * f[fc],
                ADD => f[fa] = f[fb] + f[fc],
                VMUL => v[fa] = [v[fb][0] * v[fc][0], v[fb][1] * v[fc][1]],
                LT => b[fa] = f[fb] < f[fc],
                IF => if !b[fa] { pc = i.target as usize; },
                ELSE => pc = i.target as usize,
                END => {}
                EXIT => { result = None; break; }
                other => panic!("instruction {other} is not one of the test's"),
            }
        }
        for (k, space) in spaces.into_iter().enumerate() {
            for (index, value) in space.iter_mut().enumerate() { *value = f64::from_bits(memory[starts[k] + index]); }
        }
        result.map(|_| f[form.ret])
    }
}
