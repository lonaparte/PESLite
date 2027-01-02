//! A circuit's network with modes, as the export's tables (cpp.py `runtime_network_methods`): per mode a program of
//! scalar operations on the inputs. The translator hands the tables over as data (`Model::networks`) and calls the
//! network with `ops::NETWORK`; the kernel makes the instructions of each call when it loads the model (`code`),
//! one or a few per operation, so what runs is what translated code runs, with the numbers the export's loop makes.
use crate::model::Ins;
use crate::ops;

/// The operations of a program, as the export numbers them (cpp.py `_NETWORK_OPERATIONS`, in order).
pub const OPERATIONS: [&str; 19] = ["constant", "input", "neg", "abs", "+", "-", "*", "/", "<", "<=", ">", ">=", "==", "!=", "max", "min", "and", "or", "select"];

/// One network's tables, as the model holds them: one list of numbers (read with the reader the model has for lists
/// of numbers), in this order: the inputs, the outputs, the slots, the operations, the coefficients, the model's
/// constant +0; per slot the constant that is its mode (whole numbers, ascending: a mode's place among them is its
/// slot); per slot where its program begins, and where the last ends; per operation which one (`OPERATIONS`), then
/// per operation its first, second and third operand (a value of its program made before it; for "constant" one
/// of the coefficients, for "input" an input); the coefficients (constants of the model); per slot `outputs` values
/// of its program (one its program does not make is zero: the export clears the values before each run); per slot
/// the stop where the export fails in that mode, then the stop for a mode that is none (TRAP's code + 1; 0: none).
pub struct Network<'a> {
    pub inputs: usize,
    pub outputs: usize,
    pub zero: u32,
    pub modes: &'a [u32],
    pub offsets: &'a [u32],
    pub operations: &'a [u32],
    pub first: &'a [u32],
    pub second: &'a [u32],
    pub third: &'a [u32],
    pub coefficients: &'a [u32],
    pub roots: &'a [u32],
    pub stops: &'a [u32],
}

impl<'a> Network<'a> {
    /// The parts of a network's list; None where the list is not as long as its counts say.
    pub fn of(list: &'a [u32]) -> Option<Network<'a>> {
        let [inputs, outputs, slots, count, coefficients, zero]: [u32; 6] = list.get(..6)?.try_into().ok()?;
        let mut rest = &list[6..];
        let (slots, count) = (slots as usize, count as usize);
        let mut take = |n: usize| -> Option<&'a [u32]> { let (part, after) = rest.split_at_checked(n)?; rest = after; Some(part) };
        let network = Network {
            inputs: inputs as usize, outputs: outputs as usize, zero,
            modes: take(slots)?, offsets: take(slots.checked_add(1)?)?, operations: take(count)?, first: take(count)?,
            second: take(count)?, third: take(count)?, coefficients: take(coefficients as usize)?,
            roots: take(slots.checked_mul(outputs as usize)?)?, stops: take(slots + 1)?,
        };
        rest.is_empty().then_some(network)
    }

    /// Everything named is there and fits the rest, so that the instructions made from it need no checks: the model's
    /// constants (`pool`) for the modes, the coefficients and the zero; an operand names an input or a value its
    /// program has made before it.
    pub fn check(&self, pool: &[f64]) -> Result<(), String> {
        let slots = self.modes.len();
        let constant = |k: u32| pool.get(k as usize).copied();
        let modes: Option<Vec<f64>> = self.modes.iter().map(|&k| constant(k)).collect();
        let fits = modes.is_some_and(|modes| modes.iter().all(|m| *m >= 0.0 && m.fract() == 0.0) && modes.windows(2).all(|w| w[0] < w[1]))
            && self.offsets[0] == 0 && self.offsets[slots] as usize == self.operations.len() && self.offsets.windows(2).all(|w| w[0] <= w[1])
            && self.stops.iter().all(|&s| s <= i32::MAX as u32) && self.stops[slots] > 0
            && self.coefficients.iter().all(|&k| constant(k).is_some()) && constant(self.zero).is_some_and(|z| z.to_bits() == 0)
            && self.inputs < 1 << 28 && self.outputs < 1 << 28;
        if !fits { return Err("a network whose tables do not fit together".into()); }
        for slot in 0..slots {
            for absolute in self.offsets[slot] as usize..self.offsets[slot + 1] as usize {
                let index = (absolute - self.offsets[slot] as usize) as u32;
                let (a, b, c) = (self.first[absolute], self.second[absolute], self.third[absolute]);
                let ok = match self.operations[absolute] {
                    0 => (a as usize) < self.coefficients.len(),
                    1 => (a as usize) < self.inputs,
                    2 | 3 => a < index,
                    4..=17 => a < index && b < index,
                    18 => a < index && b < index && c < index,
                    _ => false,
                };
                if !ok { return Err(format!("network operation {absolute} names what its program does not have before it")); }
            }
        }
        Ok(())
    }

    /// The most values one program makes.
    pub fn values(&self) -> usize { self.offsets.windows(2).map(|w| (w[1] - w[0]) as usize).max().unwrap_or(0) }

    /// The registers a call's instructions take of their own (`code`): f64, bool.
    pub fn registers(&self) -> (usize, usize) { (self.values() + 2, 2) }
}

/// The instructions of one call: the mode in register `mode` and the inputs after it, the outputs into the registers
/// from `results` on. Per slot, behind a comparison of the mode with the slot's: its stop, or its program (into
/// registers of their own from `f0`: the values, the zero, the slot's mode), the outputs moved out, and out of the
/// call; a mode
/// that is none stops the model. Bool registers `b0` and `b0 + 1`. Each operation as the export writes it: a
/// comparison is 1 or 0; "and", "or", "select" test a value with `!= 0.0`; max and min are `std::max` and `std::min`
/// (`MAX`, `MIN`).
pub fn code(n: &Network<'_>, mode: usize, results: usize, f0: usize, b0: usize, code: &mut Vec<Ins>) {
    let ins = |op: i64, [a, b, c, d]: [usize; 4]| Ins::new(op, [a as i32, b as i32, c as i32, d as i32, 0]);
    let (zero, slot_mode, b, c) = (f0 + n.values(), f0 + n.values() + 1, b0, b0 + 1);
    code.push(ins(ops::BLOCK, [0; 4]));
    code.push(ins(ops::CONST, [zero, n.zero as usize, 0, 0]));
    for slot in 0..n.modes.len() {
        code.push(ins(ops::CONST, [slot_mode, n.modes[slot] as usize, 0, 0]));
        code.push(ins(ops::EQ, [b, mode, slot_mode, 0]));
        code.push(ins(ops::IF, [b, 0, 0, 0]));
        if n.stops[slot] > 0 {
            code.push(ins(ops::TRAP, [n.stops[slot] as usize - 1, 0, 0, 0]));
        } else {
            let (begin, end) = (n.offsets[slot] as usize, n.offsets[slot + 1] as usize);
            for absolute in begin..end {
                let (a, bb, cc) = (n.first[absolute] as usize, n.second[absolute] as usize, n.third[absolute] as usize);
                let (v, va, vb, vc) = (f0 + absolute - begin, f0 + a, f0 + bb, f0 + cc);
                // (the arithmetic and comparisons by the instruction each is; a comparison's 1 or 0 is made with B2F)
                const SAME: [i64; 16] = [ops::NEG, ops::ABS, ops::ADD, ops::SUB, ops::MUL, ops::DIV, ops::LT, ops::LE, ops::GT, ops::GE, ops::EQ, ops::NE, ops::MAX, ops::MIN, 0, 0];
                match n.operations[absolute] {
                    0 => code.push(ins(ops::CONST, [v, n.coefficients[a] as usize, 0, 0])),
                    1 => code.push(ins(ops::MOV, [v, mode + 1 + a, 0, 0])),
                    operation @ 8..=13 => {
                        code.push(ins(SAME[operation as usize - 2], [b, va, vb, 0]));
                        code.push(ins(ops::B2F, [v, b, 0, 0]));
                    }
                    operation @ 2..=15 => code.push(ins(SAME[operation as usize - 2], [v, va, if operation < 4 { 0 } else { vb }, 0])),
                    operation @ (16 | 17) => {
                        code.push(ins(ops::NE, [b, va, zero, 0]));
                        code.push(ins(ops::NE, [c, vb, zero, 0]));
                        code.push(ins(if operation == 16 { ops::AND } else { ops::OR }, [b, b, c, 0]));
                        code.push(ins(ops::B2F, [v, b, 0, 0]));
                    }
                    _ => {
                        code.push(ins(ops::NE, [b, va, zero, 0]));
                        code.push(ins(ops::SELECT, [v, b, vb, vc]));
                    }
                }
            }
            for (k, &root) in n.roots[slot * n.outputs..(slot + 1) * n.outputs].iter().enumerate() {
                let from = if (root as usize) < end - begin { f0 + root as usize } else { zero };
                code.push(ins(ops::MOV, [results + k, from, 0, 0]));
            }
            code.push(ins(ops::BR, [1, 0, 0, 0]));
        }
        code.push(ins(ops::END, [0; 4]));
    }
    code.push(ins(ops::TRAP, [n.stops[n.modes.len()] as usize - 1, 0, 0, 0]));
    code.push(ins(ops::END, [0; 4]));
}
