//! Machine code kept from one run of a model to the next, as a file's bytes.
//!
//! A compiler's output for a function is some bytes, the places in them where the address of a
//! host function goes, and an alignment. Kept with what it was made from (which function, which
//! of its parts: `tier::cut`), a later run can put the bytes in place instead of compiling.
//!
//! What a reader can check, it does: the sum over the file, that the file is for this kernel
//! build, this processor and this model's constants (`context`), every length against the bytes
//! that are there, every place an address goes against the code it goes into; and whoever uses a
//! piece checks that the function it would compile now is the one the piece was made from
//! (`Piece::sum`). All of that guards against accidents: a file cut short, written by another
//! build, left from a model that has changed. None of it says that the bytes compute the
//! function. Only compiling again could, which is what the file is there to save. Whoever can
//! write the file decides what the process runs.

use crate::model::Function;

/// A sum over words that come one after the other: the kernel's one sum (`model::Sum`), which
/// takes words two at a time; a word waits here for the one after it.
pub struct Sum { sum: crate::model::Sum, waits: Option<u64>, words: u64 }

impl Sum {
    pub fn new() -> Sum { Sum { sum: crate::model::Sum::START, waits: None, words: 0 } }

    pub fn word(&mut self, word: u64) {
        self.words += 1;
        match self.waits.take() {
            Some(first) => self.sum.add(first, word),
            None => self.waits = Some(word),
        }
    }

    /// Bytes, eight at a time (a megabyte takes a fraction of a millisecond; byte by byte it took
    /// longer than preparing a small model does), and their number.
    pub fn bytes(&mut self, bytes: &[u8]) {
        let mut words = bytes.chunks_exact(8);
        for word in &mut words { self.word(u64::from_le_bytes(word.try_into().unwrap())); }
        let mut last = [0u8; 8];
        last[..words.remainder().len()].copy_from_slice(words.remainder());
        self.word(u64::from_le_bytes(last));
        self.word(bytes.len() as u64);
    }

    /// (closed as `model::Sum` closes: the count, then twice nothing, so that the last words reach every bit)
    pub fn done(mut self) -> [u64; 2] {
        if let Some(first) = self.waits.take() { self.sum.add(first, 0); }
        self.sum.add(self.words, 0);
        for _ in 0..2 { self.sum.add(0, 0); }
        self.sum.words()
    }
}

/// (for what says what it is only by `Hash`)
impl std::hash::Hasher for Sum {
    fn write(&mut self, bytes: &[u8]) { self.bytes(bytes); }
    fn finish(&self) -> u64 { self.sum.words()[0] }
}

/// The sum of a function as it is given to a compiler, with the bases it names beyond the three
/// spaces (`twin::Class::bases`): everything of the function that the code made from it depends on.
/// (Where control instructions continue follows from the instructions.)
pub fn given(function: &Function, bases: &[u8]) -> [u64; 2] {
    let mut sum = Sum::new();
    for count in [function.nf, function.nb, function.nv, function.ret_kind as usize, function.ret] { sum.word(count as u64); }
    sum.bytes(&function.params);
    sum.bytes(bases);
    let pair = |low: i32, high: i32| low as u32 as u64 | (high as u32 as u64) << 32;
    for i in &function.code {
        sum.word(pair(i.op as i32, i.a));
        sum.word(pair(i.b, i.c));
        sum.word(pair(i.d, i.e));
    }
    sum.word(function.code.len() as u64);
    sum.done()
}

/// The parts marked in a record of what ran (`Interp::record`), as their places in order.
pub fn marks(reached: &[u8]) -> Vec<u32> {
    let mut marks = Vec::new();
    // (a record is mostly unmarked, and long for a long function: eight places at a look)
    for (at, eight) in reached.chunks(8).enumerate() {
        if eight.try_into().is_ok_and(|eight| u64::from_ne_bytes(eight) == 0) { continue; }
        marks.extend(eight.iter().enumerate().filter(|(_, mark)| **mark != 0).map(|(k, _)| (at * 8 + k) as u32));
    }
    marks
}

/// The record that has `marks`, for a function of `length` instructions; None if they are not
/// places in it, in order.
pub fn record(marks: &[u32], length: usize) -> Option<Vec<u8>> {
    if !marks.is_sorted_by(|a, b| a < b) || marks.last().is_some_and(|&last| last as usize >= length) { return None; }
    let mut reached = vec![0u8; marks.last().map_or(0, |&last| last as usize + 1)];
    for &mark in marks { reached[mark as usize] = 1; }
    Some(reached)
}

/// The code of one function, or of all the functions of a class.
#[derive(Clone, Debug, PartialEq)]
pub struct Piece {
    /// the function, or the lead of the class
    pub fid: u32,
    /// `given` of what the code was made from
    pub sum: [u64; 2],
    /// The parts of the function the code has (`marks`); None: all of it.
    pub parts: Option<Vec<u32>>,
    pub alignment: u32,
    pub bytes: Vec<u8>,
    /// Where in the bytes the address of a host function goes, eight bytes of it: the place and
    /// the instruction (`ops`) whose host function it is.
    pub calls: Vec<(u32, u32)>,
}

/// What a run leaves for the next.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Kept {
    /// What compiling has cost so far, in this run and those before it: nanoseconds, and the
    /// instructions given to the compiler. A run that starts with code starts with its price.
    pub price: [u64; 2],
    pub pieces: Vec<Piece>,
}

const MAGIC: &[u8; 8] = b"PESKCOD1";

impl Kept {
    /// As a file's bytes, for `read` with the same `context`: the sum of everything outside the
    /// pieces that their code depends on.
    pub fn write(&self, context: [u64; 2]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&[0u8; 16]);
        for word in context.into_iter().chain(self.price).chain([self.pieces.len() as u64]) { out.extend_from_slice(&word.to_le_bytes()); }
        for piece in &self.pieces {
            let parts = piece.parts.as_deref();
            for word in piece.sum { out.extend_from_slice(&word.to_le_bytes()); }
            for count in [piece.fid, parts.is_none() as u32, parts.map_or(0, |parts| parts.len() as u32), piece.alignment, piece.bytes.len() as u32, piece.calls.len() as u32] {
                out.extend_from_slice(&count.to_le_bytes());
            }
            for &mark in parts.unwrap_or(&[]) { out.extend_from_slice(&mark.to_le_bytes()); }
            out.resize(out.len().div_ceil(8) * 8, 0);
            for &(place, op) in &piece.calls { out.extend_from_slice(&place.to_le_bytes()); out.extend_from_slice(&op.to_le_bytes()); }
            out.extend_from_slice(&piece.bytes);
            out.resize(out.len().div_ceil(8) * 8, 0);
        }
        let mut sum = Sum::new();
        sum.bytes(&out[24..]);
        for (k, word) in sum.done().into_iter().enumerate() { out[8 + 8 * k..16 + 8 * k].copy_from_slice(&word.to_le_bytes()); }
        out
    }

    /// From a file's bytes. An error says why the file is not used: it is damaged, or not for `context`.
    pub fn read(bytes: &[u8], context: [u64; 2]) -> Result<Kept, &'static str> {
        // every length in the file is checked against the bytes that are there before anything is taken for it
        // (and what follows a part starts at a multiple of eight bytes, as `write` leaves it)
        let mut at = 0usize;
        let mut part = |len: usize| -> Result<&[u8], &'static str> {
            let part = at.checked_add(len).and_then(|end| bytes.get(at..end)).ok_or("the file is cut short")?;
            at = (at + len).div_ceil(8) * 8;
            Ok(part)
        };
        fn words<const N: usize>(bytes: &[u8]) -> [u64; N] { std::array::from_fn(|k| u64::from_le_bytes(bytes[8 * k..8 * k + 8].try_into().unwrap())) }
        fn counts(bytes: &[u8]) -> impl Iterator<Item = u32> + '_ { bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())) }
        if part(8)? != MAGIC { return Err("not a file of kept code"); }
        let stored: [u64; 2] = words(part(16)?);
        let mut sum = Sum::new();
        sum.bytes(bytes.get(24..).unwrap_or(&[]));
        if sum.done() != stored { return Err("the file is damaged"); }
        let [a, b, nanos, instructions, count] = words(part(40)?);
        if [a, b] != context { return Err("the code is for another kernel, processor or model"); }
        let mut pieces = Vec::new();
        for _ in 0..count {
            let sum = words(part(16)?);
            let [fid, whole, n_parts, alignment, n_bytes, n_calls] = std::array::from_fn({ let mut head = counts(part(24)?); move |_| head.next().unwrap() });
            let parts: Vec<u32> = counts(part((n_parts as usize).checked_mul(4).ok_or("the file is cut short")?)?).collect();
            let calls: Vec<(u32, u32)> = part((n_calls as usize).checked_mul(8).ok_or("the file is cut short")?)?
                .chunks_exact(8).map(|pair| { let mut pair = counts(pair); (pair.next().unwrap(), pair.next().unwrap()) }).collect();
            let code = part(n_bytes as usize)?.to_vec();
            // an address must lie in the code it is put into
            if calls.iter().any(|&(place, _)| place as usize + 8 > code.len()) { return Err("an address would go outside its code"); }
            if whole > 1 || (whole == 1 && n_parts > 0) || !alignment.is_power_of_two() || alignment > 4096 || code.is_empty() { return Err("a piece of the file makes no sense"); }
            pieces.push(Piece { fid, sum, parts: (whole == 0).then_some(parts), alignment, bytes: code, calls });
        }
        if at != bytes.len() { return Err("the file is not as long as what it says it holds"); }
        Ok(Kept { price: [nanos, instructions], pieces })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Kept {
        Kept { price: [123_456, 789], pieces: vec![
            Piece { fid: 3, sum: [1, 2], parts: None, alignment: 16, bytes: (0..37u8).collect(), calls: vec![(2, 7), (29, 9)] },
            Piece { fid: 5, sum: [3, 4], parts: Some(vec![0, 4, 9]), alignment: 1, bytes: vec![0xc3], calls: vec![] },
        ] }
    }

    #[test]
    fn written_and_read_back() {
        let kept = sample();
        assert_eq!(Kept::read(&kept.write([8, 9]), [8, 9]), Ok(kept));
        assert_eq!(Kept::read(&Kept::default().write([0, 0]), [0, 0]), Ok(Kept::default()));
    }

    /// A file for something else, cut short at any place, longer than it should be, or with any
    /// one bit changed is refused: no damage gets as far as code.
    #[test]
    fn a_damaged_file_is_refused() {
        let bytes = sample().write([8, 9]);
        assert!(Kept::read(&bytes, [8, 10]).is_err());
        for length in 0..bytes.len() { assert!(Kept::read(&bytes[..length], [8, 9]).is_err(), "cut to {length} bytes"); }
        let mut longer = bytes.clone();
        longer.extend_from_slice(&[0; 8]);
        assert!(Kept::read(&longer, [8, 9]).is_err());
        for bit in 0..bytes.len() * 8 {
            let mut damaged = bytes.clone();
            damaged[bit / 8] ^= 1 << (bit % 8);
            assert!(Kept::read(&damaged, [8, 9]).is_err(), "bit {bit} changed");
        }
    }

    /// What the sum cannot catch (a file made to deceive has the right sum) the lengths do: an
    /// address that would be written outside its code, counts that reach past the file.
    #[test]
    fn a_file_with_the_right_sum_and_wrong_contents_is_refused() {
        let mut kept = sample();
        kept.pieces[0].calls[1].0 = 30;
        assert!(Kept::read(&kept.write([8, 9]), [8, 9]).is_err());
        let mut kept = sample();
        kept.pieces[1].alignment = 3;
        assert!(Kept::read(&kept.write([8, 9]), [8, 9]).is_err());
        // a count that says more than is there
        let mut bytes = sample().write([8, 9]);
        bytes[56] = 200;
        let mut sum = Sum::new();
        sum.bytes(&bytes[24..]);
        for (k, word) in sum.done().into_iter().enumerate() { bytes[8 + 8 * k..16 + 8 * k].copy_from_slice(&word.to_le_bytes()); }
        assert!(Kept::read(&bytes, [8, 9]).is_err());
    }

    #[test]
    fn marks_and_records() {
        let reached = [0u8, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0];
        assert_eq!(marks(&reached), [1, 16, 17]);
        assert_eq!(record(&[1, 16, 17], 19).unwrap(), reached[..18]);
        assert!(record(&[1, 16, 17], 17).is_none());
        assert!(record(&[16, 1], 19).is_none());
        assert_eq!(record(&[], 0), Some(Vec::new()));
    }
}
