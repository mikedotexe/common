//! One level of the halving for G1, eight pairs at a time.
//!
//! The halving in [`super`] adds the points of every bucket in pairs, and the
//! additions of different pairs share nothing but the inversion. A 512-bit
//! register has eight 64-bit lanes, and AVX-512 IFMA multiplies in all eight
//! at once, so eight pairs can be added for little more than the price of
//! one. [`add_pairs`] is written over [`Lanes`], the arithmetic that such a
//! register offers. The AVX-512 IFMA kernel implements it, and so does a
//! plain model of that kernel, which lets the tests run everything here on
//! any machine.
//!
//! # Arithmetic
//!
//! A lane holds an integer in eight limbs of 52 bits, and is *normalized*
//! when every limb is below `2^52`. [`Lanes::mul`] is Montgomery
//! multiplication with `2^416`: of normalized lanes `a` and `b` it returns a
//! normalized lane that is `a * b / 2^416` modulo `p`, and below
//! `a * b / 2^416 + p`.
//!
//! Sums and differences are taken limb by limb and carry nothing, so their
//! limbs are wider than 52 bits until [`Lanes::normalize`] carries them. A
//! difference is kept from going below zero by adding a multiple of `p`
//! first: see [`bias`]. Nothing is reduced modulo `p` on the way. Only what
//! is written back is made canonical, by subtracting the multiples of `p`
//! that its bounds call for.
//!
//! # Factors of two
//!
//! [`Fp`] stores `x` as the integer `x * 2^384` modulo `p`, and the lanes
//! hold those integers as they are. A product of two of them in the lanes is
//! therefore `2^32` times smaller than the integer [`Fp`] would store for it.
//! Nothing is converted to make up for that. With `d = x2 - x1` and the slope
//! `s = (y2 - y1) / d` of a pair:
//!
//! - the shared inversion hands each lane `2^432 / d` where `2^384 / d` would
//!   be the form of a field element, at the cost of one multiplication for a
//!   whole level;
//! - the slope then comes out as `s * 2^400`, and its square as
//!   `s^2 * 2^384`, the form of an `x`;
//! - and the slope is shifted left by 16 bits before it multiplies
//!   `x1 - x3`, which gives `s * (x1 - x3) * 2^384`, the form of a `y`.

use alloc::vec::Vec;

use crate::fp::{Fp, INV, MODULUS, R2};

/// Integers to a register.
pub(crate) const LANES: usize = 8;
/// Limbs to an integer.
pub(crate) const LIMBS: usize = 8;
/// Bits to a limb.
const BITS: usize = 52;
pub(crate) const MASK: u64 = (1 << BITS) - 1;

/// One integer's limbs, least significant first.
pub(crate) type Limbs = [u64; LIMBS];

/// Eight integers below `2^384`, laid out for a register to read: element
/// `lane` of `words[i]` is the `i`-th 64-bit word of the integer in that
/// lane, as [`Fp`] holds it.
pub(crate) type Words = [[u64; LANES]; 6];

/// The pairs are laid out for the registers this many batches of eight at a
/// time, so that what is laid out stays in the nearest cache.
const BLOCK: usize = 16;

/// Fork only: when not zero, used in place of `BLOCK`.
pub static BLOCK_OVERRIDE: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Fork only: whether to add every pair by itself, whatever the CPU has.
pub static LANES_OFF: core::sync::atomic::AtomicBool = core::sync::atomic::AtomicBool::new(false);

/// Fork only: how many levels the lanes have added.
pub static LEVELS_IN_LANES: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Fork only: how many levels the lanes were asked for and handed back.
pub static LEVELS_HANDED_BACK: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Converts a little-endian 384-bit integer to radix `2^52`.
const fn to_radix52(x: &[u64; 6]) -> Limbs {
    let mut out = [0u64; LIMBS];
    let mut i = 0;
    while i < LIMBS {
        let bit = i * BITS;
        let (w, s) = (bit / 64, bit % 64);
        let mut v = x[w] >> s;
        if s + BITS > 64 && w + 1 < 6 {
            v |= x[w + 1] << (64 - s);
        }
        out[i] = v & MASK;
        i += 1;
    }
    out
}

/// `multiple * p`, normalized. It must be below `2^416`.
const fn times_p(multiple: u64) -> Limbs {
    let p = to_radix52(&MODULUS);
    let mut out = [0u64; LIMBS];
    let mut carry = 0;
    let mut i = 0;
    while i < LIMBS {
        let limb = p[i] * multiple + carry;
        out[i] = limb & MASK;
        carry = limb >> BITS;
        i += 1;
    }
    assert!(carry == 0);
    out
}

/// The modulus.
pub(crate) const P: Limbs = times_p(1);

/// Twice the modulus.
pub(super) const TWICE_P: Limbs = times_p(2);

/// `-p^-1 mod 2^52`: the low bits of the scalar code's `-p^-1 mod 2^64`.
pub(crate) const NEG_INV: u64 = INV & MASK;

/// `multiple * p`, arranged so that [`Lanes::sub`] can subtract a lane from
/// it limb by limb without a borrow: every limb below the top one has `2^54`
/// added, taken as 4 from the limb above it.
///
/// The limbs below the top one are then at least `2^54 - 4`, more than the
/// same limb of a normalized lane or of a sum of up to three. The top limb is
/// that of `multiple * p` less 4, which covers the top limb of any such lane
/// that is at most `(multiple - 1) * p + p / 2`.
const fn bias(multiple: u64) -> Limbs {
    let mut out = times_p(multiple);
    out[0] += 1 << 54;
    let mut i = 1;
    while i + 1 < LIMBS {
        out[i] += (1 << 54) - 4;
        i += 1;
    }
    assert!(out[LIMBS - 1] >= 4);
    out[LIMBS - 1] -= 4;
    out
}

pub(super) const BIAS_2P: Limbs = bias(2);
pub(super) const BIAS_3P: Limbs = bias(3);

/// The field element `2^48`, which takes `2^384 / d` to `2^432 / d`.
const TWO_48: Fp = Fp::from_raw_unchecked([1 << 48, 0, 0, 0, 0, 0]).mul(&R2);

/// Eight integers in the lanes of a register, and the arithmetic on them.
pub(crate) trait Lanes: Copy {
    /// The proof that the lanes can be used, which making them takes.
    type Cpu: Copy;

    /// Reads eight integers below `2^384`. The lanes are normalized.
    fn from_words(cpu: Self::Cpu, words: &Words) -> Self;

    /// Writes out normalized lanes that are below `2^384`.
    fn to_words(&self) -> Words;

    /// Adds limb by limb, carrying nothing.
    fn add(&self, rhs: &Self) -> Self;

    /// Returns `self + bias - rhs` limb by limb, carrying nothing. `bias` is
    /// a multiple of `p` from [`bias`] whose every limb is at least the same
    /// limb of `rhs`, so no limb goes below zero.
    fn sub(&self, rhs: &Self, bias: &Limbs) -> Self;

    /// Carries what each limb holds above 52 bits into the next limb. The
    /// lanes keep their integers, which must be below `2^416`, and become
    /// normalized. No limb may be `2^63` or more.
    fn normalize(&self) -> Self;

    /// Subtracts `multiple`, a normalized multiple of `p`, from the
    /// normalized lanes that are at least as large.
    fn reduce(&self, multiple: &Limbs) -> Self;

    /// Returns normalized lanes below `2^400` times `2^16`, normalized.
    fn shl16(&self) -> Self;

    /// Returns `self * rhs / 2^416` modulo `p` for normalized lanes whose
    /// product is below `2^831`. The result is normalized and below
    /// `self * rhs / 2^416 + p`.
    fn mul(&self, rhs: &Self) -> Self;
}

/// `x1`, `y1`, `x2` and `y2` of a batch of eight pairs, on a boundary that
/// lets a register be read from one line of the cache.
#[derive(Clone, Copy)]
#[repr(align(64))]
struct Batch([Words; 4]);

/// The working memory of [`add_pairs`], kept from one level to the next.
pub(crate) struct Scratch<V> {
    /// Where the first point of each pair is, and where the sum goes.
    pairs: Vec<(usize, usize)>,
    /// The batches of a block.
    block: Vec<Batch>,
    /// For each batch, from the last one back: the product of its
    /// denominators and of those of the batches after it.
    suffixes: Vec<V>,
}

impl<V> Default for Scratch<V> {
    fn default() -> Self {
        Self {
            pairs: Vec::new(),
            block: Vec::new(),
            suffixes: Vec::new(),
        }
    }
}

/// Puts the integer of a field element in `lane` of `words`.
fn lay_out(words: &mut Words, lane: usize, element: &Fp) {
    for (word, limb) in words.iter_mut().zip(element.0) {
        word[lane] = limb;
    }
}

/// The eight integers that `of` gives for each lane's field element.
fn words_of(of: impl Fn(usize) -> Fp) -> Words {
    let mut words = [[0; LANES]; 6];
    for lane in 0..LANES {
        lay_out(&mut words, lane, &of(lane));
    }
    words
}

/// The field element whose integer is in `lane` of `words`. The integer must
/// be below `p`.
fn element_of(words: &Words, lane: usize) -> Fp {
    Fp(core::array::from_fn(|word| words[word][lane]))
}

/// The residues of normalized lanes that are below `4p`.
#[inline(always)]
fn residue_below_4p<V: Lanes>(lanes: &V) -> V {
    lanes.reduce(&TWICE_P).reduce(&P)
}

/// The residues of normalized lanes that are below `5p`.
#[inline(always)]
fn residue_below_5p<V: Lanes>(lanes: &V) -> V {
    lanes.reduce(&TWICE_P).reduce(&P).reduce(&P)
}

/// Adds the points of every bucket in pairs, eight pairs at a time: one level
/// of the halving, for buckets laid out as [`halve`](super::halve) has them.
/// Bucket `b` is the `lens[b]` points from `points[starts[b]]` on, before and
/// after.
///
/// Returns `false`, with nothing changed, if the two points of some pair have
/// the same `x`. Such a pair is a doubling, or it cancels: the caller takes
/// it out of its bucket and asks again.
///
/// # The shared inversion
///
/// The pairs are taken eight at a time, a batch, in the order of the buckets.
/// Each lane multiplies together the denominators it meets, from the last
/// batch back, and keeps the product so far for every batch. The eight
/// products of everything are inverted with one inversion. From the first
/// batch on, each batch then takes its own inverses out of what the inversion
/// gave: times the product kept for the batch after it, that is the inverse
/// of its denominators, and times its denominators, that is what the next
/// batch needs.
///
/// # Bounds
///
/// The coordinates are below `p`, which is below `2^381`. With every
/// difference biased as its subtrahend needs:
///
/// - a denominator `x2 + 2p - x1`, and a numerator likewise, is below `3p`;
/// - every product is below `2p`, because one of its factors is below `3p`
///   and the other below `2^398`: together they are below `2^781`, which is
///   `2^365` once divided;
/// - `s^2 + 3p - x1 - x2` is below `5p`;
/// - the slope is below `2p`, so shifted by 16 bits it is below `2^398`;
/// - `s * (x1 + 2p - x3) + 2p - y1` is below `4p`.
#[inline(always)]
pub(crate) fn add_pairs<V: Lanes>(
    cpu: V::Cpu,
    points: &mut [(Fp, Fp)],
    starts: &[usize],
    lens: &mut [usize],
    scratch: &mut Scratch<V>,
) -> bool {
    let Scratch {
        pairs,
        block,
        suffixes,
    } = scratch;

    // Where each pair is read from, and where its sum is written: over the
    // front of its bucket, as the halving has it.
    pairs.clear();
    for (&start, &len) in starts.iter().zip(lens.iter()) {
        for pair in 0..len / 2 {
            pairs.push((start + 2 * pair, start + pair));
        }
    }
    // A last batch that the pairs do not fill repeats the last pair, and what
    // the lanes make of the repeats is not written anywhere.
    let Some(&last) = pairs.last() else {
        return false;
    };
    let batches = pairs.len().div_ceil(LANES);
    let block_size = match BLOCK_OVERRIDE.load(core::sync::atomic::Ordering::Relaxed) {
        0 => BLOCK,
        forced => forced,
    };
    if block.len() < block_size.min(batches) {
        block.resize(block_size.min(batches), Batch([[[0; LANES]; 6]; 4]));
    }

    // From the last batch back, each lane multiplies its denominators
    // together. A product of `k` of them is `2^(416 - 32 k)` times the
    // product of the differences. Nothing is written to the points here, so
    // a pair that cannot be added this way is met before anything changes.
    suffixes.clear();
    for group in pairs.chunks(LANES * block_size).rev() {
        let laid_out = &mut block[..group.len().div_ceil(LANES)];
        for (batch, Batch([x1s, _, x2s, _])) in laid_out.iter_mut().enumerate() {
            for lane in 0..LANES {
                let (first, _) = group.get(LANES * batch + lane).copied().unwrap_or(last);
                let (x1, x2) = (&points[first].0, &points[first + 1].0);
                // An element has one integer, so the integers tell.
                if x1.0 == x2.0 {
                    return false;
                }
                lay_out(x1s, lane, x1);
                lay_out(x2s, lane, x2);
            }
        }
        for Batch([x1, _, x2, _]) in laid_out.iter().rev() {
            let (x1, x2) = (V::from_words(cpu, x1), V::from_words(cpu, x2));
            let denominator = x2.sub(&x1, &BIAS_2P).normalize();
            let product = match suffixes.last() {
                Some(product) => product.mul(&denominator),
                None => denominator,
            };
            suffixes.push(product);
        }
    }

    // One inversion for the eight products. No denominator is zero, so no
    // product is.
    let totals = residue_below_4p(&suffixes[batches - 1]).to_words();
    let totals: [Fp; LANES] = core::array::from_fn(|lane| element_of(&totals, lane));
    let mut products = totals;
    for lane in 1..LANES {
        products[lane] = products[lane - 1] * totals[lane];
    }
    let inverted = if super::VARTIME_INVERSION.load(core::sync::atomic::Ordering::Relaxed) {
        products[LANES - 1].invert_vartime()
    } else {
        Option::<Fp>::from(products[LANES - 1].invert())
    };
    let Some(inverse) = inverted else {
        return false;
    };
    let mut inverse = inverse * TWO_48;
    let mut inverses = [Fp::zero(); LANES];
    for lane in (0..LANES).rev() {
        inverses[lane] = if lane == 0 {
            inverse
        } else {
            inverse * products[lane - 1]
        };
        inverse *= totals[lane];
    }
    // In each lane, `2^(400 + 32 k)` over the product of the differences of
    // the `k` batches that are still to be added, which is all of them.
    let mut inverse = V::from_words(cpu, &words_of(|lane| inverses[lane]));

    // The batches after the one in hand.
    let mut after = batches;
    for group in pairs.chunks(LANES * block_size) {
        let laid_out = &mut block[..group.len().div_ceil(LANES)];
        for (batch, Batch([x1s, y1s, x2s, y2s])) in laid_out.iter_mut().enumerate() {
            for lane in 0..LANES {
                let (first, _) = group.get(LANES * batch + lane).copied().unwrap_or(last);
                let ((x1, y1), (x2, y2)) = (&points[first], &points[first + 1]);
                lay_out(x1s, lane, x1);
                lay_out(y1s, lane, y1);
                lay_out(x2s, lane, x2);
                lay_out(y2s, lane, y2);
            }
        }
        // The sums of a block are written when all its pairs have been read,
        // and no further along than the pairs of the blocks before it.
        for (batch, Batch([x1, y1, x2, y2])) in laid_out.iter().enumerate() {
            let (x1, y1) = (V::from_words(cpu, x1), V::from_words(cpu, y1));
            let (x2, y2) = (V::from_words(cpu, x2), V::from_words(cpu, y2));

            // `2^432 / d` for this batch, and for the batches after it what
            // the inversion gave for all of them, less this batch.
            let denominator = x2.sub(&x1, &BIAS_2P).normalize();
            after -= 1;
            let inverted = match suffixes[..after].last() {
                Some(suffix) => {
                    let inverted = inverse.mul(suffix);
                    inverse = inverse.mul(&denominator);
                    inverted
                }
                None => inverse,
            };

            let slope = y2.sub(&y1, &BIAS_2P).normalize().mul(&inverted);
            let x3 = residue_below_5p(&slope.mul(&slope).sub(&x1.add(&x2), &BIAS_3P).normalize());
            let y3 = residue_below_4p(
                &slope
                    .shl16()
                    .mul(&x1.sub(&x3, &BIAS_2P).normalize())
                    .sub(&y1, &BIAS_2P)
                    .normalize(),
            );

            let (x3, y3) = (x3.to_words(), y3.to_words());
            for (lane, &(_, sum)) in group[LANES * batch..].iter().take(LANES).enumerate() {
                points[sum] = (element_of(&x3, lane), element_of(&y3, lane));
            }
        }
    }

    // A bucket with an odd number of points keeps the last one, after its
    // sums.
    for (&start, len) in starts.iter().zip(lens.iter_mut()) {
        let sums = *len / 2;
        if *len % 2 == 1 {
            points[start + sums] = points[start + *len - 1];
        }
        *len -= sums;
    }
    true
}

/// The working memory of [`add_pairs_of_fp`].
#[derive(Default)]
pub(crate) struct FpScratch {
    #[cfg(target_arch = "x86_64")]
    avx512ifma: Scratch<super::avx512ifma::Vector>,
    #[cfg(test)]
    model: Scratch<model::Vector>,
}

/// Adds the points of every bucket in pairs as [`add_pairs`] does, if this
/// CPU has the lanes for it. Returns `false`, with nothing changed, if it has
/// not, or if [`add_pairs`] does.
pub(crate) fn add_pairs_of_fp(
    points: &mut [(Fp, Fp)],
    starts: &[usize],
    lens: &mut [usize],
    scratch: &mut FpScratch,
) -> bool {
    #[cfg(test)]
    match testing::way() {
        testing::Way::OnePairAtATime => return false,
        testing::Way::Model => {
            let added = add_pairs::<model::Vector>((), points, starts, lens, &mut scratch.model);
            testing::count(added);
            return added;
        }
        testing::Way::ThisCpu => {}
    }

    if LANES_OFF.load(core::sync::atomic::Ordering::Relaxed) {
        return false;
    }
    #[cfg(target_arch = "x86_64")]
    {
        let scratch = &mut scratch.avx512ifma;
        let added = super::avx512ifma::add_pairs_if_available(points, starts, lens, scratch);
        if added {
            LEVELS_IN_LANES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        } else if super::avx512ifma::Cpu::detect().is_some() {
            LEVELS_HANDED_BACK.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
        }
        added
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (points, starts, lens, scratch);
        false
    }
}

/// The AVX-512 IFMA kernel's arithmetic in plain integers, limb for limb, so
/// that it gives the same limbs. It also insists on what the kernel only
/// asks for: every condition on an operand is asserted.
#[cfg(test)]
pub(crate) mod model {
    use super::{LANES, LIMBS, Lanes, Limbs, MASK, NEG_INV, P, Words};

    /// Eight integers as the kernel holds them: element `lane` of `self.0[i]`
    /// is limb `i` of the integer in that lane.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) struct Vector(pub(crate) [[u64; LANES]; LIMBS]);

    /// What `vpmadd52luq` does in one lane, if the sum fits. The instruction
    /// would wrap one that does not, and nothing here can afford that.
    fn madd52lo(sum: u64, a: u64, b: u64) -> u64 {
        let product = u128::from(a & MASK) * u128::from(b & MASK);
        sum.checked_add(product as u64 & MASK)
            .expect("a column overflows")
    }

    /// What `vpmadd52huq` does in one lane, if the sum fits.
    fn madd52hi(sum: u64, a: u64, b: u64) -> u64 {
        let product = u128::from(a & MASK) * u128::from(b & MASK);
        sum.checked_add((product >> 52) as u64)
            .expect("a column overflows")
    }

    impl Vector {
        /// The limbs of one lane.
        pub(crate) fn lane(&self, lane: usize) -> Limbs {
            core::array::from_fn(|limb| self.0[limb][lane])
        }

        /// The lanes that `of` gives the limbs of.
        pub(crate) fn from_lanes(of: impl Fn(usize) -> Limbs) -> Self {
            let mut out = [[0; LANES]; LIMBS];
            for lane in 0..LANES {
                for (limb, value) in out.iter_mut().zip(of(lane)) {
                    limb[lane] = value;
                }
            }
            Self(out)
        }

        pub(crate) fn is_normalized(&self) -> bool {
            self.0.iter().flatten().all(|&limb| limb <= MASK)
        }
    }

    impl Lanes for Vector {
        type Cpu = ();

        fn from_words((): (), words: &Words) -> Self {
            Self::from_lanes(|lane| {
                let s: [u64; 6] = core::array::from_fn(|word| words[word][lane]);
                [
                    s[0] & MASK,
                    ((s[0] >> 52) | (s[1] << 12)) & MASK,
                    ((s[1] >> 40) | (s[2] << 24)) & MASK,
                    ((s[2] >> 28) | (s[3] << 36)) & MASK,
                    ((s[3] >> 16) | (s[4] << 48)) & MASK,
                    (s[4] >> 4) & MASK,
                    ((s[4] >> 56) | (s[5] << 8)) & MASK,
                    s[5] >> 44,
                ]
            })
        }

        fn to_words(&self) -> Words {
            assert!(self.is_normalized(), "a limb of more than 52 bits");
            let mut words = [[0; LANES]; 6];
            for lane in 0..LANES {
                let l = self.lane(lane);
                assert!(l[7] >> 20 == 0, "a lane of more than 384 bits");
                let s = [
                    l[0] | (l[1] << 52),
                    (l[1] >> 12) | (l[2] << 40),
                    (l[2] >> 24) | (l[3] << 28),
                    (l[3] >> 36) | (l[4] << 16),
                    (l[4] >> 48) | (l[5] << 4) | (l[6] << 56),
                    (l[6] >> 8) | (l[7] << 44),
                ];
                for (word, value) in words.iter_mut().zip(s) {
                    word[lane] = value;
                }
            }
            words
        }

        fn add(&self, rhs: &Self) -> Self {
            Self::from_lanes(|lane| {
                let (a, b) = (self.lane(lane), rhs.lane(lane));
                core::array::from_fn(|i| a[i].checked_add(b[i]).expect("a limb overflows"))
            })
        }

        fn sub(&self, rhs: &Self, bias: &Limbs) -> Self {
            Self::from_lanes(|lane| {
                let (a, b) = (self.lane(lane), rhs.lane(lane));
                core::array::from_fn(|i| {
                    assert!(b[i] <= bias[i], "the bias does not cover the subtrahend");
                    a[i].checked_add(bias[i]).expect("a limb overflows") - b[i]
                })
            })
        }

        fn normalize(&self) -> Self {
            Self::from_lanes(|lane| {
                let mut limbs = self.lane(lane);
                let mut carry = 0;
                for (i, limb) in limbs.iter_mut().enumerate() {
                    assert!(*limb >> 63 == 0, "a limb of 64 bits");
                    let sum = *limb + carry;
                    carry = sum >> 52;
                    *limb = if i + 1 < LIMBS { sum & MASK } else { sum };
                }
                assert!(limbs[LIMBS - 1] <= MASK, "a lane does not fit 416 bits");
                limbs
            })
        }

        fn reduce(&self, multiple: &Limbs) -> Self {
            assert!(self.is_normalized(), "a limb of more than 52 bits");
            assert!(multiple.iter().all(|&limb| limb <= MASK));
            Self::from_lanes(|lane| {
                let limbs = self.lane(lane);
                let mut difference = [0; LIMBS];
                let mut borrow = 0;
                for i in 0..LIMBS {
                    let limb = limbs[i].wrapping_sub(multiple[i]).wrapping_sub(borrow);
                    borrow = limb >> 63;
                    difference[i] = limb & MASK;
                }
                if borrow == 0 { difference } else { limbs }
            })
        }

        fn shl16(&self) -> Self {
            assert!(self.is_normalized(), "a limb of more than 52 bits");
            Self::from_lanes(|lane| {
                let limbs = self.lane(lane);
                assert!(limbs[LIMBS - 1] >> 36 == 0, "a lane of more than 400 bits");
                core::array::from_fn(|i| {
                    let low = if i == 0 { 0 } else { limbs[i - 1] >> 36 };
                    ((limbs[i] << 16) & MASK) | low
                })
            })
        }

        fn mul(&self, rhs: &Self) -> Self {
            assert!(
                self.is_normalized() && rhs.is_normalized(),
                "a limb of more than 52 bits"
            );
            Self::from_lanes(|lane| {
                let (a, b) = (self.lane(lane), rhs.lane(lane));
                let mut t = [0u64; 2 * LIMBS];
                for i in 0..LIMBS {
                    for j in 0..LIMBS {
                        t[i + j] = madd52lo(t[i + j], a[i], b[j]);
                        t[i + j + 1] = madd52hi(t[i + j + 1], a[i], b[j]);
                    }
                }
                for i in 0..LIMBS {
                    let m = madd52lo(0, t[i], NEG_INV);
                    for j in 0..LIMBS {
                        t[i + j] = madd52lo(t[i + j], m, P[j]);
                        t[i + j + 1] = madd52hi(t[i + j + 1], m, P[j]);
                    }
                    assert!(t[i] & MASK == 0);
                    t[i + 1] += t[i] >> 52;
                }
                let mut out = [0; LIMBS];
                let mut carry = 0;
                for i in 0..LIMBS {
                    let column = t[LIMBS + i] + carry;
                    carry = column >> 52;
                    out[i] = if i + 1 < LIMBS { column & MASK } else { column };
                }
                assert!(out[LIMBS - 1] <= MASK, "a product does not fit 416 bits");
                out
            })
        }
    }
}

/// How the tests choose the way the pairs of G1 are added, and learn which
/// way they were.
#[cfg(test)]
pub(crate) mod testing {
    use core::cell::Cell;

    /// A way to add the pairs of a level.
    #[derive(Clone, Copy, Debug, PartialEq)]
    pub(crate) enum Way {
        /// As the library does outside the tests: in the lanes of this CPU if
        /// it has them.
        ThisCpu,
        /// Never in lanes.
        OnePairAtATime,
        /// In the lanes of the model.
        Model,
    }

    std::thread_local! {
        static WAY: Cell<Way> = const { Cell::new(Way::ThisCpu) };
        static LEVELS: Cell<(usize, usize)> = const { Cell::new((0, 0)) };
    }

    /// The way that this thread's levels are added.
    pub(crate) fn way() -> Way {
        WAY.with(Cell::get)
    }

    /// Runs `f` with this thread's levels added in the given way.
    pub(crate) fn in_the_way<T>(way: Way, f: impl FnOnce() -> T) -> T {
        let before = WAY.with(|cell| cell.replace(way));
        let out = f();
        WAY.with(|cell| cell.set(before));
        out
    }

    /// Runs `f` once for each way.
    pub(crate) fn in_every_way(mut f: impl FnMut()) {
        for way in [Way::OnePairAtATime, Way::Model, Way::ThisCpu] {
            in_the_way(way, &mut f);
        }
    }

    /// Notes a level that the model was asked to add, and whether it did.
    pub(crate) fn count(added: bool) {
        LEVELS.with(|cell| {
            let (added_before, declined_before) = cell.get();
            cell.set(if added {
                (added_before + 1, declined_before)
            } else {
                (added_before, declined_before + 1)
            });
        });
    }

    /// How many levels the model has added on this thread, and how many it
    /// has declined, since the last call.
    pub(crate) fn levels() -> (usize, usize) {
        LEVELS.with(|cell| cell.replace((0, 0)))
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use alloc::vec;

    use super::model::Vector;
    use super::*;

    /// Field elements that look random, after the extremes.
    pub(crate) fn elements(count: usize, seed: u64) -> Vec<Fp> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let below_p = |mut words: [u64; 6]| {
            // Below `2^380`, which is below `p`.
            words[5] &= (1 << 60) - 1;
            Fp::from_raw_unchecked(words)
        };
        let mut all = vec![
            Fp::zero(),
            Fp::one(),
            -Fp::one(),
            Fp::from_raw_unchecked([1, 0, 0, 0, 0, 0]),
            -Fp::from_raw_unchecked([1, 0, 0, 0, 0, 0]),
            -Fp::from_raw_unchecked([2, 0, 0, 0, 0, 0]),
            below_p([u64::MAX; 6]),
            below_p([0, 0, 0, 0, 0, u64::MAX]),
            below_p([u64::MAX, 0, 0, 0, 0, 0]),
        ];
        while all.len() < count {
            all.push(below_p(core::array::from_fn(|_| next())));
        }
        all
    }

    /// `2^bits` times the element.
    fn doubled(element: Fp, bits: u32) -> Fp {
        (0..bits).fold(element, |element, _| element + element)
    }

    fn lanes_of(elements: &[Fp]) -> Vector {
        Vector::from_words((), &words_of(|lane| elements[lane]))
    }

    fn elements_of(vector: &Vector) -> [Fp; LANES] {
        let words = vector.to_words();
        core::array::from_fn(|lane| element_of(&words, lane))
    }

    /// The integer `2^416` modulo `p`, which a multiplication in the lanes
    /// divides by: the field element `2^32` as [`Fp`] holds it.
    fn two_32() -> Fp {
        doubled(Fp::one(), 32)
    }

    #[test]
    fn the_constants_are_what_they_are_called() {
        // The limbs of an integer below `2^384`, as words again.
        let words = |limbs: &Limbs| elements_of(&Vector::from_lanes(|_| *limbs))[0].0;
        assert_eq!(words(&to_radix52(&MODULUS)), MODULUS);
        assert_eq!(words(&P), MODULUS);
        // `Fp` does not add past the modulus, so add up the limbs.
        let sum = |a: &Limbs, b: &Limbs| {
            Vector::from_lanes(|_| *a)
                .add(&Vector::from_lanes(|_| *b))
                .normalize()
                .lane(0)
        };
        assert_eq!(sum(&P, &P), TWICE_P);
        assert_eq!(sum(&TWICE_P, &P), times_p(3));
        for (multiple, bias) in [(2, BIAS_2P), (3, BIAS_3P)] {
            assert_eq!(
                Vector::from_lanes(|_| bias).normalize().lane(0),
                times_p(multiple),
                "a bias is a multiple of p"
            );
        }
        assert_eq!(NEG_INV.wrapping_mul(P[0]) & MASK, MASK, "-1 modulo 2^52");
        assert_eq!(TWO_48, doubled(Fp::one(), 48));
    }

    /// The biases as an exact model of this arithmetic in another language
    /// gave them.
    #[test]
    fn the_biases_are_what_they_were_computed_to_be() {
        assert_eq!(
            BIAS_2P,
            [
                0x004d_ffff_ffff_5556,
                0x004f_d62a_7fff_f73b,
                0x004d_61ec_483d_57fb,
                0x0042_57ec_e61a_541a,
                0x004e_c8ee_9709_e706,
                0x0043_74f6_c869_7596,
                0x0043_d472_ffcd_3492,
                0x0003_401e,
            ]
        );
        assert_eq!(
            BIAS_3P,
            [
                0x004c_ffff_ffff_0001,
                0x004f_c13f_bfff_f2db,
                0x0044_12e2_6c5c_03fb,
                0x0043_83e3_5927_7e2a,
                0x0046_2d65_e28e_da8b,
                0x0045_2f72_2c9e_3064,
                0x0045_beac_7fb3_cedd,
                0x0004_e02f,
            ]
        );
    }

    #[test]
    fn words_go_to_limbs_and_back() {
        let all = elements(64, 1);
        for chunk in all.chunks_exact(LANES) {
            assert_eq!(elements_of(&lanes_of(chunk)).as_slice(), chunk);
        }
        // So do integers that are not field elements.
        let words: Words = core::array::from_fn(|word| {
            core::array::from_fn(|lane| {
                0x0123_4567_89ab_cdef_u64.rotate_left((7 * lane + 11 * word) as u32)
            })
        });
        assert_eq!(Vector::from_words((), &words).to_words(), words);
        let words = [[u64::MAX; LANES]; 6];
        assert_eq!(Vector::from_words((), &words).to_words(), words);
    }

    #[test]
    fn the_model_multiplies_as_the_field_does() {
        let all = elements(64, 2);
        for a in all.chunks_exact(LANES) {
            for b in all.chunks_exact(LANES) {
                let product = lanes_of(a).mul(&lanes_of(b)).reduce(&P);
                for (lane, product) in elements_of(&product).into_iter().enumerate() {
                    assert_eq!(product * two_32(), a[lane] * b[lane]);
                }
            }
        }
    }

    /// A product is not always below `p`: here it is `p + 1`.
    #[test]
    fn a_product_can_be_more_than_the_modulus() {
        // `a * b = 2p + 2^416`, so the multiple of `p` that the reduction
        // adds is `(2^416 - 2) * p`.
        let a = Fp::from_raw_unchecked([0x0001_821d_eb03_9292, 0, 0, 0, 0, 0]);
        let b = Fp::from_raw_unchecked([
            0xc335_bad0_dbb8_2853,
            0x9fbc_6ac1_75f0_66f4,
            0x50a4_ff15_a01f_a870,
            0xbeb1_3053_a320_99cc,
            0x792b_3448_bd91_3b50,
            0x0000_a9bb_227a_2099,
        ]);
        let product = lanes_of(&[a; LANES]).mul(&lanes_of(&[b; LANES]));
        let mut above = MODULUS;
        above[0] += 1;
        for lane in 0..LANES {
            assert_eq!(elements_of(&product)[lane].0, above);
            assert_eq!(elements_of(&product.reduce(&P))[lane].0, [1, 0, 0, 0, 0, 0]);
        }
    }

    #[test]
    fn the_model_adds_subtracts_and_shifts_as_the_field_does() {
        let all = elements(64, 3);
        let unit = lanes_of(&[two_32(); LANES]);
        for a in all.chunks_exact(LANES) {
            for b in all.chunks_exact(LANES) {
                let (x, y) = (lanes_of(a), lanes_of(b));
                let sum = x.add(&y).normalize().reduce(&P);
                let difference = x.sub(&y, &BIAS_2P).normalize().reduce(&TWICE_P).reduce(&P);
                let less_two = x
                    .sub(&y.add(&y), &BIAS_3P)
                    .normalize()
                    .reduce(&TWICE_P)
                    .reduce(&P)
                    .reduce(&P);
                // Times `2^416` and divided by it again, which leaves the
                // shifted integer's residue.
                let shifted = x.shl16().mul(&unit).reduce(&P);
                for lane in 0..LANES {
                    assert_eq!(elements_of(&sum)[lane], a[lane] + b[lane]);
                    assert_eq!(elements_of(&difference)[lane], a[lane] - b[lane]);
                    assert_eq!(elements_of(&less_two)[lane], a[lane] - b[lane] - b[lane]);
                    assert_eq!(elements_of(&shifted)[lane], doubled(a[lane], 16));
                }
            }
        }
    }

    /// Whatever multiple of the modulus a lane may hold is taken off it, on
    /// either side of each multiple.
    #[test]
    fn the_residues_are_below_the_modulus() {
        let mut below = P;
        below[0] -= 1;
        let mut one = [0; LIMBS];
        one[0] = 1;
        for residue in [[0; LIMBS], one, below] {
            let expected = Vector::from_lanes(|_| residue);
            let above = |multiple: u64| {
                Vector::from_lanes(|_| times_p(multiple))
                    .add(&expected)
                    .normalize()
            };
            for multiple in 0..4 {
                assert_eq!(residue_below_4p(&above(multiple)), expected);
            }
            for multiple in 0..5 {
                assert_eq!(residue_below_5p(&above(multiple)), expected);
            }
        }
    }

    /// The sum of two points with coordinates that need not be on any curve,
    /// by the formulas of the chord.
    fn chord((x1, y1): (Fp, Fp), (x2, y2): (Fp, Fp)) -> (Fp, Fp) {
        let slope = (y2 - y1) * Option::<Fp>::from((x2 - x1).invert()).unwrap();
        let x3 = slope.square() - x1 - x2;
        (x3, slope * (x1 - x3) - y1)
    }

    /// Buckets of the given lengths, one after another with a gap between
    /// them, filled with `coordinates` in turn.
    pub(crate) fn buckets(
        lens: &[usize],
        coordinates: &[Fp],
    ) -> (Vec<(Fp, Fp)>, Vec<usize>, Vec<usize>) {
        let mut next = coordinates.iter().cycle().copied();
        let mut points = Vec::new();
        let mut starts = Vec::new();
        for &len in lens {
            // A gap, which no level may touch.
            points.push((Fp::one(), Fp::one()));
            starts.push(points.len());
            points.extend((0..len).map(|_| (next.next().unwrap(), next.next().unwrap())));
        }
        (points, starts, lens.to_vec())
    }

    /// The model adds the pairs of every bucket as the formulas do, for
    /// coordinates at the extremes of the field among others, whatever the
    /// number of pairs is to the eight of a batch and to the batches of a
    /// block. Every operand is within what its operation allows, or the
    /// model would have said so.
    #[test]
    fn the_lanes_add_what_the_chord_formulas_add() {
        // An odd number of elements, so that a point's `x` is never the `x`
        // of the next: each is two elements on, and no two elements are the
        // same.
        let coordinates = elements(601, 4);
        let block = LANES * BLOCK;
        let shapes: [&[usize]; 9] = [
            &[2],
            &[3, 0, 1, 2, 5],
            &[14],
            &[16, 1],
            &[17, 2],
            &[2 * block - 2, 3],
            &[2 * block],
            &[2 * block + 3, 0, 7, 1],
            &[9, 4 * block + 30, 2, 2, 2, 11, 6 * block - 1],
        ];
        for lens in shapes {
            let (mut points, starts, mut lens) = buckets(lens, &coordinates);
            let before = (points.clone(), lens.clone());
            let mut scratch = Scratch::<Vector>::default();
            assert!(add_pairs((), &mut points, &starts, &mut lens, &mut scratch));

            let (points_before, lens_before) = before;
            let mut expected = points_before.clone();
            for ((&start, &len_before), &len) in starts.iter().zip(&lens_before).zip(&lens) {
                assert_eq!(len, len_before - len_before / 2);
                let bucket = &points_before[start..start + len_before];
                for (sum, pair) in bucket.chunks_exact(2).enumerate() {
                    expected[start + sum] = chord(pair[0], pair[1]);
                }
                if len_before % 2 == 1 {
                    expected[start + len_before / 2] = bucket[len_before - 1];
                }
                // What is past a bucket's new length is no longer part of
                // it, and is left out of the comparison.
                assert_eq!(
                    points[start..start + len],
                    expected[start..start + len],
                    "buckets of {lens_before:?}"
                );
                assert_eq!(points[start - 1], (Fp::one(), Fp::one()), "the gap");
            }
        }
    }

    /// Two points with the same `x`, wherever among the pairs they are, send
    /// the whole level back untouched.
    #[test]
    fn the_lanes_decline_a_pair_with_one_x() {
        let coordinates = elements(601, 5);
        let block = LANES * BLOCK;
        let shape = [4 * block + 6, 5, 2];
        let pairs_of_the_first = shape[0] / 2;
        for pair in [0, 1, 7, 8, block - 1, block, pairs_of_the_first - 1] {
            for same_y in [false, true] {
                let (mut points, starts, mut lens) = buckets(&shape, &coordinates);
                let first = starts[0] + 2 * pair;
                points[first + 1].0 = points[first].0;
                if same_y {
                    points[first + 1].1 = points[first].1;
                }
                let before = (points.clone(), lens.clone());
                let mut scratch = Scratch::<Vector>::default();
                assert!(!add_pairs(
                    (),
                    &mut points,
                    &starts,
                    &mut lens,
                    &mut scratch
                ));
                assert_eq!((points, lens), before);
            }
        }
        // And so does a level with no pairs.
        let (mut points, starts, mut lens) = buckets(&[1, 0, 1], &coordinates);
        let before = (points.clone(), lens.clone());
        let mut scratch = Scratch::<Vector>::default();
        assert!(!add_pairs(
            (),
            &mut points,
            &starts,
            &mut lens,
            &mut scratch
        ));
        assert_eq!((points, lens), before);
    }
}
