use super::multicore::{Waiter, Worker};
use ff::PrimeField;
use group::{
    Curve,
    prime::{PrimeCurve, PrimeCurveAffine},
};
use std::io;
use std::iter;
use std::ops::AddAssign;
use std::sync::Arc;

#[cfg(feature = "multicore")]
use rayon::prelude::*;

#[cfg(not(feature = "multicore"))]
use crate::multicore::FakeParallelIterator;

use super::SynthesisError;

/// An object that builds a source of bases.
pub trait SourceBuilder<G: PrimeCurveAffine>: Send + Sync + 'static + Clone {
    type Source: Source<G>;

    fn build(self) -> Self::Source;
}

/// A source of bases, like an iterator.
pub trait Source<G: PrimeCurveAffine> {
    fn next(&mut self) -> Result<&G, SynthesisError>;

    /// Skips `amt` elements from the source, avoiding deserialization.
    fn skip(&mut self, amt: usize) -> Result<(), SynthesisError>;
}

pub trait AddAssignFromSource: PrimeCurve {
    /// Parses the element from the source. Fails if the point is at infinity.
    fn add_assign_from_source<S: Source<<Self as Curve>::Affine>>(
        &mut self,
        source: &mut S,
    ) -> Result<(), SynthesisError> {
        AddAssign::<&<Self as Curve>::Affine>::add_assign(self, source.next()?);
        Ok(())
    }
}
impl<G> AddAssignFromSource for G where G: PrimeCurve {}

impl<G: PrimeCurveAffine> SourceBuilder<G> for (Arc<Vec<G>>, usize) {
    type Source = (Arc<Vec<G>>, usize);

    fn build(self) -> (Arc<Vec<G>>, usize) {
        (self.0.clone(), self.1)
    }
}

impl<G: PrimeCurveAffine> Source<G> for (Arc<Vec<G>>, usize) {
    fn next(&mut self) -> Result<&G, SynthesisError> {
        if self.0.len() <= self.1 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "expected more bases from source",
            )
            .into());
        }

        if self.0[self.1].is_identity().into() {
            return Err(SynthesisError::UnexpectedIdentity);
        }

        let ret = &self.0[self.1];
        self.1 += 1;

        Ok(ret)
    }

    fn skip(&mut self, amt: usize) -> Result<(), SynthesisError> {
        if self.0.len() <= self.1 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "expected more bases from source",
            )
            .into());
        }

        self.1 += amt;

        Ok(())
    }
}

pub trait QueryDensity {
    /// Returns whether the base exists.
    type Iter: Iterator<Item = bool>;

    fn iter(self) -> Self::Iter;
    fn get_query_size(self) -> Option<usize>;
}

#[derive(Clone)]
pub struct FullDensity;

impl AsRef<FullDensity> for FullDensity {
    fn as_ref(&self) -> &FullDensity {
        self
    }
}

impl<'a> QueryDensity for &'a FullDensity {
    type Iter = iter::Repeat<bool>;

    fn iter(self) -> Self::Iter {
        iter::repeat(true)
    }

    fn get_query_size(self) -> Option<usize> {
        None
    }
}

/// Tracks which bases a query uses, one bit per base.
pub struct DensityTracker {
    /// The bits, 64 per word, starting with the least-significant bit of `words[0]`.
    words: Vec<u64>,
    len: usize,
}

impl<'a> QueryDensity for &'a DensityTracker {
    type Iter = Box<dyn 'a + Iterator<Item = bool>>;

    fn iter(self) -> Self::Iter {
        Box::new((0..self.len).map(|idx| (self.words[idx / 64] >> (idx % 64)) & 1 == 1))
    }

    fn get_query_size(self) -> Option<usize> {
        Some(self.len)
    }
}

impl Default for DensityTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl DensityTracker {
    pub fn new() -> DensityTracker {
        DensityTracker {
            words: Vec::new(),
            len: 0,
        }
    }

    pub fn add_element(&mut self) {
        if self.len.is_multiple_of(64) {
            self.words.push(0);
        }
        self.len += 1;
    }

    /// Marks base `idx` as used.
    ///
    /// # Panics
    ///
    /// Panics if `idx` has not been added with `add_element`.
    pub fn inc(&mut self, idx: usize) {
        assert!(idx < self.len, "density index out of range");
        self.words[idx / 64] |= 1 << (idx % 64);
    }

    pub fn get_total_density(&self) -> usize {
        self.words
            .iter()
            .map(|word| word.count_ones() as usize)
            .sum()
    }
}

/// An exponent
pub enum Exponent<F: PrimeField> {
    Zero,
    One,
    /// The canonical little-endian representation of any other exponent.
    Repr(F::Repr),
}

impl<F: PrimeField> From<&F> for Exponent<F> {
    fn from(exp: &F) -> Self {
        if exp.is_zero_vartime() {
            Exponent::Zero
        } else if exp == &F::ONE {
            Exponent::One
        } else {
            Exponent::Repr(exp.to_repr())
        }
    }
}

impl<F: PrimeField> From<F> for Exponent<F> {
    fn from(exp: F) -> Self {
        (&exp).into()
    }
}

/// The widest window `window_size` considers. A wider one takes fewer
/// additions only with more than 400 million terms.
const MAX_WINDOW_BITS: u32 = 24;

/// The number of bits of the little-endian `repr`: one more than the position
/// of its highest set bit, or zero if it has none.
fn bit_length(repr: &[u8]) -> u32 {
    repr.iter()
        .rposition(|&byte| byte != 0)
        .map_or(0, |top| 8 * top as u32 + 8 - repr[top].leading_zeros())
}

/// Bits `start..start + len` of the little-endian `repr`, for `len` up to 57.
/// Bits past the end of `repr` read as zero.
fn bits(repr: &[u8], start: usize, len: usize) -> u64 {
    debug_assert!(len <= 57);
    let first = start / 8;
    let mut word = [0; 8];
    if first < repr.len() {
        let bytes = (repr.len() - first).min(8);
        word[..bytes].copy_from_slice(&repr[first..first + bytes]);
    }
    (u64::from_le_bytes(word) >> (start % 8)) & ((1 << len) - 1)
}

/// The signed digit of an exponent in the `c`-bit window that starts at bit
/// `start`, a multiple of `c`.
///
/// With `b[i]` the exponent's bits and `b[-1] = 0`, the digit is
///
/// ```text
/// b[start - 1] + b[start] + 2 b[start + 1] + ... + 2^(c-2) b[start + c - 2]
///     - 2^(c-1) b[start + c - 1]
/// ```
///
/// which lies between `-2^(c-1)` and `2^(c-1)`. A window's top bit counts
/// `-2^(c-1)` in its own digit and `+1` in the next one, which is `+2^c` at
/// this window's weight, so the digits times their weights `2^start` sum to
/// the exponent, provided the last window's top bit lies past the exponent's
/// bits.
fn signed_digit(repr: &[u8], start: usize, c: usize) -> i32 {
    // `c + 1` bits, the lowest of which is `b[start - 1]`.
    let around = if start == 0 {
        bits(repr, 0, c) << 1
    } else {
        bits(repr, start - 1, c + 1)
    };
    let top = around >> c;
    (around.div_ceil(2) as i32) - ((top as i32) << c)
}

/// The number of `c`-bit windows of signed digits that exponents of up to
/// `num_bits` bits need: enough for the last window's top bit to lie past
/// every exponent, so that no last digit is negative.
fn window_count(num_bits: u32, c: u32) -> u32 {
    num_bits / c + 1
}

/// The number of buckets of window `window`: one for each magnitude a digit
/// can take.
///
/// That is `2^(c-1)`, except in the last window, which holds only the bits
/// that the longest exponent has above the earlier windows.
fn bucket_count(num_bits: u32, c: u32, window: u32) -> usize {
    let above = num_bits.saturating_sub(c * window);
    1 << above.min(c - 1)
}

/// What a multiexp of `terms` exponents of up to `num_bits` bits costs with
/// `c`-bit windows, counted in bases added to buckets. Each window adds one
/// base for each exponent, and makes two additions in the group for each
/// bucket, however few of the buckets were added into. One addition in the
/// group takes about as long as adding `bases_per_addition` bases.
fn additions(terms: usize, num_bits: u32, c: u32, bases_per_addition: u32) -> u128 {
    let windows = window_count(num_bits, c);
    let buckets: u128 = (0..windows)
        .map(|window| bucket_count(num_bits, c, window) as u128)
        .sum();
    u128::from(windows) * terms as u128 + 2 * u128::from(bases_per_addition) * buckets
}

/// The window size, in bits, for a multiexp in which `terms` exponents of up
/// to `num_bits` bits reach a bucket, and in which `bases_per_addition` bases
/// are added to buckets in about the time of one addition in the group: the
/// one that costs the least, and the narrowest of those if several do.
///
/// Exponents that are zero, one or outside the query cost a window nothing,
/// so they do not count: a witness is mostly zeros and ones, and the window
/// that would suit all of its exponents is too wide for the rest.
fn window_size(terms: usize, num_bits: u32, bases_per_addition: u32) -> u32 {
    // Zero would make every bucket free, and the widest window has eight
    // million of them.
    let bases_per_addition = bases_per_addition.max(1);
    (1..=MAX_WINDOW_BITS)
        .min_by_key(|&c| additions(terms, num_bits, c, bases_per_addition))
        .expect("the range is not empty")
}

/// Adds bases to the buckets of one window: `bases[i]` is added to
/// `buckets[digits[i] - 1]` if `digits[i]` is positive, subtracted from
/// `buckets[-digits[i] - 1]` if it is negative, and left out if it is zero.
pub(crate) type AddToBuckets<G> = fn(&mut [G], &[<G as Curve>::Affine], &[i32]);

/// Adds or subtracts one base at a time.
fn add_to_buckets<G: PrimeCurve>(
    buckets: &mut [G],
    bases: &[<G as Curve>::Affine],
    digits: &[i32],
) {
    for (base, &digit) in bases.iter().zip(digits) {
        if digit > 0 {
            buckets[(digit - 1) as usize].add_assign(base);
        } else if digit < 0 {
            buckets[(-digit - 1) as usize].sub_assign(base);
        }
    }
}

fn multiexp_inner<Q, D, G, S>(
    bases: S,
    density_map: D,
    exponents: Arc<Vec<Exponent<G::Scalar>>>,
    add_to_buckets: AddToBuckets<G>,
    bases_per_addition: u32,
) -> Result<G, SynthesisError>
where
    for<'a> &'a Q: QueryDensity,
    D: Send + Sync + 'static + Clone + AsRef<Q>,
    G: PrimeCurve,
    G::Scalar: PrimeField,
    S: SourceBuilder<<G as Curve>::Affine>,
{
    // Read the bases once, in order. An exponent of one adds its base to the
    // result as it is. Any other nonzero exponent is a term: its base goes
    // into one bucket of every window in which its digit is not zero.
    let mut source = bases.build();
    let mut one_bases = vec![];
    let mut term_bases = vec![];
    let mut term_exponents = vec![];
    for (exponent, in_query) in exponents.iter().zip(density_map.as_ref().iter()) {
        if in_query {
            match exponent {
                Exponent::Zero => source.skip(1)?,
                Exponent::One => one_bases.push(*source.next()?),
                Exponent::Repr(repr) => {
                    term_bases.push(*source.next()?);
                    term_exponents.push(*repr);
                }
            }
        }
    }

    // The bases whose exponent is one are a bucket of their own.
    let sum_of_ones = || {
        let mut sum = [G::identity()];
        add_to_buckets(&mut sum, &one_bases, &vec![1; one_bases.len()]);
        sum[0]
    };
    if term_bases.is_empty() {
        return Ok(sum_of_ones());
    }

    // The windows cover the longest exponent, whatever the field's size.
    let num_bits = term_exponents
        .iter()
        .map(|exponent| bit_length(exponent.as_ref()))
        .max()
        .unwrap_or(0);
    let c = window_size(term_bases.len(), num_bits, bases_per_addition);

    // The sum of the terms' digits in one window times their bases.
    let window_sum = |window: u32| {
        // Sort the bases into buckets by the magnitude of their digits,
        // subtracting those whose digit is negative.
        let start = (c * window) as usize;
        let digits = term_exponents
            .iter()
            .map(|exponent| signed_digit(exponent.as_ref(), start, c as usize))
            .collect::<Vec<_>>();
        let mut buckets = vec![G::identity(); bucket_count(num_bits, c, window)];
        add_to_buckets(&mut buckets, &term_bases, &digits);

        // Summation by parts
        // e.g. 3a + 2b + 1c = a +
        //                    (a) + b +
        //                    ((a) + b) + c
        let mut acc = G::identity();
        let mut running_sum = G::identity();
        for bucket in buckets.into_iter().rev() {
            running_sum.add_assign(&bucket);
            acc.add_assign(&running_sum);
        }
        acc
    };

    // One part for each window, and one more for the ones.
    let windows = window_count(num_bits, c);
    let mut parts = (0..windows + 1)
        .into_par_iter()
        .map(|part| {
            if part < windows {
                window_sum(part)
            } else {
                sum_of_ones()
            }
        })
        .collect::<Vec<_>>();
    let ones = parts.pop().expect("there is a part for the ones");

    let terms = parts.into_iter().rev().fold(G::identity(), |acc, part| {
        (0..c).fold(acc, |acc, _| acc.double()) + part
    });

    Ok(terms + ones)
}

/// Perform multi-exponentiation. The caller is responsible for ensuring the
/// query size is the same as the number of exponents.
pub fn multiexp<Q, D, G, S>(
    pool: &Worker,
    bases: S,
    density_map: D,
    exponents: Arc<Vec<Exponent<G::Scalar>>>,
) -> Waiter<Result<G, SynthesisError>>
where
    for<'a> &'a Q: QueryDensity,
    D: Send + Sync + 'static + Clone + AsRef<Q>,
    G: PrimeCurve,
    G::Scalar: PrimeField,
    S: SourceBuilder<<G as Curve>::Affine>,
{
    multiexp_with(pool, bases, density_map, exponents, add_to_buckets, 1)
}

/// [`multiexp`], with `add_to_buckets` to add the bases of each window to
/// their buckets: a group may have a faster way than one base at a time. The
/// windows are sized for a way that adds `bases_per_addition` bases in about
/// the time of one addition in the group.
pub(crate) fn multiexp_with<Q, D, G, S>(
    pool: &Worker,
    bases: S,
    density_map: D,
    exponents: Arc<Vec<Exponent<G::Scalar>>>,
    add_to_buckets: AddToBuckets<G>,
    bases_per_addition: u32,
) -> Waiter<Result<G, SynthesisError>>
where
    for<'a> &'a Q: QueryDensity,
    D: Send + Sync + 'static + Clone + AsRef<Q>,
    G: PrimeCurve,
    G::Scalar: PrimeField,
    S: SourceBuilder<<G as Curve>::Affine>,
{
    if let Some(query_size) = density_map.as_ref().get_query_size() {
        // If the density map has a known query size, it should not be
        // inconsistent with the number of exponents.

        assert!(query_size == exponents.len());
    }

    pool.compute(move || {
        multiexp_inner(
            bases,
            density_map,
            exponents,
            add_to_buckets,
            bases_per_addition,
        )
    })
}

#[cfg(feature = "pairing")]
#[test]
fn test_with_bls12() {
    fn naive_multiexp<G: PrimeCurve>(
        bases: Arc<Vec<<G as Curve>::Affine>>,
        exponents: Arc<Vec<G::Scalar>>,
    ) -> G {
        assert_eq!(bases.len(), exponents.len());

        let mut acc = G::identity();

        for (base, exp) in bases.iter().zip(exponents.iter()) {
            AddAssign::<&G>::add_assign(&mut acc, &(*base * *exp));
        }

        acc
    }

    use bls12_381::{Bls12, Scalar};
    use ff::Field;
    use group::{Curve, Group};
    use pairing::Engine;

    const SAMPLES: usize = 1 << 14;

    let mut rng = rand::rng();
    let v = Arc::new(
        (0..SAMPLES)
            .map(|_| Scalar::random(&mut rng))
            .collect::<Vec<_>>(),
    );
    let v_bits = Arc::new(v.iter().map(|e| e.into()).collect::<Vec<_>>());
    let g = Arc::new(
        (0..SAMPLES)
            .map(|_| <Bls12 as Engine>::G1::random(&mut rng).to_affine())
            .collect::<Vec<_>>(),
    );

    let naive: <Bls12 as Engine>::G1 = naive_multiexp(g.clone(), v);

    let pool = Worker::new();
    let fast = multiexp(&pool, (g, 0), FullDensity, v_bits).wait().unwrap();

    assert_eq!(naive, fast);
}

#[cfg(feature = "pairing")]
#[test]
fn test_sparse_query_with_bls12() {
    use bls12_381::{Bls12, Scalar};
    use ff::Field;
    use group::{Curve, Group};
    use pairing::Engine;

    const SAMPLES: usize = 1 << 12;

    // A witness-shaped multiexp: most exponents are zero or one, and only
    // some of them are in the query. The window is sized by the few that are
    // neither, which must not change the result.
    let mut rng = rand::rng();
    let mut density = DensityTracker::new();
    let mut scalars = vec![];
    let mut bases = vec![];
    let mut expected = <Bls12 as Engine>::G1::identity();
    for i in 0..SAMPLES {
        let scalar = match i % 16 {
            0 => Scalar::random(&mut rng),
            1..=5 => Scalar::ONE,
            _ => Scalar::ZERO,
        };
        density.add_element();
        if i % 3 != 0 {
            density.inc(i);
            let base = <Bls12 as Engine>::G1::random(&mut rng).to_affine();
            expected += base * scalar;
            bases.push(base);
        }
        scalars.push(scalar);
    }
    let exponents: Arc<Vec<Exponent<Scalar>>> =
        Arc::new(scalars.iter().map(Exponent::from).collect());

    let terms = (0..SAMPLES).filter(|i| i % 16 == 0 && i % 3 != 0).count();
    assert!(window_size(terms, Scalar::NUM_BITS, 1) < window_size(SAMPLES, Scalar::NUM_BITS, 1));

    let pool = Worker::new();
    let fast: <Bls12 as Engine>::G1 =
        multiexp(&pool, (Arc::new(bases), 0), Arc::new(density), exponents)
            .wait()
            .unwrap();

    assert_eq!(expected, fast);
}

/// The value of signed digits: the sum of each times `2^(c * its position)`.
#[cfg(all(test, feature = "pairing"))]
fn value_of_digits(digits: &[i32], c: u32) -> bls12_381::Scalar {
    use bls12_381::Scalar;
    use ff::Field;

    let weight = Scalar::from(1u64 << c);
    digits.iter().rev().fold(Scalar::ZERO, |acc, &digit| {
        let magnitude = Scalar::from(u64::from(digit.unsigned_abs()));
        acc * weight + if digit < 0 { -magnitude } else { magnitude }
    })
}

#[cfg(feature = "pairing")]
#[test]
fn test_signed_digits() {
    use bls12_381::Scalar;
    use ff::Field;

    // Exponents that carry into and out of every window: the ends of the
    // field, each single bit, the run of ones below each bit, and the
    // negative of each power of two.
    let mut rng = rand::rng();
    let mut exponents = vec![Scalar::ZERO, Scalar::ONE, -Scalar::ONE, -Scalar::from(2)];
    let mut power = Scalar::ONE;
    for _ in 0..Scalar::NUM_BITS {
        exponents.push(power);
        exponents.push(power - Scalar::ONE);
        exponents.push(-power);
        power = power.double();
    }
    exponents.extend((0..64).map(|_| Scalar::random(&mut rng)));

    for exponent in exponents {
        let repr = exponent.to_repr();
        let num_bits = bit_length(repr.as_ref());
        assert!(num_bits <= Scalar::NUM_BITS);
        for c in 1..=MAX_WINDOW_BITS {
            let windows = window_count(num_bits, c);
            let digits: Vec<i32> = (0..windows)
                .map(|window| signed_digit(repr.as_ref(), (c * window) as usize, c as usize))
                .collect();

            // Every digit has a bucket, and the last one is not negative.
            for (window, &digit) in digits.iter().enumerate() {
                let buckets = bucket_count(num_bits, c, window as u32);
                assert!(buckets <= 1 << (c - 1));
                assert!(digit.unsigned_abs() as usize <= buckets, "c = {c}");
            }
            assert!(digits[digits.len() - 1] >= 0);
            // No window past the last one has a digit.
            assert_eq!(
                signed_digit(repr.as_ref(), (c * windows) as usize, c as usize),
                0
            );

            assert_eq!(value_of_digits(&digits, c), exponent, "c = {c}");
        }
    }
}

#[test]
fn test_bits() {
    let repr = [0x21, 0x43, 0x65, 0x87, 0xa9, 0xcb, 0xed, 0x0f, 0xf0, 0x80];
    let value = u128::from_le_bytes({
        let mut bytes = [0; 16];
        bytes[..repr.len()].copy_from_slice(&repr);
        bytes
    });
    assert_eq!(bit_length(&repr), 80);
    assert_eq!(bit_length(&repr[..8]), 60);
    assert_eq!(bit_length(&[0, 0, 0]), 0);
    assert_eq!(bit_length(&[]), 0);
    assert_eq!(bit_length(&[1, 0]), 1);
    for start in 0..96 {
        for len in 0..=57 {
            let expected = (value >> start) & ((1 << len) - 1);
            assert_eq!(u128::from(bits(&repr, start, len)), expected);
        }
    }
}

#[test]
fn test_window_size() {
    // No other window costs less, and no narrower one as little, whatever an
    // addition in the group costs.
    for bases_per_addition in [1, 2, 4, 7, 1000] {
        for num_bits in [0, 1, 2, 3, 64, 127, 128, 254, 255, 256, 381] {
            for terms in (0..200)
                .chain((8..=26).flat_map(|log| [(1usize << log) - 1, 1 << log, 3 << (log - 1)]))
            {
                let chosen = window_size(terms, num_bits, bases_per_addition);
                assert!((1..=MAX_WINDOW_BITS).contains(&chosen));
                for c in 1..=MAX_WINDOW_BITS {
                    let (best, other) = (
                        additions(terms, num_bits, chosen, bases_per_addition),
                        additions(terms, num_bits, c, bases_per_addition),
                    );
                    assert!(best <= other);
                    assert!(best < other || chosen <= c);
                }
            }
        }

        // More terms never narrow the window.
        let mut previous = 1;
        for terms in (1..=4096).chain((13..=26).map(|log| 1 << log)) {
            let chosen = window_size(terms, 255, bases_per_addition);
            assert!(chosen >= previous, "{terms} terms");
            previous = chosen;
        }
    }

    // A dearer addition in the group never widens the window, and one that
    // is said to cost nothing is taken to cost a base.
    for terms in (0..3000).chain([9_265, 15_880, 28_609, 131_071, 1 << 20, 1 << 26]) {
        let mut previous = MAX_WINDOW_BITS;
        for bases_per_addition in [1, 2, 3, 4, 5, 8, 16, 100] {
            let chosen = window_size(terms, 255, bases_per_addition);
            assert!(chosen <= previous, "{terms} terms");
            previous = chosen;
        }
        assert_eq!(window_size(terms, 255, 0), window_size(terms, 255, 1));
    }

    // The multiexps of a Sapling spend proof: the quotient's coefficients,
    // then the witness with the exponents that reach buckets in each query.
    assert_eq!(window_size(131_071, 255, 1), 13);
    assert_eq!(window_size(28_609, 255, 1), 12);
    assert_eq!(window_size(15_880, 255, 1), 11);
    assert_eq!(window_size(9_265, 255, 1), 10);
    assert_eq!(window_size(7, 255, 1), 3);
    // The same where four bases are added in the time of an addition.
    assert_eq!(window_size(131_071, 255, 4), 12);
    assert_eq!(window_size(28_609, 255, 4), 10);
    assert_eq!(window_size(15_880, 255, 4), 10);
    assert_eq!(window_size(9_265, 255, 4), 9);
    assert_eq!(window_size(7, 255, 4), 2);

    // A window of `c` bits has `2^(c-1)` buckets but for the last, which has
    // one for each value of the bits left over and of the carry into them.
    assert_eq!(window_count(255, 13), 20);
    assert_eq!(bucket_count(255, 13, 18), 1 << 12);
    assert_eq!(bucket_count(255, 13, 19), 1 << 8);
    assert_eq!(window_count(255, 15), 18);
    assert_eq!(bucket_count(255, 15, 17), 1);
    assert_eq!(
        additions(131_071, 255, 13, 1),
        20 * 131_071 + 2 * (19 * 4_096 + 256)
    );
    assert_eq!(window_count(255, 12), 22);
    assert_eq!(bucket_count(255, 12, 21), 1 << 3);
    assert_eq!(
        additions(131_071, 255, 12, 4),
        22 * 131_071 + 2 * 4 * (21 * 2_048 + 8)
    );
}

/// The sum of each base times its exponent, one multiplication at a time.
#[cfg(all(test, feature = "pairing"))]
fn naive_g1(
    bases: &[bls12_381::G1Affine],
    exponents: &[bls12_381::Scalar],
) -> bls12_381::G1Projective {
    bases.iter().zip(exponents).fold(
        bls12_381::G1Projective::identity(),
        |acc, (base, exponent)| acc + base * exponent,
    )
}

/// The multiexp of bases in G1, which must come out the same whether the
/// bases are added to buckets one at a time or as the engine adds them, and
/// whatever an addition in the group is said to cost: the engine says 1 or 4,
/// by the CPU.
#[cfg(all(test, feature = "pairing"))]
fn multiexp_g1(
    bases: &[bls12_381::G1Affine],
    exponents: &[bls12_381::Scalar],
) -> Result<bls12_381::G1Projective, SynthesisError> {
    use pairing::Engine;

    let with = |add_to_buckets, bases_per_addition| {
        multiexp_with(
            &Worker::new(),
            (Arc::new(bases.to_vec()), 0),
            FullDensity,
            Arc::new(exponents.iter().map(Exponent::from).collect()),
            add_to_buckets,
            bases_per_addition,
        )
        .wait()
    };
    let one_at_a_time = with(add_to_buckets, 1);
    let engine = with(bls12_381::Bls12::g1_add_to_buckets_vartime, 1);
    let narrower = with(bls12_381::Bls12::g1_add_to_buckets_vartime, 4);
    for other in [&engine, &narrower] {
        match (&one_at_a_time, other) {
            (Ok(one_at_a_time), Ok(other)) => assert_eq!(one_at_a_time, other),
            (one_at_a_time, other) => {
                assert_eq!(format!("{one_at_a_time:?}"), format!("{other:?}"))
            }
        }
    }
    assert!([1, 4].contains(&bls12_381::Bls12::g1_bases_per_addition()));
    engine
}

/// The engine's buckets in G2, and in G1 with enough terms for every window
/// to be summed in affine coordinates.
#[cfg(feature = "pairing")]
#[test]
fn test_buckets_of_the_engine() {
    use bls12_381::{Bls12, G1Affine, G1Projective, G2Affine, G2Projective, Scalar};
    use ff::Field;
    use group::{Curve, Group};
    use pairing::Engine;

    let mut rng = rand::rng();

    let step = G1Projective::random(&mut rng);
    let bases: Vec<G1Affine> = (1..=3000u64)
        .map(|i| (step * Scalar::from(i)).to_affine())
        .collect();
    let exponents: Vec<Scalar> = (0..bases.len()).map(|_| Scalar::random(&mut rng)).collect();
    assert_eq!(
        multiexp_g1(&bases, &exponents).unwrap(),
        naive_g1(&bases, &exponents)
    );

    let step = G2Projective::random(&mut rng);
    let bases: Vec<G2Affine> = (1..=400u64)
        .map(|i| (step * Scalar::from(i)).to_affine())
        .collect();
    for size in [1, 63, 64, 65, 400] {
        // Every third base is the one before it, and every fifth exponent
        // the negative of the one before it, so that bases meet in buckets
        // as themselves and as their negatives.
        let mut bases = bases[..size].to_vec();
        let mut exponents: Vec<Scalar> = (0..size).map(|_| Scalar::random(&mut rng)).collect();
        for i in 1..size {
            if i % 3 == 0 {
                bases[i] = bases[i - 1];
                exponents[i] = if i % 5 == 0 {
                    -exponents[i - 1]
                } else {
                    exponents[i - 1]
                };
            }
        }
        let naive = bases
            .iter()
            .zip(&exponents)
            .fold(G2Projective::identity(), |acc, (base, exponent)| {
                acc + base * exponent
            });
        let buckets: [(AddToBuckets<G2Projective>, u32); 3] = [
            (add_to_buckets, 1),
            (
                Bls12::g2_add_to_buckets_vartime,
                Bls12::g2_bases_per_addition(),
            ),
            (Bls12::g2_add_to_buckets_vartime, 4),
        ];
        for (add_to_buckets, bases_per_addition) in buckets {
            let sum = multiexp_with(
                &Worker::new(),
                (Arc::new(bases.clone()), 0),
                FullDensity,
                Arc::new(exponents.iter().map(Exponent::from).collect()),
                add_to_buckets,
                bases_per_addition,
            )
            .wait()
            .unwrap();
            assert_eq!(sum, naive, "{size} bases");
        }
    }
}

/// The windows are sized by what an addition in the group is said to cost:
/// the buckets that reach `add_to_buckets` are those of the window that
/// [`window_size`] chooses for that cost.
#[cfg(feature = "pairing")]
#[test]
fn test_windows_follow_the_cost_of_an_addition() {
    use bls12_381::{G1Affine, G1Projective, Scalar};
    use ff::Field;
    use group::{Curve, Group};
    use std::sync::atomic::{AtomicUsize, Ordering};

    static MOST_BUCKETS: AtomicUsize = AtomicUsize::new(0);
    fn recording(buckets: &mut [G1Projective], bases: &[G1Affine], digits: &[i32]) {
        MOST_BUCKETS.fetch_max(buckets.len(), Ordering::Relaxed);
        add_to_buckets(buckets, bases, digits);
    }

    // One base for every term, so that the sum is one multiplication. The
    // first exponent has every one of the field's bits.
    let mut rng = rand::rng();
    let base = G1Projective::random(&mut rng).to_affine();
    let bases = Arc::new(vec![base; 2000]);
    let mut exponents: Vec<Scalar> = (0..bases.len()).map(|_| Scalar::random(&mut rng)).collect();
    exponents[0] = -Scalar::ONE;
    let expected = base * exponents.iter().sum::<Scalar>();

    let mut windows = vec![];
    for bases_per_addition in [1, 4, 64] {
        MOST_BUCKETS.store(0, Ordering::Relaxed);
        let sum = multiexp_with(
            &Worker::new(),
            (bases.clone(), 0),
            FullDensity,
            Arc::new(exponents.iter().map(Exponent::from).collect()),
            recording,
            bases_per_addition,
        )
        .wait()
        .unwrap();
        assert_eq!(sum, expected);

        let c = window_size(bases.len(), Scalar::NUM_BITS, bases_per_addition);
        assert_eq!(MOST_BUCKETS.load(Ordering::Relaxed), 1 << (c - 1));
        windows.push(c);
    }
    // Three costs and three windows, or this would say nothing.
    assert!(windows[0] > windows[1] && windows[1] > windows[2]);
}

/// Exponents of one, in numbers that the engine sums in affine coordinates:
/// alone, and among zeros and terms.
#[cfg(feature = "pairing")]
#[test]
fn test_many_exponents_of_one() {
    use bls12_381::{G1Affine, G1Projective, Scalar};
    use ff::Field;
    use group::{Curve, Group};

    let mut rng = rand::rng();
    let step = G1Projective::random(&mut rng);
    let mut bases: Vec<G1Affine> = (1..=1000u64)
        .map(|i| (step * Scalar::from(i)).to_affine())
        .collect();
    // Three of a base in a row, or a base on either side of its negative, so
    // that among the ones a base meets itself and a base meets its negative.
    for i in (10..bases.len() - 1).step_by(10) {
        bases[i] = if i % 20 == 0 {
            bases[i - 1]
        } else {
            -bases[i - 1]
        };
        bases[i + 1] = bases[i - 1];
    }

    let ones = vec![Scalar::ONE; bases.len()];
    assert_eq!(multiexp_g1(&bases, &ones).unwrap(), naive_g1(&bases, &ones));

    let mixed: Vec<Scalar> = (0..bases.len())
        .map(|i| match i % 4 {
            0 => Scalar::ZERO,
            1 | 2 => Scalar::ONE,
            _ => Scalar::random(&mut rng),
        })
        .collect();
    assert_eq!(
        multiexp_g1(&bases, &mixed).unwrap(),
        naive_g1(&bases, &mixed)
    );
}

#[cfg(feature = "pairing")]
#[test]
fn test_bases_that_meet_in_a_bucket() {
    use bls12_381::{G1Affine, G1Projective, Scalar};
    use ff::Field;
    use group::{Curve, Group};

    // Bases that repeat, and bases that are each other's negatives, with
    // exponents that are equal or each other's negatives: their digits send
    // them to the same buckets, where they double or cancel.
    let mut rng = rand::rng();
    for size in [1, 2, 3, 5, 31, 32, 33, 200] {
        let points: Vec<G1Affine> = (0..3)
            .map(|_| G1Projective::random(&mut rng).to_affine())
            .collect();
        let scalars = [
            Scalar::random(&mut rng),
            Scalar::random(&mut rng),
            Scalar::from(2),
            -Scalar::ONE,
            Scalar::from(u64::MAX),
        ];
        let mut bases = vec![];
        let mut exponents = vec![];
        for i in 0..size {
            let point = points[i % points.len()];
            let scalar = scalars[(i / 4) % scalars.len()];
            bases.push(if i % 2 == 0 { point } else { -point });
            exponents.push(if (i / 2) % 2 == 0 { scalar } else { -scalar });
        }

        assert_eq!(
            multiexp_g1(&bases, &exponents).unwrap(),
            naive_g1(&bases, &exponents),
            "{size} bases"
        );
    }

    // Every base cancels.
    let point = G1Projective::random(&mut rng).to_affine();
    let scalar = Scalar::random(&mut rng);
    assert_eq!(
        multiexp_g1(
            &[point, -point, point, point],
            &[scalar, scalar, -scalar, scalar]
        )
        .unwrap(),
        G1Projective::identity()
    );
}

#[cfg(feature = "pairing")]
#[test]
fn test_every_kind_of_exponent_and_size() {
    use bls12_381::{G1Affine, G1Projective, Scalar};
    use ff::Field;
    use group::{Curve, Group};

    let mut rng = rand::rng();
    let kinds = [
        Scalar::ZERO,
        Scalar::ONE,
        Scalar::from(2),
        -Scalar::ONE,
        Scalar::random(&mut rng),
        Scalar::from(u64::MAX),
    ];

    // No exponents, only zeros, only ones, and a single term.
    assert_eq!(multiexp_g1(&[], &[]).unwrap(), G1Projective::identity());
    for size in [1, 2, 9] {
        let bases: Vec<G1Affine> = (0..size)
            .map(|_| G1Projective::random(&mut rng).to_affine())
            .collect();
        for scalar in kinds {
            let exponents = vec![scalar; size];
            assert_eq!(
                multiexp_g1(&bases, &exponents).unwrap(),
                naive_g1(&bases, &exponents)
            );
        }
    }

    // Sizes on either side of each change of window, for either cost of an
    // addition in the group.
    let bases: Vec<G1Affine> = (0..700)
        .map(|_| G1Projective::random(&mut rng).to_affine())
        .collect();
    let mut previous = (0, 0);
    for size in 1..=bases.len() {
        let window = (
            window_size(size, Scalar::NUM_BITS, 1),
            window_size(size, Scalar::NUM_BITS, 4),
        );
        if window == previous && size % 97 != 0 {
            continue;
        }
        previous = window;
        for size in [size - 1, size] {
            let exponents: Vec<Scalar> = (0..size).map(|_| Scalar::random(&mut rng)).collect();
            assert_eq!(
                multiexp_g1(&bases[..size], &exponents).unwrap(),
                naive_g1(&bases[..size], &exponents),
                "{size} bases"
            );
        }
    }

    // Exponents much shorter than the field: the windows cover only them.
    let short: Vec<Scalar> = (0..bases.len())
        .map(|i| Scalar::from(rand::Rng::next_u64(&mut rng) >> (i % 64)))
        .collect();
    assert_eq!(
        multiexp_g1(&bases, &short).unwrap(),
        naive_g1(&bases, &short)
    );
}

#[cfg(feature = "pairing")]
#[test]
fn test_exponents_that_are_not_canonical() {
    use bls12_381::{G1Projective, Scalar};
    use ff::Field;
    use group::{Curve, Group};

    // `Exponent::Repr` is meant to hold a canonical value that is neither
    // zero nor one, but it can hold any bytes. They are read as an integer.
    let mut rng = rand::rng();
    let base = G1Projective::random(&mut rng).to_affine();
    let two_to_the_128 = Scalar::from(2).pow_vartime(&[128, 0, 0, 0]);
    let two_to_the_255 = Scalar::from(2).pow_vartime(&[255, 0, 0, 0]);
    for (repr, value) in [
        ([0; 32], Scalar::ZERO),
        (Scalar::ONE.to_repr(), Scalar::ONE),
        ([0xff; 32], two_to_the_255.double() - Scalar::ONE),
        (
            {
                let mut repr = [0; 32];
                repr[31] = 0x80;
                repr
            },
            two_to_the_255,
        ),
        (
            {
                let mut repr = [0xff; 32];
                repr[..16].fill(0);
                repr
            },
            two_to_the_255.double() - two_to_the_128,
        ),
    ] {
        for copies in [1, 40, 300] {
            let sum: G1Projective = multiexp(
                &Worker::new(),
                (Arc::new(vec![base; copies]), 0),
                FullDensity,
                Arc::new((0..copies).map(|_| Exponent::Repr(repr)).collect()),
            )
            .wait()
            .unwrap();
            assert_eq!(sum, base * (value * Scalar::from(copies as u64)));
        }
    }
}

#[cfg(feature = "pairing")]
#[test]
fn test_errors() {
    use bls12_381::{G1Affine, G1Projective, Scalar};
    use ff::Field;
    use group::{Curve, Group};

    let mut rng = rand::rng();
    let point = G1Projective::random(&mut rng).to_affine();
    let other = Scalar::random(&mut rng);

    // A base at infinity is an error where its exponent is not zero.
    let bases = [point, G1Affine::identity(), point];
    assert!(multiexp_g1(&bases, &[other, Scalar::ZERO, Scalar::ONE]).is_ok());
    for exponent in [Scalar::ONE, Scalar::from(2), other] {
        assert!(matches!(
            multiexp_g1(&bases, &[other, exponent, Scalar::ONE]),
            Err(SynthesisError::UnexpectedIdentity)
        ));
    }

    // So is an exponent in the query with no base, whatever it is.
    for exponent in [Scalar::ZERO, Scalar::ONE, other] {
        assert!(matches!(
            multiexp_g1(&[point, point], &[other, Scalar::ONE, exponent]),
            Err(SynthesisError::IoError(_))
        ));
    }

    // An exponent outside the query needs none.
    let mut density = DensityTracker::new();
    for i in 0..3 {
        density.add_element();
        if i != 1 {
            density.inc(i);
        }
    }
    let exponents: Vec<Exponent<Scalar>> = [other, other, Scalar::ONE]
        .iter()
        .map(Exponent::from)
        .collect();
    let sum: G1Projective = multiexp(
        &Worker::new(),
        (Arc::new(vec![point, point]), 0),
        Arc::new(density),
        Arc::new(exponents),
    )
    .wait()
    .unwrap();
    assert_eq!(sum, point * (other + Scalar::ONE));
}
