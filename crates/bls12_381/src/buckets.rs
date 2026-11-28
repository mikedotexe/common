//! Sums of points by bucket, in affine coordinates.
//!
//! A multi-scalar multiplication sorts its bases into buckets, window by
//! window, and needs the sum of each bucket. Adding a point to a projective
//! sum takes eleven field multiplications. Adding two affine points takes two
//! multiplications, a squaring and a field inversion, and inversions can be
//! shared: the inverses of many elements take one inversion and three
//! multiplications for each element. So the buckets here are summed by
//! halving. The points of every bucket are added in pairs, with one inversion
//! for all the pairs of all the buckets, and so on again for as long as there
//! are pairs enough to be worth an inversion.
//!
//! Two points with the same `x` are a point and itself, or a point and its
//! negative, and no chord runs through them. Such a pair is not added here:
//! both points are set aside for the sum of their bucket, whose formulas are
//! complete, and the pairs around them are added as if they were not there.
//!
//! The pairs of a level have nothing to do with one another but for that
//! inversion, so a CPU with AVX-512 IFMA adds those of G1 eight at a time:
//! see [`lanes`].

use alloc::vec;
use alloc::vec::Vec;
use core::ops::{Add, AddAssign, Mul, Neg, Sub, SubAssign};

use crate::fp::Fp;
use crate::fp2::Fp2;

#[cfg(target_arch = "x86_64")]
mod avx512ifma;
// Only the kernel for x86-64 and the tests use all of it.
#[cfg_attr(not(any(target_arch = "x86_64", test)), allow(dead_code))]
mod lanes;
pub use lanes::{BLOCK_OVERRIDE, LANES_OFF, LEVELS_HANDED_BACK, LEVELS_IN_LANES};

/// Fork only: the operations that a level is made of, each by itself, for
/// timing. Every function returns a word that depends on all it computed.
#[doc(hidden)]
pub mod kernel_bench {
    use core::hint::black_box;

    use crate::fp::Fp;

    /// An element that depends on `seed` and on nothing else.
    pub(crate) fn element(seed: u64) -> Fp {
        // Six words with a small last one are below the modulus.
        let mut x = Fp::from_raw_unchecked([
            seed,
            !seed,
            seed.rotate_left(17),
            seed ^ 0x5555_5555_5555_5555,
            seed.wrapping_mul(0x9e37_79b9_7f4a_7c15),
            1 + (seed & 0xff),
        ]);
        for _ in 0..4 {
            x = x.square() + Fp::one();
        }
        x
    }

    fn word(element: &Fp) -> u64 {
        element.0.iter().fold(0, |word, limb| word ^ limb)
    }

    /// `rounds` multiplications of the field, each of the product before.
    pub fn fp_mul_chain(rounds: usize) -> u64 {
        let (mut x, y) = (black_box(element(1)), black_box(element(101)));
        for _ in 0..rounds {
            x *= y;
        }
        word(&x)
    }

    /// `4 * rounds` multiplications of the field, in four chains that share
    /// nothing.
    pub fn fp_mul_apart(rounds: usize) -> u64 {
        let mut x = black_box([element(1), element(11), element(21), element(31)]);
        let y = black_box(element(101));
        for _ in 0..rounds {
            for x in &mut x {
                *x *= y;
            }
        }
        x.iter().fold(0, |sum, x| sum ^ word(x))
    }

    /// `rounds` inversions of the field in constant time, each of the
    /// inverse before.
    pub fn fp_invert_chain(rounds: usize) -> u64 {
        let mut x = black_box(element(1));
        for _ in 0..rounds {
            x = Option::<Fp>::from(x.invert()).expect("the element is not zero");
        }
        word(&x)
    }

    /// `rounds` multiplications in the lanes of AVX-512 IFMA, each of the
    /// product before. One is eight multiplications of the field. `None` on
    /// a CPU without the lanes.
    pub fn lanes_mul_chain(rounds: usize) -> Option<u64> {
        #[cfg(target_arch = "x86_64")]
        {
            let elements = super::avx512ifma::kernel_bench::mul_chain(rounds)?;
            Some(elements.iter().fold(0, |sum, x| sum ^ word(x)))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = rounds;
            None
        }
    }

    /// Whether `rounds` multiplications in lanes give what the field gives.
    /// A product in lanes is `2^32` times smaller than the field's.
    pub fn lanes_mul_agrees(rounds: usize) -> Option<bool> {
        #[cfg(target_arch = "x86_64")]
        {
            let lanes = super::avx512ifma::kernel_bench::mul_chain(rounds)?;
            // The element `2^-32`: the field holds `x` as `x * 2^384`.
            let shrink = Fp::from_raw_unchecked([0, 0, 0, 0, 0, 1 << 32]);
            Some((0..8).all(|lane| {
                let (mut x, y) = (element(1 + lane as u64), element(101 + lane as u64));
                for _ in 0..rounds {
                    x = x * y * shrink;
                }
                x == lanes[lane]
            }))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = rounds;
            None
        }
    }

    /// `4 * rounds` multiplications in lanes, in four chains that share
    /// nothing.
    pub fn lanes_mul_apart(rounds: usize) -> Option<u64> {
        #[cfg(target_arch = "x86_64")]
        {
            let elements = super::avx512ifma::kernel_bench::mul_apart(rounds)?;
            Some(elements.iter().fold(0, |sum, x| sum ^ word(x)))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = rounds;
            None
        }
    }

    /// What a level does to its pairs besides the arithmetic, for
    /// `16 * rounds` batches of eight pairs: lays the four coordinates of
    /// each pair out, reads them into lanes, and writes two coordinates back
    /// as the field holds them.
    pub fn lanes_convert(rounds: usize) -> Option<u64> {
        #[cfg(target_arch = "x86_64")]
        {
            super::avx512ifma::kernel_bench::convert(rounds).map(|sum| word(&sum))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            let _ = rounds;
            None
        }
    }
}

/// Fork only: whether this CPU adds the pairs of G1 in lanes.
pub fn lanes_available() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        avx512ifma::Cpu::detect().is_some()
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// A field that the coordinates of a curve's points lie in.
pub(crate) trait Coordinate:
    Copy + PartialEq + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Neg<Output = Self>
{
    /// The fewest additions that are worth an inversion.
    ///
    /// An inversion takes as long as about 620 multiplications in the base
    /// field. An addition in affine coordinates saves between six and seven
    /// multiplications in the field of the coordinates.
    const MIN_PAIRS: usize;

    /// What [`Coordinate::add_pairs`] keeps from one level to the next.
    type Scratch: Default;

    /// The multiplicative identity.
    fn one() -> Self;

    /// The element times itself.
    fn square(&self) -> Self;

    /// The inverse, or `None` for zero, in time that does not depend on the
    /// element.
    fn invert(&self) -> Option<Self>;

    /// Adds the points of every bucket in pairs, one level of [`halve`], if
    /// the field has a faster way to than one pair at a time: bucket `b` is
    /// the `lens[b]` points from `points[starts[b]]` on, before and after.
    /// Returns `false`, with nothing changed, if it has none, or if the two
    /// points of some pair share an `x`.
    fn add_pairs(
        _points: &mut [(Self, Self)],
        _starts: &[usize],
        _lens: &mut [usize],
        _scratch: &mut Self::Scratch,
    ) -> bool {
        false
    }
}

impl Coordinate for Fp {
    const MIN_PAIRS: usize = 96;

    type Scratch = lanes::FpScratch;

    fn one() -> Self {
        Fp::one()
    }

    fn square(&self) -> Self {
        Fp::square(self)
    }

    fn invert(&self) -> Option<Self> {
        if VARTIME_INVERSION.load(core::sync::atomic::Ordering::Relaxed) {
            Fp::invert_vartime(self)
        } else {
            Fp::invert(self).into()
        }
    }

    fn add_pairs(
        points: &mut [(Self, Self)],
        starts: &[usize],
        lens: &mut [usize],
        scratch: &mut Self::Scratch,
    ) -> bool {
        lanes::add_pairs_of_fp(points, starts, lens, scratch)
    }
}

impl Coordinate for Fp2 {
    /// A multiplication here is three in the base field.
    const MIN_PAIRS: usize = 32;

    type Scratch = ();

    fn one() -> Self {
        Fp2::one()
    }

    fn square(&self) -> Self {
        Fp2::square(self)
    }

    fn invert(&self) -> Option<Self> {
        if VARTIME_INVERSION.load(core::sync::atomic::Ordering::Relaxed) {
            Fp2::invert_vartime(self)
        } else {
            Fp2::invert(self).into()
        }
    }
}

/// An affine point of a curve `y^2 = x^3 + b`.
pub(crate) trait BucketPoint: Copy {
    /// The field of the coordinates.
    type Coordinate: Coordinate;

    /// A sum of points.
    type Sum: for<'a> AddAssign<&'a Self> + for<'a> SubAssign<&'a Self>;

    /// The coordinates, or `None` for the point at infinity.
    fn coordinates(&self) -> Option<(Self::Coordinate, Self::Coordinate)>;

    /// Adds to `sum` the point with coordinates `x` and `y`.
    fn add_coordinates(sum: &mut Self::Sum, x: Self::Coordinate, y: Self::Coordinate);
}

/// The bases are sorted into their buckets this many at a time, which bounds
/// the memory that the sorted points take.
const CHUNK: usize = 16384;

/// Fork only: when not zero, used in place of `CHUNK`.
pub static CHUNK_OVERRIDE: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Fork only: when not zero, used in place of `Coordinate::MIN_PAIRS`.
pub static MIN_PAIRS_OVERRIDE: core::sync::atomic::AtomicUsize =
    core::sync::atomic::AtomicUsize::new(0);

/// Fork only: whether to invert in variable time.
pub static VARTIME_INVERSION: core::sync::atomic::AtomicBool =
    core::sync::atomic::AtomicBool::new(false);

/// Adds bases into buckets: `bases[i]` is added to `sums[digits[i] - 1]` if
/// `digits[i]` is positive, subtracted from `sums[-digits[i] - 1]` if it is
/// negative, and left out if it is zero.
///
/// The time taken depends on the digits, and on which bases meet in a bucket.
///
/// # Panics
///
/// Panics if the bases and the digits differ in number, or if the magnitude
/// of a digit is greater than the number of sums.
pub(crate) fn add_to_buckets_vartime<P: BucketPoint>(
    sums: &mut [P::Sum],
    bases: &[P],
    digits: &[i32],
) {
    assert_eq!(bases.len(), digits.len());

    // A chunk has work for every bucket, so it is not smaller than their
    // number.
    let chunk = match CHUNK_OVERRIDE.load(core::sync::atomic::Ordering::Relaxed) {
        0 => CHUNK.max(2 * sums.len()),
        forced => forced,
    };
    let min_pairs = match MIN_PAIRS_OVERRIDE.load(core::sync::atomic::Ordering::Relaxed) {
        0 => P::Coordinate::MIN_PAIRS,
        forced => forced,
    };
    if add_in_affine(sums, bases, digits, chunk, min_pairs).is_none() {
        for (base, &digit) in bases.iter().zip(digits) {
            let Some(bucket) = bucket_of(digit) else {
                continue;
            };
            if digit > 0 {
                sums[bucket] += base;
            } else {
                sums[bucket] -= base;
            }
        }
    }
}

/// The bucket that a digit selects, or `None` for the digit zero.
fn bucket_of(digit: i32) -> Option<usize> {
    (digit.unsigned_abs() as usize).checked_sub(1)
}

/// Adds bases into buckets as [`add_to_buckets_vartime`] does, summing each
/// bucket in affine coordinates first. The bases are sorted into their
/// buckets `chunk` at a time, and no inversion is made for fewer than
/// `min_pairs` additions.
///
/// Returns `None`, with the sums as they were, if the bases are too few for
/// that.
fn add_in_affine<P: BucketPoint>(
    sums: &mut [P::Sum],
    bases: &[P],
    digits: &[i32],
    chunk: usize,
    min_pairs: usize,
) -> Option<()> {
    if bases.len() < 2 * min_pairs {
        return None;
    }

    let one = P::Coordinate::one();
    // While a chunk is in hand, bucket `b` is the `lens[b]` points from
    // `points[starts[b]]` on.
    let mut starts = vec![0; sums.len()];
    let mut lens = vec![0; sums.len()];
    let mut points = Vec::new();
    // Between chunks, bucket `b` is `kept_lens[b]` points of `kept`, which
    // holds the buckets one after another: what the halving left of them.
    let mut kept_lens = vec![0; sums.len()];
    let mut kept = Vec::new();
    // The points of the pairs of a chunk that shared an `x`, each with its
    // bucket.
    let mut aside = Vec::new();
    let mut denominators = Vec::new();
    let mut inverses = Vec::new();
    let mut scratch = <P::Coordinate as Coordinate>::Scratch::default();

    for (bases, digits) in bases.chunks(chunk).zip(digits.chunks(chunk)) {
        // Count each bucket's points: those kept from the chunks before, and
        // the bases of this chunk. A base at infinity adds none.
        lens.copy_from_slice(&kept_lens);
        for (base, &digit) in bases.iter().zip(digits) {
            if let Some(bucket) = bucket_of(digit) {
                let len = &mut lens[bucket];
                if base.coordinates().is_some() {
                    *len += 1;
                }
            }
        }

        // Lay the buckets out one after another. Counting gives where each
        // bucket ends, and filling it from its end backwards leaves where it
        // starts.
        let mut total = 0;
        for (start, &len) in starts.iter_mut().zip(&lens) {
            total += len;
            *start = total;
        }
        if points.len() < total {
            points.resize(total, (one, one));
        }
        for (base, &digit) in bases.iter().zip(digits) {
            let Some(bucket) = bucket_of(digit) else {
                continue;
            };
            let Some((x, y)) = base.coordinates() else {
                continue;
            };
            starts[bucket] -= 1;
            // A negative digit adds the negative of its base.
            points[starts[bucket]] = (x, if digit < 0 { -y } else { y });
        }
        let mut kept_points = kept.iter();
        for (start, &len) in starts.iter_mut().zip(&kept_lens) {
            for &point in kept_points.by_ref().take(len) {
                *start -= 1;
                points[*start] = point;
            }
        }

        halve(
            &mut points,
            &starts,
            &mut lens,
            &mut denominators,
            &mut inverses,
            &mut scratch,
            &mut aside,
            min_pairs,
        );

        // What was set aside goes into the sum of its bucket.
        for (bucket, (x, y)) in aside.drain(..) {
            P::add_coordinates(&mut sums[bucket], x, y);
        }

        // What is left of each bucket waits for the next chunk, where there
        // may be pairs enough again.
        kept.clear();
        for ((&start, &len), kept_len) in starts.iter().zip(&lens).zip(kept_lens.iter_mut()) {
            kept.extend_from_slice(&points[start..start + len]);
            *kept_len = len;
        }
    }

    // What is left of each bucket in the end goes into its sum.
    let mut kept_points = kept.iter();
    for (sum, &len) in sums.iter_mut().zip(&kept_lens) {
        for &(x, y) in kept_points.by_ref().take(len) {
            P::add_coordinates(sum, x, y);
        }
    }
    Some(())
}

/// Adds the points of each bucket together in pairs, and the sums in pairs
/// again, for as long as there are at least `min_pairs` pairs to add: bucket
/// `b` is the `lens[b]` points from `points[starts[b]]` on, before and after.
///
/// Two points that share an `x` are not added. Both go to `aside`, each with
/// the number of its bucket, and their bucket goes on without them.
#[allow(clippy::too_many_arguments)]
fn halve<F: Coordinate>(
    points: &mut [(F, F)],
    starts: &[usize],
    lens: &mut [usize],
    denominators: &mut Vec<F>,
    inverses: &mut Vec<F>,
    scratch: &mut F::Scratch,
    aside: &mut Vec<(usize, (F, F))>,
    min_pairs: usize,
) {
    let one = F::one();
    loop {
        let pairs: usize = lens.iter().map(|len| len / 2).sum();
        if pairs == 0 || pairs < min_pairs {
            return;
        }

        // The field's own way, if it has one and these points allow it.
        if F::add_pairs(points, starts, lens, scratch) {
            continue;
        }

        // The slope of the line through two points is a quotient, and its
        // denominator is the difference of their `x`. Two points with the
        // same `x` have no such line: they are the same point, or each
        // other's negatives.
        //
        // `inverses[k]` is at first the product of the first `k + 1`
        // denominators.
        denominators.clear();
        inverses.clear();
        let mut product = one;
        let mut shared_x = false;
        'level: for (&start, &len) in starts.iter().zip(lens.iter()) {
            for pair in points[start..start + len].chunks_exact(2) {
                let (x1, x2) = (pair[0].0, pair[1].0);
                if x1 == x2 {
                    shared_x = true;
                    break 'level;
                }
                let denominator = x2 - x1;
                product = product * denominator;
                denominators.push(denominator);
                inverses.push(product);
            }
        }
        if shared_x {
            // Without such pairs the level is begun again, and in the
            // field's own way if it has one.
            set_aside(points, starts, lens, aside);
            continue;
        }

        // One inversion for all the denominators.
        let mut inverse = product
            .invert()
            .expect("no denominator is zero, so their product is not");
        for k in (0..pairs).rev() {
            let before = if k == 0 { one } else { inverses[k - 1] };
            inverses[k] = inverse * before;
            inverse = inverse * denominators[k];
        }

        // Add each pair, writing the sums over the front of their bucket. A
        // sum is written no further along than the points it was read from.
        let mut inverse_of_pair = inverses.iter();
        for (&start, len) in starts.iter().zip(lens.iter_mut()) {
            let sums = *len / 2;
            for pair in 0..sums {
                let (x1, y1) = points[start + 2 * pair];
                let (x2, y2) = points[start + 2 * pair + 1];
                let inverse = *inverse_of_pair
                    .next()
                    .expect("there is an inverse for each pair");
                let slope = (y2 - y1) * inverse;
                let x3 = slope.square() - x1 - x2;
                let y3 = slope * (x1 - x3) - y1;
                points[start + pair] = (x3, y3);
            }
            // A bucket with an odd number of points keeps the last one,
            // after its sums.
            if *len % 2 == 1 {
                points[start + sums] = points[start + *len - 1];
            }
            *len -= sums;
        }
    }
}

/// Takes out of every bucket each pair whose two points share an `x`. Both
/// points go to `aside`, each with the number of its bucket, and the points
/// after them move up, so that the pairs that are left are pairs that were.
fn set_aside<F: Coordinate>(
    points: &mut [(F, F)],
    starts: &[usize],
    lens: &mut [usize],
    aside: &mut Vec<(usize, (F, F))>,
) {
    for (bucket, (&start, len)) in starts.iter().zip(lens.iter_mut()).enumerate() {
        let mut left = 0;
        for pair in 0..*len / 2 {
            let (first, second) = (points[start + 2 * pair], points[start + 2 * pair + 1]);
            if first.0 == second.0 {
                aside.extend([(bucket, first), (bucket, second)]);
            } else {
                points[start + left] = first;
                points[start + left + 1] = second;
                left += 2;
            }
        }
        if *len % 2 == 1 {
            points[start + left] = points[start + *len - 1];
            left += 1;
        }
        *len = left;
    }
}

#[cfg(test)]
mod tests {
    use super::lanes::testing::{self, Way};
    use super::*;
    use crate::{G1Affine, G1Projective, G2Projective};
    use group::{Curve, CurveAffine};

    /// The first `count` multiples of the generator, from the generator on:
    /// distinct points, none of them the negative of another.
    fn multiples<G: Curve>(count: usize) -> Vec<G::Affine>
    where
        G::Affine: BucketPoint,
    {
        let mut point = G::identity();
        let points: Vec<G> = (0..count)
            .map(|_| {
                point += G::generator();
                point
            })
            .collect();
        let mut affine = vec![G::Affine::identity(); count];
        G::batch_normalize(&points, &mut affine);
        affine
    }

    /// Digits that look random, each with a magnitude of at most `buckets`.
    fn digits(count: usize, buckets: usize, seed: u64) -> Vec<i32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state % (2 * buckets as u64 + 1)) as i32 - buckets as i32
            })
            .collect()
    }

    /// The buckets as adding one base at a time leaves them.
    fn one_at_a_time<G: Curve>(sums: &mut [G], bases: &[G::Affine], digits: &[i32]) {
        assert_eq!(bases.len(), digits.len());
        for (base, &digit) in bases.iter().zip(digits) {
            let bucket = digit.unsigned_abs() as usize;
            if digit > 0 {
                sums[bucket - 1] += *base;
            } else if digit < 0 {
                sums[bucket - 1] -= *base;
            }
        }
    }

    /// Checks that the buckets summed by halving, with the bases sorted in
    /// chunks of every kind of size and the halving stopped early or not, are
    /// the buckets that adding one base at a time gives.
    fn check<G>(buckets: usize, bases: &[G::Affine], digits: &[i32])
    where
        G: Curve,
        G::Affine: BucketPoint<Sum = G>,
    {
        let mut expected = vec![G::identity(); buckets];
        one_at_a_time(&mut expected, bases, digits);

        for chunk in [1, 2, 3, 7, 64, usize::MAX] {
            for min_pairs in [1, 3, 20] {
                let mut actual = vec![G::identity(); buckets];
                let summed = add_in_affine(&mut actual, bases, digits, chunk, min_pairs);
                if bases.len() < 2 * min_pairs {
                    // Too few bases, and nothing was touched.
                    assert!(summed.is_none());
                    assert!(actual.iter().all(|sum| bool::from(sum.is_identity())));
                } else {
                    assert!(summed.is_some(), "the bases are enough");
                    assert_eq!(
                        actual, expected,
                        "chunks of {chunk}, no fewer than {min_pairs} pairs"
                    );
                }
            }
        }

        // Buckets that already hold something keep it.
        let held: Vec<G> = (0..buckets)
            .map(|bucket| match bucket % 3 {
                0 => G::identity(),
                1 => G::generator() * G::Scalar::from(1000 + bucket as u64),
                // Not in the form that a point with affine coordinates has.
                _ => (G::generator() * G::Scalar::from(2000 + bucket as u64)).double(),
            })
            .collect();
        let mut expected = held.clone();
        one_at_a_time(&mut expected, bases, digits);
        let mut actual = held;
        add_to_buckets_vartime(&mut actual, bases, digits);
        assert_eq!(actual, expected, "buckets that hold something");
    }

    fn random_digits<G>()
    where
        G: Curve,
        G::Affine: BucketPoint<Sum = G>,
    {
        let bases = multiples::<G>(600);
        for (seed, buckets) in [1, 2, 3, 16, 257].into_iter().enumerate() {
            for count in [0, 1, 2, 31, 32, 33, 100, 600] {
                let digits = digits(count, buckets, 1 + seed as u64);
                check::<G>(buckets, &bases[..count], &digits);
            }
        }
    }

    // The pairs of G1 have more than one way to be added, and the tests of
    // G1 go every way: one pair at a time, in the lanes of a model of the
    // AVX-512 IFMA kernel, and as this CPU would outside the tests.

    #[test]
    fn random_digits_g1() {
        testing::in_every_way(random_digits::<G1Projective>);
    }

    #[test]
    fn random_digits_g2() {
        random_digits::<G2Projective>();
    }

    /// Every digit that can be: the bucket of each magnitude gets one base
    /// added and one subtracted, and zero gets two that are left out.
    #[test]
    fn every_digit() {
        let buckets = 40;
        let bases = multiples::<G1Projective>(2 * buckets + 2);
        let digits: Vec<i32> = (-(buckets as i32)..=buckets as i32).chain([0]).collect();
        testing::in_every_way(|| check::<G1Projective>(buckets, &bases, &digits));
    }

    fn one_bucket<G>()
    where
        G: Curve,
        G::Affine: BucketPoint<Sum = G>,
    {
        // All the bases in one bucket of several, in every number that
        // halves evenly, or leaves a point over at one level or another.
        let bases = multiples::<G>(70);
        for count in (32..=70).chain([1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17]) {
            for digit in [2, -2] {
                check::<G>(3, &bases[..count], &vec![digit; count]);
            }
        }
    }

    #[test]
    fn one_bucket_g1() {
        testing::in_every_way(one_bucket::<G1Projective>);
    }

    #[test]
    fn one_bucket_g2() {
        one_bucket::<G2Projective>();
    }

    fn a_base_that_meets_itself<G>()
    where
        G: Curve,
        G::Affine: BucketPoint<Sum = G>,
    {
        let others = multiples::<G>(40);
        let base = others[7];
        // Two copies that are a pair are set aside. An odd number of copies
        // leaves one of them in the bucket, with whatever else is there.
        for copies in [2, 3, 4, 5, 6, 7, 8, 31, 32, 33, 64] {
            let mut bases = vec![base; copies];
            let mut digits = vec![3; copies];
            check::<G>(4, &bases, &digits);

            // The same among other bases, in the same bucket and in others.
            bases.extend_from_slice(&others);
            digits.extend(self::digits(others.len(), 4, copies as u64));
            check::<G>(4, &bases, &digits);
        }
    }

    #[test]
    fn a_base_that_meets_itself_g1() {
        testing::in_every_way(a_base_that_meets_itself::<G1Projective>);
    }

    #[test]
    fn a_base_that_meets_itself_g2() {
        a_base_that_meets_itself::<G2Projective>();
    }

    fn bases_that_cancel<G>()
    where
        G: Curve,
        G::Affine: BucketPoint<Sum = G>,
    {
        let others = multiples::<G>(40);
        let (p, q) = (others[3], others[11]);
        let filler = &others[20..];
        let filler_digits = vec![2; filler.len()];

        // A base and its negative, as the base with the negative of its digit
        // and as the negated base with the same digit, in every order that
        // makes them meet at one level or another. The filler is in another
        // bucket, so the bucket is left empty, or with what did not cancel.
        let cases: [(&[G::Affine], &[i32]); 10] = [
            (&[p, p], &[1, -1]),
            (&[p, -p], &[1, 1]),
            (&[p, -p, p, -p], &[1, 1, 1, 1]),
            (&[p, p, -p, -p], &[1, 1, 1, 1]),
            (&[p, p, p, p], &[1, 1, -1, -1]),
            (&[p, -p, q], &[1, 1, 1]),
            (&[q, p, -p], &[1, 1, 1]),
            (&[p, q, -p], &[1, 1, 1]),
            (&[p, q, -q, -p], &[1, 1, 1, 1]),
            (&[p, q, p, q, -p, -q, -p, -q], &[-1, 1, -1, 1, -1, 1, -1, 1]),
        ];
        for (bases, digits) in cases {
            let mut all = bases.to_vec();
            let mut all_digits = digits.to_vec();
            check::<G>(2, &all, &all_digits);

            all.extend_from_slice(filler);
            all_digits.extend_from_slice(&filler_digits);
            check::<G>(2, &all, &all_digits);

            // And once more after the bucket has emptied.
            all.extend_from_slice(bases);
            all_digits.extend_from_slice(digits);
            all.push(q);
            all_digits.push(1);
            check::<G>(2, &all, &all_digits);
        }
    }

    #[test]
    fn bases_that_cancel_g1() {
        testing::in_every_way(bases_that_cancel::<G1Projective>);
    }

    #[test]
    fn bases_that_cancel_g2() {
        bases_that_cancel::<G2Projective>();
    }

    fn bases_at_infinity<G>()
    where
        G: Curve,
        G::Affine: BucketPoint<Sum = G>,
    {
        let mut bases = multiples::<G>(50);
        let digits = digits(bases.len(), 5, 9);
        for index in [0, 1, 2, 10, 11, 30, 49] {
            bases[index] = G::identity().to_affine();
        }
        check::<G>(5, &bases, &digits);

        let bases = vec![G::identity().to_affine(); 50];
        check::<G>(5, &bases, &digits);
    }

    #[test]
    fn bases_at_infinity_g1() {
        testing::in_every_way(bases_at_infinity::<G1Projective>);
    }

    #[test]
    fn bases_at_infinity_g2() {
        bases_at_infinity::<G2Projective>();
    }

    /// More bases than are sorted at a time, so that buckets take their sums
    /// along from one chunk to the next.
    #[test]
    fn more_bases_than_a_chunk() {
        let count = 2 * CHUNK + 1000;
        let bases = multiples::<G1Projective>(count);
        for buckets in [1, 64, 1024] {
            let digits = digits(count, buckets, 5);
            let mut expected = vec![G1Projective::identity(); buckets];
            one_at_a_time(&mut expected, &bases, &digits);
            testing::in_every_way(|| {
                let mut actual = vec![G1Projective::identity(); buckets];
                add_to_buckets_vartime(&mut actual, &bases, &digits);
                assert_eq!(actual, expected);
            });
        }
    }

    /// A point with `y = 0` is not on the curve, and it is its own negative.
    /// Where it meets itself it is set aside as any point is, and its bucket
    /// is what adding one base at a time makes of it.
    #[test]
    fn a_base_that_is_not_on_the_curve() {
        let mut bytes = [0; 96];
        bytes[47] = 5;
        let bogus = G1Affine::from_uncompressed_unchecked(&bytes).unwrap();
        assert!(bogus.coordinates().is_some());
        assert!(!bool::from(bogus.is_on_curve()));

        // The point meets itself in a bucket that has nothing else.
        let mut bases = multiples::<G1Projective>(300);
        bases[4] = bogus;
        bases[5] = bogus;
        let mut digits = vec![1; bases.len()];
        digits[4] = 2;
        digits[5] = 2;
        let held = vec![G1Projective::generator(); 2];
        let mut expected = held.clone();
        one_at_a_time(&mut expected, &bases, &digits);
        testing::in_every_way(|| {
            for chunk in [usize::MAX, 2] {
                let mut sums = held.clone();
                assert!(add_in_affine(&mut sums, &bases, &digits, chunk, 1).is_some());
                assert_eq!(sums[0], expected[0]);
                // The other sum is not a point of the curve either, so
                // compare it as it is held.
                assert_eq!(
                    (sums[1].x, sums[1].y, sums[1].z),
                    (expected[1].x, expected[1].y, expected[1].z)
                );
            }
        });
    }

    /// Enough bases for each group to be summed in affine coordinates,
    /// through the functions that the groups offer.
    #[test]
    fn buckets_through_the_groups() {
        let digits = digits(300, 8, 3);
        assert!(digits.len() >= 2 * Fp::MIN_PAIRS && digits.len() >= 2 * Fp2::MIN_PAIRS);

        let bases = multiples::<G1Projective>(digits.len());
        let mut expected = vec![G1Projective::identity(); 8];
        one_at_a_time(&mut expected, &bases, &digits);
        testing::in_every_way(|| {
            let mut actual = vec![G1Projective::identity(); 8];
            G1Projective::add_to_buckets_vartime(&mut actual, &bases, &digits);
            assert_eq!(actual, expected);
        });

        let bases = multiples::<G2Projective>(digits.len());
        let mut expected = vec![G2Projective::identity(); 8];
        one_at_a_time(&mut expected, &bases, &digits);
        let mut actual = vec![G2Projective::identity(); 8];
        G2Projective::add_to_buckets_vartime(&mut actual, &bases, &digits);
        assert_eq!(actual, expected);
    }

    /// The points that the halving leaves in each bucket and the points that
    /// it sets aside.
    type Halved = (Vec<Vec<(Fp, Fp)>>, Vec<(usize, (Fp, Fp))>);

    /// What the halving makes of the buckets, with the pairs of every level
    /// added in the given way.
    fn halved(
        way: Way,
        points: &[(Fp, Fp)],
        starts: &[usize],
        lens: &[usize],
        min_pairs: usize,
    ) -> Halved {
        testing::in_the_way(way, || {
            let (mut points, mut lens) = (points.to_vec(), lens.to_vec());
            let (mut denominators, mut inverses) = (Vec::new(), Vec::new());
            let mut scratch = Default::default();
            let mut aside = Vec::new();
            halve(
                &mut points,
                starts,
                &mut lens,
                &mut denominators,
                &mut inverses,
                &mut scratch,
                &mut aside,
                min_pairs,
            );
            let left = starts
                .iter()
                .zip(&lens)
                .map(|(&start, &len)| points[start..start + len].to_vec())
                .collect();
            (left, aside)
        })
    }

    /// Where each bucket starts, for buckets laid out one after another.
    fn starts_of(lens: &[usize]) -> Vec<usize> {
        lens.iter()
            .scan(0, |total, &len| {
                let start = *total;
                *total += len;
                Some(start)
            })
            .collect()
    }

    /// The lanes leave of every bucket the very points that adding one pair
    /// at a time leaves, coordinate for coordinate, and add every level of
    /// points that are all different.
    #[test]
    fn the_lanes_leave_what_one_pair_at_a_time_leaves() {
        // Sums of different multiples of the generator are different
        // multiples of it, so no two points of a bucket share an `x`.
        let multiples = multiples::<G1Projective>(700);
        let points: Vec<(Fp, Fp)> = multiples
            .iter()
            .map(|point| point.coordinates().expect("no multiple is at infinity"))
            .collect();
        let shapes: [&[usize]; 3] = [
            &[700],
            &[1, 0, 2, 3, 250, 17, 64, 5, 100, 33, 8, 9, 200],
            &[2; 350],
        ];
        for lens in shapes {
            let starts = starts_of(lens);
            assert!(lens.iter().sum::<usize>() <= points.len());

            for min_pairs in [1, 20, 300] {
                testing::levels();
                let by_lanes = halved(Way::Model, &points, &starts, lens, min_pairs);
                let (added, declined) = testing::levels();
                assert_eq!(declined, 0);
                assert!(added > 0, "the lanes were not asked");
                assert!(by_lanes.1.is_empty(), "points that differ were set aside");
                assert_eq!(
                    by_lanes,
                    halved(Way::OnePairAtATime, &points, &starts, lens, min_pairs)
                );
                // And so does this CPU, whichever way it goes.
                assert_eq!(
                    by_lanes,
                    halved(Way::ThisCpu, &points, &starts, lens, min_pairs)
                );
                if min_pairs == 1 {
                    assert!(by_lanes.0.iter().all(|bucket| bucket.len() <= 1));
                }
            }
        }
    }

    /// The lanes hand back a level in which two points share an `x`. Once the
    /// two are set aside the lanes add that level and every level after it,
    /// and the buckets are right.
    #[test]
    fn the_lanes_add_a_level_once_its_pair_is_set_aside() {
        let others = multiples::<G1Projective>(64);
        // At the first level. Three in a row, so that two of them are a pair
        // wherever the pairs begin.
        let mut bases = vec![others[7]; 3];
        bases.extend_from_slice(&others);
        let digits = vec![1; bases.len()];
        let mut expected = vec![G1Projective::identity(); 2];
        one_at_a_time(&mut expected, &bases, &digits);
        testing::in_the_way(Way::Model, || {
            testing::levels();
            let mut actual = vec![G1Projective::identity(); 2];
            assert!(add_in_affine(&mut actual, &bases, &digits, usize::MAX, 1).is_some());
            // Without the pair there are 65 points, and seven levels take
            // them to one.
            assert_eq!(testing::levels(), (7, 1));
            assert_eq!(actual, expected);
        });

        // At the second level. Multiples 21 and 24 of the generator have the
        // sum that multiples 23 and 22 have, and the two sums are a pair.
        let mut points: Vec<(Fp, Fp)> = others
            .iter()
            .map(|point| point.coordinates().expect("no multiple is at infinity"))
            .collect();
        points.swap(21, 23);
        testing::levels();
        let (left, aside) = halved(Way::Model, &points, &[0], &[64], 1);
        // The first level, then 30 points: five levels take them to one.
        assert_eq!(testing::levels(), (6, 1));
        assert_eq!(left[0].len(), 1);
        assert_eq!(aside.len(), 2);
        assert_eq!(aside[0], aside[1]);
        assert_eq!(aside[0].0, 0);
        assert_eq!(
            (left, aside),
            halved(Way::OnePairAtATime, &points, &[0], &[64], 1)
        );
    }

    /// The pairs that share an `x` leave their buckets, both points of each,
    /// and nothing else moves but up into their places.
    #[test]
    fn pairs_that_share_an_x_are_set_aside() {
        let multiples = multiples::<G1Projective>(10);
        let point = |index: usize| multiples[index].coordinates().expect("not at infinity");
        let negative = |index: usize| {
            let (x, y) = point(index);
            (x, -y)
        };

        let buckets = [
            // A point and itself, a pair to keep, a point and its negative,
            // and a point without another.
            vec![
                point(0),
                point(0),
                point(1),
                point(2),
                point(3),
                negative(3),
                point(4),
            ],
            // Nothing that shares an `x`.
            vec![point(5), point(6)],
            // Nothing else.
            vec![negative(7), point(7)],
            // None.
            vec![],
            // Two that share an `x` and are no pair: the pairs are counted
            // from the start of the bucket.
            vec![point(8), point(9), point(9)],
            // The same two as a pair, after one to keep and before the end.
            vec![point(1), point(8), point(9), point(9)],
        ];
        let lens_before: Vec<usize> = buckets.iter().map(Vec::len).collect();
        let starts = starts_of(&lens_before);
        let mut points = buckets.concat();
        let mut lens = lens_before.clone();
        // What was aside already stays there.
        let mut aside = vec![(5, point(2))];
        set_aside(&mut points, &starts, &mut lens, &mut aside);

        assert_eq!(
            aside,
            [
                (5, point(2)),
                (0, point(0)),
                (0, point(0)),
                (0, point(3)),
                (0, negative(3)),
                (2, negative(7)),
                (2, point(7)),
                (5, point(9)),
                (5, point(9)),
            ]
        );
        let left: Vec<&[(Fp, Fp)]> = starts
            .iter()
            .zip(&lens)
            .map(|(&start, &len)| &points[start..start + len])
            .collect();
        let expected: [&[(Fp, Fp)]; 6] = [
            &[point(1), point(2), point(4)],
            &[point(5), point(6)],
            &[],
            &[],
            &[point(8), point(9), point(9)],
            &[point(1), point(8)],
        ];
        assert_eq!(left, expected);
    }

    /// With the lanes the halving sets aside what it sets aside one pair at a
    /// time, and leaves what it leaves, coordinate for coordinate, when
    /// points share an `x` at one level and at another.
    #[test]
    fn the_lanes_set_aside_what_one_pair_at_a_time_sets_aside() {
        let multiples = multiples::<G1Projective>(400);
        let mut points: Vec<(Fp, Fp)> = multiples
            .iter()
            .map(|point| point.coordinates().expect("no multiple is at infinity"))
            .collect();
        // At the first level: a point and itself, and a point and its
        // negative, in the first batch of eight pairs, in the last, which
        // is not full, and in between.
        for (pair, negate) in [
            (0, false),
            (3, true),
            (57, false),
            (100, true),
            (199, false),
        ] {
            let (x, y) = points[2 * pair];
            points[2 * pair + 1] = (x, if negate { -y } else { y });
        }
        // At the second: multiples 21, 22, 23 and 24 of the generator are
        // two pairs with the same sum.
        points.swap(21, 23);
        // Each shape with the points it sets aside. In the second, the
        // buckets begin where two of the five are not a pair, and those stay.
        let shapes: [(&[usize], usize); 3] = [
            (&[400], 12),
            (&[100, 1, 0, 199, 60, 40], 8),
            (&[4; 100], 12),
        ];
        for (lens, points_aside) in shapes {
            let starts = starts_of(lens);
            for min_pairs in [1, 20] {
                testing::levels();
                let by_lanes = halved(Way::Model, &points, &starts, lens, min_pairs);
                let (added, declined) = testing::levels();
                // Once at each of the two levels.
                assert_eq!(declined, 2);
                assert!(added >= 2, "the lanes added {added} levels");
                assert_eq!(by_lanes.1.len(), points_aside);
                assert_eq!(
                    by_lanes,
                    halved(Way::OnePairAtATime, &points, &starts, lens, min_pairs)
                );
                assert_eq!(
                    by_lanes,
                    halved(Way::ThisCpu, &points, &starts, lens, min_pairs)
                );
            }
        }
    }

    /// Every way gives the same sums in the same coordinates when bases
    /// double and cancel in their buckets, so no sum depends on the CPU that
    /// made it.
    #[test]
    fn every_way_holds_the_sums_alike() {
        let mut bases = multiples::<G1Projective>(900);
        let held: Vec<G1Projective> = (0..6)
            .map(|bucket| match bucket % 3 {
                0 => G1Projective::identity(),
                1 => G1Projective::generator() * crate::Scalar::from(77 + bucket as u64),
                _ => G1Projective::generator().double(),
            })
            .collect();
        let mut digits = digits(bases.len(), held.len(), 21);
        // A base twice over with one digit, which doubles it, and a base
        // twice over with digits of either sign, which cancels it. The two
        // are next to each other in their bucket, and a pair in half of the
        // cases.
        for index in (0..bases.len() - 1).step_by(7) {
            bases[index + 1] = bases[index];
            digits[index + 1] = if index % 2 == 0 {
                digits[index]
            } else {
                -digits[index]
            };
        }
        let mut expected = held.clone();
        one_at_a_time(&mut expected, &bases, &digits);

        for chunk in [usize::MAX, 256, 100] {
            for min_pairs in [1, 40] {
                let mut all = Vec::new();
                testing::in_every_way(|| {
                    testing::levels();
                    let mut sums = held.clone();
                    assert!(add_in_affine(&mut sums, &bases, &digits, chunk, min_pairs).is_some());
                    if testing::way() == Way::Model {
                        let (added, declined) = testing::levels();
                        assert!(declined > 0, "no pair shared an `x`");
                        assert!(added >= declined, "{added} added, {declined} declined");
                    }
                    assert_eq!(sums, expected);
                    all.push(
                        sums.iter()
                            .map(|sum| (sum.x, sum.y, sum.z))
                            .collect::<Vec<_>>(),
                    );
                });
                assert_eq!(all.len(), 3);
                assert!(all.iter().all(|sums| *sums == all[0]));
            }
        }
    }

    #[test]
    #[should_panic]
    fn more_bases_than_digits() {
        let bases = multiples::<G1Projective>(40);
        let mut sums = vec![G1Projective::identity(); 4];
        add_to_buckets_vartime(&mut sums, &bases, &[1; 39]);
    }

    #[test]
    #[should_panic]
    fn a_digit_past_the_buckets_among_few_bases() {
        let bases = multiples::<G1Projective>(3);
        let mut sums = vec![G1Projective::identity(); 4];
        add_to_buckets_vartime(&mut sums, &bases, &[1, -5, 2]);
    }

    #[test]
    #[should_panic]
    fn a_digit_past_the_buckets_among_many_bases() {
        let bases = multiples::<G1Projective>(300);
        let mut digits = vec![1; 300];
        digits[17] = 5;
        let mut sums = vec![G1Projective::identity(); 4];
        add_to_buckets_vartime(&mut sums, &bases, &digits);
    }

    #[test]
    #[should_panic]
    fn a_digit_past_the_buckets_for_a_base_at_infinity() {
        let mut bases = multiples::<G1Projective>(300);
        bases[17] = G1Affine::identity();
        let mut digits = vec![1; 300];
        digits[17] = -5;
        let mut sums = vec![G1Projective::identity(); 4];
        add_to_buckets_vartime(&mut sums, &bases, &digits);
    }
}
