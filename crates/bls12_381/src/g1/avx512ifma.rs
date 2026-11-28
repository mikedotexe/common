//! Eight G1 additions at a time on the AVX-512 IFMA kernel: an experiment.
//!
//! The formulas are the complete ones of Renes, Costello and Batina that
//! [`G1Projective::add`] and [`G1Projective::add_mixed`] use, with the field
//! arithmetic done by [`Vector`] for eight unrelated points, one per lane.
//!
//! # Representation
//!
//! A projective coordinate is a normalized integer below `2^384`: any
//! representative of its residue, not only the one below `p`. The three
//! coordinates of a point may also share an unknown factor, as projective
//! coordinates do. Both formulas are homogeneous, so a factor on an input
//! comes out as a factor on the result. That is why a [`G1Projective`] is
//! loaded as the integers `Fp` stores, unconverted, although the multiplier
//! here divides by `2^416` where `Fp` divides by `2^384`.
//!
//! An affine point has no factor to absorb that difference, so its
//! coordinates are converted to `x * 2^416`. A product with one of them then
//! keeps the factor of the other operand.
//!
//! # Bounds
//!
//! Sums and differences are not reduced modulo `p`, only carried back into 52
//! bits a limb before they are multiplied. For coordinates below `2^384`,
//! which is less than `10p`:
//!
//! - every product is below `p + p / 2^20`;
//! - the largest value multiplied is below `131p`, well under the `2^398` the
//!   multiplier accepts;
//! - the results are below `3p`, so they are coordinates again;
//! - each subtraction adds a multiple of `p` that exceeds what it subtracts:
//!   `2p` for a product, `3p` for the sum of two, `13p` for twelve times a
//!   product, and `120p` for twelve times a coordinate.
//!
//! These follow from carrying an upper bound, in place of a value, through
//! each line of the formulas. The kernel's debug assertions check the limb
//! conditions on the values that occur.

use super::{G1Affine, G1Projective};
use crate::fp::Fp;
use crate::x86_64_ifma::{LANES, Limbs, TO_LANES, Vector, bias};

#[cfg(feature = "alloc")]
use crate::Scalar;
#[cfg(feature = "alloc")]
use crate::x86_64_ifma::{prefetch, store_row};
#[cfg(feature = "alloc")]
use alloc::{vec, vec::Vec};
#[cfg(feature = "alloc")]
use ff::PrimeField;

const BIAS_2P: Limbs = bias(2);
const BIAS_3P: Limbs = bias(3);
const BIAS_13P: Limbs = bias(13);
const BIAS_120P: Limbs = bias(120);

/// Eight affine points, none of them the point at infinity: `x * 2^416`,
/// `y * 2^416`, and their sum, which the mixed addition multiplies by.
#[derive(Clone, Copy)]
struct Affine8 {
    x: Vector,
    y: Vector,
    xy: Vector,
}

impl Affine8 {
    /// Converts eight points. A point at infinity becomes a meaningless
    /// lane: the caller must discard what is computed from it.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn load(points: &[G1Affine; LANES]) -> Self {
        let to_lanes = Vector::splat(&TO_LANES);
        let x = Vector::load(core::array::from_fn(|lane| &points[lane].x.0)).mul(&to_lanes);
        let y = Vector::load(core::array::from_fn(|lane| &points[lane].y.0)).mul(&to_lanes);
        Self {
            x,
            y,
            xy: x.add(&y).normalize(),
        }
    }
}

/// Eight projective points.
#[derive(Clone, Copy)]
struct Projective8 {
    x: Vector,
    y: Vector,
    z: Vector,
}

impl Projective8 {
    /// The point at infinity in every lane.
    #[cfg(feature = "alloc")]
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn identity() -> Self {
        Self {
            x: Vector::splat(&IDENTITY.0[0]),
            y: Vector::splat(&IDENTITY.0[1]),
            z: Vector::splat(&IDENTITY.0[2]),
        }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn load(points: &[G1Projective; LANES]) -> Self {
        Self {
            x: Vector::load(core::array::from_fn(|lane| &points[lane].x.0)),
            y: Vector::load(core::array::from_fn(|lane| &points[lane].y.0)),
            z: Vector::load(core::array::from_fn(|lane| &points[lane].z.0)),
        }
    }

    /// The eight points with every coordinate reduced below `p`, as `Fp`
    /// requires.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn store(&self) -> [G1Projective; LANES] {
        let x = self.x.canonical().store();
        let y = self.y.canonical().store();
        let z = self.z.canonical().store();
        core::array::from_fn(|lane| G1Projective {
            x: Fp(x[lane]),
            y: Fp(y[lane]),
            z: Fp(z[lane]),
        })
    }

    /// Lane `i` of `set` where bit `i` of `lanes` is set, and of `clear`
    /// elsewhere, in constant time.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn select(lanes: u8, set: &Self, clear: &Self) -> Self {
        Self {
            x: Vector::select(lanes, &set.x, &clear.x),
            y: Vector::select(lanes, &set.y, &clear.y),
            z: Vector::select(lanes, &set.z, &clear.z),
        }
    }

    /// The second half of both additions. `t0` and `t1` are the products of
    /// the x and of the y coordinates, `t2` is twelve times that of the z
    /// coordinates, and `y3` is twelve times the cross term in x and z. `t2`
    /// is at most what `t2_bias` exceeds.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn finish(
        t0: &Vector,
        t1: &Vector,
        t2: &Vector,
        t3: &Vector,
        t4: &Vector,
        y3: &Vector,
        t2_bias: &Limbs,
    ) -> Self {
        let t0 = t0.triple().normalize();
        let z3 = t1.add(t2).normalize();
        let t1 = t1.sub(t2, t2_bias).normalize();
        let x3 = t3.mul(&t1).sub(&t4.mul(y3), &BIAS_2P).normalize();
        let y3 = t1.mul(&z3).add(&y3.mul(&t0)).normalize();
        let z3 = z3.mul(t4).add(&t0.mul(t3)).normalize();
        Self {
            x: x3,
            y: y3,
            z: z3,
        }
    }

    /// Adds an affine point to each lane: algorithm 8 of
    /// <https://eprint.iacr.org/2015/1060.pdf>, as [`G1Projective::add_mixed`].
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn add_mixed(&self, rhs: &Affine8) -> Self {
        let t0 = self.x.mul(&rhs.x);
        let t1 = self.y.mul(&rhs.y);
        let t3 = rhs.xy.mul(&self.x.add(&self.y).normalize());
        let t3 = t3.sub(&t0.add(&t1), &BIAS_3P).normalize();
        let t4 = rhs.y.mul(&self.z).add(&self.y).normalize();
        let y3 = rhs.x.mul(&self.z).add(&self.x).times12().normalize();
        let t2 = self.z.times12().normalize();
        Self::finish(&t0, &t1, &t2, &t3, &t4, &y3, &BIAS_120P)
    }

    /// Adds a projective point to each lane: algorithm 7 of
    /// <https://eprint.iacr.org/2015/1060.pdf>, as [`G1Projective::add`].
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn add(&self, rhs: &Self) -> Self {
        let t0 = self.x.mul(&rhs.x);
        let t1 = self.y.mul(&rhs.y);
        let t2 = self.z.mul(&rhs.z);
        let t3 = self
            .x
            .add(&self.y)
            .normalize()
            .mul(&rhs.x.add(&rhs.y).normalize());
        let t3 = t3.sub(&t0.add(&t1), &BIAS_3P).normalize();
        let t4 = self
            .y
            .add(&self.z)
            .normalize()
            .mul(&rhs.y.add(&rhs.z).normalize());
        let t4 = t4.sub(&t1.add(&t2), &BIAS_3P).normalize();
        let y3 = self
            .x
            .add(&self.z)
            .normalize()
            .mul(&rhs.x.add(&rhs.z).normalize());
        let y3 = y3.sub(&t0.add(&t2), &BIAS_3P).times12().normalize();
        let t2 = t2.times12().normalize();
        Self::finish(&t0, &t1, &t2, &t3, &t4, &y3, &BIAS_13P)
    }
}

/// Three integers in limbs, each on its own cache line: a bucket's `x`, `y`
/// and `z`, or a converted base's `x`, `y` and `x + y`.
#[cfg(feature = "alloc")]
#[derive(Clone, Copy)]
#[repr(C, align(64))]
struct Entry([Limbs; 3]);

/// The point at infinity: any `(0 : y : 0)` with `y` not zero.
#[cfg(feature = "alloc")]
const IDENTITY: Entry = Entry([[0; 8], [1, 0, 0, 0, 0, 0, 0, 0], [0; 8]]);

#[cfg(feature = "alloc")]
impl Projective8 {
    /// Reads one bucket into each lane.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn gather(buckets: &[Entry], index: &[usize; LANES]) -> Self {
        Self {
            x: Vector::from_limbs(core::array::from_fn(|lane| &buckets[index[lane]].0[0])),
            y: Vector::from_limbs(core::array::from_fn(|lane| &buckets[index[lane]].0[1])),
            z: Vector::from_limbs(core::array::from_fn(|lane| &buckets[index[lane]].0[2])),
        }
    }

    /// Writes each lane to one bucket.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    fn scatter(&self, buckets: &mut [Entry], index: &[usize; LANES]) {
        let rows = [self.x.rows(), self.y.rows(), self.z.rows()];
        for (lane, bucket) in index.iter().enumerate() {
            let entry = &mut buckets[*bucket];
            for (limbs, rows) in entry.0.iter_mut().zip(rows.iter()) {
                store_row(limbs, rows[lane]);
            }
        }
    }
}

/// A scalar as a little-endian integer in 64-bit words.
#[cfg(feature = "alloc")]
fn scalar_words(scalar: &Scalar) -> [u64; 4] {
    let bytes = scalar.to_bytes();
    core::array::from_fn(|i| u64::from_le_bytes(core::array::from_fn(|j| bytes[8 * i + j])))
}

/// Bits `window * bits` to `window * bits + bits - 1` of a 256-bit integer.
/// Bits past the end are zero.
#[cfg(feature = "alloc")]
fn digit(words: &[u64; 4], window: usize, bits: usize) -> usize {
    let bit = window * bits;
    let (word, shift) = (bit / 64, bit % 64);
    if word >= words.len() {
        return 0;
    }
    let mut value = words[word] >> shift;
    if shift + bits > 64 && word + 1 < words.len() {
        value |= words[word + 1] << (64 - shift);
    }
    (value as usize) & ((1 << bits) - 1)
}

/// The largest window [`G1Projective::multiexp_avx512ifma`] accepts. Its
/// buckets take `8 * 192 * 2^bits` bytes: about 100 MB here.
#[cfg(feature = "alloc")]
const MAX_WINDOW_BITS: usize = 16;

impl G1Projective {
    /// Replaces each `acc[i]` with `acc[i] + count * rhs[i]`, computed as
    /// `count` successive [`Self::add_mixed`] done for all eight at once in
    /// AVX-512 IFMA.
    ///
    /// The results are the same points as the scalar additions give, in
    /// other coordinates. Like [`Self::add_mixed`] this runs in time that
    /// depends only on `count`.
    ///
    /// Nothing calls this: it is public, and hidden, so that benchmarks can
    /// measure it against [`Self::add_mixed`], and it is not a stable
    /// interface. The CPU must support AVX-512F and AVX-512 IFMA, which a
    /// caller that does not enable them itself asserts with `unsafe`.
    #[doc(hidden)]
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub fn repeated_add_mixed_avx512ifma(acc: &mut [Self; 8], rhs: &[G1Affine; 8], count: usize) {
        let mut at_infinity = 0u8;
        for (lane, point) in rhs.iter().enumerate() {
            at_infinity |= point.infinity.unwrap_u8() << lane;
        }
        let rhs = Affine8::load(rhs);
        let mut sum = Projective8::load(acc);
        for _ in 0..count {
            // Adding the point at infinity changes nothing.
            sum = Projective8::select(at_infinity, &sum, &sum.add_mixed(&rhs));
        }
        *acc = sum.store();
    }

    /// Replaces each `acc[i]` with `acc[i] + count * rhs[i]`, computed as
    /// `count` successive [`Self::add`] done for all eight at once in AVX-512
    /// IFMA.
    ///
    /// See [`Self::repeated_add_mixed_avx512ifma`] for what this is for and
    /// what it requires.
    #[doc(hidden)]
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub fn repeated_add_avx512ifma(acc: &mut [Self; 8], rhs: &[Self; 8], count: usize) {
        let rhs = Projective8::load(rhs);
        let mut sum = Projective8::load(acc);
        for _ in 0..count {
            sum = sum.add(&rhs);
        }
        *acc = sum.store();
    }

    /// Returns the sum of `scalars[i] * bases[i]` by the bucket method, with
    /// the point additions done eight at a time in AVX-512 IFMA. It runs on
    /// the calling thread, in time that depends on the scalars.
    ///
    /// The scalars are cut into windows of `window_bits` bits. A window has
    /// one bucket for each value of its digit: every base is added to the
    /// bucket its scalar's digit names, and the buckets are then combined
    /// into the window's sum. The buckets of one window have nothing to do
    /// with those of another, so eight windows advance together, one per
    /// lane: a step adds one base to eight buckets. Bucket 0 of a window
    /// takes the bases whose digit is zero and is never read.
    ///
    /// `phase_done` is called with 0 after the bases are converted, with 1
    /// and with 2 after each group of eight windows has filled and has
    /// combined its buckets, and with 3 after the windows are put together.
    ///
    /// This is a prototype for measuring what the eight-lane additions are
    /// worth to a multi-scalar multiplication, public and hidden for the
    /// benchmarks and not a stable interface. It panics if the two slices
    /// differ in length or `window_bits` is not between 1 and 16. The CPU
    /// must support AVX-512F and AVX-512 IFMA, which a caller that does not
    /// enable them itself asserts with `unsafe`.
    #[cfg(feature = "alloc")]
    #[doc(hidden)]
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub fn multiexp_avx512ifma(
        bases: &[G1Affine],
        scalars: &[Scalar],
        window_bits: usize,
        phase_done: &mut dyn FnMut(usize),
    ) -> Self {
        assert_eq!(bases.len(), scalars.len());
        assert!((1..=MAX_WINDOW_BITS).contains(&window_bits));
        let windows = (Scalar::NUM_BITS as usize).div_ceil(window_bits);

        // The bases in limbs, and the scalars as integers. A base at infinity
        // adds nothing, which a scalar of zero says as well.
        let mut points = vec![IDENTITY; bases.len()];
        for (chunk, entries) in bases.chunks(LANES).zip(points.chunks_mut(LANES)) {
            let mut padded = [G1Affine::generator(); LANES];
            padded[..chunk.len()].copy_from_slice(chunk);
            let affine = Affine8::load(&padded);
            let rows = [affine.x.rows(), affine.y.rows(), affine.xy.rows()];
            for (lane, entry) in entries.iter_mut().enumerate() {
                for (limbs, rows) in entry.0.iter_mut().zip(rows.iter()) {
                    store_row(limbs, rows[lane]);
                }
            }
        }
        let words: Vec<[u64; 4]> = bases
            .iter()
            .zip(scalars.iter())
            .map(|(base, scalar)| {
                if bool::from(base.is_identity()) {
                    [0; 4]
                } else {
                    scalar_words(scalar)
                }
            })
            .collect();
        phase_done(0);

        // Lane `i` owns buckets `i << window_bits` and up, one per digit.
        let mut buckets = vec![IDENTITY; LANES << window_bits];
        let unused: [usize; LANES] = core::array::from_fn(|lane| lane << window_bits);
        let mut sums = Vec::with_capacity(windows);
        for group in (0..windows).step_by(LANES) {
            buckets.fill(IDENTITY);
            // A lane past the last window has a digit of zero for every base.
            let index = |words: &[u64; 4]| -> [usize; LANES] {
                core::array::from_fn(|lane| {
                    (lane << window_bits) | digit(words, group + lane, window_bits)
                })
            };

            let mut next = words.first().map_or(unused, &index);
            for (i, point) in points.iter().enumerate() {
                let current = next;
                if let Some(words) = words.get(i + 1) {
                    // The next step's buckets are rarely in cache: there are
                    // too many, and the digits visit them in no order.
                    next = index(words);
                    for bucket in next {
                        for limbs in &buckets[bucket].0 {
                            prefetch(limbs);
                        }
                    }
                }
                if current == unused {
                    continue;
                }
                let base = Affine8 {
                    x: Vector::splat(&point.0[0]),
                    y: Vector::splat(&point.0[1]),
                    xy: Vector::splat(&point.0[2]),
                };
                Projective8::gather(&buckets, &current)
                    .add_mixed(&base)
                    .scatter(&mut buckets, &current);
            }
            phase_done(1);

            // The window's sum is the sum over its buckets of the digit
            // times the bucket: add the buckets from the highest digit down
            // into `running`, and `running` into `acc` after each.
            let mut running = Projective8::identity();
            let mut acc = Projective8::identity();
            for digit in (1..1usize << window_bits).rev() {
                let index: [usize; LANES] =
                    core::array::from_fn(|lane| (lane << window_bits) | digit);
                running = running.add(&Projective8::gather(&buckets, &index));
                acc = acc.add(&running);
            }
            sums.extend(acc.store().into_iter().take(windows - group));
            phase_done(2);
        }

        let mut total = Self::identity();
        for sum in sums.iter().rev() {
            for _ in 0..window_bits {
                total = total.double();
            }
            total = total.add(sum);
        }
        phase_done(3);
        total
    }
}

#[cfg(test)]
#[allow(unsafe_code)]
mod tests {
    #[cfg(feature = "alloc")]
    use ff::Field;
    use rand_core::SeedableRng;
    use rand_xorshift::XorShiftRng;

    #[cfg(feature = "alloc")]
    use super::{digit, scalar_words};
    #[cfg(feature = "alloc")]
    use crate::Scalar;
    use crate::fp::{Fp, MODULUS};
    use crate::{G1Affine, G1Projective};

    fn available() -> bool {
        let available =
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512ifma");
        if !available {
            std::eprintln!("skipped: this CPU lacks AVX-512 IFMA");
        }
        available
    }

    /// Distinct points, each rescaled to an unrelated z-coordinate.
    struct Points {
        rng: XorShiftRng,
        next: G1Projective,
    }

    impl Points {
        fn new(seed: u8) -> Self {
            Self {
                rng: XorShiftRng::from_seed([seed; 16]),
                next: G1Projective::generator(),
            }
        }

        fn rescale(&mut self, point: &G1Projective) -> G1Projective {
            let scale = Fp::try_from_rng(&mut self.rng).unwrap();
            assert!(!bool::from(scale.is_zero()));
            G1Projective {
                x: point.x * scale,
                y: point.y * scale,
                z: point.z * scale,
            }
        }

        fn projective(&mut self) -> G1Projective {
            self.next = self.next.double() + G1Projective::generator();
            let next = self.next;
            self.rescale(&next)
        }

        fn affine(&mut self) -> G1Affine {
            G1Affine::from(self.projective())
        }
    }

    /// Whether a point's coordinates are all below the modulus, which `Fp`
    /// assumes of the integers it holds.
    fn is_canonical(point: &G1Projective) -> bool {
        [&point.x, &point.y, &point.z]
            .into_iter()
            .all(|coordinate| {
                // Subtracting the modulus borrows out of the top limb.
                let mut borrow = 0u64;
                for (limb, modulus) in coordinate.0.iter().zip(MODULUS.iter()) {
                    let (difference, first) = limb.overflowing_sub(*modulus);
                    let (_, second) = difference.overflowing_sub(borrow);
                    borrow = u64::from(first | second);
                }
                borrow == 1
            })
    }

    #[test]
    fn add_mixed_matches_the_scalar_addition() {
        if !available() {
            return;
        }
        let mut points = Points::new(0x2a);
        for round in 0..24 {
            let mut acc: [G1Projective; 8] = core::array::from_fn(|_| points.projective());
            let mut rhs: [G1Affine; 8] = core::array::from_fn(|_| points.affine());
            // Every case the complete formula covers, in a lane that moves.
            let lane = |case: usize| (round + case) % 8;
            acc[lane(0)] = G1Projective::identity();
            acc[lane(1)] = points.rescale(&G1Projective::from(rhs[lane(1)]));
            acc[lane(2)] = points.rescale(&-G1Projective::from(rhs[lane(2)]));
            rhs[lane(3)] = G1Affine::identity();
            acc[lane(4)] = G1Projective::identity();
            rhs[lane(4)] = G1Affine::identity();

            for count in [1, 2, 3, 8] {
                let mut expected = acc;
                for (point, rhs) in expected.iter_mut().zip(rhs.iter()) {
                    for _ in 0..count {
                        *point = point.add_mixed(rhs);
                    }
                }
                let mut actual = acc;
                // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
                unsafe { G1Projective::repeated_add_mixed_avx512ifma(&mut actual, &rhs, count) };
                for (actual, expected) in actual.iter().zip(expected.iter()) {
                    assert!(is_canonical(actual));
                    assert_eq!(G1Affine::from(actual), G1Affine::from(expected));
                }
            }

            // One addition of each case, checked for what it must give.
            let mut actual = acc;
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            unsafe { G1Projective::repeated_add_mixed_avx512ifma(&mut actual, &rhs, 1) };
            assert_eq!(G1Affine::from(actual[lane(0)]), rhs[lane(0)]);
            assert_eq!(actual[lane(1)], G1Projective::from(rhs[lane(1)]).double());
            assert!(bool::from(actual[lane(2)].is_identity()));
            assert_eq!(actual[lane(3)], acc[lane(3)]);
            assert!(bool::from(actual[lane(4)].is_identity()));
        }
    }

    #[test]
    fn add_matches_the_scalar_addition() {
        if !available() {
            return;
        }
        let mut points = Points::new(0x3b);
        for round in 0..24 {
            let mut acc: [G1Projective; 8] = core::array::from_fn(|_| points.projective());
            let mut rhs: [G1Projective; 8] = core::array::from_fn(|_| points.projective());
            let lane = |case: usize| (round + case) % 8;
            acc[lane(0)] = G1Projective::identity();
            rhs[lane(1)] = G1Projective::identity();
            acc[lane(2)] = G1Projective::identity();
            rhs[lane(2)] = G1Projective::identity();
            // The same point in other coordinates, and its negation.
            acc[lane(3)] = points.rescale(&rhs[lane(3)]);
            acc[lane(4)] = points.rescale(&-rhs[lane(4)]);

            for count in [1, 2, 3, 8] {
                let mut expected = acc;
                for (point, rhs) in expected.iter_mut().zip(rhs.iter()) {
                    for _ in 0..count {
                        *point = point.add(rhs);
                    }
                }
                let mut actual = acc;
                // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
                unsafe { G1Projective::repeated_add_avx512ifma(&mut actual, &rhs, count) };
                for (actual, expected) in actual.iter().zip(expected.iter()) {
                    assert!(is_canonical(actual));
                    assert_eq!(G1Affine::from(actual), G1Affine::from(expected));
                }
            }

            let mut actual = acc;
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            unsafe { G1Projective::repeated_add_avx512ifma(&mut actual, &rhs, 1) };
            assert_eq!(actual[lane(0)], rhs[lane(0)]);
            assert_eq!(actual[lane(1)], acc[lane(1)]);
            assert!(bool::from(actual[lane(2)].is_identity()));
            assert_eq!(actual[lane(3)], rhs[lane(3)].double());
            assert!(bool::from(actual[lane(4)].is_identity()));
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn digits_reassemble_the_scalar() {
        let mut rng = XorShiftRng::from_seed([0x4c; 16]);
        let mut scalars = std::vec![Scalar::zero(), Scalar::one(), -Scalar::one()];
        for _ in 0..32 {
            scalars.push(Scalar::try_random(&mut rng).unwrap());
        }
        for scalar in &scalars {
            let words = scalar_words(scalar);
            assert_eq!(Scalar::from_raw(words), *scalar);
            for bits in 1..=16 {
                // Horner's rule over the digits, most significant first, in
                // the scalar field: the windows cover all 255 bits.
                let windows = 255usize.div_ceil(bits);
                let radix = Scalar::from(1u64 << bits);
                let mut value = Scalar::zero();
                for window in (0..windows).rev() {
                    let digit = digit(&words, window, bits);
                    assert!(digit < 1 << bits);
                    value = value * radix + Scalar::from(digit as u64);
                }
                assert_eq!(value, *scalar);
                assert_eq!(digit(&words, windows + 7, bits), 0);
            }
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn multiexp_matches_the_sum_of_multiples() {
        if !available() {
            return;
        }
        let mut rng = XorShiftRng::from_seed([0x5d; 16]);
        let mut points = Points::new(0x6e);
        // Sizes on both sides of a multiple of eight, and windows that divide
        // the scalar into a multiple of eight (4) and that do not.
        for (n, window_bits) in [(0, 4), (1, 3), (9, 1), (20, 3), (16, 4), (33, 5), (40, 7)] {
            let mut bases: std::vec::Vec<G1Affine> = (0..n).map(|_| points.affine()).collect();
            let mut scalars: std::vec::Vec<Scalar> = (0..n)
                .map(|_| Scalar::try_random(&mut rng).unwrap())
                .collect();
            if n >= 9 {
                bases[1] = G1Affine::identity();
                scalars[2] = Scalar::zero();
                scalars[3] = Scalar::one();
                scalars[4] = -Scalar::one();
                // The same base twice, with scalars that cancel.
                bases[6] = bases[5];
                scalars[6] = -scalars[5];
                // A digit of zero in every window but one.
                scalars[7] = Scalar::from(1u64 << 40);
                bases[8] = G1Affine::identity();
                scalars[8] = Scalar::zero();
            }

            let mut expected = G1Projective::identity();
            for (base, scalar) in bases.iter().zip(scalars.iter()) {
                expected += base * scalar;
            }
            let mut phases = std::vec::Vec::new();
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let actual = unsafe {
                G1Projective::multiexp_avx512ifma(&bases, &scalars, window_bits, &mut |phase| {
                    phases.push(phase)
                })
            };
            assert!(is_canonical(&actual));
            assert_eq!(G1Affine::from(actual), G1Affine::from(expected));

            let groups = 255usize.div_ceil(window_bits).div_ceil(8);
            let mut order = std::vec![0];
            for _ in 0..groups {
                order.extend([1, 2]);
            }
            order.push(3);
            assert_eq!(phases, order);
        }
    }
}
