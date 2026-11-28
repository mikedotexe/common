//! Eight-lane AVX-512 IFMA arithmetic for the base field, in radix 2^52.
//!
//! One [`Vector`] holds eight integers modulo `p`, one per 64-bit lane, and
//! multiplies all eight with `vpmadd52luq` and `vpmadd52huq`. It serves batch
//! normalization of G1 points, whose multiplications are independent across
//! points apart from the one shared inversion.
//!
//! # Availability
//!
//! Every function below enables AVX-512F and AVX-512 IFMA for itself, so the
//! module compiles for any x86-64 target. Running it on a CPU without both
//! extensions is undefined behavior. Each call from outside the module says
//! how it knows the CPU has them.
//!
//! # Arithmetic
//!
//! A lane holds an integer below `2^384` in eight limbs of 52 bits, every limb
//! below `2^52`. [`Vector::mul`] is Montgomery multiplication with
//! `R' = 2^416`: it returns `a * b / R'` modulo `p`.
//!
//! - The result is `(a * b + m * p) / R'` for some `m < R'`. For inputs below
//!   `2^384` that is below `2^352 + p`, which is below both `2p` and `2^384`.
//!   Products therefore feed further multiplications with no conditional
//!   subtraction, and [`Vector::reduce`] makes one canonical with a single
//!   subtraction.
//! - A 64-bit column receives at most fifteen halves of partial products from
//!   each of `a * b` and `m * p`, all below `2^52`, and one carry below `2^6`.
//!   It stays below `2^57`.
//!
//! [`Fp`](crate::fp::Fp) stores a field element `x` as the integer
//! `x * R mod p` with `R = 2^384`. Multiplying two such integers here leaves a
//! factor of `R / R' = 2^-32` relative to the scalar product. The batch
//! normalization in `g1` never converts between the two forms: its chains of
//! products collect equal and opposite powers of `2^32`.

#![allow(unsafe_code)]

use core::arch::x86_64::*;

use crate::fp::{INV, MODULUS};

/// Field elements per vector.
pub(crate) const LANES: usize = 8;
/// Radix-2^52 limbs per field element.
const LIMBS: usize = 8;
/// Bits per limb.
const BITS: usize = 52;
const MASK: u64 = (1 << BITS) - 1;

/// A 384-bit integer in little-endian 64-bit limbs, the layout of `Fp`.
pub(crate) type Words = [u64; 6];

/// Converts a little-endian 384-bit integer to radix 2^52.
const fn to_radix52(x: &Words) -> [u64; LIMBS] {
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

/// The modulus in radix 2^52.
const P: [u64; LIMBS] = to_radix52(&MODULUS);

/// `-p^-1 mod 2^52`: the low bits of the scalar kernels' `-p^-1 mod 2^64`.
const NEG_INV: u64 = INV & MASK;

/// `p - 2`, the exponent that inverts.
const P_MINUS_2: Words = {
    let mut exponent = MODULUS;
    exponent[0] -= 2;
    exponent
};

/// The index of the top set bit of `p - 2`.
const TOP_BIT: usize = 380;
const _: () = assert!(P_MINUS_2[TOP_BIT / 64] >> (TOP_BIT % 64) == 1);

/// Eight integers below `2^384`, limb-major: register `i` holds limb `i` of
/// all eight.
#[derive(Clone, Copy)]
pub(crate) struct Vector([__m512i; LIMBS]);

impl Vector {
    /// Reads eight integers from the layout of `Fp`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn load(values: [&Words; LANES]) -> Self {
        // Transpose to one register per 64-bit limb.
        let mut words = [[0u64; LANES]; 6];
        for (lane, value) in values.iter().enumerate() {
            for (word, limb) in words.iter_mut().zip(value.iter()) {
                word[lane] = *limb;
            }
        }
        let mut s = [_mm512_setzero_si512(); 6];
        for (register, word) in s.iter_mut().zip(words.iter()) {
            // SAFETY: reads exactly the 64 bytes of one `[u64; 8]`.
            *register = unsafe { _mm512_loadu_si512(word.as_ptr().cast()) };
        }

        // Limb `i` is bits `52 * i` to `52 * i + 51`.
        let mask = _mm512_set1_epi64(MASK as i64);
        let join = |low: __m512i, high: __m512i| _mm512_and_si512(_mm512_or_si512(low, high), mask);
        Self([
            _mm512_and_si512(s[0], mask),
            join(_mm512_srli_epi64::<52>(s[0]), _mm512_slli_epi64::<12>(s[1])),
            join(_mm512_srli_epi64::<40>(s[1]), _mm512_slli_epi64::<24>(s[2])),
            join(_mm512_srli_epi64::<28>(s[2]), _mm512_slli_epi64::<36>(s[3])),
            join(_mm512_srli_epi64::<16>(s[3]), _mm512_slli_epi64::<48>(s[4])),
            _mm512_and_si512(_mm512_srli_epi64::<4>(s[4]), mask),
            join(_mm512_srli_epi64::<56>(s[4]), _mm512_slli_epi64::<8>(s[5])),
            _mm512_srli_epi64::<44>(s[5]),
        ])
    }

    /// Writes the eight integers in the layout of `Fp`, as they are: a lane
    /// is canonical only if it was reduced.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn store(&self) -> [Words; LANES] {
        let l = &self.0;
        let s = [
            _mm512_or_si512(l[0], _mm512_slli_epi64::<52>(l[1])),
            _mm512_or_si512(_mm512_srli_epi64::<12>(l[1]), _mm512_slli_epi64::<40>(l[2])),
            _mm512_or_si512(_mm512_srli_epi64::<24>(l[2]), _mm512_slli_epi64::<28>(l[3])),
            _mm512_or_si512(_mm512_srli_epi64::<36>(l[3]), _mm512_slli_epi64::<16>(l[4])),
            _mm512_or_si512(
                _mm512_or_si512(_mm512_srli_epi64::<48>(l[4]), _mm512_slli_epi64::<4>(l[5])),
                _mm512_slli_epi64::<56>(l[6]),
            ),
            _mm512_or_si512(_mm512_srli_epi64::<8>(l[6]), _mm512_slli_epi64::<44>(l[7])),
        ];
        let mut words = [[0u64; LANES]; 6];
        for (word, register) in words.iter_mut().zip(s.iter()) {
            // SAFETY: writes exactly the 64 bytes of one `[u64; 8]`.
            unsafe { _mm512_storeu_si512(word.as_mut_ptr().cast(), *register) };
        }

        let mut out = [[0u64; 6]; LANES];
        for (lane, value) in out.iter_mut().enumerate() {
            for (limb, word) in value.iter_mut().zip(words.iter()) {
                *limb = word[lane];
            }
        }
        out
    }

    /// Subtracts `p` from the lanes that are at least `p`, in constant time.
    /// A lane below `2p`, such as any product, becomes canonical.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn reduce(&self) -> Self {
        let zero = _mm512_setzero_si512();
        let mask = _mm512_set1_epi64(MASK as i64);

        // Limbs are below 2^52, so each difference is above -2^53 and its
        // sign bit is the borrow.
        let mut difference = [zero; LIMBS];
        let mut borrow = zero;
        for i in 0..LIMBS {
            let limb = _mm512_sub_epi64(self.0[i], _mm512_set1_epi64(P[i] as i64));
            let limb = _mm512_sub_epi64(limb, borrow);
            borrow = _mm512_srli_epi64::<63>(limb);
            difference[i] = _mm512_and_si512(limb, mask);
        }

        // A lane that borrowed out of its top limb was below `p`: keep it.
        let at_least_p = _mm512_cmpeq_epi64_mask(borrow, zero);
        let mut out = self.0;
        for (limb, difference) in out.iter_mut().zip(difference.iter()) {
            *limb = _mm512_mask_mov_epi64(*limb, at_least_p, *difference);
        }
        Self(out)
    }

    /// Replaces the lanes that are zero with the same lanes of `other`, in
    /// constant time.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn zero_to(&self, other: &Self) -> Self {
        let mut any = self.0[0];
        for limb in &self.0[1..] {
            any = _mm512_or_si512(any, *limb);
        }
        let is_zero = _mm512_cmpeq_epi64_mask(any, _mm512_setzero_si512());
        let mut out = self.0;
        for (limb, other) in out.iter_mut().zip(other.0.iter()) {
            *limb = _mm512_mask_mov_epi64(*limb, is_zero, *other);
        }
        Self(out)
    }

    /// Returns `self * rhs / 2^416` modulo `p`, below `2^352 + p`, for lanes
    /// below `2^384`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        let zero = _mm512_setzero_si512();
        let (a, b) = (&self.0, &rhs.0);
        let p = [
            _mm512_set1_epi64(P[0] as i64),
            _mm512_set1_epi64(P[1] as i64),
            _mm512_set1_epi64(P[2] as i64),
            _mm512_set1_epi64(P[3] as i64),
            _mm512_set1_epi64(P[4] as i64),
            _mm512_set1_epi64(P[5] as i64),
            _mm512_set1_epi64(P[6] as i64),
            _mm512_set1_epi64(P[7] as i64),
        ];
        let neg_inv = _mm512_set1_epi64(NEG_INV as i64);

        // Sixteen columns of weight 2^(52 * k), left unnormalized until the
        // end. Each row below is expanded with a literal index: written as a
        // loop over rows, the columns stay in memory.
        let mut t = [zero; 2 * LIMBS];

        // The product. Column `i + j` takes the low half of `a[i] * b[j]`
        // and column `i + j + 1` the high half.
        macro_rules! product_row {
            ($i:literal) => {{
                let mut j = 0;
                while j < LIMBS {
                    t[$i + j] = _mm512_madd52lo_epu64(t[$i + j], a[$i], b[j]);
                    t[$i + j + 1] = _mm512_madd52hi_epu64(t[$i + j + 1], a[$i], b[j]);
                    j += 1;
                }
            }};
        }
        product_row!(0);
        product_row!(1);
        product_row!(2);
        product_row!(3);
        product_row!(4);
        product_row!(5);
        product_row!(6);
        product_row!(7);

        // The reduction. Round `i` adds the multiple of `p` that clears the
        // low 52 bits of column `i`, then carries the rest of that column
        // into the next. `vpmadd52luq` reads only the low 52 bits of the
        // column, which is the residue the multiplier is chosen from.
        macro_rules! reduce_row {
            ($i:literal) => {{
                let m = _mm512_madd52lo_epu64(zero, t[$i], neg_inv);
                let mut j = 0;
                while j < LIMBS {
                    t[$i + j] = _mm512_madd52lo_epu64(t[$i + j], m, p[j]);
                    t[$i + j + 1] = _mm512_madd52hi_epu64(t[$i + j + 1], m, p[j]);
                    j += 1;
                }
                t[$i + 1] = _mm512_add_epi64(t[$i + 1], _mm512_srli_epi64::<52>(t[$i]));
            }};
        }
        reduce_row!(0);
        reduce_row!(1);
        reduce_row!(2);
        reduce_row!(3);
        reduce_row!(4);
        reduce_row!(5);
        reduce_row!(6);
        reduce_row!(7);

        // The upper eight columns are the result. It is below 2^382, so the
        // top limb takes the last carry without overflowing 52 bits.
        let mask = _mm512_set1_epi64(MASK as i64);
        let mut out = [zero; LIMBS];
        let mut carry = zero;
        for i in 0..LIMBS {
            let column = _mm512_add_epi64(t[LIMBS + i], carry);
            carry = _mm512_srli_epi64::<52>(column);
            out[i] = if i + 1 < LIMBS {
                _mm512_and_si512(column, mask)
            } else {
                column
            };
        }
        Self(out)
    }

    /// Raises every lane to the power `p - 2`.
    ///
    /// For a nonzero lane `a` this is `2^832 / a` modulo `p`: the lane is
    /// the Montgomery form `x * 2^416` of some `x`, and the result is that of
    /// `1 / x`. The sequence of operations depends only on `p`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    pub(crate) fn invert(&self) -> Self {
        let mut out = *self;
        let mut bit = TOP_BIT;
        while bit > 0 {
            bit -= 1;
            out = out.mul(&out);
            if (P_MINUS_2[bit / 64] >> (bit % 64)) & 1 == 1 {
                out = out.mul(self);
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use rand_core::SeedableRng;

    use super::{LANES, Vector, Words};
    use crate::fp::{Fp, MODULUS};

    fn available() -> bool {
        let available =
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512ifma");
        if !available {
            std::eprintln!("skipped: this CPU lacks AVX-512 IFMA");
        }
        available
    }

    /// Eight elements per vector: edge values, a single nonzero limb in a
    /// different position in each lane, then random ones.
    fn vectors() -> std::vec::Vec<[Fp; LANES]> {
        let mut rng = rand_xorshift::XorShiftRng::from_seed([0x52; 16]);
        let minus_one = -Fp::one();
        let mut edge = [Fp::zero(); LANES];
        edge[1] = Fp::one();
        edge[2] = minus_one;
        edge[3] = minus_one - Fp::one();
        edge[4] = Fp::from_raw_unchecked([u64::MAX, 0, 0, 0, 0, 0]);
        edge[5] = Fp::from_raw_unchecked([0, 0, 0, 0, 0, 1]);
        edge[6] = Fp::from_raw_unchecked([1 << 52, 1 << 40, 1 << 28, 1 << 16, 1 << 4, 0]);
        edge[7] = Fp::from_raw_unchecked([
            MODULUS[0] - 1,
            MODULUS[1],
            MODULUS[2],
            MODULUS[3],
            MODULUS[4],
            MODULUS[5],
        ]);

        // Lane `i` is `2^(52 * i)`: only limb `i` of its radix-2^52 form is set.
        let one_limb: [Fp; LANES] = core::array::from_fn(|lane| {
            let mut value = [0u64; 6];
            value[52 * lane / 64] = 1 << (52 * lane % 64);
            Fp::from_raw_unchecked(value)
        });

        let mut out = std::vec![edge, one_limb];
        for _ in 0..64 {
            out.push(core::array::from_fn(|_| {
                Fp::try_from_rng(&mut rng).unwrap()
            }));
        }
        out
    }

    fn words(values: &[Fp; LANES]) -> [&Words; LANES] {
        core::array::from_fn(|lane| &values[lane].0)
    }

    #[test]
    fn load_and_store_round_trip() {
        if !available() {
            return;
        }
        let mut cases = vectors();
        // Integers that are not field elements survive too.
        cases.push([Fp::from_raw_unchecked([u64::MAX; 6]); LANES]);
        cases.push(core::array::from_fn(|lane| {
            Fp::from_raw_unchecked(core::array::from_fn(|i| {
                0x0123_4567_89ab_cdef_u64.rotate_left((7 * lane + 11 * i) as u32)
            }))
        }));
        for values in cases {
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let stored = unsafe { Vector::load(words(&values)).store() };
            for lane in 0..LANES {
                assert_eq!(stored[lane], values[lane].0);
            }
        }
    }

    #[test]
    fn reduce_subtracts_the_modulus_once() {
        if !available() {
            return;
        }
        for values in vectors() {
            // `x + p` is below `2p` and below `2^384`.
            let shifted: [Fp; LANES] = core::array::from_fn(|lane| {
                let mut sum = [0u64; 6];
                let mut carry = 0u128;
                for i in 0..6 {
                    carry += values[lane].0[i] as u128 + MODULUS[i] as u128;
                    sum[i] = carry as u64;
                    carry >>= 64;
                }
                assert_eq!(carry, 0);
                Fp::from_raw_unchecked(sum)
            });
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let (canonical, reduced) = unsafe {
                (
                    Vector::load(words(&values)).reduce().store(),
                    Vector::load(words(&shifted)).reduce().store(),
                )
            };
            for lane in 0..LANES {
                assert_eq!(canonical[lane], values[lane].0);
                assert_eq!(reduced[lane], values[lane].0);
            }
        }
    }

    #[test]
    fn mul_matches_the_scalar_product() {
        if !available() {
            return;
        }
        // The scalar product of the stored integers divides by 2^384 and
        // this one by 2^416. Multiplying by the element stored as 2^352
        // supplies the missing 2^-32.
        let bridge = Fp::from_raw_unchecked([0, 0, 0, 0, 0, 1 << 32]);
        let cases = vectors();
        for a in &cases {
            for b in &cases[..8] {
                // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
                let product = unsafe {
                    Vector::load(words(a))
                        .mul(&Vector::load(words(b)))
                        .reduce()
                        .store()
                };
                for lane in 0..LANES {
                    assert_eq!(product[lane], (a[lane] * b[lane] * bridge).0);
                }
            }
        }
    }

    #[test]
    fn invert_matches_the_scalar_inverse() {
        if !available() {
            return;
        }
        // The scalar inverse of a stored integer `a` is stored as
        // `2^768 / a` and this one is `2^832 / a`: a factor of 2^64.
        let mut bridge = Fp::one();
        for _ in 0..64 {
            bridge += bridge;
        }
        for values in vectors().into_iter().take(6) {
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let inverse = unsafe { Vector::load(words(&values)).invert().reduce().store() };
            for lane in 0..LANES {
                let expected = values[lane]
                    .invert()
                    .map(|inverse| inverse * bridge)
                    .unwrap_or(Fp::zero());
                assert_eq!(inverse[lane], expected.0);
            }
        }
    }

    #[test]
    fn mul_can_return_more_than_the_modulus() {
        if !available() {
            return;
        }
        // `a * b = 2p + 2^416`, so the multiple of `p` that the reduction
        // adds is `(2^416 - 2) * p` and the product is `p + 1`. Random inputs
        // land at or above `p` about once in 2^35 products.
        let a = Fp::from_raw_unchecked([0x0001_821d_eb03_9292, 0, 0, 0, 0, 0]);
        let b = Fp::from_raw_unchecked([
            0xc335_bad0_dbb8_2853,
            0x9fbc_6ac1_75f0_66f4,
            0x50a4_ff15_a01f_a870,
            0xbeb1_3053_a320_99cc,
            0x792b_3448_bd91_3b50,
            0x0000_a9bb_227a_2099,
        ]);
        let mut above = MODULUS;
        above[0] += 1;

        // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
        let (product, reduced) = unsafe {
            let product = Vector::load([&a.0; LANES]).mul(&Vector::load([&b.0; LANES]));
            (product.store(), product.reduce().store())
        };
        for lane in 0..LANES {
            assert_eq!(product[lane], above);
            assert_eq!(reduced[lane], [1, 0, 0, 0, 0, 0]);
        }
    }

    #[test]
    fn zero_to_replaces_only_zero_lanes() {
        if !available() {
            return;
        }
        let other = [Fp::one(); LANES];
        for values in vectors() {
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let replaced = unsafe {
                Vector::load(words(&values))
                    .zero_to(&Vector::load(words(&other)))
                    .store()
            };
            for lane in 0..LANES {
                let expected = if values[lane].0 == [0; 6] {
                    other[lane]
                } else {
                    values[lane]
                };
                assert_eq!(replaced[lane], expected.0);
            }
        }
    }
}
