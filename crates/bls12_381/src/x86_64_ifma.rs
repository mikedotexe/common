//! Eight-lane AVX-512 IFMA arithmetic for the base field, in radix 2^52.
//!
//! One [`Vector`] holds eight integers modulo `p`, one per 64-bit lane, and
//! multiplies all eight with `vpmadd52luq` and `vpmadd52huq`. It serves batch
//! normalization of G1 points, whose multiplications are independent across
//! points apart from the one shared inversion, and additions of eight G1
//! points at a time.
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
//! A lane holds an integer in eight limbs of 52 bits, and is *normalized*
//! when every limb is below `2^52`. [`Vector::mul`] is Montgomery
//! multiplication of normalized lanes with `R' = 2^416`: it returns
//! `a * b / R'` modulo `p`.
//!
//! - The result is `(a * b + m * p) / R'` for some `m < R'`, so it is below
//!   `a * b / R' + p`. For inputs below `2^384` that is below `2^352 + p`,
//!   which is below both `2p` and `2^384`. Products therefore feed further
//!   multiplications with no conditional subtraction, and [`Vector::reduce`]
//!   makes one canonical with a single subtraction.
//! - A 64-bit column receives at most fifteen halves of partial products from
//!   each of `a * b` and `m * p`, all below `2^52`, and one carry below `2^6`.
//!   It stays below `2^57`.
//!
//! [`Fp`](crate::fp::Fp) stores a field element `x` as the integer
//! `x * R mod p` with `R = 2^384`. Multiplying two such integers here leaves a
//! factor of `R / R' = 2^-32` relative to the scalar product. The batch
//! normalization in `g1` never converts between the two forms: its chains of
//! products collect equal and opposite powers of `2^32`.
//!
//! # Sums and differences
//!
//! [`Vector::add`], [`Vector::sub`], [`Vector::triple`] and
//! [`Vector::times12`] work on each limb by itself and carry nothing, so their
//! results have limbs wider than 52 bits. [`Vector::normalize`] carries those
//! back into limbs below `2^52`, the only form [`Vector::mul`] accepts: the
//! multiply instructions read the low 52 bits of a limb and ignore the rest.
//!
//! Nothing is reduced modulo `p` along the way, because there is room not
//! to: eight limbs hold integers up to `2^416`, about `2^35` times `p`, and a
//! product of two integers below `2^398` is still below `2^380 + p`. A
//! difference is kept from going below zero by adding a multiple of `p`
//! first; see [`bias`].

#![allow(unsafe_code)]

use core::arch::x86_64::*;

use crate::fp::{Fp, INV, MODULUS, R2};

/// Field elements per vector.
pub(crate) const LANES: usize = 8;
/// Radix-2^52 limbs per field element.
const LIMBS: usize = 8;
/// Bits per limb.
const BITS: usize = 52;
const MASK: u64 = (1 << BITS) - 1;

/// A 384-bit integer in little-endian 64-bit limbs, the layout of `Fp`.
pub(crate) type Words = [u64; 6];

/// One lane's limbs outside a register, least significant first.
pub(crate) type Limbs = [u64; LIMBS];

/// Converts a little-endian 384-bit integer to radix 2^52.
const fn to_radix52(x: &Words) -> Limbs {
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
const P: Limbs = to_radix52(&MODULUS);

/// `-p^-1 mod 2^52`: the low bits of the scalar kernels' `-p^-1 mod 2^64`.
const NEG_INV: u64 = INV & MASK;

/// `2^416 mod p`, the multiplier's unit: `x.mul(ONE)` is `x` modulo `p`.
pub(crate) const ONE: Limbs =
    to_radix52(&Fp::from_raw_unchecked([1 << 32, 0, 0, 0, 0, 0]).mul(&R2).0);

/// `2^448 mod p`. `Fp` stores `x` as `x * 2^384`; that integer times this
/// constant is `x * 2^416`, the form in which a product with `x` keeps the
/// other operand's scale.
pub(crate) const TO_LANES: Limbs =
    to_radix52(&Fp::from_raw_unchecked([0, 1, 0, 0, 0, 0]).mul(&R2).0);

/// `multiple * p`, arranged so that [`Vector::sub`] can subtract a lane from
/// it limb by limb without a borrow: every limb below the top one has `2^54`
/// added, taken as 4 from the limb above it.
///
/// The limbs below the top one are then at least `2^54 - 4`, more than the
/// same limb of a normalized lane or of a sum of up to three. The top limb is
/// that of `multiple * p` less 4, which covers the top limb of any such lane
/// that is at most `(multiple - 1) * p + p / 2`.
pub(crate) const fn bias(multiple: u64) -> Limbs {
    let mut out = [0u64; LIMBS];
    let mut carry = 0;
    let mut i = 0;
    while i < LIMBS {
        let limb = P[i] * multiple + carry;
        if i + 1 < LIMBS {
            out[i] = limb & MASK;
            carry = limb >> BITS;
        } else {
            out[i] = limb;
        }
        i += 1;
    }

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

/// Writes one integer out of a register: limb `i` is element `i`. The
/// register is one of [`Vector::rows`].
#[cfg(feature = "alloc")]
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
pub(crate) fn store_row(limbs: &mut Limbs, row: __m512i) {
    // SAFETY: writes exactly the 64 bytes of one `[u64; 8]`.
    unsafe { _mm512_storeu_si512(limbs.as_mut_ptr().cast(), row) }
}

/// Asks the CPU to bring the cache line at `limbs` close. It has no effect
/// on what the program computes.
#[cfg(feature = "alloc")]
#[inline]
pub(crate) fn prefetch(limbs: &Limbs) {
    // SAFETY: a prefetch reads nothing and cannot fault.
    unsafe { _mm_prefetch::<_MM_HINT_T0>(limbs.as_ptr().cast()) }
}

/// Transposes an 8x8 matrix of 64-bit elements held one row to a register:
/// element `j` of register `i` becomes element `i` of register `j`. The
/// function is its own inverse.
#[cfg(feature = "alloc")]
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn transpose(r: [__m512i; 8]) -> [__m512i; 8] {
    // Two rows at a time, interleaved within each 128-bit quarter: quarter
    // `q` of `a[2k]` is columns `2q` of rows `2k` and `2k + 1`, and that of
    // `a[2k + 1]` is columns `2q + 1`.
    let a = [
        _mm512_unpacklo_epi64(r[0], r[1]),
        _mm512_unpackhi_epi64(r[0], r[1]),
        _mm512_unpacklo_epi64(r[2], r[3]),
        _mm512_unpackhi_epi64(r[2], r[3]),
        _mm512_unpacklo_epi64(r[4], r[5]),
        _mm512_unpackhi_epi64(r[4], r[5]),
        _mm512_unpacklo_epi64(r[6], r[7]),
        _mm512_unpackhi_epi64(r[6], r[7]),
    ];
    // 0x88 takes quarters 0 and 2 of each operand, 0xdd quarters 1 and 3.
    let b = [
        _mm512_shuffle_i64x2::<0x88>(a[0], a[2]),
        _mm512_shuffle_i64x2::<0x88>(a[1], a[3]),
        _mm512_shuffle_i64x2::<0xdd>(a[0], a[2]),
        _mm512_shuffle_i64x2::<0xdd>(a[1], a[3]),
        _mm512_shuffle_i64x2::<0x88>(a[4], a[6]),
        _mm512_shuffle_i64x2::<0x88>(a[5], a[7]),
        _mm512_shuffle_i64x2::<0xdd>(a[4], a[6]),
        _mm512_shuffle_i64x2::<0xdd>(a[5], a[7]),
    ];
    [
        _mm512_shuffle_i64x2::<0x88>(b[0], b[4]),
        _mm512_shuffle_i64x2::<0x88>(b[1], b[5]),
        _mm512_shuffle_i64x2::<0x88>(b[2], b[6]),
        _mm512_shuffle_i64x2::<0x88>(b[3], b[7]),
        _mm512_shuffle_i64x2::<0xdd>(b[0], b[4]),
        _mm512_shuffle_i64x2::<0xdd>(b[1], b[5]),
        _mm512_shuffle_i64x2::<0xdd>(b[2], b[6]),
        _mm512_shuffle_i64x2::<0xdd>(b[3], b[7]),
    ]
}

/// Eight integers, limb-major: register `i` holds limb `i` of all eight.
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

    /// The same integer in all eight lanes.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn splat(limbs: &Limbs) -> Self {
        let mut out = [_mm512_setzero_si512(); LIMBS];
        for (register, limb) in out.iter_mut().zip(limbs.iter()) {
            *register = _mm512_set1_epi64(*limb as i64);
        }
        Self(out)
    }

    /// Reads eight integers from their limbs, one per lane.
    #[cfg(feature = "alloc")]
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn from_limbs(values: [&Limbs; LANES]) -> Self {
        let mut rows = [_mm512_setzero_si512(); LANES];
        for (row, limbs) in rows.iter_mut().zip(values.iter()) {
            // SAFETY: reads exactly the 64 bytes of one `[u64; 8]`.
            *row = unsafe { _mm512_loadu_si512(limbs.as_ptr().cast()) };
        }
        Self(transpose(rows))
    }

    /// The eight integers, each filling a register with its limbs, for
    /// [`store_row`].
    #[cfg(feature = "alloc")]
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn rows(&self) -> [__m512i; LANES] {
        transpose(self.0)
    }

    /// Lane `i` of `set` where bit `i` of `lanes` is set, and of `clear`
    /// elsewhere, in constant time.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn select(lanes: u8, set: &Self, clear: &Self) -> Self {
        let mut out = clear.0;
        for (limb, set) in out.iter_mut().zip(set.0.iter()) {
            *limb = _mm512_mask_mov_epi64(*limb, lanes, *set);
        }
        Self(out)
    }

    /// Whether every limb of every lane is below `2^52`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn is_normalized(&self) -> bool {
        let mask = _mm512_set1_epi64(MASK as i64);
        let mut wide = 0;
        for limb in &self.0 {
            wide |= _mm512_cmpgt_epu64_mask(*limb, mask);
        }
        wide == 0
    }

    /// Adds limb by limb, carrying nothing.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn add(&self, rhs: &Self) -> Self {
        let mut out = self.0;
        for (limb, rhs) in out.iter_mut().zip(rhs.0.iter()) {
            *limb = _mm512_add_epi64(*limb, *rhs);
        }
        Self(out)
    }

    /// Returns `self + bias - rhs` limb by limb, carrying nothing. `bias` is
    /// a multiple of `p` from [`bias`] whose every limb is at least the same
    /// limb of `rhs`, so no limb goes below zero.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn sub(&self, rhs: &Self, bias: &Limbs) -> Self {
        let mut out = self.0;
        for ((limb, rhs), bias) in out.iter_mut().zip(rhs.0.iter()).zip(bias.iter()) {
            let bias = _mm512_set1_epi64(*bias as i64);
            debug_assert!(
                _mm512_cmpgt_epu64_mask(*rhs, bias) == 0,
                "the bias does not cover the subtrahend"
            );
            *limb = _mm512_sub_epi64(_mm512_add_epi64(*limb, bias), *rhs);
        }
        Self(out)
    }

    /// Three times each limb, carrying nothing.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn triple(&self) -> Self {
        let mut out = self.0;
        for limb in out.iter_mut() {
            *limb = _mm512_add_epi64(_mm512_slli_epi64::<1>(*limb), *limb);
        }
        Self(out)
    }

    /// Twelve times each limb, carrying nothing.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn times12(&self) -> Self {
        let mut out = self.0;
        for limb in out.iter_mut() {
            *limb = _mm512_add_epi64(_mm512_slli_epi64::<3>(*limb), _mm512_slli_epi64::<2>(*limb));
        }
        Self(out)
    }

    /// Carries what each limb holds above 52 bits into the next limb. The
    /// lanes keep their integers, which must be below `2^416`, and become
    /// normalized. No limb may be `2^63` or more.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn normalize(&self) -> Self {
        let zero = _mm512_setzero_si512();
        let mask = _mm512_set1_epi64(MASK as i64);
        let mut out = [zero; LIMBS];
        let mut carry = zero;
        for (i, (out, limb)) in out.iter_mut().zip(self.0.iter()).enumerate() {
            let limb = _mm512_add_epi64(*limb, carry);
            carry = _mm512_srli_epi64::<52>(limb);
            *out = if i + 1 < LIMBS {
                _mm512_and_si512(limb, mask)
            } else {
                limb
            };
        }
        let out = Self(out);
        debug_assert!(out.is_normalized(), "a lane does not fit 416 bits");
        out
    }

    /// The residue modulo `p` of each normalized lane, below `p`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn canonical(&self) -> Self {
        // Below `ONE + p`, which is below `2p`.
        self.mul(&Self::splat(&ONE)).reduce()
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

    /// Returns `self * rhs / 2^416` modulo `p` for normalized lanes below
    /// `2^398`. The result is normalized and below `self * rhs / 2^416 + p`:
    /// below `2^352 + p` when both lanes are below `2^384`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline]
    pub(crate) fn mul(&self, rhs: &Self) -> Self {
        debug_assert!(
            self.is_normalized() && rhs.is_normalized(),
            "a multiplier input has a limb of more than 52 bits"
        );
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
}

#[cfg(test)]
mod tests {
    use rand_core::SeedableRng;

    use super::{LANES, ONE, TO_LANES, Vector, Words, bias};
    #[cfg(feature = "alloc")]
    use super::{Limbs, store_row, to_radix52};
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
    /// The residue of a 384-bit integer, which is less than ten times `p`.
    fn residue(mut value: Words) -> Words {
        loop {
            let mut difference = [0u64; 6];
            let mut borrow = false;
            for i in 0..6 {
                let (limb, first) = value[i].overflowing_sub(MODULUS[i]);
                let (limb, second) = limb.overflowing_sub(u64::from(borrow));
                difference[i] = limb;
                borrow = first | second;
            }
            if borrow {
                return value;
            }
            value = difference;
        }
    }

    #[test]
    fn constants_match_the_model() {
        // What an exact-integer model of this module computes for them.
        assert_eq!(
            bias(2),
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
            bias(3),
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
        assert_eq!(
            bias(13),
            [
                0x0042_ffff_fffb_aaaf,
                0x004e_f014_3fff_c71b,
                0x0046_fc7f_d58e_bbfb,
                0x004f_3b83_d7ab_22c4,
                0x0040_1a0e_d5c0_5dbd,
                0x0046_7844_16ad_7c6b,
                0x0048_e4eb_7eb5_d5cc,
                0x0015_20da,
            ]
        );
        assert_eq!(
            bias(120),
            [
                0x0047_ffff_ffd8_0028,
                0x0046_31f5_fffd_f2f4,
                0x0042_f360_ee60_9ffb,
                0x004c_9b85_ee2b_b736,
                0x0047_17eb_6652_265c,
                0x004f_69d6_f8b7_904b,
                0x0045_caf3_f418_5330,
                0x00c3_0802,
            ]
        );
        assert_eq!(
            ONE,
            [
                0x0006_480e_a8e9_b9af,
                0x0006_5766_c8fe_444f,
                0x0008_b540_fea9_6f7d,
                0x0003_b2ee_82ef_d422,
                0x000a_6723_e5f0_ade5,
                0x000f_f6eb_6fdd_4230,
                0x000e_06ef_23c2_4a25,
                0x0001_4c8e,
            ]
        );
        assert_eq!(
            TO_LANES,
            [
                0x0007_fde3_7dba_9366,
                0x0004_e275_25bc_342b,
                0x0001_f5b1_e977_8489,
                0x000b_872b_2b91_b9dc,
                0x000b_206f_497d_fcaf,
                0x0004_137c_c89a_9b0b,
                0x000d_9d20_d7e3_9959,
                0x411c,
            ]
        );
    }

    #[test]
    fn sums_and_differences_match_the_field() {
        if !available() {
            return;
        }
        let cases = vectors();
        for (i, a) in cases.iter().enumerate() {
            let b = &cases[(i + 1) % cases.len()];
            let c = &cases[(i + 2) % cases.len()];
            let twelve = |x: Fp| {
                let four = x + x + x + x;
                four + four + four
            };
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let (sum, difference, less_two, less_twelve, far_less_twelve, tripled, twelvefold) = unsafe {
                let (a, b, c) = (
                    Vector::load(words(a)),
                    Vector::load(words(b)),
                    Vector::load(words(c)),
                );
                let twelve_b = b.times12().normalize();
                (
                    a.add(&b).normalize().reduce().store(),
                    a.sub(&b, &bias(2)).normalize().canonical().store(),
                    a.sub(&b.add(&c), &bias(3)).normalize().canonical().store(),
                    a.sub(&twelve_b, &bias(13)).normalize().canonical().store(),
                    a.sub(&twelve_b, &bias(120)).normalize().canonical().store(),
                    a.triple().normalize().canonical().store(),
                    twelve_b.canonical().store(),
                )
            };
            for lane in 0..LANES {
                let (a, b, c) = (a[lane], b[lane], c[lane]);
                assert_eq!(sum[lane], (a + b).0);
                assert_eq!(difference[lane], (a - b).0);
                assert_eq!(less_two[lane], (a - b - c).0);
                assert_eq!(less_twelve[lane], (a - twelve(b)).0);
                assert_eq!(far_less_twelve[lane], (a - twelve(b)).0);
                assert_eq!(tripled[lane], (a + a + a).0);
                assert_eq!(twelvefold[lane], twelve(b).0);
            }
        }
    }

    #[test]
    fn canonical_reduces_any_coordinate() {
        if !available() {
            return;
        }
        let mut cases = vectors();
        // Integers up to `2^384 - 1`, several times the modulus.
        cases.push([Fp::from_raw_unchecked([u64::MAX; 6]); LANES]);
        cases.push(core::array::from_fn(|lane| {
            Fp::from_raw_unchecked(core::array::from_fn(|i| {
                0xfedc_ba98_7654_3210_u64.rotate_left((5 * lane + 13 * i) as u32)
            }))
        }));
        cases.push(core::array::from_fn(|lane| {
            // `p - 1`, `p`, `p + 1`, and so on.
            let mut value = MODULUS;
            value[0] = value[0] - 1 + lane as u64;
            Fp::from_raw_unchecked(value)
        }));
        for values in cases {
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let (canonical, normalized) = unsafe {
                let vector = Vector::load(words(&values));
                (vector.canonical().store(), vector.is_normalized())
            };
            assert!(normalized);
            for lane in 0..LANES {
                assert_eq!(canonical[lane], residue(values[lane].0));
            }
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn limbs_and_rows_keep_the_lanes_apart() {
        if !available() {
            return;
        }
        for values in vectors() {
            let limbs: [Limbs; LANES] = core::array::from_fn(|lane| to_radix52(&values[lane].0));
            let mut rows = [[0u64; 8]; LANES];
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let (stored, splat) = unsafe {
                let vector = Vector::from_limbs(core::array::from_fn(|lane| &limbs[lane]));
                for (out, row) in rows.iter_mut().zip(Vector::load(words(&values)).rows()) {
                    store_row(out, row);
                }
                (vector.store(), Vector::splat(&limbs[3]).store())
            };
            for lane in 0..LANES {
                assert_eq!(stored[lane], values[lane].0);
                assert_eq!(rows[lane], limbs[lane]);
                assert_eq!(splat[lane], values[3].0);
            }
        }
    }

    #[test]
    fn select_takes_the_named_lanes() {
        if !available() {
            return;
        }
        let cases = vectors();
        for lanes in [
            0u8,
            0xff,
            0b1010_0101,
            0b0000_0001,
            0b1000_0000,
            0b0110_1100,
        ] {
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            let selected = unsafe {
                Vector::select(
                    lanes,
                    &Vector::load(words(&cases[2])),
                    &Vector::load(words(&cases[3])),
                )
                .store()
            };
            for lane in 0..LANES {
                let from = if lanes >> lane & 1 == 1 {
                    &cases[2]
                } else {
                    &cases[3]
                };
                assert_eq!(selected[lane], from[lane].0);
            }
        }
    }

    #[cfg(feature = "alloc")]
    #[test]
    fn is_normalized_sees_one_wide_limb() {
        if !available() {
            return;
        }
        for limb in 0..8 {
            for lane in 0..LANES {
                let mut limbs = [[0u64; 8]; LANES];
                limbs[lane][limb] = 1 << 52;
                let mut below = limbs;
                below[lane][limb] -= 1;
                // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
                let (wide, narrow) = unsafe {
                    (
                        Vector::from_limbs(core::array::from_fn(|lane| &limbs[lane]))
                            .is_normalized(),
                        Vector::from_limbs(core::array::from_fn(|lane| &below[lane]))
                            .is_normalized(),
                    )
                };
                assert!(!wide);
                assert!(narrow);
            }
        }
    }
}
