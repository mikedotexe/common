//! The lanes of AVX-512 IFMA.
//!
//! A [`Vector`] is eight 512-bit registers. Register `i` holds limb `i` of
//! eight integers, one to each 64-bit lane, and `vpmadd52luq` and
//! `vpmadd52huq` multiply the limbs of all eight at once. What the operations
//! ask of their operands and promise of their results is said in [`Lanes`].
//!
//! # Availability
//!
//! Every function that works on the registers enables AVX-512F and AVX-512
//! IFMA for itself, so the module compiles for any x86-64 target, and calling
//! one on a CPU without both is undefined behavior. Those functions are
//! private to the module and reached in two ways only: through a [`Vector`],
//! which takes a [`Cpu`] to make, and through [`add_pairs_if_available`],
//! which asks for one. [`Cpu::detect`] alone makes a [`Cpu`], once the CPU
//! has said that it has the instructions and that the operating system keeps
//! the registers.

#![allow(unsafe_code)]

use core::arch::x86_64::*;
use core::sync::atomic::{AtomicU8, Ordering};

use super::lanes::{self, LANES, LIMBS, Lanes, Limbs, MASK, NEG_INV, P, Scratch, Words};
use crate::fp::Fp;

/// CPUID leaf 1, ECX: XSAVE, its use by the operating system, and AVX.
const XSAVE_OSXSAVE_AVX: u32 = (1 << 26) | (1 << 27) | (1 << 28);
/// CPUID leaf 7, EBX: AVX-512F and AVX-512 IFMA.
const AVX512_F_IFMA: u32 = (1 << 16) | (1 << 21);
/// XCR0: the operating system keeps the SSE and AVX state, the mask
/// registers, the upper halves of the first sixteen 512-bit registers, and
/// the other sixteen.
const REQUIRED_XCR0: u64 = (1 << 1) | (1 << 2) | (1 << 5) | (1 << 6) | (1 << 7);

/// Whether a CPU that reports these has the lanes, under an operating system
/// that keeps them.
fn has_lanes(leaf1_ecx: u32, leaf7_ebx: u32, xcr0: u64) -> bool {
    leaf1_ecx & XSAVE_OSXSAVE_AVX == XSAVE_OSXSAVE_AVX
        && leaf7_ebx & AVX512_F_IFMA == AVX512_F_IFMA
        && xcr0 & REQUIRED_XCR0 == REQUIRED_XCR0
}

/// Asks the CPU whether it has the lanes. The standard library's detection
/// is not there for a build without it.
fn ask() -> bool {
    // Neither an SGX enclave nor a program that Miri runs can ask.
    if cfg!(any(target_env = "sgx", miri)) {
        return false;
    }
    let leaf1 = __cpuid(1);
    if __cpuid(0).eax < 7 || leaf1.ecx & XSAVE_OSXSAVE_AVX != XSAVE_OSXSAVE_AVX {
        return false;
    }
    let leaf7 = __cpuid_count(7, 0);
    // SAFETY: the CPU has XGETBV and the operating system has enabled it,
    // which is what the bits just checked say.
    let xcr0 = unsafe { _xgetbv(0) };
    has_lanes(leaf1.ecx, leaf7.ebx, xcr0)
}

/// The proof that this CPU has AVX-512F and AVX-512 IFMA, and that the
/// operating system keeps the registers they use.
#[derive(Clone, Copy)]
pub(crate) struct Cpu(());

impl Cpu {
    /// The proof, if this CPU has them. The CPU is asked once.
    pub(crate) fn detect() -> Option<Self> {
        const UNKNOWN: u8 = 0;
        const WITHOUT: u8 = 1;
        const WITH: u8 = 2;
        static KNOWN: AtomicU8 = AtomicU8::new(UNKNOWN);

        let mut known = KNOWN.load(Ordering::Relaxed);
        if known == UNKNOWN {
            known = if ask() { WITH } else { WITHOUT };
            KNOWN.store(known, Ordering::Relaxed);
        }
        (known == WITH).then_some(Self(()))
    }
}

/// Eight integers: register `i` holds limb `i` of each.
#[derive(Clone, Copy)]
pub(crate) struct Vector([__m512i; LIMBS]);

impl Lanes for Vector {
    type Cpu = Cpu;

    #[inline(always)]
    fn from_words(_cpu: Cpu, words: &Words) -> Self {
        // SAFETY: there is a `Cpu`, so the CPU has what the function enables.
        unsafe { from_words(words) }
    }

    // SAFETY, for every method below: there is a `Vector`, which took a `Cpu`
    // to make, so the CPU has what the function enables.

    #[inline(always)]
    fn to_words(&self) -> Words {
        // SAFETY: as said above.
        unsafe { to_words(self) }
    }

    #[inline(always)]
    fn add(&self, rhs: &Self) -> Self {
        // SAFETY: as said above.
        unsafe { add(self, rhs) }
    }

    #[inline(always)]
    fn sub(&self, rhs: &Self, bias: &Limbs) -> Self {
        // SAFETY: as said above.
        unsafe { sub(self, rhs, bias) }
    }

    #[inline(always)]
    fn normalize(&self) -> Self {
        // SAFETY: as said above.
        unsafe { normalize(self) }
    }

    #[inline(always)]
    fn reduce(&self, multiple: &Limbs) -> Self {
        // SAFETY: as said above.
        unsafe { reduce(self, multiple) }
    }

    #[inline(always)]
    fn shl16(&self) -> Self {
        // SAFETY: as said above.
        unsafe { shl16(self) }
    }

    #[inline(always)]
    fn mul(&self, rhs: &Self) -> Self {
        // SAFETY: as said above.
        unsafe { mul(self, rhs) }
    }
}

/// Adds the points of every bucket in pairs as [`lanes::add_pairs`] does, if
/// this CPU has AVX-512 IFMA. Returns `false`, with nothing changed, if it
/// has not, or if [`lanes::add_pairs`] does.
pub(crate) fn add_pairs_if_available(
    points: &mut [(Fp, Fp)],
    starts: &[usize],
    lens: &mut [usize],
    scratch: &mut Scratch<Vector>,
) -> bool {
    let Some(cpu) = Cpu::detect() else {
        return false;
    };
    // SAFETY: there is a `Cpu`, so the CPU has what the function enables.
    unsafe { add_pairs(cpu, points, starts, lens, scratch) }
}

/// [`lanes::add_pairs`] with the instructions enabled, so that the level and
/// the arithmetic of the lanes are compiled as one function.
#[target_feature(enable = "avx512f,avx512ifma")]
fn add_pairs(
    cpu: Cpu,
    points: &mut [(Fp, Fp)],
    starts: &[usize],
    lens: &mut [usize],
    scratch: &mut Scratch<Vector>,
) -> bool {
    lanes::add_pairs::<Vector>(cpu, points, starts, lens, scratch)
}

/// Whether every limb of every lane is below `2^52`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn is_normalized(v: &Vector) -> bool {
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut wide = 0;
    for limb in &v.0 {
        wide |= _mm512_cmpgt_epu64_mask(*limb, mask);
    }
    wide == 0
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn from_words(words: &Words) -> Vector {
    let mut s = [_mm512_setzero_si512(); 6];
    for (register, word) in s.iter_mut().zip(words) {
        // SAFETY: reads exactly the 64 bytes of one `[u64; 8]`.
        *register = unsafe { _mm512_loadu_si512(word.as_ptr().cast()) };
    }

    // Limb `i` is bits `52 * i` to `52 * i + 51`.
    let mask = _mm512_set1_epi64(MASK as i64);
    let join = |low: __m512i, high: __m512i| _mm512_and_si512(_mm512_or_si512(low, high), mask);
    Vector([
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

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn to_words(v: &Vector) -> Words {
    let l = &v.0;
    debug_assert!(is_normalized(v), "a limb of more than 52 bits");
    debug_assert!(
        _mm512_cmpgt_epu64_mask(l[7], _mm512_set1_epi64((1 << 20) - 1)) == 0,
        "a lane of more than 384 bits"
    );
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
    for (word, register) in words.iter_mut().zip(s) {
        // SAFETY: writes exactly the 64 bytes of one `[u64; 8]`.
        unsafe { _mm512_storeu_si512(word.as_mut_ptr().cast(), register) };
    }
    words
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn add(v: &Vector, rhs: &Vector) -> Vector {
    let mut out = v.0;
    for (limb, rhs) in out.iter_mut().zip(rhs.0) {
        *limb = _mm512_add_epi64(*limb, rhs);
    }
    Vector(out)
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn sub(v: &Vector, rhs: &Vector, bias: &Limbs) -> Vector {
    let mut out = v.0;
    for ((limb, rhs), bias) in out.iter_mut().zip(rhs.0).zip(bias) {
        let bias = _mm512_set1_epi64(*bias as i64);
        debug_assert!(
            _mm512_cmpgt_epu64_mask(rhs, bias) == 0,
            "the bias does not cover the subtrahend"
        );
        *limb = _mm512_sub_epi64(_mm512_add_epi64(*limb, bias), rhs);
    }
    Vector(out)
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn normalize(v: &Vector) -> Vector {
    let zero = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut out = [zero; LIMBS];
    let mut carry = zero;
    for (i, (out, limb)) in out.iter_mut().zip(v.0).enumerate() {
        let limb = _mm512_add_epi64(limb, carry);
        carry = _mm512_srli_epi64::<52>(limb);
        *out = if i + 1 < LIMBS {
            _mm512_and_si512(limb, mask)
        } else {
            limb
        };
    }
    let out = Vector(out);
    debug_assert!(is_normalized(&out), "a lane does not fit 416 bits");
    out
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn reduce(v: &Vector, multiple: &Limbs) -> Vector {
    debug_assert!(is_normalized(v), "a limb of more than 52 bits");
    let zero = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);

    // Limbs are below `2^52`, so each difference is above `-2^53` and its
    // sign bit is the borrow.
    let mut difference = [zero; LIMBS];
    let mut borrow = zero;
    for i in 0..LIMBS {
        let limb = _mm512_sub_epi64(v.0[i], _mm512_set1_epi64(multiple[i] as i64));
        let limb = _mm512_sub_epi64(limb, borrow);
        borrow = _mm512_srli_epi64::<63>(limb);
        difference[i] = _mm512_and_si512(limb, mask);
    }

    // A lane that borrowed out of its top limb was below the multiple, and
    // is kept.
    let at_least = _mm512_cmpeq_epi64_mask(borrow, zero);
    let mut out = v.0;
    for (limb, difference) in out.iter_mut().zip(difference) {
        *limb = _mm512_mask_mov_epi64(*limb, at_least, difference);
    }
    Vector(out)
}

#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn shl16(v: &Vector) -> Vector {
    debug_assert!(is_normalized(v), "a limb of more than 52 bits");
    let zero = _mm512_setzero_si512();
    let mask = _mm512_set1_epi64(MASK as i64);
    let mut out = [zero; LIMBS];
    // What the limb below shifts out of its 52 bits.
    let mut low = zero;
    for (out, limb) in out.iter_mut().zip(v.0) {
        *out = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi64::<16>(limb), mask), low);
        low = _mm512_srli_epi64::<36>(limb);
    }
    debug_assert!(
        _mm512_cmpneq_epi64_mask(low, zero) == 0,
        "a lane of more than 400 bits"
    );
    Vector(out)
}

/// Montgomery multiplication with `2^416`.
///
/// A 64-bit column receives at most fifteen halves of partial products from
/// each of `a * b` and `m * p`, all below `2^52`, and one carry below `2^6`,
/// so it stays below `2^57`.
#[target_feature(enable = "avx512f,avx512ifma")]
#[inline]
fn mul(v: &Vector, rhs: &Vector) -> Vector {
    debug_assert!(
        is_normalized(v) && is_normalized(rhs),
        "a limb of more than 52 bits"
    );
    let zero = _mm512_setzero_si512();
    let (a, b) = (&v.0, &rhs.0);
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

    // Sixteen columns of weight `2^(52 * k)`, left unnormalized until the
    // end. Each row below is expanded with a literal index: written as a
    // loop over rows, the columns stay in memory.
    let mut t = [zero; 2 * LIMBS];

    // The product. Column `i + j` takes the low half of `a[i] * b[j]` and
    // column `i + j + 1` the high half.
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

    // The reduction. Round `i` adds the multiple of `p` that clears the low
    // 52 bits of column `i`, then carries the rest of that column into the
    // next. `vpmadd52luq` reads only the low 52 bits of the column, which is
    // the residue the multiplier is chosen from.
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

    // The upper eight columns are the result. It is below `2^416`, so the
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
    let out = Vector(out);
    debug_assert!(is_normalized(&out), "a product does not fit 416 bits");
    out
}

/// Fork only: the kernel's operations by themselves, for timing.
pub(crate) mod kernel_bench {
    use alloc::vec::Vec;
    use core::hint::black_box;

    use super::super::kernel_bench::element;
    use super::*;

    /// The multiplication as a level calls it: not inlined, and through
    /// references.
    #[target_feature(enable = "avx512f,avx512ifma")]
    #[inline(never)]
    fn mul_called(v: &Vector, rhs: &Vector) -> Vector {
        mul(v, rhs)
    }

    /// Eight elements that depend on `seed`, in lanes.
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn lanes_of(seed: u64) -> Vector {
        let mut words = [[0; LANES]; 6];
        for lane in 0..LANES {
            for (word, limb) in words.iter_mut().zip(element(seed + lane as u64).0) {
                word[lane] = limb;
            }
        }
        from_words(&words)
    }

    /// The elements of normalized lanes that are below `2p`.
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn elements_of(v: &Vector) -> [Fp; LANES] {
        let words = to_words(&reduce(v, &P));
        core::array::from_fn(|lane| Fp(core::array::from_fn(|word| words[word][lane])))
    }

    // A product of lanes below `2p` and lanes below `p` is below `2p`, so a
    // chain stays within what `mul` asks for.
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn mul_chain_enabled(rounds: usize) -> [Fp; LANES] {
        let (mut x, y) = (black_box(lanes_of(1)), black_box(lanes_of(101)));
        for _ in 0..rounds {
            x = mul_called(&x, &y);
        }
        elements_of(&x)
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    fn mul_apart_enabled(rounds: usize) -> [Fp; LANES] {
        let mut x = black_box([lanes_of(1), lanes_of(11), lanes_of(21), lanes_of(31)]);
        let y = black_box(lanes_of(101));
        for _ in 0..rounds {
            for x in &mut x {
                *x = mul_called(x, &y);
            }
        }
        let mut sums = elements_of(&x[0]);
        for x in &x[1..] {
            for (sum, element) in sums.iter_mut().zip(elements_of(x)) {
                *sum += element;
            }
        }
        sums
    }

    /// Sixteen batches, each a register's worth of words to a line of the
    /// cache, as a level lays them out.
    #[repr(align(64))]
    struct Block([[Words; 4]; 16]);

    #[target_feature(enable = "avx512f,avx512ifma")]
    fn convert_enabled(rounds: usize) -> Fp {
        let mut points: Vec<(Fp, Fp)> = (0..2 * LANES as u64 * 16)
            .map(|i| (element(2 * i), element(2 * i + 1)))
            .collect();
        let mut block = Block([[[[0; LANES]; 6]; 4]; 16]);
        for _ in 0..rounds {
            let points = black_box(&mut points[..]);
            for (batch, [x1s, y1s, x2s, y2s]) in block.0.iter_mut().enumerate() {
                for lane in 0..LANES {
                    let first = 2 * (LANES * batch + lane);
                    let ((x1, y1), (x2, y2)) = (&points[first], &points[first + 1]);
                    for word in 0..6 {
                        x1s[word][lane] = x1.0[word];
                        y1s[word][lane] = y1.0[word];
                        x2s[word][lane] = x2.0[word];
                        y2s[word][lane] = y2.0[word];
                    }
                }
            }
            // The sums of the block are written when all of it has been
            // read, over the first half of the points.
            for (batch, [x1, y1, x2, y2]) in block.0.iter().enumerate() {
                let (x1, y1) = (from_words(x1), from_words(y1));
                let (x2, y2) = (from_words(x2), from_words(y2));
                let x3 = to_words(&reduce(&normalize(&add(&x1, &x2)), &P));
                let y3 = to_words(&reduce(&normalize(&add(&y1, &y2)), &P));
                for lane in 0..LANES {
                    points[LANES * batch + lane] = (
                        Fp(core::array::from_fn(|word| x3[word][lane])),
                        Fp(core::array::from_fn(|word| y3[word][lane])),
                    );
                }
            }
        }
        points.iter().fold(Fp::zero(), |sum, (x, y)| sum + *x + *y)
    }

    pub(crate) fn mul_chain(rounds: usize) -> Option<[Fp; LANES]> {
        Cpu::detect()?;
        // SAFETY: there is a `Cpu`, so the CPU has what the function enables.
        Some(unsafe { mul_chain_enabled(rounds) })
    }

    pub(crate) fn mul_apart(rounds: usize) -> Option<[Fp; LANES]> {
        Cpu::detect()?;
        // SAFETY: there is a `Cpu`, so the CPU has what the function enables.
        Some(unsafe { mul_apart_enabled(rounds) })
    }

    pub(crate) fn convert(rounds: usize) -> Option<Fp> {
        Cpu::detect()?;
        // SAFETY: there is a `Cpu`, so the CPU has what the function enables.
        Some(unsafe { convert_enabled(rounds) })
    }
}

#[cfg(test)]
mod tests {
    use alloc::vec::Vec;

    use super::super::lanes::tests::{buckets, elements};
    use super::super::lanes::{BIAS_2P, BIAS_3P, TWICE_P, model};
    use super::*;

    /// The proof that the tests can run here, or a note that they cannot.
    fn cpu() -> Option<Cpu> {
        let cpu = Cpu::detect();
        if cpu.is_none() {
            std::eprintln!("skipped: this CPU lacks AVX-512 IFMA");
        }
        cpu
    }

    /// The lanes with the limbs of the model's.
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn from_model(_cpu: Cpu, model: &model::Vector) -> Vector {
        let mut out = [_mm512_setzero_si512(); LIMBS];
        for (register, limb) in out.iter_mut().zip(&model.0) {
            // SAFETY: reads exactly the 64 bytes of one `[u64; 8]`.
            *register = unsafe { _mm512_loadu_si512(limb.as_ptr().cast()) };
        }
        Vector(out)
    }

    /// The model's lanes with the limbs of these.
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn to_model(v: &Vector) -> model::Vector {
        let mut out = [[0u64; LANES]; LIMBS];
        for (limb, register) in out.iter_mut().zip(v.0) {
            // SAFETY: writes exactly the 64 bytes of one `[u64; 8]`.
            unsafe { _mm512_storeu_si512(limb.as_mut_ptr().cast(), register) };
        }
        model::Vector(out)
    }

    /// Lanes whose limbs below the top one have up to `bits` bits that look
    /// random, and whose top limb has up to `top_bits`.
    fn vectors(count: usize, bits: u32, top_bits: u32, seed: u64) -> Vec<model::Vector> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        (0..count)
            .map(|index| {
                let mut limbs = [[0u64; LANES]; LIMBS];
                for (i, limb) in limbs.iter_mut().enumerate() {
                    let bits = if i + 1 < LIMBS { bits } else { top_bits };
                    for lane in limb.iter_mut() {
                        *lane = match (index + i) % 7 {
                            // The extremes, here and there.
                            0 => (1u64 << bits) - 1,
                            1 => 0,
                            _ => next() >> (64 - bits),
                        };
                    }
                }
                model::Vector(limbs)
            })
            .collect()
    }

    /// The bits, written out a second time: bits 26 to 28 of ECX for XSAVE,
    /// its use by the operating system and AVX; bits 16 and 21 of EBX for
    /// AVX-512F and AVX-512 IFMA; bits 1, 2, 5, 6 and 7 of XCR0 for the state
    /// of SSE, of AVX, of the mask registers and of the two parts of the
    /// 512-bit registers. The lanes take every one of them, and no other.
    #[test]
    fn the_lanes_take_every_bit_that_is_asked_for() {
        let (ecx, ebx, xcr0) = (0x1c00_0000_u32, 0x0021_0000_u32, 0xe6_u64);
        assert_eq!(
            (XSAVE_OSXSAVE_AVX, AVX512_F_IFMA, REQUIRED_XCR0),
            (ecx, ebx, xcr0)
        );
        assert!(has_lanes(ecx, ebx, xcr0));
        assert!(has_lanes(u32::MAX, u32::MAX, u64::MAX));
        for bit in 0..64 {
            let without = |bits: u64| bits & !(1 << bit);
            assert_eq!(
                has_lanes(without(ecx.into()) as u32, ebx, xcr0),
                u64::from(ecx) >> bit & 1 == 0
            );
            assert_eq!(
                has_lanes(ecx, without(ebx.into()) as u32, xcr0),
                u64::from(ebx) >> bit & 1 == 0
            );
            assert_eq!(has_lanes(ecx, ebx, without(xcr0)), xcr0 >> bit & 1 == 0);
        }
    }

    #[test]
    fn the_cpu_is_asked_as_the_standard_library_asks() {
        assert_eq!(
            Cpu::detect().is_some(),
            std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512ifma")
        );
    }

    /// Each operation gives the limbs that the model gives, for operands as
    /// wide as the operation allows.
    #[test]
    fn every_operation_gives_the_limbs_of_the_model() {
        let Some(cpu) = cpu() else {
            return;
        };
        // SAFETY: there is a `Cpu`, so the CPU has what the function enables.
        unsafe { check_every_operation(cpu) }
    }

    #[target_feature(enable = "avx512f,avx512ifma")]
    fn check_every_operation(cpu: Cpu) {
        // Words of every kind, integers that are no field elements among
        // them.
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for round in 0..64 {
            let words: Words = core::array::from_fn(|_| {
                core::array::from_fn(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    match round {
                        0 => u64::MAX,
                        1 => 0,
                        _ => state,
                    }
                })
            });
            let read = model::Vector::from_words((), &words);
            assert_eq!(to_model(&from_words(&words)), read);
            assert_eq!(to_words(&from_model(cpu, &read)), words);
        }

        // Normalized lanes below `2^381`, `2^384`, `2^400` and `2^410`. The
        // first are what the biases cover, one of them or two added up.
        let small = vectors(48, 52, 17, 1);
        let narrow = vectors(48, 52, 20, 2);
        let shiftable = vectors(48, 52, 36, 3);
        let normalized = vectors(48, 52, 46, 4);
        // Limbs of up to 62 bits, in lanes that fit 416 bits once carried.
        let wide = vectors(48, 62, 51, 5);

        for (i, a) in normalized.iter().enumerate() {
            let b = &normalized[(i + 5) % normalized.len()];
            let (va, vb) = (from_model(cpu, a), from_model(cpu, b));
            assert!(is_normalized(&va));
            assert_eq!(to_model(&mul(&va, &vb)), a.mul(b));
            assert_eq!(to_model(&mul(&va, &va)), a.mul(a));
            assert_eq!(to_model(&add(&va, &vb)), a.add(b));
            for multiple in [&P, &TWICE_P] {
                assert_eq!(to_model(&reduce(&va, multiple)), a.reduce(multiple));
            }

            let (c, d) = (&small[i], &small[(i + 11) % small.len()]);
            let (vc, vd) = (from_model(cpu, c), from_model(cpu, d));
            assert_eq!(to_model(&sub(&va, &vc, &BIAS_2P)), a.sub(c, &BIAS_2P));
            assert_eq!(
                to_model(&sub(&va, &add(&vc, &vd), &BIAS_3P)),
                a.sub(&c.add(d), &BIAS_3P)
            );

            let e = &narrow[i];
            let ve = from_model(cpu, e);
            assert_eq!(to_model(&from_words(&to_words(&ve))), *e);
            for multiple in [&P, &TWICE_P] {
                assert_eq!(to_model(&reduce(&ve, multiple)), e.reduce(multiple));
            }

            let f = &shiftable[i];
            assert_eq!(to_model(&shl16(&from_model(cpu, f))), f.shl16());

            let g = &wide[i];
            let vg = from_model(cpu, g);
            assert_eq!(is_normalized(&vg), g.is_normalized());
            assert_eq!(to_model(&normalize(&vg)), g.normalize());
        }

        // The multiples of the modulus themselves, and what is next to them.
        for multiple in [P, TWICE_P] {
            for nudge in [-1i64, 0, 1] {
                let mut limbs = multiple;
                limbs[0] = limbs[0].wrapping_add_signed(nudge);
                let lanes = model::Vector::from_lanes(|_| limbs);
                let vector = from_model(cpu, &lanes);
                for by in [&P, &TWICE_P] {
                    assert_eq!(to_model(&reduce(&vector, by)), lanes.reduce(by));
                }
            }
        }
    }

    /// A level added in these lanes leaves every point as the model leaves
    /// it, whatever the number of pairs is to the eight of a batch.
    #[test]
    fn a_level_is_what_the_model_makes_of_it() {
        if cpu().is_none() {
            return;
        }
        let coordinates = elements(601, 6);
        let shapes: [&[usize]; 6] = [
            &[2],
            &[3, 0, 1, 2, 5],
            &[17, 2],
            &[254, 3],
            &[259, 0, 7, 1],
            &[9, 542, 2, 2, 2, 11, 767],
        ];
        for lens in shapes {
            let (points, starts, lens) = buckets(lens, &coordinates);

            let (mut expected, mut expected_lens) = (points.clone(), lens.clone());
            let mut scratch = Scratch::<model::Vector>::default();
            assert!(lanes::add_pairs(
                (),
                &mut expected,
                &starts,
                &mut expected_lens,
                &mut scratch
            ));

            let (mut actual, mut actual_lens) = (points.clone(), lens.clone());
            let mut scratch = Scratch::<Vector>::default();
            assert!(add_pairs_if_available(
                &mut actual,
                &starts,
                &mut actual_lens,
                &mut scratch
            ));
            assert_eq!((actual, actual_lens), (expected, expected_lens));

            // A pair with one `x` is declined here as it is there.
            let (mut same, mut same_lens) = (points.clone(), lens.clone());
            let bucket = lens.iter().position(|&len| len >= 2).unwrap();
            let first = starts[bucket];
            same[first + 1].0 = same[first].0;
            let before = same.clone();
            assert!(!add_pairs_if_available(
                &mut same,
                &starts,
                &mut same_lens,
                &mut scratch
            ));
            assert_eq!((same, same_lens), (before, lens));
        }
    }
}
