//! A library for working with pairing-friendly curves.

#![no_std]
// `clippy` is a code linting tool for improving code quality by catching
// common mistakes or strange code patterns. If the `cargo-clippy` feature
// is provided, all compiler warnings are prohibited.
// Catch documentation errors caused by code changes.
#![deny(rustdoc::broken_intra_doc_links)]
// Force public structures to implement Debug
#![deny(missing_debug_implementations)]

// Re-export group to make version-matching easier.
pub use group;

use core::ops::{Add, AddAssign, Mul};
use group::{
    Curve, Group, GroupOps, GroupOpsOwned, ScalarMul, ScalarMulOwned, UncompressedEncoding,
    ff::PrimeField,
    prime::{PrimeCurve, PrimeCurveAffine},
};

/// An "engine" is a collection of types (fields, elliptic curve groups, etc.)
/// with well-defined relationships. In particular, the G1/G2 curve groups are
/// of prime order `r`, and are equipped with a bilinear pairing function.
pub trait Engine: Sized + 'static + Clone + Sync + Send + core::fmt::Debug {
    /// This is the scalar field of the engine's groups.
    type Fr: PrimeField;

    /// The projective representation of an element in G1.
    type G1: PrimeCurve<Scalar = Self::Fr, Affine = Self::G1Affine>
        + From<Self::G1Affine>
        + GroupOps<Self::G1Affine>
        + GroupOpsOwned<Self::G1Affine>
        + ScalarMul<Self::Fr>
        + ScalarMulOwned<Self::Fr>;

    /// The affine representation of an element in G1.
    type G1Affine: PairingCurveAffine<
            Scalar = Self::Fr,
            Curve = Self::G1,
            Pair = Self::G2Affine,
            PairingResult = Self::Gt,
        > + From<Self::G1>
        + Mul<Self::Fr, Output = Self::G1>
        + for<'a> Mul<&'a Self::Fr, Output = Self::G1>;

    /// The projective representation of an element in G2.
    type G2: PrimeCurve<Scalar = Self::Fr, Affine = Self::G2Affine>
        + From<Self::G2Affine>
        + GroupOps<Self::G2Affine>
        + GroupOpsOwned<Self::G2Affine>
        + ScalarMul<Self::Fr>
        + ScalarMulOwned<Self::Fr>;

    /// The affine representation of an element in G2.
    type G2Affine: PairingCurveAffine<
            Scalar = Self::Fr,
            Curve = Self::G2,
            Pair = Self::G1Affine,
            PairingResult = Self::Gt,
        > + From<Self::G2>
        + Mul<Self::Fr, Output = Self::G2>
        + for<'a> Mul<&'a Self::Fr, Output = Self::G2>;

    /// The extension field that hosts the target group of the pairing.
    type Gt: Group<Scalar = Self::Fr> + ScalarMul<Self::Fr> + ScalarMulOwned<Self::Fr>;

    /// Invoke the pairing function `G1 x G2 -> Gt` without the use of precomputation and
    /// other optimizations.
    fn pairing(p: &Self::G1Affine, q: &Self::G2Affine) -> Self::Gt;

    /// Converts a G1 point to affine form. Implementations may use inversion
    /// whose timing depends on the complete projective representation, which
    /// can carry information beyond the affine point. The caller must accept
    /// that timing behavior. The default uses [`Curve::to_affine`].
    fn g1_to_affine_vartime(point: &Self::G1) -> Self::G1Affine {
        point.to_affine()
    }

    /// Converts a G2 point to affine form. Implementations may use inversion
    /// whose timing depends on the complete projective representation, which
    /// can carry information beyond the affine point. The caller must accept
    /// that timing behavior. The default uses [`Curve::to_affine`].
    fn g2_to_affine_vartime(point: &Self::G2) -> Self::G2Affine {
        point.to_affine()
    }

    /// Adds G1 bases to buckets, as a multi-scalar multiplication does for
    /// each window of its scalars: `bases[i]` is added to
    /// `buckets[digits[i] - 1]` if `digits[i]` is positive, subtracted from
    /// `buckets[-digits[i] - 1]` if it is negative, and left out if it is
    /// zero.
    ///
    /// Implementations may take time that depends on the bases, on the digits
    /// and on what the buckets hold. The caller must accept that timing
    /// behavior. The default adds or subtracts one base at a time.
    ///
    /// # Panics
    ///
    /// Panics if the bases and the digits differ in number, or if the
    /// magnitude of a digit is greater than the number of buckets.
    fn g1_add_to_buckets_vartime(
        buckets: &mut [Self::G1],
        bases: &[Self::G1Affine],
        digits: &[i32],
    ) {
        add_to_buckets(buckets, bases, digits)
    }

    /// Adds G2 bases to buckets: [`Engine::g1_add_to_buckets_vartime`] for
    /// G2, with the same timing behavior and the same panics.
    fn g2_add_to_buckets_vartime(
        buckets: &mut [Self::G2],
        bases: &[Self::G2Affine],
        digits: &[i32],
    ) {
        add_to_buckets(buckets, bases, digits)
    }

    /// How many G1 bases [`Engine::g1_add_to_buckets_vartime`] adds to
    /// buckets in about the time that one addition in G1 takes. A
    /// multi-scalar multiplication adds its buckets up with additions in G1,
    /// so it weighs a bucket against a base by this number when it chooses
    /// how many buckets to have.
    ///
    /// The default is 1, for the default of one base at a time.
    fn g1_bases_per_addition() -> u32 {
        1
    }

    /// How many G2 bases [`Engine::g2_add_to_buckets_vartime`] adds to
    /// buckets in about the time that one addition in G2 takes:
    /// [`Engine::g1_bases_per_addition`] for G2.
    fn g2_bases_per_addition() -> u32 {
        1
    }
}

/// Adds each base to the bucket of its digit's magnitude, or subtracts it if
/// the digit is negative.
fn add_to_buckets<G: PrimeCurve>(buckets: &mut [G], bases: &[G::Affine], digits: &[i32]) {
    assert_eq!(bases.len(), digits.len());
    for (base, &digit) in bases.iter().zip(digits) {
        let Some(bucket) = (digit.unsigned_abs() as usize).checked_sub(1) else {
            continue;
        };
        if digit > 0 {
            buckets[bucket] += base;
        } else {
            buckets[bucket] -= base;
        }
    }
}

/// Affine representation of an elliptic curve point that can be used
/// to perform pairings.
pub trait PairingCurveAffine: PrimeCurveAffine + UncompressedEncoding {
    type Pair: PairingCurveAffine<Pair = Self>;
    type PairingResult: Group;

    /// Perform a pairing
    fn pairing_with(&self, other: &Self::Pair) -> Self::PairingResult;
}

/// An engine that can compute sums of pairings in an efficient way.
pub trait MultiMillerLoop: Engine {
    /// The prepared form of `Self::G2Affine`.
    type G2Prepared: Clone + Send + Sync + From<Self::G2Affine>;

    /// Prepare a G2 point for repeated use across Miller loops.
    ///
    /// Implementations may spend more time here to speed up each later loop.
    /// The default uses ordinary G2 preparation. The raw Miller loop result
    /// may differ from ordinary preparation, but final exponentiation must
    /// produce the same pairing result. Implementations may be variable time
    /// in `q`; use this for public points.
    fn prepare_reusable_g2(q: Self::G2Affine) -> Self::G2Prepared {
        q.into()
    }

    /// The type returned by `Engine::miller_loop`.
    type Result: MillerLoopResult<Gt = Self::Gt>;

    /// Computes $$\sum_{i=1}^n \textbf{ML}(a_i, b_i)$$ given a series of terms
    /// $$(a_1, b_1), (a_2, b_2), ..., (a_n, b_n).$$
    fn multi_miller_loop(terms: &[(&Self::G1Affine, &Self::G2Prepared)]) -> Self::Result;
}

/// Represents results of a Miller loop, one of the most expensive portions of the pairing
/// function.
///
/// `MillerLoopResult`s cannot be compared with each other until
/// [`MillerLoopResult::final_exponentiation`] is called, which is also expensive.
pub trait MillerLoopResult:
    Clone
    + Copy
    + Default
    + core::fmt::Debug
    + Send
    + Sync
    + Add<Output = Self>
    + for<'a> Add<&'a Self, Output = Self>
    + AddAssign
    + for<'a> AddAssign<&'a Self>
{
    /// The extension field that hosts the target group of the pairing.
    type Gt: Group;

    /// This performs a "final exponentiation" routine to convert the result of a Miller
    /// loop into an element of [`MillerLoopResult::Gt`], so that it can be compared with
    /// other elements of `Gt`.
    fn final_exponentiation(&self) -> Self::Gt;
}
