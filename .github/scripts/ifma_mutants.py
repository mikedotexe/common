#!/usr/bin/env python3
"""Deliberate defects in the AVX-512 IFMA kernel and the code built on it.

usage: ifma_mutants.py list
       ifma_mutants.py apply NAME

Each mutant changes one line of the kernel, of the batch normalization or of
the eight-lane point additions into something that still compiles and is
wrong. The fork's benchmark workflow applies them one at a time and requires
the IFMA tests to fail on each, which shows that the tests would notice such a
defect.
"""

import pathlib
import sys

KERNEL = "crates/bls12_381/src/x86_64_ifma.rs"
G1 = "crates/bls12_381/src/g1.rs"
LANES = "crates/bls12_381/src/g1/avx512ifma.rs"

# name: (file, the text to replace, its replacement). The text must occur once.
MUTANTS = {
    # The Montgomery constant.
    "neg-inv": (
        KERNEL,
        "const NEG_INV: u64 = INV & MASK;",
        "const NEG_INV: u64 = (INV ^ 4) & MASK;",
    ),
    # The wrong half of a partial product.
    "product-high-half": (
        KERNEL,
        "t[$i + j + 1] = _mm512_madd52hi_epu64(t[$i + j + 1], a[$i], b[j]);",
        "t[$i + j + 1] = _mm512_madd52lo_epu64(t[$i + j + 1], a[$i], b[j]);",
    ),
    # The carry out of a cleared column.
    "reduction-carry": (
        KERNEL,
        "t[$i + 1] = _mm512_add_epi64(t[$i + 1], _mm512_srli_epi64::<52>(t[$i]));",
        "let _ = _mm512_srli_epi64::<52>(t[$i]);",
    ),
    # The carries of the final normalization.
    "final-carry": (
        KERNEL,
        "            carry = _mm512_srli_epi64::<52>(column);",
        "            carry = _mm512_srli_epi64::<63>(column);",
    ),
    # Which lanes the canonical reduction subtracts from.
    "reduce-mask": (
        KERNEL,
        "let at_least_p = _mm512_cmpeq_epi64_mask(borrow, zero);",
        "let at_least_p = _mm512_cmpneq_epi64_mask(borrow, zero);",
    ),
    # The borrow between limbs of the canonical reduction.
    "reduce-borrow": (
        KERNEL,
        "            borrow = _mm512_srli_epi64::<63>(limb);",
        "            borrow = _mm512_srli_epi64::<63>(_mm512_and_si512(limb, mask));",
    ),
    # One shift of the 6x64 to 8x52 conversion, and one of its inverse.
    "load-shift": (
        KERNEL,
        "_mm512_slli_epi64::<12>(s[1])",
        "_mm512_slli_epi64::<13>(s[1])",
    ),
    "store-shift": (
        KERNEL,
        "_mm512_srli_epi64::<12>(l[1])",
        "_mm512_srli_epi64::<13>(l[1])",
    ),
    # A lane is zero only if all eight limbs are.
    "zero-test-skips-a-limb": (
        KERNEL,
        "for limb in &self.0[1..] {",
        "for limb in &self.0[2..] {",
    ),
    "zero-test-inverted": (
        KERNEL,
        "let is_zero = _mm512_cmpeq_epi64_mask(any, _mm512_setzero_si512());",
        "let is_zero = _mm512_cmpneq_epi64_mask(any, _mm512_setzero_si512());",
    ),
    # An identity must not enter the product chain, in either direction.
    "forward-identity": (
        G1,
        "            let z = load_lanes(p, |p| &p.z, &one).zero_to(&ones);\n            for",
        "            let z = load_lanes(p, |p| &p.z, &one);\n            for",
    ),
    "backward-identity": (
        G1,
        "                let z = load_lanes(p, |p| &p.z, &one).zero_to(&ones);\n                let zinv",
        "                let z = load_lanes(p, |p| &p.z, &one);\n                let zinv",
    ),
    # An identity must come out as the affine identity.
    "identity-output": (
        G1,
        "*q = G1Affine::conditional_select(&affine, &G1Affine::identity(), p.is_identity());",
        "*q = G1Affine::conditional_select(&affine, &G1Affine::identity(), Choice::from(0u8) & p.is_identity());",
    ),
    # The factors of 2^32 between the two Montgomery radices.
    "first-chunk": (
        G1,
        "acc = if i == 0 { z } else { acc.mul(&z) };",
        "acc = acc.mul(&z);",
    ),
    "inversion-bridge": (
        G1,
        "let mut acc = invert_lanes(&acc.mul(&ones));",
        "let mut acc = invert_lanes(&acc);",
    ),
    # The shared scalar inversion: each lane's inverse, from the others' products.
    "lane-inverse-prefix": (
        G1,
        "        *inverse = acc * prefix;",
        "        *inverse = acc * value;",
    ),
    "lane-inverse-step": (
        G1,
        "        *inverse = acc * prefix;\n        acc *= value;",
        "        *inverse = acc * prefix;\n        acc *= prefix;",
    ),
    # A product at or above the modulus must be reduced before it is stored.
    "output-reduction-x": (
        G1,
        "let x = load_lanes(p, |p| &p.x, &one).mul(&zinv).reduce().store();",
        "let x = load_lanes(p, |p| &p.x, &one).mul(&zinv).store();",
    ),
    "output-reduction-y": (
        G1,
        "let y = load_lanes(p, |p| &p.y, &one).mul(&zinv).reduce().store();",
        "let y = load_lanes(p, |p| &p.y, &one).mul(&zinv).store();",
    ),
    # The running inverse must drop each chunk's own z-coordinates.
    "backward-step": (
        G1,
        "                acc = acc.mul(&z);\n                zinv",
        "                acc = acc.mul(&prefix);\n                let _ = z;\n                zinv",
    ),
    # The multiples of the modulus that keep differences from going negative:
    # the 4 a limb gives up, and what the limb below it gains.
    "bias-borrow": (
        KERNEL,
        "    out[LIMBS - 1] -= 4;",
        "    out[LIMBS - 1] -= 3;",
    ),
    "bias-lend": (
        KERNEL,
        "        out[i] += (1 << 54) - 4;",
        "        out[i] += (1 << 54) - 3;",
    ),
    # The multiplier's unit, and the factor that converts an affine coordinate.
    "unit-constant": (
        KERNEL,
        "Fp::from_raw_unchecked([1 << 32, 0, 0, 0, 0, 0]).mul(&R2).0",
        "Fp::from_raw_unchecked([1 << 33, 0, 0, 0, 0, 0]).mul(&R2).0",
    ),
    "conversion-constant": (
        KERNEL,
        "Fp::from_raw_unchecked([0, 1, 0, 0, 0, 0]).mul(&R2).0",
        "Fp::from_raw_unchecked([0, 2, 0, 0, 0, 0]).mul(&R2).0",
    ),
    # The limb-wise subtraction: its sign, and the bias it needs.
    "sub-sign": (
        KERNEL,
        "*limb = _mm512_sub_epi64(_mm512_add_epi64(*limb, bias), *rhs);",
        "*limb = _mm512_add_epi64(_mm512_add_epi64(*limb, bias), *rhs);",
    ),
    "sub-without-bias": (
        KERNEL,
        "*limb = _mm512_sub_epi64(_mm512_add_epi64(*limb, bias), *rhs);",
        "*limb = _mm512_sub_epi64(*limb, *rhs);",
    ),
    # The small multiples.
    "triple": (
        KERNEL,
        "*limb = _mm512_add_epi64(_mm512_slli_epi64::<1>(*limb), *limb);",
        "*limb = _mm512_slli_epi64::<1>(*limb);",
    ),
    "times-twelve": (
        KERNEL,
        "_mm512_add_epi64(_mm512_slli_epi64::<3>(*limb), _mm512_slli_epi64::<2>(*limb))",
        "_mm512_add_epi64(_mm512_slli_epi64::<3>(*limb), _mm512_slli_epi64::<1>(*limb))",
    ),
    # Carrying a sum back into 52 bits a limb.
    "normalize-carry": (
        KERNEL,
        "            carry = _mm512_srli_epi64::<52>(limb);",
        "            carry = _mm512_srli_epi64::<51>(limb);",
    ),
    "normalize-top-limb": (
        KERNEL,
        "            *out = if i + 1 < LIMBS {",
        "            *out = if i + 2 < LIMBS {",
    ),
    # Which lanes a selection takes from which operand.
    "select-lanes": (
        KERNEL,
        "*limb = _mm512_mask_mov_epi64(*limb, lanes, *set);",
        "*limb = _mm512_mask_mov_epi64(*limb, !lanes, *set);",
    ),
    # Two of the transpose's twenty-four shuffles.
    "transpose-quarters": (
        KERNEL,
        "_mm512_shuffle_i64x2::<0x88>(b[3], b[7]),",
        "_mm512_shuffle_i64x2::<0xdd>(b[3], b[7]),",
    ),
    "transpose-pairs": (
        KERNEL,
        "_mm512_unpackhi_epi64(r[4], r[5]),",
        "_mm512_unpacklo_epi64(r[4], r[5]),",
    ),
    # A coordinate times the unit can still be the modulus or more.
    "canonical-reduction": (
        KERNEL,
        "self.mul(&Self::splat(&ONE)).reduce()",
        "self.mul(&Self::splat(&ONE))",
    ),
    # The point formulas: a bias too small for what is subtracted, a wrong
    # operand, and the curve constant.
    "mixed-bias": (
        LANES,
        "Self::finish(&t0, &t1, &t2, &t3, &t4, &y3, &BIAS_120P)",
        "Self::finish(&t0, &t1, &t2, &t3, &t4, &y3, &BIAS_13P)",
    ),
    "full-bias": (
        LANES,
        "Self::finish(&t0, &t1, &t2, &t3, &t4, &y3, &BIAS_13P)",
        "Self::finish(&t0, &t1, &t2, &t3, &t4, &y3, &BIAS_3P)",
    ),
    "mixed-sum-of-coordinates": (
        LANES,
        "let t3 = rhs.xy.mul(&self.x.add(&self.y).normalize());",
        "let t3 = rhs.x.mul(&self.x.add(&self.y).normalize());",
    ),
    "mixed-cross-term": (
        LANES,
        "let y3 = rhs.x.mul(&self.z).add(&self.x).times12().normalize();",
        "let y3 = rhs.x.mul(&self.z).add(&self.x).triple().normalize();",
    ),
    "mixed-curve-constant": (
        LANES,
        "let t2 = self.z.times12().normalize();",
        "let t2 = self.z.triple().normalize();",
    ),
    "full-curve-constant": (
        LANES,
        "let t2 = t2.times12().normalize();",
        "let t2 = t2.triple().normalize();",
    ),
    "full-cross-term": (
        LANES,
        "let y3 = y3.sub(&t0.add(&t2), &BIAS_3P).times12().normalize();",
        "let y3 = y3.sub(&t0.add(&t1), &BIAS_3P).times12().normalize();",
    ),
    "finish-x": (
        LANES,
        "let x3 = t3.mul(&t1).sub(&t4.mul(y3), &BIAS_2P).normalize();",
        "let x3 = t3.mul(&t1).add(&t4.mul(y3)).normalize();",
    ),
    "finish-z": (
        LANES,
        "let z3 = z3.mul(t4).add(&t0.mul(t3)).normalize();",
        "let z3 = z3.mul(t4).add(&t0.mul(t4)).normalize();",
    ),
    "finish-triple": (
        LANES,
        "let t0 = t0.triple().normalize();",
        "let t0 = t0.add(t0).normalize();",
    ),
    # Adding the point at infinity must change nothing.
    "identity-operand": (
        LANES,
        "sum = Projective8::select(at_infinity, &sum, &sum.add_mixed(&rhs));",
        "sum = sum.add_mixed(&rhs);",
    ),
    # `Fp` must be handed integers below the modulus.
    "stored-coordinates": (
        LANES,
        "let x = self.x.canonical().store();",
        "let x = self.x.store();",
    ),
    # The multi-scalar multiplication: a digit that spans two words, the
    # bucket that is never read, the order and weight of the buckets, the
    # weight of a window, a base at infinity, which window a lane works on,
    # buckets left over from the windows before, and a coordinate read from
    # the wrong place.
    "digit-across-words": (
        LANES,
        "value |= words[word + 1] << (64 - shift);",
        "value |= words[word + 1] << (63 - shift);",
    ),
    "unread-bucket": (
        LANES,
        "for digit in (1..1usize << window_bits).rev() {",
        "for digit in (0..1usize << window_bits).rev() {",
    ),
    "bucket-order": (
        LANES,
        "for digit in (1..1usize << window_bits).rev() {",
        "for digit in 1..1usize << window_bits {",
    ),
    "running-sum": (
        LANES,
        "acc = acc.add(&running);",
        "acc = acc.add(&Projective8::gather(&buckets, &index));",
    ),
    "window-weight": (
        LANES,
        "            for _ in 0..window_bits {\n                total = total.double();",
        "            for _ in 1..window_bits {\n                total = total.double();",
    ),
    "base-at-infinity": (
        LANES,
        "if bool::from(base.is_identity()) {\n                    [0; 4]",
        "if false {\n                    [0; 4]",
    ),
    "lane-window": (
        LANES,
        "(lane << window_bits) | digit(words, group + lane, window_bits)",
        "(lane << window_bits) | digit(words, group, window_bits)",
    ),
    "stale-buckets": (
        LANES,
        "            buckets.fill(IDENTITY);",
        "            buckets[..1].fill(IDENTITY);",
    ),
    "gathered-coordinate": (
        LANES,
        "z: Vector::from_limbs(core::array::from_fn(|lane| &buckets[index[lane]].0[2])),",
        "z: Vector::from_limbs(core::array::from_fn(|lane| &buckets[index[lane]].0[1])),",
    ),
}


def main() -> int:
    if sys.argv[1:] == ["list"]:
        print("\n".join(MUTANTS))
        return 0
    if len(sys.argv) == 3 and sys.argv[1] == "apply" and sys.argv[2] in MUTANTS:
        file, old, new = MUTANTS[sys.argv[2]]
        path = pathlib.Path(file)
        source = path.read_text()
        if source.count(old) != 1:
            print(f"{sys.argv[2]}: expected one occurrence in {file}, found {source.count(old)}", file=sys.stderr)
            return 1
        path.write_text(source.replace(old, new))
        return 0
    print(__doc__, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
