#!/usr/bin/env python3
"""Checks that the tests fail on deliberate defects in the eight-lane bucket sums of G1.

usage: ifma_buckets_mutants.py list [GROUP]
       ifma_buckets_mutants.py check WORKTREE
       ifma_buckets_mutants.py apply WORKTREE NUMBER
       ifma_buckets_mutants.py run WORKTREE TARGET_DIR GROUP [--part K/N] [--named TEXT] [--seconds S]
                                   [-- RUNNER ...]

Each defect is one small edit of one file. `run` applies each defect of a group in turn, builds the tests of
`zakura-bls12-381`, runs the ones named `buckets` and restores the file. A defect that no test catches is
reported and makes the exit status 1. With a RUNNER (an emulator, say) the test executable is run under it.
`--part K/N` takes every Nth defect of the group, starting with the Kth, so that N jobs can share a group,
and `--named TEXT` only those with TEXT in their names.

Tests that have not ended after S seconds (300 unless given) are stopped. The defects listed in `ENDLESS`
make the halving go on for ever, so for them that counts as caught even if no test failed first. For any
other defect it does not.

The groups:

- `portable`: the level that the lanes add, its constants, the model of the kernel that the tests compare
  with, and the hook that calls the level. Any machine catches these, since the level runs in the model.
- `kernel`: the AVX-512 IFMA instructions and the detection. Only a CPU with AVX-512 IFMA, or an emulator of
  one, runs the tests that catch these.
- `halving`: the sorting of the bases into buckets, the level that adds one pair at a time, and the setting
  aside of pairs whose points share an `x`. Any machine catches these.

Edits that change speed and not results are not here, because no test of results can see them: how many
batches are laid out at a time, the early return for two points with one `x` (the inversion would refuse
the level anyway), and which pair fills the lanes that the last batch has no pair for (what those lanes
make is not written anywhere).
"""
import json
import os
import pathlib
import signal
import subprocess
import sys

LANES = "crates/bls12_381/src/buckets/lanes.rs"
KERNEL = "crates/bls12_381/src/buckets/avx512ifma.rs"
BUCKETS = "crates/bls12_381/src/buckets.rs"
G1 = "crates/bls12_381/src/g1.rs"
G2 = "crates/bls12_381/src/g2.rs"
PAIRINGS = "crates/bls12_381/src/pairings.rs"

PORTABLE = [
    # Where the pairs are, and where their sums go.
    ("a sum is written one place along", LANES,
     "            pairs.push((start + 2 * pair, start + pair));\n",
     "            pairs.push((start + 2 * pair, start + pair + 1));\n"),
    ("a pair starts one point along", LANES,
     "            pairs.push((start + 2 * pair, start + pair));\n",
     "            pairs.push((start + 2 * pair + 1, start + pair));\n"),
    ("the last pair of a bucket is left out", LANES,
     "        for pair in 0..len / 2 {\n            pairs.push(",
     "        for pair in 0..(len / 2).saturating_sub(1) {\n            pairs.push("),
    ("the products run from the first block on", LANES,
     "    for group in pairs.chunks(LANES * BLOCK).rev() {\n",
     "    for group in pairs.chunks(LANES * BLOCK) {\n"),
    ("the products run from the first batch of a block on", LANES,
     "        for Batch([x1, _, x2, _]) in laid_out.iter().rev() {\n",
     "        for Batch([x1, _, x2, _]) in laid_out.iter() {\n"),
    ("x1 is laid out in the lanes backwards, for the products", LANES,
     "                lay_out(x1s, lane, x1);\n                lay_out(x2s, lane, x2);\n            }\n        }\n"
     "        for Batch([x1, _, x2, _])",
     "                lay_out(x1s, LANES - 1 - lane, x1);\n                lay_out(x2s, lane, x2);\n            }\n"
     "        }\n        for Batch([x1, _, x2, _])"),
    ("y1 is laid out in the lanes backwards", LANES,
     "                lay_out(y1s, lane, y1);\n", "                lay_out(y1s, LANES - 1 - lane, y1);\n"),
    ("y2 is laid out where y1 belongs", LANES,
     "                lay_out(y1s, lane, y1);\n                lay_out(x2s, lane, x2);\n"
     "                lay_out(y2s, lane, y2);\n",
     "                lay_out(y2s, lane, y1);\n                lay_out(x2s, lane, x2);\n"
     "                lay_out(y1s, lane, y2);\n"),
    # The shared inversion.
    ("the products: the denominator has the wrong sign", LANES,
     "            let (x1, x2) = (V::from_words(cpu, x1), V::from_words(cpu, x2));\n"
     "            let denominator = x2.sub(&x1, &BIAS_2P).normalize();\n",
     "            let (x1, x2) = (V::from_words(cpu, x1), V::from_words(cpu, x2));\n"
     "            let denominator = x1.sub(&x2, &BIAS_2P).normalize();\n"),
    ("the products are not multiplied together", LANES,
     "                Some(product) => product.mul(&denominator),\n",
     "                Some(_) => denominator,\n"),
    ("the product of everything is that of the last batch", LANES,
     "    let totals = residue_below_4p(&suffixes[batches - 1]).to_words();\n",
     "    let totals = residue_below_4p(&suffixes[0]).to_words();\n"),
    ("the lanes' products are not multiplied together", LANES,
     "        products[lane] = products[lane - 1] * totals[lane];\n",
     "        products[lane] = totals[lane];\n"),
    ("the inverse is not scaled for the lanes", LANES,
     "    let mut inverse = inverse * TWO_48;\n", "    let mut inverse = inverse;\n"),
    ("a lane's inverse takes the product up to itself", LANES,
     "            inverse * products[lane - 1]\n", "            inverse * products[lane]\n"),
    ("a lane's own product stays in the inverse", LANES,
     "        inverse *= totals[lane];\n", "        let _ = totals[lane];\n"),
    ("the lanes take their inverses backwards", LANES,
     "    let mut inverse = V::from_words(cpu, &words_of(|lane| inverses[lane]));\n",
     "    let mut inverse = V::from_words(cpu, &words_of(|lane| inverses[LANES - 1 - lane]));\n"),
    ("a batch takes its own product for the next one's", LANES,
     "            let inverted = match suffixes[..after].last() {\n",
     "            let inverted = match suffixes[..after + 1].last() {\n"),
    ("a batch leaves its denominators in the inverse", LANES,
     "                    inverse = inverse.mul(&denominator);\n",
     "                    let _ = denominator;\n"),
    ("the additions: the denominator has the wrong sign", LANES,
     "            // the inversion gave for all of them, less this batch.\n"
     "            let denominator = x2.sub(&x1, &BIAS_2P).normalize();\n",
     "            // the inversion gave for all of them, less this batch.\n"
     "            let denominator = x1.sub(&x2, &BIAS_2P).normalize();\n"),
    # The chord.
    ("the numerator has the wrong sign", LANES,
     "            let slope = y2.sub(&y1, &BIAS_2P).normalize().mul(&inverted);\n",
     "            let slope = y1.sub(&y2, &BIAS_2P).normalize().mul(&inverted);\n"),
    ("the slope is not squared", LANES,
     "residue_below_5p(&slope.mul(&slope).sub(", "residue_below_5p(&slope.mul(&inverted).sub("),
    ("x3 = s^2 - x1", LANES,
     ".sub(&x1.add(&x2), &BIAS_3P).normalize());\n", ".sub(&x1, &BIAS_3P).normalize());\n"),
    ("x3 = s^2 - 2 x1", LANES,
     ".sub(&x1.add(&x2), &BIAS_3P).normalize());\n", ".sub(&x1.add(&x1), &BIAS_3P).normalize());\n"),
    ("the slope is not shifted", LANES,
     "                &slope\n                    .shl16()\n                    .mul(",
     "                &slope\n                    .mul("),
    ("y3 = s (x3 - x1) - y1", LANES,
     "                    .mul(&x1.sub(&x3, &BIAS_2P).normalize())\n",
     "                    .mul(&x3.sub(&x1, &BIAS_2P).normalize())\n"),
    ("y3 = s (x2 - x3) - y1", LANES,
     "                    .mul(&x1.sub(&x3, &BIAS_2P).normalize())\n",
     "                    .mul(&x2.sub(&x3, &BIAS_2P).normalize())\n"),
    ("y3 = s (x1 - x3) - y2", LANES,
     "                    .sub(&y1, &BIAS_2P)\n                    .normalize(),\n",
     "                    .sub(&y2, &BIAS_2P)\n                    .normalize(),\n"),
    ("y3 = s (x1 - x3) + y1", LANES,
     "                    .sub(&y1, &BIAS_2P)\n                    .normalize(),\n",
     "                    .add(&y1)\n                    .normalize(),\n"),
    # Writing the sums.
    ("the sums are written to the lanes backwards", LANES,
     "                points[sum] = (element_of(&x3, lane), element_of(&y3, lane));\n",
     "                points[sum] = (element_of(&x3, LANES - 1 - lane), element_of(&y3, LANES - 1 - lane));\n"),
    ("the coordinates of a sum are swapped", LANES,
     "                points[sum] = (element_of(&x3, lane), element_of(&y3, lane));\n",
     "                points[sum] = (element_of(&y3, lane), element_of(&x3, lane));\n"),
    ("the sums of a batch go where the next batch's belong", LANES,
     "            for (lane, &(_, sum)) in group[LANES * batch..].iter().take(LANES).enumerate() {\n",
     "            for (lane, &(_, sum)) in group[LANES * batch..].iter().skip(LANES).take(LANES).enumerate() {\n"),
    ("the last lane of a batch is not written", LANES,
     "            for (lane, &(_, sum)) in group[LANES * batch..].iter().take(LANES).enumerate() {\n",
     "            for (lane, &(_, sum)) in group[LANES * batch..].iter().take(LANES - 1).enumerate() {\n"),
    ("a bucket's odd point is not moved after its sums", LANES,
     "        if *len % 2 == 1 {\n            points[start + sums] = points[start + *len - 1];\n        }\n",
     "        let _ = start;\n"),
    ("a bucket's odd point is dropped", LANES, "        *len -= sums;\n", "        *len = sums;\n"),
    ("a bucket keeps its length", LANES, "        *len -= sums;\n    }\n    true\n", "        let _ = sums;\n    }\n    true\n"),
    ("a level with no pairs is said to be added", LANES,
     "    let Some(&last) = pairs.last() else {\n        return false;\n    };\n",
     "    let Some(&last) = pairs.last() else {\n        return true;\n    };\n"),
    # Residues.
    ("below 4p: 2p is not taken off", LANES,
     "fn residue_below_4p<V: Lanes>(lanes: &V) -> V {\n    lanes.reduce(&TWICE_P).reduce(&P)\n",
     "fn residue_below_4p<V: Lanes>(lanes: &V) -> V {\n    lanes.reduce(&P)\n"),
    ("below 4p: p is not taken off", LANES,
     "fn residue_below_4p<V: Lanes>(lanes: &V) -> V {\n    lanes.reduce(&TWICE_P).reduce(&P)\n",
     "fn residue_below_4p<V: Lanes>(lanes: &V) -> V {\n    lanes.reduce(&TWICE_P)\n"),
    ("below 5p: p is taken off once", LANES,
     "    lanes.reduce(&TWICE_P).reduce(&P).reduce(&P)\n", "    lanes.reduce(&TWICE_P).reduce(&P)\n"),
    ("below 5p: 2p is not taken off", LANES,
     "    lanes.reduce(&TWICE_P).reduce(&P).reduce(&P)\n", "    lanes.reduce(&P).reduce(&P)\n"),
    # Constants.
    ("twice the modulus is three times it", LANES,
     "pub(super) const TWICE_P: Limbs = times_p(2);\n", "pub(super) const TWICE_P: Limbs = times_p(3);\n"),
    ("the inverse is scaled by 2^47", LANES,
     "const TWO_48: Fp = Fp::from_raw_unchecked([1 << 48, 0, 0, 0, 0, 0]).mul(&R2);\n",
     "const TWO_48: Fp = Fp::from_raw_unchecked([1 << 47, 0, 0, 0, 0, 0]).mul(&R2);\n"),
    ("the bias of 2p is that of 3p less one limb's worth", LANES,
     "    out[0] += 1 << 54;\n", "    out[0] += 1 << 53;\n"),
    ("a bias takes 2 from each limb above", LANES,
     "        out[i] += (1 << 54) - 4;\n", "        out[i] += (1 << 54) - 2;\n"),
    ("a limb has 51 bits where the modulus is converted", LANES,
     "        out[i] = v & MASK;\n        i += 1;\n    }\n    out\n}\n\n/// `multiple * p`, normalized.",
     "        out[i] = v & (MASK >> 1);\n        i += 1;\n    }\n    out\n}\n\n/// `multiple * p`, normalized."),
    # The model, which is what the kernel is held to.
    ("model: the second limb is read one bit along", LANES,
     "                    ((s[0] >> 52) | (s[1] << 12)) & MASK,\n",
     "                    ((s[0] >> 52) | (s[1] << 13)) & MASK,\n"),
    ("model: the top limb is read one bit along", LANES,
     "                    s[5] >> 44,\n                ]\n", "                    s[5] >> 45,\n                ]\n"),
    ("model: the last word is written without the top limb", LANES,
     "                    (l[6] >> 8) | (l[7] << 44),\n", "                    l[6] >> 8,\n"),
    ("model: a carry is taken above 53 bits", LANES,
     "                    let sum = *limb + carry;\n                    carry = sum >> 52;\n",
     "                    let sum = *limb + carry;\n                    carry = sum >> 53;\n"),
    ("model: a lane that is too small is the one reduced", LANES,
     "                if borrow == 0 { difference } else { limbs }\n",
     "                if borrow != 0 { difference } else { limbs }\n"),
    ("model: the borrow of a reduction is not passed on", LANES,
     "                    let limb = limbs[i].wrapping_sub(multiple[i]).wrapping_sub(borrow);\n",
     "                    let limb = limbs[i].wrapping_sub(multiple[i]);\n"),
    ("model: the shift is by 15 bits", LANES,
     "                    ((limbs[i] << 16) & MASK) | low\n", "                    ((limbs[i] << 15) & MASK) | low\n"),
    ("model: the shift drops what a limb hands up", LANES,
     "                    let low = if i == 0 { 0 } else { limbs[i - 1] >> 36 };\n",
     "                    let low = if i <= 1 { 0 } else { limbs[i - 1] >> 36 };\n"),
    ("model: the high halves of the product go one column down", LANES,
     "                        t[i + j + 1] = madd52hi(t[i + j + 1], a[i], b[j]);\n",
     "                        t[i + j] = madd52hi(t[i + j], a[i], b[j]);\n"),
    ("model: the reduction does not carry a column up", LANES,
     "                    t[i + 1] += t[i] >> 52;\n", "                    let _ = t[i] >> 52;\n"),
    ("model: the low half of a product is 51 bits", LANES,
     "        sum.checked_add(product as u64 & MASK)\n", "        sum.checked_add(product as u64 & (MASK >> 1))\n"),
    # The hook.
    ("the lanes are never asked", BUCKETS,
     "        if F::add_pairs(points, starts, lens, scratch) {\n            continue;\n        }\n",
     "        let _ = &scratch;\n"),
    ("a level that the lanes added is added again one pair at a time, as if it had not been", BUCKETS,
     "    fn add_pairs(\n        points: &mut [(Self, Self)],\n        starts: &[usize],\n        lens: &mut [usize],\n"
     "        scratch: &mut Self::Scratch,\n    ) -> bool {\n        lanes::add_pairs_of_fp(points, starts, lens, scratch)\n",
     "    fn add_pairs(\n        points: &mut [(Self, Self)],\n        starts: &[usize],\n        lens: &mut [usize],\n"
     "        scratch: &mut Self::Scratch,\n    ) -> bool {\n        let before = lens.to_vec();\n"
     "        let added = lanes::add_pairs_of_fp(points, starts, lens, scratch);\n"
     "        lens.copy_from_slice(&before);\n        added && false\n"),
]

KERNEL_MUTANTS = [
    # Reading and writing.
    ("kernel: the second limb is read one bit along", KERNEL,
     "        join(_mm512_srli_epi64::<52>(s[0]), _mm512_slli_epi64::<12>(s[1])),\n",
     "        join(_mm512_srli_epi64::<52>(s[0]), _mm512_slli_epi64::<13>(s[1])),\n"),
    ("kernel: the sixth limb keeps the bits above it", KERNEL,
     "        _mm512_and_si512(_mm512_srli_epi64::<4>(s[4]), mask),\n",
     "        _mm512_srli_epi64::<4>(s[4]),\n"),
    ("kernel: the top limb is read one bit along", KERNEL,
     "        _mm512_srli_epi64::<44>(s[5]),\n    ])\n", "        _mm512_srli_epi64::<45>(s[5]),\n    ])\n"),
    ("kernel: the second word is written one bit along", KERNEL,
     "        _mm512_or_si512(_mm512_srli_epi64::<12>(l[1]), _mm512_slli_epi64::<40>(l[2])),\n",
     "        _mm512_or_si512(_mm512_srli_epi64::<12>(l[1]), _mm512_slli_epi64::<41>(l[2])),\n"),
    ("kernel: the last word is written without the top limb", KERNEL,
     "        _mm512_or_si512(_mm512_srli_epi64::<8>(l[6]), _mm512_slli_epi64::<44>(l[7])),\n",
     "        _mm512_srli_epi64::<8>(l[6]),\n"),
    # Sums and differences.
    ("kernel: a sum is a difference", KERNEL,
     "        *limb = _mm512_add_epi64(*limb, rhs);\n", "        *limb = _mm512_sub_epi64(*limb, rhs);\n"),
    ("kernel: a difference has no bias", KERNEL,
     "        *limb = _mm512_sub_epi64(_mm512_add_epi64(*limb, bias), rhs);\n",
     "        *limb = _mm512_sub_epi64(*limb, rhs);\n"),
    ("kernel: a difference is subtracted from the bias alone", KERNEL,
     "        *limb = _mm512_sub_epi64(_mm512_add_epi64(*limb, bias), rhs);\n",
     "        *limb = _mm512_sub_epi64(bias, rhs);\n"),
    ("kernel: a carry is taken above 53 bits", KERNEL,
     "        let limb = _mm512_add_epi64(limb, carry);\n        carry = _mm512_srli_epi64::<52>(limb);\n",
     "        let limb = _mm512_add_epi64(limb, carry);\n        carry = _mm512_srli_epi64::<53>(limb);\n"),
    ("kernel: a carry is not added to the limb above", KERNEL,
     "        let limb = _mm512_add_epi64(limb, carry);\n        carry = _mm512_srli_epi64::<52>(limb);\n",
     "        let _ = carry;\n        carry = _mm512_srli_epi64::<52>(limb);\n"),
    # Reductions.
    ("kernel: the borrow of a reduction is not passed on", KERNEL,
     "        let limb = _mm512_sub_epi64(limb, borrow);\n        borrow = _mm512_srli_epi64::<63>(limb);\n",
     "        borrow = _mm512_srli_epi64::<63>(limb);\n"),
    ("kernel: a lane that is too small is the one reduced", KERNEL,
     "    let at_least = _mm512_cmpeq_epi64_mask(borrow, zero);\n",
     "    let at_least = _mm512_cmpneq_epi64_mask(borrow, zero);\n"),
    ("kernel: every lane is reduced", KERNEL,
     "    let at_least = _mm512_cmpeq_epi64_mask(borrow, zero);\n", "    let at_least = 0xff;\n    let _ = borrow;\n"),
    ("kernel: a reduced limb keeps its borrowed bits", KERNEL,
     "        difference[i] = _mm512_and_si512(limb, mask);\n", "        difference[i] = limb;\n"),
    # The shift.
    ("kernel: the shift is by 15 bits", KERNEL,
     "        *out = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi64::<16>(limb), mask), low);\n",
     "        *out = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi64::<15>(limb), mask), low);\n"),
    ("kernel: the shift drops what a limb hands up", KERNEL,
     "        low = _mm512_srli_epi64::<36>(limb);\n    }\n", "        low = _mm512_srli_epi64::<37>(limb);\n    }\n"),
    ("kernel: the shift keeps the bits above a limb", KERNEL,
     "        *out = _mm512_or_si512(_mm512_and_si512(_mm512_slli_epi64::<16>(limb), mask), low);\n",
     "        *out = _mm512_or_si512(_mm512_slli_epi64::<16>(limb), low);\n"),
    # The multiplication.
    ("kernel: the high halves of the product go one column down", KERNEL,
     "                t[$i + j + 1] = _mm512_madd52hi_epu64(t[$i + j + 1], a[$i], b[j]);\n",
     "                t[$i + j] = _mm512_madd52hi_epu64(t[$i + j], a[$i], b[j]);\n"),
    ("kernel: the low halves of the product are the high ones", KERNEL,
     "                t[$i + j] = _mm512_madd52lo_epu64(t[$i + j], a[$i], b[j]);\n",
     "                t[$i + j] = _mm512_madd52hi_epu64(t[$i + j], a[$i], b[j]);\n"),
    ("kernel: the last row of the product is left out", KERNEL,
     "    product_row!(6);\n    product_row!(7);\n", "    product_row!(6);\n"),
    ("kernel: the reduction does not carry a column up", KERNEL,
     "            t[$i + 1] = _mm512_add_epi64(t[$i + 1], _mm512_srli_epi64::<52>(t[$i]));\n",
     "            let _ = t[$i];\n"),
    ("kernel: the reduction's multiplier is not negated", KERNEL,
     "    let neg_inv = _mm512_set1_epi64(NEG_INV as i64);\n",
     "    let neg_inv = _mm512_set1_epi64((NEG_INV.wrapping_neg() & MASK) as i64);\n"),
    ("kernel: the last round of the reduction is left out", KERNEL,
     "    reduce_row!(6);\n    reduce_row!(7);\n", "    reduce_row!(6);\n"),
    ("kernel: the reduction adds the high halves one column down", KERNEL,
     "                t[$i + j + 1] = _mm512_madd52hi_epu64(t[$i + j + 1], m, p[j]);\n",
     "                t[$i + j] = _mm512_madd52hi_epu64(t[$i + j], m, p[j]);\n"),
    ("kernel: the result's carries are taken above 53 bits", KERNEL,
     "        let column = _mm512_add_epi64(t[LIMBS + i], carry);\n        carry = _mm512_srli_epi64::<52>(column);\n",
     "        let column = _mm512_add_epi64(t[LIMBS + i], carry);\n        carry = _mm512_srli_epi64::<53>(column);\n"),
    ("kernel: the result starts one column down", KERNEL,
     "        let column = _mm512_add_epi64(t[LIMBS + i], carry);\n",
     "        let column = _mm512_add_epi64(t[LIMBS + i - 1], carry);\n"),
    # Detection.
    ("kernel: AVX-512 IFMA is not asked for", KERNEL,
     "const AVX512_F_IFMA: u32 = (1 << 16) | (1 << 21);\n", "const AVX512_F_IFMA: u32 = 1 << 16;\n"),
    ("kernel: the upper sixteen registers are not asked for", KERNEL,
     "const REQUIRED_XCR0: u64 = (1 << 1) | (1 << 2) | (1 << 5) | (1 << 6) | (1 << 7);\n",
     "const REQUIRED_XCR0: u64 = (1 << 1) | (1 << 2) | (1 << 5) | (1 << 6);\n"),
    ("kernel: the operating system's part is not asked for", KERNEL,
     "        && xcr0 & REQUIRED_XCR0 == REQUIRED_XCR0\n", "        && xcr0 & REQUIRED_XCR0 != 0\n"),
    ("kernel: a CPU with the lanes is said to have none", KERNEL,
     "            known = if ask() { WITH } else { WITHOUT };\n",
     "            known = if ask() { WITHOUT } else { WITHOUT };\n"),
]

# The sorting of the bases and the level that adds one pair at a time: the defects of patch 3's list that
# still find their place, and after them those of the pairs that share an `x`.
HALVING = [
    ('a negative digit adds its base, not the negative', BUCKETS,
     'points[starts[bucket]] = (x, if digit < 0 { -y } else { y });',
     'points[starts[bucket]] = (x, y);'),
    ('a positive digit adds the negative', BUCKETS,
     'points[starts[bucket]] = (x, if digit < 0 { -y } else { y });',
     'points[starts[bucket]] = (x, if digit > 0 { -y } else { y });'),
    ('a digit selects the neighbouring bucket', BUCKETS,
     '    (digit.unsigned_abs() as usize).checked_sub(1)\n',
     '    (digit.unsigned_abs() as usize).checked_sub(1).map(|bucket| bucket ^ 1)\n'),
    ('the digit zero selects the first bucket', BUCKETS,
     '    (digit.unsigned_abs() as usize).checked_sub(1)\n',
     '    Some((digit.unsigned_abs() as usize).saturating_sub(1))\n'),
    ('a base at infinity is counted as a point', BUCKETS,
     '                if base.coordinates().is_some() {\n                    *len += 1;\n                }\n',
     '                let _ = base;\n                *len += 1;\n'),
    ('the points kept from the chunk before are not counted', BUCKETS,
     '        lens.copy_from_slice(&kept_lens);\n',
     '        lens.fill(0);\n'),
    ('the points kept from the chunk before are not laid out', BUCKETS,
     '            for &point in kept_points.by_ref().take(len) {\n                *start -= 1;\n                points[*start] = point;\n            }\n',
     '            for &point in kept_points.by_ref().take(len) {\n                *start -= 1;\n                let _ = point;\n            }\n'),
    ('only one point of a bucket is kept for the next chunk', BUCKETS,
     '            kept.extend_from_slice(&points[start..start + len]);\n            *kept_len = len;\n',
     '            kept.extend_from_slice(&points[start..start + len.min(1)]);\n            *kept_len = len.min(1);\n'),
    ('what is left of a bucket in the end is not added to its sum', BUCKETS,
     '        for &(x, y) in kept_points.by_ref().take(len) {\n            P::add_coordinates(sum, x, y);\n        }\n',
     '        for &(x, y) in kept_points.by_ref().take(len).skip(1) {\n            P::add_coordinates(sum, x, y);\n        }\n'),
    ('chord: the numerator has the wrong sign', BUCKETS,
     '(y2 - y1) * inverse',
     '(y1 - y2) * inverse'),
    ('x of the sum subtracts the first x twice', BUCKETS,
     'let x3 = slope.square() - x1 - x2;',
     'let x3 = slope.square() - x1 - x1;'),
    ('y of the sum subtracts the second y', BUCKETS,
     'let y3 = slope * (x1 - x3) - y1;',
     'let y3 = slope * (x1 - x3) - y2;'),
    ('y of the sum has the wrong sign', BUCKETS,
     'let y3 = slope * (x1 - x3) - y1;',
     'let y3 = slope * (x3 - x1) - y1;'),
    ('an inverse is not divided by the product before it', BUCKETS,
     'inverses[k] = inverse * before;',
     'inverses[k] = inverse;'),
    ('the running inverse is not multiplied by the denominator', BUCKETS,
     '            inverse = inverse * denominators[k];\n',
     ''),
    ('the first inverse takes the first product for one', BUCKETS,
     'let before = if k == 0 { one } else { inverses[k - 1] };',
     'let before = inverses[k.saturating_sub(1)];'),
    ('the product skips a denominator', BUCKETS,
     '                product = product * denominator;\n                denominators.push(denominator);\n',
     '                if denominators.len() != 1 {\n                    product = product * denominator;\n                }\n                denominators.push(denominator);\n'),
    ('too few bases are summed in affine coordinates all the same', BUCKETS,
     '    if bases.len() < 2 * min_pairs {\n        return None;\n    }\n',
     ''),
    ('the fallback adds where it should subtract', BUCKETS,
     '                sums[bucket] -= base;\n',
     '                sums[bucket] += base;\n'),
    ('the fallback never runs', BUCKETS,
     '    if add_in_affine(sums, bases, digits, chunk, P::Coordinate::MIN_PAIRS).is_none() {',
     '    if add_in_affine(sums, bases, digits, chunk, P::Coordinate::MIN_PAIRS).is_none() && sums.is_empty() {'),
    ('the fallback runs after the affine sums as well', BUCKETS,
     '    if add_in_affine(sums, bases, digits, chunk, P::Coordinate::MIN_PAIRS).is_none() {',
     '    if add_in_affine(sums, bases, digits, chunk, P::Coordinate::MIN_PAIRS).is_none() || !sums.is_empty() {'),
    ('bases and digits of different lengths are accepted', BUCKETS,
     '    assert_eq!(bases.len(), digits.len());\n\n    // A chunk has work',
     '\n    // A chunk has work'),
    ('G1: a point replaces the sum it should be added to', G1,
     '        if bool::from(sum.is_identity()) {\n            *sum = G1Projective { x, y, z: Fp::one() };',
     '        if true {\n            *sum = G1Projective { x, y, z: Fp::one() };'),
    ('G1: the point at infinity has coordinates', G1,
     '    fn coordinates(&self) -> Option<(Fp, Fp)> {\n        if bool::from(self.infinity) {',
     '    fn coordinates(&self) -> Option<(Fp, Fp)> {\n        if false {'),
    ('G1: a point is added with its coordinates swapped', G1,
     '            *sum = sum.add_mixed(&G1Affine {\n                x,\n                y,\n',
     '            *sum = sum.add_mixed(&G1Affine {\n                x: y,\n                y: x,\n'),
    ('G2: a point replaces the sum it should be added to', G2,
     '        if bool::from(sum.is_identity()) {\n            *sum = G2Projective {\n                x,\n                y,\n                z: Fp2::one(),',
     '        if true {\n            *sum = G2Projective {\n                x,\n                y,\n                z: Fp2::one(),'),
    ('G2: the point at infinity has coordinates', G2,
     '    fn coordinates(&self) -> Option<(Fp2, Fp2)> {\n        if bool::from(self.infinity) {',
     '    fn coordinates(&self) -> Option<(Fp2, Fp2)> {\n        if false {'),
    ('engine: the G1 buckets are left as they were', PAIRINGS,
     '        G1Projective::add_to_buckets_vartime(buckets, bases, digits)\n',
     '        let _ = (buckets, bases, digits);\n'),
    ('engine: the G2 buckets are left as they were', PAIRINGS,
     '        G2Projective::add_to_buckets_vartime(buckets, bases, digits)\n',
     '        let _ = (buckets, bases, digits);\n'),
    ('chord: the denominator has the wrong sign', BUCKETS,
     '                let denominator = x2 - x1;\n',
     '                let denominator = x1 - x2;\n'),
    ('the odd point of a bucket is dropped', BUCKETS,
     '            *len -= sums;\n',
     '            *len = sums;\n'),
    ('the odd point of a bucket is taken from its front', BUCKETS,
     '                points[start + sums] = points[start + *len - 1];\n',
     '                points[start + sums] = points[start];\n'),
    ('a pair that shares an x is taken for any other', BUCKETS,
     "                if x1 == x2 {\n                    shared_x = true;\n                    break 'level;\n                }\n",
     ''),
    ('a level is added as far as its first pair that shares an x', BUCKETS,
     '                    shared_x = true;\n',
     '                    shared_x = false;\n'),
    ('the pairs that share an x are left in their buckets', BUCKETS,
     '            set_aside(points, starts, lens, aside);\n            continue;\n',
     '            let _ = &aside;\n            continue;\n'),
    ('the halving stops at a level with a pair that shares an x', BUCKETS,
     '            set_aside(points, starts, lens, aside);\n            continue;\n',
     '            set_aside(points, starts, lens, aside);\n            return;\n'),
    ('only the first point of a pair is set aside', BUCKETS,
     '                aside.extend([(bucket, first), (bucket, second)]);\n',
     '                aside.extend([(bucket, first)]);\n'),
    ('only the second point of a pair is set aside', BUCKETS,
     '                aside.extend([(bucket, first), (bucket, second)]);\n',
     '                aside.extend([(bucket, second)]);\n'),
    ('what is set aside is set aside for the first bucket', BUCKETS,
     '                aside.extend([(bucket, first), (bucket, second)]);\n',
     '                aside.extend([(0, first), (0, second)]);\n'),
    ('a point and itself are set aside, a point and its negative are not', BUCKETS,
     '            if first.0 == second.0 {\n                aside.extend(',
     '            if first == second {\n                aside.extend('),
    ('a point and its negative are set aside, a point and itself are not', BUCKETS,
     '            if first.0 == second.0 {\n                aside.extend(',
     '            if first.0 == second.0 && first != second {\n                aside.extend('),
    ('a pair after one set aside does not move up', BUCKETS,
     '                points[start + left] = first;\n                points[start + left + 1] = second;\n',
     ''),
    ('a pair after one set aside moves up one place too few', BUCKETS,
     '                points[start + left] = first;\n                points[start + left + 1] = second;\n',
     '                points[start + left + 1] = first;\n                points[start + left + 2] = second;\n'),
    ('a pair that is kept is counted as one point', BUCKETS,
     '                left += 2;\n',
     '                left += 1;\n'),
    ('the odd point of a bucket is lost when a pair is set aside', BUCKETS,
     '            points[start + left] = points[start + *len - 1];\n            left += 1;\n',
     '            points[start + left] = points[start + *len - 1];\n'),
    ('the odd point of a bucket does not move up when a pair is set aside', BUCKETS,
     '            points[start + left] = points[start + *len - 1];\n            left += 1;\n',
     '            left += 1;\n'),
    ('a bucket is left one point longer when pairs are set aside', BUCKETS,
     '        *len = left;\n',
     '        *len = left + 1;\n'),
    ('what was set aside is not added to its sum', BUCKETS,
     '        for (bucket, (x, y)) in aside.drain(..) {\n            P::add_coordinates(&mut sums[bucket], x, y);\n        }\n',
     '        aside.clear();\n'),
    ('what was set aside is added to the neighbouring sum', BUCKETS,
     '        for (bucket, (x, y)) in aside.drain(..) {\n            P::add_coordinates(&mut sums[bucket], x, y);\n',
     '        for (bucket, (x, y)) in aside.drain(..) {\n            let bucket = (bucket + 1) % sums.len();\n            P::add_coordinates(&mut sums[bucket], x, y);\n'),
    ('what was set aside is added as its negative', BUCKETS,
     '        for (bucket, (x, y)) in aside.drain(..) {\n            P::add_coordinates(&mut sums[bucket], x, y);\n',
     '        for (bucket, (x, y)) in aside.drain(..) {\n            P::add_coordinates(&mut sums[bucket], x, -y);\n'),
    ('what was set aside is added twice', BUCKETS,
     '        for (bucket, (x, y)) in aside.drain(..) {\n            P::add_coordinates(&mut sums[bucket], x, y);\n',
     '        for (bucket, (x, y)) in aside.drain(..) {\n            P::add_coordinates(&mut sums[bucket], x, y);\n            P::add_coordinates(&mut sums[bucket], x, y);\n'),
    ('what was set aside in one chunk is forgotten in the next', BUCKETS,
     '        for (bucket, (x, y)) in aside.drain(..) {\n            P::add_coordinates(&mut sums[bucket], x, y);\n        }\n',
     '        if bases.len() == chunk {\n            aside.clear();\n        }\n        for (bucket, (x, y)) in aside.drain(..) {\n            P::add_coordinates(&mut sums[bucket], x, y);\n        }\n'),
]

GROUPS = {"portable": PORTABLE, "kernel": KERNEL_MUTANTS, "halving": HALVING}

# The defects that leave a level as it was, so that the halving never ends: a level added with its buckets as
# long as they were, or a pair that shares an `x` left in its bucket.
ENDLESS = {
    "a bucket keeps its length",
    "the pairs that share an x are left in their buckets",
    "a point and itself are set aside, a point and its negative are not",
    "a point and its negative are set aside, a point and itself are not",
}
FILES = [LANES, KERNEL, BUCKETS, G1, G2, PAIRINGS]


def mutants(group=None):
    return [m for name in GROUPS if group in (None, name) for m in GROUPS[name]]


def originals(worktree):
    return {name: (worktree / name).read_text() for name in FILES}


def misplaced(worktree):
    texts = originals(worktree)
    wrong = []
    for name, file, old, new in mutants():
        count = texts[file].count(old)
        if count != 1 or old == new:
            wrong.append(f"{name}: the text to replace occurs {count} times in {file}")
    return wrong


def build(worktree, environment):
    """Builds the library's tests and returns the executable, or None if they do not compile."""
    done = subprocess.run(
        ["cargo", "test", "--locked", "-p", "zakura-bls12-381", "--lib", "--no-run", "--message-format=json"],
        cwd=worktree, env=environment, capture_output=True, text=True)
    if done.returncode != 0:
        return None
    for line in done.stdout.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if (message.get("reason") == "compiler-artifact" and message.get("profile", {}).get("test")
                and message.get("target", {}).get("name") == "bls12_381" and message.get("executable")):
            return message["executable"]
    return None


def run_tests(command, worktree, environment, seconds):
    """Runs the tests in a process group of their own, so that all of it can be stopped.

    Returns what they printed and their status, which is None if they were stopped.
    """
    process = subprocess.Popen(command, cwd=worktree, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = process.communicate(timeout=seconds)
        return output, process.returncode
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        return output, None


def main():
    command = sys.argv[1]
    if command == "list":
        for number, (name, file, _, _) in enumerate(mutants(sys.argv[2] if len(sys.argv) > 2 else None)):
            print(f"{number}\t{file}\t{name}")
        return
    worktree = pathlib.Path(sys.argv[2])
    wrong = misplaced(worktree)
    if command == "check" or wrong:
        print("\n".join(wrong))
        print(f"{len(mutants()) - len(wrong)} of {len(mutants())} edits find their place")
        sys.exit(1 if wrong else 0)
    if command == "apply":
        name, file, old, new = mutants()[int(sys.argv[3])]
        path = worktree / file
        path.write_text(path.read_text().replace(old, new))
        print(f"applied: {name}")
        return

    target, group = sys.argv[3], sys.argv[4]
    own = sys.argv[5:sys.argv.index("--")] if "--" in sys.argv else sys.argv[5:]
    runner = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    chosen, seconds = GROUPS[group], 300
    while own:
        option, value, own = own[0], own[1], own[2:]
        if option == "--part":
            part, parts = (int(number) for number in value.split("/"))
            chosen = chosen[part - 1::parts]
        elif option == "--named":
            chosen = [mutant for mutant in chosen if value in mutant[0]]
        elif option == "--seconds":
            seconds = int(value)
        else:
            sys.exit(f"unknown option {option}")
    environment = {**os.environ, "CARGO_TARGET_DIR": target}
    texts = originals(worktree)
    missed = []
    for name, file, old, new in chosen:
        path = worktree / file
        try:
            path.write_text(texts[file].replace(old, new))
            executable = build(worktree, environment)
            if executable is None:
                outcome = "DOES NOT COMPILE"
            else:
                output, status = run_tests([*runner, executable, "buckets", "--test-threads", "1"], worktree,
                                           environment, seconds)
                failed = sorted({line.split()[1] for line in output.splitlines()
                                 if line.startswith("test ") and line.rstrip().endswith("FAILED")})
                if failed:
                    outcome = "detected by " + ", ".join(failed)
                    if status is None:
                        outcome += f"; after them the tests did not end in {seconds} seconds"
                elif status is None and name in ENDLESS:
                    outcome = f"detected: the tests did not end in {seconds} seconds"
                elif status is None:
                    outcome = f"THE TESTS DID NOT END IN {seconds} SECONDS"
                elif status != 0:
                    outcome = f"THE TESTS ENDED WITH STATUS {status} AND NONE FAILED"
                else:
                    outcome = "NOT DETECTED"
            if not outcome.startswith("detected"):
                missed.append(name)
            print(f"{name}: {outcome}", flush=True)
        finally:
            path.write_text(texts[file])
    print(f"{len(chosen) - len(missed)} of {len(chosen)} defects detected")
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
