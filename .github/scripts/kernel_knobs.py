#!/usr/bin/env python3
"""Adds to a worktree the fork-only subjects that `benches/kernel.rs` times.

usage: kernel_knobs.py WORKTREE on|check

The worktree must already have the switches of `knobs.py`. The subjects are the operations that one level of
the bucket sums is made of, each by itself: the field's multiplication and inversion, the multiplication in
the lanes of AVX-512 IFMA as a level calls it, and what a level does to its pairs besides the arithmetic
(laying their coordinates out, reading them into lanes and writing two coordinates back). They are for
measuring and are never part of a change. `check` says whether every edit finds its place.
"""
import pathlib
import sys

EDITS = {
    "crates/bls12_381/src/buckets.rs": [
        ('''pub use lanes::{BLOCK_OVERRIDE, LANES_OFF, LEVELS_HANDED_BACK, LEVELS_IN_LANES};
''', '''pub use lanes::{BLOCK_OVERRIDE, LANES_OFF, LEVELS_HANDED_BACK, LEVELS_IN_LANES};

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
'''),
    ],
    "crates/bls12_381/src/buckets/avx512ifma.rs": [
        ('''    let out = Vector(out);
    debug_assert!(is_normalized(&out), "a product does not fit 416 bits");
    out
}

#[cfg(test)]
mod tests {
''', '''    let out = Vector(out);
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
'''),
    ],
    "crates/bls12_381/src/lib.rs": [
        ('''pub use buckets::{
    BLOCK_OVERRIDE, CHUNK_OVERRIDE, LANES_OFF, LEVELS_HANDED_BACK, LEVELS_IN_LANES,
    MIN_PAIRS_OVERRIDE, VARTIME_INVERSION, lanes_available,
};
''', '''pub use buckets::{
    BLOCK_OVERRIDE, CHUNK_OVERRIDE, LANES_OFF, LEVELS_HANDED_BACK, LEVELS_IN_LANES,
    MIN_PAIRS_OVERRIDE, VARTIME_INVERSION, kernel_bench, lanes_available,
};
'''),
    ],
    "crates/bls12_381/Cargo.toml": [
        ('''[[bench]]
name = "buckets"
harness = false
required-features = ["groups", "alloc"]
''', '''[[bench]]
name = "buckets"
harness = false
required-features = ["groups", "alloc"]

[[bench]]
name = "kernel"
harness = false
required-features = ["groups", "alloc"]
'''),
    ],
}


def main():
    root, action = pathlib.Path(sys.argv[1]), sys.argv[2]
    if action not in ("on", "check"):
        sys.exit(__doc__)
    missing = 0
    edited = {}
    for name, edits in EDITS.items():
        text = (root / name).read_text()
        for old, new in edits:
            if text.count(old) != 1:
                print(f"{name}: an edit finds its place {text.count(old)} times: {old.splitlines()[0]}")
                missing += 1
                continue
            text = text.replace(old, new)
        edited[name] = text
    # Either every file is written or none is.
    if action == "on" and not missing:
        for name, text in edited.items():
            (root / name).write_text(text)
    total = sum(len(edits) for edits in EDITS.values())
    print(f"{total - missing} of {total} edits find their place")
    sys.exit(1 if missing else 0)


if __name__ == "__main__":
    main()
