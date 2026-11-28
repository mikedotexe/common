//! Does running AVX-512 IFMA instructions slow down the scalar code that
//! follows them?
//!
//! A diagnostic for the fork this work is developed in, not part of the
//! change. On one Ice Lake server the IFMA batch normalization of a single
//! point took 19% longer than the portable one, although both spend nearly
//! all of that time in the same scalar inversion; on nine machines of three
//! other models the difference was 5%. A CPU that lowers its clock after
//! heavy 512-bit instructions would explain it.
//!
//! This times the portable batch normalization alone, and again right after
//! a burst of IFMA multiplications about as long as the three eight-lane
//! field multiplications the IFMA path spends on one chunk of points. If the
//! second exceeds the first by much more than the burst itself takes, the
//! instructions slow the scalar code down.

use criterion::{criterion_group, criterion_main};

#[cfg(target_arch = "x86_64")]
mod x86_64 {
    use core::arch::x86_64::*;

    use bls12_381::{G1Affine, G1Projective};
    use criterion::{BenchmarkId, Criterion, black_box};

    /// 800 `vpmadd52luq` and `vpmadd52huq` on 512-bit registers, in eight
    /// independent chains.
    #[target_feature(enable = "avx512f,avx512ifma")]
    fn burst(seed: u64) -> u64 {
        let multiplier = _mm512_set1_epi64(0x000f_ffff_ffff_fffb);
        let mut chains = [_mm512_set1_epi64(seed as i64); 8];
        for _ in 0..50 {
            for chain in chains.iter_mut() {
                *chain = _mm512_madd52lo_epu64(*chain, *chain, multiplier);
                *chain = _mm512_madd52hi_epu64(*chain, *chain, multiplier);
            }
        }
        let mut sum = chains[0];
        for chain in &chains[1..] {
            sum = _mm512_add_epi64(sum, *chain);
        }
        _mm512_reduce_add_epi64(sum) as u64
    }

    pub fn frequency(c: &mut Criterion) {
        if !(std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512ifma"))
        {
            eprintln!("this CPU lacks AVX-512 IFMA: nothing to measure");
            return;
        }

        let mut group = c.benchmark_group("avx512_frequency");
        group.bench_function("ifma_burst_alone", |b| {
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            b.iter(|| unsafe { burst(black_box(3)) })
        });
        for n in [1usize, 64] {
            let mut next = G1Projective::generator();
            let points: Vec<G1Projective> = (0..n)
                .map(|_| {
                    next = next.double() + G1Projective::generator();
                    next
                })
                .collect();
            let mut out = vec![G1Affine::identity(); n];

            group.bench_with_input(BenchmarkId::new("portable", n), &points, |b, points| {
                b.iter(|| {
                    G1Projective::batch_normalize(black_box(points), black_box(&mut out));
                    black_box(&out)[0]
                })
            });
            group.bench_with_input(
                BenchmarkId::new("portable_after_ifma_burst", n),
                &points,
                |b, points| {
                    b.iter(|| {
                        // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
                        black_box(unsafe { burst(black_box(3)) });
                        G1Projective::batch_normalize(black_box(points), black_box(&mut out));
                        black_box(&out)[0]
                    })
                },
            );
        }
        group.finish();
    }
}

#[cfg(target_arch = "x86_64")]
use x86_64::frequency;

#[cfg(not(target_arch = "x86_64"))]
fn frequency(_: &mut criterion::Criterion) {
    eprintln!("not x86-64: nothing to measure");
}

criterion_group!(benches, frequency);
criterion_main!(benches);
