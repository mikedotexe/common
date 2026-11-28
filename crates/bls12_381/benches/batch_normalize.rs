//! Batch normalization of G1 points: the portable path against the AVX-512
//! IFMA path, across batch sizes.
//!
//! Both arms take the same `&[G1Projective]` and fill a `&mut [G1Affine]`, so
//! a measurement covers everything a caller pays for, including the
//! conversion between the scalar and vector layouts. The IFMA arm is checked
//! to agree with the portable one on every input before it is timed.
//!
//! The IFMA arm exists only on x86-64 and runs only if the CPU has the
//! extension. Anywhere else this measures the portable path alone.

use bls12_381::{G1Affine, G1Projective};
use criterion::{BenchmarkId, Criterion, Throughput, black_box, criterion_group, criterion_main};

/// Batch sizes. One inversion dominates the small ones, which is where the
/// two paths cross over; the IFMA path works in chunks of eight points. 11,
/// 19, 35 and 67 are what a Groth16 batch verifier normalizes for 8, 16, 32
/// and 64 proofs: one point per proof and three for the verifying key.
const SIZES: [usize; 19] = [
    1, 4, 8, 11, 16, 19, 24, 32, 35, 48, 64, 67, 96, 128, 256, 512, 1024, 4096, 10000,
];

/// Distinct points whose z-coordinates are not one, with one in sixteen the
/// identity. Neither path's running time depends on the values.
fn points(n: usize) -> Vec<G1Projective> {
    let mut next = G1Projective::generator();
    (0..n)
        .map(|i| {
            next = next.double() + G1Projective::generator();
            if i % 16 == 5 {
                G1Projective::identity()
            } else {
                next
            }
        })
        .collect()
}

fn batch_normalize(c: &mut Criterion) {
    #[cfg(target_arch = "x86_64")]
    let ifma =
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512ifma");
    #[cfg(target_arch = "x86_64")]
    if !ifma {
        eprintln!("this CPU lacks AVX-512 IFMA: measuring the portable path only");
    }

    let mut group = c.benchmark_group("g1_batch_normalize");
    for n in SIZES {
        let points = points(n);
        let mut out = vec![G1Affine::identity(); n];
        group.throughput(Throughput::Elements(n as u64));

        group.bench_with_input(BenchmarkId::new("portable", n), &points, |b, points| {
            b.iter(|| {
                G1Projective::batch_normalize(black_box(points), black_box(&mut out));
                black_box(&out)[0]
            })
        });

        #[cfg(target_arch = "x86_64")]
        if ifma {
            let mut expected = vec![G1Affine::identity(); n];
            G1Projective::batch_normalize(&points, &mut expected);
            // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
            unsafe { G1Projective::batch_normalize_avx512ifma(&points, &mut out) };
            assert!(out == expected, "the two paths disagree at n = {n}");

            group.bench_with_input(BenchmarkId::new("avx512ifma", n), &points, |b, points| {
                b.iter(|| {
                    // SAFETY: the CPU has AVX-512F and AVX-512 IFMA, checked above.
                    unsafe {
                        G1Projective::batch_normalize_avx512ifma(
                            black_box(points),
                            black_box(&mut out),
                        )
                    };
                    black_box(&out)[0]
                })
            });
        }
    }
    group.finish();
}

criterion_group!(benches, batch_normalize);
criterion_main!(benches);
