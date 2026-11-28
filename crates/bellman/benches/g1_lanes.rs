//! Eight G1 additions at a time in AVX-512 IFMA against the scalar additions:
//! by themselves, and inside a multi-scalar multiplication.
//!
//! This is tooling for the fork the experiment is developed in. It measures,
//! it does not test: every IFMA result is compared with the scalar one before
//! it counts, and a difference stops the run.
//!
//! - The additions by themselves. A step is eight independent additions, one
//!   to each of eight accumulators, and an arm runs many steps in a row. The
//!   scalar arm does the eight one after another; the IFMA arm does them in
//!   the eight lanes of one vector, either staying in its own representation
//!   between steps or converting from and to `G1Projective` at every step.
//!   The scalar arm is also timed before the process has executed any AVX-512
//!   instruction, in case those slow the scalar code that follows them.
//! - A multi-scalar multiplication over random scalars on one thread:
//!   `bellman::multiexp::multiexp` against the prototype
//!   `G1Projective::multiexp_avx512ifma`, at several window sizes.
//!
//! - With `--all-threads`, only the multi-scalar multiplication, with every
//!   thread at work: bellman on its thread pool, which shares out the windows,
//!   against the prototype on as many threads, each summing an equal share of
//!   the bases.
//!
//! Arms take turns, repetition by repetition, so that a machine whose speed
//! drifts treats them alike. Each is reported by its fastest and its median
//! repetition.
//!
//! usage: g1_lanes [--json FILE] [--markdown FILE] [--quick] [--all-threads]
//!
//! Without `--all-threads`, run it with `RAYON_NUM_THREADS=1`, which is what
//! keeps bellman's arm on one thread. On a CPU without AVX-512 IFMA, and on
//! other architectures, it measures the scalar arms alone.

use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::Arc;
use std::time::Instant;

use bellman::multicore::Worker;
use bellman::multiexp::{Exponent, FullDensity, multiexp};
use bls12_381::{G1Affine, G1Projective, Scalar};
use ff::{Field, PrimeField};
use rand_core::SeedableRng;
use rand_xorshift::XorShiftRng;

/// Accumulators, and lanes of a vector.
const LANES: usize = 8;

/// The fastest and the median of a set of repetitions.
#[derive(Clone, Copy)]
struct Sample {
    fastest: f64,
    median: f64,
}

impl Sample {
    fn of(times: &[f64]) -> Self {
        let mut sorted = times.to_vec();
        sorted.sort_by(f64::total_cmp);
        Self {
            fastest: sorted[0],
            median: sorted[sorted.len() / 2],
        }
    }

    fn scaled(&self, factor: f64) -> Self {
        Self {
            fastest: factor * self.fastest,
            median: factor * self.median,
        }
    }

    fn json(&self) -> String {
        format!(
            "{{\"fastest\": {:.3}, \"median\": {:.3}}}",
            self.fastest, self.median
        )
    }
}

/// Distinct points whose z-coordinates are not one.
fn projective_points(n: usize) -> Vec<G1Projective> {
    let mut next = G1Projective::generator();
    (0..n)
        .map(|_| {
            next = next.double() + G1Projective::generator();
            next
        })
        .collect()
}

fn affine_points(n: usize) -> Vec<G1Affine> {
    let projective = projective_points(n);
    let mut affine = vec![G1Affine::identity(); n];
    G1Projective::batch_normalize(&projective, &mut affine);
    affine
}

#[inline(never)]
fn scalar_add_mixed(acc: &mut [G1Projective; LANES], rhs: &[G1Affine; LANES], steps: usize) {
    for _ in 0..steps {
        for (acc, rhs) in acc.iter_mut().zip(rhs.iter()) {
            *acc = acc.add_mixed(rhs);
        }
    }
}

#[inline(never)]
fn scalar_add(acc: &mut [G1Projective; LANES], rhs: &[G1Projective; LANES], steps: usize) {
    for _ in 0..steps {
        for (acc, rhs) in acc.iter_mut().zip(rhs.iter()) {
            *acc = acc.add(rhs);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn ifma_add_mixed(
    acc: &mut [G1Projective; LANES],
    rhs: &[G1Affine; LANES],
    calls: usize,
    steps: usize,
) {
    for _ in 0..calls {
        // SAFETY: only reached on a CPU found to have AVX-512F and AVX-512 IFMA.
        unsafe { G1Projective::repeated_add_mixed_avx512ifma(acc, rhs, steps) };
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
fn ifma_add(
    acc: &mut [G1Projective; LANES],
    rhs: &[G1Projective; LANES],
    calls: usize,
    steps: usize,
) {
    for _ in 0..calls {
        // SAFETY: only reached on a CPU found to have AVX-512F and AVX-512 IFMA.
        unsafe { G1Projective::repeated_add_avx512ifma(acc, rhs, steps) };
    }
}

fn same_points(a: &[G1Projective; LANES], b: &[G1Projective; LANES]) -> bool {
    a.iter()
        .zip(b.iter())
        .all(|(a, b)| G1Affine::from(a) == G1Affine::from(b))
}

/// Nanoseconds per addition of one repetition: `run` does `steps` steps of
/// eight additions on its own copy of the accumulators and returns them.
fn time_additions(
    start: &[G1Projective; LANES],
    steps: usize,
    run: impl FnOnce(&mut [G1Projective; LANES]),
) -> (f64, [G1Projective; LANES]) {
    let mut acc = black_box(*start);
    let begin = Instant::now();
    run(&mut acc);
    let elapsed = begin.elapsed();
    (
        elapsed.as_secs_f64() * 1e9 / (LANES * steps) as f64,
        black_box(acc),
    )
}

/// The additions by themselves. Returns its Markdown and its JSON.
fn additions(ifma: bool, steps: usize, rounds: usize) -> (String, String) {
    let points = projective_points(3 * LANES);
    let start: [G1Projective; LANES] = core::array::from_fn(|lane| points[lane]);
    let rhs: [G1Projective; LANES] = core::array::from_fn(|lane| points[LANES + lane]);
    let affine = affine_points(3 * LANES);
    let rhs_affine: [G1Affine; LANES] = core::array::from_fn(|lane| affine[2 * LANES + lane]);

    // Before anything else: no AVX-512 instruction has run in this process.
    let mut cold_mixed = Vec::new();
    let mut cold_add = Vec::new();
    let mut expected_mixed = start;
    let mut expected_add = start;
    for _ in 0..rounds {
        let (time, result) = time_additions(&start, steps, |acc| {
            scalar_add_mixed(acc, black_box(&rhs_affine), steps)
        });
        cold_mixed.push(time);
        expected_mixed = result;
        let (time, result) =
            time_additions(&start, steps, |acc| scalar_add(acc, black_box(&rhs), steps));
        cold_add.push(time);
        expected_add = result;
    }

    // Then every arm in turn. 0: scalar, 1: IFMA staying in its own
    // representation, 2: IFMA converting at every step.
    let mut mixed: [Vec<f64>; 3] = Default::default();
    let mut add: [Vec<f64>; 3] = Default::default();
    for _ in 0..rounds {
        let (time, result) = time_additions(&start, steps, |acc| {
            scalar_add_mixed(acc, black_box(&rhs_affine), steps)
        });
        assert!(same_points(&result, &expected_mixed));
        mixed[0].push(time);
        let (time, result) =
            time_additions(&start, steps, |acc| scalar_add(acc, black_box(&rhs), steps));
        assert!(same_points(&result, &expected_add));
        add[0].push(time);

        #[cfg(target_arch = "x86_64")]
        if ifma {
            let (time, result) = time_additions(&start, steps, |acc| {
                ifma_add_mixed(acc, black_box(&rhs_affine), 1, steps)
            });
            assert!(
                same_points(&result, &expected_mixed),
                "the IFMA mixed additions disagree with the scalar ones"
            );
            mixed[1].push(time);
            let (time, result) = time_additions(&start, steps, |acc| {
                ifma_add_mixed(acc, black_box(&rhs_affine), steps, 1)
            });
            assert!(
                same_points(&result, &expected_mixed),
                "the IFMA mixed additions disagree with the scalar ones"
            );
            mixed[2].push(time);

            let (time, result) = time_additions(&start, steps, |acc| {
                ifma_add(acc, black_box(&rhs), 1, steps)
            });
            assert!(
                same_points(&result, &expected_add),
                "the IFMA additions disagree with the scalar ones"
            );
            add[1].push(time);
            let (time, result) = time_additions(&start, steps, |acc| {
                ifma_add(acc, black_box(&rhs), steps, 1)
            });
            assert!(
                same_points(&result, &expected_add),
                "the IFMA additions disagree with the scalar ones"
            );
            add[2].push(time);
        }
    }
    let _ = ifma;

    let mut markdown = String::new();
    let _ = writeln!(
        markdown,
        "### Additions by themselves\n\n\
         Nanoseconds per addition: a step is eight independent additions, {steps} steps in a row, \
         fastest (median) of {rounds} repetitions taken in turn.\n"
    );
    let _ = writeln!(
        markdown,
        "| | scalar, before any AVX-512 | scalar | IFMA | IFMA, converting at every step | scalar / IFMA | scalar / IFMA converting |"
    );
    let _ = writeln!(markdown, "|---|---:|---:|---:|---:|---:|---:|");
    let mut json = Vec::new();
    for (name, key, cold, arms) in [
        ("mixed addition", "add_mixed", &cold_mixed, &mixed),
        ("addition", "add", &cold_add, &add),
    ] {
        let cold = Sample::of(cold);
        let scalar = Sample::of(&arms[0]);
        let cell = |sample: &Sample| format!("{:.1} ({:.1})", sample.fastest, sample.median);
        let mut row = format!("| {name} | {} | {} |", cell(&cold), cell(&scalar));
        let mut entry = format!(
            "\"{key}\": {{\"scalar_before_avx512\": {}, \"scalar\": {}",
            cold.json(),
            scalar.json()
        );
        if arms[1].is_empty() {
            row.push_str(" | | | |");
        } else {
            let lanes = Sample::of(&arms[1]);
            let converting = Sample::of(&arms[2]);
            let _ = write!(
                row,
                " {} | {} | {:.2}x | {:.2}x |",
                cell(&lanes),
                cell(&converting),
                scalar.fastest / lanes.fastest,
                scalar.fastest / converting.fastest
            );
            let _ = write!(
                entry,
                ", \"ifma\": {}, \"ifma_converting\": {}",
                lanes.json(),
                converting.json()
            );
        }
        entry.push('}');
        let _ = writeln!(markdown, "{row}");
        json.push(entry);
    }
    (
        markdown,
        format!(
            "{{\"steps\": {steps}, \"rounds\": {rounds}, {}}}",
            json.join(", ")
        ),
    )
}

/// The window size `bellman::multiexp::multiexp` chooses.
fn bellman_window_bits(n: usize) -> usize {
    if n < 32 {
        3
    } else {
        (n as f64).ln().ceil() as usize
    }
}

/// How many of the scalars' windows of `bits` bits are not zero: the number
/// of additions into buckets.
fn nonzero_digits(scalars: &[Scalar], bits: usize) -> u64 {
    let windows = (Scalar::NUM_BITS as usize).div_ceil(bits);
    let mut count = 0;
    for scalar in scalars {
        let repr = scalar.to_repr();
        let bytes: &[u8] = repr.as_ref();
        for window in 0..windows {
            let range = window * bits..((window + 1) * bits).min(8 * bytes.len());
            count += u64::from(
                range
                    .into_iter()
                    .any(|bit| (bytes[bit / 8] >> (bit % 8)) & 1 == 1),
            );
        }
    }
    count
}

/// One arm of the multiexp comparison at one window size.
struct Runs {
    window_bits: usize,
    /// Seconds.
    totals: Vec<f64>,
    /// Seconds by phase of the fastest repetition: converting the bases,
    /// filling buckets, combining buckets, putting the windows together.
    phases: [f64; 4],
}

impl Runs {
    fn new(window_bits: usize) -> Self {
        Self {
            window_bits,
            totals: Vec::new(),
            phases: [0.0; 4],
        }
    }

    fn record(&mut self, total: f64, phases: [f64; 4]) {
        if self.totals.iter().all(|fastest| total < *fastest) {
            self.phases = phases;
        }
        self.totals.push(total);
    }
}

/// The multi-scalar multiplications. Returns their Markdown and their JSON.
fn multiexps(ifma: bool, log_sizes: &[u32], rounds: usize) -> (String, String) {
    let largest = 1usize << log_sizes.iter().max().unwrap();
    let bases = affine_points(largest);
    let mut rng = XorShiftRng::from_seed([0x9d; 16]);
    let scalars: Vec<Scalar> = (0..largest).map(|_| Scalar::random(&mut rng)).collect();
    let pool = Worker::new();

    let mut markdown = String::new();
    let _ = writeln!(
        markdown,
        "### Multi-scalar multiplication on one thread\n\n\
         Random scalars, fastest (median) of {rounds} repetitions taken in turn. An addition is one into a bucket \
         or one of the two that combining a bucket takes; the IFMA columns give the time of a phase over the \
         additions it is for.\n"
    );
    let mut json = Vec::new();
    for &log_size in log_sizes {
        let n = 1usize << log_size;
        let shared = Arc::new(bases[..n].to_vec());
        let exponents: Arc<Vec<Exponent<Scalar>>> =
            Arc::new(scalars[..n].iter().map(Exponent::from).collect());
        let chosen = bellman_window_bits(n);
        let mut bellman = Runs::new(chosen);
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut lanes: Vec<Runs> = if ifma {
            (chosen.saturating_sub(4).max(4)..=(chosen + 1).min(14))
                .map(Runs::new)
                .collect()
        } else {
            Vec::new()
        };

        for _ in 0..rounds {
            let begin = Instant::now();
            let expected: G1Projective =
                multiexp(&pool, (shared.clone(), 0), FullDensity, exponents.clone())
                    .wait()
                    .unwrap();
            bellman.record(begin.elapsed().as_secs_f64(), [0.0; 4]);
            let expected = G1Affine::from(expected);

            #[cfg(target_arch = "x86_64")]
            for runs in lanes.iter_mut() {
                let mut marks = Vec::with_capacity(64);
                let begin = Instant::now();
                // SAFETY: `lanes` is empty unless the CPU was found to have
                // AVX-512F and AVX-512 IFMA.
                let actual = unsafe {
                    G1Projective::multiexp_avx512ifma(
                        &shared,
                        &scalars[..n],
                        runs.window_bits,
                        &mut |phase| marks.push((phase, Instant::now())),
                    )
                };
                let total = begin.elapsed().as_secs_f64();
                assert!(
                    G1Affine::from(actual) == expected,
                    "the IFMA multiexp disagrees with bellman at 2^{log_size} points, {} bits",
                    runs.window_bits
                );
                let mut phases = [0.0; 4];
                let mut last = begin;
                for (phase, at) in marks {
                    phases[phase] += (at - last).as_secs_f64();
                    last = at;
                }
                runs.record(total, phases);
            }
            let _ = expected;
        }

        let additions = |bits: usize| {
            let windows = (Scalar::NUM_BITS as usize).div_ceil(bits) as u64;
            (
                windows,
                nonzero_digits(&scalars[..n], bits),
                windows * 2 * ((1u64 << bits) - 1),
            )
        };
        let (windows, into_buckets, combining) = additions(chosen);
        let reference = Sample::of(&bellman.totals);
        let _ = writeln!(markdown, "#### 2^{log_size} points\n");
        let _ = writeln!(
            markdown,
            "| | window bits | windows | time | ns per addition | filling buckets | ns per addition | \
             combining buckets | ns per addition | bellman / this |"
        );
        let _ = writeln!(
            markdown,
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        );
        let _ = writeln!(
            markdown,
            "| bellman | {chosen} | {windows} | {:.1} ms ({:.1}) | {:.0} | | | | | 1.00x |",
            1e3 * reference.fastest,
            1e3 * reference.median,
            1e9 * reference.fastest / (into_buckets + combining) as f64,
        );
        let mut entries = Vec::new();
        for runs in &lanes {
            let (windows, into_buckets, combining) = additions(runs.window_bits);
            let sample = Sample::of(&runs.totals);
            let share = |phase: usize| 100.0 * runs.phases[phase] / runs.phases.iter().sum::<f64>();
            let _ = writeln!(
                markdown,
                "| IFMA | {} | {windows} | {:.1} ms ({:.1}) | {:.0} | {:.1}% | {:.0} | {:.1}% | {:.0} | {:.2}x |",
                runs.window_bits,
                1e3 * sample.fastest,
                1e3 * sample.median,
                1e9 * sample.fastest / (into_buckets + combining) as f64,
                share(1),
                1e9 * runs.phases[1] / into_buckets as f64,
                share(2),
                1e9 * runs.phases[2] / combining as f64,
                reference.fastest / sample.fastest,
            );
            entries.push(format!(
                "{{\"window_bits\": {}, \"windows\": {windows}, \"milliseconds\": {}, \"phase_milliseconds\": [{:.3}, {:.3}, {:.3}, {:.3}], \
                 \"bucket_additions\": {into_buckets}, \"combining_additions\": {combining}}}",
                runs.window_bits,
                sample.scaled(1e3).json(),
                1e3 * runs.phases[0],
                1e3 * runs.phases[1],
                1e3 * runs.phases[2],
                1e3 * runs.phases[3],
            ));
        }
        if let Some(best) = lanes.iter().min_by(|a, b| {
            Sample::of(&a.totals)
                .fastest
                .total_cmp(&Sample::of(&b.totals).fastest)
        }) {
            let _ = writeln!(
                markdown,
                "\nFastest IFMA window: {} bits, {:.2}x bellman.",
                best.window_bits,
                reference.fastest / Sample::of(&best.totals).fastest
            );
        }
        let _ = writeln!(markdown);
        json.push(format!(
            "{{\"log_size\": {log_size}, \"bellman\": {{\"window_bits\": {chosen}, \"windows\": {windows}, \"milliseconds\": {}, \
             \"bucket_additions\": {into_buckets}, \"combining_additions\": {combining}}}, \"ifma\": [{}]}}",
            reference.scaled(1e3).json(),
            entries.join(", ")
        ));
    }
    (markdown, format!("[{}]", json.join(", ")))
}

/// The multi-scalar multiplications with every thread at work. Returns their
/// Markdown and their JSON.
fn multiexps_on_every_thread(
    ifma: bool,
    log_sizes: &[u32],
    rounds: usize,
    threads: usize,
) -> (String, String) {
    let largest = 1usize << log_sizes.iter().max().unwrap();
    let bases = affine_points(largest);
    let mut rng = XorShiftRng::from_seed([0x9d; 16]);
    let scalars: Vec<Scalar> = (0..largest).map(|_| Scalar::random(&mut rng)).collect();
    let pool = Worker::new();

    let mut markdown = String::new();
    let _ = writeln!(
        markdown,
        "### Multi-scalar multiplication on {threads} threads\n\n\
         Random scalars, fastest (median) of {rounds} repetitions taken in turn. bellman shares its windows out \
         over its thread pool; the IFMA prototype runs on {threads} threads, each summing an equal share of the \
         bases, at the fastest of the window sizes tried.\n"
    );
    let _ = writeln!(
        markdown,
        "| points | bellman | window bits | IFMA | window bits | bellman / IFMA |"
    );
    let _ = writeln!(markdown, "|---:|---:|---:|---:|---:|---:|");
    let mut json = Vec::new();
    for &log_size in log_sizes {
        let n = 1usize << log_size;
        let shared = Arc::new(bases[..n].to_vec());
        let exponents: Arc<Vec<Exponent<Scalar>>> =
            Arc::new(scalars[..n].iter().map(Exponent::from).collect());
        let chosen = bellman_window_bits(n);
        let share = n.div_ceil(threads);
        let for_a_share = bellman_window_bits(share);
        let mut bellman = Vec::new();
        #[cfg_attr(not(target_arch = "x86_64"), allow(unused_mut))]
        let mut lanes: Vec<(usize, Vec<f64>)> = if ifma {
            (for_a_share.saturating_sub(4).max(4)..=(for_a_share + 1).min(14))
                .map(|bits| (bits, Vec::new()))
                .collect()
        } else {
            Vec::new()
        };

        for _ in 0..rounds {
            let begin = Instant::now();
            let expected: G1Projective =
                multiexp(&pool, (shared.clone(), 0), FullDensity, exponents.clone())
                    .wait()
                    .unwrap();
            bellman.push(begin.elapsed().as_secs_f64());
            let expected = G1Affine::from(expected);

            #[cfg(target_arch = "x86_64")]
            for (bits, times) in lanes.iter_mut() {
                let bits = *bits;
                let begin = Instant::now();
                let actual = std::thread::scope(|scope| {
                    let parts: Vec<_> = shared
                        .chunks(share)
                        .zip(scalars[..n].chunks(share))
                        .map(|(bases, scalars)| {
                            scope.spawn(move || {
                                // SAFETY: `lanes` is empty unless the CPU was
                                // found to have AVX-512F and AVX-512 IFMA.
                                unsafe {
                                    G1Projective::multiexp_avx512ifma(
                                        bases,
                                        scalars,
                                        bits,
                                        &mut |_| {},
                                    )
                                }
                            })
                        })
                        .collect();
                    parts
                        .into_iter()
                        .map(|part| part.join().unwrap())
                        .fold(G1Projective::identity(), |sum, part| sum + part)
                });
                times.push(begin.elapsed().as_secs_f64());
                assert!(
                    G1Affine::from(actual) == expected,
                    "the IFMA multiexp on {threads} threads disagrees with bellman at 2^{log_size} points, {bits} bits"
                );
            }
            let _ = expected;
        }

        let reference = Sample::of(&bellman).scaled(1e3);
        let cell = |sample: &Sample| format!("{:.1} ms ({:.1})", sample.fastest, sample.median);
        let samples: Vec<(usize, Sample)> = lanes
            .iter()
            .map(|(bits, times)| (*bits, Sample::of(times).scaled(1e3)))
            .collect();
        match samples
            .iter()
            .min_by(|a, b| a.1.fastest.total_cmp(&b.1.fastest))
        {
            Some((bits, best)) => {
                let _ = writeln!(
                    markdown,
                    "| 2^{log_size} | {} | {chosen} | {} | {bits} | {:.2}x |",
                    cell(&reference),
                    cell(best),
                    reference.fastest / best.fastest
                );
            }
            None => {
                let _ = writeln!(
                    markdown,
                    "| 2^{log_size} | {} | {chosen} | | | |",
                    cell(&reference)
                );
            }
        }
        json.push(format!(
            "{{\"log_size\": {log_size}, \"bellman\": {{\"window_bits\": {chosen}, \"milliseconds\": {}}}, \"ifma\": [{}]}}",
            reference.json(),
            samples
                .iter()
                .map(|(bits, sample)| format!("{{\"window_bits\": {bits}, \"milliseconds\": {}}}", sample.json()))
                .collect::<Vec<_>>()
                .join(", ")
        ));
    }
    (
        markdown,
        format!(
            "{{\"threads\": {threads}, \"sizes\": [{}]}}",
            json.join(", ")
        ),
    )
}

fn cpu_model() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("model name"))
                .and_then(|line| line.split(':').nth(1))
                .map(|model| model.trim().to_owned())
        })
        .unwrap_or_else(|| "unknown".to_owned())
}

fn main() {
    let mut json_path = None;
    let mut markdown_path = None;
    let mut quick = false;
    let mut all_threads = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json_path = args.next(),
            "--markdown" => markdown_path = args.next(),
            "--quick" => quick = true,
            "--all-threads" => all_threads = true,
            // Cargo passes `--bench`.
            _ => {}
        }
    }

    let pool_size = std::env::var("RAYON_NUM_THREADS").ok();
    if all_threads && pool_size.is_some() {
        eprintln!(
            "unset RAYON_NUM_THREADS: with --all-threads bellman's multiexp is to use every thread"
        );
        std::process::exit(2);
    }
    if !all_threads && pool_size.as_deref() != Some("1") {
        eprintln!("set RAYON_NUM_THREADS=1: bellman's multiexp would otherwise use every core");
        std::process::exit(2);
    }

    #[cfg(target_arch = "x86_64")]
    let ifma =
        std::is_x86_feature_detected!("avx512f") && std::is_x86_feature_detected!("avx512ifma");
    #[cfg(not(target_arch = "x86_64"))]
    let ifma = false;
    if !ifma {
        eprintln!("this CPU lacks AVX-512 IFMA: measuring the scalar arms only");
    }

    let cpu = cpu_model();
    let (steps, rounds, log_sizes, multiexp_rounds): (usize, usize, &[u32], usize) = if quick {
        (200, 5, &[8, 10], 2)
    } else {
        (2000, 25, &[12, 14, 16, 17], 5)
    };

    if all_threads {
        let threads = std::thread::available_parallelism().map_or(1, |threads| threads.get());
        let log_sizes: &[u32] = if quick { &[8, 10] } else { &[14, 16, 17] };
        let (multiexp_markdown, multiexp_json) =
            multiexps_on_every_thread(ifma, log_sizes, multiexp_rounds, threads);
        let markdown = format!(
            "## Eight-lane G1 additions on every thread: {cpu} (AVX-512 IFMA: {ifma})\n\n{multiexp_markdown}"
        );
        let json = format!(
            "{{\"cpu\": \"{}\", \"ifma\": {ifma}, \"multiexp_all_threads\": {multiexp_json}}}\n",
            cpu.replace('\\', "\\\\").replace('"', "\\\"")
        );
        print!("{markdown}");
        if let Some(path) = markdown_path {
            std::fs::write(path, &markdown).unwrap();
        }
        if let Some(path) = json_path {
            std::fs::write(path, &json).unwrap();
        }
        return;
    }

    // The additions come first: their scalar arm must run before any AVX-512.
    let (additions_markdown, additions_json) = additions(ifma, steps, rounds);
    let (multiexp_markdown, multiexp_json) = multiexps(ifma, log_sizes, multiexp_rounds);

    let markdown = format!(
        "## Eight-lane G1 additions: {cpu} (AVX-512 IFMA: {ifma})\n\n{additions_markdown}\n{multiexp_markdown}"
    );
    let json = format!(
        "{{\"cpu\": \"{}\", \"ifma\": {ifma}, \"additions\": {additions_json}, \"multiexp\": {multiexp_json}}}\n",
        cpu.replace('\\', "\\\\").replace('"', "\\\"")
    );
    print!("{markdown}");
    if let Some(path) = markdown_path {
        std::fs::write(path, &markdown).unwrap();
    }
    if let Some(path) = json_path {
        std::fs::write(path, &json).unwrap();
    }
}
