//! Times bellman's multiexp at each window size around the one it chooses,
//! with the buckets that the BLS12-381 engine sums, and at the chosen window
//! also with buckets filled one base at a time.
//!
//! This is tooling for the fork the change is developed in. The multiexp
//! picks the window that takes the fewest additions by its own count. This
//! says whether that window is also the fastest on a given machine, and how
//! much is lost when it is not, now that an addition into a bucket costs less
//! than an addition that combines buckets.
//!
//! A shape is a group and a number of terms: exponents that are neither zero
//! nor one, which are the ones that reach buckets. The exponents are random
//! and every one is in the query, so the count of additions is the whole cost.
//! Window sizes take turns, repetition by repetition, so that a machine whose
//! speed drifts treats them alike, and every size must give the same sum.
//!
//! usage: multiexp_windows [--json FILE] [--markdown FILE] [--quick]
//!
//! Run it with `RAYON_NUM_THREADS=1`: it measures work, not scheduling.

use std::fmt::Write as _;
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::time::Instant;

use bellman::multicore::Worker;
use bellman::multiexp::{
    AddToBuckets, Exponent, FullDensity, WINDOW_BITS_OVERRIDE, add_to_buckets, chosen_window_bits,
    modeled_additions, multiexp_with,
};
use bls12_381::{Bls12, G1Projective, G2Projective, Scalar};
use ff::{Field, PrimeField};
use group::CurveAffine;
use group::prime::PrimeCurve;
use pairing::Engine;
use rand_core::SeedableRng;
use rand_xorshift::XorShiftRng;

/// One window size of one shape.
struct Timing {
    bits: u32,
    additions: u128,
    milliseconds: Vec<f64>,
}

impl Timing {
    fn fastest(&self) -> f64 {
        self.milliseconds
            .iter()
            .copied()
            .fold(f64::INFINITY, f64::min)
    }

    fn median(&self) -> f64 {
        let mut sorted = self.milliseconds.clone();
        sorted.sort_by(f64::total_cmp);
        let middle = sorted.len() / 2;
        if sorted.len() % 2 == 1 {
            sorted[middle]
        } else {
            (sorted[middle - 1] + sorted[middle]) / 2.0
        }
    }
}

struct Shape {
    group: &'static str,
    terms: usize,
    /// At the chosen window, with buckets filled one base at a time.
    one_at_a_time: Timing,
    chosen: u32,
    timings: Vec<Timing>,
}

/// Distinct points: a random one plus each multiple of another.
fn bases<G: PrimeCurve>(count: usize, rng: &mut XorShiftRng) -> Vec<G::Affine> {
    let step = G::random(&mut *rng);
    let mut point = G::random(&mut *rng);
    let points: Vec<G> = (0..count)
        .map(|_| {
            point += step;
            point
        })
        .collect();
    let mut affine = vec![G::Affine::identity(); count];
    G::batch_normalize(&points, &mut affine);
    affine
}

fn measure<G>(
    group: &'static str,
    terms: usize,
    repetitions: usize,
    engine: AddToBuckets<G>,
    rng: &mut XorShiftRng,
) -> Shape
where
    G: PrimeCurve<Scalar = Scalar>,
{
    let pool = Worker::new();
    let bases = Arc::new(bases::<G>(terms, rng));
    let exponents: Arc<Vec<Exponent<Scalar>>> = Arc::new(
        (0..terms)
            .map(|_| Exponent::from(Scalar::random(&mut *rng)))
            .collect(),
    );
    assert!(
        exponents.iter().all(|e| matches!(e, Exponent::Repr(_))),
        "a random exponent was zero or one"
    );

    let chosen = chosen_window_bits(terms, Scalar::NUM_BITS);
    let mut timings: Vec<Timing> = (chosen.saturating_sub(3).max(1)..=chosen + 2)
        .map(|bits| Timing {
            bits,
            additions: modeled_additions(terms, Scalar::NUM_BITS, bits),
            milliseconds: vec![],
        })
        .collect();

    let mut one_at_a_time = Timing {
        bits: chosen,
        additions: modeled_additions(terms, Scalar::NUM_BITS, chosen),
        milliseconds: vec![],
    };

    let run = |buckets: AddToBuckets<G>| -> (f64, G) {
        let start = Instant::now();
        let sum = multiexp_with(
            &pool,
            (bases.clone(), 0),
            FullDensity,
            exponents.clone(),
            buckets,
        )
        .wait()
        .unwrap();
        (start.elapsed().as_secs_f64() * 1e3, sum)
    };

    WINDOW_BITS_OVERRIDE.store(0, Ordering::Relaxed);
    let (_, expected) = run(add_to_buckets);
    for _ in 0..repetitions {
        WINDOW_BITS_OVERRIDE.store(0, Ordering::Relaxed);
        let (milliseconds, sum) = run(add_to_buckets);
        one_at_a_time.milliseconds.push(milliseconds);
        assert!(sum == expected, "{group}, {terms} terms, one at a time");
        for timing in timings.iter_mut() {
            WINDOW_BITS_OVERRIDE.store(timing.bits, Ordering::Relaxed);
            let (milliseconds, sum) = run(engine);
            timing.milliseconds.push(milliseconds);
            assert!(
                sum == expected,
                "{group}, {terms} terms, {} bits",
                timing.bits
            );
        }
    }
    WINDOW_BITS_OVERRIDE.store(0, Ordering::Relaxed);

    Shape {
        group,
        terms,
        one_at_a_time,
        chosen,
        timings,
    }
}

fn cpu_model() -> String {
    std::fs::read_to_string("/proc/cpuinfo")
        .ok()
        .and_then(|text| {
            text.lines()
                .find(|line| line.starts_with("model name"))
                .and_then(|line| line.split(':').nth(1))
                .map(|name| name.trim().to_string())
        })
        .or_else(|| {
            let output = std::process::Command::new("sysctl")
                .args(["-n", "machdep.cpu.brand_string"])
                .output()
                .ok()?;
            Some(String::from_utf8(output.stdout).ok()?.trim().to_string())
        })
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| std::env::consts::ARCH.to_string())
}

fn main() {
    let mut json_path = None;
    let mut markdown_path = None;
    let mut quick = false;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json_path = args.next(),
            "--markdown" => markdown_path = args.next(),
            "--quick" => quick = true,
            // Cargo passes this to every benchmark.
            "--bench" => {}
            other => {
                eprintln!("unknown argument {other}");
                eprintln!("usage: multiexp_windows [--json FILE] [--markdown FILE] [--quick]");
                std::process::exit(2);
            }
        }
    }
    if std::env::var("RAYON_NUM_THREADS").as_deref() != Ok("1") {
        eprintln!("run this with RAYON_NUM_THREADS=1");
        std::process::exit(2);
    }

    let mut rng = XorShiftRng::from_seed([
        0x59, 0x62, 0xbe, 0x3d, 0x76, 0x3d, 0x31, 0x8d, 0x17, 0xdb, 0x37, 0x32, 0x54, 0x06, 0xbc,
        0xe5,
    ]);
    let repetitions = if quick { 2 } else { 5 };
    // A Sapling spend proof: the quotient's coefficients, then the witness
    // with the exponents that reach buckets in each of its queries. After
    // them, the quotient of a Sapling output proof and two smaller sizes.
    let mut shapes = vec![];
    for terms in [131_071, 28_609, 15_880, 9_265, 8_191, 2_000, 500] {
        if quick && terms > 20_000 {
            continue;
        }
        shapes.push(measure::<G1Projective>(
            "G1",
            terms,
            repetitions,
            Bls12::g1_add_to_buckets_vartime,
            &mut rng,
        ));
        eprintln!("G1, {terms} terms: done");
    }
    for terms in [9_265, 2_000, 500] {
        shapes.push(measure::<G2Projective>(
            "G2",
            terms,
            repetitions,
            Bls12::g2_add_to_buckets_vartime,
            &mut rng,
        ));
        eprintln!("G2, {terms} terms: done");
    }

    let cpu = cpu_model();
    let mut markdown = String::new();
    writeln!(
        markdown,
        "### Multiexp on one thread, buckets one base at a time against the engine's: {cpu}"
    )
    .unwrap();
    writeln!(markdown).unwrap();
    writeln!(
        markdown,
        "Fastest of {repetitions} repetitions, at the window `multiexp` chooses."
    )
    .unwrap();
    writeln!(markdown).unwrap();
    writeln!(
        markdown,
        "| group | terms | window bits | one base at a time, milliseconds | the engine's buckets, milliseconds | \
         speed against one at a time |"
    )
    .unwrap();
    writeln!(markdown, "|---|---:|---:|---:|---:|---:|").unwrap();
    for shape in &shapes {
        let chosen = shape
            .timings
            .iter()
            .find(|timing| timing.bits == shape.chosen)
            .expect("the chosen window is among those timed")
            .fastest();
        writeln!(
            markdown,
            "| {} | {} | {} | {:.2} | {:.2} | {:.3} |",
            shape.group,
            shape.terms,
            shape.chosen,
            shape.one_at_a_time.fastest(),
            chosen,
            shape.one_at_a_time.fastest() / chosen
        )
        .unwrap();
    }
    writeln!(markdown).unwrap();
    writeln!(
        markdown,
        "### Window sizes of the multiexp with the engine's buckets, on one thread: {cpu}"
    )
    .unwrap();
    writeln!(markdown).unwrap();
    writeln!(
        markdown,
        "Fastest of {repetitions} repetitions. The window `multiexp` chooses is in bold, and each time is also \
         given relative to it and per addition counted."
    )
    .unwrap();
    writeln!(markdown).unwrap();
    writeln!(
        markdown,
        "| group | terms | window bits | additions counted | milliseconds | relative to the chosen window | \
         nanoseconds per addition counted |"
    )
    .unwrap();
    writeln!(markdown, "|---|---:|---:|---:|---:|---:|---:|").unwrap();
    for shape in &shapes {
        let chosen = shape
            .timings
            .iter()
            .find(|timing| timing.bits == shape.chosen)
            .expect("the chosen window is among those timed")
            .fastest();
        for timing in &shape.timings {
            let bits = if timing.bits == shape.chosen {
                format!("**{}**", timing.bits)
            } else {
                timing.bits.to_string()
            };
            writeln!(
                markdown,
                "| {} | {} | {} | {} | {:.2} | {:.4} | {:.1} |",
                shape.group,
                shape.terms,
                bits,
                timing.additions,
                timing.fastest(),
                timing.fastest() / chosen,
                timing.fastest() * 1e6 / timing.additions as f64
            )
            .unwrap();
        }
    }
    print!("{markdown}");

    let mut json = String::new();
    write!(
        json,
        "{{\"cpu\": {cpu:?}, \"repetitions\": {repetitions}, \"shapes\": ["
    )
    .unwrap();
    for (i, shape) in shapes.iter().enumerate() {
        if i > 0 {
            json.push_str(", ");
        }
        write!(
            json,
            "{{\"group\": {:?}, \"terms\": {}, \"chosen_bits\": {}, \
             \"one_at_a_time_milliseconds\": {{\"fastest\": {:.4}, \"median\": {:.4}}}, \"windows\": [",
            shape.group,
            shape.terms,
            shape.chosen,
            shape.one_at_a_time.fastest(),
            shape.one_at_a_time.median()
        )
        .unwrap();
        for (j, timing) in shape.timings.iter().enumerate() {
            if j > 0 {
                json.push_str(", ");
            }
            write!(
                json,
                "{{\"bits\": {}, \"additions\": {}, \"milliseconds\": {{\"fastest\": {:.4}, \"median\": {:.4}}}}}",
                timing.bits,
                timing.additions,
                timing.fastest(),
                timing.median()
            )
            .unwrap();
        }
        json.push_str("]}");
    }
    json.push_str("]}\n");

    if let Some(path) = json_path {
        std::fs::write(path, &json).expect("the JSON file can be written");
    }
    if let Some(path) = markdown_path {
        std::fs::write(path, &markdown).expect("the Markdown file can be written");
    }
}
