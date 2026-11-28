//! Times `bellman::multiexp::multiexp` at each window size around the one it
//! chooses, on the multiexps of a Sapling spend proof.
//!
//! This is tooling for the fork the change is developed in. `multiexp` picks
//! the window that takes the fewest additions by its own count. This says
//! whether that window is also the fastest on a given machine, and how much is
//! lost when it is not.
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
    Exponent, FullDensity, WINDOW_BITS_OVERRIDE, chosen_window_bits, modeled_additions, multiexp,
};
use bls12_381::{G1Projective, G2Projective, Scalar};
use ff::{Field, PrimeField};
use group::CurveAffine;
use group::prime::PrimeCurve;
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

fn measure<G>(group: &'static str, terms: usize, repetitions: usize, rng: &mut XorShiftRng) -> Shape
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

    WINDOW_BITS_OVERRIDE.store(0, Ordering::Relaxed);
    let expected: G = multiexp(&pool, (bases.clone(), 0), FullDensity, exponents.clone())
        .wait()
        .unwrap();
    for _ in 0..repetitions {
        for timing in timings.iter_mut() {
            WINDOW_BITS_OVERRIDE.store(timing.bits, Ordering::Relaxed);
            let start = Instant::now();
            let sum: G = multiexp(&pool, (bases.clone(), 0), FullDensity, exponents.clone())
                .wait()
                .unwrap();
            timing
                .milliseconds
                .push(start.elapsed().as_secs_f64() * 1e3);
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
    // with the exponents that reach buckets in each of its queries.
    let mut shapes = vec![];
    for terms in [131_071, 28_609, 15_880, 9_265] {
        if quick && terms > 20_000 {
            continue;
        }
        shapes.push(measure::<G1Projective>("G1", terms, repetitions, &mut rng));
        eprintln!("G1, {terms} terms: done");
    }
    shapes.push(measure::<G2Projective>("G2", 9_265, repetitions, &mut rng));
    eprintln!("G2, 9265 terms: done");

    let cpu = cpu_model();
    let mut markdown = String::new();
    writeln!(
        markdown,
        "### Window sizes of `multiexp` on one thread: {cpu}"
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
            "{{\"group\": {:?}, \"terms\": {}, \"chosen_bits\": {}, \"windows\": [",
            shape.group, shape.terms, shape.chosen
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
