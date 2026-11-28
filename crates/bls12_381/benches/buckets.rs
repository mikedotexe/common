//! Fork-only tooling: times the bucket sums of one window of a multi-scalar
//! multiplication, one base at a time against halving in affine coordinates.
//!
//! usage: buckets [--quick] [--json FILE] [--markdown FILE]
//!
//! A shape is a group, a number of bases and a number of buckets: those of
//! the windows of a Sapling spend proof, the bases whose exponent is one
//! (a single bucket), and a small multiexp. The digits are random. Every way
//! of summing takes turns, repetition by repetition, and must give the same
//! buckets. The fastest repetition of each is reported.
//!
//! The ways differ in how many bases are sorted at a time (0 is what the
//! library chooses), in how few additions an inversion is spent on (0
//! likewise) and in the inversion, which the library makes in constant time.

use std::fmt::Write as _;
use std::sync::atomic::Ordering;
use std::time::Instant;

use bls12_381::{
    CHUNK_OVERRIDE, G1Projective, G2Projective, MIN_PAIRS_OVERRIDE, VARTIME_INVERSION,
};
use group::{Curve, CurveAffine};
use rand_core::{Rng, SeedableRng};
use rand_xorshift::XorShiftRng;

#[derive(Clone, Copy, PartialEq)]
enum Way {
    OneAtATime,
    Affine {
        chunk: usize,
        min_pairs: usize,
        vartime: bool,
    },
}

impl Way {
    fn name(&self) -> String {
        match self {
            Way::OneAtATime => "one at a time".to_string(),
            Way::Affine {
                chunk,
                min_pairs,
                vartime,
            } => {
                let mut name = "affine".to_string();
                match *chunk {
                    0 => {}
                    usize::MAX => name += ", everything at once",
                    chunk => write!(name, ", chunks of {chunk}").unwrap(),
                }
                if *min_pairs != 0 {
                    write!(name, ", no fewer than {min_pairs} pairs").unwrap();
                }
                if *vartime {
                    name += ", variable-time inversion";
                }
                name
            }
        }
    }
}

fn bases<G: Curve>(count: usize, rng: &mut XorShiftRng) -> Vec<G::Affine> {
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

#[allow(clippy::too_many_arguments)]
fn measure<G: Curve>(
    group: &str,
    terms: usize,
    buckets: usize,
    ways: &[Way],
    repetitions: usize,
    add_to_buckets: fn(&mut [G], &[G::Affine], &[i32]),
    rng: &mut XorShiftRng,
    report: &mut String,
    json: &mut Vec<String>,
) {
    let bases = bases::<G>(terms, rng);
    // A single bucket is the bases whose exponent is one: all of them.
    let digits: Vec<i32> = (0..terms)
        .map(|_| match buckets {
            1 => 1,
            _ => (rng.next_u64() % (2 * buckets as u64 + 1)) as i32 - buckets as i32,
        })
        .collect();

    let run = |way: Way| -> (f64, Vec<G>) {
        let mut sums = vec![G::identity(); buckets];
        let start = Instant::now();
        match way {
            Way::OneAtATime => {
                for (base, &digit) in bases.iter().zip(&digits) {
                    if digit > 0 {
                        sums[(digit - 1) as usize] += *base;
                    } else if digit < 0 {
                        sums[(-digit - 1) as usize] -= *base;
                    }
                }
            }
            Way::Affine {
                chunk,
                min_pairs,
                vartime,
            } => {
                CHUNK_OVERRIDE.store(chunk, Ordering::Relaxed);
                MIN_PAIRS_OVERRIDE.store(min_pairs, Ordering::Relaxed);
                VARTIME_INVERSION.store(vartime, Ordering::Relaxed);
                add_to_buckets(&mut sums, &bases, &digits);
            }
        }
        (start.elapsed().as_secs_f64() * 1e3, sums)
    };

    let (_, expected) = run(Way::OneAtATime);
    let mut fastest = vec![f64::INFINITY; ways.len()];
    for _ in 0..repetitions {
        for (way, fastest) in ways.iter().zip(fastest.iter_mut()) {
            let (milliseconds, sums) = run(*way);
            assert!(sums == expected, "{group}, {terms} bases: {}", way.name());
            *fastest = fastest.min(milliseconds);
        }
    }

    let reference = fastest[0];
    for (way, &milliseconds) in ways.iter().zip(&fastest) {
        writeln!(
            report,
            "| {group} | {terms} | {buckets} | {} | {milliseconds:.3} | {:.1} | {:.3} |",
            way.name(),
            milliseconds * 1e6 / terms as f64,
            reference / milliseconds
        )
        .unwrap();
        json.push(format!(
            "{{\"group\": {group:?}, \"bases\": {terms}, \"buckets\": {buckets}, \"way\": {:?}, \"milliseconds\": {milliseconds:.5}}}",
            way.name()
        ));
    }
    eprintln!("{group}, {terms} bases, {buckets} buckets: done");
}

fn main() {
    let mut quick = false;
    let mut json_path = None;
    let mut markdown_path = None;
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--quick" => quick = true,
            "--json" => json_path = args.next(),
            "--markdown" => markdown_path = args.next(),
            // What `cargo bench` passes to every benchmark.
            "--bench" => {}
            other => {
                eprintln!("unknown argument {other}");
                std::process::exit(2);
            }
        }
    }

    let affine = |chunk, min_pairs, vartime| Way::Affine {
        chunk,
        min_pairs,
        vartime,
    };
    let mut ways = vec![Way::OneAtATime, affine(0, 0, false), affine(0, 0, true)];
    for chunk in [1024, 2048, 4096, 8192, 16384, 32768, 65536, usize::MAX] {
        ways.push(affine(chunk, 0, false));
    }
    for min_pairs in [8, 16, 32, 64, 96, 128, 256] {
        ways.push(affine(0, min_pairs, false));
    }
    let repetitions = if quick { 3 } else { 9 };

    let mut rng = XorShiftRng::from_seed([
        0x59, 0x62, 0xbe, 0x3d, 0x76, 0x3d, 0x31, 0x8d, 0x17, 0xdb, 0x37, 0x32, 0x54, 0x06, 0xbc,
        0xe5,
    ]);
    let mut report = String::new();
    let mut json = vec![];
    writeln!(
        report,
        "| group | bases | buckets | way of summing | milliseconds | nanoseconds per base | speed against one at a time |"
    )
    .unwrap();
    writeln!(report, "|---|---:|---:|---|---:|---:|---:|").unwrap();
    for (terms, buckets) in [
        (131_071, 4096),
        (28_609, 2048),
        (15_880, 1024),
        (9_265, 512),
        (32_835, 1),
        (1_000, 64),
        (300, 16),
    ] {
        measure::<G1Projective>(
            "G1",
            terms,
            buckets,
            &ways,
            repetitions,
            G1Projective::add_to_buckets_vartime,
            &mut rng,
            &mut report,
            &mut json,
        );
    }
    for (terms, buckets) in [(9_265, 512), (25_842, 1), (1_000, 64), (300, 16)] {
        measure::<G2Projective>(
            "G2",
            terms,
            buckets,
            &ways,
            repetitions,
            G2Projective::add_to_buckets_vartime,
            &mut rng,
            &mut report,
            &mut json,
        );
    }
    // The report goes out before any file is written, so that a path that
    // cannot be written loses nothing.
    print!("{report}");
    if let Some(path) = json_path {
        std::fs::write(path, format!("[{}]\n", json.join(",\n ")))
            .expect("the JSON file can be written");
    }
    if let Some(path) = markdown_path {
        std::fs::write(path, &report).expect("the Markdown file can be written");
    }
}
