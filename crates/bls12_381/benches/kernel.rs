//! Fork-only tooling: times the operations that one level of the bucket sums
//! of G1 is made of, each by itself, and the sums of one bucket beside them.
//!
//! usage: kernel [--quick] [--json FILE] [--markdown FILE]
//!
//! A level adds the points of a bucket in pairs. For every pair it spends
//! six multiplications of the field, and in the lanes of AVX-512 IFMA six
//! multiplications for every eight pairs. The operations timed here:
//!
//! - the field's multiplication, in one chain and in four chains that share
//!   nothing, and its constant-time inversion;
//! - the multiplication in lanes as a level calls it, likewise in one chain
//!   and in four, where the CPU has the lanes;
//! - what a level does to eight pairs besides the arithmetic: laying their
//!   coordinates out, reading them into lanes and writing two back.
//!
//! Beside them, the sums of one bucket of random points: one base at a time,
//! in pairs with every pair by itself, and in pairs in lanes. One bucket is
//! nothing but levels, so a base costs what its share of a level costs.
//!
//! Every operation runs in a loop long enough to time, several times over,
//! and the fastest time is reported.
//!
//! The sums of one bucket are then timed in other company, because a sum
//! allocates its working memory and what the allocator hands it depends on
//! what the process did before: every way by itself, the ways taking turns,
//! and every way by itself again after a large block was allocated and freed
//! (which makes glibc keep freed memory instead of returning it). Each
//! reports the page faults of its last sum, where the system counts them.

use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::Ordering;
use std::time::Instant;

use bls12_381::{G1Affine, G1Projective, LANES_OFF, kernel_bench, lanes_available};
use group::Group;
use rand_core::SeedableRng;
use rand_xorshift::XorShiftRng;

/// The fastest of `repetitions` runs, in nanoseconds.
fn fastest(repetitions: usize, mut run: impl FnMut()) -> f64 {
    let mut best = f64::INFINITY;
    for _ in 0..repetitions {
        let start = Instant::now();
        run();
        best = best.min(start.elapsed().as_secs_f64() * 1e9);
    }
    best
}

/// How many minor page faults this process has had, on Linux: the tenth
/// field of `/proc/self/stat`, which counts every thread.
fn minor_faults() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // The second field is the name of the executable in parentheses, and
    // may itself have spaces.
    let after_name = &stat[stat.rfind(')')? + 1..];
    after_name.split_whitespace().nth(7)?.parse().ok()
}

/// One sum's time in nanoseconds and its minor page faults.
type Run = (f64, Option<u64>);

fn timed(mut run: impl FnMut()) -> Run {
    let before = minor_faults();
    let start = Instant::now();
    run();
    let nanoseconds = start.elapsed().as_secs_f64() * 1e9;
    let faults = before
        .zip(minor_faults())
        .map(|(before, after)| after - before);
    (nanoseconds, faults)
}

struct Timing {
    what: &'static str,
    /// How many operations one run makes.
    operations: usize,
    /// How many multiplications of the field one operation stands for.
    field_multiplications: usize,
    nanoseconds: f64,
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

    let lanes = lanes_available();
    eprintln!("lanes of AVX-512 IFMA: {lanes}");
    let repetitions = if quick { 3 } else { 15 };
    // A run of each loop takes some tens of milliseconds.
    let scale = if quick { 10 } else { 1 };

    if lanes {
        for rounds in [1, 2, 7] {
            assert_eq!(
                kernel_bench::lanes_mul_agrees(rounds),
                Some(true),
                "{rounds} multiplications in lanes are not what the field makes of them"
            );
        }
    }

    let mut timings = vec![];
    let mut time = |what, operations: usize, field_multiplications, run: &mut dyn FnMut()| {
        let nanoseconds = fastest(repetitions, run);
        eprintln!("{what}: {:.2} ns", nanoseconds / operations as f64);
        timings.push(Timing {
            what,
            operations,
            field_multiplications,
            nanoseconds,
        });
    };

    let rounds = 1_000_000 / scale;
    time(
        "a multiplication of the field, in one chain",
        rounds,
        1,
        &mut || {
            black_box(kernel_bench::fp_mul_chain(black_box(rounds)));
        },
    );
    let rounds = 250_000 / scale;
    time(
        "a multiplication of the field, in four chains",
        4 * rounds,
        1,
        &mut || {
            black_box(kernel_bench::fp_mul_apart(black_box(rounds)));
        },
    );
    let rounds = 2_000 / scale;
    time("an inversion of the field", rounds, 0, &mut || {
        black_box(kernel_bench::fp_invert_chain(black_box(rounds)));
    });
    if lanes {
        let rounds = 400_000 / scale;
        time(
            "a multiplication in lanes, in one chain",
            rounds,
            8,
            &mut || {
                black_box(kernel_bench::lanes_mul_chain(black_box(rounds)));
            },
        );
        let rounds = 100_000 / scale;
        time(
            "a multiplication in lanes, in four chains",
            4 * rounds,
            8,
            &mut || {
                black_box(kernel_bench::lanes_mul_apart(black_box(rounds)));
            },
        );
        let rounds = 10_000 / scale;
        time(
            "a batch laid out, read into lanes and written back",
            16 * rounds,
            0,
            &mut || {
                black_box(kernel_bench::lanes_convert(black_box(rounds)));
            },
        );
    }

    // One bucket: every base has the digit one.
    let count = 32_768 / scale;
    let mut rng = XorShiftRng::from_seed([
        0x59, 0x62, 0xbe, 0x3d, 0x76, 0x3d, 0x31, 0x8d, 0x17, 0xdb, 0x37, 0x32, 0x54, 0x06, 0xbc,
        0xe5,
    ]);
    let points: Vec<G1Projective> = (0..count).map(|_| G1Projective::random(&mut rng)).collect();
    let mut bases = vec![G1Affine::identity(); count];
    G1Projective::batch_normalize(&points, &mut bases);
    let digits = vec![1; count];
    let expected: G1Projective = bases
        .iter()
        .fold(G1Projective::identity(), |sum, base| sum + base);

    let mut ways = vec![
        ("one base at a time", None),
        ("in pairs, every pair by itself", Some(false)),
    ];
    if lanes {
        ways.push(("in pairs, in lanes", Some(true)));
    }
    let sum = |way: &str, in_lanes: Option<bool>| {
        let mut sums = [G1Projective::identity()];
        match in_lanes {
            None => {
                for base in &bases {
                    sums[0] += base;
                }
            }
            Some(in_lanes) => {
                LANES_OFF.store(!in_lanes, Ordering::Relaxed);
                G1Projective::add_to_buckets_vartime(&mut sums, &bases, &digits);
            }
        }
        assert!(sums[0] == expected, "{way}");
    };

    // Every run of every way, by the company it was timed in.
    let mut companies: Vec<(&str, Vec<Vec<Run>>)> = vec![];
    let mut runs = vec![vec![]; ways.len()];
    for (runs, &(way, in_lanes)) in runs.iter_mut().zip(&ways) {
        for _ in 0..repetitions {
            runs.push(timed(|| sum(way, in_lanes)));
        }
    }
    companies.push(("every way by itself", runs));

    let mut runs = vec![vec![]; ways.len()];
    for _ in 0..repetitions {
        for (runs, &(way, in_lanes)) in runs.iter_mut().zip(&ways) {
            runs.push(timed(|| sum(way, in_lanes)));
        }
    }
    companies.push(("the ways taking turns", runs));

    // glibc hands a freed block of this size back to the system and, from
    // then on, keeps smaller ones for the next allocation.
    drop(black_box(vec![1u8; 24 << 20]));
    let mut runs = vec![vec![]; ways.len()];
    for (runs, &(way, in_lanes)) in runs.iter_mut().zip(&ways) {
        for _ in 0..repetitions {
            runs.push(timed(|| sum(way, in_lanes)));
        }
    }
    companies.push((
        "every way by itself, after 24 MB were allocated and freed",
        runs,
    ));
    LANES_OFF.store(false, Ordering::Relaxed);

    let best = |runs: &[Run]| runs.iter().map(|run| run.0).fold(f64::INFINITY, f64::min);
    let mut sums_of_one_bucket = vec![];
    for (&(way, _), runs) in ways.iter().zip(&companies[0].1) {
        eprintln!(
            "the sum of one bucket, {way}: {:.2} ns for each base",
            best(runs) / count as f64
        );
        sums_of_one_bucket.push((way, best(runs)));
    }

    let mut report = String::new();
    writeln!(
        report,
        "| operation | nanoseconds | for each multiplication of the field it stands for |"
    )
    .unwrap();
    writeln!(report, "|---|---:|---:|").unwrap();
    let mut json = vec![];
    for timing in &timings {
        let each = timing.nanoseconds / timing.operations as f64;
        let per_field = match timing.field_multiplications {
            0 => String::new(),
            n => format!("{:.2}", each / n as f64),
        };
        writeln!(report, "| {} | {each:.2} | {per_field} |", timing.what).unwrap();
        json.push(format!(
            "{{\"what\": {:?}, \"nanoseconds\": {each:.4}, \"field_multiplications\": {}}}",
            timing.what, timing.field_multiplications
        ));
    }
    writeln!(report).unwrap();
    writeln!(
        report,
        "| the sum of one bucket of {count} bases | nanoseconds for each base |"
    )
    .unwrap();
    writeln!(report, "|---|---:|").unwrap();
    let mut json_sums = vec![];
    for (way, nanoseconds) in &sums_of_one_bucket {
        let each = nanoseconds / count as f64;
        writeln!(report, "| {way} | {each:.2} |").unwrap();
        json_sums.push(format!(
            "{{\"way\": {way:?}, \"nanoseconds_per_base\": {each:.4}}}"
        ));
    }

    writeln!(report).unwrap();
    writeln!(
        report,
        "| the same sum, timed in the company of | way | fastest, nanoseconds for each base | median | \
         minor page faults of the first sum | of the last |"
    )
    .unwrap();
    writeln!(report, "|---|---|---:|---:|---:|---:|").unwrap();
    let mut json_companies = vec![];
    let faults = |run: Option<&Run>| run.and_then(|run| run.1);
    let shown = |faults: Option<u64>| faults.map_or(String::new(), |faults| faults.to_string());
    let json_of =
        |faults: Option<u64>| faults.map_or("null".to_string(), |faults| faults.to_string());
    for (company, runs_of_ways) in &companies {
        for (&(way, _), runs) in ways.iter().zip(runs_of_ways) {
            let mut times: Vec<f64> = runs.iter().map(|run| run.0 / count as f64).collect();
            times.sort_by(f64::total_cmp);
            let (fastest, median) = (times[0], times[times.len() / 2]);
            let (first, last) = (faults(runs.first()), faults(runs.last()));
            writeln!(
                report,
                "| {company} | {way} | {fastest:.2} | {median:.2} | {} | {} |",
                shown(first),
                shown(last)
            )
            .unwrap();
            json_companies.push(format!(
                "{{\"company\": {company:?}, \"way\": {way:?}, \"nanoseconds_per_base\": {fastest:.4}, \
                 \"median_nanoseconds_per_base\": {median:.4}, \"minor_faults_first\": {}, \
                 \"minor_faults_last\": {}}}",
                json_of(first),
                json_of(last)
            ));
        }
    }

    // The report goes out before any file is written, so that a path that
    // cannot be written loses nothing.
    print!("{report}");
    if let Some(path) = json_path {
        std::fs::write(
            path,
            format!(
                "{{\"lanes\": {lanes}, \"bases\": {count}, \"operations\": [{}],\n \"one_bucket\": [{}],\n \
                 \"one_bucket_in_company\": [{}]}}\n",
                json.join(",\n "),
                json_sums.join(",\n "),
                json_companies.join(",\n ")
            ),
        )
        .expect("the JSON file can be written");
    }
    if let Some(path) = markdown_path {
        std::fs::write(path, &report).expect("the Markdown file can be written");
    }
}
