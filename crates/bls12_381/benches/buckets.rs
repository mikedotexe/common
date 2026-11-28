//! Fork-only tooling: times the bucket sums of one window of a multi-scalar
//! multiplication, one base at a time against halving in affine coordinates,
//! with the pairs of G1 added one at a time or eight at a time in the lanes
//! of AVX-512 IFMA.
//!
//! usage: buckets [--quick] [--json FILE] [--markdown FILE]
//!
//! A shape is a group, a number of bases and a number of buckets: those of
//! the windows of a Sapling spend proof, the bases whose exponent is one
//! (a single bucket), and a small multiexp. The bases are random points and
//! the digits are random. Every way of summing takes turns, repetition by
//! repetition, and must give the same buckets. The fastest repetition of each
//! is reported, with how many levels the lanes added and how many they were
//! asked for and handed back.
//!
//! The ways differ in whether the lanes are used (they are only where the
//! CPU has them), in how many bases are sorted at a time (0 is what the
//! library chooses), in how few additions an inversion is spent on (0
//! likewise), in how many batches of eight pairs are laid out for the lanes
//! at a time (0 likewise) and in the inversion, which the library makes in
//! constant time.

use std::fmt::Write as _;
use std::sync::atomic::Ordering;
use std::time::Instant;

use bls12_381::{
    BLOCK_OVERRIDE, CHUNK_OVERRIDE, G1Projective, G2Projective, LANES_OFF, LEVELS_HANDED_BACK,
    LEVELS_IN_LANES, MIN_PAIRS_OVERRIDE, VARTIME_INVERSION, lanes_available,
};
use group::{Curve, CurveAffine};
use rand_core::{Rng, SeedableRng};
use rand_xorshift::XorShiftRng;

#[derive(Clone, Copy, PartialEq)]
struct Affine {
    lanes: bool,
    chunk: usize,
    min_pairs: usize,
    block: usize,
    vartime: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Way {
    OneAtATime,
    Affine(Affine),
}

impl Way {
    fn name(&self) -> String {
        match self {
            Way::OneAtATime => "one at a time".to_string(),
            Way::Affine(way) => {
                let mut name = if way.lanes {
                    "affine, in lanes".to_string()
                } else {
                    "affine".to_string()
                };
                match way.chunk {
                    0 => {}
                    usize::MAX => name += ", everything at once",
                    chunk => write!(name, ", chunks of {chunk}").unwrap(),
                }
                if way.min_pairs != 0 {
                    write!(name, ", no fewer than {} pairs", way.min_pairs).unwrap();
                }
                if way.block != 0 {
                    write!(name, ", blocks of {} batches", way.block).unwrap();
                }
                if way.vartime {
                    name += ", variable-time inversion";
                }
                name
            }
        }
    }
}

/// Points that have nothing to do with one another.
///
/// Multiples of one point at even steps will not do. With signed digits a
/// bucket adds some of them and subtracts others, and the difference of two
/// of them depends only on how far apart they are, so the sums of two pairs
/// are the same point, or each other's negatives, whenever the pairs are as
/// far apart. The lanes hand back a level in which two points share an `x`,
/// which the bases of a proof seldom do.
fn bases<G: Curve>(count: usize, rng: &mut XorShiftRng) -> Vec<G::Affine> {
    let points: Vec<G> = (0..count).map(|_| G::random(&mut *rng)).collect();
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

    let run = |way: Way| -> (f64, Vec<G>, [usize; 2]) {
        let mut sums = vec![G::identity(); buckets];
        LEVELS_IN_LANES.store(0, Ordering::Relaxed);
        LEVELS_HANDED_BACK.store(0, Ordering::Relaxed);
        if let Way::Affine(way) = way {
            LANES_OFF.store(!way.lanes, Ordering::Relaxed);
            CHUNK_OVERRIDE.store(way.chunk, Ordering::Relaxed);
            MIN_PAIRS_OVERRIDE.store(way.min_pairs, Ordering::Relaxed);
            BLOCK_OVERRIDE.store(way.block, Ordering::Relaxed);
            VARTIME_INVERSION.store(way.vartime, Ordering::Relaxed);
        }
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
            Way::Affine(_) => add_to_buckets(&mut sums, &bases, &digits),
        }
        let milliseconds = start.elapsed().as_secs_f64() * 1e3;
        let levels = [
            LEVELS_IN_LANES.load(Ordering::Relaxed),
            LEVELS_HANDED_BACK.load(Ordering::Relaxed),
        ];
        (milliseconds, sums, levels)
    };

    let (_, expected, _) = run(Way::OneAtATime);
    let mut fastest = vec![f64::INFINITY; ways.len()];
    // The levels of a way are the same in every repetition.
    let mut levels = vec![[0; 2]; ways.len()];
    for _ in 0..repetitions {
        for ((way, fastest), levels) in ways.iter().zip(fastest.iter_mut()).zip(levels.iter_mut()) {
            let (milliseconds, sums, counted) = run(*way);
            assert!(sums == expected, "{group}, {terms} bases: {}", way.name());
            *fastest = fastest.min(milliseconds);
            *levels = counted;
        }
    }

    let reference = fastest[0];
    for ((way, &milliseconds), [in_lanes, handed_back]) in ways.iter().zip(&fastest).zip(levels) {
        writeln!(
            report,
            "| {group} | {terms} | {buckets} | {} | {milliseconds:.3} | {:.1} | {:.3} |",
            way.name(),
            milliseconds * 1e6 / terms as f64,
            reference / milliseconds
        )
        .unwrap();
        json.push(format!(
            "{{\"group\": {group:?}, \"bases\": {terms}, \"buckets\": {buckets}, \"way\": {:?}, \"milliseconds\": {milliseconds:.5}, \"levels_in_lanes\": {in_lanes}, \"levels_handed_back\": {handed_back}}}",
            way.name()
        ));
        if handed_back != 0 {
            eprintln!(
                "{group}, {terms} bases, {buckets} buckets, {}: the lanes handed back {handed_back} levels and added {in_lanes}",
                way.name()
            );
        }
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

    let lanes = lanes_available();
    eprintln!("lanes of AVX-512 IFMA: {lanes}");
    let plain = Affine {
        lanes: false,
        chunk: 0,
        min_pairs: 0,
        block: 0,
        vartime: false,
    };
    let in_lanes = Affine {
        lanes: true,
        ..plain
    };

    // One pair at a time, with what was swept when the lanes were not there.
    let mut g1_ways = vec![
        Way::OneAtATime,
        Way::Affine(plain),
        Way::Affine(Affine {
            vartime: true,
            ..plain
        }),
    ];
    if lanes {
        g1_ways.push(Way::Affine(in_lanes));
        g1_ways.push(Way::Affine(Affine {
            vartime: true,
            ..in_lanes
        }));
        for chunk in [2048, 4096, 8192, 16384, 32768, 65536, usize::MAX] {
            for vartime in [false, true] {
                g1_ways.push(Way::Affine(Affine {
                    chunk,
                    vartime,
                    ..in_lanes
                }));
            }
        }
        for min_pairs in [16, 32, 64, 96, 128, 192, 256, 512, 1024] {
            for vartime in [false, true] {
                g1_ways.push(Way::Affine(Affine {
                    min_pairs,
                    vartime,
                    ..in_lanes
                }));
            }
        }
        for block in [1, 2, 4, 8, 16, 32, 64, 1 << 20] {
            g1_ways.push(Way::Affine(Affine { block, ..in_lanes }));
        }
    }
    let g2_ways = [Way::OneAtATime, Way::Affine(plain)];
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
        (131_071, 1024),
        (28_609, 2048),
        (28_609, 512),
        (15_880, 1024),
        (9_265, 512),
        (9_265, 128),
        (32_835, 1),
        (1_000, 64),
        (300, 16),
    ] {
        measure::<G1Projective>(
            "G1",
            terms,
            buckets,
            &g1_ways,
            repetitions,
            G1Projective::add_to_buckets_vartime,
            &mut rng,
            &mut report,
            &mut json,
        );
    }
    for (terms, buckets) in [(9_265, 512), (25_842, 1)] {
        measure::<G2Projective>(
            "G2",
            terms,
            buckets,
            &g2_ways,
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
        std::fs::write(
            path,
            format!(
                "{{\"lanes\": {lanes}, \"bases\": \"random points\", \"timings\": [{}]}}\n",
                json.join(",\n ")
            ),
        )
        .expect("the JSON file can be written");
    }
    if let Some(path) = markdown_path {
        std::fs::write(path, &report).expect("the Markdown file can be written");
    }
}
