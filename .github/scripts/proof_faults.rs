//! Fork-only tooling: makes Sapling spend proofs one after another and
//! prints, for each, how long it took and how many minor page faults the
//! process had while making it. A page fault is what a program pays the first
//! time it touches memory the system has just given it, so the count says
//! whether a prover keeps asking for fresh working memory.
//!
//! The parameters, the witness and each proof's two blinding scalars all come
//! from one seeded generator, as in `benches/circuit.rs` and in
//! `proof_bytes.rs`, which this is a copy of with the counting added.
//!
//! usage: proof_faults [--proofs N]

use bellman::groth16::*;
use bls12_381::Bls12;
use group::ff::Field;
use rand::{Rng, RngExt, SeedableRng};
use rand_xorshift::XorShiftRng;
use sapling_crypto::{
    Diversifier,
    circuit::{Spend, ValueCommitmentOpening},
    keys::ExpandedSpendingKey,
    value::NoteValue,
};

const TREE_DEPTH: usize = 32;

/// How many minor page faults this process has had, on Linux: the tenth
/// field of `/proc/self/stat`, which counts every thread.
fn minor_faults() -> Option<u64> {
    let stat = std::fs::read_to_string("/proc/self/stat").ok()?;
    // The second field is the name of the executable in parentheses, and
    // may itself have spaces.
    let after_name = &stat[stat.rfind(')')? + 1..];
    after_name.split_whitespace().nth(7)?.parse().ok()
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let proofs: usize = args
        .iter()
        .position(|arg| arg == "--proofs")
        .map_or(3, |i| args[i + 1].parse().unwrap());

    let mut rng = XorShiftRng::from_seed([
        0x59, 0x62, 0xbe, 0x3d, 0x76, 0x3d, 0x31, 0x8d, 0x17, 0xdb, 0x37, 0x32, 0x54, 0x06, 0xbc,
        0xe5,
    ]);
    let groth_params = generate_random_parameters::<Bls12, _, _>(
        Spend {
            value_commitment_opening: None,
            proof_generation_key: None,
            payment_address: None,
            commitment_randomness: None,
            ar: None,
            auth_path: vec![None; TREE_DEPTH],
            anchor: None,
        },
        &mut rng,
    )
    .unwrap();

    for index in 0..proofs {
        // A fresh witness for each proof.
        let value_commitment = ValueCommitmentOpening {
            value: NoteValue::from_raw(rng.next_u64() >> 12),
            randomness: jubjub::Fr::random(&mut rng),
        };
        let sk: [u8; 32] = rng.random();
        let expsk = ExpandedSpendingKey::from_spending_key(&sk);
        let proof_generation_key = expsk.proof_generation_key();
        let viewing_key = proof_generation_key.to_viewing_key();
        let payment_address = loop {
            let diversifier = {
                let mut d = [0; 11];
                rng.fill_bytes(&mut d);
                Diversifier(d)
            };
            if let Some(p) = viewing_key.to_payment_address(diversifier) {
                break p;
            }
        };
        let commitment_randomness = jubjub::Fr::random(&mut rng);
        let auth_path = vec![
            Some((
                bls12_381::Scalar::random(&mut rng),
                !rng.next_u32().is_multiple_of(2),
            ));
            TREE_DEPTH
        ];
        let ar = jubjub::Fr::random(&mut rng);
        let anchor = bls12_381::Scalar::random(&mut rng);

        let faults_before = minor_faults();
        let start = std::time::Instant::now();
        let proof = create_random_proof(
            Spend {
                value_commitment_opening: Some(value_commitment),
                proof_generation_key: Some(proof_generation_key),
                payment_address: Some(payment_address),
                commitment_randomness: Some(commitment_randomness),
                ar: Some(ar),
                auth_path,
                anchor: Some(anchor),
            },
            &groth_params,
            &mut rng,
        )
        .unwrap();
        let milliseconds = start.elapsed().as_secs_f64() * 1e3;
        let faults = faults_before
            .zip(minor_faults())
            .map_or("unknown".to_string(), |(before, after)| {
                (after - before).to_string()
            });
        std::hint::black_box(proof);
        println!(
            "proof {}: {milliseconds:.1} ms, minor page faults {faults}",
            index + 1
        );
    }
    // The most memory the process held at once.
    if let Ok(status) = std::fs::read_to_string("/proc/self/status") {
        for line in status.lines().filter(|line| line.starts_with("VmHWM")) {
            println!("{line}");
        }
    }
}
