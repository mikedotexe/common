#!/usr/bin/env python3
"""Checks that the tests fail on deliberate defects in how a multiexp weighs a bucket against a base.

usage: weight_mutants.py list [GROUP]
       weight_mutants.py check WORKTREE
       weight_mutants.py run WORKTREE TARGET_DIR GROUP [--seconds S] [-- RUNNER ...]

Each defect is one small edit of one file. `run` applies each defect of a group in turn, builds the tests of
the package that should catch it, runs the ones named and restores the file. A defect that no test catches is
reported and makes the exit status 1. With a RUNNER (an emulator, say) the test executable is run under it.

The groups:

- `anywhere`: the rule, the multiexp that follows it, the prover that asks the engine, and the defaults of
  the engine. Any machine catches these.
- `with-lanes`: what the engine says for G1 on a CPU that adds in lanes. Only a CPU with AVX-512 IFMA, or an
  emulator of one, catches these: without the lanes the defect and the code say the same.
- `without-lanes`: what the engine says for G1 on a CPU that does not. A CPU with the lanes cannot catch it.

An edit that changes speed and not results is not here if no test of the windows can see it: what
`multiexp`, which fills buckets one base at a time, says an addition costs.
"""
import json
import os
import pathlib
import signal
import subprocess
import sys

MULTIEXP = "crates/bellman/src/multiexp.rs"
PROVER = "crates/bellman/src/groth16/prover.rs"
PAIRING = "crates/pairing/src/lib.rs"
BUCKETS = "crates/bls12_381/src/buckets.rs"
LANES = "crates/bls12_381/src/buckets/lanes.rs"
PAIRINGS = "crates/bls12_381/src/pairings.rs"

BELLMAN = ("zakura-bellman", "bellman", ["multiexp::", "groth16::tests::"])
CURVE = ("zakura-bls12-381", "bls12_381", ["four_bases_to_an_addition", "test_bases_per_addition"])

ANYWHERE = [
    ("a bucket costs two bases whatever an addition costs", MULTIEXP, BELLMAN,
     "    u128::from(windows) * terms as u128 + 2 * u128::from(bases_per_addition) * buckets\n",
     "    let _ = bases_per_addition;\n    u128::from(windows) * terms as u128 + 2 * buckets\n"),
    ("a bucket costs one addition, not two", MULTIEXP, BELLMAN,
     "    u128::from(windows) * terms as u128 + 2 * u128::from(bases_per_addition) * buckets\n",
     "    u128::from(windows) * terms as u128 + u128::from(bases_per_addition) * buckets\n"),
    ("an addition that is said to cost nothing costs nothing", MULTIEXP, BELLMAN,
     "    let bases_per_addition = bases_per_addition.max(1);\n",
     "    let bases_per_addition = bases_per_addition.max(0);\n"),
    ("the windows are sized as if an addition cost one base", MULTIEXP, BELLMAN,
     "    let c = window_size(term_bases.len(), num_bits, bases_per_addition);\n",
     "    let c = window_size(term_bases.len(), num_bits, 1);\n"),
    ("the widest window that costs the least is chosen", MULTIEXP, BELLMAN,
     "        .min_by_key(|&c| additions(terms, num_bits, c, bases_per_addition))\n",
     "        .rev()\n        .min_by_key(|&c| additions(terms, num_bits, c, bases_per_addition))\n"),
    ("the prover does not ask the engine for the quotient's multiexp", PROVER, BELLMAN,
     "            E::g1_add_to_buckets_vartime,\n            E::g1_bases_per_addition(),\n",
     "            E::g1_add_to_buckets_vartime,\n            1,\n"),
    ("the prover does not ask the engine for the multiexp of the whole witness", PROVER, BELLMAN,
     "        params.get_l(aux_assignment.len())?,\n        FullDensity,\n        aux_assignment.clone(),\n"
     "        E::g1_add_to_buckets_vartime,\n        E::g1_bases_per_addition(),\n",
     "        params.get_l(aux_assignment.len())?,\n        FullDensity,\n        aux_assignment.clone(),\n"
     "        E::g1_add_to_buckets_vartime,\n        1,\n"),
    ("the prover does not ask the engine for a multiexp in G2", PROVER, BELLMAN,
     "        b_input_density,\n        input_assignment,\n        E::g2_add_to_buckets_vartime,\n"
     "        E::g2_bases_per_addition(),\n",
     "        b_input_density,\n        input_assignment,\n        E::g2_add_to_buckets_vartime,\n        1,\n"),
    ("the prover sizes a multiexp in G2 by what G1 costs", PROVER, BELLMAN,
     "        b_input_density,\n        input_assignment,\n        E::g2_add_to_buckets_vartime,\n"
     "        E::g2_bases_per_addition(),\n",
     "        b_input_density,\n        input_assignment,\n        E::g2_add_to_buckets_vartime,\n"
     "        E::g1_bases_per_addition(),\n"),
    ("the default of the engine says two bases to an addition in G1", PAIRING, CURVE,
     "    fn g1_bases_per_addition() -> u32 {\n        1\n    }\n",
     "    fn g1_bases_per_addition() -> u32 {\n        2\n    }\n"),
    ("the default of the engine says two bases to an addition in G2", PAIRING, CURVE,
     "    fn g2_bases_per_addition() -> u32 {\n        1\n    }\n",
     "    fn g2_bases_per_addition() -> u32 {\n        2\n    }\n"),
]

WITH_LANES = [
    ("one base to an addition where the lanes add", BUCKETS, CURVE,
     "    if lanes::on_this_cpu() { 4 } else { 1 }\n",
     "    if lanes::on_this_cpu() { 1 } else { 1 }\n"),
    ("no CPU is said to have the lanes", LANES, CURVE,
     "        super::avx512ifma::Cpu::detect().is_some()\n    }\n    #[cfg(not(target_arch = \"x86_64\"))]\n"
     "    {\n        false\n    }\n}\n",
     "        super::avx512ifma::Cpu::detect().is_some() && false\n    }\n"
     "    #[cfg(not(target_arch = \"x86_64\"))]\n    {\n        false\n    }\n}\n"),
    ("the engine keeps the default for G1", PAIRINGS, CURVE,
     "    fn g1_bases_per_addition() -> u32 {\n        G1Projective::bases_per_addition()\n    }\n",
     "    fn g1_bases_per_addition() -> u32 {\n        1\n    }\n"),
]

WITHOUT_LANES = [
    ("four bases to an addition where no lanes add", BUCKETS, CURVE,
     "    if lanes::on_this_cpu() { 4 } else { 1 }\n",
     "    if lanes::on_this_cpu() { 4 } else { 4 }\n"),
    ("every CPU is said to have the lanes", BUCKETS, CURVE,
     "    if lanes::on_this_cpu() { 4 } else { 1 }\n",
     "    if lanes::on_this_cpu() || true { 4 } else { 1 }\n"),
]

GROUPS = {"anywhere": ANYWHERE, "with-lanes": WITH_LANES, "without-lanes": WITHOUT_LANES}
FILES = [MULTIEXP, PROVER, PAIRING, BUCKETS, LANES, PAIRINGS]


def mutants(group=None):
    return [m for name in GROUPS if group in (None, name) for m in GROUPS[name]]


def originals(worktree):
    return {name: (worktree / name).read_text() for name in FILES}


def misplaced(worktree):
    texts = originals(worktree)
    wrong = []
    for name, file, _, old, new in mutants():
        count = texts[file].count(old)
        if count != 1 or old == new:
            wrong.append(f"{name}: the text to replace occurs {count} times in {file}")
    return wrong


def build(worktree, environment, package, target):
    """Builds a package's tests and returns the executable, or None if they do not compile."""
    done = subprocess.run(
        ["cargo", "test", "--locked", "-p", package, "--lib", "--all-features", "--no-run", "--message-format=json"],
        cwd=worktree, env=environment, capture_output=True, text=True)
    if done.returncode != 0:
        return None
    for line in done.stdout.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if (message.get("reason") == "compiler-artifact" and message.get("profile", {}).get("test")
                and message.get("target", {}).get("name") == target and message.get("executable")):
            return message["executable"]
    return None


def run_tests(command, worktree, environment, seconds):
    """Runs the tests in a process group of their own, so that all of it can be stopped.

    Returns what they printed and their status, which is None if they were stopped.
    """
    process = subprocess.Popen(command, cwd=worktree, env=environment, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, start_new_session=True)
    try:
        output, _ = process.communicate(timeout=seconds)
        return output, process.returncode
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        output, _ = process.communicate()
        return output, None


def main():
    command = sys.argv[1]
    if command == "list":
        for number, (name, file, _, _, _) in enumerate(mutants(sys.argv[2] if len(sys.argv) > 2 else None)):
            print(f"{number}\t{file}\t{name}")
        return
    worktree = pathlib.Path(sys.argv[2])
    wrong = misplaced(worktree)
    if command == "check" or wrong:
        print("\n".join(wrong))
        print(f"{len(mutants()) - len(wrong)} of {len(mutants())} edits find their place")
        sys.exit(1 if wrong else 0)

    target, group = sys.argv[3], sys.argv[4]
    own = sys.argv[5:sys.argv.index("--")] if "--" in sys.argv else sys.argv[5:]
    runner = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    seconds = 600
    while own:
        option, value, own = own[0], own[1], own[2:]
        if option == "--seconds":
            seconds = int(value)
        else:
            sys.exit(f"unknown option {option}")
    environment = {**os.environ, "CARGO_TARGET_DIR": target}
    texts = originals(worktree)
    chosen = GROUPS[group]
    missed = []
    for name, file, (package, library, tests), old, new in chosen:
        path = worktree / file
        try:
            path.write_text(texts[file].replace(old, new))
            executable = build(worktree, environment, package, library)
            if executable is None:
                outcome = "DOES NOT COMPILE"
            else:
                output, status = run_tests([*runner, executable, *tests, "--test-threads", "1"], worktree,
                                           environment, seconds)
                failed = sorted({line.split()[1] for line in output.splitlines()
                                 if line.startswith("test ") and line.rstrip().endswith("FAILED")})
                if failed:
                    outcome = "detected by " + ", ".join(failed)
                elif status is None:
                    outcome = f"THE TESTS DID NOT END IN {seconds} SECONDS"
                elif status != 0:
                    outcome = f"THE TESTS ENDED WITH STATUS {status} AND NONE FAILED"
                else:
                    outcome = "NOT DETECTED"
            if not outcome.startswith("detected"):
                missed.append(name)
            print(f"{name}: {outcome}", flush=True)
        finally:
            path.write_text(texts[file])
    print(f"{len(chosen) - len(missed)} of {len(chosen)} defects detected")
    sys.exit(1 if missed else 0)


if __name__ == "__main__":
    main()
