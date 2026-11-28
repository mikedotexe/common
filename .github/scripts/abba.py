#!/usr/bin/env python3
"""Times one Criterion benchmark at two revisions of a repository, in the order A/B/B/A.

usage: abba.py --control REV --candidate REV --package PKG --bench NAME --out DIR
               [--repo DIR] [--work DIR] [--features LIST] [--filter TEXT]
               [--threads N] [--pin CPU] [--rounds N]
               [--control-env NAME=VALUE]... [--candidate-env NAME=VALUE]...

The protocol is fixed here, before anything is measured:

1. Both revisions are built from one worktree into one target directory with the repository's own toolchain:
   `cargo bench --locked --no-run`. The control is built first and the candidate second, so that only what the
   change touches is compiled again. Each benchmark executable is copied aside and its SHA-256 is kept.
2. The executables then run one at a time in the order control, candidate, candidate, control, `--rounds`
   times over. The benchmark is not modified: each process is Criterion's own warm-up followed by its own
   samples, and every sample of every process is written out.
3. A process counts as the median of its samples, in time per iteration. An arm counts as the mean of the
   medians of its processes. The change is candidate / control - 1. The fastest sample of each arm is reported
   beside it, as a second look and not as the result.

`--threads N` sets RAYON_NUM_THREADS for the benchmark processes and `--pin CPU` runs them under
`taskset -c CPU` (Linux only). Nothing else about the machine is controlled; its load average is recorded
around every process so that a disturbed run can be seen.

`--control-env` and `--candidate-env` set an environment variable for the processes of one arm only. With
them the two arms may be the same revision: one executable is then run under two environments, which says
what the environment costs (for example `MALLOC_TOP_PAD_`, which keeps glibc from returning freed memory).

The benchmark runs from its package directory in the worktree, which is at the candidate revision by then: a
benchmark that reads files from its package would read the candidate's files in both arms.

Only the Python standard library, git and cargo are needed.
"""
import argparse
import hashlib
import json
import os
import pathlib
import platform
import shutil
import statistics
import subprocess
import sys
import time


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, text=True).stdout.strip()


def cpu_model():
    """The CPU's model name as `lscpu` (Linux) or `sysctl` (macOS) gives it."""
    for command, prefix in ((["lscpu"], "Model name:"), (["sysctl", "-n", "machdep.cpu.brand_string"], "")):
        try:
            output = subprocess.run(command, check=True, capture_output=True, text=True).stdout
        except (OSError, subprocess.CalledProcessError):
            continue
        for line in output.splitlines():
            if line.startswith(prefix) and line[len(prefix):].strip():
                return line[len(prefix):].strip()
    return platform.processor() or "unknown"


def build(src, target, package, bench, features):
    """Builds the benchmark at the worktree's revision. Returns its executable and its package directory."""
    command = ["cargo", "bench", "--locked", "--package", package, "--bench", bench, "--no-run",
               "--message-format=json"]
    if features:
        command += ["--features", features]
    done = subprocess.run(command, cwd=src, env=dict(os.environ, CARGO_TARGET_DIR=str(target)),
                          stdout=subprocess.PIPE, text=True)
    if done.returncode != 0:
        sys.exit(f"the build failed: {' '.join(command)}")
    found = None
    for line in done.stdout.splitlines():
        try:
            message = json.loads(line)
        except ValueError:
            continue
        if (message.get("reason") == "compiler-artifact" and message.get("executable")
                and message["target"]["name"] == bench and "bench" in message["target"]["kind"]):
            found = (pathlib.Path(message["executable"]), pathlib.Path(message["manifest_path"]).parent)
    if found is None:
        sys.exit(f"cargo did not report an executable for the benchmark {bench!r} of {package!r}")
    return found


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def read_samples(home):
    """Every benchmark the process ran: its name and its samples in nanoseconds per iteration."""
    found = {}
    for path in sorted(home.rglob("new/sample.json")):
        data = json.loads(path.read_text())
        name = "/".join(path.relative_to(home).parts[:-2])
        found[name] = {
            "sampling_mode": data.get("sampling_mode"),
            "samples_ns": [time_ns / iterations for time_ns, iterations in zip(data["times"], data["iters"])],
        }
    return found


def duration(nanoseconds):
    for unit, size in (("s", 1e9), ("ms", 1e6), ("µs", 1e3)):
        if nanoseconds >= size:
            return f"{nanoseconds / size:.3f} {unit}"
    return f"{nanoseconds:.1f} ns"


def environment_note(variables):
    """How an arm's own environment variables are shown, if it has any."""
    if not variables:
        return ""
    return ", run with " + ", ".join(f"`{name}={value}`" for name, value in sorted(variables.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--control", required=True, help="the revision to compare against")
    parser.add_argument("--candidate", required=True, help="the revision with the change")
    parser.add_argument("--package", required=True)
    parser.add_argument("--bench", required=True, help="the name of the Criterion benchmark target")
    parser.add_argument("--out", required=True, type=pathlib.Path, help="where the results go; must not exist")
    parser.add_argument("--repo", default=".", type=pathlib.Path)
    parser.add_argument("--work", type=pathlib.Path, help="worktree and target directory; kept between runs "
                                                          "(default: OUT/work)")
    parser.add_argument("--features")
    parser.add_argument("--filter", help="passed to Criterion: only benchmarks whose name contains it run")
    parser.add_argument("--threads", type=int, help="RAYON_NUM_THREADS for the benchmark processes")
    parser.add_argument("--pin", type=int, help="run the benchmark processes on this CPU with taskset")
    parser.add_argument("--rounds", type=int, default=1, help="how many times to run A/B/B/A (default 1)")
    parser.add_argument("--control-env", action="append", default=[], metavar="NAME=VALUE",
                        help="an environment variable for the control's processes only")
    parser.add_argument("--candidate-env", action="append", default=[], metavar="NAME=VALUE",
                        help="an environment variable for the candidate's processes only")
    args = parser.parse_args()
    extra = {}
    for arm, pairs in (("control", args.control_env), ("candidate", args.candidate_env)):
        if any("=" not in pair for pair in pairs):
            sys.exit(f"--{arm}-env takes NAME=VALUE")
        extra[arm] = dict(pair.split("=", 1) for pair in pairs)

    repo = args.repo.resolve()
    out = args.out.resolve()
    if out.exists():
        sys.exit(f"{out} exists: results are never overwritten")
    work = (args.work or out / "work").resolve()
    if args.pin is not None and shutil.which("taskset") is None:
        sys.exit("--pin needs taskset, which this machine does not have")
    revisions = {arm: git(repo, "rev-parse", "--verify", f"{rev}^{{commit}}")
                 for arm, rev in (("control", args.control), ("candidate", args.candidate))}
    same_revision = revisions["control"] == revisions["candidate"]
    if same_revision and extra["control"] == extra["candidate"]:
        sys.exit("the control and the candidate are the same commit in the same environment")

    out.mkdir(parents=True)
    work.mkdir(parents=True, exist_ok=True)
    src = work / "src"
    target = work / "target"
    binaries = {}
    package_dir = None
    for arm in ("control", "candidate"):
        if (src / ".git").exists():
            if git(src, "status", "--porcelain"):
                sys.exit(f"{src} has uncommitted changes")
            git(src, "checkout", "--quiet", "--detach", revisions[arm])
        else:
            git(repo, "worktree", "add", "--quiet", "--detach", str(src), revisions[arm])
        executable, package_dir = build(src, target, args.package, args.bench, args.features)
        kept = out / "bin" / f"{arm}-{revisions[arm][:12]}"
        kept.parent.mkdir(exist_ok=True)
        shutil.copy2(executable, kept)
        binaries[arm] = kept
    hashes = {arm: sha256(path) for arm, path in binaries.items()}
    if hashes["control"] == hashes["candidate"] and not same_revision:
        sys.exit("the two revisions built the same executable: the change does not reach this benchmark")

    rustc = subprocess.run(["rustc", "-V"], cwd=src, capture_output=True, text=True).stdout.strip()
    record = {
        "protocol": "A/B/B/A: control, candidate, candidate, control; a process is the median of its Criterion "
                    "samples; an arm is the mean of its process medians",
        "package": args.package,
        "bench": args.bench,
        "features": args.features,
        "filter": args.filter,
        "threads": args.threads,
        "pin": args.pin,
        "rounds": args.rounds,
        "rustflags": os.environ.get("RUSTFLAGS", ""),
        "machine": {"cpu": cpu_model(), "logical_cpus": os.cpu_count(), "platform": platform.platform(),
                    "rustc": rustc},
        "control": {"revision": revisions["control"], "sha256": hashes["control"],
                    "environment": extra["control"]},
        "candidate": {"revision": revisions["candidate"], "sha256": hashes["candidate"],
                      "environment": extra["candidate"]},
        "processes": [],
    }

    order = ["control", "candidate", "candidate", "control"] * args.rounds
    for index, arm in enumerate(order):
        home = out / "criterion" / f"{index}-{arm}"
        log = out / "logs" / f"{index}-{arm}.log"
        log.parent.mkdir(exist_ok=True)
        environment = dict(os.environ, CRITERION_HOME=str(home), **extra[arm])
        if args.threads:
            environment["RAYON_NUM_THREADS"] = str(args.threads)
        command = [str(binaries[arm]), "--bench", "--noplot"] + ([args.filter] if args.filter else [])
        if args.pin is not None:
            command = ["taskset", "-c", str(args.pin)] + command
        load_before = os.getloadavg()[0]
        begin = time.time()
        with open(log, "w") as file:
            done = subprocess.run(command, cwd=package_dir, env=environment, stdout=file, stderr=subprocess.STDOUT)
        if done.returncode != 0:
            sys.exit(f"process {index} ({arm}) failed: see {log}")
        benchmarks = read_samples(home)
        if not benchmarks:
            sys.exit(f"process {index} ({arm}) left no Criterion samples under {home}")
        for name, result in benchmarks.items():
            result["median_ns"] = statistics.median(result["samples_ns"])
            result["fastest_ns"] = min(result["samples_ns"])
        record["processes"].append({
            "index": index, "arm": arm, "seconds": round(time.time() - begin, 1),
            "load_average_before": round(load_before, 2), "load_average_after": round(os.getloadavg()[0], 2),
            "benchmarks": benchmarks,
        })
        print(f"process {index} ({arm}): " + ", ".join(
            f"{name} {duration(result['median_ns'])}" for name, result in benchmarks.items()), flush=True)

    names = sorted(set.intersection(*(set(process["benchmarks"]) for process in record["processes"])))
    record["results"] = {}
    for name in names:
        result = {}
        for arm in ("control", "candidate"):
            runs = [process["benchmarks"][name] for process in record["processes"] if process["arm"] == arm]
            result[arm] = {"ns": statistics.mean(run["median_ns"] for run in runs),
                           "fastest_ns": min(run["fastest_ns"] for run in runs)}
        result["change"] = result["candidate"]["ns"] / result["control"]["ns"] - 1
        result["change_of_fastest"] = result["candidate"]["fastest_ns"] / result["control"]["fastest_ns"] - 1
        record["results"][name] = result

    machine = record["machine"]
    lines = [
        f"## A/B/B/A of `{args.bench}` ({args.package}): control `{revisions['control'][:12]}` against "
        f"candidate `{revisions['candidate'][:12]}`", "",
        f"- Machine: {machine['cpu']}, {machine['logical_cpus']} logical CPUs, {machine['platform']}",
        f"- Toolchain: {machine['rustc']}" + (f", RUSTFLAGS `{record['rustflags']}`" if record["rustflags"] else ""),
        f"- Rayon threads: {args.threads or 'default'}; pinned to CPU: {'no' if args.pin is None else args.pin}; "
        f"rounds of A/B/B/A: {args.rounds}",
        f"- Control executable SHA-256 `{hashes['control']}`" + environment_note(extra["control"]),
        f"- Candidate executable SHA-256 `{hashes['candidate']}`" + environment_note(extra["candidate"]), "",
        "A process is the median of its Criterion samples. An arm is the mean of its process medians.", "",
        "| benchmark | control | candidate | change | change of the fastest samples | process medians in run order |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for name, result in record["results"].items():
        trail = ", ".join(f"{process['arm'][:4]} {duration(process['benchmarks'][name]['median_ns'])}"
                          for process in record["processes"])
        lines.append(f"| {name} | {duration(result['control']['ns'])} | {duration(result['candidate']['ns'])} | "
                     f"{100 * result['change']:+.2f}% | {100 * result['change_of_fastest']:+.2f}% | {trail} |")
    markdown = "\n".join(lines) + "\n"
    (out / "abba.json").write_text(json.dumps(record, indent=1) + "\n")
    (out / "abba.md").write_text(markdown)
    print()
    print(markdown, end="")


if __name__ == "__main__":
    main()
