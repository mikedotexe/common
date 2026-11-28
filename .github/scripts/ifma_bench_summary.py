#!/usr/bin/env python3
"""Tabulate Criterion results for the `batch_normalize` benchmark.

usage: ifma_bench_summary.py OUTPUT.json LABEL=CRITERION_DIR [LABEL=CRITERION_DIR ...]

For each labelled Criterion output directory this prints a Markdown table of
the estimate Criterion reports for each arm and batch size, the time per
point, and how many times faster the AVX-512 IFMA arm is than the portable
one. The same numbers go to OUTPUT.json for aggregation across machines.
"""

import json
import pathlib
import sys

GROUP = "g1_batch_normalize"
ARMS = ("portable", "avx512ifma")


def load(root: pathlib.Path) -> dict[str, dict[int, dict[str, float]]]:
    """Returns {arm: {batch size: {"ns", "low", "high"}}}."""
    results: dict[str, dict[int, dict[str, float]]] = {}
    for path in sorted(root.glob(f"{GROUP}/*/*/new/estimates.json")):
        arm, size = path.parts[-4], int(path.parts[-3])
        estimates = json.loads(path.read_text())
        # Criterion prints the regression slope when it has one, else the mean.
        estimate = estimates.get("slope") or estimates["mean"]
        interval = estimate["confidence_interval"]
        results.setdefault(arm, {})[size] = {
            "ns": estimate["point_estimate"],
            "low": interval["lower_bound"],
            "high": interval["upper_bound"],
        }
    return results


def duration(ns: float) -> str:
    return f"{ns / 1e6:.3f} ms" if ns >= 1e6 else f"{ns / 1e3:.2f} µs"


def cell(entry: dict[str, float] | None) -> str:
    if entry is None:
        return "–"
    spread = max(entry["high"] - entry["ns"], entry["ns"] - entry["low"]) / entry["ns"]
    return f"{duration(entry['ns'])} ±{100 * spread:.1f}%"


def table(results: dict[str, dict[int, dict[str, float]]]) -> list[str]:
    lines = [
        "| points | portable | avx512ifma | portable per point | avx512ifma per point | speedup |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    sizes = sorted({size for arm in results.values() for size in arm})
    for size in sizes:
        portable, ifma = (results.get(arm, {}).get(size) for arm in ARMS)
        per_point = [f"{entry['ns'] / size:.0f} ns" if entry else "–" for entry in (portable, ifma)]
        speedup = f"{portable['ns'] / ifma['ns']:.2f}×" if portable and ifma else "–"
        lines.append(
            f"| {size} | {cell(portable)} | {cell(ifma)} | {per_point[0]} | {per_point[1]} | {speedup} |"
        )
    return lines


def main() -> int:
    if len(sys.argv) < 3:
        print(__doc__, file=sys.stderr)
        return 2
    output = pathlib.Path(sys.argv[1])
    collected = {}
    for argument in sys.argv[2:]:
        # The label may itself contain "=", as in "target-cpu=native".
        label, _, root = argument.rpartition("=")
        results = load(pathlib.Path(root))
        if not results:
            print(f"no Criterion estimates under {root}", file=sys.stderr)
            return 1
        collected[label] = results
        print(f"\n**{label}**\n")
        print("\n".join(table(results)))
    output.write_text(json.dumps(collected, indent=1, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
