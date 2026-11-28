#!/usr/bin/env bash
# Builds the proof-faults tool at each revision given and runs it twice, with one thread and with every
# thread: how long each proof took and how many minor page faults it had.
# usage: proof_faults.sh REPO WORK_DIR TOOL_RS OUT_DIR PROOFS REVISION...
set -euo pipefail
repo=$1; work=$2; tool=$3; out=$4; proofs=$5; shift 5
mkdir -p "$out"
src="$work/src"
export CARGO_TARGET_DIR="$work/target"
for revision in "$@"; do
  commit=$(git -C "$repo" rev-parse --verify "$revision^{commit}")
  if [ -e "$src/.git" ]; then
    git -C "$src" checkout --quiet --force --detach "$commit"
    git -C "$src" clean --quiet -fd crates/sapling-crypto/benches
  else
    git -C "$repo" worktree add --quiet --detach "$src" "$commit"
  fi
  cp "$tool" "$src/crates/sapling-crypto/benches/proof_faults.rs"
  printf '\n[[bench]]\nname = "proof_faults"\nharness = false\n' >> "$src/crates/sapling-crypto/Cargo.toml"
  (cd "$src" && cargo bench --locked --package zakura-sapling-crypto --bench proof_faults --no-run) \
    > "$out/${commit:0:12}-build.log" 2>&1
  for threads in one-thread all-threads; do
    if [ "$threads" = one-thread ]; then export RAYON_NUM_THREADS=1; else unset RAYON_NUM_THREADS; fi
    (cd "$src" && cargo bench --locked --package zakura-sapling-crypto --bench proof_faults -- --proofs "$proofs") \
      > "$out/${commit:0:12}-$threads.txt" 2> "$out/${commit:0:12}-$threads.log"
    echo "${commit:0:12} $(git -C "$repo" log -1 --format=%s "$commit" | cut -c1-60), $threads:"
    sed 's/^/    /' "$out/${commit:0:12}-$threads.txt"
  done
  unset RAYON_NUM_THREADS
done
