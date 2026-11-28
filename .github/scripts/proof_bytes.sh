#!/usr/bin/env bash
# Builds the proof-bytes tool at each revision given and prints the SHA-256 of what it prints.
# usage: run.sh REPO WORK_DIR TOOL_RS OUT_DIR REVISION...
set -euo pipefail
repo=$1; work=$2; tool=$3; out=$4; shift 4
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
  cp "$tool" "$src/crates/sapling-crypto/benches/proof_bytes.rs"
  printf '\n[[bench]]\nname = "proof_bytes"\nharness = false\n' >> "$src/crates/sapling-crypto/Cargo.toml"
  (cd "$src" && cargo bench --locked --package zakura-sapling-crypto --bench proof_bytes -- --proofs 3) \
    > "$out/${commit:0:12}.txt" 2> "$out/${commit:0:12}.log"
  # A proof is 192 bytes, so a line of 384 hexadecimal digits.
  proofs=$(awk 'length($0) == 384 && $0 !~ /[^0-9a-f]/' "$out/${commit:0:12}.txt")
  echo "${commit:0:12} $(git -C "$repo" log -1 --format=%s "$commit" | cut -c1-60): $(printf '%s\n' "$proofs" | grep -c .) proofs, SHA-256 $(printf '%s\n' "$proofs" | shasum -a 256 | cut -c1-64)"
done
