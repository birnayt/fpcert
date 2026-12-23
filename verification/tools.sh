#!/usr/bin/env bash
# Install in the supplied directory, leaving system toolchains unchanged.
set -euo pipefail
mode="${1:-all}"
prefix="${2:?usage: bash verification/tools.sh all|checker /path/to/tool-dir}"
mkdir -p "$prefix/bin"
prefix="$(cd "$prefix" && pwd)"
checkout() {
    local repo="$1" rev="$2" target="$3"
    git init -q "$target"
    git -C "$target" fetch -q --depth=1 "https://github.com/$repo.git" "$rev"
    git -C "$target" checkout -q --detach FETCH_HEAD
    test "$(git -C "$target" rev-parse HEAD)" = "$rev"
}
checkout ammkrn/nanoda_lib 7aa17cf6d5aca6a298db935f5a317076db2d1e25 "$prefix/nanoda"
rustup toolchain install 1.94.0 --profile minimal --no-self-update
cargo +1.94.0 build --release --locked --bin nanoda_bin --manifest-path "$prefix/nanoda/Cargo.toml"
cp "$prefix/nanoda/target/release/nanoda_bin" "$prefix/bin/"
if [[ "$mode" == checker ]]; then exit 0; fi
test "$mode" = all
export ELAN_TOOLCHAIN="$(cat lean/lean-toolchain)"
checkout leanprover/lean4export 076e8e57707e813375e8f9da8bf989799ace9680 "$prefix/lean4export"
(cd "$prefix/lean4export" && lake build lean4export)
cp "$prefix/lean4export/.lake/build/bin/lean4export" "$prefix/bin/"
(cd lean && lake build microscaling kernel_proofs)
