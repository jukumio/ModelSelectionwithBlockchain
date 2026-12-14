#!/usr/bin/env bash
set -euo pipefail

demo_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
tools_dir="$demo_dir/.tools"

if [[ "$(uname -s)" != "Linux" || "$(uname -m)" != "x86_64" ]]; then
    echo "The pinned demo tools target Linux x86_64." >&2
    exit 1
fi
if [[ -L "$tools_dir" ]]; then
    echo "Use a regular directory for the demo tools: $tools_dir" >&2
    exit 1
fi
mkdir -p -- "$tools_dir"

# Verify the official release assets before installing binaries.
download_dir="$(mktemp -d "$tools_dir/download.XXXXXXXX")"
trap 'rm -f -- "$download_dir"/{foundry.tar.gz,solc,anvil,forge}; rmdir -- "$download_dir"' EXIT
download_verified() {
    local url="$1" destination="$2" sha256="$3"
    curl --fail --location --silent --show-error --retry 2 --connect-timeout 15 \
        --output "$destination" "$url"
    printf '%s  %s\n' "$sha256" "$destination" | sha256sum --check --status
}

if ! [[ -x "$tools_dir/forge" && -x "$tools_dir/anvil" ]] \
    || [[ "$("$tools_dir/forge" --version)" != "forge Version: 1.7.1"* ]] \
    || [[ "$("$tools_dir/anvil" --version)" != "anvil Version: 1.7.1"* ]]; then
    download_verified \
        'https://github.com/foundry-rs/foundry/releases/download/v1.7.1/foundry_v1.7.1_linux_amd64.tar.gz' \
        "$download_dir/foundry.tar.gz" \
        cf7e688ed0c4c48adffca788b496076e31060b67ac5afe1e43dbb5499c20c88b
    tar -xzf "$download_dir/foundry.tar.gz" -C "$download_dir" anvil forge
    install -m 0755 "$download_dir/anvil" "$download_dir/forge" "$tools_dir/"
fi

solc_hash=9a0fb7e0db2c0641dbae1c5cc645dc686820c83af516226abb1c0a2f76636f25
if ! printf '%s  %s\n' "$solc_hash" "$tools_dir/solc" | sha256sum --check --status; then
    download_verified \
        'https://raw.githubusercontent.com/ethereum/solc-bin/gh-pages/linux-amd64/solc-linux-amd64-v0.8.28+commit.7893614a' \
        "$download_dir/solc" "$solc_hash"
    install -m 0755 "$download_dir/solc" "$tools_dir/solc"
fi
printf 'Demo contract tools: %s\n' "$tools_dir"
