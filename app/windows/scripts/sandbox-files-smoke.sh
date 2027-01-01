#!/usr/bin/env bash
# Run with Python 3 on Linux or WSL. All files live in a temporary sandbox home.
set -euo pipefail
script="$(cd -- "$(dirname -- "$0")" && pwd)/sandbox-files.py"
fixture=$(mktemp -d)
trap 'rm -rf -- "$fixture"' EXIT
export HOME="$fixture"
mkdir -p "$HOME/work/nested"
printf 'original' > "$HOME/work/nested/file.txt"
printf 'outside' > "$HOME/outside"
ln -s "$HOME/outside" "$HOME/work/link.txt"
ln -s "$HOME" "$HOME/work/escape"
run() { python3 "$script" "$@"; }

run list "" | python3 -c 'import json, sys; assert [row["name"] for row in json.load(sys.stdin)["entries"]] == ["nested"]'
[[ $(run preview "nested/file.txt" | base64 -d) == original ]]
for path in "link.txt" "escape/outside" "../outside"; do
    if run download "$path" 2>/dev/null; then echo "Unexpected read: $path" >&2; exit 1; fi
done
printf 'test bytes' | base64 -w0 | run upload "nested/space and quote's.txt"
[[ $(run download "nested/space and quote's.txt" | base64 -d) == 'test bytes' ]]
if printf replace | base64 -w0 | run upload "nested/file.txt" 2>/dev/null; then exit 1; fi
[[ $(cat "$HOME/work/nested/file.txt") == original ]]
[[ -z $(find "$HOME/work" -name '.agents-upload-*' -print) ]]
truncate -s 25000001 "$HOME/work/large"
if run download large 2>/dev/null; then exit 1; fi
echo 'PASS: Sandbox listing, previews, uploads, downloads, path boundaries, size limits and no overwrite.'
