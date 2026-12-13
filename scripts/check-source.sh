#!/usr/bin/env bash
set -euo pipefail

root=$(git rev-parse --show-toplevel)
cd "$root"

gitleaks_bin=$1
snapshot=$(mktemp -d)
trap 'rm -rf -- "$snapshot"' EXIT

# Scan only the candidate tree instead of unpacking older Git objects.
git ls-tree -rz --name-only HEAD | while IFS= read -r -d '' path; do
    case "${path##*/}" in
        .env.example) continue ;;
        .env|.env.*|*.pyc|*.pyo)
            printf 'Unexpected tracked file: %s\n' "$path" >&2
            exit 1
            ;;
    esac
done
git archive HEAD | tar -x -C "$snapshot"
"$gitleaks_bin" dir --redact=100 --no-banner --config "$snapshot/.gitleaks.toml" "$snapshot"
python3 -m compileall -q "$snapshot"
