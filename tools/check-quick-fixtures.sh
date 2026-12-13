#!/usr/bin/env bash
# Existing parity routes on immutable new files.
set -euo pipefail
binary=${1:?parity binary}
output=${2:?new output directory}
source=${3:?source identity}
mkdir "$output"
"$binary" generate-quick "$output/fixtures"
python3 tools/decode_parity.py seal "$output/fixtures" --generator "$binary" --provenance "$source; original sample bits including wide words"
for backend in native scalar avx2; do
    for threads in 1 2 4 8; do
        python3 tools/decode_parity.py check "$output/fixtures" --binary "$binary" --backend "$backend" --threads "$threads" --output "$output/$backend-$threads.json"
    done
done
