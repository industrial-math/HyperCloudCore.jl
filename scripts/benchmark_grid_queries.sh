#!/usr/bin/env bash
# Run from the repository root in an instantiated project. The default 1/136
# spacing gives about 10^7 particles. Use the same input and thread counts on
# each revision. To benchmark main before preflight, set GRID_QUERY_MODES=off
# and copy both benchmark files there. Allow for the host neighbour buffers.
#
# Usage: bash scripts/benchmark_grid_queries.sh [inverse spacing [mesh.txt]]
# The optional whitespace-delimited mesh starts with
# Float64|Float32 nv nf has_normals has_curvatures (true/false flags).
# Follow with nv x y z rows, nf i j k tag rows, then nv normal triples
# and nv column-major curvature matrices (nine values) for enabled blocks.
set -euo pipefail

resolution=${1:-136}
mesh=()
if [[ $# -ge 2 ]]; then
    mesh=("$2")
fi

for threads in ${GRID_QUERY_THREADS:-1 4 16}; do
    for mode in ${GRID_QUERY_MODES:-off warn}; do
        timeout "${GRID_QUERY_TIMEOUT:-30m}" julia --project=. --threads="$threads" \
            scripts/benchmark_grid_queries.jl "$resolution" "$mode" "${mesh[@]}"
    done
done
