#!/usr/bin/env bash
# Per-commit speed tracking -- the stats.tinygrad.org idea.
#
# process_replay guards kernel *correctness* across commits; this guards *speed*.
# It runs a fixed set of benchmarks, records each metric keyed by commit SHA and
# date into benchmarks/speed_history.jsonl, and (compare mode) fails if the
# current commit regressed any metric beyond a threshold versus the last recorded
# commit. That makes a performance regression a reviewable, blockable event with
# a SHA attached, exactly as the validated-only policy wants for correctness.
#
# Usage:
#   scripts/speed_track.sh record     append this commit's metrics to the history
#   scripts/speed_track.sh compare    record, then fail on regression vs previous
#
# Env: CML_SPEED_THRESHOLD (fractional regression allowed, default 0.10).
set -euo pipefail

root="$(git rev-parse --show-toplevel)"
cd "$root"
build="$root/build"
hist="$root/benchmarks/speed_history.jsonl"
thresh="${CML_SPEED_THRESHOLD:-0.10}"
mode="${1:-record}"

sha="$(git rev-parse --short HEAD)"
date="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

cmake --build "$build" -j "$(nproc)" --target bench_memory_bandwidth >/dev/null 2>&1

# Collect "metric value" pairs. Higher-is-better metrics are stored as GB/s so a
# drop is a regression; keep every metric's sense consistent (bigger = faster).
collect() {
    "$build/bin/bench_memory_bandwidth" 2>/dev/null | awk '
        /^(sum|copy|triad|matvec)/ { printf "membw_%s %s\n", $1, $3 }'
}

tmp="$(mktemp)"
collect >"$tmp"
if [ ! -s "$tmp" ]; then
    echo "speed_track: no metrics collected" >&2
    rm -f "$tmp"
    exit 1
fi

while read -r metric value; do
    printf '{"sha":"%s","date":"%s","metric":"%s","value":%s}\n' \
        "$sha" "$date" "$metric" "$value" >>"$hist"
done <"$tmp"
echo "speed_track: recorded $(wc -l <"$tmp") metrics for $sha"

if [ "$mode" != "compare" ]; then
    rm -f "$tmp"
    exit 0
fi

# Previous commit = the most recent distinct SHA in the history before this one.
prev="$(awk -F'"' -v cur="$sha" '$4 != cur {s=$4} END {print s}' "$hist" 2>/dev/null || true)"
if [ -z "$prev" ]; then
    echo "speed_track: no prior commit to compare against (baseline recorded)"
    rm -f "$tmp"
    exit 0
fi

regressed=0
while read -r metric value; do
    base="$(awk -F'[:,]' -v m="\"$metric\"" -v s="\"$prev\"" '
        $0 ~ s && $0 ~ m { for(i=1;i<=NF;i++) if($i ~ /value/){gsub(/[^0-9.]/,"",$(i+1)); v=$(i+1)} } END{print v}' "$hist")"
    [ -z "$base" ] && continue
    drop="$(awk -v b="$base" -v v="$value" 'BEGIN{ if(b>0) printf "%.4f", (b-v)/b; else print 0 }')"
    worse="$(awk -v d="$drop" -v t="$thresh" 'BEGIN{print (d>t)?1:0}')"
    if [ "$worse" = "1" ]; then
        printf 'REGRESSION %-14s %s -> %s  (-%.1f%%, limit %.0f%%)\n' \
            "$metric" "$base" "$value" \
            "$(awk -v d="$drop" 'BEGIN{print d*100}')" \
            "$(awk -v t="$thresh" 'BEGIN{print t*100}')" >&2
        regressed=$((regressed + 1))
    fi
done <"$tmp"
rm -f "$tmp"

if [ "$regressed" -gt 0 ]; then
    echo "speed_track: $regressed metric(s) regressed vs $prev" >&2
    exit 1
fi
echo "speed_track: no regression vs $prev"
