#!/usr/bin/env bash
# Runs ./verify once per parameter set and appends CSV rows (all / illumination / viewpoint).
#
# usage: scripts/tune_verify.sh <method> "<method params>" "<verify params>" ["<verify params>" ...]
#   e.g. scripts/tune_verify.sh exact "" "-C 50 -rho 0.8" "-C 50 -rho 0.7"
#        scripts/tune_verify.sh ivfflat "-kclusters 1000 -nprobe 20" "-C 20"
#
# Environment overrides: SET (validation), D (25000), VOCAB (256), OUT (results/verify_tuning.csv),
#                        RUNS (results/runs_verify)
set -euo pipefail
export LC_ALL=C   # "." as the decimal point, whatever the system locale

if [ $# -lt 3 ]; then
    echo "usage: $0 <exact|lsh|hypercube|ivfflat|ivfpq> \"<method params>\" \"<verify params>\" [...]" >&2
    exit 1
fi

method=$1
mparams=$2
shift 2
SET=${SET:-validation}
D=${D:-25000}
VOCAB=${VOCAB:-256}
OUT=${OUT:-results/verify_tuning.csv}
RUNS=${RUNS:-results/runs_verify}

mkdir -p "$(dirname "$OUT")" "$RUNS"
if [ ! -f "$OUT" ]; then
    echo "method,method_params,verify_params,set,D,category,before_R@5,before_R@10,before_mAP@10,matches_R@5,matches_R@10,matches_mAP@10,after_R@5,after_R@10,after_mAP@10,in_top_c,valid,acc1px,acc3px,acc5px,mean_corner_px,cand_ms,verif_ms,total_ms,lt_C,wall_s" > "$OUT"
fi

# row <log> <all|illumination|viewpoint>: the two stderr summary lines of one category, as 19 fields
row() {
    local q p ltc
    q=$(grep -E "^\[verify\] +$2 +[0-9]+ queries" "$1" |
        sed -E 's/.*before R@5 ([0-9.]+) R@10 ([0-9.]+) mAP@10 ([0-9.]+) \| matches R@5 ([0-9.]+) R@10 ([0-9.]+) mAP@10 ([0-9.]+) \| after R@5 ([0-9.]+) R@10 ([0-9.]+) mAP@10 ([0-9.]+).*/\1 \2 \3 \4 \5 \6 \7 \8 \9/')
    p=$(grep -E "^\[verify\] +$2 +pairs " "$1" |
        sed -E 's/.*in Top-C ([0-9]+) +valid ([0-9.]+) +accurate 1px ([0-9.]+) 3px ([0-9.]+) 5px ([0-9.]+) +mean corner error ([0-9.]+|NA) px +\| candidate ([0-9.]+) ms +verification ([0-9.]+) ms +total ([0-9.]+) ms.*/\1 \2 \3 \4 \5 \6 \7 \8 \9/')
    ltc=$(grep -E "^\[verify\] +$2 +pairs " "$1" | sed -E 's/.*\(<C: ([0-9]+)\).*/\1/')
    echo "$q $p $ltc"
}

for vparams in "$@"; do
    tag=$(echo "$mparams $vparams" | tr -d ' -' | tr '.' 'p')
    name="${method}_${tag:-defaults}_${SET}_D${D}"
    log="$RUNS/${name}.log"
    start=$(date +%s.%N)
    # shellcheck disable=SC2086  # params must split into separate arguments
    ./verify -hp hpatches-sequences-release -mir mirflickr -split split.txt \
        -vocab "$VOCAB" -D "$D" -set "$SET" -seed 1 -o "$RUNS/${name}.txt" \
        "-$method" $mparams $vparams 2> "$log"
    wall=$(awk -v a="$start" -v b="$(date +%s.%N)" 'BEGIN { printf "%.1f", b - a }')

    for cat in all illumination viewpoint; do
        printf '%s,"%s","%s",%s,%s,%s,%s,%s\n' "$method" "$mparams" "$vparams" "$SET" "$D" "$cat" \
            "$(row "$log" "$cat" | tr ' ' ',')" "$wall" >> "$OUT"
    done
    read -r b5 b10 bmap m5 m10 mmap a5 a10 amap topc valid acc1 acc3 acc5 corner cand ver tot ltc < <(row "$log" all)
    printf '%-9s %-30s %-28s mAP %s -> %s  valid %s acc5 %s corner %s  verif %s ms  (%ss)\n' \
        "$method" "$mparams" "$vparams" "$bmap" "$amap" "$valid" "$acc5" "$corner" "$ver" "$wall"
done