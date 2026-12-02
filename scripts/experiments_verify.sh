#!/usr/bin/env bash
# Every run of the Ergasia 2 study, one phase at a time (uses scripts/tune_verify.sh).
#
# usage: scripts/experiments_verify.sh <phase>
#   rho | tau | trials     verification parameters, Exact retrieval, validation, D = 25000, C = 50
#   C                      C in {20, 50, 100} for all five methods, validation, D = 25000
#   test                   chosen values, all five methods, test set, D = 1000 5000 10000 25000
#   test_C                 C in {20, 50, 100} on test, D = 25000 (reported, not used for selection)
#
# Results: results/verify_<phase>.csv (one row per run and category: all / illumination / viewpoint)
# Per-run output files and stderr logs: results/runs_verify/
set -euo pipefail
cd "$(dirname "$0")/.."

# ---- Retrieval parameters: the values chosen in Ergasia 1 (not re-tuned) ----
LSH_BEST="-k 8 -L 20 -w 0.1"
HYPERCUBE_BEST="-kproj 14 -w 0.1 -M 5000 -probes 1000"
IVFFLAT_BEST="-kclusters 1000 -nprobe 20"
IVFPQ_BEST="-kclusters 1000 -nprobe 20 -M 128 -nbits 6"

# ---- Verification parameters: fill in after each tuning phase ----
RHO_BEST=0.7          # after phase rho
TAU_BEST=10            # after phase tau
TRIALS_BEST="-T 2000 -adaptive 1"   # after phase trials
C_BEST=50             # after phase C
P=0.99                # fixed, as the assignment asks

V() { echo "-rho $RHO_BEST -tau $TAU_BEST $TRIALS_BEST -p $P"; }   # current verification params

run() {   # run <csv> <method> "<method params>" "<verify params>"...
    local csv=$1
    shift
    OUT="results/$csv" scripts/tune_verify.sh "$@"
}

all_methods() {   # all_methods <csv> "<verify params>"
    run "$1" exact "" "$2"
    run "$1" lsh "$LSH_BEST" "$2"
    run "$1" hypercube "$HYPERCUBE_BEST" "$2"
    run "$1" ivfflat "$IVFFLAT_BEST" "$2"
    run "$1" ivfpq "$IVFPQ_BEST" "$2"
}

case "${1:-}" in
rho)      # 6 runs, ~4 min each
    for rho in 0.6 0.7 0.75 0.8 0.85 0.9; do
        run verify_rho.csv exact "" "-C 50 -rho $rho -tau 3 -T 2000 -adaptive 1 -p $P"
    done
    ;;

tau)      # 6 runs, ~4 min each
    for tau in 1 2 3 4 6 8; do
        run verify_tau.csv exact "" "-C 50 -rho $RHO_BEST -tau $tau -T 2000 -adaptive 1 -p $P"
    done
    ;;

trials)   # 5 x 2 = 10 runs, ~4 min each
    for T in 50 200 500 2000 5000; do
        for a in 0 1; do
            run verify_trials.csv exact "" "-C 50 -rho $RHO_BEST -tau $TAU_BEST -T $T -adaptive $a -p $P"
        done
    done
    ;;

C)        # 5 methods x 3 values of C = 15 runs, ~1.5 / 4 / 8 min for C = 20 / 50 / 100
    for C in 20 50 100; do
        all_methods verify_C.csv "-C $C $(V)"
    done
    ;;

test)     # final numbers, run once: 5 methods x 4 values of D = 20 runs
    for D in 1000 5000 10000 25000; do
        export SET=test D
        all_methods verify_test.csv "-C $C_BEST $(V)"
    done
    ;;

test_C)   # the C trade-off on test, D = 25000 (C_BEST itself is already in verify_test.csv)
    export SET=test D=25000
    for C in 20 50 100; do
        [ "$C" = "$C_BEST" ] && continue
        all_methods verify_test_C.csv "-C $C $(V)"
    done
    ;;

*)
    sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
    exit 1
    ;;
esac