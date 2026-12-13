#!/usr/bin/env bash
# Run from the project root. Reuse verified historical checkpoints for the original seed pair.
set -euo pipefail
out=${1:?Supply a new output directory}
old=runs/patch-only-20261212
export PYTHONPATH=".${PYTHONPATH:+:$PYTHONPATH}"
if [[ -e "$out" ]]; then
    echo "Choose a new output directory: $out" >&2
    exit 1
fi

train_source() {
    local dest=$1 seed=$2 spec=$3 pool=$4
    shift 4
    local dg=--dg
    if [[ "$spec" == dense-G ]]; then dg=--no-dg; fi
    OMP_NUM_THREADS=4 python -m scn_cp train --device cpu --seed "$seed" --output "$dest" \
        --descriptor-source patch-only --pair-feature patch-mean "$dg" "--$pool" \
        --pair-refinement "${spec#*-}" --no-adaptive-sampling --no-adaptive-stopping "$@"
}

export OMP_NUM_THREADS=3
for spec in dg-A dense-G; do
    for pool in replay no-replay; do
        train_source "$out/smoke/$spec-$pool" 42 "$spec" "$pool" --cache "$old/pairs/smoke/cache" \
            --epochs 2 --base-classes 4 --classes-per-stage 2 --batch-size 8 --replay-mib 16 \
            --pair-count 4 --evaluate-on validation --patch-noise-std 0.05
    done
done
python experiments/stack_readout.py "$out"
python experiments/stack_readout.py "$out" --short
python experiments/stack_readout.py "$out" --confirm
python experiments/stack_prototypes.py "$out"

for spec in dg-A dense-G; do
    for seed in 42 73; do
        train_source "$out/noise/seed-$seed/$spec" "$seed" "$spec" replay \
            --cache artifacts/cub-dinov2-b14 --epochs 10 --patch-noise-std 0.05
    done
    for seed in 401 509; do
        train_source "$out/clean/seed-$seed/$spec" "$seed" "$spec" replay \
            --cache artifacts/cub-dinov2-b14 --epochs 10
    done
done
score_sources() {
    python experiments/stack_readout.py "$out" "$@"
    python experiments/stack_readout.py "$out" --short "$@"
    python experiments/stack_prototypes.py "$out" "$@"
}
score_sources --seeds 42 73 401 509
score_sources --seeds 42 73 --noise
for seed in 401 509; do
    train_source "$out/noise/seed-$seed/dense-G" "$seed" dense-G replay \
        --cache artifacts/cub-dinov2-b14 --epochs 10 --patch-noise-std 0.05
done
python experiments/stack_readout.py "$out" --noise --arch dense-G --seeds 401 509 --confirm
python experiments/verify_stacked.py "$out"
python experiments/verify_stacked.py "$out" --noise --arch dense-G
python experiments/summarize_stacked.py "$out" --confirm
