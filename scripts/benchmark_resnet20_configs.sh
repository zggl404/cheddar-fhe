#!/usr/bin/env bash
# Run from the repository root with a Release NVTX build and CIFAR-10 binary test batch.
set -euo pipefail
umask 077
cifar=${1:?provide test_batch.bin}
out=${2:?provide a new result directory}
for worker in resnet_cifar resnet_cifar_reference; do
    [[ -x build/example/$worker ]] || { echo "Build target $worker before running" >&2; exit 1; }
done
accuracy_count=${ACCURACY_COUNT:-100}
if ! [[ $accuracy_count =~ ^[1-9][0-9]*$ ]] || (( accuracy_count < 6 || accuracy_count > 10000 )); then
    echo 'ACCURACY_COUNT must be in [6,10000]' >&2
    exit 1
fi
accuracy_range=${ACCURACY_RANGE:-20}
mkdir "$out"
sha256sum "$cifar" models/resnet20.bin > "$out/inputs.sha256"
python3 - "$cifar" "$out" <<'PY'
import pathlib, sys
data = pathlib.Path(sys.argv[1]).read_bytes()
if len(data) != 10000 * 3073:
    raise ValueError('expected the 10000-record CIFAR-10 test batch')
for group, ids in enumerate(((0,1,2), (0,3,4), (0,5)), 1):
    (pathlib.Path(sys.argv[2]) / f'group{group}.bin').write_bytes(
        b''.join(data[i*3073:(i+1)*3073] for i in ids))
PY
for c in 1 2 3; do
    # Limit each trace to one warmup plus one or two measured images.
    for g in 1 2 3; do
        run="$out/c$c-g$g"
        count=3
        if [[ $g == 3 ]]; then count=2; fi
        echo "$(date -Is) $run"
        timeout -k 10 120 python3 -u scripts/run_inference.py --model resnet20 \
            --resnet-config "$c" --cifar "$out/group$g.bin" --count "$count" --warmup 1 \
            --encode-mode pre --time-nvtx on --time-cpu off --time-cuda-event off \
            --nsys "${NSYS:-nsys}" --timing-dir "$run" --log-format json > "$run.log" 2>&1 || {
                tail -c 900 "$run.log"; exit 1;
            }
    done
done
# Validate the exact timed inputs and default ReLU range separately.
for c in 1 2 3; do
    echo "$(date -Is) profile validation $c"
    build/example/resnet_cifar_reference --resnet-config "$c" --weights models/resnet20.bin \
        --cifar "$cifar" --encode-mode pre --count 6 --log-format json \
        --time-cpu on --numerical-gate strict --timing-file "$out/sample$c.json" \
        > "$out/sample$c.log" 2>&1 || { tail -c 900 "$out/sample$c.log"; exit 1; }
done
# Measure latency without Nsight or synchronized phase timing.
for c in 1 2 3; do
    echo "$(date -Is) latency $c"
    CHEDDAR_GPU_TRACE=0 CHEDDAR_CUDA_EVENT_TRACE=0 build/example/resnet_cifar \
        --resnet-config "$c" --weights models/resnet20.bin --cifar "$cifar" \
        --encode-mode pre --count 6 --log-format json --timing-file "$out/latency$c.json" \
        > "$out/latency$c.log" 2>&1 || { tail -c 900 "$out/latency$c.log"; exit 1; }
done
# The first 100 images exceed the standard ReLU range. Preflight the common
# interval on the polynomial plaintext path before larger encrypted runs.
build/example/resnet_cifar_reference --weights models/resnet20.bin --cifar "$cifar" \
    --mode reference --count "$accuracy_count" --relu-range "$accuracy_range" \
    > "$out/preflight$accuracy_range.log" 2>&1 || {
        tail -c 900 "$out/preflight$accuracy_range.log"; exit 1;
    }
for c in 1 2 3; do
    echo "$(date -Is) reference $c"
    build/example/resnet_cifar_reference --resnet-config "$c" --weights models/resnet20.bin \
        --cifar "$cifar" --encode-mode pre --relu-range "$accuracy_range" --count "$accuracy_count" --log-format json \
        --time-cpu on --numerical-gate strict --timing-file "$out/reference$c.json" \
        > "$out/reference$c.log" 2>&1 || { tail -c 900 "$out/reference$c.log"; exit 1; }
done
