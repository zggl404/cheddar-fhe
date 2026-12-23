#!/usr/bin/env bash
# Native single-GPU ResNet20 profiling. Only the Markdown report goes to stdout.
set -euo pipefail
umask 077
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
mode=${1:-all}
config=${CONFIG:-1}
arch=${CUDA_ARCH:-90}
jobs=${JOBS:-8}
python=${PYTHON:-python3}
cache="$root/build/profile-deps"
build="$root/build/profile-sm${arch//;/_}"
fail() { echo "Error: $*" >&2; exit 1; }
case "$mode" in
    all|build|profile|report) ;;
    -h|--help) echo 'Usage: CONFIG=1|2|3|all CUDA_ARCH=90 bash scripts/profile_resnet20.sh [all|build|profile|report RUN_DIR]'; exit 0 ;;
    *) fail "Unknown mode $mode" ;;
esac
[[ $config =~ ^(1|2|3|all)$ ]] || fail "CONFIG must be 1, 2, 3 or all"
[[ $arch =~ ^[0-9]+(\;[0-9]+)*$ && $jobs =~ ^[1-9][0-9]*$ ]] || fail "Invalid CUDA_ARCH or JOBS"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-0}
export PATH="${CUDA_HOME:-/usr/local/cuda}/bin:$PATH"
export PYTHONPATH="$cache/python${PYTHONPATH:+:$PYTHONPATH}"
python=$("$python" -c 'import sys; print(sys.executable)') || fail "Python 3 is required"
if [[ $mode == report ]]; then
    [[ $# == 2 ]] || fail "Specify a previous profile directory"
    exec "$python" "$root/scripts/profile_resnet20.py" report "$2"
fi
[[ $# -le 1 ]] || fail "Use --help for supported arguments"
if [[ $mode != build ]]; then
    if [[ -z ${NSYS:-} ]] && ! command -v nsys >/dev/null; then
        for f in /opt/nvidia/*/*/{bin,host/target-linux-x64,target-linux-x64}/nsys; do
            if [[ -x $f ]]; then export NSYS=$f; break; fi
        done
    fi
    NSYS=$(command -v "${NSYS:-nsys}") || fail "Set NSYS to the Nsight Systems CLI path"
    export NSYS
fi

build_model() {
    local nvcc rmm
    nvcc=$(command -v "${NVCC:-nvcc}") || fail "Install a CUDA development toolkit or set NVCC"
    rmm=${CHEDDAR_RMM_INCLUDE_DIR:-$cache/rmm/include}
    if [[ -z ${CHEDDAR_RMM_INCLUDE_DIR:-} && ! -d $rmm/rmm ]]; then
        git clone --depth 1 --branch branch-22.12 https://github.com/rapidsai/rmm.git "$cache/rmm"
    fi
    [[ -d $rmm/rmm ]] || fail "Set CHEDDAR_RMM_INCLUDE_DIR to RMM 22.12's include directory"
    local extra=()
    if [[ -n ${spdlog_DIR:-} ]]; then extra+=("-Dspdlog_DIR=$spdlog_DIR"); fi
    cmake -S "$root" -B "$build" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CUDA_COMPILER="$nvcc" -DCMAKE_CUDA_ARCHITECTURES="$arch" \
        -DBUILD_UNITTEST=OFF -DBUILD_RESNET_EXAMPLE=ON -DBUILD_CNN_EXAMPLE=OFF \
        -DCHEDDAR_NVTX_TRACE=ON -DCHEDDAR_CUDA_EVENT_TRACE=OFF \
        -DCHEDDAR_PLAINTEXT_REFERENCE=OFF -DUSE_GMP=ON \
        -DCHEDDAR_RMM_INCLUDE_DIR="$rmm" "${extra[@]}"
    cmake --build "$build" --parallel "$jobs" --target resnet_cifar
}
if [[ $mode != profile ]]; then
    mkdir -p "$cache" "$build"
    log=$(mktemp "$build/build.XXXXXXXX")
    echo "Building ResNet20 for CUDA architecture $arch. Log: $log" >&2
    trap 'status=$?; if [[ $status != 0 ]]; then tail -n 30 "$log" >&2; fi' EXIT
    build_model >"$log" 2>&1
    trap - EXIT
fi
if [[ $mode != build ]]; then
    exec "$python" "$root/scripts/profile_resnet20.py" profile "$build" --config "$config"
fi
