# ResNet GPU activity timing

Current switches and category boundaries are documented in [timing modes](timing-modes.md).
Build with `-DCHEDDAR_NVTX_TRACE=ON`, then pass `--time-nvtx on` to the unified launcher.
ResNet and CNN both provide image/layer scopes. CPU/Event/NVTX switches default OFF;
explicit CLI switches override inherited environment variables.
NVTX adds annotations without synchronization. CPU phase/operation timing synchronizations
are present only when `--time-cpu on` is also requested; numerical checks remain enabled.

## Collection

Use a Nsight Systems release supporting the installed driver. Capture CUDA and
NVTX with CPU sampling/context-switch tracing disabled. For example, after
building the ResNet example and preparing its model/data:

```bash
python3 scripts/run_inference.py --model resnet20 --cifar /data/test_batch.bin \
  --encode-mode pre --key-mode load --key-dir /data/resnet20-keys \
  --time-nvtx on --nsys /path/to/nsys --count 11 --warmup 1 --log-format json \
  --timing-dir /new/path/traced

# Optional: replay the independent audit from retained evidence.
python3 scripts/analyze_gpu_activity.py --sqlite /new/path/traced/nvtx.sqlite \
  --log /new/path/traced/worker.log --output activity --warmup 1
```

Full-process capture keeps profiling boundaries outside the workload. The
analysis selects image-owned `linear_ms`, `bootstrap_ms`, `activation_ms` and
`graph_ops_ms` launches. Input, weight preparation, reference/checking and
resource preparation are excluded from FHE activity totals and retained in the
raw CSV with their own labels. Warmup images are retained but excluded from
the measured aggregates.

Compare baseline / trace / baseline using the same binary, keys, images and
configuration; record mean wall times, both baseline runs and tracing overhead.
Baseline processes leave all three timing switches OFF; CPU wall timing is a separate instrumented run. Do not adjust GPU measurements by
subtracting an overhead estimated from a different run.

## Exclusive attribution

GPU activity is linked to its launching CUDA runtime API by correlation ID.
The launching API's nested NVTX scopes supply image, layer, phase, source,
baby/giant/shared part and operation. The innermost operation owns the record;
parent and child durations are never added twice. A nested HRot in a MinKS
linear transform retains its linear-transform source.

Sources are independent rotation, linear transform, conjugation,
relinearization, dense-to-sparse and sparse-to-dense. Baby and giant subentries
are annotated too because AE convolution can call them directly.

Policy:

- Keyswitch-related kernels include ModUp, PseudoModUp, evaluation-key multiply,
  necessary ciphertext correction, fused baby-step key multiply/correction/permutation,
  ModDown, automorphism and sparse-to-dense.
- ModDownRescale, shared Boot Q/P lifting and permutation/application accumulation
  remain Hybrid. In split mode the common short-base prefix is NonKeyswitch;
  Hybrid must be zero and the analyzer rejects unsplit mixed work. Their internal instruction times are not apportioned.
- Plaintext matrix multiply/accumulation and other FHE work remain Other,
  including when they use the same NTT/PAccum kernel families as key switching.
- Shared ModUp is counted once at the shared part, never once per rotation.
- Memcpy and memset durations are reported separately from kernel durations.

Per image, `keyswitch + hybrid + other = all FHE kernel durations` in integer
nanoseconds. This is an activity-duration partition, not a wall-clock partition.
The analyzer also reports interval union and overlap. Overlapping category
unions must not be summed to reconstruct total elapsed time.

The primary NVTX report uses continuous declared KS/Hybrid stage spans in both
`--split-hybrid on` and `off`: first GPU kernel start to last GPU kernel end,
including internal gaps. Kernel-duration totals above remain diagnostics.
`Inference = KS spans + Hybrid spans + NonKS residual` uses the same run's wall
boundary. Split mode has zero Hybrid; fused mode retains separate mixed stages.
See [stage boundaries](keyswitch-spans.md). Rebuild both inference binaries after
the Hybrid annotation update; older fused traces without stage ownership must
be recollected and are rejected rather than silently treated as kernel sums.

## Audit and limits

`gpu_activities.csv.gz` retains every exported kernel/memcpy/memset record and
its exclusive owner. `breakdown.csv` groups the measured FHE records by source,
part and operation. `summary.json` includes per-image totals, diagnostics,
raw record counts and source breakdowns.

The worker emits `GPU_TRACE_AUDIT` with an independent count of pushed ranges.
With `--log`, analysis requires exact agreement with collected image ranges and
the whole-run range total.
It also checks measured CUDA kernel launches against GPU kernel records,
valid timestamps, duplicate/unmatched records, required source labels, raw
SQLite aggregate totals and integer accounting. CUDA Graph launches are
explicitly unsupported by this first analyzer.

Nsight diagnostics are preserved verbatim. The range census verifies this
application's annotations even if Nsight emits a generic NVTX completeness
warning. It does not establish hardware instruction-level coverage.
Profiling still changes execution overhead; report baseline and
traced wall clocks together.

CPU-only checks:

```bash
c++ -std=c++17 tests/gpu_trace_test.cpp -o /tmp/gpu_trace_test
/tmp/gpu_trace_test
python3 -B tests/gpu_activity_analysis_test.py
```

The analyzer test covers nested owners, delayed GPU execution, MinKS source
inheritance, memory operations, non-FHE exclusion, range/launch census and
rejection of missing correlation/source information.

## CUDA Event comparison

Build with `-DCHEDDAR_CUDA_EVENT_TRACE=ON` to enable a second, independent
runtime switch. Pass `--time-cuda-event on` to the unified launcher;
`--timing-dir /new/path` retains the raw Event CSV and audits for either runner.
Both the build option and runtime switch default to off. NVTX can be enabled independently.

Current inference runners use one event pair per declared KS/Hybrid stage in
both split modes, with a preallocated pool of 131,072 events. They share the
NVTX stage identities and classifications; NonKS is the same-run full Inference
residual. See [stage comparison](keyswitch-spans.md#event-与-nvtx-独立交叉验证).
The primitive-level collector below describes legacy CSV evidence and its
standalone compatibility tests.

The event collector uses the same phase/source/part/operation scopes. Whenever
the effective owner changes inside an FHE phase, it records one event in the
legacy default stream. Adjacent owners share their boundary event; nested
durations are not double counted. LinearTransform retains ownership of nested
HRot operations. Layer labels do not create extra event boundaries.

A pool of 65,536 timing-enabled events is created before inference and reused
after each image. Overflow fails the image. No per-operation synchronization
is added. After the existing image wall boundary, the runner synchronizes the
last event once, reads all elapsed times and writes the CSV. `CUDA_EVENT_IMAGE`
reports event/segment counts, summed elapsed time and readback/output cost.
That readback cost is outside `inference_ms` and remains in process wall time.

```bash
python3 -B scripts/analyze_cuda_events.py --csv /path/events.csv \
  --log /path/worker.log --output event-analysis --warmup 1
```

Event times include memory operations and idle intervals between markers;
they are not kernel-activity sums. Event record commands and host bookkeeping
also perturb execution. Compare baseline / Nsight / Event / both / baseline
with one binary and fixed inputs/keys. The simultaneous run separates the
difference between elapsed intervals and kernel activities from differences
between separate runs. Report readback cost separately and do not subtract
an empty-event calibration from real operation intervals.

V3 records KS boundaries on the parent stream from one host thread. Each parallel region joins its workers before the ending marker. Within a stage, concurrent kernels contribute one elapsed span. Kernel sums remain diagnostic. CUDA Graph replay is outside this timing model.
The GPU test `gpu_event_timing_test` checks nested ownership, exception
restoration and overflow rejection; `tests/cuda_event_analysis_test.py` checks
exclusive aggregation and rejects overlapping or repeated intervals.
