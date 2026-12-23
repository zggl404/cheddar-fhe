#!/usr/bin/env python3
"""Audit and summarize the three ResNet20 runs from benchmark_resnet20_configs.sh."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path

from analyze_gpu_activity import FHE_PHASES

KERNEL_GROUPS = {
    'NTT': 'INTTPhase1 INTTPhase2 NTTPhase1 NTTPhase2 NTTPhase2ForModDown',
    'BConv': 'ModSwitchMatrixMult',
    'IP': 'BSFusedKernel',
    'Elem-Op': ('Sum Sub Neg Mult AddConst SubConst SubOppositeConst CPAccumAdd '
                'Tensor TensorSquare MultImaginaryUnit GSFusedKernel'),
    'Fused': 'BSGSFusedKernel',
    'Other': ('Permute PermuteAccum PermuteAccumAdd ModUpToMax1 ModUpToMax2 '
              'FindPlaintextCompressionLog PackPlaintext'),
}
CATEGORIES = {k: group for group, names in KERNEL_GROUPS.items() for k in names.split()}
PROFILES = {1: (41, 11, 4, 8, 38), 2: (51, 8, 7, 16, 19), 3: (51, 7, 8, 16, 19)}
GROUPS = [(0, 1, 2), (0, 3, 4), (0, 5)]


def category(kernel, op):
    if kernel == 'CPAccum':
        return 'IP' if op in ('key_mult', 'sparse_to_dense') else 'Elem-Op'
    if kernel not in CATEGORIES:
        raise ValueError(f'unclassified kernel {kernel}, op={op}')
    return CATEGORIES[kernel]


def check(condition, message):
    if not condition:
        raise ValueError(message)


def trace(folder, details, counts, phases=None, *, verify_output=False):
    audit = json.loads((folder / 'summary.json').read_text())
    check(audit['nvtx_range_audit']['verified'] and not audit['split_hybrid']
          and not any(audit[k] for k in ('uncorrelated_records', 'duplicate_records',
                                        'accounting_error_ns')), f'{folder} invalid NVTX audit')
    totals, launches = defaultdict(Counter), Counter()
    last_graph, first_output = {}, {}
    with gzip.open(folder / 'gpu_activities.csv.gz', 'rt') as stream:
        for row in csv.DictReader(stream):
            if row['kind'] != 'kernel' or row['measured'] != '1':
                continue
            if verify_output and row['phase'] == 'validation_output_ms':
                image, start = int(row['image']), int(row['start_ns'])
                first_output[image] = min(first_output.get(image, start), start)
            if row['phase'] not in FHE_PHASES:
                continue
            name = row['name'].split('<', 1)[0].split('(')[0].split('::')[-1]
            group = category(name, row['op'])
            ns = int(row['duration_ns'])
            check(ns == int(row['end_ns']) - int(row['start_ns']) and ns > 0,
                  f'{folder} invalid kernel duration')
            image = int(row['image'])
            if verify_output:
                last_graph[image] = max(last_graph.get(image, 0), int(row['end_ns']))
            totals[image][group] += ns
            launches[image] += 1
            key = (group, name, row['op'])
            details[key] += ns
            counts[key] += 1
            if phases is not None:
                phases[row['phase']] += ns
    check(sorted(totals) == audit['measured_images'] and audit['warmup_images'] == [0]
          and sum(launches.values()) == audit['measured_kernel_launches'],
          f'{folder} launch or image mismatch')
    if verify_output:
        # Input or intermediate decrypt/decode would launch output kernels before FC ends.
        check(first_output.keys() == last_graph.keys() and all(
            first_output[i] >= end for i, end in last_graph.items()),
            f'{folder} expected output kernels only after the main graph')
    for item in audit['images']:
        i = item['image']
        check(sum(totals[i].values()) == item['kernel_total_ns']
              and launches[i] == item['kernel_count'], f'{folder} image {i} incomplete')
    return totals, launches


def read_run(path, c, reference, *, unprofiled=False):
    lines = path.read_text().splitlines()
    settings, = [json.loads(s[10:]) for s in lines if s.startswith('RUN_PARAM ')]
    check(settings['plaintext_reference'] == reference and not settings['split_hybrid']
          and settings['time_nvtx'] == (not reference and not unprofiled)
          and settings['time_cpu'] == reference
          and not settings['time_cuda_event'] and settings['numerical_gate'] == 'strict',
          f'{path} unexpected timing or validation settings')
    params, = [json.loads(s[6:]) for s in lines if s.startswith('PARAM ')]
    results = [json.loads(s[7:]) for s in lines if s.startswith('RESULT ')]
    q, p, dnum, level, boots = PROFILES[c]
    expected = dict(Q=q, P=p, dnum=dnum, normal_scale_bits=40, num_cts_levels=4,
                    num_stc_levels=3, boot_output_level=level, max_level=level+15,
                    stc_start_level=level+3, ring_dimension=65536, slots=16384)
    check(all(params[k] == v for k, v in expected.items()), f'{path} wrong profile')
    check(any(s.startswith('GPU_ONLY_PASS') for s in lines), f'{path} incomplete')
    for i, row in enumerate(results):
        check(row['numerical_passed'] and row['plaintext_reference'] == reference
              and row['boot_count'] == boots and row['depth'] == 20 and row['image'] == i
              and row['encode_mode'] == 'pre' and row['mode'] == 'full'
              and not row['cpu_encode_attempts'] and not row['fhe_encode_calls'],
              f'{path} bad result for image {i}')
    return params, results


def accuracy(rows):
    def matches(a, b):
        return sum(r[a] == r[b] for r in rows)
    errors = [r['fhe_vs_polynomial_logits'] for r in rows]
    check(all(math.isfinite(e) for e in errors), 'nonfinite error')
    ranges = {r['relu_range'] for r in rows}
    check(len(ranges) == 1, 'inconsistent ReLU range')
    return dict(images=len(rows), relu_range=ranges.pop(), fhe_correct=matches('prediction', 'label'),
                polynomial_correct=matches('polynomial_top1', 'label'),
                relu_correct=matches('relu_top1', 'label'),
                agree_poly=matches('prediction', 'polynomial_top1'),
                agree_relu=matches('prediction', 'relu_top1'),
                max_logits_error_poly=max(errors), mean_logits_error_poly=sum(errors)/len(rows),
                max_logits_error_relu=max(r['fhe_vs_relu_logits'] for r in rows),
                max_layer_error=max(r['max_abs_error'] for r in rows))


def latency(root, c, rows):
    wall = json.loads((root / f'latency{c}.json').read_text())
    lines = (root / f'latency{c}.log').read_text().splitlines()
    results = [json.loads(s[7:]) for s in lines if s.startswith('RESULT ')]
    check(wall['timing_detail'] == 'coarse' and not wall['plaintext_reference']
          and wall['numerical_passed'] and not wall['ks_profile'] and len(results) == 6
          and [r['image'] for r in wall['images']] == list(range(6)),
          f'config {c} invalid latency measurement')
    for i, result in enumerate(results):
        check(all(result[k] == rows[i][k] for k in ('image', 'label', 'prediction')),
              f'config {c} latency run prediction mismatch at image {i}')
    measured = [r['inference_ms'] for r in wall['images'][1:]]
    return dict(samples_ms=measured, mean_ms=sum(measured)/len(measured))


def summarize(root, c, n):
    params, rows = read_run(root / f'sample{c}.log', c, True)
    profile, extended = read_run(root / f'reference{c}.log', c, True)
    check(len(extended) == n and n >= 6, f'expected {n} reference images (minimum 6)')
    check(params == profile and len(rows) == 6 and all(
        r['relu_range'] == 10 and r['label'] == extended[i]['label']
        and r['relu_logits'] == extended[i]['relu_logits'] for i, r in enumerate(rows)),
        f'profile or input changed in config {c}')
    details, counts, samples, phases = Counter(), Counter(), [], Counter()
    for g, ids in enumerate(GROUPS, 1):
        folder = root / f'c{c}-g{g}'
        profile, results = read_run(folder / 'worker.log', c, False)
        check(profile == params and len(results) == len(ids), f'{folder} mismatched run')
        totals, launches = trace(folder / 'nvtx-analysis', details, counts, phases)
        check(sorted(totals) == list(range(1, len(ids))), f'{folder} missing images')
        for i, original in enumerate(ids):
            check(all(results[i][k] == rows[original][k] for k in ('label', 'prediction', 'relu_range')),
                  f'{folder} label or prediction differs at image {original}')
            if i:
                samples.append(dict(image=original, launches=launches[i], ns=totals[i],
                                    kernel_sum_ns=sum(totals[i].values())))
    means = {k: sum(s['ns'][k] for s in samples)/len(samples)/1e6 for k in KERNEL_GROUPS}
    means['Kernel Sum'] = sum(details.values())/len(samples)/1e6
    pct = {k: 100*v/means['Kernel Sum'] for k, v in means.items()}
    by_phase = {k: phases[k]/len(samples)/1e6 for k in sorted(FHE_PHASES)}
    # Earlier worker builds printed the generic BootConfig tag for explicit chains too.
    source = 'ParametersLiteral' if c in (2, 3) else 'BootConfig'
    result = dict(chain_source=source, parameters=params, boots=PROFILES[c][-1],
                  samples=samples, phase_ms=by_phase, latency=latency(root, c, rows),
                  mean_ms=means, percent=pct, timed_accuracy=accuracy(rows[1:]),
                  accuracy=accuracy(extended))
    kernels = [(c, *key, counts[key]/len(samples), details[key]/len(samples)/1e6)
               for key in sorted(details)]
    return result, kernels, rows + extended


def write_csv(path, columns, records):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(columns)
        writer.writerows(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--count', type=int, default=100, help='expected accuracy sample count')
    args = parser.parse_args()
    configs, table, kernels, predictions = {}, [], [], []
    hashes = (args.root / 'inputs.sha256').read_text().splitlines()
    report = dict(model='ResNet20', cifar_sha256=hashes[0].split()[0],
                  weights_sha256=hashes[1].split()[0], warmup_per_trace=1,
                  phases=sorted(FHE_PHASES), configs=configs)
    fields = ['relu_range', 'image', 'label', 'prediction', 'polynomial_top1', 'relu_top1',
              'max_abs_error', 'fhe_vs_polynomial_logits', 'fhe_vs_relu_logits']
    for c in PROFILES:
        result, details, rows = summarize(args.root, c, args.count)
        refs = [(r['relu_range'], r['label'], r['polynomial_logits'], r['relu_logits']) for r in rows]
        if c == 1:
            baseline = refs
        check(refs == baseline, f'config {c} plaintext reference mismatch')
        configs[c] = result
        kernels.extend(details)
        predictions.extend([c, 'profile' if i < 6 else 'accuracy', *(r[k] for k in fields)]
                           for i, r in enumerate(rows))
        for metric in ('mean_ms', 'percent'):
            table.append([c, result['boots'], metric,
                          *(round(v, 6) for v in result[metric].values())])
        print(c, result['mean_ms'], result['latency'], result['accuracy'])
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    write_csv(args.output / 'timing.csv', ['config', 'boots', 'metric', *KERNEL_GROUPS,
                                          'Kernel Sum'], table)
    write_csv(args.output / 'kernels.csv', ['config', 'category', 'kernel', 'op',
                                           'calls_per_image', 'ms_per_image'], kernels)
    write_csv(args.output / 'accuracy.csv', ['config', 'run', *fields], predictions)


if __name__ == '__main__':
    main()
