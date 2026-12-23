"""Measure the ResNet20 main graph and report six categories from a separate Nsight run."""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import os
from statistics import median
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import urllib.request

from analyze_resnet20_configs import GROUPS, KERNEL_GROUPS, PROFILES, check, read_run, trace

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'build/profile-deps'
CATEGORIES = tuple(KERNEL_GROUPS)
CIFAR_URL = 'https://cave.cs.toronto.edu/kriz/cifar-10-binary.tar.gz'
CIFAR_SHA = '8e2eb146ae340b09e24670f29cabc6326dba54da8789dab6768acf480273f65b'
MODEL_URL = ('https://raw.githubusercontent.com/ant-research/ace-compiler/'
             '65f4493ec7475cfb6a2d9179138655a2a0f0d28f/model/resnet20_cifar10_pre.onnx')
MODEL_SHA = '6627e8494884a7422fd8f2247469ae12cf8167bcabeda0033725387b8089f9d9'
WEIGHTS_SHA = '6c21c8ba85d1ed33377d5d6ef527f29aa13668dfa7a8e4f8bd7f756d959fcf22'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(path, url, digest, member=None):
    if not path.exists():
        print(f'Downloading {url}', file=sys.stderr)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            target = Path(tmp)/path.name
            with urllib.request.urlopen(url, timeout=90) as stream, target.open('wb') as f:
                if member:
                    with tarfile.open(fileobj=stream, mode='r|gz') as archive:
                        for item in archive:
                            if item.name == member and item.isfile() and item.size == 30730000:
                                shutil.copyfileobj(archive.extractfile(item), f)
                                break
                        else:
                            raise ValueError(f'Missing {member} in CIFAR archive')
                else:
                    shutil.copyfileobj(stream, f)
            check(sha(target) == digest, f'Unexpected checksum for {url}')
            target.replace(path)
    check(sha(path) == digest, f'Invalid cached input {path}')
    return path


def weights():
    if os.getenv('RESNET_WEIGHTS'):
        return Path(os.environ['RESNET_WEIGHTS']).expanduser().resolve(strict=True)
    source = os.getenv('RESNET_ONNX')
    if not source and (ROOT/'models/resnet20.bin').is_file():
        return ROOT/'models/resnet20.bin'
    model = (Path(source).expanduser().resolve(strict=True) if source else
             fetch(CACHE/'resnet20.onnx', MODEL_URL, MODEL_SHA))
    key = sha(model)
    dest = CACHE/f'resnet20-{key}.bin'
    if not dest.exists():
        if subprocess.run([sys.executable, '-c', 'import onnx,numpy'],
                          stderr=subprocess.DEVNULL).returncode:
            subprocess.run([sys.executable, '-m', 'pip', 'install', '--target', str(CACHE/'python'),
                            'numpy<3', 'onnx==1.17.0'], stdout=sys.stderr, check=True)
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            part = Path(tmp)/dest.name
            subprocess.run([sys.executable, str(ROOT/'scripts/export_resnet_weights.py'),
                            str(model), str(part)], stdout=sys.stderr, check=True)
            if key == MODEL_SHA:
                check(sha(part) == WEIGHTS_SHA, 'Unexpected exported weights')
            part.replace(dest)
    if key == MODEL_SHA:
        check(sha(dest) == WEIGHTS_SHA, f'Unexpected cached weights {dest}')
    return dest


def split_inputs(path, folder):
    with path.open('rb') as stream:
        data = stream.read(6*3073)
    check(len(data) == 6*3073 and all(label < 10 for label in data[::3073]),
          f'{path} must contain at least six CIFAR-10 binary records')
    for g, ids in enumerate(GROUPS, 1):
        (folder/f'group{g}.bin').write_bytes(b''.join(data[i*3073:(i+1)*3073] for i in ids))


def capture(build, configs):
    check((build/'example/resnet_cifar').is_file(), f'Build resnet_cifar first under {build}')
    CACHE.mkdir(parents=True, exist_ok=True)
    model = weights()
    cifar = (Path(os.environ['CIFAR_BIN']).expanduser().resolve(strict=True)
             if os.getenv('CIFAR_BIN') else fetch(CACHE/'test_batch.bin', CIFAR_URL,
                                                 CIFAR_SHA, 'cifar-10-batches-bin/test_batch.bin'))
    parent = ROOT/'validation'
    parent.mkdir(exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='resnet20-profile-', dir=parent))
    print(f'Results: {out}', file=sys.stderr)
    split_inputs(cifar, out)
    (out/'inputs.sha256').write_text(f'{sha(model)}  {model}\n{sha(cifar)}  {cifar}\n')
    for c in configs:
        for g, ids in enumerate(GROUPS, 1):
            run = out/f'c{c}-g{g}'
            command = [sys.executable, str(ROOT/'scripts/run_inference.py'),
                       '--build-dir', str(build), '--model', 'resnet20', '--resnet-config', str(c),
                       '--weights', str(model), '--cifar', str(out/f'group{g}.bin'),
                       '--count', str(len(ids)), '--warmup', '1', '--encode-mode', 'pre',
                       '--main-graph', 'on', '--time-cpu', 'off', '--time-cuda-event', 'off',
                       '--split-hybrid', 'off', '--log-format', 'json']
            latency_log = run.with_suffix('.latency.log')
            launch(command + ['--time-nvtx', 'off'], latency_log)
            # Fail before the expensive trace if an old binary or unexpected config was used.
            _, rows = read_run(latency_log, c, False, unprofiled=True)
            graph_samples(rows, len(ids))
            launch(command + ['--time-nvtx', 'on', '--nsys', os.environ.get('NSYS', 'nsys'),
                              '--timing-dir', str(run)], run.with_suffix('.log'))
    return out


def launch(command, log):
    print(f'Running {log}', file=sys.stderr)
    with log.open('x') as stream:
        result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'Profile failed. See {log}\n{log.read_text()[-1200:]}')


def graph_samples(rows, expected):
    check(len(rows) == expected and all(type(r.get('main_graph_ns')) is int
          and r['main_graph_ns'] > 0 and r.get('device') for r in rows),
          'Missing main graph measurement. Rebuild the new ResNet20 worker.')
    return [r['main_graph_ns'] for r in rows[1:]]  # Drop one warmup per process.


@dataclass
class Measurements:
    times: Counter
    calls: Counter
    samples: int
    details: Counter
    wall: list
    device: str | None


def summarize(root, c, require_latency=False):
    details, counts = Counter(), Counter()
    wall = []
    samples = total_ns = total_calls = 0
    params = device = None
    for g, ids in enumerate(GROUPS, 1):
        run = root/f'c{c}-g{g}'
        settings, rows = read_run(run/'worker.log', c, False)
        check(params is None or settings == params, f'Changed parameters at {run}')
        params = settings
        check(len(rows) == len(ids), f'Unexpected sample count in {run}')
        latency_log = run.with_suffix('.latency.log')
        if require_latency or latency_log.exists() or any('main_graph_ns' in r for r in rows):
            check(latency_log.is_file(), f'Missing independent latency log {latency_log}')
            other, latency = read_run(latency_log, c, False, unprofiled=True)
            check(other == params, f'Latency parameters differ at {run}')
            graph_samples(rows, len(ids))  # Check mode only. Ignore profiled wall times.
            wall.extend(graph_samples(latency, len(ids)))
            device = device or rows[0]['device']
            for a, b in zip(rows, latency):
                check(a['device'] == b['device'] == device and all(
                    a[k] == b[k] for k in ('image', 'label', 'prediction', 'baby_step', 'relu_range')),
                    f'Latency and trace mismatch at {run}, image {a["image"]}')
        images, launches = trace(run/'nvtx-analysis', details, counts,
                                 verify_output=latency_log.exists())
        check(sorted(images) == list(range(1, len(ids))), f'Incomplete trace {run}')
        samples += len(images)
        total_ns += sum(sum(v.values()) for v in images.values())
        total_calls += sum(launches.values())
    check(sum(details.values()) == total_ns and sum(counts.values()) == total_calls,
          'Inconsistent category totals')
    check(samples == 5 and len(wall) in (0, samples) and sum(details.values()) > 0,
          'Incomplete set of main graph or kernel measurements')
    times, calls = Counter(), Counter()
    for key, ns in details.items():
        times[key[0]] += ns
        calls[key[0]] += counts[key]
    return Measurements(times, calls, samples, details, wall, device)


def table(times, calls, samples):
    total = sum(times.values())
    check(set(times).union(calls) <= set(CATEGORIES) and total > 0 and samples > 0,
          'Invalid timing categories or duration')
    def row(cells):
        return '| ' + ' | '.join(cells) + ' |'
    def count(n):
        return f'{n//samples:,}' if n % samples == 0 else f'{n/samples:,.1f}'
    durations = [times[c] for c in CATEGORIES]
    return '\n'.join([
        row(['Model', *CATEGORIES, 'Kernel Sum']),
        row(['---'] + ['---:']*(len(CATEGORIES)+1)),
        row(['**ResNet20 (ms)**', *(f'**{ns/samples/1e6:.3f}**' for ns in durations+[total])]),
        row(['占比', *(f'{100*ns/total:.2f}%' for ns in durations), '100%']),
        row(['Kernel 调用次数', *(count(calls[c]) for c in CATEGORIES), count(sum(calls.values()))])
    ])


DESCRIPTIONS = {
    'NTTPhase1': 'Forward NTT, stage 1',
    'NTTPhase2': 'Forward NTT, stage 2',
    'INTTPhase1': 'Inverse NTT, stage 1',
    'INTTPhase2': 'Inverse NTT, stage 2 including fused scaling',
    'NTTPhase2ForModDown': 'Forward NTT with ModDown correction',
    'ModSwitchMatrixMult': 'Basis conversion and modular reduction',
    'BSFusedKernel': 'Baby-step key inner product',
    'GSFusedKernel': 'Giant-step multiply-accumulate',
    'BSGSFusedKernel': 'Key inner product and plaintext multiply-accumulate',
    'CPAccumAdd': 'Multiply-accumulate with addition',
    'Sum': 'Element-wise addition', 'Sub': 'Element-wise subtraction',
    'Neg': 'Negation', 'Mult': 'Element-wise multiplication',
    'AddConst': 'Add a constant', 'SubConst': 'Subtract a constant',
    'SubOppositeConst': 'Subtract from a constant',
    'Tensor': 'Ciphertext tensor product', 'TensorSquare': 'Ciphertext square',
    'MultImaginaryUnit': 'Multiply by the imaginary unit',
    'Permute': 'Automorphism', 'PermuteAccum': 'Permute and accumulate',
    'PermuteAccumAdd': 'Permute, accumulate and add',
    'ModUpToMax1': 'Modulus extension from one limb',
    'ModUpToMax2': 'Modulus extension from two limbs',
    'FindPlaintextCompressionLog': 'Find plaintext compression factor',
    'PackPlaintext': 'Pack plaintext',
}


def description(group, kernel):
    if kernel == 'CPAccum':
        return ('Evaluation key multiply-accumulate' if group == 'IP'
                else 'Plaintext or constant multiply-accumulate')
    return DESCRIPTIONS[kernel]


def report(c, data):
    q, p, _, level, boots = PROFILES[c]
    total = sum(data.times.values())
    samples = data.samples

    def ms(ns):
        return f'{ns/samples/1e6:.3f}'

    def pct(ns, denominator=total):
        return f'{100*ns/denominator:.2f}%'

    def calls(n):
        return f'{n//samples:,}' if n % samples == 0 else f'{n/samples:,.1f}'

    latency = ms(sum(data.wall)) if data.wall else 'Not measured (legacy trace)'
    lines = [
        f'## Config {c} · {boots} Boot', '',
        '### 1. Performance Overview', '',
        '| Metric | Value |', '|---|---:|',
        f'| **Main Graph Latency (ms/image)** | **{latency}** |',
    ]
    if data.wall:
        lines += [f'| Main Graph Median (ms/image) | {median(data.wall)/1e6:.3f} |',
                  f'| GPU | {data.device} |']
    lines += [
        f'| Kernel Sum (ms/image) | {ms(total)} |',
        f'| Kernel Calls/image | {calls(sum(data.calls.values()))} |',
        '| Model | ResNet20 |', f'| Configuration | Config {c} |',
        '| Ring Dimension | 65536 |', '| Scale (bits) | 40 |',
        f'| Q / P (limbs) | {q} / {p} |', '| CtS / EvalMod / StC | 4 / 8 / 3 |',
        f'| Boot Output Level | {level} |', f'| Boot Count/image | {boots} |',
        '| Encoding Mode | Pre-encoded |', f'| Measured Images | {samples} |', '',
        '### 2. Kernel Category Breakdown', '',
        '| Category | Time (ms/image) | Percentage | Calls/image |', '|---|---:|---:|---:|',
    ]
    ops = {k: Counter() for k in CATEGORIES}
    for (group, name, op), ns in data.details.items():
        # Separate contexts where the same kernel implements distinct operations.
        context = op if group in ('BConv', 'IP') else ''
        ops[group][name, context] += ns
    for k in CATEGORIES:
        ns = data.times[k]
        check(ns == sum(ops[k].values()), f'Operation totals differ for {k}')
        lines.append(f'| {k} | {ms(ns)} | {pct(ns)} | {calls(data.calls[k])} |')
    lines += [
        f'| **Kernel Sum** | **{ms(total)}** | **100%** | **{calls(sum(data.calls.values()))}** |',
        '', '### 3. Operation Classification', '',
        '| Category | Kernel | Description |', '|---|---|---|',
    ]
    for k in CATEGORIES:
        for name in sorted({name for name, _ in ops[k]}):
            lines.append(f'| {k} | {name} | {description(k, name)} |')
    lines += ['', '### 4. Detailed Operation Breakdown']
    for index, k in enumerate(CATEGORIES, 1):
        lines += ['', f'#### 4.{index} {k}', '']
        if not ops[k]:
            lines.append('No kernel calls.')
            continue
        context = k in ('BConv', 'IP')
        lines += ['| Kernel |' + (' Operation |' if context else '') +
                  ' Time (ms/image) | Category % | Total % |',
                  '|---|' + ('---|' if context else '') + '---:|---:|---:|']
        for (name, op), ns in ops[k].most_common():
            label = f'{name} | {op}' if context else name
            lines.append(f'| {label} | {ms(ns)} | {pct(ns, data.times[k])} | {pct(ns)} |')
        subtotal = data.times[k]
        lines.append('| **Total** |' + (' |' if context else '') +
                     f' **{ms(subtotal)}** | **100%** | **{pct(subtotal)}** |')
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['profile', 'report'])
    parser.add_argument('directory', type=Path)
    parser.add_argument('--config', choices=['1', '2', '3', 'all'], default='1')
    args = parser.parse_args()
    root = args.directory.resolve(strict=True)
    if args.mode == 'profile':
        configs = list(PROFILES) if args.config == 'all' else [int(args.config)]
        root = capture(root, configs)
    else:
        configs = [c for c in PROFILES if any(root.glob(f'c{c}-g*'))]
        check(configs, f'No Cheddar profile groups under {root}')
    reports = ['# Cheddar ResNet20 Performance Report',
               'Main Graph latency uses a separate unprofiled run from stem to FC, '
               'with all streams synchronized at the boundaries. '
               'Each group excludes one warmup image. Kernel Sum counts every kernel duration '
               'in full, including concurrent kernels. Category % uses the category subtotal. '
               'Total % uses Kernel Sum.']
    tables = []
    for c in configs:
        data = summarize(root, c, require_latency=args.mode == 'profile')
        reports.append(report(c, data))
        block = table(data.times, data.calls, data.samples)
        tables.append(f'### Config {c} · {PROFILES[c][-1]} Boot\n\n{block}' if len(configs)>1 else block)
    (root/'table.md').write_text('\n\n'.join(tables) + '\n', encoding='utf-8')
    result = '\n\n'.join(reports) + '\n'
    target = root/'report.md'
    target.write_text(result, encoding='utf-8')
    print(f'Report: {target}', file=sys.stderr)
    print(result, end='')


if __name__ == '__main__':
    main()
