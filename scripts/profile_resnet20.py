"""Profile five single-image Cheddar runs or rebuild a Markdown table from audited traces."""
import argparse
from collections import Counter
import hashlib
import os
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
            log = run.with_suffix('.log')
            print(f'Config {c} · images {ids[1:]} · {log}', file=sys.stderr)
            command = [sys.executable, str(ROOT/'scripts/run_inference.py'),
                       '--build-dir', str(build), '--model', 'resnet20', '--resnet-config', str(c),
                       '--weights', str(model), '--cifar', str(out/f'group{g}.bin'),
                       '--count', str(len(ids)), '--warmup', '1', '--encode-mode', 'pre',
                       '--time-nvtx', 'on', '--time-cpu', 'off', '--time-cuda-event', 'off',
                       '--split-hybrid', 'off', '--nsys', os.environ.get('NSYS', 'nsys'),
                       '--timing-dir', str(run), '--log-format', 'json']
            with log.open('w') as stream:
                result = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT)
            if result.returncode:
                raise RuntimeError(f'Profile failed. See {log}\n{log.read_text()[-1200:]}')
    return out


def summarize(root, c):
    times, calls = Counter(), Counter()
    samples = 0
    params = None
    for g, ids in enumerate(GROUPS, 1):
        run = root/f'c{c}-g{g}'
        settings, rows = read_run(run/'worker.log', c, False)
        check(params is None or settings == params, f'Changed parameters at {run}')
        params = settings
        check(len(rows) == len(ids), f'Unexpected sample count in {run}')
        detail, counts = Counter(), Counter()
        images, launches = trace(run/'nvtx-analysis', detail, counts)
        check(sorted(images) == list(range(1, len(ids))), f'Incomplete trace {run}')
        check(sum(detail.values()) == sum(sum(x.values()) for x in images.values())
              and sum(counts.values()) == sum(launches.values()), f'Inconsistent totals in {run}')
        samples += len(images)
        for key, ns in detail.items():
            times[key[0]] += ns
            calls[key[0]] += counts[key]
    check(samples == 5 and sum(times.values()) > 0, 'Expected five nonempty samples')
    return times, calls, samples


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
    tables = []
    for c in configs:
        block = table(*summarize(root, c))
        tables.append(f'### Config {c} · {PROFILES[c][-1]} Boot\n\n{block}' if len(configs)>1 else block)
    result = '\n\n'.join(tables) + '\n'
    target = root/'table.md'
    target.write_text(result, encoding='utf-8')
    print(f'Table: {target}', file=sys.stderr)
    print(result, end='')


if __name__ == '__main__':
    main()
