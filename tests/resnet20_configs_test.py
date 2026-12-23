"""CPU-only regression checks for the six ResNet20 kernel categories."""
from collections import Counter
import csv
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from analyze_resnet20_configs import GROUPS, KERNEL_GROUPS, category, trace
from profile_resnet20 import description, report, split_inputs, summarize, table


class ResNet20ConfigTest(unittest.TestCase):
    def test_table(self):
        # The total comes from nanoseconds, independent of per-cell rounding.
        times = Counter(NTT=2001, BConv=2001, Fused=2001)
        calls = Counter(NTT=5000, BConv=5, Fused=10)
        lines = table(times, calls, 5).splitlines()
        self.assertEqual(lines[0], '| Model | NTT | BConv | IP | Elem-Op | Fused | Other | Kernel Sum |')
        self.assertEqual(len(lines), 5)
        self.assertTrue(lines[2].endswith('| **0.001** |'))
        self.assertEqual(lines[3].count('33.33%'), 3)
        self.assertTrue(lines[3].endswith('| 100% |'))
        self.assertEqual(lines[4], '| Kernel 调用次数 | 1,000 | 1 | 0 | 0 | 2 | 0 | 1,003 |')
        with self.assertRaises(ValueError):
            table(Counter(unknown=123), calls, 5)
        with self.assertRaises(ValueError):
            table(Counter(), calls, 5)

    def test_descriptions(self):
        for group, kernels in KERNEL_GROUPS.items():
            for name in kernels.split():
                self.assertTrue(description(group, name))
        self.assertNotEqual(description('IP', 'CPAccum'), description('Elem-Op', 'CPAccum'))

    def test_paired_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for g, ids in enumerate(GROUPS, 1):
                self.write_group(root, g, ids)
            data = summarize(root, 1, require_latency=True)
            self.assertEqual(data.wall, [i*1000000 for i in range(1, 6)])
            text = report(1, data)
            self.assertIn('**Main Graph Latency (ms/image)** | **3.000**', text)
            self.assertIn('Main Graph Median (ms/image) | 3.000', text)
            self.assertIn('| IP | 4.000 | 80.00% | 2 |', text)
            self.assertIn('| CPAccum | key_mult | 3.000 | 75.00% | 60.00% |', text)
            self.assertIn('| CPAccum | 1.000 | 100.00% | 20.00% |', text)
            self.assertEqual(text.count('#### 4.'), 6)
            self.assertNotIn('Exclusive', text)
            self.assertNotIn('Overlap', text)
            log = root/'c1-g1.latency.log'
            valid = log.read_text()
            for invalid in [valid.replace('"prediction": 1', '"prediction": 9'),
                            valid.replace('"time_nvtx": false', '"time_nvtx": true'),
                            valid.replace('"main_graph_ns": 1000000', '"main_graph_ns": 0')]:
                log.write_text(invalid)
                with self.assertRaises(ValueError):
                    summarize(root, 1)
            log.unlink()
            with self.assertRaisesRegex(ValueError, 'Missing independent'):
                summarize(root, 1)
            for g, ids in enumerate(GROUPS, 1):
                self.write_group(root, g, ids, legacy=True)
            self.assertIn('Not measured (legacy trace)', report(1, summarize(root, 1)))
            with self.assertRaises(ValueError):
                summarize(root, 1, require_latency=True)

    @staticmethod
    def write_group(root, g, ids, legacy=False):
        run = root/f'c1-g{g}'
        path = run/'nvtx-analysis'
        path.mkdir(parents=True, exist_ok=True)
        params = dict(Q=41, P=11, dnum=4, normal_scale_bits=40, num_cts_levels=4,
                      num_stc_levels=3, boot_output_level=8, max_level=23, stc_start_level=11,
                      ring_dimension=65536, slots=16384)
        for nvtx, log in [(True, run/'worker.log'), (False, run.with_suffix('.latency.log'))]:
            if legacy and not nvtx:
                log.unlink(missing_ok=True)
                continue
            settings = dict(plaintext_reference=False, split_hybrid=False, time_nvtx=nvtx,
                            time_cpu=False, time_cuda_event=False, numerical_gate='strict')
            lines = ['RUN_PARAM '+json.dumps(settings), 'PARAM '+json.dumps(params)]
            for i, image in enumerate(ids):
                row = dict(image=i, prediction=image, label=image, numerical_passed=True,
                           plaintext_reference=False, boot_count=38, depth=20, mode='full',
                           encode_mode='pre', cpu_encode_attempts=0, fhe_encode_calls=0,
                           baby_step=0, relu_range=10)
                if not legacy:
                    ms = 900 if nvtx or i == 0 else image
                    row.update(main_graph_ns=ms*1000000, device='GPU')
                lines.append('RESULT '+json.dumps(row))
            log.write_text('\n'.join(lines+['GPU_ONLY_PASS']))
        measured = list(range(1, len(ids)))
        audit = dict(nvtx_range_audit=dict(verified=True), split_hybrid=False,
                     uncorrelated_records=0, duplicate_records=0, accounting_error_ns=0,
                     measured_images=measured, warmup_images=[0],
                     measured_kernel_launches=3*len(measured),
                     images=[dict(image=i, kernel_total_ns=5000000, kernel_count=3)
                             for i in measured])
        (path/'summary.json').write_text(json.dumps(audit))
        with gzip.open(path/'gpu_activities.csv.gz', 'wt') as out:
            fields = 'kind phase measured image start_ns end_ns duration_ns op name'.split()
            writer = csv.DictWriter(out, fieldnames=fields)
            writer.writeheader()
            for i in measured:
                writer.writerow(dict(kind='kernel', phase='validation_output_ms', image=i,
                                     measured=1, start_ns=4000000, end_ns=5000000,
                                     duration_ns=1000000, op='other', name='INTTPhase1'))
                for op, ns in [('key_mult', 3000000), ('sparse_to_dense', 1000000),
                               ('other', 1000000)]:
                    writer.writerow(dict(kind='kernel', phase='linear_ms', measured=1, image=i,
                                         start_ns=0, end_ns=ns, duration_ns=ns, op=op,
                                         name='void cheddar::CPAccum<unsigned int>()'))

    def test_split_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            data = folder/'test_batch.bin'
            records = [bytes([i])*3073 for i in range(6)]
            data.write_bytes(b''.join(records))
            split_inputs(data, folder)
            for i, ids in enumerate([(0,1,2), (0,3,4), (0,5)], 1):
                self.assertEqual((folder/f'group{i}.bin').read_bytes(),
                                 b''.join(records[j] for j in ids))
            data.write_bytes(records[0])
            with self.assertRaises(ValueError):
                split_inputs(data, folder)

    def test_fusions(self):
        for name, op, expected in [
            ('NTTPhase2ForModDown', 'moddown_rescale', 'NTT'),
            ('INTTPhase2', 'other', 'NTT'),
            ('ModSwitchMatrixMult', 'moddown_rescale', 'BConv'),
            ('CPAccum', 'key_mult', 'IP'),
            ('CPAccum', 'sparse_to_dense', 'IP'),
            ('CPAccum', 'pseudo_modup', 'Elem-Op'),
            ('CPAccum', 'other', 'Elem-Op'),
            ('CPAccumAdd', 'key_correction', 'Elem-Op'),
            ('BSFusedKernel', 'fused_baby', 'IP'),
            ('GSFusedKernel', 'other', 'Elem-Op'),
            ('BSGSFusedKernel', 'fused_bsgs', 'Fused'),
            ('PermuteAccumAdd', 'automorphism_accum', 'Other'),
        ]:
            self.assertEqual(category(name, op), expected)
        with self.assertRaises(ValueError):
            category('NewKernel', 'other')

    def test_exclusions_and_audit(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            audit = dict(nvtx_range_audit=dict(verified=True), split_hybrid=False,
                         uncorrelated_records=0, duplicate_records=0, accounting_error_ns=0,
                         measured_images=[1], warmup_images=[0], measured_kernel_launches=1,
                         images=[dict(image=1, kernel_total_ns=11, kernel_count=1)])
            row = dict(kind='kernel', phase='bootstrap_ms', measured=1, image=1,
                       start_ns=10, end_ns=21, duration_ns=11, op='key_mult',
                       name='void cheddar::CPAccum<unsigned int>()')
            with gzip.open(path / 'gpu_activities.csv.gz', 'wt') as out:
                writer = csv.DictWriter(out, fieldnames=list(row))
                writer.writeheader()
                writer.writerows([row, dict(row, kind='memcpy'), dict(row, kind='memset'),
                                  dict(row, phase='reference_ms'), dict(row, measured=0, image=0)])
            summary = path / 'summary.json'
            summary.write_text(json.dumps(audit))
            totals, counts = trace(path, Counter(), Counter())
            self.assertEqual(totals, {1: {'IP': 11}})
            self.assertEqual(counts, {1: 1})
            # A validation kernel concurrent with inference signals a layer check.
            with gzip.open(path / 'gpu_activities.csv.gz', 'at') as out:
                csv.DictWriter(out, fieldnames=list(row)).writerow(
                    dict(row, phase='validation_output_ms', start_ns=15))
            with self.assertRaisesRegex(ValueError, 'only after'):
                trace(path, Counter(), Counter(), verify_output=True)
            audit['images'][0]['kernel_total_ns'] += 1
            summary.write_text(json.dumps(audit))
            with self.assertRaises(ValueError):
                trace(path, Counter(), Counter())


if __name__ == '__main__':
    unittest.main()
