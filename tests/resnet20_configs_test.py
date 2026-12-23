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
from analyze_resnet20_configs import category, trace
from profile_resnet20 import split_inputs, table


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
            audit['images'][0]['kernel_total_ns'] += 1
            summary.write_text(json.dumps(audit))
            with self.assertRaises(ValueError):
                trace(path, Counter(), Counter())


if __name__ == '__main__':
    unittest.main()
