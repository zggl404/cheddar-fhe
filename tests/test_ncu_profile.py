"""Synthetic CSV/orchestration tests only: these do not claim GPU verification."""
import argparse
import csv
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

SPEC = importlib.util.spec_from_file_location("ncu_profile", Path(__file__).resolve().parents[1] / "scripts/ncu_profile.py")
ncu = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(ncu)


class NcuProfileTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def long_csv(self, rows, name="metrics.csv"):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as f:
            f.write("==PROF== Synthetic test fixture, no GPU measurement\n")
            writer = csv.writer(f)
            writer.writerow(["ID", "Process ID", "Kernel Name", "Metric Name", "Metric Unit", "Metric Value"])
            writer.writerows(rows)
        return path

    def sample(self):
        rows = []
        for launch, kernel, hits, misses in [(0, "NTT<a, b>\nphase1", 9, 1), (1, "NTTPhase2", 9, 81)]:
            for name, unit, value in [(ncu.TIME, "nsecond", "1,000"),
                                       (ncu.L1_RATE, "%", str(100 * hits / (hits + misses))),
                                       ("l1tex__t_sectors_lookup_hit.sum", "sector", str(hits)),
                                       ("l1tex__t_sectors_lookup_miss.sum", "sector", str(misses))]:
                rows.append([launch, 100, kernel, name, unit, value])
        return self.long_csv(rows)

    def test_long_csv_quotes_multiline_grouping_and_units(self):
        launches = ncu.parse_csv(self.sample())
        self.assertEqual(len(launches), 2)
        self.assertEqual(launches[0]["kernel"], "NTT<a, b>\nphase1")
        self.assertEqual(ncu.duration_us(launches[0]), 1)
        self.assertEqual(ncu.weighted_hit(launches, "l1tex"), 18)

    def test_wide_csv_units_and_unavailable_value(self):
        path = self.root / "wide.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows([
                ["ID", "Kernel Name", ncu.TIME, ncu.L1_RATE],
                ["", "", "usecond", "%"],
                ["0", "NTTPhase1", "2.5", "N/A"],
            ])
        launches = ncu.parse_csv(path)
        self.assertEqual(ncu.duration_us(launches[0]), 2.5)
        self.assertIsNone(ncu.value(launches[0], ncu.L1_RATE))

    def test_distinct_processes_with_same_launch_id(self):
        path = self.long_csv([[0, 100, "a", ncu.TIME, "us", "1"], [0, 200, "b", ncu.TIME, "us", "2"]])
        self.assertEqual(len(ncu.parse_csv(path)), 2)

    def test_duplicate_metric_conflict_is_not_silently_ignored(self):
        path = self.long_csv([[0, 100, "a", ncu.TIME, "us", "1"], [0, 100, "a", ncu.TIME, "us", "2"]])
        with self.assertRaisesRegex(ValueError, "conflicting duplicate"):
            ncu.parse_csv(path)

    def test_empty_and_truncated_csv_fail(self):
        path = self.long_csv([])
        with self.assertRaisesRegex(ValueError, "no kernel metrics"):
            ncu.parse_csv(path)
        with path.open("a") as f:
            f.write('"0","incomplete"\n')
        with self.assertRaisesRegex(ValueError, "column count"):
            ncu.parse_csv(path)

    def test_no_fake_zero_or_unweighted_hit_rate(self):
        launches = ncu.parse_csv(self.sample())
        self.assertIsNone(ncu.total(launches, "missing"))
        self.assertIsNone(ncu.weighted_hit(launches, "lts"))
        del launches[1]["metrics"]["l1tex__t_sectors_lookup_miss.sum"]
        self.assertIsNone(ncu.weighted_hit(launches, "l1tex"))
        for raw in ["N/A", "nan", "inf", "-inf", ""]:
            self.assertIsNone(ncu.number(raw))

    def test_duration_units(self):
        for unit, value in [("nsecond", .001), ("usecond", 1), ("µs", 1), ("msecond", 1000), ("second", 1e6)]:
            launch = {"metrics": {ncu.TIME: {"value": 1, "unit": unit}}}
            self.assertEqual(ncu.duration_us(launch), value)
        with self.assertRaisesRegex(ValueError, "unknown duration unit"):
            ncu.duration_us({"metrics": {ncu.TIME: {"value": 1, "unit": "cycles"}}})

    def test_scaled_traffic_and_sector_units(self):
        launches = ncu.parse_csv(self.long_csv([
            [0, 100, "a", "dram__bytes_read.sum", "Mbyte", "2"],
            [1, 100, "b", "dram__bytes_read.sum", "byte", "3"],
            [0, 100, "a", "lts__t_sectors_lookup_hit.sum", "Ksector", "1"],
            [0, 100, "a", "lts__t_sectors_lookup_miss.sum", "sector", "1000"],
            [1, 100, "b", "lts__t_sectors_lookup_hit.sum", "sector", "0"],
            [1, 100, "b", "lts__t_sectors_lookup_miss.sum", "sector", "0"],
        ]))
        self.assertEqual(ncu.total(launches, "dram__bytes_read.sum"), 2000003)
        self.assertEqual(ncu.weighted_hit(launches, "lts"), 50)

    def test_report_keeps_missing_coverage_all_metrics_and_svg(self):
        launches = ncu.parse_csv(self.sample())
        out = self.root / "report"
        ncu.render_report([("synthetic fixture", launches, None)], out)
        text = (out / "report.md").read_text()
        self.assertIn("18", text)
        self.assertIn("N/A", text)
        self.assertIn("0/2", text)
        self.assertIn("未提供采集 manifest", text)
        ET.parse(out / "case-0.svg")
        data = json.loads((out / "analysis.json").read_text())
        self.assertEqual(data[0]["launches"][0]["kernel"], launches[0]["kernel"])
        with (out / "all_metrics.csv").open(newline="") as f:
            self.assertEqual(len(list(csv.DictReader(f))), 8)

    def args(self):
        binary = self.root / "bench"
        binary.write_bytes(b"synthetic benchmark placeholder")
        return argparse.Namespace(binary=binary, output=self.root / "collected", ncu="fake-ncu",
                                  word_bits=32, level="default", ntt_basis="q", warmup=5,
                                  iterations=30, device=0, preset=None, ops=["ntt"],
                                  cache_control="all", replay_mode="kernel", clock_control="none")

    def fake_execute(self, command, stdout, stderr=None, check=True, cwd=None):
        path = Path(stdout)
        text = "synthetic probe\n"
        if path.name == "available-metrics.txt":
            text = "l1tex__t_sectors_lookup_hit.sum\nl1tex__t_sectors_lookup_miss.sum\n"
        if path.name in ("baseline.log", "profile.log"):
            bench = dict(operation="ntt", preset="bootparam_40", word_bits=32, degree=65536,
                         level=16, main=23, terminal=0, q=23, p=12, input_aux=0, scale=2**40,
                         correctness="passed", gpu_event_us=[1., 2.], sync_wall_us=[3., 4.])
            text = ncu.TAG + json.dumps(bench) + "\n"
        if "--export" in command:
            Path(command[command.index("--export") + 1]).write_bytes(b"synthetic report placeholder")
        if path.name == "metrics.csv":
            text = self.sample().read_text()
        path.write_text(text)
        if stderr:
            Path(stderr).write_text("")
        return 0

    def test_collect_and_offline_reanalysis(self):
        args = self.args()
        with patch.object(ncu, "execute", side_effect=self.fake_execute):
            ncu.collect(args)
        manifest = json.loads((args.output / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "completed")
        profile = next(c for c in manifest["commands"] if "--export" in c)
        self.assertEqual(profile[profile.index("--profile-from-start") + 1], "off")
        self.assertIn("--profile", profile)
        self.assertIn("--set", profile)
        self.assertIn("--metrics", profile)
        out = self.root / "reanalyzed"
        ncu.analyze(argparse.Namespace(input=args.output, output=out))
        self.assertTrue((out / "report.md").is_file())
        csv_path = args.output / "ntt-w32-ldefault/metrics.csv"
        csv_path.write_text(csv_path.read_text() + "\n")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            ncu.analyze(argparse.Namespace(input=args.output, output=out))
        with self.assertRaises(FileExistsError):
            ncu.collect(args)

    def test_profile_failure_retains_evidence_without_success_report(self):
        args = self.args()
        def fail_profile(command, stdout, **kwargs):
            if Path(stdout).name == "profile.log":
                Path(stdout).write_text("ERR_NVGPUCTRPERM")
                raise RuntimeError("NCU failed")
            return self.fake_execute(command, stdout, **kwargs)
        with patch.object(ncu, "execute", side_effect=fail_profile):
            with self.assertRaisesRegex(RuntimeError, "NCU failed"):
                ncu.collect(args)
        manifest = json.loads((args.output / "manifest.json").read_text())
        self.assertEqual(manifest["status"], "failed")
        self.assertTrue((args.output / "FAILURE.md").exists())
        self.assertFalse((args.output / "report.md").exists())
        with self.assertRaisesRegex(ValueError, "not completed"):
            ncu.analyze(argparse.Namespace(input=args.output, output=self.root / "bad"))


if __name__ == "__main__":
    unittest.main()
