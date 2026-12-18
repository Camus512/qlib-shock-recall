"""Cross-check the published summaries without market data or trained weights."""
import csv
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
from tempfile import TemporaryDirectory
import unittest

from shock_recall_v3.extract import extract

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "shock_recall_v3"
REPORT = ROOT / "shock_recall_tests/results"


def rows(file):
    with file.open(newline="") as handle:
        return list(csv.DictReader(handle))


class ReportTests(unittest.TestCase):
    def test_operator_and_inputs(self):
        recorded = json.loads((REPORT.parent / "hashes.json").read_text())
        for name in ("shock_recall.py", "results/features.json"):
            self.assertEqual(hashlib.sha256((STAGE / name).read_bytes()).hexdigest(), recorded[name])
        self.assertEqual(len(json.loads((STAGE / "results/features.json").read_text())), 158)
        choice = json.loads((STAGE / "results/choice.json").read_text())
        self.assertEqual(choice["choice"], "sum20")
        self.assertEqual(max(choice["rank_ic"], key=choice["rank_ic"].get), choice["choice"])

    def test_sample_accounting(self):
        table = rows(REPORT / "samples.csv")
        self.assertEqual(len(table), 5)
        self.assertEqual(sum(int(r["labels"]) for r in table), 3_008_170)
        for r in table:
            self.assertEqual(int(r["scored"]), int(r["labels"]) + int(r["unlabelled"]))
            self.assertEqual((int(r["traded_sessions"]), int(r["with_label"])), (958, 956))

    def test_ranking(self):
        seeds = rows(STAGE / "results/seeds.csv")
        metrics = rows(REPORT / "ranking.csv")
        self.assertEqual(len(metrics), 10)
        for r in metrics:
            self.assertAlmostEqual(float(r["delta"]), float(r["v3"]) - float(r["base"]))
            if r["market"] == "outside1":
                continue
            name = "nonmember" if r["market"] == "outside0" else r["market"]
            for group, field in [("base", "base"), ("sum20", "v3")]:
                scores = [float(s[r["test"]]) for s in seeds if s["market"] == name and s["group"] == group]
                self.assertEqual(len(scores), 5)
                self.assertAlmostEqual(mean(scores), float(r[field]))

    def test_both_trading_rules(self):
        for folder in (REPORT, REPORT / "sensitivity"):
            paths = rows(folder / "runs.csv")
            self.assertEqual(len(paths), 26)
            contrasts = rows(folder / "profit_intervals.csv")
            self.assertEqual(len(contrasts), 30)
            for r in contrasts:
                metric = "annual" if r["cost"] == "net" else "stress"
                values = {}
                for group in ("sum20", "base"):
                    samples = [float(p[metric]) for p in paths
                               if p["market"] == r["market"] and p["group"] == group]
                    self.assertEqual(len(samples), int(r["runs"]))
                    values[group] = mean(samples)
                expected = {"base": values["base"], "v3": values["sum20"],
                            "v3_minus_base": values["sum20"] - values["base"]}
                self.assertAlmostEqual(float(r["annual"]), expected[r["contrast"]], places=10)

    def test_invalid_snapshot(self):
        with TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.tar.gz"
            bad.write_bytes(b"wrong archive")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                extract(bad, Path(tmp) / "data")
            self.assertFalse((Path(tmp) / "data").exists())

    def test_local_links(self):
        for md in [*ROOT.glob("*.md"), *ROOT.glob("shock_recall_*/*.md")]:
            for link in re.findall(r"\]\(([^)]+)\)", md.read_text()):
                if not link.startswith(("https://", "#")):
                    self.assertTrue((md.parent / link.split("#")[0]).is_file(), f"{md.name} -> {link}")
