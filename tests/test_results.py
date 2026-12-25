"""Fast integrity and statistical checks. Run the analysis CLI for every cell."""
from collections import Counter
import csv
import gzip
import hashlib
from itertools import islice, product
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from analysis.paired import holm, sign_flip
from analysis.reproduce import manifest, rows, is_ablation


def records(name):
    with (ROOT / "results" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class ArchivedResults(unittest.TestCase):
    def test_shards(self):
        info = manifest()
        self.assertEqual(sum(s["rows"] for s in info["shards"]), 186840)
        self.assertEqual(info["ablation_sessions.csv.gz"]["rows"], 93960)
        for shard in info["shards"]:
            p = ROOT / "results/raw" / shard["file"]
            self.assertLess(p.stat().st_size, 45 * 1024 * 1024)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(), shard["sha256"])
        sample = list(islice(rows(), 2))
        self.assertEqual(len(sample), 2)
        self.assertIn("module", sample[0])
        self.assertTrue(is_ablation("M2", "Duel"))
        self.assertFalse(is_ablation("M2", "B"))

    def test_arms(self):
        labels = {r["archive_arm"]: r["paper_name"] for r in records("arm_mapping.csv")}
        self.assertEqual(labels["Native"], "Native challenger")
        self.assertEqual(labels["B"], "Native")
        self.assertEqual(len(records("tables/table2.csv")), 23)
        self.assertEqual(len({r["configuration"] for r in records("tables/table4.csv")}), 16)

    def test_two_sided(self):
        self.assertEqual(sign_flip([1] * 15), 2 / 32768)
        self.assertEqual(sign_flip([0, -1, 1]), 1.0)
        self.assertEqual(holm([.04, .01, .001]), [.04, .02, .003])

    def test_figure2_series(self):
        data = records("figures/figure2.csv")
        names = {"A": "Target-only", "Native": "Native challenger", "C": "CoFEI"}
        conditions = ("High", "Weak", "Mismatch", "Harmful")
        metrics = ("AIP", "final_regret")
        series = {(r["arm"], r["condition"], r["metric"]): r for r in data}
        self.assertEqual(len(data), 30)
        self.assertEqual(set(series), set(product(names, (*conditions, "Average"), metrics)))
        for (arm, env, metric), r in series.items():
            self.assertEqual(r["setting"], names[arm])
            self.assertEqual(r["n_units"], "15")
            if arm in ("A", "Native"):
                self.assertEqual(r["valid"], "2760")
                for field in ("mean", "sd"):
                    self.assertEqual(r[field], series[arm, "Average", metric][field])
            elif env == "Average":
                self.assertEqual(int(r["valid"]), sum(int(series[arm, e, metric]["valid"]) for e in conditions))
                self.assertEqual(r["valid"], "44154")
        native = series["Native", "Average", "final_regret"]
        self.assertAlmostEqual(float(native["mean"]), 0.1830978450168855)
        self.assertAlmostEqual(float(native["sd"]), 0.08563767513738003)
        self.assertAlmostEqual(float(series["Native", "Average", "AIP"]["mean"]), 0.2029365578153684)

    def test_full_pool_controls_and_totals(self):
        with gzip.open(ROOT / "supplement/pool320/sessions.csv.gz", "rt", encoding="utf-8") as stream:
            sessions = list(csv.DictReader(stream))
        controls = [r for r in sessions if r["arm"] == "Native challenger"]
        self.assertEqual(len(controls), 480)
        with (ROOT / "docs/tasks.csv").open(encoding="utf-8-sig") as stream:
            tasks = {r["task"] for r in csv.DictReader(stream)}
        self.assertEqual({(r["task"], r["model"], int(r["seed"])) for r in controls},
                         set(product(tasks, ("PI", "CB"), range(200, 216, 2))))
        self.assertEqual({(r["env"], r["source_seed"], r["status"]) for r in controls},
                         {("None", "", "COMPLETE")})
        main = json.loads((ROOT / "reproduction/coverage.json").read_bytes())
        self.assertEqual(main["rows"] + len(sessions), 202680)
        completed = sum(r["status"] == "COMPLETE" for r in sessions)
        self.assertEqual(main["counts"]["COMPLETE"] + completed, 202603)

    def test_contrasts(self):
        for file, sizes in (("paired_tests", {"3": 28, "5": 21}),
                            ("ablation_tests", {"4": 70}), ("learner_tests", {"2": 92})):
            rows_ = records("tables/" + file + ".csv")
            groups = Counter((r.get("table", "4"), r["metric"]) for r in rows_)
            self.assertEqual(groups, {(n, met): size for n, size in sizes.items()
                                      for met in ("AIP", "final_regret")})
            for r in rows_:
                self.assertEqual(int(r["holm_size"]), sizes[r.get("table", "4")])
                p = float(r["p_holm"])
                self.assertGreaterEqual(p, float(r["p_two_sided"]))
                self.assertEqual(r["stars"], "**" if p < .01 else "*" if p < .05 else "")
                if file == "paired_tests":
                    self.assertIn(r["comparison"], ("C-A", "D-B"))
                    self.assertFalse(r["model"] == "API" and r["comparison"] == "C-A")

    def test_trajectories(self):
        f4 = records("figures/figure4.csv")
        self.assertEqual(len(f4), 7 * 25)
        self.assertTrue(all(float(row["mean"]) == 0 for row in f4 if row["round"] == "0"))
        change = records("tables/appendix_a3.csv")
        self.assertEqual({r["condition"]: int(r["n_paired"]) for r in change},
                         {"Random": 478, "ForwardReverse": 480, "ReverseForward": 478})
        f6 = records("figures/figure6.csv")
        self.assertEqual(len(f6), 2 * 2 * 18)
        self.assertEqual({r["paired_designs"] for r in f6}, {"958"})
        self.assertEqual(len(records("figures/figure8.csv")), 3 * 4 * 2 * 18)

    def test_table_a4(self):
        cells = records("tables/table_a4.csv")
        tests = records("tables/table_a4_tests.csv")
        counts = {"High": 2878, "Weak": 2875, "Mismatch": 958, "Harmful": 958, "Average": 7669}
        self.assertEqual((len(cells), len(tests)), (20, 15))
        for r in cells + tests:
            self.assertEqual(int(r["matched"]), counts[r["condition"]])
            self.assertEqual(int(r["families"]), 15)
        for env in counts:
            m = {r["cell"]: float(r["mean"]) for r in cells if r["condition"] == env}
            d = {r["contrast"]: float(r["delta"]) for r in tests if r["condition"] == env}
            for n in ("30", "320"):
                self.assertAlmostEqual(d["Binary-CoFEI_" + n], m["Binary_" + n] - m["CoFEI_" + n])
            self.assertAlmostEqual(d["gap_320_minus_30"], d["Binary-CoFEI_320"] - d["Binary-CoFEI_30"])
        self.assertEqual({r["holm_size"] for r in tests}, {"15"})
        self.assertEqual(holm([float(r["p_raw"]) for r in tests]), [float(r["p_holm"]) for r in tests])

    def test_figure6_full_pool_subset(self):
        def read(name):
            with gzip.open(ROOT / "supplement" / name, "rt", encoding="utf-8-sig", newline="") as stream:
                yield from csv.DictReader(stream)

        subset = {r["id"]: r for r in read("mismatch_sessions.csv.gz") if r["pool"] == "320"}
        self.assertEqual(len(subset), 1920)
        seen = set()
        for r in read("pool320/sessions.csv.gz"):
            if r["env"] == "Mismatch":
                sid = r["id"]
                self.assertNotIn(sid, seen)
                seen.add(sid)
                self.assertEqual({k: r[k] for k in subset[sid]}, subset[sid])
        self.assertEqual(seen, set(subset))

        def subset_rounds(name):
            return (r for r in read(name) if r["id"] in subset)

        checks = 0
        for a, b in zip(subset_rounds("mismatch_rounds.csv.gz"),
                        subset_rounds("pool320/rounds.csv.gz"), strict=True):
            self.assertEqual(a, b)
            checks += 1
        self.assertEqual(checks, 1919 * 18)


if __name__ == "__main__":
    unittest.main()
