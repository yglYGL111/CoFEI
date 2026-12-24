"""Small CPU checks for model dispatch, source isolation and comparison rules."""
from fractions import Fraction
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reproduction"))

from cofei import bench, engineering, m1, policy, session
from cofei.api import Job, View
from cofei.design import M1


class ModelTests(unittest.TestCase):
    def test_model_registry(self):
        m1._sources()
        self.assertEqual(tuple(m1.MODELS), M1)
        self.assertEqual(len(m1.MODELS), 23)
        self.assertEqual(m1.GP_KERNELS, {"B05": "rbf", "B06": "matern"})

    def test_authority_uses_observed_strict_comparisons(self):
        h = ((0, 1, 1), (0, 1, -1), (0, 1, 1), (0, 1, -1))
        evidence = ((3, 1), (3, 1), (2, 2), None)
        self.assertEqual(policy.counts(h, evidence), (1, 1))
        self.assertEqual(policy.authority(1, 1), 0)
        self.assertEqual(policy.authority(5, 1), Fraction(4, 7))
        self.assertEqual(policy.nearest_k(Fraction(1, 2), 30), 15)

    def test_source_switch_and_model_isolation(self):
        job = Job("M4", "Sphere-2", "CB", "Duel", "ForwardReverse", .2, 100, 200)
        data = bench.load(job)
        self.assertEqual(len(data.initial), 6)
        self.assertEqual([len(set(p)) for p in data.pools], [30] * 18)
        np.testing.assert_array_equal(data.sources[0], data.sources[14])
        np.testing.assert_array_equal(data.sources[0], -data.sources[15])
        self.assertEqual(data.public("Duel").sources, (None,) * 24)
        self.assertIs(data.public("B").sources[0], data.sources[0])

    def test_incumbent_returns_even_outside_pool(self):
        view = View((0, 1, 2), {0: 1, 1: 0, 2: 1}, {0: .9, 1: .6, 2: .3})
        history = ((0, 3, 1),) * 6 + ((1, 3, -1),)
        source = (3, 1, 4, 2)
        choice = session.choose("Duel", history, (0, 1, 2), frozenset(), view,
                                (source,) * 7, source, learner_rec=0, previous=3)
        self.assertEqual(choice["action"], (2, 3))
        self.assertTrue(choice["outside"])
        self.assertEqual(choice["incumbent"], 3)

    def test_engineering_banks(self):
        for name, n in (("COF", 608), ("3D", 300), ("HOPV15", 343)):
            with self.subTest(name=name):
                data, rank = engineering._bank(name)
                self.assertEqual(data.n, n)
                self.assertEqual(rank.shape, (n,))
                self.assertTrue(np.all(np.isfinite(data.target_raw)))
                self.assertFalse(np.shares_memory(rank, data.target_raw))

    def test_complete_crowd_bt_session(self):
        job = Job("M2", "Sphere-2", "CB", "Duel", "High", .2, 100, 200)
        record = session.attempt(job)
        self.assertEqual(record["status"], "COMPLETE")
        self.assertEqual(record["real_fits"], 19)
        self.assertEqual(len(record["rounds"]), 18)
        previous = record["initial_rec"]
        for step in record["rounds"]:
            self.assertEqual(step["incumbent"], previous)
            self.assertIn(previous, step["action"])
            self.assertLessEqual(step["native_rank"], step["k"])
            previous = step["action"][int(step["label"] < 0)]
            self.assertEqual(step["rec"], previous)
        self.assertEqual(record["final_id"], previous)


if __name__ == "__main__":
    unittest.main()
