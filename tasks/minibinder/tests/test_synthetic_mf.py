"""Targeted tests for mock data isolation, assay acquisition and simulation caching."""

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from tasks.minibinder.repro.legacy.acquisition import plan_batch
from tasks.minibinder.core.schedule import AFFINITY, FAST, Schedule
from tasks.minibinder.feedback import FastResult, SimulationTools
from tasks.minibinder.simulation.world import MockOracle, random_families


class Posterior:
    affinity_noise = 0.5

    def __init__(self, mean, covariance):
        self.mean = np.array(mean)
        self.covariance = np.array(covariance)

    def joint(self, queries):
        return self.mean.copy(), self.covariance.copy()


class SyntheticMFTests(unittest.TestCase):
    def test_oracle_is_reproducible_and_compute_scenarios_do_not_change_truth(self):
        rows = random_families(42, 32)
        first, second = MockOracle(42, "positive"), MockOracle(42, "compute_misleading")
        self.assertEqual(len({row.sequence for row in rows}), len(rows))
        self.assertTrue(all(40 <= len(row.sequence) <= 100 for row in rows))
        values = [(first.compute(row.sequence), second.compute(row.sequence)) for row in rows]
        self.assertTrue(any(a != b for a, b in values))
        for row, (a, b) in zip(rows, values):
            self.assertEqual(first.reference(row.sequence), second.reference(row.sequence))
            self.assertEqual(first.measurement(row.sequence, FAST), second.measurement(row.sequence, FAST))
            self.assertEqual(first.measurement(row.sequence, AFFINITY), second.measurement(row.sequence, AFFINITY))
            self.assertEqual(a is None, b is None)

    def test_kg_selects_information_over_high_positive_probability(self):
        gp = Posterior([3.0, 0.0, 0.0, 0.0], [[1, 0, 0, 0], [0, 1, 0.6, 0],
                                                [0, 0.6, 1, 0], [0, 0, 0, 1]])
        batch = plan_batch(gp, ["likely positive", "changes ranking"], FAST, 1,
                           policy="kg", anchors=["anchor 1", "anchor 2"], anchor_quota=1)
        self.assertEqual(batch[0].index, 1)
        self.assertGreater(batch[0].score, 0)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            plan_batch(gp, ["x", "y"], FAST, 1, policy="kg", anchors=["x", "z"], anchor_quota=1)

    def test_ucb_temporarily_reduces_redundancy_and_mean_ignores_uncertainty(self):
        gp = Posterior([0.2, 0.18, 0.0], [[1, 0.97, 0], [0.97, 1, 0], [0, 0, 1]])
        candidates = ["A", "A-neighbor", "B"]
        self.assertEqual([r.index for r in plan_batch(gp, candidates, AFFINITY, 2, policy="ucb")], [0, 2])
        self.assertEqual([r.index for r in plan_batch(gp, candidates, AFFINITY, 2, policy="mean")], [0, 1])
        self.assertEqual(gp.covariance[0, 1], 0.97)

    def test_score_snapshots_hide_late_results_and_restart_uses_cache(self):
        calls = []

        def evaluate(spec, *, job_id):
            calls.append((spec["sequence"], job_id))
            return FastResult(compute_score=0.5, execution_id=job_id)

        def finished(tools, job):
            for _ in range(100):
                status = tools.status([job])["jobs"][0]
                if status["status"] == "completed":
                    return status
                time.sleep(0.01)
            self.fail("mock score did not complete")

        with tempfile.TemporaryDirectory() as scratch:
            path = Path(scratch) / "simulation.sqlite3"
            settings = dict(target="mock-x", config_id="mock-v1", evaluate=evaluate,
                            schedule=Schedule(((FAST, 1), (AFFINITY, 1))))
            with SimulationTools(path, **settings) as tools:
                tools.register([{"candidate_id": "a", "sequence": "A" * 40, "round": 1},
                                {"candidate_id": "b", "sequence": "C" * 100, "round": 2}])
                with self.assertRaisesRegex(ValueError, "conflicts"):
                    tools.register([{"candidate_id": "c", "sequence": "A" * 40, "round": 2}])
                job = tools.submit(["a"])["jobs"][0]["job_id"]
                status = finished(tools, job)
                self.assertEqual(status["compute_score"], 0.5)
                self.assertNotIn("reference_pkd", status)
                first = tools.freeze(1)
                next_job = tools.submit(["b"])["jobs"][0]["job_id"]
                finished(tools, next_job)
                self.assertEqual(tools.freeze(1), first)
                self.assertEqual(len(tools.freeze(2)["scores"]), 2)
            with SimulationTools(path, **settings) as tools:
                cached = tools.submit(["a"])["jobs"][0]
                self.assertEqual((cached["job_id"], cached["status"]), (job, "completed"))
            self.assertEqual(len(calls), 2)
