"""WP03 acceptance tests: fast-compute cache/recovery, hidden-oracle isolation, and 6-round fault tolerance."""

from __future__ import annotations

import json
import os
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from contextlib import closing
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

from tasks.minibinder.core.assays import AssayExecutor, ReceiptStore
from tasks.minibinder.core.lab_service import serve
from tasks.minibinder.core.schedule import AFFINITY, DEFAULT_ASSAYS, FAST, Schedule
from tasks.minibinder.core.simulation_bridge import simulation_socket
from tasks.minibinder.feedback import (
    FastResult,
    FileLock,
    LabClientError,
    OracleConfig,
    OraclePermanentError,
    OracleWorker,
    PUBLIC_ERROR_CODE,
    SimulationTools,
)
from tasks.minibinder.repro.synthetic_mf.agent import scripted_tool_client
from tasks.minibinder.repro.synthetic_mf.world import MockOracle, random_families

REPO = Path(__file__).resolve().parents[3]
RUNNER = (sys.executable, "scripts/run_ldm_tts.py", "config/minibinder/mock.yaml")
TOKEN = "wp03-secret-token"
SENTINEL_REF = "SENTINEL_HIDDEN_ORACLE_9911"
SENTINEL_PATH = "/private/SENTINEL_ORACLE_DIR_8822"
SENTINEL_ERR = "SENTINEL_RAW_TRACEBACK_7733"


def _http_json(url, payload=None, *, token=TOKEN):
    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    req = Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    opener = build_opener(ProxyHandler({}))
    with opener.open(req, timeout=10) as resp:
        return resp.status, json.load(resp)


def _null_fast_provider(_config):
    return (lambda spec, *, job_id: None), "null-fast-v1"


class WP03FastComputeTests(unittest.TestCase):
    def test_fast_compute_cache_accounting_and_crash_recovery(self):
        gate = threading.Event()
        started = threading.Event()
        ledger_path = None
        executed_jobs = []

        def evaluate(spec, *, job_id):
            if spec["candidate_id"] == "fail-cand":
                raise RuntimeError(f"boom {SENTINEL_ERR}")
            if spec["candidate_id"] == "unavail-cand":
                return None
            ledger = json.loads(ledger_path.read_text(encoding="utf-8")) if ledger_path.exists() else {}
            if job_id in ledger:
                row = ledger[job_id]
                return FastResult(compute_score=row["compute_score"], artifact_ref=row["artifact_ref"],
                                  elapsed_s=row["elapsed_s"], execution_id=row["execution_id"])
            executed_jobs.append(job_id)
            started.set()
            gate.wait(timeout=5)
            row = {"compute_score": 0.75, "artifact_ref": f"structures/{job_id}.cif",
                   "elapsed_s": 0.12, "execution_id": f"wp02-exec-{job_id}"}
            ledger[job_id] = row
            ledger_path.write_text(json.dumps(ledger), encoding="utf-8")
            return FastResult(compute_score=row["compute_score"], artifact_ref=row["artifact_ref"],
                              elapsed_s=row["elapsed_s"], execution_id=row["execution_id"])

        def wait_settled(tools, job_id):
            for _ in range(200):
                row = tools.status([job_id])["jobs"][0]
                if row["status"] != "pending":
                    return row
                time.sleep(0.01)
            self.fail("job did not settle")

        with tempfile.TemporaryDirectory() as scratch:
            db_path = Path(scratch) / "simulation.sqlite3"
            ledger_path = Path(scratch) / "wp02_ledger.json"
            schedule = Schedule(((FAST, 1), (AFFINITY, 1)))
            settings = dict(target="target-v1", config_id="wp02-fast-v1", evaluate=evaluate, schedule=schedule)
            with SimulationTools(db_path, **settings) as tools:
                tools.register([
                    {"candidate_id": "a", "sequence": "A" * 40, "round": 1},
                    {"candidate_id": "fail-cand", "sequence": "C" * 40, "round": 1},
                    {"candidate_id": "unavail-cand", "sequence": "D" * 40, "round": 1},
                    {"candidate_id": "late", "sequence": "E" * 40, "round": 2},
                ])
                first_resp = tools.submit(["a"])["jobs"][0]
                self.assertTrue(started.wait(timeout=3))
                second_resp = tools.submit(["a"])["jobs"][0]
                self.assertEqual(first_resp["job_id"], second_resp["job_id"])
                job_a = first_resp["job_id"]

                # Status polling must be strictly read-only and never mutate counters.
                before_poll = tools.accounting()
                self.assertEqual(tools.status([job_a])["jobs"][0]["status"], "pending")
                self.assertEqual(tools.status([job_a])["jobs"][0]["status"], "pending")
                self.assertEqual(tools.accounting(), before_poll)
                self.assertEqual((before_poll["dispatches"], before_poll["inflight_reuses"], before_poll["cache_hits"]),
                                 (1, 1, 0))

                gate.set()
                settled = wait_settled(tools, job_a)
                self.assertEqual(settled["status"], "completed")
                self.assertEqual(settled["compute_score"], 0.75)
                self.assertEqual(settled["artifact_ref"], f"structures/{job_a}.cif")

                # Cache hit on completed job.
                cached = tools.submit(["a"])["jobs"][0]
                self.assertEqual(cached["status"], "completed")
                self.assertEqual(len(executed_jobs), 1)
                acct = tools.accounting()
                self.assertEqual((acct["dispatches"], acct["actual_executions"], acct["inflight_reuses"], acct["cache_hits"]),
                                 (1, 1, 1, 1))

                # Failed and unavailable jobs must produce no fake score and never leak raw exception text.
                fail_job = tools.submit(["fail-cand"])["jobs"][0]["job_id"]
                fail_row = wait_settled(tools, fail_job)
                self.assertEqual(fail_row["status"], "failed")
                self.assertEqual(fail_row["error"], PUBLIC_ERROR_CODE)
                self.assertNotIn("compute_score", fail_row)
                self.assertNotIn(SENTINEL_ERR, json.dumps(fail_row))

                unavail_job = tools.submit(["unavail-cand"])["jobs"][0]["job_id"]
                unavail_row = wait_settled(tools, unavail_job)
                self.assertEqual(unavail_row["status"], "unavailable")
                self.assertNotIn("compute_score", unavail_row)

                # Freeze round 1 before submitting late candidate; late completion must not mutate round 1 snapshot.
                frozen_r1 = tools.freeze(1)
                late_job = tools.submit(["late"])["jobs"][0]["job_id"]
                wait_settled(tools, late_job)
                self.assertEqual(tools.freeze(1), frozen_r1)
                self.assertNotIn("E" * 40, frozen_r1["scores"])
                final_before_restart = tools.accounting()
                # Exact absolute count: only 'a' and 'late' consumed WP02 execution; fail-cand/unavail-cand did not.
                self.assertEqual(final_before_restart["actual_executions"], 2)

            # Simulate a TRUE crash: WP02 already persisted job_a in wp02_ledger.json,
            # while WP03 crashed before committing jobs.state='completed' OR recorded_executions.
            with closing(sqlite3.connect(db_path)) as db:
                db.execute("UPDATE jobs SET state='pending', value=NULL, artifact_ref=NULL WHERE id=?", (job_a,))
                db.execute("DELETE FROM recorded_executions WHERE execution_id=?", (f"wp02-exec-{job_a}",))
                db.commit()
            exec_count_before_restart = len(executed_jobs)
            with SimulationTools(db_path, **settings) as resumed:
                recovered = wait_settled(resumed, job_a)
                self.assertEqual(recovered["status"], "completed")
                self.assertEqual(recovered["compute_score"], 0.75)
                after_restart = resumed.accounting()
                # WP02 did not recompute (0 new provider runs), WP03 dispatched once more (+1),
                # and actual_executions recovered back to the exact absolute count 2 (not 1 or 3).
                self.assertEqual(len(executed_jobs), exec_count_before_restart)
                self.assertEqual(after_restart["dispatches"], final_before_restart["dispatches"] + 1)
                self.assertEqual(after_restart["actual_executions"], 2)
                # Subsequent submit hits cache without double-counting actual_executions.
                resumed.submit(["a"])
                self.assertEqual(resumed.accounting()["actual_executions"], 2)

            # Opening a legacy simulation.sqlite3 without recorded_executions must fail loud instead of resetting counts.
            legacy_db = Path(scratch) / "legacy-sim.sqlite3"
            with closing(sqlite3.connect(legacy_db)) as db:
                db.executescript("""
                    CREATE TABLE jobs (id TEXT PRIMARY KEY, candidate_id TEXT, state TEXT);
                    CREATE TABLE metrics (singleton INTEGER PRIMARY KEY, dispatches INTEGER, actual_executions INTEGER);
                """)
            with self.assertRaisesRegex(ValueError, "incompatible legacy simulation.sqlite3"):
                SimulationTools(legacy_db, **settings)

            # Bare float return (violating FastResult | None contract) must fail and NOT increment actual_executions.
            bare_db = Path(scratch) / "bare-float.sqlite3"
            with SimulationTools(bare_db, target="target-v1", config_id="bare-v1",
                                 evaluate=lambda spec, *, job_id: 0.42, schedule=schedule) as bare_tools:
                bare_tools.register([{"candidate_id": "b1", "sequence": "F" * 40, "round": 1}])
                bjob = bare_tools.submit(["b1"])["jobs"][0]["job_id"]
                brow = wait_settled(bare_tools, bjob)
                self.assertEqual(brow["status"], "failed")
                self.assertEqual(bare_tools.accounting()["actual_executions"], 0)

    def test_raw_energy_reference_calibration(self):
        cfg = OracleConfig(
            oracle_seed=555, public_version="wp03-cal-v1",
            reference_center=-30.0, reference_scale=5.0,
            pkd_center=7.0, pkd_scale=-1.0,
            affinity_noise=0.0, kd_min_nm=0.5, kd_max_nm=5000.0,
        )
        energies = {"weak": -25.0, "mid": -30.0, "strong": -35.0}
        worker = OracleWorker("http://127.0.0.1:1", "cal", reference_score=lambda spec: energies[spec["candidate_id"]],
                              config=cfg)
        kds = {}
        for cid in ("weak", "mid", "strong"):
            receipt = worker.build_receipt({
                "experiment_id": f"e-{cid}", "sample_id": f"e-{cid}", "candidate_id": cid,
                "target_construct_id": "t1", "sequence": "A" * 40, "assay": AFFINITY,
            })
            kd = receipt["measurement"]["kd"]
            self.assertEqual(kd["relation"], "eq")
            kds[cid] = kd["value"]
        self.assertAlmostEqual(kds["weak"], 1000.0, places=2)
        self.assertAlmostEqual(kds["mid"], 100.0, places=2)
        self.assertAlmostEqual(kds["strong"], 10.0, places=2)

    def test_feedback_module_is_standalone_stdlib_only(self):
        code = "\n".join([
            "import sys",
            "for mod in ('numpy', 'scipy', 'torch', 'ldm_tts', 'experiment_service'):",
            "    sys.modules[mod] = None",
            "import tasks.minibinder.feedback as fb",
            "assert hasattr(fb, 'OracleWorker') and hasattr(fb, 'export_cro_plate') and hasattr(fb, 'SimulationTools')",
        ])
        proc = subprocess.run((sys.executable, "-c", code), cwd=REPO, capture_output=True, text=True, timeout=15)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)

    def test_oracle_worker_private_cache_lock_auth_failfast_and_retry_cap(self):
        with tempfile.TemporaryDirectory() as scratch:
            root = Path(scratch).resolve()
            run_dir = root / "run"
            state_dir = root / "private-state"
            run_dir.mkdir()
            env = patch.dict(os.environ, {"MINIBINDER_TOKEN": TOKEN})
            env.start()
            self.addCleanup(env.stop)
            with serve(run_dir, "mock") as urls:
                store = ReceiptStore(run_dir / "receipts.sqlite3", "mock")
                from types import SimpleNamespace
                store.register(SimpleNamespace(
                    experiment_id="c.d1.s0", campaign_id="camp-prod",
                    spec={"candidate_id": "c1", "sequence": "A" * 40, "target_construct_id": "t1", "round": 1, "assay": FAST},
                ))
                store.register(SimpleNamespace(
                    experiment_id="c.d2.s0", campaign_id="camp-prod",
                    spec={"candidate_id": "c2", "sequence": "C" * 40, "target_construct_id": "t1", "round": 1, "assay": FAST},
                ))
                fail_c2 = [True]
                calls = []

                def ref(spec):
                    calls.append(spec["sequence"])
                    if spec["candidate_id"] == "c2" and fail_c2[0]:
                        raise RuntimeError("broken structure")
                    return 7.5

                cfg = OracleConfig(oracle_seed=42, public_version="wp03-prod-v1", max_provider_retries=2,
                                   provider_config={"scale": 1})
                # Wrong token must fail fast with 401 instead of spinning.
                bad_worker = OracleWorker(urls["lab_url"], "camp-prod", reference_score=ref, config=cfg,
                                          token="wrong-token", state_dir=state_dir, provider_id="test:ref")
                with self.assertRaises(LabClientError) as ctx401:
                    bad_worker.run(once=True)
                self.assertEqual(ctx401.exception.status_code, 401)

                # Verify 0700 state dir and 0600 private cache DB permissions.
                self.assertEqual(stat.S_IMODE(state_dir.stat().st_mode), 0o700)
                self.assertEqual(stat.S_IMODE((state_dir / "oracle-cache.sqlite3").stat().st_mode), 0o600)

                # Reusing state_dir with a different provider_config must raise instead of mixing scales.
                cfg_changed = OracleConfig(oracle_seed=42, public_version="wp03-prod-v1",
                                           provider_config={"scale": 2})
                with self.assertRaisesRegex(ValueError, "different provider or provider_config"):
                    OracleWorker(urls["lab_url"], "camp-prod", reference_score=ref, config=cfg_changed,
                                 token=TOKEN, state_dir=state_dir, provider_id="test:ref")

                # Single-instance lock prevents concurrent duplicate workers.
                with FileLock(state_dir / "oracle-camp-prod.lock"):
                    dup_worker = OracleWorker(urls["lab_url"], "camp-prod", reference_score=ref, config=cfg,
                                              token=TOKEN, state_dir=state_dir, provider_id="test:ref")
                    with self.assertRaisesRegex(RuntimeError, "lock is already held"):
                        dup_worker.run(once=True)

                # First step evaluates c1 (accepted & cached) and fails c2 (attempt 1/2).
                now = [time.time() + 10.0]
                worker = OracleWorker(urls["lab_url"], "camp-prod", reference_score=ref, config=cfg,
                                      token=TOKEN, state_dir=state_dir, provider_id="test:ref",
                                      clock=lambda: now[0], poll_interval=0.1)
                self.assertEqual(worker.step(), 1)
                self.assertEqual(worker.stats["oracle_evals"], 1)
                # Second attempt hits max_provider_retries=2 and fails loud with experiment_id.
                now[0] += 60.0
                with self.assertRaises(OraclePermanentError) as ctx_perm:
                    worker.step()
                self.assertEqual(ctx_perm.exception.experiment_id, "c.d2.s0")

                # --once mode must fail loud on a single due provider error instead of exiting 0 with retries in memory.
                once_worker = OracleWorker(urls["lab_url"], "camp-prod", reference_score=ref, config=cfg,
                                           token=TOKEN, state_dir=state_dir, provider_id="test:ref",
                                           clock=lambda: now[0])
                with self.assertRaises(OraclePermanentError) as ctx_once:
                    once_worker.run(once=True)
                self.assertEqual(ctx_once.exception.experiment_id, "c.d2.s0")

                # Operator fixes provider and restarts worker: c2 now settles cleanly, and c1 hits private SQLite cache.
                fail_c2[0] = False
                worker2 = OracleWorker(urls["lab_url"], "camp-prod", reference_score=ref, config=cfg,
                                       token=TOKEN, state_dir=state_dir, provider_id="test:ref",
                                       clock=lambda: now[0])
                self.assertEqual(worker2.step(), 1)
                self.assertIsNotNone(store.get("c.d2.s0")["receipt"])
                worker2.build_receipt({
                    "experiment_id": "c.d1.s0", "sample_id": "c.d1.s0", "candidate_id": "c1",
                    "target_construct_id": "t1", "sequence": "A" * 40, "assay": FAST,
                })
                self.assertEqual(worker2.stats["cache_hits"], 1)
                lab_port = int(urls["lab_url"].rsplit(":", 1)[1])

            # Server-side backend switch guard: restarting a wet service on the exact same port must reject worker2 with 409.
            wet_dir = root / "switched-wet"
            wet_dir.mkdir()
            with serve(wet_dir, "wet", lab_port=lab_port):
                wet_store = ReceiptStore(wet_dir / "receipts.sqlite3", "wet")
                wet_store.register(SimpleNamespace(
                    experiment_id="wet.d1.s0", campaign_id="camp-prod",
                    spec={"candidate_id": "w1", "sequence": "D" * 40, "target_construct_id": "t1", "round": 1, "assay": FAST},
                ))
                with self.assertRaises(LabClientError) as ctx_switch:
                    worker2.step()
                self.assertEqual(ctx_switch.exception.status_code, 409)
                self.assertIsNone(wet_store.get("wet.d1.s0")["receipt"])


class WP03IsolationAndFaultTests(unittest.TestCase):
    def setUp(self):
        self.env = patch.dict(os.environ, {"MINIBINDER_TOKEN": TOKEN, "PRIVATE_ORACLE_PATH": SENTINEL_PATH})
        self.env.start()
        self.addCleanup(self.env.stop)
        self.scratch = tempfile.TemporaryDirectory()
        self.addCleanup(self.scratch.cleanup)
        self.root = Path(self.scratch.name).resolve()

    def test_hidden_score_isolation_negative(self):
        run_dir = self.root / "run-iso"
        private_dir = self.root / "private-oracle"
        run_dir.mkdir()
        private_dir.mkdir()

        # Agent subprocess must not inherit MINIBINDER_TOKEN or private oracle env vars, and socket rejects unknown tools.
        schedule = Schedule(((FAST, 1), (AFFINITY, 1)))
        with SimulationTools(
            run_dir / "simulation.sqlite3", target="target-v1", schedule=schedule,
            config_id="wp02-fast-v1",
            evaluate=lambda spec, *, job_id: (_ for _ in ()).throw(RuntimeError(SENTINEL_ERR)),
        ) as tools, simulation_socket(tools) as sock:
            tools.register([{"candidate_id": "c1", "sequence": "A" * 40, "round": 1}])
            with self.assertRaisesRegex(ValueError, "unknown simulation tool"):
                tools.dispatch("get_reference_score", {"candidate_id": "c1"})
            captured_envs = []
            real_popen = subprocess.Popen

            def spy_popen(*args, **kwargs):
                captured_envs.append(dict(kwargs.get("env") or {}))
                return real_popen(*args, **kwargs)

            with patch("tasks.minibinder.repro.synthetic_mf.agent.subprocess.Popen", side_effect=spy_popen):
                with scripted_tool_client(sock, "ldm") as client:
                    with self.assertRaises(ValueError):
                        client("reference_score", {"candidate_id": "c1"})
                    job = client("simulate_binding", {"candidate_ids": ["c1"]})["jobs"][0]["job_id"]
                    for _ in range(100):
                        row = client("simulation_status", {"job_ids": [job]})["jobs"][0]
                        if row["status"] != "pending":
                            break
                        time.sleep(0.01)
                    self.assertEqual(row["error"], PUBLIC_ERROR_CODE)
                    self.assertNotIn(SENTINEL_ERR, json.dumps(row))
            self.assertEqual(len(captured_envs), 1)
            self.assertNotIn("MINIBINDER_TOKEN", captured_envs[0])
            self.assertNotIn("PRIVATE_ORACLE_PATH", captured_envs[0])

        # Private oracle worker with delay + sentinel in provider_config must never leak sentinels or undelivered truth.
        now = [1_700_000_000.0]
        cfg_a = OracleConfig(oracle_seed=1001, public_version="wp03-pub-v1", delay_min_s=30.0, delay_max_s=30.0,
                             provider_config={"secret_tag": SENTINEL_REF, "private_dir": SENTINEL_PATH})
        cfg_b = OracleConfig(oracle_seed=9999, public_version="wp03-pub-v1", delay_min_s=0.0, delay_max_s=0.0)

        def ref_score(spec):
            if spec["candidate_id"] == "bad-ref":
                raise RuntimeError(f"private failure {SENTINEL_REF}")
            return 7.5

        with serve(run_dir, "mock") as urls:
            # Unauthorized submit must be rejected with 401.
            with self.assertRaises(HTTPError) as ctx:
                _http_json(urls["lab_url"] + "/v1/lab-results", {"experiment_id": "x"}, token=None)
            self.assertEqual(ctx.exception.code, 401)

            store = ReceiptStore(run_dir / "receipts.sqlite3", "mock")
            from types import SimpleNamespace
            attempt = SimpleNamespace(
                experiment_id="iso.d000001.s0", campaign_id="iso-camp",
                spec={"candidate_id": "c1", "sequence": "A" * 40, "target_construct_id": "target-v1",
                      "round": 1, "assay": FAST},
            )
            store.register(attempt)
            worker = OracleWorker(urls["lab_url"], "iso-camp", reference_score=ref_score, config=cfg_a,
                                  token=TOKEN, clock=lambda: now[0])
            req = store.get("iso.d000001.s0")
            req_ts = worker.due_at(req) - 30.0
            now[0] = req_ts + 5.0
            # Undelivered before due time -> zero receipts submitted.
            self.assertEqual(worker.step(), 0)
            self.assertIsNone(store.get("iso.d000001.s0")["receipt"])

            # Advance clock past due time -> receipt accepted, zero sentinels anywhere on disk.
            now[0] = req_ts + 35.0
            self.assertEqual(worker.step(), 1)
            saved = store.get("iso.d000001.s0")["receipt"]
            self.assertEqual(saved["details"], {"oracle_version": "wp03-pub-v1"})

            # Different private oracle_seed produces independent receipts under the same public request.
            worker_b = OracleWorker(urls["lab_url"], "iso-camp", reference_score=ref_score, config=cfg_b, token=TOKEN)
            draws_a = [worker.build_receipt({**req, "sequence": "A" * 39 + aa})["measurement"]["binding_detected"]
                       for aa in "ACDEFGHIKLMNPQRSTVWY"]
            draws_b = [worker_b.build_receipt({**req, "sequence": "A" * 39 + aa})["measurement"]["binding_detected"]
                       for aa in "ACDEFGHIKLMNPQRSTVWY"]
            self.assertNotEqual(draws_a, draws_b)

        # Verify successful fast_provider responses and simulation.sqlite3 never leak the private world seed.
        from tasks.minibinder.repro.synthetic_mf.world import fast_provider
        private_world_seed = 88442211
        fast_eval, pub_cfg_id = fast_provider({"seed": private_world_seed, "scenario": "positive",
                                               "public_config_id": "synthetic-fast-v1"})
        seed_run = self.root / "seed-leak-check"
        seed_run.mkdir()
        with SimulationTools(seed_run / "simulation.sqlite3", target="t1", schedule=schedule,
                             config_id=pub_cfg_id, evaluate=fast_eval) as seed_tools:
            cands = [{"candidate_id": f"s{i}", "sequence": "ACDEFGHIKLMNPQRSTVWY"[i % 20] + "A" * 39, "round": 1}
                     for i in range(6)]
            seed_tools.register(cands)
            jobs = [row["job_id"] for row in seed_tools.submit([c["candidate_id"] for c in cands])["jobs"]]
            for _ in range(100):
                st = seed_tools.status(jobs)["jobs"]
                if all(r["status"] != "pending" for r in st):
                    break
                time.sleep(0.01)
            self.assertTrue(any(r["status"] == "completed" for r in st))
            self.assertNotIn(str(private_world_seed), json.dumps(st))
        self.assertNotIn(str(private_world_seed).encode(), (seed_run / "simulation.sqlite3").read_bytes())

        # Scan every public artifact under run_dir for sentinel leaks.
        for path in run_dir.rglob("*"):
            if path.is_file():
                blob = path.read_bytes()
                for sentinel in (SENTINEL_REF, SENTINEL_PATH, SENTINEL_ERR):
                    self.assertNotIn(sentinel.encode("utf-8"), blob, f"sentinel leaked in {path}")

    @unittest.skipUnless(os.name != "nt", "requires the Linux controller")
    def test_six_round_delayed_out_of_order_faults_and_restart(self):
        run_dir = self.root / "six-round-wp03"
        run_dir.mkdir()
        oracle = MockOracle(777, "positive")
        rows = random_families(42, 32, rounds=6)
        panel_path = self.root / "panel.json"
        panel_path.write_text(json.dumps([row.panel_row() for row in rows]), encoding="utf-8")

        config = OracleConfig(
            oracle_seed=8888, public_version="wp03-e2e-v1",
            affinity_noise=0.4, kd_min_nm=5.0, kd_max_nm=200.0, interval_rate=0.15,
            expression_fail_rate=0.05, qc_fail_rate=0.05, not_quantifiable_rate=0.05,
            delay_min_s=0.02, delay_max_s=0.12,
        )
        campaign_id = "wp03-six-round"
        cmd = (
            *RUNNER,
            f"--set=args.out-dir={run_dir}",
            f"--set=args.campaign-id={campaign_id}",
            "--set=args.backend=mock",
            "--set=args.embedded=false",
            "--set=args.per-round=32",
            f"--set=args.candidates={panel_path}",
            "--set=args.wait-seconds=null",
        )

        # Wait-timeout check: starting with short wait-seconds dispatches round 1 and leaves all 32 pending.
        with serve(run_dir, "mock") as urls:
            timeout_proc = subprocess.run(
                (*RUNNER, f"--set=args.out-dir={run_dir}", f"--set=args.campaign-id={campaign_id}",
                 "--set=args.backend=mock", "--set=args.embedded=false", "--set=args.per-round=32",
                 f"--set=args.candidates={panel_path}", "--set=args.wait-seconds=6.0"),
                cwd=REPO, capture_output=True, text=True, timeout=25,
            )
            self.assertNotEqual(timeout_proc.returncode, 0)
            _, pending_resp = _http_json(f"{urls['lab_url']}/v1/lab-requests?campaign_id={campaign_id}&round=1")
            self.assertEqual(len(pending_resp["items"]), 32)
            # Cancel on issued request is unsupported by AssayExecutor capabilities.
            executor = AssayExecutor(ReceiptStore(run_dir / "receipts.sqlite3", "mock"))
            self.assertEqual(executor.capabilities.cancel_running, "none")
            self.assertIsNone(executor.cancel(pending_resp["items"][0]["experiment_id"]))

            # Inject HTTP fault checks before restarting: 404 unknown, 422 mismatch, 201 accept, 200 duplicate, 409 conflict.
            sample = pending_resp["items"][-1]
            with self.assertRaises(HTTPError) as ctx404:
                _http_json(urls["lab_url"] + "/v1/lab-results", {
                    "experiment_id": "unknown.exp", "sample_id": "unknown.exp", "assay": FAST,
                    "outcome": "valid", "measurement": {"binding_detected": False},
                })
            self.assertEqual(ctx404.exception.code, 404)

            with self.assertRaises(HTTPError) as ctx422:
                _http_json(urls["lab_url"] + "/v1/lab-results", {
                    "experiment_id": sample["experiment_id"], "sample_id": "wrong-sample", "assay": FAST,
                    "outcome": "valid", "measurement": {"binding_detected": False},
                })
            self.assertEqual(ctx422.exception.code, 422)

            first_receipt = {
                "experiment_id": sample["experiment_id"], "sample_id": sample["sample_id"], "assay": FAST,
                "outcome": "valid", "measurement": {"binding_detected": False},
                "details": {"oracle_version": config.public_version},
            }
            code, body = _http_json(urls["lab_url"] + "/v1/lab-results", first_receipt)
            self.assertEqual((code, body["status"]), (201, "accepted"))
            code_dup, body_dup = _http_json(urls["lab_url"] + "/v1/lab-results", first_receipt)
            self.assertEqual((code_dup, body_dup["status"]), (200, "duplicate"))
            with self.assertRaises(HTTPError) as ctx409:
                _http_json(urls["lab_url"] + "/v1/lab-results",
                           {**first_receipt, "measurement": {"binding_detected": True}})
            self.assertEqual(ctx409.exception.code, 409)

        # Restart service and runner with one receipt already saved-but-not-yet-ingested, then let OracleWorker finish 6 rounds.
        with serve(run_dir, "mock") as urls, (run_dir / "runner.log").open("a", encoding="utf-8") as log:
            worker = OracleWorker(
                urls["lab_url"], campaign_id,
                reference_score=lambda spec: oracle.reference(spec["sequence"]),
                config=config, token=TOKEN, poll_interval=0.05,
            )
            stop_event = threading.Event()
            worker_thread = threading.Thread(target=worker.run, args=(stop_event,), daemon=True)
            worker_thread.start()
            try:
                proc = subprocess.Popen(cmd, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
                try:
                    self.assertEqual(proc.wait(timeout=90), 0, (run_dir / "runner.log").read_text())
                finally:
                    if proc.poll() is None:
                        proc.terminate()
                        proc.wait(timeout=10)
            finally:
                stop_event.set()
                worker_thread.join(timeout=5)

        summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual((summary["budget"]["consumed"], summary["observations"], summary["pending"]), (192, 192, 0))
        with closing(sqlite3.connect(run_dir / "controller.sqlite3")) as db:
            obs = [json.loads(r[0]) for r in db.execute("SELECT observation_json FROM observations ORDER BY ingest_seq")]
        self.assertEqual(len(obs), 192)
        seqs_stage1 = {o["candidate"]["payload"]["sequence"] for o in obs if o["candidate"]["payload"]["round"] <= 3}
        seqs_stage2 = {o["candidate"]["payload"]["sequence"] for o in obs if o["candidate"]["payload"]["round"] >= 4}
        self.assertEqual((len(seqs_stage1), len(seqs_stage2)), (96, 96))
        self.assertTrue(seqs_stage1.isdisjoint(seqs_stage2))
        self.assertEqual([o["candidate"]["payload"]["assay"] for o in obs],
                         [a for a in DEFAULT_ASSAYS for _ in range(32)])
        # Verify valid negative entered numeric metrics, failures stayed in history only, and censored KD preserved bounds.
        self.assertTrue(any(o["evaluation"]["metrics"].get("binding_detected") == 0.0 for o in obs))
        failed = [o for o in obs if o["evaluation"]["metadata"]["receipt"]["outcome"] != "valid"]
        self.assertTrue(all(o["evaluation"]["metrics"] == {} for o in failed))
        censored = [o for o in obs if o["evaluation"]["metadata"]["receipt"].get("measurement", {}).get("kd", {}).get("relation") in {"lt", "gt", "interval"}]
        self.assertGreater(len(censored), 0)
        self.assertTrue(all("kd_molar" not in o["evaluation"]["metrics"] for o in censored))

    @unittest.skipUnless(os.name != "nt", "requires the Linux controller")
    def test_run_oracle_refuses_wet_backend_and_fast_provider_none_has_no_fake_scores(self):
        # 1) run-oracle CLI must refuse to write simulated receipts into a wet run.
        wet_dir = self.root / "wet-guard"
        wet_dir.mkdir()
        oracle_cfg = self.root / "oracle-cfg.json"
        oracle_cfg.write_text(json.dumps({"oracle_seed": 123, "public_version": "wp03-guard-v1"}), encoding="utf-8")
        from types import SimpleNamespace
        with serve(wet_dir, "wet"):
            store = ReceiptStore(wet_dir / "receipts.sqlite3", "wet")
            store.register(SimpleNamespace(
                experiment_id="wet.d1.s0", campaign_id="wet-camp",
                spec={"candidate_id": "c1", "sequence": "A" * 40, "target_construct_id": "TL1A-v1", "round": 1, "assay": FAST},
            ))
            proc = subprocess.run(
                (sys.executable, "-m", "tasks.minibinder", "run-oracle",
                 "--run-dir", str(wet_dir), "--campaign-id", "wet-camp",
                 "--provider", "tasks.minibinder.repro.synthetic_mf.world:reference_provider",
                 "--oracle-config", str(oracle_cfg), "--once"),
                cwd=REPO, capture_output=True, text=True, timeout=15,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIsNone(store.get("wet.d1.s0")["receipt"])

        # 2) --fast-provider returning None must not leak fixture compute_score into model decisions.
        null_dir = self.root / "null-fast-run"
        schedule_path = self.root / "mini-schedule.json"
        schedule_path.write_text(json.dumps([{"assay": a, "quota": 1} for a in DEFAULT_ASSAYS]), encoding="utf-8")
        proc2 = subprocess.run(
            (sys.executable, "scripts/run_ldm_tts.py", "config/minibinder/model_mock.yaml",
             f"--set=args.out-dir={null_dir}",
             f"--set=args.schedule={schedule_path}",
             "--set=args.fast-provider=tasks.minibinder.tests.test_wp03:_null_fast_provider"),
            cwd=REPO, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(proc2.returncode, 0, proc2.stderr + proc2.stdout)
        with closing(sqlite3.connect(null_dir / "controller.sqlite3")) as db:
            records = [json.loads(r[0])["record"] for r in db.execute("SELECT snapshot_json FROM decisions")]
        self.assertEqual(len(records), 6)
        self.assertTrue(all(r["has_compute_score"] is False for r in records))
        self.assertTrue(all(r["training_counts"]["compute_score"] == 0 for r in records))

        # 3) --fast-provider on a fixed-panel run without --model-config or --mock-agent must fail loud at startup.
        proc3 = subprocess.run(
            (sys.executable, "scripts/run_ldm_tts.py", "config/minibinder/mock.yaml",
             f"--set=args.out-dir={self.root / 'bad-fixed-fast'}",
             "--set=args.fast-provider=tasks.minibinder.tests.test_wp03:_null_fast_provider"),
            cwd=REPO, capture_output=True, text=True, timeout=15,
        )
        self.assertNotEqual(proc3.returncode, 0)
        self.assertIn("--fast-provider requires", proc3.stderr + proc3.stdout)


if __name__ == "__main__":
    unittest.main()
