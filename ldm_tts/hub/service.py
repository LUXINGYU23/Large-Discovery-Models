"""Durable routing over the existing Experiment Service, not a second job protocol."""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from experiment_service import ExperimentService, AttemptStatus, ExecutorCapabilities
from experiment_service.service import Problem, canonical, digest, ID_PATTERN
from .schema import SCHEMA
from .workflow import delivery, destination, describe, todos
from .local_compute import LocalCompute


def preset(name="live"):
    compute = "unconfigured" if name == "live" else "mock.compute"
    assay = "mock.lab" if name == "mock" else "manual.cro"
    return {"routes": [{"evaluation": key, "provider": provider, "config": {"seed": 42}}
                       for key, provider in (("compute.score", compute),
                                             ("supernatant_binding", assay), ("purified_affinity", assay))]}


class RoutedExecutor:
    kind_version = "1"

    def __init__(self, hub, kind, pool):
        self.hub, self.kind = hub, kind
        self.capabilities = ExecutorCapabilities(pool=pool, dispatch="idempotent", cancel_running="cooperative",
                                                 retry_safe=True, cancel_idempotent=True)

    def validate(self, spec):
        try:
            self.hub.adapter.validate(self.kind, spec)
            return []
        except (ValueError, TypeError, KeyError) as exc:
            return [str(exc)]

    def start(self, attempt):
        hub = self.hub
        binding = hub.binding(attempt.experiment_id)
        route, spec = binding["route"], dict(attempt.spec)
        if delivery(route) == "manual":
            return attempt.experiment_id
        if attempt.attempt_index <= route["config"].get("transient_failures", 0):
            return f"retry:{attempt.attempt_index}:{attempt.experiment_id}"
        identity = {k: v for k, v in spec.items() if k not in {"candidate_id", "round"}}
        cache_key = digest([identity, route["provider"], route["provider_version"], route["config"],
                            route["is_mock"], destination(route), route.get("result_unit")])
        if self.kind != hub.adapter.COMPUTE:
            cache_key = digest([cache_key, attempt.experiment_id])
        cfg = route["config"]
        delay = hub.adapter.draw(spec, cfg, "delay").uniform(cfg.get("delay_min_s", 0), cfg.get("delay_max_s", 0))
        with hub.store.tx() as db:
            old = db.execute("SELECT id FROM hub_jobs WHERE id=?", (cache_key,)).fetchone()
            db.execute("INSERT OR IGNORE INTO hub_jobs(id,due,created_at) VALUES(?,?,?)",
                       (cache_key, time.time()+delay, time.time()))
            db.execute("UPDATE hub_bindings SET job_id=?,cache_hit=? WHERE experiment_id=?",
                       (cache_key, int(binding["cache_hit"] or (old is not None and binding.get("job_id") != cache_key)), attempt.experiment_id))
        return attempt.experiment_id

    def poll(self, ref):
        hub = self.hub
        if ref in hub.canceled:
            return AttemptStatus.stopped()
        if ref.startswith("retry:"):
            return AttemptStatus.failed("infrastructure", "injected transient failure")
        binding = hub.binding(ref)
        route = binding["route"]
        if delivery(route) == "manual":
            row = hub.store.row("SELECT * FROM hub_receipts WHERE experiment_id=?", (ref,))
            if row is None:
                return AttemptStatus.active("awaiting_external_feedback")
            if self.kind == hub.adapter.COMPUTE:
                return AttemptStatus.succeeded({**json.loads(row["body"]),
                                                "execution_id": "manual:"+json.loads(row["body"])["provenance"]["measurement_id"]})
            return AttemptStatus.succeeded({"sample_id": ref, "source": row["source"],
                                            "receipt": json.loads(row["body"]), "received_at": row["received_at"]})
        job = hub.store.row("SELECT * FROM hub_jobs WHERE id=?", (binding["job_id"],))
        cfg = route["config"]
        local = hub.local_oracle if route["provider"] in hub.adapter.PRIVATE_ORACLE_PROVIDERS else (
            hub.local_compute if route["provider"] in {*hub.adapter.STRUCTURE_PROVIDERS, getattr(hub.adapter, 'DESIGN_PROVIDER', None)} else None)
        if local is not None and not job["result"] and not job["failure"]:
            update = local.poll(hub, job["id"], hub.get(ref)["spec"], route)
            if update is None:
                return AttemptStatus.active("computing")
            if "failure" in update:
                return AttemptStatus.failed(update["failure"], update["message"])
            job = hub.store.row("SELECT * FROM hub_jobs WHERE id=?", (binding["job_id"],))
        if not job["result"] and not job["failure"]:
            if cfg.get("timeout_s") and time.time()-job["created_at"] >= cfg["timeout_s"] and job["due"] > time.time():
                with hub.store.tx() as db:
                    db.execute("UPDATE hub_jobs SET failure=? WHERE id=?", ("timeout", job["id"]))
                return AttemptStatus.failed("timeout", "simulated deadline exceeded")
            if job["due"] > time.time():
                return AttemptStatus.active("computing" if self.kind == hub.adapter.COMPUTE else "awaiting_mock_assay")
            spec = hub.get(ref)["spec"]
            if self.kind != hub.adapter.COMPUTE and hub.adapter.draw(spec, cfg, "missing").random() < cfg.get("missing_rate", 0):
                if cfg.get("timeout_s") and time.time()-job["created_at"] >= cfg["timeout_s"]:
                    with hub.store.tx() as db:
                        db.execute("UPDATE hub_jobs SET failure=? WHERE id=?", ("timeout", job["id"]))
                    return AttemptStatus.failed("timeout", "simulated missing feedback deadline exceeded")
                return AttemptStatus.active("simulated_missing_feedback")
            failure = hub.adapter.draw(spec, cfg, "failure").random() < cfg.get("failure_rate", 0)
            result = None if failure else hub.adapter.mock_result(spec, route)
            with hub.store.tx() as db:
                db.execute("UPDATE hub_jobs SET result=?,failure=?,executions=executions+1 WHERE id=? AND result IS NULL AND failure IS NULL",
                           (canonical(result) if result is not None else None, "execution_error" if failure else None, job["id"]))
            job = hub.store.row("SELECT * FROM hub_jobs WHERE id=?", (job["id"],))
        if hub.resources is not None and (job["result"] or job["failure"]):
            hub.resources.release(job["id"])
        if job["failure"]:
            return AttemptStatus.failed(job["failure"], "evaluation failed; see the worker log")
        output = json.loads(job["result"])
        provenance = hub.provenance(ref)
        if self.kind == hub.adapter.COMPUTE:
            return AttemptStatus.succeeded({**output, "provenance": provenance, "execution_id": job["id"],
                                            "elapsed_s": 0 if provenance["cache_hit"] else output.get(
                                                "elapsed_s", max(0, job["due"]-job["created_at"]))})
        spec = hub.get(ref)["spec"]
        receipt = hub.adapter.receipt(ref, spec, output, provenance)
        return AttemptStatus.succeeded({"sample_id": ref, "source": "mock", "receipt": receipt,
                                        "received_at": time.time()})

    def cancel(self, ref):
        # External handoffs cannot be canceled after dispatch. Compute cancellation is local to a request.
        if ref.startswith("retry:"):
            return AttemptStatus.stopped()
        if delivery(self.hub.binding(ref)["route"]) != "manual":
            self.hub.canceled.add(ref)
        return None


class HubService(ExperimentService):
    def __init__(self, data_dir, *, compute_workers=4, external_workers=None, oracle_workers=1, resource_config=None, tracked_sessions=None):
        from .registry import installed_tasks
        from .tracking import normalize
        self.tracked_sessions = normalize(tracked_sessions)
        self.tasks = installed_tasks()
        self.adapter = hub_adapter = self.tasks["minibinder"].adapter
        self.data_dir = Path(data_dir).resolve()
        self.local_compute = LocalCompute(self.data_dir / "compute")
        self.local_oracle = LocalCompute(self.data_dir / "oracle-private",
                                         shared_artifacts=self.local_compute.artifacts, max_workers=oracle_workers)
        self.admission_lock = threading.RLock()
        self.canceled = set()
        executors = [RoutedExecutor(self, hub_adapter.COMPUTE, "compute"),
                     RoutedExecutor(self, hub_adapter.KIND, "external")]
        super().__init__(self.data_dir / "hub.sqlite3", executors,
                         pools={"compute": compute_workers, "external": external_workers},
                         max_queued_per_campaign=None, max_infra_retries=3)
        with self.store.lock:
            self.store.db.executescript(SCHEMA)
        with self.store.tx() as db:
            db.execute("INSERT OR IGNORE INTO hub_settings VALUES('mock_enabled','false')")
        if not self.store.row("SELECT version FROM hub_routes LIMIT 1"):
            self.apply_routes(preset())
        from . import tools
        tools.recover(self)
        from .resource_dispatch import ResourceDispatch
        self.resources = ResourceDispatch(self, resource_config) if resource_config else None

    def audit(self, event, body, db=None):
        if db is None:
            with self.store.tx() as db:
                self.audit(event, body, db)
        else:
            db.execute("INSERT INTO hub_audit(event,body,created_at) VALUES(?,?,?)", (event, canonical(body), time.time()))

    def mock_enabled(self):
        return json.loads(self.store.row("SELECT value FROM hub_settings WHERE key='mock_enabled'")["value"])

    def set_mock(self, enabled):
        # Internal compatibility for legacy tests. Public changes use versioned configuration.
        return self.apply_routes({"routes": self.routes()["routes"], "mock_enabled": enabled})

    def routes(self):
        row = self.store.row("SELECT * FROM hub_routes ORDER BY version DESC LIMIT 1")
        return {"version": row["version"], **json.loads(row["config"]), "mock_enabled": self.mock_enabled()}

    def validate_routes(self, config):
        if not isinstance(config, dict) or (not {"routes"} <= config.keys() or config.keys() - {"routes", "mock_enabled"}) or not isinstance(config["routes"], list):
            raise ValueError("configuration must contain a routes array")
        enabled = config.get("mock_enabled", self.mock_enabled())
        if type(enabled) is not bool:
            raise ValueError("mock_enabled must be boolean")
        normalized, seen, oracle_protocols = [], set(), {}
        for raw in config["routes"]:
            if not isinstance(raw, dict) or raw.keys() - {"evaluation", "target", "provider", "config", "delivery", "destination", "feedback_source", "result_unit"}:
                raise ValueError("unknown route fields")
            row = {"target": "*", "config": {}, **raw}
            if any(not isinstance(row.get(k), str) or not row[k] for k in ("evaluation", "target", "provider")):
                raise ValueError("route requires evaluation, target and provider")
            row.setdefault("delivery", delivery(row))
            row.setdefault("destination", destination(row))
            row.setdefault("result_unit", "synthetic_score" if row["provider"] == "mock.compute" else "score")
            if not isinstance(row["result_unit"], str) or not row["result_unit"].strip():
                raise ValueError("result_unit must be a nonempty string")
            row.setdefault("feedback_source", "simulated" if row["provider"].startswith("mock.") else "external")
            if row["delivery"] not in {"manual", "automatic"} or not isinstance(row["destination"], str) or not row["destination"].strip():
                raise ValueError("route requires a delivery method and destination")
            if row["feedback_source"] not in {"external", "simulated"}:
                raise ValueError("feedback_source must be external or simulated")
            self.adapter.validate_route(row)
            if row["provider"] == self.adapter.ROSETTA:
                config = row["config"]
                protocol = (config["fingerprint"], config["rosetta_seed"])
                if oracle_protocols.setdefault(row["target"], protocol) != protocol:
                    raise ValueError("simulated assays for a target must share the Rosetta scoring protocol")
            if row["provider"] in {self.adapter.BOLTZ_PRODIGY, self.adapter.BOLTZ_WEIGHTED}:
                protocol = (row["provider"], row["config"]["fingerprint"])
                if oracle_protocols.setdefault(row["target"], protocol) != protocol:
                    raise ValueError("simulated assays must share the Boltz ensemble protocol")
            key = (row["evaluation"], row["target"])
            if key in seen:
                raise ValueError("ambiguous duplicate route")
            seen.add(key)
            normalized.append(row)
        # Single-pose hidden PRODIGY shares the public pose and would expose the answer.
        # Boltz ensemble oracles use a separate private artifact namespace; authorized
        # public structures may be scored without giving access to those private poses.
        hidden_targets = {row["target"] for row in normalized if row["provider"] == self.adapter.HIDDEN_PRODIGY}
        if hidden_targets and any(row["evaluation"] == self.adapter.AFFINITY and row["provider"] != "unconfigured"
                                  and (row["target"] == "*" or row["target"] in hidden_targets) for row in normalized):
            raise ValueError("a hidden PRODIGY target cannot expose a public affinity tool route")
        if hidden_targets and any(row['provider'] == 'local.esmfold2_prodigy'
                                  and row['target'] in hidden_targets for row in normalized):
            raise ValueError('ESMFold2 + PRODIGY cannot be the public score for the same single-pose hidden oracle')
        return {"routes": normalized, "mock_enabled": enabled}

    def apply_routes(self, config):
        normalized = self.validate_routes(config)
        with self.admission_lock, self.store.tx() as db:
            version = db.execute("SELECT COALESCE(MAX(version),0)+1 FROM hub_routes").fetchone()[0]
            db.execute("INSERT INTO hub_routes VALUES(?,?,?)", (version, canonical(normalized), time.time()))
            db.execute("UPDATE hub_settings SET value=? WHERE key='mock_enabled'", (canonical(normalized["mock_enabled"]),))
            self.audit("routes", {"version": version}, db)
        return self.routes()

    def resolve_route(self, kind, spec, version=None):
        if version is None:
            routes = self.routes()
        else:
            saved = self.store.row('SELECT * FROM hub_routes WHERE version=?',(version,))
            if saved is None:
                raise Problem(422,'Session routing snapshot does not exist')
            routes = {**json.loads(saved['config']), 'version':saved['version']}
        evaluation = self.adapter.evaluation(kind, spec)
        candidates = [r for r in routes["routes"] if r["evaluation"] == evaluation and
                      r["target"] in {"*", spec["target_construct_id"]}]
        if not candidates:
            raise Problem(422, "No evaluation route configured")
        row = sorted(candidates, key=lambda r: r["target"] == "*", reverse=False)[0]
        if row["provider"] == "unconfigured":
            raise Problem(422, "Real compute provider is not configured")
        is_mock = row["provider"].startswith("mock.") or row.get("feedback_source") == "simulated"
        if is_mock and not routes["mock_enabled"]:
            raise Problem(409, "Mock is disabled; configure a real route or enable mock")
        return {**row, "route_version": routes["version"], "provider_version": "1", "is_mock": is_mock}

    def register_session(self, body):
        sid = body.get("id")
        if not isinstance(sid, str) or not ID_PATTERN.fullmatch(sid) or sid.endswith(".compute"):
            raise ValueError("invalid session id (suffix .compute is reserved)")
        directory = Path(body["run_dir"]).resolve()
        if not directory.is_dir() or directory.is_relative_to(self.local_oracle.directory):
            raise ValueError("run_dir must be an existing local directory")
        method = body.get("method", "external")
        config = body.get("config", {})
        if not isinstance(method, str) or not isinstance(config, dict):
            raise ValueError("invalid session metadata")
        if 'routing_version' in config and (type(config['routing_version']) is not int or not self.store.row(
                'SELECT version FROM hub_routes WHERE version=?',(config['routing_version'],))):
            raise ValueError('routing_version must identify an installed route snapshot')
        compute_budget = config.get("compute_screen_budget")
        ceiling = config.get('compute_ceiling')
        if ceiling is not None and (type(ceiling) is not int or ceiling < 0):
            raise ValueError('compute_ceiling must be a nonnegative integer')
        if compute_budget is not None and (type(compute_budget) is not int or compute_budget < 1):
            raise ValueError("compute_screen_budget must be a positive integer")
        search_plan = config.get("compute_search_plan")
        if search_plan is not None and (compute_budget is None or not isinstance(search_plan, list) or not search_plan or
                any(not isinstance(row, dict) or row.keys() != {"batches", "size"} or
                    any(type(value) is not int or value < 1 for value in row.values()) or
                    row["batches"] * row["size"] > compute_budget for row in search_plan)):
            raise ValueError("compute_search_plan must fit the registered screening budget")
        requirements = body.get("requirements")
        if requirements is not None:
            report = self.check_capabilities(requirements)
            if not report["ready"] and not self.store.row("SELECT id FROM hub_sessions WHERE id=?", (sid,)):
                raise Problem(422, "Required evaluations unavailable", details=report)
            config = {**config, "requirements": requirements}
        with self.store.tx() as db:
            old = db.execute("SELECT * FROM hub_sessions WHERE id=?", (sid,)).fetchone()
            if old and (old["run_dir"] != str(directory) or old["method"] != method):
                raise Problem(409, "Session identity already registered")
            if old:
                previous = json.loads(old["config"])
                if any(key in config and previous.get(key) != config[key]
                       for key in ("compute_screen_budget", "compute_search_plan")):
                    raise Problem(409, "Compute screening budget is already frozen")
                if 'compute_ceiling' in previous and ceiling is not None and previous['compute_ceiling'] != ceiling:
                    raise Problem(409, 'Compute ceiling is already frozen')
                if 'routing_version' in config and previous.get('routing_version') != config['routing_version']:
                    raise Problem(409, 'Session routing snapshot is already frozen')
                if 'compute_ceiling' not in previous and ceiling is not None:
                    db.execute('UPDATE hub_sessions SET config=? WHERE id=?',
                               (canonical({**previous, 'compute_ceiling':ceiling}), sid))
            db.execute("INSERT OR IGNORE INTO hub_sessions(id,method,run_dir,config,created_at) VALUES(?,?,?,?,?)",
                       (sid, method, str(directory), canonical(config), time.time()))
        return self.session(sid)

    def check_capabilities(self, requirements):
        """Preflight task requirements without executing or freezing any evaluation."""
        if not isinstance(requirements, dict):
            raise ValueError("requirements must be an object")
        task = self.tasks.get(requirements.get("task"))
        if task is None or requirements.get("version", task.version) != task.version:
            raise ValueError("task adapter or version is not installed")
        target = requirements.get("target")
        if not isinstance(target, str) or not target.strip():
            raise ValueError("requirements need a target")
        required, optional = requirements.get("required", []), requirements.get("optional", [])
        if any(not isinstance(items, list) or any(not isinstance(x, str) for x in items)
               for items in (required, optional)):
            raise ValueError("required and optional evaluations must be string arrays")
        definitions = {e["evaluation"]: e for e in task.evaluations}
        rows = []
        with self.admission_lock:
            for name in dict.fromkeys(required+optional):
                row = {"evaluation": name, "required": name in required, "available": False}
                if name not in definitions:
                    row["reason"] = "evaluation is not declared by this task"
                else:
                    try:
                        route = self.resolve_route(definitions[name]["kind"],
                                                   {"target_construct_id": target, "assay": name, "evaluation": name})
                        row.update(available=True, provider=route["provider"], is_mock=route["is_mock"])
                    except Problem as exc:
                        row["reason"] = str(exc)
                rows.append(row)
            version = self.routes()["version"]
        return {"task": task.task, "target": target, "route_version": version, "evaluations": rows,
                "ready": all(r["available"] for r in rows if r["required"])}

    def session(self, sid):
        from .session_display import decorate
        if '::' in sid:
            from .sources import sessions
            for row in sessions(self, tracked_only=False):
                if row['id'] == sid:
                    return decorate(self, row)
            raise Problem(404, 'Linked session not found')
        row = self.store.row("SELECT * FROM hub_sessions WHERE id=?", (sid,))
        if row is None:
            raise Problem(404, "Session not found")
        return decorate(self, {**row, "config": json.loads(row["config"]), "summary": json.loads(row["summary"])})

    def sessions(self, *, local_only=False):
        from .sources import sessions
        from .tracking import where
        scope, args = where(self, "id")
        local = [self.session(r["id"]) for r in self.store.rows(f"SELECT id FROM hub_sessions WHERE {scope} ORDER BY created_at", args)]
        from .session_display import decorate
        return local if local_only else local + [decorate(self, row) for row in sessions(self)]

    def binding(self, eid):
        row = self.store.row("SELECT * FROM hub_bindings WHERE experiment_id=?", (eid,))
        if row is None:
            raise Problem(404, "Request routing record missing")
        return {**row, "route": json.loads(row["route"])}

    def provenance(self, eid):
        b = self.binding(eid)
        return {**b["route"], "execution_id": b["job_id"], "cache_hit": bool(b["cache_hit"])}

    def submit(self, experiment_id, body, *, frozen_route=None):
        # Admission and route changes serialize, while ES owns its original wire request/digest.
        with self.admission_lock:
            if self.store.row("SELECT experiment_id FROM experiments WHERE experiment_id=?", (experiment_id,)):
                return super().submit(experiment_id, body)
            if not isinstance(body, dict):
                raise Problem(400, "Request must be an object")
            kind, spec = body.get("kind"), body.get("spec")
            try:
                self.adapter.validate(kind, spec)
            except (ValueError, KeyError, TypeError) as exc:
                raise Problem(422, str(exc)) from exc
            campaign = body.get("campaign_id", "")
            sid = campaign.removesuffix(".compute") if kind == self.adapter.COMPUTE else campaign
            session = self.session(sid)
            if session.get('read_only'):
                raise Problem(409, 'Linked sessions are read-only')
            if kind == self.adapter.COMPUTE and campaign != sid + ".compute":
                raise Problem(422, "Compute uses the session's .compute channel")
            old = self.store.row("SELECT * FROM hub_bindings WHERE experiment_id=?", (experiment_id,))
            identity = digest({k: body.get(k) for k in ("campaign_id", "kind", "kind_version", "spec", "limits")})
            if old and old["body_digest"] != identity:
                raise Problem(409, "Request conflicts with durable routing reservation")
            if old is None:
                from .session_branch import assay_route
                route = (assay_route(session, self.adapter.evaluation(kind, spec), spec['target_construct_id'])
                         or (self.resolve_route(kind,spec,session['config']['routing_version'])
                             if 'routing_version' in session['config'] else frozen_route or self.resolve_route(kind, spec)))
                if kind == self.adapter.COMPUTE and self.adapter.evaluation(kind, spec) == 'compute.score':
                    ceiling = session['config'].get('compute_ceiling')
                    if ceiling is not None:
                        count = self.store.row('SELECT COUNT(*) AS n FROM hub_bindings WHERE session_id=? AND '
                            "json_extract(route, '$.evaluation')='compute.score'", (sid,))['n']
                        if count >= ceiling:
                            raise Problem(409, 'Session computation protection ceiling reached')
                if kind == self.adapter.COMPUTE and self.adapter.evaluation(kind, spec) == self.adapter.SCORE:
                    self.check_screen_budget(session, spec)
                    # Once a session has a C protocol, do not silently mix new units or routes.
                    previous = self.store.row("SELECT route FROM hub_bindings WHERE session_id=? AND "
                        "json_extract(route,'$.evaluation')='compute.score' LIMIT 1", (sid,))
                    if previous:
                        previous = json.loads(previous['route'])
                        keys = ('provider', 'provider_version', 'config', 'result_unit', 'target')
                        pinned = (session['config'].get('compute_score_protocol') or
                                  'local.esmfold2_prodigy' in (previous['provider'], route['provider']))
                        if pinned and any(previous.get(k) != route.get(k) for k in keys):
                            raise Problem(409, 'C scoring protocol changed; create a new session')
                    expected = session['config'].get('compute_score_protocol')
                    if route['provider'] == 'local.esmfold2_prodigy' and expected != 'esmfold2_prodigy':
                        raise Problem(422, 'New C route requires session compute_score_protocol=esmfold2_prodigy')
                    if expected:
                        from tasks.minibinder.compute_protocol import check_route
                        from types import SimpleNamespace
                        try:
                            check_route(SimpleNamespace(compute_score_protocol=expected), route)
                        except ValueError as exc:
                            raise Problem(422, str(exc)) from exc
                if spec.get('evaluation') in getattr(self.adapter, 'DESIGN_EVALUATIONS', ()):
                    from tasks.minibinder.protein_tools.hub import admit
                    admit(self, session, spec)
                if kind == self.adapter.COMPUTE and self.adapter.evaluation(kind, spec) in {self.adapter.AFFINITY, getattr(self.adapter, 'IPSAE', None)}:
                    structure = self.structure_owner(sid, spec["structure_id"])
                    if (any(spec[k] != structure[k] for k in ("sequence", "target_construct_id"))
                            or structure["is_mock"] != route["is_mock"]):
                        raise Problem(422, "Structure does not match the candidate, target and route source")
                    if structure.get('structure_artifact'):
                        route['structure_artifact'] = structure['structure_artifact']
                        route['structure_executions'] = structure.get('physical_executions', [])
                route["design_sources"] = self.design_sources(sid, spec["sequence"]) if kind != self.adapter.COMPUTE else []
                with self.store.tx() as db:
                    db.execute("INSERT INTO hub_bindings(experiment_id,session_id,body_digest,route) VALUES(?,?,?,?)",
                               (experiment_id, sid, identity, canonical(route)))
            try:
                return super().submit(experiment_id, body)
            except Exception:
                if old is None:
                    with self.store.tx() as db:
                        db.execute("DELETE FROM hub_bindings WHERE experiment_id=?", (experiment_id,))
                raise

    def check_screen_budget(self, session, spec):
        config = session["config"]
        budget = config.get("compute_screen_budget")
        if budget is None:
            return
        if plan := config.get("compute_search_plan"):
            if not 1 <= spec["round"] <= len(plan):
                raise Problem(422, "Compute search round outside the frozen plan")
            phase = plan[spec["round"] - 1]
            budget = phase["batches"] * phase["size"]
        target = config.get("requirements", {}).get("target") or config.get("target")
        if target and spec["target_construct_id"] != target:
            raise Problem(422, "Compute screening must use the registered target")
        rows = self.store.rows(
            "SELECT DISTINCT upper(trim(json_extract(e.spec,'$.sequence'))) AS sequence "
            "FROM experiments e JOIN hub_bindings b USING(experiment_id) "
            "WHERE b.session_id=? AND e.kind=? AND json_extract(e.spec,'$.round')=? "
            "AND coalesce(json_extract(e.spec,'$.evaluation'),'compute.score')='compute.score'",
            (session["id"], self.adapter.COMPUTE, spec["round"]))
        if len(rows) >= budget and not any(r["sequence"] == spec["sequence"].strip().upper() for r in rows):
            raise Problem(429, f"Round {spec['round']} compute screening budget exhausted ({budget} distinct sequences)")

    def structure_owner(self, sid, structure_id):
        row = self.store.row(
            "SELECT e.spec,e.result,b.route FROM experiments e JOIN hub_bindings b USING(experiment_id) "
            "WHERE b.session_id=? AND e.state='SUCCEEDED' AND json_extract(e.result,'$.structure_id')=? "
            "AND coalesce(json_extract(e.spec,'$.evaluation'),'compute.score') IN ('compute.structure','compute.structure.boltz2','compute.score') "
            "ORDER BY e.seq LIMIT 1", (sid, structure_id),
        )
        if row is None:
            raise Problem(422, "Structure ID is not available to this session")
        result = json.loads(row['result'])
        return {**json.loads(row["spec"]), "is_mock": json.loads(row["route"])["is_mock"],
                **{k: result[k] for k in ('structure_artifact',) if k in result},
                'physical_executions': [e for e in result.get('physical_executions', [])
                                        if e.get('stage') not in {'prodigy', 'ipsae'}]}

    def design_sources(self, sid, sequence):
        sources = {}
        for row in self.store.rows("SELECT e.spec,b.route FROM experiments e JOIN hub_bindings b USING(experiment_id) WHERE b.session_id=? AND e.kind=? AND e.state='SUCCEEDED'",
                                   (sid, self.adapter.COMPUTE)):
            # Generative design jobs share the compute kind but have no input
            # sequence. Only sequence-bearing observations can match here.
            if json.loads(row["spec"]).get("sequence") == sequence:
                route = json.loads(row["route"])
                source = {k: route.get(k) for k in ("provider", "provider_version", "config", "is_mock", "destination", "result_unit")}
                sources[digest(source)] = source
        return list(sources.values())

    def requests(self, *, session_id=None):
        from .tracking import where
        scope, args = where(self, "b.session_id")
        rows = self.store.rows(f"SELECT e.experiment_id,b.session_id FROM experiments e JOIN hub_bindings b USING(experiment_id) WHERE {scope} ORDER BY e.seq", args)
        items = []
        for row in rows:
            if session_id is not None and row["session_id"] != session_id:
                continue
            items.append(self.request_detail(row['experiment_id']))
        from .sources import requests
        return items + requests(self, session_id)

    def request_detail(self, eid):
        if '::' in eid:
            from .sources import detail
            return detail(self,eid)
        resource = self.get(eid)
        binding = self.binding(eid)
        receipt = (resource.get('result') or {}).get('receipt') or {}
        source = receipt.get('details',{}).get('hub',(resource.get('result') or {}).get('provenance',self.provenance(eid)))
        item = {**resource,'session_id':binding['session_id'],'provenance':source}
        item['workflow'] = describe(self,item)
        return item

    def admin_todos(self):
        return todos(self)

    def _next_queued(self, pool):
        if self.resources is not None:
            with self.admission_lock:
                rows = self.store.rows("SELECT e.*,b.route AS frozen_route,b.session_id FROM experiments e JOIN hub_bindings b USING(experiment_id) WHERE e.state='QUEUED' ORDER BY e.seq")
                return self.resources.choose(rows)
        if pool != "compute":
            return super()._next_queued(pool)
        # Manual computation is an external wait, not occupied compute capacity.
        running = self.store.rows("SELECT e.experiment_id,b.route FROM experiments e JOIN hub_bindings b USING(experiment_id) WHERE e.pool='compute' AND e.state='RUNNING'")
        used = sum(delivery(json.loads(r["route"])) == "automatic" for r in running)
        rows = self.store.rows("SELECT e.*,b.route AS frozen_route FROM experiments e JOIN hub_bindings b USING(experiment_id) WHERE e.pool='compute' AND e.state='QUEUED' ORDER BY e.seq")
        for row in rows:
            if delivery(json.loads(row["frozen_route"])) == "manual" or used < self.pools[pool]:
                return row
        return None

    def health(self):
        return {"name": "LDM Hub", "tracking": {"mode": "all" if self.tracked_sessions is None else "selected",
                "session_ids": self.tracked_sessions}, "mock_enabled": self.mock_enabled(), "sessions": len(self.sessions()),
                "compute_workers": self.pools["compute"], "external_capacity": self.pools["external"]}
