"""Small authenticated client shared by CLI, sessions and Agent tools."""
import json
import os
import ssl
import time
from urllib.request import Request, build_opener, ProxyHandler, HTTPSHandler
from urllib.error import HTTPError, URLError
from .settings import access_token


class SessionStopped(RuntimeError):
    """A managed session received a cooperative stop while awaiting evaluations."""


class HubClient:
    def __init__(self, url, token=None, *, reconnect_seconds=0):
        self.url = url.rstrip("/")
        self.token = token if token is not None else access_token()
        cafile = os.environ.get("LDM_HUB_CA_FILE")
        handlers = [ProxyHandler({})]
        if cafile:
            handlers.append(HTTPSHandler(context=ssl.create_default_context(cafile=cafile)))
        self.opener = build_opener(*handlers)
        self.reconnect_seconds = reconnect_seconds

    def request(self, method, path, body=None):
        headers = {"Accept": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        data = None if body is None else json.dumps(body, allow_nan=False).encode()
        if data is not None:
            headers["Content-Type"] = "application/json"
        deadline = time.monotonic()+self.reconnect_seconds
        replay_safe = method in {"GET", "PUT"} or path == "/api/v1/sessions/register"
        while True:
            try:
                with self.opener.open(Request(self.url+path, data=data, headers=headers, method=method), timeout=30) as resp:
                    text = resp.read().decode("utf-8")
                    return json.loads(text) if "json" in resp.headers.get("Content-Type", "") else text
            except HTTPError as exc:
                text = exc.read().decode("utf-8", errors="replace")
                raise ValueError(f"Hub HTTP {exc.code}: {text}") from exc
            except (URLError, TimeoutError, ConnectionError):
                if not replay_safe or time.monotonic() >= deadline:
                    raise
                time.sleep(min(.5, max(0, deadline-time.monotonic())))


class SimulationTools:
    """Session-local catalog/snapshots; every evaluation goes through Hub HTTP."""
    def __init__(self, path, *, client, session_id, target, schedule, allow_shortlist=False, allow_backups=False):
        from pathlib import Path
        self.path, self.client, self.session_id = Path(path), client, session_id
        self.target, self.schedule, self.allow_shortlist = target, schedule, allow_shortlist
        self.allow_backups = allow_backups
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"candidates": {}, "jobs": {}, "snapshots": {}}
        self.state.setdefault("tool_jobs", {})
        self.state.setdefault('public_job_results', {})

    def __enter__(self):
        return self

    def __exit__(self, *_):
        pass

    def save(self):
        from ldm_tts.engine.run_store import atomic_json_write
        atomic_json_write(self.path, self.state)

    def register(self, candidates):
        from tasks.minibinder.feedback.contracts import canonical_sequence, validate_round
        for row in candidates:
            cid = row["candidate_id"]
            normalized = {"candidate_id": cid, "sequence": canonical_sequence(row["sequence"]),
                          "round": validate_round(row["round"])}
            old = self.state["candidates"].get(cid)
            if old and old != normalized:
                raise ValueError("candidate identity conflict")
            if str(normalized["round"]) in self.state["snapshots"] and old is None:
                raise ValueError("round is frozen")
            self.state["candidates"][cid] = normalized
        self.save()
        return {"candidate_ids": [r["candidate_id"] for r in candidates]}

    def catalog(self, number):
        return [r for r in self.state["candidates"].values() if r["round"] == number]

    def submit(self, candidate_ids):
        from experiment_service.service import digest
        jobs = []
        for cid in dict.fromkeys(candidate_ids):
            row = self.state["candidates"][cid]
            # Each candidate's logical request stays stable on retries; Hub handles physical reuse.
            eid = self.session_id + ".compute." + digest([cid, row])[7:31]
            body = {"campaign_id": self.session_id+".compute", "kind": "minibinder.compute", "kind_version": "1",
                    "spec": {**row, "target_construct_id": self.target}}
            self.client.request("PUT", f"/v1/experiments/{eid}", body)
            self.state["jobs"][eid] = cid
            jobs.append(eid)
        self.save()
        return self.status(jobs)

    def status(self, job_ids):
        if (self.path.parent / "hub-stop.json").exists():
            raise SessionStopped("Hub requested this session to stop")
        jobs = []
        for eid in job_ids:
            if eid in self.state.get('inherited_jobs', {}):
                if eid not in self.state['public_job_results']:
                    raise ValueError('inherited request has no checkpointed result')
                jobs.append(self.state['public_job_results'][eid])
                continue
            if eid not in self.state["jobs"] and eid not in self.state["tool_jobs"]:
                raise ValueError("unknown job in this session")
            resource = self.client.request("GET", f"/v1/experiments/{eid}")
            result = resource.get("result") or {}
            state = resource["state"]
            candidate_id = self.state["jobs"].get(eid) or self.state["tool_jobs"][eid]
            public = {"job_id": eid, "candidate_id": candidate_id,
                      "status": result.get("status", "completed") if state == "SUCCEEDED" else
                                "failed" if state in {"FAILED", "CANCELED"} else "pending",
                      "result_ref": self.client.url+f"/v1/experiments/{eid}"}
            if state == "SUCCEEDED":
                public.update({k: result[k] for k in ("compute_score", "provenance", "execution_id", "structure_id",
                               "artifact_ref", "report_ref", "affinity_prediction", "interface_scores",
                               "physical_executions", "reused_stages", 'unit', 'direction', 'score_protocol',
                               'structure_artifact') if k in result})
                if public["status"] == "unavailable":
                    public["error"] = result.get("reason") or "compute score unavailable"
            elif state in {"FAILED", "CANCELED"}:
                public["error"] = resource.get("failure") or state
            jobs.append(public)
            if public['status'] != 'pending':
                self.state['public_job_results'][eid] = public
        self.save()
        return {"jobs": jobs}

    def frozen(self, number):
        return self.state["snapshots"].get(str(number))

    def training_scores(self, number):
        snapshots = [row for i in range(1, number + 1) if (row := self.frozen(i)) is not None]
        protocol = next((row["configurations"] for row in reversed(snapshots) if row["configurations"]), None)
        return {sequence: score for row in snapshots if row["configurations"] == protocol
                for sequence, score in row["scores"].items()}

    def freeze(self, number, *, selected_ids=None, reservoir_ids=None, candidate_pool=None, allow_repeats=False):
        from experiment_service.service import digest
        old = self.frozen(number)
        if old is not None:
            if selected_ids is not None and [c["candidate_id"] for c in old["candidates"]] != selected_ids:
                raise ValueError("round shortlist is already frozen")
            return old
        candidates = self.catalog(number) if candidate_pool is None else list(candidate_pool)
        if reservoir_ids is not None:
            unique={}
            for row in candidates:
                if row['candidate_id'] in reservoir_ids:
                    unique.setdefault(row['sequence'],row)
            candidates=list(unique.values())
            if len(candidates)<self.schedule.rounds[number-1][1]:
                raise ValueError('accepted research reservoir is smaller than assay quota')
        if selected_ids is not None:
            index = {r["candidate_id"]: r for r in candidates}
            quota = self.schedule.rounds[number-1][1]
            if (len(selected_ids) < quota or (not self.allow_backups and len(selected_ids) != quota)
                    or not set(selected_ids) <= index.keys()):
                raise ValueError("shortlist must match the configured round quota and registered IDs")
            if not allow_repeats and len({index[cid]["sequence"] for cid in selected_ids}) != len(selected_ids):
                raise ValueError("shortlist must match the configured round quota")
            candidates = [index[cid] for cid in selected_ids]
        relevant = [eid for eid, cid in self.state["jobs"].items() if self.state["candidates"][cid]["round"] == number]
        scores, configurations, unavailable = {}, set(), []
        for row in self.status(relevant)["jobs"]:
            if row["status"] == "pending":
                raise ValueError("cannot freeze a round with pending scores")
            if row.get("provenance"):
                p = row["provenance"]
                configurations.add(digest({k: p.get(k) for k in ("provider", "provider_version", "config", "is_mock", "destination", "result_unit")}))
            if row.get("compute_score") is not None:
                scores[self.state["candidates"][row["candidate_id"]]["sequence"]] = row["compute_score"]
            else:
                unavailable.append({k: row[k] for k in ("job_id", "candidate_id", "status", "error") if k in row})
        if len(configurations) > 1:
            raise ValueError("round contains incompatible score configurations; create a new evaluation round")
        result = {"candidates": candidates, "scores": scores, "configurations": sorted(configurations),
                  "unavailable": unavailable}
        self.state["snapshots"][str(number)] = result
        self.save()
        return result

    def accounting(self):
        rows = self.client.request("GET", f"/api/v1/requests?session_id={self.session_id}")["items"]
        compute = [r for r in rows if r["kind"] == "minibinder.compute"
                   and r["spec"].get("evaluation", "compute.score") == "compute.score"]
        executed = [r for r in compute if r["provenance"]["execution_id"] and not r["provenance"]["cache_hit"]
                    and r["state"] in {"SUCCEEDED", "FAILED"}]
        predictions = {stage["id"]: stage["elapsed_s"] for row in executed
                       for stage in (row.get("result") or {}).get("physical_executions", [])
                       if stage["stage"] == "esmfold2" and "esmfold2" not in row["result"].get("reused_stages", [])}
        return {"logical_requests": len(compute), "cache_hits": sum(r["provenance"]["cache_hit"] for r in compute),
                "executions": len({r["provenance"]["execution_id"] for r in executed}),
                "gpu_hours": sum(predictions.values()) / 3600}

    def dispatch(self, name, arguments):
        if name == "register_candidates":
            return self.register(arguments["candidates"])
        if name in {"simulate_binding", "predict_complex", "predict_affinity", 'score_ipsae'}:
            from uuid import uuid4

            if name in {"predict_affinity", 'score_ipsae'}:
                payload = {"structure_ids": arguments["structure_ids"]}
            else:
                payload = {"candidates": [self.state["candidates"][cid] for cid in arguments["candidate_ids"]]}
                if name == 'predict_complex' and 'model' in arguments:
                    payload['model'] = arguments['model']
            result = self.client.request("PUT", "/api/v1/tool-requests/tool-" + uuid4().hex,
                                         {"session_id": self.session_id, "tool": name, "arguments": payload})
            known = self.state["jobs" if name == "simulate_binding" else "tool_jobs"]
            for row in result["jobs"]:
                if row["admitted"]:
                    known[row["job_id"]] = row["candidate_id"]
            self.save()
            return {"request_id": result["id"], "jobs": result["jobs"]}
        if name == "simulation_status":
            return self.status(arguments["job_ids"])
        if name == "submit_designs" and self.allow_shortlist:
            self.freeze(arguments["round"], selected_ids=arguments["candidate_ids"])
            return {"status": "accepted", "candidate_ids": arguments["candidate_ids"]}
        raise ValueError("unknown tool")
