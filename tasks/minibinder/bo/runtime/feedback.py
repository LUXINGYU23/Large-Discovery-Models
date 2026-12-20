"""Submit sequences to Hub-owned structure and assay execution."""

import json
import math
import time
from threading import Lock
from urllib.parse import quote

from experiment_service.service import digest
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.hub.client import HubClient, SessionStopped
from tasks.minibinder.bo.modeling.features import load_features
from tasks.minibinder.core.protocol import canonical_sequence
from tasks.minibinder.hub_adapter import requirements
from tasks.minibinder.bo.contracts import Row


class StructureFeedback:
    def __init__(self, args, schedule, client=None):
        self.args = args
        self.client = client or HubClient(args.hub_url, reconnect_seconds=10)
        self.routes = {}
        config = self.client.request("GET", "/api/v1/routes")
        from tasks.minibinder.session_adapter import metadata
        from ldm_tts.hub.session_branch import assay_route
        self.session_metadata = metadata(args.out_dir)
        for evaluation in ("compute.score", *dict.fromkeys(a for a, _ in schedule.rounds)):
            manual = assay_route({'config': self.session_metadata}, evaluation, args.target_construct)
            if manual:
                self.routes[evaluation] = manual
                continue
            matches = [r for r in config["routes"] if r["target"] == args.target_construct
                       and r["evaluation"] == evaluation]
            providers = {"local.ipsae", "local.structure", 'local.esmfold2_prodigy'} if evaluation == "compute.score" else {
                "mock.prodigy", "mock.boltz_prodigy_worst", "mock.boltz_prodigy_weighted"}
            if len(matches) != 1 or matches[0]["provider"] not in providers:
                raise ValueError(f"expected an installed {evaluation} structure route for {args.target_construct}")
            route = matches[0]
            if evaluation == 'compute.score':
                from tasks.minibinder.compute_protocol import check_route
                check_route(args, route)
            if evaluation != "compute.score" and route["config"].get("seed") != args.seed:
                raise ValueError("PRODIGY assay route seed differs from the experiment seed")
            self.routes[evaluation] = route
        # Public computation and private Boltz ensembles have independent protocols.
        # B and Q must nevertheless share one private scoring protocol.
        fingerprints = {self.routes['compute.score']['config'].get('fingerprint')}
        assays = [r for name, r in self.routes.items() if name != 'compute.score' and r['delivery'] != 'manual']
        protocols = {(r['provider'], r['config'].get('fingerprint')) for r in assays}
        if (None in fingerprints or len(protocols) > 1
                or any(fp is None for _, fp in protocols)
                or assays and not config.get('mock_enabled')):
            raise ValueError('expected enabled assays sharing one private scoring protocol')
        if any(r['provider'] == 'mock.prodigy' and r['config']['fingerprint'] not in fingerprints for r in assays):
            raise ValueError('single-structure PRODIGY must share the public structure protocol')
        self.rows = []
        self.structure_ids = {}
        ids, seen = set(), set()
        for item in json.loads(args.candidates.read_text(encoding="utf-8")):
            cid, number, seq = item["candidate_id"], item.get("round", 1), canonical_sequence(item["sequence"])
            if (not isinstance(cid, str) or not cid.strip() or (number, cid) in ids or (number, seq) in seen
                    or type(number) is not int or not 1 <= number <= len(schedule.rounds)):
                raise ValueError("panel requires valid rounds and unique IDs and sequences within each round")
            # Historical references are optional. Hub owns prediction for new sequences.
            if item.get("experiment_id"):
                original = self.detail(item["experiment_id"])
                spec, provenance = original["spec"], original["provenance"]
                structure = (original.get("result") or {}).get("structure_id")
                if (original["state"] != "SUCCEEDED" or spec["sequence"] != seq
                    or spec["candidate_id"] != cid or spec["target_construct_id"] != args.target_construct
                    or provenance["evaluation"] not in {"compute.score", "compute.structure"}
                    or provenance["provider"] not in {"local.ipsae", "local.structure", 'local.esmfold2_prodigy'}
                    or provenance["config"].get("fingerprint") not in fingerprints or not structure
                        or structure != item["structure_id"]):
                    raise ValueError(f"registered complex does not match the panel for {cid}")
                self.structure_ids[seq] = structure
            self.rows.append(Row(cid, seq, number, None))
            ids.add((number, cid))
            seen.add((number, seq))
        if not self.rows:
            raise ValueError("provide at least one initial sequence")
        if getattr(args, "bo_search", "panel") == "panel":
            for number, (_, quota) in enumerate(schedule.rounds, 1):
                if sum(r.round == number for r in self.rows) < quota:
                    raise ValueError(f"registered panel cannot fill round {number}")
        self.features, _ = load_features(args.features, {r.sequence for r in self.rows})
        receipts_path = args.out_dir / 'hub-readouts.json'
        self.receipts = (json.loads(receipts_path.read_text(encoding='utf-8'))
                         if receipts_path.exists() else [])
        self.receipt_lock = Lock()

    def begin_round(self, number):
        self.number = number
        self.by_sequence = {r.sequence: r for r in self.rows if r.round == number}

    def detail(self, eid):
        return self.client.request("GET", "/api/v1/requests/" + quote(eid, safe=""))

    def register(self, settings, schedule):
        self.client.request("POST", "/api/v1/sessions/register", {
            "id": self.args.campaign_id, "method": "sequence_bo", "run_dir": str(self.args.out_dir.resolve()),
            "config": {**settings, 'protein_design_budget': getattr(self.args, 'protein_design_budget', 0),
                       'protein_design_backends': getattr(self.args, 'protein_design_backends', []),
                       **self.session_metadata},
            "requirements": requirements(self.args.target_construct, schedule, compute=True)})

    def _row(self, sequence):
        # A resumed request has a frozen ID but may have no row in the initial panel.
        if sequence not in self.by_sequence:
            self.by_sequence[sequence] = Row("bo-" + digest(sequence)[7:31], sequence, self.number, None)
        return self.by_sequence[sequence]

    def submit(self, sequence, evaluation):
        if (self.args.out_dir / "hub-stop.json").exists():
            raise SessionStopped("Hub requested this session to stop")
        sequence = canonical_sequence(sequence)
        row = self._row(sequence)
        compute = evaluation == "compute.score"
        sid = self.args.campaign_id
        spec = {**row.panel_row(), "target_construct_id": self.args.target_construct}
        if not compute:
            spec["assay"] = evaluation
        eid = sid + ".bo." + digest([evaluation, spec])[7:31]
        body = {"campaign_id": sid + ".compute" if compute else sid,
                "kind": "minibinder.compute" if compute else "minibinder.assay", "kind_version": "1", "spec": spec}
        self.client.request("PUT", "/v1/experiments/" + eid, body)
        if log := getattr(self.args, "bo_event_log", None):
            log("request_submitted", request_id=eid, candidate_id=row.candidate_id, sequence=sequence,
                evaluation=evaluation, round=self.number)
        return eid

    def collect(self, eid, sequence, evaluation):
        compute = evaluation == "compute.score"
        deadline = time.monotonic() + self.args.simulation_wait_seconds
        while True:
            if (self.args.out_dir / "hub-stop.json").exists():
                raise SessionStopped("Hub requested this session to stop")
            record = self.detail(eid)
            if record["state"] in {"SUCCEEDED", "FAILED", "CANCELED"}:
                break
            if time.monotonic() >= deadline:
                raise TimeoutError(f"Hub request {eid} remains {record['state']}")
            time.sleep(0.5)
        route, expected = record["provenance"], self.routes[evaluation]
        if any(route.get(key) != expected.get(key) for key in ("provider", "config", "target", "evaluation")):
            raise ValueError(f"Hub scoring route changed for {eid}")
        result = record.get("result") or {}
        receipt = result.get("receipt") or {}
        row = self._row(sequence)
        entry = {"id": eid, "candidate_id": row.candidate_id,
                              "round": row.round, "evaluation": evaluation,
                              "state": record["state"], "provider": route["provider"],
                              "execution_id": route.get("execution_id"), "cache_hit": route.get("cache_hit"),
                              "failure": record.get("failure"), "outcome": receipt.get("outcome")}
        entry.update(accepted_at=record.get("accepted_at"), started_at=record.get("started_at"),
                     finished_at=record.get("finished_at"), sequence=sequence,
                     execution_elapsed_s=result.get("elapsed_s"),
                     compute_score=result.get("compute_score") if compute else None)
        if compute:
            entry.update(unit=result.get('unit', route.get('result_unit')),
                         score_protocol=result.get('score_protocol'), compute_protocol=route)
        with self.receipt_lock:
            self.receipts = [r for r in self.receipts if r['id'] != eid] + [entry]
            atomic_json_write(self.args.out_dir / "hub-readouts.json", self.receipts)
        if log := getattr(self.args, "bo_event_log", None):
            log("request_completed", request_id=eid, **entry)
        if record["state"] != "SUCCEEDED":
            return None
        if compute:
            score = result.get("compute_score")
            structure = result.get("structure_id")
            if (not structure or sequence in self.structure_ids and structure != self.structure_ids[sequence]
                    or score is None or not math.isfinite(score)):
                raise ValueError(f"invalid public compute result for {eid}")
            if route['provider'] == 'local.esmfold2_prodigy':
                from tasks.minibinder.compute_protocol import pkd, PROTOCOLS, AFFINITY
                if (result.get('unit') != 'pKd' or result.get('direction') != 'maximize'
                        or result.get('score_protocol') != PROTOCOLS[AFFINITY]['version']
                        or not math.isclose(score, pkd(result.get('affinity_prediction', {}).get('kd_molar')), abs_tol=1e-10)):
                    raise ValueError(f'invalid ESMFold2 + PRODIGY pKd result for {eid}')
            self.structure_ids[sequence] = structure
            return score
        return receipt["measurement"] if receipt.get("outcome") == "valid" else None

    def compute(self, sequence):
        return self.collect(self.submit(sequence, "compute.score"), sequence, "compute.score")

    def measurements(self, sequences, assay):
        jobs = [self.submit(sequence, assay) for sequence in sequences]
        return [self.collect(eid, seq, assay) for eid, seq in zip(jobs, sequences)]
