"""Run or resume one deterministic tool-only experiment in its own directory."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from collections import deque
import csv
import json
import math
import os
from pathlib import Path
import time
import traceback

from tasks.antibody.core.absolut_oracle import AbsolutOracle
from tasks.antibody.tools.structure_design.common import load_json, sha256
from tasks.antibody_rfd3.core.sequence_design import validate_sequence

from .generators import Generator, METHODS


CONFIG = Path(__file__).with_name("config.json")
ROOT = Path("/Aidata/shared/ldm/antibody-poc")
ANTIGEN = "1N8Z_C"


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def bootstrap(bank):
    data = load_json(bank)
    if data["antigen"] != ANTIGEN or data["oracle"].lower() != "absolut":
        raise ValueError("Wrong shared initialization bank")
    rows = [{"sequence": validate_sequence(c["sequence"]), "energy": float(score), "bank_index": i}
            for i, (c, score) in enumerate(zip(data["candidates"], data["expected_scores"], strict=True))]
    if len(rows) != 16 or len({r["sequence"] for r in rows}) != 16 or not all(
        math.isfinite(r["energy"]) for r in rows
    ):
        raise ValueError("Expected 16 unique scored initialization sequences")
    return rows


def round_input(history, round_number):
    parent = min(history, key=lambda row: row["energy"])
    anchors = [1, 2] if round_number % 2 else [10, 11]
    return {"history": history, "parent": parent["sequence"], "anchors": anchors,
            "anchor_amino_acids": [parent["sequence"][i - 1] for i in anchors]}


def compatible(sequence, parent, anchors):
    try:
        validate_sequence(sequence)
    except ValueError:
        return False
    return all(sequence[index - 1] == parent[index - 1] for index in anchors)


def draw(generator, directory, rule, maximum, seed):
    manifest = directory / "proposals.json"
    request = {"parent": rule["parent"], "anchors": rule["anchors"], "count": maximum, "seed": seed}
    if manifest.is_file():
        record = load_json(manifest)
        if record["request"] != request:
            raise ValueError("Stored proposals do not match the deterministic request")
        return record
    directory.mkdir(parents=True, exist_ok=True)
    # Incomplete attempts have their own paths, so a retry cannot overwrite logs.
    attempts = directory / "attempts"
    attempts.mkdir(exist_ok=True)
    attempt = attempts / f"{len(list(attempts.iterdir())):03}"
    attempt.mkdir()
    atomic(attempt / "request.json", request)
    start = time.monotonic()
    try:
        rows = generator.propose(attempt, rule["parent"], rule["anchors"], maximum, seed)
        if len(rows) != maximum:
            raise ValueError(f"Returned {len(rows)} of {maximum} requested proposals")
        for row in rows:
            if row["artifact"] is not None:
                row["artifact"] = str(attempt / row["artifact"])
        record = {"request": request, "status": "succeeded", "rows": rows}
    except Exception as exc:
        (attempt / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        record = {"request": request, "status": "failed", "rows": [],
                  "error": str(exc), "error_log": str(attempt / "error.log")}
    record["seconds"] = time.monotonic() - start
    record["gpu"] = getattr(generator, "gpu", None)
    atomic(manifest, record)
    return record


def score(root, path, timeout, candidate, binary_hash):
    return score_group(root, path, timeout, [candidate], binary_hash)[0]


def score_group(root, path, timeout, candidates, binary_hash):
    sequences = [c["sequence"] for c in candidates]
    oracle = AbsolutOracle(path, [path], root, timeout=timeout)
    try:
        prior = sorted(root.glob("*/result.json"))
        if len(prior) > 1:
            raise ValueError("More than one result exists for this scoring group")
        receipt = load_json(prior[0]) if prior else oracle.evaluate(sequences, ANTIGEN)
        scores = receipt_scores(receipt, binary_hash)
        if list(scores) != sequences:
            raise ValueError("Absolut receipt differs from the scoring request")
        return [dict(c, status="succeeded", energy=scores[c["sequence"]],
                     oracle_receipt=str(Path(receipt["run_dir"]) / "result.json")) for c in candidates]
    except Exception as exc:
        return [dict(c, status="failed", error=str(exc), oracle_directory=str(root)) for c in candidates]


def receipt_scores(receipt, binary_hash):
    if (receipt["antigen"] != ANTIGEN or receipt["oracle"] != "Absolut" or
        receipt["binary_sha256"] != binary_hash):
        raise ValueError("Invalid or inconsistent Absolut receipt")
    results = receipt["results"]
    scores = {r["sequence"]: r["absolut_energy"] for r in results}
    if len(scores) != len(results) or not all(math.isfinite(v) for v in scores.values()):
        raise ValueError("Duplicate or invalid energies in the Absolut receipt")
    raw = Path(receipt["run_dir"]) / f"{ANTIGEN}FinalBindings_Process_1_Of_1.txt"
    with raw.open() as stream:
        next(stream)
        minima = {}
        for row in csv.DictReader(stream, delimiter="\t"):
            seq, energy = row["CDR3"], float(row["Energy"])
            if seq not in scores or not math.isfinite(energy):
                raise ValueError("Absolut raw rows do not match the submitted candidates")
            minima[seq] = min(minima.get(seq, math.inf), energy)
    if minima != scores:
        raise ValueError("Absolut raw rows do not match the recorded energy")
    return scores


def collect_scores(directory, oracle_path, timeout, binary_hash, chunk):
    output = {}
    missing = []
    checked = {}
    for item in chunk:
        proposal = item["proposal"]
        saved = directory / "scores" / f"{proposal:03}.json"
        if not saved.exists():
            missing.append(item)
            continue
        result = load_json(saved)
        if result["sequence"] != item["sequence"]:
            raise ValueError("Existing score sequence does not match its proposal")
        if result["status"] == "succeeded":
            source = result["oracle_receipt"]
            if source not in checked:
                checked[source] = receipt_scores(load_json(source), binary_hash)
            if checked[source].get(item["sequence"]) != result["energy"]:
                raise ValueError("Existing score does not match its Absolut receipt")
        output[proposal] = result
    if missing:
        oracle_root = directory / "oracle" / f"group-{chunk[0]['proposal']:03}"
        prior = list(oracle_root.glob("*/result.json"))
        if len(missing) != len(chunk) and prior:
            source, = prior
            existing = receipt_scores(load_json(source), binary_hash)
            fresh = [dict(c, status="succeeded", energy=existing[c["sequence"]],
                          oracle_receipt=str(source)) for c in missing]
        else:
            fresh = score_group(oracle_root, oracle_path, timeout, missing, binary_hash)
        if any(r["status"] == "failed" for r in fresh) and len(missing) > 1:
            fresh = [score(directory / "oracle" / f"{c['proposal']:03}", oracle_path,
                           timeout, c, binary_hash) for c in missing]
        for row in fresh:
            atomic(directory / "scores" / f"{row['proposal']:03}.json", row)
            output[row["proposal"]] = row
    return [output[item["proposal"]] for item in chunk]


PAUSED = 75


def run(root, output, method, seed, stage, gpu, config, stop_after_batch=None,
        *, score_pool=None, paused=lambda: False, wait_gpu=lambda: True):
    oracle_path = (root / config["oracle_bundle"]).resolve()
    oracle = AbsolutOracle(oracle_path, [oracle_path], output / "oracle")
    _, structure, resources = oracle.preflight(ANTIGEN, require_cache=True)
    binary_hash = sha256(oracle.binary)
    bank = (root / config["seed_bank"]).resolve()
    history = bootstrap(bank)
    protocol = {"method": method, "seed": seed, "stage": stage, "gpu": gpu,
                "workspace": str(root), "antigen": ANTIGEN, "binary_sha256": binary_hash,
                "assets": [str(path) for path in (structure, *resources)], "bank_sha256": sha256(bank),
                "budget": config["stages"][stage], "config": config}
    protocol_file = output / "protocol.json"
    if protocol_file.exists():
        recorded = load_json(protocol_file)
        if dict(recorded, gpu=gpu) != protocol:
            raise ValueError("Output directory belongs to a different configuration")
        protocol = recorded
    else:
        atomic(protocol_file, protocol)
    generator = None
    online = []
    attempts = []
    reports = []
    budget = protocol["budget"]
    allow_short = budget.get("allow_short", False)
    for number in range(1, budget["rounds"] + 1):
        directory = output / f"batch-{number:02}"
        rule = round_input(history, number)
        path = directory / "input.json"
        if path.exists() and load_json(path) != rule:
            raise ValueError("Recorded round history disagrees with completed evaluations")
        atomic(path, rule)
        seen = {r["sequence"] for r in history} | {r["sequence"] for r in attempts}
        finished = []
        consumed = 0
        rejections = {"duplicate": 0, "invalid_or_anchor": 0, "unused_after_limit": 0}
        seconds = 0
        errors = []
        draw_index = 0
        pending = deque()
        reserved = 0
        first_attempt = len(attempts)
        generation_failed = False

        def progress():
            return len(attempts) - first_attempt if allow_short else len(finished)

        def settle(block=False):
            nonlocal reserved
            while pending and (block or pending[0][0].done()):
                future, size = pending.popleft()
                reserved -= size
                for result in future.result():
                    attempts.append(result)
                    if result["status"] == "succeeded":
                        finished.append(result)
                    else:
                        errors.append(result["error"])

        context = nullcontext(score_pool) if score_pool else ThreadPoolExecutor(max_workers=2)
        with context as workers:
            while progress() < budget["scores"] and consumed < budget["cap"]:
                settle()
                if progress() == budget["scores"]:
                    break
                if paused():
                    settle(block=True)
                    return PAUSED
                proposal_dir = directory / "proposals" / f"{draw_index:03}"
                cached = proposal_dir / "proposals.json"
                if generator is None and not cached.exists():
                    generator = Generator(method, root, gpu, config)
                remaining = budget["scores"] - progress()
                available = budget["cap"] - consumed
                count = (load_json(cached)["request"]["count"] if cached.exists()
                         else generator.size(min(remaining, available), available))
                guaranteed = max(0, remaining - reserved)
                if pending and (not guaranteed or (not cached.exists() and
                        count != generator.size(min(guaranteed, available), available))):
                    settle(block=True)
                    continue
                if count > available:
                    raise ValueError("Stored proposal request exceeds current round budget")
                if not cached.exists() and method != "mutate_h3" and not wait_gpu():
                    settle(block=True)
                    return PAUSED
                proposal_seed = seed * 100_000 + number * 1_000 + draw_index + 1
                record = draw(generator, proposal_dir, rule, count, proposal_seed)
                if paused():
                    settle(block=True)
                    return PAUSED
                draw_index += 1
                consumed += count
                seconds += record["seconds"]
                if record["status"] == "failed":
                    errors.append(record["error"])
                    generation_failed = True
                    break
                if count > guaranteed:
                    settle(block=True)
                    guaranteed = budget["scores"] - progress()
                items = []
                for offset, candidate in enumerate(record["rows"]):
                    if len(items) == guaranteed:
                        rejections["unused_after_limit"] += count - offset
                        break
                    sequence = candidate["sequence"]
                    if not compatible(sequence, rule["parent"], rule["anchors"]):
                        rejections["invalid_or_anchor"] += 1
                    elif sequence in seen:
                        rejections["duplicate"] += 1
                    else:
                        seen.add(sequence)
                        number_in_batch = consumed - count + offset + 1
                        items.append(dict(candidate, batch=number, proposal=number_in_batch,
                                          parent=rule["parent"], anchors=rule["anchors"]))

                for i in range(0, len(items), 4):
                    chunk = items[i:i + 4]
                    future = workers.submit(collect_scores, directory, oracle_path, oracle.timeout,
                                            binary_hash, chunk)
                    pending.append((future, len(chunk)))
                    reserved += len(chunk)
                if score_pool is None:
                    settle(block=True)
                if method == "boltzgen" and rejections["invalid_or_anchor"]:
                    errors.append("BoltzGen did not enforce all fixed anchor identities")
                    generation_failed = True
                    break
            settle(block=True)
        if paused() and progress() < budget["scores"] and consumed < budget["cap"]:
            return PAUSED
        online.extend(finished)
        history.extend(finished)
        complete = len(finished) == budget["scores"] and not generation_failed
        short = allow_short and not complete and not generation_failed
        batch_status = "complete" if complete else "short" if short else "incomplete"
        reason = None if complete else errors[-1] if errors else "proposal budget exhausted"
        report = {"batch": number, "parent": rule["parent"], "anchors": rule["anchors"],
                  "proposed": consumed, "evaluated": len(finished), "rejections": rejections,
                  "status": batch_status, "generation_seconds": seconds,
                  "errors": errors, "reason": reason}
        atomic(directory / "summary.json", report)
        reports.append(report)
        summary = {"protocol": protocol, "batches": reports, "evaluations": online,
                   "attempt_count": len(attempts), "status": "incomplete" if not (complete or short) else
                   "complete" if number == budget["rounds"] else "running"}
        atomic(output / "summary.json", summary)
        log = report if score_pool is None else dict(report, method=method, seed=seed, gpu=gpu)
        print(json.dumps(log), flush=True)
        if not (complete or short):
            return 2
        if number == stop_after_batch:
            return 0
    return 0


def main():
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--seed", type=int, choices=(42, 43), required=True)
    parser.add_argument("--stage", choices=("smoke", "pilot", "formal"), required=True)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--stop-after-batch", type=int, choices=range(1, 8))
    args = parser.parse_args()
    os.sched_setaffinity(0, set(sorted(os.sched_getaffinity(0))[:2]))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "2"
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output / ".lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            parser.error("Another process is using this output directory")
        return run(args.root.resolve(), output, args.method, args.seed, args.stage, args.gpu,
                   load_json(args.config), args.stop_after_batch)


if __name__ == "__main__":
    raise SystemExit(main())
