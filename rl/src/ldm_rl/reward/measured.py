"""Measured attribution and group closure (plan equations 8–10)."""
from __future__ import annotations

import json
import math
import threading
from collections import Counter
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import asdict, field, make_dataclass
from pathlib import Path

from ldm_rl._util import atomic_write, read_json
from ldm_rl.cases.scorer import ScorerInfraError, scorer_dispatch_hook

from .types import Reward

_PENDING = ("unknown", "pending", "infra_error", "not_started")
_RETRYABLE = ("infra_error", "not_started")
GroupClose = make_dataclass("GroupClose", [
    ("run_id", str), ("snapshot_id", str), ("group_id", str), ("C_t", list[str]), ("X_t", list[str]),
    ("selector_config", dict), ("receipts", dict[str, dict], field(default_factory=dict)),
    ("Y_t", dict[str, float], field(default_factory=dict)), ("status", str, "pending"),
    ("failure_reward", float, 0.0), ("y_std", float | None, None), ("scorer", dict | None, None),
], namespace={"__module__": __name__})


def _positions(ep: dict) -> list[str]:
    return [] if ep["status"] != "ok" else [p["canonical_id"] for p in ep["admission"] if p.get("canonical_id") is not None and p.get("reason") is None]

def _phi(value: float, utility: str, incumbent: float | None) -> float:
    if utility != "improvement_over_incumbent":
        raise ValueError(f"unknown utility: {utility}")
    if incumbent is None:
        raise ValueError("improvement_over_incumbent requires an incumbent")
    return max(float(value) - incumbent, 0.0)

def _all_terminal(close: GroupClose) -> bool:
    return (
        all(close.receipts.get(c, {}).get("status", "not_started") not in _PENDING for c in close.X_t)
        and all(r.get("status") not in _PENDING for r in close.receipts.values())
    )


def _infra_receipt(exc: ScorerInfraError) -> dict:
    extra = {k: v for k in ("sandbox_id", "job_id") if (v := getattr(exc, k, None)) is not None}
    status = "unknown" if getattr(exc, "ambiguous", False) else "infra_error"
    return {"status": status, "error": f"{type(exc).__name__}: {exc}", **extra}


def close_group(
    snapshot: dict,
    eps: list[dict],
    *,
    select: Callable[[list[str]], list[str]],
    evaluate: Callable[[str], dict],
    k: int,
    remaining: int,
    max_workers: int = 1,
    on_update: Callable[[GroupClose], None] | None = None,
    defer_dispatch_mark: bool = False,
) -> GroupClose:
    """Close a group with single-writer persistence, bounded parallelism, and anti-double-scoring."""
    path = Path(snapshot["data_root"]) / "groups" / snapshot["run_id"] / snapshot["snapshot_id"] / snapshot["group_id"] / "close.json"
    existing = path.exists()
    close = GroupClose(**read_json(path)) if existing else GroupClose(
        snapshot["run_id"], snapshot["snapshot_id"], snapshot["group_id"],
        list(dict.fromkeys(c for ep in eps for c in _positions(ep))), [], snapshot["selector_config"],
        failure_reward=snapshot.get("failure_reward", 0.0), y_std=snapshot.get("y_std"), scorer=snapshot.get("scorer"),
    )
    write_lock = threading.Lock()

    def save() -> None:
        with write_lock:
            atomic_write(path, json.dumps(asdict(close), ensure_ascii=False, indent=2) + "\n")
            if on_update is not None:
                on_update(close)

    def _mark_unknown(cand: str, info: dict | None = None) -> None:
        entry: dict = {"status": "unknown"}
        if isinstance(info, dict):
            for k in ("sandbox_id", "job_id"):
                if info.get(k) is not None:
                    entry[k] = info[k]
        with write_lock:
            close.receipts[cand] = entry
            atomic_write(path, json.dumps(asdict(close), ensure_ascii=False, indent=2) + "\n")
            if on_update is not None:
                on_update(close)

    def _run_eval(cand: str) -> dict:
        if defer_dispatch_mark:
            with scorer_dispatch_hook(lambda info: _mark_unknown(cand, info)):
                return evaluate(cand)
        _mark_unknown(cand)
        with scorer_dispatch_hook(lambda info: _mark_unknown(cand, info)):
            return evaluate(cand)

    if existing:
        if close.status != "pending":
            return close
        if _all_terminal(close):
            close.status = "complete"
            save()
            return close
        candidates = [c for c in close.X_t if close.receipts.get(c, {}).get("status", "not_started") in _RETRYABLE]
        if not candidates:
            return close
    else:
        if remaining < k:
            close.status = "insufficient_budget"
            save()
            return close
        close.X_t = list(select(close.C_t))
        if len(close.X_t) > k or len(set(close.X_t)) != len(close.X_t) or set(close.X_t) - set(close.C_t):
            raise ValueError("selector must return at most k distinct candidates from the pool")
        if not close.X_t:
            close.receipts = {}
            close.status = "complete"
            save()
            return close
        close.receipts = {c: {"status": "not_started"} for c in close.X_t}
        save()
        candidates = list(close.X_t)

    workers = max(1, int(max_workers))
    first_err: ScorerInfraError | None = None
    fatal: BaseException | None = None

    if workers == 1 or len(candidates) == 1:
        for cand in candidates:
            try:
                receipt = _run_eval(cand)
            except ScorerInfraError as exc:
                with write_lock:
                    close.receipts[cand] = _infra_receipt(exc)
                first_err = first_err or exc
                save()
                continue
            except Exception as exc:  # noqa: BLE001
                receipt = {"status": "unknown", "error": f"{type(exc).__name__}: {exc}"}
            with write_lock:
                close.receipts[cand] = receipt
                if receipt["status"] in ("ok", "succeeded"):
                    close.Y_t[cand] = float(receipt["utility"])
            save()
    else:
        pending_iter = iter(candidates)
        in_flight: dict = {}

        def _dispatch(pool: ThreadPoolExecutor) -> None:
            while len(in_flight) < workers and first_err is None and fatal is None:
                try:
                    cand = next(pending_iter)
                except StopIteration:
                    return
                if not defer_dispatch_mark:
                    _mark_unknown(cand)
                in_flight[pool.submit(_run_eval, cand)] = cand

        with ThreadPoolExecutor(max_workers=min(workers, len(candidates))) as pool:
            _dispatch(pool)
            while in_flight:
                done, _ = wait(in_flight, return_when=FIRST_COMPLETED)
                for fut in done:
                    cand = in_flight.pop(fut)
                    try:
                        receipt = fut.result()
                    except ScorerInfraError as exc:
                        with write_lock:
                            close.receipts[cand] = _infra_receipt(exc)
                        first_err = first_err or exc
                        save()
                        continue
                    except Exception as exc:  # noqa: BLE001
                        receipt = {"status": "unknown", "error": f"{type(exc).__name__}: {exc}"}
                    except BaseException as exc:  # noqa: BLE001
                        fatal = fatal or exc
                        continue
                    with write_lock:
                        close.receipts[cand] = receipt
                        if receipt["status"] in ("ok", "succeeded"):
                            close.Y_t[cand] = float(receipt["utility"])
                    save()
                _dispatch(pool)

    if fatal is not None:
        raise fatal
    if first_err is not None:
        raise first_err
    if _all_terminal(close):
        close.status = "complete"
    save()
    return close

def reward_measured(eps: list[dict], close: GroupClose, *, utility: str, incumbent: float | None) -> list[Reward]:
    """Compute position-weighted rewards and check conservation once settled."""
    positions = [_positions(ep) for ep in eps]
    counts = Counter(c for path in positions for c in path)
    if missing := close.Y_t.keys() - counts.keys():
        raise ValueError(f"measured candidates without admitted positions: {sorted(missing)}")
    if utility != "improvement_over_incumbent":
        raise ValueError(f"unknown utility: {utility}")
    rewards = []
    for ep, path in zip(eps, positions, strict=True):
        if ep["status"] == "infra_failure":
            continue
        if ep["status"] == "policy_failure":
            status, value = "episode_not_ok", close.failure_reward
        elif close.status != "complete":
            status, value = "pending", None
        elif not any(c in close.Y_t for c in path):
            status, value = "no_measurement", 0.0
        else:
            status, value = "ok", sum(_phi(close.Y_t[c], utility, incumbent) / counts[c] for c in path if c in close.Y_t)
        rewards.append(Reward(ep["episode_id"], ep["rollout_id"], close.snapshot_id, close.group_id, "measured_attribution",
                              value, status, 0, 0, utility, incumbent, close.y_std))
    if close.status == "complete":
        check_conservation(rewards, close)
    return rewards

def check_conservation(rewards: list[Reward], close: GroupClose) -> None:
    """Check equation 10 on equation 9 rewards, excluding policy failure penalties."""
    measured = [r for r in rewards if r.type == "measured_attribution"]
    if close.status != "complete" or any(r.status == "pending" for r in measured):
        raise ValueError("cannot check conservation while receipts are pending")
    if missing := close.Y_t.keys() - set(close.C_t):
        raise ValueError(f"measured candidates without admitted positions: {sorted(missing)}")
    attributed = [r for r in measured if r.status in ("ok", "no_measurement")]
    if not attributed:
        if close.Y_t:
            raise ValueError("measured candidates without rewarded episodes")
        return
    expected = math.fsum(_phi(v, attributed[0].utility, attributed[0].incumbent) for v in close.Y_t.values())
    actual = math.fsum(r.value for r in attributed)
    if not math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12):
        raise ValueError(f"measured reward conservation failed: difference {actual - expected}")
