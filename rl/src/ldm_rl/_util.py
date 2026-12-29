"""Shared internal helpers across ldm_rl modules."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from ldm_rl.normalize import classify_call, normalize_responses

read_json = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))
read_jsonl = lambda path: [json.loads(ln) for ln in p.read_text(encoding="utf-8").split("\n") if ln.strip()] if (p := Path(path)).exists() else []


def write_json(path: Path | str, value, *, indent: int | None = 2) -> None:
    (p := Path(path)).parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=indent) + "\n", encoding="utf-8")

def atomic_write(path: Path | str, data: str | bytes) -> None:
    p, is_bytes = Path(path), isinstance(data, (bytes, bytearray))
    p.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="wb" if is_bytes else "w", dir=p.parent, delete=False, **({} if is_bytes else {"encoding": "utf-8"})) as f:
        tmp = Path(f.name)
        try:
            f.write(data)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(p)

def strict_json_loads(raw, *, parse_float=None):
    def _pairs(items):
        out = {}
        for k, v in items:
            if k in out:
                raise ValueError("duplicate JSON key")
            out[k] = v
        return out
    def _const(v):
        raise ValueError(f"invalid JSON constant {v}")
    if isinstance(raw, (str, bytes, bytearray)):
        doc = json.loads(raw, object_pairs_hook=_pairs, parse_constant=_const, **({"parse_float": parse_float} if parse_float is not None else {}))
    else:
        doc = raw
        if isinstance(doc, dict):
            json.dumps(doc, allow_nan=False)
    if not isinstance(doc, dict):
        raise ValueError("candidate must be an object")
    return doc

def code_commit(repo_root: Path | None = None) -> str:
    for var in ("LDM_RL_COMMIT", "LDMRL_CODE_COMMIT"):
        if val := os.environ.get(var, "").strip():
            return val
    try:
        res = subprocess.run(["git", "-C", str(repo_root or Path(__file__).resolve().parents[3]), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip()
    except OSError:
        pass
    return "unknown"

def gateway_json(method: str, url: str, body: dict | None = None, *, headers: dict | None = None, timeout: float = 30.0):
    data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
    hdrs = {**({"Content-Type": "application/json"} if data is not None else {}), **(headers or {})}
    with build_opener(ProxyHandler({})).open(Request(url, data=data, method=method, headers=hdrs), timeout=timeout) as r:
        return json.loads(raw) if (raw := r.read()) else {}

def append_no_proxy(hosts) -> None:
    cur = [h.strip() for v in (os.environ.get("NO_PROXY", ""), os.environ.get("no_proxy", "")) for h in v.split(",") if h.strip()]
    os.environ["NO_PROXY"] = os.environ["no_proxy"] = ",".join(dict.fromkeys([*cur, *(h.strip() for h in hosts if h and h.strip())]))

def open_storage(config: dict, data_root: Path):
    from ldm_rl.storage import LocalStorage, S3Storage
    cfg = config or {"backend": "local"}
    if cfg.get("backend", "local") == "local":
        return LocalStorage(data_root)
    if cfg["backend"] == "s3":
        return S3Storage(**{k: cfg.get(k) for k in ("bucket", "endpoint_url", "region", "access_key_file", "secret_key_file", "credentials_file", "access_key_env", "secret_key_env", "session_token_env", "addressing_style", "bypass_proxy")}, prefix=cfg.get("prefix", ""))
    raise ValueError(f"unknown storage backend: {cfg['backend']}")

def replay_exchanges(proxy_dir: Path, rows: list[dict], *, api: str, model_id: str, context_window: int) -> dict:
    return normalize_responses([
        {"id": r["seq"], "response_path": str(p), "status": r.get("status", 200), "content_type": r.get("content_type") or "text/event-stream",
         "api": api, "model": model_id, "context_window": context_window}
        for r in rows if r.get("response_file")
        for p in (Path(r["response_file"]) if Path(r["response_file"]).is_absolute() else proxy_dir / r["response_file"],) if p.is_file()
    ])

def incumbent_of(history: list[dict]) -> dict:
    best = max(ok, key=lambda r: r["utility"]) if (ok := [r for r in history if r["status"] == "succeeded"]) else None
    return {"I_t": best["utility"] if best else None, "candidate_id": best["candidate_id"] if best else None}

def write_visible_dir(visible: Path, adapter, *, round_idx: int, rounds_total: int, history: list[dict], externalize: bool = False) -> dict:
    case, view = adapter.case, adapter.public_view()
    (visible / "public").mkdir(parents=True, exist_ok=True)
    (visible / "history").mkdir(exist_ok=True)
    (visible / "task.md").write_text(view["instruction"], encoding="utf-8")
    for path in view["files"]:
        target = visible / "public" / path.relative_to(case.root / "public")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
    rem = (rounds_total - round_idx) * case.bo["selector"]["k"]
    write_json(visible / "state.json", {"case_id": case.case_id, "metric": case.metric, "direction": case.direction, "round": round_idx,
                                        "rounds_total": rounds_total, "remaining_evaluations": rem, "submit_max_candidates": case.candidate["submit_max"]})
    out_history = history
    if externalize:
        out_history, limit = [], case.candidate.get("history_inline_max_bytes", 65536)
        for row in history:
            files = adapter.native_files(row["candidate"]) if hasattr(adapter, "native_files") else __import__(
                "discovery_suite.campaign", fromlist=["native_files"]).native_files(row["candidate"], adapter.domain.case)
            if len(files) > 1 or sum(len(d) for d in files.values()) > limit:
                paths = []
                for name, data in files.items():
                    (t := visible / "history" / row["candidate_id"] / name).parent.mkdir(parents=True, exist_ok=True)
                    t.write_bytes(data)
                    paths.append(t.relative_to(visible).as_posix())
                row = {**row, "candidate": paths[0] if len(paths) == 1 else paths}
            out_history.append(row)
    write_json(visible / "history.json", {"observations": out_history})
    return {"inputs": visible, "remaining_evaluations": rem, "instruction": view["instruction"]}

def publish_snapshot(snapshot_dir: Path, storage, index, snapshot_id: str) -> None:
    meta = read_json(snapshot_dir / "meta.json")
    fields = ("case_id", "source_run", "round", "gp_available", "remaining_evaluations", "parent_snapshot_id")
    storage.put_tree(f"snapshots/{snapshot_id}", snapshot_dir, plain=tuple(p.relative_to(snapshot_dir).as_posix() for p in snapshot_dir.rglob("*") if p.is_file()))
    index.upsert("snapshots", [{"snapshot_id": snapshot_id, **{k: meta[k] for k in fields if k in meta}}])

_QUOTA_AUTH_TOKENS = (
    "insufficient_user_quota",
    "insufficient_quota",
    "quota_exceeded",
    "用户额度不足",
    "authentication_error",
    "authenticationerror",
    "invalid_api_key",
    "invalid api key",
    "payment required",
    "account_deactivated",
    "billing_hard_limit_reached",
)


def is_quota_or_auth_error(exc_or_msg) -> bool:
    msg = str(exc_or_msg).lower()
    if any(tok in msg for tok in _QUOTA_AUTH_TOKENS):
        return True
    if re.search(r"\b401\b", msg) and any(t in msg for t in ("unauthorized", "unauthenticated", "api", "provider", "auth", "token", "key", "http")):
        return True
    if re.search(r"\b402\b", msg) and any(t in msg for t in ("payment", "quota", "billing", "credit", "api", "provider", "http", "insufficient")):
        return True
    if re.search(r"\b403\b", msg) and any(t in msg for t in ("quota", "billing", "credit", "额度", "insufficient", "balance")):
        return True
    return False


def has_paid_or_committed_work(run_dir: Path) -> bool:
    rd = Path(run_dir)
    if (rd / "checkpoint.json").is_file():
        return True
    branches_dir = rd / "harness" / "branches"
    if branches_dir.is_dir() and any(p.is_dir() and p.name.startswith("round_") for p in branches_dir.iterdir()):
        return True
    harness_dir = rd / "harness"
    if harness_dir.is_dir() and any(harness_dir.rglob("turn_committed.json")):
        return True
    gw_index = rd / "gateway" / "index.jsonl"
    if gw_index.is_file():
        for row in read_jsonl(gw_index):
            st = row.get("status")
            if isinstance(st, int) and not isinstance(st, bool) and 200 <= st < 300:
                return True
    if harness_dir.is_dir():
        for pi_idx in harness_dir.rglob("provider_index.jsonl"):
            for ev in read_jsonl(pi_idx):
                if ev.get("type") != "provider_exchange":
                    continue
                st = (ev.get("response") or {}).get("status")
                if isinstance(st, int) and not isinstance(st, bool) and 200 <= st < 300:
                    return True
    return False


__all__ = ["append_no_proxy", "atomic_write", "classify_call", "code_commit", "gateway_json", "has_paid_or_committed_work", "incumbent_of",
           "is_quota_or_auth_error", "open_storage", "publish_snapshot", "read_json", "read_jsonl", "replay_exchanges", "strict_json_loads", "write_json", "write_visible_dir"]
