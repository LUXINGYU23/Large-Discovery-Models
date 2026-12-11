"""Classify Pi requests and extract per-call outputs from Responses API records."""
from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Literal

from ldm_rl._util import read_json
from ldm_rl.normalize import normalize_responses, request_view

SUMMARY_SYSTEM, HISTORY_PROMPT, UPDATE_INSTRUCTIONS, UPDATE_PROMPT, TURN_PREFIX_PROMPT = read_json(
    Path(__file__).with_name("pi_prompts.json")).values()
_DELTAS = {"output_text.delta": ("content", 1), "refusal.delta": ("content", 1),
           "reasoning_text.delta": ("content", 0), "reasoning_summary_text.delta": ("summary", 0)}
def classify_kind(request_body: dict, api: str | None = None) -> Literal[
    "normal", "compaction_history", "compaction_turn_prefix", "other"]:
    v = request_view(api or ("openai-completions" if "messages" in request_body else "openai-responses"),
                     request_body)
    if v.system.startswith(SUMMARY_SYSTEM) and not v.has_tools and v.last_user:
        return ("compaction_history" if v.last_user.endswith((HISTORY_PROMPT, UPDATE_PROMPT))
                else "compaction_turn_prefix" if v.last_user.endswith(TURN_PREFIX_PROMPT) else "other")
    return "normal" if v.system and not v.system.startswith(SUMMARY_SYSTEM) and v.has_tools else "other"
def _parse_chat(events: list[dict]) -> dict:
    text, reasoning, tools, finish, usage, err = "", "", {}, None, {}, None
    for ev in events:
        err, usage = ev.get("error") or err, ev.get("usage") or usage
        for ch in (c for c in ev.get("choices", []) if c.get("index", 0) == 0):
            p = ch.get("delta") or ch.get("message") or {}
            text, reasoning = text + (p.get("content") or ""), reasoning + (p.get("reasoning_content") or "")
            for idx, c in enumerate(p.get("tool_calls") or []):
                it = tools.setdefault(c.get("index", idx), {"call_id": "", "name": "", "arguments": ""})
                fn = c.get("function") or {}
                it["call_id"] += c.get("id") or ""
                it["name"], it["arguments"] = (it["name"] + (fn.get("name") or ""),
                                               it["arguments"] + (fn.get("arguments") or ""))
            finish = ch.get("finish_reason") or finish
    norm = {**usage, **{k.replace("prompt_", "input_").replace("completion_", "output_"): v
                        for k, v in usage.items() if k.startswith(("prompt_tokens", "completion_tokens"))}}
    st = "failed" if err or finish is None else "incomplete" if finish == "length" else "completed"
    return {"reasoning": [reasoning] if reasoning else [], "text": text, "usage": norm, "error": err,
            "tool_calls": [tools[i] for i in sorted(tools)], "status": st}
def parse_response(raw: bytes) -> dict:
    payload = (gzip.decompress(raw) if raw.startswith(b"\x1f\x8b") else raw).decode("utf-8")
    items, pending = {}, {}
    if payload.lstrip().startswith("{"):
        if "choices" in (resp := json.loads(payload)):
            return _parse_chat([resp])
    else:
        events = [json.loads(d) for b in payload.replace("\r\n", "\n").split("\n\n") if (d := "\n".join(
            ln[5:].lstrip(" ") for ln in b.split("\n") if ln.startswith("data:"))) and d != "[DONE]"]
        if (ci := next((i for i, e in enumerate(events) if "choices" in e), None)) is not None:
            return _parse_chat(events[ci:])
        resp = {}
        for ev in events:
            k, idx = (ev.get("type") or "").removeprefix("response."), ev.get("output_index")
            if k in ("output_item.added", "output_item.done"):
                (pending if k[-5:] == "added" else items)[idx] = ev["item"]
            elif k in ("completed", "incomplete", "failed", "error"):
                resp = {"status": "failed", "error": ev} if k == "error" else ev["response"]
            elif (it := pending.get(idx)) is not None and k in _DELTAS:
                f, t = _DELTAS[k]
                ps = it.setdefault(f, [])
                ps or ps.append({"type": "output_text", "text": ""} if t else {"text": ""})
                ps[0]["text"] += ev["delta"]
            elif (it := pending.get(idx)) is not None and k.startswith("function_call_arguments."):
                it["arguments"] = ev["arguments"] if k[-4:] == "done" else it.get("arguments", "") + ev["delta"]
        resp = resp or {"status": "failed", "error": {"message": "Stream ended without a terminal event"}}
    ordered = [v for _, v in sorted({**pending, **dict(enumerate(resp.get("output", []))), **items}.items())]
    err = resp.get("error")
    return {"reasoning": [t for it in ordered if it.get("type") == "reasoning" if (t := "\n\n".join(
                p.get("text", "") for p in (it.get("summary") or it.get("content") or [])))],
            "text": "".join(p.get("text", p.get("refusal", "")) for it in ordered
                            if it.get("type") == "message" for p in it.get("content", [])),
            "tool_calls": [{k: it[k] for k in ("call_id", "name", "arguments")}
                           for it in ordered if it.get("type") == "function_call"],
            "usage": resp.get("usage") or {}, "error": err,
            "status": resp.get("status", "failed" if err else "")}
class ReplayError(RuntimeError):
    """Raised when a recorded provider response cannot be replayed into a message."""


def build_call_row(*, call_id: str, node_id: str, seq: int, request_path: Path, response_path: Path,
    compaction_as_action: bool = True, extra: dict | None = None, next_request_path: Path | None = None,
    api: str | None = None, provider: str | None = None, model: str | None = None,
    reasoning_visibility: str | None = None, data_root: Path | None = None, index_row: dict | None = None,
    normalized: dict | None = None, context_window: int = 0) -> dict:
    kind, ir = classify_kind(json.loads(request_path.read_bytes()), api), index_row or {}
    if api is None:
        p = parse_response(response_path.read_bytes())
        output, usage, msg = {k: p[k] for k in ("reasoning", "text", "tool_calls")}, p["usage"], {}
    else:
        normalized = normalized or normalize_responses([{"id": call_id, "api": api, "model": model,
            "context_window": context_window, "status": ir.get("status", 200), "response_path":
            str(response_path.resolve()), "content_type": ir.get("response_content_type", "text/event-stream")}])[call_id]
        if normalized.get("replay_error") or not isinstance(normalized.get("message"), dict):
            raise ReplayError(f"cannot normalize call {call_id}: {normalized.get('replay_error') or 'missing message'}")
        msg, c = normalized["message"], normalized["message"].get("content", [])
        u = msg.get("usage") or {}
        cr, cw = u.get("cacheRead", 0), u.get("cacheWrite", 0)
        tcs = [{"call_id": p["id"].split("|", 1)[0] if api == "openai-responses" else p["id"],
                "name": p["name"], "arguments": json.dumps(p.get("arguments", {}), ensure_ascii=False,
                separators=(",", ":"))} for p in c if p.get("type") == "toolCall"]
        rsn = [p["thinking"] for p in c if p.get("type") == "thinking" and p.get("thinking")]
        opq = any(p.get("type") == "thinking" and (p.get("redacted") or (
            p.get("thinkingSignature") and not p.get("thinking"))) for p in c)
        output = {"reasoning": rsn, "reasoning_opaque": opq, "tool_calls": tcs,
                  "text": "".join(p.get("text", "") for p in c if p.get("type") == "text")}
        usage = {"input_tokens": u.get("input", 0) + cr + cw, "output_tokens": u.get("output", 0),
                 "cached_tokens": cr, "cache_write_tokens": cw, "total_tokens": u.get("totalTokens", 0)}
    ids = {c["call_id"] for c in output["tool_calls"]}
    nxt = json.loads(next_request_path.read_bytes()) if next_request_path else {}
    napi = api or ("openai-completions" if "messages" in nxt else "openai-responses")
    if napi == "google-generative-ai":
        contents = nxt.get("contents", [])
        rs = [p["functionResponse"] for it in contents
              for p in it.get("parts", []) if "functionResponse" in p]
        last_model = max((idx for idx, it in enumerate(contents) if it.get("role") == "model"), default=-1)
        tail_start = sum(1 for it in contents[:last_model + 1] for p in it.get("parts", []) if "functionResponse" in p)
        pend, matched = list(output["tool_calls"]), {}
        for i, r in enumerate(rs):
            if (m := next((c for c in pend if c["call_id"] == r.get("id")), None)):
                matched[i] = pend.pop(pend.index(m))
        for i in range(tail_start, len(rs)):
            if i not in matched and (m := next((c for c in pend if c["name"] == rs[i].get("name")), None)):
                matched[i] = pend.pop(pend.index(m))
        res = [{"call_id": matched[i]["call_id"], "output": r.get("response")}
               for i, r in enumerate(rs) if i in matched]
    else:
        res = [it for it in ([x for x in nxt.get("input", []) if x.get("type") == "function_call_output"]
               if napi == "openai-responses" else request_view(napi, nxt).tool_results)
               if it.get("call_id") in ids]
    rel, stop = lambda p: str(p.relative_to(data_root) if data_root else p), msg.get("stopReason")
    api_f = {} if api is None else {"provider": provider, "api": api, "model": model,
        "served_model": msg.get("model"), "reasoning_visibility": reasoning_visibility,
        "stop_reason": "tool_use" if stop == "toolUse" else stop, "attempts": ir.get("attempts", 1),
        "queue_wait_sec": ir.get("queue_wait_sec", 0), "normalizer": "pi-ai@0.85.1"}
    return {"call_id": call_id, "node_id": node_id, "seq": seq, "kind": kind,
            "is_action": kind == "normal" or (kind.startswith("compaction_") and compaction_as_action),
            "request_path": rel(request_path), "response_path": rel(response_path), "output": output,
            "tool_results": res, "tool_results_missing": bool(ids - {r["call_id"] for r in res}),
            "usage": usage, **(extra or {}), **api_f}
def successful_response(status, error, response_path):
    if not (status and 200 <= status < 300 and not error and response_path.is_file()):
        return False
    try:
        p = parse_response(response_path.read_bytes())
        return not p["error"] and p["status"] in ("completed", "incomplete")
    except (ValueError, UnicodeDecodeError, EOFError, OSError):
        return False
def next_dialogue_request(paths, api: str | None = None):
    return next((p for p in paths if p.is_file()
                 and not classify_kind(json.loads(p.read_bytes()), api).startswith("compaction_")), None)
