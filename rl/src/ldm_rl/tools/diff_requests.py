"""Compare protocol-native requests captured from the TTS leaf (a) and Episode (b)."""
from __future__ import annotations

import argparse
import difflib
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from ldm_rl.normalize import normalize_responses, request_view
from ldm_rl.tools.calls import classify_kind, parse_response

_MODES = ("first", "compaction", "tool_result", "submission", "nudge")
_pts = lambda s, k: [p for x in s for p in (x.get(k) if isinstance(x.get(k), list) else ())]
_drp = lambda d, k: {a: b for a, b in d.items() if a != k}
_API = {
    "openai-responses": ("input", "content",
        lambda s: [_drp(x, "call_id") for x in s if x.get("type") == "function_call_output"],
        lambda s: [x for x in s if x.get("type") == "reasoning"]),
    "openai-completions": ("messages", "content",
        lambda s: [_drp(x, "tool_call_id") for x in s if x.get("role") == "tool"],
        lambda s: [x.get("reasoning_content", "") for x in s if x.get("role") == "assistant"]),
    "anthropic-messages": ("messages", "content",
        lambda s: [_drp(p, "tool_use_id") for p in _pts(s, "content") if p.get("type") == "tool_result"],
        lambda s: [p for p in _pts(s, "content") if p.get("type") in ("thinking", "redacted_thinking")]),
    "google-generative-ai": ("contents", "parts",
        lambda s: [{**p, "functionResponse": _drp(p["functionResponse"], "id")}
                   for p in _pts(s, "parts") if "functionResponse" in p],
        lambda s: [p for p in _pts(s, "parts") if p.get("thought")])}
WHITELIST = {"prompt_cache_key": "13.1: random IDs", "session_id": "13.1: random IDs",
             "call_id": "13.1: random IDs", "system_cwd": "13.1 #6: cwd", "system_pi_docs": "13.1: Pi docs",
             "tool_host_kernel": "13.3 C / 13.4: host/kernel"}
@dataclass
class DiffReport:
    differences: list[str]
    @property
    def ok(self) -> bool:
        return not self.differences
    def __str__(self) -> str:
        return "\n".join(self.differences) if self.differences else "No differences"
_ld = lambda v: json.loads(v.read_bytes()) if isinstance(v, Path) else json.loads(json.dumps(v))
_req = lambda xs, lbl, d: xs or (d.append(f"{lbl}: no matching items") or xs)
_sys = lambda t: re.sub(r"(?m)^(- (?:Main documentation|Additional docs|Examples): )\S+", r"\1<pi-path>",
                        re.sub(r"(?m)^(Current working directory: ).*$", r"\1<cwd>", t))
_nocc = lambda v: ({k: _nocc(x) for k, x in v.items() if k != "cache_control"} if isinstance(v, dict)
                   else [_nocc(x) for x in v] if isinstance(v, list) else v)
_mask = lambda v: ("<user text>" if isinstance(v, str) else [_mask(x) for x in v] if isinstance(v, list)
                   else {k: _mask(x) if k in ("text", "content", "parts") else x for k, x in v.items()}
                   if isinstance(v, dict) else v)
def _normalize(v, *, system=False, tool=False, root=False):
    if isinstance(v, dict):
        s, c = system or v.get("role") in ("system", "developer"), v.get("type") in (
            "function_call", "function_call_output")
        return {k: _normalize(x, system=s or (root and k in ("instructions", "system", "systemInstruction")),
                              tool=tool) for k, x in v.items()
                if not (root and k in ("prompt_cache_key", "session_id")) and not (c and k == "call_id")}
    if isinstance(v, str):
        v = _sys(v) if system else v
        return (re.sub(r"(?m)^(Linux\s+)\S+(\s+)\S+", r"\1<hostname>\2<kernel>",
                       re.sub(r"(?m)^(hostname\s*[:=]\s*)\S+", r"\1<hostname>", v, flags=re.IGNORECASE))
                if tool else v)
    return [_normalize(x, system=system, tool=tool) for x in v] if isinstance(v, list) else v
def _compare(a, b, path, diffs):
    if type(a) is type(b) and isinstance(a, (dict, list)):
        it = ([(f"{path}.{k}", k in a, k in b, a.get(k), b.get(k)) for k in sorted(a | b)]
              if isinstance(a, dict) else [(f"{path}[{i}]", i < len(a), i < len(b),
              a[i] if i < len(a) else None, b[i] if i < len(b) else None)
              for i in range(max(len(a), len(b)))])
        for p, ha, hb, va, vb in it:
            _compare(va, vb, p, diffs) if ha and hb else diffs.append(
                f"{p}: missing in a; b={vb!r}" if not ha else f"{p}: a={va!r}; missing in b")
    elif a != b or type(a) is not type(b):
        diffs.append(f"{path}:\n" + "\n".join(difflib.unified_diff(
            a.splitlines(), b.splitlines(), fromfile="a", tofile="b", lineterm=""))
            if isinstance(a, str) and isinstance(b, str) and ("\n" in a + b or max(len(a), len(b)) > 120)
            else f"{path}: a={a!r}; b={b!r}")
def _compaction(v, *, content=False):
    if isinstance(v, dict):
        m = v.get("role") not in ("system", "developer")
        return {k: _compaction(x, content=(content and k == "text")
                               or (m and k in ("content", "output", "parts"))) for k, x in v.items()}
    return ([_compaction(x, content=content) for x in v] if isinstance(v, list) else
            (re.sub(r"(?s)<(conversation|previous-summary)>.*?</\1>", r"<\1>...</\1>", v)
             if "<conversation>" in v else "<conversation content>") if isinstance(v, str) and content else v)
def diff_requests(a: Path | dict, b: Path | dict, *, mode: str, api: str = "openai-responses") -> DiffReport:
    if mode not in _MODES or api not in _API:
        raise ValueError(f"unknown mode: {mode}" if mode not in _MODES else f"unsupported API: {api}")
    sk, ck, raw_fn, _ = _API[api]
    oa, ob, diffs = _ld(a), _ld(b), []
    if mode == "first":
        vs = [request_view(api, x) for x in (oa, ob)]
        for at in ("system", "has_tools", "thinking_effective", "max_output_tokens_effective"):
            _compare(*[_sys(getattr(v, at)) if at == "system" else getattr(v, at) for v in vs],
                     f"$.view.{at}", diffs)
        vs[0].last_user.startswith(vs[1].last_user) or _compare(
            vs[0].last_user, vs[1].last_user, f"$.last_user.{ck} (prefix)", diffs)
        def prep(s, o):
            b = _normalize(o, root=True)
            us = _req([x for x in b.get(sk, []) if x.get("role") == "user"], f"{s}.{sk} user", diffs)
            return {**b, sk: [x for x in b.get(sk, []) if x.get("role") in ("system", "developer")]
                    + ([{**us[-1], ck: _mask(us[-1].get(ck, ""))}] if us else [])}
        _compare(prep("a", oa), prep("b", ob), "$", diffs)
    elif mode == "compaction":
        oa, ob = [{**x, **({sk: _compaction(x[sk])} if sk in x else {})} for x in (oa, ob)]
        _compare(_normalize(oa, root=True), _normalize(ob, root=True), "$", diffs)
        _compare(*(vars(request_view(api, x)) for x in (oa, ob)), "$.view", diffs)
    elif mode in ("tool_result", "submission"):
        t = mode == "tool_result"
        _compare(*[_normalize(_req(raw_fn(x.get(sk, [])), f"{s}.{mode}", diffs), tool=t)
                   for s, x in (("a", oa), ("b", ob))], "$.raw_results", diffs)
        _compare(*[_normalize([e["output"] for e in request_view(api, x).tool_results], tool=t)
                   for x in (oa, ob)], "$.view.tool_results", diffs)
    else:
        _compare(*[_req([t for x in _normalize(bdy, root=True).get(sk, []) if x.get("role") == "user"
                         if (t := request_view(api, {sk: [x]}).last_user)][1:], f"{s}.{sk} nudge", diffs)
                   for s, bdy in (("a", oa), ("b", ob))], "$.nudges", diffs)
    return DiffReport(diffs)
def _preceding_usage(reqs, bodies, sidx, resps, side, diffs, api):
    prev = next((i for i in range(sidx - 1, -1, -1) if classify_kind(bodies[i], api) == "normal"), None)
    if prev is None or (resps is not None and len(resps) != len(reqs)):
        m = "no normal request before compaction" if prev is None else "response sequence length mismatch"
        return diffs.append(f"{side}: {m}")
    r = (resps[prev] if resps is not None else reqs[prev].with_name(
        reqs[prev].name.removesuffix(".request.bin").removesuffix(".request.json") + ".response.bin")
        if isinstance(reqs[prev], Path) else None)
    if r is None or (isinstance(r, Path) and not r.exists()):
        m = "response required to compare usage" if r is None else f"response file not found: {r}"
        return diffs.append(f"{side}: {m}")
    u = (parse_response(r.read_bytes() if isinstance(r, Path) else json.dumps(r).encode())["usage"]
         if api == "openai-responses" else
         (normalize_responses([{"id": 0, "api": api, "model": bodies[prev].get("model", "fake"),
          "context_window": 262144, "status": 200, "content_type": "text/event-stream",
          "response_path": str(r.resolve())}])[0].get("message") or {}).get("usage")
         if isinstance(r, Path) else r.get("usage") if isinstance(r, dict) else None)
    return u or diffs.append(f"{side}: preceding response has no usage")
def _nudges(reqs, side, diffs, api):
    if not (normal := [r for r in reqs if classify_kind(r, api) == "normal"]):
        return diffs.append(f"{side}: no normal request") or []
    key, out = _API[api][0], []
    for prev, curr in zip(normal, normal[1:]):
        bef, aft = prev.get(key, []), curr.get(key, [])
        if (_nocc(aft[:len(bef)]) != _nocc(bef)) if api == "anthropic-messages" else (aft[:len(bef)] != bef):
            diffs.append(f"{side}: cannot identify new messages after context changed")
            continue
        added = aft[len(bef):]
        for idx, it in ((i, x) for i, x in enumerate(added) if x.get("role") == "user"):
            turn = added[max((i for i in range(idx) if added[i].get("role") == "user"), default=-1) + 1 : idx]
            if any(e.get("type") in ("function_call", "function_call_output") or e.get("role") == "tool"
                   or any(k in json.dumps(e) for k in ("tool_use", "tool_result", "functionCall",
                          "functionResponse")) for e in turn):
                continue
            (out.append({"text": request_view(api, {key: [it]}).last_user, "raw": _normalize(it)})
             if any(e.get("role") in ("assistant", "model") for e in turn)
             else diffs.append(f"{side}: cannot identify the preceding assistant turn"))
    return out
def diff_sessions(seq_a: list[Path | dict], seq_b: list[Path | dict], *, mode: str,
                  responses_a: list[Path | dict] | None = None, responses_b: list[Path | dict] | None = None,
                  api: str = "openai-responses") -> DiffReport:
    if mode not in ("compaction", "nudge"):
        raise ValueError(f"unknown session mode: {mode}")
    left, right, diffs = [_ld(x) for x in seq_a], [_ld(x) for x in seq_b], []
    if mode == "nudge":
        _compare(_nudges(left, "a", diffs, api), _nudges(right, "b", diffs, api), "$.nudges", diffs)
        return DiffReport(diffs)
    idxs = [next((i for i, r in enumerate(s) if classify_kind(r, api).startswith("compaction_")), None)
            for s in (left, right)]
    diffs.extend(f"{s}: no compaction request" for s, i in zip(("a", "b"), idxs) if i is None)
    if all(i is not None for i in idxs):
        ai, bi, key = idxs[0], idxs[1], _API[api][0]
        _compare(ai + 1, bi + 1, "$.compaction.request_number", diffs)
        us = [_preceding_usage(sq, bd, i, rs, s, diffs, api) for sq, bd, i, rs, s in
              ((seq_a, left, ai, responses_a, "a"), (seq_b, right, bi, responses_b, "b"))]
        all(u is not None for u in us) and _compare(*us, "$.preceding_usage", diffs)
        sums = [{**s[i], key: _compaction(s[i].get(key, []))} for s, i in ((left, ai), (right, bi))]
        diffs.extend(f"$.summary{d[1:]}" if d.startswith("$") else d
                     for d in diff_requests(*sums, mode="first", api=api).differences)
        nxts = [next((r for r in s[i + 1:] if classify_kind(r, api) == "normal"), None)
                for s, i in ((left, ai), (right, bi))]
        diffs.extend(f"{s}: no normal request after compaction" for s, r in zip(("a", "b"), nxts) if not r)
        all(nxts) and _compare(*[{"messages": [x.get("role", x.get("type")) for x in r.get(key, [])],
                                  "tools": r.get("tools", [])} for r in nxts], "$.post_compaction", diffs)
    return DiffReport(diffs)
def probe_usage(events: list[dict]) -> dict | None:
    u = {}
    for ev in events:
        u.update(ev.get("usage") or (ev.get("response") or {}).get("usage") or (ev["message"].get("usage")
                 if isinstance(ev.get("message"), dict) else None) or ev.get("usageMetadata") or {})
    return u or None
def reasoning_replay(root, rows, api):
    chk, mat, non, (sk, _, _, r_fn) = 0, 0, 0, _API[api]
    for row in (r for r in rows if r.get("output", {}).get("reasoning")):
        cur = root / row["request_path"]
        sfx = ".request.bin" if cur.name.endswith(".request.bin") else ".request.json"
        t = cur.parent.name == "provider" and cur.parent.parent.parent.name == "turns"
        g = cur.parent.parent.parent.glob("*/provider/*" + sfx) if t else cur.parent.glob("*" + sfx)
        sibs = sorted(g, key=lambda p: (p.parent.parent.name if t else "",
                                        int(p.name.removesuffix(sfx).split("-")[-1])))
        if (idx := sibs.index(cur) if cur in sibs else len(sibs)) + 1 >= len(sibs):
            non += 1
            continue
        bef, aft = (json.dumps(r_fn(json.loads(p.read_bytes()).get(sk, [])), ensure_ascii=False)
                    for p in (cur, sibs[idx + 1]))
        chk += 1
        mat += int(all(aft.count(s) >= bef.count(s) + n for x, n in Counter(
            row["output"]["reasoning"]).items() for s in (json.dumps(x, ensure_ascii=False)[1:-1],)))
    return chk, mat, non
def main():
    p = argparse.ArgumentParser(description=__doc__)
    for a, kw in (("a", {"type": Path}), ("b", {"type": Path}), ("--session", {"action": "store_true"}),
                  ("--mode", {"required": True, "choices": _MODES}), ("--responses-a", {"type": Path}),
                  ("--api", {"default": "openai-responses", "choices": tuple(_API)}),
                  ("--responses-b", {"type": Path})):
        p.add_argument(a, **kw)
    a, seq = p.parse_args(), lambda q: [Path(x) if isinstance(x, str) else x for x in json.loads(q.read_bytes())]
    if err := ("--session requires compaction or nudge mode" if a.session and a.mode not in ("compaction", "nudge")
               else "--responses-a and --responses-b require --session" if not a.session and (a.responses_a or a.responses_b) else ""):
        p.error(err)
    rep = (diff_sessions(seq(a.a), seq(a.b), mode=a.mode, api=a.api,
                         responses_a=seq(a.responses_a) if a.responses_a else None,
                         responses_b=seq(a.responses_b) if a.responses_b else None)
           if a.session else diff_requests(a.a, a.b, mode=a.mode, api=a.api))
    return print(rep) or (0 if rep.ok else 1)
if __name__ == "__main__":
    raise SystemExit(main())
