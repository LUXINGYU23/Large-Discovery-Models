"""Compare Responses requests captured from the TTS leaf (a) and Episode (b)."""

import argparse
import copy
import difflib
import itertools
import json
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from ldm_rl.normalize import normalize_responses, request_view
from ldm_rl.tools.calls import classify_kind, parse_response

Mode = Literal["first", "compaction", "tool_result", "submission", "nudge"]

# Only differences explicitly permitted by the design.  Text rules apply to the
# indicated context, not arbitrary request fields or tool definitions.
WHITELIST = {
    "prompt_cache_key": "13.1: random cache/session identifiers",
    "session_id": "13.1: random cache/session identifiers",
    "call_id": "13.1: random identifiers",
    "system_cwd": "13.1 #6: working directory line if alignment cannot be achieved",
    "system_pi_docs": "13.1: three Pi documentation paths",
    "tool_host_kernel": "13.3 C / 13.4: host name and kernel version",
}


@dataclass
class DiffReport:
    differences: list[str]

    @property
    def ok(self) -> bool:
        return not self.differences

    def __str__(self) -> str:
        return "\n".join(self.differences) if self.differences else "No differences"


def _load(value: Path | dict) -> dict:
    if isinstance(value, Path):
        return json.loads(value.read_bytes())
    return copy.deepcopy(value)


def _text(value):
    if isinstance(value, str):
        return value
    return "".join(part.get("text", "") for part in value if isinstance(part, dict))


def _system_text(text):
    text = re.sub(r"(?m)^(Current working directory: ).*$", r"\1<cwd>", text)
    return re.sub(
        r"(?m)^(- (?:Main documentation|Additional docs|Examples): )\S+",
        r"\1<pi-path>",
        text,
    )


def _normalize(value, *, system=False, tool=False, root=False):
    if isinstance(value, dict):
        system = system or value.get("role") in ("system", "developer")
        is_call = value.get("type") in ("function_call", "function_call_output")
        return {
            key: _normalize(item, system=system or (root and key in ("instructions", "system", "systemInstruction")), tool=tool)
            for key, item in value.items()
            if not (root and key in ("prompt_cache_key", "session_id"))
            and not (is_call and key == "call_id")
        }
    if isinstance(value, list):
        return [_normalize(item, system=system, tool=tool) for item in value]
    if isinstance(value, str):
        if system:
            value = _system_text(value)
        if tool:
            value = re.sub(r"(?m)^(hostname\s*[:=]\s*)\S+", r"\1<hostname>", value, flags=re.IGNORECASE)
            value = re.sub(r"(?m)^(Linux\s+)\S+(\s+)\S+", r"\1<hostname>\2<kernel>", value)
        return value
    return value


def _compare(a, b, path, differences):
    if isinstance(a, dict) and isinstance(b, dict):
        for key in sorted(a.keys() | b.keys()):
            child = f"{path}.{key}"
            if key not in a:
                differences.append(f"{child}: missing in a; b={b[key]!r}")
            elif key not in b:
                differences.append(f"{child}: a={a[key]!r}; missing in b")
            else:
                _compare(a[key], b[key], child, differences)
    elif isinstance(a, list) and isinstance(b, list):
        for i in range(max(len(a), len(b))):
            child = f"{path}[{i}]"
            if i >= len(a):
                differences.append(f"{child}: missing in a; b={b[i]!r}")
            elif i >= len(b):
                differences.append(f"{child}: a={a[i]!r}; missing in b")
            else:
                _compare(a[i], b[i], child, differences)
    elif a != b or type(a) is not type(b):
        if isinstance(a, str) and isinstance(b, str) and ("\n" in a or "\n" in b or max(len(a), len(b)) > 120):
            lines = difflib.unified_diff(a.splitlines(), b.splitlines(), fromfile="a", tofile="b", lineterm="")
            differences.append(f"{path}:\n" + "\n".join(lines))
        else:
            differences.append(f"{path}: a={a!r}; b={b!r}")


def _required(items, label, differences):
    if not items:
        differences.append(f"{label}: no matching items")
    return items


def _compaction(value, *, content=False):
    if isinstance(value, dict):
        message_content = value.get("role") not in ("system", "developer")
        return {
            k: _compaction(v, content=(content and k == "text") or (message_content and k in ("content", "output", "parts")))
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_compaction(v, content=content) for v in value]
    if isinstance(value, str) and content:
        # Pi wraps the conversation and optional prior summary in these tags.
        if "<conversation>" in value:
            return re.sub(r"(?s)<(conversation|previous-summary)>.*?</\1>", r"<\1>...</\1>", value)
        return "<conversation content>"
    return value


def _native_first(a, b, api):
    """Compare protocol-native first requests and their independent semantic views."""
    differences = []
    seq_key = "contents" if api == "google-generative-ai" else "messages"
    content_key = "parts" if api == "google-generative-ai" else "content"
    raw = []
    views = []
    for side, original in (("a", a), ("b", b)):
        view = request_view(api, original)
        views.append(view)
        body = copy.deepcopy(original)
        if api == "anthropic-messages" and "system" in body:
            body["system"] = _normalize(body["system"], system=True)
        elif api == "google-generative-ai" and "systemInstruction" in body:
            body["systemInstruction"] = _normalize(body["systemInstruction"], system=True)
        items = body.get(seq_key, [])
        users = [item for item in items if item.get("role") == "user"]
        _required(users, f"{side}.{seq_key} user", differences)
        systems = [item for item in items if item.get("role") in ("system", "developer")]
        if users:
            last = copy.deepcopy(users[-1])
            def mask(value):
                if isinstance(value, str):
                    return "<user text>"
                if isinstance(value, list):
                    return [mask(item) for item in value]
                if isinstance(value, dict):
                    return {key: mask(item) if key in ("text", "content", "parts") else item
                            for key, item in value.items()}
                return value
            last[content_key] = mask(last.get(content_key, ""))
            systems.append(last)
        body[seq_key] = systems
        raw.append(_normalize(body, root=True))
    _compare(raw[0], raw[1], "$", differences)
    for attr in ("system", "has_tools", "thinking_effective", "max_output_tokens_effective"):
        left, right = (getattr(view, attr) for view in views)
        if attr == "system":
            left, right = _system_text(left), _system_text(right)
        _compare(left, right, f"$.view.{attr}", differences)
    if not views[0].last_user.startswith(views[1].last_user):
        _compare(views[0].last_user, views[1].last_user, "$.view.last_user (prefix)", differences)
    return DiffReport(differences)


def _native_results(a, b, api, *, mode):
    differences = []
    raw_results, semantic_results = [], []
    for side, body in (("a", a), ("b", b)):
        results = []
        for item in body.get("contents" if api == "google-generative-ai" else "messages", []):
            if api == "openai-completions" and item.get("role") == "tool":
                results.append({key: value for key, value in item.items() if key != "tool_call_id"})
            elif api == "anthropic-messages":
                parts = item.get("content", [])
                if isinstance(parts, list):
                    results.extend({key: value for key, value in part.items() if key != "tool_use_id"}
                                   for part in parts if part.get("type") == "tool_result")
            elif api == "google-generative-ai":
                for part in item.get("parts", []):
                    if "functionResponse" in part:
                        part = copy.deepcopy(part)
                        part["functionResponse"].pop("id", None)
                        results.append(part)
        _required(results, f"{side}.{mode}", differences)
        raw_results.append(_normalize(results, tool=mode == "tool_result"))
        values = [entry["output"] for entry in request_view(api, body).tool_results]
        semantic_results.append(_normalize(values, tool=mode == "tool_result"))
    _compare(*raw_results, "$.raw_results", differences)
    _compare(*semantic_results, "$.view.tool_results", differences)
    return DiffReport(differences)


def diff_requests(a: Path | dict, b: Path | dict, *, mode: Mode,
                  api: str = "openai-responses") -> DiffReport:
    """Compare a TTS leaf request to an Episode request; A's leaf message is a prefix extension."""
    if mode not in ("first", "compaction", "tool_result", "submission", "nudge"):
        raise ValueError(f"unknown mode: {mode}")
    if api != "openai-responses":
        if api not in ("openai-completions", "anthropic-messages", "google-generative-ai"):
            raise ValueError(f"unsupported API: {api}")
        if mode == "first":
            return _native_first(_load(a), _load(b), api)
        if mode in ("tool_result", "submission"):
            return _native_results(_load(a), _load(b), api, mode=mode)
        if mode == "compaction":
            left, right = _load(a), _load(b)
            key = "contents" if api == "google-generative-ai" else "messages"
            for body in (left, right):
                body[key] = _compaction(body.get(key, []))
            differences = []
            _compare(_normalize(left, root=True), _normalize(right, root=True), "$", differences)
            views = [request_view(api, body) for body in (left, right)]
            _compare(vars(views[0]), vars(views[1]), "$.view", differences)
            return DiffReport(differences)
        if mode == "nudge":
            differences = []
            key = "contents" if api == "google-generative-ai" else "messages"
            selected = []
            for side, body in (("a", _load(a)), ("b", _load(b))):
                texts = [request_view(api, {key: [item]}).last_user for item in body.get(key, [])
                         if item.get("role") == "user"]
                selected.append(_required([text for text in texts if text][1:], f"{side}.{key} nudge", differences))
            _compare(*selected, "$.nudges", differences)
            return DiffReport(differences)
    original_left, original_right = _load(a), _load(b)
    left, right = _normalize(original_left, root=True), _normalize(original_right, root=True)
    differences = []
    if mode == "first":
        views = [request_view(api, body) for body in (original_left, original_right)]
        for attr in ("system", "has_tools", "thinking_effective", "max_output_tokens_effective"):
            values = [getattr(view, attr) for view in views]
            if attr == "system":
                values = [_system_text(value) for value in values]
            _compare(*values, f"$.view.{attr}", differences)
        if not views[0].last_user.startswith(views[1].last_user):
            _compare(views[0].last_user, views[1].last_user, "$.view.last_user (prefix)", differences)

        for side, request in (("a", left), ("b", right)):
            inputs = request.pop("input", [])
            users = [item for item in inputs if item.get("role") == "user"]
            systems = [item for item in inputs if item.get("role") in ("system", "developer")]
            _required(users, f"{side}.input user", differences)
            request["input"] = systems
            if users:
                request["last_user"] = users[-1]
        left_user, right_user = left.pop("last_user", None), right.pop("last_user", None)
        _compare(left, right, "$", differences)
        if left_user is not None and right_user is not None:
            leaf_text = _text(left_user.pop("content", ""))
            episode_text = _text(right_user.pop("content", ""))
            _compare(left_user, right_user, "$.last_user", differences)
            if not leaf_text.startswith(episode_text):
                _compare(leaf_text, episode_text, "$.last_user.content (prefix)", differences)
    elif mode == "compaction":
        # Preserve request parameters and the instruction portions of summary prompts.
        semantic = []
        for original in (original_left, original_right):
            original["input"] = _compaction(original.get("input", []))
            semantic.append(vars(request_view(api, original)))
        for request in (left, right):
            if "input" in request:
                request["input"] = _compaction(request["input"])
        _compare(left, right, "$", differences)
        _compare(*semantic, "$.view", differences)
    else:
        if mode in ("tool_result", "submission"):
            semantic = [[item["output"] for item in request_view(api, body).tool_results]
                        for body in (original_left, original_right)]
            semantic = [_normalize(items, tool=mode == "tool_result") for items in semantic]
            _compare(*semantic, "$.view.tool_results", differences)
        def select(request, side):
            items = request.get("input", [])
            if mode == "nudge":
                selected = [item for item in items if item.get("role") == "user"][1:]
            else:
                selected = [item for item in items if item.get("type") == "function_call_output"]
                if mode == "tool_result":
                    selected = [_normalize(item, tool=True) for item in selected]
            return _required(selected, f"{side}.input {mode}", differences)

        _compare(select(left, "a"), select(right, "b"), "$.input", differences)
    return DiffReport(differences)


def _summary_index(requests, side, differences, api="openai-responses"):
    for index, request in enumerate(requests):
        if classify_kind(request, api).startswith("compaction_"):
            return index
    differences.append(f"{side}: no compaction request")
    return None


def _post_compaction_shape(request, api="openai-responses"):
    key = "input" if api == "openai-responses" else "contents" if api == "google-generative-ai" else "messages"
    return {
        "messages": [item.get("role", item.get("type")) for item in request.get(key, [])],
        "tools": request.get("tools", []),
    }


def _preceding_usage(requests, bodies, summary_index, responses, side, differences, api="openai-responses"):
    previous = next((i for i in range(summary_index - 1, -1, -1)
                     if classify_kind(bodies[i], api) == "normal"), None)
    if previous is None:
        differences.append(f"{side}: no normal request before compaction")
        return None
    if responses is not None:
        if len(responses) != len(requests):
            differences.append(f"{side}: response sequence length does not match requests")
            return None
        response = responses[previous]
    elif isinstance(requests[previous], Path):
        request_path = requests[previous]
        stem = request_path.name.removesuffix(".request.bin").removesuffix(".request.json")
        response = request_path.with_name(stem + ".response.bin")
    else:
        differences.append(f"{side}: response required to compare usage")
        return None
    if isinstance(response, Path):
        if not response.exists():
            differences.append(f"{side}: response file not found: {response}")
            return None
        raw = response.read_bytes()
    else:
        raw = json.dumps(response).encode()
    if api == "openai-responses":
        usage = parse_response(raw)["usage"]
    elif isinstance(response, dict):
        usage = response.get("usage")
    elif isinstance(response, Path):
        item = {"id": 0, "api": api, "model": bodies[previous].get("model", "fake"),
                "context_window": 262144, "status": 200, "content_type": "text/event-stream",
                "response_path": str(response.resolve())}
        normalized = normalize_responses([item])[0]
        usage = (normalized.get("message") or {}).get("usage")
    else:
        usage = None
    if not usage:
        differences.append(f"{side}: preceding response has no usage")
        return None
    return usage


def _without_cache_control(value):
    """Pi moves Anthropic cache breakpoints as messages are appended."""
    if isinstance(value, dict):
        return {key: _without_cache_control(item) for key, item in value.items() if key != "cache_control"}
    if isinstance(value, list):
        return [_without_cache_control(item) for item in value]
    return value


def _nudges(requests, side, differences, api="openai-responses"):
    normal = [request for request in requests if classify_kind(request, api) == "normal"]
    if not normal:
        differences.append(f"{side}: no normal request")
        return []
    nudges = []
    for previous, current in itertools.pairwise(normal):
        key = "input" if api == "openai-responses" else "contents" if api == "google-generative-ai" else "messages"
        before, after = previous.get(key, []), current.get(key, [])
        old_prefix, new_prefix = before, after[:len(before)]
        if api == "anthropic-messages":
            old_prefix, new_prefix = _without_cache_control(old_prefix), _without_cache_control(new_prefix)
        if new_prefix != old_prefix:
            differences.append(f"{side}: cannot identify new messages after context changed")
            continue
        added = after[len(before):]
        for index, item in enumerate(added):
            if item.get("role") != "user":
                continue
            preceding = added[:index]
            last_user = next((i for i in range(len(preceding) - 1, -1, -1)
                              if preceding[i].get("role") == "user"), -1)
            turn = preceding[last_user + 1:]
            has_assistant = any(entry.get("role") in ("assistant", "model") for entry in turn)
            has_tool = any(entry.get("type") in ("function_call", "function_call_output") or
                           entry.get("role") == "tool" or
                           any(token in json.dumps(entry) for token in ("tool_use", "tool_result", "functionCall", "functionResponse"))
                           for entry in turn)
            if has_assistant and not has_tool:
                nudges.append({"text": request_view(api, {key: [item]}).last_user,
                               "raw": _normalize(item)})
            elif not has_assistant and not has_tool:
                differences.append(f"{side}: cannot identify the preceding assistant turn")
    return nudges


def diff_sessions(
    seq_a: list[Path | dict], seq_b: list[Path | dict], *, mode: Literal["compaction", "nudge"],
    responses_a: list[Path | dict] | None = None, responses_b: list[Path | dict] | None = None,
    api: str = "openai-responses",
) -> DiffReport:
    """Compare ordered requests and, for compaction, their corresponding Responses API responses.

    Omitted responses are read from request paths with ``.response.bin`` suffixes.
    The first request includes any inherited history.
    """
    if mode not in ("compaction", "nudge"):
        raise ValueError(f"unknown session mode: {mode}")
    left, right = [[_load(item) for item in seq] for seq in (seq_a, seq_b)]
    differences = []
    if mode == "nudge":
        _compare(_nudges(left, "a", differences, api), _nudges(right, "b", differences, api), "$.nudges", differences)
    else:
        indices = [_summary_index(seq, side, differences, api) for seq, side in ((left, "a"), (right, "b"))]
        if all(index is not None for index in indices):
            a_index, b_index = indices
            _compare(a_index + 1, b_index + 1, "$.compaction.request_number", differences)
            usage_a = _preceding_usage(seq_a, left, a_index, responses_a, "a", differences, api)
            usage_b = _preceding_usage(seq_b, right, b_index, responses_b, "b", differences, api)
            if usage_a is not None and usage_b is not None:
                _compare(usage_a, usage_b, "$.preceding_usage", differences)
            summaries = []
            for seq, index in ((left, a_index), (right, b_index)):
                summary = copy.deepcopy(seq[index])
                key = "input" if api == "openai-responses" else "contents" if api == "google-generative-ai" else "messages"
                summary[key] = _compaction(summary.get(key, []))
                summaries.append(summary)
            differences.extend(f"$.summary{item[1:]}" if item.startswith("$") else item
                               for item in diff_requests(*summaries, mode="first", api=api).differences)
            post = []
            for side, seq, index in (("a", left, a_index), ("b", right, b_index)):
                next_normal = next((item for item in seq[index + 1:] if classify_kind(item, api) == "normal"), None)
                if next_normal is None:
                    differences.append(f"{side}: no normal request after compaction")
                else:
                    post.append(_post_compaction_shape(next_normal, api))
            if len(post) == 2:
                _compare(post[0], post[1], "$.post_compaction", differences)
    return DiffReport(differences)



def probe_usage(events: list[dict]) -> dict | None:
    """Merge cumulative usage fields emitted in different native stream events."""
    usage = {}
    for event in events:
        message = event.get("message")
        message_usage = message.get("usage") if isinstance(message, dict) else None
        values = (event.get("usage") or (event.get("response") or {}).get("usage") or
                  message_usage or event.get("usageMetadata") or {})
        usage.update(values)
    return usage or None


def reasoning_replay(root, rows, api):
    checked = matched = no_next = 0
    for row in rows:
        thoughts = row.get("output", {}).get("reasoning", [])
        if not thoughts:
            continue
        current = root / row["request_path"]
        suffix = ".request.bin" if current.name.endswith(".request.bin") else ".request.json"
        if current.parent.name == "provider" and current.parent.parent.parent.name == "turns":
            siblings = sorted(current.parent.parent.parent.glob("*/provider/*" + suffix),
                              key=lambda p: (p.parent.parent.name, int(p.name.removesuffix(suffix).split("-")[-1])))
        else:
            siblings = sorted(current.parent.glob("*" + suffix),
                              key=lambda p: int(p.name.removesuffix(suffix).split("-")[-1]))
        try:
            following = siblings[siblings.index(current) + 1]
        except (ValueError, IndexError):
            no_next += 1
            continue
        def reasoning_items(body):
            if api == "openai-responses":
                return [item for item in body.get("input", []) if item.get("type") == "reasoning"]
            if api == "openai-completions":
                return [item.get("reasoning_content", "") for item in body.get("messages", [])
                        if item.get("role") == "assistant"]
            if api == "anthropic-messages":
                return [part for item in body.get("messages", []) for part in
                        (item.get("content") if isinstance(item.get("content"), list) else [])
                        if part.get("type") in ("thinking", "redacted_thinking")]
            return [part for item in body.get("contents", []) for part in item.get("parts", [])
                    if part.get("thought")]
        before = json.dumps(reasoning_items(json.loads(current.read_bytes())), ensure_ascii=False)
        after = json.dumps(reasoning_items(json.loads(following.read_bytes())), ensure_ascii=False)
        checked += 1
        matched += int(all(after.count(json.dumps(text, ensure_ascii=False)[1:-1]) >=
                           before.count(json.dumps(text, ensure_ascii=False)[1:-1]) + count
                           for text, count in Counter(thoughts).items()))
    return checked, matched, no_next


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("a", type=Path, help="TTS leaf request")
    parser.add_argument("b", type=Path, help="Episode request")
    parser.add_argument("--mode", required=True, choices=("first", "compaction", "tool_result", "submission", "nudge"))
    parser.add_argument("--api", default="openai-responses", choices=("openai-responses", "openai-completions", "anthropic-messages", "google-generative-ai"))
    parser.add_argument("--session", action="store_true", help="a and b contain JSON arrays of ordered requests")
    parser.add_argument("--responses-a", type=Path, help="JSON array of responses for session a")
    parser.add_argument("--responses-b", type=Path, help="JSON array of responses for session b")
    args = parser.parse_args()
    if args.session:
        if args.mode not in ("compaction", "nudge"):
            parser.error("--session requires compaction or nudge mode")
        def read_sequence(path):
            return [Path(item) if isinstance(item, str) else item for item in json.loads(path.read_bytes())]

        responses_a = read_sequence(args.responses_a) if args.responses_a else None
        responses_b = read_sequence(args.responses_b) if args.responses_b else None
        report = diff_sessions(read_sequence(args.a), read_sequence(args.b), mode=args.mode,
                               responses_a=responses_a, responses_b=responses_b, api=args.api)
    else:
        if args.responses_a or args.responses_b:
            parser.error("--responses-a and --responses-b require --session")
        report = diff_requests(args.a, args.b, mode=args.mode, api=args.api)
    print(report)
    return 0 if report.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
