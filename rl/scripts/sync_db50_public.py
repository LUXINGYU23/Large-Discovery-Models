#!/usr/bin/env python3
"""Sync Discovery-Bench 50-task public views, case.yaml files, and registry.yaml."""
import argparse
import concurrent.futures
import contextlib
import json
import os
import re
import tempfile
from pathlib import Path
from urllib import error, parse, request

import yaml

HF_REPO, HF_COMMIT = "Disvovery-Bench/Discovery-Bench", "9731468090b6d43b7a1e1544b71dc46f1ac3ba73"
AGENT_IMAGE, _HF_RESOLVE = "ldmrl-db50-agent:v1", f"https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_COMMIT}"
_CAT = yaml.safe_load(Path(__file__).with_name("db50_catalog.yaml").read_text(encoding="utf-8"))
SCORER_IMAGES, TASKS_50 = _CAT["scorer_images"], _CAT["tasks"]
FORBIDDEN_NAMES, FORBIDDEN_PARTS, _UPSTREAM_PY312_AGENTS = frozenset(_CAT["forbidden_names"]), frozenset(_CAT["forbidden_parts"]), frozenset(_CAT["upstream_py312_agents"])
_SUBMISSION_REWRITES, _P = {k: tuple(tuple(p) for p in v) for k, v in _CAT["submission_rewrites"].items()}, _CAT["patterns"]
_BATCH_ENVELOPE_RE, ANCHOR_JSON_KEY_RE = re.compile(_P["batch_envelope_forbidden"], re.I), re.compile(_P["anchor_json_key"], re.I)
_REWARD_FORMULA_RE, _MD_ANCHOR_BULLET_RE = re.compile(_P["reward_formula"], re.I), re.compile(_P["md_anchor_bullet"], re.I)
_MD_SUBS = [(re.compile(p, getattr(re, fl) if fl else 0), r) for p, r, fl in _CAT["md_subs"]]
_PATH_RES, _WORKSPACE_KEEP = ((re.compile(r"/opt/bench/([A-Za-z0-9_./-]+)"), True), (re.compile(r"/workspace/([A-Za-z0-9_./-]+)"), False)), ("inputs/", "candidate.json", "candidates")


def _check_safe(rel, ctx):
    if rel.name in FORBIDDEN_NAMES or any(part in FORBIDDEN_PARTS for part in rel.parts):
        raise RuntimeError(f"forbidden file {rel.as_posix()!r} found in {ctx}")

def _stage_pub(pub, task_md, items, ctx):
    pub.mkdir(parents=True, exist_ok=True)
    (pub / "task.md").write_bytes(task_md)
    files = []
    for rel, data in items:
        _check_safe(rp := Path(rel), ctx)
        (dest := pub / rp).parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(data)
        files.append(rp.as_posix())
    return files

def _load_hf_token():
    if tok := (os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or "").strip():
        return tok
    if (p := Path("~/.cache/huggingface/token").expanduser()).is_file() and (tok := p.read_text(encoding="utf-8").strip()):
        return tok
    raise RuntimeError("HuggingFace token not found in HF_TOKEN or ~/.cache/huggingface/token")

def _hf_get(url, token):
    with request.urlopen(request.Request(url, headers={"Authorization": f"Bearer {token}"}), timeout=60) as r:
        return r.read()

def _download_task_public(task_id, out_dir, token, siblings=None):
    prefix = f"final/tasks/{task_id}/environment/payload/"
    if siblings is None:
        siblings = [i["path"] for i in json.loads(_hf_get(f"https://huggingface.co/api/datasets/{HF_REPO}/tree/{HF_COMMIT}/{prefix[:-1]}", token)) if i.get("type") == "file"]
    files = sorted(f[len(prefix):] for f in siblings if f.startswith(prefix))
    md = _hf_get(f"{_HF_RESOLVE}/final/tasks/{task_id}/instruction.md", token)
    return _stage_pub(out_dir / task_id / "public", md, ((r, _hf_get(f"{_HF_RESOLVE}/{parse.quote(prefix + r, safe='/')}", token)) for r in files), f"{task_id} payload")

def rewrite_public_paths(pub_dir):
    """Rewrite /opt/bench/<file> and /workspace/<public_file> to /workspace/inputs/public/<file>."""
    rewritten = []
    for path in sorted(p for p in pub_dir.rglob("*") if p.is_file() and p.suffix.lower() in (".md", ".json", ".txt", ".yaml", ".yml")):
        raw = upd = path.read_text(encoding="utf-8")
        for pat, strict in _PATH_RES:
            def _sub(m, strict=strict, path=path):
                rel, suf = m.group(1), ""
                if not strict and rel.startswith(_WORKSPACE_KEEP):
                    return m.group(0)
                while rel and not (pub_dir / rel).is_file() and rel[-1] in ".,;:!?)":
                    rel, suf = rel[:-1], rel[-1] + suf
                if rel and (pub_dir / rel).is_file():
                    rewritten.append(rel)
                    return f"/workspace/inputs/public/{rel}{suf}"
                if strict:
                    raise FileNotFoundError(f"dangling /opt/bench/{m.group(1)} in {path}; not in {pub_dir}")
                return m.group(0)
            upd = pat.sub(_sub, upd)
            if strict and "/opt/bench" in upd:
                raise ValueError(f"residual /opt/bench reference remains in {path}")
        if upd != raw:
            path.write_text(upd, encoding="utf-8")
    return sorted(set(rewritten))

def sanitize_submission_instructions(task_id, pub_dir):
    raw = upd = (task_md := pub_dir / "task.md").read_text(encoding="utf-8")
    for old, new in _SUBMISSION_REWRITES.get(task_id, ()):
        if old in upd:
            upd = upd.replace(old, new)
        elif new not in upd:
            raise ValueError(f"expected submission snippet not found in {task_md} for {task_id}")
    if match := _BATCH_ENVELOPE_RE.search(upd):
        raise ValueError(f"unreconciled batch-envelope wording {match.group(0)!r} in {task_md} ({task_id})")
    if upd != raw:
        task_md.write_text(upd, encoding="utf-8")
    return upd != raw

_scrub_json = lambda obj: {k: _scrub_json(v) for k, v in obj.items() if not ANCHOR_JSON_KEY_RE.search(str(k))} if isinstance(obj, dict) else ([_scrub_json(x) for x in obj] if isinstance(obj, list) else (_REWARD_FORMULA_RE.sub("", obj) if isinstance(obj, str) else obj))

def scrub_oracle_anchors(task_id, pub_dir):
    changed = False
    for p in sorted(pub_dir.rglob("*.json")):
        if (cleaned := _scrub_json(obj := json.loads(p.read_text(encoding="utf-8-sig")))) != obj:
            p.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            changed = True
    if not (task_md := pub_dir / "task.md").is_file():
        return changed
    raw = text = task_md.read_text(encoding="utf-8")
    for pat, repl in _MD_SUBS:
        text = pat.sub(repl, text)
    out, skip = [], None
    for ln in text.splitlines():
        s = ln.lstrip(" ")
        if skip is not None and (s == "" or len(ln) - len(s) > skip):
            continue
        skip = len(ln) - len(s) if _MD_ANCHOR_BULLET_RE.match(ln) else None
        if skip is None and not s.startswith("$$r(C_D) = \\frac{") and not re.match(r'^"(?:normalization|log_residual_scaling)"\s*:', s):
            out.append(ln)
    for i, ln in enumerate(out):
        if ln.rstrip().endswith(",") and next((x.strip() for x in out[i + 1:] if x.strip()), "").startswith("}"):
            out[i] = ln.rstrip()[:-1]
    if (upd := re.sub(r"\n{3,}", "\n\n", "\n".join(out) + ("\n" if raw.endswith("\n") else ""))) != raw:
        task_md.write_text(upd, encoding="utf-8")
        return True
    return changed

def resolve_baseline_path(task_id, *, baselines_dir=None, hf_cache_dir=None):
    if baselines_dir is not None and (cand := baselines_dir / f"{task_id}.json").is_file():
        return cand
    if hf_cache_dir is not None:
        if not (cand := hf_cache_dir / "final/tasks" / task_id / "tests/_verifier_refs/baseline.json").is_file():
            raise FileNotFoundError(f"missing baseline reference {cand} under --hf-cache-dir for {task_id}")
        return cand
    return None

_contains = lambda obj, pred: pred(obj) or any(_contains(c, pred) for c in (obj.values() if isinstance(obj, dict) else (obj if isinstance(obj, list) else ())))

def detect_baseline_embedding(pub_dir, baseline_path):
    if baseline_path is None or not baseline_path.is_file():
        return False, "unknown"
    if not (spec_path := pub_dir / "public_spec.json").is_file():
        return False, "none"
    spec, base = json.loads(spec_path.read_text(encoding="utf-8-sig")), json.loads(baseline_path.read_text(encoding="utf-8-sig"))
    if _contains(spec, lambda o: o == base):
        return True, "exact_dict"
    if isinstance(base, dict) and base and _contains(spec, lambda o: isinstance(o, dict) and all(k in o and o[k] == v for k, v in base.items())):
        return True, "wrapped_dict"
    if isinstance(base, dict) and len(base) == 1 and isinstance(only := next(iter(base.values())), str) and len(only) >= 16 and _contains(spec, lambda o: o == only):
        return True, "embedded_value"
    return False, "none"

def build_case_yaml(task, public_files):
    tid, cid, d = task["task_id"], task["task_id"].lower(), _CAT["case_defaults"]
    return {
        "case_id": cid, "version": "1", "backend": "discovery_bench", "metric": "objective", "direction": task["direction"],
        "candidate": dict(d["candidate"]), "images": {"scorer": SCORER_IMAGES[task["scorer_pack"]], "agent": AGENT_IMAGE},
        "scorer": {"argv": ["python3", "/opt/bench/ldm_grade.py", "--task", tid, "{candidate}", "{report}"], "timeout_sec": task["timeout_sec"], "threads": 1},
        "bo": {"encoder": {"name": task["encoder_name"], "version": f"db50-{cid}-v1", "params": task["encoder_params"]},
               "gp": {"kernel": task["kernel"], **d["gp"]}, "selector": {"name": task["selector"], **d["selector"]}},
        "reward": dict(d["reward"]), "public": {"instruction": "public/task.md", "files": public_files, **d["public"]}, "campaign": dict(d["campaign"]),
    }

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parents[1] / "src/ldm_rl/cases/db50")
    for fl in ("--hf-cache-dir", "--siblings-json", "--baselines-dir"):
        p.add_argument(fl, type=Path, default=None)
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    reg_path = args.out_dir / "registry.yaml"
    prior = (yaml.safe_load(reg_path.read_text(encoding="utf-8")) or {}).get("tasks") if reg_path.is_file() else []
    existing = {str(r["task_id"]): (bool(r.get("baseline_embedded")), str(r["baseline_embed_mode"])) for r in (prior or []) if isinstance(r, dict) and r.get("task_id") and r.get("baseline_embed_mode") not in (None, "unknown")}
    with contextlib.ExitStack() as stack:
        dl_dir = None
        if not args.skip_download and args.hf_cache_dir is not None:
            for r in TASKS_50:
                root = args.hf_cache_dir / "final/tasks" / r["task_id"]
                if not (inst := root / "instruction.md").is_file() or not (pl := root / "environment/payload").is_dir():
                    raise FileNotFoundError(f"incomplete local HF cache for {r['task_id']} under {args.hf_cache_dir}")
                _stage_pub(args.out_dir / r["task_id"] / "public", inst.read_bytes(), ((q.relative_to(pl), q.read_bytes()) for q in sorted(pl.rglob("*")) if q.is_file()), f"{r['task_id']} cache payload")
        elif not args.skip_download:
            token = _load_hf_token()
            siblings = json.loads(args.siblings_json.read_text(encoding="utf-8"))["siblings"] if args.siblings_json and args.siblings_json.is_file() else None
            dl_dir = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="db50-baselines-")))
            def _fetch(tid):
                _download_task_public(tid, args.out_dir, token, siblings)
                rel = f"final/tasks/{tid}/tests/_verifier_refs/baseline.json"
                if siblings is None or rel in siblings:
                    try:
                        (dl_dir / f"{tid}.json").write_bytes(_hf_get(f"{_HF_RESOLVE}/{rel}", token))
                    except error.HTTPError as exc:
                        if exc.code != 404:
                            raise
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                for fut in concurrent.futures.as_completed(pool.submit(_fetch, r["task_id"]) for r in TASKS_50):
                    fut.result()
        rows, rewrites, sanitized = [], 0, 0
        for task in TASKS_50:
            tid, pub = task["task_id"], args.out_dir / task["task_id"] / "public"
            if not (pub / "task.md").is_file():
                raise FileNotFoundError(f"missing {pub / 'task.md'}")
            rewrites, sanitized = rewrites + len(rewrite_public_paths(pub)), sanitized + int(sanitize_submission_instructions(tid, pub))
            scrub_oracle_anchors(tid, pub)
            pub_files = sorted(q.relative_to(pub).as_posix() for q in pub.rglob("*") if q.is_file() and q.relative_to(pub).as_posix() != "task.md")
            for rel in pub_files:
                _check_safe(Path(rel), str(pub))
            (args.out_dir / tid / "case.yaml").write_text(yaml.safe_dump(build_case_yaml(task, pub_files), sort_keys=False, allow_unicode=True), encoding="utf-8")
            bpath = resolve_baseline_path(tid, baselines_dir=args.baselines_dir or dl_dir, hf_cache_dir=args.hf_cache_dir)
            emb, mode = existing[tid] if bpath is None and tid in existing else detect_baseline_embedding(pub, bpath)
            rows.append({"task_id": tid, "case_id": tid.lower(), "case_path": f"{tid}/case.yaml", **{k: task[k] for k in ("source", "split", "discipline", "direction", "scorer_pack")}, "scorer_image": SCORER_IMAGES[task["scorer_pack"]], "bo_family": task["bo_family"], "encoder": task["encoder_name"], "kernel": task["kernel"], "selector": task["selector"], "baseline_embedded": emb, "baseline_embed_mode": mode, "upstream_agent_python": "3.12" if tid in _UPSTREAM_PY312_AGENTS else "3.11", "hf_commit": HF_COMMIT})
    counts = {"total": len(rows), "train": sum(r["split"] == "train" for r in rows), "eval": sum(r["split"] == "eval" for r in rows), "final51": sum(r["source"] == "final51" for r in rows), "final_new": sum(r["source"] == "final_new" for r in rows), "baseline_embedded": sum(r["baseline_embedded"] for r in rows), "baseline_embedded_exact_dict": sum(r["baseline_embed_mode"] == "exact_dict" for r in rows)}
    reg_path.write_text(yaml.safe_dump({"schema_version": 1, "hf_repo": HF_REPO, "hf_commit": HF_COMMIT, "agent_image": AGENT_IMAGE, "agent_python": "3.11", "agent_python_note": _CAT["agent_python_note"], "scorer_images": SCORER_IMAGES, "counts": counts, "tasks": rows}, sort_keys=False, allow_unicode=True), encoding="utf-8")
    print(f"DB50 sync complete: {counts['total']} cases, {counts['train']} train / {counts['eval']} eval, {counts['final51']} final51 / {counts['final_new']} final_new, baseline_embedded={counts['baseline_embedded']}/50 (exact_dict={counts['baseline_embedded_exact_dict']}), rewritten_refs={rewrites}, sanitized_instructions={sanitized}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
