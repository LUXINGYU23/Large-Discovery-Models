#!/usr/bin/env python3
"""Build, probe, and export DB50 images from a pinned offline task cache."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT, REVISION = HERE.parents[2], "9731468090b6d43b7a1e1544b71dc46f1ac3ba73"
NAMES = {"s1": "pysci-np2", "s2": "pysci-np1", "s3": "bio-rna", "s4": "chem-mol", "s5": "aero-struct", "s6": "fusion-jax", "s7": "py312-optics"}
_SUPPORT = {"s2": [("final/tasks/D049/tests/verifier_env/wheels", "D049/wheels", None), ("final/tasks/D533/tests/verifier_env/requirements.txt", "D533/requirements.txt", None)],
            "s5": [("final/tasks/D517/tests/verifier_env/SU2_v8.6.0_linux64-omp.zip", "D517/SU2_v8.6.0_linux64-omp.zip", ("b306dcb7e76caec54e376542916aae14a32abd6c2f6fa8b871ec10ffe80b41ac", "SU2 archive differs from the pinned upstream checksum"))],
            "s6": [("support/D684/refractiveindex.info-database-ddaffcc15c488a1e17846c239b28f04b63202097.zip", "D684/refractiveindex.info-database-ddaffcc15c488a1e17846c239b28f04b63202097.zip", ("f37d995a2f5c5ae6a3c33c73c561a6ea59c1fd1c2082c5aefc9db0e173efa1df", "refractiveindex2 archive differs from the pinned checksum"))],
            "s7": [("final/tasks/D525/tests/verifier_env/requirements.txt", "D525/requirements.txt", None)]}

def _req(cond, msg):
    if not cond:
        raise RuntimeError(msg)
run = lambda args, **kwargs: subprocess.run(args, check=True, **kwargs)
def _sha256(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()
def docker_run(args, **kwargs):
    name = f"ldmrl-db50-probe-{uuid.uuid4().hex}"
    try:
        return run(["docker", "run", "--name", name, *args], **kwargs)
    finally:
        try:
            run(["docker", "rm", "-f", name], capture_output=True, text=True, timeout=30)
        except subprocess.CalledProcessError as exc:
            if "no such container" not in (exc.stderr or "").lower():
                raise RuntimeError(f"failed to remove probe container {name}") from exc
def source_commit():
    commit = os.environ.get("LDM_RL_COMMIT", "") or run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    _req(re.fullmatch(r"[0-9a-fA-F]{40}", commit), "LDM_RL_COMMIT must identify a full Git commit")
    return commit
def fetch_if_missing(cache, tasks):
    if all((cache / "final/tasks" / t / "tests/verifier_env/payload").is_dir() for t in tasks):
        return
    _req(os.environ.get("HF_TOKEN"), "incomplete cache; supply a complete --hf-cache-dir or HF_TOKEN")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for optional cache download") from exc
    snapshot_download(repo_id="Disvovery-Bench/Discovery-Bench", repo_type="dataset", revision=REVISION, local_dir=str(cache), token=os.environ["HF_TOKEN"],
                      allow_patterns=[f"final/tasks/{t}/{p}/**" for t in tasks for p in ("tests", "solution", "evidence")] + ["final/MANIFEST.json", "final/SHA256SUMS", "final/oracle_verification.json"])
def stage_scorer(context, cache, tasks, selector):
    for fn in ("ldm_grade.py", "prepare_task_payloads.py", "scorer_manifest.json"):
        shutil.copy2(HERE / fn, context / fn)
    for task in tasks:
        _req((src := cache / "final/tasks" / task / "tests/verifier_env/payload").is_dir(), f"missing scorer payload: {src}")
        shutil.copytree(src, context / "tasks" / task / "bench", symlinks=False, ignore=shutil.ignore_patterns("_verifier_refs", "incumbent.json", "baseline.json"))
    for src_rel, dst_rel, sha_spec in _SUPPORT.get(selector, ()):
        src, dst = cache / src_rel, context / "support" / dst_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, dst)
        elif selector != "s6" or src.is_file():
            sha_spec and _req(_sha256(src) == sha_spec[0], sha_spec[1])
            shutil.copy2(src, dst)
image_name = lambda selector, tag: f"ldmrl-db50-agent:{tag}" if selector == "agent" else (f"ldmrl-controller:{'v2' if tag == 'v1' else tag}" if selector == "controller" else f"ldmrl-scorer-{NAMES[selector]}:{tag}")
def docker_build(selector, tag, cache, tasks, delta):
    image = image_name(selector, tag)
    with tempfile.TemporaryDirectory(prefix="db50-build-") as tmp:
        ctx = Path(tmp)
        if selector in NAMES:
            stage_scorer(ctx, cache, tasks, selector)
            df = HERE / f"scorer_{next(v['pack'] for v in tasks.values() if v['pack'].startswith(selector + '_'))}.Dockerfile"
        else:
            df, ctx = (HERE / "agent.Dockerfile", ctx) if selector == "agent" else (ROOT / "rl/docker/controller/Dockerfile", ROOT)
        args = [*(("--build-arg", f"LDM_RL_COMMIT={source_commit()}") if selector == "controller" else ()),
                *(x for k in ("DEBIAN_MIRROR", "UV_INDEX_URL", "NPM_REGISTRY", "NODE_IMAGE", "UV_PYTHON_INSTALL_MIRROR") if os.environ.get(k) for x in ("--build-arg", f"{k}={os.environ[k]}"))]
        if selector == "controller" and delta:
            (extra := Path(tmp) / "extrabin").mkdir()
            shutil.copy2(delta, extra / "delta-cli")
            args += ["--build-context", f"extrabin={extra}"]
        run(["docker", "build", "-f", str(df), "-t", image, *args, str(ctx)], env={**os.environ, "DOCKER_BUILDKIT": "1"})
    return image
def assert_no_proxy(image):
    env = json.loads(run(["docker", "image", "inspect", image], capture_output=True, text=True).stdout)[0]["Config"].get("Env") or []
    _req(not any(x.split("=", 1)[0].lower() in {"http_proxy", "https_proxy", "all_proxy"} for x in env), f"proxy environment in image {image}")
def verify_basic(selector, image, delta=None):
    assert_no_proxy(image)
    docker_run(["--network=none", image, "sh", "-ec",
                "test ! -e /opt/bench && test ! -e /opt/db_tasks && test ! -e /root/.delta-infra && test -z \"$(find /opt /workspace -name _verifier_refs -print -quit)\" && test $(pi --version) = 0.85.1 && python -c 'import numpy, scipy, pandas, sklearn, rdkit, networkx'"
                if selector == "agent" else "test ! -e /opt/bench && test ! -e /opt/ldm-rl/rl/tests && test ! -e /root/.delta-infra && python3 /opt/ldm-rl/rl/docker/db50/controller_probe.py" + (" --expect-delta-cli" if delta else "")])
def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".db50-", delete=False, encoding="utf-8") as h:
        h.write(json.dumps(value, indent=2, allow_nan=False) + "\n")
    os.replace(h.name, path)
def _case_timeout_sec(task, case_yaml=None):
    if not (path := Path(case_yaml) if case_yaml is not None else (ROOT / "rl/src/ldm_rl/cases/db50" / task / "case.yaml")).is_file():
        return 1800
    if (val := next((int(m.group(1)) for ln in path.read_text(encoding="utf-8").splitlines() if (m := re.match(r"^\s*timeout_sec:\s*(\d+)\s*(?:#.*)?$", ln))), None)) is None:
        raise RuntimeError(f"missing scorer.timeout_sec in {path}")
    return val
def verify_scorer(image, tasks, cache, out):
    assert_no_proxy(image)
    rows = []
    with tempfile.TemporaryDirectory(prefix="db50-probe-") as temp:
        work, output, invalid = Path(temp), Path(temp) / "out", Path(temp) / "invalid.json"
        output.mkdir(mode=0o777)
        invalid.write_text("{}\n", encoding="utf-8")
        for p, mode in ((work, 0o755), (output, 0o777), (invalid, 0o644)):
            p.chmod(mode)
        for task, cfg in sorted(tasks.items()):
            refs, timeout, measured = cache / "final/tasks" / task / "tests/_verifier_refs", _case_timeout_sec(task), {}
            _req(all((refs / f"{n}.json").is_file() for n in ("baseline", "incumbent")), f"missing oracle refs for {task}")
            for kind in ("baseline", "incumbent", "invalid"):
                (report := output / "report.json").unlink(missing_ok=True)
                t0 = time.monotonic()
                docker_run(["--user", "65534:65534", "--network=none", "--read-only", "--tmpfs", "/tmp:rw,size=2g", "--cpus=1", "-v", f"{refs}:/refs:ro", "-v", f"{invalid}:/invalid.json:ro", "-v", f"{output}:/output:rw", image, "python3", "/opt/bench/ldm_grade.py", "--task", task, "/invalid.json" if kind == "invalid" else f"/refs/{kind}.json", "/output/report.json"], timeout=timeout)
                _req((elapsed := time.monotonic() - t0) < timeout, f"{task} {kind}: elapsed {elapsed:.1f}s >= configured timeout_sec {timeout}")
                receipt, expected = json.loads(report.read_text(encoding="utf-8")), "invalid" if kind == "invalid" else "succeeded"
                _req(receipt.get("status") == expected, f"{task} {kind}: expected {expected}, got {receipt.get('status')}")
                if kind != "invalid":
                    obj, tol = receipt["metrics"]["objective"], cfg["oracle_anchors"]
                    _req(math.isfinite(obj) and ((anc := tol[kind + "_objective"]) is None or math.isclose(obj, anc, rel_tol=tol["rtol"], abs_tol=tol["atol"])), f"{task} {kind}: objective {obj} differs from anchor {tol[kind + '_objective']}")
                    measured[kind] = obj
                rows.append({"task": task, "candidate": kind, "status": expected, "objective": measured.get(kind), "elapsed_s": elapsed})
            _req((measured["incumbent"] < measured["baseline"]) if cfg["direction"] == "minimize" else (measured["incumbent"] > measured["baseline"]), f"{task}: incumbent has wrong direction")
    atomic_json(out, {"image": image, "results": rows})
def export_image(image, directory):
    directory.mkdir(parents=True, exist_ok=True)
    name = image.replace(":", "-") + ".tar.gz"
    with tempfile.TemporaryDirectory(prefix=".db50-export-", dir=directory) as temp:
        with (archive := Path(temp) / name).open("wb") as out, subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE) as save:
            comp = subprocess.run(["gzip", "-c"], stdin=save.stdout, stdout=out, check=False)
            save.stdout.close()
            _req(not (save.wait() or comp.returncode), f"failed to export {image}")
        info = json.loads(run(["docker", "image", "inspect", image], capture_output=True, text=True).stdout)[0]
        revs = dict(line.split() for line in docker_run(["--network=none", image, "sh", "-c", 'for f in /opt/build-revisions/*; do [ -f "$f" ] && printf \'%s %s\\n\' "${f##*/}" "$(cat "$f")"; done; :'], capture_output=True, text=True).stdout.splitlines())
        row = {"image_tag": image, "image_id": info["Id"], "uncompressed_bytes": info["Size"], "archive": name, "archive_bytes": archive.stat().st_size, "archive_sha256": _sha256(archive), "source_revisions": revs}
        with (directory / ".db50-export.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            manifest = directory / "manifest.json"
            existing = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"images": []}
            images = sorted([*[o for o in existing["images"] if o["image_tag"] != image], row], key=lambda item: item["image_tag"])
            os.replace(archive, directory / name)
            (sums := Path(temp) / "SHA256SUMS.txt").write_text("".join(f"{i['archive_sha256']}  {i['archive']}\n" for i in images), encoding="utf-8")
            os.replace(sums, directory / "SHA256SUMS.txt")
            atomic_json(manifest, {"revision": REVISION, "images": images})
def main():
    p = argparse.ArgumentParser()
    for fl, kw in (("--images", {"default": "agent,controller,s1,s2,s3,s4,s5,s6,s7"}), ("--hf-cache-dir", {"type": Path, "default": Path("/Aidata/shared/xingyulu/ldm-rl/cache/hf_db50_97314680")}), ("--delta-cli", {"type": Path}), ("--export-dir", {"type": Path}), ("--tag", {"default": "v1"}), ("--skip-verify", {"action": "store_true"})):
        p.add_argument(fl, **kw)
    args = p.parse_args()
    selected = args.images.split(",")
    (not selected or len(set(selected)) != len(selected) or any(x not in {"agent", "controller", *NAMES} for x in selected)) and p.error("--images must be a unique comma-separated subset of agent,controller,s1,...,s7")
    args.delta_cli and not args.delta_cli.is_file() and p.error("--delta-cli must be a file")
    sel_tasks = {t: c for t, c in json.loads((HERE / "scorer_manifest.json").read_text(encoding="utf-8"))["tasks"].items() if c["pack"].split("_")[0] in selected}
    sel_tasks and fetch_if_missing(args.hf_cache_dir, sel_tasks)
    for sel in selected:
        tasks = {t: c for t, c in sel_tasks.items() if c["pack"].startswith(sel + "_")}
        image = docker_build(sel, args.tag, args.hf_cache_dir, tasks, args.delta_cli)
        args.skip_verify or (verify_scorer(image, tasks, args.hf_cache_dir, (args.export_dir or Path.cwd()) / f"oracle_probe_{next(iter(tasks.values()))['pack']}.json") if sel in NAMES else verify_basic(sel, image, args.delta_cli))
        args.export_dir and export_image(image, args.export_dir)
if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda s, _f: sys.exit(128 + s))
    main()
