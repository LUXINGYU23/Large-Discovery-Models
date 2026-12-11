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
import tempfile
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
REVISION = "9731468090b6d43b7a1e1544b71dc46f1ac3ba73"
NAMES = {
    "s1": "pysci-np2", "s2": "pysci-np1", "s3": "bio-rna",
    "s4": "chem-mol", "s5": "aero-struct", "s6": "fusion-jax",
    "s7": "py312-optics",
}


def run(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def docker_run(args, **kwargs):
    """Remove the uniquely named container even if its Docker client times out."""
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
    # remote_run exports this for snapshots created by git archive (which have no .git).
    commit = os.environ.get("LDM_RL_COMMIT", "")
    if not commit:
        commit = run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                     capture_output=True, text=True).stdout.strip()
    if not re.fullmatch(r"[0-9a-fA-F]{40}", commit):
        raise RuntimeError("LDM_RL_COMMIT must identify a full Git commit")
    return commit


def fetch_if_missing(cache, tasks):
    if all((cache / "final/tasks" / task / "tests/verifier_env/payload").is_dir() for task in tasks):
        return
    if not os.environ.get("HF_TOKEN"):
        raise RuntimeError("incomplete cache; supply a complete --hf-cache-dir or HF_TOKEN")
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError("huggingface_hub is required for optional cache download") from exc
    patterns = [f"final/tasks/{task}/{part}/**" for task in tasks for part in ("tests", "solution", "evidence")]
    patterns += ["final/MANIFEST.json", "final/SHA256SUMS", "final/oracle_verification.json"]
    snapshot_download(repo_id="Disvovery-Bench/Discovery-Bench", repo_type="dataset", revision=REVISION,
                      local_dir=str(cache), allow_patterns=patterns, token=os.environ["HF_TOKEN"])


def stage_scorer(context, cache, tasks, selector):
    for filename in ("ldm_grade.py", "prepare_task_payloads.py", "scorer_manifest.json"):
        shutil.copy2(HERE / filename, context / filename)
    for task in tasks:
        source = cache / "final/tasks" / task / "tests/verifier_env/payload"
        if not source.is_dir():
            raise RuntimeError(f"missing scorer payload: {source}")
        shutil.copytree(source, context / "tasks" / task / "bench", symlinks=False,
                        ignore=shutil.ignore_patterns("_verifier_refs", "incumbent.json", "baseline.json"))
    support = {"s2": {"D049": ["wheels"], "D533": ["requirements.txt"]},
               "s5": {"D517": ["SU2_v8.6.0_linux64-omp.zip"]},
               "s7": {"D525": ["requirements.txt"]}}
    for task, names in support.get(selector, {}).items():
        source = cache / "final/tasks" / task / "tests/verifier_env"
        dest = context / "support" / task
        dest.mkdir(parents=True, exist_ok=True)
        for name in names:
            if (source / name).is_dir():
                shutil.copytree(source / name, dest / name)
            else:
                shutil.copy2(source / name, dest / name)
                if selector == "s5":
                    digest = hashlib.sha256((dest / name).read_bytes()).hexdigest()
                    if digest != "b306dcb7e76caec54e376542916aae14a32abd6c2f6fa8b871ec10ffe80b41ac":
                        raise RuntimeError("SU2 archive differs from the pinned upstream checksum")
    if selector == "s6":
        dest = context / "support" / "D684"
        dest.mkdir(parents=True, exist_ok=True)
        ri2_name = "refractiveindex.info-database-ddaffcc15c488a1e17846c239b28f04b63202097.zip"
        ri2_src = cache / "support" / "D684" / ri2_name
        if ri2_src.is_file():
            digest = hashlib.sha256(ri2_src.read_bytes()).hexdigest()
            if digest != "f37d995a2f5c5ae6a3c33c73c561a6ea59c1fd1c2082c5aefc9db0e173efa1df":
                raise RuntimeError("refractiveindex2 archive differs from the pinned checksum")
            shutil.copy2(ri2_src, dest / ri2_name)


def image_name(selector, tag):
    if selector == "agent":
        return f"ldmrl-db50-agent:{tag}"
    if selector == "controller":
        return f"ldmrl-controller:{'v2' if tag == 'v1' else tag}"
    return f"ldmrl-scorer-{NAMES[selector]}:{tag}"


def docker_build(selector, tag, cache, tasks, delta):
    image = image_name(selector, tag)
    with tempfile.TemporaryDirectory(prefix="db50-build-") as tmp:
        context = Path(tmp)
        if selector in NAMES:
            stage_scorer(context, cache, tasks, selector)
            pack = next(k for k in {v['pack'] for v in tasks.values()} if k.startswith(selector + "_"))
            dockerfile = HERE / f"scorer_{pack}.Dockerfile"
        elif selector == "agent":
            dockerfile = HERE / "agent.Dockerfile"
        else:
            dockerfile = ROOT / "rl/docker/controller/Dockerfile"
            context = ROOT
        cmd = ["docker", "build", "-f", str(dockerfile), "-t", image]
        if selector == "controller":
            cmd += ["--build-arg", f"LDM_RL_COMMIT={source_commit()}"]
        for key in ("DEBIAN_MIRROR", "UV_INDEX_URL", "NPM_REGISTRY", "NODE_IMAGE", "UV_PYTHON_INSTALL_MIRROR"):
            if os.environ.get(key):
                cmd += ["--build-arg", f"{key}={os.environ[key]}"]
        if selector == "controller" and delta:
            extra = Path(tmp) / "extrabin"
            extra.mkdir()
            shutil.copy2(delta, extra / "delta-cli")
            cmd += ["--build-context", f"extrabin={extra}"]
        cmd.append(str(context))
        run(cmd, env={**os.environ, "DOCKER_BUILDKIT": "1"})
    return image


def assert_no_proxy(image):
    env = json.loads(run(["docker", "image", "inspect", image], capture_output=True, text=True).stdout)[0]["Config"].get("Env") or []
    if any(x.split("=", 1)[0].lower() in {"http_proxy", "https_proxy", "all_proxy"} for x in env):
        raise RuntimeError(f"proxy environment in image {image}")


def verify_basic(selector, image, delta=None):
    assert_no_proxy(image)
    if selector == "agent":
        program = "test ! -e /opt/bench && test ! -e /opt/db_tasks && test ! -e /root/.delta-infra && test -z \"$(find /opt /workspace -name _verifier_refs -print -quit)\" && test $(pi --version) = 0.85.1 && python -c 'import numpy, scipy, pandas, sklearn, rdkit, networkx'"
    else:
        program = "test ! -e /opt/bench && test ! -e /opt/ldm-rl/rl/tests && test ! -e /root/.delta-infra && python3 /opt/ldm-rl/rl/docker/db50/controller_probe.py"
        if delta:
            program += " --expect-delta-cli"
    docker_run(["--network=none", image, "sh", "-ec", program])


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".db50-", delete=False, encoding="utf-8") as handle:
        temp = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temp, path)


def _case_timeout_sec(task, case_yaml=None):
    path = Path(case_yaml) if case_yaml is not None else (ROOT / "rl/src/ldm_rl/cases/db50" / task / "case.yaml")
    if not path.is_file():
        return 1800
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"^\s*timeout_sec:\s*(\d+)\s*(?:#.*)?$", line)
        if match:
            return int(match.group(1))
    raise RuntimeError(f"missing scorer.timeout_sec in {path}")


def verify_scorer(image, tasks, cache, out):
    assert_no_proxy(image)
    rows = []
    with tempfile.TemporaryDirectory(prefix="db50-probe-") as temp:
        work = Path(temp)
        work.chmod(0o755)
        output = work / "out"
        output.mkdir(mode=0o777)
        output.chmod(0o777)
        invalid = work / "invalid.json"
        invalid.write_text('{}\n', encoding="utf-8")
        invalid.chmod(0o644)
        for task, config in sorted(tasks.items()):
            refs = cache / "final/tasks" / task / "tests/_verifier_refs"
            if not all((refs / (name + ".json")).is_file() for name in ("baseline", "incumbent")):
                raise RuntimeError(f"missing oracle refs for {task}")
            case_timeout = _case_timeout_sec(task)
            measured = {}
            for kind in ("baseline", "incumbent", "invalid"):
                report = output / "report.json"
                report.unlink(missing_ok=True)
                candidate = "/invalid.json" if kind == "invalid" else f"/refs/{kind}.json"
                command = ["--user", "65534:65534", "--network=none", "--read-only", "--tmpfs", "/tmp:rw,size=2g", "--cpus=1", "-v", f"{refs}:/refs:ro", "-v", f"{invalid}:/invalid.json:ro", "-v", f"{output}:/output:rw", image, "python3", "/opt/bench/ldm_grade.py", "--task", task, candidate, "/output/report.json"]
                started = time.monotonic()
                docker_run(command, timeout=case_timeout)
                elapsed = time.monotonic() - started
                if elapsed >= case_timeout:
                    raise RuntimeError(f"{task} {kind}: elapsed {elapsed:.1f}s >= configured timeout_sec {case_timeout}")
                receipt = json.loads(report.read_text(encoding="utf-8"))
                expected = "invalid" if kind == "invalid" else "succeeded"
                if receipt.get("status") != expected:
                    raise RuntimeError(f"{task} {kind}: expected {expected}, got {receipt.get('status')}")
                if kind != "invalid":
                    objective = receipt["metrics"]["objective"]
                    anchor = config["oracle_anchors"][kind + "_objective"]
                    tolerance = config["oracle_anchors"]
                    if not math.isfinite(objective) or (anchor is not None and not math.isclose(objective, anchor, rel_tol=tolerance["rtol"], abs_tol=tolerance["atol"])):
                        raise RuntimeError(f"{task} {kind}: objective {objective} differs from anchor {anchor}")
                    measured[kind] = objective
                rows.append({"task": task, "candidate": kind, "status": expected, "objective": measured.get(kind), "elapsed_s": elapsed})
            if config["direction"] == "minimize" and measured["incumbent"] >= measured["baseline"]:
                raise RuntimeError(f"{task}: incumbent has wrong direction")
            if config["direction"] == "maximize" and measured["incumbent"] <= measured["baseline"]:
                raise RuntimeError(f"{task}: incumbent has wrong direction")
    atomic_json(out, {"image": image, "results": rows})


def revisions(image):
    result = docker_run(["--network=none", image, "sh", "-c", "for f in /opt/build-revisions/*; do [ -f \"$f\" ] && printf '%s %s\\n' \"${f##*/}\" \"$(cat \"$f\")\"; done; :"], capture_output=True, text=True)
    return dict(line.split() for line in result.stdout.splitlines())


def export_image(image, directory):
    directory.mkdir(parents=True, exist_ok=True)
    name = image.replace(":", "-") + ".tar.gz"
    with tempfile.TemporaryDirectory(prefix=".db50-export-", dir=directory) as temp:
        archive = Path(temp) / name
        with archive.open("wb") as output:
            save = subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE)
            compress = subprocess.run(["gzip", "-c"], stdin=save.stdout, stdout=output, check=False)
            save.stdout.close()
            if save.wait() or compress.returncode:
                raise RuntimeError(f"failed to export {image}")
        digest = hashlib.sha256()
        with archive.open("rb") as file:
            for chunk in iter(lambda: file.read(1024 * 1024), b""):
                digest.update(chunk)
        info = json.loads(run(["docker", "image", "inspect", image], capture_output=True, text=True).stdout)[0]
        row = {"image_tag": image, "image_id": info["Id"], "uncompressed_bytes": info["Size"], "archive": name, "archive_bytes": archive.stat().st_size, "archive_sha256": digest.hexdigest(), "source_revisions": revisions(image)}
        with (directory / ".db50-export.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            manifest = directory / "manifest.json"
            existing = json.loads(manifest.read_text(encoding="utf-8")) if manifest.exists() else {"images": []}
            images = [old for old in existing["images"] if old["image_tag"] != image]
            images.append(row)
            images.sort(key=lambda item: item["image_tag"])
            os.replace(archive, directory / name)
            sums = "".join(f"{item['archive_sha256']}  {item['archive']}\n" for item in images)
            sums_tmp = Path(temp) / "SHA256SUMS.txt"
            sums_tmp.write_text(sums, encoding="utf-8")
            os.replace(sums_tmp, directory / "SHA256SUMS.txt")
            atomic_json(manifest, {"revision": REVISION, "images": images})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default="agent,controller,s1,s2,s3,s4,s5,s6,s7")
    parser.add_argument("--hf-cache-dir", type=Path, default=Path("/Aidata/shared/xingyulu/ldm-rl/cache/hf_db50_97314680"))
    parser.add_argument("--delta-cli", type=Path)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--tag", default="v1")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    selected = args.images.split(",")
    if not selected or len(set(selected)) != len(selected) or any(x not in {"agent", "controller", *NAMES} for x in selected):
        parser.error("--images must be a unique comma-separated subset of agent,controller,s1,...,s7")
    if args.delta_cli and not args.delta_cli.is_file():
        parser.error("--delta-cli must be a file")
    all_tasks = json.loads((HERE / "scorer_manifest.json").read_text(encoding="utf-8"))["tasks"]
    selected_tasks = {task: cfg for task, cfg in all_tasks.items() if cfg["pack"].split("_")[0] in selected}
    if selected_tasks:
        fetch_if_missing(args.hf_cache_dir, selected_tasks)
    for selector in selected:
        tasks = {task: cfg for task, cfg in selected_tasks.items() if cfg["pack"].startswith(selector + "_")}
        image = docker_build(selector, args.tag, args.hf_cache_dir, tasks, args.delta_cli)
        if not args.skip_verify:
            if selector in NAMES:
                pack = next(iter(tasks.values()))["pack"]
                output = (args.export_dir or Path.cwd()) / f"oracle_probe_{pack}.json"
                verify_scorer(image, tasks, args.hf_cache_dir, output)
            else:
                verify_basic(selector, image, args.delta_cli)
        if args.export_dir:
            export_image(image, args.export_dir)


if __name__ == "__main__":
    def terminate(signum, _frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, terminate)
    main()
