#!/usr/bin/env python3
"""Build, probe, and export DB87 images from a pinned offline task cache."""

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
    "s8": "pysci-ext", "s9": "geo-cfor", "s10": "py312-bio",
    "s11": "pyscf-dft", "s12": "julia", "s13": "ubuntu-sim",
    "s14": "conda-phys", "s15": "openfoam", "s16": "dafoam",
    "s17": "openmkm",
}

ASSET_TASKS = {
    "s8": {"D856", "D861", "D862", "D865"},
    "s9": {"D857", "D859", "D863", "D864", "D866"},
    "s10": {"D858"}, "s11": {"common", "D790"},
    "s12": {"D772"}, "s13": {"D855"}, "s14": {"common"},
}
ASSETS = {
    "s8": {"D856/ESPEI.tar.gz", "D861/fccee_xsuite_tuning.tar.gz",
           "D862/nemesispy.tar.gz", "D862/wasp43b_miri_ktables.tar.gz",
           "D862/WASP43b_MIRI_Data.zip", "D865/BayesPBPK-tutorial.tar.gz"},
    "s9": {"D857/clipy.tar.gz", "D857/COM_Likelihood_Data-baseline_R3.00.tar.gz",
           "D857/planck_supp_data_and_covmats.tar.gz", "D859/RavenHydroFramework.tar.gz",
           "D859/BMSC.tar.gz", "D863/saga5.5.tar.gz", "D864/CARDAMOM_v2.3.tar.gz",
           "D866/dssat-csm-os.tar.gz", "D866/wheat_bench.tar.gz"},
    "s10": {"D858/petab-benchmark-problems.tar.gz"},
    "s11": {"common/micromamba-linux-64.tar.bz2", "D790/polanyi.tar.gz"},
    "s12": {"D772/PSASimulator.jl.tar.gz"},
    "s13": {"D855/EnergyPlus-26.2.0-4bd7a1f26f-Linux-Ubuntu24.04-x86_64.tar.gz"},
    "s14": {"common/micromamba-linux-64.tar.bz2"},
}


def run(args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def docker_run(args, **kwargs):
    """Remove the uniquely named container even if its Docker client times out."""
    name = f"ldmrl-db87-probe-{uuid.uuid4().hex}"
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
        ignored = ["_verifier_refs", "incumbent.json", "baseline.json"]
        if task == "D561":
            ignored.append("reference.json")
        shutil.copytree(source, context / "tasks" / task / "bench", symlinks=False,
                        ignore=shutil.ignore_patterns(*ignored))
    support = {"s2": {"D049": ["wheels"], "D533": ["requirements.txt"]},
               "s5": {"D517": ["SU2_v8.6.0_linux64-omp.zip"]},
               "s7": {"D525": ["requirements.txt"]},
               "s8": {"D018": ["wheels"], "D294": ["wheels"],
                      "D561": ["wheels", "linux-pins.txt", "linux-wheel-sha256.txt"]},
               "s9": {"D860": ["src"]}, "s10": {"D526": ["requirements.txt"]},
               "s17": {"D823": ["ctml_writer.py"]}}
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
        if not ri2_src.is_file():
            raise RuntimeError(f"missing refractiveindex2 archive: {ri2_src}")
        shutil.copy2(ri2_src, dest / ri2_name)
        digest = hashlib.sha256((dest / ri2_name).read_bytes()).hexdigest()
        if digest != "f37d995a2f5c5ae6a3c33c73c561a6ea59c1fd1c2082c5aefc9db0e173efa1df":
            raise RuntimeError("refractiveindex2 archive differs from the pinned checksum")
    if selector == "s8":
        dest = context / "support/D561/calibration"
        dest.mkdir(parents=True)
        for name in ("baseline.json", "reference.json"):
            shutil.copy2(cache / "final/tasks/D561/tests/verifier_env/payload" / name, dest / name)
    if selector in ASSET_TASKS:
        manifest = json.loads((cache / "support/db87_support_manifest.json").read_text(encoding="utf-8"))
        assets = [item for item in manifest["assets"] if item["path"].split("/", 1)[0] in ASSET_TASKS[selector]]
        found = {item["path"] for item in assets}
        if found != ASSETS[selector] or len(assets) != len(found):
            raise RuntimeError(f"unexpected support assets for {selector}: {found ^ ASSETS[selector]}")
        for item in assets:
            relative = Path(item["path"])
            if relative.is_absolute() or ".." in relative.parts:
                raise RuntimeError(f"invalid support path: {relative}")
            source = cache / "support" / relative
            dest = context / "support" / relative
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, dest)
            digest = hashlib.sha256()
            with dest.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != item["sha256"]:
                raise RuntimeError(f"support checksum mismatch: {relative}")


def image_name(selector, tag):
    tag = tag or ({"controller": "v3", "s6": "v2"}.get(selector, "v1"))
    if selector == "agent":
        return f"ldmrl-db87-agent:{tag}"
    if selector == "controller":
        return f"ldmrl-controller:{tag}"
    return f"ldmrl-scorer-{NAMES[selector]}:{tag}"


def docker_build(selector, tag, cache, tasks, delta):
    image = image_name(selector, tag)
    with tempfile.TemporaryDirectory(prefix="db87-build-") as tmp:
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
        for key in (
            "DEBIAN_MIRROR", "UBUNTU_MIRROR", "UV_INDEX_URL", "CONDA_FORGE_CHANNEL",
            "JULIA_PKG_SERVER", "NPM_REGISTRY", "NODE_IMAGE", "UV_PYTHON_INSTALL_MIRROR",
        ):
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
        program = "test ! -e /opt/bench && test ! -e /opt/db_tasks && test ! -e /root/.delta-infra && test -z \"$(find /opt /workspace -name _verifier_refs -print -quit)\" && test $(pi --version) = 0.85.1 && python -c 'import numpy, scipy, pandas, sklearn, rdkit, networkx, cv2, imageruler'"
    else:
        program = "test ! -e /opt/bench && test ! -e /opt/ldm-rl/rl/tests && test ! -e /root/.delta-infra && python3 /opt/ldm-rl/rl/docker/db87/controller_probe.py"
        if delta:
            program += " --expect-delta-cli"
    docker_run(["--network=none", image, "sh", "-ec", program])


def atomic_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, prefix=".db87-", delete=False, encoding="utf-8") as handle:
        temp = Path(handle.name)
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write("\n")
    os.replace(temp, path)


def _case_timeout_sec(task, case_yaml=None):
    path = Path(case_yaml) if case_yaml is not None else (ROOT / "rl/src/ldm_rl/cases/db87" / task / "case.yaml")
    if not path.is_file():
        raise RuntimeError(f"missing scorer case: {path}")
    in_scorer = False
    for line in path.read_text(encoding="utf-8").splitlines():
        if re.match(r"^scorer:\s*(?:#.*)?$", line):
            in_scorer = True
            continue
        if in_scorer and line and not line[0].isspace() and not line.startswith("#"):
            break
        if in_scorer:
            match = re.match(r"^\s+timeout_sec:\s*(\d+)\s*(?:#.*)?$", line)
            if match:
                return int(match.group(1))
    raise RuntimeError(f"missing scorer.timeout_sec in {path}")


def verify_scorer(image, tasks, cache, out):
    assert_no_proxy(image)
    rows = []
    with tempfile.TemporaryDirectory(prefix="db87-probe-") as temp:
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
                cpus = min(config.get("cpus", 1), os.cpu_count() or config.get("cpus", 1))
                pids_limit = config.get("pids_limit", 512)
                tmpfs_opts = "/tmp:rw,exec,nosuid,size=2g" if config.get("tmpfs_exec") else "/tmp:rw,size=2g"
                command = ["--user", "65534:65534", "--network=none", "--read-only", f"--pids-limit={pids_limit}", "--tmpfs", tmpfs_opts, f"--cpus={cpus}", f"--memory={config.get('memory_gb', 8)}g"]
                if config.get("shm_mb", 0) > 0:
                    command.append(f"--shm-size={config['shm_mb']}m")
                command += ["-v", f"{refs}:/refs:ro", "-v", f"{invalid}:/invalid.json:ro", "-v", f"{output}:/output:rw", image, "python3", "/opt/bench/ldm_grade.py", "--task", task, candidate, "/output/report.json"]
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
                    rtol = tolerance.get(kind + "_rtol", tolerance["rtol"])
                    atol = tolerance.get(kind + "_atol", tolerance["atol"])
                    if not math.isfinite(objective) or (anchor is not None and not math.isclose(objective, anchor, rel_tol=rtol, abs_tol=atol)):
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
    with tempfile.TemporaryDirectory(prefix=".db87-export-", dir=directory) as temp:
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
        with (directory / ".db87-export.lock").open("w") as lock:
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
    parser.add_argument("--images", default=",".join(["agent", "controller", *NAMES]))
    parser.add_argument("--hf-cache-dir", type=Path, default=Path("/Aidata/shared/xingyulu/ldm-rl/cache/hf_db87_97314680"))
    parser.add_argument("--delta-cli", type=Path)
    parser.add_argument("--export-dir", type=Path)
    parser.add_argument("--tag")
    parser.add_argument("--skip-verify", action="store_true")
    args = parser.parse_args()
    selected = args.images.split(",")
    if not selected or len(set(selected)) != len(selected) or any(x not in {"agent", "controller", *NAMES} for x in selected):
        parser.error("--images must be a unique comma-separated subset of agent,controller,s1,...,s17")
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
