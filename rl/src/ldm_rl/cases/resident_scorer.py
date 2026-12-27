"""Generic persistent JSONL Docker scorer, worker pools, and image routing."""

from __future__ import annotations

import collections
import contextlib
import json
import queue
import shutil
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path, PurePosixPath
from typing import Any

from ldm_rl.cases.scorer import (
    LocalDockerScorer,
    Mount,
    ScorerInfraError,
    ScorerRunner,
    format_docker_gpu_arg,
    notify_scorer_dispatch,
)

_PER_JOB_RO_TARGETS = frozenset({"/input/candidate.json", "/verifier/task_spec.json"})


def _normalize_posix_target(raw: str) -> str:
    val = str(raw).strip()
    if not val or not val.startswith("/"):
        raise ValueError(f"static mount target must be an absolute POSIX path: {raw!r}")
    if "\x00" in val:
        raise ValueError(f"static mount target must not contain NUL bytes: {raw!r}")
    raw_path = PurePosixPath(val)
    if ".." in raw_path.parts:
        raise ValueError(f"static mount target must not contain parent traversal: {raw!r}")
    norm = str(raw_path)
    return norm if norm == "/" else norm.rstrip("/")


def _normalize_static_mounts(
    static_mounts: list[tuple[str | Path, str]] | dict[str, str | Path] | None,
) -> dict[str, Path]:
    if not static_mounts:
        return {}
    normalized: dict[str, Path] = {}
    if isinstance(static_mounts, dict):
        items = [(src, target) for target, src in static_mounts.items()]
    elif isinstance(static_mounts, (list, tuple)):
        items = []
        for entry in static_mounts:
            if isinstance(entry, dict):
                if "source" not in entry or "target" not in entry:
                    raise ValueError(f"static mount mapping must contain 'source' and 'target': {entry!r}")
                items.append((entry["source"], entry["target"]))
            elif isinstance(entry, (list, tuple)) and len(entry) == 2:
                items.append((entry[0], entry[1]))
            else:
                raise ValueError(f"unsupported static mount entry: {entry!r}")
    else:
        raise ValueError(f"unsupported static_mounts type: {type(static_mounts).__name__}")

    for raw_src, raw_target in items:
        if raw_src is None or not str(raw_src).strip():
            raise ValueError(f"static mount source must be non-empty for target {raw_target!r}")
        target = _normalize_posix_target(raw_target)
        if target in normalized:
            raise ValueError(f"duplicate static mount target: {target!r}")
        normalized[target] = Path(raw_src).expanduser().resolve()
    return normalized


def _normalize_entrypoint(entrypoint: list[str] | tuple[str, ...] | None) -> list[str]:
    if not isinstance(entrypoint, (list, tuple)) or not entrypoint:
        raise ValueError("resident worker entrypoint must be a non-empty list of strings")
    result: list[str] = []
    for tok in entrypoint:
        if not isinstance(tok, str) or not tok.strip():
            raise ValueError(f"resident worker entrypoint tokens must be non-empty strings: {entrypoint!r}")
        result.append(tok)
    return result


def _normalize_gpu_id(raw: Any) -> str:
    if isinstance(raw, bool):
        raise ValueError(f"invalid boolean GPU ID: {raw!r}")
    if isinstance(raw, int):
        if raw < 0:
            raise ValueError(f"invalid negative GPU ID: {raw!r}")
        return str(raw)
    if isinstance(raw, str):
        val = raw.strip()
        if not val:
            raise ValueError("GPU ID must be non-empty")
        return val
    raise ValueError(f"unsupported GPU ID: {raw!r}")


def _extract_task_model_revision(task_spec_src: Path | None) -> str | None:
    if task_spec_src is None or not task_spec_src.is_file():
        return None
    try:
        doc = json.loads(task_spec_src.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    if isinstance(doc, dict):
        rev = doc.get("model_revision")
        if isinstance(rev, str) and rev.strip():
            return rev.strip()
    return None


def _inspect_docker_image_id(image: str) -> str:
    """Return the immutable Docker image ID (``sha256:...``) for a local image ref."""
    try:
        proc = subprocess.run(
            ["docker", "image", "inspect", "--format", "{{.Id}}", image],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        raise ScorerInfraError(
            f"failed to inspect docker image {image!r}: {type(exc).__name__}: {exc}",
            ambiguous=False,
        ) from exc
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "").strip()
        raise ScorerInfraError(
            f"docker image inspect failed for {image!r} (rc={proc.returncode}): {detail or 'unknown error'}",
            ambiguous=False,
        )
    img_id = (proc.stdout or "").strip()
    if not img_id.startswith("sha256:") or len(img_id) <= len("sha256:"):
        raise ScorerInfraError(
            f"unexpected docker image id for {image!r}: {img_id!r}",
            ambiguous=False,
        )
    return img_id


def _try_remove_docker_container(container_name: str) -> tuple[bool, str | None]:
    try:
        proc = subprocess.run(
            ["docker", "rm", "-f", container_name],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return False, f"docker rm -f {container_name} failed: {type(exc).__name__}: {exc}"
    if proc.returncode == 0:
        return True, None
    combined = f"{proc.stderr or ''} {proc.stdout or ''}".strip()
    if "no such container" in combined.lower():
        return True, None
    return False, f"docker rm -f {container_name} exited {proc.returncode}: {combined or 'unknown error'}"


def _validate_result_envelope(resp: Any, job_id: str) -> tuple[str, int, str, Any]:
    if not isinstance(resp, dict):
        raise ValueError("response is not a JSON object")
    if resp.get("type") != "result":
        raise ValueError(f"unexpected response type {resp.get('type')!r}")
    if resp.get("id") != job_id:
        raise ValueError(f"mismatched response id {resp.get('id')!r} != {job_id!r}")

    status = resp.get("status")
    if not isinstance(status, str) or not status.strip():
        raise ValueError(f"invalid response status {status!r}")
    status = status.strip()

    exit_code = resp.get("exit_code")
    if isinstance(exit_code, bool) or not isinstance(exit_code, int):
        raise ValueError(f"invalid response exit_code {exit_code!r}")

    reward_path = resp.get("reward_path")
    if reward_path is not None and (not isinstance(reward_path, str) or not reward_path.strip()):
        raise ValueError(f"invalid response reward_path {reward_path!r}")

    if status == "infra_error":
        if exit_code != 2:
            raise ValueError(f"infra_error response must have exit_code=2, got {exit_code}")
        if reward_path is not None:
            raise ValueError(f"infra_error response must have reward_path=null, got {reward_path!r}")
    else:
        if exit_code != 0:
            raise ValueError(f"status {status!r} must have exit_code=0, got {exit_code}")

    report_path = resp.get("report_path")
    if not isinstance(report_path, str) or not report_path.strip():
        raise ValueError(f"missing or invalid report_path {report_path!r}")

    return status, int(exit_code), report_path, reward_path


class ResidentJsonlDockerScorer:
    """One persistent Docker container speaking a line-delimited JSONL scorer protocol.

    Implements ``ScorerRunner`` so ``db_evaluate()`` / ``CaseAdapter`` can reuse loaded
    weights or runtime state across jobs without cold-starting containers or transferring
    large read-only asset directories.
    """

    name = "resident_jsonl"
    supports_resources = True

    def __init__(
        self,
        *,
        image: str | None = None,
        entrypoint: list[str] | tuple[str, ...] | None = None,
        static_mounts: list[tuple[str | Path, str]] | dict[str, str | Path] | None = None,
        gpu: int | str | None = None,
        expected_model_revision: str | None = None,
        expected_image_id: str | None = None,
        run_dir: str | Path | None = None,
        run_id: str | None = None,
        init_timeout_sec: float = 420.0,
        cpus: int = 8,
        memory_gb: int = 48,
        pids_limit: int = 512,
        tmpfs_size: str = "4g",
        command_override: list[str] | None = None,
        container_work_dir: str | None = None,
        stderr_buffer_lines: int = 200,
    ) -> None:
        self._image = image
        self._command_override = list(command_override) if command_override is not None else None
        if self._command_override is None:
            self._entrypoint: list[str] = _normalize_entrypoint(entrypoint)
        elif entrypoint is not None:
            self._entrypoint = _normalize_entrypoint(entrypoint)
        else:
            self._entrypoint = []
        self._static_mounts: dict[str, Path] = _normalize_static_mounts(static_mounts)
        self._gpu = gpu
        if expected_model_revision is not None and not str(expected_model_revision).strip():
            raise ValueError("expected_model_revision must be non-empty when provided")
        self._expected_model_revision = (
            str(expected_model_revision).strip() if expected_model_revision is not None else None
        )
        if expected_image_id is not None and not str(expected_image_id).strip():
            raise ValueError("expected_image_id must be non-empty when provided")
        self._expected_image_id = (
            str(expected_image_id).strip() if expected_image_id is not None else None
        )
        self._explicit_run_dir = Path(run_dir).expanduser().resolve() if run_dir is not None else None
        self._managed_run_dir: Path | None = None
        self._run_id = run_id or f"ldmrl-{uuid.uuid4().hex[:12]}"
        self._init_timeout_sec = float(init_timeout_sec)
        self._cpus = int(cpus)
        self._memory_gb = int(memory_gb)
        self._pids_limit = int(pids_limit)
        self._tmpfs_size = str(tmpfs_size)
        self._container_work_dir_override = container_work_dir
        self._stderr_buffer_lines = max(1, int(stderr_buffer_lines))

        self._lock = threading.Lock()
        self._proc: subprocess.Popen[bytes] | None = None
        self._active_image: str | None = None
        self._active_gpu: str | None = None
        self._active_static_mounts: dict[str, Path] = {}
        self._active_model_revision: str | None = None
        self._container_name: str | None = None
        self._cleanup_failed = False
        self._cleanup_error: str | None = None
        self._stdout_queue: queue.Queue[bytes | None] | None = None
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=self._stderr_buffer_lines)
        self._ready_info: dict[str, Any] | None = None
        self._closed = False

    @property
    def ready_info(self) -> dict[str, Any] | None:
        return dict(self._ready_info) if self._ready_info is not None else None

    @property
    def stderr_tail(self) -> list[str]:
        return list(self._stderr_tail)

    @property
    def cleanup_failed(self) -> bool:
        return self._cleanup_failed

    def descriptor(self, image: str) -> dict[str, str]:
        desc = {"runner": self.name, "image": image}
        if self._active_model_revision:
            desc["model_revision"] = self._active_model_revision
        return desc

    def __enter__(self) -> ResidentJsonlDockerScorer:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def _ensure_work_dir(self) -> Path:
        if self._explicit_run_dir is not None:
            self._explicit_run_dir.mkdir(parents=True, exist_ok=True)
            with contextlib.suppress(OSError):
                self._explicit_run_dir.chmod(0o755)
            return self._explicit_run_dir
        if self._managed_run_dir is None or not self._managed_run_dir.is_dir():
            created = Path(tempfile.mkdtemp(prefix="ldm-resident-worker-"))
            created.chmod(0o755)
            self._managed_run_dir = created
        return self._managed_run_dir

    def _container_work_dir(self, host_work_dir: Path) -> str:
        if self._container_work_dir_override is not None:
            return self._container_work_dir_override.rstrip("/") or "/"
        if self._command_override is not None:
            return str(host_work_dir)
        return "/work"

    def _validate_job_mounts(
        self,
        mounts: list[Mount],
        reference_mounts: dict[str, Path],
        *,
        strict_empty: bool = False,
    ) -> None:
        if not reference_mounts:
            if not strict_empty:
                return
            for src, target, ro in mounts:
                if not ro:
                    continue
                if _normalize_posix_target(target) in _PER_JOB_RO_TARGETS:
                    continue
                raise ScorerInfraError(
                    f"resident worker has no active static mount for requested {target!r} ({src})",
                    ambiguous=False,
                )
            return
        for src, target, ro in mounts:
            if not ro:
                continue
            norm_target = _normalize_posix_target(target)
            if norm_target in _PER_JOB_RO_TARGETS:
                continue
            src_path = Path(src).expanduser().resolve()
            if norm_target in reference_mounts:
                expected_src = reference_mounts[norm_target]
                if src_path != expected_src:
                    raise ScorerInfraError(
                        f"resident worker static mount mismatch for {norm_target!r}: "
                        f"configured {expected_src}, job requested {src_path}",
                        ambiguous=False,
                    )
                continue
            target_parent = PurePosixPath(norm_target).parent
            prefix_matches = [
                (ref_target, ref_host)
                for ref_target, ref_host in reference_mounts.items()
                if norm_target.startswith(ref_target + "/")
            ]
            matched = False
            if prefix_matches:
                best_ref_target, best_ref_host = max(prefix_matches, key=lambda item: len(item[0]))
                rel_target = PurePosixPath(norm_target).relative_to(PurePosixPath(best_ref_target))
                expected_sub = (best_ref_host / Path(*rel_target.parts)).resolve()
                matched = src_path == expected_sub
            else:
                for ref_target, ref_host in reference_mounts.items():
                    if not (src_path == ref_host or ref_host in src_path.parents):
                        continue
                    ref_parent = PurePosixPath(ref_target).parent
                    if ref_parent != PurePosixPath("/") and target_parent == ref_parent:
                        matched = True
                        break
            if not matched:
                raise ScorerInfraError(
                    f"resident worker static mount {norm_target!r} ({src_path}) is not backed by "
                    "a compatible configured static mount",
                    ambiguous=False,
                )

    def _resolve_static_mounts(self, mounts: list[Mount]) -> dict[str, Path]:
        if self._static_mounts:
            self._validate_job_mounts(mounts, self._static_mounts)
            return dict(self._static_mounts)
        inferred: dict[str, Path] = {}
        for src, target, ro in mounts:
            if not ro:
                continue
            norm_target = _normalize_posix_target(target)
            if norm_target in _PER_JOB_RO_TARGETS:
                continue
            src_path = Path(src).expanduser().resolve()
            if src_path.is_dir():
                inferred[norm_target] = src_path
        return inferred

    def _resolve_gpu_arg(self, resources: dict[str, Any] | None) -> str | None:
        ctor_gpu = format_docker_gpu_arg(self._gpu)
        req_gpu = (
            format_docker_gpu_arg(resources["gpu"])
            if resources is not None and "gpu" in resources
            else None
        )
        if ctor_gpu is not None and req_gpu is not None and ctor_gpu != req_gpu:
            raise ScorerInfraError(
                f"resident worker GPU mismatch: configured {ctor_gpu!r}, job requested {req_gpu!r}",
                ambiguous=False,
            )
        return ctor_gpu if ctor_gpu is not None else req_gpu

    def _resolve_expected_model_revision(self, task_model_revision: str | None) -> str | None:
        if (
            self._expected_model_revision is not None
            and task_model_revision is not None
            and self._expected_model_revision != task_model_revision
        ):
            raise ScorerInfraError(
                f"resident worker model_revision mismatch: configured {self._expected_model_revision!r}, "
                f"task declared {task_model_revision!r}",
                ambiguous=False,
            )
        return self._expected_model_revision or task_model_revision

    def _build_docker_command(
        self,
        *,
        image: str,
        container_name: str,
        work_dir: Path,
        static_mounts: dict[str, Path],
        gpu_arg: str | None,
        resources: dict[str, Any] | None,
    ) -> list[str]:
        del resources  # Never allow per-job resources to exceed the worker's configured limits.
        argv = [
            "docker", "run", "-i", "--rm", "--pull=never",
            "--name", container_name,
            "--network=none",
            f"--cpus={self._cpus}",
            f"--memory={self._memory_gb}g",
            f"--pids-limit={self._pids_limit}",
            "--read-only",
            "--cap-drop=ALL",
            "--security-opt=no-new-privileges",
            "--user", "65534:65534",
            "--tmpfs", f"/tmp:rw,exec,size={self._tmpfs_size},mode=1777",
            "--label", "ldm-rl-resident=1",
            "--label", f"ldm-run-id={self._run_id}",
        ]
        if gpu_arg is not None:
            argv.extend(["--gpus", gpu_arg])
        for target, host_path in static_mounts.items():
            argv.extend(["-v", f"{host_path}:{target}:ro"])
        argv.extend([
            "-v", f"{work_dir}:/work:rw",
            image,
            *self._entrypoint,
        ])
        return argv

    def _start_readers(self, proc: subprocess.Popen[bytes]) -> queue.Queue[bytes | None]:
        out_q: queue.Queue[bytes | None] = queue.Queue()
        tail = self._stderr_tail
        tail.clear()

        def _drain_stderr() -> None:
            assert proc.stderr is not None
            try:
                for raw in iter(proc.stderr.readline, b""):
                    tail.append(raw.decode("utf-8", errors="replace").rstrip("\r\n"))
            except (OSError, ValueError):
                pass

        def _read_stdout() -> None:
            assert proc.stdout is not None
            try:
                for raw in iter(proc.stdout.readline, b""):
                    out_q.put(raw)
            except (OSError, ValueError):
                pass
            finally:
                out_q.put(None)

        threading.Thread(target=_drain_stderr, name="ldm-resident-stderr", daemon=True).start()
        threading.Thread(target=_read_stdout, name="ldm-resident-stdout", daemon=True).start()
        return out_q

    def _stderr_summary(self) -> str:
        if not self._stderr_tail:
            return ""
        snippet = " | ".join(list(self._stderr_tail)[-10:])
        return f" (stderr: {snippet})"

    def _kill_locked(self) -> bool:
        proc = self._proc
        container_name = self._container_name
        is_docker = self._command_override is None

        self._proc = None
        self._active_image = None
        self._active_gpu = None
        self._active_static_mounts = {}
        self._active_model_revision = None
        self._stdout_queue = None
        self._ready_info = None

        if proc is not None and proc.stdin is not None:
            with contextlib.suppress(OSError):
                proc.stdin.close()

        cleanup_ok = True
        if is_docker and container_name:
            ok, err = _try_remove_docker_container(container_name)
            if ok:
                self._container_name = None
                self._cleanup_failed = False
                self._cleanup_error = None
            else:
                # Retain container name and block replacement until cleanup succeeds.
                self._container_name = container_name
                self._cleanup_failed = True
                self._cleanup_error = err
                cleanup_ok = False
        else:
            self._container_name = None
            self._cleanup_failed = False
            self._cleanup_error = None

        if proc is not None:
            if proc.poll() is None:
                with contextlib.suppress(OSError):
                    proc.terminate()
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    with contextlib.suppress(OSError):
                        proc.kill()
                    with contextlib.suppress(subprocess.TimeoutExpired, OSError):
                        proc.wait(timeout=5)
            for stream in (proc.stdout, proc.stderr):
                if stream is not None:
                    with contextlib.suppress(OSError):
                        stream.close()
        return cleanup_ok

    def retry_cleanup(self) -> bool:
        """Retry removing a container whose previous ``docker rm -f`` failed."""
        with self._lock:
            if not self._cleanup_failed:
                return True
            if self._command_override is not None or not self._container_name:
                self._cleanup_failed = False
                self._cleanup_error = None
                self._container_name = None
                return True
            ok, err = _try_remove_docker_container(self._container_name)
            if ok:
                self._container_name = None
                self._cleanup_failed = False
                self._cleanup_error = None
                return True
            self._cleanup_error = err
            return False

    def _validate_reuse_locked(
        self,
        *,
        image: str,
        mounts: list[Mount],
        resources: dict[str, Any] | None,
        expected_rev: str | None,
    ) -> None:
        if self._active_image is not None and self._active_image != image:
            raise ScorerInfraError(
                f"resident worker is bound to image {self._active_image!r}, got {image!r}",
                ambiguous=False,
            )

        req_gpu = (
            format_docker_gpu_arg(resources["gpu"])
            if resources is not None and "gpu" in resources
            else None
        )
        if req_gpu is not None and self._active_gpu != req_gpu:
            raise ScorerInfraError(
                f"resident worker is bound to gpu={self._active_gpu!r}, job requested gpu={req_gpu!r}",
                ambiguous=False,
            )

        self._validate_job_mounts(mounts, self._active_static_mounts, strict_empty=True)

        if expected_rev is not None and self._active_model_revision != expected_rev:
            raise ScorerInfraError(
                f"resident worker is bound to model_revision={self._active_model_revision!r}, "
                f"job requires {expected_rev!r}",
                ambiguous=False,
            )

    def _ensure_started_locked(
        self,
        image: str,
        mounts: list[Mount],
        resources: dict[str, Any] | None,
        *,
        task_model_revision: str | None = None,
    ) -> None:
        if self._closed:
            raise ScorerInfraError("resident worker is closed", ambiguous=False)
        if self._cleanup_failed:
            raise ScorerInfraError(
                f"previous container {self._container_name!r} failed cleanup ({self._cleanup_error}); "
                "refusing to launch replacement worker until cleanup succeeds",
                ambiguous=False,
            )

        expected_rev = self._resolve_expected_model_revision(task_model_revision)
        is_docker = self._command_override is None

        if self._proc is not None:
            if self._proc.poll() is None:
                self._validate_reuse_locked(
                    image=image,
                    mounts=mounts,
                    resources=resources,
                    expected_rev=expected_rev,
                )
                return
            if not self._kill_locked():
                raise ScorerInfraError(
                    f"previous container {self._container_name!r} failed cleanup ({self._cleanup_error}); "
                    "refusing to launch replacement worker until cleanup succeeds",
                    ambiguous=False,
                )

        static_mounts = self._resolve_static_mounts(mounts)
        effective_gpu = self._resolve_gpu_arg(resources)

        work_dir = self._ensure_work_dir()
        container_name = f"ldm-resident-worker-{uuid.uuid4().hex[:12]}"
        if not is_docker:
            assert self._command_override is not None
            argv = list(self._command_override)
        else:
            launch_image = image
            if self._expected_image_id is not None:
                actual_image_id = _inspect_docker_image_id(image)
                if actual_image_id != self._expected_image_id:
                    raise ScorerInfraError(
                        f"resident worker image ID mismatch for {image!r}: "
                        f"expected {self._expected_image_id!r}, got {actual_image_id!r}",
                        ambiguous=False,
                    )
                # Launch by immutable image ID to eliminate tag-rebind TOCTOU.
                launch_image = actual_image_id
            argv = self._build_docker_command(
                image=launch_image,
                container_name=container_name,
                work_dir=work_dir,
                static_mounts=static_mounts,
                gpu_arg=effective_gpu,
                resources=resources,
            )

        try:
            proc = subprocess.Popen(
                argv,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
            )
        except OSError as exc:
            raise ScorerInfraError(f"failed to start resident worker: {exc}", ambiguous=False) from exc

        self._proc = proc
        self._active_image = image
        self._active_gpu = effective_gpu
        self._active_static_mounts = static_mounts
        self._container_name = container_name
        self._stdout_queue = self._start_readers(proc)

        try:
            raw_ready = self._stdout_queue.get(timeout=self._init_timeout_sec)
        except queue.Empty as exc:
            detail = self._stderr_summary()
            self._kill_locked()
            raise ScorerInfraError(
                f"resident worker timed out waiting for ready handshake after {self._init_timeout_sec}s{detail}",
                ambiguous=False,
            ) from exc

        if raw_ready is None:
            rc = proc.poll()
            detail = self._stderr_summary()
            self._kill_locked()
            raise ScorerInfraError(
                f"resident worker exited before ready handshake (rc={rc}){detail}",
                ambiguous=False,
            )

        try:
            ready = json.loads(raw_ready.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            detail = self._stderr_summary()
            self._kill_locked()
            raise ScorerInfraError(
                f"malformed ready handshake from resident worker: {exc}{detail}",
                ambiguous=False,
            ) from exc

        if not isinstance(ready, dict) or ready.get("type") != "ready":
            detail = self._stderr_summary()
            self._kill_locked()
            raise ScorerInfraError(
                f"unexpected ready handshake from resident worker: {ready!r}{detail}",
                ambiguous=False,
            )

        raw_rev = ready.get("model_revision")
        actual_rev = raw_rev.strip() if isinstance(raw_rev, str) and raw_rev.strip() else None
        if expected_rev is not None:
            if actual_rev is None:
                detail = self._stderr_summary()
                self._kill_locked()
                raise ScorerInfraError(
                    f"ready handshake missing non-empty model_revision: {ready!r}{detail}",
                    ambiguous=False,
                )
            if actual_rev != expected_rev:
                detail = self._stderr_summary()
                self._kill_locked()
                raise ScorerInfraError(
                    f"resident worker model_revision mismatch: expected {expected_rev!r}, got {actual_rev!r}{detail}",
                    ambiguous=False,
                )

        self._ready_info = ready
        self._active_model_revision = actual_rev

    def start(self, image: str | None = None) -> dict[str, Any]:
        """Explicitly start the persistent worker and wait for its ready handshake."""
        target_image = image or self._image
        if not target_image:
            raise ValueError("resident worker image is required")
        with self._lock:
            self._ensure_started_locked(target_image, [], None)
            assert self._ready_info is not None
            return dict(self._ready_info)

    def close(self) -> None:
        """Stop and remove the persistent worker container and managed scratch directory."""
        with self._lock:
            self._closed = True
            name = self._container_name
            if self._cleanup_failed and self._proc is None:
                ok = False
                if self._command_override is not None or not self._container_name:
                    self._cleanup_failed = False
                    self._cleanup_error = None
                    self._container_name = None
                    ok = True
                else:
                    ok, err = _try_remove_docker_container(self._container_name)
                    if ok:
                        self._container_name = None
                        self._cleanup_failed = False
                        self._cleanup_error = None
                    else:
                        self._cleanup_error = err
            else:
                ok = self._kill_locked()
            if ok and self._managed_run_dir is not None:
                shutil.rmtree(self._managed_run_dir, ignore_errors=True)
                self._managed_run_dir = None
            if not ok:
                raise ScorerInfraError(
                    f"failed to remove resident worker container {name}",
                    ambiguous=True,
                )

    def _resolve_job_out_file(
        self,
        resp_path: str,
        *,
        container_out_dir: str,
        host_job_out_dir: Path,
    ) -> Path | None:
        out_root = host_job_out_dir.resolve()
        prefix = container_out_dir.rstrip("/") + "/"
        if resp_path.startswith(prefix):
            rel_str = resp_path[len(prefix):]
            rel_path = Path(rel_str)
            if not rel_str or rel_path.is_absolute() or ".." in rel_path.parts:
                return None
            cur = host_job_out_dir
            for part in rel_path.parts:
                cur = cur / part
                if cur.is_symlink():
                    return None
            mapped = cur.resolve()
        else:
            direct = Path(resp_path)
            rel_path = None
            base_dir: Path | None = None
            for base in (host_job_out_dir, out_root):
                try:
                    rel_path = direct.relative_to(base)
                    base_dir = base
                    break
                except ValueError:
                    continue
            if rel_path is None or base_dir is None or not rel_path.parts or ".." in rel_path.parts:
                return None
            cur = base_dir
            for part in rel_path.parts:
                cur = cur / part
                if cur.is_symlink():
                    return None
            mapped = cur.resolve()
        if out_root in mapped.parents and mapped.is_file():
            return mapped
        return None

    def _copy_contained_output_file(
        self,
        *,
        resp_path: Any,
        default_name: str,
        dst_dir: Path,
        container_out_dir: str,
        host_job_out_dir: Path,
    ) -> bool:
        if isinstance(resp_path, str) and resp_path:
            src = self._resolve_job_out_file(
                resp_path,
                container_out_dir=container_out_dir,
                host_job_out_dir=host_job_out_dir,
            )
            if src is None:
                raise ValueError(f"output path {resp_path!r} escapes job output directory or is missing")
        else:
            candidate = host_job_out_dir / default_name
            if not candidate.exists() and not candidate.is_symlink():
                return False
            src = self._resolve_job_out_file(
                str(candidate),
                container_out_dir=container_out_dir,
                host_job_out_dir=host_job_out_dir,
            )
            if src is None:
                raise ValueError(f"default output file {default_name!r} is unsafe or not a regular file")
        shutil.copyfile(src, dst_dir / default_name)
        return True

    def run(
        self,
        image: str,
        mounts: list[Mount],
        command: list[str],
        seconds: float,
        env: dict[str, str],
        *,
        resources: dict[str, Any] | None = None,
    ) -> int:
        del command, env  # Worker uses its persistent JSONL protocol.
        candidate_src: Path | None = None
        task_spec_src: Path | None = None
        output_dst: Path | None = None

        for src, target, readonly in mounts:
            target_name = PurePosixPath(target).name
            if readonly and (target == "/input/candidate.json" or target_name == "candidate.json"):
                candidate_src = Path(src)
            elif readonly and (target == "/verifier/task_spec.json" or target_name == "task_spec.json"):
                task_spec_src = Path(src)
            elif not readonly and (target == "/output" or output_dst is None):
                output_dst = Path(src)

        if candidate_src is None or not candidate_src.is_file():
            raise ValueError("resident scorer requires a read-only candidate.json mount")
        if output_dst is None:
            raise ValueError("resident scorer requires a writable /output mount")

        task_model_revision = _extract_task_model_revision(task_spec_src)

        with self._lock:
            self._ensure_started_locked(
                image,
                mounts,
                resources,
                task_model_revision=task_model_revision,
            )
            assert self._proc is not None and self._proc.stdin is not None and self._stdout_queue is not None
            assert self._container_name is not None

            host_work_dir = self._ensure_work_dir()
            c_work_dir = self._container_work_dir(host_work_dir)
            job_id = uuid.uuid4().hex
            job_dir = host_work_dir / job_id
            job_out_dir = job_dir / "out"
            try:
                job_dir.mkdir(parents=True, exist_ok=False)
                job_dir.chmod(0o755)
                job_out_dir.mkdir(parents=True, exist_ok=False)
                job_out_dir.chmod(0o777)

                cand_dst = job_dir / "candidate.json"
                shutil.copyfile(candidate_src, cand_dst)
                cand_dst.chmod(0o644)

                c_job_dir = f"{c_work_dir.rstrip('/')}/{job_id}"
                task_spec_req: str | None = None
                if task_spec_src is not None and task_spec_src.is_file():
                    spec_dst = job_dir / "task_spec.json"
                    shutil.copyfile(task_spec_src, spec_dst)
                    spec_dst.chmod(0o644)
                    task_spec_req = f"{c_job_dir}/task_spec.json"

                request = {
                    "id": job_id,
                    "task_spec_path": task_spec_req,
                    "candidate_path": f"{c_job_dir}/candidate.json",
                    "out_dir": f"{c_job_dir}/out",
                }

                notify_scorer_dispatch({"container": self._container_name, "job_id": job_id})
                try:
                    payload = (json.dumps(request, separators=(",", ":")) + "\n").encode("utf-8")
                    self._proc.stdin.write(payload)
                    self._proc.stdin.flush()
                except OSError as exc:
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"failed to send job {job_id} to resident worker: {exc}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    ) from exc

                try:
                    raw_resp = self._stdout_queue.get(timeout=seconds)
                except queue.Empty as exc:
                    self._kill_locked()
                    raise TimeoutError("scorer timed out") from exc

                if raw_resp is None:
                    rc = self._proc.poll()
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"resident worker terminated unexpectedly during job {job_id} (rc={rc}){detail}",
                        ambiguous=True,
                        job_id=job_id,
                    )

                try:
                    resp = json.loads(raw_resp.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"malformed JSONL response from resident worker for job {job_id}: {exc}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    ) from exc

                try:
                    status, exit_code, report_path, reward_path = _validate_result_envelope(resp, job_id)
                except ValueError as exc:
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"invalid response protocol from resident worker for job {job_id}: {exc}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    ) from exc

                c_job_out_dir = f"{c_job_dir}/out"
                try:
                    report_src = self._resolve_job_out_file(
                        report_path,
                        container_out_dir=c_job_out_dir,
                        host_job_out_dir=job_out_dir,
                    )
                except (OSError, ValueError) as exc:
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"failed to resolve resident worker report_path {report_path!r} "
                        f"for job {job_id}: {exc}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    ) from exc
                if report_src is None:
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"resident worker reported missing or invalid report_path {report_path!r} "
                        f"for job {job_id}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    )
                try:
                    report_bytes = report_src.read_bytes()
                    report_doc = json.loads(report_bytes.decode("utf-8"))
                except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"resident worker wrote unreadable report.json for job {job_id}: {exc}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    ) from exc
                if not isinstance(report_doc, dict):
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"resident worker report.json is not a JSON object for job {job_id}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    )
                raw_report_status = report_doc.get("status")
                if not isinstance(raw_report_status, str) or not raw_report_status.strip():
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"resident worker report.json missing non-empty status for job {job_id}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    )
                report_status = raw_report_status.strip()
                report_reason = report_doc.get("reason")
                statuses_compatible = (
                    report_status == status
                    or (
                        exit_code == 0
                        and status not in ("succeeded", "infra_error")
                        and report_status == "invalid"
                        and isinstance(report_reason, str)
                        and report_reason.strip() == status
                    )
                )
                if not statuses_compatible:
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"resident worker protocol mismatch for job {job_id}: "
                        f"envelope status={status!r} exit_code={exit_code} but report.json status={report_status!r}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    )
                try:
                    (output_dst / "report.json").write_bytes(report_bytes)
                    self._copy_contained_output_file(
                        resp_path=None,
                        default_name="public_feedback.json",
                        dst_dir=output_dst,
                        container_out_dir=c_job_out_dir,
                        host_job_out_dir=job_out_dir,
                    )
                    if exit_code == 0 and status != "infra_error" and report_status != "infra_error":
                        self._copy_contained_output_file(
                            resp_path=reward_path,
                            default_name="reward.json",
                            dst_dir=output_dst,
                            container_out_dir=c_job_out_dir,
                            host_job_out_dir=job_out_dir,
                        )
                        self._copy_contained_output_file(
                            resp_path=None,
                            default_name="reward.txt",
                            dst_dir=output_dst,
                            container_out_dir=c_job_out_dir,
                            host_job_out_dir=job_out_dir,
                        )
                except (OSError, ValueError) as exc:
                    detail = self._stderr_summary()
                    self._kill_locked()
                    raise ScorerInfraError(
                        f"failed to collect resident worker outputs for job {job_id}: {exc}{detail}",
                        ambiguous=True,
                        job_id=job_id,
                    ) from exc
                return exit_code
            finally:
                shutil.rmtree(job_dir, ignore_errors=True)


def load_resident_scorers_config(deploy: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Load and validate enabled entries from ``deploy.scorers.resident``."""
    scorers_root = (deploy or {}).get("scorers")
    if scorers_root is None:
        return []
    if not isinstance(scorers_root, dict):
        raise ValueError("scorers must be a mapping")
    raw_list = scorers_root.get("resident")
    if raw_list is None:
        return []
    if not isinstance(raw_list, list):
        raise ValueError("scorers.resident must be a list of pool configurations")

    configs: list[dict[str, Any]] = []
    seen_images: set[str] = set()
    for idx, entry in enumerate(raw_list):
        if not isinstance(entry, dict):
            raise ValueError(f"scorers.resident[{idx}] must be a mapping")
        if not bool(entry.get("enabled", True)):
            continue

        image = entry.get("image")
        if not isinstance(image, str) or not image.strip():
            raise ValueError(f"scorers.resident[{idx}].image must be a non-empty string")
        image = image.strip()
        if image in seen_images:
            raise ValueError(f"duplicate enabled resident scorer image: {image!r}")
        seen_images.add(image)

        entrypoint = _normalize_entrypoint(entry.get("entrypoint"))

        raw_gpus = entry.get("gpus")
        if raw_gpus is None:
            gpus: list[str] = []
        elif isinstance(raw_gpus, (list, tuple)):
            gpus = [_normalize_gpu_id(g) for g in raw_gpus if g is not None and str(g).strip() != ""]
        else:
            raise ValueError(f"scorers.resident[{idx}].gpus must be a list of GPU IDs")

        raw_workers = entry.get("workers")
        if raw_workers is not None:
            if isinstance(raw_workers, bool) or not isinstance(raw_workers, int) or raw_workers < 1:
                raise ValueError(f"scorers.resident[{idx}].workers must be an integer >= 1")
            if gpus and raw_workers != len(gpus):
                raise ValueError(
                    f"scorers.resident[{idx}].workers ({raw_workers}) must match len(gpus) ({len(gpus)})"
                )
            workers = raw_workers
        else:
            workers = len(gpus) if gpus else 1

        raw_mounts = entry.get("mounts")
        static_mounts: dict[str, Path] = {}
        if raw_mounts is not None:
            static_mounts = _normalize_static_mounts(raw_mounts)

        expected_image_id = entry.get("expected_image_id")
        if expected_image_id is not None:
            if not isinstance(expected_image_id, str) or not expected_image_id.strip():
                raise ValueError(f"scorers.resident[{idx}].expected_image_id must be non-empty when provided")
            expected_image_id = expected_image_id.strip()

        expected_model_revision = entry.get("expected_model_revision")
        if expected_model_revision is not None:
            if not isinstance(expected_model_revision, str) or not expected_model_revision.strip():
                raise ValueError(f"scorers.resident[{idx}].expected_model_revision must be non-empty when provided")
            expected_model_revision = expected_model_revision.strip()

        name = entry.get("name")
        if name is not None and (not isinstance(name, str) or not name.strip()):
            raise ValueError(f"scorers.resident[{idx}].name must be non-empty when provided")

        configs.append({
            "name": name.strip() if isinstance(name, str) else image,
            "enabled": True,
            "image": image,
            "entrypoint": entrypoint,
            "gpus": gpus,
            "workers": workers,
            "mounts": static_mounts,
            "expected_image_id": expected_image_id,
            "expected_model_revision": expected_model_revision,
            "cpus": int(entry.get("cpus", 8)),
            "memory_gb": int(entry.get("memory_gb", 48)),
            "pids_limit": int(entry.get("pids_limit", 512)),
            "tmpfs_size": str(entry.get("tmpfs_size", "4g")),
            "init_timeout_sec": float(entry.get("init_timeout_sec", 420.0)),
        })
    return configs


class ResidentScorerPool:
    """Thread-safe pool of lazy ``ResidentJsonlDockerScorer`` workers for one image."""

    name = "resident_jsonl_pool"
    supports_resources = True

    def __init__(
        self,
        *,
        image: str,
        entrypoint: list[str] | tuple[str, ...] | None = None,
        gpus: list[str | int] | None = None,
        worker_count: int | None = None,
        static_mounts: list[tuple[str | Path, str]] | dict[str, str | Path] | None = None,
        expected_image_id: str | None = None,
        expected_model_revision: str | None = None,
        cpus: int = 8,
        memory_gb: int = 48,
        pids_limit: int = 512,
        tmpfs_size: str = "4g",
        init_timeout_sec: float = 420.0,
        pool_name: str | None = None,
        workers: list[Any] | None = None,
    ) -> None:
        if not isinstance(image, str) or not image.strip():
            raise ValueError("ResidentScorerPool requires a non-empty image")
        self.image = image.strip()
        self.pool_name = pool_name or self.image
        self.gpus = [_normalize_gpu_id(g) for g in (gpus or ())]
        if workers is not None:
            if not workers:
                raise ValueError("ResidentScorerPool requires at least one worker")
            if self.gpus and len(workers) != len(self.gpus):
                raise ValueError("workers length must match gpus length")
            self._workers: list[Any] = list(workers)
        else:
            if self.gpus:
                if worker_count is not None and worker_count != len(self.gpus):
                    raise ValueError("worker_count must match len(gpus)")
                target_gpus: list[str | None] = list(self.gpus)
            else:
                count = 1 if worker_count is None else int(worker_count)
                if count < 1:
                    raise ValueError("ResidentScorerPool requires worker_count >= 1")
                target_gpus = [None] * count
            norm_entrypoint = _normalize_entrypoint(entrypoint)
            norm_mounts = _normalize_static_mounts(static_mounts)
            self._workers = [
                ResidentJsonlDockerScorer(
                    image=self.image,
                    entrypoint=norm_entrypoint,
                    static_mounts=norm_mounts,
                    gpu=g,
                    expected_image_id=expected_image_id,
                    expected_model_revision=expected_model_revision,
                    cpus=cpus,
                    memory_gb=memory_gb,
                    pids_limit=pids_limit,
                    tmpfs_size=tmpfs_size,
                    init_timeout_sec=init_timeout_sec,
                )
                for g in target_gpus
            ]
        self._queue: queue.Queue[Any] = queue.Queue()
        for worker in self._workers:
            self._queue.put(worker)
        self._close_lock = threading.Lock()
        self._closed = False
        self._unclosed_workers: list[Any] = list(self._workers)

    @classmethod
    def from_config(cls, cfg: dict[str, Any]) -> ResidentScorerPool:
        return cls(
            image=cfg["image"],
            entrypoint=cfg["entrypoint"],
            gpus=cfg.get("gpus") or None,
            worker_count=cfg.get("workers"),
            static_mounts=cfg.get("mounts") or None,
            expected_image_id=cfg.get("expected_image_id"),
            expected_model_revision=cfg.get("expected_model_revision"),
            cpus=cfg.get("cpus", 8),
            memory_gb=cfg.get("memory_gb", 48),
            pids_limit=cfg.get("pids_limit", 512),
            tmpfs_size=cfg.get("tmpfs_size", "4g"),
            init_timeout_sec=cfg.get("init_timeout_sec", 420.0),
            pool_name=cfg.get("name"),
        )

    @property
    def max_workers(self) -> int:
        return len(self._workers)

    def handles(self, image: str, command: list[str] | tuple[str, ...]) -> bool:
        del command  # Route strictly by verifier image match.
        return image == self.image

    def descriptor(self, image: str) -> dict[str, str]:
        desc = {"runner": self.name, "image": image}
        if self.gpus:
            desc["gpus"] = ",".join(self.gpus)
        else:
            desc["workers"] = str(len(self._workers))
        return desc

    def run(
        self,
        image: str,
        mounts: list[Mount],
        command: list[str],
        seconds: float,
        env: dict[str, str],
        *,
        resources: dict[str, Any] | None = None,
    ) -> int:
        with self._close_lock:
            if self._closed:
                raise ScorerInfraError(f"ResidentScorerPool {self.pool_name!r} is closed", ambiguous=False)
        worker = self._queue.get()
        try:
            with self._close_lock:
                if self._closed:
                    raise ScorerInfraError(f"ResidentScorerPool {self.pool_name!r} is closed", ambiguous=False)
            # Strip per-case gpu so GPU-pinned workers stay bound to their allocated device.
            worker_resources = (
                {k: v for k, v in resources.items() if k != "gpu"}
                if resources is not None and self.gpus
                else resources
            )
            return worker.run(image, mounts, command, seconds, env, resources=worker_resources)
        finally:
            self._queue.put(worker)

    def close(self) -> None:
        with self._close_lock:
            self._closed = True
            pending = list(self._unclosed_workers)
            if not pending:
                return
        still_failed: list[Any] = []
        errors: list[str] = []
        for worker in pending:
            close_fn = getattr(worker, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception as exc:  # noqa: BLE001
                    still_failed.append(worker)
                    errors.append(f"{type(exc).__name__}: {exc}")
        with self._close_lock:
            self._unclosed_workers = still_failed
        if errors:
            raise ScorerInfraError(
                f"failed to close one or more resident workers in pool {self.pool_name!r}: "
                + "; ".join(errors),
                ambiguous=True,
            )


class ResidentScorerCollection:
    """Registry routing distinct scorer images to their own ``ResidentScorerPool``."""

    name = "resident_jsonl_pool"
    supports_resources = True

    def __init__(self, pools: list[ResidentScorerPool]) -> None:
        if not pools:
            raise ValueError("ResidentScorerCollection requires at least one pool")
        by_image: dict[str, ResidentScorerPool] = {}
        for pool in pools:
            if pool.image in by_image:
                raise ValueError(f"duplicate resident scorer image: {pool.image!r}")
            by_image[pool.image] = pool
        self._by_image = by_image
        self.pools = list(pools)

    @property
    def images(self) -> tuple[str, ...]:
        return tuple(self._by_image)

    @property
    def max_workers(self) -> int:
        return sum(p.max_workers for p in self.pools)

    def handles(self, image: str, command: list[str] | tuple[str, ...]) -> bool:
        pool = self._by_image.get(image)
        return pool.handles(image, command) if pool is not None else False

    def descriptor(self, image: str) -> dict[str, str]:
        pool = self._by_image.get(image)
        if pool is None:
            raise KeyError(f"no resident scorer pool configured for image {image!r}")
        return pool.descriptor(image)

    def run(
        self,
        image: str,
        mounts: list[Mount],
        command: list[str],
        seconds: float,
        env: dict[str, str],
        *,
        resources: dict[str, Any] | None = None,
    ) -> int:
        pool = self._by_image.get(image)
        if pool is None:
            raise ScorerInfraError(f"no resident scorer pool configured for image {image!r}", ambiguous=False)
        return pool.run(image, mounts, command, seconds, env, resources=resources)

    def close(self) -> None:
        errors: list[str] = []
        for pool in self.pools:
            try:
                pool.close()
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{type(exc).__name__}: {exc}")
        if errors:
            raise ScorerInfraError(
                "failed to close one or more resident scorer pools: " + "; ".join(errors),
                ambiguous=True,
            )


def build_resident_scorer_pool(
    deploy: dict[str, Any] | None,
) -> ResidentScorerPool | ResidentScorerCollection | None:
    """Build a ``ResidentScorerPool`` or ``ResidentScorerCollection`` from ``deploy.scorers.resident``."""
    configs = load_resident_scorers_config(deploy)
    if not configs:
        return None
    pools = [ResidentScorerPool.from_config(cfg) for cfg in configs]
    return pools[0] if len(pools) == 1 else ResidentScorerCollection(pools)


class RoutingScorerRunner:
    """Route matching scorer images to a resident scorer pool and delegate others to fallback."""

    name = "routing"
    supports_resources = True

    def __init__(self, fallback: ScorerRunner, resident_pool: Any) -> None:
        self.fallback = fallback
        self.resident_pool = resident_pool
        self._semaphore: Any = getattr(fallback, "_slot_semaphore", None)

    @property
    def _slot_semaphore(self) -> Any:
        if self._semaphore is not None:
            return self._semaphore
        return getattr(self.fallback, "_slot_semaphore", None)

    @_slot_semaphore.setter
    def _slot_semaphore(self, value: Any) -> None:
        self._semaphore = value
        if getattr(self.fallback, "name", None) != "warm_http" and hasattr(self.fallback, "_slot_semaphore"):
            self.fallback._slot_semaphore = value

    @property
    def needs_world_accessible_mounts(self) -> bool:
        return bool(
            getattr(
                self.fallback,
                "needs_world_accessible_mounts",
                isinstance(self.fallback, LocalDockerScorer),
            )
        )

    def descriptor(self, image: str) -> dict[str, str]:
        if self.resident_pool.handles(image, ()):
            return self.resident_pool.descriptor(image)
        return self.fallback.descriptor(image)

    def run(
        self,
        image: str,
        mounts: list[Mount],
        command: list[str],
        seconds: float,
        env: dict[str, str],
        *,
        resources: dict[str, Any] | None = None,
    ) -> int:
        if self.resident_pool.handles(image, command):
            sem = self._slot_semaphore
            guard = sem if sem is not None else contextlib.nullcontext()
            with guard:
                return self.resident_pool.run(image, mounts, command, seconds, env, resources=resources)
        if getattr(self.fallback, "supports_resources", False):
            return self.fallback.run(image, mounts, command, seconds, env, resources=resources)
        return self.fallback.run(image, mounts, command, seconds, env)
