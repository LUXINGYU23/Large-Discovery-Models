#!/usr/bin/env python3
"""Lightweight async HTTP scoring daemon for warm scorer sandboxes.

Pure Python 3.6+ standard library with zero third-party dependencies so it can
be injected into any scorer container via ``provider.write`` and run directly.
"""

import argparse
import base64
import binascii
import hashlib
import hmac
import http.server
import json
import math
import os
import re
import secrets
import shutil
import signal
import socketserver
import subprocess
import sys
import tempfile
import threading
import time

HEADER_TIMESTAMP = "X-LDM-Timestamp"
HEADER_NONCE = "X-LDM-Nonce"
HEADER_SIGNATURE = "X-LDM-Signature"

DEFAULT_MAX_BODY_BYTES = 16 * 1024 * 1024
MAX_POLL_WAIT_SEC = 15.0
DEFAULT_TIMESTAMP_SKEW_SEC = 60.0
TERMINAL_STATES = ("done", "timeout", "error")

_JOB_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
_DROP_UID_GID_SNIPPET = (
    "import os,sys; os.setgroups([]); os.setgid(65534); os.setuid(65534); "
    "os.execvp(sys.argv[1], sys.argv[1:])"
)


def _secret_to_bytes(secret):
    if isinstance(secret, bytes):
        return secret.strip()
    return str(secret).strip().encode("utf-8")


def _body_to_bytes(body_bytes):
    if body_bytes is None:
        return b""
    if isinstance(body_bytes, bytes):
        return body_bytes
    if isinstance(body_bytes, bytearray):
        return bytes(body_bytes)
    if isinstance(body_bytes, str):
        return body_bytes.encode("utf-8")
    raise TypeError("body_bytes must be bytes or str")


def _compute_signature(secret_bytes, method, path, body_bytes, ts_str, nonce_str):
    body_hash = hashlib.sha256(body_bytes).hexdigest()
    canonical = "{0}\n{1}\n{2}\n{3}\n{4}".format(
        method.upper(), path, ts_str, nonce_str, body_hash
    )
    return hmac.new(secret_bytes, canonical.encode("utf-8"), hashlib.sha256).hexdigest()


def sign_request(secret, method, path, body_bytes, timestamp=None, nonce=None):
    """Build HMAC-SHA256 authentication headers for a daemon HTTP request."""
    secret_bytes = _secret_to_bytes(secret)
    if not secret_bytes:
        raise ValueError("secret must not be empty")
    body = _body_to_bytes(body_bytes)
    if timestamp is None:
        ts_str = str(int(time.time()))
    elif isinstance(timestamp, (int, float)):
        ts_str = str(int(timestamp))
    else:
        ts_str = str(timestamp)
    nonce_str = secrets.token_hex(16) if nonce is None else str(nonce)
    signature = _compute_signature(secret_bytes, method, path, body, ts_str, nonce_str)
    return {
        HEADER_TIMESTAMP: ts_str,
        HEADER_NONCE: nonce_str,
        HEADER_SIGNATURE: signature,
    }


def _normalize_target(target):
    if not isinstance(target, str) or not target.startswith("/"):
        return ""
    return target.rstrip("/")


def _extract_mount_target(mount):
    if isinstance(mount, dict):
        return mount.get("target", "")
    if isinstance(mount, (tuple, list)) and len(mount) >= 2:
        return str(mount[1])
    if isinstance(mount, str):
        return mount
    return ""


def _token_matches_target(tok, norm_target):
    if not norm_target:
        return False
    if tok == norm_target:
        return True
    prefix = norm_target + "/"
    if tok.startswith(prefix):
        rest = tok[len(prefix):]
        if ".." in rest.split("/"):
            return False
        return True
    return False


def mounts_covered_by_argv(command, mounts):
    """Return True iff every mount target matches at least one standalone argv token."""
    if not command:
        return False
    tokens = [str(tok) for tok in command]
    for mount in mounts:
        norm = _normalize_target(_extract_mount_target(mount))
        if not norm:
            return False
        if not any(_token_matches_target(tok, norm) for tok in tokens):
            return False
    return True


def _extract_remap_pairs(mounts):
    pairs = []
    if isinstance(mounts, dict):
        items = mounts.items()
        for target, mapped in items:
            norm = _normalize_target(str(target))
            if norm:
                pairs.append((norm, str(mapped)))
    else:
        for item in mounts:
            if isinstance(item, dict):
                target = item.get("target", "")
                mapped = item.get("mapped")
                if mapped is None:
                    mapped = item.get("local_path")
                if mapped is None:
                    mapped = item.get("path")
                if mapped is not None:
                    norm = _normalize_target(str(target))
                    if norm:
                        pairs.append((norm, str(mapped)))
            elif isinstance(item, (tuple, list)) and len(item) == 3:
                norm = _normalize_target(str(item[1]))
                if norm:
                    pairs.append((norm, str(item[0])))
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                norm = _normalize_target(str(item[0]))
                if norm:
                    pairs.append((norm, str(item[1])))
    pairs.sort(key=lambda pair: -len(pair[0]))
    return pairs


def remap_command(command, mounts):
    """Remap standalone argv tokens matching mount targets to local mapped paths."""
    pairs = _extract_remap_pairs(mounts)
    remapped = []
    for raw_tok in command:
        tok = str(raw_tok)
        new_tok = tok
        for norm, mapped in pairs:
            if tok == norm:
                new_tok = mapped
                break
            prefix = norm + "/"
            if tok.startswith(prefix):
                rest = tok[len(prefix):]
                if ".." not in rest.split("/"):
                    new_tok = mapped.rstrip("/") + "/" + rest
                    break
        remapped.append(new_tok)
    return remapped


def _safe_relpath(rel):
    if not isinstance(rel, str) or not rel or rel.startswith("/") or "\\" in rel:
        raise ValueError("invalid relative path")
    parts = rel.split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise ValueError("invalid relative path")
    return os.path.join(*parts)


def probe_capabilities(tmp_dir="/tmp", shm_path="/dev/shm"):
    """Measure container /dev/shm size (MiB) and executable /tmp support."""
    shm_mb = 0
    try:
        st = os.statvfs(shm_path)
        block_size = st.f_frsize or st.f_bsize
        shm_mb = int((block_size * st.f_blocks) // (1024 * 1024))
    except OSError:
        shm_mb = 0

    tmp_exec = False
    probe_path = None
    try:
        fd, probe_path = tempfile.mkstemp(prefix=".ldm-exec-probe-", dir=tmp_dir)
        try:
            os.write(fd, b"#!/bin/sh\nexit 0\n")
        finally:
            os.close(fd)
        os.chmod(probe_path, 0o700)
        res = subprocess.run(
            [probe_path],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        tmp_exec = res.returncode == 0
    except Exception:
        tmp_exec = False
    finally:
        if probe_path is not None:
            try:
                os.unlink(probe_path)
            except OSError:
                pass

    return {"shm_mb": shm_mb, "tmp_exec": tmp_exec}


def _build_exec_command(remapped, drop_uid_gid):
    if drop_uid_gid and os.geteuid() == 0:
        setpriv = shutil.which("setpriv")
        if setpriv:
            return [setpriv, "--reuid=65534", "--regid=65534", "--clear-groups"] + list(remapped)
        return [sys.executable, "-c", _DROP_UID_GID_SNIPPET] + list(remapped)
    return list(remapped)


def _chmod_a_rx_tree(root):
    os.chmod(root, 0o755)
    for dirpath, dirnames, filenames in os.walk(root):
        os.chmod(dirpath, 0o755)
        for name in filenames:
            full = os.path.join(dirpath, name)
            if not os.path.islink(full):
                mode = os.stat(full).st_mode & 0o777
                os.chmod(full, mode | 0o444)


def _ensure_dir_mode(path, mode):
    os.makedirs(path, exist_ok=True)
    os.chmod(path, mode)


def _decode_b64(value):
    if not isinstance(value, str):
        raise ValueError("file payload must be base64 string")
    try:
        return base64.b64decode(value.encode("ascii"), validate=True)
    except (binascii.Error, UnicodeEncodeError, ValueError) as exc:
        raise ValueError("invalid base64 payload") from exc


def _validate_and_decode_mounts(mounts):
    if mounts is None:
        return []
    if not isinstance(mounts, list):
        raise ValueError("mounts must be a list")
    parsed = []
    for idx, mount in enumerate(mounts):
        if not isinstance(mount, dict):
            raise ValueError("mount entry must be an object")
        target = mount.get("target")
        if not _normalize_target(target):
            raise ValueError("invalid mount target")
        readonly = bool(mount.get("readonly", True))
        is_dir = bool(mount.get("is_dir", False))
        raw_files = mount.get("files")
        if raw_files is None:
            raw_files = {}
        if not isinstance(raw_files, dict):
            raise ValueError("mount files must be an object")
        decoded_files = {}
        if is_dir:
            for rel, b64_data in raw_files.items():
                safe_rel = _safe_relpath(rel)
                decoded_files[safe_rel] = _decode_b64(b64_data)
        else:
            if "" in raw_files:
                decoded_files[""] = _decode_b64(raw_files[""])
            elif len(raw_files) == 1:
                only_val = next(iter(raw_files.values()))
                decoded_files[""] = _decode_b64(only_val)
            elif len(raw_files) > 1:
                raise ValueError("single-file mount must have at most one file entry")
        parsed.append({
            "idx": idx,
            "target": target,
            "readonly": readonly,
            "is_dir": is_dir,
            "files": decoded_files,
        })
    return parsed


class RequestAuthenticator:
    """Verify HMAC-SHA256 request signatures with timestamp skew and replay checks."""

    def __init__(self, secret_bytes, timestamp_skew_sec=DEFAULT_TIMESTAMP_SKEW_SEC):
        if not secret_bytes:
            raise ValueError("secret must not be empty")
        self.secret_bytes = secret_bytes
        self.timestamp_skew_sec = float(timestamp_skew_sec)
        self._lock = threading.Lock()
        self._seen_nonces = {}
        self._last_prune = time.time()

    def verify(self, method, path, headers, body_bytes):
        ts_raw = headers.get(HEADER_TIMESTAMP)
        nonce = headers.get(HEADER_NONCE)
        sig_raw = headers.get(HEADER_SIGNATURE)
        if not ts_raw or not nonce or not sig_raw:
            return False
        if len(nonce) > 256 or "\n" in nonce or "\r" in nonce:
            return False
        try:
            ts_val = float(ts_raw)
        except (TypeError, ValueError):
            return False
        if not math.isfinite(ts_val):
            return False
        now = time.time()
        if abs(now - ts_val) > self.timestamp_skew_sec:
            return False
        expected = _compute_signature(
            self.secret_bytes, method, path, body_bytes, ts_raw, nonce
        )
        if not hmac.compare_digest(expected, sig_raw):
            return False
        with self._lock:
            if now - self._last_prune >= 30.0 or len(self._seen_nonces) >= 2048:
                self._seen_nonces = {
                    k: exp for k, exp in self._seen_nonces.items() if exp > now
                }
                self._last_prune = now
            existing_exp = self._seen_nonces.get(nonce)
            if existing_exp is not None and existing_exp > now:
                return False
            self._seen_nonces[nonce] = max(ts_val, now) + self.timestamp_skew_sec + 5.0
        return True


class JobManager:
    """Exclusive single-job execution manager with long-poll notifications."""

    def __init__(self, job_root="/tmp/ldm-jobs", tmp_watch_dir="/tmp"):
        self.job_root = os.path.abspath(job_root)
        self.tmp_watch_dir = os.path.abspath(tmp_watch_dir)
        self._capabilities = probe_capabilities(tmp_dir=self.tmp_watch_dir)
        _ensure_dir_mode(self.job_root, 0o755)
        self._tmp_baseline = self._snapshot_tmp()
        self._cond = threading.Condition()
        self._jobs = {}
        self._active_job_id = None
        self._jobs_total = 0
        self._dirty = False
        self._draining = False
        self._start_time = time.monotonic()
        self._boot_id = secrets.token_hex(16)

    def _snapshot_tmp(self):
        try:
            entries = set(os.listdir(self.tmp_watch_dir))
        except OSError:
            entries = set()
        rel = os.path.relpath(self.job_root, self.tmp_watch_dir)
        if not rel.startswith("..") and rel != ".":
            entries.add(rel.split(os.sep)[0])
        return entries

    def _has_tmp_leftovers(self):
        try:
            current = set(os.listdir(self.tmp_watch_dir))
        except OSError:
            return True
        return bool(current - self._tmp_baseline)

    def health(self):
        with self._cond:
            return {
                "ok": True,
                "pid": os.getpid(),
                "boot_id": self._boot_id,
                "uptime_sec": round(time.monotonic() - self._start_time, 3),
                "jobs_total": self._jobs_total,
                "busy": self._active_job_id is not None,
                "dirty": self._dirty,
                "draining": self._draining,
                "capabilities": dict(self._capabilities),
            }

    def drain(self):
        with self._cond:
            self._draining = True
            return {"draining": True}

    def submit(self, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "invalid_payload"}
        job_id = payload.get("job_id")
        if not isinstance(job_id, str) or not _JOB_ID_RE.match(job_id):
            return 400, {"error": "invalid_job_id"}

        with self._cond:
            existing = self._jobs.get(job_id)
            if existing is not None:
                return 202, {"job_id": job_id, "state": existing["state"]}
            if self._active_job_id is not None or self._draining or self._dirty:
                return 429, {"error": "busy_or_draining"}

        command = payload.get("command")
        if (
            not isinstance(command, list)
            or not command
            or not all(isinstance(tok, str) for tok in command)
        ):
            return 400, {"error": "invalid_command"}

        raw_env = payload.get("env")
        if raw_env is None:
            job_env = {}
        elif isinstance(raw_env, dict):
            job_env = {str(k): str(v) for k, v in raw_env.items()}
        else:
            return 400, {"error": "invalid_env"}

        raw_timeout = payload.get("timeout_sec", 180.0)
        try:
            timeout_sec = float(raw_timeout)
        except (TypeError, ValueError):
            return 400, {"error": "invalid_timeout"}
        if not math.isfinite(timeout_sec) or timeout_sec <= 0:
            return 400, {"error": "invalid_timeout"}

        drop_uid_gid = bool(payload.get("drop_uid_gid", True))

        try:
            mounts = _validate_and_decode_mounts(payload.get("mounts"))
        except ValueError as exc:
            return 400, {"error": str(exc)}

        with self._cond:
            existing = self._jobs.get(job_id)
            if existing is not None:
                return 202, {"job_id": job_id, "state": existing["state"]}
            if self._active_job_id is not None or self._draining or self._dirty:
                return 429, {"error": "busy_or_draining"}

            record = {
                "state": "running",
                "exit_code": None,
                "timed_out": False,
                "duration_sec": 0.0,
                "output_files": {},
                "dirty": False,
                "error": None,
                "proc": None,
                "cancel_requested": False,
            }
            self._jobs[job_id] = record
            self._active_job_id = job_id
            self._jobs_total += 1

        worker = threading.Thread(
            target=self._run_job,
            args=(job_id, command, job_env, timeout_sec, drop_uid_gid, mounts),
            daemon=True,
        )
        worker.start()
        return 202, {"job_id": job_id, "state": "running"}

    def _materialize_mounts(self, job_dir, mounts):
        in_dir = os.path.join(job_dir, "in")
        out_dir = os.path.join(job_dir, "out")
        tmp_dir = os.path.join(job_dir, "tmp")
        _ensure_dir_mode(job_dir, 0o755)
        _ensure_dir_mode(in_dir, 0o755)
        _ensure_dir_mode(out_dir, 0o755)
        _ensure_dir_mode(tmp_dir, 0o777)

        remap_map = {}
        writable_mounts = []

        for mount in mounts:
            idx = mount["idx"]
            target = mount["target"]
            readonly = mount["readonly"]
            is_dir = mount["is_dir"]
            files = mount["files"]

            if readonly:
                base = os.path.join(in_dir, "m{0}".format(idx))
                _ensure_dir_mode(base, 0o755)
                if not is_dir:
                    basename = os.path.basename(target.rstrip("/")) or "file"
                    mapped = os.path.join(base, basename)
                    with open(mapped, "wb") as f:
                        f.write(files.get("", b""))
                    os.chmod(mapped, 0o644)
                else:
                    mapped = base
                    for rel, content in files.items():
                        dest = os.path.join(base, rel)
                        parent = os.path.dirname(dest)
                        if parent:
                            os.makedirs(parent, exist_ok=True)
                        with open(dest, "wb") as f:
                            f.write(content)
                    _chmod_a_rx_tree(base)
                remap_map[target] = mapped
            else:
                base = os.path.join(out_dir, "m{0}".format(idx))
                _ensure_dir_mode(base, 0o777)
                if is_dir:
                    mapped = base
                    for rel, content in files.items():
                        dest = os.path.join(base, rel)
                        parent = os.path.dirname(dest)
                        if parent:
                            os.makedirs(parent, exist_ok=True)
                            self._chmod_writable_parents(base, parent)
                        with open(dest, "wb") as f:
                            f.write(content)
                        os.chmod(dest, 0o666)
                else:
                    basename = os.path.basename(target.rstrip("/")) or "file"
                    mapped = os.path.join(base, basename)
                    if "" in files:
                        with open(mapped, "wb") as f:
                            f.write(files[""])
                        os.chmod(mapped, 0o666)
                remap_map[target] = mapped
                writable_mounts.append((target, mapped, is_dir))

        return tmp_dir, remap_map, writable_mounts

    @staticmethod
    def _chmod_writable_parents(base, target_dir):
        cur = os.path.abspath(target_dir)
        stop = os.path.abspath(base)
        while True:
            os.chmod(cur, 0o777)
            if cur == stop:
                break
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent

    @staticmethod
    def _collect_outputs(writable_mounts):
        outputs = {}
        for target, mapped, is_dir in writable_mounts:
            collected = {}
            if is_dir:
                if os.path.isdir(mapped):
                    for dirpath, _dirnames, filenames in os.walk(mapped, followlinks=False):
                        for name in filenames:
                            full = os.path.join(dirpath, name)
                            if not os.path.islink(full) and os.path.isfile(full):
                                rel = os.path.relpath(full, mapped).replace(os.sep, "/")
                                with open(full, "rb") as f:
                                    raw = f.read()
                                collected[rel] = base64.b64encode(raw).decode("ascii")
            else:
                if not os.path.islink(mapped) and os.path.isfile(mapped):
                    with open(mapped, "rb") as f:
                        raw = f.read()
                    collected[""] = base64.b64encode(raw).decode("ascii")
            outputs[target] = collected
        return outputs

    @staticmethod
    def _kill_process_group(pid):
        try:
            os.killpg(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass

    def _run_job(self, job_id, command, job_env, timeout_sec, drop_uid_gid, mounts):
        t0 = time.monotonic()
        job_dir = os.path.join(self.job_root, job_id)
        state = "error"
        exit_code = None
        timed_out = False
        cancelled = False
        output_files = {}
        error_msg = None
        proc = None

        try:
            tmp_dir, remap_map, writable_mounts = self._materialize_mounts(job_dir, mounts)
            remapped = remap_command(command, remap_map)
            exec_cmd = _build_exec_command(remapped, drop_uid_gid)

            child_env = dict(os.environ)
            child_env["HOME"] = tmp_dir
            child_env["TMPDIR"] = tmp_dir
            child_env.update(job_env)

            with self._cond:
                record = self._jobs[job_id]
                if record["cancel_requested"]:
                    cancelled = True
                    state = "error"
                    error_msg = "cancelled"
                    return
                proc = subprocess.Popen(
                    exec_cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    env=child_env,
                    start_new_session=True,
                )
                record["proc"] = proc

            try:
                rc = proc.wait(timeout=timeout_sec)
            except subprocess.TimeoutExpired:
                timed_out = True
                self._kill_process_group(proc.pid)
                proc.wait()
                state = "timeout"
                exit_code = None
            else:
                with self._cond:
                    cancelled = self._jobs[job_id]["cancel_requested"]
                if cancelled:
                    self._kill_process_group(proc.pid)
                    state = "error"
                    exit_code = None
                    error_msg = "cancelled"
                else:
                    output_files = self._collect_outputs(writable_mounts)
                    self._kill_process_group(proc.pid)
                    state = "done"
                    exit_code = rc
        except Exception as exc:
            if proc is not None and proc.poll() is None:
                self._kill_process_group(proc.pid)
                proc.wait()
            state = "error"
            exit_code = None
            error_msg = "{0}: {1}".format(type(exc).__name__, exc)
        finally:
            duration = round(time.monotonic() - t0, 6)
            cleanup_dirty = False
            if os.path.exists(job_dir):
                try:
                    shutil.rmtree(job_dir)
                except OSError:
                    cleanup_dirty = True
            if (timed_out or cancelled) and self._has_tmp_leftovers():
                cleanup_dirty = True

            with self._cond:
                if cleanup_dirty:
                    self._dirty = True
                record = self._jobs[job_id]
                record["state"] = state
                record["exit_code"] = exit_code
                record["timed_out"] = timed_out
                record["duration_sec"] = duration
                record["output_files"] = output_files
                record["dirty"] = bool(self._dirty)
                record["error"] = error_msg
                record["proc"] = None
                if self._active_job_id == job_id:
                    self._active_job_id = None
                self._cond.notify_all()

    def _format_job_unlocked(self, job_id):
        record = self._jobs.get(job_id)
        if record is None:
            return {
                "state": "not_found",
                "exit_code": None,
                "timed_out": False,
                "duration_sec": 0.0,
                "output_files": {},
                "dirty": False,
                "error": None,
            }
        return {
            "state": record["state"],
            "exit_code": record["exit_code"],
            "timed_out": record["timed_out"],
            "duration_sec": record["duration_sec"],
            "output_files": record["output_files"],
            "dirty": record["dirty"],
            "error": record["error"],
        }

    def poll(self, payload):
        if not isinstance(payload, dict):
            return 400, {"error": "invalid_payload"}
        job_ids = payload.get("job_ids")
        if not isinstance(job_ids, list) or not all(isinstance(j, str) for j in job_ids):
            return 400, {"error": "invalid_job_ids"}
        raw_wait = payload.get("wait_sec", 0.0)
        try:
            wait_sec = float(raw_wait)
        except (TypeError, ValueError):
            return 400, {"error": "invalid_wait_sec"}
        if not math.isfinite(wait_sec):
            return 400, {"error": "invalid_wait_sec"}
        wait_sec = max(0.0, min(wait_sec, MAX_POLL_WAIT_SEC))

        deadline = time.monotonic() + wait_sec
        with self._cond:
            while True:
                has_terminal = False
                has_running = False
                for jid in job_ids:
                    rec = self._jobs.get(jid)
                    if rec is None:
                        continue
                    if rec["state"] in TERMINAL_STATES:
                        has_terminal = True
                    elif rec["state"] == "running":
                        has_running = True
                if has_terminal or not has_running:
                    break
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=remaining)

            result = {jid: self._format_job_unlocked(jid) for jid in job_ids}
            return 200, {"boot_id": self._boot_id, "jobs": result}

    def delete(self, job_id):
        with self._cond:
            record = self._jobs.get(job_id)
            if record is None:
                return 200, {"deleted": False}
            if record["state"] == "running":
                return 409, {"error": "job_running"}
            del self._jobs[job_id]
            return 200, {"deleted": True}

    def cancel(self, job_id):
        with self._cond:
            record = self._jobs.get(job_id)
            if record is None:
                return 200, {"job_id": job_id, "cancelled": False, "state": "not_found"}
            if record["state"] != "running":
                return 200, {"job_id": job_id, "cancelled": False, "state": record["state"]}
            record["cancel_requested"] = True
            proc = record["proc"]
            if proc is not None:
                self._kill_process_group(proc.pid)
            deadline = time.monotonic() + 10.0
            while record["state"] == "running":
                proc = record["proc"]
                if proc is not None:
                    self._kill_process_group(proc.pid)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                self._cond.wait(timeout=min(0.1, remaining))
            return 200, {"job_id": job_id, "cancelled": True, "state": record["state"]}


class _ThreadingHTTPServer(socketserver.ThreadingMixIn, http.server.HTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, manager, authenticator, max_body_bytes):
        self.manager = manager
        self.authenticator = authenticator
        self.max_body_bytes = int(max_body_bytes)
        http.server.HTTPServer.__init__(self, server_address, handler_cls)


class _ScorerRequestHandler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format, *args):
        return

    def _send_json(self, status, payload, close=False):
        data = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            if close:
                self.send_header("Connection", "close")
                self.close_connection = True
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            self.close_connection = True

    def _read_body(self):
        transfer_encoding = self.headers.get("Transfer-Encoding")
        if transfer_encoding and "chunked" in transfer_encoding.lower():
            return None, 411, {"error": "length_required"}
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            return b"", None, None
        try:
            content_length = int(raw_len)
        except ValueError:
            return None, 400, {"error": "invalid_content_length"}
        if content_length < 0:
            return None, 400, {"error": "invalid_content_length"}
        if content_length > self.server.max_body_bytes:
            return None, 413, {"error": "payload_too_large"}
        if content_length == 0:
            return b"", None, None
        body = self.rfile.read(content_length)
        if len(body) != content_length:
            return None, 400, {"error": "truncated_body"}
        return body, None, None

    def _parse_json(self, body):
        try:
            return json.loads(body.decode("utf-8")), None
        except (UnicodeDecodeError, ValueError):
            return None, (400, {"error": "invalid_json"})

    def _handle(self, method):
        body, err_status, err_payload = self._read_body()
        if err_status is not None:
            self._send_json(err_status, err_payload, close=True)
            return

        if not self.server.authenticator.verify(method, self.path, self.headers, body):
            self._send_json(401, {"error": "unauthorized"})
            return

        path = self.path
        manager = self.server.manager

        if method == "GET" and path == "/v1/health":
            self._send_json(200, manager.health())
            return

        if method == "POST" and path == "/v1/jobs":
            payload, err = self._parse_json(body)
            if err is not None:
                self._send_json(err[0], err[1])
                return
            status, resp = manager.submit(payload)
            self._send_json(status, resp)
            return

        if method == "POST" and path == "/v1/jobs/poll":
            payload, err = self._parse_json(body)
            if err is not None:
                self._send_json(err[0], err[1])
                return
            status, resp = manager.poll(payload)
            self._send_json(status, resp)
            return

        if method == "POST" and path == "/v1/drain":
            self._send_json(200, manager.drain())
            return

        if method == "POST" and path.startswith("/v1/jobs/") and path.endswith("/cancel"):
            job_id = path[len("/v1/jobs/"):-len("/cancel")]
            if job_id and "/" not in job_id:
                status, resp = manager.cancel(job_id)
                self._send_json(status, resp)
                return

        if method == "DELETE" and path.startswith("/v1/jobs/"):
            job_id = path[len("/v1/jobs/"):]
            if job_id and "/" not in job_id:
                status, resp = manager.delete(job_id)
                self._send_json(status, resp)
                return

        self._send_json(404, {"error": "not_found"})

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")

    def do_DELETE(self):
        self._handle("DELETE")


def load_secret_file(path):
    with open(path, "rb") as f:
        secret = f.read().strip()
    if not secret:
        raise ValueError("secret file is empty")
    return secret


def create_server(
    host,
    port,
    secret_bytes,
    max_body_bytes=DEFAULT_MAX_BODY_BYTES,
    job_root="/tmp/ldm-jobs",
    tmp_watch_dir="/tmp",
    timestamp_skew_sec=DEFAULT_TIMESTAMP_SKEW_SEC,
):
    """Instantiate a configured _ThreadingHTTPServer for running or testing."""
    manager = JobManager(job_root=job_root, tmp_watch_dir=tmp_watch_dir)
    authenticator = RequestAuthenticator(secret_bytes, timestamp_skew_sec=timestamp_skew_sec)
    return _ThreadingHTTPServer(
        (host, int(port)),
        _ScorerRequestHandler,
        manager,
        authenticator,
        max_body_bytes,
    )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="LDM async HTTP scorer daemon")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--secret-file", required=True)
    parser.add_argument("--max-body-bytes", type=int, default=DEFAULT_MAX_BODY_BYTES)
    parser.add_argument("--job-root", default="/tmp/ldm-jobs")
    parser.add_argument("--tmp-watch-dir", default="/tmp")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    secret_bytes = load_secret_file(args.secret_file)
    server = create_server(
        args.host,
        args.port,
        secret_bytes,
        max_body_bytes=args.max_body_bytes,
        job_root=args.job_root,
        tmp_watch_dir=args.tmp_watch_dir,
    )

    def _handle_signal(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)
    try:
        server.serve_forever(poll_interval=0.5)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
