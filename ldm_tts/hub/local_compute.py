"""Persistent handoff from the Hub scheduler to installed compute workers."""

import json
import os
import signal
import subprocess
import sys
import threading

from experiment_service.file_lock import lock_file, unlock_file
from experiment_service.service import canonical
from ldm_tts.engine.run_store import atomic_json_write


class ResidentFoldPool:
    """One long-lived model process per configured GPU slot."""

    def __init__(self, directory, python, gpu, cpu_sets):
        self.directory, self.python, self.gpu = directory, python, gpu
        self.cpu_sets = tuple(cpu_sets)
        self.workers = {}
        self.assigned = {}
        self.attempts = {}
        self.started_pids = set()

    def poll(self, job, directory):
        terminal = directory / "terminal.json"
        for slot, process in list(self.workers.items()):
            current = self.assigned.get(slot)
            if process.poll() is not None:
                process.stdin.close()
                del self.workers[slot]
                self.assigned.pop(slot, None)
            elif current and (current[1] / "terminal.json").is_file():
                del self.assigned[slot]
                self.attempts.pop(current[0], None)
        if terminal.is_file() or any(current[0] == job for current in self.assigned.values()):
            return
        if self.attempts.get(job, 0) >= 2:
            atomic_json_write(terminal, {"failure": "execution_error", "message": "Resident fold worker exited twice"})
            return
        slot = next((index for index in range(len(self.cpu_sets)) if index not in self.assigned), None)
        if slot is None:
            return
        process = self.workers.get(slot)
        if process is None:
            cpus = self.cpu_sets[slot]
            threads = str(len(cpus) or 1)
            cpu_prefix = ["taskset", "-c", ",".join(map(str, cpus))] if cpus else []
            self.directory.mkdir(parents=True, exist_ok=True)
            with (self.directory / f"worker-{slot}.log").open("ab") as log:
                process = subprocess.Popen(
                    [*cpu_prefix, self.python, "-m", "tasks.minibinder.structure_provider", "--resident", str(self.gpu)],
                    stdin=subprocess.PIPE, stdout=log, stderr=subprocess.STDOUT, text=True, start_new_session=True,
                    env={**os.environ, "OMP_NUM_THREADS": threads, "MKL_NUM_THREADS": threads,
                         "OPENBLAS_NUM_THREADS": threads},
                )
            self.workers[slot] = process
            self.started_pids.add(process.pid)
        self.attempts[job] = self.attempts.get(job, 0) + 1
        try:
            process.stdin.write(json.dumps(str(directory)) + "\n")
            process.stdin.flush()
        except BrokenPipeError:
            return
        self.assigned[slot] = (job, directory)

    def close(self):
        for process in self.workers.values():
            try:
                process.stdin.close()
            except BrokenPipeError:
                pass
        for process in self.workers.values():
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                if os.name == "posix":
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                else:
                    process.kill()
                process.wait()


class LocalCompute:
    def __init__(self, directory, *, shared_artifacts=None, max_workers=1):
        if type(max_workers) is not int or max_workers < 1:
            raise ValueError("max_workers must be a positive integer")
        self.max_workers = max_workers
        self._dispatch_lock = threading.RLock()
        self.directory = directory.resolve()
        self.artifacts = self.directory / "artifacts"
        self.shared_artifacts = shared_artifacts
        self.processes = {}
        self.fold_pool = None

    def poll(self, hub, job, spec, route):
        with self._dispatch_lock:
            return self._poll(hub, job, spec, route)

    def _poll(self, hub, job, spec, route):
        if self.shared_artifacts is not None:
            self.directory.mkdir(parents=True, mode=0o700, exist_ok=True)
        directory = self.directory / "jobs" / job.removeprefix("sha256:")
        directory.mkdir(parents=True, exist_ok=True)
        terminal = directory / "terminal.json"
        process = self.processes.get(job)
        if process is not None and (code := process.poll()) is not None:
            del self.processes[job]
            if not terminal.is_file():
                atomic_json_write(terminal, {"failure": "execution_error",
                                             "message": f"Compute worker exited with status {code}; see worker.log"})
        if terminal.is_file():
            if getattr(hub, "resources", None) is not None:
                hub.resources.release(job)
            payload = json.loads(terminal.read_text(encoding="utf-8"))
            with hub.store.tx() as db:
                db.execute(
                    "UPDATE hub_jobs SET result=?,failure=?, executions=executions+1 "
                    "WHERE id=? AND result IS NULL AND failure IS NULL",
                    (canonical(payload["result"]) if "result" in payload else None, payload.get("failure"), job),
                )
            return payload
        if job not in self.processes:
            resident_route = self.fold_pool is not None and (
                route['provider'] == 'mock.prodigy' or
                route['provider'] in {'local.ipsae', 'local.esmfold2_prodigy', 'local.structure'}
                and route['evaluation'] in {'compute.structure', 'compute.score'})
            if self.shared_artifacts is not None and not resident_route:
                if sum(child.poll() is None for child in self.processes.values()) >= self.max_workers:
                    return None
            with (directory / "worker.lock").open("a+b") as lock:
                try:
                    lock_file(lock)
                except BlockingIOError:
                    return None
                unlock_file(lock)
            request = directory / "request.json"
            if not request.exists():
                payload = {"spec": spec, "route": route, "artifacts": str(self.artifacts)}
                if self.shared_artifacts is not None:
                    payload.update(artifacts=str(self.shared_artifacts), private_artifacts=str(self.artifacts))
                atomic_json_write(request, payload)
            assignment = hub.resources.assignment(job, directory) if getattr(hub, "resources", None) else {}
            if assignment is None:
                return None
            if resident_route:
                self.fold_pool.poll(job, directory)
                return None
            with (directory / "worker.log").open("ab") as log:
                self.processes[job] = subprocess.Popen(
                    [sys.executable, "-m", "tasks.minibinder.structure_provider", str(directory)],
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
                    env={**os.environ, **({"LDM_ASSIGNED_GPU": str(assignment["gpu_index"])} if assignment.get("gpu_index") is not None else {}), "OMP_NUM_THREADS": "2", "MKL_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "2"},
                )
            if getattr(hub, "resources", None):
                hub.resources.started(job, self.processes[job].pid)
        return None
