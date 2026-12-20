"""Read-only NVIDIA inventory. No subprocess commands are supplied by agents."""
import csv
import io
import math
import subprocess
import threading
import time
import os
from pathlib import Path


def query_host():
    """Linux process identity and RSS; no command lines or environment secrets."""
    table = {}
    try:
        available = next(int(line.split()[1])//1024 for line in Path('/proc/meminfo').read_text().splitlines()
                         if line.startswith('MemAvailable:'))
        page = os.sysconf('SC_PAGE_SIZE')
    except (OSError, StopIteration, ValueError, AttributeError):
        return dict(available_mib=None, processes={})
    for path in Path('/proc').glob('[0-9]*'):
        try:
            fields = (path/'stat').read_text().rsplit(')',1)[1].split()
            table[int(path.name)] = dict(parent=int(fields[1]), group=int(fields[2]),
                start_ticks=str(fields[19]), rss_mib=int(fields[21])*page//1048576)
        except (OSError, ValueError, IndexError):
            continue
    return dict(available_mib=available, processes=table)


def owned_processes(lease, table):
    """Attribute complete live groups, rejecting PID reuse after Hub restart."""
    pid, start = lease.get('worker_pid'), lease.get('worker_start_ticks')
    if pid is None or start is None:
        return set()
    root = table.get(pid)
    if root is not None and root['start_ticks'] != str(start):
        return set()
    ids = {p for p,r in table.items() if r['group'] == pid and int(r['start_ticks']) >= int(start)}
    if root:
        ids.add(pid)
    while True:
        children = {p for p,r in table.items() if r['parent'] in ids}
        if children <= ids:
            return ids
        ids.update(children)


def query_nvidia():
    result = subprocess.run(
        ['nvidia-smi', '--query-gpu=index,uuid,memory.total,memory.free,utilization.gpu',
         '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=2)
    rows = []
    for values in csv.reader(io.StringIO(result.stdout)):
        if len(values) != 5:
            raise ValueError('incomplete GPU telemetry')
        index, uuid, total, free, utilization = (v.strip() for v in values)
        row = dict(index=int(index), uuid=uuid, total_mib=int(total), free_mib=int(free), utilization=int(utilization))
        if not uuid.startswith('GPU-') or not 0 <= row['free_mib'] <= row['total_mib'] or not 0 <= row['utilization'] <= 100:
            raise ValueError('invalid GPU telemetry')
        rows.append(row)
    if not rows or len({r['uuid'] for r in rows}) != len(rows) or len({r['index'] for r in rows}) != len(rows):
        raise ValueError('empty or duplicated GPU inventory')
    apps = subprocess.run(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,used_memory',
                           '--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=2)
    processes = []
    for values in csv.reader(io.StringIO(apps.stdout)):
        if not values:
            continue
        uuid,pid,memory = (v.strip() for v in values)
        processes.append(dict(uuid=uuid,pid=int(pid),memory_mib=int(memory)))
    for row in rows:
        row['processes'] = [p for p in processes if p['uuid'] == row['uuid']]
    return rows


class Inventory:
    """Bounded polling; failures retain the last sample with its original age."""
    def __init__(self, query=query_nvidia, clock=time.monotonic, interval=2, stale_after=10, host_query=query_host):
        if not 0 < interval <= stale_after or not math.isfinite(stale_after):
            raise ValueError('invalid inventory timing')
        self.query, self.clock, self.interval, self.stale_after = query, clock, interval, stale_after
        self.last_attempt = self.sample_time = None
        self.devices, self.error = [], None
        self.host_query = host_query
        self.host = dict(available_mib=None, processes={})
        self.lock = threading.Lock()

    def snapshot(self):
        with self.lock:
            now = self.clock()
            if self.last_attempt is None or now - self.last_attempt >= self.interval:
                self.last_attempt = now
                # CPU-only jobs remain schedulable when no CUDA device exists.
                self.host = self.host_query()
                try:
                    devices = self.query()
                    if not devices:
                        raise ValueError('empty inventory')
                    self.devices = devices
                    self.sample_time, self.error = self.clock(), None
                except (OSError, subprocess.SubprocessError, ValueError) as exc:
                    self.error = type(exc).__name__
            now = self.clock()
            age = None if self.sample_time is None else now - self.sample_time
            return dict(devices=[dict(d) for d in self.devices], age_seconds=age,
                        stale=age is None or age > self.stale_after, error=self.error, host=self.host)
