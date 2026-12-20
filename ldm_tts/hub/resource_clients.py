"""Same-host runtime GPU leases, scheduled alongside Hub evaluation jobs.

Clients cannot choose a device or resource size. The administrator configures
the named pool. A killed decision worker loses its lease by PID/start identity,
not by a TTL that could expire while CUDA is still in use.
"""
import json
from pathlib import Path
import socket
import time

from .resource_config import eligible_indices
from .resource_policy import Job


def identity(pid):
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return None if fields[0] == 'Z' else fields[19]
    except (OSError, IndexError):
        return None


def request(dispatch, key, body):
    if not isinstance(key, str) or not key.startswith('runtime-') or len(key) > 100:
        raise ValueError('runtime resource request ID required')
    pid = body.get('pid')
    if type(pid) is not int or pid <= 0 or body.get('host') != socket.gethostname():
        raise ValueError('runtime leases require a process on the Hub host')
    if not body.get('start_ticks') or identity(pid) != str(body['start_ticks']):
        raise ValueError('runtime process identity is no longer live')
    pool = body.get('pool')
    if pool != 'encoder' or pool not in dispatch.config['pools']:
        raise ValueError('runtime encoder resource pool is not configured')
    dispatch.hub.session(body.get('session_id'))
    canonical = {k: body[k] for k in ('pid', 'host', 'start_ticks', 'pool', 'session_id')}
    with dispatch.hub.store.tx() as db:
        old = db.execute('SELECT body FROM hub_resource_clients WHERE id=?', (key,)).fetchone()
        if old:
            if json.loads(old['body'])['request'] != canonical:
                raise ValueError('conflicting runtime resource request')
        else:
            record = dict(request=canonical, state='QUEUED', submitted_at=time.time())
            db.execute('INSERT INTO hub_resource_clients VALUES (?,?)', (key, json.dumps(record)))
    return get(dispatch, key)


def get(dispatch, key):
    row = dispatch.hub.store.row('SELECT body FROM hub_resource_clients WHERE id=?', (key,))
    if row is None:
        raise ValueError('unknown runtime resource request')
    record = json.loads(row['body'])
    lease = dispatch.hub.store.row('SELECT body FROM hub_resource_leases WHERE id=?', (key,))
    return dict(id=key, **record, assignment=json.loads(lease['body']) if lease else None)


def release(dispatch, key, state='RELEASED'):
    record = get(dispatch, key)
    record.pop('id'); record.pop('assignment')
    if record['state'] not in ('RELEASED', 'OWNER_EXITED'):
        record.update(state=state, finished_at=time.time())
        with dispatch.hub.store.tx() as db:
            db.execute('DELETE FROM hub_resource_leases WHERE id=?', (key,))
            db.execute('UPDATE hub_resource_clients SET body=? WHERE id=?', (json.dumps(record), key))
    return get(dispatch, key)


def cleanup(dispatch):
    for row in dispatch.hub.store.rows("SELECT id,body FROM hub_resource_clients WHERE json_extract(body,'$.state') IN ('QUEUED','RUNNING')"):
        req = json.loads(row['body'])['request']
        if identity(req['pid']) != str(req['start_ticks']):
            release(dispatch, row['id'], 'OWNER_EXITED')


def jobs(dispatch, snapshot, leases):
    result = []
    by_index = {d['index']: d['uuid'] for d in snapshot['devices']}
    rows = dispatch.hub.store.rows("SELECT id,body FROM hub_resource_clients WHERE json_extract(body,'$.state')='QUEUED' ORDER BY rowid")
    for order, row in enumerate(rows):
        record = json.loads(row['body']); req = record['request']
        pool = dispatch.config['pools'][req['pool']]
        if pool.get('max_workers') is not None and sum(l['pool'] == req['pool'] for l in leases) >= pool['max_workers']:
            continue
        devices = tuple(by_index[i] for i in eligible_indices(dispatch.config, pool, snapshot))
        if not devices:  # Empty devices means CPU to select(); never silently downgrade.
            continue
        result.append(Job(row['id'], req['session_id'], req['pool'], record['submitted_at'], order,
                          devices, pool['memory_mib_per_worker'], cpu_threads=1,
                          host_memory_mib=pool.get('host_memory_mib_per_worker', 0),
                          exclusive=pool.get('exclusive', False),
                          max_workers_per_device=pool.get('max_workers_per_gpu', 1)))
    return result


def grant(dispatch, key, lease):
    record = get(dispatch, key)
    record.pop('id'); record.pop('assignment')
    req = record['request']
    record.update(state='RUNNING', granted_at=time.time())
    lease.update(runtime_client=True, worker_pid=req['pid'], worker_start_ticks=req['start_ticks'])
    with dispatch.hub.store.tx() as db:
        db.execute('INSERT INTO hub_resource_leases VALUES (?,?)', (key, json.dumps(lease)))
        db.execute('UPDATE hub_resource_clients SET body=? WHERE id=?', (json.dumps(record), key))
