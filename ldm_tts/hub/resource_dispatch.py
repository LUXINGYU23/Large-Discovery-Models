"""Hub-owned persistent resource admission, independent of scoring protocols."""
import json
import os
from pathlib import Path
import time
import subprocess

from .resource_policy import Job, Device, Lease, select
from .resource_telemetry import Inventory, owned_processes
from experiment_service.service import digest
from .resource_config import cpu_capacity, eligible_indices


class ResourceDispatch:
    def __init__(self, hub, config, inventory=None):
        self.hub = hub
        self.config = json.loads(Path(config).read_text()) if isinstance(config, (str, Path)) else config
        if self.config.get('version') != 'hub-resources-v1':
            raise ValueError('Unsupported resource configuration')
        if self.config.get('cpu_threads') == 'auto':
            self.config['cpu_threads'] = cpu_capacity()
        self.inventory = inventory or Inventory(interval=self.config['telemetry_interval_seconds'],
                                                stale_after=self.config['telemetry_stale_seconds'])
        # The resource registry also drives the lower-level private executor.
        # It must not silently retain a smaller legacy --oracle-workers cap.
        private_pools = [self.config['pools'][n] for n in ('boltz','fold') if n in self.config['pools']]
        detected = self.inventory.snapshot()
        hub.local_oracle.max_workers = max(1, sum(len(eligible_indices(self.config,p,detected))*p.get('max_workers_per_gpu',1)
                                          for p in private_pools))
        self.last = {}
        self.paused = hub.data_dir / 'resource-drain.json'
        with hub.store.tx() as db:
            db.execute('CREATE TABLE IF NOT EXISTS hub_resource_leases (id TEXT PRIMARY KEY, body TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS hub_resource_state (id INTEGER PRIMARY KEY, body TEXT NOT NULL)')
            db.execute('CREATE TABLE IF NOT EXISTS hub_resource_clients (id TEXT PRIMARY KEY, body TEXT NOT NULL)')
            # Upgrade from a version without leases: drain its physical jobs
            # while continuing to serve HTTP and accept new queued requests.
            for row in db.execute("SELECT e.experiment_id,b.job_id,b.route FROM experiments e JOIN hub_bindings b USING(experiment_id) WHERE e.state='RUNNING' AND b.job_id IS NOT NULL").fetchall():
                route=json.loads(row['route'])
                category=self.category(route)
                if category is None:
                    continue
                local=hub.local_oracle if route['provider'] in hub.adapter.PRIVATE_ORACLE_PROVIDERS else hub.local_compute
                body=dict(reservation=dict(job_id=row['experiment_id'],device=None,memory_mib=0,cpu_threads=2),
                          pool=category,gpu_index=None,legacy=True,
                          directory=str(local.directory/'jobs'/row['job_id'].removeprefix('sha256:')))
                db.execute('INSERT OR IGNORE INTO hub_resource_leases VALUES (?,?)',(row['experiment_id'],json.dumps(body)))

    def snapshot(self):
        inventory = dict(self.inventory.snapshot())
        inventory['host'] = {k:v for k,v in inventory.get('host',{}).items() if k != 'processes'}
        now = time.time()
        stats = self.hub.store.rows("""SELECT b.session_id,
            SUM(CASE WHEN e.state='QUEUED' THEN 1 ELSE 0 END) queued,
            SUM(CASE WHEN e.state='RUNNING' THEN 1 ELSE 0 END) running,
            MIN(CASE WHEN e.state='QUEUED' THEN e.accepted_at END) oldest,
            COUNT(DISTINCT CASE WHEN e.state='SUCCEEDED' AND e.finished_at>=? AND b.cache_hit=0 THEN b.job_id END) completed_physical_last_hour
            FROM experiments e JOIN hub_bindings b USING(experiment_id)
            WHERE e.state IN ('QUEUED','RUNNING') OR e.finished_at>=?
            GROUP BY b.session_id""", (now-3600,now-3600))
        metrics = [dict(session_id=r['session_id'], queued=r['queued'],running=r['running'],
                       oldest_wait_seconds=0 if r['oldest'] is None else now-r['oldest'],
                       completed_physical_last_hour=r['completed_physical_last_hour']) for r in stats]
        return dict(config=self.config, inventory=inventory, metrics=metrics,
                    leases=[json.loads(r['body']) for r in self.hub.store.rows('SELECT body FROM hub_resource_leases')],
                    scheduler=self.last, draining=self.paused.exists())

    def category(self, route):
        provider, evaluation = route['provider'], route['evaluation']
        if route.get('delivery') == 'manual' or provider.startswith('mock.') and 'prodigy' not in provider:
            return None
        if provider == 'local.protein_design':
            return 'design'
        if 'boltz' in provider:
            return 'boltz'
        if evaluation in ('compute.affinity_prediction', 'compute.ipsae') or 'rosetta' in provider:
            return 'cpu'
        if provider in ('local.esmfold2_prodigy','local.ipsae','local.structure','mock.prodigy'):
            return 'fold'
        raise ValueError(f'Missing resource policy for {provider}/{evaluation}')

    def _cleanup(self):
        from .resource_clients import cleanup
        cleanup(self)
        # Terminal requests may still have a physical worker (cooperative cancel).
        # Retain that reservation until the physical terminal marker is present.
        for row in self.hub.store.rows('SELECT id,body FROM hub_resource_leases'):
            lease = json.loads(row['body'])
            exp = self.hub.store.row('SELECT state FROM experiments WHERE experiment_id=?', (row['id'],))
            terminal = lease.get('directory') and (Path(lease['directory'])/'terminal.json').exists()
            if terminal or (exp and exp['state'] in ('QUEUED','FAILED','CANCELED','SUCCEEDED') and not lease.get('directory')):
                with self.hub.store.tx() as db:
                    db.execute('DELETE FROM hub_resource_leases WHERE id=?', (row['id'],))

    def _live_leases(self, snapshot, leases_raw):
        table = snapshot.get('host',{}).get('processes',{})
        owners = [owned_processes(l, table) for l in leases_raw]
        counts = {}
        for ids in owners:
            for pid in ids: counts[pid] = counts.get(pid,0)+1
        leases = []
        for lease, ids in zip(leases_raw, owners):
            ids = {pid for pid in ids if counts[pid] == 1}
            reservation = dict(lease['reservation'], pool=lease['pool'])
            reservation['observed_memory_mib'] = sum(p['memory_mib'] for d in snapshot['devices']
                if d['uuid'] == reservation['device'] for p in d.get('processes',[]) if p['pid'] in ids)
            reservation['observed_host_memory_mib'] = sum(table[pid]['rss_mib'] for pid in ids)
            leases.append(Lease(**reservation))
        return leases

    def choose(self, rows):
        self._cleanup()
        if any(json.loads(r['body']).get('legacy') for r in self.hub.store.rows('SELECT body FROM hub_resource_leases')):
            self.last = {'waiting': {'hub': 'draining_pre_upgrade_executions'}}
            return None
        if self.paused.exists():
            self.last = {'waiting': {'hub': 'operator_drain'}}
            return None
        snapshot = self.inventory.snapshot()
        devices = [Device(d['uuid'],d['total_mib'],d['free_mib']) for d in snapshot['devices']]
        by_index = {d['index']:d['uuid'] for d in snapshot['devices']}
        private = [self.config['pools'][n] for n in ('boltz','fold') if n in self.config['pools']]
        self.hub.local_oracle.max_workers = max(1,sum(len(eligible_indices(self.config,p,snapshot))*p.get('max_workers_per_gpu',1) for p in private))
        leases_raw = [json.loads(r['body']) for r in self.hub.store.rows('SELECT body FROM hub_resource_leases')]
        host = snapshot.get('host', {})
        leases = self._live_leases(snapshot, leases_raw)
        candidates, mapping = [], {}
        admission_waiting = {}
        now = time.time()
        for row in rows:
            route = json.loads(row['frozen_route'])
            spec = json.loads(row['spec'])
            identity = {k:v for k,v in spec.items() if k not in {'candidate_id','round'}}
            key = digest([identity,route['provider'],route['provider_version'],route['config'],
                          route['is_mock'],route.get('destination',route['provider']),route.get('result_unit')])
            if row['kind'] != self.hub.adapter.COMPUTE:
                key = digest([key,row['experiment_id']])
            cached = self.hub.store.row('SELECT result,failure FROM hub_jobs WHERE id=?',(key,))
            shared = self.hub.store.row('SELECT 1 FROM hub_resource_leases l JOIN hub_bindings b ON l.id=b.experiment_id WHERE b.job_id=?',(key,))
            if cached and (cached['result'] or cached['failure']) or shared:
                return row
            category = self.category(route)
            if category is None:
                return row
            pool = self.config['pools'][category]
            count = sum(l['pool'] == category for l in leases_raw)
            if pool.get('max_workers') is not None and count >= pool['max_workers']:
                admission_waiting[row['experiment_id']] = 'waiting_worker_slot'
                continue
            # Fold slots share an exclusively assigned resident GPU; reserve the
            # whole pool below, not fourteen GiB again for each active query.
            resident_fold = category == 'fold' and pool.get('resident',False)
            if resident_fold:
                if count >= pool['max_workers_per_gpu']:
                    admission_waiting[row['experiment_id']] = 'waiting_worker_slot'
                    continue
                if snapshot['stale']:
                    admission_waiting[row['experiment_id']] = 'telemetry_stale'
                    continue
                # Resident memory is already reflected in actual free memory.
                # A minimum headroom protects against external interference.
                fold_pool = self.hub.local_compute.fold_pool
                if fold_pool is None:
                    admission_waiting[row['experiment_id']] = 'resident_worker_unavailable'
                    continue
                indices = [fold_pool.gpu]
                if any(i not in by_index for i in indices):
                    admission_waiting[row['experiment_id']] = 'resident_device_unavailable'
                    continue
                managed = {p.pid for p in fold_pool.workers.values() if p.poll() is None}
                required = pool['memory_mib_per_worker'] * pool['max_workers_per_gpu'] + self.config['gpu_margin_mib']
                if any(d['free_mib'] + sum(p['memory_mib'] for p in d.get('processes',[]) if p['pid'] in managed) < required
                       for d in snapshot['devices'] if d['index'] in indices):
                    admission_waiting[row['experiment_id']] = 'waiting_gpu_memory'
                    continue
                gpu_ids = ()
            else:
                indices = eligible_indices(self.config,pool,snapshot)
                gpu_ids = tuple(by_index[i] for i in indices)
                if category != 'cpu' and not gpu_ids:
                    admission_waiting[row['experiment_id']] = 'no_compatible_gpu'
                    continue
            threads = 4 if category == 'design' and json.loads(row['spec']).get('design',{}).get('backend') == 'rfdiffusion' else 2
            host_reservation = pool.get('host_memory_mib_per_worker',0)
            if host_reservation and (snapshot['stale'] or host.get('available_mib') is None):
                admission_waiting[row['experiment_id']] = 'host_telemetry_unavailable'
                continue
            j = Job(row['experiment_id'],row['session_id'],category,row['accepted_at'],row['seq'],
                    gpu_ids, pool.get('memory_mib_per_worker',0) if not resident_fold else 0,
                    cpu_threads=threads, exclusive=pool.get('exclusive',category in ('design','boltz')),
                    host_memory_mib=host_reservation,
                    max_workers_per_device=pool.get('max_workers_per_gpu'),
                    gpu_margin_mib=pool.get('gpu_margin_mib',0), gpu_margin_fraction=pool.get('gpu_margin_fraction',0.),
                    minimum_free_fraction=pool.get('minimum_free_fraction',0))
            candidates.append(j);mapping[j.id] = (row,category)
        from . import resource_clients
        candidates.extend(resource_clients.jobs(self, snapshot, leases_raw))
        state_row = self.hub.store.row('SELECT body FROM hub_resource_state WHERE id=1')
        state = json.loads(state_row['body']) if state_row else {}
        result = select(candidates,devices,leases,state,now=now,
                        telemetry_at=now-(snapshot['age_seconds'] if snapshot['age_seconds'] is not None else 1e10),
                        cpu_capacity=self.config['cpu_threads'],host_free_mib=max(0,(host.get('available_mib') or 0)-self.config.get('host_margin_mib',0)),
                        aging_seconds=self.config['aging_seconds'],max_bypasses=self.config['max_bypasses'],
                        stale_seconds=self.config['telemetry_stale_seconds'],gpu_margin_mib=self.config['gpu_margin_mib'],
                        gpu_margin_fraction=self.config.get('gpu_margin_fraction',0.))
        result['waiting'].update(admission_waiting)
        self.last = result
        with self.hub.store.tx() as db:
            db.execute('INSERT OR REPLACE INTO hub_resource_state VALUES (1,?)',(json.dumps(result['state']),))
        if result['job_id'] is None:
            return None
        uuid = result['reservation']['device']
        index = next((i for i,u in by_index.items() if u == uuid),None)
        if result['job_id'] not in mapping:
            resource_clients.grant(self, result['job_id'], dict(
                reservation=result['reservation'], pool='encoder', gpu_index=index, created_at=now))
            return None
        row, category = mapping[result['job_id']]
        lease = dict(reservation=result['reservation'],pool=category,gpu_index=index,created_at=now)
        with self.hub.store.tx() as db:
            db.execute('INSERT INTO hub_resource_leases VALUES (?,?)',(row['experiment_id'],json.dumps(lease)))
        return row

    def assignment(self, job, directory):
        rows = self.hub.store.rows('SELECT l.id,l.body FROM hub_resource_leases l JOIN hub_bindings b ON b.experiment_id=l.id WHERE b.job_id=?',(job,))
        if not rows:
            # On upgrade, previously dispatched physical jobs must drain before
            # serving resumes. Never silently launch without a reservation.
            return None
        lease = json.loads(rows[0]['body'])
        if lease.get('worker_pid'):
            # A retained lease may belong to an old Hub's worker. Do not launch
            # a second process. A missing worker without a terminal result is an
            # explicit recovery problem, not permission to spend again.
            self.last.setdefault('recovering', {})[job] = 'waiting_for_recorded_worker_or_operator'
            return None
        if not lease.get('legacy') and lease['reservation'].get('device'):
            # A queued lease is not a guarantee against other users allocating
            # memory after admission. Recheck all pending reservations at launch.
            snapshot = self.inventory.snapshot()
            pool = self.config['pools'][lease['pool']]
            device = next((d for d in snapshot['devices'] if d['uuid']==lease['reservation']['device']),None)
            raw = [json.loads(r['body']) for r in self.hub.store.rows('SELECT body FROM hub_resource_leases')]
            live = self._live_leases(snapshot,raw)
            margin = max(self.config['gpu_margin_mib'],pool.get('gpu_margin_mib',0),
                         (device or {}).get('total_mib',0)*pool.get('gpu_margin_fraction',0.))
            needed = sum(max(0,l.memory_mib-l.observed_memory_mib) for l in live if l.device==lease['reservation']['device'])
            host_needed = sum(max(0,l.host_memory_mib-l.observed_host_memory_mib) for l in live)
            host = snapshot.get('host',{}).get('available_mib')
            reason = ('telemetry_stale' if snapshot['stale'] else 'waiting_gpu_memory' if device is None or device['free_mib'] < needed+margin
                      else 'waiting_host_memory' if host_needed and (host is None or host < host_needed+self.config.get('host_margin_mib',0)) else None)
            if reason:
                self.last.setdefault('waiting',{})[rows[0]['id']] = reason
                return None
        lease['directory'] = str(directory)
        with self.hub.store.tx() as db:
            db.execute('UPDATE hub_resource_leases SET body=? WHERE id=?',(json.dumps(lease),rows[0]['id']))
        return lease

    def started(self, job, pid):
        try:
            start = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]
        except OSError:
            start = None
        with self.hub.store.tx() as db:
            for row in db.execute('SELECT l.id,l.body FROM hub_resource_leases l JOIN hub_bindings b ON b.experiment_id=l.id WHERE b.job_id=?',(job,)).fetchall():
                lease=json.loads(row['body']);lease.update(worker_pid=pid,worker_start_ticks=start)
                db.execute('UPDATE hub_resource_leases SET body=? WHERE id=?',(json.dumps(lease),row['id']))

    def release(self, job):
        with self.hub.store.tx() as db:
            db.execute('DELETE FROM hub_resource_leases WHERE id IN (SELECT experiment_id FROM hub_bindings WHERE job_id=?)',(job,))
