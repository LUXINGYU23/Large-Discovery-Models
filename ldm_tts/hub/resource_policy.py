"""Deterministic resource admission and starvation protection.

This module has no process-launch side effects. A dispatcher must persist the
returned state and acquire the returned reservation before launching a worker.
Memory units are MiB; timestamps are monotonic within a scheduling simulation.
"""
from dataclasses import dataclass, asdict
import math


@dataclass(frozen=True)
class Job:
    id: str
    session: str
    pool: str
    submitted: float
    order: int
    devices: tuple
    memory_mib: int
    cpu_threads: int = 2
    host_memory_mib: int = 0
    exclusive: bool = False
    minimum_free_fraction: float = 0
    max_workers_per_device: int | None = None
    gpu_margin_mib: int = 0
    gpu_margin_fraction: float = 0.

    def __post_init__(self):
        if not all(isinstance(x, str) and x for x in (self.id, self.session, self.pool)):
            raise ValueError('job identity, session and pool are required')
        if any(type(x) is not int or x < 0 for x in (self.order, self.memory_mib, self.host_memory_mib)):
            raise ValueError('resource quantities must be nonnegative integers')
        if type(self.cpu_threads) is not int or self.cpu_threads < 1:
            raise ValueError('cpu_threads must be positive')
        if not math.isfinite(self.submitted) or not 0 <= self.minimum_free_fraction <= 1:
            raise ValueError('invalid submission time or free fraction')
        if len(set(self.devices)) != len(self.devices):
            raise ValueError('duplicate GPU UUID')
        if self.max_workers_per_device is not None and (type(self.max_workers_per_device) is not int or self.max_workers_per_device < 1):
            raise ValueError('invalid per-device worker limit')
        if self.gpu_margin_mib < 0 or not 0 <= self.gpu_margin_fraction < 1:
            raise ValueError('invalid per-job GPU margin')


@dataclass(frozen=True)
class Device:
    uuid: str
    total_mib: int
    free_mib: int


@dataclass(frozen=True)
class Lease:
    job_id: str
    device: str | None
    memory_mib: int
    cpu_threads: int
    host_memory_mib: int = 0
    # Attribution must cover this lease's complete process tree. Unknown means
    # zero, deliberately conservative. Never subtract the same usage twice.
    observed_memory_mib: int = 0
    exclusive: bool = False
    pool: str = ''
    observed_host_memory_mib: int = 0


def select(jobs, devices, leases, state, *, now, telemetry_at,
           cpu_capacity=32, host_free_mib=0, aging_seconds=300,
           max_bypasses=3, stale_seconds=10, gpu_margin_mib=2048, gpu_margin_fraction=0.):
    """Select at most one launch; return a JSON-serializable next state.

    Round-robin across sessions inside each pool and across pools. An old job
    reserves one compatible GPU against new work, but does not preempt current
    leases. Protection is a scheduling constraint, not a physical allocation.
    Only actual newer dispatches count as bypasses, never polling iterations.
    """
    if cpu_capacity < 1 or aging_seconds <= 0 or max_bypasses < 1 or stale_seconds <= 0:
        raise ValueError('invalid scheduling limits')
    if not math.isfinite(now) or not math.isfinite(telemetry_at) or telemetry_at > now:
        raise ValueError('invalid telemetry timestamp')
    if not 0 <= gpu_margin_fraction < 1:
        raise ValueError('invalid GPU margin fraction')
    jobs = sorted(jobs, key=lambda j: (j.submitted, j.order, j.id))
    if len({j.id for j in jobs}) != len(jobs):
        raise ValueError('duplicate job')
    devices = {d.uuid: d for d in devices}
    for d in devices.values():
        if not 0 <= d.free_mib <= d.total_mib or d.total_mib <= 0:
            raise ValueError('invalid GPU memory telemetry')
    previous_protection = state.get('protection', {}) if state.get('policy_version') == 'fair-memory-v2' else {}
    state = {'bypasses': {j.id: state.get('bypasses', {}).get(j.id, 0) for j in jobs},
             'last_sessions': dict(state.get('last_sessions', {})),
             'last_pool': state.get('last_pool'),
             'protection': {}, 'policy_version': 'fair-memory-v2'}
    stale = now - telemetry_at > stale_seconds
    used_cpu = sum(l.cpu_threads for l in leases)
    # host_free_mib is already actual available memory. Subtract full pending
    # reservations conservatively until host RSS attribution is available.
    host_available = host_free_mib - sum(max(0, l.host_memory_mib-l.observed_host_memory_mib) for l in leases)
    free = {u: d.free_mib - sum(
        max(0, l.memory_mib - l.observed_memory_mib) for l in leases if l.device == u)
        for u, d in devices.items()}
    occupied = {l.device for l in leases if l.device is not None}
    exclusive = {l.device for l in leases if l.exclusive}

    def demand(j, u):
        return max(j.memory_mib, math.ceil(devices[u].total_mib * j.minimum_free_fraction))

    def margin(j,u):
        return max(gpu_margin_mib,j.gpu_margin_mib,math.ceil(devices[u].total_mib*max(gpu_margin_fraction,j.gpu_margin_fraction)))

    def possible(j):
        return [u for u in j.devices if u in devices
                and demand(j, u) + margin(j,u) <= devices[u].total_mib]

    reasons = {}
    for j in jobs:
        if j.cpu_threads > cpu_capacity:
            reasons[j.id] = 'unschedulable_cpu_request'
        elif j.devices and not possible(j):
            reasons[j.id] = 'unschedulable_gpu_request'
        elif j.devices and stale:
            reasons[j.id] = 'telemetry_stale'

    pools = sorted({j.pool for j in jobs})
    # Protection owns a device across pools too, preventing accidental overlap
    # between a public tool and a private scorer with the same GPU UUID.
    protected_devices = {}
    protected_jobs = []
    def slot_available(j, u):
        return j.max_workers_per_device is None or sum(
            l.device == u and l.pool in ('', j.pool) for l in leases) < j.max_workers_per_device

    def fits_device_now(j, u):
        return (slot_available(j,u) and u not in exclusive and not (j.exclusive and u in occupied)
                and free[u] >= demand(j,u)+margin(j,u))

    # Protect only genuine resource-drain candidates. An ordinary old job which
    # fits an idle GPU must still take its session's turn, not drain its batch.
    heads = {}
    for j in jobs:
        heads.setdefault((j.pool,j.session), j.id)
    for j in jobs:
        if j.id in reasons or j.pool in state['protection']:
            continue
        if j.id != heads[j.pool,j.session]:
            continue
        if now - j.submitted < aging_seconds and state['bypasses'][j.id] < max_bypasses:
            continue
        previous = previous_protection.get(j.pool, {})
        already_protected = previous.get('job_id') == j.id
        # Worker-slot waiting and normal exclusive-slot waiting are not memory
        # starvation. Only reserve for jobs repeatedly bypassed for lack of memory.
        if not already_protected:
            choices = possible(j)
            if (not choices or any(fits_device_now(j,u) for u in choices)
                    or not any(slot_available(j,u) and u not in exclusive and not (j.exclusive and u in occupied)
                               and free[u] < demand(j,u)+margin(j,u) for u in choices)):
                continue
        choices = [u for u in possible(j) if u not in protected_devices]
        if j.devices and not choices:
            continue
        # Prefer a device with the most free+Hub-owned memory: do not protect
        # an externally occupied GPU while an idle compatible GPU exists.
        pinned = previous.get('device') if previous.get('job_id') == j.id else None
        u = pinned if pinned in choices else max(choices, key=lambda x: (
            devices[x].free_mib + sum(l.observed_memory_mib for l in leases if l.device == x),
            -j.devices.index(x))) if choices else None
        state['protection'][j.pool] = {'job_id': j.id, 'device': u}
        protected_jobs.append(j)
        if u is not None:
            protected_devices[u] = j.id

    def fits(j, *, protect_cpu=True):
        if j.id in reasons:
            return False, None
        # Do not reserve CPU for a GPU job which external users make impossible.
        def can_drain(p):
            u = state['protection'][p.pool]['device']
            return u is None or devices[u].free_mib + sum(
                l.observed_memory_mib for l in leases if l.device == u) >= demand(p, u) + margin(p,u)
        protected_cpu = max((p.cpu_threads for p in protected_jobs if p.id != j.id and can_drain(p)), default=0) if protect_cpu else 0
        if used_cpu + j.cpu_threads + protected_cpu > cpu_capacity:
            reasons[j.id] = 'waiting_cpu'
            return False, None
        if j.host_memory_mib > host_available:
            reasons[j.id] = 'waiting_host_memory'
            return False, None
        if not j.devices:
            return True, None
        for u in possible(j):
            if u in protected_devices and protected_devices[u] != j.id:
                continue
            if u in exclusive or (j.exclusive and u in occupied):
                continue
            if not slot_available(j,u):
                continue
            if free[u] >= demand(j, u)+margin(j,u):
                return True, u
        choices = possible(j)
        reasons[j.id] = ('waiting_fair_turn' if any(u in protected_devices and protected_devices[u] != j.id for u in choices)
                        else 'waiting_worker_slot' if choices and all(not slot_available(j,u) or u in exclusive or (j.exclusive and u in occupied) for u in choices)
                        else 'waiting_gpu_memory')
        return False, None

    def rotated(values, last):
        return [v for v in values if last is not None and v > last] + [v for v in values if last is None or v <= last]

    chosen, device = None, None
    # Old protected jobs get first claim when their resources become available.
    for j in protected_jobs:
        ok, u = fits(j, protect_cpu=False)
        if ok:
            chosen, device = j, u
            break
    if chosen is None:
        for pool in rotated(pools, state['last_pool']):
            sessions = sorted({j.session for j in jobs if j.pool == pool})
            for session in rotated(sessions, state['last_sessions'].get(pool)):
                for j in jobs:
                    if j.pool != pool or j.session != session:
                        continue
                    # A failed feasibility check above may be retried here;
                    # waiting is not a permanently unschedulable state.
                    if reasons.get(j.id, '').startswith('waiting_'):
                        reasons.pop(j.id)
                    ok, u = fits(j)
                    if ok:
                        chosen, device = j, u
                        break
                if chosen:
                    break
            if chosen:
                break
    reservation = None
    if chosen:
        for j in jobs:
            if j.pool == chosen.pool and (j.submitted, j.order) < (chosen.submitted, chosen.order):
                state['bypasses'][j.id] += 1
        state['last_sessions'][chosen.pool] = chosen.session
        state['last_pool'] = chosen.pool
        reservation = asdict(Lease(chosen.id, device, demand(chosen, device) if device else 0,
                                   chosen.cpu_threads, chosen.host_memory_mib, exclusive=chosen.exclusive, pool=chosen.pool))
        reasons.pop(chosen.id, None)
        # A protection is consumed by this dispatch; the next old sibling must
        # re-enter fair scheduling rather than inherit the reservation.
        if state['protection'].get(chosen.pool, {}).get('job_id') == chosen.id:
            state['protection'].pop(chosen.pool)
        for j in jobs:
            if j.id != chosen.id and j.id not in reasons:
                reasons[j.id] = 'waiting_fair_turn'
    return {'job_id': chosen.id if chosen else None, 'reservation': reservation,
            'state': state, 'waiting': reasons, 'telemetry_stale': stale}
