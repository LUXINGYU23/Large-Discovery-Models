"""Portable defaults: devices are discovered; resource demands belong to jobs."""
import os


def cpu_capacity():
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    return max(1, count // 2)


def default_config():
    return dict(version='hub-resources-v1', telemetry_interval_seconds=2,
        telemetry_stale_seconds=10, aging_seconds=300, max_bypasses=3,
        external_wait_alert_seconds=900, gpu_margin_mib=2048, cpu_threads='auto',
        host_margin_mib=8192, resource_retry_limit=1, resource_retry_backoff_seconds=30,
        excluded_gpu_indices=[], pools={
            'design': dict(gpu_indices='auto', max_workers_per_gpu=1, exclusive=True,
                           minimum_free_fraction=.9),
            'fold': dict(gpu_indices='auto', resident=False, max_workers_per_gpu=1,
                         memory_mib_per_worker=14336, exclusive=False),
            'boltz': dict(gpu_indices='auto', max_workers_per_gpu=8, exclusive=False,
                          memory_mib_per_worker=8192, host_memory_mib_per_worker=7605,
                          gpu_margin_mib=8192, gpu_margin_fraction=.1),
            'encoder': dict(gpu_indices='auto', max_workers_per_gpu=1, exclusive=False,
                            memory_mib_per_worker=6144, host_memory_mib_per_worker=4096),
            'cpu': dict(gpu_indices=[], max_workers=cpu_capacity())})


def eligible_indices(config, pool, snapshot):
    requested = pool.get('gpu_indices', 'auto')
    excluded = set(config.get('excluded_gpu_indices', []))
    if requested != 'auto' and (not isinstance(requested, list) or
            any(type(i) is not int or i < 0 for i in requested)):
        raise ValueError('gpu_indices must be auto or a list of nonnegative indices')
    devices = sorted(snapshot['devices'], key=lambda d: (-d['free_mib'], d['index']))
    return [d['index'] for d in devices if d['index'] not in excluded and
            (requested == 'auto' or d['index'] in requested)]
