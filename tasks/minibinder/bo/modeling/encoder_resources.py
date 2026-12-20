"""Frozen encoder execution under the Hub's shared resource scheduler."""
from contextlib import contextmanager
import os
from pathlib import Path
import socket
import time
import uuid


def configure(args):
    if args.encoder_device == 'hub':
        from .dynamic_gated import NAME
        if args.bo_kernel != NAME:
            raise ValueError('Hub encoder scheduling currently requires the dynamic four-component kernel')
        if not args.hub_url or not args.campaign_id:
            raise ValueError('encoder-device=hub requires a Hub URL and session ID')
        os.environ['LDM_ENCODER_HUB_URL'] = args.hub_url
        os.environ['LDM_ENCODER_SESSION'] = args.campaign_id
        os.environ['LDM_ENCODER_WAIT_SECONDS'] = str(max(args.bo_decision_timeout, args.bo_fit_timeout))


@contextmanager
def device_lease(device):
    if device != 'hub':
        yield device
        return
    from ldm_tts.hub.client import HubClient
    client = HubClient(os.environ['LDM_ENCODER_HUB_URL'])
    key = 'runtime-' + uuid.uuid4().hex
    path = '/api/v1/resources/clients/' + key
    body = dict(session_id=os.environ['LDM_ENCODER_SESSION'], pool='encoder',
                host=socket.gethostname(), pid=os.getpid(),
                start_ticks=Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19])
    try:
        state = client.request('PUT', path, body)
        deadline = time.monotonic() + float(os.environ['LDM_ENCODER_WAIT_SECONDS'])
        while state['state'] == 'QUEUED':
            if time.monotonic() >= deadline:
                raise TimeoutError('encoder waiting for Hub GPU admission; not zero information gain')
            time.sleep(.1)
            state = client.request('GET', path)
        if state['state'] != 'RUNNING':
            raise RuntimeError('encoder resource request ended: ' + state['state'])
        # UUID avoids assumptions about the host's GPU indices or visibility order.
        import torch
        assigned = state['assignment']['reservation']['device']
        devices = [i for i in range(torch.cuda.device_count())
                   if str(torch.cuda.get_device_properties(i).uuid) == assigned.removeprefix('GPU-')
                   or str(torch.cuda.get_device_properties(i).uuid) == assigned]
        if len(devices) != 1:
            raise RuntimeError('Hub-assigned GPU is not visible to the encoder process: ' + assigned)
        yield 'cuda:' + str(devices[0])
    finally:
        # The caller frees CUDA tensors before exiting this context. Hard-killed
        # children are reaped by the Hub using PID plus process start ticks.
        client.request('POST', path, {'action': 'release'})
