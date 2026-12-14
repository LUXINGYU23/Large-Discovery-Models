"""Host-owned Agent bridge. Guests receive artifacts, never service credentials."""
import json
from pathlib import Path
from urllib.parse import urlencode, quote

from experiment_service.service import digest
from ldm_tts.hub.client import HubClient
from .catalog import TOOLS


class DesignTools:
    def __init__(self, client, session_id, context, namespace):
        self.client, self.session_id, self.context = client, session_id, context
        self.namespace = digest(str(namespace))[7:19]

    def dispatch(self, name, arguments):
        if name not in TOOLS:
            raise ValueError('This bridge only authorizes protein design and artifact inspection')
        if not isinstance(arguments, dict):
            raise ValueError('Tool arguments must be an object')
        query = urlencode({'session_id': self.session_id})
        if name == 'list_design_tools':
            if arguments: raise ValueError('list_design_tools takes no arguments')
            return self.client.request('GET', '/api/v1/design-tools?'+query)
        if name == 'get_artifact':
            if set(arguments) != {'artifact_id'}: raise ValueError('get_artifact requires only artifact_id')
            return self.client.request('GET', '/api/v1/design-artifacts/'+quote(arguments['artifact_id'], safe='')+'?'+query)
        if name == 'tool_status':
            if set(arguments) != {'request_id'}: raise ValueError('tool_status requires only request_id')
            result = self.client.request('GET', '/api/v1/tool-requests/'+quote(arguments['request_id'], safe=''))
            if result['session_id'] != self.session_id:
                raise ValueError('Request does not belong to the active session')
            # Only design-job fields are visible through this bridge.
            if result['tool'] not in ('design_binder', 'design_sequence'):
                raise ValueError('Use the public observation tools for computational or assay results')
            return result
        data = dict(arguments)
        label = data.pop('request_id', None)
        if not isinstance(label, str) or not label or len(label) > 120:
            raise ValueError('/request_id: supply a stable label (1–120 characters); reuse it on retries')
        if data.get('round') != self.context.get('round'):
            raise ValueError('/round: must match the current research round')
        if self.context.get('phase') not in ('expand_wet', 'expand', 'research', 'prepare_pool', 'select_wet', 'plan'):
            raise ValueError('Design execution is only available while constructing a research pool')
        request_id = 'design-'+digest([self.session_id, self.namespace, label])[7:39]
        return self.client.request('PUT', '/api/v1/tool-requests/'+request_id,
            dict(session_id=self.session_id, tool=name, arguments=data))


class AttachedTools:
    """Close the socket with the harness, including failures during __enter__."""
    def __init__(self, client, stack):
        self.client, self.stack = client, stack

    def __getattr__(self, key):
        return getattr(self.client, key)

    def __enter__(self):
        try:
            self.client.__enter__()
        except BaseException:
            self.stack.close()
            raise
        return self

    def __exit__(self, *args):
        try:
            return self.client.__exit__(*args)
        finally:
            self.stack.close()
