"""Host-owned Agent bridge. Guests receive artifacts, never service credentials."""
import json
from pathlib import Path
from urllib.parse import urlencode, quote

from experiment_service.service import digest
from ldm_tts.hub.client import HubClient
from .catalog import TOOLS
from .interaction import DEFAULT_MODE, MODES


class DesignTools:
    def __init__(self, client, session_id, context, namespace, *, mode=DEFAULT_MODE):
        if mode not in MODES:
            raise ValueError('invalid protein design interaction mode')
        self.mode = mode
        self.client, self.session_id, self.context = client, session_id, context
        self.namespace = digest(str(namespace))[7:19]
        self.visible_path = Path(namespace)/'design-visible.json'

    def remember(self, key, result):
        from ldm_tts.engine.run_store import atomic_json_write
        values = json.loads(self.visible_path.read_text()) if self.visible_path.exists() else {}
        values[key] = result
        atomic_json_write(self.visible_path, values)
        return result

    def pending_requests(self):
        """Refresh unfinished requests before admitting a candidate submission.

        A transport interruption must not let an Agent submit an old fallback
        pool while its design jobs continue in the Hub.
        """
        if self.mode == 'async':
            return []
        visible = json.loads(self.visible_path.read_text()) if self.visible_path.exists() else {}
        pending = []
        terminal = {'completed', 'failed', 'cancelled', 'canceled'}
        for key, record in visible.items():
            if not key.startswith('request:'):
                continue
            if record.get('jobs') and all(j.get('status') in terminal for j in record['jobs']):
                continue
            result = self.dispatch('tool_status', {'request_id': record['id']})
            if not result.get('jobs') or any(j.get('status') not in terminal for j in result['jobs']):
                pending.append(result['id'])
        return pending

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
            return self.remember('artifact:'+arguments['artifact_id'], self.client.request(
                'GET', '/api/v1/design-artifacts/'+quote(arguments['artifact_id'], safe='')+'?'+query))
        if name == 'tool_status':
            if set(arguments) != {'request_id'}: raise ValueError('tool_status requires only request_id')
            visible = json.loads(self.visible_path.read_text()) if self.visible_path.exists() else {}
            inherited = visible.get('request:'+arguments['request_id'])
            if inherited and inherited['session_id'] != self.session_id:
                if any(j.get('status') == 'pending' for j in inherited['jobs']):
                    raise ValueError('Source request was pending at fork; submit a new request in this session')
                return inherited
            result = self.client.request('GET', '/api/v1/tool-requests/'+quote(arguments['request_id'], safe=''))
            if result['session_id'] != self.session_id:
                raise ValueError('Request does not belong to the active session')
            # Only design-job fields are visible through this bridge.
            if result['tool'] not in ('design_binder', 'design_sequence'):
                raise ValueError('Use the public observation tools for computational or assay results')
            return self.remember('request:'+arguments['request_id'], result)
        data = dict(arguments)
        label = data.pop('request_id', None)
        if not isinstance(label, str) or not label or len(label) > 120:
            raise ValueError('/request_id: supply a stable label (1–120 characters); reuse it on retries')
        if data.get('round') != self.context.get('round'):
            raise ValueError('/round: must match the current research round')
        if self.context.get('phase') not in ('expand_wet', 'expand', 'research', 'prepare_pool', 'select_wet', 'plan'):
            raise ValueError('Design execution is only available while constructing a research pool')
        request_id = 'design-'+digest([self.session_id, self.namespace, label])[7:39]
        return self.remember('request:'+request_id, self.client.request('PUT', '/api/v1/tool-requests/'+request_id,
            dict(session_id=self.session_id, tool=name, arguments=data)))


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
