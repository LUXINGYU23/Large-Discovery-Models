"""Hub-owned labels; never change session identity or source databases."""
import json

from experiment_service.service import canonical


def decorate(hub, row):
    stored = hub.store.row('SELECT value FROM hub_settings WHERE key=?', ('session_display:'+row['id'],))
    display = json.loads(stored['value']) if stored else {}
    return {**row, 'alias': display.get('alias', ''),
            'display_name': display.get('alias') or row['id'],
            'display_note': display.get('note', ''), 'hidden': display.get('hidden', False)}


def update(hub, sid, body):
    if not isinstance(body, dict) or set(body)-{'alias', 'note', 'hidden'}:
        raise ValueError('Expected an object containing alias, note and/or hidden')
    for key, limit in [('alias', 120), ('note', 1000)]:
        if key in body and (not isinstance(body[key], str) or len(body[key]) > limit):
            raise ValueError(f'{key} must be a string of at most {limit} characters')
    if 'hidden' in body and not isinstance(body['hidden'], bool):
        raise ValueError('hidden must be a boolean')
    hub.session(sid)  # Validate local or linked identity before writing metadata.
    with hub.store.tx() as db:
        row = db.execute('SELECT value FROM hub_settings WHERE key=?', ('session_display:'+sid,)).fetchone()
        value = json.loads(row[0]) if row else {}
        value.update({k: v.strip() if isinstance(v, str) else v for k, v in body.items()})
        db.execute('INSERT OR REPLACE INTO hub_settings(key,value) VALUES (?,?)',
                   ('session_display:'+sid, canonical(value)))
        hub.audit('session_display_updated', {'session_id': sid, **value}, db)
    return hub.session(sid)
