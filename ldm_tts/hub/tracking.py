"""Process-local monitoring scope, supplied at Hub startup (never persisted as visibility)."""


def normalize(session_ids):
    if session_ids is None:
        return None
    if isinstance(session_ids, str) or any(not isinstance(s, str) or not s.strip() for s in session_ids):
        raise ValueError('tracked_sessions must be a list of nonempty session IDs')
    return tuple(dict.fromkeys(session_ids))


def includes(hub, session_id):
    ids = getattr(hub, 'tracked_sessions', None)
    return ids is None or session_id in ids


def where(hub, column='session_id', *, prefix=''):
    ids = getattr(hub, 'tracked_sessions', None)
    if ids is None:
        return '1', ()
    ids = tuple(s[len(prefix):] for s in ids if s.startswith(prefix))
    return (f"{column} IN ({','.join('?' for _ in ids)})", ids) if ids else ('0', ())


def restrict(hub, clause, args, column='session_id', *, prefix=''):
    scope, values = where(hub, column, prefix=prefix)
    return f'({clause}) AND ({scope})', (*args, *values)


def batch_scope(hub):
    scope, args = where(hub, 'binding.session_id')
    if getattr(hub, 'tracked_sessions', None) is None:
        return '1', ()
    return (f'''EXISTS (SELECT 1 FROM hub_samples sample
        JOIN hub_links link ON link.sample_id=sample.id
        JOIN hub_bindings binding ON binding.experiment_id=link.experiment_id
        WHERE sample.batch_id=b.id AND {scope})''', args)
