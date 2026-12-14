"""Validate installed profiles and apply only explicitly selected Hub routes."""
import argparse
import json
from pathlib import Path

from ldm_tts.hub.client import HubClient
from .catalog import PROVIDER, operation
from .provider import profile


def merge_routes(existing, additions):
    replacements = {(r['evaluation'], r.get('target', '*')) for r in additions}
    return [r for r in existing if (r['evaluation'], r.get('target', '*')) not in replacements] + additions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('profiles', nargs='+', type=Path)
    parser.add_argument('--hub-url', help='Omit to validate without changing Hub routes')
    parser.add_argument('--manifest', type=Path, required=True)
    args = parser.parse_args()
    routes, manifest = [], []
    for path in args.profiles:
        path = path.resolve()
        settings, hashes = profile(path)
        routes.append(dict(evaluation=operation(settings['backend']), target=settings['target'],
                           provider=PROVIDER, config={'profile': str(path)}))
        manifest.append(dict(backend=settings['backend'], version=settings['version'],
                             profile=str(path), hashes=hashes, status='installed_not_validated'))
    if len({(r['evaluation'], r['target']) for r in routes}) != len(routes):
        parser.error('Duplicate backend/target profiles')
    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(manifest, indent=2)+'\n', encoding='utf-8')
    if args.hub_url:
        client = HubClient(args.hub_url)
        current = client.request('GET', '/api/v1/routes')
        client.request('POST', '/api/v1/routes/apply',
                       {'routes': merge_routes(current['routes'], routes)})
    print(json.dumps(dict(profiles=len(routes), applied=bool(args.hub_url), manifest=str(args.manifest))))


if __name__ == '__main__':
    main()
