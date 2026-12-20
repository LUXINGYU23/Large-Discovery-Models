"""Publish public evidence into the existing read-only guest resource mount."""
import json
import re
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import canonical_sha256

RESOURCE_DIRECTORY = Path('.ldm-resources') / 'model-evidence'


def candidate_table_path(digest):
    if not isinstance(digest, str) or re.fullmatch(r'[0-9a-f]{64}', digest) is None:
        raise ValueError('invalid model evidence digest')
    return '/workspace/' + (RESOURCE_DIRECTORY / (digest + '.json')).as_posix()


def publish_candidate_table(run_dir, harness_root, profile_ids, table):
    """Copy only the referenced, hash-verified public table, never the run directory.

    The sidecar already mounts each profile's .ldm-resources read-only in the VM.
    Task-owned resources survive sidecar restart and workspace snapshots.
    """
    guest_path = candidate_table_path(table['sha256'])
    source = (run_dir / table['relative_path']).resolve()
    if not source.is_relative_to((run_dir / 'research-decisions').resolve()):
        raise ValueError('model evidence must be inside research-decisions')
    evidence = json.loads(source.read_text(encoding='utf-8'))
    if canonical_sha256(evidence) != table['sha256']:
        raise ValueError('model evidence digest mismatch')
    for profile_id in profile_ids:
        if not re.fullmatch(r'[A-Za-z0-9_-]+', profile_id):
            raise ValueError('invalid evidence profile ID')
        profile = harness_root / 'sessions' / profile_id
        destination = profile / 'workspace' / RESOURCE_DIRECTORY / (table['sha256'] + '.json')
        if not destination.resolve().is_relative_to(profile.resolve()):
            raise ValueError('model evidence destination escaped profile')
        if destination.exists():
            if canonical_sha256(json.loads(destination.read_text(encoding='utf-8'))) != table['sha256']:
                raise ValueError('published model evidence digest mismatch')
        else:
            atomic_json_write(destination, evidence)
    return dict(table, path=guest_path)
