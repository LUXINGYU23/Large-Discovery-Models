import json

import pytest

from ldm_tts.harness import canonical_sha256
from tasks.minibinder.research.attachments import candidate_table_path, publish_candidate_table


def fixture(tmp_path):
    evidence = {'candidates': [{'candidate_id': f'fixture-{i}'} for i in range(512)]}
    source = tmp_path / 'research-decisions' / 'fixture.json'
    source.parent.mkdir()
    source.write_text(json.dumps(evidence))
    return evidence, dict(relative_path='research-decisions/fixture.json', sha256=canonical_sha256(evidence),
                         path='/task_gp_evidence/legacy.json')


def test_publish_full_table_and_restart_without_rewriting(tmp_path):
    evidence, table = fixture(tmp_path)
    root = tmp_path / 'harness'
    receipt = publish_candidate_table(tmp_path, root, ['main_research'], table)
    path = root / 'sessions/main_research/workspace' / receipt['path'].removeprefix('/workspace/')
    assert json.loads(path.read_text()) == evidence
    assert len(evidence['candidates']) == 512
    timestamp = path.stat().st_mtime_ns
    assert publish_candidate_table(tmp_path, root, ['main_research'], table) == receipt
    assert path.stat().st_mtime_ns == timestamp
    assert table['path'] == '/task_gp_evidence/legacy.json'
    assert not (root / 'sessions/branch').exists()
    path.write_text('{}')
    with pytest.raises(ValueError, match='published model evidence digest mismatch'):
        publish_candidate_table(tmp_path, root, ['main_research'], table)


@pytest.mark.parametrize('digest', ['../outside', '0'*63, 'G'*64, None])
def test_reject_invalid_digest(digest):
    with pytest.raises(ValueError, match='invalid model evidence digest'):
        candidate_table_path(digest)


def test_reject_source_escape_and_bad_profile(tmp_path):
    _, table = fixture(tmp_path)
    with pytest.raises(ValueError, match='inside research-decisions'):
        publish_candidate_table(tmp_path, tmp_path/'harness', ['main'], dict(table, relative_path='../private.json'))
    with pytest.raises(ValueError, match='invalid evidence profile'):
        publish_candidate_table(tmp_path, tmp_path/'harness', ['../other'], table)
