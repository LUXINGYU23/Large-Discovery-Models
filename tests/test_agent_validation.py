"""Local wire, validation and recovery checks. No external services."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from ldm_tts.harness import (
    HarnessError, HarnessSubmissionError, HarnessSubmissionRequest, HarnessSubmittedArtifact, HarnessTurn, canonical_sha256,
)
from ldm_tts.harness.responses import _parse_submission_errors
from ldm_tts.harness.validation import report
from tasks.minibinder.feedback.contracts import AFFINITY, FAST
from tasks.minibinder.core.real_agent import validate_shortlist
from tasks.minibinder.research.harness import (
    ResearchNeedsRecovery, action_validation, candidate_validator, repair_report, run_candidate_turns,
)


def submit(root, value, *, role='branch', attempt=1):
    body = value if isinstance(value, bytes) else json.dumps(value).encode()
    name = f'{role}-{attempt}.json'
    (root/name).write_bytes(body)
    artifact = HarnessSubmittedArtifact('/artifact_path', 'candidates.json', name,
                                        hashlib.sha256(body).hexdigest(), len(body))
    return HarnessSubmissionRequest(role, 'turn', attempt, {'artifact_path':'candidates.json'}, (artifact,))


def row(key='A'):
    return dict(sequence=key*40, parent_sequence=None, hypothesis_id='id',
                modification='sample', evidence='record', artifact_refs=[])


def test_reports_independent_errors_in_one_pass_and_preserves_receipt(tmp_path):
    context = dict(channel=2, excluded=['A'*40], history=[
        dict(round=1, sequence='A'*40, evaluation=FAST),
        dict(round=4, sequence='A'*40, evaluation=AFFINITY),
    ])
    accepted = {}
    validate = candidate_validator(tmp_path, context, 2, accepted)
    assert validate(submit(tmp_path, {'candidates':[row('D'), row('E')]}, role='other')).decision == 'accept'
    receipt = tmp_path/'validated-candidates.json'
    old = receipt.read_bytes()
    data = dict(candidates=[
        row(), row('D'), dict(row(), sequence=' a'*3, parent_sequence=17, evidence=' ',
                              artifact_refs=['r', None, 5], modification=[], **{'a/b~':0}),
        row('a'), None, {'sequence':False},
    ], extra=7)
    response = validate(submit(tmp_path, data))
    assert response.decision == 'retry'
    errors = {(e.path, e.code): e for e in response.errors}
    assert ('/extra', 'unexpected_field') in errors
    assert 'found 6' in errors['/candidates','candidate_count'].message
    assert 'round 4 entry 1' in errors['/candidates/0/sequence','duplicate_history'].message
    assert 'other row 1' in errors['/candidates/1/sequence','duplicate_branch'].message
    assert 'Row 3' in errors['/candidates/2/sequence','sequence_length'].message
    assert '2=' in errors['/candidates/2/sequence','sequence_characters'].message
    assert ('/candidates/2/parent_sequence','sequence_type') in errors
    assert ('/candidates/2/a~1b~0','unexpected_field') in errors
    for key in ('evidence', 'modification'):
        assert (f'/candidates/2/{key}','nonempty_string_required') in errors
    for i in (1, 2):
        assert (f'/candidates/2/artifact_refs/{i}','reference_type') in errors
    assert 'row 1' in errors['/candidates/3/sequence','duplicate_row'].message
    assert ('/candidates/4','object_required') in errors
    assert ('/candidates/5/evidence','missing_field') in errors
    assert all(e.hint for e in response.errors)
    assert receipt.read_bytes() == old and set(accepted) == {'other'}
    assert validate(submit(tmp_path, {'candidates':[row('C'),row('F')]}, attempt=2)).decision == 'accept'


@pytest.mark.parametrize('body,code,needle', [
    (b'{"candidates":\n]}', 'invalid_json', 'line 2, column 1'),
    (b'\xff', 'invalid_encoding', 'byte 1'),
    ({'candidates':123}, 'array_required', 'number'),
    ([], 'object_required', 'array'),
])
def test_corrupt_or_malformed_file(tmp_path, body, code, needle):
    validate = candidate_validator(tmp_path, dict(channel=0, excluded=[], history=[]), 1, {})
    request = submit(tmp_path, body)
    error, = validate(request).errors
    assert error.code == code and needle in error.message
    (tmp_path/'branch-1.json').write_bytes(b'{}')
    assert validate(request).errors[0].code == 'system_snapshot_integrity'
    (tmp_path/'branch-1.json').unlink()
    assert validate(request).errors[0].code == 'system_snapshot_missing'


def test_action_phase_brief_budget():
    errors = action_validation(dict(action='accept_wet', reason=' ', brief='extra'), 'plan').errors
    assert {e.path for e in errors} == {'/action', '/reason', '/brief'}
    assert any('prepare_pool' in e.hint for e in errors)
    errors = action_validation(dict(action='research_brief', reason='ok', brief='a'*4097), 'brief').errors
    assert len(errors) == 1 and '4097' in errors[0].message and errors[0].path == '/brief'
    value = dict(action='execute_compute', reason='ok')
    assert action_validation(value, 'compute_review', remaining=7, batch=8).errors[0].code == 'resource_compute_budget'
    assert action_validation(value, 'compute_review', remaining=8, batch=8).decision == 'accept'


def test_id_errors_do_not_enable_repeat_exception_for_invalid_rows():
    catalog = {'a': {'sequence': 'one'}, 'b': {'sequence': 'one'}}
    def check(ids, attempt):
        request = HarnessSubmissionRequest('test', 'turn', attempt, {'candidate_ids': ids})
        return validate_shortlist(request, catalog, 2, previously_assayed=set(), max_attempts=3)
    assert {e.path for e in check(['a', 'b', 9, 'missing'], 3).errors} == {
        '/candidate_ids', '/candidate_ids/1', '/candidate_ids/2', '/candidate_ids/3'}
    assert check(['a','b'], 2).decision == 'retry'
    assert check(['a','b'], 3).decision == 'accept'


def test_tool_timeout_does_not_erase_previous_artifact_error(tmp_path):
    turn = HarnessTurn('branch', 'turn', 1, 0, 0, canonical_sha256([]), '{}')
    folder = tmp_path/'sessions/branch/turns/turn'
    folder.mkdir(parents=True)
    error = dict(code='permission_artifact_read', path='/artifact_path',
                 message='Permission denied.', hint='Check access permissions.')
    (folder/'last-artifact-error.json').write_text(json.dumps(dict(attemptIndex=1, errors=[error])))

    class Client:
        def run_turn(self, turns, **kwargs):
            if turns[0].turn_id == 'turn':
                raise HarnessError('tool_budget_exhausted')
            errors = json.loads(turns[0].message)['repair']['validation']['errors']
            assert errors[0] == error and errors[1]['code'] == 'resource_tool_budget'
            return [SimpleNamespace(profile_id='branch', submission_status='accepted')]

    run_candidate_turns(Client(), [turn], validator=None, authorizer=None,
                        recovery_timeout=0, artifact_root=tmp_path)


def test_repair_replay_matches_original_errors_and_terminal_journal(tmp_path):
    turn = HarnessTurn('branch', 'turn', 1, 0, 0, canonical_sha256([]), '{}')
    validate = candidate_validator(tmp_path, dict(channel=0, excluded=[], history=[]), 2, {})
    response = validate(submit(tmp_path, {'candidates':[{'sequence':4}]}))
    wire = [e.to_dict() for e in response.errors]
    calls = []

    class Client:
        def run_turn(self, turns, **kwargs):
            calls.append(turns[0])
            if len(calls) == 2:
                raise HarnessError('disconnected')
            return [SimpleNamespace(profile_id='branch', submission_status='rejected',
                                    validation_errors=_parse_submission_errors(wire))]

    args = dict(validator=validate, authorizer=None, recovery_timeout=0, artifact_root=tmp_path, repairs=1)
    with pytest.raises(HarnessError, match='disconnected'):
        run_candidate_turns(Client(), [turn], **args)
    with pytest.raises(ResearchNeedsRecovery):
        run_candidate_turns(Client(), [turn], **args)
    assert calls[1] == calls[2]
    repair = json.loads(calls[2].message)['repair']['validation']
    assert repair == report(response.errors)
    journal = json.loads((tmp_path/'candidate-recovery.json').read_text())
    assert journal['validation']['errors'] == wire


def test_large_repair_falls_back_to_host_errors_when_workspace_copy_changes(tmp_path):
    turn = HarnessTurn('branch', 'turn', 1, 0, 0, canonical_sha256([]), '{}')
    session = tmp_path/'sessions/branch'
    attempt = session/'turns/turn/attempts/0001'
    attempt.mkdir(parents=True)
    workspace = session/'workspace'
    workspace.mkdir()
    file = workspace/'validation-1234.json'
    detail = report(action_validation(dict.fromkeys('abcdefg'), 'plan').errors)
    file.write_text(json.dumps(detail))
    (attempt/'validation.json').write_text(json.dumps(dict(attemptIndex=1, preview_count=5,
                                                           full_report='/workspace/'+file.name)))
    assert repair_report(tmp_path, turn, detail)['errors'] == detail['errors'][:5]
    file.write_text('{}')
    assert repair_report(tmp_path, turn, detail) == detail


def test_python_pi_python_validation_roundtrip(tmp_path):
    """Exercise the built Pi tool locally without a provider or a live session."""
    repo = Path(__file__).resolve().parents[1]
    if not shutil.which('node') or not (repo/'harnesses/pi/dist/submission.js').exists():
        pytest.skip('Build harnesses/pi first to exercise the cross-language path')
    validate = candidate_validator(tmp_path, dict(channel=0, excluded=[], history=[]), 128, {})
    response = validate(submit(tmp_path, {'candidates':[None]*128}))
    expected = report(response.errors)
    script = """
        import {SubmissionController} from './harnesses/pi/dist/submission.js';
        import {mkdir, readFile} from 'node:fs/promises';
        import {join} from 'node:path';
        import {readFileSync} from 'node:fs';
        const root = process.argv[1], profile = join(root, 'sessions', 'branch');
        const workspace = join(profile, 'workspace');
        await mkdir(workspace, {recursive:true});
        const controller = new SubmissionController({artifactRoot:root, submissionContract:{
            toolName:'submit', payloadSchema:{type:'object'}, artifactRules:[]}}, workspace);
        const response = JSON.parse(readFileSync(0, 'utf8'));
        await controller.begin('branch', 'turn', join(profile,'turns','turn'), async()=>{},
            async req => req.attemptIndex === 1 ? response : {...response, decision:'reject_turn'});
        const call = () => controller.tool().execute('id', {});
        const retry = await call().catch(e => e.message);
        const terminal = (await call()).content[0].text;
        const reports = [];
        for (const text of [retry,terminal]) {
            const data = JSON.parse(text.split('Validation report: ')[1]);
            const file = join(workspace,data.full_report.split('/').at(-1));
            reports.push(JSON.parse(await readFile(file,'utf8')));
        }
        console.log(JSON.stringify({reports,errors:controller.submission.validationErrors}));
    """
    raw = subprocess.check_output(['node', '--input-type=module', '-e', script, str(tmp_path)],
                                  input=json.dumps(response.to_dict()).encode(), cwd=repo, timeout=30)
    result = json.loads(raw)
    assert result['reports'] == [expected, expected]
    turn = HarnessTurn('branch', 'turn', 1, 0, 0, canonical_sha256([]), '{}')
    detail = report(_parse_submission_errors(result['errors']))
    repair = repair_report(tmp_path, turn, detail)
    saved = tmp_path/'sessions/branch/workspace'/Path(repair['full_report']).name
    assert json.loads(saved.read_text(encoding='utf-8')) == expected == detail


def test_exhausted_branch_resumes_with_full_report_and_keeps_only_valid_rows(tmp_path):
    context = dict(channel=2, excluded=['A'*40], history=[])
    accepted = {}
    validate = candidate_validator(tmp_path, context, 6, accepted)
    original = HarnessTurn('branch','turn',1,0,0,canonical_sha256([]),'{}')
    data = {'candidates':[dict(row('C'), evidence=''), row('C'), row('C'), row(), row('D'), None]}
    old_error = HarnessSubmissionError('/artifact_path','invalid_candidates','old one-line failure')
    calls = []

    class Client:
        def run_turn(self, turns, **kwargs):
            turn, = turns
            calls.append(turn.turn_id)
            if turn.turn_id == 'turn_repair_3':
                assert accepted == {}
                report = json.loads(turn.message)['repair']['validation']
                assert report['by_code'] == dict(nonempty_string_required=1, duplicate_row=1,
                                                 duplicate_history=1, object_required=1)
            request = submit(tmp_path, data, attempt=turn.round_index)
            return [SimpleNamespace(profile_id='branch', turn_id=turn.turn_id, submission_status='rejected',
                        submission=request.submission, submitted_artifacts=request.artifacts,
                        validation_errors=(old_error,), submission_digest=request.digest)]

    kwargs = dict(validator=validate, authorizer=None, recovery_timeout=0, artifact_root=tmp_path,
                  review_rejection=lambda r, exhausted: validate(r, review=True, allow_partial=exhausted))
    with pytest.raises(ResearchNeedsRecovery):
        run_candidate_turns(Client(), [original], repairs=2, **kwargs)
    assert calls == ['turn','turn_repair_1','turn_repair_2'] and not accepted
    results = run_candidate_turns(Client(), [original], repairs=3, **kwargs)
    assert calls[3:] == ['turn_repair_2','turn_repair_3']
    assert results[0].submission_status == 'rejected'
    assert [r['sequence'] for r in accepted['branch']] == ['C'*40, 'D'*40]
    log = json.loads((tmp_path/'admissions/turn_repair_3.json').read_text())
    assert log['kept_rows'] == [2, 5] and log['dropped_rows'] == [1,3,4,6]
    assert log['validation']['total'] == 4
    assert json.loads((tmp_path/'candidate-recovery.json').read_text())['status'] == 'completed'


@pytest.mark.parametrize('data,code', [
    (b'{','invalid_json'), ({'candidates':[]},'candidate_count'),
    ({'candidates':[None]},'object_required'),
    ({'candidates':[row()], 'unknown':True}, 'unexpected_field'),
    ({'candidates':[row()]},'resource_wall_time'),
    ({'candidates':[row()]},'permission_snapshot_read'),
    ({'candidates':[row()]},'system_snapshot_missing'),
])
def test_failed_files_or_resource_limits_never_admitted(tmp_path, data, code):
    accepted = {}
    validate = candidate_validator(tmp_path, dict(channel=0, excluded=[], history=[]), 2, accepted)
    request = submit(tmp_path, data)
    result = SimpleNamespace(profile_id='branch', turn_id='turn', submission_status='rejected',
        submission=request.submission, submitted_artifacts=request.artifacts, submission_digest=request.digest,
        validation_errors=(HarnessSubmissionError('', code, 'failed'),))
    answer = validate(result, review=True, allow_partial=True)
    assert answer.decision == 'retry' and code in {error.code for error in answer.errors}
    assert not accepted and not (tmp_path/'validated-candidates.json').exists()
