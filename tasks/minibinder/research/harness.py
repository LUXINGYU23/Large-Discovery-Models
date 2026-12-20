"""Persistent main researcher and snapshot-forked proposal branches.

Only this adapter knows Pi. Guests access authorized design tools through a host bridge.
"""
import json
import os
import re
import threading
from copy import deepcopy
from dataclasses import asdict, replace
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import (HarnessError, HarnessClient, HarnessProfile, HarnessTurn, HarnessLimits,
    HarnessSubmissionContract, HarnessSubmissionValidation, HarnessSubmissionError,
    HarnessArtifactRule, HarnessToolExtension, canonical_sha256, directory_sha256, file_sha256)
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.compaction import load_compaction_profile, pin_provider_configuration
from ldm_tts.harness.pi_guest import PiGuestRuntime
from ldm_tts.harness.container import pi_sidecar_command, provider_network_options
from ldm_tts.harness.research_runtime import (ResearchCoordinator, main_research_profile,
    read_candidate_snapshot)
from ldm_tts.harness.validation import SubmissionIssues, field_errors, kind, report
from ldm_tts.harness.research_strategy import load_research_strategy, DEFAULT_RESEARCH_STRATEGY
from ldm_tts.hub.profiles import credential
from tasks.minibinder.core.real_agent import CallBudget
from .expander import ROLES, inspect_candidates, validate_candidate_payload
from .review import REVIEW, review_errors
from .attachments import publish_candidate_table
from .benchmark_context import resolve_benchmark_context, with_benchmark_context, benchmark_instructions
from tasks.minibinder.bo.settings import resolve
from tasks.minibinder.feedback.contracts import AFFINITY, FAST
from tasks.minibinder.protein_tools import interaction as design_interaction

SKILLS = Path(__file__).resolve().parents[1]/'resources/harness/skills'
ACTIONS = {
    'target_review': ('submit_target_review',),
    'plan': ('prepare_pool',),
    'compute_review': ('execute_compute', 'skip_compute'),
    'wet_review': ('accept_wet', 'research_wet'),
}

DEFAULT_BASH_TIMEOUT_SECONDS = 300
PARTIAL_AFTER_REPAIRS = 3
DEFAULT_BRANCH_REPAIRS = PARTIAL_AFTER_REPAIRS
SUBMISSIONS_PER_TURN = 4
ACTION_TEXT_LIMIT = 4096


class ResearchNeedsRecovery(RuntimeError):
    """A durable, resumable stop; not a completed experiment or an unexpected crash."""


def execution_settings(profile):
    values = dict(bash_timeout_seconds=profile.get('bash_timeout_seconds', DEFAULT_BASH_TIMEOUT_SECONDS),
                  branch_repairs=profile.get('branch_repairs', DEFAULT_BRANCH_REPAIRS))
    for name, value in values.items():
        if type(value) is not int or value < (1 if name == 'bash_timeout_seconds' else 0):
            raise ValueError(f'{name} must be a valid integer')
    return values


class MainSessionClient:
    """One monotonic cursor chain for decision turns AND coordinator brief turns.

    ResearchCoordinator numbers expansion snapshots, whereas runtime numbers
    actions. Neither counter is a persistent Pi session cursor on its own.
    """
    def __init__(self, client, path, history, *, research_protocol=False):
        self.client, self.path, self.history = client, path, history
        self.config = client.config
        self.research_protocol = research_protocol

    def __enter__(self):
        self.client.__enter__()
        return self

    def __exit__(self, *args):
        return self.client.__exit__(*args)

    def run_turn(self, turns, **kwargs):
        if len(turns) != 1 or turns[0].profile_id != 'main_research':
            raise ValueError('main session adapter expects one coordinator turn')
        turn = turns[0]
        brief = self.research_protocol and turn.turn_id.startswith('main_round_')
        if brief:
            payload = json.loads(turn.message)
            payload['instructions'] = ('Read the research skill. Reconcile public evidence, preserve alternatives '
                'in research.md and finish with submit_research_action using action=research_brief, '
                f'reason explaining the research allocation, and brief (at most {ACTION_TEXT_LIMIT} characters).')
            turn = replace(turn, message=json.dumps(payload, sort_keys=True))
            kwargs['submission_validator'] = lambda request: action_validation(request.submission, 'brief')
        state = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else dict(
            cursor=0, prefix_digest=canonical_sha256([]), turns={})
        identity = canonical_sha256(dict(message=turn.message, history=self.history))
        saved = state['turns'].get(turn.turn_id)
        if saved is None:
            cursor = state['cursor']
            if cursor > len(self.history) or canonical_sha256(self.history[:cursor]) != state['prefix_digest']:
                raise ValueError('main public history prefix changed')
            saved = dict(round_index=len(state['turns'])+1, history_from_seq=cursor,
                history_to_seq=len(self.history), history_digest=canonical_sha256(self.history[cursor:]),
                input_digest=identity)
            state['turns'][turn.turn_id] = saved
            atomic_json_write(self.path, state)  # before the provider/commit
        elif saved['input_digest'] != identity:
            source = self.path.parent/'tree/main/sessions/main_research/turns'/turn.turn_id/'input.json'
            old = json.loads(source.read_text(encoding='utf-8')) if source.exists() else {}
            old_payload, new_payload = json.loads(old.get('message', '{}')), json.loads(turn.message)
            original_identity = canonical_sha256(dict(message=old.get('message'), history=self.history))
            equivalent = old_payload == new_payload
            legacy_contract = ('experiment' not in old_payload and
                {k:v for k,v in new_payload.items() if k != 'experiment'} == old_payload)
            if original_identity != saved['input_digest'] or not (equivalent or legacy_contract):
                raise ValueError('main turn changed on replay')
            turn = replace(turn, message=old['message'])
        turn = replace(turn, **{k:v for k,v in saved.items() if k != 'input_digest'})
        results = self.client.run_turn((turn,), **kwargs)
        if results[0].submission_status == 'accepted' and saved['history_to_seq'] >= state['cursor']:
            state.update(cursor=saved['history_to_seq'], prefix_digest=canonical_sha256(self.history))
            atomic_json_write(self.path, state)
        if brief and results[0].submission_status == 'accepted':
            results = tuple(replace(r, submission={'brief':r.submission['brief']}) for r in results)
        return results


def allowed_actions(phase, advice=None, wet_override=None):
    if phase == 'wet_review' and wet_override and wet_override.get('allowed'):
        return (*ACTIONS[phase], 'override_wet')
    if phase == 'compute_review' and advice is not None and not advice.get('executable'):
        return ('skip_compute',)
    return ACTIONS[phase]


def action_contract(phase, *, override_enabled=False):
    # The schema is invariant across phases: persistent Harness identities hash
    # the contract. Phase-specific legality is enforced by host validators.
    extra = ({'candidate_ids': {'type': 'array', 'items': {'type': 'string'}},
              'candidate_version': {'type': 'string'}, 'model_version': {'type': 'integer'}}
             if override_enabled else {})
    return HarnessSubmissionContract('research_action', 'submit_research_action', {
        'type': 'object', 'additionalProperties': False, 'required': ['action', 'reason'],
        'properties': {'action': {'type': 'string', 'enum': sorted({x for values in ACTIONS.values() for x in values}|{'research_brief'}|({'override_wet'} if override_enabled else set()))},
                       'reason': {'type': 'string', 'minLength': 1, 'maxLength': ACTION_TEXT_LIMIT},
                       'brief': {'type': 'string', 'minLength': 1, 'maxLength': ACTION_TEXT_LIMIT},
                       'review': REVIEW, **extra}},
        max_validation_attempts=3)


def validate_action(value, phase, *, remaining=None, batch=None, advice=None, web_enabled=None, wet_override=None):
    fields = {'brief': ('reason', 'brief'), 'target_review': ('reason', 'review')}.get(phase, ('reason',))
    allowed = ('research_brief',) if phase == 'brief' else allowed_actions(phase, advice, wet_override)
    override = isinstance(value, dict) and value.get('action') == 'override_wet'
    extras = {'candidate_ids', 'candidate_version', 'model_version'} if override else set()
    errors = field_errors(value, {'action', *fields, *extras})
    if isinstance(value, dict):
        if 'action' in value and value['action'] not in allowed:
            action = repr(value['action'][:80]) if isinstance(value['action'], str) else kind(value['action'])
            errors.append(HarnessSubmissionError('/action', 'action_not_allowed',
                f'Action {action} is unavailable in phase {phase}.', f'Choose one of {", ".join(allowed)}.'))
        elif (value.get('action') == 'execute_compute'
              and remaining is not None and batch is not None and remaining < batch):
            errors.append(HarnessSubmissionError('/action', 'resource_compute_budget',
                f'Only {remaining} requests remain, action requires {batch}.', 'Choose skip_compute.'))
        if override:
            permission = wet_override or {}
            for key in ('candidate_version', 'model_version'):
                if key in value and (type(value[key]) is not type(permission.get(key)) or value[key] != permission.get(key)):
                    errors.append(HarnessSubmissionError('/'+key, 'stale_model_or_candidates',
                        f'{key} is {value[key]!r}; expected {permission.get(key)!r}.',
                        'Read the current wet_override versions and resubmit.'))
            ids = value.get('candidate_ids')
            if not isinstance(ids, list):
                errors.append(HarnessSubmissionError('/candidate_ids', 'array_required',
                    f'candidate_ids is {kind(ids)}; expected an array.', 'Submit candidate IDs from the frozen evidence table.'))
            else:
                quota = permission.get('quota')
                if len(ids) != quota:
                    errors.append(HarnessSubmissionError('/candidate_ids', 'wrong_count',
                        f'Received {len(ids)} IDs; expected exactly {quota}.', 'Use the scheduled wet quota, not the pool size.'))
                seen_ids, eligible = {}, set(permission.get('eligible_candidate_ids', []))
                for i, candidate_id in enumerate(ids):
                    path = f'/candidate_ids/{i}'
                    if not isinstance(candidate_id, str) or candidate_id not in eligible:
                        errors.append(HarnessSubmissionError(path, 'ineligible_candidate',
                            f'Row {i+1}: {candidate_id!r} is not an eligible ID in the frozen pool.',
                            'Choose an eligible candidate; request research_wet for a new sequence.'))
                    if isinstance(candidate_id, str):
                        if candidate_id in seen_ids:
                            errors.append(HarnessSubmissionError(path, 'duplicate_candidate',
                                f'Row {i+1}: {candidate_id!r} repeats row {seen_ids[candidate_id]+1}.', 'Submit each candidate once.'))
                        seen_ids[candidate_id] = i
        for key in fields:
            if key not in value:
                continue
            if key == 'review':
                errors.extend(review_errors(value[key], web_enabled))
                continue
            text = value[key]
            if not isinstance(text, str) or not text.strip() or len(text) > ACTION_TEXT_LIMIT:
                actual = (f'length {len(text)}' if text.strip() else 'blank') if isinstance(text, str) else kind(text)
                errors.append(HarnessSubmissionError('/'+key, 'invalid_action_text',
                    f'{key} is {actual}, expected nonblank text of length 1–{ACTION_TEXT_LIMIT}.',
                    f'Correct {key} before resubmitting.'))
    if errors:
        raise SubmissionIssues(errors)
    return value


def action_validation(value, phase, **limits):
    try:
        validate_action(value, phase, **limits)
    except SubmissionIssues as exc:
        return HarnessSubmissionValidation('retry', exc.errors)
    return HarnessSubmissionValidation('accept')


def last_validation(root, turn):
    """Use this turn's most recent attempt, including failures before snapshot validation."""
    if root is None:
        return {}
    folder = Path(root)/'sessions'/turn.profile_id/'turns'/turn.turn_id
    files = list((folder/'attempts').glob('*/validation.json'))
    artifact_error = folder/'last-artifact-error.json'
    if artifact_error.exists():
        files.append(artifact_error)
    records = (json.loads(f.read_text(encoding='utf-8')) for f in files)
    return max(records, key=lambda record: record['attemptIndex'], default={})


def repair_report(root, turn, detail):
    # Reuse a long report only when the guest copy still matches the host record.
    record = last_validation(root, turn)
    path = record.get('full_report')
    if not isinstance(path, str) or not re.fullmatch(r'/workspace/validation-[a-f0-9-]+\.json', path):
        return detail
    workspace = Path(root)/'sessions'/turn.profile_id/'workspace'
    file = workspace/Path(path).name
    try:
        if file.is_symlink() or not file.is_file() or file.resolve().parent != workspace.resolve():
            return detail
        if file.stat().st_size > len(json.dumps(detail, indent=2)):
            return detail
        if json.loads(file.read_text(encoding='utf-8')) == detail:
            return dict(detail, errors=detail['errors'][:record.get('preview_count', 0)], full_report=path)
    except (OSError, ValueError, RecursionError):
        pass
    return detail


def restore_turn_message(root, turn):
    """Preserve exact JSON message bytes when a resumed context only reordered keys."""
    path = Path(root)/'sessions'/turn.profile_id/'turns'/turn.turn_id/'input.json'
    if not path.exists():
        return turn
    saved = json.loads(path.read_text(encoding='utf-8'))
    current = turn.to_dict()
    if any(saved.get(k) != v for k, v in current.items() if k not in {'message', 'inputDigest'}):
        raise ValueError('resumed turn identity changed')
    try:
        equivalent = json.loads(saved['message']) == json.loads(turn.message)
    except (ValueError, TypeError):
        equivalent = saved['message'] == turn.message
    if not equivalent:
        raise ValueError('resumed turn message changed')
    restored = replace(turn, message=saved['message'])
    if restored.input_digest != saved['inputDigest']:
        raise ValueError('saved turn input digest is invalid')
    return restored


def run_candidate_turns(client, turns, *, validator, authorizer, recovery_timeout,
                        repairs=DEFAULT_BRANCH_REPAIRS, artifact_root=None, bash_timeout_seconds=DEFAULT_BASH_TIMEOUT_SECONDS,
                        review_rejection=None, journal_name='candidate-recovery.json'):
    """Durable per-branch repair; successful turns are replayed, never regenerated."""
    if artifact_root:
        turns = tuple(restore_turn_message(artifact_root, t) for t in turns)
    originals = {t.profile_id:t for t in turns}
    active, attempts = dict(originals), {t.profile_id:0 for t in turns}
    journal = Path(artifact_root)/journal_name if artifact_root else None
    if journal and journal.exists():
        saved = json.loads(journal.read_text(encoding='utf-8'))
        if saved['originals'] != {k:canonical_sha256(asdict(t)) for k,t in originals.items()}:
            raise ValueError('candidate recovery input changed')
        active = {k:replace(originals[k], **v) for k,v in saved['turns'].items()}
        attempts = saved['attempts']
    while True:
        try:
            results = client.run_turn(tuple(active[t.profile_id] for t in turns),
                submission_validator=validator, provider_authorizer=authorizer,
                recovery_timeout_seconds=recovery_timeout)
            failed = {}
            for result in results:
                if result.submission_status == 'accepted':
                    continue
                role = result.profile_id
                errors = result.validation_errors
                if review_rejection is not None:
                    # Replay retains the original native rejection. Recheck the bound snapshot,
                    # never the mutable workspace, even for old one-line validation messages.
                    exhausted = attempts[role] >= max(repairs, PARTIAL_AFTER_REPAIRS)
                    review = review_rejection(result, exhausted)
                    if review.decision == 'accept':
                        continue
                    errors = review.errors
                failed[role] = (errors, True)
            if not failed:
                if journal and journal.exists():
                    record = json.loads(journal.read_text(encoding='utf-8'))
                    atomic_json_write(journal, dict(record, status='completed'))
                return results
        except HarnessError as exc:
            if artifact_root is None or not any(x in str(exc).lower() for x in (
                    'submission recovery exhausted', 'tool_budget_exhausted', 'session wall-time limit reached')):
                raise
            failed = {}
            for role, turn in active.items():
                committed = Path(artifact_root)/'turns'/turn.turn_id/'turn_committed.json'
                saved = json.loads(committed.read_text(encoding='utf-8')) if committed.exists() else {}
                if saved.get('submissionStatus') == 'accepted':
                    continue
                issues = [HarnessSubmissionError(**e) for e in saved.get('validationErrors', [])]
                if not issues:
                    latest = last_validation(artifact_root, turn)
                    issues.extend(HarnessSubmissionError(**e) for e in latest.get('errors', []))
                    code = ('resource_tool_budget' if 'tool_budget_exhausted' in str(exc).lower()
                            else 'resource_wall_time' if 'wall-time' in str(exc).lower()
                            else 'submission_recovery_exhausted')
                    issues.append(HarnessSubmissionError('', code, str(exc),
                        'Check the last submission report and remaining resources before retrying.'))
                failed[role] = (issues, bool(saved))
            if not failed:
                raise
        for role, (issues, committed) in failed.items():
            detail = report(issues)
            error = f"{detail['total']} errors. " + ' | '.join(e.message[:240] for e in issues[:3])
            if attempts[role] >= repairs:
                if journal:
                    fields = ('turn_id','round_index','history_from_seq','history_to_seq','history_digest','message')
                    record = dict(originals={k:canonical_sha256(asdict(t)) for k,t in originals.items()},
                        attempts=attempts, turns={k:{f:getattr(t,f) for f in fields} for k,t in active.items()})
                    atomic_json_write(journal, dict(record, status='needs_recovery', failed_role=role,
                                                   error=error, validation=detail))
                raise ResearchNeedsRecovery(f'research branch {role} requires recovery: {error}')
            attempts[role] += 1
            old = active[role]
            payload = json.loads(originals[role].message)
            payload['repair'] = dict(attempt=attempts[role], error=error,
                validation=repair_report(artifact_root, old, detail),
                required_count=payload.get('required_count'),
                previous_turn_id=old.turn_id, workspace='/workspace',
                bash_timeout_seconds=bash_timeout_seconds,
                instructions='Repair ONE complete candidates.json with exactly required_count distinct candidates. '
                    'This is a proposal pool, NOT the GP-selected assay batch. Never trim to the assay quota. '
                    'Keep valid designs and count the saved JSON before submission. '
                    'Inspect existing scripts and tool errors. Do not blindly rerun a timed-out command. '
                    'Check that loop exit conditions are achievable and enforce finite attempt limits. '
                    f'Each shell command has a host-enforced maximum of {bash_timeout_seconds} seconds.')
            active[role] = replace(old, turn_id=originals[role].turn_id+f'_repair_{attempts[role]}',
                round_index=old.round_index+1,
                history_from_seq=old.history_to_seq if committed else old.history_from_seq,
                history_digest=canonical_sha256([]) if committed else old.history_digest,
                message=json.dumps(payload))
        if journal:
            fields = ('turn_id','round_index','history_from_seq','history_to_seq','history_digest','message')
            atomic_json_write(journal, dict(originals={k:canonical_sha256(asdict(t)) for k,t in originals.items()},
                attempts=attempts, turns={k:{f:getattr(t,f) for f in fields} for k,t in active.items()},
                status='repair_pending'))


def candidate_validator(branch_root, context, count, accepted, artifact_lookup=None, design_readiness=None):
    """Validate in the same critical section as cross-branch admission."""
    lock = threading.RLock()
    receipt_path = branch_root/'validated-candidates.json'
    if receipt_path.exists():
        accepted.update(json.loads(receipt_path.read_text(encoding='utf-8')))
    blocked = dict.fromkeys(context['excluded'], 'the exclusion list for this detection channel')
    channel = ('compute.score', FAST, AFFINITY)[context['channel']]
    positions = {}
    for item in context['history']:
        if item['evaluation'] == channel:
            number = item['round']
            positions[number] = positions.get(number, 0) + 1
            if item['sequence'] in blocked:
                blocked[item['sequence']] = f'{channel} round {number} entry {positions[number]}'

    def validate(request, *, review=False, allow_partial=False):
        try:
            pending = design_readiness() if design_readiness else []
            if pending:
                return HarnessSubmissionValidation('retry', (HarnessSubmissionError(
                    '/candidates', 'resource_design_pending',
                    f'Design batches are not complete: {", ".join(pending)}.',
                    'Use tool_status with these request IDs and wait for completion. '
                    'Review returned sequences and artifacts before submitting the candidate pool.'),))
            if review and any(error.code.startswith(('system_', 'permission_', 'resource_'))
                              for error in request.validation_errors):
                return HarnessSubmissionValidation('retry', request.validation_errors)
            artifacts = request.submitted_artifacts if review else request.artifacts
            payload = read_candidate_snapshot(request.submission, artifacts, branch_root)
            with lock:
                other = {r['sequence']: f'{role} row {i}' for role, rows in accepted.items()
                         if role != request.profile_id for i, r in enumerate(rows, 1)}
                if (review and allow_partial and isinstance(payload, dict) and set(payload) == {'candidates'}
                        and isinstance(payload['candidates'], list)):
                    valid, issues = inspect_candidates(payload['candidates'], count=count,
                                                       blocked=blocked, accepted_elsewhere=other, artifact_lookup=artifact_lookup)
                    if not valid:
                        raise SubmissionIssues(issues)
                    kept = valid[:count]
                    rows = [row for _, row in kept]
                    indices = [index for index, _ in kept]
                    audit = dict(turn=request.turn_id, profile=request.profile_id,
                                 native_status=request.submission_status, digest=request.submission_digest,
                                 requested=count, submitted=len(payload['candidates']), kept_rows=indices,
                                 dropped_rows=sorted(set(range(1,len(payload['candidates'])+1))-set(indices)),
                                 over_quota_rows=[i for i, _ in valid[count:]], validation=report(issues))
                    atomic_json_write(branch_root/'admissions'/f'{request.turn_id}.json', audit)
                else:
                    rows = validate_candidate_payload(payload, count=count, blocked=blocked,
                                                      accepted_elsewhere=other, artifact_lookup=artifact_lookup)
                    if review:
                        return HarnessSubmissionValidation('retry', request.validation_errors)
                branch = [dict(r, branch=request.profile_id) for r in rows]
                atomic_json_write(receipt_path, {**accepted, request.profile_id: branch})
                accepted[request.profile_id] = branch
            return HarnessSubmissionValidation('accept')
        except SubmissionIssues as exc:
            return HarnessSubmissionValidation('retry', exc.errors)
    return validate


class PiResearcher:
    def __init__(self, args):
        self.args = args
        if getattr(args, 'protein_design_backends', []):
            design_interaction.pin(args, args.out_dir)
        self.settings = resolve(args)
        self.root = args.out_dir/'research-agent'
        self.root.mkdir(parents=True, exist_ok=True)
        self.profile = json.loads(args.agent_profile.read_text(encoding='utf-8'))
        self.compaction, self.compaction_secrets = load_compaction_profile(self.profile, args.agent_profile)
        pin_provider_configuration(self.root, self.profile, self.compaction)
        self.benchmark_context = resolve_benchmark_context(self.profile, backend=args.backend)
        disclosure_path = self.root/'benchmark-context.json'
        disclosure = dict(model=self.profile['model'], context=self.benchmark_context)
        if disclosure_path.exists() and json.loads(disclosure_path.read_text(encoding='utf-8')) != disclosure:
            raise ValueError('benchmark context changed on resume; start a new research session')
        atomic_json_write(disclosure_path, disclosure)
        self.execution = execution_settings(self.profile)
        # Explicit public task description avoids reusing old prompts that exposed
        # evaluator provenance. Credentials/config are never mounted in the guest.
        self.task = self.profile.get('research_task')
        if not isinstance(self.task, dict) or not all(self.task.get(k) for k in ('target', 'description')):
            raise ValueError('research profile requires research_task.target and research_task.description')
        if set(self.task)-{'target', 'description', 'target_sequence', 'construct', 'conditions', 'accession'}:
            raise ValueError('research_task accepts only public target, description, accession, target_sequence, construct and conditions')
        accession = self.task.get('accession')
        if accession is not None and not isinstance(accession, str):
            raise ValueError('research_task.accession must be a public identifier string')
        self.task = dict(self.task, accession=(accession or '').strip() or 'not provided')
        if any(term in json.dumps(self.task).lower() for term in ('mock', 'prodigy', 'simulated assay', '模拟实验', '模拟湿')):
            raise ValueError('research_task must contain public task inputs only, not evaluator provenance')
        # The main profile's tool manifest must be stable across all turns and resumes.
        web_file = self.root/'review-web.json'
        if not web_file.exists():
            atomic_json_write(web_file, {'enabled': bool(os.environ.get('DEEPSEEK_API_KEY', '').strip())})
        self.web_enabled = json.loads(web_file.read_text())['enabled']
        self.budget = CallBudget(self.root/'provider-budget.json', self.profile['max_provider_calls'],
                                self.profile['wall_time_seconds'], active_only=True)

    def assets(self, root):
        # Each pool pins its own assets. A newer branch may coexist with an older
        # main session; never send every existing pool to the oldest asset tree.
        base = SKILLS.parent
        if getattr(getattr(self, 'args', None), 'bo_acquisition_horizon', 'remaining_rounds') == 'one_step':
            base = self.root/'one-step-assets'
            if not base.exists():
                skill = base/'skills/minibinder-research/SKILL.md'
                skill.parent.mkdir(parents=True, exist_ok=True)
                common = (SKILLS/'minibinder-research/SKILL.md').read_text(encoding='utf-8').split('## Computation decisions')[0]
                specific = (SKILLS.parent/'research-one-step.md').read_text(encoding='utf-8')
                skill.write_text(common+specific, encoding='utf-8')
                (base/'research.mjs').write_text((SKILLS.parent/'research.mjs').read_text(encoding='utf-8').replace(
                    'Read the current comparison. Only compute_advice evaluates an extra computation.',
                    'Read the GP-selected batch and posterior predictions. Computation decisions are yours.'), encoding='utf-8')
        prior = self.profile.get('research_resume_assets')
        manifest = root/'manifest.json'
        if not manifest.exists():
            return base
        pinned = json.loads(manifest.read_text(encoding='utf-8'))
        for assets in dict.fromkeys([base, *([Path(prior)] if prior else [])]):
            if (all(x.get('sha256') == file_sha256(assets/'research.mjs') for x in pinned['toolExtensions']
                    if 'get_public_observations' in x.get('toolNames',[]))
                    and all(s.get('sha256') == directory_sha256(assets/'skills/minibinder-research')
                            for p in pinned['profiles'] for s in p['skills'])):
                return assets
        raise ValueError('No research assets match this pool manifest; restore its pinned extension and skill')

    def context(self, context):
        from .evidence import research_contract
        from tasks.minibinder.compute_protocol import protocol, PROTOCOLS, AFFINITY
        if protocol(self.args) == AFFINITY:
            context = dict(context, public_compute=dict(PROTOCOLS[AFFINITY],
                description='Formal C is ESMFold2 + PRODIGY predicted pKd; independent ipSAE measures interface confidence only.'))
        if getattr(self.args, 'protein_design_backends', []):
            context = dict(context, protein_design=design_interaction.contract(self.args))
        return with_benchmark_context(dict(context, experiment=research_contract(self.settings,
            getattr(self.args, 'bo_acquisition_horizon', 'remaining_rounds'))),
            getattr(self, 'benchmark_context', None))

    def profiles(self, root, roles):
        root.mkdir(parents=True, exist_ok=True)
        path = root/'AGENTS.md'
        path.write_text('Read /workspace/.ldm-resources/skills/0/minibinder-research/SKILL.md before designing or deciding.\n'
                        'Only use public evidence in the current message. Preserve hypotheses in research.md.\n'
                        + ('The host validates candidate files and sends the frozen experimental batch; '
                           'only main may replace wet lists when wet_override.allowed is true.\n'
                           if self.settings.wet_override_until_q else
                           'The host validates candidate files and sends the frozen GP-selected experimental batch.\n')
                        + benchmark_instructions(getattr(self, 'benchmark_context', None)), encoding='utf-8')
        return tuple(HarnessProfile(role, Path('/artifacts/AGENTS.md'), (Path('/task_skills/minibinder-research'),),
            file_sha256(path), (directory_sha256(self.assets(root)/'skills/minibinder-research'),)) for role in roles)

    def main_profiles(self, root):
        template = self.profiles(root, ('main_research',))[0]
        profiles = main_research_profile(root, template)
        instructions = root/'main-research.md'
        instructions.write_text(
            'Read /workspace/.ldm-resources/skills/0/minibinder-research/SKILL.md.\n'
            'Maintain shared hypotheses from public experimental evidence.\n'
            'Always finish with submit_research_action, not submit_research.\n'
            'In a research brief turn submit action=research_brief with reason and brief.\n'
            + ('In target_review include the structured review. Follow the submission fields for the chosen action.\n'
               if self.settings.wet_override_until_q else
               'In target_review include the structured review. In later decisions submit only action and reason.\n')
            + 'Plan the pool first. Decide computation only in compute_review, never from a wet comparison.\n'
            + ('Only when wet_override.allowed is true, you may submit override_wet with candidate_ids, '
               'candidate_version, model_version and reason. Otherwise accept or request research.\n'
               if self.settings.wet_override_until_q else
               'Do not replace GP experimental lists; request new research if needed.\n')
            + benchmark_instructions(getattr(self, 'benchmark_context', None)), encoding='utf-8')
        return (replace(profiles[0], agents_sha256=file_sha256(instructions)),)

    def client(self, root, profiles, contract, sources=None, public_context=None):
        from tasks.minibinder.session_adapter import fork_sources
        sources = fork_sources(root, sources)
        p = self.profile
        main = len(profiles) == 1 and profiles[0].profile_id == 'main_research'
        public_context = with_benchmark_context(deepcopy(public_context or {}),
                                               getattr(self, 'benchmark_context', None))
        from tasks.minibinder.compute_protocol import protocol, PROTOCOLS, AFFINITY
        if protocol(self.args) == AFFINITY:
            public_context['public_compute'] = dict(PROTOCOLS[AFFINITY],
                description='Formal C is predicted pKd; score_ipsae is independent interface confidence.')
        if self.settings.wet_override_until_q:
            model_evidence = (public_context.get('recommendation') or {}).get('model_evidence', {})
            table = model_evidence.get('candidate_table')
            if table:
                # Normalize old receipt paths in the live tool response without
                # rewriting frozen decisions or native conversation history.
                model_evidence['candidate_table'] = publish_candidate_table(
                    self.args.out_dir, root, [profile.profile_id for profile in profiles], table)
        atomic_json_write(root/'public-context.json', dict(public_context or {}, task=self.task,
                          web_enabled=main and self.web_enabled and (public_context or {}).get('phase') == 'target_review'))
        extension = self.assets(root)/'research.mjs'
        tools = ('get_public_observations', 'get_gp_recommendation', 'get_research_status')
        design_stack = None
        design_extensions, design_mounts = (), ()
        if getattr(self.args, 'protein_design_backends', []):
            from contextlib import ExitStack
            from tasks.minibinder.protein_tools.agent import DesignTools
            from tasks.minibinder.protein_tools.catalog import TOOLS, schemas
            from tasks.minibinder.core.simulation_bridge import simulation_socket
            from ldm_tts.hub.client import HubClient
            design_stack = ExitStack()
            bridge = DesignTools(HubClient(self.args.hub_url), self.args.campaign_id,
                                 public_context or {}, root, mode=design_interaction.mode(self.args))
            socket = design_stack.enter_context(simulation_socket(bridge))
            design_dir = root/'design-extension'; design_dir.mkdir(exist_ok=True)
            design_extension = SKILLS.parent/'protein-design.mjs'
            (design_dir/'protein-design.mjs').write_bytes(design_extension.read_bytes())
            atomic_json_write(design_dir/'schemas.json', schemas())
            design_interaction.write_extension_config(design_dir, self.args)
            design_extensions = (HarnessToolExtension(Path('/task_design_tools/protein-design.mjs'),
                                  file_sha256(design_extension), TOOLS),)
            design_mounts = ((design_dir, '/task_design_tools', True), (socket.parent, '/design_worker', False))
        budgets = {'read':24, 'write':24, 'bash':16, 'web_search':0, 'web_fetch':0,
                   **{tool:8 for tool in tools}}
        if design_stack is not None:
            # Output attempts are enforced centrally; read/poll calls do not spend generation slots.
            budgets.update({name: max(32, self.args.protein_design_budget*4) for name in TOOLS})
        overrides = p.get('research_tool_budgets', {})
        if (not isinstance(overrides, dict) or set(overrides)-{'read','write','bash'}
                or any(type(value) is not int or value < 1 for value in overrides.values())):
            raise ValueError('research_tool_budgets accepts positive read/write/bash limits only')
        budgets.update(overrides)
        from tasks.minibinder.compute_protocol import protocol, AFFINITY
        structure_env = {}
        if protocol(self.args) == AFFINITY and getattr(self.args, 'hub_url', None):
            from contextlib import ExitStack
            from ldm_tts.hub.client import HubClient, SimulationTools
            from tasks.minibinder.core.simulation_bridge import simulation_socket
            from tasks.minibinder.core.schedule import Schedule
            from .structure_tools import ResearchStructureTools, TOOLS as STRUCTURE_TOOLS
            if design_stack is None:
                design_stack = ExitStack()
            bridge = ResearchStructureTools(SimulationTools(root/'structure-tools.json',
                client=HubClient(self.args.hub_url), session_id=self.args.campaign_id,
                target=self.args.target_construct, schedule=Schedule(tuple(self.settings.rounds))),
                (public_context or {}).get('round'))
            socket = design_stack.enter_context(simulation_socket(bridge))
            structure_extension = SKILLS.parent/'simulation.mjs'
            design_extensions += (HarnessToolExtension(Path('/task_structure_tools/simulation.mjs'),
                                      file_sha256(structure_extension), STRUCTURE_TOOLS),)
            design_mounts += ((structure_extension.parent, '/task_structure_tools', True),
                             (socket.parent, '/structure_worker', False))
            budgets.update({name:32 for name in STRUCTURE_TOOLS})
            structure_env = dict(MINIBINDER_STRUCTURE_TOOLS_ONLY='1', MINIBINDER_SIM_SOCKET='/structure_worker/simulation.sock')
        if main and self.web_enabled:
            budgets.update(web_search=4, web_fetch=8)
        config = PiHarnessConfig(artifact_root=Path('/artifacts'), profiles=profiles,
            campaign_id=self.args.campaign_id, task_id='minibinder', case_id='minibinder-research',
            seed=self.args.seed, submission_contract=contract, base_url=p['base_url'], model=p['model'],
            guest_runtime=PiGuestRuntime(**p['guest_runtime']), thinking=p.get('thinking', 'off'),
            context7_enabled=False, force_first_tool_call=False, compaction=self.compaction,
            tool_extensions=(HarnessToolExtension(Path('/task_tools/research.mjs'), file_sha256(extension), tools),) + design_extensions,
            limits=HarnessLimits(wall_time_seconds=p['turn_seconds'], tool_call_budgets=budgets,
                                 bash_timeout_seconds=self.execution['bash_timeout_seconds']),
            wire_api=p.get('wire_api', 'responses'), provider_auth=p.get('provider_auth', 'bearer'),
            provider_request_body={('max_tokens' if p.get('wire_api') == 'chat_completions' else 'max_output_tokens'):p['max_output_tokens'], **p.get('provider_request_body', {})}, fork_sources=sources or {})
        # Only the controlled Pi tools can browse, during the main target review.
        migration_env = dict(structure_env)
        if p.get('prior_sidecar_implementation_sha256'):
            migration_env.update(LDM_PI_PRIOR_IMPLEMENTATION_SHA256=p['prior_sidecar_implementation_sha256'],
                                 LDM_PI_ADD_BASH_TIMEOUT_ON_RESUME='1')
        command = pi_sidecar_command(root, p['sidecar_image'], cache_root=Path(p['cache_root']), environment=migration_env,
                                     **provider_network_options(p),
                                     mounts=((self.assets(root)/'skills', '/task_skills', True),
                                             (extension, '/task_tools/research.mjs', True)) + design_mounts)
        client = HarnessClient(command, api_key=credential(p), config=config, named_secrets=self.compaction_secrets,
                               response_timeout_seconds=p['turn_seconds']+60)
        if design_stack is not None:
            from tasks.minibinder.protein_tools.agent import AttachedTools
            client = AttachedTools(client, design_stack)
        if main:
            return MainSessionClient(client, self.root/'main-cursor.json', (public_context or {}).get('history', []), research_protocol=True)
        return client

    def authorize(self, request):
        if (self.args.out_dir/'hub-stop.json').exists():
            from ldm_tts.hub.client import SessionStopped
            raise SessionStopped('Hub requested stop')
        return self.budget.authorize(request)

    def check_research_budget(self):
        if self.budget.expired or len(self.budget.state['calls']) >= self.budget.maximum:
            raise ResearchNeedsRecovery('Research time/provider budget exhausted; saved branches and submissions retained')

    def decide(self, context):
        context = self.context(context)
        self.budget.start_research()
        try:
            self.check_research_budget()
            root = self.root/'tree/main'
            profiles = self.main_profiles(root)
            phase = context['phase']
            context['allowed_actions'] = list(allowed_actions(phase, context.get('recommendation'), context.get('wet_override')))
            if phase == 'target_review':
                # Pi Search can forward the current turn as search context. Keep
                # sequences, construct details and internal IDs out of that turn.
                message = dict(phase=phase, target=self.task['target'], accession=self.task['accession'],
                    allowed_actions=context['allowed_actions'], web_enabled=self.web_enabled,
                    instructions='Read the skill and get_research_status for full task details. Review public '
                        'literature and databases if enabled. Cite sources separately for facts and data. '
                        'Submit action submit_target_review, reason and review via submit_research_action.')
            else:
                message = dict(context, task=self.task, instructions='Read the research skill and host counts. '
                    'Plan hypotheses over the proposal pool. Only compute_review compares computing vs skipping. '
                    'A wet comparison concerns two wet lists only. Finish with submit_research_action. '
                    'Explain your choice and any departure from the advisory.')
                if getattr(self.args, 'bo_acquisition_horizon', 'remaining_rounds') == 'one_step':
                    message['instructions'] = ('Read the research skill and host counts. Plan hypotheses over the pool. '
                        'In compute_review independently decide execute_compute or skip_compute using public evidence, '
                        'posterior predictions, uncertainty and waiting cost. There is no host execution recommendation. '
                        'Inspect wet_override before replacing any wet list. Finish with submit_research_action and explain your choice.')
            message = with_benchmark_context(message, getattr(self, 'benchmark_context', None))
            turn = HarnessTurn('main_research', f'decision_{context["decision_id"]}', context['epoch'],
                0, len(context['history']), canonical_sha256(context['history']), json.dumps(message))
            limits = dict(remaining=context.get('remaining_compute_capacity'), batch=self.settings.compute_batch,
                          advice=context.get('recommendation'), web_enabled=self.web_enabled,
                          wet_override=context.get('wet_override'))
            def validate(request):
                return action_validation(request.submission, phase, **limits)
            with self.client(root, profiles, action_contract(context['phase'],
                    override_enabled=bool(self.settings.wet_override_until_q)), public_context=context) as client:
                result, = client.run_turn((turn,), submission_validator=validate,
                    provider_authorizer=self.authorize, recovery_timeout_seconds=2*self.profile['turn_seconds'])
            if result.submission_status != 'accepted':
                raise SubmissionIssues(result.validation_errors)
            return validate_action(dict(result.submission), phase, **limits)
        except (HarnessError, TimeoutError):
            self.check_research_budget()
            raise
        finally:
            self.budget.finish_research()

    def expand(self, context):
        self.budget.start_research()
        try:
            self.check_research_budget()
            return self._expand(context)
        except (HarnessError, TimeoutError):
            self.check_research_budget()
            raise
        finally:
            self.budget.finish_research()

    def _expand(self, context):
        context = self.context(context)
        root = self.root/'tree'
        profiles = self.profiles(root, ROLES)
        def main_client():
            main_root = root/'main'
            return self.client(main_root, self.main_profiles(main_root), action_contract('plan',
                override_enabled=bool(self.settings.wet_override_until_q)), public_context=context)
        coordinator = ResearchCoordinator(root, load_research_strategy(DEFAULT_RESEARCH_STRATEGY),
                                         profiles, main_client, provider_authorizer=self.authorize)
        prepared = coordinator.prepare(context['expansion_index'], context['history'], (),
            message={**context, 'task':self.task, 'history_access':'get_public_observations'})
        branch_root = prepared['root']
        profiles = self.profiles(branch_root, ROLES)
        contract = HarnessSubmissionContract('research_candidates', 'submit_candidates', {
            'type':'object', 'additionalProperties':False, 'required':['artifact_path'],
            'properties':{'artifact_path':{'type':'string','enum':['candidates.json']}}},
            artifact_rules=(HarnessArtifactRule('/artifact_path', ('.json',), 2**20),),
            max_validation_attempts=SUBMISSIONS_PER_TURN)
        count = self.settings.branch_candidates
        accepted = {}
        artifact_lookup = None
        design_readiness = None
        if getattr(self.args,'protein_design_backends',[]):
            from tasks.minibinder.protein_tools.agent import DesignTools
            from ldm_tts.hub.client import HubClient
            bridge = DesignTools(HubClient(self.args.hub_url),self.args.campaign_id,context,branch_root,
                                 mode=design_interaction.mode(self.args))
            artifact_lookup = lambda identity: bridge.dispatch('get_artifact',{'artifact_id':identity})
            design_readiness = bridge.pending_requests
        validate = candidate_validator(branch_root, context, count, accepted, artifact_lookup, design_readiness)
        turns = []
        for role in ROLES:
            source = prepared['sources'][role]
            guidance = dict(prepared['branch_instructions'][role])
            guidance['shared_evidence'] = dict(guidance['shared_evidence'], tool='get_public_observations')
            payload = {**context, 'task':self.task, 'role':role, 'required_count':count,
                'guidance':guidance,
                'candidate_fields':['sequence','parent_sequence','hypothesis_id','modification','evidence','artifact_refs'],
                'instructions':f'THIS BRANCH MUST PROPOSE {count} CANDIDATES; total pool {self.settings.pool_size}. GP selects the assay list later. Counts in inherited notes and research_request cannot override required_count. Read the research skill. Write {{"candidates": [...]}} to candidates.json; '
                    'each candidate has all candidate_fields, parent_sequence can be null. '
                    'For a large file use compact generation scripts or multiple writes, not a truncated giant tool call. '
                    'Before submission parse the saved file, verify exactly required_count distinct legal sequences '
                    'and all required metadata. Repair missing entries before submitting. '
                    'Use existing artifact references or an empty list. Submit with submit_candidates. '
                    + ('Use enabled protein design tools within the allocated design budget. '
                     'Do not submit formal C or laboratory evaluations from a proposal branch.'
                     if getattr(self.args, 'protein_design_backends', []) else
                     'No evaluation requests are permitted from a proposal branch.')}
            turns.append(HarnessTurn(role, f'{role}_expansion_{context["expansion_index"]}', context['expansion_index'],
                source.history_cursor, len(context['history']), canonical_sha256(context['history'][source.history_cursor:]),
                json.dumps(payload)))
        # Replaying existing native turns requires their exact input; repairs get fresh instructions.
        for i, turn in enumerate(turns):
            source = branch_root/'sessions'/turn.profile_id/'turns'/turn.turn_id/'input.json'
            if source.exists():
                old = json.loads(source.read_text(encoding='utf-8'))
                old_payload = json.loads(old['message'])
                if old_payload.get('required_count') != count or old_payload.get('history') != context['history']:
                    raise ValueError('existing branch quota/history changed')
                turns[i] = replace(turn, message=old['message'])
        with self.client(branch_root, profiles, contract, prepared['sources'], public_context=dict(context, required_count=count)) as client:
            results = run_candidate_turns(client, turns, validator=validate,
                review_rejection=lambda result, exhausted: validate(result, review=True, allow_partial=exhausted),
                authorizer=self.authorize, recovery_timeout=2*self.profile['turn_seconds'], artifact_root=branch_root,
                repairs=self.execution['branch_repairs'], bash_timeout_seconds=self.execution['bash_timeout_seconds'])
        if set(accepted) != set(ROLES):
            raise ValueError('research branches incomplete; resume to repair, no random replacement pool')
        items = [r for role in ROLES for r in accepted[role]]
        coordinator.commit(prepared, {r.profile_id:asdict(r) for r in results},
            {role:tuple(r['sequence'] for r in accepted[role]) for role in ROLES}, proposals=items)
        return items
