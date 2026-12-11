"""Persistent main researcher and snapshot-forked proposal branches.

Only this adapter knows Pi. Neither it nor its guests have an evaluation client.
"""
import json
import threading
from dataclasses import asdict, replace
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import (HarnessClient, HarnessProfile, HarnessTurn, HarnessLimits,
    HarnessSubmissionContract, HarnessSubmissionValidation, HarnessSubmissionError,
    HarnessArtifactRule, HarnessToolExtension, canonical_sha256, directory_sha256, file_sha256)
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.pi_guest import PiGuestRuntime
from ldm_tts.harness.container import pi_sidecar_command
from ldm_tts.harness.research_runtime import (ResearchCoordinator, main_research_profile,
    research_contract, read_candidate_file)
from ldm_tts.harness.research_strategy import load_research_strategy, DEFAULT_RESEARCH_STRATEGY
from ldm_tts.hub.profiles import credential
from tasks.minibinder.core.real_agent import CallBudget
from .expander import ROLES, validate_candidates

SKILLS = Path(__file__).resolve().parents[1]/'resources/harness/skills'
ACTIONS = {
    'plan': ('consider_compute', 'research_wet'),
    'compute_review': ('execute_compute', 'research_compute', 'research_wet'),
    'wet_review': ('accept_wet', 'research_wet'),
}


class MainSessionClient:
    """One monotonic cursor chain for decision turns AND coordinator brief turns.

    ResearchCoordinator numbers expansion snapshots, whereas runtime numbers
    actions. Neither counter is a persistent Pi session cursor on its own.
    """
    def __init__(self, client, path, history):
        self.client, self.path, self.history = client, path, history
        self.config = client.config

    def __enter__(self):
        self.client.__enter__()
        return self

    def __exit__(self, *args):
        return self.client.__exit__(*args)

    def run_turn(self, turns, **kwargs):
        if len(turns) != 1 or turns[0].profile_id != 'main_research':
            raise ValueError('main session adapter expects one coordinator turn')
        turn = turns[0]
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
            raise ValueError('main turn changed on replay')
        turn = replace(turn, **{k:v for k,v in saved.items() if k != 'input_digest'})
        results = self.client.run_turn((turn,), **kwargs)
        if results[0].submission_status == 'accepted' and saved['history_to_seq'] >= state['cursor']:
            state.update(cursor=saved['history_to_seq'], prefix_digest=canonical_sha256(self.history))
            atomic_json_write(self.path, state)
        return results


def action_contract(phase):
    return HarnessSubmissionContract('research_action', 'submit_research_action', {
        'type': 'object', 'additionalProperties': False, 'required': ['action', 'reason'],
        'properties': {'action': {'type': 'string', 'enum': list(ACTIONS[phase])},
                       'reason': {'type': 'string', 'minLength': 1, 'maxLength': 4096}}},
        max_validation_attempts=3)


def validate_action(value, phase):
    if (not isinstance(value, dict) or set(value) != {'action', 'reason'}
        or value['action'] not in ACTIONS[phase] or not isinstance(value['reason'], str)
        or not value['reason'].strip()):
        raise ValueError('choose an allowed action with a nonempty reason; do not submit replacement sequences')
    return value


class PiResearcher:
    def __init__(self, args):
        self.args = args
        self.root = args.out_dir/'research-agent'
        self.root.mkdir(parents=True, exist_ok=True)
        self.profile = json.loads(args.agent_profile.read_text(encoding='utf-8'))
        # Explicit public task description avoids reusing old prompts that exposed
        # evaluator provenance. Credentials/config are never mounted in the guest.
        self.task = self.profile.get('research_task')
        if not isinstance(self.task, dict) or not all(self.task.get(k) for k in ('target', 'description')):
            raise ValueError('research profile requires research_task.target and research_task.description')
        if set(self.task)-{'target', 'description', 'target_sequence', 'construct', 'conditions'}:
            raise ValueError('research_task accepts only public target, description, target_sequence, construct and conditions')
        if any(term in json.dumps(self.task).lower() for term in ('mock', 'prodigy', 'simulated assay', '模拟实验', '模拟湿')):
            raise ValueError('research_task must contain public task inputs only, not evaluator provenance')
        self.budget = CallBudget(self.root/'provider-budget.json', self.profile['max_provider_calls'],
                                self.profile['wall_time_seconds'], active_only=True)

    def profiles(self, root, roles):
        root.mkdir(parents=True, exist_ok=True)
        path = root/'AGENTS.md'
        path.write_text('Read /workspace/.ldm-resources/skills/0/minibinder-research/SKILL.md before designing or deciding.\n'
                        'Only use public evidence in the current message. Preserve hypotheses in research.md.\n'
                        'The host validates candidate files and sends the frozen GP-selected experimental batch.\n', encoding='utf-8')
        return tuple(HarnessProfile(role, Path('/artifacts/AGENTS.md'), (Path('/task_skills/minibinder-research'),),
            file_sha256(path), (directory_sha256(SKILLS/'minibinder-research'),)) for role in roles)

    def client(self, root, profiles, contract, sources=None, public_context=None):
        p = self.profile
        atomic_json_write(root/'public-context.json', public_context or {})
        extension = SKILLS.parent/'research.mjs'
        tools = ('get_public_observations', 'get_gp_recommendation', 'get_research_status')
        config = PiHarnessConfig(artifact_root=Path('/artifacts'), profiles=profiles,
            campaign_id=self.args.campaign_id, task_id='minibinder', case_id='minibinder-research',
            seed=self.args.seed, submission_contract=contract, base_url=p['base_url'], model=p['model'],
            guest_runtime=PiGuestRuntime(**p['guest_runtime']), thinking=p.get('thinking', 'off'),
            context7_enabled=False, force_first_tool_call=False,
            tool_extensions=(HarnessToolExtension(Path('/task_tools/research.mjs'), file_sha256(extension), tools),),
            limits=HarnessLimits(wall_time_seconds=p['turn_seconds'],
                tool_call_budgets={'read':24, 'write':24, 'bash':16, 'web_search':0, 'web_fetch':0,
                                  **{tool:8 for tool in tools}}),
            provider_request_body={'max_output_tokens':p['max_output_tokens']}, fork_sources=sources or {})
        # No host project/run/oracle mount, evaluation socket, Hub token or network
        # tool extension. Guests can only submit proposals/actions to the host.
        command = pi_sidecar_command(root, p['sidecar_image'], cache_root=Path(p['cache_root']),
                                     mounts=((SKILLS, '/task_skills', True),
                                             (extension, '/task_tools/research.mjs', True)))
        client = HarnessClient(command, api_key=credential(p), config=config,
                               response_timeout_seconds=p['turn_seconds']+60)
        if len(profiles) == 1 and profiles[0].profile_id == 'main_research':
            return MainSessionClient(client, self.root/'main-cursor.json', (public_context or {}).get('history', []))
        return client

    def authorize(self, request):
        if (self.args.out_dir/'hub-stop.json').exists():
            from ldm_tts.hub.client import SessionStopped
            raise SessionStopped('Hub requested stop')
        return self.budget.authorize(request)

    def decide(self, context):
        self.budget.start_research()
        try:
            root = self.root/'tree/main'
            template = self.profiles(root, ('main_research',))[0]
            profiles = main_research_profile(root, template)
            # Coordinator briefs and runtime decisions have different terminal
            # tools even though they share one persistent main session.
            instructions = root/'main-research.md'
            instructions.write_text(
                'Read /workspace/.ldm-resources/skills/0/minibinder-research/SKILL.md.\n'
                'Maintain the shared research hypotheses from public experimental evidence.\n'
                'This is a decision turn: finish with submit_research_action, not submit_research.\n'
                'Choose only an action allowed in the current phase and explain it.\n'
                'Do not replace the GP experimental shortlist; request new research if needed.\n', encoding='utf-8')
            profiles = (replace(profiles[0], agents_sha256=file_sha256(instructions)),)
            turn = HarnessTurn('main_research', f'decision_{context["decision_id"]}', context['epoch'],
                0, len(context['history']), canonical_sha256(context['history']),
                json.dumps({**context, 'task':self.task,
                    'instructions':'Read the research skill. Review public evidence and GP advice; '
                        'finish with submit_research_action. Explain your choice, including any departure from the advisory.'}))
            def validate(request):
                try:
                    validate_action(request.submission, context['phase'])
                    return HarnessSubmissionValidation('accept')
                except ValueError as exc:
                    return HarnessSubmissionValidation('retry', (HarnessSubmissionError('/', 'invalid_action', str(exc)),))
            with self.client(root, profiles, action_contract(context['phase']), public_context=context) as client:
                result, = client.run_turn((turn,), submission_validator=validate,
                    provider_authorizer=self.authorize, recovery_timeout_seconds=2*self.profile['turn_seconds'])
            if result.submission_status != 'accepted':
                raise ValueError('main researcher did not submit an accepted decision')
            return validate_action(dict(result.submission), context['phase'])
        finally:
            self.budget.finish_research()

    def expand(self, context):
        self.budget.start_research()
        try:
            return self._expand(context)
        finally:
            self.budget.finish_research()

    def _expand(self, context):
        root = self.root/'tree'
        profiles = self.profiles(root, ROLES)
        def main_client():
            main_root = root/'main'
            templates = self.profiles(main_root, ('main_research',))
            return self.client(main_root, main_research_profile(main_root, templates[0]), research_contract(), public_context=context)
        coordinator = ResearchCoordinator(root, load_research_strategy(DEFAULT_RESEARCH_STRATEGY),
                                         profiles, main_client, provider_authorizer=self.authorize)
        prepared = coordinator.prepare(context['expansion_index'], context['history'], (),
            message={**context, 'task':self.task, 'history_access':'get_public_observations'})
        branch_root = prepared['root']
        profiles = self.profiles(branch_root, ROLES)
        contract = HarnessSubmissionContract('research_candidates', 'submit_candidates', {
            'type':'object', 'additionalProperties':False, 'required':['artifact_path'],
            'properties':{'artifact_path':{'type':'string','enum':['candidates.json']}}},
            artifact_rules=(HarnessArtifactRule('/artifact_path', ('.json',), 2**20),), max_validation_attempts=4)
        count = self.args.research_candidates_per_branch
        accepted, lock = {}, threading.RLock()
        # Persist accepted branch records so cross-branch collision checks survive
        # interruption. Re-validation of the same role excludes its own old records.
        receipt_path = branch_root/'validated-candidates.json'
        if receipt_path.exists():
            accepted.update(json.loads(receipt_path.read_text(encoding='utf-8')))
        def validate(request):
            try:
                items = read_candidate_file(request.submission, request.artifacts, branch_root, count)
                with lock:
                    blocked = set(context['excluded']) | {r['sequence'] for role, rows in accepted.items()
                                                          if role != request.profile_id for r in rows}
                    rows = validate_candidates(items, count=count, blocked=blocked)
                    accepted[request.profile_id] = [dict(r, branch=request.profile_id) for r in rows]
                    atomic_json_write(receipt_path, accepted)
                return HarnessSubmissionValidation('accept')
            except ValueError as exc:
                return HarnessSubmissionValidation('retry', (HarnessSubmissionError('/artifact_path', 'invalid_candidates', str(exc)),))
        turns = []
        for role in ROLES:
            source = prepared['sources'][role]
            guidance = dict(prepared['branch_instructions'][role])
            guidance['shared_evidence'] = dict(guidance['shared_evidence'], tool='get_public_observations')
            payload = {**context, 'task':self.task, 'role':role, 'required_count':count,
                'guidance':guidance,
                'candidate_fields':['sequence','parent_sequence','hypothesis_id','modification','evidence','artifact_refs'],
                'instructions':'Read the research skill. Write {"candidates": [...]} to candidates.json; '
                    'each candidate has all candidate_fields, parent_sequence can be null. '
                    'Use existing artifact references or an empty list. Submit with submit_candidates. '
                    'No evaluation requests are permitted from a proposal branch.'}
            turns.append(HarnessTurn(role, f'{role}_expansion_{context["expansion_index"]}', context['expansion_index'],
                source.history_cursor, len(context['history']), canonical_sha256(context['history'][source.history_cursor:]),
                json.dumps(payload)))
        with self.client(branch_root, profiles, contract, prepared['sources'], public_context=context) as client:
            results = client.run_turn(tuple(turns), submission_validator=validate,
                provider_authorizer=self.authorize, recovery_timeout_seconds=2*self.profile['turn_seconds'])
        if any(r.submission_status != 'accepted' for r in results) or set(accepted) != set(ROLES):
            raise ValueError('research branches incomplete; resume to repair, no random replacement pool')
        items = [r for role in ROLES for r in accepted[role]]
        coordinator.commit(prepared, {r.profile_id:asdict(r) for r in results},
            {role:tuple(r['sequence'] for r in accepted[role]) for role in ROLES}, proposals=items)
        return items
