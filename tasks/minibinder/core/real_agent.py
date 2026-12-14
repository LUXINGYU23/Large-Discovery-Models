"""Real Pi researchers propose sequences; the assay controller owns dispatch and history."""
import json
import math
import os
import threading
import time
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path

from ldm_tts.async_runtime.wire import digest
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import (HarnessClient, HarnessProfile, HarnessSubmissionContract,
    HarnessSubmissionValidation, HarnessSubmissionError, HarnessTurn, HarnessLimits,
    HarnessToolExtension, canonical_sha256, file_sha256)
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.pi_guest import PiGuestRuntime
from ldm_tts.harness.container import pi_sidecar_command
from ldm_tts.harness.research_runtime import ResearchCoordinator, main_research_profile, research_contract
from ldm_tts.harness.research_strategy import load_research_strategy, DEFAULT_RESEARCH_STRATEGY
from ldm_tts.harness.validation import field_errors, kind
from ldm_tts.hub.profiles import credential
from ldm_tts.hub.client import SessionStopped
from .compute_search import ComputeSearch
from .protocol import make_candidate


def validate_shortlist(request, catalog, count, *, previously_assayed=None, max_attempts):
    errors = field_errors(request.submission, {'candidate_ids'})
    if 'candidate_ids' not in request.submission:
        return HarnessSubmissionValidation('retry', tuple(errors))
    chosen = request.submission['candidate_ids']
    if not isinstance(chosen, list):
        errors.append(HarnessSubmissionError('/candidate_ids', 'array_required',
            f'candidate_ids is {kind(chosen)}, expected an array.', f'Submit {count} IDs.'))
        return HarnessSubmissionValidation('retry', tuple(errors))
    if len(chosen) != count:
        errors.append(HarnessSubmissionError('/candidate_ids', 'candidate_count',
            f'Expected {count} IDs, received {len(chosen)}.', f'Submit exactly {count} IDs.'))

    seen = dict.fromkeys(previously_assayed or (), 'a previous measurement')
    collisions = []
    for index, cid in enumerate(chosen):
        path = f'/candidate_ids/{index}'
        if not isinstance(cid, str):
            errors.append(HarnessSubmissionError(path, 'candidate_id_type',
                f'Entry {index+1} is {kind(cid)}, expected a string.', 'Supply the registered ID.'))
        elif cid not in catalog:
            errors.append(HarnessSubmissionError(path, 'unknown_candidate_id',
                f'Entry {index+1} ID {cid!r} is not registered in this round.', 'Check the active catalog.'))
        else:
            sequence = catalog[cid]['sequence']
            if sequence in seen:
                collisions.append((cid, HarnessSubmissionError(path, 'repeated_sequences',
                    f'Entry {index+1} ID {cid!r} duplicates {seen[sequence]}.', 'Check the repeated entry.')))
            seen.setdefault(sequence, f'entry {index+1}')
    if collisions and not errors and previously_assayed is not None and request.attempt_index >= max_attempts:
        return HarnessSubmissionValidation('accept', receipt='Accepted as repeat assays: ' +
                                           ', '.join(cid for cid, _ in collisions))
    errors.extend(error for _, error in collisions)
    if errors:
        return HarnessSubmissionValidation('retry', tuple(errors))
    return HarnessSubmissionValidation('accept')


class CallBudget:
    """Durable authorization before each provider call, including retries and recovery."""
    def __init__(self,path,maximum,seconds,*,rounds=1,per_turn=None,active_only=False):
        self.path,self.maximum,self.seconds=path,maximum,seconds
        self.rounds,self.per_turn=rounds,per_turn
        self.active_only=active_only
        self.lock=threading.RLock()
        self.state=json.loads(path.read_text()) if path.exists() else {'started_at':time.time(),'calls':{}}
        atomic_json_write(path,self.state)

    def authorize(self,request):
        with self.lock:
            key=f'{request.profile_id}:{request.turn_id}:{request.provider_request_id}'
            if key in self.state['calls']:
                return self.state['calls'][key]==request.request_digest
            if len(self.state['calls'])>=self.maximum or self.expired:
                return False
            same_turn=sum(k.startswith(f'{request.profile_id}:{request.turn_id}:') for k in self.state['calls'])
            if self.per_turn is not None and same_turn>=self.per_turn:
                return False
            suffix=request.turn_id.rsplit('_round_',1)[-1]
            in_round=sum(k.split(':')[1].endswith('_round_'+suffix) for k in self.state['calls'])
            if '_round_' in request.turn_id and in_round>=self.maximum//self.rounds:
                return False
            self.state['calls'][key]=request.request_digest
            atomic_json_write(self.path,self.state)
            return True

    @property
    def expired(self):
        if self.active_only:
            since = self.state.get("active_since")
            return since is not None and self.state.get("active_seconds", 0) + time.time() - since >= self.seconds
        return time.time()-self.state['started_at']>=self.seconds

    def start_research(self):
        if self.active_only:
            with self.lock:
                self.state.setdefault("active_since", time.time())
                atomic_json_write(self.path, self.state)

    def finish_research(self):
        if self.active_only:
            with self.lock:
                since = self.state.pop("active_since", None)
                if since is not None:
                    self.state["active_seconds"] = self.state.get("active_seconds", 0) + time.time() - since
                    atomic_json_write(self.path, self.state)


class RealAgentPanel:
    name='minibinder_real_research_agent'
    version='1'

    def __init__(self,args,tools,directory,selector):
        from .simulation_bridge import simulation_socket
        self.args,self.tools,self.directory,self.selector=args,tools,directory,selector
        self.profile=json.loads(args.agent_profile.read_text())
        from tasks.minibinder.bo.settings import hit_objective, DEFAULT_HIT_KD_NM
        self.hit_objective=hit_objective(getattr(args,'bo_hit_kd_nm',DEFAULT_HIT_KD_NM))
        objective_path=directory/'hit-objective.json'
        if objective_path.exists() and json.loads(objective_path.read_text()) != self.hit_objective:
            raise ValueError('purified hit objective changed on resume; use a new session')
        atomic_json_write(objective_path,self.hit_objective)
        self.optional_public_compute = self.profile.get("optional_public_compute", False)
        self.allow_assay_repeats = self.optional_public_compute and args.llm_agent == 'pure'
        plan = getattr(args, "search_plan", None)
        self.compute_search = (ComputeSearch(directory / "compute-search.json", plan, tools,
                                            require_score=getattr(args, "require_scored_search", False))
                               if plan else None)
        self.compute_checkpoint = None
        self.root=directory/'research'
        self.root.mkdir(parents=True,exist_ok=True)
        self.budget=CallBudget(directory/'llm-budget.json',self.profile['max_provider_calls'],self.profile['wall_time_seconds'],
                              rounds=len(tools.schedule.rounds),per_turn=self.profile.get('max_calls_per_turn'),
                              active_only=bool(getattr(args, "compute_screen_budget", None)))
        self.history=None
        self.active=[]
        self.lock=threading.RLock()
        self.clients_lock=threading.RLock()
        self.done=threading.Event()
        self.busy=False
        self.number=0
        self.stack=ExitStack()
        self.socket=self.stack.enter_context(simulation_socket(self))
        self.thread=threading.Thread(target=self.watch,daemon=True)
        self.thread.start()

    def close(self):
        self.done.set()
        with self.clients_lock:
            clients=list(self.active)
        for client in clients:
            client.close()
        self.thread.join(3)
        self.stack.close()

    def check(self):
        if (self.directory/'hub-stop.json').exists() or self.done.is_set():
            raise SessionStopped('Hub requested this session to stop')
        if self.budget.expired:
            raise TimeoutError('real Agent runtime budget exhausted')

    def watch(self):
        while not self.done.wait(2):
            if (self.directory/'hub-stop.json').exists() or self.budget.expired:
                with self.clients_lock:
                    clients=list(self.active)
                for client in clients:
                    client.close()
                return
            if self.busy:
                atomic_json_write(self.directory/'hub-status.json',{'state':'researching','round':self.number,
                    'updated_at':time.time(),'pid':os.getpid(),'llm_calls':len(self.budget.state['calls'])})

    def dispatch(self,name,arguments):
        with self.lock:
            self.check()
            from tasks.minibinder.protein_tools.catalog import TOOLS as DESIGN_TOOLS
            if name in DESIGN_TOOLS:
                if not getattr(self.args, 'protein_design_backends', []):
                    raise ValueError('Protein design tools are not enabled for this session')
                from tasks.minibinder.protein_tools.agent import DesignTools
                from ldm_tts.hub.client import HubClient
                bridge = DesignTools(HubClient(self.args.hub_url), self.args.campaign_id,
                                     dict(round=self.number, phase='research'), self.root)
                result = bridge.dispatch(name, arguments)
                with (self.directory/'agent-tools.jsonl').open('a',encoding='utf-8') as f:
                    f.write(json.dumps(dict(round=self.number,tool=name,arguments=arguments,result=result))+'\n')
                return result
            if self.compute_search or self.optional_public_compute:
                if name not in {'register_candidates', 'simulate_binding', 'simulation_status'}:
                    raise ValueError('only public ipSAE scoring is available in this benchmark')
                if self.compute_search and name == 'simulate_binding':
                    self.compute_search.authorize(self.number, arguments['candidate_ids'], through=self.compute_checkpoint)
            if name=='register_candidates':
                rows=arguments['candidates']
                if any(r.get('round')!=self.number for r in rows):
                    raise ValueError('register candidates only for the active research round')
                previous = set() if self.allow_assay_repeats else {
                    r['sequence'] for r in self.tools.state['candidates'].values() if r['round'] != self.number
                }
                for row in rows:
                    candidate=make_candidate(row['candidate_id'],row['sequence'],self.tools.target,self.number,
                                             assay=self.tools.schedule.assay(self.number))
                    if candidate.payload['sequence'] in previous:
                        raise ValueError('sequence already belongs to an earlier round')
                if len(self.tools.catalog(self.number))+len(rows)>self.profile.get('max_candidates_per_round',1000):
                    raise ValueError('candidate registration budget exceeded')
            if name not in {'register_candidates','simulate_binding','simulation_status','predict_complex','predict_affinity'}:
                raise ValueError('tool not available to research Agent')
            result=self.tools.dispatch(name,arguments)
            # Brief coalescing avoids spending another LLM call just to poll a fast evaluation.
            # Longer computations retain the same asynchronous jobs and status tool.
            if name in {'simulate_binding','predict_complex','predict_affinity'}:
                deadline=time.monotonic()+2
                while any(r['status']=='pending' for r in result['jobs']) and time.monotonic()<deadline:
                    time.sleep(.1)
                    pending = [r['job_id'] for r in result['jobs'] if r['status']=='pending']
                    updates = {r['job_id']: r for r in self.tools.status(pending)['jobs']}
                    result['jobs'] = [updates.get(r['job_id'],r) for r in result['jobs']]
            if self.compute_search:
                result['compute_search_progress'] = self.compute_search.progress(self.number)
                result['compute_search_progress']['checkpoint_target'] = self.compute_checkpoint
            with (self.directory/'agent-tools.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'round':self.number,'tool':name,'arguments':arguments,'result':result})+'\n')
            return result

    def make_profiles(self,root,ids):
        root.mkdir(parents=True,exist_ok=True)
        tools = ('Use the prescribed compute batches and wait '
                 'for each batch before proposing the next one. ' if self.compute_search else
                 'Use predict_complex to request a structure and predict_affinity to inspect its predicted affinity. '
                 'Batch all candidates in one registration and one scoring call. Avoid repeated optimization within a turn. ')
        if self.optional_public_compute:
            tools = ('Calling simulate_binding for public ipSAE is optional. '
                     'Choose whether, when and for how many candidates to request it. '
                     'You may submit candidates that have no public score. ')
        if getattr(self.args, 'protein_design_backends', []):
            tools += ('Use list_design_tools to discover enabled generators and sequence designers. '
                      'design_binder/design_sequence return request IDs; inspect tool_status and get_artifact. '
                      'A backbone without a sequence must undergo sequence design before registration. '
                      'Use stable request_id labels prefixed with your role; reuse on transport retries. ')
        instructions=('Design valid 40-100 amino-acid single-chain minibinders. Follow the task context. '
            'Register candidate sequences before computational scoring or experimental submission. '
            'Structure and sequence generators may be called before candidate registration. '
            + tools +
            'Use simulation_status for pending scoring jobs, and tool_status for design requests. '
            'Computational scores are auxiliary evidence, never real assays. Do not infer unobserved truth. '
            'Finish by calling submit_designs with candidate_ids. Respect required candidate count and round. '
            'The task instructions are already provided; do not reread them from files. '
            'Preserve distinct hypotheses and use the returned experimental feedback. '+self.profile['task_description'])
        (root/'agent.md').write_text(instructions,encoding='utf-8')
        return tuple(HarnessProfile(i,Path('/artifacts/agent.md'),agents_sha256=file_sha256(root/'agent.md')) for i in ids)

    def client(self,root,profiles,contract,sources=None):
        p=self.profile
        extension=Path(__file__).parents[1]/'resources/harness/simulation.mjs'
        tool_names=('register_candidates','simulate_binding','simulation_status','predict_complex','predict_affinity')
        budgets={'web_search':0,'web_fetch':0,'read':8,'write':8,'bash':8,
                 'register_candidates':8,'simulate_binding':8,'simulation_status':16,
                 'predict_complex':8,'predict_affinity':8}
        budgets.update(p.get('tool_budgets',{}))
        if self.compute_search or self.optional_public_compute:
            tool_names = tool_names[:3]
            budgets.pop('predict_complex', None)
            budgets.pop('predict_affinity', None)
        if self.compute_search:
            batches = max(phase['batches'] for phase in self.compute_search.plan)
            budgets.update(register_candidates=batches + 8, simulate_binding=batches + 8,
                           simulation_status=2 * batches + 8)
        design_extensions, design_mounts = (), ()
        if getattr(self.args, 'protein_design_backends', []):
            from tasks.minibinder.protein_tools.catalog import TOOLS, schemas
            design_dir=root/'design-extension'; design_dir.mkdir(exist_ok=True)
            design_extension=extension.with_name('protein-design.mjs')
            (design_dir/'protein-design.mjs').write_bytes(design_extension.read_bytes())
            atomic_json_write(design_dir/'schemas.json',schemas())
            design_extensions=(HarnessToolExtension(Path('/task_design_tools/protein-design.mjs'),
                                                    file_sha256(design_extension),TOOLS),)
            design_mounts=((design_dir,'/task_design_tools',True),(self.socket.parent,'/design_worker',False))
            budgets.update({name:max(32,self.args.protein_design_budget*4) for name in TOOLS})
        config=PiHarnessConfig(artifact_root=Path('/artifacts'),profiles=profiles,campaign_id=self.args.campaign_id,
            task_id='minibinder',case_id=self.tools.target,seed=self.args.seed,submission_contract=contract,
            base_url=p['base_url'],model=p['model'],guest_runtime=PiGuestRuntime(**p['guest_runtime']),
            tool_extensions=(HarnessToolExtension(Path('/task_tools/simulation.mjs'),file_sha256(extension),tool_names),)+design_extensions,
            thinking=p.get('thinking','off'),context7_enabled=False,force_first_tool_call=False,
            limits=HarnessLimits(wall_time_seconds=p['turn_seconds'],tool_call_budgets=budgets),
            provider_request_body={'max_output_tokens':p['max_output_tokens']},fork_sources=sources or {})
        command=pi_sidecar_command(root,p['sidecar_image'],cache_root=Path(p['cache_root']),
            mounts=((extension.parent,'/task_tools',True),(self.socket.parent,'/worker',False))+design_mounts,
            environment={'MINIBINDER_SIM_SOCKET':'/worker/simulation.sock',
                         **({'MINIBINDER_MOCK_SEARCH':'1'} if self.compute_search or self.optional_public_compute else {})})
        client=HarnessClient(command,api_key=credential(p),config=config,response_timeout_seconds=p['turn_seconds']+60)
        with self.clients_lock:
            self.active.append(client)
        return client

    def authorize(self,request):
        self.check()
        allowed=self.budget.authorize(request)
        if not allowed:
            atomic_json_write(self.directory/'llm-budget-exhausted.json',{
                'reason':'provider budget exhausted or authorization identity conflict',
                'round':self.number,'profile':request.profile_id,'turn':request.turn_id,
                'calls':len(self.budget.state['calls']),'limit':self.budget.maximum})
        return allowed

    def prepare(self,number):
        if self.tools.frozen(number) is not None:
            return self.tools.frozen(number)
        self.number,self.busy=number,True
        try:
            submissions = self.directory / f"round-{number}-agent-submissions.json"
            if submissions.is_file() and (self.allow_assay_repeats or getattr(self.args, "compute_screen_budget", None)):
                records = json.loads(submissions.read_text(encoding="utf-8"))
                chosen = self.submitted_ids(records)
                self.budget.finish_research()
                return self.freeze_proposals(number, chosen)
            self.budget.start_research()
            return self.research(number)
        except Exception as exc:
            if (self.directory/'hub-stop.json').exists():
                raise SessionStopped('Hub requested this session to stop') from exc
            if (self.directory/'llm-budget-exhausted.json').exists():
                raise RuntimeError('LLM research-stage budget exhausted; records preserved, no scripted fallback') from exc
            raise
        finally:
            self.budget.finish_research()
            self.busy=False
            with self.clients_lock:
                self.active=[]

    def research(self,number):
        self.check()
        observed = self.round_history(number) if getattr(self, "round_history", None) else self.history()
        history=[{'candidate_id':o.candidate_id,'sequence':o.candidate.payload['sequence'],
                  'round':o.candidate.payload['round'],'receipt':o.evaluation.metadata.get('receipt')}
                 for o in observed if o.candidate.payload['round']<number]
        context={'task':self.profile['task_description'],'target':self.tools.target,'round':number,
                 'purified_objective':self.hit_objective,
                 'assay':self.tools.schedule.assay(number),'feedback':history,
                 'reference_candidates':self.profile.get('reference_candidates',[]),
                 'registered_candidates':self.tools.catalog(number),
                 'compute_screen_budget':getattr(self.args, 'compute_screen_budget', None),
                 'provider_requests_per_round':self.profile['max_provider_calls']//len(self.tools.schedule.rounds),
                 'provider_requests_per_turn':self.profile.get('max_calls_per_turn'),
                 'instructions':'Use register_candidates before querying scores. Batch required candidates in one registration and one scoring call, then submit_designs; do not keep searching after receiving scores. Use unique IDs prefixed by your role and round. No future assay results are available.'}
        if self.compute_search:
            pool = self.compute_search.public_catalog(number, (row['sequence'] for row in history))
            scores = self.tools.training_scores(number - 1)
            context.update(compute_search=self.compute_search.plan[number - 1],
                           previous_compute_candidates=[{**row, 'compute_score': scores.get(row['sequence'])} for row in pool.values()],
                           instructions=('Complete scheduled compute batches with new registered sequences. '
                                         'Wait for results between batches and use them to propose the next. '
                                         'Follow the checkpoint target for this turn. '
                                         'A missing compute score still consumes one scheduled attempt.'))
        elif self.optional_public_compute:
            context.update(instructions=('Use distinct sequences and prefer sequences not previously sent to this assay. '
                                         'A sequence from another assay may be used. If validation flags duplicates, '
                                         'register replacements and resubmit them. '
                                         'Public ipSAE is optional, including for submitted candidates. '
                                         'You can request it when it would change a decision, or submit without using it.'),
                           previous_compute_candidates=self.tools.training_scores(number - 1))
        # Freeze turn inputs on disk so an interrupted turn has exactly the same input digest.
        context_path=self.directory/f'round-{number}-agent-context.json'
        if context_path.exists():
            context=json.loads(context_path.read_text())
        else:
            atomic_json_write(context_path,context)
        quota=self.tools.schedule.rounds[number-1][1]
        pure=self.args.llm_agent=='pure'
        backups = min(8, self.args.compute_screen_budget - quota) if pure and self.tools.allow_backups else 0
        count=quota + backups if pure else max(quota,self.profile['candidates_per_branch'])
        max_attempts = 16 if self.compute_search else 3
        contract=HarnessSubmissionContract('minibinder_designs','submit_designs',{
            'type':'object','additionalProperties':False,'required':['candidate_ids'],
            'properties':{'candidate_ids':{'type':'array','minItems':0 if self.compute_search else count,'maxItems':count,
                                         'items':{'type':'string'}}}},max_validation_attempts=max_attempts)
        direct = pure
        ids=('researcher',) if direct else tuple(f'proposal_{i}' for i in range(4))
        profiles=self.make_profiles(self.root,ids)
        prepared=coordinator=None
        root=self.root/'direct' if direct else self.root
        if direct:
            profiles=self.make_profiles(root,ids)
            sources={}
        else:
            def main_client():
                main_root=self.root/'main'
                main_root.mkdir(parents=True,exist_ok=True)
                main_profiles=main_research_profile(main_root,profiles[0])
                return self.client(main_root,main_profiles,research_contract())
            coordinator=ResearchCoordinator(self.root,load_research_strategy(DEFAULT_RESEARCH_STRATEGY),profiles,
                main_client,provider_authorizer=self.authorize)
            prepared=coordinator.prepare(number,history,(),message={**context,'history_access':'feedback in this message'})
            root=prepared['root']
            profiles=self.make_profiles(root,ids)
            sources=prepared['sources']
        turns=[]
        for role in ids:
            cursor=sources[role].history_cursor if sources else len([r for r in history if r['round']<number-1])
            turns.append(HarnessTurn(role,f'{role}_round_{number:04d}',number,cursor,len(history),
                canonical_sha256(history[cursor:]),json.dumps({**context,'role':role,'required_count':count,
                'branch_guidance':prepared['branch_instructions'][role] if prepared else
                f'Rank your candidates in submission order. The first {quota} are primary and the remaining {backups} are backups.'})))

        previously_assayed = (self.previously_assayed(number) if self.allow_assay_repeats else None)

        def validate(request):
            if self.compute_search:
                if not self.compute_search.ready(number):
                    progress = self.compute_search.progress(number)
                    return HarnessSubmissionValidation('retry', (HarnessSubmissionError('/candidate_ids', 'batches_pending',
                        f'Compute batches admitted {progress["batches_admitted"]}/{progress["batches_required"]}.',
                        'Wait until all required batches settle before submitting.'),))
                catalog = self.compute_search.public_catalog(number, (row['sequence'] for row in history))
            else:
                catalog = {row['candidate_id']: row for row in self.tools.catalog(number)}
            return validate_shortlist(request, catalog, count, previously_assayed=previously_assayed,
                                      max_attempts=max_attempts)
        with self.client(root,profiles,contract,sources) as client:
            if self.compute_search:
                results = self.search_checkpoints(client, turns[0], context, count, validate)
            else:
                results=client.run_turn(tuple(turns),submission_validator=validate,provider_authorizer=self.authorize,
                                        recovery_timeout_seconds=0)
        if any(r.submission_status!='accepted' for r in results):
            progress = self.compute_search.progress(number) if self.compute_search else None
            raise ValueError(f'research Agent did not submit valid candidates (compute progress {progress})'
                             if progress is not None else 'research Agent did not submit valid candidates')
        records = [asdict(r) for r in results]
        chosen = self.submitted_ids(records)
        if coordinator:
            coordinator.commit(prepared,{r.profile_id:asdict(r) for r in results},
                {r.profile_id:tuple(self.tools.state['candidates'][i]['sequence'] for i in r.submission['candidate_ids']) for r in results},
                proposals=[{'profile_id':r.profile_id,'candidate_ids':r.submission['candidate_ids']} for r in results])
        atomic_json_write(self.directory/f'round-{number}-agent-submissions.json', records)
        self.budget.finish_research()
        return self.freeze_proposals(number, chosen)

    def submitted_ids(self, records):
        chosen = [cid for row in records for cid in row['submission']['candidate_ids']]
        return chosen if self.allow_assay_repeats else list(dict.fromkeys(chosen))

    def previously_assayed(self, number):
        assay = self.tools.schedule.assay(number)
        return {o.candidate.payload['sequence'] for o in self.history()
                if o.candidate.payload['round'] < number and o.candidate.payload['assay'] == assay}

    def search_checkpoints(self, client, turn, context, quota, final_validator):
        """Commit short compute turns while keeping the same persistent Pi session."""
        total = self.compute_search.plan[self.number - 1]['batches']
        stride = max(phase['batches'] for phase in self.compute_search.plan) + 1
        base = (self.number - 1) * stride
        targets = [*range(8, total, 8), total]
        for index, target in enumerate(targets, 1):
            self.compute_checkpoint = target
            message = (f'Complete compute batches through batch {target} of {total}. '
                       'Read compute_search_progress from the tools. Once this checkpoint is reached, '
                       'call submit_designs with an empty candidate_ids list to continue the search. '
                       'This checkpoint does not send anything to the assay. Do not rescore a sequence that '
                       'has already been evaluated, even with a different ID. If a batch is rejected, '
                       'keep the other unscored IDs and replace only the IDs named in the error.')
            if index == 1:
                message = json.dumps({**context, 'checkpoint_instructions': message})
            subturn = replace(turn, turn_id=f'researcher_checkpoint_{target:03d}_round_{self.number:04d}',
                              round_index=base + index, message=message)

            def validate(request):
                ids = request.submission.get('candidate_ids')
                if ids == [] and self.compute_search.checkpoint_ready(self.number, target):
                    return HarnessSubmissionValidation('accept')
                progress = self.compute_search.progress(self.number)
                return HarnessSubmissionValidation('retry', (HarnessSubmissionError('/candidate_ids', 'checkpoint_pending',
                    f'Checkpoint needs {target} settled batches, {progress["batches_admitted"]} admitted. '
                    f'Received {len(ids) if isinstance(ids, list) else kind(ids)} IDs, expected 0.',
                    'Finish this checkpoint and submit an empty list.'),))

            result, = client.run_turn((subturn,), submission_validator=validate, provider_authorizer=self.authorize)
            if result.submission_status != 'accepted':
                raise ValueError(f'Pure Harness did not complete compute checkpoint {target}/{total} in round {self.number}')
            turn = replace(turn, history_from_seq=turn.history_to_seq, history_digest=canonical_sha256([]))

        eligible = self.compute_search.public_catalog(self.number, (row['sequence'] for row in context['feedback']))
        # Persist the final prompt so retry uses the same scored reservoir and input digest.
        path = self.directory / f'round-{self.number}-shortlist-context.json'
        if path.is_file():
            shortlist_context = json.loads(path.read_text(encoding='utf-8'))
        else:
            shortlist_context = {'round': self.number, 'assay': context['assay'], 'eligible_candidate_ids': list(eligible),
                                 'instructions': f'All compute batches are complete. Submit exactly {quota} distinct '
                                                 'assay candidate IDs from the eligible list, using the public scores and prior feedback.'}
            atomic_json_write(path, shortlist_context)
        final = replace(turn, turn_id=f'researcher_shortlist_round_{self.number:04d}',
                        round_index=base + len(targets) + 1, message=json.dumps(shortlist_context))
        return client.run_turn((final,), submission_validator=final_validator, provider_authorizer=self.authorize)

    def freeze_proposals(self, number, chosen):
        # Drain accepted compute requests before freezing a coherent scoring snapshot.
        with self.lock:
            jobs=[eid for eid,cid in self.tools.state['jobs'].items() if self.tools.state['candidates'][cid]['round']==number]
        deadline=time.monotonic()+self.args.simulation_wait_seconds
        while any(r['status']=='pending' for r in self.tools.status(jobs)['jobs']):
            self.check()
            if time.monotonic()>deadline:
                raise TimeoutError('compute queue still pending; resume the session to reuse requests')
            time.sleep(.5)
        pool = None
        if self.compute_search:
            if not self.compute_search.ready(number):
                raise ValueError('compute search is incomplete')
            observed = (obs.candidate.payload['sequence'] for obs in self.history()
                        if obs.candidate.payload['round'] < number)
            catalog = self.compute_search.public_catalog(number, observed)
            pool = [catalog[cid] for cid in chosen]
        if self.args.llm_agent == "pure":
            return self.tools.freeze(number, selected_ids=chosen, candidate_pool=pool,
                                     allow_repeats=self.allow_assay_repeats)
        # Restrict the LDM reservoir to accepted branch submissions, deduplicated by sequence.
        return self.tools.freeze(number, reservoir_ids=chosen, candidate_pool=pool)

    def propose(self,view):
        number=self.tools.schedule.next_round(view.budget.upper)
        frozen=self.prepare(number)
        assay = self.tools.schedule.assay(number)
        if not self.allow_assay_repeats:
            return tuple(make_candidate(row['candidate_id'], row['sequence'], self.tools.target, number, assay=assay)
                         for row in frozen['candidates'])
        seen = self.previously_assayed(number)
        candidates = []
        for slot, row in enumerate(frozen['candidates'], 1):
            sequence = row['sequence']
            repeat_id = f'round-{number}-slot-{slot}' if sequence in seen else None
            seen.add(sequence)
            candidate = make_candidate(row['candidate_id'], sequence, self.tools.target, number,
                                       assay=assay, repeat_id=repeat_id)
            key = digest([self.tools.target, sequence, assay, repeat_id])
            candidates.append(replace(candidate, canonical_key=key))
        return tuple(candidates)

    def while_waiting(self,view):
        self.check()
