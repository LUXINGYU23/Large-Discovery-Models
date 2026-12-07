"""Real Pi researchers propose sequences; the assay controller owns dispatch and history."""
import json
import math
import os
import threading
import time
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import (HarnessClient, HarnessProfile, HarnessSubmissionContract,
    HarnessSubmissionValidation, HarnessSubmissionError, HarnessTurn, HarnessLimits,
    HarnessToolExtension, canonical_sha256, file_sha256)
from ldm_tts.harness.pi import PiHarnessConfig
from ldm_tts.harness.pi_guest import PiGuestRuntime
from ldm_tts.harness.container import pi_sidecar_command
from ldm_tts.harness.research_runtime import ResearchCoordinator, main_research_profile, research_contract
from ldm_tts.harness.research_strategy import load_research_strategy, DEFAULT_RESEARCH_STRATEGY
from ldm_tts.hub.profiles import credential
from ldm_tts.hub.client import SessionStopped
from .protocol import make_candidate


class CallBudget:
    """Durable authorization before each provider call, including retries and recovery."""
    def __init__(self,path,maximum,seconds,*,rounds=1,per_turn=None):
        self.path,self.maximum,self.seconds=path,maximum,seconds
        self.rounds,self.per_turn=rounds,per_turn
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
        return time.time()-self.state['started_at']>=self.seconds


class RealAgentPanel:
    name='minibinder_real_research_agent'
    version='1'

    def __init__(self,args,tools,directory,selector):
        from .simulation_bridge import simulation_socket
        self.args,self.tools,self.directory,self.selector=args,tools,directory,selector
        self.profile=json.loads(args.agent_profile.read_text())
        self.root=directory/'research'
        self.root.mkdir(parents=True,exist_ok=True)
        self.budget=CallBudget(directory/'llm-budget.json',self.profile['max_provider_calls'],self.profile['wall_time_seconds'],
                              rounds=len(tools.schedule.rounds),per_turn=self.profile.get('max_calls_per_turn'))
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
            if name=='register_candidates':
                rows=arguments['candidates']
                if any(r.get('round')!=self.number for r in rows):
                    raise ValueError('register candidates only for the active research round')
                previous={r['sequence'] for r in self.tools.state['candidates'].values() if r['round']!=self.number}
                for row in rows:
                    candidate=make_candidate(row['candidate_id'],row['sequence'],self.tools.target,self.number,
                                             assay=self.tools.schedule.assay(self.number))
                    if candidate.payload['sequence'] in previous:
                        raise ValueError('sequence already belongs to an earlier round')
                if len(self.tools.catalog(self.number))+len(rows)>self.profile.get('max_candidates_per_round',1000):
                    raise ValueError('candidate registration budget exceeded')
            if name not in {'register_candidates','simulate_binding','simulation_status'}:
                raise ValueError('tool not available to research Agent')
            result=self.tools.dispatch(name,arguments)
            # Brief coalescing avoids spending another LLM call just to poll a fast evaluation.
            # Longer computations retain the same asynchronous jobs and status tool.
            if name=='simulate_binding':
                deadline=time.monotonic()+2
                while any(r['status']=='pending' for r in result['jobs']) and time.monotonic()<deadline:
                    time.sleep(.1)
                    result=self.tools.status([r['job_id'] for r in result['jobs']])
            with (self.directory/'agent-tools.jsonl').open('a',encoding='utf-8') as f:
                f.write(json.dumps({'round':self.number,'tool':name,'arguments':arguments,'result':result})+'\n')
            return result

    def make_profiles(self,root,ids):
        root.mkdir(parents=True,exist_ok=True)
        instructions=('Design valid 40-100 amino-acid single-chain minibinders. Follow the task context. '
            'Register new candidates, use simulate_binding and simulation_status as needed. '
            'Computational scores are auxiliary evidence, never real assays. Do not infer unobserved truth. '
            'Finish by calling submit_designs with candidate_ids. Respect required candidate count and round. '
            'Batch all candidates in one registration and one scoring call. Avoid repeated optimization within a turn. '
            'The task instructions are already provided; do not reread them from files. '
            'Preserve distinct hypotheses and use the returned experimental feedback. '+self.profile['task_description'])
        (root/'agent.md').write_text(instructions,encoding='utf-8')
        return tuple(HarnessProfile(i,Path('/artifacts/agent.md'),agents_sha256=file_sha256(root/'agent.md')) for i in ids)

    def client(self,root,profiles,contract,sources=None):
        p=self.profile
        extension=Path(__file__).parents[1]/'resources/harness/simulation.mjs'
        tool_names=('register_candidates','simulate_binding','simulation_status')
        budgets={'web_search':0,'web_fetch':0,'read':8,'write':8,'bash':8,
                 'register_candidates':8,'simulate_binding':8,'simulation_status':16}
        budgets.update(p.get('tool_budgets',{}))
        config=PiHarnessConfig(artifact_root=Path('/artifacts'),profiles=profiles,campaign_id=self.args.campaign_id,
            task_id='minibinder',case_id=self.tools.target,seed=self.args.seed,submission_contract=contract,
            base_url=p['base_url'],model=p['model'],guest_runtime=PiGuestRuntime(**p['guest_runtime']),
            tool_extensions=(HarnessToolExtension(Path('/task_tools/simulation.mjs'),file_sha256(extension),tool_names),),
            thinking=p.get('thinking','off'),context7_enabled=False,force_first_tool_call=False,
            limits=HarnessLimits(wall_time_seconds=p['turn_seconds'],tool_call_budgets=budgets),
            provider_request_body={'max_output_tokens':p['max_output_tokens']},fork_sources=sources or {})
        command=pi_sidecar_command(root,p['sidecar_image'],cache_root=Path(p['cache_root']),
            mounts=((extension.parent,'/task_tools',True),(self.socket.parent,'/worker',False)),
            environment={'MINIBINDER_SIM_SOCKET':'/worker/simulation.sock'})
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
            return self.research(number)
        except Exception as exc:
            if (self.directory/'hub-stop.json').exists():
                raise SessionStopped('Hub requested this session to stop') from exc
            if (self.directory/'llm-budget-exhausted.json').exists():
                raise RuntimeError('LLM research-stage budget exhausted; records preserved, no scripted fallback') from exc
            raise
        finally:
            self.busy=False
            with self.clients_lock:
                self.active=[]

    def research(self,number):
        self.check()
        history=[{'candidate_id':o.candidate_id,'sequence':o.candidate.payload['sequence'],
                  'round':o.candidate.payload['round'],'receipt':o.evaluation.metadata.get('receipt')}
                 for o in self.history() if o.candidate.payload['round']<number]
        context={'task':self.profile['task_description'],'target':self.tools.target,'round':number,
                 'assay':self.tools.schedule.assay(number),'feedback':history,
                 'reference_candidates':self.profile.get('reference_candidates',[]),
                 'registered_candidates':self.tools.catalog(number),
                 'provider_requests_per_round':self.profile['max_provider_calls']//len(self.tools.schedule.rounds),
                 'provider_requests_per_turn':self.profile.get('max_calls_per_turn'),
                 'instructions':'Use register_candidates before querying scores. Batch required candidates in one registration and one scoring call, then submit_designs; do not keep searching after receiving scores. Use unique IDs prefixed by your role and round. No future assay results are available.'}
        # Freeze turn inputs on disk so an interrupted turn has exactly the same input digest.
        context_path=self.directory/f'round-{number}-agent-context.json'
        if context_path.exists():
            context=json.loads(context_path.read_text())
        else:
            atomic_json_write(context_path,context)
        quota=self.tools.schedule.rounds[number-1][1]
        pure=self.args.llm_agent=='pure'
        count=quota if pure else max(quota,self.profile['candidates_per_branch'])
        contract=HarnessSubmissionContract('minibinder_designs','submit_designs',{
            'type':'object','additionalProperties':False,'required':['candidate_ids'],
            'properties':{'candidate_ids':{'type':'array','minItems':count,'maxItems':count,
                                         'items':{'type':'string'}}}},max_validation_attempts=3)
        ids=('researcher',) if pure else tuple(f'proposal_{i}' for i in range(4))
        profiles=self.make_profiles(self.root,ids)
        prepared=coordinator=None
        root=self.root/'direct' if pure else self.root
        if pure:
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
                'branch_guidance':prepared['branch_instructions'][role] if prepared else 'Directly select the best assay candidates.'})))

        def validate(request):
            try:
                chosen=request.submission['candidate_ids']
                if len(chosen)!=count or len(set(chosen))!=count:
                    raise ValueError(f'submit exactly {count} distinct candidate IDs')
                catalog={r['candidate_id']:r for r in self.tools.catalog(number)}
                if any(i not in catalog for i in chosen):
                    raise ValueError('submit only candidates registered in this round')
                if len({catalog[i]['sequence'] for i in chosen})!=count:
                    raise ValueError('submitted sequences must be distinct')
                return HarnessSubmissionValidation('accept')
            except (ValueError,KeyError,TypeError) as e:
                return HarnessSubmissionValidation('retry',(HarnessSubmissionError('/candidate_ids','invalid_candidates',str(e)),))
        with self.client(root,profiles,contract,sources) as client:
            results=client.run_turn(tuple(turns),submission_validator=validate,provider_authorizer=self.authorize,
                                    recovery_timeout_seconds=0)
        if any(r.submission_status!='accepted' for r in results):
            raise ValueError('research Agent did not submit valid candidates')
        chosen=list(dict.fromkeys(i for r in results for i in r.submission['candidate_ids']))
        if coordinator:
            coordinator.commit(prepared,{r.profile_id:asdict(r) for r in results},
                {r.profile_id:tuple(self.tools.state['candidates'][i]['sequence'] for i in r.submission['candidate_ids']) for r in results},
                proposals=[{'profile_id':r.profile_id,'candidate_ids':r.submission['candidate_ids']} for r in results])
        atomic_json_write(self.directory/f'round-{number}-agent-submissions.json',[asdict(r) for r in results])
        # Drain accepted compute requests before freezing a coherent scoring snapshot.
        with self.lock:
            jobs=[eid for eid,cid in self.tools.state['jobs'].items() if self.tools.state['candidates'][cid]['round']==number]
        deadline=time.monotonic()+self.args.simulation_wait_seconds
        while any(r['status']=='pending' for r in self.tools.status(jobs)['jobs']):
            self.check()
            if time.monotonic()>deadline:
                raise TimeoutError('compute queue still pending; resume the session to reuse requests')
            time.sleep(.5)
        if pure:
            return self.tools.freeze(number,selected_ids=chosen)
        # Restrict the LDM reservoir to accepted branch submissions, deduplicated by sequence.
        return self.tools.freeze(number,reservoir_ids=chosen)

    def propose(self,view):
        number=self.tools.schedule.next_round(view.budget.upper)
        frozen=self.prepare(number)
        return tuple(make_candidate(r['candidate_id'],r['sequence'],self.tools.target,number,
                                    assay=self.tools.schedule.assay(number)) for r in frozen['candidates'])

    def while_waiting(self,view):
        self.check()
