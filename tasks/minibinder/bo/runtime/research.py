"""Research decisions, public candidate expansion and durable batch dispatch.

No policy has a Hub client. Main actions are committed before any evaluation.
"""
import json
import math
import time

from ldm_tts.engine.expansion import ExpansionRequest
from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import canonical_sha256
from tasks.minibinder.bo.contracts import DecisionContext
from tasks.minibinder.bo.settings import resolve
from tasks.minibinder.bo.modeling.observations import assay_history_row
from tasks.minibinder.bo.modeling.representations import SequenceRepresentation
from tasks.minibinder.bo.policies import batch_search
from tasks.minibinder.bo.runtime.batch import fit_posterior, reconcile
from tasks.minibinder.core.schedule import FAST, AFFINITY
from tasks.minibinder.research.evidence import public_history, recommendation
from tasks.minibinder.research.expander import ResearchExpander
from tasks.minibinder.research.harness import ResearchNeedsRecovery, validate_action

VERSION = 'research-agent-gp-batches-v1'


def run(args, schedule, initial, oracle, features=None, *, researcher=None, optimizer=None):
    settings = resolve(args, schedule)
    args.experiment_settings = settings
    path = args.out_dir/'research-progress.json'
    identity = dict(version=VERSION, seed=args.seed, target=args.target_construct,
        optimizer=args.bo_batch_optimizer, controller=args.bo_compute_controller,
        per_branch=args.research_candidates_per_branch, ceiling=args.compute_ceiling)
    state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else dict(identity=identity,
        completed_rounds=[], current=None, sequences=list(dict.fromkeys(r.sequence for r in initial if r.round == 1)),
        history=[], compute_attempts=0, model_version=0, epoch=0, expansion_index=0, decisions=[],
        started_at=time.time())
    if state['identity'] != identity:
        raise ValueError('research run identity changed; resume requires the same configuration')
    contract_path = args.out_dir/'experiment-settings.json'
    if contract_path.exists() and json.loads(contract_path.read_text()) != json.loads(json.dumps(settings.public())):
        raise ValueError('resolved experiment settings changed on resume')
    atomic_json_write(contract_path, settings.public())
    rep = SequenceRepresentation(args.bo_kernel, features, args.model_cache, args.encoder_device)
    if researcher is None:
        if args.research_driver == 'fixture':
            from tasks.minibinder.simulation.research import FixtureResearcher
            researcher = FixtureResearcher(args.seed, args.research_candidates_per_branch)
        else:
            from tasks.minibinder.research.harness import PiResearcher
            researcher = PiResearcher(args)
    expander = ResearchExpander(researcher)
    optimizer = optimizer or batch_search.bounded_decide
    emit = getattr(args, 'bo_event_log', lambda *a, **kw: None)

    def save():
        state['updated_at'] = time.time()
        for attempt in range(6):
            try:
                atomic_json_write(path, state)
                break
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.05*(attempt+1))
        if hasattr(args, 'bo_status'):
            args.bo_status.update(round=(state['current'] or {}).get('round', len(state['completed_rounds'])),
                compute_attempts=state['compute_attempts'], ingested_ids=[r['id'] for r in getattr(oracle, 'receipts', [])])

    def seen():
        out = {c:set() for c in range(3)}
        for row in state['completed_rounds']+([state['current']] if state['current'] else []):
            out[0].update(x['sequence'] for x in row['calls'])
            out[1 if row['assay'] == FAST else 2].update(x['sequence'] for x in row['wet'])
        return out

    def add(sequence, channel, value):
        if sequence not in state['sequences']:
            state['sequences'].append(sequence)
        if value is not None:
            i = state['sequences'].index(sequence)
            state['history'].append([i, 0, value, -math.inf, math.inf] if channel == 0 else
                                   assay_history_row(i, sequence, FAST if channel == 1 else AFFINITY, value))

    def freeze_call(kind, context, call):
        # Exact input and response persisted separately. A crash after returning
        # but before advancing runtime phase reuses the committed response.
        file = args.out_dir/'research-decisions'/f'{context["decision_id"]}-{kind}.json'
        digest = canonical_sha256(context)
        if file.exists():
            record = json.loads(file.read_text(encoding='utf-8'))
            if record['input_digest'] != digest:
                old = record['context']
                if 'experiment' in old or {k:v for k,v in context.items() if k != 'experiment'} != old:
                    raise ValueError('research decision input changed on recovery')
                # Add the resolved contract without changing the already-frozen scientific inputs.
                atomic_json_write(file.with_suffix('.pre-contract.json'), record)
                if 'result' in record:
                    atomic_json_write(file, dict(record, context=context, input_digest=digest))
            if 'result' in record:
                return record['result']
        atomic_json_write(file, dict(input_digest=digest, context=context))
        try:
            result = call(context)
        except ResearchNeedsRecovery as exc:
            state['recovery'] = dict(status='needs_recovery', decision_id=context['decision_id'],
                                     kind=kind, reason=str(exc), updated_at=time.time())
            save()
            raise
        state.pop('recovery', None)
        atomic_json_write(file, dict(input_digest=digest, context=context, result=result))
        return result

    save()
    while len(state['completed_rounds']) < len(settings.rounds):
        if (args.out_dir/'hub-stop.json').exists():
            from ldm_tts.hub.client import SessionStopped
            raise SessionStopped('Hub requested stop')
        number = len(state['completed_rounds'])+1
        assay, wet_quota = settings.rounds[number-1]
        oracle.begin_round(number)
        if state['current'] is None:
            state['current'] = dict(round=number, assay=assay, phase='plan', calls=[], wet=[], decisions=[])
            save()
        current = state['current']
        phase = current['phase']
        if phase in ('compute_wait', 'wet_wait'):
            compute = phase == 'compute_wait'
            def ingest(sequence, value, request_id):
                channel = 0 if compute else 1 if assay == FAST else 2
                add(sequence, channel, value)
                if compute:
                    state['compute_attempts'] += 1
                    current['calls'].append(dict(sequence=sequence, score=value, request_id=request_id))
                else:
                    details = next((r for r in getattr(oracle, 'receipts', ()) if r.get('id') == request_id), {})
                    outcome = details.get('outcome') or ('valid' if value is not None else 'unavailable')
                    current['wet'].append(dict(sequence=sequence, measurement=value, request_id=request_id, outcome=outcome))
            key = 'pending_c' if compute else 'pending_wet'
            reconcile(current, key, oracle, save, ingest)
            del current[key]
            if compute:
                current['phase'] = 'plan'
            else:
                current['phase'] = 'completed'
                state['completed_rounds'].append(current)
                state['current'] = None
                if len(state['completed_rounds']) == len(settings.rounds):
                    state['completed_at'] = time.time()
            state['epoch'] += 1
            save()
            continue
        context = dict(decision_id=f'epoch_{state["epoch"]:05d}', epoch=state['epoch']+1,
            round=number, assay=assay, phase=phase, history=public_history(state),
            remaining_compute_capacity=args.compute_ceiling-state['compute_attempts'],
            reference_sequences=state['sequences'][:64], experiment=settings.public())
        if phase in ('plan', 'compute_review', 'wet_review'):
            if phase.endswith('_review'):
                context['recommendation'] = recommendation(current['recommendation'], args.batch_gain_threshold_hits, settings)
                context['candidate_version'] = current['candidate_version']
            if args.bo_compute_controller == 'policy':
                if phase == 'plan':
                    action = 'consider_compute' if context['remaining_compute_capacity'] >= settings.compute_batch else 'research_wet'
                elif phase == 'compute_review':
                    r = current['recommendation']
                    action = 'execute_compute' if r.get('confirmed') and r.get('mean_gain_hits', 0) > args.batch_gain_threshold_hits else 'research_wet'
                else:
                    action = 'accept_wet'
                answer = dict(action=action, reason='configured policy controller')
            else:
                main_turns = sum(len(row['decisions']) for row in state['completed_rounds']+[current])
                if main_turns >= args.research_max_turns:
                    raise RuntimeError('research turn protection reached; no automatic experimental submission')
                answer = freeze_call('main', context, researcher.decide)
            validate_action(answer, phase)
            action = answer['action']
            if action in ('consider_compute', 'research_compute', 'execute_compute') and context['remaining_compute_capacity'] < settings.compute_batch:
                # Actual budget is a hard constraint; recommendations are not.
                raise ValueError('main requested computation beyond the remaining evaluation budget')
            entry = dict(context_id=context['decision_id'], phase=phase, **answer)
            if phase == 'compute_review':
                advice = current['recommendation']
                recommended = (bool(advice.get('confirmed')) and advice.get('mean_gain_hits') is not None
                               and advice['mean_gain_hits'] > args.batch_gain_threshold_hits)
                entry.update(advisory_execute=recommended, advisory_gain_hits=advice.get('mean_gain_hits'),
                             departs_from_advisory=(action == 'execute_compute') != recommended)
            current['decisions'].append(entry)
            emit('research_main_decision', round=number, **entry)
            if action in ('consider_compute', 'research_compute', 'research_wet'):
                current['phase'] = 'expand_compute' if action != 'research_wet' else 'expand_wet'
            else:
                compute = action == 'execute_compute'
                chosen = current['recommendation']['selected_sequences']
                channel = 0 if compute else 1 if assay == FAST else 2
                quota = settings.compute_batch if compute else wet_quota
                if len(chosen) != quota or len(set(chosen)) != quota or set(chosen) & seen()[channel]:
                    raise ValueError('invalid GP batch; main cannot replace selected sequences')
                current['pending_c' if compute else 'pending_wet'] = dict(sequences=chosen, ids={}, results={},
                    candidate_version=current['candidate_version'], model_version=state['model_version'])
                current['phase'] = 'compute_wait' if compute else 'wet_wait'
            state['epoch'] += 1
            save()
            continue
        if phase in ('expand_compute', 'expand_wet'):
            channel = 0 if phase == 'expand_compute' else 1 if assay == FAST else 2
            context.update(channel=channel, expansion_index=state['expansion_index']+1,
                           excluded=sorted(seen()[channel]))
            if current['decisions']:
                context['research_request'] = current['decisions'][-1]['reason']
            if current.get('recommendation'):
                context['previous_recommendation'] = recommendation(current['recommendation'], args.batch_gain_threshold_hits, settings)
            def expand(value):
                result = expander.expand(ExpansionRequest(number, settings.pool_size, context=value))
                proposals = [p.payload for p in result.proposals]
                try:
                    batch_search.capacity([row['sequence'] for row in proposals], seen(), number, channel, settings=settings)
                except ValueError as exc:
                    raise ResearchNeedsRecovery(f'Cannot freeze this candidate pool: {exc}') from exc
                return proposals
            rows = freeze_call('candidates', context, expand)
            support = [r['sequence'] for r in rows]
            current.update(candidates=rows, support=support, candidate_version=canonical_sha256(rows),
                           phase='select_compute' if channel == 0 else 'select_wet')
            state['expansion_index'] += 1
            state['epoch'] += 1
            save()
            continue
        if phase in ('select_compute', 'select_wet'):
            channel = 0 if phase == 'select_compute' else 1 if assay == FAST else 2
            posterior = fit_posterior(state['sequences'], state['history'], rep, args)
            decision_context = DecisionContext(posterior, rep, tuple(state['sequences']), tuple(state['history']),
                number, channel, seen(), args.seed+state['epoch']*100,
                candidates=tuple(current['support']), representers=tuple(current['support']), settings=settings)
            frozen = dict(context, candidate_version=current['candidate_version'],
                          history_digest=canonical_sha256(context['history']), model_version=state['model_version']+1)
            result = freeze_call('selection', frozen, lambda _: optimizer(decision_context, args))
            # Full provenance/diagnostics stay host-side, only evidence.recommendation
            # is included in the main's next message.
            current['recommendation'] = result
            current['phase'] = 'compute_review' if channel == 0 else 'wet_review'
            state['model_version'] += 1
            state['epoch'] += 1
            emit('research_gp_selection', round=number, channel=channel, candidate_version=current['candidate_version'],
                 model_version=state['model_version'], selected_sequences=result['selected_sequences'],
                 mean_gain_hits=result.get('mean_gain_hits'), decision=result['decision'])
            save()
            continue
        raise ValueError('unknown research runtime phase: '+phase)
    return dict(rounds=state['completed_rounds'], compute_attempts=state['compute_attempts'],
                decision_version=VERSION, elapsed_s=state.get('completed_at', state['updated_at'])-state['started_at'])
