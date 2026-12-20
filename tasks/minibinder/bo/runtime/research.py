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
from tasks.minibinder.bo.modeling.kernel_audit import kernel_usage, fit_kernel_audit
from tasks.minibinder.bo.policies import batch_search
from tasks.minibinder.bo.runtime.batch import fit_posterior, reconcile
from tasks.minibinder.core.schedule import FAST, AFFINITY
from tasks.minibinder.research.evidence import public_history, recommendation, research_contract
from tasks.minibinder.research.expander import ResearchExpander
from tasks.minibinder.research.harness import ResearchNeedsRecovery, allowed_actions, validate_action
from tasks.minibinder.research.model_evidence import build_evidence, override_permission
from tasks.minibinder.research.attachments import candidate_table_path

VERSION = 'research-agent-gp-batches-v2'


def _compute_unavailable(reason):
    return dict(decision='unavailable', unavailable_reason=reason, confirmed=False,
                selected_sequences=[], mean_gain_hits=None)


def run(args, schedule, initial, oracle, features=None, *, researcher=None, optimizer=None):
    settings = resolve(args, schedule)
    args.experiment_settings = settings
    path = args.out_dir/'research-progress.json'
    identity = dict(version=VERSION, seed=args.seed, target=args.target_construct,
        optimizer=args.bo_batch_optimizer, controller=args.bo_compute_controller,
        per_branch=args.research_candidates_per_branch, ceiling=args.compute_ceiling)
    horizon = getattr(args, 'bo_acquisition_horizon', 'remaining_rounds')
    if horizon == 'one_step':
        identity['acquisition_horizon'] = horizon
    if settings.wet_override_until_q:
        identity['wet_override_until_q'] = settings.wet_override_until_q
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
    task_digest = canonical_sha256(getattr(researcher, 'task', {}))
    if state.setdefault('task_digest', task_digest) != task_digest:
        raise ValueError('public research task changed on resume')
    optimizer = optimizer or batch_search.bounded_decide
    emit = getattr(args, 'bo_event_log', lambda *a, **kw: None)
    from ldm_tts.session import Checkpoints
    from tasks.minibinder.session_adapter import capture
    checkpoints = Checkpoints(args.out_dir) if (args.out_dir/'session-runtime.json').exists() else None

    def checkpoint(number, phase):
        if checkpoints:
            capture(checkpoints, number, phase, state={'model_version': state['model_version'],
                    'epoch': state['epoch'], 'public_history': public_history(state)}, suffix=str(state['epoch']))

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
        if state['current'] is None:
            phase = 'plan' if 'target_review' in state else 'target_review'
            state['current'] = dict(round=number, assay=assay, phase=phase, calls=[], wet=[], decisions=[])
            save()
        current = state['current']
        phase = current['phase']
        if phase in ('target_review', 'plan'):
            checkpoint(number, 'design_start')
        if phase != 'target_review':
            oracle.begin_round(number)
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
                valid = sum(x['score'] is not None for x in current['calls'])
                current['compute_results'] = dict(valid=valid, failed=len(current['calls'])-valid)
                emit('research_compute_returned', round=number, **current['compute_results'])
                current['phase'] = 'select_wet'
            else:
                current['phase'] = 'completed'
                state['completed_rounds'].append(current)
                state['current'] = None
                if len(state['completed_rounds']) == len(settings.rounds):
                    state['completed_at'] = time.time()
            state['epoch'] += 1
            save()
            checkpoint(number, 'compute_ingested' if compute else 'feedback_ingested')
            continue
        context = dict(decision_id=f'epoch_{state["epoch"]:05d}', epoch=state['epoch']+1,
            round=number, assay=assay, phase=phase, history=public_history(state),
            remaining_compute_capacity=args.compute_ceiling-state['compute_attempts'],
            reference_sequences=state['sequences'][:64], experiment=research_contract(settings, horizon))
        if 'target_review' in state:
            context['target_review'] = state['target_review']
        if 'compute_results' in current:
            context['compute_results'] = current['compute_results']
        if phase in ('target_review', 'plan', 'compute_review', 'wet_review'):
            if phase in ('compute_review', 'wet_review'):
                context['recommendation'] = recommendation(current['recommendation'],
                    compute=phase == 'compute_review', settings=settings, horizon=horizon)
                context['candidate_version'] = current['candidate_version']
                if settings.wet_override_until_q and phase == 'wet_review':
                    context['wet_override'] = override_permission(context['history'], settings.wet_override_until_q,
                        candidates=current['candidates'], blocked=seen()[1 if assay == FAST else 2],
                        quota=wet_quota, candidate_version=current['candidate_version'], model_version=state['model_version'])
            advice = context.get('recommendation')
            context['allowed_actions'] = list(allowed_actions(phase, advice, context.get('wet_override')))
            if args.bo_compute_controller == 'policy' and phase != 'target_review':
                if phase == 'plan':
                    action = 'prepare_pool'
                elif phase == 'compute_review':
                    action = 'execute_compute' if advice['executable'] and advice['suggested_execute'] else 'skip_compute'
                else:
                    action = 'accept_wet'
                answer = dict(action=action, reason='configured policy controller')
            else:
                main_turns = sum(len(row['decisions']) for row in state['completed_rounds']+[current])
                if main_turns >= args.research_max_turns:
                    raise RuntimeError('research turn protection reached; no automatic experimental submission')
                answer = freeze_call('main', context, researcher.decide)
            validate_action(answer, phase, remaining=context['remaining_compute_capacity'],
                            batch=settings.compute_batch, advice=advice, wet_override=context.get('wet_override'))
            action = answer['action']
            entry = dict(context_id=context['decision_id'], phase=phase, **answer)
            if phase == 'wet_review' and settings.wet_override_until_q:
                original = current['recommendation']['selected_sequences']
                mapping = {c['candidate_id']: c['sequence'] for c in current['candidates']}
                final = [mapping[i] for i in answer['candidate_ids']] if action == 'override_wet' else original
                entry.update(wet_override=context['wet_override'], gp_selected_sequences=original,
                             final_sequences=final if action != 'research_wet' else None,
                             removed_sequences=sorted(set(original)-set(final)),
                             added_sequences=sorted(set(final)-set(original)),
                             model_evidence=current['recommendation'].get('model_evidence'))
            if phase == 'compute_review':
                recommended = advice.get('suggested_execute')
                entry.update(advisory_execute=recommended, advisory_gain_hits=advice.get('compute_gain_hits'),
                             advisory_status=advice['status'], candidate_version=current['candidate_version'],
                             departs_from_advisory=None if recommended is None else
                             (action == 'execute_compute') != recommended)
            current['decisions'].append(entry)
            emit('research_main_decision', round=number, **entry)
            if action == 'submit_target_review':
                state['target_review'] = answer['review']
                current['phase'] = 'plan'
            elif action in ('prepare_pool', 'research_wet'):
                current['phase'] = 'expand_wet'
            elif action == 'skip_compute':
                current['phase'] = 'select_wet'
            else:
                compute = action == 'execute_compute'
                chosen = ([mapping[i] for i in answer['candidate_ids']] if action == 'override_wet'
                          else current['recommendation']['selected_sequences'])
                channel = 0 if compute else 1 if assay == FAST else 2
                quota = settings.compute_batch if compute else wet_quota
                if (len(chosen) != quota or len(set(chosen)) != quota or set(chosen) & seen()[channel]
                        or not set(chosen).issubset(current['support'])):
                    raise ValueError('invalid frozen experimental batch')
                current['pending_c' if compute else 'pending_wet'] = dict(sequences=chosen, ids={}, results={},
                    candidate_version=current['candidate_version'], model_version=state['model_version'])
                current['phase'] = 'compute_wait' if compute else 'wet_wait'
            state['epoch'] += 1
            save()
            if current['phase'] == 'wet_wait':
                checkpoint(number, 'wet_frozen')
            continue
        if phase == 'expand_wet':
            channel = 1 if assay == FAST else 2
            context.update(channel=channel, expansion_index=state['expansion_index']+1,
                           excluded=sorted(seen()[channel]))
            if current['decisions']:
                context['research_request'] = current['decisions'][-1]['reason']
            if current.get('recommendation'):
                context['previous_recommendation'] = recommendation(current['recommendation'], compute=False, settings=settings, horizon=horizon)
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
            # Re-expansion after a completed compute batch never authorizes a second one.
            current.update(candidates=rows, support=support, candidate_version=canonical_sha256(rows),
                           phase='select_wet' if current['calls'] else 'select_compute')
            state['expansion_index'] += 1
            state['epoch'] += 1
            save()
            continue
        if phase in ('select_compute', 'select_wet'):
            channel = 0 if phase == 'select_compute' else 1 if assay == FAST else 2
            def select(_):
                blocked = seen()
                support = tuple(current['support'])
                if channel == 0:
                    if context['remaining_compute_capacity'] < settings.compute_batch:
                        return _compute_unavailable('insufficient_budget')
                    if len(set(support)-blocked[0]) < settings.compute_batch:
                        return _compute_unavailable('insufficient_candidates')
                posterior = fit_posterior(state['sequences'], state['history'], rep, args)
                if checkpoints:
                    import torch
                    torch.save({'state_dict': posterior.model.state_dict(), 'history': state['history'],
                                'sequences': state['sequences'], 'seed': args.seed}, args.out_dir/'gp-checkpoint.pt')
                decision_context = DecisionContext(posterior, rep, tuple(state['sequences']), tuple(state['history']),
                    number, channel, blocked, args.seed+state['epoch']*100,
                    candidates=support, representers=support, settings=settings)
                try:
                    result = optimizer(decision_context, args)
                except TimeoutError:
                    if channel != 0:
                        raise
                    return _compute_unavailable('timeout')
                result['kernel_audit'] = dict(
                    model=fit_kernel_audit(rep, state['sequences'], state['history'], args.bo_components),
                    candidate_pool=kernel_usage(rep, support, args.bo_components),
                    selected_batch=kernel_usage(rep, result['selected_sequences'], args.bo_components))
                if settings.wet_override_until_q:
                    from tasks.minibinder.compute_protocol import protocol, PROTOCOLS
                    evidence = build_evidence(posterior, rep, current['candidates'], context['history'],
                        blocked=blocked[channel], candidate_version=current['candidate_version'],
                        model_version=state['model_version']+1, hit_kd_nm=settings.hit_kd_nm,
                        compute_unit=PROTOCOLS[protocol(args)]['unit'])
                    relative = f'research-decisions/{context["decision_id"]}-model-evidence.json'
                    atomic_json_write(args.out_dir/relative, evidence)
                    result['model_evidence'] = {k:v for k,v in evidence.items() if k != 'candidates'}
                    result['model_evidence'].update(candidate_table=dict(relative_path=relative,
                        sha256=canonical_sha256(evidence), path=candidate_table_path(canonical_sha256(evidence))), selected_predictions=[row for row in evidence['candidates']
                            if row['sequence'] in result['selected_sequences']])
                return result

            frozen = dict(context, candidate_version=current['candidate_version'],
                          history_digest=canonical_sha256(context['history']), model_version=state['model_version']+1)
            result = freeze_call('selection', frozen, select)
            # Full provenance/diagnostics stay host-side, only evidence.recommendation
            # is included in the main's next message.
            current['recommendation'] = result
            if channel == 0:
                current['compute_advice'] = recommendation(result, compute=True, settings=settings, horizon=horizon)
            current['phase'] = 'compute_review' if channel == 0 else 'wet_review'
            state['model_version'] += 1
            state['epoch'] += 1
            emit('research_gp_selection', round=number, channel=channel, candidate_version=current['candidate_version'],
                 kernel=result.get('kernel_audit'),
                 model_version=state['model_version'], selected_sequences=result['selected_sequences'],
                 kind='compute_advice' if channel == 0 else 'wet_recommendation',
                 unavailable_reason=result.get('unavailable_reason'),
                 mean_gain_hits=result.get('mean_gain_hits'), decision=result['decision'])
            save()
            if channel == 0:
                checkpoint(number, 'compute_advice')
            continue
        raise ValueError('unknown research runtime phase: '+phase)
    return dict(rounds=state['completed_rounds'], compute_attempts=state['compute_attempts'],
                target_review=state['target_review'],
                decision_version='one-step-quantitative-recommendation-hits-v1' if horizon == 'one_step' else VERSION,
                elapsed_s=state.get('completed_at', state['updated_at'])-state['started_at'])
