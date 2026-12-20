"""Optional wet-list authority: public evidence, strict validation and durable dispatch."""
import json
from types import SimpleNamespace

import pytest
import torch

from ldm_tts.harness import canonical_sha256
from ldm_tts.harness.validation import SubmissionIssues
from tasks.minibinder.bo.settings import ExperimentSettings, resolve
from tasks.minibinder.bo.runtime import research as runtime
from tasks.minibinder.core.schedule import Schedule, FAST, AFFINITY
from tasks.minibinder.research.harness import allowed_actions, action_contract, validate_action, action_validation
from tasks.minibinder.research.model_evidence import observation_summary, override_permission, build_evidence
from tasks.minibinder.simulation.research import FixtureResearcher
from tasks.minibinder.ldm_task.procedure import parse_args
from test_minibinder_research import options
from test_minibinder_online_batch import Hub, sequence


def q_record(i, relation='eq', status='valid'):
    kd = dict(relation=relation, unit='nM', **(
        dict(lower=3.16, upper=10) if relation == 'interval' else dict(value=10)))
    return dict(record_id=f'q{i}', sequence=sequence(i), round=4,
                evaluation=AFFINITY, status=status, measurement=dict(kd=kd))


def permit(history=(), threshold=32):
    return override_permission(history, threshold,
        candidates=[dict(candidate_id=f'c{i}', sequence=sequence(i)) for i in range(40)],
        blocked={sequence(39)}, quota=32, candidate_version='pool-v1', model_version=2)


def answer(**changes):
    return dict(dict(action='override_wet', reason='Prefer screened candidates while Q is scarce.',
                     candidate_ids=[f'c{i}' for i in range(32)], candidate_version='pool-v1', model_version=2), **changes)


def test_single_flag_and_default_contract(tmp_path):
    args = options(tmp_path)
    assert args.research_wet_override_until_q == 0
    assert 'wet_override_until_q' not in resolve(args).public()
    args.research_wet_override_until_q = 32
    args.experiment_settings = None
    assert resolve(args).public()['wet_override_until_q'] == 32
    assert 'override_wet' not in action_contract('wet_review').payload_schema['properties']['action']['enum']
    assert len({action_contract(p, override_enabled=True).sha256 for p in
                ('target_review', 'plan', 'compute_review', 'wet_review')}) == 1
    with pytest.raises(ValueError):
        ExperimentSettings(wet_override_until_q=-1)
    with pytest.raises(SystemExit):
        parse_args(['--backend', 'mock', '--research-wet-override-until-q', '32'])
    from ldm_tts.cli.runner import load_config, build_plan, apply_override
    from pathlib import Path
    path = Path('config/minibinder/research.yaml')
    config = load_config(path)
    apply_override(config, 'args.research-wet-override-until-q=32')
    apply_override(config, 'args.backend=mock')
    apply_override(config, 'args.research-driver=fixture')
    argv = build_plan(config, path)['argv']
    assert argv[argv.index('--research-wet-override-until-q')+1] == '32'
    assert parse_args(argv[argv.index('--method'):]).research_wet_override_until_q == 32


@pytest.mark.parametrize('count,allowed', [(0,True),(31,True),(32,False),(33,False)])
def test_permission_boundary_counts_censored_and_deduplicates(count, allowed):
    rows = [q_record(i, ('eq','le','ge','interval')[i%4]) for i in range(count)]
    rows += [q_record(100, status='qc_failed'), q_record(101, status='expression_failed')]
    if count:
        rows += [rows[0]]  # replayed record is not a new observation
    info = permit(rows)
    assert info['valid_q'] == count and info['allowed'] is allowed
    assert observation_summary(rows)['Q']['failed'] == 2
    assert 'c39' not in info['eligible_candidate_ids']
    assert ('override_wet' in allowed_actions('wet_review', wet_override=info)) is allowed
    assert 'override_wet' not in allowed_actions('compute_review', wet_override=info)
    assert not permit(rows, 0)['allowed']
    # Lowering the parameter changes the boundary, no other gate needs editing.
    assert not permit([q_record(i) for i in range(4)], 4)['allowed']


def test_validation_reports_all_errors_and_forbids_compute_override():
    assert validate_action(answer(), 'wet_review', wet_override=permit()) == answer()
    invalid = answer(candidate_ids=['c0','c0','c39',{},'unknown'], candidate_version='old', model_version=True)
    validation = action_validation(invalid, 'wet_review', wet_override=permit())
    assert validation.decision == 'retry'
    with pytest.raises(SubmissionIssues) as caught:
        validate_action(invalid, 'wet_review', wet_override=permit())
    assert validation.errors == caught.value.errors
    codes = {e.code for e in validation.errors}
    assert {'wrong_count','stale_model_or_candidates','duplicate_candidate','ineligible_candidate'} <= codes
    assert any('Row 3' in e.message for e in validation.errors)
    for phase, permission in [('compute_review', permit()), ('wet_review', permit([q_record(i) for i in range(32)]))]:
        with pytest.raises(SubmissionIssues):
            validate_action(answer(), phase, wet_override=permission)
    with pytest.raises(SubmissionIssues):
        validate_action(answer(reason=''), 'wet_review', wet_override=permit())


@pytest.mark.parametrize('components', [1,2])
def test_real_gp_evidence_is_pre_fantasy_public_and_in_correct_units(tmp_path, components):
    from tasks.minibinder.bo.modeling.representations import SequenceRepresentation
    from tasks.minibinder.bo.modeling.posterior import ConditionalPosterior
    from tasks.minibinder.bo.runtime.batch import fit_posterior
    args = options(tmp_path)
    args.bo_components = components
    args.bo_hit_kd_nm = 10
    rep = SequenceRepresentation(args.bo_kernel, None, args.model_cache, args.encoder_device)
    candidates = [dict(candidate_id=f'c{i}', sequence=sequence(i)) for i in range(5)]
    posterior = fit_posterior([c['sequence'] for c in candidates], [], rep, args)
    original = {k:v.clone() for k,v in posterior.model.state_dict().items()}
    value = build_evidence(posterior, rep, candidates, [], blocked={sequence(1)},
                           candidate_version='v', model_version=1, hit_kd_nm=10)
    pred = value['candidates'][0]['predictions']
    assert pred['B']['positive_probability'] == pytest.approx(.05)
    assert pred['Q']['mean'] == 5.5
    assert pred['Q']['variance'] == pytest.approx(1)
    assert pred['Q']['hit_probability'] == pytest.approx(.0062096653)
    assert pred['Q']['kd_median_nm'] == pytest.approx(3162.27766)
    assert not value['candidates'][1]['eligible']
    assert value['data_summary']['Q']['valid'] == 0
    assert all(c['prior_fixed_scale_channels'] == [0,1,2] for c in value['covariance']['components'])
    for key, tensor in posterior.model.state_dict().items():
        torch.testing.assert_close(tensor, original[key])
    assert all(word not in json.dumps(value).lower() for word in ('prodigy','oracle','hidden'))
    with pytest.raises(TypeError, match='pre-fantasy'):
        build_evidence(ConditionalPosterior(posterior), rep, candidates, [], blocked=set(),
                       candidate_version='v', model_version=1, hit_kd_nm=10)


@pytest.mark.parametrize('name', ['research', 'research_one_step'])
@pytest.mark.parametrize('threshold', [0,32])
def test_standard_entry_records_optional_gate(name, threshold, capsys):
    from pathlib import Path
    from ldm_tts.cli.runner import load_config, apply_override, build_plan
    from tasks.minibinder.bo.runtime.runner import run_campaign
    path = Path(f'config/minibinder/{name}.yaml')
    config = load_config(path)
    for item in ('args.backend=mock', 'args.research-driver=fixture', 'args.dry-run=true',
                 f'args.research-wet-override-until-q={threshold}'):
        apply_override(config, item)
    argv = build_plan(config, path)['argv']
    args = parse_args(argv[argv.index('--method'):])
    assert run_campaign(args) == 0
    settings = json.loads(capsys.readouterr().out)
    assert settings.get('research_wet_override_until_q', 0) == threshold


@pytest.mark.parametrize('horizon', ['remaining_rounds','one_step'])
def test_six_round_authority_expiry_and_frozen_override_resume(tmp_path, monkeypatch, horizon):
    args = options(tmp_path)
    args.research_wet_override_until_q = 32
    args.bo_acquisition_horizon = horizon
    args.compute_ceiling = 0
    monkeypatch.setattr(runtime, 'fit_posterior', lambda *a: object())
    def evidence(posterior, rep, candidates, history, **kw):
        return dict(candidate_version=kw['candidate_version'], model_version=kw['model_version'],
                    data_summary=observation_summary(history), candidates=candidates)
    monkeypatch.setattr(runtime, 'build_evidence', evidence)
    contexts = []
    class Agent(FixtureResearcher):
        def decide(self, c):
            contexts.append(c)
            if c['phase'] == 'wet_review':
                permission = c['wet_override']
                assert permission['allowed'] == (c['round'] <= 4)
                table = c['recommendation']['model_evidence']['candidate_table']
                saved = json.loads((tmp_path/table['relative_path']).read_text())
                assert canonical_sha256(saved) == table['sha256']
                if permission['allowed']:
                    return dict(action='override_wet', reason='Prioritize a different eligible subset.',
                        candidate_ids=permission['eligible_candidate_ids'][32:64],
                        candidate_version=permission['candidate_version'], model_version=permission['model_version'])
            return super().decide(c)
    def select(ctx, args):
        eligible = [s for s in ctx.candidates if s not in ctx.seen[ctx.channel]]
        return dict(selected_sequences=eligible[:32], decision='advisory', confirmed=True, mean_gain_hits=0.)
    hub = Hub()  # crashes after partial first batch ingestion
    schedule = Schedule(((FAST,32),)*3+((AFFINITY,32),)*3)
    researcher = Agent(42)
    with pytest.raises(ConnectionError):
        runtime.run(args, schedule, [], hub, researcher=researcher, optimizer=select)
    state = json.loads((tmp_path/'research-progress.json').read_text())
    frozen = state['current']['pending_wet']['sequences']
    result = runtime.run(args, schedule, [], hub, researcher=researcher, optimizer=select)
    assert [r['sequence'] for r in result['rounds'][0]['wet']] == frozen
    assert len(hub.jobs) == 192 and result['compute_attempts'] == 0
    assert [len(r['wet']) for r in result['rounds']] == [32]*6
    assert [c['wet_override']['valid_q'] for c in contexts if c['phase']=='wet_review'] == [0,0,0,0,32,64]
    for r in result['rounds']:
        review = next(d for d in r['decisions'] if d['phase']=='wet_review')
        actual = [v['sequence'] for v in r['wet']]
        assert actual == review['final_sequences']
        assert (actual != review['gp_selected_sequences']) == (r['round'] <= 4)
        assert review['model_evidence']['candidate_table']
    calls = len(contexts), hub.count
    runtime.run(args, schedule, [], hub, researcher=researcher, optimizer=select)
    assert (len(contexts), hub.count) == calls
    args.research_wet_override_until_q = 64
    with pytest.raises(ValueError, match='identity changed'):
        runtime.run(args, schedule, [], hub, researcher=researcher, optimizer=select)


def test_harness_stages_guest_resource_and_validates_override(tmp_path, monkeypatch):
    from tasks.minibinder.research import harness as h
    args = options(tmp_path)
    args.experiment_settings = None
    args.research_wet_override_until_q = 32
    args.agent_profile = tmp_path/'provider.json'
    args.agent_profile.write_text(json.dumps(dict(research_task=dict(target='IL7RA', description='Design binders.'),
        max_provider_calls=100, wall_time_seconds=3600, turn_seconds=180,
        base_url='https://provider.invalid/v1', model='fixture', thinking='off', max_output_tokens=4096,
        sidecar_image='fixture', cache_root=str(tmp_path/'cache'),
        guest_runtime=dict(image_ref='ldm/minibinder:0123456789ab', recipe_sha256='1'*64,
                           rootfs_size='4G', install_policy='session_overlay'))))
    monkeypatch.setattr(h, 'credential', lambda _: 'test-only')
    captured = {}
    def command(root, image, **kwargs):
        captured['mounts'] = kwargs['mounts']
        return ['unused-test-command']
    monkeypatch.setattr(h, 'pi_sidecar_command', command)
    evidence = dict(candidates=[dict(candidate_id=f'c{i}', sequence=sequence(i)) for i in range(40)])
    digest = canonical_sha256(evidence)
    path = tmp_path/'research-decisions/evidence.json'
    path.parent.mkdir()
    path.write_text(json.dumps(evidence))
    class Client:
        def __init__(self, command, **kw):
            self.config = kw['config']
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def run_turn(self, turns, **kw):
            context = json.loads(turns[0].message)
            assert 'override_wet' in context['allowed_actions']
            assert not any(m[1] == '/task_gp_evidence' for m in captured['mounts'])
            root = researcher.root/'tree/main'
            public = json.loads((root/'public-context.json').read_text())
            table = public['recommendation']['model_evidence']['candidate_table']
            assert table['path'] == f'/workspace/.ldm-resources/model-evidence/{digest}.json'
            host = root/'sessions/main_research/workspace'/table['path'].removeprefix('/workspace/')
            assert json.loads(host.read_text()) == evidence
            assert 'override_wet' in self.config.submission_contract.payload_schema['properties']['action']['enum']
            assert kw['submission_validator'](SimpleNamespace(submission=answer())).decision == 'accept'
            assert kw['submission_validator'](SimpleNamespace(submission=answer(candidate_ids=['bad']))).decision == 'retry'
            return [SimpleNamespace(submission_status='accepted', submission=answer())]
    monkeypatch.setattr(h, 'HarnessClient', Client)
    researcher = h.PiResearcher(args)
    context = dict(decision_id='test', epoch=1, round=4, phase='wet_review', history=[], wet_override=permit(),
        recommendation=dict(model_evidence=dict(candidate_table=dict(relative_path='research-decisions/evidence.json',
            sha256=digest, path=f'/task_gp_evidence/{digest}.json'))))
    assert researcher.decide(context) == answer()
    # The saved caller context is immutable; legacy paths are translated only
    # in the live tool response. Resume publishes the same hashed resource.
    assert context['recommendation']['model_evidence']['candidate_table']['path'].startswith('/task_gp_evidence/')
    assert researcher.decide(context) == answer()
    instructions = (researcher.root/'tree/main/main-research.md').read_text()
    assert 'wet_override.allowed' in instructions
    # The mounting boundary rejects tampered evidence before starting any guest.
    path.write_text('{}')
    with pytest.raises(ValueError, match='digest mismatch'):
        researcher.client(researcher.root/'tree/main', researcher.main_profiles(researcher.root/'tree/main'),
                          h.action_contract('wet_review', override_enabled=True), public_context=context)
