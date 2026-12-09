import json
from pathlib import Path

import numpy as np
import pytest
from ldm_tts.contracts import CandidateRejection, RawProposal

from ldm_rl.cases.adapter import CaseAdapter
from ldm_rl.cases.config import load_case
from ldm_rl.cases.d609.plugin import D609Domain, D609Encoder
from ldm_rl.cases.scorer import ScorerInfraError

CASE = Path(__file__).parents[1] / 'src/ldm_rl/cases/d609/case.yaml'


def test_domain_encoder_and_strict_json():
    domain = D609Domain()
    raw = '{"peptide_11":"ARNDQEGHILK"}'
    c = domain.admit(RawProposal(raw, 'test'))
    assert domain.native_files(c.payload) == {'candidate.json': raw.encode()}
    assert len(D609Encoder().encode(c).values) == 236
    for bad in ('{"peptide_11":"arndqeghilk"}', '{"peptide_11":"ARNDQEGHILK","x":1}',
                '{"peptide_11":"ARNDQEGHILK","peptide_11":"ARNDQEGHILK"}',
                '{"peptide_11":NaN}', '[]'):
        assert isinstance(domain.admit(RawProposal(bad, 'test')), CandidateRejection)


def test_public_bundle_and_independent_task(tmp_path):
    case = load_case(CASE)
    adapter = CaseAdapter(case)
    assert adapter.task_spec(bo_pool_size=16, seed=1).surrogate.dimension == 236
    root = adapter.r0_snapshot(tmp_path / 'r0') / 'visible'
    public = '\n'.join(p.read_text() for p in root.rglob('*') if p.is_file()).lower()
    for token in ('pmi', 'pdiq', 'comparator', 'anchor', 'chain-b'):
        assert token not in public
    for path in (root / 'public').glob('*.pdb'):
        assert all(line[21] == 'A' for line in path.read_text().splitlines()
                   if line.startswith(('ATOM  ', 'HETATM')))


def test_scorer_success_invalid_timeout_and_infra():
    case = load_case(CASE)

    class Scorer:
        mode = 'succeeded'

        def descriptor(self, image):
            return {'runner': 'test', 'image': image}

        def run(self, image, mounts, argv, seconds, env):
            assert json.loads(mounts[0][0].read_text()) == {'peptide_11': 'ARNDQEGHILK'}
            assert env['OPENMM_CPU_THREADS'] == '1' and argv[-1] == '/output/report.json'
            if self.mode == 'timeout':
                raise TimeoutError('timeout')
            if self.mode == 'infra':
                raise ScorerInfraError('unavailable')
            (mounts[1][0] / 'report.json').write_text(json.dumps(
                {'status': self.mode, 'metrics': {'objective': -5., 'secret': 1}, 'reward': 0}))
            return 0

    scorer = Scorer()
    adapter = CaseAdapter(case, scorer)
    candidate = {'peptide_11': 'ARNDQEGHILK'}
    public, receipt = adapter.evaluate(candidate)
    assert public['metrics'] == {'objective': -5.} and receipt['reward'] == 0
    scorer.mode = 'invalid'
    assert adapter.evaluate(candidate)[0]['reason'] == 'invalid_candidate'
    scorer.mode = 'timeout'
    assert adapter.evaluate(candidate)[0]['reason'] == 'timeout'
    scorer.mode = 'infra'
    with pytest.raises(ScorerInfraError):
        adapter.evaluate(candidate)


def test_snapshot_is_on_utility_scale():
    adapter = CaseAdapter(load_case(CASE))
    records = [{'candidate': {'peptide_11': s}, 'status': 'succeeded', 'metrics': {'objective': y}}
               for s, y in [('ARNDQEGHILK', -2.), ('ARNDQEGHILA', -4.), ('ARNDQEGHILG', -3.)]]
    adapter.fit_gp(records)
    snapshot = adapter.gp_snapshot()
    assert snapshot['available'] and np.isclose(snapshot['target_mean'], 3.)


def test_fake_peptides_obey_public_guardrails():
    from ldm_rl.testing.fake_campaign import d609_peptide

    spec = json.loads((CASE.parent / 'public/public_spec.json').read_text())
    limits = spec['developability_guardrails']
    # Independent Kyte-Doolittle values for the generator's alphabet.
    kd = {'G': -0.4, 'N': -3.5, 'Q': -3.5, 'S': -0.8, 'T': -0.7}
    peptides = [d609_peptide(i) for i in range(128)]
    assert len(set(peptides)) == 128
    for seq in peptides:
        assert len(seq) == limits['exact_length']
        assert set(seq) <= set(spec['allowed_amino_acids'])
        assert not set(seq) & set(limits['excluded_amino_acids'])
        charge = sum(seq.count(aa) for aa in 'KR') - sum(seq.count(aa) for aa in 'DE')
        assert limits['net_charge_pH74_range'][0] <= charge <= limits['net_charge_pH74_range'][1]
        assert sum(kd[aa] for aa in seq) / len(seq) <= limits['max_kyte_doolittle_gravy']
        assert sum(seq.count(aa) for aa in 'FWY') <= limits['max_aromatic_count_FWY']
        runs = ''.join('H' if aa in 'ILVFWYM' else ' ' for aa in seq).split()
        assert max(map(len, runs), default=0) <= limits['max_consecutive_hydrophobic_ILVFWYM']


def test_checkpoint_only_export_resolves_d609_and_legacy_case(tmp_path):
    from ldm_rl.snapshot.export_snapshots import export_snapshots

    run = tmp_path / 'external'
    run.mkdir()
    observations = []
    for i, seq in enumerate(('SSSSSSSSSSS', 'TSSSSSSSSSS')):
        candidate = D609Domain().admit(RawProposal(json.dumps({'peptide_11': seq}), 'test'))
        observations.append({'round_idx': 0,
                             'candidate': {'canonical_key': candidate.canonical_key, 'payload': candidate.payload},
                             'evaluation': {'status': 'succeeded', 'metrics': {'objective': -float(i + 1)}}})
    checkpoint = {'task': 'd609', 'state': {'next_round': 1, 'observations': observations}}
    (run / 'checkpoint.json').write_text(json.dumps(checkpoint))
    out = tmp_path / 'data'
    assert export_snapshots(run, out) == ['d609/external/r1']
    snapshot = out / 'snapshots/d609/external/r1'
    assert json.loads((snapshot / 'private/gp.json').read_text())['available']
    assert json.loads((snapshot / 'meta.json').read_text())['case_id'] == 'd609'
    checkpoint = {'task': 'discovery_d085', 'state': {'next_round': 0, 'observations': []}}
    (run / 'checkpoint.json').write_text(json.dumps(checkpoint))
    assert export_snapshots(run, tmp_path / 'legacy') == []


def test_task_spec_records_actual_selector_seed():
    adapter = CaseAdapter(load_case(CASE))
    spec = adapter.task_spec(bo_pool_size=16, seed=7)
    assert adapter.selector.seed == 0
    assert spec.acquisition.parameters['seed'] == adapter.selector.seed


def test_nonzero_scorer_preserves_private_report():
    class Scorer:
        report = {'status': 'failed', 'metrics': {}, 'error': 'private detail'}

        def descriptor(self, image):
            return {'runner': 'test', 'image': image}

        def run(self, image, mounts, argv, seconds, env):
            if self.report is not None:
                (mounts[1][0] / 'report.json').write_text(json.dumps(self.report))
            return 1

    scorer = Scorer()
    adapter = CaseAdapter(load_case(CASE), scorer)
    payload = {'peptide_11': 'SSSSSSSSSSS'}
    public, private = adapter.evaluate(payload)
    assert public == {'status': 'failed', 'reason': 'scorer_failed', 'metrics': {}}
    assert private['error'] == 'private detail' and private['scorer_exit_code'] == 1
    scorer.report = {'status': 'invalid', 'metrics': {}, 'error': 'invalid detail'}
    public, private = adapter.evaluate(payload)
    assert public['reason'] == 'invalid_candidate' and private['error'] == 'invalid detail'
    scorer.report = {'status': 'succeeded', 'metrics': {'objective': -5}}
    assert adapter.evaluate(payload)[0]['status'] == 'failed'
    scorer.report = None
    assert 'scorer exited 1' in adapter.evaluate(payload)[1]['error']


@pytest.mark.parametrize('damage', ['empty_calls', 'duplicate_reward', 'invalid_measured'])
def test_smoke_verifier_rejects_incomplete_outputs(tmp_path, monkeypatch, damage):
    import sys
    from types import SimpleNamespace

    import ldm_rl.providers.config as providers_config
    import ldm_rl.scheduler.backend as scheduler_backend

    root = tmp_path / 'data'
    snapshot = 'd609/run/r1'
    run = root / 'campaigns/d609/pipeline'
    run.mkdir(parents=True)
    (run / 'checkpoint.json').write_text(json.dumps({'state': {'next_round': 2}}))
    (run / 'run.json').write_text(json.dumps({'tool_backend': 'remote'}))
    tree = root / 'tts_export/d609/pipeline'
    tree.mkdir(parents=True)
    for name in ('nodes', 'calls', 'leaves', 'rounds'):
        (tree / f'{name}.jsonl').touch()
    index = tmp_path / 'snapshots.jsonl'
    index.write_text(json.dumps({'snapshot_id': snapshot}) + '\n')
    episode_ids = []
    for i in range(2):
        episode = root / 'episodes/pipeline' / snapshot / 'g0' / f'p{i}-a0'
        episode.mkdir(parents=True)
        episode_id = str(episode.relative_to(root))
        episode_ids.append(episode_id)
        (episode / 'record.json').write_text(json.dumps(
            {'episode_id': episode_id, 'status': 'ok', 'execution': {'runner': 'sandbox'}}))
        (episode / 'calls.jsonl').write_text('{}\n')
    group = root / 'groups/pipeline' / snapshot / 'g0'
    group.mkdir(parents=True)
    (group / 'close.json').write_text(json.dumps(
        {'status': 'complete', 'scorer': {'runner': 'sandbox'}, 'Y_t': {'candidate': 2.}}))
    rewards = [{'episode_id': episode, 'snapshot_id': snapshot, 'type': kind, 'status': 'ok',
                'value': 0.5, 'incumbent': 1.} for kind in ('qei_single', 'qei_marginal', 'measured_attribution')
               for episode in episode_ids]
    reward_path = root / 'rewards/pipeline.jsonl'
    reward_path.parent.mkdir()
    write_rewards = lambda: reward_path.write_text(''.join(json.dumps(row) + '\n' for row in rewards))
    write_rewards()
    monkeypatch.setattr(providers_config, 'load_deploy', lambda path: {})
    monkeypatch.setattr(scheduler_backend, 'build_backend',
                        lambda config: SimpleNamespace(execution=SimpleNamespace(scorer='sandbox')))
    monkeypatch.setattr(sys, 'argv', ['verify', str(root), str(index), str(tmp_path / 'deploy.yaml'), 'd609'])
    script = (Path(__file__).parents[1] / 'scripts/smoke_cloud.sh').read_text()
    verifier = script.split('"$case_id" <<\'PY\'\n', 1)[1].split('\nPY\n', 1)[0]
    exec(compile(verifier, 'smoke_cloud.sh', 'exec'), {})
    if damage == 'empty_calls':
        (root / episode_ids[0] / 'calls.jsonl').write_text('')
    elif damage == 'duplicate_reward':
        rewards[1]['episode_id'] = episode_ids[0]
        write_rewards()
    else:
        for row in rewards:
            if row['type'] == 'measured_attribution':
                row['status'] = 'no_measurement'
        write_rewards()
    with pytest.raises(AssertionError):
        exec(compile(verifier, 'smoke_cloud.sh', 'exec'), {})
