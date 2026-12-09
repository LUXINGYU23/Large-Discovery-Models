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
