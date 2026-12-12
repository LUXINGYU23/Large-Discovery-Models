"""Explicit offline fixtures. Never used as a replacement for a failed Pi turn."""
import json
import time
from pathlib import Path

from ldm_tts.engine.run_store import atomic_json_write
from ldm_tts.harness import canonical_sha256
from tasks.minibinder.research.expander import ROLES, validate_candidates
from tasks.minibinder.bo.settings import DEFAULT_BRANCH_CANDIDATES
from tasks.minibinder.simulation.world import random_families


class FixtureResearcher:
    def __init__(self, seed, per_branch=DEFAULT_BRANCH_CANDIDATES):
        self.seed, self.per_branch = seed, per_branch

    def decide(self, context):
        if context['phase'] == 'target_review':
            return dict(action='submit_target_review', reason='offline fixture',
                        review=dict(status='unavailable', facts=[], data=[], hypotheses=[]))
        if context['phase'] == 'plan':
            action = 'prepare_pool'
        elif context['phase'] == 'compute_review':
            # Exercise main override: fixture deliberately accepts negative advice.
            action = 'execute_compute' if context['recommendation']['executable'] else 'skip_compute'
        else:
            action = 'accept_wet'
        return dict(action=action, reason='offline controller fixture; not an LLM result')

    def expand(self, context):
        rows = random_families(self.seed+context['expansion_index']*101, self.per_branch*len(ROLES), rounds=1)
        items = []
        for branch, role in enumerate(ROLES):
            candidates = [dict(sequence=r.sequence, parent_sequence=None, hypothesis_id=role,
                modification='fixture candidate', evidence='protocol test', artifact_refs=[])
                for r in rows[branch*self.per_branch:(branch+1)*self.per_branch]]
            items.extend(dict(r, branch=role) for r in validate_candidates(candidates, count=self.per_branch,
                blocked=set(context['excluded']) | {v['sequence'] for v in items}))
        return items


class DurableMockFeedback:
    """Local evaluation adapter with the same submission/recovery contract as Hub."""
    def __init__(self, oracle, directory):
        self.oracle = oracle
        self.path = Path(directory)/'mock-evaluation-jobs.json'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.jobs = json.loads(self.path.read_text()) if self.path.exists() else {}
        self.receipts = []

    def save(self):
        for attempt in range(6):
            try:
                atomic_json_write(self.path, self.jobs)
                return
            except PermissionError:
                if attempt == 5:
                    raise
                time.sleep(.05*(attempt+1))

    def begin_round(self, number):
        self.number = number

    def submit(self, sequence, evaluation):
        key = canonical_sha256([sequence, evaluation, self.number])
        if key not in self.jobs:
            self.jobs[key] = dict(sequence=sequence, evaluation=evaluation, round=self.number)
            self.save()
        return key

    def collect(self, key, sequence, evaluation):
        row = self.jobs[key]
        if row['sequence'] != sequence or row['evaluation'] != evaluation:
            raise ValueError('mock evaluation identity mismatch')
        if 'value' not in row:
            row['value'] = self.oracle.compute(sequence) if evaluation == 'compute.score' else self.oracle.measurement(sequence, evaluation)
            self.save()
        if not any(r['id'] == key for r in self.receipts):
            self.receipts.append(dict(id=key, source='mock', outcome='valid', **row))
        return row['value']
