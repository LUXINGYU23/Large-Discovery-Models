"""Resolved public experiment contract. Counts with different meanings stay independent."""
from dataclasses import dataclass, asdict
import math

from tasks.minibinder.core.schedule import Schedule, DEFAULT_ASSAYS, SLOTS, AFFINITY

DEFAULT_BRANCH_CANDIDATES = 128
DEFAULT_COMPUTE_BATCH = 32
DEFAULT_GROUP = 4
DEFAULT_ORACLES = 100
DEFAULT_HIT_KD_NM = 100.
DEFAULT_HIT_PKD = 9. - math.log10(DEFAULT_HIT_KD_NM)
DEFAULT_SUPPORT_SIZE = 512
DEFAULT_ROUNDS = tuple((a, SLOTS) for a in DEFAULT_ASSAYS)


def hit_objective(hit_kd_nm):
    """Shared public objective for GP, Agent and reporting; not an assay rule."""
    if not math.isfinite(hit_kd_nm) or hit_kd_nm <= 0:
        raise ValueError('hit Kd must be positive and finite')
    return dict(hit_kd_nm=float(hit_kd_nm), hit_pkd=9.-math.log10(hit_kd_nm),
                relation='le', unit='nM',
                objective='Maximize the total number of purified samples meeting the Kd threshold across all purified rounds.',
                instruction=f'A purified hit means Kd <= {hit_kd_nm:g} nM. This run objective overrides thresholds in inherited notes; it does not change assay detection limits or supernatant labels.')


@dataclass(frozen=True)
class ExperimentSettings:
    rounds: tuple = DEFAULT_ROUNDS
    branch_candidates: int = DEFAULT_BRANCH_CANDIDATES
    roles: tuple = ()
    compute_batch: int = DEFAULT_COMPUTE_BATCH
    group: int = DEFAULT_GROUP
    oracle_count: int = DEFAULT_ORACLES
    hit_kd_nm: float = DEFAULT_HIT_KD_NM
    gain_threshold_hits: float = .1
    support_size: int = DEFAULT_SUPPORT_SIZE
    wet_override_until_q: int = 0

    def __post_init__(self):
        if type(self.wet_override_until_q) is not int or self.wet_override_until_q < 0:
            raise ValueError('wet override threshold must be a nonnegative integer')
        if any(type(n) is not int or n < 1 for n in
               (self.branch_candidates, self.compute_batch, self.group, self.oracle_count, self.support_size)):
            raise ValueError('experiment counts must be positive integers')
        if self.oracle_count < 2 or not self.rounds or self.purified_slots < 1:
            raise ValueError('require at least two oracle paths and a quantitative schedule')
        if len(set(self.roles)) != len(self.roles) or any(a not in DEFAULT_ASSAYS or type(n) is not int or n < 1 for a,n in self.rounds):
            raise ValueError('invalid roles or scheduled quotas')
        if not math.isfinite(self.gain_threshold_hits) or self.gain_threshold_hits < 0:
            raise ValueError('gain threshold must be finite and nonnegative')
        if not math.isfinite(self.hit_kd_nm) or self.hit_kd_nm <= 0:
            raise ValueError('hit Kd must be positive and finite')

    @property
    def pool_size(self):
        return len(self.roles) * self.branch_candidates

    @property
    def purified_slots(self):
        return sum(n for a, n in self.rounds if a == AFFINITY)

    @property
    def hit_pkd(self):
        return 9. - math.log10(self.hit_kd_nm)

    def quota(self, number, channel):
        return self.compute_batch if channel == 0 else self.rounds[number-1][1]

    def public(self):
        fields = asdict(self)
        if not self.wet_override_until_q:
            fields.pop('wet_override_until_q')  # Preserve historical contracts when disabled.
        result = dict(fields, pool_size=self.pool_size, purified_slots=self.purified_slots,
                    hit_pkd=self.hit_pkd, authority='Host counts override quantities in research suggestions. '
                    'Each branch proposes branch_candidates; GP selects the scheduled assay quota.')
        if self.wet_override_until_q:
            result['authority'] += ' Main may replace wet lists only when the current wet_override permission allows it.'
        return result


def resolve(args, schedule=None):
    from tasks.minibinder.research.expander import ROLES
    existing = getattr(args, 'experiment_settings', None)
    if existing is not None and schedule is None:
        return existing
    def value(name, default):
        v = getattr(args, name, None)
        return default if v is None else v
    if schedule is None:
        schedule = Schedule.load(getattr(args, 'schedule', None), value('per_round', SLOTS))
    return ExperimentSettings(tuple(schedule.rounds), value('research_candidates_per_branch', DEFAULT_BRANCH_CANDIDATES),
        tuple(ROLES), value('bo_compute_batch_size', DEFAULT_COMPUTE_BATCH), value('bo_wet_group', DEFAULT_GROUP),
        value('batch_oracle_count', DEFAULT_ORACLES), value('bo_hit_kd_nm', DEFAULT_HIT_KD_NM),
        value('batch_gain_threshold_hits', .1), value('bo_rollout_support_size', DEFAULT_SUPPORT_SIZE),
        value('research_wet_override_until_q', 0))
