"""Paired small-data cases: sessions provide provenance, not split boundaries.

Sampling uses sequence identities and fixed seeds, never outcomes. C32 is a
subset of C64; B and Q histories are nested. Same-channel test identities are
excluded from that channel's training data. Cross-channel identity overlap is
allowed and explicitly reported.
"""
import collections
import json
from pathlib import Path

import numpy as np

from tasks.minibinder.repro.diagnostics.round_replay_data import normalized, digest
from tasks.minibinder.repro.diagnostics.kernel_benchmark import save


def make_cases(source, output, seeds=(42,43,44,45,46)):
    public = json.loads(Path(source).read_text(encoding='utf8'))
    audit = list(public.get('exclusions',[])); groups = collections.defaultdict(list)
    provenance = collections.defaultdict(list); records = {}
    for raw in public['measurements']:
        try:
            row = normalized(raw)
            if row is None:
                audit.append(dict(id=raw['id'],reason='failed or unavailable public measurement'))
                continue
        except (KeyError,ValueError,TypeError) as error:
            audit.append(dict(id=raw.get('id'),reason=str(error)));continue
        # Keep protocol metadata together with each unique deterministic replicate.
        key = (row['sequence'],row['channel'],row['protocol'],row['repeat_id'])
        provenance[key].append(dict(session=raw['session'],request=raw['id']))
        if key in records:
            if any(records[key].get(k)!=row.get(k) for k in ('value','lower','upper')):
                raise ValueError('conflicting public values for one measurement identity')
            continue
        row.update(protocol=raw['protocol'],round=raw['round'],session=raw['session'],
                   outcome='valid',state='SUCCEEDED',compute_score=raw.get('compute_score'))
        records[key] = row
    # Assay groups distinguish detection rules/noise and construct protocols.
    for row in records.values():
        groups[(row['channel'],digest(row['protocol']))].append(row)
    c_groups = [(key,rows) for key,rows in groups.items() if key[0]==0]
    b_groups = [(key,rows) for key,rows in groups.items() if key[0]==1]
    q_groups = [(key,rows) for key,rows in groups.items() if key[0]==2]

    def family(row):
        p=row['protocol'];c=p['config']
        return p['provider'],p['version'],c['fingerprint'],p.get('conditions'),c.get('affinity_weights_worst_to_best')

    def unique_sequences(rows):
        # Replicate choice is deterministic by ID, not favourable outcome.
        seen={}
        for r in sorted(rows,key=lambda r:r['id']):seen.setdefault(r['sequence'],r)
        return list(seen.values())

    cases = []; cohorts = []
    for bk,bb in b_groups:
        for qk,qq in q_groups:
            if family(bb[0]) != family(qq[0]):continue
            for ck,cc in c_groups:
                # Public scores must be from one installed ipSAE protocol;
                # different public compute protocols are separate cohorts.
                if cc[0]['protocol']['provider'] not in ('local.ipsae','local.structure'):continue
                if cc[0]['protocol'].get('conditions') != bb[0]['protocol'].get('conditions'):
                    audit.append(dict(compute_protocol=ck[1],reason='compute/assay conditions differ'))
                    continue
                B,Q,C = map(unique_sequences,(bb,qq,cc))
                cohort = digest([bk,qk,ck])[:12]
                if len(B)<96 or len(Q)<96:
                    audit.append(dict(cohort=cohort,reason='insufficient distinct sequences for full small-data design',
                                      B=len(B),Q=len(Q),C=len(C)))
                    continue
                cohorts.append(dict(id=cohort,B=len(B),Q=len(Q),C=len(C),
                                    protocols={'B':bb[0]['protocol'],'Q':qq[0]['protocol'],'C':cc[0]['protocol']}))
                for seed in seeds:
                    rng=np.random.default_rng(seed)
                    # Stable IDs before permutation make discovery/file order irrelevant.
                    def shuffled(rows):
                        ordered=sorted(rows,key=lambda r:r['sequence'])
                        return [ordered[i] for i in rng.permutation(len(ordered))]
                    cb=shuffled(C)[:64];bs=shuffled(B);qs=shuffled(Q)
                    # B1--B3 share a fixed 32-sequence test batch; their target
                    # training sets have 0/32/64 other sequences. Once evaluating
                    # Q, all 96 B identities may supply auxiliary observations.
                    btrain,btest=bs[:96],bs[64:96]
                    qtrain,qtest=qs[:64],qs[64:96]
                    for round_ in range(1,7):
                        nb=min(round_-1,3)*32; nq=max(0,round_-4)*32
                        train=cb+btrain[:nb]+qtrain[:nq]
                        test=btest if round_<=3 else qtest
                        # Pseudo-round describes data size, not a reconstructed
                        # real-session timeline. Supplying surrogate source rounds
                        # lets the shared manifest validator enforce stage counts.
                        mapped=[]
                        for r in train:
                            mapped.append(dict(r,actual_round=r['round'],round=0 if r['channel']==0 else
                                1 if r['channel']==1 else 4))
                        case_id=f'pooled-{cohort}-split{seed}'
                        cases.append(dict(session=case_id,round=round_,target_channel=1 if round_<=3 else 2,
                            cutoff=f'design:{cohort}:{seed}:stage{round_}',
                            evidence=str(Path(source).resolve()),visibility_basis='random_paired_small_data_design_not_temporal',
                            train=mapped,test=[dict(r,actual_round=r['round'],round=round_) for r in test],
                            known_sequences=sorted({r['sequence'] for r in train+test}),
                            frozen_sequences=[r['sequence'] for r in test]))
    payload=dict(version='paired-small-data-source-v1',episodes=cases,exclusions=audit,
                 sampling_seeds=list(seeds),cohorts=cohorts,
                 provenance=[dict(sequence=k[0],channel=k[1],protocol=k[2],replicate=k[3],sources=v) for k,v in provenance.items()])
    save(output,payload)
    return payload
