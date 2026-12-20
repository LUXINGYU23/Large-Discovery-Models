"""Orthogonal channel-model / sequence-kernel offline study.

Same source data, splits and readouts as kernel_benchmark. No Hub client.
Independent models use separate optimizers, kernels and variational posteriors.
Matched multi-scale ICM controls isolate LMC's component-specific correlations.
"""
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np
import torch

from tasks.minibinder.bo.modeling.composite import IntegerPower, LearnedMixture, ScaledProduct
from tasks.minibinder.bo.modeling.boss_ssk import BossPanelKernel
from tasks.minibinder.bo.modeling.gp import fit
from tasks.minibinder.bo.modeling.priors import probit_prior_mean
from tasks.minibinder.repro.diagnostics.kernel_benchmark import (
    METHODS, kernels_for, make_splits, save, scores, session_splits,
)

SEQUENCE_KERNELS = tuple(m.removesuffix('_icm') for m in METHODS if m.endswith('_icm'))
CHANNEL_MODELS = ('independent', 'icm', 'icm_ms2', 'lmc2', 'icm_ms3', 'lmc3')
VERSION = 'factorial-shared-base-integer-scales-v1'
MEANS = [.5, probit_prior_mean(.05), 5.5]
PRIOR = [[1,.15,.25],[.15,1,.7],[.25,.7,1]]
KINDS = ('gaussian','binary','quantitative')


def component_kernels(base, model):
    if model not in CHANNEL_MODELS:
        raise ValueError('unknown channel model')
    powers = [1,2,4][:int(model[-1])] if model[-1:] in ('2','3') else [1]
    components = [IntegerPower(base, p) for p in powers]
    if model.startswith('icm_ms'):
        return [LearnedMixture(components, [f'power_{p}' for p in powers])], powers
    return components, powers


def fit_models(rows, base_factory, model, sites, steps, seed=42):
    fitted=[]
    blocks=range(3) if model=='independent' else [None]
    for channel in blocks:
        torch.manual_seed(seed)
        base=base_factory()
        components,powers=component_kernels(base,model)
        selected=rows if channel is None else [[r[0],0,*r[2:]] for r in rows if r[1]==channel]
        trace=[]
        gp=fit(selected,len(components),steps,base_kernels=components,
               inducing_sites=torch.as_tensor(sites,dtype=torch.float64),
               channel_means=MEANS if channel is None else [MEANS[channel]],
               channel_kinds=KINDS if channel is None else [KINDS[channel]],
               prior_matrix=PRIOR if channel is None else [[1.]],loss_trace=trace)
        fitted.append(dict(channel=channel,gp=gp,base=base,components=components,powers=powers,loss=trace,
                           train_rows=len(selected),parameter_count=sum(p.numel() for p in gp.parameters())))
    return fitted


def predict_models(fitted, rows):
    means=np.empty(len(rows)); variances=np.empty(len(rows))
    with torch.no_grad():
        for f in fitted:
            ids=[i for i,r in enumerate(rows) if f['channel'] is None or r['channel']==f['channel']]
            for start in range(0,len(ids),128):
                part=ids[start:start+128]
                x=torch.tensor([[rows[i]['index'],rows[i]['channel'] if f['channel'] is None else 0]
                                for i in part],dtype=torch.float64)
                pred=f['gp'](x)
                means[part]=pred.mean.numpy();variances[part]=pred.variance.numpy()
    return means,variances


def fitted_record(f):
    base=f['base']
    return dict(channel=f['channel'],train_rows=f['train_rows'],parameter_count=f['parameter_count'],
        elbo_loss_trace=f['loss'],covariance=f['gp'].covariance_diagnostics(),
        sequence_weights=base.weights() if isinstance(base,(LearnedMixture,ScaledProduct)) else None,
        scale_weights=f['components'][0].weights() if isinstance(f['components'][0],LearnedMixture) else None,
        boss_hyperparameters=[k.hyperparameters_record() for k in base.modules() if isinstance(k,BossPanelKernel)])


def evaluate(args):
    root=Path(args.output)
    data_path=root/'dataset.json';data=json.loads(data_path.read_text(encoding='utf8'))
    feats=np.load(root/'features.npz');bert=np.load(root/'protbert.npy')
    splits,_=make_splits(data,feats['edit_distances'])
    mapping=session_splits(data)
    if args.split not in splits:raise ValueError(f'unknown split: {args.split}')
    if not math.isfinite(args.hit_threshold_nm) or args.hit_threshold_nm<=0:raise ValueError('invalid hit threshold')
    train_ids,test_ids=splits[args.split];session=mapping.get(args.split)
    train=[r for r in data['rows'] if r['index'] in train_ids]
    test=[r for r in data['rows'] if r['index'] in test_ids and
          (session is None or any(s['session']==session for s in r['sources']))]
    sites=np.random.default_rng(args.fit_seed).choice(sorted(train_ids),min(args.inducing,len(train_ids)),replace=False)
    rows=[[r['index'],r['channel'],math.nan if r['value'] is None else r['value'],
           -math.inf if r['lower'] is None else r['lower'],math.inf if r['upper'] is None else r['upper']] for r in train]
    torch.set_num_threads(args.threads)
    results=root/'factorial'/'results';results.mkdir(parents=True,exist_ok=True)
    for name in args.sequence_kernels:
        config=dict(version=VERSION,channel_model=args.channel_model,sequence_kernel=name,
                    powers=[1,2,4][:int(args.channel_model[-1])] if args.channel_model[-1:] in ('2','3') else [1],
                    shared_base_parameters=True,split=args.split,heldout_session=session,
                    steps=args.steps,inducing_per_channel=len(sites),seed=args.fit_seed,
                    hit_threshold_nm=args.hit_threshold_nm,means=MEANS,
                    correlation_prior=np.eye(3).tolist() if args.channel_model=='independent' else PRIOR,
                    compute_sd=.2,target_sd=.25,learning_rate=.035,
                    dataset_sha256=hashlib.sha256(data_path.read_bytes()).hexdigest())
        digest=hashlib.sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]
        dest=results/f'{args.split}-{args.channel_model}-{name}-{digest}.json'
        if dest.exists():continue
        started=time.perf_counter()
        def factory():return kernels_for(name+'_icm',feats,bert,train_ids,root)[0]
        fitted=fit_models(rows,factory,args.channel_model,sites,args.steps,args.fit_seed)
        means,variances=predict_models(fitted,test)
        result=dict(config=config,train_rows=len(train),test_rows=len(test),
            elapsed_s=time.perf_counter()-started,scores=scores(test,means,variances,9-math.log10(args.hit_threshold_nm)),
            models=[fitted_record(f) for f in fitted],
            posterior=[dict(index=r['index'],channel=r['channel'],mean=float(m),variance=float(v))
                       for r,m,v in zip(test,means,variances)])
        save(dest,result)
        print(json.dumps(dict(file=dest.name,elapsed_s=result['elapsed_s'],scores=result['scores'])),flush=True)
