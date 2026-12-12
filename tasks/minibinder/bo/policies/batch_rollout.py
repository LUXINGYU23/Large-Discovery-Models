"""Shared finite-support C32 rollout used by diagnostics and the online runner."""
import math
import time
import numpy as np
import torch
from scipy.special import ndtri
from tasks.minibinder.bo.modeling.conditioning import GaussianState
from tasks.minibinder.bo.policies.rollout import trajectory
from tasks.minibinder.bo.modeling.representations import ALPHABET
from tasks.minibinder.bo.search.sequences import search
from tasks.minibinder.bo.policies.multi_fidelity import MultiFidelityValue
from tasks.minibinder.bo.modeling.gp import inputs
from tasks.minibinder.bo.settings import resolve, ExperimentSettings

def joint(posterior, rep, sequences, channels):
    with torch.no_grad():
        vectors=torch.stack([rep.hard(s) for s in sequences])
        query=inputs(vectors,torch.tensor(channels),vector=True)
        mu,cov=posterior.joint(query)
    a,b=mu.numpy(),cov.numpy()
    return a,(b+b.T)*.5


def factor(cov):
    for jitter in (0.,1e-10,1e-8,1e-6):
        try:return np.linalg.cholesky(cov+jitter*np.eye(len(cov))),jitter
        except np.linalg.LinAlgError:pass
    raise ArithmeticError('invalid joint posterior')


def kg_batch(posterior,rep,starts,blocked,args,seed):
    """One bounded search, then exact fixed-support KG with mean pending updates."""
    with torch.no_grad():
        v=torch.stack([rep.hard(s) for s in starts])
        mean,_=posterior.joint(inputs(v,2,vector=True))
        refs=[starts[i] for i in mean.argsort(descending=True,stable=True)[:16].tolist()]
        acq=MultiFidelityValue(posterior,'mfkg',0,torch.stack([rep.hard(s) for s in refs]),
                              integration=args.bo_mf_quadrature)
        ranking,diagnostics=search(acq,rep,starts,seed=seed+1,blocked=blocked,
                                  lengths=args.bo_search_lengths,optimizer=args.bo_acquisition_optimizer)
    candidates=[s for s,v in ranking]
    # Each query is a possible recommendation, plus the same 16 Q references.
    mu,cov=joint(posterior,rep,candidates+candidates+refs,[0]*len(candidates)+[2]*(len(candidates)+len(refs)))
    n=len(candidates); state=GaussianState(mu,cov)
    nodes,weights=np.polynomial.legendre.leggauss(args.bo_mf_quadrature)
    z=ndtri((nodes+1)/2);weights=weights/2
    chosen=[];records=[]
    from tasks.minibinder.bo.settings import resolve
    quota = resolve(args).compute_batch
    if n < quota:
        raise ValueError('not enough eligible computation candidates')
    for _ in range(quota):
        scores=[]
        for i in range(n):
            if i in chosen:scores.append(-np.inf);continue
            ids=np.r_[n+i,np.arange(2*n,len(mu))]
            qmu=state.mean[ids];slope=state.column(i)[ids]/math.sqrt(state.variance[i]+.04)
            score=float(np.dot(np.max(qmu[:,None]+slope[:,None]*z,axis=0),weights)-qmu.max())
            scores.append(max(0.,score))
        i=int(np.argmax(scores));chosen.append(i)
        records.append(dict(sequence=candidates[i],acquisition=scores[i]))
        state.condition(i,value=state.mean[i],noise=.2)
    return [candidates[i] for i in chosen],records,diagnostics,candidates


def representatives(posterior,rep,history,batch,proposals,args,seed,size=1024):
    """Nested, visible-only support: C roots, history, preference strata, new diversity."""
    rng=np.random.default_rng(seed)
    pool=list(dict.fromkeys(proposals+history+batch))
    while len(pool)<size*2:
        pool.append(''.join(rng.choice(list(ALPHABET),args.bo_search_lengths[len(pool)%len(args.bo_search_lengths)])))
    pool=list(dict.fromkeys(pool))
    muvals=[];ucbvals=[];hitvals=[]
    with torch.no_grad():
        for start in range(0,len(pool),64):
            v=torch.stack([rep.hard(s) for s in pool[start:start+64]])
            m,k=posterior.joint(inputs(v,2,vector=True));var=k.diagonal().clamp_min(1e-12)
            muvals.extend(m.tolist());ucbvals.extend((m+var.sqrt()).tolist())
            hitvals.extend(torch.special.ndtr((m-resolve(args).hit_pkd)/var.sqrt()).tolist())
    order=[np.argsort(-np.asarray(v),kind='stable') for v in (muvals,ucbvals,hitvals)]
    # All historical sequences are retained when they fit; otherwise retain most recent.
    out=list(dict.fromkeys(batch+history[-128:]))
    for j in range(64):
        for rank in order:
            s=pool[int(rank[j])]
            if s not in out:out.append(s)
    # Shuffle only the remaining visible support, independently of sampled oracle values.
    for i in rng.permutation(len(pool)):
        if pool[i] not in out:out.append(pool[i])
        if len(out)>=size:break
    return out[:size]


def build_problem(posterior,rep,support,batch,seen,number,args):
    n=len(support)
    mu,cov=joint(posterior,rep,support+support+batch,[1]*n+[2]*n+[0]*len(batch))
    chol,jitter=factor(cov)
    lookup={s:i for i,s in enumerate(support)}
    seen_ids={c:{lookup[s] for s in seen[c] if s in lookup} for c in (1,2)}
    return dict(mean=mu,covariance=cov,factor=chol,jitter=jitter,size=n,batch_size=len(batch),
                seen=seen_ids,number=number,group=args.bo_wet_group,final_policy=args.bo_final_policy,
                quantile=args.bo_pessimistic_quantile, settings=resolve(args))


def evaluate(problem,count,seed,deadline_seconds=60.,draws=None):
    """Paired complete future paths. Runtime bounded between matrix operations/paths."""
    started=time.monotonic();rng=np.random.default_rng(seed)
    settings=problem.get('settings', ExperimentSettings())
    n=problem['size'];k=problem['batch_size'];mu=problem['mean'];cov=problem['covariance']
    if draws is None:
        latent=mu+rng.standard_normal((count,len(mu)))@problem['factor'].T
        noise=rng.standard_normal((count,len(settings.rounds),n));cn=rng.standard_normal((count,k))
    else:latent,noise,cn=draws
    options=dict(seen=problem['seen'],group=problem['group'],final_policy=problem['final_policy'],
                 pessimistic_quantile=problem['quantile'], schedule=settings.rounds, hit_pkd=settings.hit_pkd)
    results=[]
    for index in range(count):
        if time.monotonic()-started>deadline_seconds:raise TimeoutError('rollout estimation exceeded 60 seconds; not zero gain')
        direct=GaussianState(mu,cov);after=direct.clone()
        for j in range(k):after.condition(2*n+j,value=latent[index,2*n+j]+.2*cn[index,j])
        a=trajectory(direct,latent[index],noise[index],n,problem['number'],**options)
        b=trajectory(after,latent[index],noise[index],n,problem['number'],**options)
        ah=sum(a['purified_hits_by_round'].values());bh=sum(b['purified_hits_by_round'].values())
        results.append(dict(index=index,gain_hits=bh-ah,gain_fraction=(bh-ah)/settings.purified_slots,
                            direct=a,computed=b))
    elapsed=time.monotonic()-started
    if elapsed>deadline_seconds:raise TimeoutError('rollout deadline exceeded')
    return results,elapsed



def _estimate_child(connection,problem,count,seed,deadline,draws):
    try:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):
            connection.send(('ok',evaluate(problem,count,seed,deadline,draws)))
    except BaseException as exc:
        connection.send(('error',type(exc).__name__+': '+str(exc)))
    finally:connection.close()


def bounded_evaluate(problem,count,seed,deadline_seconds=60.,draws=None):
    """Killable estimator: an overrun never blocks scheduled wet handoff."""
    import multiprocessing as mp
    started=time.monotonic()
    if deadline_seconds<=0:raise TimeoutError('joint posterior exhausted estimation deadline')
    ctx=mp.get_context('spawn');receive,send=ctx.Pipe(duplex=False)
    process=ctx.Process(target=_estimate_child,args=(send,problem,count,seed,deadline_seconds,draws))
    process.start();send.close()
    try:
        if not receive.poll(max(0.,deadline_seconds-(time.monotonic()-started))):
            raise TimeoutError('hard estimation deadline exceeded; performance failure, not zero gain')
        kind,result=receive.recv()
        if kind!='ok':raise RuntimeError(result)
        elapsed=time.monotonic()-started
        if elapsed>deadline_seconds:raise TimeoutError('hard estimation deadline exceeded')
        return result[0],elapsed
    finally:
        receive.close()
        process.join(timeout=.05)
        if process.is_alive():process.terminate();process.join(timeout=2)
        if process.is_alive():process.kill();process.join()


def nested_problem(master,size,draws):
    """Same sampled functions and noise at shared sites across support sizes."""
    m=master['size'];k=master['batch_size']
    ids=np.r_[np.arange(size),m+np.arange(size),2*m+np.arange(k)]
    p=dict(master,size=size,mean=master['mean'][ids],covariance=master['covariance'][np.ix_(ids,ids)],factor=None,
           seen={c:{i for i in seen if i<size} for c,seen in master['seen'].items()})
    latent,noise,cn=draws
    return p,(latent[:,ids],noise[:,:,:size],cn)
