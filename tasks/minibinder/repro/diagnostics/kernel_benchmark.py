"""Offline kernel comparison on public C/B/Q receipts; never creates a client.

Run prepare, features, then evaluate. Identical deterministic simulator receipts
are counted once across sessions. Split entire sequences or sequence clusters,
all channels together. Every complete session rotates through held-out testing;
an explicitly reserved session remains available only for historical protocols.
"""
import argparse
import collections
import hashlib
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform, cdist
from scipy.special import ndtr, log_ndtr
from scipy.stats import spearmanr

from tasks.minibinder.bo.modeling.composite import PanelSimilarity, LearnedMixture, ScaledProduct
from tasks.minibinder.bo.modeling.boss_ssk import BossPanelKernel, gram_orders
from tasks.minibinder.bo.modeling.gp import fit, inputs
from tasks.minibinder.bo.modeling.kernels import SequenceKernel
from tasks.minibinder.bo.modeling.priors import probit_prior_mean
from tasks.minibinder.bo.modeling.observations import assay_history_row

METHODS = ("kmer_icm", "kmer_radial_icm", "gap_icm", "ssk05_icm", "ssk09_icm",
           "splitssk05_icm", "splitssk09_icm", "hamming_icm", "protbert_icm",
           "protbert_matern_icm", "mixture_icm", "product_icm", "mixture_lmc")
PARTS = ("kmer", "ssk05", "splitssk05", "hamming", "protbert")
GATED_SUBSETS = {
    "gated_kmer_splitssk_protbert": ("kmer", "splitssk05", "protbert"),
    "gated_kmer_splitssk": ("kmer", "splitssk05"),
    "gated_kmer_protbert": ("kmer", "protbert"),
    "gated_splitssk_protbert": ("splitssk05", "protbert"),
    "gated_no_full_ssk": ("kmer", "splitssk05", "hamming", "protbert"),
    "gated_no_hamming": ("kmer", "ssk05", "splitssk05", "protbert"),
}


def experiment_factors(method):
    """Describe both axes; historical method identifiers are not kernel names."""
    if method not in METHODS:
        raise ValueError(f"unknown benchmark configuration: {method}")
    if method == "mixture_lmc":
        return dict(channel_model="lmc", lmc_components=len(PARTS),
                    sequence_kernel="heterogeneous_component_basis",
                    component_kernels=list(PARTS),
                    comparison_group="additional_heterogeneous_lmc_configuration")
    kernel = method.removesuffix("_icm")
    return dict(channel_model="icm", lmc_components=1,
                sequence_kernel=kernel,
                component_kernels=list(PARTS) if kernel in ("mixture", "product") else [kernel],
                comparison_group="sequence_kernel_with_fixed_icm")


def save(path, obj):
    path=Path(path)
    tmp=path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def prepare(args):
    rows, excluded, scopes = {}, collections.Counter(), set()

    def add(seq, channel, value, low, high, session, round_, protocol):
        value = float(value) if value is not None and math.isfinite(value) else None
        low = float(low) if low is not None and math.isfinite(low) else None
        high = float(high) if high is not None and math.isfinite(high) else None
        key = (seq, channel, protocol, value, low, high)
        entry = rows.setdefault(key, dict(sequence=seq, channel=channel, value=value, lower=low,
                                         upper=high, protocol=protocol, sources=[]))
        source = dict(session=session, round=int(round_))
        if source not in entry["sources"]:
            entry["sources"].append(source)

    for path in args.snapshots:
        snap = json.loads(Path(path).read_text(encoding="utf8"))
        for g in snap["rounds"]["groups"]:
            if g["provider"] != args.assay_provider:
                excluded["other_protocol_group"] += 1
                continue
            scopes.add(g["target"])
            for r in g["measurements"]:
                if r.get("outcome") != "valid" or not r.get("sequence"):
                    excluded["invalid_assay"] += 1
                    continue
                measurement = ({"binding_detected": r["binding_detected"]} if g["evaluation"] == "supernatant_binding"
                               else {"kd": r["kd"]})
                _, c, v, lo, hi = assay_history_row(0, r["sequence"], g["evaluation"], measurement)
                add(r["sequence"], c, v, lo, hi, g["session_id"], r["round"], g["facet_id"])
    for path in sorted(Path(args.compute_dir).glob("*-compute.json")):
        for r in json.loads(path.read_text(encoding="utf8"))["items"]:
            score = (r.get("result") or {}).get("compute_score")
            if r["state"] != "SUCCEEDED" or score is None:
                excluded["failed_compute"] += 1
                continue
            scopes.add(r["spec"]["target_construct_id"])
            protocol = r["provenance"]["config"]["fingerprint"]
            add(r["spec"]["sequence"], 0, score, None, None, r["session_id"], r["spec"].get("round", 0), protocol)
    if args.historical_hub:
        for r in json.loads(Path(args.historical_hub).read_text(encoding='utf8'))['rows']:
            if r['target'] not in scopes:continue
            if not r['assay']:
                if r['provider']=='local.ipsae' and r['compute_score'] is not None:
                    add(r['sequence'],0,r['compute_score'],None,None,r['session_id'],r['round'],r['config']['fingerprint'])
            elif r['provider']==args.assay_provider:
                protocol={k:r.get(k) for k in ['provider','provider_version','config','is_mock',
                                             'measurement_source','destination','result_unit']}
                facet=hashlib.sha256(json.dumps([r['target'],r['conditions'],r['assay'],protocol],
                                               sort_keys=True,separators=(',',':')).encode()).hexdigest()[:20]
                _,c,v,lo,hi=assay_history_row(0,r['sequence'],r['assay'],r['measurement'])
                add(r['sequence'],c,v,lo,hi,r['session_id'],r['round'],facet)
    if len(scopes) != 1:
        raise ValueError("do not pool different targets")
    protocols = {c: sorted({r["protocol"] for r in rows.values() if r["channel"] == c}) for c in range(3)}
    if any(len(v) != 1 for v in protocols.values()):
        raise ValueError(f"one scoring protocol per channel required: {protocols}")
    sequences = sorted({r["sequence"] for r in rows.values()})
    index = {s: i for i, s in enumerate(sequences)}
    result = list(rows.values())
    for r in result:
        r["index"] = index[r["sequence"]]
    out = Path(args.output); out.mkdir(parents=True, exist_ok=True)
    source_paths = [Path(p) for p in args.snapshots]
    source_paths.extend(sorted(Path(args.compute_dir).glob("*-compute.json")))
    if args.historical_hub:
        source_paths.append(Path(args.historical_hub))
    data = dict(version="public-kernel-benchmark-v2-all-sessions", target=list(scopes)[0], sequences=sequences,
                rows=result, counts=dict(collections.Counter(str(r["channel"]) for r in result)),
                excluded=dict(excluded), protocols=protocols,
                sources={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    save(out / "dataset.json", data)
    print(json.dumps({k: data[k] for k in ["counts", "excluded", "protocols"]}), flush=True)
    print("sequences", len(sequences), flush=True)


def features(args):
    from tasks.minibinder.repro.reports.multiview import distances
    from tasks.minibinder.bo.modeling.encoders import encoder, embed, PROTBERT, REVISION
    data = json.loads((Path(args.output) / "dataset.json").read_text(encoding="utf8"))
    ss = data["sequences"]; out = Path(args.output)
    matrices = {}
    for name, sizes in [("kmer", (2, 3)), ("k2", (2,)), ("k3", (3,)), ("gap", (2, 3))]:
        kernel = SequenceKernel("subsequence" if name == "gap" else "kmer", {}, kmer_sizes=sizes)
        matrices[name] = kernel.matrix(ss, ss)
    alphabet = "ACDEFGHIKLMNPQRSTVWY"
    matrices["composition_features"] = np.array([[s.count(a)/len(s) for a in alphabet] + [len(s)/100] for s in ss])
    matrices["edit_distances"] = distances(ss)
    np.savez_compressed(out / "features.npz", **matrices)
    print("sequence features complete", flush=True)
    torch.set_num_threads(args.threads)
    if not (out / "protbert.npy").exists():
        tokenizer, model = encoder(args.model_cache, "cpu")
        cached={}
        if args.embedding_cache:
            cache=Path(args.embedding_cache)
            manifest=json.loads((cache/'feature-manifest.json').read_text(encoding='utf8'))
            if manifest['model']!=PROTBERT or manifest['revision']!=REVISION:
                raise ValueError('embedding cache model/revision mismatch')
            old=json.loads((cache/'dataset.json').read_text(encoding='utf8'))['sequences']
            cached=dict(zip(old,np.load(cache/'protbert.npy')))
        missing=[s for s in ss if s not in cached]
        for start in range(0, len(missing), 32):
            vectors=embed(missing[start:start+32], tokenizer, model, 8).numpy()
            cached.update(zip(missing[start:start+32],vectors))
            if start % 128 == 0:
                print("ProtBERT new", start, "/", len(missing), flush=True)
        np.save(out / "protbert.npy", np.array([cached[s] for s in ss]))
    save(out / "feature-manifest.json", dict(model=PROTBERT, revision=REVISION,
        sequence_sha256=hashlib.sha256("\n".join(ss).encode()).hexdigest(),
        alignment="none; no TK asserted", dimensions={"protbert": int(np.load(out / "protbert.npy").shape[1])}))


def boss_features(args):
    root=Path(args.output); data=json.loads((root/"dataset.json").read_text(encoding="utf8"))
    ss=data["sequences"]
    for gap in [.5,.9]:
        for splits in [1,4]:
            name=("ssk" if splits==1 else "splitssk")+("05" if gap==.5 else "09")
            dest=root/(name+".npy")
            if not dest.exists():
                started=time.perf_counter(); np.save(dest,gram_orders(ss,gap,splits))
                print(name,"seconds",time.perf_counter()-started,flush=True)
    # Direct sum of equal-length positional Hamming kernels. This is a local
    # positional similarity, NOT evidence of a common biological scaffold.
    distance=np.zeros((len(ss),len(ss))); mask=np.zeros_like(distance)
    for length in sorted(set(map(len,ss))):
        ix=[i for i,s in enumerate(ss) if len(s)==length]
        codes=np.array([list(ss[i]) for i in ix])
        block=np.mean(codes[:,None,:]!=codes[None,:,:],axis=-1)
        distance[np.ix_(ix,ix)]=block;mask[np.ix_(ix,ix)]=1
    np.savez_compressed(root/"hamming.npz",distance=distance,mask=mask)


def session_splits(data):
    sessions=sorted({s['session'] for r in data['rows'] for s in r['sources']})
    eligible=[s for s in sessions if all(sum(r['channel']==c and any(v['session']==s for v in r['sources'])
                for r in data['rows'])>=32 for c in [1,2])]
    return {f'session_{i:02d}':s for i,s in enumerate(eligible)}


def make_splits(data, distances, holdout=None):
    groups = fcluster(linkage(squareform(distances, checks=False), method="complete"), t=.1+1e-12, criterion="distance")
    test = {r["index"] for r in data["rows"] if any(s["session"] == holdout for s in r["sources"])}
    blocked = {int(groups[i]) for i in test}
    dev = {i for i, g in enumerate(groups) if g not in blocked}
    splits = {}
    for seed in [42, 43]:
        g = np.array(sorted({int(groups[i]) for i in dev}))
        np.random.default_rng(seed).shuffle(g)
        val_groups = set(g[:max(1, math.ceil(.2*len(g)))])
        val = {i for i in dev if groups[i] in val_groups}
        splits[f"cluster_dev_{seed}"] = (dev - val, val)
        # Interpolation is a different, explicitly labelled question: nearby
        # variants may be in train, but the exact sequence and ALL its channels
        # stay together. Do not conflate this with unseen-cluster generalization.
        ids=np.array(sorted(dev));np.random.default_rng(seed).shuffle(ids)
        val=set(map(int,ids[:math.ceil(.2*len(ids))]))
        splits[f"sequence_dev_{seed}"]=(dev-val,val)
    if holdout:
        splits["reserved_session"] = (dev, test)
    else:
        for name,session in session_splits(data).items():
            test={r['index'] for r in data['rows'] if any(s['session']==session for s in r['sources'])}
            splits[name]=(set(range(len(groups)))-test,test)
    return splits, groups


def kernels_for(method, feats, bert, train_ids, root):
    train_ids = sorted(train_ids)
    tables = {}
    for name in ["kmer", "k2", "k3", "gap"]:
        tables[name] = feats[name]
    for name, f in [("composition", feats["composition_features"]), ("protbert", bert)]:
        # Feature normalization uses training sequences only; no test labels or
        # held-out feature variance determine the lengthscale initialization.
        scale = np.std(f[train_ids], axis=0)
        f = (f - np.mean(f[train_ids], axis=0)) / np.maximum(scale, .01)
        d = cdist(f, f, "sqeuclidean")
        dt = d[np.ix_(train_ids, train_ids)]
        med = np.median(dt[dt > 1e-12]) if (dt > 1e-12).any() else 1.
        tables[name] = d / max(med, 1e-12)
    def part(name):
        if name.startswith(("ssk","splitssk")):
            return BossPanelKernel(np.load(root/(name+".npy")),.5 if name.endswith("05") else .9)
        if name=="hamming":
            h=np.load(root/"hamming.npz")
            return PanelSimilarity(h["distance"],radial=True,mask=h["mask"])
        if name in ("composition", "protbert"):
            return PanelSimilarity(tables[name], radial=True)
        return PanelSimilarity(tables[name])
    if method == "kmer_icm": return [part("kmer")]
    if method == "kmer_radial_icm": return [PanelSimilarity(2*(1-tables["kmer"]), radial=True)]
    if method == "gap_icm": return [part("gap")]
    if method == "protbert_icm": return [part("protbert")]
    if method == "protbert_matern_icm": return [PanelSimilarity(tables["protbert"],radial=True,matern=True)]
    if method in [n+"_icm" for n in ("ssk05","ssk09","splitssk05","splitssk09","hamming")]:
        return [part(method.removesuffix("_icm"))]
    subset = GATED_SUBSETS.get(method.removesuffix('_icm'))
    if subset is not None:
        return [ScaledProduct([part(n) for n in subset], subset)]
    components = [part(n) for n in PARTS]
    if method == "mixture_icm":return [LearnedMixture(components,PARTS)]
    if method == "product_icm":return [ScaledProduct(components,PARTS)]
    return components


def scores(rows, means, variances, threshold=8.):
    result = {}
    for ch in range(3):
        ids = [i for i, r in enumerate(rows) if r["channel"] == ch]
        if not ids: continue
        rr = [rows[i] for i in ids]; mu = means[ids]; var = variances[ids]
        metric = {"n": len(ids)}
        if ch == 1:
            y = np.array([r["value"] for r in rr]); p = ndtr(mu/np.sqrt(1+var)).clip(1e-12,1-1e-12)
            metric.update(brier=float(np.mean((p-y)**2)), log_loss=float(-np.mean(y*np.log(p)+(1-y)*np.log1p(-p))))
        else:
            sd = np.sqrt(var + (.2 if ch == 0 else .25)**2)
            logs, exact, hit_y = [], [], []
            for i, r in enumerate(rr):
                if r["value"] is not None:
                    logs.append(-.5*((r["value"]-mu[i])/sd[i])**2-np.log(sd[i])-.5*np.log(2*np.pi)); exact.append(i)
                elif r["lower"] is None:
                    logs.append(log_ndtr((r["upper"]-mu[i])/sd[i]))
                elif r["upper"] is None:
                    logs.append(log_ndtr((mu[i]-r["lower"])/sd[i]))
                else:
                    a=(r["lower"]-mu[i])/sd[i]; b=(r["upper"]-mu[i])/sd[i]
                    left,right=(log_ndtr(-a),log_ndtr(-b)) if a>0 else (log_ndtr(b),log_ndtr(a))
                    logs.append(left+np.log(-np.expm1(right-left)))
                if ch == 2:
                    hit_y.append(float(r["value"] >= threshold) if r["value"] is not None else
                                 1. if r["lower"] is not None and r["lower"] >= threshold else
                                 0. if r["upper"] is not None and r["upper"] < threshold else math.nan)
            metric["negative_log_predictive"] = float(-np.mean(logs))
            metric["exact_n"] = len(exact)
            if exact:
                y=np.array([rr[i]["value"] for i in exact]); pred=mu[exact]
                metric["exact_rmse"] = float(np.sqrt(np.mean((pred-y)**2)))
                corr=float(spearmanr(pred,y).statistic) if len(exact)>2 else math.nan
                metric["exact_spearman"] = corr if math.isfinite(corr) else None
                metric["exact_90_coverage"] = float(np.mean(np.abs(pred-y)<=1.644854*sd[exact]))
            if ch == 2:
                y=np.array(hit_y); valid=np.isfinite(y); p=ndtr((mu-threshold)/sd)
                metric["hit_brier"] = float(np.mean((p[valid]-y[valid])**2)) if valid.any() else None
                order=np.argsort(-p[valid])[:32]
                metric["top32_n"] = len(order)
                metric["top32_hits"] = int(y[valid][order].sum())
        result[str(ch)] = metric
    return result


def evaluate(args):
    root=Path(args.output); data=json.loads((root/"dataset.json").read_text(encoding="utf8"))
    feats=np.load(root/"features.npz"); bert=np.load(root/"protbert.npy")
    splits, groups=make_splits(data,feats["edit_distances"],args.holdout_session)
    save(root/"splits.json", {name:dict(train=sorted(a),test=sorted(b)) for name,(a,b) in splits.items()})
    session_map=session_splits(data);save(root/'split-sessions.json',session_map)
    torch.set_num_threads(args.threads)
    for split,(train_ids,test_ids) in splits.items():
        if args.split and split!=args.split:continue
        tr=[r for r in data["rows"] if r["index"] in train_ids]
        target_session=args.holdout_session if split=='reserved_session' else session_map.get(split)
        te=[r for r in data["rows"] if r["index"] in test_ids and
            (not target_session or any(s["session"]==target_session for s in r["sources"]))]
        sites=np.random.default_rng(42).choice(sorted(train_ids),min(args.inducing,len(train_ids)),replace=False)
        rows=[[r["index"],r["channel"],math.nan if r["value"] is None else r["value"],
               -math.inf if r["lower"] is None else r["lower"],math.inf if r["upper"] is None else r["upper"]] for r in tr]
        for method in args.methods:
            results=root/"results"; results.mkdir(exist_ok=True)
            dest=results/f"steps{args.steps}-{split}-{method}.json"
            if dest.exists():continue
            started=time.perf_counter();torch.manual_seed(42)
            kernels=kernels_for(method,feats,bert,train_ids,root)
            trace=[]
            gp=fit(rows,len(kernels),args.steps,base_kernels=kernels,
                   inducing_sites=torch.tensor(sites,dtype=torch.float64),
                   channel_means=[.5,probit_prior_mean(.05),5.5],
                   prior_matrix=[[1,.15,.25],[.15,1,.7],[.25,.7,1]],loss_trace=trace)
            means=[];variances=[]
            with torch.no_grad():
                for start in range(0,len(te),128):
                    chunk=te[start:start+128]
                    x=torch.tensor([[r["index"],r["channel"]] for r in chunk],dtype=torch.float64)
                    posterior=gp(x);means.extend(posterior.mean.tolist());variances.extend(posterior.variance.tolist())
            stats=scores(te,np.array(means),np.array(variances))
            diag=gp.covariance_diagnostics()
            mixture=kernels[0].weights() if isinstance(kernels[0],(LearnedMixture,ScaledProduct)) else None
            boss=[k.hyperparameters_record() for outer in kernels for k in
                  (outer.parts if isinstance(outer,(LearnedMixture,ScaledProduct)) else [outer]) if isinstance(k,BossPanelKernel)]
            result=dict(method=method,experiment_factors=experiment_factors(method),
                        split=split,steps=args.steps,inducing_per_channel=len(sites),
                        train_rows=len(tr),test_rows=len(te),scores=stats,elapsed_s=time.perf_counter()-started,
                        mixture_weights=mixture,covariance=diag,boss_hyperparameters=boss,elbo_loss_trace=trace,
                        posterior=[dict(index=r["index"],channel=r["channel"],mean=m,variance=v)
                                   for r,m,v in zip(te,means,variances)])
            save(dest,result)
            print(json.dumps({k:result[k] for k in ["method","split","elapsed_s","scores","mixture_weights"]}),flush=True)


def main():
    import sys
    if len(sys.argv)>1 and sys.argv[1] in ('round_replay','small_data'):
        from tasks.minibinder.repro.diagnostics.round_replay import main as replay_main
        return replay_main(sys.argv[2:])
    from tasks.minibinder.repro.diagnostics.kernel_factorial import CHANNEL_MODELS, SEQUENCE_KERNELS
    p=argparse.ArgumentParser();p.add_argument("stage",choices=["prepare","features","boss_features","evaluate","factorial"])
    p.add_argument("--output",required=True);p.add_argument("--snapshots",nargs="*");p.add_argument("--compute-dir")
    p.add_argument('--assay-provider',default='mock.boltz_prodigy_weighted')
    p.add_argument('--historical-hub')
    p.add_argument("--model-cache");p.add_argument('--embedding-cache');p.add_argument("--threads",type=int,default=4)
    p.add_argument("--holdout-session")
    p.add_argument("--steps",type=int,default=200);p.add_argument("--inducing",type=int,default=48)
    p.add_argument("--split");p.add_argument("--methods",nargs="+",choices=METHODS,default=list(METHODS))
    p.add_argument('--channel-model',choices=CHANNEL_MODELS,default='icm')
    p.add_argument('--sequence-kernels',nargs='+',choices=SEQUENCE_KERNELS,default=list(SEQUENCE_KERNELS))
    p.add_argument('--fit-seed',type=int,default=42)
    p.add_argument('--hit-threshold-nm',type=float,default=10.)
    args=p.parse_args()
    if args.stage=='factorial':
        from tasks.minibinder.repro.diagnostics.kernel_factorial import evaluate as factorial_evaluate
        factorial_evaluate(args)
    else:globals()[args.stage](args)


if __name__=="__main__":main()
