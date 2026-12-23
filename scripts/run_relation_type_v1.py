"""Nested, development-only relation and predicted-neighbor experiment."""
import argparse
from dataclasses import replace

import numpy as np
import torch
from scipy.special import softmax
from sklearn.metrics import confusion_matrix, f1_score

import independent_v1_train as train
from independent_v1_data import disk_guard
from independent_v1_runner import ensemble
from relation_type_v1_data import HARD, RUN, replay
from run_dec04_gnn0_resolver import cluster_draws
from run_independent_audit_experiments import audited_pair, combinations, model_logits
from split_v2_sprint_common import finish, read, sha, status, write

VARIANTS=tuple(f"V{i}" for i in range(7))
PROTOCOLS=("key-repeat-1","leave-family-out")


def preregister():
    document={
        "scope":"1508 development only; no Test access or new data",
        "protocols":list(PROTOCOLS),
        "budget":"Two independent candidates per variant per outer fold, AdamW. Screen one inner key fold at 2 epochs, confirm the survivor on 3 inner key folds at 3 epochs. Same candidate draws and five refit seeds; fixed 6 final epochs. Selection uses macro-F1.",
        "teacher":"V0 separate fixed architecture selected a priori. Three-way crossfit within each student fit set; held examples use teacher trained on fit only. Includes another crossfit for inner model selection. Uniform weight over unique adjacent nodes within the same cutoff window, no same-UID self contribution.",
        "shuffle":"V4 permutes allowed one-hot vs zero across existing unique endpoints within each fit or evaluation partition, preserving counts and untyped edges. V5 permutes predicted neighbor-mean vectors across neighbor-bearing nodes within each partition. No gold neighbor class in tensors.",
        "lifecycle":"Repeated observations and elapsed time since first observation, computed only through each cutoff. No restart or true lifetime feature without verified evidence.",
        "decision":"Positive paired LOFO macro-F1 lower bound, >=50% gain loss after matched shuffle, and gain cannot require B. V2 alone is ineligible. V6 is descriptive because no matched shuffle was requested. Key-only gains imply family memory; a positive gain with CI touching zero is inconclusive.",
    }
    write(RUN/"preregistered.json",document)
    status("Relation-type v1 conclusions and equal per-variant budget preregistered.")


def make_set(records,extra,ids):
    # Rows outside this inner or outer split are never consumed or scaled.
    matrix=[np.empty((len(r.x),0),dtype=np.float32) for r in records]
    if extra:
        width=next(iter(extra.values())).shape[1]
        matrix=[extra.get(i,np.zeros((len(r.x),width),dtype=np.float32)) for i,r in enumerate(records)]
    return train.Packed([replace(r,x=np.column_stack((r.x,matrix[i]))) for i,r in enumerate(records)])


def incident_features(records,meta,types,partitions,seed,shuffle=False):
    vocabulary={t:i for i,t in enumerate(types)}
    output={}
    rng=np.random.default_rng(seed)
    for ids in partitions:
        edges=[]
        for i in ids:
            edge={uv:np.zeros(len(types),np.float32) for uv in map(tuple,records[i].edges.T)}
            for u,v,t in meta[i][1]:
                if t in vocabulary:
                    edge[u,v][vocabulary[t]]=1
            edges.extend((i,u,v,x) for (u,v),x in edge.items())
            output[i]=np.zeros((len(records[i].x),2*len(types)),np.float32)
        assignment=rng.permutation(len(edges)) if shuffle else np.arange(len(edges))
        for (i,u,v,_),p in zip(edges,assignment,strict=True):
            binary=edges[p][3]
            output[i][u,:len(types)]+=binary
            output[i][v,len(types):]+=binary
    return output


def lifecycle(meta):
    result={}
    for i,(nodes,_) in enumerate(meta):
        first,seen={},{}
        values=[]
        for uid,t in nodes:
            first.setdefault(uid,t)
            seen[uid]=seen.get(uid,0)+1
            values.append([seen[uid],np.log1p(t-first[uid])])
        result[i]=np.asarray(values,np.float32)
    return result


TEACHER=dict(lr=.001,decay=.005,hidden=32,depth=1,heads=2,dropout=.2,edge=0.,smooth=0.)


def teacher_features(base,fit,hold):
    if set(base.keys[fit]) & set(base.keys[hold]):
        raise ValueError("Teacher training keys overlap its prediction keys")
    x,_=base.scaled(fit,"gnn0")
    model,_,_=train.fit("gnn0",base,x,fit,None,TEACHER,1305,epochs=4)
    result={}
    model.eval()
    with torch.inference_mode():
        for start in range(0,len(hold),train.BATCH):
            ids=hold[start:start+train.BATCH]
            x0,edge,_,present=base.batch(x,ids)
            mapping=present.flatten().long().cumsum(0)-1
            h=model.input(x0[present])
            for layer in model.layers:
                h=(layer(h,mapping[edge])+h)*.70710678
            prob=model.out(h).softmax(1).numpy()
            for row,p in zip(ids,np.split(prob,np.cumsum(base.size[ids])[:-1]),strict=True):
                n=len(p)
                feature=np.zeros((n,27),np.float32)
                neighbors=[set() for _ in range(n)]
                for u,v in base.rows[row].edges.T:
                    if u!=v:
                        neighbors[u].add(v)
                        neighbors[v].add(u)
                for j,other in enumerate(neighbors):
                    if other:
                        feature[j,:26]=p[sorted(other)].mean(0)
                        feature[j,26]=1
                result[row]=feature
    return result


def crossfit(base,fit,held,seed):
    a={}
    for train_ids,oof_ids in train.inner_folds(base,fit,seed):
        a.update(teacher_features(base,train_ids,oof_ids))
    if set(a)!=set(fit):
        raise ValueError("Teacher OOF incomplete")
    a.update(teacher_features(base,fit,held))
    return a


def shuffled_neighbors(extra,parts,seed):
    rng=np.random.default_rng(seed)
    result={i:v.copy() for i,v in extra.items()}
    for part in parts:
        indexes=[(i,j) for i in part for j in np.flatnonzero(extra[i][:,26])]
        for (i,j),p in zip(indexes,rng.permutation(len(indexes)),strict=True):
            k,l=indexes[p]
            result[i][j,:26]=extra[k][l,:26]
    return result


def fit_protocol(protocol,shard=None,aggregate_only=False):
    if not (RUN/"preregistered.json").is_file():
        raise ValueError("Missing preregistration")
    provenance=read(RUN/"provenance.json")
    torch.set_num_threads(1)
    disk_guard()
    records,meta,classes,_,_=replay()
    base=train.Packed(records)
    a_types=sorted(t for t,g in provenance["categories"].items() if g=="A")
    full_types=sorted(provenance["categories"])
    life=lifecycle(meta)
    folds=train.outer_folds(base)[protocol]
    out=RUN/protocol
    out.mkdir(exist_ok=True)
    if (out/"manifest.json").exists():
        return

    def prepare(mode,fit,hold,seed,teachers):
        if mode=="V0" or (mode in ("V1","V4") and not a_types):
            return base
        if mode in ("V1","V2","V4"):
            ext=incident_features(records,meta,full_types if mode=="V2" else a_types,
                                  (fit,hold),seed,shuffle=mode=="V4")
        elif mode in ("V3","V5"):
            if seed not in teachers:
                teachers[seed]=crossfit(base,fit,hold,seed)
            ext=teachers[seed]
            if mode=="V5":
                ext=shuffled_neighbors(ext,(fit,hold),seed)
        else:
            ext=life
        return make_set(records,ext,np.r_[fit,hold])

    for i,(outer_fit,outer_hold) in enumerate(folds):
        if aggregate_only or (shard and i%shard[1]!=shard[0]):
            continue
        if (out/f"fold{i:02d}.npz").exists():
            continue
        disk_guard()
        seed=2026120500+i
        inner=train.inner_folds(base,outer_fit,seed)
        cfgs=list(combinations("gnn0",seed))[:2]
        evidence={}
        predictions={}
        teachers={}
        for mode in VARIANTS:
            if mode in ("V1","V4") and not a_types:
                predictions[mode]=predictions["V0"]
                evidence[mode]={"alias":"V0; group A is empty"}
                continue
            a,b=inner[0]
            p=prepare(mode,a,b,seed+1,teachers)
            scores=[train.metrics("gnn0",p,model_logits("gnn0",p,a,b,cfg,2,True,seed),b)["macro_f1"] for cfg in cfgs]
            selected=int(np.argmax(scores))
            check=[]
            for j,(a,b) in enumerate(inner):
                p=prepare(mode,a,b,seed+1+j,teachers)
                z=model_logits("gnn0",p,a,b,cfgs[selected],3,True,seed)
                check.append(train.metrics("gnn0",p,z,b)["macro_f1"])
            p=prepare(mode,outer_fit,outer_hold,seed+10,teachers)
            predictions[mode]=ensemble("gnn0",p,outer_fit,outer_hold,cfgs[selected],6,True)[1]
            evidence[mode]={"configurations":cfgs,"screen":scores,"confirmation":check,"selected":selected,
                            "seeds":list(train.SEEDS)}
        disk_guard()
        f=out/f"fold{i:02d}.json"
        if not f.exists():
            write(f,evidence)
        with (out/f"fold{i:02d}.npz").open("xb") as stream:
            np.savez_compressed(stream,hold=outer_hold,**predictions)
        print(protocol,i+1,len(folds),flush=True)
    if shard:
        return
    out_ids=[]
    aggregate={m:[] for m in VARIANTS}
    for i in range(len(folds)):
        with np.load(out/f"fold{i:02d}.npz",allow_pickle=False) as data:
            out_ids.extend(data["hold"])
            for mode in VARIANTS:
                aggregate[mode].append(data[mode])
    idx=np.asarray(out_ids)
    if sorted(idx)!=list(range(len(records))):
        raise ValueError("Outer OOF has missing or duplicate rows")
    z={m:np.concatenate(v,axis=1) for m,v in aggregate.items()}
    hard=[classes.index(c) for c in HARD]
    full_classes=np.arange(len(classes))
    results={}
    for mode in VARIANTS:
        result=audited_pair("gnn0",base,z[mode].mean(0),z["V0"].mean(0),idx)
        pred=z[mode].mean(0).argmax(1)
        f1=f1_score(base.y[idx],pred,labels=full_classes,average=None,zero_division=0)
        rpt=confusion_matrix(base.y[idx],pred,labels=full_classes)[hard]
        result.update(hard_f1={c:float(f1[i]) for c,i in zip(HARD,hard,strict=True)},
                      hard_matrix=rpt[:,hard].tolist(),hard_outside=(rpt.sum(1)-rpt[:,hard].sum(1)).tolist(),
                      seeds=[train.metrics("gnn0",base,p,idx) for p in z[mode]])
        results[mode]=result
    breakdown={}
    if protocol=="leave-family-out":
        for family in sorted(set(base.families)):
            take=np.flatnonzero(base.families[idx]==family)
            breakdown[family]={"support":train.n_support(base,idx[take]),"results":{
                mode:train.metrics("gnn0",base,z[mode].mean(0)[take],idx[take]) for mode in VARIANTS}}
    write(out/"report.json",{"protocol":protocol,"scope":"development proxy","support":train.n_support(base,idx),
                             "hard_classes":list(HARD),"results":results,"by_held_family":breakdown})
    finish(out)
    status(f"Relation-type v1 {protocol} finished all seven controlled variants.")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=("preregister",*PROTOCOLS))
    parser.add_argument("--shard",nargs=2,type=int)
    parser.add_argument("--aggregate-only",action="store_true")
    args=parser.parse_args()
    preregister() if args.mode=="preregister" else fit_protocol(args.mode,args.shard,args.aggregate_only)
